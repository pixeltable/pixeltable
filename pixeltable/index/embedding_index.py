from __future__ import annotations

import enum
from typing import Any, ClassVar, Literal

import numpy as np
import pgvector.sqlalchemy
import sqlalchemy as sql

import pixeltable.catalog as catalog
import pixeltable.exceptions as excs
import pixeltable.exprs as exprs
import pixeltable.func as func
import pixeltable.type_system as ts
from pixeltable import telemetry, telemetry_schemas
from pixeltable.env import Env

from .base import IndexBase

MAX_EMBEDDING_VECTOR_LENGTH = 2000
MAX_EMBEDDING_HALFVEC_LENGTH = 4000

_BIND_HINT = (
    'Bind any other required parameter with `.using()`, such as '
    "`pxtf.huggingface.clip.using(model_id='openai/clip-vit-base-patch32')`."
)


class EmbeddingIndex(IndexBase):
    """
    Interface to the pgvector access method in Postgres.
    - the index holds one embedding function per column type it supports (string, image, audio, video, document):
      the function given for that type as '<type-name>_embed', where type-name is ColumnType.Type.name, or else the
      general `embed` if its signature matches that type; see resolve_embeddings()
    - indexed values are embedded with the function for the column's type; an array column holds its embeddings
      directly and needs no function
    - a query value is embedded with the function for the query's type, which can differ from the column's type,
      such as a string query against an image column; all functions of an index must map into the same embedding
      space, so that query and indexed embeddings are comparable
    - a query vector is used as is and must have the same dimension as the index
    - pgvector converts the cosine metric to '1 - metric' and the inner product metric to '-metric', in order to
      satisfy the Postgres requirement that an index scan requires an ORDER BY ... ASC clause
    - similarity_clause() converts those metrics back to their original form; it is used in expressions outside
      the Order By clause
    - order_by_clause() is used exclusively in the ORDER BY clause; it orders by the score that similarity_clause()
      returns, in the requested direction
    - the index is HNSW, which is approximate: a search ordered by similarity may miss some true nearest neighbors
    """

    class Metric(enum.Enum):
        COSINE = 1
        IP = 2
        L2 = 3

    class Precision(enum.Enum):
        FP16 = 'fp16'
        FP32 = 'fp32'

    PGVECTOR_OPS: ClassVar[dict[Metric, str]] = {
        Metric.COSINE: 'vector_cosine_ops',
        Metric.IP: 'vector_ip_ops',
        Metric.L2: 'vector_l2_ops',
    }
    HALFVEC_OPS: ClassVar[dict[Metric, str]] = {
        Metric.COSINE: 'halfvec_cosine_ops',
        Metric.IP: 'halfvec_ip_ops',
        Metric.L2: 'halfvec_l2_ops',
    }

    metric: Metric
    embeddings: dict[ts.ColumnType.Type, func.Function]
    precision: Precision

    def __init__(
        self,
        metric: str,
        precision: Literal['fp16', 'fp32'],
        embed: func.Function | None = None,
        string_embed: func.Function | None = None,
        image_embed: func.Function | None = None,
        audio_embed: func.Function | None = None,
        video_embed: func.Function | None = None,
        document_embed: func.Function | None = None,
        # the column being indexed, as an instance being built or as the metadata of one that exists;
        # None during deserialization
        column: 'catalog.Column | catalog.ColumnVersionMd | None' = None,
    ):
        if (
            column is not None
            and not column.col_type.is_array_type()  # embedding function is optional for array columns
            and not any((embed, string_embed, image_embed, audio_embed, video_embed, document_embed))
        ):
            raise excs.RequestError(
                excs.ErrorCode.MISSING_REQUIRED,
                'An embedding index needs an embedding function: pass `embedding=`, or one of `string_embed=`, '
                '`image_embed=`, `audio_embed=`, `video_embed=` or `document_embed=`.',
                guide='indexes',
            )

        metric_names = [m.name.lower() for m in self.Metric]
        if metric.lower() not in metric_names:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT, f'Invalid metric {metric}, must be one of {metric_names}'
            )

        self.embeddings = self.resolve_embeddings(
            embed, string_embed, image_embed, audio_embed, video_embed, document_embed
        )

        # an embedding index is persisted, so its function must be storable
        for embed_type, resolved_fn in self.embeddings.items():
            if not resolved_fn.is_storable:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'The {embed_type.name.lower()} embedding `{resolved_fn.display_name}()` has no module path that '
                    f'Pixeltable can import, because it was made with `.apply()` or from a lambda. '
                    f'{exprs.expr.UDF_MODULE_HINT}',
                    guide='udfs',
                )

        # Validate array column shape
        array_column_shape: tuple[int, ...] | None = None
        if column is not None and isinstance(column.col_type, ts.ArrayType):
            array_column_shape = column.col_type.shape
            if (
                array_column_shape is None
                or len(array_column_shape) != 1
                or array_column_shape[0] is None
                or array_column_shape[0] <= 0
            ):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot create embedding index on column {column.name!r}: '
                    f'requires a 1-dimensional array column type with a defined length.',
                )

        # Validate the return types of the embedding functions.
        for _, embed_fn in self.embeddings.items():
            self._validate_embedding_fn(embed_fn, array_column_shape=array_column_shape)

        self.metric = self.Metric[metric.upper()]
        try:
            self.precision = self.Precision(precision)
        except ValueError:
            valid_values = [p.value for p in self.Precision]
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT, f"Invalid precision '{precision}'. Must be one of: {valid_values}"
            ) from None

    @property
    def uses_value_col(self) -> bool:
        # the embeddings are always materialized in a value column
        return True

    def create_value_expr(self, c: catalog.ColumnVersionMd) -> exprs.Expr:
        if c.col_type._type not in (
            ts.ColumnType.Type.STRING,
            ts.ColumnType.Type.IMAGE,
            ts.ColumnType.Type.AUDIO,
            ts.ColumnType.Type.VIDEO,
            ts.ColumnType.Type.DOCUMENT,
            ts.ColumnType.Type.ARRAY,
        ):
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'Type `{c.col_type}` of column {c.name!r} is not a valid type for an embedding index.',
            )

        # For ARRAY columns, return column reference directly - array already contains the embeddings.
        if c.col_type.is_array_type():
            return exprs.ColumnRef(c)
        # For non-array columns, apply the embedding function
        if c.col_type._type not in self.embeddings:
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'The specified embedding function does not support the type `{c.col_type}` of column {c.name!r}. '
                f'Pass `embedding=` or `{c.col_type._type.name.lower()}_embed=` with a function whose parameter has '
                f'type `{c.col_type._to_base_str()}`.',
                guide='indexes',
            )

        embed_fn = self.embeddings[c.col_type._type]
        return embed_fn(exprs.ColumnRef(c))

    def records_value_errors(self) -> bool:
        return True

    def get_index_sa_type(self, val_col_type: ts.ColumnType) -> sql.types.TypeEngine:
        assert isinstance(val_col_type, ts.ArrayType) and val_col_type.shape is not None
        assert len(val_col_type.shape) == 1
        vector_length = val_col_type.shape[0]
        assert vector_length is not None
        assert vector_length > 0

        match self.precision:
            case self.Precision.FP32:
                if vector_length > MAX_EMBEDDING_VECTOR_LENGTH:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_ARGUMENT,
                        f"Embedding index's vector dimensionality {vector_length} exceeds maximum of"
                        f' {MAX_EMBEDDING_VECTOR_LENGTH} for {self.precision.value} precision',
                    )
                return pgvector.sqlalchemy.Vector(vector_length)
            case self.Precision.FP16:
                if vector_length > MAX_EMBEDDING_HALFVEC_LENGTH:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_ARGUMENT,
                        f"Embedding index's vector dimensionality {vector_length} exceeds maximum of"
                        f' {MAX_EMBEDDING_HALFVEC_LENGTH} for {self.precision.value} precision',
                    )
                return pgvector.sqlalchemy.HALFVEC(vector_length)
            case _:
                raise AssertionError(self.precision)

    def sa_create_stmt(self, store_index_name: str, sa_value_col: sql.Column) -> sql.Compiled:
        """Return a sqlalchemy statement for creating the index"""
        if isinstance(sa_value_col.type, pgvector.sqlalchemy.Vector):
            metric = self.PGVECTOR_OPS[self.metric]
        elif isinstance(sa_value_col.type, pgvector.sqlalchemy.HALFVEC):
            metric = self.HALFVEC_OPS[self.metric]
        else:
            raise AssertionError(f'Unsupported index column type: {sa_value_col.type}')
        stmt = Env.get().dbms.create_vector_index_stmt(store_index_name, sa_value_col, metric=metric)
        return stmt

    def _validate_query_vector(self, query_vector: np.ndarray, val_column_type: ts.ArrayType) -> None:
        """Validate that the query vector matches the index column dimensions."""
        if query_vector.ndim != 1:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'similarity(vector=...): query vector must be 1-dimensional; got shape {query_vector.shape}',
            )
        col_shape = val_column_type.shape
        assert col_shape is not None and len(col_shape) == 1 and col_shape[0] is not None
        expected_len = col_shape[0]
        if query_vector.shape[0] != expected_len:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'similarity(vector=...): query vector length {query_vector.shape[0]} does not match '
                f'indexed column length {expected_len}',
            )

    def compute_query_embedding(self, val: Any, val_type: ts.ColumnType, val_col_type: ts.ColumnType) -> np.ndarray:
        """Convert a query value into the embedding used for similarity comparisons."""
        if val_type.is_array_type():
            assert isinstance(val, np.ndarray)
            assert isinstance(val_col_type, ts.ArrayType)
            self._validate_query_vector(val, val_col_type)
            return val
        assert val_type._type in self.embeddings
        embed_fn = self.embeddings[val_type._type]
        # a `.using()` embedding is a template that calls the underlying UDF, which identifies it
        call = embed_fn.templates[0].expr if isinstance(embed_fn, func.ExprTemplateFunction) else None
        udf = call.fn if isinstance(call, exprs.FunctionCall) else embed_fn
        with (
            telemetry.span(
                f'pixeltable.udf.{udf.display_name}',
                level=telemetry.DEBUG,
                **telemetry_schemas.UdfCallAttrs(udf_path=udf.self_path),
            ),
            telemetry_schemas.udf_call(udf),
        ):
            embedding = embed_fn.exec([val], {})
        assert isinstance(embedding, np.ndarray)
        return embedding

    def similarity_clause(self, val_column: catalog.Column, query: sql.ColumnElement) -> sql.ColumnElement:
        """Create a ColumnElement that represents '<val_column> <op> <query>'.

        query is either a bound vector value or a bindparam of the index's vector type.
        """
        if self.metric == self.Metric.COSINE:
            return val_column.sa_col.cosine_distance(query) * -1 + 1
        elif self.metric == self.Metric.IP:
            return val_column.sa_col.max_inner_product(query) * -1
        else:
            return val_column.sa_col.l2_distance(query)

    def order_by_clause(self, val_column: catalog.Column, query: sql.ColumnElement, is_asc: bool) -> sql.ColumnElement:
        """Create a ColumnElement that is used in an ORDER BY clause"""
        if self.metric == self.Metric.COSINE:
            result = val_column.sa_col.cosine_distance(query)
            result = result.desc() if is_asc else result
        elif self.metric == self.Metric.IP:
            result = val_column.sa_col.max_inner_product(query)
            result = result.desc() if is_asc else result
        else:
            assert self.metric == self.Metric.L2
            result = val_column.sa_col.l2_distance(query)
            result = result if is_asc else result.desc()
        return result

    @classmethod
    def display_name(cls) -> str:
        return 'embedding'

    @classmethod
    def resolve_embeddings(
        cls,
        embed: func.Function | None = None,
        string_embed: func.Function | None = None,
        image_embed: func.Function | None = None,
        audio_embed: func.Function | None = None,
        video_embed: func.Function | None = None,
        document_embed: func.Function | None = None,
    ) -> dict[ts.ColumnType.Type, func.Function]:
        """The embedding function serving each column type.

        A per-type function is used where one is given; otherwise `embed` serves every type whose signature it
        matches.
        """
        embeddings: dict[ts.ColumnType.Type, func.Function] = {}
        for embed_type, embed_fn in (
            (ts.ColumnType.Type.STRING, string_embed),
            (ts.ColumnType.Type.IMAGE, image_embed),
            (ts.ColumnType.Type.AUDIO, audio_embed),
            (ts.ColumnType.Type.VIDEO, video_embed),
            (ts.ColumnType.Type.DOCUMENT, document_embed),
        ):
            if embed_fn is not None:
                # Embedding function for the requisite type is specified directly; it MUST be valid.
                resolved_fn = cls._resolve_embedding_fn(embed_fn, embed_type)
                if resolved_fn is None:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_CONFIGURATION,
                        f'The function `{embed_fn.display_name}` is not a valid {embed_type.name.lower()} '
                        f'embedding: it must take a single {embed_type.name.lower()} parameter. {_BIND_HINT}',
                        guide='indexes',
                    )
                embeddings[embed_type] = resolved_fn
            elif embed is not None:
                # General `embed` is specified; see if it has a matching signature.
                resolved_fn = cls._resolve_embedding_fn(embed, embed_type)
                if resolved_fn is not None:
                    embeddings[embed_type] = resolved_fn

        if embed is not None and len(embeddings) == 0:
            # `embed` was specified and contains no matching signatures.
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'The function `{embed.display_name}` is not a valid embedding: '
                f'it must take a single string, image, audio, video, or document parameter. {_BIND_HINT}',
                guide='indexes',
            )
        return embeddings

    @classmethod
    def _resolve_embedding_fn(cls, embed_fn: func.Function, expected_type: ts.ColumnType.Type) -> func.Function | None:
        """Find an overload resolution for `embed_fn` that matches the given type."""
        assert isinstance(embed_fn, func.Function)
        for resolved_fn in embed_fn._resolved_fns:
            # The embedding function must be a 1-ary function of the correct type. But it's ok if the function signature
            # has more than one parameter, as long as it has at most one *required* parameter.
            sig = resolved_fn.signature
            if (
                len(sig.parameters) >= 1
                and len(sig.required_parameters) <= 1
                and sig.parameters_by_pos[0].col_type.type_enum == expected_type
            ):
                # We found a valid signature. Now, if it has more than one parameter, we need to transform it into a
                # 1-ary function by fixing all the other parameters to their defaults. This is to ensure that
                # conditional_return_type resolves correctly.
                if len(sig.parameters) == 1:
                    unary_fn = resolved_fn
                else:
                    assert all(sig.parameters_by_pos[i].has_default for i in range(1, len(sig.parameters)))
                    defaults = {param.name: param.default for param in sig.parameters_by_pos[1:]}
                    unary_fn = resolved_fn.using(**defaults)
                assert not unary_fn.is_polymorphic
                assert len(unary_fn.signature.parameters) == 1
                return unary_fn
        return None

    @classmethod
    def _validate_embedding_fn(cls, embed_fn: func.Function, array_column_shape: tuple[int, ...] | None = None) -> None:
        """Validate the given embedding function.

        Args:
            embed_fn: The embedding function to validate.
            array_column_shape: Shape of the indexed array column, or None if the indexed column is not an array.
        """
        assert not embed_fn.is_polymorphic

        return_type = embed_fn.signature.return_type

        if not isinstance(return_type, ts.ArrayType):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'The function `{embed_fn.display_name}` is not a valid embedding: '
                f'it must return an array, but returns {return_type}',
            )
        shape = return_type.shape
        if shape is None or len(shape) != 1:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'The function `{embed_fn.display_name}` is not a valid embedding: '
                f'it must return a 1-dimensional array, but returns {return_type}. Declare a return type with one '
                'dimension of fixed length, such as `-> pxt.Array[(384,), pxt.Float]`.',
            )
        if shape[0] is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'The function `{embed_fn.display_name}` is not a valid embedding: '
                "it must return a 1-dimensional array of a specific length. Declare the length in a UDF's return "
                'type, such as `-> pxt.Array[(384,), pxt.Float]`; pass it to a provider function in '
                "`.using()`, such as `model_kwargs={'dimensions': 1536}` for `openai.embeddings()`.",
                guide='providers',
            )
        if shape[0] <= 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'The function `{embed_fn.display_name}` is not a valid embedding: '
                f'it returns an array of invalid length {shape[0]}',
            )

        if array_column_shape is not None and shape != array_column_shape:
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'The function `{embed_fn.display_name}` returns an array with shape {shape}, '
                f'but the indexed column has shape {array_column_shape}',
            )

    def as_dict(self) -> dict:
        d: dict[str, Any] = {'metric': self.metric.name.lower(), 'precision': self.precision.value}
        for embed_type, embed_fn in self.embeddings.items():
            key = f'{embed_type.name.lower()}_embed'
            d[key] = embed_fn.as_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> EmbeddingIndex:
        string_embed = func.Function.from_dict(d['string_embed']) if d.get('string_embed') is not None else None
        image_embed = func.Function.from_dict(d['image_embed']) if d.get('image_embed') is not None else None
        audio_embed = func.Function.from_dict(d['audio_embed']) if d.get('audio_embed') is not None else None
        video_embed = func.Function.from_dict(d['video_embed']) if d.get('video_embed') is not None else None
        document_embed = func.Function.from_dict(d['document_embed']) if d.get('document_embed') is not None else None
        return cls(
            metric=d['metric'],
            precision=d['precision'],
            embed=None,
            string_embed=string_embed,
            image_embed=image_embed,
            audio_embed=audio_embed,
            video_embed=video_embed,
            document_embed=document_embed,
        )
