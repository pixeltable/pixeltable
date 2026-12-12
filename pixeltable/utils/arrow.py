import datetime
import io
import json
import uuid
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, cast

import numpy as np
import pgvector.sqlalchemy as sql_vector
import PIL.Image
import pyarrow as pa
import sqlalchemy as sql
from sqlalchemy.dialects.postgresql import JSONB

import pixeltable.exceptions as excs
import pixeltable.type_system as ts
import pixeltable.utils.image as image_utils

if TYPE_CHECKING:
    import pixeltable as pxt

PA_TO_PXT_TYPES: dict[pa.DataType, ts.ColumnType] = {
    pa.string(): ts.StringType(nullable=True),
    pa.large_string(): ts.StringType(nullable=True),
    pa.timestamp('us', tz='UTC'): ts.TimestampType(nullable=True),
    pa.bool_(): ts.BoolType(nullable=True),
    pa.int8(): ts.IntType(nullable=True),
    pa.int16(): ts.IntType(nullable=True),
    pa.int32(): ts.IntType(nullable=True),
    pa.int64(): ts.IntType(nullable=True),
    pa.uint8(): ts.IntType(nullable=True),
    pa.uint16(): ts.IntType(nullable=True),
    pa.uint32(): ts.IntType(nullable=True),
    pa.uint64(): ts.IntType(nullable=True),
    pa.float32(): ts.FloatType(nullable=True),
    pa.float64(): ts.FloatType(nullable=True),
    pa.date32(): ts.DateType(nullable=True),
    pa.date64(): ts.DateType(nullable=True),
    pa.uuid(): ts.UUIDType(nullable=True),
    pa.binary(): ts.BinaryType(nullable=True),
}

PXT_TO_PA_TYPES: dict[type[ts.ColumnType], pa.DataType] = {
    ts.StringType: pa.string(),
    ts.TimestampType: pa.timestamp('us', tz='UTC'),  # postgres timestamp is microseconds
    ts.DateType: pa.date32(),  # This could be date64
    ts.UUIDType: pa.uuid(),
    ts.BoolType: pa.bool_(),
    ts.IntType: pa.int64(),
    ts.FloatType: pa.float64(),  # postgres FLOAT is double precision
    ts.BinaryType: pa.binary(),
    ts.ImageType: pa.binary(),  # inline image
    ts.AudioType: pa.string(),  # path
    ts.VideoType: pa.string(),  # path
    ts.DocumentType: pa.string(),  # path
    # ts.JsonType is ommitted, because mapping to pa.StructType requires schema
}


def to_pxt_type(arrow_type: pa.DataType, nullable: bool) -> ts.ColumnType | None:
    """Convert a pyarrow DataType to a pixeltable ColumnType if one is defined.
    Returns None if no conversion is currently implemented.
    """
    if isinstance(arrow_type, pa.TimestampType):
        return ts.TimestampType(nullable=nullable)
    elif isinstance(arrow_type, pa.StructType):
        return ts.JsonType(nullable=nullable)
    elif arrow_type in PA_TO_PXT_TYPES:
        pt = PA_TO_PXT_TYPES[arrow_type]
        return pt.copy(nullable=nullable) if pt is not None else None
    elif isinstance(arrow_type, pa.FixedShapeTensorType):
        value_type = arrow_type.value_type
        if pa.types.is_integer(value_type) or pa.types.is_floating(value_type):
            np_dtype = np.dtype(value_type.to_pandas_dtype())
            return ts.ArrayType(shape=tuple(arrow_type.shape), dtype=np_dtype, nullable=nullable)
        dtype = to_pxt_type(arrow_type.value_type, nullable)
        if dtype is None:
            return None
        return ts.ArrayType(shape=tuple(arrow_type.shape), dtype=dtype, nullable=nullable)
    else:
        return None


def to_arrow_type(pxt_type: ts.ColumnType) -> pa.DataType | None:
    """Convert a pixeltable DataType to a pyarrow datatype if one is defined.
    Returns None if no conversion is currently implemented.
    """
    if pxt_type.__class__ in PXT_TO_PA_TYPES:
        return PXT_TO_PA_TYPES[pxt_type.__class__]
    elif isinstance(pxt_type, ts.ArrayType):
        shape = pxt_type.shape
        if shape is None:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, 'Cannot convert array column of unknown shape to arrow.'
            )
        if any(d is None for d in shape):
            # we need to map this to a nested list of the dtype
            arrow_type = pa.from_numpy_dtype(pxt_type.dtype)
            for _ in shape:
                arrow_type = pa.list_(arrow_type)
            return arrow_type

        return pa.fixed_shape_tensor(pa.from_numpy_dtype(pxt_type.dtype), pxt_type.shape)
    else:
        return None


def sa_to_arrow_type(sa_type: sql.types.TypeEngine) -> pa.DataType:
    """Return the Arrow type for a store column of type sa_type. This maps the SQL type, because some store columns
    have no Pixeltable type: rowid, v_min, v_max, cellmd and index values."""
    if isinstance(sa_type, JSONB):
        # a JSONB value has no fixed Arrow type and is exported as json text
        return pa.string()
    if isinstance(sa_type, sql.String):
        return pa.string()
    if isinstance(sa_type, sql.Boolean):
        return pa.bool_()
    if isinstance(sa_type, sql.BigInteger):
        return pa.int64()
    if isinstance(sa_type, sql.Float):
        return pa.float64()
    if isinstance(sa_type, sql.TIMESTAMP):
        return pa.timestamp('us', tz='UTC')
    if isinstance(sa_type, sql.Date):
        return pa.date32()
    if isinstance(sa_type, sql.LargeBinary):
        return pa.binary()
    if isinstance(sa_type, sql.UUID):
        return pa.binary(16)
    if isinstance(sa_type, (sql_vector.Vector, sql_vector.HALFVEC)):
        # a vector element is a float32, and a halfvec element is a float16, which float32 represents exactly
        return pa.list_(pa.float32())
    raise AssertionError(f'Unexpected store column type: {sa_type!r}')


def sa_val_to_arrow_val(val: Any, sa_type: sql.types.TypeEngine) -> Any:
    if val is None:
        return None
    if isinstance(sa_type, JSONB):
        return json.dumps(val)
    if isinstance(sa_type, sql.UUID):
        return val.bytes
    if isinstance(sa_type, (sql_vector.Vector, sql_vector.HALFVEC)):
        return np.asarray(val, dtype=np.float32)
    return val


def arrow_val_to_sa_val(val: Any, sa_type: sql.types.TypeEngine) -> Any:
    if val is None:
        # A Python None inserts a json 'null' into a JSONB column, and the store uses SQL NULL for a missing value.
        return sql.null() if isinstance(sa_type, JSONB) else None
    if isinstance(sa_type, JSONB):
        return json.loads(val)
    if isinstance(sa_type, sql.UUID):
        return uuid.UUID(bytes=val)
    if isinstance(sa_type, (sql_vector.Vector, sql_vector.HALFVEC)):
        return np.array(val, dtype=np.float32)
    return val


def to_arrow_schema(
    pxt_schema: dict[str, ts.ColumnType], schema_overrides: Mapping[str, pa.DataType] | None = None
) -> pa.Schema:
    """Build a deterministic `pa.Schema` from a pixeltable schema, without requiring any data.

    Each column type is mapped to its arrow equivalent via `to_arrow_type()`. A JSON column has no
    fixed arrow type without sampling its values, so it is mapped to an empty `pa.struct([])`.

    `schema_overrides` maps a column name to the arrow type that should be used instead of the
    default mapping; useful for pinning JSON columns or downcasting scalar types.
    """
    pa_column_types: dict[str, pa.DataType] = {}
    for col_name, col_type in pxt_schema.items():
        if schema_overrides is not None and col_name in schema_overrides:
            pa_column_types[col_name] = schema_overrides[col_name]
            continue
        if col_type.is_json_type():
            pa_column_types[col_name] = pa.struct([])
            continue
        arrow_type = to_arrow_type(col_type)
        if arrow_type is None:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot convert column {col_name!r} of type {col_type} to arrow.'
            )
        pa_column_types[col_name] = arrow_type
    return pa.schema(pa_column_types.items())


def to_pxt_schema(
    arrow_schema: pa.Schema, schema_overrides: dict[str, Any], primary_key: list[str]
) -> dict[str, ts.ColumnType]:
    """Convert a pyarrow Schema to a schema using pyarrow names and pixeltable types."""
    pxt_schema = {
        field.name: to_pxt_type(field.type, field.name not in primary_key)
        if field.name not in schema_overrides
        else schema_overrides[field.name]
        for field in arrow_schema
    }
    return pxt_schema


def _to_record_batch(
    column_vals: dict[str, list[Any]],
    schema: pa.Schema,
    pxt_schema: dict[str, ts.ColumnType],
    schema_overrides: Mapping[str, pa.DataType] | None = None,
) -> pa.RecordBatch:
    import pyarrow as pa

    pa_arrays: list[pa.Array] = []
    for field in schema:
        assert field.name in pxt_schema
        pxt_type = pxt_schema[field.name]
        if schema_overrides is not None and field.name in schema_overrides:
            try:
                pa_arrays.append(pa.array(column_vals[field.name], type=field.type))
            except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError) as e:
                raise excs.RequestError(
                    excs.ErrorCode.TYPE_MISMATCH,
                    f'schema_overrides type {field.type} does not fit the data for column {field.name!r}: {e}',
                ) from e
        elif isinstance(field.type, pa.FixedShapeTensorType):
            stacked_arr = np.stack(column_vals[field.name])
            pa_arrays.append(pa.FixedShapeTensorArray.from_numpy_ndarray(stacked_arr))
        elif pxt_type.is_array_type() and isinstance(field.type, pa.ListType):
            # convert ragged arrays to nested lists
            list_col_vals = [val.tolist() if val is not None else None for val in column_vals[field.name]]
            pa_arrays.append(pa.array(list_col_vals))
        elif pxt_type.is_json_type():
            # JSON columns are typed by `pa.infer_type()` against the first batch's values; later batches
            # can still contain values that don't fit (e.g. an inferred `struct<x: int64>` from the first
            # batch and a `{'x': 'foo'}` value in a later batch). Catch that here and surface a clear error.
            try:
                pa_arrays.append(pa.array(column_vals[field.name], type=field.type))
            except (pa.ArrowInvalid, pa.ArrowTypeError) as e:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'JSON column {field.name!r} contains values that cannot be coerced to a single '
                    f'arrow type {field.type} (e.g. a list with mixed element types).',
                ) from e
        else:
            pa_array = cast(pa.Array, pa.array(column_vals[field.name]))
            pa_arrays.append(pa_array)
    return pa.RecordBatch.from_arrays(pa_arrays, schema=schema)


def to_record_batches(
    query: 'pxt.Query', batch_size_bytes: int, schema_overrides: Mapping[str, pa.DataType] | None = None
) -> Iterator[pa.RecordBatch]:
    # KNOWN RACE: schema is snapshotted here, outside any xact; query.cursor() below opens
    # its own xact internally and re-resolves the schema. For SELECT * queries, a concurrent
    # schema mutation between these two reads can produce a layout mismatch.
    yield from record_batches_from_rows(
        query.schema, query.cursor(), batch_size_bytes, schema_overrides, on_expr_eval_err=query._raise_expr_eval_err
    )


def record_batches_from_rows(
    schema: dict[str, ts.ColumnType],
    rows: Iterable[Mapping[str, Any]],
    batch_size_bytes: int,
    schema_overrides: Mapping[str, pa.DataType] | None = None,
    *,
    on_expr_eval_err: Callable[[excs.ExprEvalError], Any] | None = None,
) -> Iterator[pa.RecordBatch]:
    """Encode rows into arrow RecordBatches, matching the parquet encoding produced for query exports."""
    arrow_schema: pa.Schema | None = None  # initialized after first batch, when we have data to infer struct schemas
    batch_columns: dict[str, list[Any]] = {k: [] for k in schema}
    current_byte_estimate = 0
    num_batch_rows = 0
    json_val_size: dict[str, int] = {}  # key: col_name, value: average size of corresponding pa.struct
    json_batch_size: dict[str, int] = {}  # per-column cumulative size of json/struct values for first batch

    def create_arrow_schema() -> None:
        nonlocal arrow_schema
        if arrow_schema is not None:
            return
        pa_column_types: dict[str, pa.DataType] = {}
        for col_name, col_type in schema.items():
            if schema_overrides is not None and col_name in schema_overrides:
                pa_column_types[col_name] = schema_overrides[col_name]
            elif col_type.is_json_type():
                try:
                    pa_type = pa.infer_type(batch_columns[col_name], mask=None)
                except (pa.lib.ArrowInvalid, pa.lib.ArrowTypeError) as e:
                    raise excs.RequestError(
                        excs.ErrorCode.UNSUPPORTED_OPERATION,
                        f'JSON column {col_name!r} contains mixed types (e.g. both lists and dicts), which is not '
                        f'supported when exporting to Arrow.',
                    ) from e
                pa_column_types[col_name] = pa_type
            else:
                pa_column_types[col_name] = to_arrow_type(col_type)
        arrow_schema = pa.schema(pa_column_types.items())

    try:
        for data_row in rows:
            num_batch_rows += 1
            for col_name, col_type in schema.items():
                val = data_row[col_name]
                val_size_bytes: int
                if val is None:
                    batch_columns[col_name].append(val)
                    continue

                assert val is not None
                if col_type.is_image_type():
                    # images get inlined into the parquet file
                    if isinstance(val, PIL.Image.Image):
                        # An ImageFile loaded from disk has a non-empty .filename; an in-memory image has either no
                        # .filename attribute or an empty one.
                        filename = getattr(val, 'filename', None)
                        if filename:
                            # read the original file directly to preserve format and avoid lossy re-encoding
                            with open(filename, 'rb') as f:
                                val = f.read()
                        else:
                            buf = io.BytesIO()
                            image_utils.save(val, buf, format='png')
                            val = buf.getvalue()
                    elif not isinstance(val, bytes):
                        raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, f'unknown image type {type(val)}')
                    val_size_bytes = len(val)
                elif col_type.is_uuid_type():
                    # pa.uuid() uses fixed_size_binary(16) as storage type
                    val = val.bytes  # Convert UUID to 16-byte binary for arrow
                    val_size_bytes = len(val)
                elif col_type.is_binary_type() or col_type.is_media_type() or col_type.is_string_type():
                    val_size_bytes = len(val)
                elif col_type.is_json_type():
                    if col_name not in json_val_size:
                        try:
                            val_size_bytes = pa.array([val]).nbytes
                        except (pa.lib.ArrowInvalid, pa.lib.ArrowTypeError):
                            # for mixed lists e.g. json including both lists and dicts, we fall back to json strings
                            val_size_bytes = len(str(val))
                        json_batch_size[col_name] = json_batch_size.get(col_name, 0) + val_size_bytes
                    else:
                        val_size_bytes = json_val_size[col_name]
                elif col_type.is_array_type():
                    val_size_bytes = val.nbytes
                elif col_type.is_int_type() or col_type.is_float_type():
                    val_size_bytes = 8
                elif col_type.is_bool_type():
                    val_size_bytes = 1
                elif col_type.is_date_type():
                    val_size_bytes = 4
                elif col_type.is_timestamp_type():
                    val = val.astimezone(datetime.timezone.utc)
                    val_size_bytes = 8
                else:
                    raise excs.RequestError(excs.ErrorCode.INVALID_TYPE, f'unknown type {col_type} for {col_name}')

                batch_columns[col_name].append(val)
                current_byte_estimate += val_size_bytes

            if current_byte_estimate > batch_size_bytes and num_batch_rows > 0:
                if arrow_schema is None:
                    # this is the first batch
                    json_val_size = {
                        col_name: json_batch_size[col_name] // num_batch_rows for col_name in json_batch_size
                    }
                create_arrow_schema()
                record_batch = _to_record_batch(batch_columns, arrow_schema, schema, schema_overrides)
                yield record_batch
                batch_columns = {k: [] for k in schema}
                current_byte_estimate = 0
                num_batch_rows = 0

    except excs.ExprEvalError as e:
        if on_expr_eval_err is not None:
            on_expr_eval_err(e)
        raise

    if num_batch_rows > 0:
        create_arrow_schema()
        record_batch = _to_record_batch(batch_columns, arrow_schema, schema, schema_overrides)
        yield record_batch


def find_null_fields(schema: pa.Schema) -> list[str]:
    """Return dotted paths of every `pa.null()`-typed field nested inside `schema`."""
    paths: list[str] = []

    def walk(arrow_type: pa.DataType, path: str) -> None:
        if pa.types.is_null(arrow_type):
            paths.append(path)
        elif pa.types.is_struct(arrow_type):
            for f in arrow_type:
                walk(f.type, f'{path}.{f.name}')
        elif (
            pa.types.is_list(arrow_type)
            or pa.types.is_large_list(arrow_type)
            or pa.types.is_fixed_size_list(arrow_type)
        ):
            walk(arrow_type.value_type, f'{path}[]')
        elif pa.types.is_map(arrow_type):
            walk(arrow_type.item_type, f'{path}{{}}')

    for field in schema:
        walk(field.type, field.name)
    return paths


def to_pydict(batch: pa.Table | pa.RecordBatch) -> dict[str, list | np.ndarray]:
    """Convert a RecordBatch to a dictionary of lists

    FixedShapeTensor columns are converted to numpy arrays with the correct shape.
    """
    out: dict[str, list | np.ndarray] = {}
    for k, name in enumerate(batch.schema.names):
        col = batch.column(k)
        if isinstance(col.type, pa.FixedShapeTensorType):
            # we want a list of ndarrays of the correct shape
            if isinstance(col, pa.ChunkedArray):
                col = col.combine_chunks()
            out[name] = list(cast(pa.FixedShapeTensorArray, col).to_numpy_ndarray())
        else:
            # for the rest, use pydict to preserve python types
            out[name] = col.to_pylist()

    return out


def iter_tuples(batch: pa.Table | pa.RecordBatch) -> Iterator[dict[str, Any]]:
    """Convert a RecordBatch to an iterator of dictionaries. also works with pa.Table and pa.RowGroup"""
    pydict = to_pydict(batch)
    assert len(pydict) > 0, 'empty record batch'
    for _, v in pydict.items():
        batch_size = len(v)
        break

    for i in range(batch_size):
        yield {col_name: values[i] for col_name, values in pydict.items()}


def _ar_val_to_pxt_val(val: Any, pxt_type: ts.ColumnType) -> Any:
    """Convert a value to insertable format"""
    if val is None:
        return None
    if pxt_type.is_float_type():
        return float(val)
    elif pxt_type.is_int_type():
        return int(val)
    elif pxt_type.is_bool_type():
        return bool(val)
    elif pxt_type.is_string_type():
        return str(val)
    elif pxt_type.is_uuid_type():
        if isinstance(val, uuid.UUID):
            return val
        if isinstance(val, bytes):
            return uuid.UUID(bytes=val)
        return uuid.UUID(val)
    elif pxt_type.is_binary_type():
        assert isinstance(val, bytes)
        return val
    elif pxt_type.is_date_type():
        if isinstance(val, str):
            return datetime.date.fromisoformat(val)
        if isinstance(val, datetime.date):
            return val
    elif pxt_type.is_timestamp_type():
        if isinstance(val, str):
            return datetime.datetime.fromisoformat(val)
        if isinstance(val, datetime.datetime):
            return val
    elif pxt_type.is_array_type():
        return pxt_type.create_literal(val)
    elif pxt_type.is_json_type():
        return val
    elif pxt_type.is_media_type():
        return val  # string paths/URLs or bytes passed through as-is
    raise ValueError(f'Unsupported type {pxt_type} for value {val}')


def iter_tuples2(
    batch: pa.Table | pa.RecordBatch, col_mapping: dict[str, str] | None, schema: dict[str, ts.ColumnType]
) -> Iterator[dict[str, Any]]:
    """Convert a RecordBatch to an iterator of dictionaries. also works with pa.Table and pa.RowGroup"""
    pydict = to_pydict(batch)
    assert len(pydict) > 0, 'empty record batch'
    for _, v in pydict.items():
        batch_size = len(v)
        break

    for i in range(batch_size):
        # Convert a row to insertable format
        yield {
            (pxt_name := col_mapping.get(col_name, col_name)): _ar_val_to_pxt_val(values[i], schema[pxt_name])
            for col_name, values in pydict.items()
        }
