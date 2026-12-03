from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Union
from uuid import UUID

import pandas as pd
import pydantic
from typing_extensions import TypeForm

import pixeltable as pxt
import pixeltable.metadata.schema as md_schema
from pixeltable import Query, catalog, exceptions as excs, exprs, func, telemetry, telemetry_schemas, type_system as ts
from pixeltable.catalog import DirEntry, TablePath
from pixeltable.catalog.globals import OnErrorParam, fold_identifier
from pixeltable.catalog.model.definition import bind_query_templates
from pixeltable.catalog.model.query import ModelQuery
from pixeltable.catalog.model.resolution import resolve_query_calls
from pixeltable.config import Config
from pixeltable.env import Env
from pixeltable.io.table_data_conduit import QueryTableDataConduit, RowDataTableDataConduit, TableDataConduit
from pixeltable.runtime import get_runtime
from pixeltable.types import ColumnSpec, DirContents, DirectoryNode, FunctionList, TableKind, TableNode, TreeNode
from pixeltable.utils.http import fetch_url

if TYPE_CHECKING:
    import datasets  # type: ignore[import-untyped]

    RowData = list[dict[str, Any]]
    TableDataSource = Union[
        str,
        os.PathLike,
        Path,  # OS paths, filenames, URLs
        Iterable[dict[str, Any]],  # dictionaries of values
        Iterable[pydantic.BaseModel],  # Pydantic model instances
        catalog.Table,  # Pixeltable Table
        Query,  # Pixeltable Query
        pd.DataFrame,  # pandas DataFrame
        datasets.Dataset,
        datasets.DatasetDict,  # Huggingface datasets
    ]

_logger = logging.getLogger(__name__)


def init(config_overrides: dict[str, Any] | None = None) -> None:
    """Initializes the Pixeltable environment.

    Settings come from the config file of the Pixeltable instance ($PIXELTABLE_HOME/config.toml), from
    environment variables, and from `config_overrides`.

    Args:
        config_overrides: Configuration settings for this process, keyed by `'<section>.<key>'`. A setting given
            here takes precedence over the environment and the config file, but a `db_<key>` field on the database's
            `[[pixeltable.database]]` entry takes precedence over it. Settings that apply to the instance as a whole,
            such as `pixeltable.file_cache_size_g`, cannot be given here.

    Examples:
        Supply an API key and a database name for this process:

        >>> pxt.init({'openai.api_key': 'sk-...', 'pixeltable.db': 'my_db'})
    """
    Config.init(config_overrides if config_overrides is not None else {})
    Env.get()


@telemetry.spanned('pixeltable.create_table', set_current=True)
def create_table(
    path: str,
    schema: Mapping[str, TypeForm | ColumnSpec | exprs.Expr] | None = None,
    *,
    source: TableDataSource | None = None,
    schema_source: catalog.Table | None = None,
    source_format: Literal['csv', 'excel', 'parquet', 'json'] | None = None,
    schema_overrides: dict[str, Any] | None = None,
    has_default_idxs: bool = False,
    on_error: Literal['abort', 'ignore'] = 'abort',
    primary_key: str | list[str] | None = None,
    comment: str | None = None,
    custom_metadata: Any = None,
    media_validation: Literal['on_read', 'on_write'] = 'on_write',
    if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
    extra_args: dict[str, Any] | None = None,  # Additional arguments to data source provider
    _is_data_versioned: bool = True,
) -> catalog.Table:
    """Create a new base table. Exactly one of `schema`, `source` or `schema_source` must be provided.

    If a `schema` is provided, then an empty table will be created with the specified schema.

    If a `source` is provided, then Pixeltable will attempt to infer a data source format and table schema from the
    contents of the specified data, and the data will be imported from the specified source into the new table. The
    source format and/or schema can be specified directly via the `source_format` and `schema_overrides` parameters.

    If `source` is a table, then the new table is a copy of the current version of that table, with its columns,
    computed columns, primary key, indexes and rows. The copy has no version history: its first version is 0, and
    [`Table.revert()`][pixeltable.Table.revert] cannot go back past version 0. A local table can be copied to the same
    database or to a hosted database. A hosted table can be copied only within its own database. The copy keeps the
    stored values of computed columns and embedding indexes and does not compute them again. The new table gets its own
    copies of the local media files of the source table. It also gets its own copies of the files that Pixeltable
    stored for the source table in a bucket, because dropping the source table deletes these files. Other media URLs
    stay as they are. To copy only the rows of a table, pass a query such as
    [`tbl.select()`][pixeltable.Table.select] as `source`.

    If `schema_source` is provided, then an empty table will be created with the columns, computed columns, primary
    key, indexes and settings of that table.

    A copy and a table created from `schema_source` take their comment, custom metadata, media validation and default
    indexes from the source table. The database of `path` must be able to load every UDF that the source table uses.
    To use your own UDFs in a hosted database, deploy them with `pxt db update` first.

    Args:
        path: Pixeltable path (qualified name) of the table, such as `'my_table'` or `'my_dir/my_subdir/my_table'`.
        schema: Schema for the new table, mapping column names to Pixeltable types. A bare type such as
            `pxt.Int` declares a non-nullable column; use `pxt.Int | None` to allow nulls.
        source: A data source (file, URL, Table, Query, or list of rows) to import from. A Table must be a local base
            table or a base table in the database of `path`. A Query must read from the database of `path`.
        schema_source: A base table that provides the schema of the new table. It must be a local table or a table in
            the database of `path`.
        source_format: Must be used in conjunction with a `source`.
            If specified, then the given format will be used to read the source data. (Otherwise,
            Pixeltable will attempt to infer the format from the source data.)
        schema_overrides: Must be used in conjunction with a `source`.
            If specified, then columns in `schema_overrides` will be given the specified types.
            (Pixeltable will attempt to infer the types of any columns not specified.)
        has_default_idxs: If `True`, creates a default B-tree index on each eligible column, including future
            columns. Defaults to `False`; see [`Table.add_btree_index()`][pixeltable.Table.add_btree_index] for column
            eligibility and for adding an index explicitly.
        on_error: Determines the behavior if an error occurs while evaluating a computed column or detecting an
            invalid media file (such as a corrupt image) for one of the inserted rows.

            - If `on_error='abort'`, then an exception will be raised and the rows will not be inserted.
            - If `on_error='ignore'`, then execution will continue and the rows will be inserted. Any cells
                with errors will have a `None` value for that cell, with information about the error stored in the
                corresponding `tbl.col_name.errortype` and `tbl.col_name.errormsg` fields.
        primary_key: An optional column name or list of column names to use as the primary key(s) of the
            table.
        comment: An optional comment; its meaning is user-defined.
        custom_metadata: Optional user-defined metadata to associate with the table. Must be a valid JSON-serializable
            object [str, int, float, bool, dict, list].
        media_validation: Media validation policy for the table.

            - `'on_read'`: validate media files at query time
            - `'on_write'`: validate media files during insert/update operations
        if_exists: Determines the behavior if a table already exists at the specified path location.

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return the existing table handle
            - `'replace'`: if the existing table has no views or snapshots, drop and replace it with a new one;
                raise an error if the existing table has views or snapshots
            - `'replace_force'`: drop the existing table and all its views and snapshots, and create a new one
        extra_args: Must be used in conjunction with a `source`. If specified, then additional arguments will be
            passed along to the source data provider.

    Returns:
        A handle to the newly created table, or to an already existing table at the path when `if_exists='ignore'`.
            Please note the schema of the existing table may not match the schema provided in the call.

    Raises:
        Error: if

            - the path is invalid, or
            - the path already exists and `if_exists='error'`, or
            - the path already exists and is not a table, or
            - an error occurs while attempting to create the table, or
            - an error occurs while attempting to import data from the source, or
            - the source table references local media files that no longer exist, or
            - the database of `path` cannot load a UDF that the source table uses.

    Examples:
        Create a table with an int and a string column:

        >>> tbl = pxt.create_table(
        ...     'my_table', schema={'col1': pxt.Int, 'col2': pxt.String}
        ... )

        Create a table from a select statement over an existing table `orig_table` (this will create a new table
        containing the exact contents of the query):

        >>> tbl1 = pxt.get_table('orig_table')
        ... tbl2 = pxt.create_table(
        ...     'new_table', tbl1.where(tbl1.col1 < 10).select(tbl1.col2)
        ... )

        Create a table if it does not already exist, otherwise get the existing table:

        >>> tbl = pxt.create_table(
        ...     'my_table',
        ...     schema={'col1': pxt.Int, 'col2': pxt.String},
        ...     if_exists='ignore',
        ... )

        Create a table with an int and a float column, and replace any existing table:

        >>> tbl = pxt.create_table(
        ...     'my_table',
        ...     schema={'col1': pxt.Int, 'col2': pxt.Float},
        ...     if_exists='replace',
        ... )

        Copy a table, with its computed columns, indexes and rows:

        >>> t = pxt.create_table('films_copy', source=pxt.get_table('films'))

        Copy a local table into a hosted database:

        >>> t = pxt.create_table(
        ...     'pxt://my-org:my-db/films', source=pxt.get_table('films')
        ... )

        Create a table from only the rows of another table:

        >>> t = pxt.create_table('films_rows', source=pxt.get_table('films').select())

        Create an empty table in a hosted database with the schema of a local table:

        >>> t = pxt.create_table(
        ...     'pxt://my-org:my-db/films', schema_source=pxt.get_table('films')
        ... )

        Create a table from a CSV file:

        >>> tbl = pxt.create_table('my_table', source='data.csv')

        Create a table with an auto-generated UUID primary key:

        >>> tbl = pxt.create_table(
        ...     'my_table',
        ...     schema={'id': pxt.functions.uuid.uuid4(), 'data': pxt.String},
        ...     primary_key=['id'],
        ... )
    """
    from pixeltable.io.schema import normalize_primary_key_parameter

    if sum(arg is not None for arg in (schema, source, schema_source)) != 1:
        raise excs.RequestError(
            excs.ErrorCode.MISSING_REQUIRED, 'Exactly one of `schema`, `source` or `schema_source` must be provided'
        )

    if schema is not None and (len(schema) == 0 or not isinstance(schema, dict)):
        raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, '`schema` must be a non-empty dictionary')

    path_obj = catalog.Path.parse(path)
    if_exists_ = catalog.IfExistsParam.validated(if_exists, 'if_exists')
    media_validation_ = catalog.MediaValidation.validated(media_validation, 'media_validation')
    primary_key: list[str] | None = normalize_primary_key_parameter(primary_key)

    telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(path=str(path_obj)))

    if isinstance(source, Query) and source._from_clause.catalog_uri != path_obj.catalog_uri:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'Cannot create {path!r} from a query of another database. To copy a table, pass the table as `source`.',
        )
    is_copy = isinstance(source, catalog.Table)
    # the table that provides the columns, indexes and settings of the new table
    src_tbl = source if is_copy else schema_source
    if src_tbl is not None:
        assert isinstance(src_tbl, catalog.Table)
        src_tbl_arg = 'source' if is_copy else 'schema_source'
        if not isinstance(src_tbl, (catalog.InsertableTable, catalog.InsertableTableProxy)):
            error_msg = f'`{src_tbl_arg}` must be a base table, not {src_tbl._display_str()}'
            if is_copy:
                error_msg += '. To copy only its rows, pass a query such as `tbl.select()` as `source`.'
            raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, error_msg)
        # a hosted table is copied by its own database, which cannot create a table in another database
        src_catalog_uri = src_tbl._tbl_path.catalog_uri
        if not src_catalog_uri.is_local and src_catalog_uri != path_obj.catalog_uri:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'`{src_tbl_arg}` must be a local table or a table of the database of {path!r}, not '
                f'{src_tbl._display_str()}',
            )
        # the new table takes its schema and settings from src_tbl, and the data import arguments do not apply
        is_arg_given = {
            'source_format': source_format is not None,
            'schema_overrides': schema_overrides is not None,
            'comment': comment is not None,
            'custom_metadata': custom_metadata is not None,
            'extra_args': extra_args is not None,
            'primary_key': bool(primary_key),
            'media_validation': media_validation_ != catalog.MediaValidation.ON_WRITE,
            'has_default_idxs': has_default_idxs,
            '_is_data_versioned': not _is_data_versioned,
        }
        given_args_str = ', '.join(f'`{name}`' for name, is_given in is_arg_given.items() if is_given)
        if given_args_str != '':
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'`{src_tbl_arg}` cannot be combined with {given_args_str}: the new table takes its schema and '
                f'settings from {src_tbl._display_str()}',
            )

    data_source: TableDataConduit | None = None
    if source is not None and not is_copy:
        data_source = TableDataConduit.create(source, source_format=source_format, extra_fields=extra_args)
        src_schema_overrides: dict[str, ts.ColumnType] = {}
        if schema_overrides is not None:
            for col_name, py_type in schema_overrides.items():
                try:
                    src_schema_overrides[col_name] = ts.ColumnType.normalize_type(py_type, allow_builtin_types=False)
                except excs.Error as e:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_TYPE, f'Invalid type for schema_overrides[{col_name!r}]: {e.message}'
                    ) from e
        data_source.src_schema_overrides = src_schema_overrides
        data_source.src_pk = primary_key
        data_source.infer_schema()
        schema = data_source.pxt_schema  # type: ignore[assignment]
        primary_key = data_source.pxt_pk
        is_direct_query = data_source.is_direct_query()
    else:
        is_direct_query = False

    if src_tbl is None and (len(schema) == 0 or not isinstance(schema, dict)):
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            'Unable to create a proper schema from supplied `source`. Please use appropriate `schema_overrides`.',
        )

    if comment is not None and not isinstance(comment, str):
        raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, '`comment` must be a string or None')
    elif comment == '':
        comment = None

    try:
        json.dumps(custom_metadata)
    except (TypeError, ValueError) as err:
        raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, '`custom_metadata` must be JSON-serializable') from err

    if src_tbl is not None:
        assert isinstance(src_tbl, (catalog.InsertableTable, catalog.InsertableTableProxy))
        tbl, was_created = src_tbl._copy(path_obj, with_rows=is_copy, if_exists=if_exists_)
    else:
        # canonicalize and validate the schema once, so that local and delegated catalogs receive the same mapping
        # and report the same errors
        schema = catalog.normalize_schema(schema)

        # apply the primary_key parameter to the schema
        for pk_col in primary_key or []:
            folded_pk_col = fold_identifier(pk_col)
            if folded_pk_col not in schema:
                raise excs.NotFoundError(
                    excs.ErrorCode.COLUMN_NOT_FOUND, f'Primary key column {pk_col!r} not found in table schema.'
                )
            schema[folded_pk_col] = {**schema[folded_pk_col], 'primary_key': True}

        tbl, was_created = (
            get_runtime()
            .get_catalog(path_obj)
            .create_table(
                path_obj,
                schema,
                if_exists=if_exists_,
                comment=comment,
                custom_metadata=custom_metadata,
                media_validation=media_validation_,
                has_default_idxs=has_default_idxs,
                is_data_versioned=_is_data_versioned,
            )
        )

    telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(tbl._id)))
    if was_created:
        _logger.info(f'Created table {tbl._name()!r}; id={tbl._id}')
        Env.get().console_logger.info(f'Created table {tbl._name()!r}.')
    else:
        Env.get().console_logger.info(f'Table {tbl._name()!r} already exists.')

    # TODO: combine data loading with table creation into a single transaction
    if was_created and data_source is not None:
        fail_on_exception = OnErrorParam.fail_on_exception(on_error)
        if isinstance(tbl, catalog.InsertableTable):
            if isinstance(data_source, QueryTableDataConduit):
                query = data_source.pxt_query
                with get_runtime().catalog.begin_data_write_xact(
                    read_tbl_keys=query.referenced_tbl_keys(), tvps=[tbl._tbl_version_path]
                ):
                    tbl._tbl_version.get().insert(None, query, fail_on_exception=fail_on_exception)
            elif not is_direct_query:
                tbl._insert_table_data_source(data_source=data_source, fail_on_exception=fail_on_exception)
        else:
            # Schema inference may have consumed a one-shot iterator/generator source; re-passing it would
            # insert nothing. Insert the rows the conduit already materialized instead. (A Query source is
            # re-runnable, and other source types aren't reached here, so passing source as-is is correct.)
            # Materialized rows are already parsed, so the source_format (e.g. 'json') must not be re-applied,
            # which would otherwise re-classify the row list as a file source.
            insert_source = data_source.raw_rows if isinstance(data_source, RowDataTableDataConduit) else source
            insert_format = None if isinstance(data_source, RowDataTableDataConduit) else source_format
            tbl.insert(
                insert_source,
                source_format=insert_format,
                schema_overrides=schema_overrides,
                on_error=on_error,
                **(extra_args or {}),
            )

    return tbl


def create_view(
    path: str,
    base: catalog.Table | Query,
    *,
    additional_columns: Mapping[str, TypeForm | ColumnSpec | exprs.Expr] | None = None,
    is_snapshot: bool = False,
    has_default_idxs: bool = False,
    iterator: func.GeneratingFunctionCall | None = None,
    comment: str | None = None,
    custom_metadata: Any = None,
    media_validation: Literal['on_read', 'on_write'] = 'on_write',
    if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
) -> catalog.Table | None:
    """Create a view of an existing table object (which itself can be a view or a snapshot or a base table).

    Args:
        path: A name for the view; can be either a simple name such as `my_view`, or a pathname such as
            `dir1/my_view`.
        base: [`Table`][pixeltable.Table] (i.e., table or view or snapshot) or [`Query`][pixeltable.Query] to
            base the view on.
        additional_columns: If specified, will add these columns to the view once it is created. The format
            of the `additional_columns` parameter is identical to the format of the `schema` parameter in
            [`create_table`][pixeltable.create_table].
        is_snapshot: Whether the view is a snapshot. Setting this to `True` is equivalent to calling
            [`create_snapshot`][pixeltable.create_snapshot].
        has_default_idxs: If `True`, creates a default B-tree index on each eligible column of the view (the base's
            columns are excluded). Cannot be `True` for snapshots. Defaults to `False`; see
            [`Table.add_btree_index()`][pixeltable.Table.add_btree_index] for column eligibility.
        iterator: The iterator to use for this view. If specified, then this view will be a one-to-many view of
            the base table.
        comment: Optional comment for the view.
        custom_metadata: Optional user-defined JSON metadata to associate with the view.
        media_validation: Media validation policy for the view.

            - `'on_read'`: validate media files at query time
            - `'on_write'`: validate media files during insert/update operations
        if_exists: Directive regarding how to handle if the path already exists.
            Must be one of the following:

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return the existing view handle
            - `'replace'`: if the existing view has no dependents, drop and replace it with a new one
            - `'replace_force'`: drop the existing view and all its dependents, and create a new one

    Returns:
        A handle to the [`Table`][pixeltable.Table] representing the newly created view. If the path already
            exists and `if_exists='ignore'`, returns a handle to the existing view. Please note the schema
            or the base of the existing view may not match those provided in the call.

    Raises:
        Error: if

            - the path is invalid, or
            - the path already exists and `if_exists='error'`, or
            - the path already exists and is not a view, or
            - an error occurs while attempting to create the view.

    Examples:
        Create a view `my_view` of an existing table `my_table`, filtering on rows where `col1` is greater than 10:

        >>> tbl = pxt.get_table('my_table')
        >>> view = pxt.create_view('my_view', tbl.where(tbl.col1 > 10))

        Create a view `my_view` of an existing table `my_table`, filtering on rows where `col1` is greater than 10,
        and if it not already exist. Otherwise, get the existing view named `my_view`:

        >>> tbl = pxt.get_table('my_table')
        >>> view = pxt.create_view(
        ...     'my_view', tbl.where(tbl.col1 > 10), if_exists='ignore'
        ... )

        Create a view `my_view` of an existing table `my_table`, filtering on rows where `col1` is greater than 100,
        and replace any existing view named `my_view`:

        >>> tbl = pxt.get_table('my_table')
        >>> view = pxt.create_view(
        ...     'my_view', tbl.where(tbl.col1 > 100), if_exists='replace_force'
        ... )
    """
    span_name = 'pixeltable.create_snapshot' if is_snapshot else 'pixeltable.create_view'
    with telemetry.span(span_name, set_current=True) as op_span:
        if is_snapshot and has_default_idxs is True:
            raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, 'Cannot create default indexes on a snapshot')
        tbl_path: TablePath
        select_list: list[tuple[exprs.Expr, str | None]] | None = None
        where: exprs.Expr | None = None
        if isinstance(base, catalog.Table):
            tbl_path = base._tbl_path
            sample_clause = None
        elif isinstance(base, Query):
            catalog.View.validate_view_query(base, is_snapshot=is_snapshot)
            tbl_path = base._from_clause.tbls[0]
            where = base.where_clause
            sample_clause = base.sample_clause
            select_list = base.select_list
        else:
            raise excs.RequestError(excs.ErrorCode.TYPE_MISMATCH, '`base` must be an instance of `Table` or `Query`')
        assert isinstance(base, (catalog.Table, Query))

        assert tbl_path.is_data_versioned(), 'TODO: implement for operational tables [PXT-1101]'

        path_obj = catalog.Path.parse(path)
        telemetry.add_attrs(op_span, **telemetry_schemas.OpAttrs(path=str(path_obj)))
        if tbl_path.catalog_uri != path_obj.catalog_uri:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'A view must be created in the same database as its base table {tbl_path.tbl_name()!r}.',
            )
        if_exists_ = catalog.IfExistsParam.validated(if_exists, 'if_exists')
        media_validation_ = catalog.MediaValidation.validated(media_validation, 'media_validation')

        additional_columns = catalog.normalize_schema(additional_columns or {})
        # additional columns should not be in the base table
        base_col_names = {col_md.name for col_md in tbl_path.column_md()}
        shadowed = next((name for name in additional_columns if name in base_col_names), None)
        if shadowed is not None:
            raise excs.AlreadyExistsError(
                excs.ErrorCode.COLUMN_ALREADY_EXISTS,
                f'Column {shadowed!r} already exists in the base table {tbl_path.tbl_name()!r}.',
            )

        if iterator is not None and not isinstance(iterator, func.GeneratingFunctionCall):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION, 'The specified `iterator` is not a valid Pixeltable iterator'
            )

        if comment is not None and not isinstance(comment, str):
            raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, '`comment` must be a string or None')
        elif comment == '':
            comment = None

        try:
            json.dumps(custom_metadata)
        except (TypeError, ValueError) as err:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT, '`custom_metadata` must be JSON-serializable'
            ) from err

        view, was_created = (
            get_runtime()
            .get_catalog(path_obj)
            .create_view(
                path_obj,
                tbl_path,
                select_list=select_list,
                where=where,
                sample_clause=sample_clause,
                additional_columns=additional_columns,
                is_snapshot=is_snapshot,
                has_default_idxs=has_default_idxs,
                iterator=iterator,
                comment=comment,
                custom_metadata=custom_metadata,
                media_validation=media_validation_,
                if_exists=if_exists_,
            )
        )

        telemetry.add_attrs(op_span, **telemetry_schemas.OpAttrs(table_id=str(view._id)))
        if was_created:
            _logger.info(f'Created {view._display_str()}, id={view._id}')
            Env.get().console_logger.info(f'Created {view._display_str()}.')
        else:
            d = view._display_str()
            Env.get().console_logger.info(f'{d[0].upper()}{d[1:]} already exists.')

        return view


def create_snapshot(
    path_str: str,
    base: catalog.Table | Query,
    *,
    additional_columns: Mapping[str, TypeForm | ColumnSpec | exprs.Expr] | None = None,
    iterator: func.GeneratingFunctionCall | None = None,
    comment: str | None = None,
    custom_metadata: Any = None,
    media_validation: Literal['on_read', 'on_write'] = 'on_write',
    if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
) -> catalog.Table | None:
    """Create a snapshot of an existing table object (which itself can be a view or a snapshot or a base table).

    Args:
        path_str: A name for the snapshot; can be either a simple name such as `my_snapshot`, or a pathname such as
            `dir1/my_snapshot`.
        base: [`Table`][pixeltable.Table] (i.e., table or view or snapshot) or [`Query`][pixeltable.Query] to
            base the snapshot on.
        additional_columns: If specified, will add these columns to the snapshot once it is created. The format
            of the `additional_columns` parameter is identical to the format of the `schema` parameter in
            [`create_table`][pixeltable.create_table].
        iterator: The iterator to use for this snapshot. If specified, then this snapshot will be a one-to-many view of
            the base table.
        comment: Optional comment for the snapshot.
        custom_metadata: Optional user-defined JSON metadata to associate with the snapshot.
        media_validation: Media validation policy for the snapshot.

            - `'on_read'`: validate media files at query time
            - `'on_write'`: validate media files during insert/update operations
        if_exists: Directive regarding how to handle if the path already exists.
            Must be one of the following:

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return the existing snapshot handle
            - `'replace'`: if the existing snapshot has no dependents, drop and replace it with a new one
            - `'replace_force'`: drop the existing snapshot and all its dependents, and create a new one

    Returns:
        A handle to the [`Table`][pixeltable.Table] representing the newly created snapshot.
            Please note the schema or base of the existing snapshot may not match those provided in the call.

    Raises:
        Error: if

            - the path is invalid, or
            - the path already exists and `if_exists='error'`, or
            - the path already exists and is not a snapshot, or
            - an error occurs while attempting to create the snapshot.

    Examples:
        Create a snapshot `my_snapshot` of a table `my_table`:

        >>> tbl = pxt.get_table('my_table')
        >>> snapshot = pxt.create_snapshot('my_snapshot', tbl)

        Create a snapshot `my_snapshot` of a view `my_view` with additional int column `col3`,
        if `my_snapshot` does not already exist:

        >>> view = pxt.get_table('my_view')
        >>> snapshot = pxt.create_snapshot(
        ...     'my_snapshot',
        ...     view,
        ...     additional_columns={'col3': pxt.Int},
        ...     if_exists='ignore',
        ... )

        Create a snapshot `my_snapshot` on a table `my_table`, and replace any existing snapshot named `my_snapshot`:

        >>> tbl = pxt.get_table('my_table')
        >>> snapshot = pxt.create_snapshot(
        ...     'my_snapshot', tbl, if_exists='replace_force'
        ... )
    """
    return create_view(
        path_str,
        base,
        additional_columns=additional_columns,
        iterator=iterator,
        is_snapshot=True,
        comment=comment,
        custom_metadata=custom_metadata,
        media_validation=media_validation,
        if_exists=if_exists,
    )


@telemetry.spanned('pixeltable.get_table', set_current=True)
def get_table(path: str, if_not_exists: Literal['error', 'ignore'] = 'error') -> catalog.Table | None:
    """Get a handle to an existing table, view, or snapshot.

    Args:
        path: Path to the table.
        if_not_exists: Directive regarding how to handle if the path does not exist.
            Must be one of the following:

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return `None`

    Returns:
        A handle to the [`Table`][pixeltable.Table].

    Raises:
        Error: If the path does not exist or does not designate a table object.

    Examples:
        Get handle for a table in the top-level directory:

        >>> tbl = pxt.get_table('my_table')

        For a table in a subdirectory:

        >>> tbl = pxt.get_table('subdir/my_table')

        Handles to views and snapshots are retrieved in the same way:

        >>> tbl = pxt.get_table('my_snapshot')

        Get a handle to a specific version of a table:

        >>> tbl = pxt.get_table('my_table:722')
    """
    if_not_exists_ = catalog.IfNotExistsParam.validated(if_not_exists, 'if_not_exists')
    path_obj = catalog.Path.parse(path, allow_versioned_path=True)
    telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(path=str(path_obj)))
    tbl = get_runtime().get_catalog(path_obj).get_table(path_obj, if_not_exists_)
    return tbl


@telemetry.spanned('pixeltable.move', set_current=True)
def move(
    path: str,
    new_path: str,
    *,
    if_exists: Literal['error', 'ignore'] = 'error',
    if_not_exists: Literal['error', 'ignore'] = 'error',
) -> None:
    """Move a schema object to a new directory and/or rename a schema object.

    Args:
        path: absolute path to the existing schema object.
        new_path: absolute new path for the schema object.
        if_exists: Directive regarding how to handle if a schema object already exists at the new path.
            Must be one of the following:

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return
        if_not_exists: Directive regarding how to handle if the source path does not exist.
            Must be one of the following:

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return

    Raises:
        Error: If path does not exist or new_path already exists.

    Examples:
        Move a table to a different directory:

        >>> pxt.move('dir1/my_table', 'dir2/my_table')

        Rename a table:

        >>> pxt.move('dir1/my_table', 'dir1/new_name')
    """
    if_exists_ = catalog.IfExistsParam.validated(if_exists, 'if_exists')
    if if_exists_ not in (catalog.IfExistsParam.ERROR, catalog.IfExistsParam.IGNORE):
        raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, "`if_exists` must be one of 'error' or 'ignore'")
    if_not_exists_ = catalog.IfNotExistsParam.validated(if_not_exists, 'if_not_exists')
    path_obj, new_path_obj = catalog.Path.parse(path), catalog.Path.parse(new_path)
    if path_obj == new_path_obj:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION, 'move(): source and destination cannot be identical'
        )
    telemetry.add_attrs(
        telemetry.func_span(), **telemetry_schemas.OpAttrs(path=str(path_obj), new_path=str(new_path_obj))
    )
    if path_obj.catalog_uri != new_path_obj.catalog_uri:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'move(): source and destination must be in the same catalog ({path!r} -> {new_path!r})',
        )
    if path_obj.is_ancestor(new_path_obj):
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION, f'move(): cannot move {path!r} into its own subdirectory'
        )
    get_runtime().get_catalog(path_obj).move(path_obj, new_path_obj, if_exists_, if_not_exists_)


@telemetry.spanned('pixeltable.drop_table', set_current=True)
def drop_table(
    table: str | catalog.Table, force: bool = False, if_not_exists: Literal['error', 'ignore'] = 'error'
) -> None:
    """Drop a table, view, or snapshot.

    Args:
        table: Fully qualified name or table handle of the table to be dropped.
        force: If `True`, will also drop all views and sub-views of this table.
        if_not_exists: Directive regarding how to handle if the path does not exist.
            Must be one of the following:

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return

    Raises:
        Error: if the qualified name

            - is invalid, or
            - does not exist and `if_not_exists='error'`, or
            - does not designate a table object, or
            - designates a table object but has dependents and `force=False`.

    Examples:
        Drop a table by its fully qualified name:
        >>> pxt.drop_table('subdir/my_table')

        Drop a table by its handle:
        >>> t = pxt.get_table('subdir/my_table')
        ... pxt.drop_table(t)

        Drop a table if it exists, otherwise do nothing:
        >>> pxt.drop_table('subdir/my_table', if_not_exists='ignore')

        Drop a table and all its dependents:
        >>> pxt.drop_table('subdir/my_table', force=True)
    """
    path_obj: catalog.Path
    if isinstance(table, catalog.Table):
        # resolve the handle's current path (and release its read lock) before drop_table acquires X-locks
        # in the correct order (first the containing directory, then the table)
        path_obj = table._path()
    else:
        assert isinstance(table, str)
        path_obj = catalog.Path.parse(table)

    if_not_exists_ = catalog.IfNotExistsParam.validated(if_not_exists, 'if_not_exists')
    telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(path=str(path_obj)))
    get_runtime().get_catalog(path_obj).drop_table(path_obj, force=force, if_not_exists=if_not_exists_)


def get_dir_contents(dir_path: str = '', recursive: bool = True) -> 'DirContents':
    """Get the contents of a Pixeltable directory.

    Args:
        dir_path: Path to the directory. Defaults to the root directory.
        recursive: If `False`, returns only those tables and directories that are directly contained in specified
            directory; if `True`, returns all tables and directories that are descendants of the specified directory,
            recursively.

    Returns:
        A [`DirContents`][pixeltable.DirContents] object representing the contents of the specified directory.

    Raises:
        Error: If the path does not exist or does not designate a directory.

    Examples:
        Get contents of top-level directory:

        >>> pxt.get_dir_contents()

        Get contents of 'dir1':

        >>> pxt.get_dir_contents('dir1')
    """
    path_obj = catalog.Path.parse(dir_path, allow_empty_path=True)
    catalog_entries = get_runtime().get_catalog(path_obj).get_dir_contents(path_obj, recursive=recursive)
    dirs: list[str] = []
    tables: list[str] = []
    _assemble_dir_contents(dir_path, catalog_entries, dirs, tables)
    dirs.sort()
    tables.sort()
    return DirContents(dirs=dirs, tables=tables)


def _assemble_dir_contents(
    dir_path: str, catalog_entries: dict[str, DirEntry], dirs: list[str], tables: list[str]
) -> None:
    for name, entry in catalog_entries.items():
        if name.startswith('_'):
            continue  # Skip system paths
        path = f'{dir_path}/{name}' if len(dir_path) > 0 else name
        if entry.dir is not None:
            dirs.append(path)
            if entry.dir_entries is not None:
                _assemble_dir_contents(path, entry.dir_entries, dirs, tables)
        else:
            assert entry.table is not None
            assert not entry.dir_entries
            tables.append(path)


def get_dir_tree(path: str = '') -> list['TreeNode']:
    """Get a tree representation of the Pixeltable directory structure.

    Args:
        path: Path to the directory to start from. Defaults to the root directory.

    Returns:
        A list of [`TreeNode`][pixeltable.TreeNode] dicts. Each node is either a `DirectoryNode` or a `TableNode`.
    """
    path_obj = catalog.Path.parse(path, allow_empty_path=True)
    catalog_entries = (
        get_runtime().get_catalog(path_obj).get_dir_contents(path_obj, recursive=True, with_error_counts=True)
    )
    path_by_id: dict[UUID, str] = {}
    _create_path_map('', catalog_entries, path_by_id)
    return _get_subtree('', catalog_entries, path_by_id)


def _create_path_map(dir_path: str, catalog_entries: dict[str, DirEntry], path_map: dict[UUID, str]) -> None:
    """Populate path_map (table id -> table path) for every table reachable from catalog_entries."""
    for name, entry in catalog_entries.items():
        if name.startswith('_'):
            continue
        path = f'{dir_path}/{name}' if len(dir_path) > 0 else name
        if entry.dir is not None:
            _create_path_map(path, entry.dir_entries or {}, path_map)
        else:
            assert entry.table is not None
            path_map[entry.table.id] = path


def _get_subtree(dir_path: str, catalog_entries: dict[str, DirEntry], path_by_id: dict[UUID, str]) -> list['TreeNode']:
    nodes: list[TreeNode] = []
    for name, entry in sorted(catalog_entries.items()):
        if name.startswith('_'):
            continue  # Skip system paths
        path = f'{dir_path}/{name}' if len(dir_path) > 0 else name

        if entry.dir is not None:
            nodes.append(
                DirectoryNode(
                    name=name,
                    path=path,
                    kind='directory',
                    entries=_get_subtree(path, entry.dir_entries or {}, path_by_id),
                )
            )

        else:
            assert entry.table is not None
            tbl_md = entry.table.md
            view_md = tbl_md.get('view_md')
            current_version = tbl_md.get('current_version')
            kind: TableKind
            version: int | None
            if view_md is not None and view_md.get('is_snapshot'):
                kind = 'snapshot'
                version = None
            elif view_md is not None:
                kind = 'view'
                version = current_version
            else:
                kind = 'table'
                version = current_version

            base: str | None = None
            if view_md is not None:
                base_versions = view_md['base_versions']
                assert len(base_versions) > 0
                base_id = UUID(base_versions[0][0])
                base_path = path_by_id.get(base_id)
                base_version = base_versions[0][1]
                if base_path is not None:
                    base = f'{base_path}:{base_version}' if base_version is not None else base_path

            assert entry.table_error_count is not None
            nodes.append(
                TableNode(
                    name=name, path=path, kind=kind, version=version, error_count=entry.table_error_count, base=base
                )
            )

    return nodes


def list_tables(dir_path: str = '', recursive: bool = True) -> list[str]:
    """List the [`Table`][pixeltable.Table]s in a directory.

    Args:
        dir_path: Path to the directory. Defaults to the root directory.
        recursive: If `False`, returns only those tables that are directly contained in specified directory; if
            `True`, returns all tables that are descendants of the specified directory, recursively.

    Returns:
        A list of [`Table`][pixeltable.Table] paths.

    Raises:
        Error: If the path does not exist or does not designate a directory.

    Examples:
        List tables in top-level directory:

        >>> pxt.list_tables()

        List tables in 'dir1':

        >>> pxt.list_tables('dir1')
    """
    path_obj = catalog.Path.parse(dir_path, allow_empty_path=True)
    contents = get_runtime().get_catalog(path_obj).get_dir_contents(path_obj, recursive=recursive)
    return [str(p) for p in _extract_paths(contents, parent=path_obj, entry_type=catalog.Table)]


@telemetry.spanned('pixeltable.create_dir', set_current=True)
def create_dir(
    path: str, *, if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error', parents: bool = False
) -> catalog.Dir | None:
    """Create a directory.

    Args:
        path: Path to the directory.
        if_exists: Directive regarding how to handle if the path already exists.
            Must be one of the following:

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return the existing directory handle
            - `'replace'`: if the existing directory is empty, drop it and create a new one
            - `'replace_force'`: drop the existing directory and all its children, and create a new one
        parents: Create missing parent directories.

    Returns:
        A handle to the newly created directory, or to an already existing directory at the path when
            `if_exists='ignore'`. Please note the existing directory may not be empty.

    Raises:
        Error: If

            - the path is invalid, or
            - the path already exists and `if_exists='error'`, or
            - the path already exists and is not a directory, or
            - an error occurs while attempting to create the directory.

    Examples:
        >>> pxt.create_dir('my_dir')

        Create a subdirectory:

        >>> pxt.create_dir('my_dir/sub_dir')

        Create a subdirectory only if it does not already exist, otherwise do nothing:

        >>> pxt.create_dir('my_dir/sub_dir', if_exists='ignore')

        Create a directory and replace if it already exists:

        >>> pxt.create_dir('my_dir', if_exists='replace_force')

        Create a subdirectory along with its ancestors:

        >>> pxt.create_dir('parent1/parent2/sub_dir', parents=True)
    """
    path_obj = catalog.Path.parse(path)
    if_exists_ = catalog.IfExistsParam.validated(if_exists, 'if_exists')
    telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(path=str(path_obj)))
    return get_runtime().get_catalog(path_obj).create_dir(path_obj, if_exists=if_exists_, parents=parents)


@telemetry.spanned('pixeltable.drop_dir', set_current=True)
def drop_dir(path: str, force: bool = False, if_not_exists: Literal['error', 'ignore'] = 'error') -> None:
    """Remove a directory.

    Args:
        path: Name or path of the directory.
        force: If `True`, will also drop all tables and subdirectories of this directory, recursively, along
            with any views or snapshots that depend on any of the dropped tables.
        if_not_exists: Directive regarding how to handle if the path does not exist.
            Must be one of the following:

            - `'error'`: raise an error
            - `'ignore'`: do nothing and return

    Raises:
        Error: If the path

            - is invalid, or
            - does not exist and `if_not_exists='error'`, or
            - is not designate a directory, or
            - is a direcotory but is not empty and `force=False`.

    Examples:
        Remove a directory, if it exists and is empty:
        >>> pxt.drop_dir('my_dir')

        Remove a subdirectory:

        >>> pxt.drop_dir('my_dir/sub_dir')

        Remove an existing directory if it is empty, but do nothing if it does not exist:

        >>> pxt.drop_dir('my_dir/sub_dir', if_not_exists='ignore')

        Remove an existing directory and all its contents:

        >>> pxt.drop_dir('my_dir', force=True)
    """
    path_obj = catalog.Path.parse(path)  # validate format
    if_not_exists_ = catalog.IfNotExistsParam.validated(if_not_exists, 'if_not_exists')
    telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(path=str(path_obj)))
    get_runtime().get_catalog(path_obj).drop_dir(path_obj, if_not_exists=if_not_exists_, force=force)


def ls(path: str = '') -> pd.DataFrame:
    """
    List the contents of a Pixeltable directory.

    This function returns a Pandas DataFrame representing a human-readable listing of the specified directory,
    including various attributes such as version and base table, as appropriate.

    To get a programmatic list of the directory's contents, use [get_dir_contents()][pixeltable.get_dir_contents]
    instead.
    """
    path_obj = catalog.Path.parse(path, allow_empty_path=True)
    dir_entries = get_runtime().get_catalog(path_obj).get_dir_contents(path_obj, with_base_paths=True)
    rows: list[list[str]] = []
    for name, entry in dir_entries.items():
        if entry.dir is not None:
            rows.append([name, 'dir', '', ''])
            continue
        assert entry.table is not None
        tbl_md = md_schema.md_from_dict(md_schema.TableMd, entry.table.md)
        if tbl_md.view_md is None:
            kind = 'table'
        elif tbl_md.view_md.is_snapshot:
            kind = 'snapshot'
        else:
            kind = 'view'
        version = '' if kind == 'snapshot' else str(tbl_md.current_version)
        base = '' if entry.base_path is None else str(entry.base_path)
        rows.append([name, kind, version, base])

    rows = sorted(rows, key=lambda x: x[0])
    df = pd.DataFrame(
        {
            'Name': [row[0] for row in rows],
            'Kind': [row[1] for row in rows],
            'Version': [row[2] for row in rows],
            'Base': [row[3] for row in rows],
        },
        index=([''] * len(rows)),
    )
    return df


def _extract_paths(
    dir_entries: dict[str, DirEntry], parent: catalog.Path, entry_type: type[catalog.SchemaObject] | None = None
) -> list[catalog.Path]:
    """Convert nested dir_entries structure to a flattened list of paths."""
    matches: list[str]
    if entry_type is None:
        matches = list(dir_entries.keys())
    elif entry_type is catalog.Dir:
        matches = [name for name, entry in dir_entries.items() if entry.dir is not None]
    else:
        matches = [name for name, entry in dir_entries.items() if entry.table is not None]

    # Filter out system paths
    matches = [name for name in matches if catalog.is_valid_identifier(name, allow_hyphens=True)]
    result = [parent.append(name) for name in matches]

    for name, entry in dir_entries.items():
        if len(entry.dir_entries) > 0 and catalog.is_valid_identifier(name, allow_hyphens=True):
            result.extend(_extract_paths(entry.dir_entries, parent=parent.append(name), entry_type=entry_type))
    return result


def list_dirs(path: str = '', recursive: bool = True) -> list[str]:
    """List the directories in a directory.

    Args:
        path: Name or path of the directory.
        recursive: If `True`, lists all descendants of this directory recursively.

    Returns:
        List of directory paths.

    Raises:
        Error: If `path_str` does not exist or does not designate a directory.

    Examples:
        >>> cl.list_dirs('my_dir', recursive=True)
        ['my_dir', 'my_dir/sub_dir1']
    """
    path_obj = catalog.Path.parse(path, allow_empty_path=True)  # validate format
    cat = get_runtime().get_catalog(path_obj)
    contents = cat.get_dir_contents(path_obj, recursive=recursive)
    return [str(p) for p in _extract_paths(contents, parent=path_obj, entry_type=catalog.Dir)]


def list_functions(
    module: str | None = None,
    *,
    on: TypeForm | None = None,
    search: str | None = None,
    kind: pxt.FunctionKind | None = None,
) -> pxt.FunctionList:
    """List the functions, aggregates and iterators of Pixeltable or of a module, with their signatures.

    Printed, the result shows one function per line, with how to call it and the first paragraph of its
    docstring. In a notebook, it renders as a table.

    Args:
        module: A submodule of `pixeltable.functions`, such as `'video'` or `'openai'`, or the import path of any
            module, such as the module of an application. Defaults to all of `pixeltable.functions`.
        on: List the methods and properties of expressions of this type, such as `pxt.Json` or `pxt.Timestamp`.
        search: List only the functions whose path or docstring contains this text, ignoring case.
        kind: List only the functions of this kind.

    Returns:
        A list of [`FunctionMetadata`][pixeltable.FunctionMetadata] records, sorted by path.

    Examples:
        The methods and properties of timestamp expressions:

        >>> pxt.list_functions(on=pxt.Timestamp)

        The functions for object detection:

        >>> pxt.list_functions(search='detect')

        The iterators of `pixeltable.functions.video`, with their output columns:

        >>> pxt.list_functions('video', kind='iterator')
    """
    on_type = None if on is None else ts.ColumnType.normalize_type(on)
    entries = func.FunctionRegistry.get().list_functions(module, on_type, search, kind)
    return FunctionList(fn.info(path) for path, fn in entries)


def eval_udf(fn: pxt.Function, /, *args: Any, **kwargs: Any) -> Any:
    """Evaluate a UDF on Python values and return its result, without a table.

    The arguments and the result are Python values, as a UDF body sees them: an image is a `PIL.Image.Image`, and
    a video, audio or document is a local file path. A media argument can also be a file path or URL, unless the
    argument's type differs between the UDF's signatures, as for the first argument of
    [`huggingface.clip()`][pixeltable.functions.huggingface.clip]. As in a computed column, the UDF's signature
    validates the arguments, and a `None` argument for a non-nullable parameter skips the call and returns `None`.

    A query function declared over a model reads the model's table once the model is bound, by `create_all()` or
    `bind_all()`.

    Args:
        fn: The UDF or query function to evaluate. An aggregate function needs rows and an iterator produces them,
            so neither can be evaluated this way.
        args: The positional arguments.
        kwargs: The keyword arguments.

    Returns:
        The UDF's result.

    Examples:
        Try a prompt with a provider UDF:

        >>> reply = pxt.eval_udf(
        ...     pxtf.openai.chat_completions,
        ...     messages=[{'role': 'user', 'content': 'Say hello'}],
        ...     model='gpt-4o-mini',
        ... )

        Rotate an image:

        >>> img = PIL.Image.open('photo.jpg')
        >>> rotated = pxt.eval_udf(pxtf.image.rotate, img, 90)
    """
    if isinstance(fn, func.GeneratingFunction):
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'eval_udf(): {fn.name}() is an iterator, which produces rows; use it in create_view()',
        )
    if not isinstance(fn, func.Function):
        raise excs.RequestError(
            excs.ErrorCode.INVALID_ARGUMENT, f'eval_udf(): expected a UDF, got `{type(fn).__name__}`'
        )
    if isinstance(fn, func.AggregateFunction):
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'eval_udf(): {fn.name}() is an aggregate function, which needs rows; use it in a query',
        )
    args, kwargs = _local_media_args(fn, args, kwargs)
    call: exprs.Expr = fn(*args, **kwargs)
    if len(list(call.subexprs(exprs.ColumnRef))) > 0:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_ARGUMENT, 'eval_udf(): the arguments must be Python values, not columns'
        )
    if isinstance(fn, func.QueryTemplateFunction) and isinstance(fn.template_query, ModelQuery):
        model_cls = fn.template_query.model_cls
        catalog_dir = model_cls._catalog_dir
        if catalog_dir is None:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'eval_udf(): {fn.name}() is declared over the model `{model_cls.__name__}`, which is not bound to '
                'a table; call `bind_all()` on its TableModel base first',
            )
        # bind_query_templates() leaves the column names unresolved
        call = resolve_query_calls(bind_query_templates(call, catalog_dir))
    return call.eval_without_row()


def _local_media_args(
    fn: pxt.Function, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Replace each file path or URL for a media parameter of fn with a literal of that media type, downloading a URL
    first. The parameter must have the same media type in every signature of fn that accepts the call: a path as the
    first argument of clip() could be a text or an image, so it stays a string."""
    signatures: list[func.Signature] = []
    for sig in fn.signatures:
        try:
            sig.py_signature.bind(*args, **kwargs)
        except TypeError:
            continue
        signatures.append(sig)
    if len(signatures) == 0:
        # the call itself reports the mismatch
        return args, kwargs
    new_args, new_kwargs = list(args), dict(kwargs)
    arg_vals: list[tuple[int | str, Any]] = [*enumerate(args), *kwargs.items()]
    for arg, val in arg_vals:
        if not isinstance(val, str):
            continue
        col_types = [sig.arg_type(arg) for sig in signatures]
        col_type = col_types[0]
        if col_type is None or not col_type.is_media_type() or any(t != col_type for t in col_types):
            continue
        literal = exprs.Literal(str(fetch_url(val, allow_local_file=True)), col_type=col_type)
        if isinstance(arg, int):
            new_args[arg] = literal
        else:
            new_kwargs[arg] = literal
    return tuple(new_args), new_kwargs


def tools(*args: func.Function | func.tools.Tool) -> func.tools.Tools:
    """
    Specifies a collection of UDFs to be used as LLM tools. Pixeltable allows any UDF to be used as an input into an
    LLM tool-calling API. To use one or more UDFs as tools, wrap them in a `pxt.tools` call and pass the return value
    to an LLM API.

    The UDFs can be specified directly or wrapped inside a [pxt.tool()][pixeltable.tool] invocation. If a UDF is
    specified directly, the tool name will be the (unqualified) UDF name, and the tool description will consist of the
    entire contents of the UDF docstring. If a UDF is wrapped in a `pxt.tool()` invocation, then the name and/or
    description may be customized.

    Args:
        args: The UDFs to use as tools.

    Returns:
        A `Tools` instance that can be passed to an LLM tool-calling API or invoked to generate tool results.

    Examples:
        Create a tools instance with a single UDF:

        >>> tools = pxt.tools(stock_price)

        Create a tools instance with several UDFs:

        >>> tools = pxt.tools(stock_price, weather_quote)

        Create a tools instance, some of whose UDFs have customized metadata:

        >>> tools = pxt.tools(
        ...     stock_price,
        ...     pxt.tool(
        ...         weather_quote,
        ...         description='Returns information about the weather in a particular location.',
        ...     ),
        ...     pxt.tool(traffic_quote, name='traffic_conditions'),
        ... )
    """
    return func.tools.Tools(tools=[arg if isinstance(arg, func.tools.Tool) else tool(arg) for arg in args])


def tool(fn: func.Function, name: str | None = None, description: str | None = None) -> func.tools.Tool:
    """
    Specifies a Pixeltable UDF to be used as an LLM tool with customizable metadata. See the documentation for
    [pxt.tools()][pixeltable.tools] for more details.

    Args:
        fn: The UDF to use as a tool.
        name: The name of the tool. If not specified, then the unqualified name of the UDF will be used by default.
        description: The description of the tool. If not specified, then the entire contents of the UDF docstring
            will be used by default.

    Returns:
        A `Tool` instance that can be passed to an LLM tool-calling API.
    """
    if isinstance(fn, func.AggregateFunction):
        raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, 'Aggregator UDFs cannot be used as tools')

    return func.tools.Tool(fn=fn, name=name, description=description)


def array(elements: Iterable) -> exprs.Expr:
    return exprs.Expr.from_array(elements)


def home() -> Path:
    """Get the path to the user's home directory in Pixeltable.

    Returns:
        The path to the user's home directory.
    """
    return Config.get().home
