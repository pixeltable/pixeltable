from __future__ import annotations

import dataclasses
import enum
import itertools
from keyword import iskeyword
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple, TypeVar, cast

from typing_extensions import TypeForm

import pixeltable.exceptions as excs
import pixeltable.type_system as ts
from pixeltable.metadata import schema
from pixeltable.types import ColumnSpec

if TYPE_CHECKING:
    from pixeltable import exprs, index
    from pixeltable.api import TableDataSource

    from .column import Column
    from .path import Path
    from .table_path import TablePath
    from .types import ColumnVersionMd

_T = TypeVar('_T')

# closing line of an error raised while update_all() applies its changes, phrased for the Python API
PY_RERUN_HINT = 'Re-run `update_all()`.'

COLUMN_SPEC_HINT = (
    'Specify a column as a type, an expression, or a dict with a `type` or `value` key; write a type without '
    'parentheses, such as `pxt.String`. `pxt.Column()` applies only in a `TableModel` class.'
)

AGGREGATE_IN_COLUMN_HINT = 'To aggregate over other rows, call a `@pxt.query` function in the column.'

NULLABLE_HINT = 'Pass a value, or declare the column nullable, as in `pxt.String | None`.'


DROPPED_COLUMN_HINT = "Build the expression or query again from the table's current columns."


def unbound_column_hint(expr: exprs.Expr, tbls: list[TablePath]) -> str | None:
    """Return a hint for the first column of expr that is missing from its table in tbls or is from another version
    of it. Return None if the unbound columns of expr belong to other tables."""
    for col_md in expr.unbound_columns(tbls):
        if col_md.name is None:
            continue
        if any(tbl.has_column(col_md.qcolid) for tbl in tbls):
            return (
                f'Column {col_md.name!r} is from a different version of the table, such as a snapshot. Use the column '
                f'of the table object in this call, as in `t.{col_md.name}`.'
            )
        if any(tbl.find_tbl_version(col_md.qcolid.tbl_id) is not None for tbl in tbls):
            return (
                f'Column {col_md.name!r} is not in the table at this version, for example because `drop_column()` '
                "removed it. Build the expression from the table's current columns."
            )
    return None


COLUMN_NAME_HINT = 'A column name starts with a letter and contains only ASCII letters, digits and underscores.'

# name of the position column in a component view
_POS_COLUMN_NAME = 'pos'
_ROWID_COLUMN_NAME = '_rowid'

# Set of symbols that are predefined in the `InsertableTable` class (and are therefore not allowed as column names).
# This will be populated lazily to avoid circular imports.
_PREDEF_SYMBOLS: set[str] | None = None


@dataclasses.dataclass
class DirEntry:
    dir: schema.Dir | None
    dir_entries: dict[str, DirEntry]
    table: schema.Table | None

    # Only populated for table entries when get_dir_contents() was called with with_error_counts=True;
    # None otherwise (including for directory entries).
    table_error_count: int | None = None

    # Set for views and snapshots by get_dir_contents(with_base_paths=True)
    base_path: Path | None = None


class IndexSpec(NamedTuple):
    """
    A defined spec names its column; a resolved one identifies it. A column of the table being created is
    identified by the Column instance the builder assigns an id to; one that already exists, in this table or a
    base, by its metadata.

    TODO: make this generic in the column type, so that a defined spec is an IndexSpec[str] and a
    resolved one an IndexSpec[Column].
    """

    indexed_column: 'str | Column | ColumnVersionMd'
    idx_name: str | None  # None for an unnamed index
    idx: index.IndexBase


class MediaValidation(enum.Enum):
    ON_READ = 0
    ON_WRITE = 1

    @classmethod
    def validated(cls, name: str, error_prefix: str) -> MediaValidation:
        try:
            return cls[name.upper()]
        except KeyError:
            val_strs = ', '.join(f'{s.lower()!r}' for s in cls.__members__)
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT, f'{error_prefix} must be one of: [{val_strs}]'
            ) from None


class OnErrorParam(enum.Enum):
    """Supported values for the on_error parameter"""

    ABORT = 'abort'
    IGNORE = 'ignore'

    @classmethod
    def is_valid(cls, v: Any) -> bool:
        if isinstance(v, str):
            return v.lower() in [c.value for c in cls]
        return False

    @classmethod
    def fail_on_exception(cls, v: str) -> bool:
        if not cls.is_valid(v):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f"Invalid value for on_error: {v!r}. Pass `on_error='abort'` or `on_error='ignore'`.",
            )
        return v.lower() == cls.ABORT.value


class IfExistsParam(enum.Enum):
    ERROR = 0
    IGNORE = 1
    REPLACE = 2
    REPLACE_FORCE = 3

    @classmethod
    def validated(cls, param_val: str, param_name: str) -> IfExistsParam:
        try:
            return cls[param_val.upper()]
        except KeyError:
            val_strs = ', '.join(f'{s.lower()!r}' for s in cls.__members__)
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT, f'{param_name} must be one of: [{val_strs}]'
            ) from None


class IfNotExistsParam(enum.Enum):
    ERROR = 0
    IGNORE = 1

    @classmethod
    def validated(cls, param_val: str, param_name: str) -> IfNotExistsParam:
        try:
            return cls[param_val.upper()]
        except KeyError:
            val_strs = ', '.join(f'{s.lower()!r}' for s in cls.__members__)
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT, f'{param_name} must be one of: [{val_strs}]'
            ) from None


def fold_identifier(name: str) -> str:
    """Fold an identifier to its stored form.

    Pixeltable only allows ASCII characters in identifiers, so we don't need to worry about any exotic characters here.
    """
    return name.lower()


def fold_mapping_keys(map: Mapping[str, _T]) -> dict[str, _T]:
    """Fold the keys of a user-supplied column mapping, raising INVALID_SCHEMA if keys collide once folded."""
    result: dict[str, _T] = {}
    for name, spec in map.items():
        folded_name = fold_identifier(name)
        if folded_name in result:
            spellings = ', '.join(repr(name_) for name_ in map if fold_identifier(name_) == folded_name)
            raise excs.RequestError(
                excs.ErrorCode.INVALID_SCHEMA, f'Column names are case-insensitive, but {spellings} were specified'
            )
        result[folded_name] = spec
    return result


def is_valid_identifier(name: str, *, allow_hyphens: bool = False) -> bool:
    """Identifiers are restricted to ASCII characters: on ASCII, str.lower(), str.casefold() and SQL LOWER() all behave
    in the same way.
    """
    # If allow_hyphens=True, we allow hyphens to appear in the name, but we still do not permit a name to start with one
    adj_name = name.replace('-', '_') if allow_hyphens else name
    return adj_name.isidentifier() and name.isascii() and not name.startswith('-') and not name.startswith('_')


def is_system_column_name(name: str) -> bool:
    """name must already be folded."""
    from pixeltable.catalog import InsertableTable, View

    assert name == fold_identifier(name), name
    global _PREDEF_SYMBOLS  # noqa: PLW0603
    if _PREDEF_SYMBOLS is None:
        _PREDEF_SYMBOLS = {fold_identifier(s) for s in itertools.chain(dir(InsertableTable), dir(View))}
    return name in _PREDEF_SYMBOLS


def is_reserved_column_name(name: str) -> bool:
    """name must already be folded."""
    return is_system_column_name(name) or iskeyword(name)


def col_type_from_spec(column_spec: ColumnSpec) -> ts.ColumnType:
    """The ColumnType that a column defined by `column_spec` will have."""
    if 'type' in column_spec:
        return ts.ColumnType.normalize_type(column_spec['type'], allow_builtin_types=False)
    assert 'value' in column_spec
    # as in Column, a column's type is open
    return column_spec['value'].col_type.with_open_dicts()


def normalize_schema(schema: Mapping[str, TypeForm | ColumnSpec | exprs.Expr]) -> dict[str, ColumnSpec]:
    """Canonicalize a create_table schema to a {name: ColumnSpec} mapping with resolved ColumnTypes."""
    from pixeltable import exprs

    from .column import Column

    result: dict[str, ColumnSpec] = {}
    for name, spec in fold_mapping_keys(schema).items():
        if isinstance(spec, exprs.Expr):
            result[name] = {'value': spec}
            continue
        if isinstance(spec, dict):
            col_spec: dict[str, Any] = dict(spec)
            Column._validate_column_spec(name, cast(ColumnSpec, col_spec))
        elif isinstance(spec, ts.ColumnType) or ts.is_type_form(spec):
            col_spec = {'type': spec}
        else:
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH, f'Invalid spec for column {name!r}: {spec!r}. {COLUMN_SPEC_HINT}'
            )
        if col_spec.get('type') is not None:
            col_spec['type'] = ts.ColumnType.normalize_type(col_spec['type'], allow_builtin_types=False)
        result[name] = cast(ColumnSpec, col_spec)
    return result


def is_hf_dataset(source: 'TableDataSource' | None) -> bool:
    try:
        import datasets  # type: ignore[import-untyped]
    except ImportError:
        return False
    return isinstance(
        source, (datasets.Dataset, datasets.DatasetDict, datasets.IterableDataset, datasets.IterableDatasetDict)
    )
