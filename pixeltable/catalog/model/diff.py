"""How a model's defined schema differs from the table it is bound to, and how that difference reads."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any, Literal

from pixeltable import catalog, exceptions as excs, exprs, func, type_system as ts
from pixeltable.runtime import get_runtime
from pixeltable.types import ColumnSpec
from pixeltable.utils.object_stores import ObjectPath, warn_if_pxtfs_destination
from pixeltable_cli.types import Resolution, SchemaChangeIndexRef, SchemaChangeOp, SchemaChangeOpDetails, TableDiff

from ..globals import col_type_from_spec, fold_mapping_keys
from ..table_metadata import ColumnMetadata, IndexMetadata, TableMetadata
from .definition import bind_query_templates
from .resolution import resolve_model_value_expr

if TYPE_CHECKING:
    from .definition import IndexDefinition, TableModelMeta


_TABLE_PROP_NAMES: tuple[str, ...] = (
    'media_validation',
    'comment',
    'custom_metadata',
    'has_default_idxs',
    'is_data_versioned',
)


def _resolution(exists: bool, ops: list[SchemaChangeOp]) -> Resolution:
    """Reduce a table's list of operations to the single action `update_all()` would take."""
    if not exists:
        return 'create'
    if len(ops) == 0:
        return 'up_to_date'
    severities = {op.severity for op in ops}
    if 'unsupported' in severities:
        return 'unsupported'
    if 'destructive' in severities:
        return 'update_destructive'
    return 'update_additive'


def _comparable_destination(dest: str | None) -> str | None:
    """dest, with a home-bucket address in one spelling: a model that respells its destination changes no schema."""
    return None if dest is None else ObjectPath.canonical_uri(dest)


@dataclasses.dataclass
class _ColumnProperties:
    """The comparable properties of a column, either from a model or from an existing table."""

    type: str
    value: str | None
    primary_key: bool
    stored: bool
    media_validation: str | None  # None for non-media columns
    comment: str | None
    custom_metadata: Any
    destination: str | None

    @classmethod
    def from_spec(cls, spec: ColumnSpec, default_media_validation: str) -> _ColumnProperties:
        """The comparable properties of a column defined by spec, resolved to match a stored column's metadata.

        `value` is the value expression's display string, used only for reporting. Defaults mirror
        Column.create (stored=True, primary_key=False) and a media column's media_validation falls back to
        the table default, as it does on the stored column.
        """
        col_type = col_type_from_spec(spec)
        value = spec.get('value')
        comment = spec.get('comment')
        dest = spec.get('destination')
        return cls(
            type=repr(col_type),
            value=exprs.Expr.from_object(value).display_str(inline=False) if value is not None else None,
            primary_key=spec.get('primary_key', False),
            stored=spec.get('stored', True),
            media_validation=(spec.get('media_validation') or default_media_validation)
            if col_type.is_media_type()
            else None,
            comment=comment if comment else None,
            custom_metadata=spec.get('custom_metadata'),
            destination=_comparable_destination(None if dest is None else str(dest)),
        )

    @classmethod
    def from_metadata(cls, col_md: ColumnMetadata) -> _ColumnProperties:
        """The comparable properties of an existing column, drawn from its `ColumnMetadata`."""
        return cls(
            type=col_md['type_'],
            value=col_md['computed_with'],
            primary_key=col_md['is_primary_key'],
            stored=col_md['is_stored'],
            media_validation=col_md['media_validation'],
            comment=col_md['comment'],
            custom_metadata=col_md['custom_metadata'],
            destination=_comparable_destination(col_md['destination']),
        )


@dataclasses.dataclass
class _TableProperties:
    """The comparable properties of a table, either from a model or from an existing table."""

    media_validation: str
    comment: str | None
    custom_metadata: Any
    is_data_versioned: bool

    @classmethod
    def from_model(cls, model: TableModelMeta) -> _TableProperties:
        """The comparable table-level properties defined by a model."""
        spec = model.__table_spec__
        return cls(
            media_validation=spec['media_validation'].name.lower(),
            comment=spec['comment'],
            custom_metadata=spec['custom_metadata'],
            is_data_versioned=spec['is_data_versioned'],
        )

    @classmethod
    def from_metadata(cls, md: TableMetadata) -> _TableProperties:
        """The comparable table-level properties of an existing table, drawn from its `TableMetadata`."""
        return cls(
            media_validation=md['media_validation'],
            comment=md['comment'],
            custom_metadata=md['custom_metadata'],
            is_data_versioned=md['is_data_versioned'],
        )


def user_columns(model: TableModelMeta) -> dict[str, ColumnSpec]:
    """The model's defined columns, plus any its base query projects via a `select()` clause. Keyed by folded column
    name."""
    specs: dict[str, ColumnSpec] = dict(model.__columns__)
    base = model.__table_spec__['base']
    if base is not None and base.select_list is not None:
        for expr, col_name in base.select_list:
            if col_name is None:
                # "anonymous" compound expressions are not allowed here
                assert expr.is_column_ref, expr
                specs[expr.default_column_name()] = {'value': expr, 'stored': False}
            else:
                specs[col_name] = {'value': expr, 'stored': not expr.is_column_ref}
    return fold_mapping_keys(specs)


def base_query_columns(model: TableModelMeta) -> set[str]:
    """Names of the columns a model's base query projects via its `select()` clause (empty if there is none)."""
    base = model.__table_spec__['base']
    if base is None or base.select_list is None:
        return set()
    # "anonymous" compound expressions are not allowed here, so every unnamed item names a column
    assert all(expr.is_column_ref for expr, name in base.select_list if name is None)
    return {expr.default_column_name() if name is None else name for expr, name in base.select_list}


def queried_models(col_spec: ColumnSpec) -> set[TableModelMeta]:
    """The models a column's value queries through a @pxt.query UDF."""
    from .query import ModelQuery

    value = col_spec.get('value')
    if not isinstance(value, exprs.Expr):
        return set()
    result: set[TableModelMeta] = set()
    pending = [value]
    while len(pending) > 0:
        for fn_call in pending.pop().subexprs(exprs.FunctionCall):
            fn = fn_call.fn
            if isinstance(fn, func.QueryTemplateFunction) and isinstance(fn.template_query, ModelQuery):
                result.add(fn.template_query.model_cls)
                pending.extend(fn.template_query._component_exprs())
    return result


def _format_column_spec(spec: ColumnSpec) -> str:
    """A display string for a column spec. The value expression is rendered via str() (not repr()), so a bare
    ColumnRefByName placeholder shows as its column name (e.g. extra1) rather than ColumnRefByName('extra1'),
    matching how it renders inside a compound expression and how the stored value expression renders."""
    parts = []
    for key, val in spec.items():
        rendered = str(val) if key == 'value' else repr(val)
        parts.append(f'{key!r}: {rendered}')
    return '{' + ', '.join(parts) + '}'


def _add_column_change(col_name: str, spec: ColumnSpec) -> SchemaChangeOp:
    details = SchemaChangeOpDetails(type=repr(col_type_from_spec(spec)))
    value = spec.get('value')
    if value is not None:
        details.value = exprs.Expr.from_object(value).display_str(inline=False)
    return SchemaChangeOp(
        target='column',
        name=col_name,
        op='add',
        severity='additive',
        model=_format_column_spec(spec),
        existing=None,
        description=f'column {col_name!r} will be added',
        details=details,
    )


def _as_idx_ref(idx: IndexDefinition) -> SchemaChangeIndexRef:
    from .definition import BtreeIndex

    if isinstance(idx, BtreeIndex):
        return SchemaChangeIndexRef(index_type='btree', columns=[idx.column.name], name=None)
    else:
        return SchemaChangeIndexRef(index_type='embedding', columns=[idx.column.name], name=idx.name)


def _add_index_change(idx: IndexDefinition, action: str = 'will be added') -> SchemaChangeOp:
    idx_ref = _as_idx_ref(idx)
    idx_name = idx_ref.name
    return SchemaChangeOp(
        target='index',
        name=idx_name,
        op='add',
        severity='additive',
        model=str(idx),
        existing=None,
        description=(
            f'{type(idx).__name__} {idx_name!r} {action}'
            if idx_name is not None
            else f'{type(idx).__name__} on column(s) {idx_ref.columns!r} {action}'
        ),
        details=SchemaChangeOpDetails(index_ref=idx_ref),
    )


def _alter_column_change(
    col_name: str,
    spec: ColumnSpec,
    model_props: _ColumnProperties,
    existing_props: _ColumnProperties,
    col_md: ColumnMetadata,
    altered: list[str],
    tbl_path: catalog.TablePath,
    path: catalog.Path,
) -> SchemaChangeOp:
    """The op for a column whose properties differ. The supported changes are a new value expression for a computed
    column, and a data column becoming nullable."""
    if altered == ['type'] and not col_md['is_computed'] and not col_md['is_primary_key']:
        existing_col_md = tbl_path.get_column_md_by_name(col_name)
        assert existing_col_md is not None
        existing_type = existing_col_md.col_type
        if not existing_type.nullable and col_type_from_spec(spec) == existing_type.copy(nullable=True):
            existing = get_runtime().get_catalog(path).get_table(path, catalog.IfNotExistsParam.ERROR)
            assert existing is not None
            dependents = existing._non_nullable_dependents(col_name)
            if len(dependents) == 0:
                return SchemaChangeOp(
                    target='column',
                    name=col_name,
                    op='alter',
                    severity='additive',
                    model={'type': model_props.type},
                    existing={'type': existing_props.type},
                    description=f'column {col_name!r} will become nullable',
                    details=SchemaChangeOpDetails(type=model_props.type),
                )
            return SchemaChangeOp(
                target='column',
                name=col_name,
                op='alter',
                severity='unsupported',
                model={'type': model_props.type},
                existing={'type': existing_props.type},
                description=(
                    f'column {col_name!r} cannot become nullable: non-nullable columns depend on it: '
                    f'{", ".join(dependents)}'
                ),
            )

    # a computed column becoming a data column, or vice versa, changes more than the value expression
    is_new_value_expr = altered == ['value'] and 'value' in spec and col_md['is_computed']
    if not is_new_value_expr:
        return SchemaChangeOp(
            target='column',
            name=col_name,
            op='alter',
            severity='unsupported',
            model={prop: getattr(model_props, prop) for prop in altered},
            existing={prop: getattr(existing_props, prop) for prop in altered},
            description=f'column {col_name!r} has altered properties: {", ".join(altered)}',
        )

    return SchemaChangeOp(
        target='column',
        name=col_name,
        op='alter',
        severity='additive',
        model={'value': model_props.value},
        existing={'value': existing_props.value},
        description=(
            f'the value expression of computed column {col_name!r} will be updated; '
            f'existing values will not be recomputed'
            if col_md['is_stored']
            else f'the value expression of computed column {col_name!r} will be updated'
        ),
        details=SchemaChangeOpDetails(
            type=model_props.type,
            value=model_props.value,
            previous_value=existing_props.value,
            stored=col_md['is_stored'],
        ),
    )


def _value_expr_dict(
    value: Any, tbl_path: catalog.TablePath, *, catalog_dir: str, origin: Literal['base_query', 'model_body']
) -> dict[str, Any]:
    value_expr = exprs.Expr.from_object(value)
    value_expr = bind_query_templates(value_expr, catalog_dir)
    return resolve_model_value_expr(tbl_path, value_expr, origin).as_dict()


def _column_value_changed(
    spec: ColumnSpec,
    col_name: str,
    tbl_path: catalog.TablePath,
    *,
    catalog_dir: str,
    origin: Literal['base_query', 'model_body'],
) -> bool:
    model_value = spec.get('value')
    existing_col_md = tbl_path.get_column_md_by_name(col_name)
    assert existing_col_md is not None
    existing_value = existing_col_md.schema_col.value_expr
    if model_value is None or existing_value is None:
        return model_value is not existing_value

    # A shortcut: if an expression queries a table that does not yet exist, that expression must have changed. Without
    # this shortcut, the value expression resolution that follows will fail.
    if any(model._resolve_tbl(catalog_dir, if_not_exists='ignore') is None for model in queried_models(spec)):
        return True
    model_value_dict = _value_expr_dict(model_value, tbl_path, catalog_dir=catalog_dir, origin=origin)

    # Both dicts can contain tuples independently from each other. Running them through JSON serialization and back
    # normalizes them.
    return not _value_dicts_match(json.loads(json.dumps(model_value_dict)), json.loads(json.dumps(existing_value)))


def _value_dicts_match(model: Any, existing: Any) -> bool:
    """Return True if the serialized value expressions match, where a stored return_type (of a FunctionCall or a UDF
    signature) may be a supertype of the model's, as in FunctionCall.from_dict()."""
    if isinstance(model, dict) and isinstance(existing, dict):
        if model.keys() != existing.keys():
            return False
        # a constant can have the keys of a signature
        if model.get('_classname') == 'Literal':
            return model == existing
        if model.get('_classname') == 'FunctionCall' and (model['arg_idxs'], model['kwarg_idxs']) != (
            existing['arg_idxs'],
            existing['kwarg_idxs'],
        ):
            # `round(1)` and `round(digits=1)`: compare what each binds to each parameter
            model_bound, existing_bound = _by_parameter(model), _by_parameter(existing)
            return (
                model_bound is not None
                and existing_bound is not None
                and _value_dicts_match(model_bound, existing_bound)
            )
        has_return_type = model.get('_classname') == 'FunctionCall' or func.Signature.is_signature_dict(model)
        for key, model_val in model.items():
            existing_val = existing[key]
            if (
                key == 'return_type'
                and has_return_type
                and isinstance(model_val, dict)
                and isinstance(existing_val, dict)
            ):
                existing_type = ts.ColumnType.from_dict(existing_val)
                if not existing_type.is_supertype_of(ts.ColumnType.from_dict(model_val), ignore_nullable=True):
                    return False
            elif not _value_dicts_match(model_val, existing_val):
                return False
        return True
    if isinstance(model, list) and isinstance(existing, list):
        return len(model) == len(existing) and all(_value_dicts_match(m, e) for m, e in zip(model, existing))
    return model == existing


def _by_parameter(call: dict[str, Any]) -> dict[str, Any] | None:
    """A serialized FunctionCall with its arguments keyed by the parameter each binds to, whether passed by position or
    by name; None if its function no longer takes them."""
    try:
        fn = func.Function.from_dict(call['fn'])
        bound = fn.signature.py_signature.bind(*call['arg_idxs'], **call['kwarg_idxs']).arguments
    except (excs.Error, TypeError):
        return None
    components = call['components']

    def argument(idx: Any) -> Any:
        if isinstance(idx, int):
            return components[idx]
        if isinstance(idx, dict):
            return {name: components[i] for name, i in idx.items()}
        return [components[i] for i in idx]

    # the arguments come first among the components, then any group-by and order-by expressions; the result keeps the
    # keys of a FunctionCall, its argument indices set to None, so that _value_dicts_match() compares it key by key
    num_args = len(call['arg_idxs']) + len(call['kwarg_idxs'])
    return {
        **call,
        'arg_idxs': None,
        'kwarg_idxs': None,
        'components': components[num_args:],
        'arguments': {name: argument(i) for name, i in bound.items()},
    }


def validate_models(registered_models: dict[str, TableModelMeta], catalog_dir: str) -> dict[str, TableDiff]:
    """
    Analyze each registered model against the current catalog state, summarizing the schema changes that creating
    the models would entail, along with any incompatibilities with an already-existing table of the same name.
    This is purely informational: it neither modifies the catalog nor raises on incompatibilities.
    The models' tables are read in one transaction, and each diff's tbl_id and schema_versions record that read.
    """
    from .definition import BtreeIndex

    dir_path = catalog.Path.parse(catalog_dir.rstrip('/'), allow_empty_path=True)
    catalog_dir = dir_path.prefix
    # don't call model._resolve_tbl(), which raises if the model is bound to a different directory
    tbl_paths_md = (
        get_runtime().get_catalog(dir_path).get_table_paths_md([dir_path.append(name) for name in registered_models])
    )
    results: dict[str, TableDiff] = {}

    for (name, model), tbl_path_md in zip(registered_models.items(), tbl_paths_md):
        user_cols = user_columns(model)
        model_cols = set(user_cols.keys())
        for col_name, spec in user_cols.items():
            # every model operation passes here on the caller's side; a hosted catalog creates the column in its
            # daemon, where none of the caller's code runs
            warn_if_pxtfs_destination(col_name, spec.get('destination'))
        base = model.__table_spec__['base']
        model_kind: Literal['table', 'view'] = 'table' if base is None else 'view'
        iterator = model.__table_spec__['iterator']
        model_iterator = None if iterator is None else iterator.display_str()
        model_filter = None if base is None or base.where_clause is None else str(base.where_clause)
        model_sample = None if base is None or base.sample_clause is None else str(base.sample_clause)

        bound_path = f'{catalog_dir}{name}'

        ops: list[SchemaChangeOp]

        if tbl_path_md is None:
            # The table does not yet exist; every column and index is an addition.
            ops = [_add_column_change(col_name, user_cols[col_name]) for col_name in sorted(model_cols)]
            ops += [_add_index_change(idx) for idx in model.__indexes__]
            results[name] = TableDiff(
                path=bound_path,
                model_cls=model.__name__,
                kind=model_kind,
                exists=False,
                resolution=_resolution(False, ops),
                ops=ops,
                tbl_id=None,
                schema_versions=None,
            )
            continue

        tbl_path, existing_md = tbl_path_md

        # Restrict the existing columns to those defined in this table (i.e. not inherited from a base) and not
        # produced by an iterator, so that they line up with the model's own defined columns.
        existing_cols = {
            col_name
            for col_name, col_md in existing_md['columns'].items()
            if col_md['defined_in'] == existing_md['name'] and not col_md['is_iterator_col']
        }
        ops = []

        # has_default_idxs mismatch is unsupported.
        model_default_idxs = model.__table_spec__['has_default_idxs']
        existing_default_idxs = existing_md['has_default_idxs']
        if model_default_idxs != existing_default_idxs:
            ops.append(
                SchemaChangeOp(
                    target='table',
                    name='has_default_idxs',
                    op='alter',
                    severity='unsupported',
                    model=model_default_idxs,
                    existing=existing_default_idxs,
                    description=f'`{model.__name__}` specifies has_default_idxs={model_default_idxs}, '
                    f'but {name!r} was created with has_default_idxs={existing_default_idxs}',
                )
            )

        # Structural mismatches (kind/iterator/filter/sample); each is unsupported (requires a manual migration).
        if model_kind != existing_md['kind']:
            ops.append(
                SchemaChangeOp(
                    target='table',
                    name='kind',
                    op='alter',
                    severity='unsupported',
                    model=model_kind,
                    existing=existing_md['kind'],
                    description=(
                        f'`{model.__name__}` specifies a {model_kind}, but {name!r} is a {existing_md["kind"]}'
                    ),
                )
            )
        for attr, model_val, existing_val in (
            ('iterator', model_iterator, existing_md['iterator_call']),
            ('view_filter', model_filter, existing_md['view_filter']),
            ('view_sample', model_sample, existing_md['view_sample']),
        ):
            if model_val != existing_val:
                ops.append(
                    SchemaChangeOp(
                        target='table',
                        name=attr,
                        op='alter',
                        severity='unsupported',
                        model=model_val,
                        existing=existing_val,
                        description=f'{attr} mismatch: model={model_val!r}, existing={existing_val!r}',
                    )
                )

        # Table-level properties that differ (media_validation/comment/custom_metadata); unsupported for now.
        # A is_data_versioned diff is permanently unsupported.
        model_table_props = _TableProperties.from_model(model)
        existing_table_props = _TableProperties.from_metadata(existing_md)
        for prop in model_table_props.__dataclass_fields__:
            model_val = getattr(model_table_props, prop)
            existing_val = getattr(existing_table_props, prop)
            if model_val != existing_val:
                ops.append(
                    SchemaChangeOp(
                        target='table',
                        name=prop,
                        op='alter',
                        severity='unsupported',
                        model=model_val,
                        existing=existing_val,
                        description=f'table property {prop!r}: model={model_val!r}, existing={existing_val!r}',
                    )
                )

        # Columns that are present in both, but whose properties differ. Some kinds of changes are supported,
        # others are not.
        default_media_validation = model.__table_spec__['media_validation'].name.lower()
        base_cols = base_query_columns(model)
        existing_col_types = {md.name: md.col_type for md in tbl_path.column_md() if md.name is not None}
        for col_name in sorted(model_cols & existing_cols):
            spec = user_cols[col_name]
            col_md = existing_md['columns'][col_name]
            model_props = _ColumnProperties.from_spec(spec, default_media_validation)
            existing_props = _ColumnProperties.from_metadata(col_md)
            origin: Literal['base_query', 'model_body'] = 'base_query' if col_name in base_cols else 'model_body'
            value_changed = _column_value_changed(spec, col_name, tbl_path, catalog_dir=catalog_dir, origin=origin)
            # an unchanged value expression with narrowed UDF return types keeps the stored column type
            keeps_type = (
                col_md['is_computed']
                and not value_changed
                and 'type' not in spec
                and existing_col_types[col_name].is_supertype_of(col_type_from_spec(spec))
            )
            altered: list[str] = []
            for prop in model_props.__dataclass_fields__:
                if prop == 'value':
                    if value_changed:
                        altered.append(prop)
                elif prop == 'type':
                    # ColumnType equality ignores key order in a Json type schema; the reprs stored in
                    # _ColumnProperties do not, so types are compared directly here
                    if not keeps_type and col_type_from_spec(spec) != existing_col_types[col_name]:
                        altered.append(prop)
                elif getattr(model_props, prop) != getattr(existing_props, prop):
                    altered.append(prop)
            if len(altered) == 0:
                continue
            ops.append(
                _alter_column_change(
                    col_name, spec, model_props, existing_props, col_md, altered, tbl_path, dir_path.append(name)
                )
            )

        # Additive/destructive column and index changes.
        for col_name in sorted(model_cols - existing_cols):
            ops.append(_add_column_change(col_name, user_cols[col_name]))
        for col_name in sorted(existing_cols - model_cols):
            ops.append(
                SchemaChangeOp(
                    target='column',
                    name=col_name,
                    op='drop',
                    severity='destructive',
                    model=None,
                    existing=None,
                    description=f'column {col_name!r} will be dropped',
                )
            )
        model_idxs = model.__indexes__
        existing_idxs = list(existing_md['indexes'].values())

        if model_default_idxs or existing_default_idxs:
            # If has_default_idxs is defined, then we don't need to compare B-tree indexes, since B-tree index
            # comparison is implicit in column comparison.
            model_idxs = [idx for idx in model_idxs if not isinstance(idx, BtreeIndex)]
            existing_idxs = [idx_md for idx_md in existing_idxs if idx_md['index_type'] != 'btree']

        # Diff the indexes. We first scan through model_idxs looking for matches in existing_idxs, removing
        # those matches as we find them. Anything left over in existing_idxs is flagged for removal.
        # TODO: The IndexMetadata structure technically allows for multicol indexes, but they're not supported yet;
        #     here we assume a single column
        for idx in model_idxs:
            if isinstance(idx, BtreeIndex):
                # Btree index: they're parameterless, so we simply check if a btree index exists in the catalog
                # for this column.
                existing_btree_idxs = [
                    i
                    for i, idx_md in enumerate(existing_idxs)
                    if idx_md['columns'][0] == idx.column.name and idx_md['index_type'] == 'btree'
                ]
                assert len(existing_btree_idxs) <= 1
                if len(existing_btree_idxs) == 0:
                    ops.append(_add_index_change(idx))
                else:
                    existing_idxs.pop(existing_btree_idxs[0])
            elif idx.name is not None:
                # Named embedding index: check if an index of the same name exists in the catalog.
                # TODO: Allow for renaming embedding indexes?
                existing_named_idxs = [
                    (i, idx_md)
                    for i, idx_md in enumerate(existing_idxs)
                    if idx_md['name'] == idx.name and idx_md['index_type'] == 'embedding'
                ]
                assert len(existing_named_idxs) <= 1, existing_named_idxs
                if len(existing_named_idxs) == 0:
                    ops.append(_add_index_change(idx))
                else:
                    i, idx_md = existing_named_idxs[0]
                    if (
                        idx_md['columns'] != [idx.column.name]
                        or idx_md['parameters']['metric'] != idx.metric
                        or idx_md['parameters']['precision'] != idx.precision
                        or idx_md['parameters']['embedding'] != str(idx.as_fn_call())
                        or idx_md['parameters']['embedding_functions'] != idx.resolved_embedding_fns()
                    ):
                        # A different index with the same name: drop the old one, and add the new one.
                        ops.append(_drop_index_change(idx_md, 'will be dropped and re-created from its new definition'))
                        ops.append(_add_index_change(idx, 'will be re-created'))
                    existing_idxs.pop(i)
            else:
                # Unnamed embedding index: check if an index of identical structure exists in the catalog.
                matching_idxs = [
                    i
                    for i, idx_md in enumerate(existing_idxs)
                    if idx_md['index_type'] == 'embedding'
                    and idx_md['columns'] == [idx.column.name]
                    and idx_md['parameters']['metric'] == idx.metric
                    and idx_md['parameters']['precision'] == idx.precision
                    and idx_md['parameters']['embedding'] == str(idx.as_fn_call())
                    and idx_md['parameters']['embedding_functions'] == idx.resolved_embedding_fns()
                ]
                assert len(matching_idxs) <= 1
                if len(matching_idxs) == 0:
                    ops.append(_add_index_change(idx))
                else:
                    existing_idxs.pop(matching_idxs[0])

        # Any remaining items in existing_idxs are indexes that exist in the catalog but not in the model.
        for idx_md in existing_idxs:
            ops.append(_drop_index_change(idx_md, 'will be dropped'))

        results[name] = TableDiff(
            path=bound_path,
            model_cls=model.__name__,
            kind=model_kind,
            exists=True,
            resolution=_resolution(True, ops),
            ops=ops,
            tbl_id=tbl_path.tbl_id,
            schema_versions=tbl_path.schema_versions(),
        )

    return results


def _drop_index_change(idx_md: IndexMetadata, action: str) -> SchemaChangeOp:
    idx_ref = SchemaChangeIndexRef(index_type=idx_md['index_type'], columns=idx_md['columns'], name=idx_md['name'])
    if len(idx_md['columns']) == 1:
        cols = f'column {idx_md["columns"][0]!r}'
    else:
        cols = f'columns {", ".join(repr(col_name) for col_name in idx_md["columns"])}'
    return SchemaChangeOp(
        target='index',
        name=idx_md['name'],
        op='drop',
        severity='destructive',
        model=None,
        existing=None,
        description=f'index {idx_md["name"]!r} on {cols} {action}',
        details=SchemaChangeOpDetails(index_ref=idx_ref),
    )


def format_diff(name: str, diff: TableDiff) -> list[str]:
    """Human-readable lines describing how the model named `name` differs from the current catalog state."""
    kind = diff.kind
    if not diff.exists:
        return [
            f'{kind.capitalize()} {name!r} (from model `{diff.model_cls}`) does not yet exist, and will be CREATED.'
        ]

    ops = diff.ops
    if len(ops) == 0:
        return []

    def by(target: str, op: str | None = None, names: tuple[str, ...] | None = None) -> list[SchemaChangeOp]:
        return [
            c for c in ops if c.target == target and (op is None or c.op == op) and (names is None or c.name in names)
        ]

    detail: list[str] = []

    for c in by('table', names=('kind',)):
        detail.append(f'  kind mismatch (FATAL): {c.description}')
    for attr, label in (('iterator', 'iterator'), ('view_filter', 'filter'), ('view_sample', 'sample')):
        for c in by('table', names=(attr,)):
            detail.append(f'  {label} mismatch (FATAL):')
            detail.append(f'    model {label}   : {c.model}')
            detail.append(f'    existing {label}: {c.existing}')

    table_props = by('table', names=_TABLE_PROP_NAMES)
    if len(table_props) > 0:
        detail.append('  the following table properties have changed (FATAL):')
        for c in table_props:
            detail.append(f'    {c.name}: model={c.model!r}, existing={c.existing!r}')

    altered_cols = by('column', op='alter')
    unsupported_alters: list[SchemaChangeOp] = [c for c in altered_cols if c.severity == 'unsupported']
    if len(unsupported_alters) > 0:
        detail.append('  the following columns have altered properties (FATAL):')
        for c in unsupported_alters:
            for prop, model_val in c.model.items():
                detail.append(f'    {c.name!r} {prop}: model={model_val!r}, existing={c.existing[prop]!r}')

    supported_alters: list[SchemaChangeOp] = [c for c in altered_cols if c.severity != 'unsupported']
    value_alters = [c for c in supported_alters if 'value' in c.model]
    if len(value_alters) > 0:
        detail.append('  the following computed columns have a new value expression, and will be UPDATED:')
        for c in value_alters:
            detail.append(f'    {c.name!r}: {c.existing["value"]} -> {c.model["value"]}')
        # If any computed column's expression changed, include the recompute notice
        if any(c.details.stored for c in value_alters):
            detail.append('  existing values will not be recomputed; use `pxt recompute` to do so.')
    type_alters = [c for c in supported_alters if 'value' not in c.model]
    if len(type_alters) > 0:
        detail.append('  the following columns will become nullable:')
        for c in type_alters:
            detail.append(f'    {c.name!r}: {c.existing["type"]} -> {c.model["type"]}')

    new_cols = by('column', op='add')
    if len(new_cols) > 0:
        detail.append('  the following columns are new to the model, and will be ADDED:')
        for c in new_cols:
            detail.append(f'    {c.name!r} = {c.model}')

    dropped_cols = by('column', op='drop')
    if len(dropped_cols) > 0:
        detail.append('  the following columns are no longer in the model, and will be DROPPED:')
        for c in dropped_cols:
            detail.append(f'    {c.name!r}')

    # Present an index drop+add with the same name as one replacement
    added_idxs = by('index', op='add')
    dropped_idxs = by('index', op='drop')
    replaced_names = {c.name for c in added_idxs if c.name is not None} & {
        c.name for c in dropped_idxs if c.name is not None
    }

    new_idxs = [c for c in added_idxs if c.name not in replaced_names]
    if len(new_idxs) > 0:
        detail.append('  the following indexes are new to the model, and will be ADDED:')
        for c in new_idxs:
            detail.append(f'    {c.model}')

    replaced_idxs = [c for c in added_idxs if c.name in replaced_names]
    if len(replaced_idxs) > 0:
        detail.append('  the following indexes have changed, and will be REPLACED:')
        for c in replaced_idxs:
            detail.append(f'    {c.model}')

    removed_idxs = [c for c in dropped_idxs if c.name not in replaced_names]
    if len(removed_idxs) > 0:
        detail.append('  the following indexes are no longer in the model, and will be DROPPED:')
        for c in removed_idxs:
            detail.append(f'    {c.name!r}')

    return [f'{kind.capitalize()} {name!r} (from model `{diff.model_cls}`) has differences:', *detail]


# closing lines of the refusals raised by create_all()/update_all(), phrased for the Python API
_PY_MISMATCH_HINT = 'Call `update_all()` instead if you intended to also modify existing tables.'
PY_DESTRUCTIVE_HINT = (
    'If you wish to apply these changes, re-run `update_all()` with `allow_destructive=True`.\n'
    'If you intended to rename columns or indexes instead of dropping them, apply those changes '
    'directly with `pxt.move()`.'
)
