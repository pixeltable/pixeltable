from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any, NoReturn

import sqlalchemy as sql

from pixeltable import catalog, exceptions as excs, func, type_system as ts

from .column_ref import ColumnRef
from .data_row import DataRow
from .expr import Expr
from .json_mapper import JsonMapperDispatch
from .object_ref import ObjectRef
from .row_builder import RowBuilder
from .slices import print_slice
from .sql_element_cache import SqlElementCache

if TYPE_CHECKING:
    from pixeltable.exec.cell_reconstruction_node import CellFileReader


class JsonPath(Expr):
    """
    anchor can be None, in which case this is a relative JsonPath and the anchor is set later via set_anchor().
    root_type: for relative paths, the type of the element the path is rooted at (the source list element type of
    the enclosing JsonMapper); used to resolve the path's own type. None means the element type is unknown.
    """

    path_elements: list[str | int | slice]
    root_type: ts.ColumnType | None
    _relative_path_root_id: int | None  # explicitly assigned id of a relative path root; None otherwise
    # reads the chunks of inlined objects that CellReconstructionNode didn't load; created on first use
    cell_files: CellFileReader | None

    def __init__(
        self,
        anchor: Expr | None,
        path_elements: list[str | int | slice] | None = None,
        root_type: ts.ColumnType | None = None,
    ) -> None:
        if path_elements is None:
            path_elements = []

        if anchor is not None:
            col_type = self.__resolve_type(anchor.col_type, path_elements, per_element=False)
        elif root_type is not None:
            col_type = self.__resolve_type(root_type, path_elements, per_element=False)
        else:
            col_type = ts.JsonType(nullable=True)
        super().__init__(col_type)
        self.root_type = root_type
        self.path_elements = path_elements
        if anchor is not None:
            self.components = [anchor]

        # relative path root: it has no anchor and no path elements (we can see a non-None anchor with no path elements
        # for intermediate JsonPaths)
        assert anchor is not None or len(path_elements) == 0
        # we assign a random id to relative path roots: each one is a separate mapper scope, but they have no
        # distinguishing attributes (other than identity)
        self._relative_path_root_id = random.getrandbits(63) if anchor is None else None

        self._expr_id = self._create_id()
        self.cell_files = None

    @classmethod
    def create_relative_path_root(cls, root_type: ts.ColumnType | None = None) -> 'JsonPath':
        return cls(None, root_type=root_type)

    @classmethod
    def __errstr(cls, el: str | int | slice) -> str:
        if isinstance(el, str):
            return repr(el)
        elif isinstance(el, int):
            return f'[{el}]'
        elif isinstance(el, slice):
            start_str = '' if el.start is None else str(el.start)
            stop_str = '' if el.stop is None else str(el.stop)
            step_str = '' if el.step is None else f':{el.step}'
            return f'[{start_str}:{stop_str}{step_str}]'
        else:
            raise AssertionError(f'Invalid JsonPath element: {el}')

    @classmethod
    def __resolve_type(
        cls, col_type: ts.ColumnType, path_elements: list[str | int | slice], per_element: bool
    ) -> ts.ColumnType:
        """Return the type of path_elements applied to col_type.

        per_element is True when a key selected on a list applies path_elements to each element of that list.
        """
        if len(path_elements) == 0:
            # JsonPath expressions always have `nullable=True`, regardless of the schema. This is because
            # schema validation is optional in some runtime contexts, so it's possible to encounter data
            # at runtime that doesn't match the schema.
            return col_type.copy(nullable=True)

        el = path_elements[0]

        if not isinstance(col_type, ts.JsonType):
            # There are more path elements, but we've arrived at something other than JsonType;
            # fall back on general JsonType.
            msg = f'Invalid JsonPath: cannot resolve {cls.__errstr(el)} on primitive type `{col_type}`'
            if per_element and isinstance(el, (int, slice)):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{msg}. Selecting a key on a list applies the rest of the path to each element, so index the '
                    'list before the key, as in `stops[-1].delay` rather than `stops.delay[-1]`.',
                    guide='json',
                )
            raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, msg)

        schema = col_type.type_schema
        if schema is None:
            # There are more path elements, but the JsonType has no schema; fall back on general JsonType.
            return ts.JsonType(nullable=True)

        # We're still a JsonType, and we have a schema, and there are more path elements to resolve.
        # Try various ways of resolving the next path element based on the schema.

        if el == '*' and isinstance(schema.type_spec, list):
            # '*' is a no-op for type resolution purposes; it simply confirms that the type schema is a list and
            # selects all elements.
            return cls.__resolve_type(col_type, path_elements[1:], per_element)

        if isinstance(el, str) and isinstance(schema.type_spec, dict):
            # Dict key resolution. A key that the schema doesn't declare can have any value.
            if el not in schema.type_spec:
                return ts.JsonType(nullable=True)
            return cls.__resolve_type(schema.type_spec[el], path_elements[1:], per_element)

        if isinstance(el, str) and isinstance(schema.type_spec, list):
            # Key resolution on a list: acts transitively on all elements of the list. This corresponds to
            # expressions like `col.f1[0:3].f2` where f1 is a list of dicts, extracting `f2` from each dict in the
            # list.
            type_spec = [cls.__resolve_type(t, path_elements, per_element=True) for t in schema.type_spec]
            variadic_type = (
                cls.__resolve_type(schema.variadic_type, path_elements, per_element=True)
                if schema.variadic_type is not None
                else None
            )
            return ts.JsonType(ts.JsonType.TypeSchema(type_spec, variadic_type=variadic_type), nullable=True)

        if isinstance(el, int) and isinstance(schema.type_spec, list):
            if el >= 0:
                # Positive index on tuple
                if el < len(schema.type_spec):
                    return cls.__resolve_type(schema.type_spec[el], path_elements[1:], per_element)
                elif schema.variadic_type is not None:
                    return cls.__resolve_type(schema.variadic_type, path_elements[1:], per_element)
            elif schema.variadic_type is None:
                # Negative index on fixed-length tuple
                if -el <= len(schema.type_spec):
                    return cls.__resolve_type(schema.type_spec[el], path_elements[1:], per_element)
            else:
                # Negative index on variadic tuple: we don't know which element it will reference, so we need to
                # find the supertype of all possible types it could reference
                relevant_types = [*schema.type_spec[el:], schema.variadic_type]
                supertype = ts.ColumnType.common_supertype(relevant_types)
                if supertype is not None:
                    return cls.__resolve_type(supertype, path_elements[1:], per_element)

        if isinstance(el, slice) and isinstance(schema.type_spec, list):
            if schema.variadic_type is None:
                # Slice on fixed-length tuple
                new_type = ts.JsonType(ts.JsonType.TypeSchema(type_spec=schema.type_spec[el]), nullable=True)
                return cls.__resolve_type(new_type, path_elements[1:], per_element)
            elif (el.start is None or el.start >= 0) and (el.stop is None or el.stop >= 0):
                # Slice with positive indices on variadic tuple.
                type_spec = schema.type_spec[el]
                variadic_type = (
                    None if el.stop is not None and el.stop <= len(schema.type_spec) else schema.variadic_type
                )
                new_type = ts.JsonType(
                    ts.JsonType.TypeSchema(type_spec=type_spec, variadic_type=variadic_type), nullable=True
                )
                return cls.__resolve_type(new_type, path_elements[1:], per_element)
            else:
                # Slice with negative indices on variadic tuple: just make this a variadic tuple of the supertype.
                # We could try to do something more clever in certain cases, but it's such an edge case that it's
                # not clear the added complexity is worth it. This simple logic will handle the vast majority of
                # common cases correctly (including all lists / pure varidic tuples).
                supertype = ts.ColumnType.common_supertype([*schema.type_spec, schema.variadic_type])
                if supertype is not None:
                    new_type = ts.JsonType(ts.JsonType.TypeSchema([], variadic_type=supertype), nullable=True)
                    return cls.__resolve_type(new_type, path_elements[1:], per_element)

        msg = (
            f'Invalid JsonPath: cannot resolve {cls.__errstr(el)}, '
            f'because it does not match the expected type schema:\n{col_type}'
        )
        if isinstance(el, (int, slice)) and isinstance(schema.type_spec, dict) and len(schema.type_spec) > 0:
            first_key = next(iter(schema.type_spec))
            msg += (
                f'\n{cls.__errstr(el)} selects list elements, but this value is an object: select a key, as in '
                f"`['{first_key}']`."
            )
        elif (
            isinstance(el, int)
            and isinstance(schema.type_spec, list)
            and schema.variadic_type is None
            and len(schema.type_spec) > 0
        ):
            n = len(schema.type_spec)
            msg += f'\nThis list has {n} elements: use an index from {-n} to {n - 1}.'
        raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, msg)

    def release(self) -> None:
        if self.cell_files is not None:
            self.cell_files.close()
            self.cell_files = None

    def __repr__(self) -> str:
        from .object_ref import ObjectRef

        # a relative path prints its root as 'R', whether still unbound (anchor is None) or already bound to a
        # mapper's scope anchor (an ObjectRef)
        anchor_str = 'R' if self.anchor is None or isinstance(self.anchor, ObjectRef) else str(self.anchor)
        if len(self.path_elements) == 0:
            return anchor_str
        sep = '.' if isinstance(self.path_elements[0], str) and self.path_elements[0] != '*' else ''
        return f'{anchor_str}{sep}{self._json_path()}'

    def _as_dict(self) -> dict:
        assert len(self.components) <= 1
        components_dict: dict[str, Any]
        if len(self.components) == 0 or isinstance(self.components[0], ObjectRef):
            # If the anchor is an ObjectRef, it means this JsonPath is a bound relative path. We store it as a relative
            # path, *not* a bound path (which has no meaning in the dict).
            components_dict = {}
        else:
            components_dict = super()._as_dict()
        path_elements = [[el.start, el.stop, el.step] if isinstance(el, slice) else el for el in self.path_elements]
        root_type = self.root_type.as_dict() if self.root_type is not None else None
        return {'path_elements': path_elements, 'root_type': root_type, **components_dict}

    @classmethod
    def _from_dict(cls, d: dict, components: list[Expr], tbl_versions: Any = None) -> JsonPath:
        assert 'path_elements' in d
        assert len(components) <= 1
        anchor = components[0] if len(components) == 1 else None
        path_elements = [slice(el[0], el[1], el[2]) if isinstance(el, list) else el for el in d['path_elements']]
        root_type = ts.ColumnType.from_dict(d['root_type']) if d.get('root_type') is not None else None
        if anchor is None and len(path_elements) > 0:
            # a relative path serialized before roots became explicit anchors: re-anchor it on a fresh root
            anchor = cls.create_relative_path_root(root_type)
        return cls(anchor, path_elements, root_type)

    @property
    def anchor(self) -> Expr | None:
        return None if len(self.components) == 0 else self.components[0]

    def set_anchor(self, anchor: Expr) -> None:
        assert len(self.components) == 0
        self.components = [anchor]

    def _has_relative_path(self) -> bool:
        # an as-yet-unbound (= relative) root has no anchor; every other JsonPath has one
        return self.anchor is None or super()._has_relative_path()

    def _bind_rel_paths(self, mapper: 'JsonMapperDispatch' | None = None) -> None:
        if self.anchor is None:
            self.set_anchor(mapper.scope_anchor)
        else:
            self.anchor._bind_rel_paths(mapper)

    def _resolves_to_json_array(self) -> bool:
        # True if this path resolves to a typed json array (a list or tuple)
        return (
            isinstance(self.col_type, ts.JsonType)
            and self.col_type.type_schema is not None
            and isinstance(self.col_type.type_schema.type_spec, list)
        )

    def _ends_with_slice(self) -> bool:
        # True if the last path element is a slice operator or '*'
        if len(self.path_elements) == 0:
            return False
        last = self.path_elements[-1]
        return isinstance(last, slice) or last == '*'

    def _append(self, element: str | int | slice) -> 'JsonPath':
        # a relative root anchors the paths derived from it; any other path passes on its own anchor
        base = self if self.anchor is None else self.anchor
        elements = [*self.path_elements]
        if (
            isinstance(element, str)
            and element != '*'
            and self._resolves_to_json_array()
            and not self._ends_with_slice()
        ):
            # a field access on a bare json array path contains an implicit ['*']; '*' is itself that projection
            elements.append('*')
        elements.append(element)
        return JsonPath(base, elements, root_type=self.root_type)

    def __getattr__(self, name: str) -> 'Expr':
        import functools
        from typing import Callable, cast

        from pixeltable.func import FunctionRegistry

        assert isinstance(name, str)
        # map()/filter()/sort():
        # - exposed as methods on a json expr
        # - like a registered method they take precedence over field access, and a colliding field stays reachable
        #   via subscript, e.g. path['map']. They take a callable, so unlike a udf they aren't registered
        #   type-methods: bind this expr as the source and return the resulting function. The cast reflects that
        #   the bound function is only ever called, never used as an Expr itself.
        if self.col_type.is_json_type() and name in ('map', 'filter', 'sort'):
            from pixeltable.functions.globals import filter as filter_fn, map as map_fn, sort as sort_fn

            fn = cast(Callable[..., Expr], {'map': map_fn, 'filter': filter_fn, 'sort': sort_fn}[name])
            return cast('Expr', functools.partial(fn, self))

        # a registered method takes precedence over field access (delegating to Expr.__getattr__); a colliding
        # field stays reachable via subscript, e.g. path['len']
        if (
            self.col_type.is_json_type()
            and FunctionRegistry.get().lookup_type_method(self.col_type.type_enum, name) is None
        ):
            try:
                return self._append(name)
            except excs.Error as e:
                # hasattr() expects an AttributeError
                raise AttributeError(str(e)) from e
        return super().__getattr__(name)

    def __getitem__(self, index: object) -> 'JsonPath':
        if isinstance(index, (str, int, slice)):
            return self._append(index)
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f"Invalid json list index: {index!s}. A Json path takes a key, an int or a slice, as in `x['key']`, "
            '`x[0]` or `x[1:3]`; an index from a column is not supported.',
        )

    def __call__(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Raise an error that explains how to call the intended method."""
        from .function_call import FunctionCall

        # for t.data.name.upper(), self is the path t.data.name.upper: key is 'upper' and value_path is ['name']
        key = self.path_elements[-1] if len(self.path_elements) > 0 else None
        if not isinstance(key, str):
            raise NotImplementedError(f'Expression of type `{type(self)}` is not callable')
        value_path = self.path_elements[:-1]
        # my_query(x).head(): value_path is ['*'] if my_query() returns a list, because _append() inserts the '*'
        if isinstance(self.anchor, FunctionCall) and value_path in ([], ['*']):
            query_msg = self.anchor.query_method_msg(key)
            if query_msg is not None:
                raise excs.RequestError(excs.ErrorCode.INVALID_EXPRESSION, query_msg, guide='queries')

        # don't print the whole path: it can start with a function call that has a password as an argument
        msg = f'`{key}()` calls the key {key!r} of a Json value, which is not callable'
        # Suggest a cast to the first type that has a method called key. Float has to come before Int: both have the
        # numeric methods, but casting 1.5 to Int fails.
        for value_type, value_descr in (  # noqa: B007
            (ts.StringType(), 'a string'),
            (ts.FloatType(), 'a number'),
            (ts.IntType(), 'an integer'),
            (ts.TimestampType(), 'an ISO timestamp string'),
            (ts.DateType(), 'an ISO date string'),
            (ts.ArrayType(), 'a NumPy array'),
        ):
            method = func.FunctionRegistry.get().lookup_type_method(value_type.type_enum, key)
            if method is not None:
                break
        if method is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION,
                f'{msg}. `pxt functions --on Json` lists the methods of Json values.',
                guide='json',
            )
        type_name = value_type.type_name()
        # required_parameters includes the value itself, so a method with required arguments has at least two
        needs_args = all(len(sig.required_parameters) > 1 for sig in method.signatures)
        call_args = '...' if needs_args or len(args) > 0 or len(kwargs) > 0 else ''

        # a slice or '*' in value_path makes the value a list, which has none of these methods
        if any(isinstance(el, slice) or el == '*' for el in value_path):
            method_descr, access = ('property', key) if method.is_property else ('method', f'{key}({call_args})')
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION,
                f'{msg}. The value is a list, and `{key}` is a {type_name} {method_descr}: if each element is '
                f'{value_descr}, use `map()`, as in `value.map(lambda x: x.astype(pxt.{type_name} | None).{access})`.',
                guide='json',
            )

        cast_value = f'value.astype(pxt.{type_name} | None)'
        if method.is_property:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION,
                f'{msg}. `{key}` is a {type_name} property: if the value is {value_descr}, cast it first and leave '
                f'out the parentheses, as in `{cast_value}.{key}`.',
                guide='json',
            )

        raise excs.RequestError(
            excs.ErrorCode.INVALID_EXPRESSION,
            f'{msg}. `{key}()` is a {type_name} method: if the value is {value_descr}, cast it first, as in '
            f'`{cast_value}.{key}({call_args})`.',
            guide='json',
        )

    def default_column_name(self) -> str | None:
        anchor_name = self.anchor.default_column_name() if self.anchor is not None else ''
        ret_name = f'{anchor_name}.{self._json_path()}'

        def cleanup_char(s: str) -> str:
            if s == '.':
                return '_'
            elif s == '*':
                return 'star'
            elif s.isalnum() and s.isascii():
                return s
            else:
                return ''

        clean_name = ''.join(map(cleanup_char, ret_name))
        clean_name = clean_name.lstrip('_')  # remove leading underscore
        if not clean_name:  # Replace '' with None
            clean_name = None

        assert clean_name is None or catalog.is_valid_identifier(clean_name)
        return clean_name

    def _equals(self, other: JsonPath) -> bool:
        return self.path_elements == other.path_elements

    def _id_attrs(self) -> list[tuple[str, Any]]:
        return [*super()._id_attrs(), ('path_elements', self.path_elements)]

    def _create_id(self) -> int:
        if self._relative_path_root_id is not None:
            return self._relative_path_root_id
        return super()._create_id()

    def sql_expr(self, _: SqlElementCache) -> sql.ColumnElement | None:
        """
        Postgres appears to have a bug: jsonb_path_query('{a: [{b: 0}, {b: 1}]}', '$.a.b') returns
        *two* rows (each containing col val 0), not a single row with [0, 0].
        We need to use a workaround: retrieve the entire dict, then extract the path in Python (see _eval_path()).
        """
        # path_str = '$.' + '.'.join(self.path_elements)
        # assert isinstance(self._anchor(), ColumnRef)
        # return sql.func.jsonb_path_query(self._anchor().col.sa_col, path_str)
        return None

    def _json_path(self) -> str:
        assert len(self.path_elements) > 0
        result: list[str] = []
        for element in self.path_elements:
            if element == '*':
                result.append('[*]')
            elif isinstance(element, str):
                result.append(f'{"." if len(result) > 0 else ""}{element}')
            elif isinstance(element, int):
                result.append(f'[{element}]')
            elif isinstance(element, slice):
                result.append(f'[{print_slice(element)}]')
        return ''.join(result)

    def _eval_path(self, value: Any, idx: int = 0) -> Any:
        """Evaluate path_elements[idx:] against value."""
        n = len(self.path_elements)
        while idx < n:
            el = self.path_elements[idx]
            if el == '*' or isinstance(el, slice):
                # a wildcard or slice opens a projection: apply the rest of the path to each element, keeping one
                # positionally-aligned result per element (null where the rest of the path doesn't resolve)
                if not isinstance(value, list):
                    return None
                items = value[el] if isinstance(el, slice) else value
                return [self._eval_path(v, idx + 1) for v in items]
            if isinstance(el, int):
                # return list element if in bounds, else None
                value = value[el] if isinstance(value, list) and -len(value) <= el < len(value) else None
            else:
                # return dict value if key exists, else None
                value = value.get(el) if isinstance(value, dict) else None
            idx += 1
        return value

    def eval(self, row: DataRow, row_builder: RowBuilder) -> None:
        assert self.anchor is not None, self
        val = row[self.anchor.slot_idx]
        if len(self.path_elements) > 0:
            val = self._eval_path(val)
        row[self.slot_idx] = val
        if val is None or self.anchor is None or not isinstance(self.anchor, ColumnRef):
            return

        # the origin of val is a json-typed column, which might stored inlined objects
        if self.anchor.slot_idx not in row.slot_md:
            # we can infer that there aren't any inlined objects because our execution plan doesn't include
            # materializing the cellmd (eg, insert plans)
            # TODO: have the planner pass that fact into ExprEvalNode explicitly to streamline this path a bit more
            return

        # defer import until it's needed
        from pixeltable.exec.cell_reconstruction_node import CellFileReader, json_has_inlined_objs, reconstruct_json

        cell_md = row.slot_md[self.anchor.slot_idx]
        if cell_md is None or cell_md.file_urls is None or not json_has_inlined_objs(val):
            # val doesn't contain inlined objects
            return

        if self.cell_files is None:
            self.cell_files = CellFileReader()
        row.vals[self.slot_idx] = reconstruct_json(val, cell_md.file_urls, self.cell_files)
