from __future__ import annotations

import abc
import dataclasses
import datetime
import enum
import io
import itertools
import json
import types
import typing
import urllib.request
import uuid
from pathlib import Path
from typing import Any, ClassVar, Iterable, Literal, Mapping, Sequence, Union, is_typeddict

import av
import numpy as np
import pgvector.sqlalchemy
import PIL.Image
import pydantic
import sqlalchemy as sql
from typing_extensions import TypeForm, TypeIs

import pixeltable.exceptions as excs
from pixeltable.utils import parse_local_file_path

_TYPE_HINTS_STR = 'such as `str`, `int`, `float`, `bool`, `datetime.datetime`, `list[str]` or a TypedDict'


def unsupported_value_hint(val: Any) -> str:
    """Describe val, which is not a valid literal, and list the supported types or dtypes."""
    if isinstance(val, np.ndarray):
        return f'got an array with the unsupported dtype {val.dtype}. {_ARRAY_DTYPES_HINT}'
    return (
        f'got a `{type(val).__name__}`. Pass a column, an expression, or a constant of a supported type: `str`, '
        '`int`, `float`, `bool`, `datetime`, `date`, `UUID`, `bytes`, a NumPy array, a PIL image, a list or a dict.'
    )


def is_type_form(x: object) -> TypeIs[TypeForm]:
    """
    Return True if `x` is a bare class such as `int`, or a subscripted form such as `list[int]`, `int | None`, or
    `Annotated[int, ...]` (the form the `pxt.Int`-style aliases take).

    This is narrower than the set of valid annotations: bare `None` returns False. `TypeForm` has no runtime
    meaning, so this is the runtime counterpart to accepting a `TypeForm` parameter.
    """
    return isinstance(x, type) or typing.get_origin(x) is not None


class ColumnType:
    @enum.unique
    class Type(enum.Enum):
        STRING = 0
        INT = 1
        FLOAT = 2
        BOOL = 3
        TIMESTAMP = 4
        JSON = 5
        ARRAY = 6
        IMAGE = 7
        VIDEO = 8
        AUDIO = 9
        DOCUMENT = 10
        DATE = 11
        UUID = 12
        BINARY = 13

        # exprs that don't evaluate to a computable value in Pixeltable, such as an Image member function
        INVALID = 255

        @classmethod
        def supertype(
            cls,
            type1: 'ColumnType.Type' | None,
            type2: 'ColumnType.Type' | None,
            # we need to pass this in because we can't easily append it as a class member
            common_supertypes: dict[tuple['ColumnType.Type', 'ColumnType.Type'], 'ColumnType.Type'],
        ) -> 'ColumnType.Type' | None:
            if type1 == type2:
                return type1
            t = common_supertypes.get((type1, type2))
            if t is not None:
                return t
            t = common_supertypes.get((type2, type1))
            if t is not None:
                return t
            return None

    scalar_json_types: ClassVar[set[Type]] = {Type.STRING, Type.INT, Type.FLOAT, Type.BOOL}
    scalar_types: ClassVar[set[Type]] = scalar_json_types | {Type.TIMESTAMP, Type.DATE, Type.UUID}
    numeric_types: ClassVar[set[Type]] = {Type.INT, Type.FLOAT}
    common_supertypes: ClassVar[dict[tuple[Type, Type], Type]] = {
        (Type.BOOL, Type.INT): Type.INT,
        (Type.BOOL, Type.FLOAT): Type.FLOAT,
        (Type.INT, Type.FLOAT): Type.FLOAT,
    }

    def __init__(self, t: Type, nullable: bool = False):
        self._type = t
        self._nullable = nullable

    def has_supertype(self) -> bool:
        return True

    @property
    def nullable(self) -> bool:
        return self._nullable

    @property
    def type_enum(self) -> Type:
        return self._type

    def serialize(self) -> str:
        return json.dumps(self.as_dict())

    def copy(self, nullable: bool) -> ColumnType:
        # Default implementation calls unary initializer
        if nullable == self.nullable:
            return self
        else:
            return self.__class__(nullable=nullable)  # type: ignore[call-arg]

    def with_open_dicts(self) -> ColumnType:
        """Returns this type with every dict schema in it open."""
        return self._with_dicts_closed(False)

    def with_closed_dicts(self) -> ColumnType:
        """Returns this type with every dict schema in it closed."""
        return self._with_dicts_closed(True)

    def _with_dicts_closed(self, closed: bool) -> ColumnType:
        return self

    @classmethod
    def serialize_list(cls, type_list: list[ColumnType]) -> str:
        return json.dumps([t.as_dict() for t in type_list])

    def as_dict(self) -> dict:
        return {'_classname': self.__class__.__name__, **self._as_dict()}

    def _as_dict(self) -> dict:
        return {'nullable': self.nullable}

    @classmethod
    def deserialize(cls, type_str: str) -> ColumnType:
        type_dict = json.loads(type_str)
        return cls.from_dict(type_dict)

    @classmethod
    def deserialize_list(cls, type_list_str: str) -> list[ColumnType]:
        type_dict_list = json.loads(type_list_str)
        return [cls.from_dict(type_dict) for type_dict in type_dict_list]

    @classmethod
    def from_dict(cls, type_dict: dict) -> ColumnType:
        assert '_classname' in type_dict
        type_class = globals()[type_dict['_classname']]
        return type_class._from_dict(type_dict)

    @classmethod
    def _from_dict(cls, d: dict) -> ColumnType:
        """
        Default implementation: simply invoke c'tor
        """
        assert 'nullable' in d
        return cls(nullable=d['nullable'])  # type: ignore[call-arg]

    @classmethod
    def make_type(cls, t: Type) -> ColumnType:
        match t:
            case cls.Type.STRING:
                return StringType()
            case cls.Type.INT:
                return IntType()
            case cls.Type.FLOAT:
                return FloatType()
            case cls.Type.BOOL:
                return BoolType()
            case cls.Type.TIMESTAMP:
                return TimestampType()
            case cls.Type.JSON:
                return JsonType()
            case cls.Type.ARRAY:
                return ArrayType()
            case cls.Type.IMAGE:
                return ImageType()
            case cls.Type.VIDEO:
                return VideoType()
            case cls.Type.AUDIO:
                return AudioType()
            case cls.Type.DOCUMENT:
                return DocumentType()
            case cls.Type.DATE:
                return DateType()
            case cls.Type.UUID:
                return UUIDType()
            case cls.Type.BINARY:
                return BinaryType()
            case _:
                raise AssertionError(t)

    def __repr__(self) -> str:
        base_str = self._to_base_str()
        return f'{base_str} | None' if self.nullable else base_str

    def _to_base_str(self) -> str:
        """
        String representation of this type, disregarding nullability. Default implementation is type_name();
        subclasses may override.
        """
        return self.type_name()

    def type_name(self) -> str:
        """Return the name of this type without its parameters, such as `Json` for `Json[{'a': Int}]`."""
        return self._type.name[0] + self._type.name[1:].lower()

    def pretty_str(self) -> str:
        """Format this type for documentation, such as `pxt.String | None`."""
        return f'pxt.{self}'

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ColumnType) and self.matches(other) and self.nullable == other.nullable

    def __hash__(self) -> int:
        return hash((self._type, self.nullable))

    def is_supertype_of(self, other: ColumnType, ignore_nullable: bool = False, strict_json: bool = True) -> bool:
        self_ = self
        if not strict_json and self.is_json_type():
            # strict_json is turned off; erase the type schema
            self_ = JsonType(nullable=self_.nullable)
        if ignore_nullable:
            supertype = self_.supertype(other)
            if supertype is None:
                return False
            return supertype.matches(self_)
        else:
            return self_.supertype(other) == self_

    def matches(self, other: ColumnType) -> bool:
        """Two types match if they're equal, aside from nullability"""
        # Default: just compare base types (this works for all types whose only parameter is nullable)
        return self._type == other._type

    def supertype(self, other: ColumnType, for_inference: bool = False) -> ColumnType | None:
        """
        Returns the most specific type that is a supertype of both `self` and `other`.

        If `for_inference=True`, then we disallow certain type relationships that are technically correct, but may
        be confusing for schema inference during data imports.
        """
        if self == other:
            return self
        if self.matches(other):
            return self.copy(nullable=(self.nullable or other.nullable))

        if self.is_invalid_type():
            return other.copy(nullable=(self.nullable or other.nullable))
        if other.is_invalid_type():
            return self.copy(nullable=(self.nullable or other.nullable))

        if self.is_scalar_type() and other.is_scalar_type():
            t = self.Type.supertype(self._type, other._type, self.common_supertypes)
            if t is not None:
                return self.make_type(t).copy(nullable=(self.nullable or other.nullable))

        # If we see a mix of JSON and/or JSON-compatible scalar types, resolve to JSON.
        # (For JSON+JSON, we return None to allow JsonType to handle merging the type schemas.)
        if not for_inference and (
            (self.is_json_type() and other.is_scalar_json_type())
            or (self.is_scalar_json_type() and other.is_json_type())
            or (self.is_scalar_json_type() and other.is_scalar_json_type())
        ):
            return JsonType(nullable=(self.nullable or other.nullable))

        return None

    @classmethod
    def common_supertype(cls, types: Iterable[ColumnType], for_inference: bool = False) -> ColumnType | None:
        supertype: ColumnType | None = None
        for t in types:
            if supertype is None:
                supertype = t
            else:
                supertype = supertype.supertype(t, for_inference=for_inference)
            if supertype is None:
                return None
        return supertype

    @classmethod
    def infer_literal_type(
        cls, val: Any, nullable: bool = False, infer_json_type_schema: bool = True
    ) -> ColumnType | None:
        if val is None:
            return InvalidType(nullable=True)
        if isinstance(val, str):
            return StringType(nullable=nullable)
        if isinstance(val, bool):
            # We have to check bool before int, because isinstance(b, int) is True if b is a Python bool
            return BoolType(nullable=nullable)
        if isinstance(val, int):
            return IntType(nullable=nullable)
        if isinstance(val, float):
            return FloatType(nullable=nullable)
        # When checking types of dates / timestamps, be aware that a datetime is also a date,
        # but a date is not a datetime. So check for datetime first.
        if isinstance(val, datetime.datetime):
            return TimestampType(nullable=nullable)
        if isinstance(val, datetime.date):
            return DateType(nullable=nullable)
        if isinstance(val, uuid.UUID):
            return UUIDType(nullable=nullable)
        if isinstance(val, bytes):
            return BinaryType(nullable=nullable)
        if isinstance(val, PIL.Image.Image):
            return ImageType(width=val.width, height=val.height, mode=val.mode, nullable=nullable)
        if isinstance(val, np.ndarray):
            return ArrayType.from_literal(val, nullable=nullable)
        if isinstance(val, (list, tuple, dict, pydantic.BaseModel)):
            if infer_json_type_schema:
                return JsonType.from_literal(val, nullable=nullable)
            else:
                return JsonType(nullable=nullable)
        return None

    @classmethod
    def infer_common_literal_type(cls, vals: Iterable[Any]) -> ColumnType | None:
        """
        Returns the most specific type that is a supertype of all literals in `vals`. If no such type
        exists, returns None.

        Args:
            vals: A collection of literals.
        """
        inferred_type: ColumnType | None = None
        for val in vals:
            val_type = cls.infer_literal_type(val)
            if inferred_type is None:
                inferred_type = val_type
            else:
                inferred_type = inferred_type.supertype(val_type, for_inference=True)
            if inferred_type is None:
                return None
            if not inferred_type.has_supertype():
                return inferred_type
        return inferred_type

    @classmethod
    def from_python_type(
        cls, t: TypeForm, allow_builtin_types: bool = True, infer_pydantic_json: bool = False
    ) -> ColumnType | None:
        """
        Convert a Python type into a Pixeltable `ColumnType` instance.

        As in Python and Pydantic, a bare type such as `pxt.Int` is non-nullable; the nullable form is
        `pxt.Int | None`.

        Args:
            t: The Python type.
            allow_builtin_types: If True, then built-in types such as `str`, `int`, `float`, etc., will be
                allowed (as in UDF definitions). If False, then only Pixeltable types such as `pxt.String`,
                `pxt.Int`, etc., will be allowed (as in schema definitions). `Optional` designations will be
                allowed regardless.
            infer_pydantic_json: If True, accepts an extended set of built-ins (eg, Enum, Path) and returns the type to
                which pydantic.BaseModel.model_dump(mode='json') serializes it.
        """
        origin = typing.get_origin(t)
        type_args = typing.get_args(t)
        if origin in (typing.Union, types.UnionType):
            # Check if `t` has the form T | None.
            if len(type_args) == 2 and type(None) in type_args:
                # `t` is a type of the form T | None (equivalently, T | None or None | T).
                # We treat it as the underlying type but with nullable=True.
                underlying_py_type = type_args[0] if type_args[1] is type(None) else type_args[1]
                underlying = cls.from_python_type(
                    underlying_py_type, allow_builtin_types=allow_builtin_types, infer_pydantic_json=infer_pydantic_json
                )
                if underlying is not None:
                    return underlying.copy(nullable=True)
        elif origin is typing.Required or origin is typing.NotRequired:
            # Required[T]/NotRequired[T] mark a TypedDict field's key presence (recorded in __optional_keys__), so
            # the field's value type is simply T
            assert len(type_args) == 1
            return cls.from_python_type(type_args[0], allow_builtin_types=allow_builtin_types)
        elif origin is typing.Annotated:
            origin = type_args[0]
            parameters = type_args[1]
            if isinstance(parameters, ColumnType):
                return parameters.copy(nullable=False)
        else:
            # It's something other than T | None, a TypedDict field qualifier, or an explicitly annotated type.
            # for non-generic types, get_origin returns None, so we use the type itself as the origin
            origin = origin or t
            if isinstance(origin, type):
                if issubclass(origin, _PxtType):
                    # We always allow Pixeltable types
                    return origin.as_col_type(nullable=False)

                if is_typeddict(origin):
                    # We always allow TypedDicts
                    assert isinstance(origin, type)
                    return cls.__from_typed_dict(origin)

                if issubclass(origin, pydantic.BaseModel):
                    # We always allow Pydantic models
                    return cls.__from_pydantic_model_type(origin)

            # Everything else is allowed only if allow_builtin_types=True
            if allow_builtin_types:
                if origin is Literal and len(type_args) > 0:
                    # a `None` among the literals makes the inferred type nullable
                    return cls.infer_common_literal_type(type_args)
                if infer_pydantic_json and isinstance(t, type) and issubclass(t, enum.Enum):
                    return cls.infer_common_literal_type(member.value for member in t)
                if infer_pydantic_json and t is Path:
                    return StringType(nullable=False)
                if t is str:
                    return StringType(nullable=False)
                if t is int:
                    return IntType(nullable=False)
                if t is float:
                    return FloatType(nullable=False)
                if t is bool:
                    return BoolType(nullable=False)
                if t is datetime.datetime:
                    return TimestampType(nullable=False)
                if t is datetime.date:
                    return DateType(nullable=False)
                if t is uuid.UUID:
                    return UUIDType(nullable=False)
                if t is bytes:
                    return BinaryType(nullable=False)
                if t is PIL.Image.Image:
                    return ImageType(nullable=False)
                if origin is tuple:
                    return cls.__from_tuple_type(type_args)
                if isinstance(origin, type) and issubclass(origin, Sequence):
                    return cls.__from_list_type(type_args)
                if isinstance(origin, type) and issubclass(origin, Mapping):
                    # dict or Mapping that's not a TypedDict subclass; treat it is untyped JSON.
                    return JsonType(nullable=False)

        return None

    @classmethod
    def __from_tuple_type(cls, type_args: tuple) -> JsonType:
        # It's a type hint of the form `tuple[T1, T2, T3]` or `tuple[T, ...]`.
        # Technically this logic will also work for semi-variadic tuples (`tuple[T1, T2, ...]`) but Python
        # doesn't allow that syntax.
        if len(type_args) == 0:
            # treat unparameterized tuple as Json[(Json, ...)]
            return JsonType(JsonType.TypeSchema([], variadic_type=JsonType()), nullable=False)
        variadic_type = None
        if len(type_args) > 0 and type_args[-1] is Ellipsis:
            if len(type_args) == 1:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_TYPE, 'Invalid type schema: tuple with only `...` is not allowed'
                )
            variadic_type = type_args[-2]
            type_args = type_args[:-2]

        if Ellipsis in type_args:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_TYPE, 'Invalid type schema: `...` allowed only in last position'
            )

        return JsonType(
            JsonType.TypeSchema(
                type_spec=[cls.__from_python_type_or_exc(type_arg) for type_arg in type_args],
                variadic_type=cls.__from_python_type_or_exc(variadic_type) if variadic_type is not None else None,
            ),
            nullable=False,
        )

    @classmethod
    def __from_list_type(cls, type_args: tuple) -> JsonType:
        if len(type_args) > 1:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_TYPE,
                'Invalid type schema: `list` or `Sequence` must have at most one type argument',
            )
        if len(type_args) == 0 or type_args[0] is Any:
            # treat unparameterized list or list[Any] as Json[(Json, ...)]
            return JsonType(JsonType.TypeSchema([], variadic_type=JsonType()), nullable=False)
        return JsonType(
            JsonType.TypeSchema([], variadic_type=cls.__from_python_type_or_exc(type_args[0])), nullable=False
        )

    @classmethod
    def __from_python_type_or_exc(cls, t: TypeForm | None) -> ColumnType:
        col_type = cls.from_python_type(t)
        if col_type is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_TYPE,
                f'Python type found in type argument is not a valid Pixeltable type: {t!r}. Use a supported type, '
                f'{_TYPE_HINTS_STR}.',
                guide='udfs',
            )
        return col_type

    @classmethod
    def __from_typed_dict(cls, t: type) -> JsonType:
        # It's a subclass of `TypedDict`.
        try:
            field_types = typing.get_type_hints(t, include_extras=True)
        except NameError as e:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_TYPE, f'Cannot resolve the field types of TypedDict `{t.__name__}`: {e}'
            ) from e
        type_spec: dict[str, ColumnType] = {}
        optional_keys = set(getattr(t, '__optional_keys__', frozenset()))
        for key, value in field_types.items():
            # under `from __future__ import annotations`, __optional_keys__ ignores NotRequired and Required
            qualifier = typing.get_origin(value)
            if qualifier is typing.NotRequired:
                optional_keys.add(key)
            elif qualifier is typing.Required:
                optional_keys.discard(key)
            col_type = cls.from_python_type(value)
            if col_type is None:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_TYPE,
                    f'Field {key!r} in TypedDict `{t.__name__}` is not a valid Pixeltable type: {value!r}. Declare it '
                    f'with a supported type, {_TYPE_HINTS_STR}.',
                    guide='udfs',
                )
            type_spec[key] = col_type
        return JsonType(
            JsonType.TypeSchema(type_spec=type_spec, optional_keys=frozenset(optional_keys)),
            nullable=False,
            pretty_print_name=t.__name__,
        )

    @classmethod
    def __from_pydantic_model_type(cls, t: type[pydantic.BaseModel]) -> JsonType:
        fields: dict[str, ColumnType] = {}
        for name, info in t.model_fields.items():
            col_type = cls.from_python_type(info.annotation)
            if col_type is None:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_TYPE,
                    f'Field {name!r} in Pydantic model `{t.__name__}` is not a valid Pixeltable type: '
                    f'{info.annotation!r}. Declare it with a supported type, {_TYPE_HINTS_STR}.',
                    guide='udfs',
                )
            fields[name] = col_type
        optional_keys = frozenset(name for name, info in t.model_fields.items() if not info.is_required())
        return JsonType(
            JsonType.TypeSchema(type_spec=fields, optional_keys=optional_keys),
            nullable=False,
            pretty_print_name=t.__name__,
        )

    @classmethod
    def normalize_type(cls, t: ColumnType | TypeForm, allow_builtin_types: bool = True) -> ColumnType:
        """
        Convert any type recognizable by Pixeltable to its corresponding ColumnType.
        """
        if isinstance(t, ColumnType):
            return t
        col_type = cls.from_python_type(t, allow_builtin_types)
        if col_type is None:
            cls.__raise_exc_for_invalid_type(t)
        return col_type

    __TYPE_SUGGESTIONS: ClassVar[list[tuple[type, str]]] = [
        (str, 'pxt.String'),
        (bool, 'pxt.Bool'),
        (int, 'pxt.Int'),
        (float, 'pxt.Float'),
        (datetime.datetime, 'pxt.Timestamp'),
        (datetime.date, 'pxt.Date'),
        (uuid.UUID, 'pxt.UUID'),
        (PIL.Image.Image, 'pxt.Image'),
        (bytes, 'pxt.Binary'),
        (Sequence, 'pxt.Json'),
        (Mapping, 'pxt.Json'),
    ]

    @classmethod
    def __raise_exc_for_invalid_type(cls, t: TypeForm) -> None:
        for builtin_type, suggestion in cls.__TYPE_SUGGESTIONS:
            if t is builtin_type or (isinstance(t, type) and issubclass(t, builtin_type)):
                name = t.__name__ if t.__module__ == 'builtins' else f'{t.__module__}.{t.__name__}'
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_TYPE,
                    f'Standard Python type `{name}` cannot be used here; use `{suggestion}` instead',
                )
        raise excs.RequestError(
            excs.ErrorCode.INVALID_TYPE,
            f'Unknown type: {t!r}. Use a Pixeltable type, such as `pxt.String` or `pxt.Float`.',
            guide='tables',
        )

    @classmethod
    def from_json_schema(cls, schema: dict[str, Any]) -> ColumnType | None:
        # We first express the JSON schema as a Python type, and then convert it to a Pixeltable type.
        # TODO: Is there a meaningful fallback if one of these operations fails? (Maybe another use case for a pxt Any
        #     type?)
        py_type = cls.__json_schema_to_py_type(schema)
        return cls.from_python_type(py_type) if py_type is not None else None

    @classmethod
    def __json_schema_to_py_type(cls, schema: dict[str, Any]) -> TypeForm | None:
        if 'type' in schema:
            if schema['type'] == 'null':
                return type(None)
            if schema['type'] == 'string':
                return str
            if schema['type'] == 'integer':
                return int
            if schema['type'] == 'number':
                return float
            if schema['type'] == 'boolean':
                return bool
            if schema['type'] in ('array', 'object'):
                return list
        elif 'anyOf' in schema:
            # We need to explicitly type `subscripts` as `Any` due to a silly mypy subscripting bug
            subscripts: Any = tuple(cls.__json_schema_to_py_type(subschema) for subschema in schema['anyOf'])
            if all(subscript is not None for subscript in subscripts):
                return Union[subscripts]

        return None

    def validate_literal(self, val: Any) -> None:
        """Raise TypeError if val is not a valid literal for this type"""
        if val is None:
            if not self.nullable:
                raise TypeError('Expected non-None value')
            else:
                return
        self._validate_literal(val)

    def validate_media(self, val: Any) -> None:
        """
        Raise TypeError if val is not a path to a valid media file (or a valid in-memory byte sequence) for this type
        """
        if self.is_media_type():
            raise NotImplementedError(f'validate_media() not implemented for {self.__class__.__name__}')

    def _validate_file_path(self, val: Any) -> None:
        """Raises TypeError if not a valid local file path or not a path/byte sequence"""
        if isinstance(val, str):
            path = parse_local_file_path(val)
            if path is not None and not path.is_file():
                raise TypeError(f'File not found: {path}')
        elif not isinstance(val, bytes):
            raise TypeError(f'expected file path or bytes, got {type(val)}')

    @abc.abstractmethod
    def _validate_literal(self, val: Any) -> None:
        """Raise TypeError if val is not a valid literal for this type"""

    def _create_literal(self, val: Any) -> Any:
        """Create a literal of this type from val, including any needed conversions.
        val is guaranteed to be non-None"""
        return val

    def create_literal(self, val: Any) -> Any:
        """Create a literal of this type from val or raise TypeError if not possible"""
        if val is not None:
            if isinstance(val, enum.Enum):
                # an enum member is stored as its underlying value
                val = val.value
            if isinstance(val, Path):
                # normalize a filesystem path to its string form, so a pathlib.Path (e.g. from a pydantic field
                # typed Path) is treated like the equivalent str path
                val = str(val)
            val = self._create_literal(val)

        self.validate_literal(val)
        return val

    def print_value(self, val: Any) -> str:
        return str(val)

    def is_scalar_type(self) -> bool:
        return self._type in self.scalar_types

    def is_scalar_json_type(self) -> bool:
        return self._type in self.scalar_json_types

    def is_numeric_type(self) -> bool:
        return self._type in self.numeric_types

    def is_invalid_type(self) -> bool:
        return self._type == self.Type.INVALID

    def is_string_type(self) -> bool:
        return self._type == self.Type.STRING

    def is_int_type(self) -> bool:
        return self._type == self.Type.INT

    def is_float_type(self) -> bool:
        return self._type == self.Type.FLOAT

    def is_bool_type(self) -> bool:
        return self._type == self.Type.BOOL

    def is_timestamp_type(self) -> bool:
        return self._type == self.Type.TIMESTAMP

    def is_date_type(self) -> bool:
        return self._type == self.Type.DATE

    def is_uuid_type(self) -> bool:
        return self._type == self.Type.UUID

    def is_json_type(self) -> bool:
        return self._type == self.Type.JSON

    def is_array_type(self) -> bool:
        return self._type == self.Type.ARRAY

    def is_binary_type(self) -> bool:
        return self._type == self.Type.BINARY

    def is_image_type(self) -> bool:
        return self._type == self.Type.IMAGE

    def is_video_type(self) -> bool:
        return self._type == self.Type.VIDEO

    def is_audio_type(self) -> bool:
        return self._type == self.Type.AUDIO

    def is_document_type(self) -> bool:
        return self._type == self.Type.DOCUMENT

    def is_media_type(self) -> bool:
        # types that refer to external media files
        return self.is_image_type() or self.is_video_type() or self.is_audio_type() or self.is_document_type()

    def needs_cell_materialization(self) -> bool:
        """True if this type requires cell materialization/reconstruction"""
        return self.is_array_type() or self.is_json_type() or self.is_binary_type()

    def to_sa_type(self) -> sql.types.TypeEngine:
        """
        Return corresponding SQLAlchemy type.
        """
        return to_sa_type(self._type)

    def to_json_schema(self) -> dict[str, Any]:
        if self.nullable:
            return {'anyOf': [self._to_json_schema(), {'type': 'null'}]}
        else:
            return self._to_json_schema()

    def _to_json_schema(self) -> dict[str, Any]:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_TYPE,
            f'Pixeltable type {self} is not a valid JSON type; the valid ones are String, Int, Float, Bool, UUID, '
            'Array and Json.',
            guide='udfs',
        )

    def to_pydantic_type(self) -> Any:
        """Return the nominal Python type used to represent values of this column type in a Pydantic field type."""
        assert self._type is not self.Type.INVALID
        py_type: Any
        match self._type:
            case self.Type.STRING:
                py_type = str
            case self.Type.INT:
                py_type = int
            case self.Type.FLOAT:
                py_type = float
            case self.Type.BOOL:
                py_type = bool
            case self.Type.TIMESTAMP:
                py_type = datetime.datetime
            case self.Type.DATE:
                py_type = datetime.date
            case self.Type.UUID:
                py_type = uuid.UUID
            case self.Type.BINARY:
                py_type = bytes
            case self.Type.JSON:
                py_type = Any
            case self.Type.ARRAY:
                py_type = list
            case self.Type.IMAGE | self.Type.VIDEO | self.Type.AUDIO | self.Type.DOCUMENT:
                py_type = str
            # leave out a catch-all to surface bugs more easily
        if self.nullable:
            return typing.Optional[py_type]
        return py_type

    @classmethod
    def from_np_dtype(cls, dtype: np.dtype, nullable: bool) -> ColumnType | None:
        """
        Return pixeltable type corresponding to a given simple numpy dtype
        """
        if np.issubdtype(dtype, np.integer):
            return IntType(nullable=nullable)

        if np.issubdtype(dtype, np.floating):
            return FloatType(nullable=nullable)

        if dtype == np.bool_:
            return BoolType(nullable=nullable)

        if np.issubdtype(dtype, np.str_):
            return StringType(nullable=nullable)

        if np.issubdtype(dtype, np.character):
            return StringType(nullable=nullable)

        if np.issubdtype(dtype, np.datetime64):
            unit, _ = np.datetime_data(dtype)
            if unit in ('D', 'M', 'Y'):
                return DateType(nullable=nullable)
            else:
                return TimestampType(nullable=nullable)

        return None

    @classmethod
    def from_sa_type(cls, sa_type: sql.types.TypeEngine, nullable: bool) -> ColumnType | None:
        """
        Return the pixeltable type corresponding to a SQLAlchemy type, or None if there is no mapping.

        The inverse of `to_sa_type()`; used to infer a schema from an external SQL source.
        """
        if isinstance(sa_type, sql.types.Boolean):
            return BoolType(nullable=nullable)
        if isinstance(sa_type, sql.types.Integer):
            return IntType(nullable=nullable)
        if isinstance(sa_type, (sql.types.Numeric, sql.types.Float)):
            return FloatType(nullable=nullable)
        if isinstance(sa_type, sql.types.DateTime):
            return TimestampType(nullable=nullable)
        if isinstance(sa_type, sql.types.Date):
            return DateType(nullable=nullable)
        if isinstance(sa_type, sql.types.Uuid):
            return UUIDType(nullable=nullable)
        if isinstance(sa_type, sql.types.LargeBinary):
            return BinaryType(nullable=nullable)
        if isinstance(sa_type, sql.types.JSON):
            return JsonType(nullable=nullable)
        if isinstance(sa_type, sql.types.String):
            return StringType(nullable=nullable)
        return None


_SA_TYPE_MAP: dict[ColumnType.Type, sql.types.TypeEngine] = {
    ColumnType.Type.INVALID: sql.types.NullType(),
    ColumnType.Type.STRING: sql.String(),
    ColumnType.Type.INT: sql.BigInteger(),
    ColumnType.Type.FLOAT: sql.Float(),
    ColumnType.Type.BOOL: sql.Boolean(),
    ColumnType.Type.TIMESTAMP: sql.TIMESTAMP(timezone=True),
    ColumnType.Type.DATE: sql.Date(),
    ColumnType.Type.UUID: sql.UUID(as_uuid=True),
    ColumnType.Type.BINARY: sql.LargeBinary(),
    ColumnType.Type.JSON: sql.dialects.postgresql.JSONB(),
    ColumnType.Type.ARRAY: sql.LargeBinary(),
    ColumnType.Type.IMAGE: sql.String(),
    ColumnType.Type.VIDEO: sql.String(),
    ColumnType.Type.AUDIO: sql.String(),
    ColumnType.Type.DOCUMENT: sql.String(),
}


def to_sa_type(t: ColumnType.Type) -> sql.types.TypeEngine:
    return _SA_TYPE_MAP[t]


class InvalidType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.INVALID, nullable=nullable)

    def print_value(self, val: Any) -> str:
        return str(val)

    def _validate_literal(self, val: Any) -> None:
        raise AssertionError()


class StringType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.STRING, nullable=nullable)

    def has_supertype(self) -> bool:
        return not self.nullable

    def _to_json_schema(self) -> dict[str, Any]:
        return {'type': 'string'}

    def print_value(self, val: Any) -> str:
        return f"'{val}'"

    def _validate_literal(self, val: Any) -> None:
        if not isinstance(val, str):
            raise TypeError(f'Expected string, got {val.__class__.__name__}')

    def _create_literal(self, val: Any) -> Any:
        # Replace null byte within python string with space to avoid issues with Postgres.
        # Use a space to avoid merging words.
        # TODO(orm): this will also be an issue with JSON inputs, would space still be a good replacement?
        if isinstance(val, str) and '\x00' in val:
            return val.replace('\x00', ' ')
        return val


class IntType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.INT, nullable=nullable)

    def _to_json_schema(self) -> dict[str, Any]:
        return {'type': 'integer'}

    def _validate_literal(self, val: Any) -> None:
        # bool is a subclass of int, so we need to check for it
        # explicitly first
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f'Expected int, got {val.__class__.__name__}')


class FloatType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.FLOAT, nullable=nullable)

    def _to_json_schema(self) -> dict[str, Any]:
        return {'type': 'number'}

    def _validate_literal(self, val: Any) -> None:
        if not isinstance(val, float):
            raise TypeError(f'Expected float, got {val.__class__.__name__}')

    def _create_literal(self, val: Any) -> Any:
        if isinstance(val, int):
            return float(val)
        return val


class BoolType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.BOOL, nullable=nullable)

    def _to_json_schema(self) -> dict[str, Any]:
        return {'type': 'boolean'}

    def _validate_literal(self, val: Any) -> None:
        if not isinstance(val, bool):
            raise TypeError(f'Expected bool, got {val.__class__.__name__}')

    def _create_literal(self, val: Any) -> Any:
        if isinstance(val, int):
            return bool(val)
        return val


class TimestampType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.TIMESTAMP, nullable=nullable)

    def has_supertype(self) -> bool:
        return not self.nullable

    def _validate_literal(self, val: Any) -> None:
        if not isinstance(val, datetime.datetime):
            raise TypeError(f'Expected datetime.datetime, got {val.__class__.__name__}')

    def _create_literal(self, val: Any) -> Any:
        from pixeltable.env import Env  # local import to avoid circular imports

        if isinstance(val, str):
            val = datetime.datetime.fromisoformat(val)
        # Place naive timestamps in the default time zone
        if isinstance(val, datetime.datetime) and val.tzinfo is None:
            return val.replace(tzinfo=Env.get().default_time_zone)
        return val


class DateType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.DATE, nullable=nullable)

    def has_supertype(self) -> bool:
        return not self.nullable

    def _validate_literal(self, val: Any) -> None:
        if not isinstance(val, datetime.date):
            raise TypeError(f'Expected datetime.date, got {val.__class__.__name__}')

    def _create_literal(self, val: Any) -> Any:
        if isinstance(val, str):
            return datetime.datetime.fromisoformat(val).date()
        if isinstance(val, datetime.date):
            return val
        return val


class UUIDType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.UUID, nullable=nullable)

    def has_supertype(self) -> bool:
        return not self.nullable

    def _to_json_schema(self) -> dict[str, Any]:
        return {'type': 'string', 'format': 'uuid'}

    def print_value(self, val: Any) -> str:
        return f"'{val}'"

    def type_name(self) -> str:
        return 'UUID'

    def _validate_literal(self, val: Any) -> None:
        if not isinstance(val, uuid.UUID):
            raise TypeError(f'Expected uuid.UUID, got {val.__class__.__name__}')

    def _create_literal(self, val: Any) -> Any:
        if isinstance(val, str):
            return uuid.UUID(val)
        return val


class BinaryType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.BINARY, nullable=nullable)

    def _to_base_str(self) -> str:
        return 'Binary'

    def _validate_literal(self, val: Any) -> None:
        if not isinstance(val, bytes):
            raise TypeError(f'Expected `bytes`, got `{val.__class__.__name__}`')


class JsonType(ColumnType):
    type_schema: TypeSchema | None

    # pretty_print_name is used only for generating clean documentation; it is not stored in the catalog.
    # It preserves the name of the `TypedDict` used to define this `JsonType` (if there is one), so that the
    # `TypedDict` can be printed in the docs rather than the fully expanded Json type.
    # (Compare: `MyTypedDict` vs `Json[{'field1': String, 'field2': Int, 'field3': {'subfield': Float}}]`, etc.)
    pretty_print_name: str | None

    def __init__(
        self, type_schema: TypeSchema | None = None, nullable: bool = False, pretty_print_name: str | None = None
    ):
        super().__init__(self.Type.JSON, nullable=nullable)
        self.type_schema = type_schema
        self.pretty_print_name = pretty_print_name

    def pretty_str(self) -> str:
        return super().pretty_str() if self.pretty_print_name is None else self.pretty_print_name

    @classmethod
    def from_json_type_arg(cls, json_type_arg: Any) -> JsonType:
        """
        Constructs a JsonType instance from a type argument, i.e., a value `T` that appears in a type hint of the form
        `Json[T]`. It must be one of the following:

        - A Python type that represents a JsonType instance: either a `TypedDict` subclass, a `pydantic.BaseModel`
            subclass, or a type hint of the form `list[T]` or `tuple[T1, T2, ...]` (ellipsis optional), where all of
            the contained types are valid Pixeltable types. In all such cases, the interpretation is identical to
            the same type appearing without the `Json[]` wrapper.
        - A "convenience" list, tuple, or dictionary, directly specifying the type schema. The values/elements of
            the list, tuple, or dictionary may themselves be either valid types or convenience structures.
        """
        if json_type_arg is None:
            return JsonType()  # untyped JSON

        result = cls.from_json_type_arg_r(json_type_arg)
        if not isinstance(result, JsonType):
            raise ValueError(
                f'Invalid type schema: type argument does not represent a valid JSON type: {json_type_arg}. '
                '`pxt.Json[...]` takes a TypedDict, a Pydantic model, `list[...]`, `tuple[...]` or a dict of types, '
                "such as `{'a': pxt.Int}`; a scalar column takes its own type, such as `pxt.Int`."
            )
        return result

    @classmethod
    def from_json_type_arg_r(cls, json_type_arg: Any) -> ColumnType:
        """
        Recursive helper for `from_json_type_arg`. The primary difference is that `from_json_type_arg_r` may return
        types other than `JsonType`: they may appear nested inside a `Json[]` type argument, but not at top level.
        (To appreciate the difference: `Json[{'a': int}]` is valid, but `Json[int]` is not.)
        """
        if isinstance(json_type_arg, list):
            # Convenience list, such as `[Int]`, interpreted as a pure-variadic tuple.
            if len(json_type_arg) != 1:
                raise ValueError(
                    f'Invalid type schema: expected a single-item list; got a list of length {len(json_type_arg)}'
                )
            return JsonType(JsonType.TypeSchema(type_spec=[], variadic_type=cls.from_json_type_arg_r(json_type_arg[0])))

        if isinstance(json_type_arg, tuple):
            # Convenience tuple, such as `(String, Int, Float)` or `(String, Int, ...)`. A single ellipsis is
            # allowed only in last position.
            variadic_type = None
            if len(json_type_arg) > 0 and json_type_arg[-1] is Ellipsis:
                if len(json_type_arg) == 1:
                    raise ValueError('Invalid type schema: tuple with only `...` is not allowed')
                variadic_type = json_type_arg[-2]
                fixed_types = json_type_arg[:-2]
            else:
                variadic_type = None
                fixed_types = json_type_arg

            if Ellipsis in fixed_types or variadic_type is Ellipsis:
                raise ValueError('Invalid type schema: `...` allowed only in last position')

            return JsonType(
                JsonType.TypeSchema(
                    type_spec=[cls.from_json_type_arg_r(item) for item in fixed_types],
                    variadic_type=cls.from_json_type_arg_r(variadic_type) if variadic_type is not None else None,
                )
            )

        if isinstance(json_type_arg, dict):
            # Convenience dictionary; all keys are assumed to be required.
            type_spec: dict[str, ColumnType] = {}
            for key, value in json_type_arg.items():
                if not isinstance(key, str):
                    raise ValueError(
                        f'Invalid type schema: expected keys of type `str`; got type `{type(key).__name__}`'
                    )
                type_spec[key] = cls.from_json_type_arg_r(value)
            return JsonType(JsonType.TypeSchema(type_spec))

        # Anything else: Convert it to a ColumnType instance in the usual fashion.
        result = ColumnType.from_python_type(json_type_arg)
        if result is None:
            raise ValueError(
                f'Invalid type schema: type argument contains an invalid Pixeltable type: {json_type_arg}. Use a '
                f'supported type, {_TYPE_HINTS_STR}.'
            )
        return result

    def copy(self, nullable: bool) -> ColumnType:
        return JsonType(type_schema=self.type_schema, nullable=nullable)

    def array_element_type(self) -> ColumnType | None:
        """The element type of a json array type."""
        if self.type_schema is None or not isinstance(self.type_schema.type_spec, list):
            # Not a typed json array
            return None
        if self.type_schema.variadic_type is not None:
            # a variadic list
            return self.type_schema.variadic_type
        if len(self.type_schema.type_spec) > 0:
            # a fixed tuple
            return ColumnType.common_supertype(self.type_schema.type_spec)
        return None

    def matches(self, other: ColumnType) -> bool:
        return isinstance(other, JsonType) and self.type_schema == other.type_schema

    def _to_json_schema(self) -> dict[str, Any]:
        if self.type_schema is None:
            return {}
        else:
            return self.type_schema.to_json_schema()

    def _as_dict(self) -> dict:
        result = super()._as_dict()
        if self.type_schema is not None:
            result.update({'type_schema': self.type_schema.as_dict()})
        return result

    @classmethod
    def _from_dict(cls, d: dict) -> ColumnType:
        type_schema = d.get('type_schema')
        return cls(
            type_schema=JsonType.TypeSchema.from_dict(type_schema) if type_schema is not None else None,
            nullable=d['nullable'],
        )

    def print_value(self, val: Any) -> str:
        val_type = self.infer_literal_type(val)
        if val_type is None:
            return super().print_value(val)
        if val_type == self:
            return str(val)
        return val_type.print_value(val)

    @classmethod
    def from_literal(
        cls, val: list | tuple | dict[str, Any] | pydantic.BaseModel, nullable: bool = False
    ) -> JsonType | None:
        """
        Returns a JsonType whose type schema corresponds to the structure of the given literal. If the literal
        contains None values, then the type schema will have InvalidType instances.
        """
        if isinstance(val, tuple):
            val = list(val)
        if isinstance(val, pydantic.BaseModel):
            val = val.model_dump()

        if cls.__find_invalid_json_element(val) is not None:
            return None

        type_schema: JsonType.TypeSchema
        if isinstance(val, (list, tuple)):
            type_schema = JsonType.TypeSchema(type_spec=[cls.infer_literal_type(item) for item in val])
        else:
            type_schema = JsonType.TypeSchema(
                type_spec={key: cls.infer_literal_type(value) for key, value in val.items()}, closed=True
            )

        return JsonType(type_schema, nullable)

    def _with_dicts_closed(self, closed: bool) -> JsonType:
        if self.type_schema is None:
            return self
        schema = self.type_schema
        if isinstance(schema.type_spec, dict):
            type_spec = {k: t._with_dicts_closed(closed) for k, t in schema.type_spec.items()}
            schema = JsonType.TypeSchema(type_spec, optional_keys=schema.optional_keys, closed=closed)
        else:
            variadic_type = None if schema.variadic_type is None else schema.variadic_type._with_dicts_closed(closed)
            items = [t._with_dicts_closed(closed) for t in schema.type_spec]
            schema = JsonType.TypeSchema(items, variadic_type=variadic_type)
        return JsonType(schema, nullable=self.nullable, pretty_print_name=self.pretty_print_name)

    @staticmethod
    def value_supertype(a: ColumnType, b: ColumnType) -> ColumnType:
        """The supertype of two types of a value in a JSON schema; untyped Json if they have no other supertype."""
        supertype = a.supertype(b)
        return supertype if supertype is not None else JsonType(nullable=a.nullable or b.nullable)

    def _validate_literal(self, val: Any) -> None:
        if isinstance(val, tuple):
            val = list(val)
        if isinstance(val, pydantic.BaseModel):
            val = val.model_dump()
        invalid = self.__find_invalid_json_element(val)
        if invalid is not None:
            path, descr = invalid
            location = f' at `{path}`' if path != '' else ''
            raise TypeError(
                f'That literal is not a valid Pixeltable JSON object: found {descr}{location}. A Json value can '
                'contain dicts with string keys, lists, strings, numbers, booleans, None, images, NumPy arrays and '
                'bytes; convert other values first, such as a `datetime` with `isoformat()`.'
            )
        if self.type_schema is not None:
            self.type_schema.validate_literal(val)

    @classmethod
    def __find_invalid_json_element(cls, val: Any) -> tuple[str, str] | None:
        """Return the path and a description of the first element of val that Json doesn't support, or None."""
        if val is None or isinstance(val, (str, int, float, bool, PIL.Image.Image, bytes)):
            return None
        if isinstance(val, np.ndarray):
            if val.dtype.type in ARRAY_SUPPORTED_NUMPY_DTYPES:
                return None
            return '', f'an array of dtype `{val.dtype}`'
        if isinstance(val, (list, tuple, dict)):
            for k, v in val.items() if isinstance(val, dict) else enumerate(val):
                if isinstance(val, dict) and not isinstance(k, str):
                    return '', f'a dict key of type `{type(k).__name__}`'
                invalid = cls.__find_invalid_json_element(v)
                if invalid is not None:
                    path, descr = invalid
                    return f'[{k!r}]{path}', descr
            return None
        return '', f'a value of type `{type(val).__name__}`'

    def _create_literal(self, val: Any) -> Any:
        if isinstance(val, tuple):
            val = list(val)
        if isinstance(val, pydantic.BaseModel):
            return val.model_dump()
        return val

    def supertype(self, other: ColumnType, for_inference: bool = False) -> JsonType | None:
        # Try using the (much faster) supertype logic in ColumnType first. That will work if, for example, the types
        # are identical except for nullability. If that doesn't work and both types are JsonType, then we will need to
        # merge their schemas.
        basic_supertype = super().supertype(other)
        if basic_supertype is not None:
            assert isinstance(basic_supertype, JsonType)
            return basic_supertype

        if not isinstance(other, JsonType):
            return None

        superschema = (
            None
            if self.type_schema is None or other.type_schema is None
            else self.type_schema.superschema(other.type_schema)
        )
        return JsonType(type_schema=superschema, nullable=(self.nullable or other.nullable))

    def _to_base_str(self) -> str:
        if self.type_schema is None:
            return 'Json'
        else:
            return f'Json[{self.type_schema!r}]'

    @dataclasses.dataclass(frozen=True)
    class TypeSchema:
        """
        A type schema for a JsonType instance. If this appears in a JsonType, it indicates one of three things:

        - A fixed-length tuple; in this case, type_spec is a list of the types in the tuple.
        - A variadic tuple; in this case, variadic_type is not None, and represents the type of the variadic elements.
            Mixed tuples are allowed, in which case type_spec will be a list of the initial fixed types.
            Example: `Json[(str, int, float, ...)]` would have type_spec = [StringType(), IntType()] and
                variadic_type = FloatType(). (All nullable.)
        - A typed dictionary; in this case, type_spec is a dict mapping keys to their types, and optional_keys may
            have elements indicating which keys are optional. Dictionary schemas may be open (allowing keys the
            schema doesn't declare) or closed (disallowing them).
        """

        type_spec: list[ColumnType] | dict[str, ColumnType]
        variadic_type: ColumnType | None = None
        optional_keys: frozenset[str] = frozenset()
        closed: bool = False

        def __post_init__(self) -> None:
            if isinstance(self.type_spec, list):
                assert all(col_type is not None for col_type in self.type_spec), self.type_spec
            else:
                assert all(col_type is not None for col_type in self.type_spec.values()), self.type_spec
            assert self.variadic_type is None or isinstance(self.variadic_type, ColumnType), self.variadic_type
            assert self.optional_keys is None or isinstance(self.optional_keys, frozenset), self.optional_keys
            assert not self.closed or isinstance(self.type_spec, dict), self.type_spec

        def validate_literal(self, val: Any) -> None:
            if isinstance(self.type_spec, list):
                if not isinstance(val, list):
                    raise TypeError(f'Expected a list; got `{val.__class__.__name__}`')
                if len(val) < len(self.type_spec):
                    qualifier = 'exactly' if self.variadic_type is None else 'at least'
                    raise TypeError(
                        f'Too few items in list: expected {qualifier} {len(self.type_spec)}; got {len(val)}'
                    )
                if len(val) > len(self.type_spec) and self.variadic_type is None:
                    raise TypeError(f'Too many items in list: expected exactly {len(self.type_spec)}; got {len(val)}')
                for i, item in enumerate(val):
                    if i < len(self.type_spec):
                        expected_type = self.type_spec[i]
                    else:
                        expected_type = self.variadic_type
                    expected_type.validate_literal(item)
            else:
                if not isinstance(val, dict):
                    raise TypeError(f'Expected a dict; got `{val.__class__.__name__}`')
                for key, expected_type in self.type_spec.items():
                    if key in val:
                        expected_type.validate_literal(val[key])
                    elif key not in self.optional_keys:
                        raise TypeError(f'Missing required key: {key!r}')
                if self.closed:
                    for key in val:
                        if key not in self.type_spec:
                            raise TypeError(f'Unexpected key: {key!r}')

        def to_json_schema(self) -> dict[str, Any]:
            # additionalProperties is False even for open schemas, a requirement of strict tool calling (which LLM tool
            # parameters use)
            json_schema: dict[str, Any]

            if isinstance(self.type_spec, list):
                json_schema = {'type': 'array'}
                if len(self.type_spec) > 0:
                    json_schema['prefixItems'] = [t.to_json_schema() for t in self.type_spec]
                json_schema['items'] = False if self.variadic_type is None else self.variadic_type.to_json_schema()

            else:
                json_schema = {
                    'type': 'object',
                    'properties': {k: t.to_json_schema() for k, t in self.type_spec.items()},
                    'additionalProperties': False,
                }
                required = [k for k in self.type_spec if k not in self.optional_keys]
                if len(required) > 0:
                    json_schema['required'] = required

            return json_schema

        def __eq__(self, other: object) -> bool:
            return (
                isinstance(other, JsonType.TypeSchema)
                and self.type_spec == other.type_spec
                and self.variadic_type == other.variadic_type
                and self.optional_keys == other.optional_keys
                and self.closed == other.closed
            )

        def __hash__(self) -> int:
            type_spec_hash = (
                hash(tuple(self.type_spec))
                if isinstance(self.type_spec, list)
                else hash(frozenset(self.type_spec.items()))
            )
            return hash((type_spec_hash, self.variadic_type, self.optional_keys, self.closed))

        def __repr__(self) -> str:
            if isinstance(self.type_spec, list):
                reprs = [repr(t) for t in self.type_spec]
                if self.variadic_type is not None:
                    reprs.append(repr(self.variadic_type))
                    reprs.append('...')
                type_spec_str = ', '.join(reprs)
                if len(reprs) == 1:
                    type_spec_str += ','  # add trailing comma for single-item tuples
                return f'({type_spec_str})'
            else:
                r = repr(self.type_spec)
                if len(self.optional_keys) > 0:
                    r += f', optional_keys={sorted(self.optional_keys)}'
                if self.closed:
                    r += ', closed=True'
                return r

        def superschema(self, other: JsonType.TypeSchema) -> JsonType.TypeSchema | None:
            """
            Returns the most specific schema that is a superschema of both, or None if there is none.

            For two dict schemas, a key that both declare gets the supertype of its two types (untyped Json if there
            is none) and is required only if both require it. A key that only one declares is kept, as optional, if
            the other is closed, and dropped if it is open. The result is closed only if both are.
            """
            if self == other:
                return self

            if isinstance(self.type_spec, list) and isinstance(other.type_spec, list):
                variadic_type: ColumnType | None = None
                if self.variadic_type is not None:
                    variadic_type = self.variadic_type
                    if other.variadic_type is not None:
                        variadic_type = variadic_type.supertype(other.variadic_type)
                        if variadic_type is None:
                            return None  # incompatible variadic types
                else:
                    variadic_type = other.variadic_type

                joined_list: list[ColumnType] = []
                a, b = self.type_spec, other.type_spec
                if len(a) > len(b):
                    a, b = b, a  # ensure that `a` is always the shorter type_spec
                for item_a, item_b in itertools.zip_longest(a, b):
                    assert item_b is not None  # since `a` was chosen to be the shorter type_spec
                    if item_a is None:
                        assert isinstance(item_b, ColumnType)
                        # We're past the end of a's type args. The supertype will still be valid as long as
                        # the type of item_b can be incorporated into the variadic type. This may result in a
                        # variadic parameter in the supertype where none exists in either subtype.
                        # Example of how this can happen:
                        #     schema of a: (int, int)
                        #     schema of b: (int, int, int, int)
                        #     superschema: (int, int, int, ...)  (representing a variadic int of minimum length 2)
                        #     There is no fixed-type schema that is a supertype of both a and b, but the variadic
                        #     schema (int, int, int, ...) matches both, and is the most specific schema that does so.
                        if variadic_type is None:
                            variadic_type = item_b
                        else:
                            variadic_type = variadic_type.supertype(item_b)
                            if variadic_type is None:
                                return None  # existing variadic type is incompatible with the extra item_other
                    else:
                        item_supertype = item_a.supertype(item_b)
                        if item_supertype is None:
                            return None  # incompatible types in this position
                        joined_list.append(item_supertype)

                return JsonType.TypeSchema(type_spec=joined_list, variadic_type=variadic_type)

            if isinstance(self.type_spec, dict) and isinstance(other.type_spec, dict):
                # If a key is optional in either self or other, it's optional in the supertype.
                optional_keys = set(self.optional_keys | other.optional_keys)
                joined_dict: dict[str, ColumnType] = {}
                for key in [*self.type_spec, *(k for k in other.type_spec if k not in self.type_spec)]:
                    if key in self.type_spec and key in other.type_spec:
                        joined_dict[key] = JsonType.value_supertype(self.type_spec[key], other.type_spec[key])
                    else:
                        # The key is declared on one side only. If the other side is open, its values may have the
                        # key with any type, so it's left undeclared; if closed, they don't have it, so it's optional.
                        type_ = self.type_spec[key] if key in self.type_spec else other.type_spec[key]
                        other_closed = other.closed if key in self.type_spec else self.closed
                        if other_closed:
                            joined_dict[key] = type_
                            optional_keys.add(key)

                return JsonType.TypeSchema(
                    type_spec=joined_dict,
                    optional_keys=frozenset(k for k in joined_dict if k in optional_keys),
                    closed=self.closed and other.closed,
                )

            return None

        def as_dict(self) -> dict[str, Any]:
            type_spec_d: list | dict
            type_spec_key_order: list[str] | None = None
            if isinstance(self.type_spec, list):
                type_spec_d = [t.as_dict() for t in self.type_spec]
            else:
                type_spec_d = {k: t.as_dict() for k, t in self.type_spec.items()}
                # Postgres JSONB does not necessarily preserve the dictionary key ordering. We need to separately
                # preserve it in order to get consistent output from t.describe() and related operations.
                type_spec_key_order = list(self.type_spec.keys())
            d: dict[str, Any] = {
                'type_spec': type_spec_d,
                'type_spec_key_order': type_spec_key_order,
                'variadic_type': self.variadic_type.as_dict() if self.variadic_type is not None else None,
                # there is no functional need for optional_keys to be sorted in the dict; it's purely to ensure a
                # canonical dict representation (i.e., list(self.optional_keys) would be functionally equivalent here)
                'optional_keys': sorted(self.optional_keys),
            }
            if self.closed:
                # only when true, so that the stored form of an open schema is unchanged
                d['closed'] = True
            return d

        @classmethod
        def from_dict(cls, d: dict[str, Any]) -> JsonType.TypeSchema:
            type_spec_d = d['type_spec']
            type_spec: list | dict
            if isinstance(type_spec_d, list):
                type_spec = [ColumnType.from_dict(t) for t in type_spec_d]
            else:
                assert isinstance(type_spec_d, dict)
                type_spec = {k: ColumnType.from_dict(t) for k, t in type_spec_d.items()}
                type_spec_key_order = d.get('type_spec_key_order')
                if type_spec_key_order is not None:
                    assert isinstance(type_spec_key_order, list)
                    assert len(type_spec_key_order) == len(type_spec)
                    type_spec = {k: type_spec[k] for k in type_spec_key_order}
            variadic_type_d = d['variadic_type']
            return cls(
                type_spec=type_spec,
                variadic_type=ColumnType.from_dict(variadic_type_d) if variadic_type_d is not None else None,
                optional_keys=frozenset(d['optional_keys']),
                closed=d.get('closed', False),
            )


ARRAY_SUPPORTED_NUMPY_DTYPES = [
    np.bool_,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.float16,
    np.float32,
    np.float64,
    np.str_,
]

_ARRAY_DTYPES_HINT = (
    'An array takes the NumPy dtypes `bool_`, `int8` to `int64`, `uint8` to `uint64`, `float16`, `float32`, `float64` '
    'and `str_`, or `pxt.Int`, `pxt.Float`, `pxt.Bool` and `pxt.String`.'
)


class ArrayType(ColumnType):
    pxt_dtype_to_numpy_dtype: ClassVar[dict[ColumnType.Type, np.dtype]] = {
        ColumnType.Type.INT: np.dtype(np.int64),
        ColumnType.Type.FLOAT: np.dtype(np.float32),
        ColumnType.Type.BOOL: np.dtype(np.bool_),
        ColumnType.Type.STRING: np.dtype(np.str_),
    }

    shape: tuple[int | None, ...] | None
    dtype: np.dtype | None

    def __init__(
        self,
        shape: tuple[int | None, ...] | None = None,
        dtype: ColumnType | np.dtype | None = None,
        nullable: bool = False,
    ):
        super().__init__(self.Type.ARRAY, nullable=nullable)
        assert shape is None or dtype is not None, (shape, dtype)  # cannot specify a shape without a dtype
        self.shape = shape
        if dtype is None:
            self.dtype = None
        elif isinstance(dtype, np.dtype):
            # Numpy string has some specifications (endianness, max length, encoding) that we don't support, so we just
            # strip them out.
            if dtype.type == np.str_:
                self.dtype = np.dtype(np.str_)
            else:
                if dtype not in ARRAY_SUPPORTED_NUMPY_DTYPES:
                    raise ValueError(f'Unsupported dtype: {dtype}. {_ARRAY_DTYPES_HINT}')
                self.dtype = dtype
        elif isinstance(dtype, ColumnType):
            self.dtype = self.pxt_dtype_to_numpy_dtype.get(dtype._type, None)
            if self.dtype is None:
                raise ValueError(f'Unsupported dtype: {dtype}. {_ARRAY_DTYPES_HINT}')
            assert self.dtype in ARRAY_SUPPORTED_NUMPY_DTYPES
        else:
            raise ValueError(f'Unsupported dtype: {dtype}. {_ARRAY_DTYPES_HINT}')

    def copy(self, nullable: bool) -> ColumnType:
        return ArrayType(self.shape, self.dtype, nullable=nullable)

    def matches(self, other: ColumnType) -> bool:
        return isinstance(other, ArrayType) and self.shape == other.shape and self.dtype == other.dtype

    def __hash__(self) -> int:
        return hash((self._type, self.nullable, self.shape, self.dtype))

    def supertype(self, other: ColumnType, for_inference: bool = False) -> ArrayType | None:
        basic_supertype = super().supertype(other)
        if basic_supertype is not None:
            assert isinstance(basic_supertype, ArrayType)
            return basic_supertype

        if not isinstance(other, ArrayType):
            return None

        # Supertype has dtype only if dtypes are identical. We can change this behavior to consider casting rules or
        # something else if there's demand for it.
        if self.dtype != other.dtype:
            return ArrayType(nullable=(self.nullable or other.nullable))
        super_dtype = self.dtype

        # Determine the shape of the supertype
        super_shape: tuple[int | None, ...] | None
        if self.shape is None or other.shape is None or len(self.shape) != len(other.shape):
            super_shape = None
        else:
            super_shape = tuple(n1 if n1 == n2 else None for n1, n2 in zip(self.shape, other.shape))
        return ArrayType(super_shape, super_dtype, nullable=(self.nullable or other.nullable))

    def subscript_type(self, index: tuple[int | slice, ...]) -> ColumnType:
        """
        Return the type of `self[index]`, following numpy basic indexing: an `int` drops its dimension, a `slice`
        retains it, and dimensions not covered by `index` are retained. An index that drops every dimension yields
        the array's scalar dtype.
        """
        if self.shape is None:
            return self
        assert self.dtype is not None

        if len(index) > len(self.shape):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'Too many indices for `{self}`: got {len(index)}; expected at most {len(self.shape)}',
            )

        result_shape: list[int | None] = []
        for n, el in zip(self.shape, index):
            if isinstance(el, int):
                if n is not None and not -n <= el < n:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_ARGUMENT, f'Index {el} is out of bounds for `{self}`'
                    )
                continue
            result_shape.append(None if n is None else len(range(*el.indices(n))))
        result_shape.extend(self.shape[len(index) :])

        if len(result_shape) == 0:
            scalar_type = ColumnType.from_np_dtype(self.dtype, nullable=self.nullable)
            assert scalar_type is not None, self.dtype
            return scalar_type
        return ArrayType(tuple(result_shape), self.dtype, nullable=self.nullable)

    def _as_dict(self) -> dict:
        result = super()._as_dict()
        shape_as_list = None if self.shape is None else list(self.shape)
        result.update(shape=shape_as_list)

        if self.dtype is None:
            result.update(numpy_dtype=None)
        elif self.dtype == np.str_:
            # str(np.str_) would be something like '<U', but since we don't support the string specifications, just use
            # 'str' instead to avoid confusion.
            result.update(numpy_dtype='str')
        else:
            result.update(numpy_dtype=str(self.dtype))
        return result

    def _to_base_str(self) -> str:
        if self.shape is None and self.dtype is None:
            return 'Array'
        if self.shape is None:
            return f'Array[{self.dtype.name}]'
        assert self.dtype is not None
        return f'Array[{self.shape}, {self.dtype.name}]'

    @classmethod
    def _from_dict(cls, d: dict) -> ColumnType:
        assert 'numpy_dtype' in d
        dtype = None if d['numpy_dtype'] is None else np.dtype(d['numpy_dtype'])
        assert 'shape' in d
        shape = None if d['shape'] is None else tuple(d['shape'])
        return cls(shape, dtype, nullable=d['nullable'])

    @classmethod
    def from_literal(cls, val: np.ndarray, nullable: bool = False) -> ArrayType | None:
        assert isinstance(val, np.ndarray)
        if val.dtype.type not in ARRAY_SUPPORTED_NUMPY_DTYPES:
            return None
        return cls(val.shape, dtype=val.dtype, nullable=nullable)

    def _to_json_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {'type': 'array'}
        if self.dtype == np.str_:
            schema.update({'items': {'type': 'str'}})
        elif self.dtype is not None:
            schema.update({'items': {'type': str(self.dtype)}})
        return schema

    def _validate_literal(self, val: Any) -> None:
        if not isinstance(val, np.ndarray):
            raise TypeError(f'Expected numpy.ndarray, got {val.__class__.__name__}')

        # If column type has a dtype, check if it matches
        if self.dtype == np.str_:
            if val.dtype.type != np.str_:
                raise TypeError(f'Expected numpy.ndarray of dtype {self.dtype}, got numpy.ndarray of dtype {val.dtype}')
        elif self.dtype is not None and self.dtype != val.dtype:
            raise TypeError(f'Expected numpy.ndarray of dtype {self.dtype}, got numpy.ndarray of dtype {val.dtype}')

        # Check that the dtype is one of the supported types
        if val.dtype.type != np.str_ and val.dtype not in ARRAY_SUPPORTED_NUMPY_DTYPES:
            raise TypeError(
                f'Unsupported dtype {val.dtype}. {_ARRAY_DTYPES_HINT} Convert the array to one of these dtypes first.'
            )

        # If a shape is specified, check that there's a match
        if self.shape is not None:
            if len(val.shape) != len(self.shape):
                raise TypeError(
                    f'Expected numpy.ndarray({self.shape}, dtype={self.dtype}), '
                    f'got numpy.ndarray({val.shape}, dtype={val.dtype})'
                )
            # check that the shapes are compatible
            for n1, n2 in zip(val.shape, self.shape):
                assert n1 is not None  # `val` must have a concrete shape
                if n2 is None:
                    continue  # wildcard
                if n1 != n2:
                    raise TypeError(
                        f'Expected numpy.ndarray({self.shape}, dtype={self.dtype}), '
                        f'got numpy.ndarray({val.shape}, dtype={val.dtype})'
                    )

    def _create_literal(self, val: Any) -> Any:
        if isinstance(val, (list, tuple)):
            # map python float to whichever numpy float is
            # declared for this type, rather than assume float64
            return np.array(val, dtype=self.dtype)
        return val


class ImageType(ColumnType):
    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        size: tuple[int, int] | None = None,
        mode: str | None = None,
        nullable: bool = False,
    ):
        # TODO: does it make sense to specify only width or height?
        super().__init__(self.Type.IMAGE, nullable=nullable)
        assert not (width is not None and size is not None)
        assert not (height is not None and size is not None)
        if size is not None:
            self.width = size[0]
            self.height = size[1]
        else:
            self.width = width
            self.height = height
        self.mode = mode

    def copy(self, nullable: bool) -> ColumnType:
        return ImageType(self.width, self.height, mode=self.mode, nullable=nullable)

    def _to_base_str(self) -> str:
        params = []
        if self.width is not None or self.height is not None:
            params.append(f'({self.width}, {self.height})')
        if self.mode is not None:
            params.append(repr(self.mode))
        if len(params) == 0:
            params_str = ''
        else:
            params_str = f'[{", ".join(params)}]'
        return f'Image{params_str}'

    def matches(self, other: ColumnType) -> bool:
        return (
            isinstance(other, ImageType)
            and self.width == other.width
            and self.height == other.height
            and self.mode == other.mode
        )

    def __hash__(self) -> int:
        return hash((self._type, self.nullable, self.size, self.mode))

    def supertype(self, other: ColumnType, for_inference: bool = False) -> ImageType | None:
        basic_supertype = super().supertype(other)
        if basic_supertype is not None:
            assert isinstance(basic_supertype, ImageType)
            return basic_supertype

        if not isinstance(other, ImageType):
            return None

        width = self.width if self.width == other.width else None
        height = self.height if self.height == other.height else None
        mode = self.mode if self.mode == other.mode else None
        return ImageType(width=width, height=height, mode=mode, nullable=(self.nullable or other.nullable))

    @property
    def size(self) -> tuple[int, int] | None:
        if self.width is None or self.height is None:
            return None
        return (self.width, self.height)

    def _as_dict(self) -> dict:
        result = super()._as_dict()
        result.update(width=self.width, height=self.height, mode=self.mode)
        return result

    @classmethod
    def _from_dict(cls, d: dict) -> ColumnType:
        assert 'width' in d
        assert 'height' in d
        assert 'mode' in d
        return cls(width=d['width'], height=d['height'], mode=d['mode'], nullable=d['nullable'])

    def _create_literal(self, val: Any) -> Any:
        if isinstance(val, str) and val.startswith('data:'):
            # try parsing this as a `data:` URL, and if successful, decode the image immediately
            try:
                with urllib.request.urlopen(val) as response:
                    b = response.read()
                img = PIL.Image.open(io.BytesIO(b))
                img.load()
                return img
            except Exception as exc:
                error_msg_val = val if len(val) < 50 else val[:50] + '...'
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_DATA_FORMAT,
                    f'data URL could not be decoded into a valid image: {error_msg_val}',
                ) from exc
        return val

    def _validate_literal(self, val: Any) -> None:
        if isinstance(val, PIL.Image.Image):
            return
        self._validate_file_path(val)

    def validate_media(self, val: Any) -> None:
        assert isinstance(val, str)
        try:
            with PIL.Image.open(val):
                pass
        except PIL.UnidentifiedImageError:
            raise excs.RequestError(excs.ErrorCode.INVALID_DATA_FORMAT, f'Not a valid image: {val}') from None


class VideoType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.VIDEO, nullable=nullable)

    def _validate_literal(self, val: Any) -> None:
        self._validate_file_path(val)

    def validate_media(self, val: Any) -> None:
        assert isinstance(val, str)
        try:
            with av.open(val, 'r') as fh:
                if len(fh.streams.video) == 0:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_DATA_FORMAT,
                        f'Not a valid video: {val}: the file has no video stream. For an audio file, use a `pxt.Audio` '
                        'column.',
                    )
                # decode a few frames to make sure it's playable
                # TODO: decode all frames? but that's very slow
                num_decoded = 0
                for frame in fh.decode(video=0):
                    _ = frame.to_image()
                    num_decoded += 1
                    if num_decoded == 10:
                        break
                if num_decoded < 2:
                    # this is most likely an image file
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_DATA_FORMAT,
                        f'Not a valid video: {val}: it has fewer than 2 frames. For an image, use a `pxt.Image` '
                        'column.',
                    )
        except av.FFmpegError as e:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_DATA_FORMAT,
                f'Not a valid video: {val}: the decoder failed: {e.strerror}. Check that the file is complete, or '
                're-encode it.',
            ) from None


class AudioType(ColumnType):
    def __init__(self, nullable: bool = False):
        super().__init__(self.Type.AUDIO, nullable=nullable)

    def _validate_literal(self, val: Any) -> None:
        self._validate_file_path(val)

    def validate_media(self, val: Any) -> None:
        try:
            with av.open(val) as container:
                if len(container.streams.audio) == 0:
                    raise excs.RequestError(excs.ErrorCode.INVALID_DATA_FORMAT, f'No audio stream in file: {val}')
                audio_stream = container.streams.audio[0]

                # decode everything to make sure it's playable
                # TODO: is there some way to verify it's a playable audio file other than decoding all of it?
                for packet in container.demux(audio_stream):
                    for _ in packet.decode():
                        pass
        except av.FFmpegError as e:
            raise excs.RequestError(excs.ErrorCode.INVALID_DATA_FORMAT, f'Not a valid audio file: {val}\n{e}') from None


class DocumentType(ColumnType):
    @enum.unique
    class DocumentFormat(enum.Enum):
        HTML = 0
        MD = 1
        PDF = 2
        XML = 3
        TXT = 4
        PPTX = 5
        DOCX = 6
        XLSX = 7

        @classmethod
        def from_extension(cls, ext: str) -> 'DocumentType.DocumentFormat' | None:
            if ext in ('.htm', '.html'):
                return cls.HTML
            if ext == '.md':
                return cls.MD
            if ext == '.pdf':
                return cls.PDF
            if ext == '.xml':
                return cls.XML
            if ext == '.txt':
                return cls.TXT
            if ext in ('.pptx', '.ppt'):
                return cls.PPTX
            if ext in ('.docx', '.doc'):
                return cls.DOCX
            if ext in ('.xlsx', '.xls'):
                return cls.XLSX
            return None

    def __init__(self, nullable: bool = False, doc_formats: str | None = None):
        super().__init__(self.Type.DOCUMENT, nullable=nullable)
        self.doc_formats = doc_formats
        if doc_formats is not None:
            type_strs = doc_formats.split(',')
            for type_str in type_strs:
                if not hasattr(self.DocumentFormat, type_str):
                    raise ValueError(f'Invalid document type: {type_str}')
            self._doc_formats = [self.DocumentFormat[type_str.upper()] for type_str in type_strs]
        else:
            self._doc_formats = list(self.DocumentFormat)

    def copy(self, nullable: bool) -> ColumnType:
        return DocumentType(doc_formats=self.doc_formats, nullable=nullable)

    def matches(self, other: ColumnType) -> bool:
        return isinstance(other, DocumentType) and self._doc_formats == other._doc_formats

    def __hash__(self) -> int:
        return hash((self._type, self.nullable, self._doc_formats))

    def _validate_literal(self, val: Any) -> None:
        self._validate_file_path(val)

    def validate_media(self, val: Any) -> None:
        assert isinstance(val, str)
        from pixeltable.utils.documents import DocumentHandle

        DocumentHandle.validate(val)


class _PxtType:
    """
    Base class for the Pixeltable type-hint family. Subclasses of this class are meant to be used as type hints, both
    in schema definitions and in UDF signatures. Whereas `ColumnType`s are instantiable and carry semantic information
    about the Pixeltable type system, `_PxtType` subclasses are purely for convenience: they are not instantiable and
    must be resolved to a `ColumnType` (by calling `ColumnType.from_python_type()`) in order to do anything meaningful
    with them.

    `_PxtType` subclasses can be specialized (as type hints) with type parameters; for example:
    `Image[(300, 300), 'RGB']`. The specialized forms resolve to `typing.Annotated` instances whose annotation is a
    `ColumnType`.
    """

    def __init__(self) -> None:
        name = type(self).__name__
        raise TypeError(f'Type `pxt.{name}` cannot be instantiated; write `pxt.{name}` without parentheses.')

    @classmethod
    def as_col_type(cls, nullable: bool) -> ColumnType:
        raise NotImplementedError()


String = typing.Annotated[str, StringType(nullable=False)]
Int = typing.Annotated[int, IntType(nullable=False)]
Float = typing.Annotated[float, FloatType(nullable=False)]
Bool = typing.Annotated[bool, BoolType(nullable=False)]
Timestamp = typing.Annotated[datetime.datetime, TimestampType(nullable=False)]
Date = typing.Annotated[datetime.date, DateType(nullable=False)]
UUID = typing.Annotated[uuid.UUID, UUIDType(nullable=False)]
Binary = typing.Annotated[bytes, BinaryType(nullable=False)]


class Json(_PxtType):
    def __class_getitem__(cls, item: Any) -> TypeForm:
        """
        `item` (the type subscript) must be a valid Pixeltable JSON type specifier (see from_json_type_arg
        docstring for details).
        """
        return typing.Annotated[Any, JsonType.from_json_type_arg(item)]

    @classmethod
    def as_col_type(cls, nullable: bool) -> ColumnType:
        return JsonType(nullable=nullable)


class Array(np.ndarray, _PxtType):
    def __class_getitem__(cls, item: Any) -> TypeForm:  # type: ignore[override]
        """
        `item` (the type subscript) must be a tuple with at most two elements (in any order):
        - An optional tuple of `int | None`s, specifying the shape of the array
        - A type (`ColumnType | np.dtype`), specifying the dtype of the array
        Examples:
        * Array[(3, None, 2), pxt.Float]
        * Array[(4, 4), np.uint8]
        * Array[np.bool]
        """
        params = item if isinstance(item, tuple) else (item,)
        shape: tuple | None = None
        dtype: ColumnType | np.dtype | None = None
        if not any(typing.get_origin(param) is typing.Annotated or isinstance(param, type) for param in params):
            raise TypeError('Array type parameter must include a dtype, such as `pxt.Array[(None, 512), pxt.Float]`.')
        for param in params:
            if isinstance(param, tuple):
                if not all(n is None or (isinstance(n, int) and n >= 1) for n in param):
                    raise TypeError(
                        f'Invalid Array type parameter: {param}. The shape is a tuple of positive ints or None, '
                        'such as `pxt.Array[(None, 512), pxt.Float]`.'
                    )
                if shape is not None:
                    raise TypeError(f'Duplicate Array type parameter: {param}')
                shape = param
            elif typing.get_origin(param) is typing.Annotated or isinstance(param, type):
                if dtype is not None:
                    raise TypeError(f'Duplicate Array type parameter: {param}')
                if isinstance(param, type) and param in ARRAY_SUPPORTED_NUMPY_DTYPES:
                    dtype = np.dtype(param)
                else:
                    dtype = ColumnType.normalize_type(param, allow_builtin_types=False)
            else:
                raise TypeError(
                    f'Invalid Array type parameter: {param!r}. Pass a shape tuple and a dtype, such as '
                    '`pxt.Array[(None, 512), pxt.Float]`.'
                )
        return typing.Annotated[np.ndarray, ArrayType(shape=shape, dtype=dtype, nullable=False)]

    @classmethod
    def as_col_type(cls, nullable: bool) -> ColumnType:
        return ArrayType(nullable=nullable)


_IMAGE_PARAMS_HINT = (
    "Pass a size `(width, height)`, a PIL mode such as 'RGB', 'RGBA' or 'L', or both, as in "
    "`pxt.Image[(224, 224), 'RGB']`."
)


class Image(PIL.Image.Image, _PxtType):
    def __class_getitem__(cls, item: Any) -> TypeForm:
        """
        `item` (the type subscript) must be one of the following, or a tuple containing either or both in any order:
        - A 2-tuple of `int`s, specifying the size of the image
        - A string, specifying the mode of the image
        Example: Image[(300, 300), 'RGB']
        """
        if isinstance(item, tuple) and all(n is None or isinstance(n, int) for n in item):
            # It's a tuple of the form (width, height)
            params = (item,)
        elif isinstance(item, tuple):
            # It's a compound tuple (multiple parameters)
            params = item
        else:
            # Not a tuple (single arg)
            params = (item,)
        size: tuple | None = None
        mode: str | None = None
        for param in params:
            if isinstance(param, tuple):
                if (
                    len(param) != 2
                    or not isinstance(param[0], (int, type(None)))
                    or not isinstance(param[1], (int, type(None)))
                ):
                    raise TypeError(f'Invalid Image type parameter: {param}. {_IMAGE_PARAMS_HINT}')
                if size is not None:
                    raise TypeError(f'Duplicate Image type parameter: {param}')
                size = param
            elif isinstance(param, str):
                if param not in PIL.Image.MODES:
                    raise TypeError(f'Invalid Image type parameter: {param!r}. {_IMAGE_PARAMS_HINT}')
                if mode is not None:
                    raise TypeError(f'Duplicate Image type parameter: {param!r}')
                mode = param
            else:
                raise TypeError(f'Invalid Image type parameter: {param}. {_IMAGE_PARAMS_HINT}')
        return typing.Annotated[PIL.Image.Image, ImageType(size=size, mode=mode, nullable=False)]

    @classmethod
    def as_col_type(cls, nullable: bool) -> ColumnType:
        return ImageType(nullable=nullable)


class Video(str, _PxtType):
    @classmethod
    def as_col_type(cls, nullable: bool) -> ColumnType:
        return VideoType(nullable=nullable)


class Audio(str, _PxtType):
    @classmethod
    def as_col_type(cls, nullable: bool) -> ColumnType:
        return AudioType(nullable=nullable)


class Document(str, _PxtType):
    @classmethod
    def as_col_type(cls, nullable: bool) -> ColumnType:
        return DocumentType(nullable=nullable)


ALL_PIXELTABLE_TYPES = (
    String,
    Bool,
    Int,
    Float,
    Timestamp,
    Json,
    Array,
    Image,
    Video,
    Audio,
    Document,
    Date,
    UUID,
    Binary,
)


_SA_TYPE_NAMES: dict[type, str] = {
    sql.types.String: 'String',
    sql.types.BigInteger: 'BigInteger',
    sql.types.Float: 'Float',
    sql.types.Boolean: 'Boolean',
    sql.types.TIMESTAMP: 'Timestamp',
    sql.types.LargeBinary: 'LargeBinary',
    sql.types.Date: 'Date',
    sql.types.UUID: 'UUID',
    sql.dialects.postgresql.json.JSONB: 'JSONB',
    pgvector.sqlalchemy.HALFVEC: 'HalfVec',
    pgvector.sqlalchemy.Vector: 'Vector',
}

_SA_TYPE_BY_NAME: dict[str, type] = {name: t for t, name in _SA_TYPE_NAMES.items()}


def sa_type_as_dict(t: sql.types.TypeEngine) -> dict:
    d: dict[str, int | str] = {'type': _SA_TYPE_NAMES[type(t)]}
    if isinstance(t, sql.types.String):
        assert t.length is None
    if isinstance(t, sql.types.TIMESTAMP):
        assert t.timezone
    if isinstance(t, sql.types.UUID):
        assert t.as_uuid
    if isinstance(t, sql.types.LargeBinary):
        assert t.length is None
    if isinstance(t, (pgvector.sqlalchemy.HALFVEC, pgvector.sqlalchemy.Vector)):
        assert t.dim is not None
        d['dim'] = t.dim
    return d


def sa_type_from_dict(d: dict) -> sql.types.TypeEngine:
    clazz = _SA_TYPE_BY_NAME[d['type']]
    t: sql.types.TypeEngine
    if clazz == sql.types.TIMESTAMP:
        t = sql.types.TIMESTAMP(timezone=True)
    elif clazz == sql.types.UUID:
        t = sql.types.UUID(as_uuid=True)
    elif clazz in (pgvector.sqlalchemy.HALFVEC, pgvector.sqlalchemy.Vector):
        t = clazz(d['dim'])
    else:
        t = clazz()
    return t
