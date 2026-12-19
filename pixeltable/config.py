from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import tomllib
import typing
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, NamedTuple, TypeAlias, TypeVar

import pydantic
import toml
from typing_extensions import Self

from pixeltable import exceptions as excs
from pixeltable.service.resources import DatabaseCapacity, ServiceResources, UdfResources
from pixeltable.utils.file_io import atomic_write

if TYPE_CHECKING:
    from pixeltable import catalog

_logger = logging.getLogger(__name__)

T = TypeVar('T')
ConfVarT = TypeVar('ConfVarT', bound=str)


# Pydantic models for deployment configuration.


class DatabaseConfig(DatabaseCapacity):
    """The contents of a [[pixeltable.database]] entry from the project config."""

    model_config = pydantic.ConfigDict(extra='forbid')

    # the database name ('local', or the uri of a hosted one)
    name: str = 'local'

    # bindings for the config vars
    vars: dict[str, str] | None = None

    # settings this database uses in place of the shared [pixeltable] / [otel] values
    settings: dict[str, str] | None = None

    # the rest applies to a hosted database, whose runtime image is built from the project
    exclude: list[str] | None = None  # glob patterns to exclude from the image
    include: list[str] | None = None  # glob patterns to explicitly include (overrides exclude or .gitignore)
    include_only: list[str] | None = None  # glob patterns to include as the *only* files in the image
    # (must be used independently of exclude/include)
    system_dependencies: list[str] | None = None
    python_version: str | None = None  # override the runtime Python version.
    uv_options: str | None = None  # extra options to pass to `uv sync` when building the runtime image

    # keyed by the service's URL path: '<base path>/<service name>', or the name alone at the database's root
    services: dict[str, ServiceResources] | None = None

    def service_resources(self, base_path: str) -> dict[str, ServiceResources]:
        """Return the resources of the services at base_path, keyed by lowercase service name."""
        resources: dict[str, ServiceResources] = {}
        for path, entry in (self.services or {}).items():
            path_base, _, name = path.rpartition('/')
            if path_base.lower() == base_path.lower():
                resources[name.lower()] = entry
        return resources

    @pydantic.model_validator(mode='before')
    @classmethod
    def _collect_settings(cls, data: dict[str, Any]) -> dict[str, Any]:
        # move the overrides into `settings` so that pydantic does not reject them as unknown fields
        settings = {key: data.pop(key) for key in list(data) if key in _DATABASE_OVERRIDE_KEYS}
        if len(settings) > 0:
            data['settings'] = {**data.get('settings', {}), **settings}
        return data

    @pydantic.field_validator('name')
    @classmethod
    def _fold_name(cls, v: str) -> str:
        from pixeltable.catalog import fold_identifier

        return fold_identifier(v)

    @pydantic.field_validator('system_dependencies')
    @classmethod
    def _check_system_dependencies(cls, v: list[str] | None) -> list[str] | None:
        # Each entry is a conda/micromamba MatchSpec installed from conda-forge. Resolvability can only be
        # checked by conda at build time, so validate just the obvious mistakes here - before an image is
        # built from them - leaving version-constraint operators (<,>,,) alone as they're valid MatchSpec.
        for spec in v or []:
            if not spec.strip():
                raise ValueError('`system_dependencies` entries must be non-empty conda package specs')
            if any(c in spec for c in ';&$`\n\\'):
                raise ValueError(f'invalid character in system dependency spec {spec!r}')
        return v

    @pydantic.field_validator('python_version')
    @classmethod
    def _check_python_version(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if not re.fullmatch(r'\d+\.\d+(\.\d+)?', v):
            raise ValueError(f"`python_version` must be a version like '3.12' or '3.12.8', got {v!r}")
        return v

    @pydantic.field_validator('services', mode='before')
    @classmethod
    def _check_service_keys(cls, v: Any) -> Any:
        # ServiceResources ignores unknown fields, so that a record stored by an older version still loads
        if not isinstance(v, dict):
            return v
        for path, entry in v.items():
            unknown = sorted(set(entry) - set(ServiceResources.model_fields)) if isinstance(entry, dict) else []
            if len(unknown) > 0:
                raise ValueError(f'`services.{path}` has unknown settings: {", ".join(unknown)}')
        return v

    @pydantic.model_validator(mode='after')
    def _check_services(self) -> Self:
        if self.services is None:
            return self
        if self.name == LOCAL_DATABASE:
            raise ValueError('`services` applies to a hosted database; a local service runs in-process')
        paths: dict[str, str] = {}
        for path in self.services:
            other = paths.setdefault(path.lower(), path)
            if other != path:
                raise ValueError(f'`services` has both {other!r} and {path!r}, which differ only in case')
        return self

    @pydantic.model_validator(mode='after')
    def _check_capacity(self) -> Self:
        declared = list(self.capacity().model_dump(exclude_none=True))
        if self.name == LOCAL_DATABASE and len(declared) > 0:
            fields = ', '.join(f'`{field}`' for field in declared)
            raise ValueError(
                f'the compute settings ({fields}) apply to a hosted database; a local database has no pods'
            )
        return self


# the entry in [[pixeltable.database]] that configures the local database
LOCAL_DATABASE = 'local'

# section -> key -> value, in the layout of a config file
ConfigSections: TypeAlias = dict[str, dict[str, Any]]


class _Unspecified:
    """Distinguishes "no project root was given" from a given root of None, which means no project."""


_UNSPECIFIED = _Unspecified()

# the recognized config files
PROJECT_CONFIG_FILE = 'pixeltable.toml'
PYPROJECT_FILE = 'pyproject.toml'  # with a [tool.pixeltable] section


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with open(path, 'rb') as stream:
            return tomllib.load(stream)
    except OSError as e:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION, f'{path} cannot be read: {e.strerror or e}'
        ) from e
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        # tomllib decodes the file itself, so text that is not UTF-8 fails here rather than at the read
        raise excs.RequestError(excs.ErrorCode.INVALID_CONFIGURATION, f'{path} cannot be parsed: {e}') from e


def _find_project_root(start: Path) -> Path | None:
    """Find the nearest directory holding one of the recognized project config files."""
    start = start.resolve()
    for dir in (start, *start.parents):
        if (dir / PROJECT_CONFIG_FILE).is_file():
            # pixeltable.toml takes precedence over pyproject.toml
            return dir
        pyproject = dir / PYPROJECT_FILE
        if pyproject.is_file():
            parsed = _load_toml(pyproject)
            tool = parsed.get('tool')
            if isinstance(tool, dict) and 'pixeltable' in tool:
                return dir
    return None


# config section name for database variables
VAR_SECTION = 'pixeltable.database.vars'

# environment variable prefix for the section above; the general section_key rule produces a name that's not
# shell-compatible (contains '.')
VAR_ENV_PREFIX = 'PIXELTABLE_VAR_'


# config var names are lowercase; the env var name is the name uppercased
_CONFIG_VAR_NAME_RE = r'[a-z_][a-z0-9_]*'


def is_env_key(ck: ConfigKey) -> bool:
    """True if this config setting can be set via an environment variable."""
    return not (ck.section == 'pixeltable' and ck.key in _FILE_ONLY_KEYS)


def env_var_name(section: str, key: str) -> str:
    """The environment variable that binds section.key."""
    if section == VAR_SECTION:
        return f'{VAR_ENV_PREFIX}{key.upper()}'
    return f'{section.upper()}_{key.upper()}'


class URI(str):
    """A storage destination: an object-store URI, or a local filesystem path. Validates at construction."""

    def __new__(cls, value: str) -> Self:
        # avoid circular import
        from pixeltable.utils.object_stores import ObjectPath

        if value.strip() == '':
            raise ValueError('a destination cannot be empty')
        ObjectPath.parse_object_storage_addr(value, allow_obj_name=True)
        return super().__new__(cls, value)


class ConfigVar(Generic[ConfVarT]):
    """A reference to a database variable, defined at module scope.

    A definition names the variable; the target it is applied to supplies the value.

    Define a variable and apply it to a column:

    >>> MEDIA_DEST = pxt.ConfigVar('media_dest', pxt.URI)
    ...
    ...
    ... class Videos(TableModel, name='videos'):
    ...     clip = pxt.Column(value=..., destination=MEDIA_DEST)

    Code that runs on the target reads the bound value with `value()`.
    """

    TAG = '$confvar'

    # types a ConfigVar may declare, by name, so that a stored reference can be reconstituted
    _CONFVAR_TYPES: ClassVar[dict[str, type[str]]] = {'str': str, 'URI': URI}

    name: str
    type_: type[ConfVarT]

    def __init__(self, name: str, type_: type[ConfVarT]) -> None:
        if re.fullmatch(_CONFIG_VAR_NAME_RE, name) is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'Invalid config var name {name!r}: lowercase letters, digits and underscores only, '
                'not starting with a digit.',
            )
        if type_ not in self._CONFVAR_TYPES.values():
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'Invalid config var type {type_.__name__!r}: must be one of {", ".join(self._CONFVAR_TYPES)}.',
            )
        self.name = name
        self.type_ = type_

    @property
    def env_var(self) -> str:
        """The environment variable that binds this var."""
        return env_var_name(VAR_SECTION, self.name)

    def value(self) -> ConfVarT:
        """The bound value, converted to the declared type. Raises if the target has no binding for it.

        Examples:
            Read a var from a udf, which runs on the target:

            >>> @pxt.udf
            ... def summarize(text: str) -> str:
            ...     return _call(text, dest=MEDIA_DEST.value())
        """
        v = Config.get().get_value(self.name, self.type_, section=VAR_SECTION)
        if v is None:
            raise excs.RequestError(
                excs.ErrorCode.MISSING_REQUIRED,
                f'Config var {self.name!r} is not set.\nAdd it under [{VAR_SECTION}] in {Config.get().config_file}.',
            )
        return v

    def _as_dict(self) -> dict[str, str]:
        """The serialized form of a ConfigVar.

        The declared type travels with the name, and converts the raw string when the value is read back.
        """
        return {self.TAG: self.name, 'type': self.type_.__name__}

    @classmethod
    def _from_dict(cls, ref: dict[str, Any]) -> ConfigVar:
        """Reconstruct the ConfigVar a stored reference names, as produced by ConfigVar._as_dict()."""
        name = ref[cls.TAG]
        type_name = ref.get('type', 'str')
        type_ = cls._CONFVAR_TYPES.get(type_name)
        if type_ is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'Config var {name!r} refers to unknown type {type_name!r}; it may have been written by a newer '
                'version of Pixeltable.',
            )
        return ConfigVar(name, type_)

    def __repr__(self) -> str:
        return f'ConfigVar({self.name!r}, {self.type_.__name__})'

    def __str__(self) -> str:
        """The reference form, `$<name>`, which is how a defined config var reads in metadata."""
        return f'${self.name}'

    def __format__(self, format_spec: str) -> str:
        # Interpolation is how a config var would be built into a larger value, which cannot work: the
        # value is not known where the definition is written. A composed value needs its own config var.
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'Config var {self.name!r} cannot be interpolated into a string.\n'
            'Declare a config var for the whole value, or call value() to read this one.',
        )


class ConfigKey(NamedTuple):
    """An individual configuration setting from the known-schema registry."""

    section: str
    # top-level config section
    key: str
    # option name within the section
    description: str
    # human-readable summary for help output
    expected_type: Any
    # type get_value() should coerce to; defaults to str. May be a parameterized generic (eg list[str])
    # rather than a plain type, so we widen to Any.


class Config:
    """
    The (global) Pixeltable configuration, as loaded from PIXELTABLE_HOME/config.toml. Provides methods for retrieving
    configuration values, which can be set in the config file or as environment variables.
    """

    __instance: ClassVar[Config | None] = None
    __init_lock: ClassVar[threading.Lock] = threading.Lock()

    __home: Path
    __config_file: Path
    __config_overrides: dict[str, Any]

    # env vars already reported as ignored, so the warning is issued once per process
    __reported_env_vars: set[str]

    __project_config_file: Path | None

    # each config file's settings before the merge; __config_dict records one source for the merged database
    # list, and __own_database_values() reports the source of each var
    __home_config: dict[str, dict[str, tuple[Any, Path | None]]]
    __project_config: dict[str, dict[str, tuple[Any, Path | None]]]

    # modification time and size of the config files that were read, needed for reload_if_changed()
    __stamp: tuple[tuple[float, int] | None, ...]

    # section -> key -> (value, source_path); source_path is None for settings that don't come from a file
    __config_dict: dict[str, dict[str, tuple[Any, Path | None]]]

    # the directory holding the project config file, or None when there is no project
    __project_root: Path | None

    def __init__(
        self, config_overrides: dict[str, Any], project_root: Path | _Unspecified | None = _UNSPECIFIED
    ) -> None:
        assert self.__instance is None, 'Config is a singleton; use Config.get() to access the instance'
        self.__project_root = self.__resolve_project_root(project_root)

        for var in config_overrides:
            section, _, key = var.rpartition('.')
            if section == 'pixeltable' and key in _FILE_ONLY_KEYS:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f'Cannot override {var}: it can only be set via the config file.',
                )
            if var not in KNOWN_CONFIG_OVERRIDES:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION, f'Unrecognized configuration variable: {var}'
                )
        self.__config_overrides = config_overrides

        self.__home = Path(self.lookup_env('pixeltable', 'home', str(Path.home() / '.pixeltable')))
        if self.__home.exists() and not self.__home.is_dir():
            raise excs.RequestError(excs.ErrorCode.INVALID_CONFIGURATION, f'Not a directory: {self.__home}')
        if not self.__home.exists():
            print(f'Creating a Pixeltable instance at: {self.__home}')
            self.__home.mkdir()

        self.__reported_env_vars = set()
        self.__config_file = Path(self.lookup_env('pixeltable', 'config', str(self.__home / 'config.toml')))
        self.__project_config_file = self.__resolve_project_config_file()
        self.__config_dict = self.__load_user_config()
        self.__stamp = self.__file_stamp()
        self.__warn_about_miscased_env_vars()

    @property
    def home(self) -> Path:
        return self.__home

    @property
    def config_file(self) -> Path:
        return self.__config_file

    @property
    def project_config_file(self) -> Path | None:
        return self.__project_config_file

    @classmethod
    def get(cls) -> Config:
        if cls.__instance is not None:
            return cls.__instance
        cls.init()
        return cls.__instance

    @classmethod
    def init(
        cls,
        config_overrides: dict[str, Any] | None = None,
        reinit: bool = False,
        project_root: Path | _Unspecified | None = _UNSPECIFIED,
    ) -> None:
        if config_overrides is None:
            config_overrides = {}
        with cls.__init_lock:
            if reinit:
                cls.__instance = None
            if cls.__instance is None:
                cls.__instance = cls(config_overrides, project_root)
            elif len(config_overrides) > 0 or not isinstance(project_root, _Unspecified):
                # ignoring either one would leave the caller believing a setting took effect
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_STATE,
                    'Pixeltable has already been initialized; cannot specify new config values in the same session',
                )

    @property
    def project_root(self) -> Path | None:
        return self.__project_root

    def __resolve_project_root(self, root: Path | _Unspecified | None) -> Path | None:
        """Set the project root and put it on sys.path."""
        if isinstance(root, _Unspecified):
            resolved = _find_project_root(Path.cwd())
        elif root is None:
            return None
        else:
            resolved = Path(root).expanduser().resolve()
        if resolved is None:
            return None
        assert resolved.is_dir(), f'not a directory: {resolved}'
        # append(): we want an installed module to take precedence over a project module of the same name
        if str(resolved) not in sys.path:
            sys.path.append(str(resolved))
        return resolved

    @classmethod
    def reload_if_changed(cls) -> bool:
        """Reload the config file if it changed since it was read. Returns True if it was reloaded.

        Only the values Config resolves per lookup change as a result; the settings in Env are unchanged.
        """
        with cls.__init_lock:
            if cls.__instance is None:
                return False
            if cls.__instance.__file_stamp() == cls.__instance.__stamp:
                return False
            config_overrides = cls.__instance.__config_overrides
            # carried forward: the working directory may have moved
            project_root = cls.__instance.__project_root
            cls.__instance = None
            cls.__instance = cls(config_overrides, project_root)
            return True

    def __file_stamp(self) -> tuple[tuple[float, int] | None, ...]:
        """What reload_if_changed() compares to notice an edit."""

        def stamp(path: Path | None) -> tuple[float, int] | None:
            if path is None:
                return None
            try:
                st = path.stat()
            except OSError:
                return None
            return (st.st_mtime, st.st_size)

        return (stamp(self.__config_file), stamp(self.__project_config_file))

    @classmethod
    def __create_default_config(cls, config_path: Path) -> dict[str, Any]:
        free_disk_space_bytes = shutil.disk_usage(config_path.parent).free
        # Default cache size is 1/5 of free disk space
        file_cache_size_g = free_disk_space_bytes / 5 / (1 << 30)
        return {'pixeltable': {'file_cache_size_g': round(file_cache_size_g, 1), 'hide_warnings': False}}

    @classmethod
    def __read_toml_file(cls, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        return _load_toml(path)

    @classmethod
    def __add_path(cls, config_dict: dict[str, Any], path: Path) -> dict[str, dict[str, tuple[Any, Path]]]:
        """Augment config_dict with path."""
        for _, section_dict in config_dict.items():
            assert isinstance(section_dict, dict)
        return {
            section: {key: (value, path) for key, value in section_dict.items()}
            for section, section_dict in config_dict.items()
            if isinstance(section_dict, dict)
        }

    def __resolve_project_config_file(self) -> Path | None:
        """A pixeltable.toml takes precedence over a pyproject.toml in the same directory."""
        root = self.__project_root
        if root is None:
            return None
        pixeltable_toml = root / PROJECT_CONFIG_FILE
        return pixeltable_toml if pixeltable_toml.is_file() else root / PYPROJECT_FILE

    def __load_project_config(self) -> dict[str, dict[str, tuple[Any, Path]]]:
        """Load the project's settings, keyed like the home config's.

        A pyproject.toml holds them under [tool.pixeltable]; a pixeltable.toml holds them at the top level.
        """
        if self.__project_config_file is None or not self.__project_config_file.exists():
            return {}
        parsed = self.__read_toml_file(self.__project_config_file)
        if self.__project_config_file.name == PYPROJECT_FILE:
            parsed = parsed.get('tool', {}).get('pixeltable', {})
            # in a pyproject.toml, tool.pixeltable holds the contents of the 'pixeltable' section
            parsed = {'pixeltable': parsed} if not isinstance(parsed.get('pixeltable'), dict) else parsed
        self.__validate_config(parsed, self.__project_config_file)
        for section, options in parsed.items():
            for key in options:
                if section == 'pixeltable' and key in _INSTALLATION_KEYS:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_CONFIGURATION,
                        f"Cannot set 'pixeltable.{key}' in {self.__project_config_file}: it configures this "
                        f'Pixeltable installation, not one project. Set it in {self.__config_file} instead.',
                    )
        return self.__add_path(parsed, self.__project_config_file)

    def __load_user_config(self) -> dict[str, dict[str, tuple[Any, Path]]]:
        """Load the home config and the project's settings, creating a default home config if absent.

        A setting the project supplies wins over the same setting in the home config, which every process on
        this installation shares.
        """
        self.__home_config = self.__load_home_config()
        self.__project_config = self.__load_project_config()
        merged = {section: dict(options) for section, options in self.__home_config.items()}
        for section, options in self.__project_config.items():
            for key, (supplied, source) in options.items():
                combines = section == 'pixeltable' and key == 'database' and key in merged.get(section, {})
                value = self.__merged_databases(merged[section][key][0], supplied) if combines else supplied
                merged.setdefault(section, {})[key] = (value, source)
        return merged

    @classmethod
    def __merged_databases(cls, home: list[DatabaseConfig], project: list[DatabaseConfig]) -> list[DatabaseConfig]:
        """Combine the database entries of the home config with the project's, entry by entry.

        Entries are matched by name, and a field the project sets wins, so a project adding one var keeps
        the other vars the home config binds for the same database.
        """
        by_name = {db.name: db for db in home}
        for entry in project:
            existing = by_name.get(entry.name)
            if existing is None:
                by_name[entry.name] = entry
                continue
            fields = existing.model_dump()
            for name, value in entry.model_dump(exclude_none=True).items():
                if isinstance(value, dict) and isinstance(fields.get(name), dict):
                    fields[name] = {**fields[name], **value}  # vars combine per name
                else:
                    fields[name] = value
            by_name[entry.name] = DatabaseConfig.model_validate(fields)
        return list(by_name.values())

    def __load_home_config(self) -> dict[str, dict[str, tuple[Any, Path]]]:
        """Load the installation's config file, creating a default one if it does not exist."""
        if self.__config_file.exists():
            config_dict = self.__read_toml_file(self.__config_file)
            self.__validate_config(config_dict, self.__config_file)
            for db in config_dict.get('pixeltable', {}).get('database', []):
                if db.name != LOCAL_DATABASE:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_CONFIGURATION,
                        f'Cannot configure {db.name!r} in {self.__config_file}: a hosted database is configured in '
                        f"its project. Move the [[pixeltable.database]] entry to the project's {PROJECT_CONFIG_FILE}.",
                    )
            if 'udf' in config_dict.get('pixeltable', {}):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f"Cannot set 'pixeltable.udf' in {self.__config_file}: UDF servers belong to a project. Move it "
                    f"to the project's {PROJECT_CONFIG_FILE}.",
                )
            return self.__add_path(config_dict, self.__config_file)

        else:
            config_dict = self.__create_default_config(self.__config_file)
            # a process starting at the same time must never read a partial file
            with atomic_write(self.__config_file, mode='w', encoding='utf-8') as stream:
                try:
                    toml.dump(config_dict, stream)
                except Exception as exc:
                    raise excs.InternalError(
                        excs.ErrorCode.INTERNAL_ERROR, f'Could not create config file: {self.__config_file}'
                    ) from exc
            _logger.info(f'Created default config file at: {self.__config_file}')
            return self.__add_path(config_dict, self.__config_file)

    @classmethod
    def __validate_config(cls, config_dict: dict[str, Any], source: Path) -> None:
        non_section_keys = [key for key in config_dict if key not in KNOWN_CONFIG_OPTIONS]
        for key in non_section_keys:
            # `key` does not represent a section; relocate it to 'pixeltable' subsection
            if 'pixeltable' not in config_dict:
                config_dict['pixeltable'] = {}
            config_dict['pixeltable'][key] = config_dict[key]
            del config_dict[key]
        for section, section_dict in config_dict.items():
            if section not in KNOWN_CONFIG_OPTIONS:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION, f'Unrecognized section {section!r} in config file: {source}'
                )
            if not isinstance(section_dict, dict):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f'Expected a table for section {section!r} in config file: {source}',
                )
            for key in section_dict:
                if key not in KNOWN_CONFIG_OPTIONS[section]:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_CONFIGURATION,
                        f"Unrecognized option '{section}.{key}' in config file: {source}",
                    )
                info = KNOWN_CONFIG_OPTIONS[section][key]
                if isinstance(info, tuple):
                    _, expected_type = info
                    if typing.get_origin(expected_type) is list and isinstance(section_dict[key], dict):
                        # a single table where an array of them is expected: one entry, written [section.key]
                        section_dict[key] = [section_dict[key]]
                    section_dict[key] = cls.__validate_config_value(
                        section, key, section_dict[key], expected_type, source
                    )

    @classmethod
    def __validate_config_value(cls, section: str, key: str, value: Any, expected_type: type, source: Path) -> Any:
        """
        Validate a config value against its declared type.

        The dicts of a list[Pydantic model] option become model instances; any other value is returned as is.
        """
        origin_t = typing.get_origin(expected_type) or expected_type
        # isinstance() accepts a bool for int, so a TOML true would pass the check
        if not isinstance(value, origin_t) or (origin_t is int and isinstance(value, bool)):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f"Invalid type for option '{section}.{key}' in config file: {source}\n"
                f'(expected `{origin_t.__name__}`, got `{type(value).__name__}`)',
            )
        if origin_t is not list:
            return value
        subscript = typing.get_args(expected_type)
        assert subscript is not None and len(subscript) == 1 and issubclass(subscript[0], pydantic.BaseModel)
        model_type = subscript[0]
        try:
            validated_config = [model_type.model_validate(entry) for entry in value]
        except pydantic.ValidationError as e:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION, f'Invalid `{subscript[0].__name__}` in config file: {source}\n{e}'
            ) from e
        if 'name' in model_type.model_fields:
            # Convention: if the model has a 'name' field, it must be unique among entries.
            names: set[str] = set()
            for entry in validated_config:
                name = entry.name
                if name in names:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_CONFIGURATION,
                        f"Duplicate `{model_type.__name__}` name '{entry.name}' in config file: {source}",
                    )
                names.add(name)
        return validated_config

    def lookup_env(self, section: str, key: str, default: Any = None) -> Any:
        override_var = f'{section}.{key}'
        if override_var in self.__config_overrides:
            return self.__config_overrides[override_var]
        env_var = env_var_name(section, key)
        if env_var not in os.environ or len(os.environ[env_var]) == 0:
            return default
        if section == 'pixeltable' and key in _FILE_ONLY_KEYS:
            if env_var not in self.__reported_env_vars:
                self.__reported_env_vars.add(env_var)
                config_file = self.__config_file
                if key not in _INSTALLATION_KEYS and self.__project_config_file is not None:
                    config_file = self.__project_config_file
                warnings.warn(
                    f'Ignoring {env_var}: {section}.{key} can only be set via the config file ({config_file}).',
                    category=excs.PixeltableWarning,
                    stacklevel=2,
                )
            return default
        return os.environ[env_var]

    def get_database_config(self, db_uri: catalog.Path) -> DatabaseConfig | None:
        """The [[pixeltable.database]] entry for the given path, if present."""
        db_name = LOCAL_DATABASE if db_uri.is_local else db_uri.catalog_uri.uri_str
        databases = self.get_value('database', list)
        if databases is None:
            return None
        return next((db for db in databases if db.name == db_name), None)

    def __hosted_database(self) -> str | None:
        """Return pxt://org:db on a hosted pod, the database the pod serves, and None anywhere else."""
        org = self.get_string_value('org', section='pxtcloud')
        db = self.get_string_value('db', section='pxtcloud')
        return f'pxt://{org}:{db}' if org and db else None

    def create_project_config(self, db_config: DatabaseConfig | None) -> ConfigSections:
        """Create the config for db_config.

        It contains:
        - the settings of the project config file, with the SHA-256 of each secret in place of its value
        - in place of the file's [[pixeltable.database]] list: a list with one entry for db_config (its name, vars
          and db_* settings), or no list if db_config is None

        A secret in the project config file is an error for a hosted database and for a project with a
        pixeltable.udf setting.
        """
        is_hosted = db_config is not None and db_config.name != LOCAL_DATABASE
        # the UDF servers of the pixeltable.udf setting get this config
        has_udf_setting = self.get_value('udf', dict) is not None
        result: ConfigSections = {}
        for section, options in self.__project_config.items():
            for key, (value, _) in options.items():
                if section == 'pixeltable' and key == 'database':
                    continue  # replaced by the entry for db_config
                if key in SECRET_KEYS:
                    if is_hosted or has_udf_setting:
                        raise self.__project_secret_error(section, key, db_config if is_hosted else None)
                    # an edit to a local secret still changes the config, and so restarts a local service
                    result.setdefault(section, {})[key] = hashlib.sha256(str(value).encode()).hexdigest()
                    continue
                result.setdefault(section, {})[key] = value

        if db_config is not None:
            entry: dict[str, Any] = {'name': db_config.name}
            if db_config.vars is not None:
                entry['vars'] = db_config.vars
            entry.update(db_config.settings or {})
            result.setdefault('pixeltable', {})['database'] = [entry]

        return result

    def __project_secret_error(self, section: str, key: str, hosted_db: DatabaseConfig | None) -> excs.RequestError:
        """Return the error for the secret section.key in the project config file.

        hosted_db: the hosted database of the config, or None for the local database
        """
        env_var = env_var_name(section, key)
        if hosted_db is not None:
            advice = (
                'and a hosted database receives its secrets through `pxt secret`. Remove it and run:\n'
                f'  pxt secret set {hosted_db.name} {env_var}=<value>'
            )
        else:
            # the control plane accepts a database-scoped secret only once the first update has registered the database
            advice = (
                'and `pxt db update` uploads the settings of that file to Pixeltable Cloud for the UDF servers of the '
                f'`pixeltable.udf` setting. Move it to {self.__config_file} or to the environment variable {env_var}. '
                f'Then set {env_var} for the UDF servers with `pxt secret set`, at one of two scopes:\n'
                f'- the organization, with <org> from `pxt org list`; every database in it without its own {env_var} '
                'receives the value as well:\n'
                f'    pxt secret set pxt://<org> {env_var}=<value>\n'
                '    pxt db update\n'
                '- the local database alone, with pxt://<org>:<db> from the output of the first `pxt db update`, which '
                'registers the database in Pixeltable Cloud:\n'
                '    pxt db update\n'
                f'    pxt secret set pxt://<org>:<db> {env_var}=<value>\n'
                '    pxt db update'
            )
        return excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f"'{section}.{key}' in {self.__project_config_file} is a secret, {advice}",
        )

    def __own_database_values(self, field: Literal['vars', 'settings']) -> dict[str, tuple[str, Path | None]]:
        """Return the `vars` or `settings` of the database we are connected to, each with the file that supplied it.

        On a hosted pod the process reads the db entry for pxt://org:db. Anywhere else it reads the local entry.
        """
        name = self.__hosted_database() or LOCAL_DATABASE
        result: dict[str, tuple[str, Path | None]] = {}
        for config, source in (
            (self.__home_config, self.__config_file),
            (self.__project_config, self.__project_config_file),
        ):
            entry = config.get('pixeltable', {}).get('database')
            if entry is None or not isinstance(entry[0], list):
                continue
            own = next((db for db in entry[0] if db.name == name), None)
            if own is None:
                continue
            values = own.vars if field == 'vars' else own.settings
            result.update({key: (value, source) for key, value in (values or {}).items()})
        return result

    def __database_setting(self, section: str, key: str) -> tuple[Any, Path | None] | None:
        """Return the value the database we are connected to sets for `key` (as db_<key>), with its source file."""
        if section == VAR_SECTION:
            return None  # a var named like a setting is not that setting
        name = f'db_{key}'
        if name not in _DATABASE_OVERRIDE_KEYS:
            return None
        if name in ('db_exporter_otlp_endpoint', 'db_exporter_otlp_protocol') and self.__hosted_database() is not None:
            # a hosted database's OTLP backend receives its telemetry from the collector in each of its pods, so the
            # pod's own process exports to that collector, at the address set in its environment
            return None
        return self.__own_database_values('settings').get(name)

    def __lookup_config_entry(self, section: str, key: str) -> tuple[Any, Path | None] | None:
        """Find key under section in __config_dict. Returns (value, source_path) or None."""
        if section == VAR_SECTION:
            return self.__own_database_values('vars').get(key)
        parts = section.split('.')
        # explicit type decl for readability
        top_section: dict[str, tuple[Any, Path | None]] | None = self.__config_dict.get(parts[0])
        if top_section is None:
            return None
        if len(parts) == 1:
            return top_section.get(key)

        if parts[1] not in top_section:
            return None
        sub_section, source = top_section[parts[1]]
        for p in parts[2:]:
            if not isinstance(sub_section, dict):
                return None
            sub_section = sub_section.get(p)
            if sub_section is None:
                return None
        if not isinstance(sub_section, dict) or key not in sub_section:
            return None
        return (sub_section[key], source)

    def __resolve(self, section: str, key: str) -> tuple[Any, Path | Literal['env'] | None] | None:
        """The value of section.key and its source, in precedence order: the connected database's db_<key>, then a
        pxt.init() override or the environment, then the config files."""
        setting = self.__database_setting(section, key)
        if setting is not None:
            return setting
        value = self.lookup_env(section, key)
        if value is not None:
            return value, 'env'
        return self.__lookup_config_entry(section, key)

    def get_value(self, key: str, expected_type: type[T], section: str = 'pixeltable') -> T | None:
        resolved = self.__resolve(section, key)
        if resolved is None or resolved[0] is None:
            return None
        value = resolved[0]
        try:
            if expected_type is bool and isinstance(value, str):
                if value.lower() not in ('true', 'false'):
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_CONFIGURATION,
                        f"Invalid value for configuration parameter '{section}.{key}': {value}",
                    )
                return value.lower() == 'true'  # type: ignore[return-value]
            if (expected_type is dict or expected_type is list) and isinstance(value, str):
                # Treat a string as a JSON-serialized dict or list
                value = json.loads(value)
            return expected_type(value)  # type: ignore[call-arg]
        except (ValueError, TypeError) as exc:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f"Invalid value for configuration parameter '{section}.{key}': {value}",
            ) from exc

    def get_string_value(self, key: str, section: str = 'pixeltable') -> str | None:
        return self.get_value(key, str, section)

    def get_int_value(self, key: str, section: str = 'pixeltable') -> int | None:
        return self.get_value(key, int, section)

    def get_float_value(self, key: str, section: str = 'pixeltable') -> float | None:
        return self.get_value(key, float, section)

    def get_bool_value(self, key: str, section: str = 'pixeltable') -> bool | None:
        return self.get_value(key, bool, section)

    def get_list_value(self, key: str, section: str = 'pixeltable') -> list[Any] | None:
        return self.get_value(key, list, section)

    def config_keys(self) -> list[ConfigKey]:
        """Return all configuration settings: the known-schema registry, plus active config vars."""
        result: list[ConfigKey] = []
        for section, options in KNOWN_CONFIG_OPTIONS.items():
            for key, info in options.items():
                if isinstance(info, tuple):
                    description, expected_type = info
                else:
                    description, expected_type = info, str
                result.append(ConfigKey(section=section, key=key, description=description, expected_type=expected_type))
        result.extend(self.__config_var_keys())
        return result

    def get_value_source(self, key: str, section: str = 'pixeltable') -> Path | Literal['env', 'unset']:
        """Return the source of the config value returned by get_value():
        - Path: the config file the value came from
        - 'env': an environment variable or a pxt.init() config override is set
        - 'unset': neither carries the value
        """
        resolved = self.__resolve(section, key)
        if resolved is None or resolved[1] is None:
            return 'unset'
        return resolved[1]

    def is_overridden(self, key: str, section: str = 'pixeltable') -> bool:
        """Whether pxt.init() supplied this setting, which outranks the environment and the config files but is
        outranked by a [[pixeltable.database]] entry.

        get_value_source() answers 'env' for such a setting too.
        """
        return f'{section}.{key}' in self.__config_overrides

    def env_keys(self) -> list[ConfigKey]:
        """The config settings that can be set via an environment variable."""
        return [ck for ck in self.config_keys() if is_env_key(ck)]

    def __config_var_keys(self) -> list[ConfigKey]:
        """The config vars from the config file and the environment."""
        keys = set(self.__section_keys(VAR_SECTION))
        for name, value in os.environ.items():
            # a config setting supplied by an env var needs to be uppercase
            suffix = name[len(VAR_ENV_PREFIX) :]
            if not name.startswith(VAR_ENV_PREFIX) or value == '' or suffix != suffix.upper():
                continue
            if re.fullmatch(_CONFIG_VAR_NAME_RE, suffix.lower()) is not None:
                keys.add(suffix.lower())
        return [
            ConfigKey(section=VAR_SECTION, key=key, description='user-defined config var', expected_type=str)
            for key in sorted(keys)
        ]

    def __warn_about_miscased_env_vars(self) -> None:
        """Warn about an environment variable that differs only in case from one this instance reads."""
        recognized = {env_var_name(ck.section, ck.key) for ck in self.config_keys()}
        for name in sorted(os.environ):
            if name == name.upper() or not name.upper().startswith('PIXELTABLE_'):
                continue
            upper = name.upper()
            if upper in recognized or upper.startswith(VAR_ENV_PREFIX):
                warnings.warn(
                    f'Ignoring {name}: environment variable names are uppercase; did you mean {upper}?',
                    category=excs.PixeltableWarning,
                    stacklevel=2,
                )

    def __section_keys(self, section: str) -> list[str]:
        """The keys defined in section."""
        if section == VAR_SECTION:
            return list(self.__own_database_values('vars'))
        parts = section.split('.')
        node: Any = self.__config_dict.get(parts[0])
        for p in parts[1:]:
            if not isinstance(node, dict):
                return []
            entry = node.get(p)
            node = entry[0] if isinstance(entry, tuple) else entry
        return list(node) if isinstance(node, dict) else []

    def describe_setting(self, section: str, key: str) -> str:
        """A printable description of a setting, incl. its source."""
        source = self.get_value_source(key, section)
        if source == 'env' and self.is_overridden(key, section):
            return f'{section}.{key} in the config_overrides of pxt.init()'
        if source == 'env':
            return f'{env_var_name(section, key)} in the environment'
        if source == 'unset':
            return f'{section}.{key}, no longer set'
        ck = next((ck for ck in self.config_keys() if (ck.section, ck.key) == (section, key)), None)
        # a pyproject.toml holds Pixeltable's settings under [tool], and an array of tables is written [[ ]]
        name = f'tool.{section}.{key}' if source.name == 'pyproject.toml' else f'{section}.{key}'
        if ck is not None and typing.get_origin(ck.expected_type) is list:
            name = f'[[{name}]]'
        if self.__database_setting(section, key) is not None:
            tool = 'tool.' if source.name == 'pyproject.toml' else ''
            name = f'[[{tool}pixeltable.database]].db_{key}'
        return f'{name} in {source}'


KNOWN_CONFIG_OPTIONS: dict[str, dict[str, Any]] = {
    'pixeltable': {
        'home': 'Path to the Pixeltable home directory',
        'config': 'Path to the Pixeltable config file',
        'pgdata': 'Path to the Pixeltable postgres data directory',
        'db': 'Postgres database name',
        'file_cache_size_g': 'Size of the file cache in GB',
        'file_cache_lease_s': 'Seconds a cached media file is protected from eviction after it is accessed',
        'cpu_pool_size': (
            'Number of threads for CPU-bound work, such as image decoding and UDFs declared with `run_in_thread=True` '
            '(default: number of CPU cores)',
            int,
        ),
        'time_zone': 'Default time zone for timestamps',
        'hide_warnings': 'Hide warnings from the console',
        'verbosity': 'Verbosity level for console output',
        'log_level': "Level of the 'pixeltable' logger, eg DEBUG (default: INFO)",
        'sql_log_level': "Level of the 'sqlalchemy.engine' logger: INFO logs SQL statements (default: WARNING)",
        'psycopg_log_level': "Level of the 'psycopg' logger (default: WARNING)",
        'show_progress': 'Show a progress tracker for long-running operations (default: false)',
        'api_key': 'API key for Pixeltable cloud',
        'input_media_dest': 'Default destination URI for input media data',
        'output_media_dest': 'Default destination URI for output (computed) media data',
        'r2_profile': 'AWS config profile name used to access R2 storage',
        's3_profile': 'AWS config profile name used to access S3 storage',
        'b2_profile': 'AWS config profile name used to access Backblaze B2 storage',
        'tigris_profile': 'AWS config profile name used to access Tigris object storage',
        'database': (
            'One entry per database the project uses: its variable bindings, per-database values for the media '
            'destinations and the OTLP endpoint and protocol (db_<key>), and for a hosted database the contents of '
            "its runtime image and its services' resources",
            list[DatabaseConfig],
        ),
        'udf': (
            "Resources of the Modal containers that run a UDF's calls, keyed by the UDF's path, eg "
            "'pixeltable.functions.huggingface.clip'",
            dict[str, UdfResources],
        ),
        'db_pool_size': ('Number of database connections the engine keeps open (default: 5)', int),
        'db_pool_max_overflow': (
            'Number of temporary database connections the engine may open beyond `db_pool_size` (default: 10)',
            int,
        ),
        'db_uri': 'No longer supported: remove it, and pass the pxt://org:db URI to the `pxt db` command instead',
    },
    'anthropic': {'api_key': 'Anthropic API key'},
    'azure': {'storage_account_name': 'Azure storage account name', 'storage_account_key': 'Azure storage account key'},
    'bedrock': {
        'api_key': 'AWS Bedrock API key',
        'region_name': 'AWS region for Bedrock (default: us-east-1)',
        'temp_location': 'S3 URI for temporary storage used by Bedrock async model invocations',
        'performance_config_latency': 'Performance setting for supported models (standard or optimized)',
        'service_tier': 'Processing tier for requests (priority, default, flex, or reserved)',
        'rate_limits': 'Per-model rate limits for Bedrock API requests',
    },
    'bfl': {'api_key': 'Black Forest Labs (BFL) API key', 'rate_limit': 'Rate limit for BFL API requests'},
    'deepseek': {
        'api_key': 'Deepseek API key',
        'base_url': 'Deepseek API base URL',
        'rate_limit': 'Rate limit for Deepseek API requests',
    },
    'fal': {'api_key': 'fal.ai API key', 'rate_limit': 'Rate limit for fal.ai API requests'},
    'fireworks': {'api_key': 'Fireworks API key', 'rate_limit': 'Rate limit for Fireworks API requests'},
    'gemini': {
        'api_key': (
            'Gemini API key for Google AI Studio only; '
            'for Vertex AI, use standard Google Gen AI SDK authentication instead'
        ),
        'rate_limits': 'Per-model rate limits for Gemini API requests',
    },
    'hf': {'token': 'Hugging Face access token'},
    'hopscotch': {
        'api_key': 'Hopscotch API key',
        'base_url': 'Hopscotch API base URL (default: https://api.hopscotchlabs.ai/v1)',
        'rate_limit': 'Rate limit for Hopscotch API requests',
    },
    'imagen': {'rate_limits': 'Per-model rate limits for Imagen API requests'},
    'groq': {'api_key': 'Groq API key', 'rate_limit': 'Rate limit for Groq API requests'},
    'jina': {'api_key': 'Jina AI API key', 'rate_limit': 'Rate limit for Jina AI API requests'},
    'mistral': {'api_key': 'Mistral API key', 'rate_limit': 'Rate limit for Mistral API requests'},
    'nebius': {
        'api_key': 'Nebius Token Factory API key',
        'rate_limit': 'Rate limit for Nebius Token Factory API requests',
    },
    'ollama': {'host': 'Ollama server URL'},
    'openai': {
        'api_key': 'OpenAI API key',
        'base_url': 'OpenAI API base URL',
        'api_version': 'API version if using Azure OpenAI',
        'rate_limits': 'Per-model rate limits for OpenAI API requests',
        'max_connections': 'Maximum number of concurrent OpenAI API connections that can be established',
        'max_keepalive_connections': 'Maximum number of keep-alive connections in the pool.'
        ' Must not exceed max_connections.',
        'read_timeout': 'HTTP read timeout',
        'write_timeout': 'HTTP write timeout',
    },
    'openllm': {
        'api_key': 'OpenLLM API key (optional for the local daemon)',
        'base_url': 'OpenLLM API base URL (default: the local daemon at http://127.0.0.1:8787/v1)',
        'rate_limit': 'Rate limit for OpenLLM API requests',
    },
    'openrouter': {
        'api_key': 'OpenRouter API key',
        'site_url': 'Optional URL for your application (for OpenRouter analytics)',
        'app_name': 'Optional name for your application (for OpenRouter analytics)',
        'rate_limit': 'Rate limit for OpenRouter API requests',
    },
    'otel': {
        'exporter_otlp_endpoint': 'OTLP collector endpoint (eg http://localhost:4318)',
        'exporter_otlp_protocol': "OTLP transport: 'http/protobuf' (default) or 'grpc'",
        'service_name': 'service.name resource attribute (default: pixeltable)',
        'exporter_otlp_headers': "OTLP headers as comma-separated 'key=value' pairs",
        'span_level': "Span verbosity: 'info' (default), 'debug', or 'trace'",
        'span_dump': 'File to append finished spans to, one JSON object per line',
        'metrics': 'Export metrics via OTLP (default: only when an OTLP endpoint is configured)',
        'logs': 'Export pixeltable logs via OTLP (default: false)',
    },
    'parallel': {'api_key': 'Parallel API key', 'rate_limit': 'Rate limit for Parallel API requests'},
    'replicate': {'api_token': 'Replicate API token'},
    'runwayml': {'api_secret': 'RunwayML API secret'},
    'together': {
        'api_key': 'Together API key',
        'rate_limits': 'Per-model category rate limits for Together API requests',
    },
    'twelvelabs': {
        'api_key': 'TwelveLabs API key',
        'rate_limit': 'Rate limit for TwelveLabs API requests',
        'timeout': 'Seconds to wait for asynchronous TwelveLabs operations to complete (default: 600)',
    },
    'veo': {'rate_limits': 'Per-model rate limits for Veo API requests'},
    'vlmrun': {
        'api_key': 'VLM Run API key',
        'rate_limit': 'Rate limit for VLM Run API requests',
        'timeout': 'Maximum seconds for one VLM Run call, including its uploads, polling and download (default: 1800)',
    },
    'vlmrun_gateway': {
        'base_url': 'VLM Run Gateway base URL (default: https://gateway.vlm.run/v1/openai)',
        'rate_limit': 'Rate limit for VLM Run Gateway requests',
    },
    'voyage': {'api_key': 'Voyage AI API key', 'rate_limit': 'Rate limit for Voyage AI API requests'},
    'pypi': {'api_key': 'PyPI API key (for internal use only)'},
}


# settings that must have the same value in every process of the instance or project: only a config file can set
# them, not an environment variable or pxt.init()
_FILE_ONLY_KEYS = frozenset({'file_cache_size_g', 'file_cache_lease_s', 'udf'})

# settings that configure the installation rather than one project, so a project config file may not set them
_INSTALLATION_KEYS = frozenset(
    {
        'home',
        'config',
        'pgdata',
        'db',
        'file_cache_size_g',
        'file_cache_lease_s',
        'db_pool_size',
        'db_pool_max_overflow',
    }
)

# settings that contain credentials
SECRET_KEYS = frozenset({'api_key', 'api_secret', 'api_token', 'token', 'storage_account_key', 'exporter_otlp_headers'})

# whitelist of allowed setting overrides for individual dbs; the db_ prefix keeps them apart from the db
# section's own fields such as name and cpu
_DATABASE_OVERRIDE_KEYS = frozenset(
    {'db_input_media_dest', 'db_output_media_dest', 'db_exporter_otlp_endpoint', 'db_exporter_otlp_protocol'}
)

# the settings pxt.init() accepts, ie. the ones a single process may set
KNOWN_CONFIG_OVERRIDES = {
    f'{section}.{key}': info
    for section, section_dict in KNOWN_CONFIG_OPTIONS.items()
    for key, info in section_dict.items()
    if not (section == 'pixeltable' and key in _FILE_ONLY_KEYS)
}
