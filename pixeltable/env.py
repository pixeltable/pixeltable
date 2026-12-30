from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import datetime
import http.server
import importlib
import importlib.metadata
import importlib.util
import inspect
import logging
import math
import os
import shutil
import sys
import threading
import types
import typing
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from sys import stdout
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, NamedTuple, TypeVar, overload
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pixeltable_pgserver
import psutil
import pydantic
import sqlalchemy as sql
import tzlocal
from pillow_heif import register_heif_opener
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

from pixeltable import exceptions as excs
from pixeltable.config import Config
from pixeltable.service.resources import UdfResources
from pixeltable.utils import fault_injection
from pixeltable.utils.console_output import ConsoleLogger, ConsoleMessageFilter, ConsoleOutputHandler, map_level
from pixeltable.utils.dbms import Dbms, PostgresqlDbms
from pixeltable.utils.fault_injection import FaultLocation
from pixeltable.utils.http_server import _logger as _http_server_logger, make_server
from pixeltable.utils.object_stores import (
    ObjectPath,
    StorageTarget,
    home_bucket_uri,
    reject_local_dest_in_project,
    warn_if_pxtfs,
)
from pixeltable.utils.sql import add_option_to_db_url, redact_db_url

if TYPE_CHECKING:
    # aliased to avoid clashing with pathlib.Path above; env<->catalog is circular, so this stays type-only
    from pixeltable.catalog.path import Path as CatalogPath

_logger = logging.getLogger(__name__)

LOG_FMT_STR = '%(asctime)s %(levelname)s %(threadName)s %(name)s %(filename)s:%(lineno)d: %(message)s'

T = TypeVar('T')

_UDF_RESOURCES_ADAPTER = pydantic.TypeAdapter(dict[str, UdfResources])


@dataclasses.dataclass(frozen=True)
class UdfConfig:
    """A UDF's entry in the pixeltable.udf setting."""

    # the UDF's path in the setting; the control plane identifies the UDF's server by it
    setting_path: str
    resources: UdfResources


@dataclasses.dataclass(frozen=True)
class UdfEndpoints:
    """The URLs of a database's UDF servers, and the headers that authorize calls to them."""

    # keyed by the UDF's path in the pixeltable.udf setting
    server_urls: dict[str, str]
    # sent with every request
    headers: dict[str, str] = dataclasses.field(repr=False)


_DEFAULT_CLOUD_HOST = 'pxt.run'


def init_log_level(logger: logging.Logger, config: Config, config_key: str, *, default: int) -> None:
    """Set logger's level from the config option 'pixeltable.<config_key>', falling back to default.

    A logger whose level has already been set keeps it.
    """
    if logger.level != logging.NOTSET:
        return
    level_name = config.get_string_value(config_key)
    if level_name is None:
        logger.setLevel(default)
        return
    level = logging.getLevelNamesMapping().get(level_name.strip().upper())
    if level is None:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f"Invalid value for configuration parameter 'pixeltable.{config_key}': {level_name}",
        )
    logger.setLevel(level)


_DEFAULT_DB_POOL_SIZE = 5
_DEFAULT_DB_POOL_MAX_OVERFLOW = 10


def store_app_name() -> str:
    """The application_name that this process's connections report to the store.

    Identifies them in pg_stat_activity; the pid makes it distinguishable from the connections of other Pixeltable
    processes running against the same database.
    """
    return f'pixeltable-{os.getpid()}'


# Pixeltable DB name is used verbatim as Postgres DB name. Postgres will truncate anything longer than 63 bytes.
MAX_DB_NAME_LEN = 63


def validate_db_name(db_name: str) -> None:
    from pixeltable.catalog.globals import is_valid_identifier

    if not is_valid_identifier(db_name, allow_hyphens=True):
        raise excs.RequestError(excs.ErrorCode.INVALID_CONFIGURATION, f'Invalid database name: {db_name!r}')
    if len(db_name) > MAX_DB_NAME_LEN:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'Database name is too long ({len(db_name)} characters; the limit is {MAX_DB_NAME_LEN}): {db_name}',
        )


class Env:
    """
    Store runtime globals for both local and non-local environments.
    For a local environment, Pixeltable uses an embedded PostgreSQL server that runs locally in a separate process.
    For a non-local environment, Pixeltable uses a connection string to the externally managed database.
    """

    _instance: Env | None = None
    __initializing: bool = False
    _init_lock: threading.RLock = threading.RLock()

    _media_dir: Path | None
    _file_cache_dir: Path | None  # cached object files with external URL
    _dataset_cache_dir: Path | None  # cached datasets (eg, pytorch or COCO)
    _log_dir: Path | None  # log files
    _tmp_dir: Path | None  # any tmp files, in one TempStore directory per process
    _services_dir: Path | None  # registry of local services
    _sa_engine: sql.engine.base.Engine | None
    _catalog_id: str | None  # SystemInfoMd.catalog_id of the connected database
    _pgdata_dir: Path | None
    _db_name: str | None
    _db_server: pixeltable_pgserver.PostgresServer | None  # set only when running in local environment
    _db_url: str | None
    _default_time_zone: ZoneInfo | None
    _verbosity: int

    # info about optional packages that are utilized by some parts of the code
    __optional_packages: dict[str, PackageInfo]
    _optional_packages_lock: threading.Lock  # guards the lazy is_installed/version fields of __optional_packages

    _httpd: http.server.HTTPServer | None
    _http_address: str | None
    # List of loggers and file handlers to cleanup in the end. File handlers can repeat.
    _managed_logging_handlers: list[tuple[logging.Logger, logging.Handler]]
    _logfilename: str | None
    _file_cache_size_g: float
    _file_cache_lease_s: float
    _default_input_media_dest: str | None
    _default_output_media_dest: str | None
    _cell_materialization_dest: str | None
    _cloud_org: str | None
    _cloud_db: str | None
    _object_store_clients: dict[tuple[StorageTarget, ObjectStoreClientKind], S3CompatClientDict]
    _object_store_clients_lock: threading.Lock
    _default_video_encoder: str | None
    _default_video_encoder_lock: threading.Lock
    _initialized: bool

    _resource_pool_info: dict[str, Any]
    _resource_pool_lock: threading.Lock
    _cpu_pool: concurrent.futures.ThreadPoolExecutor | None
    # the last result of udf_configs(), with the config setting that produced it
    _udf_configs_cache: tuple[dict[str, Any], dict[str, UdfConfig]] | None
    # the endpoints of the UDF servers; valid until this process changes the local database's deployment, re-imports
    # project code or gets a failed call, each of which drops them
    _udf_endpoints: UdfEndpoints | None
    _dbms: Dbms | None
    _db_lock: threading.Lock  # serializes ensure_connected()
    _db_connected: bool

    @classmethod
    def get(cls) -> Env:
        if cls._instance is not None:
            return cls._instance
        # _init_lock is a reentrant lock, so that circular calls to _init_env() don't end up deadlocking (and instead
        # hit the assertion in _init_env())
        with cls._init_lock:
            if cls._instance is None:
                cls._init_env(connect=False)
        return cls._instance

    @classmethod
    def _init_env(cls, reinit_db: bool = False, *, connect: bool = True) -> None:
        assert not cls.__initializing, 'Circular env initialization detected.'
        cls.__initializing = True
        if cls._instance is not None:
            cls._instance._clean_up()
        cls._instance = None
        env = Env()
        try:
            env._set_up()
            # before connecting, as for a caller of get(): a metadata upgrade imports the modules of stored UDFs, and
            # working out a return type there can call get()
            cls._instance = env
            if connect:
                env.ensure_connected(reinit_db=reinit_db)
        except BaseException:
            cls._instance = None
            raise
        finally:
            # Reset the initializing flag, even if setup fails.
            # This prevents the environment from being left in a broken state.
            cls.__initializing = False

    def __init__(self) -> None:
        assert self._instance is None, 'Env is a singleton; use Env.get() to access the instance'

        self._media_dir = None  # computed media files
        self._object_store_clients = {}
        self._object_store_clients_lock = threading.Lock()
        self._file_cache_dir = None  # cached object files with external URL
        self._dataset_cache_dir = None  # cached datasets (eg, pytorch or COCO)
        self._log_dir = None  # log files
        self._tmp_dir = None  # any tmp files
        self._services_dir = None
        self._sa_engine = None
        self._catalog_id = None
        self._pgdata_dir = None
        self._db_name = None
        self._db_server = None
        self._db_url = None
        self._default_time_zone = None
        self.__optional_packages = {}
        self._optional_packages_lock = threading.Lock()
        self._httpd = None
        self._http_address = None
        self._default_video_encoder = None
        self._default_video_encoder_lock = threading.Lock()

        self._logfilename = None
        self._managed_logging_handlers = []
        self._initialized = False

        self._resource_pool_info = {}
        self._resource_pool_lock = threading.Lock()
        self._cpu_pool = None
        self._udf_configs_cache = None
        self._udf_endpoints = None
        self._dbms = None
        self._db_lock = threading.Lock()
        self._db_connected = False

        # Maps a table's id to the catalog uri it belongs to ('' for the in-process catalog). Populated whenever
        # a table is materialized, so a ColumnRef can resolve its table against the right catalog. Lives here
        # (process-global) rather than on the per-thread runtime because Table handles are shared across threads;
        # the mapping is immutable per table id, so concurrent updates are idempotent.
        self._tbl_catalog_uris: dict[UUID, CatalogPath] = {}
        self._tbl_catalog_uris_lock = threading.Lock()

    @property
    def db_url(self) -> str:
        assert self._db_connected
        return self._db_url

    @property
    def redacted_db_url(self) -> str:
        """The db url with its password masked, for logging and for display."""
        return redact_db_url(self.db_url)

    @property
    def http_address(self) -> str:
        assert self._http_address is not None
        return self._http_address

    @property
    def is_proxy_daemon(self) -> bool:
        return os.environ.get('PIXELTABLE_PROXY_DAEMON') == '1'

    @overload
    def hosted_db(self, *, required: Literal[True]) -> tuple[str, str]: ...

    @overload
    def hosted_db(self, *, required: bool = False) -> tuple[str, str] | None: ...

    def hosted_db(self, *, required: bool = False) -> tuple[str, str] | None:
        """(org, db) of the hosted database; the cloud sets PXTCLOUD_ORG and PXTCLOUD_DB on its pods."""
        if self._cloud_org and self._cloud_db:
            return self._cloud_org, self._cloud_db
        if required:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                'Internal error: PXTCLOUD_ORG and PXTCLOUD_DB are not present in the container.',
            )
        return None

    @property
    def user(self) -> str | None:
        return Config.get().get_string_value('user')

    @user.setter
    def user(self, user: str | None) -> None:
        if user is None:
            if 'PIXELTABLE_USER' in os.environ:
                del os.environ['PIXELTABLE_USER']
        else:
            os.environ['PIXELTABLE_USER'] = user

    @property
    def default_time_zone(self) -> ZoneInfo | None:
        return self._default_time_zone

    @default_time_zone.setter
    def default_time_zone(self, tz: ZoneInfo | None) -> None:
        """Set the default time zone, or the configured one if tz is None."""
        self._default_time_zone = ZoneInfo(self._get_tz_name()) if tz is None else tz
        if self._db_connected:
            # the engine's connections use the default time zone
            self.engine.dispose()
            self._create_engine()

    def record_tbl_catalog_uri(self, tbl_id: UUID, catalog_uri: CatalogPath) -> None:
        """Record which catalog a table belongs to. The mapping is immutable per table id."""
        with self._tbl_catalog_uris_lock:
            self._tbl_catalog_uris[tbl_id] = catalog_uri

    def tbl_catalog_uri(self, tbl_id: UUID) -> CatalogPath:
        """Return the catalog a table belongs to, defaulting to ROOT_PATH (the in-process catalog) if unrecorded."""
        from pixeltable.catalog.path import ROOT_PATH

        with self._tbl_catalog_uris_lock:
            return self._tbl_catalog_uris.get(tbl_id, ROOT_PATH)

    @property
    def verbosity(self) -> int:
        return self._verbosity

    @property
    def dbms(self) -> Dbms:
        assert self._db_connected
        return self._dbms

    @property
    def is_local(self) -> bool:
        assert self._db_connected
        return self._db_server is not None

    def has_local_db(self) -> bool:
        """Whether the install has a local database. A call doesn't start Postgres."""
        config = Config.get()
        if self._db_connected or config.get_string_value('DB_CONNECT_STR') is not None:
            return True
        # initdb writes PG_VERSION; a data directory without it has no cluster
        return (self._configured_pgdata_dir(config) / 'PG_VERSION').is_file()

    def _configured_pgdata_dir(self, config: Config) -> Path:
        return Path(config.lookup_env('pixeltable', 'pgdata', str(config.home / 'pgdata')))

    def is_notebook(self) -> bool:
        """Return True if running in a Jupyter notebook."""
        try:
            shell = get_ipython()  # type: ignore[name-defined]
            return 'ZMQInteractiveShell' in str(shell)
        except NameError:
            return False

    def is_installed_package(self, package_name: str) -> bool:
        assert package_name in self.__optional_packages
        return self.__optional_packages[package_name].is_installed

    @property
    def console_logger(self) -> ConsoleLogger:
        return self._console_logger

    def _get_tz_name(self) -> str:
        """Get the time zone name from the configuration, or the system local time zone if not specified.

        Returns:
            str: The time zone name.

        Raises:
            RequestError: INVALID_CONFIGURATION if the configured time zone is not a known zone.
        """
        tz_name = Config.get().get_string_value('time_zone')
        if tz_name is not None:
            # Validate tzname
            try:
                _ = ZoneInfo(tz_name)
            except (ZoneInfoNotFoundError, ValueError) as e:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f"Invalid value for configuration parameter 'pixeltable.time_zone': {tz_name}. Use an IANA time "
                    'zone name, such as `UTC` or `America/New_York`.',
                    guide='expressions',
                ) from e
        else:
            tz_name = tzlocal.get_localzone_name()
        return tz_name

    def _set_up(self) -> None:
        if self._initialized:
            return

        os.environ['TOKENIZERS_PARALLELISM'] = 'false'

        config = Config.get()

        self._initialized = True
        self._default_time_zone = ZoneInfo(self._get_tz_name())

        self._media_dir = Config.get().home / 'media'
        self._file_cache_dir = Config.get().home / 'file_cache'
        self._dataset_cache_dir = Config.get().home / 'dataset_cache'
        self._log_dir = Config.get().home / 'logs'
        self._tmp_dir = Config.get().home / 'tmp'
        self._services_dir = Config.get().home / 'services'

        self._media_dir.mkdir(exist_ok=True)
        self._file_cache_dir.mkdir(exist_ok=True)
        self._dataset_cache_dir.mkdir(exist_ok=True)
        self._log_dir.mkdir(exist_ok=True)
        self._tmp_dir.mkdir(exist_ok=True)
        self._services_dir.mkdir(exist_ok=True)

        self._file_cache_size_g = config.get_float_value('file_cache_size_g')
        if self._file_cache_size_g is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                'pixeltable/file_cache_size_g is missing from configuration\n'
                f'(either add a `file_cache_size_g` entry to the `pixeltable` section of {Config.get().config_file},\n'
                'or set the PIXELTABLE_FILE_CACHE_SIZE_G environment variable)',
            )

        # how long an accessed cache file is protected from eviction; exceeds the expected duration of a single
        # query/insert so a file fetched at the start of an operation is still present when the operation needs it
        lease_s = config.get_float_value('file_cache_lease_s')
        self._file_cache_lease_s = 600.0 if lease_s is None else lease_s

        cpu_pool_size = config.get_int_value('cpu_pool_size')
        if cpu_pool_size is not None and cpu_pool_size <= 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'pixeltable/cpu_pool_size must be a positive integer, got {cpu_pool_size}',
            )
        if cpu_pool_size is None:
            num_cpus = os.cpu_count()
            cpu_pool_size = 4 if num_cpus is None else num_cpus
        # the executor starts a thread only when a job needs one
        self._cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=cpu_pool_size, thread_name_prefix='pxt-cpu')

        self._cloud_org = config.get_string_value('org', section='pxtcloud')
        self._cloud_db = config.get_string_value('db', section='pxtcloud')
        self._default_input_media_dest = config.get_string_value('input_media_dest')
        self._default_output_media_dest = config.get_string_value('output_media_dest')
        self._cell_materialization_dest = None
        hosted_db = self.hosted_db()
        if hosted_db is not None:
            org, db = hosted_db
            home_bucket = home_bucket_uri(org, db)
            if self._default_input_media_dest is None:
                self._default_input_media_dest = home_bucket
            if self._default_output_media_dest is None:
                self._default_output_media_dest = home_bucket
            # a hosted pod's local disk does not survive a restart and is not shared with the database's other pods
            self._cell_materialization_dest = home_bucket
        for mode, uri in (('input', self._default_input_media_dest), ('output', self._default_output_media_dest)):
            if uri is not None:
                try:
                    _ = ObjectPath.parse_object_storage_addr(uri, False)
                except Exception as e:
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_CONFIGURATION, f'Invalid {mode} media destination URI: {uri}'
                    ) from e
                reject_local_dest_in_project(uri, f'{mode}_media_dest', excs.ErrorCode.INVALID_CONFIGURATION)
                # the home-bucket default above is spelled pxt://, and a daemon runs none of the user's code
                if not self.is_proxy_daemon:
                    warn_if_pxtfs(uri, f'{mode}_media_dest')

        # Disable spurious warnings:
        # Suppress tqdm's ipywidgets warning in Jupyter environments
        warnings.filterwarnings('ignore', message='IProgress not found')
        # suppress Rich's ipywidgets warning in Jupyter environments
        warnings.filterwarnings('ignore', message='install "ipywidgets" for Jupyter support')
        if config.get_bool_value('hide_warnings'):
            # Disable more warnings
            warnings.simplefilter('ignore', category=UserWarning)
            warnings.simplefilter('ignore', category=FutureWarning)

        # if we're running in a Jupyter notebook, warn about missing ipywidgets
        if self.is_notebook() and importlib.util.find_spec('ipywidgets') is None:
            warnings.warn(
                'Progress reporting is disabled because ipywidgets is not installed. '
                'To fix this, run: `pip install ipywidgets`',
                stacklevel=1,
            )

        # Set verbosity level for user visible console messages
        self._verbosity = config.get_int_value('verbosity')
        if self._verbosity is None:
            self._verbosity = 1
        stdout_handler = ConsoleOutputHandler(stream=stdout)
        stdout_handler.setLevel(map_level(self._verbosity))
        stdout_handler.addFilter(ConsoleMessageFilter())
        pxt_logger = logging.getLogger('pixeltable')

        init_log_level(pxt_logger, config, 'log_level', default=logging.INFO)
        pxt_logger.propagate = False
        pxt_logger.addHandler(stdout_handler)
        self._managed_logging_handlers.append((pxt_logger, stdout_handler))
        self._console_logger = ConsoleLogger(pxt_logger)

        # configure pxt_logger to log to a file
        self._logfilename = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.log'
        fh = logging.FileHandler(self._log_dir / self._logfilename, mode='w')
        fh.setFormatter(logging.Formatter(LOG_FMT_STR))
        pxt_logger.addHandler(fh)
        self._managed_logging_handlers.append((pxt_logger, fh))

        # Configure sqlalchemy logging. Pixeltable users don't need to see the SQL queries by default
        sql_logger = logging.getLogger('sqlalchemy.engine')
        init_log_level(sql_logger, config, 'sql_log_level', default=logging.WARNING)
        sql_logger.addHandler(fh)
        sql_logger.propagate = False
        self._managed_logging_handlers.append((sql_logger, fh))

        # Configure psycopg logging. Its warnings (e.g. Pipeline.__exit__ noise) belong in the log file, not on
        # the user's console.
        psycopg_logger = logging.getLogger('psycopg')
        init_log_level(psycopg_logger, config, 'psycopg_log_level', default=logging.WARNING)
        psycopg_logger.addHandler(fh)
        psycopg_logger.propagate = False
        self._managed_logging_handlers.append((psycopg_logger, fh))

        # configure pyav logging
        av_logfilename = self._logfilename.replace('.log', '_av.log')
        av_fh = logging.FileHandler(self._log_dir / av_logfilename, mode='w')
        av_fh.setFormatter(logging.Formatter(LOG_FMT_STR))
        av_logger = logging.getLogger('libav')
        av_logger.addHandler(av_fh)
        self._managed_logging_handlers.append((av_logger, av_fh))
        av_logger.propagate = False

        # configure web-server logging
        http_logfilename = self._logfilename.replace('.log', '_http.log')
        http_fh = logging.FileHandler(self._log_dir / http_logfilename, mode='w')
        http_fh.setFormatter(logging.Formatter(LOG_FMT_STR))
        _http_server_logger.addHandler(http_fh)
        self._managed_logging_handlers.append((_http_server_logger, http_fh))
        _http_server_logger.propagate = False

        # Route uvicorn's loggers to the main pxt log file
        uvicorn_logger = logging.getLogger('uvicorn')
        if uvicorn_logger.level == logging.NOTSET:
            uvicorn_logger.setLevel(logging.INFO)
        uvicorn_logger.addHandler(fh)
        uvicorn_logger.propagate = False
        self._managed_logging_handlers.append((uvicorn_logger, fh))

        self.clear_tmp_dir()
        self._set_up_runtime()

    def ensure_connected(self, reinit_db: bool = False) -> None:
        """Start or connect to the database, create its metadata and upgrade it, unless that already happened."""
        if self._db_connected:
            return
        with self._db_lock:
            if self._db_connected:
                return
            try:
                self._set_up_db(reinit_db)
            except BaseException:
                self._disconnect()
                raise
            self._db_connected = True

    def _set_up_db(self, reinit_db: bool) -> None:
        self._init_db(Config.get())
        is_local = self._db_server is not None
        if reinit_db and not is_local:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                'Reinitializing pixeltable database is not supported when running in non-local environment',
            )

        redacted_db_url = redact_db_url(self._db_url)
        if is_local:
            # Embedded postmaster: create or reset the database as needed.
            with self._store_db_lock():
                if reinit_db and self._store_db_exists(self._db_name):
                    self._drop_store_db()

                create_db = not self._store_db_exists(self._db_name)
                if create_db:
                    _logger.info(f'creating database at: {redacted_db_url}')
                    self._create_store_db()
                else:
                    _logger.info(f'found database at: {redacted_db_url}')
        else:
            # External DB: pre-provisioned; no local setup needed.
            _logger.info(f'Using external database at: {redacted_db_url}')

        self._create_engine()

        # Create catalog tables and system metadata
        self._init_metadata()

        self.console_logger.info(f'Connected to Pixeltable database at: {redacted_db_url}')
        fault_injection.process_fault(FaultLocation.ENV_SET_UP_DB_BEFORE_UPGRADE)
        self._upgrade_metadata()
        from pixeltable import metadata

        # after the upgrade, which adds catalog_id to the metadata of an older version
        self._catalog_id = metadata.catalog_id(self._sa_engine)

    def _disconnect(self) -> None:
        if self._sa_engine is not None:
            self._sa_engine.dispose()
        self._sa_engine = None
        self._catalog_id = None
        self._dbms = None
        self._db_url = None
        self._db_name = None
        self._db_server = None
        self._pgdata_dir = None

    def _init_db(self, config: Config) -> None:
        """
        Initialize the pixeltable database along with its associated DBMS.
        """
        db_connect_str = config.get_string_value('DB_CONNECT_STR')
        if db_connect_str is not None:
            try:
                db_url = sql.make_url(db_connect_str)
            except (sql.exc.ArgumentError, ValueError) as e:
                # SQLAlchemy quotes the whole string it could not parse, password and all; replacing the
                # empty string would put the marker between every character of the message
                detail = str(e) if db_connect_str == '' else str(e).replace(db_connect_str, '<redacted>')
                error = f'Invalid db connection string: {detail}'
                _logger.error(error)
                raise excs.RequestError(excs.ErrorCode.INVALID_CONFIGURATION, error) from e
            self._db_url = db_url.render_as_string(hide_password=False)
            self._db_name = db_url.database  # use the dbname given in connect string
            # Does not load a dialect plugin, so an unknown DBMS raises Unsupported DBMS below.
            dialect = db_url.get_backend_name()
            if dialect == 'postgresql':
                # Ensure psycopg v3 driver is used; the default postgresql:// scheme may resolve to psycopg2.
                if db_url.drivername == 'postgresql':
                    db_url = db_url.set(drivername='postgresql+psycopg')
                    self._db_url = db_url.render_as_string(hide_password=False)
                self._dbms = PostgresqlDbms(db_url)
                # External PostgreSQL: database is pre-provisioned. Connect directly — no existence check needed.
            else:
                raise excs.RequestError(excs.ErrorCode.INVALID_CONFIGURATION, f'Unsupported DBMS {dialect}')
            _logger.info(f'Using database at: {redact_db_url(self._db_url)}')
        else:
            # the database name is an identifier, and is folded everywhere else it enters (Path, pxt localproxy)
            from pixeltable.catalog.globals import fold_identifier

            configured_name = config.get_string_value('db')
            if configured_name:
                validate_db_name(configured_name)
            folded_name = fold_identifier(configured_name) if configured_name else 'pixeltable'
            self._pgdata_dir = self._configured_pgdata_dir(config)
            self._db_server = pixeltable_pgserver.get_server(self._pgdata_dir, cleanup_mode=None)
            self._set_local_db(folded_name)
            # Legacy database (with an unfolded name) fallback
            if (
                configured_name is not None
                and configured_name != folded_name
                and not self._store_db_exists(folded_name)
                and self._store_db_exists(configured_name)
            ):
                self.console_logger.warning(
                    f'Using database {configured_name!r}, which predates case-folded database names'
                )
                self._set_local_db(configured_name)
        assert self._dbms is not None
        assert self._db_url is not None
        assert self._db_name is not None

    @retry(
        stop=stop_after_attempt(3),  # Stop after 3 attempts
        wait=wait_exponential_jitter(initial=0.2, max=1.0, jitter=0.2),  # Exponential backoff with jitter
    )
    def _init_metadata(self) -> None:
        """
        Create pixeltable metadata tables and system metadata.
        This is an idempotent operation.

        Retry logic handles race conditions when multiple Pixeltable processes
        attempt to initialize metadata tables simultaneously. The first process may succeed
        in creating tables while others encounter database constraints (e.g., "table already exists").
        Exponential backoff with jitter reduces contention between competing processes.
        """
        assert self._sa_engine is not None
        from pixeltable import metadata

        _logger.debug('Creating pixeltable metadata')
        metadata.schema.base_metadata.create_all(self._sa_engine, checkfirst=True)
        metadata.create_system_info(self._sa_engine)

    def _create_engine(self) -> None:
        # Add timezone and application_name options to connection string
        assert self._default_time_zone is not None
        updated_url = add_option_to_db_url(self._db_url, f'-c timezone={self._default_time_zone.key}')
        updated_url = add_option_to_db_url(updated_url, f'-c application_name={store_app_name()}')

        config = Config.get()
        pool_size = config.get_int_value('db_pool_size')
        if pool_size is None:
            pool_size = _DEFAULT_DB_POOL_SIZE
        pool_max_overflow = config.get_int_value('db_pool_max_overflow')
        if pool_max_overflow is None:
            pool_max_overflow = _DEFAULT_DB_POOL_MAX_OVERFLOW

        self._sa_engine = sql.create_engine(
            updated_url,
            isolation_level=self._dbms.transaction_isolation_level,
            pool_size=pool_size,
            max_overflow=pool_max_overflow,
            pool_pre_ping=True,
        )

        _logger.info(f'Created SQLAlchemy engine at: {redact_db_url(self._db_url)}')
        _logger.info(f'Engine dialect: {self._sa_engine.dialect.name}')
        _logger.info(f'Engine driver : {self._sa_engine.dialect.driver}')
        _logger.info(f'Engine connection pool: {pool_size} + {pool_max_overflow}')

    def _set_local_db(self, db_name: str) -> None:
        """Point this Env at `db_name` on the embedded server."""
        assert self._db_server is not None
        self._db_name = db_name
        self._db_url = self._db_server.get_uri(database=db_name, driver='psycopg')
        self._dbms = PostgresqlDbms(sql.make_url(self._db_url))

    @contextlib.contextmanager
    def _store_db_lock(self) -> Iterator[None]:
        """Serialize creating and dropping this Env's database across processes."""
        engine = sql.create_engine(self._dbms.default_system_db_url(), future=True)
        try:
            with engine.begin() as conn:
                conn.execute(sql.text('SELECT pg_advisory_xact_lock(hashtext(:db_name))'), {'db_name': self._db_name})
                yield
        finally:
            engine.dispose()

    def _store_db_exists(self, db_name: str) -> bool:
        """Whether `db_name`, defaulting to this Env's database, exists in the store."""
        engine = sql.create_engine(self._dbms.default_system_db_url(), future=True)
        try:
            with engine.begin() as conn:
                stmt = f"SELECT COUNT(*) FROM pg_database WHERE datname = '{db_name}'"
                result = conn.scalar(sql.text(stmt))
                assert result <= 1
                return result == 1
        finally:
            engine.dispose()

    def _create_store_db(self) -> None:
        assert self._db_name is not None
        # create the db
        engine = sql.create_engine(self._dbms.default_system_db_url(), future=True, isolation_level='AUTOCOMMIT')
        preparer = engine.dialect.identifier_preparer
        try:
            with engine.begin() as conn:
                stmt = self._dbms.create_db_stmt(preparer.quote(self._db_name))
                conn.execute(sql.text(stmt))
        finally:
            engine.dispose()

        # enable pgvector
        engine = sql.create_engine(self._db_url, future=True, isolation_level='AUTOCOMMIT')
        try:
            with engine.begin() as conn:
                conn.execute(sql.text('CREATE EXTENSION vector'))
        finally:
            engine.dispose()

    def _drop_store_db(self) -> None:
        assert self._db_name is not None
        engine = sql.create_engine(self._dbms.default_system_db_url(), future=True, isolation_level='AUTOCOMMIT')
        preparer = engine.dialect.identifier_preparer
        try:
            with engine.begin() as conn:
                # drop db; the statement force-terminates any active connections to it
                stmt = self._dbms.drop_db_stmt(preparer.quote(self._db_name))
                conn.execute(sql.text(stmt))
        finally:
            engine.dispose()

    def _upgrade_metadata(self) -> None:
        from pixeltable import metadata

        metadata.upgrade_md(self._sa_engine)

    def gateway_domain(self) -> str:
        """Return the domain under which the Cloud gateway serves every database, such as svc.pxt.run."""
        # cloud_host is deliberately not a registered config option: PIXELTABLE_CLOUD_HOST is the only override
        domain = Config.get().get_string_value('cloud_host') or _DEFAULT_CLOUD_HOST
        if ':' in domain:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'Invalid PIXELTABLE_CLOUD_HOST value {domain!r}: expected a domain without a scheme or port, '
                'such as dev.pxt.run.',
            )
        # each Cloud deployment, such as dev or prod, serves its gateway under svc.<domain>
        return f'svc.{domain}'

    def gateway_origin(self, org: str, db: str) -> str:
        """Return the HTTPS origin of the Cloud gateway for pxt://org:db."""
        return f'https://{org}-{db}.{self.gateway_domain()}'

    def object_store_clients(self, target: StorageTarget, kind: ObjectStoreClientKind = 'client') -> S3CompatClientDict:
        """The boto3 client (or resource) cache of an S3-compatible storage target."""
        with self._object_store_clients_lock:
            key = (target, kind)
            if key not in self._object_store_clients:
                profile = Config.get().get_string_value(f'{target.value}_profile')
                self._object_store_clients[key] = S3CompatClientDict(profile=profile, clients={})
            return self._object_store_clients[key]

    def create_client(self, name: str) -> Any:
        """
        Resolves config parameters and calls the registered init function to create a new client instance.
        """
        with _client_factories_lock:
            client_factory = _client_factories[name]

        # Retrieve parameters required to construct the requested client.
        init_kwargs: dict[str, Any] = {}
        for param in client_factory.params.values():
            # Determine the type of the parameter for proper config parsing.
            pname = param.name
            t = param.annotation
            # Deference T | None
            if typing.get_origin(t) in (typing.Union, types.UnionType):
                args = typing.get_args(t)
                if args[0] is type(None):
                    t = args[1]
                elif args[1] is type(None):
                    t = args[0]
            assert isinstance(t, type), t
            arg: Any = Config.get().get_value(pname, t, section=name)
            if arg is not None:
                init_kwargs[pname] = arg
            elif param.default is inspect.Parameter.empty:
                raise excs.AuthorizationError(
                    excs.ErrorCode.MISSING_CREDENTIALS,
                    f'`{name}` client not initialized: parameter `{pname}` is not configured.\n'
                    f'To fix this, specify the `{name.upper()}_{pname.upper()}` environment variable, '
                    f'or put `{pname.lower()}` in the `{name.lower()}` section of $PIXELTABLE_HOME/config.toml.',
                )

        client = client_factory.init_fn(**init_kwargs)
        redacted = dict(init_kwargs)
        if client_factory.credential_param is not None and client_factory.credential_param in redacted:
            redacted[client_factory.credential_param] = '<redacted>'
        _logger.info(f'Initialized `{name}` client with parameters: {redacted}.')
        return client

    def get_client_credential_params(self) -> dict[str, str]:
        """Return the credential-bearing init param for each registered API client.

        Returns: Mapping from provider name to its credential param name; clients with no
        credential param (eg object-store factories) are omitted.
        """
        out: dict[str, str] = {}
        with _client_factories_lock:
            for name, factory in _client_factories.items():
                if factory.credential_param is not None:
                    out[name] = factory.credential_param
        return out

    def _start_web_server(self) -> None:
        """
        The http server root is the file system root.
        eg: /home/media/foo.mp4 is located at http://127.0.0.1:{port}/home/media/foo.mp4
        On Windows, the server will translate paths like http://127.0.0.1:{port}/c:/media/foo.mp4
        This arrangement enables serving objects hosted within _home,
        as well as external objects inserted into pixeltable or produced by pixeltable.
        The port is chosen dynamically to prevent conflicts.
        """
        # Port 0 means OS picks one for us.
        self._httpd = make_server('127.0.0.1', 0)
        port = self._httpd.server_address[1]
        self._http_address = f'http://127.0.0.1:{port}'

        def run_server() -> None:
            logging.log(logging.INFO, f'running web server at {self._http_address}')
            self._httpd.serve_forever()

        # Run the server in a separate thread
        thread = threading.Thread(target=run_server, daemon=True)
        thread.start()

    def _set_up_runtime(self) -> None:
        """Check for and start runtime services"""
        register_heif_opener()
        self._start_web_server()
        self.__register_packages()

    @property
    def default_video_encoder(self) -> str | None:
        with self._default_video_encoder_lock:
            if self._default_video_encoder is None:
                self._default_video_encoder = self._determine_default_video_encoder()
            return self._default_video_encoder

    def _determine_default_video_encoder(self) -> str | None:
        """
        Returns the first available encoder from a list of candidates.

        TODO:
        - the user might prefer a hardware-accelerated encoder (eg, h264_nvenc or h264_videotoolbox)
        - allow user override via a config option 'video_encoder'
        """
        from pixeltable.utils.av import run_ffmpeg

        # look for available encoders, in this order
        candidates = [
            'libx264',  # GPL, best quality
            'libopenh264',  # BSD
        ]

        try:
            # Get list of available encoders
            result = run_ffmpeg(['-encoders'], timeout=10)

            if result.returncode == 0:
                available_encoders = result.stdout
                for encoder in candidates:
                    # ffmpeg -encoders output format: " V..... encoder_name  description"
                    if f' {encoder} ' in available_encoders:
                        _logger.debug(f'Using H.264 encoder: {encoder}')
                        return encoder
        except Exception:
            pass
        return None

    def __register_packages(self) -> None:
        """Declare optional packages that are utilized by some parts of the code."""
        self.__register_package('accelerate')
        self.__register_package('anthropic')
        self.__register_package('azure.storage.blob', library_name='azure-storage-blob')
        self.__register_package('datasets')
        self.__register_package('diffusers')
        self.__register_package('fal_client', library_name='fal-client')
        self.__register_package('fastapi')
        self.__register_package('fiftyone')
        self.__register_package('fireworks', library_name='fireworks-ai')
        self.__register_package('google.cloud.storage', library_name='google-cloud-storage')
        self.__register_package('google.genai', library_name='google-genai')
        self.__register_package('groq')
        self.__register_package('huggingface_hub', library_name='huggingface-hub')
        self.__register_package('imagehash')
        self.__register_package('lance', library_name='pylance')
        self.__register_package('lancedb')
        self.__register_package('librosa')
        self.__register_package('llama_cpp', library_name='llama-cpp-python')
        self.__register_package('markitdown')
        self.__register_package('mcp')
        self.__register_package('mistralai')
        self.__register_package('mistune')
        self.__register_package('ollama')
        self.__register_package('openai')
        self.__register_package('openpyxl')
        self.__register_package(
            'opentelemetry.exporter.otlp.proto.grpc', library_name='opentelemetry-exporter-otlp-proto-grpc'
        )
        self.__register_package(
            'opentelemetry.exporter.otlp.proto.http', library_name='opentelemetry-exporter-otlp-proto-http'
        )
        self.__register_package(
            'opentelemetry.instrumentation.fastapi', library_name='opentelemetry-instrumentation-fastapi'
        )
        self.__register_package(
            'opentelemetry.instrumentation.logging', library_name='opentelemetry-instrumentation-logging'
        )
        self.__register_package(
            'opentelemetry.instrumentation.pixeltable', library_name='opentelemetry-instrumentation-pixeltable'
        )
        self.__register_package(
            'opentelemetry.instrumentation.sqlalchemy', library_name='opentelemetry-instrumentation-sqlalchemy'
        )
        self.__register_package('opentelemetry.sdk', library_name='opentelemetry-sdk')
        self.__register_package('pyarrow')
        self.__register_package('pydantic')
        self.__register_package('pyiceberg')
        self.__register_package('replicate')
        self.__register_package('runwayml')
        self.__register_package('scenedetect')
        self.__register_package('sentencepiece')
        self.__register_package('sentence_transformers', library_name='sentence-transformers')
        self.__register_package('snowflake.sqlalchemy', library_name='snowflake-sqlalchemy')
        self.__register_package('soundfile')
        self.__register_package('spacy')
        self.__register_package('tiktoken')
        self.__register_package('timm')
        self.__register_package('together')
        self.__register_package('torch')
        self.__register_package('torchaudio')
        self.__register_package('torchcodec')
        self.__register_package('torchvision')
        self.__register_package('transformers')
        self.__register_package('twelvelabs')
        self.__register_package('uvicorn')
        self.__register_package('vllm')
        self.__register_package('vlmrun')
        self.__register_package('voyageai')
        self.__register_package('whisper', library_name='openai-whisper')
        self.__register_package('whisperx')
        self.__register_package('yolox', library_name='pixeltable-yolox')

    def __register_package(self, package_name: str, library_name: str | None = None) -> None:
        self.__optional_packages[package_name] = PackageInfo(
            is_installed=self.__is_package_installed(package_name),
            library_name=library_name or package_name,  # defaults to package_name unless specified otherwise
        )

    @staticmethod
    def __is_package_installed(package_name: str) -> bool:
        try:
            return importlib.util.find_spec(package_name) is not None
        except ModuleNotFoundError:
            # This can happen if the parent of `package_name` is not installed.
            return False

    @staticmethod
    def __install_command(library_name: str) -> str:
        """The command that installs an optional package into this environment."""
        # the TypeScript SDK's `npx pxt install` leaves this file in the environment it creates, which a user's own pip
        # does not reach
        if (Path(sys.prefix) / 'pixeltable-ts-sdk.json').is_file():
            return f'npx pxt install {library_name}'
        return f'pip install -U {library_name}'

    def require_binary(self, binary_name: str) -> None:
        if not shutil.which(binary_name):
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'{binary_name} is not installed or not in PATH. Please install it to use this feature.',
            )

    def require_package(
        self, package_name: str, min_version: list[int] | None = None, not_installed_msg: str | None = None
    ) -> None:
        """
        Checks whether the specified optional package is available. If not, raises an exception
        with an error message informing the user how to install it.
        """
        assert package_name in self.__optional_packages
        package_info = self.__optional_packages[package_name]

        # the lazily-populated is_installed/version fields are shared; guard the check-then-set so concurrent
        # callers don't race on find_spec/import or observe a half-assigned version
        with self._optional_packages_lock:
            if not package_info.is_installed:
                # Check again whether the package has been installed.
                # We do this so that if a user gets an "optional library not found" error message, they can
                # `pip install` the library and re-run the Pixeltable operation without having to restart
                # their Python session.
                package_info.is_installed = self.__is_package_installed(package_name)
                if not package_info.is_installed:
                    # Still not found.
                    if not_installed_msg is None:
                        not_installed_msg = (
                            f'This feature requires the `{package_name}` package. To install it, run: '
                            f'`{self.__install_command(package_info.library_name)}`'
                        )
                    error = excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, not_installed_msg)
                    error.missing_package = package_name
                    raise error

            if min_version is None:
                return

            # check whether we have a version >= the required one
            if package_info.version is None:
                module = importlib.import_module(package_name)
                version_str: str | None = getattr(module, '__version__', None)
                if version_str is None:
                    version_str = importlib.metadata.version(package_info.library_name)
                package_info.version = _version_components(version_str)

            if min_version > package_info.version:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'The installed version of package `{package_name}` is '
                    f'{".".join(str(v) for v in package_info.version)}, '
                    f'but version >={".".join(str(v) for v in min_version)} is required. '
                    f'To fix this, run: `{self.__install_command(package_info.library_name)}`',
                )

    def clear_tmp_dir(self) -> None:
        """Remove the tmp files of processes that have exited.

        Processes that share this home each write to their own TempStore directory, named after the pid; the
        directory of a live process stays. A reused pid keeps a stale directory until that process exits too.
        """
        # list the entries before the pids: a directory created after the listing is not considered, and one created
        # before it belongs to a process that is in the pid list
        paths = list(self._tmp_dir.iterdir())
        live_pids = {str(pid) for pid in psutil.pids()}
        for path in paths:
            if path.name in live_pids:
                continue
            # best effort, per entry: another process sharing this home can remove an entry between the listing and the
            # delete, or (on Windows) hold a file open; what remains is removed by a later startup
            with contextlib.suppress(OSError):
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink()

    # def get_resource_pool_info(self, pool_id: str, pool_info_cls: Type[T] | None) -> T:
    def get_resource_pool_info(self, pool_id: str, make_pool_info: Callable[[], T] | None = None) -> T:
        """Returns the info object for the given id, creating it if necessary."""
        with self._resource_pool_lock:
            info = self._resource_pool_info.get(pool_id)
            if info is None and make_pool_info is not None:
                info = make_pool_info()
                self._resource_pool_info[pool_id] = info
            return info

    @property
    def udf_endpoints(self) -> UdfEndpoints | None:
        return self._udf_endpoints

    @udf_endpoints.setter
    def udf_endpoints(self, endpoints: UdfEndpoints | None) -> None:
        self._udf_endpoints = endpoints

    @classmethod
    def drop_udf_endpoints(cls) -> None:
        """Make the next udf_servers.udf_endpoints() look up the endpoints of the UDF servers again."""
        # not Env.get(): it would create an Env, which has no endpoints to drop
        if cls._instance is not None:
            cls._instance._udf_endpoints = None

    def udf_configs(self) -> dict[str, UdfConfig]:
        """Return the entries of the pixeltable.udf setting, keyed by each UDF's self_path."""
        # pixeltable.func imports this module
        from pixeltable import func
        from pixeltable.func.symbols import resolve_symbol

        config = Config.get()
        setting = config.get_value('udf', dict)
        if setting is None:
            return {}
        cache = self._udf_configs_cache
        if cache is not None and cache[0] == setting:
            return cache[1]
        source = config.describe_setting('pixeltable', 'udf')
        try:
            entries = _UDF_RESOURCES_ADAPTER.validate_python(setting)
        except pydantic.ValidationError as e:
            raise excs.RequestError(excs.ErrorCode.INVALID_CONFIGURATION, f'Invalid {source}:\n{e}') from e

        result: dict[str, UdfConfig] = {}
        for path, resources in entries.items():
            try:
                fn = resolve_symbol(path)
            except AttributeError:
                fn = None
            if not isinstance(fn, func.CallableFunction):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION, f'{source}: {path!r} is not a UDF declared with @pxt.udf'
                )
            if not fn.is_builtin:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f'{source}: {path!r} is not a built-in UDF; only built-in UDFs run on Modal',
                )
            if any(inspect.iscoroutinefunction(py_fn) for py_fn in fn.py_fns):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f'{source}: {path!r} is async; only synchronous UDFs run on Modal',
                )
            assert fn.self_path is not None
            # a module that re-exports a UDF gives it a second path, which resolves to the same UDF
            if fn.self_path in result:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f'{source}: {result[fn.self_path].setting_path!r} and {path!r} are the same UDF',
                )
            result[fn.self_path] = UdfConfig(path, resources)
        self._udf_configs_cache = (setting, result)
        return result

    @property
    def pgdata_dir(self) -> Path | None:
        """Data directory of the embedded Postgres server; None when Pixeltable uses an external database."""
        assert self._db_connected
        return self._pgdata_dir

    @property
    def cpu_pool(self) -> concurrent.futures.ThreadPoolExecutor:
        """Thread pool, shared by the whole process, for CPU-bound work in libraries that release the GIL.

        A job on this pool must not access the catalog, a DataRow or the database.
        """
        assert self._cpu_pool is not None
        return self._cpu_pool

    @property
    def media_dir(self) -> Path:
        assert self._media_dir is not None
        return self._media_dir

    @property
    def default_input_media_dest(self) -> str | None:
        return self._default_input_media_dest

    @property
    def default_output_media_dest(self) -> str | None:
        return self._default_output_media_dest

    @property
    def cell_materialization_dest(self) -> str | None:
        """Destination of the files that CellMaterializationNode writes; None: the local media dir."""
        return self._cell_materialization_dest

    @property
    def file_cache_dir(self) -> Path:
        assert self._file_cache_dir is not None
        return self._file_cache_dir

    @property
    def dataset_cache_dir(self) -> Path:
        assert self._dataset_cache_dir is not None
        return self._dataset_cache_dir

    @property
    def tmp_dir(self) -> Path:
        assert self._tmp_dir is not None
        return self._tmp_dir

    @property
    def services_dir(self) -> Path:
        assert self._services_dir is not None
        return self._services_dir

    @property
    def engine(self) -> sql.engine.base.Engine:
        assert self._db_connected
        return self._sa_engine

    @property
    def catalog_id(self) -> str:
        assert self._db_connected
        return self._catalog_id

    def _clean_up(self) -> None:
        """
        Internal cleanup method that properly closes all resources and resets state.
        This is called before destroying the singleton instance.
        """
        # Stop HTTP server
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception as e:
                _logger.warning(f'Error stopping HTTP server: {e}')

        if self._cpu_pool is not None:
            self._cpu_pool.shutdown(wait=False, cancel_futures=True)
            self._cpu_pool = None

        # Dispose of SQLAlchemy engine
        if self._sa_engine is not None:
            try:
                self._sa_engine.dispose()
            except Exception as e:
                _logger.warning(f'Error disposing engine: {e}')

        for logger, handler in self._managed_logging_handlers:
            try:
                logger.removeHandler(handler)
            except Exception as e:
                _logger.warning(f'Error removing handler: {e}')

        handlers_set = {fh for _, fh in self._managed_logging_handlers}
        for handler in handlers_set:
            try:
                handler.close()
            except Exception as e:
                _logger.warning(f'Error closing handler: {e}')

        self._managed_logging_handlers.clear()


def register_client(name: str, *, credential_param: str | None) -> Callable:
    """Decorator that registers a third-party API client for use by Pixeltable.

    The decorated function is an initialization wrapper for the client, and can have
    any number of string parameters, with a signature such as:

    ```
    def my_client(api_key: str, url: str) -> my_client_sdk.Client:
        return my_client_sdk.Client(api_key=api_key, url=url)
    ```

    The initialization wrapper will not be called immediately; initialization will
    be deferred until the first time the client is used. At initialization time,
    Pixeltable will attempt to load the client parameters from config. For each
    config parameter:
    - If an environment variable named MY_CLIENT_API_KEY (for example) is set, use it;
    - Otherwise, look for 'api_key' in the 'my_client' section of config.toml.

    If all config parameters are found, Pixeltable calls the initialization function;
    otherwise it throws an exception.

    Args:
        name: The name of the API client (e.g., 'openai' or 'anthropic').
        credential_param: The factory parameter whose value must be treated as a secret, or
            None for factories whose parameters carry no credentials (e.g. object-store clients
            that read their auth from the surrounding AWS_*/GCS_* environment).
    """

    def decorator(fn: Callable) -> None:
        sig = inspect.signature(fn)
        params = dict(sig.parameters)
        if credential_param is not None and credential_param not in params:
            raise ValueError(
                f'register_client({name!r}): credential_param {credential_param!r} is not a factory parameter'
            )
        with _client_factories_lock:
            _client_factories[name] = ApiClientFactory(init_fn=fn, params=params, credential_param=credential_param)

    return decorator


_client_factories_lock: threading.Lock = threading.Lock()
_client_factories: dict[str, ApiClientFactory] = {}


# boto3 offers two access APIs per storage target, each with its own object type
ObjectStoreClientKind = Literal['client', 'resource']


class S3CompatClientDict(NamedTuple):
    """Container for S3-compatible storage access objects (R2, B2, etc.)."""

    profile: str | None  # AWS-style profile used to locate credentials
    clients: dict[str, Any]  # Map of endpoint URL to boto3 client instance


@dataclass
class ApiClientFactory:
    init_fn: Callable
    params: dict[str, inspect.Parameter]
    credential_param: str | None


def _version_components(version_str: str) -> list[int]:
    """Leading digits of each dot component, so '2.0.0rc1' is [2, 0, 0]."""
    components: list[int] = []
    for part in version_str.split('.'):
        digits = ''
        for char in part:
            if not char.isdigit():
                break
            digits += char
        if digits == '':
            break
        components.append(int(digits))
    return components


@dataclass
class PackageInfo:
    is_installed: bool
    library_name: str  # pypi library name (may be different from package name)
    version: list[int] | None = None  # installed version, as a list of components (such as [3,0,2] for "3.0.2")


TIME_FORMAT = '%H:%M.%S %f'
# As far as rate limiting goes, we try not go lower than 5% of the capacity because we don't have perfect information
# about the rate limits and the usage
TARGET_RATE_LIMIT_RESOURCE_FRACT = 0.05


@dataclass
class RateLimitsInfo:
    """
    Abstract base class for resource pools made up of rate limits for different resources.

    Rate limits and currently remaining resources are periodically reported via record().

    Subclasses provide operational customization via:
    - get_retry_delay()
    - record_exc()

    All mutable state is protected by _lock (a reentrant lock, since subclass record_exc() may call self.record()).
    """

    resource_limits: dict[str, RateLimitInfo] = field(default_factory=dict)
    has_exc: bool = False
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def debug_str(self) -> str:
        with self._lock:
            return ','.join(info.debug_str() for info in self.resource_limits.values())

    def is_initialized(self) -> bool:
        with self._lock:
            return len(self.resource_limits) > 0

    def reset(self) -> None:
        with self._lock:
            self.resource_limits.clear()

    def record(self, request_ts: datetime.datetime, reset_exc: bool = False, **kwargs: Any) -> None:
        """Update self.resource_limits with the provided rate limit info.
        Args:
            - request_ts: time at which the request was made
            - reset_exc: if True, reset the has_exc flag
        """
        with self._lock:
            if len(self.resource_limits) == 0:
                self.resource_limits = {k: RateLimitInfo(k, request_ts, *v) for k, v in kwargs.items() if v is not None}
                # TODO: remove
                for info in self.resource_limits.values():
                    _logger.debug(f'Updated resource state: {info}')
            else:
                if self.has_exc and not reset_exc:
                    # ignore updates until we're asked to reset
                    _logger.debug(f'rate_limits.record(): ignoring update {kwargs}')
                    return
                self.has_exc = False
                for k, v in kwargs.items():
                    if v is not None:
                        if k in self.resource_limits:
                            self.resource_limits[k].update(request_ts, *v)
                        else:
                            self.resource_limits[k] = RateLimitInfo(k, request_ts, *v)
                        _logger.debug(f'Updated resource state: {self.resource_limits[k]}')

    def record_exc(self, request_ts: datetime.datetime, exc: Exception) -> None:
        """Update self.resource_limits based on the exception headers
        Args:
            - request_ts: time at which the request that caused the exception was made
            - exc: the exception raised"""
        with self._lock:
            self.has_exc = True

    def get_retry_delay(self, exc: Exception, attempt: int) -> float | None:
        """Returns number of seconds to wait before retry, or None if not retryable"""
        with self._lock:
            # Find the highest wait until at least 5% availability of all resources
            max_wait = 0.0
            for limit_info in self.resource_limits.values():
                time_until = limit_info.estimated_resource_refill_delay(
                    math.ceil(TARGET_RATE_LIMIT_RESOURCE_FRACT * limit_info.limit)
                )
                if time_until is not None:
                    max_wait = max(max_wait, time_until)
            return max_wait if max_wait > 0 else None


@dataclass
class RateLimitInfo:
    """Container for rate limit-related information for a single resource."""

    resource: str
    request_start_ts: datetime.datetime
    limit: int
    remaining: int
    reset_at: datetime.datetime

    def debug_str(self) -> str:
        return (
            f'{self.resource}@{self.request_start_ts.strftime(TIME_FORMAT)}: '
            f'{self.limit}/{self.remaining}/{self.reset_at.strftime(TIME_FORMAT)}'
        )

    def update(
        self, request_start_ts: datetime.datetime, limit: int, remaining: int, reset_at: datetime.datetime
    ) -> None:
        # Responses can come out of order, especially for failed requests. We need to be careful not to overwrite
        # the current state with less up-to-date information. We use request_start_ts as a proxy for rate limit info
        # recency.
        if self.request_start_ts > request_start_ts:
            # The current state is more up-to-date than the update
            _logger.debug(
                f'Ignoring out-of-date update for {self.resource}. Current request_start_ts: '
                f'{self.request_start_ts}, update: {request_start_ts}'
            )
            return
        self.request_start_ts = request_start_ts
        self.limit = limit
        self.remaining = remaining
        self.reset_at = reset_at

    def estimated_resource_refill_delay(self, target_remaining: int) -> float | None:
        """Estimate time in seconds until remaining resources reaches target_remaining.
        Assumes linear replenishment of resources over time.
        Returns None if unable to estimate.
        """
        if self.remaining >= target_remaining:
            return 0
        if self.request_start_ts >= self.reset_at:
            return 0
        if self.remaining >= self.limit:
            return None  # nothing consumed yet; can't estimate refill rate

        # Estimate resource refill rate based on the recorded state and timestamps. Assumes linear refill.
        refill_rate = (self.limit - self.remaining) / (self.reset_at - self.request_start_ts).total_seconds()
        assert refill_rate > 0, f'self={self}, target_remaining={target_remaining}'

        now = datetime.datetime.now(tz=datetime.timezone.utc)
        time_until = (target_remaining - self.remaining) / refill_rate - (now - self.request_start_ts).total_seconds()
        return max(0, math.ceil(time_until))

    def __repr__(self) -> str:
        return (
            f'RateLimitInfo(resource={self.resource}, request_start_ts={self.request_start_ts}, '
            f'remaining={self.remaining}/{self.limit} ({(100 * self.remaining / self.limit):.1f}%), '
            f'reset_at={self.reset_at})'
        )


@dataclass
class RuntimeCtx:
    """
    Container for runtime data provided by the execution system to udfs.

    Udfs that accept the special _runtime_ctx parameter receive an instance of this class.
    """

    # Indicates a retry attempt following a rate limit error (error code: 429). Requires a 'rate-limits' resource pool.
    # If True, call RateLimitsInfo.record() with reset_exc=True.
    is_retry: bool = False
