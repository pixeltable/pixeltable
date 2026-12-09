"""Shared types between the CLI and pixeltable core."""

from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Any, Literal

import pydantic

from pixeltable_cli.utils import PxtPath

OpStatus = Literal['applied', 'accepted', 'skipped', 'refused', 'failed']

Severity = Literal['additive', 'destructive', 'unsupported', 'blocked']

Resolution = Literal['up_to_date', 'create', 'update_additive', 'update_destructive', 'unsupported', 'blocked']


def _summary(changes: list[str]) -> str:
    """The first few causes, printable, with the rest counted."""
    if len(changes) <= 3:
        return '; '.join(changes)
    return f'{"; ".join(changes[:3])} and {len(changes) - 3} more'


def _upload_description(changes: list[str] | None, image_versions: str | None, *, restarts: str) -> str:
    """Describe a project upload to a database that runs the default image."""
    state = 'the database has no project files' if changes is None else _summary(changes)
    image = 'the default image' if image_versions is None else f'the default image ({image_versions})'
    return f'{state}, and update uploads the project files to {image}, which restarts {restarts}'


def _needs_project_image_description(missing: list[str], command: str) -> str:
    """Describe a project that the default image cannot run."""
    return (
        f'the default image lacks what the project declares ({_summary(missing)}), so run {command} to build an '
        'image from the project'
    )


class ChangeOp(pydantic.BaseModel):
    """One reconciliation operation against a target."""

    name: str | None = pydantic.Field(description='the target of this operation: a column, a route, a field')

    op: Literal['add', 'drop', 'alter']
    severity: Severity
    description: str = pydantic.Field(description='one sentence, ready to print')

    requires_restart: bool = pydantic.Field(
        default=False, description='whether applying this restarts a running database or service'
    )
    status: OpStatus | None = pydantic.Field(
        default=None, description='the outcome of the operation; null before it is applied'
    )

    @pydantic.computed_field(description="whether this operation destroys data; true when severity is 'destructive'")  # type: ignore[prop-decorator]
    @property
    def destructive(self) -> bool:
        return self.severity == 'destructive'


class SchemaChangeIndexRef(pydantic.BaseModel):
    index_type: Literal['btree', 'embedding']
    columns: list[str]
    name: str | None


class SchemaChangeOpDetails(pydantic.BaseModel):
    """Operands of a SchemaChangeOp, rendered as strings to survive serialization"""

    type: str | None = None  # the new type for a column add or alter
    value: str | None = None  # the new computed value expression for a column add or alter
    previous_value: str | None = None  # altered computed columns only: the old value expression
    stored: bool | None = None  # altered computed columns only: whether the column is stored
    index_ref: SchemaChangeIndexRef | None = None  # the new index for an index add or alter
    command: str | None = None  # a blocked op: the command that clears it
    changes: str | None = None  # a project upload: the changed files
    missing: str | None = None  # a project op on the default image: what the project declares and the image lacks


class SchemaChangeOp(ChangeOp):
    """
    A single schema change operation (eg, add column, drop column, etc).
    """

    target: Literal['column', 'index', 'table', 'project']

    details: SchemaChangeOpDetails = pydantic.Field(default_factory=SchemaChangeOpDetails)

    # excluded from serialization: an expr or a column type does not survive it
    model: Any = pydantic.Field(default=None, exclude=True)  # model-side value; None for drops
    existing: Any = pydantic.Field(default=None, exclude=True)  # catalog-side value; None for adds

    @classmethod
    def needs_db_update(cls, changes: list[str], command: str) -> SchemaChangeOp:
        return cls(
            target='project',
            name='project',
            op='alter',
            severity='blocked',
            description=f'the udf definitions in the database are out of date ({_summary(changes)}); '
            f'run {command} first',
            details=SchemaChangeOpDetails(command=command),
        )

    @classmethod
    def upload_project(cls, changes: list[str], image_versions: str | None) -> SchemaChangeOp:
        """The database runs the default image and lacks the current udf sources, which the update uploads.

        image_versions: DefaultImage.versions; None from a control plane that does not report the default image.
        """
        return cls(
            target='project',
            name='upload',
            op='alter',
            severity='additive',
            description=_upload_description(changes, image_versions, restarts='the database'),
            details=SchemaChangeOpDetails(changes='; '.join(changes)),
            requires_restart=True,
        )

    @classmethod
    def needs_project_image(cls, missing: list[str], command: str) -> SchemaChangeOp:
        """The database runs the default image, which lacks what the project declares."""
        return cls(
            target='project',
            name='project',
            op='alter',
            severity='blocked',
            description=_needs_project_image_description(missing, command),
            details=SchemaChangeOpDetails(command=command, missing='; '.join(missing)),
        )

    @classmethod
    def drop_table(cls, pxt_path: PxtPath, status: OpStatus) -> SchemaChangeOp:
        """The operation for dropping the table at the given path, in the given status."""
        return cls(
            target='table',
            name=pxt_path,
            op='drop',
            severity='destructive',
            description=f'table {pxt_path!r} will be dropped',
            status=status,
        )


class ServiceChangeOp(ChangeOp):
    """One operation reconciling a running service with a ServiceSpec."""

    target: Literal['service', 'base_path', 'route', 'resources', 'project']

    details: dict[str, str] = pydantic.Field(default_factory=dict)

    @classmethod
    def otel(cls, current: bool, requested: bool) -> ServiceChangeOp:
        state = {True: 'on', False: 'off'}
        return cls(
            target='service',
            name='otel',
            op='alter',
            severity='additive',  # the routes are unchanged; the service restarts to pick up the new setting
            description=f'tracing will be turned {state[requested]}, which restarts the service',
            details={'from': state[current], 'to': state[requested]},
            requires_restart=True,
        )

    @classmethod
    def resources(cls, field: str, current: float | int | None, declared: float | int) -> ServiceChangeOp:
        """current: None for the control plane's default."""
        # the replica count changes in place; every other field is a property of each pod
        restarts = field != 'workers'
        was = 'the default' if current is None else str(current)
        return cls(
            target='resources',
            name=field,
            op='alter',
            severity='additive',
            description=f'{field} will be {declared} rather than {was}'
            + (', which restarts the service' if restarts else ''),
            details={'from': was, 'to': str(declared)},
            requires_restart=restarts,
        )

    @classmethod
    def fingerprint_changed(cls, changes: list[str], command: str | None = None) -> ServiceChangeOp:
        """ProjectFingerprint.changes() produced changes."""
        summary = _summary(changes)
        if command is None:
            return cls(
                target='project',
                name='project',
                op='alter',
                severity='additive',  # what the service serves is unchanged; it restarts to run the new code
                description=f'{summary}, which restarts the service',
                details={'changes': '; '.join(changes)},
                requires_restart=True,
            )

        # command not None: that command needs to be run first
        return cls(
            target='project',
            name='project',
            op='alter',
            severity='blocked',
            description=f'{summary}; run {command} to upload them',
            details={'changes': '; '.join(changes), 'command': command},
        )

    @classmethod
    def unsettled_generation(cls, receipt: GenerationReceipt) -> ServiceChangeOp:
        """The hosted instance's current generation is in progress or failed; update waits for it or retries it."""
        if receipt.failed:
            description = f'generation {receipt.generation} failed: {receipt.failure_reason}; update retries it'
        else:
            description = (
                f'generation {receipt.generation} is still in progress ({receipt.progress}); update waits for it'
            )
        return cls(
            target='service',
            name='generation',
            op='alter',
            severity='additive',
            description=description,
            details={'generation': str(receipt.generation)},
        )

    @classmethod
    def release_changed(cls) -> ServiceChangeOp:
        """The database has a newer release than the hosted instance runs, such as a rebuilt image."""
        return cls(
            target='project',
            name='release',
            op='alter',
            severity='additive',
            description='the database has newer code than the service runs; update restarts the service on it',
            requires_restart=True,
        )

    @classmethod
    def kept_release_changed(cls, changes: list[str]) -> ServiceChangeOp:
        """The project differs from the release a hosted instance keeps, whose code would serve the definition."""
        return cls(
            target='project',
            name='release',
            op='alter',
            severity='blocked',
            description=(
                f'{_summary(changes)} since the release the service keeps; update without --keep-release to move it '
                'onto the new code'
            ),
            details={'changes': '; '.join(changes)},
        )

    @classmethod
    def needs_db_update(cls, command: str) -> ServiceChangeOp:
        """The target runs the base image, so it holds neither this project's dependencies nor its files."""
        return cls(
            target='project',
            name='project',
            op='alter',
            severity='blocked',
            description=f'run {command} to build the project image and upload its files',
            details={'command': command},
        )

    @classmethod
    def needs_project_image(cls, missing: list[str], command: str) -> ServiceChangeOp:
        """The database runs the default image, which lacks what the project declares."""
        return cls(
            target='project',
            name='project',
            op='alter',
            severity='blocked',
            description=_needs_project_image_description(missing, command),
            details={'command': command, 'missing': '; '.join(missing)},
        )

    @classmethod
    def upload_project(cls, changes: list[str] | None, image_versions: str | None) -> ServiceChangeOp:
        """The database runs the default image and lacks the current project files, which the update uploads.

        changes: ProjectFingerprint.changes() of the files; None when the database has no project files yet.
        image_versions: DefaultImage.versions; None from a control plane that does not report the default image.
        """
        return cls(
            target='project',
            name='upload',
            op='alter',
            severity='additive',
            description=_upload_description(changes, image_versions, restarts='the database and the service'),
            details={} if changes is None else {'changes': '; '.join(changes)},
            requires_restart=True,
        )

    @classmethod
    def upload_needs_new_release(cls, changes: list[str] | None) -> ServiceChangeOp:
        """The database runs the default image and lacks the current project files, and --keep-release keeps the
        update from uploading them."""
        state = 'the database has no project files' if changes is None else _summary(changes)
        return cls(
            target='project',
            name='upload',
            op='alter',
            severity='blocked',
            description=f'{state}, and an update with --keep-release does not upload them, so update without '
            '--keep-release',
            details={} if changes is None else {'changes': '; '.join(changes)},
        )

    @classmethod
    def blocked_schema(cls, service_name: str, description: str, command: str) -> ServiceChangeOp:
        return cls(
            target='service',
            name=service_name,
            op='alter',
            severity='blocked',
            description=description,
            details={'command': command},
        )

    @classmethod
    def prefix_moved(cls, service_name: str, current_prefix: str, declared_prefix: str) -> ServiceChangeOp:
        return cls(
            target='service',
            name=service_name,
            op='alter',
            severity='destructive',
            description=(
                f'service {service_name!r} will be served at prefix {declared_prefix!r} rather than {current_prefix!r}'
            ),
            details={'from': current_prefix, 'to': declared_prefix},
            requires_restart=True,
        )

    @classmethod
    def route_added(cls, name: str) -> ServiceChangeOp:
        return cls(
            target='route',
            name=name,
            op='add',
            severity='additive',
            description=f'route {name!r} will be added',
            requires_restart=True,
        )

    @classmethod
    def route_replaced(cls, name: str, changed: list[str]) -> ServiceChangeOp:
        return cls(
            target='route',
            name=name,
            op='alter',
            severity='destructive',
            description=f'route {name!r} will be replaced: {", ".join(changed)} changed',
            details={'changed': ', '.join(changed)},
            requires_restart=True,
        )

    @classmethod
    def route_dropped(cls, name: str) -> ServiceChangeOp:
        return cls(
            target='route',
            name=name,
            op='drop',
            severity='destructive',
            description=f'route {name!r} will no longer be served',
            requires_restart=True,
        )

    @classmethod
    def path_added(cls, path: str) -> ServiceChangeOp:
        return cls(
            target='route',
            name=path,
            op='add',
            severity='additive',
            description=f'path {path!r} will be served',
            requires_restart=True,
        )

    @classmethod
    def path_dropped(cls, path: str) -> ServiceChangeOp:
        return cls(
            target='route',
            name=path,
            op='drop',
            severity='destructive',
            description=f'path {path!r} will no longer be served',
            requires_restart=True,
        )

    @classmethod
    def delete_service(cls, name: str, endpoint: str | None, status: OpStatus | None) -> ServiceChangeOp:
        served = '' if endpoint is None else f' at {endpoint}'
        return cls(
            target='service',
            name=name,
            op='drop',
            severity='destructive',
            description=f'service {name!r}{served} will be deleted',
            details={} if endpoint is None else {'endpoint': endpoint},
            status=status,
        )

    @classmethod
    def restart_service(cls, name: str, endpoint: str | None, status: OpStatus) -> ServiceChangeOp:
        served = '' if endpoint is None else f' at {endpoint}'
        return cls(
            target='service',
            name=name,
            op='alter',
            severity='additive',
            description=f'service {name!r}{served} will be restarted',
            details={} if endpoint is None else {'endpoint': endpoint},
            requires_restart=True,
            status=status,
        )


# the two artifacts a hosted database is given: the manifests that build its image, and the files its pods
# serve
DbArtifact = Literal['image_context', 'archive']


class DbState(StrEnum):
    """The states of a hosted database."""

    PROVISIONING = 'PROVISIONING'
    STARTING = 'STARTING'
    UPDATING = 'UPDATING'
    AVAILABLE = 'AVAILABLE'
    STOPPING = 'STOPPING'
    STOPPED = 'STOPPED'
    FAILED = 'FAILED'

    @property
    def is_transitional(self) -> bool:
        return self in (DbState.PROVISIONING, DbState.STARTING, DbState.UPDATING, DbState.STOPPING)


class ServiceState(StrEnum):
    """The states of a service instance, hosted or local.

    A local instance only ever reaches STARTING, AVAILABLE, STOPPED and FAILED; the rest describe a
    rollout, which only a hosted instance has.
    """

    DEPLOYING = 'DEPLOYING'
    STARTING = 'STARTING'
    UPDATING = 'UPDATING'
    AVAILABLE = 'AVAILABLE'
    STOPPING = 'STOPPING'
    STOPPED = 'STOPPED'
    FAILED = 'FAILED'

    @property
    def is_transitional(self) -> bool:
        return self in (ServiceState.DEPLOYING, ServiceState.STARTING, ServiceState.UPDATING, ServiceState.STOPPING)


# what a DbChangeOp acts on. The two artifacts are separate: 'image' is the environment the pods run on,
# 'archive' the sources they fetch, and a source edit moves only the second.
DbTarget = Literal['image', 'archive', 'capacity', 'config', 'generation']


class DbChangeOp(ChangeOp):
    """One operation reconciling a database with a DatabaseConfig."""

    target: DbTarget

    details: dict[str, str] = pydantic.Field(default_factory=dict)

    @classmethod
    def capacity(cls, field: str, current: float | int | None, declared: float | int) -> DbChangeOp:
        was = 'unreported' if current is None else str(current)
        return cls(
            target='capacity',
            name=field,
            op='alter',
            severity='destructive' if current is not None and declared < current else 'additive',
            description=f'{field} will be {declared} rather than {was}, which restarts the database',
            details={'from': was, 'to': str(declared)},
            requires_restart=True,
        )

    @classmethod
    def user_secrets(cls) -> DbChangeOp:
        """The secrets of a local database or of its organization changed since its UDF servers were deployed."""
        return cls(
            target='config',
            name='secrets',
            op='alter',
            severity='additive',
            description='secrets changed, which redeploys the UDF servers',
            requires_restart=False,
        )

    @classmethod
    def config(cls, changes: list[str], *, requires_restart: bool = True) -> DbChangeOp:
        """The project config changed.

        requires_restart: False for a local database, whose update deploys its UDF servers again and restarts nothing.
        """
        effect = 'restarts the database' if requires_restart else 'redeploys the UDF servers'
        return cls(
            target='config',
            name='config',
            op='alter',
            severity='additive',
            description=f'{_summary(changes)}, which {effect}',
            details={'changes': '; '.join(changes)},
            requires_restart=requires_restart,
        )

    @classmethod
    def build_image(cls, changes: list[str] | None = None, *, requires_restart: bool = True) -> DbChangeOp:
        """requires_restart: False for a local database, which has no pods"""
        description: str
        details: dict[str, str]
        if changes is not None:
            description = f'the image will be rebuilt: {_summary(changes)}'
            details = {'changes': '; '.join(changes)}
        else:
            description = 'the image will be rebuilt from the project environment'
            details = {}
        return cls(
            target='image',
            name='image',
            op='alter',
            severity='additive',
            description=description,
            details=details,
            requires_restart=requires_restart,
        )

    @classmethod
    def unsettled_generation(cls, receipt: GenerationReceipt) -> DbChangeOp:
        """The current generation already has the declared spec, but is in progress or failed."""
        if receipt.failed:
            description = f'generation {receipt.generation} failed: {receipt.failure_reason}; update retries it'
        else:
            description = (
                f'generation {receipt.generation} is still in progress ({receipt.progress}); update waits for it'
            )
        return cls(
            target='generation',
            name=str(receipt.generation),
            op='alter',
            severity='additive',
            description=description,
            details={'generation': str(receipt.generation)},
        )

    @classmethod
    def upload_archive(cls, changes: list[str] | None = None, *, requires_restart: bool = True) -> DbChangeOp:
        """requires_restart: False for a local database, which has no pods"""
        description: str
        details: dict[str, str]
        if changes is not None:
            description = f'the project files will be uploaded: {_summary(changes)}'
            details = {'changes': '; '.join(changes)}
        else:
            description = 'the project will be uploaded'
            details = {}
        return cls(
            target='archive',
            name='project',
            op='alter',
            severity='additive',
            description=description,
            details=details,
            requires_restart=requires_restart,
        )


# Schema


class TableDiff(pydantic.BaseModel):
    """How one model differs from its catalog table."""

    path: str = pydantic.Field(description='catalog path of the table')
    model_cls: str = pydantic.Field(description='name of the model class declaring this table')
    kind: Literal['table', 'view']
    exists: bool
    resolution: Resolution

    ops: list[SchemaChangeOp] = pydantic.Field(
        default_factory=list, description='empty for a create: creating the table covers every addition'
    )

    # identity of the existing table, as of the read this diff was computed from; None if it doesn't exist yet
    tbl_id: uuid.UUID | None = pydantic.Field(default=None, exclude=True)

    # schema versions of the TableVersionPath
    schema_versions: dict[uuid.UUID, int] | None = pydantic.Field(default=None, exclude=True)

    status: OpStatus | None = None

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def destructive(self) -> bool:
        return any(op.destructive for op in self.ops)


class SchemaPlanSummary(pydantic.BaseModel):
    up_to_date: int
    create: int
    update_additive: int
    update_destructive: int
    unsupported: int
    extras: int
    destructive: int = pydantic.Field(
        description='number of destructive operations, not the number of destructive tables'
    )
    blocked_ops: int = pydantic.Field(description='operations that block the plan until the database changes')


class SchemaPlan(pydantic.BaseModel):
    """Set of changes needed to reconcile a target directory with a schema model."""

    app_file: str
    catalog_dir: PxtPath
    tables: list[TableDiff] = pydantic.Field(default_factory=list)
    extras: list[PxtPath] = pydantic.Field(
        default_factory=list, description='tables under catalog_dir that are absent from the schema file'
    )

    ops: list[SchemaChangeOp] = pydantic.Field(
        default_factory=list, description='operations on the plan as a whole, rather than on one table'
    )
    status: OpStatus | None = None

    @pydantic.computed_field(  # type: ignore[prop-decorator]
        description='true when no table needs a create or an update, and no operation is blocked or changes the '
        "database's project; extras do not count"
    )
    @property
    def in_agreement(self) -> bool:
        """True if no table needs a create or an update, and the project needs no change; extras don't count."""
        if any(op.severity == 'blocked' or op.target == 'project' for op in self.ops):
            return False
        return all(t.resolution == 'up_to_date' for t in self.tables)

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def summary(self) -> SchemaPlanSummary:
        return SchemaPlanSummary(
            up_to_date=self._count('up_to_date'),
            create=self._count('create'),
            update_additive=self._count('update_additive'),
            update_destructive=self._count('update_destructive'),
            unsupported=self._count('unsupported'),
            extras=len(self.extras),
            destructive=sum(1 for t in self.tables for op in t.ops if op.destructive),
            blocked_ops=sum(1 for op in self.ops if op.severity == 'blocked'),
        )

    def _count(self, resolution: Resolution) -> int:
        return sum(1 for t in self.tables if t.resolution == resolution)


# Generation receipts


class ResourcePhase(StrEnum):
    """A hosted resource's phase, as the control plane derives it from its desired and observed state."""

    PENDING = 'PENDING'
    BLOCKED = 'BLOCKED'
    READY = 'READY'
    STOPPED = 'STOPPED'
    FAILED = 'FAILED'
    DELETING = 'DELETING'
    DELETED = 'DELETED'


class ReceiptOutcome(StrEnum):
    """How a generation ended: its intent was observed, or a newer generation of the same resource replaced it."""

    OBSERVED = 'OBSERVED'
    SUPERSEDED = 'SUPERSEDED'


class ReceiptError(pydantic.BaseModel):
    """Why the current attempt of a generation has not succeeded."""

    model_config = pydantic.ConfigDict(extra='ignore')

    message: str
    retryable: bool
    attempts: int = 0
    first_failed_at: float | None = None
    retry_at: float | None = None
    dependency: bool = False


class GenerationReceipt(pydantic.BaseModel):
    """The durable record of one accepted desired generation of a database or a service."""

    model_config = pydantic.ConfigDict(extra='ignore')

    kind: str
    resource_id: str
    generation: int

    db: str = ''
    service_name: str | None = None
    base_path: str = ''

    attempt_id: str | None = None
    outcome: ReceiptOutcome | str | None = None
    error: ReceiptError | None = None
    phase: ResourcePhase | str | None = None

    waiting_for: str | None = None

    warnings: list[str] = pydantic.Field(default_factory=list)

    @property
    def resource(self) -> str:
        if self.service_name is None:
            return self.db
        return '/'.join(part for part in (self.db, self.base_path, self.service_name) if part != '')

    @property
    def observed(self) -> bool:
        return self.outcome == ReceiptOutcome.OBSERVED

    @property
    def superseded(self) -> bool:
        return self.outcome == ReceiptOutcome.SUPERSEDED

    @property
    def failed(self) -> bool:
        if self.outcome is not None:
            return False
        if self.error is not None and not self.error.retryable:
            return True
        return self.phase == ResourcePhase.FAILED

    @property
    def unsuccessful(self) -> bool:
        """Settled without success: failed, superseded, or ended with an unknown outcome."""
        return self.failed or (self.outcome is not None and not self.observed)

    @property
    def failure_reason(self) -> str:
        return 'no reason was reported' if self.error is None else self.error.message

    @property
    def progress(self) -> str:
        """The progress of an unsettled generation."""
        phase = 'PENDING' if self.phase is None else str(self.phase)
        return phase if self.waiting_for is None else f'{phase}, waiting for {self.waiting_for}'

    @property
    def settled(self) -> bool:
        """Whether the receipt is final: only a retry or a new submission can change it."""
        return self.outcome is not None or self.failed


# Services


class RouteSpec(pydantic.BaseModel):
    """Complete metadata of a service route.

    Location-independent: a route declared against a model names the model, never the catalog path the model
    is bound to. Two routes with equal specifications serve the same contract.

    This is also used for display purposes and must never contain any cleartext secrets.
    """

    method: Literal['GET', 'POST']

    # as served, including every prefix in front of the declared path
    path: str
    route_type: Literal['insert', 'update', 'delete', 'compute', 'query']

    # at most one is set: model holds the table name a model declares, table the catalog path of a table
    model: str | None = None
    table: str | None = None

    # for a query route, inputs are its query's parameters and outputs the fields of its response
    inputs: list[str] = pydantic.Field(default_factory=list)
    uploadfile_inputs: list[str] = pydantic.Field(default_factory=list)
    outputs: list[str] = pydantic.Field(default_factory=list)
    match_columns: list[str] = pydantic.Field(default_factory=list)

    background: bool = False
    return_fileresponse: bool = False
    one_row: bool = False
    export_sql: dict[str, Any] | None = None  # the export target of a route, from SqlExport.display_dict()
    query: str | None = None  # the symbol path of the query udf


class ServiceSpec(pydantic.BaseModel):
    """Complete metadata of a service."""

    name: str
    routes: list[RouteSpec] = pydantic.Field(default_factory=list)

    # paths served by a custom FastAPI instance that don't come from FastAPIRouter instances
    app_paths: list[str] = pydantic.Field(default_factory=list)


# How the routes were compared. 'declarative' compares the route declarations the running service was started
# from; 'openapi' compares the OpenAPI document generated from a custom application. 'unavailable' means the
# comparison did not happen, which is not the same as happening and finding no differences.
RouteComparison = Literal['declarative', 'openapi', 'unavailable']


class ServiceDiff(pydantic.BaseModel):
    """How one running service differs from a ServiceSpec.

    A service definition is location-independent: it names models, columns and queries, never catalog paths.
    A running service is that definition applied to a target, so name and kind describe the definition
    while catalog_path, state and endpoint describe the service.
    """

    name: str
    exists: bool
    generation: int | None = pydantic.Field(
        default=None,
        description='the generation of the hosted service the plan was computed against; 0 for an absent one, '
        'null for a local service',
    )
    state: str | None  # the service's state, None when it does not exist
    endpoint: str | None
    is_local: bool = pydantic.Field(
        description=(
            'whether target is the local catalog, whose services run as processes on this machine, '
            'rather than a hosted database'
        )
    )

    # the catalog path that binds the referenced models
    catalog_path: PxtPath

    # 'declarative' when every route comes from a route declaration, 'custom' when the file supplies its own
    # application object
    kind: Literal['declarative', 'custom']

    resolution: Resolution

    route_comparison: RouteComparison
    route_detail: str | None  # why the routes were not compared, when they were not

    # for a create, the addition of every service route
    ops: list[ServiceChangeOp] = pydantic.Field(default_factory=list)

    status: OpStatus | None = None
    receipt: GenerationReceipt | None = pydantic.Field(
        default=None,
        description='for an update of a hosted service, the receipt of the submitted change; for a diff, the receipt '
        'of the current generation if it is in progress or failed',
    )

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def destructive(self) -> bool:
        return any(op.destructive for op in self.ops)

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def requires_restart(self) -> bool:
        """Whether applying the plan interrupts the service: an update stops a local process before starting it again,
        while a hosted service keeps serving until its new pods are ready."""
        return (
            self.is_local
            and self.state == ServiceState.AVAILABLE
            and self.resolution in ('update_additive', 'update_destructive')
        )


class ServicePlanSummary(pydantic.BaseModel):
    up_to_date: int
    create: int
    update_additive: int
    update_destructive: int
    extras: int
    blocked: int = pydantic.Field(description='services that cannot be reconciled until the database changes')
    destructive: int = pydantic.Field(
        description='number of destructive operations, not the number of destructive services'
    )
    blocked_ops: int = pydantic.Field(description='operations that block the plan until the database changes')
    restarts: int = pydantic.Field(description='services interrupted when the plan is applied')


class ServicePlan(pydantic.BaseModel):
    """Set of changes needed to reconcile the services at a target with the definitions a file holds."""

    app_file: str

    # the database the services live in, and the catalog path their models bind against
    target: PxtPath

    services: list[ServiceDiff] = pydantic.Field(default_factory=list)
    extras: list[str] = pydantic.Field(default_factory=list)  # services at the target the file does not declare

    ops: list[ServiceChangeOp] = pydantic.Field(default_factory=list)  # on whole services, unlike ServiceDiff.ops
    database_receipt: GenerationReceipt | None = pydantic.Field(
        default=None,
        description='the receipt of the database generation that the update submitted with the services, which puts '
        "the project's files on the default image",
    )
    status: OpStatus | None = None

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def in_agreement(self) -> bool:
        """True if no service needs a create or an update; extras don't count."""
        return all(d.resolution == 'up_to_date' for d in self.services)

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def summary(self) -> ServicePlanSummary:
        return ServicePlanSummary(
            up_to_date=self._count('up_to_date'),
            create=self._count('create'),
            update_additive=self._count('update_additive'),
            update_destructive=self._count('update_destructive'),
            extras=len(self.extras),
            blocked=self._count('blocked'),
            destructive=sum(1 for d in self.services for op in d.ops if op.destructive),
            blocked_ops=sum(1 for d in self.services for op in d.ops if op.severity == 'blocked'),
            restarts=sum(1 for d in self.services if d.requires_restart),
        )

    def _count(self, resolution: Resolution) -> int:
        return sum(1 for d in self.services if d.resolution == resolution)


class ServiceInstance(pydantic.BaseModel):
    """A service instance, as `pxt service list` shows it."""

    name: str
    catalog_path: PxtPath  # the catalog path that binds the referenced models
    endpoint: str
    port: int | None  # the loopback port a local instance serves on; None for a hosted one, reached by hostname
    state: str
    error: str | None  # why it failed or kept serving its previous version after a failed roll
    app_module: str  # dotted module path, relative to the project root
    spec: ServiceSpec  # what it serves

    pid: int | None  # the process serving the instance; set only for an instance running on this machine
    process_started_at: float | None  # creation time of pid, None where the platform does not report one

    # whether its database has moved past the project this instance serves
    update_pending: bool = False

    cpu: float | None = pydantic.Field(default=None, description='vCPUs per pod; null for a local instance')
    memory_mb: int | None = pydantic.Field(default=None, description='memory per pod, in MB; null for a local instance')
    workers: int | None = pydantic.Field(default=None, description='number of pods; null for a local instance')
    file_cache_gb: float | None = pydantic.Field(
        default=None, description='file cache size per pod, in GB; null for a local instance'
    )

    receipt: GenerationReceipt | None = pydantic.Field(
        default=None, description="the receipt of a hosted instance's current desired generation"
    )


# Databases


class DbPlanSummary(pydantic.BaseModel):
    ops: int
    destructive: int
    rebuild: bool = pydantic.Field(description='whether the plan rebuilds the image, the one step that takes minutes')
    restarts: bool = pydantic.Field(description='whether applying the plan interrupts the running database')


class DbPlan(pydantic.BaseModel):
    """Set of changes needed to reconcile a hosted database with the entry in a project that declares it."""

    db_uri: str
    exists: bool
    state: DbState | None  # None when the database does not exist
    resolution: Resolution
    ops: list[DbChangeOp] = pydantic.Field(default_factory=list)
    status: OpStatus | None = None
    generation: int | None = pydantic.Field(
        default=None, description='the database generation the plan was computed against; 0 for an absent database'
    )
    receipts: list[GenerationReceipt] = pydantic.Field(
        default_factory=list,
        description='for an update, the receipts of the submitted change; for a diff, the receipt of the current '
        'generation if it is in progress or failed',
    )
    entry_added_to: str | None = pydantic.Field(
        default=None,
        description='the config file where --add-config-entry appended the database entry; null without the flag, '
        'or if the entry was already there',
    )

    @classmethod
    def from_ops(cls, db_uri: str, state: DbState | None, ops: list[DbChangeOp]) -> DbPlan:
        """The plan the given operations describe; a state of None is a database that does not exist."""
        resolution: Resolution
        if state is None:
            resolution = 'create'
        elif any(op.destructive for op in ops):
            resolution = 'update_destructive'
        elif len(ops) > 0:
            resolution = 'update_additive'
        else:
            resolution = 'up_to_date'
        return cls(db_uri=db_uri, exists=state is not None, state=state, resolution=resolution, ops=ops)

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def in_agreement(self) -> bool:
        return self.resolution == 'up_to_date'

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def destructive(self) -> bool:
        return any(op.destructive for op in self.ops)

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def summary(self) -> DbPlanSummary:
        return DbPlanSummary(
            ops=len(self.ops),
            destructive=sum(1 for op in self.ops if op.destructive),
            rebuild=any(op.target == 'image' for op in self.ops),
            restarts=any(op.requires_restart for op in self.ops),
        )


class CheckReport(pydantic.BaseModel):
    """What checking a file reports: whether it is valid, and what to fix or to know about."""

    file: str
    valid: bool  # False when errors is non-empty
    errors: list[str] = pydantic.Field(default_factory=list)
    warnings: list[str] = pydantic.Field(default_factory=list)
