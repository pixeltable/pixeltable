# Critical components and invariants

This register lists the parts of Pixeltable core where a mistake threatens data, security, compatibility or the
correctness of results, and the guarantees that protect them.

This register is a permanent work in progress: add and change components and invariants as the code and our
understanding of it evolve. Keep implementation detail in the code and in design docs such as
`docs/design/catalog-locking.md`; this file says what must hold and where to look.

## How to read an entry

Each component lists the paths it owns and its invariants. Each invariant gives:

- **Why**: what fails for users if it breaks.
- **Breaks when**: likely ways to violate it, including from outside the component's own files.
- **Enforced in**: the modules and mechanisms that uphold it.

Each invariant heading starts with an anchor named after its ID in lowercase, such as `<a id="catalog-0"></a>`. Risk
assessment reports link to invariants by these anchors, so keep an ID's anchor when you reword its title.

Paths are only starting points. A change outside every listed path can still affect a component through its
callers, its configuration, its dependencies or the data it writes.

---

## CATALOG: catalog, table versions and persisted metadata

**Paths:** `pixeltable/catalog/**`, `pixeltable/runtime.py` (transactions and their isolation level),
`pixeltable/metadata/**`, `tests/data/dbdumps/**`, `tool/create_test_db_dump.py`

### <a id="catalog-0"></a>CATALOG-0: Every metadata format change is versioned and migrated

Databases created by any earlier release load and upgrade correctly.

- **Why:** a user upgrading Pixeltable must not lose or misread existing tables. A bad migration cannot be undone by
  reverting the code; it has already rewritten the user's metadata.
- **Breaks when:** persisted metadata (the dataclasses in `pixeltable/metadata/schema.py`, JSON keys, enum values,
  serialized expressions or functions) changes shape or meaning without a metadata version bump and a converter; a
  converter is edited after release; a class or function that persisted metadata refers to by name is renamed (for
  example a pending-op class, a UDF's module path or an expression class).
- **Enforced in:** `pixeltable/metadata/`: the metadata version and the converters that upgrade older metadata.

### <a id="catalog-1"></a>CATALOG-1: Cached metadata matches committed state

When a transaction fails, every cached table version it modified is discarded. When a transaction starts, a cached
live table version is checked against the stored metadata and reloaded if another process changed it. Each table
version has one cached instance.

- **Why:** the cache serves every later operation in the process. A cached object that holds rolled-back or stale
  changes makes later reads and writes act on a schema that does not exist in the database, and the failure shows up
  far from its cause. A second instance of the same table version produces duplicate FROM entries and unintended
  joins.
- **Breaks when:** a table version is modified in place without being marked as modified; a failure path skips the
  cache purge; metadata cached outside the catalog's caches is not cleared at the end of a transaction; a cached
  live version is used without validation; a second instance of a table version is created.
- **Enforced in:** the transaction entry points and cache validation in `pixeltable/catalog/catalog.py`; the
  in-place updates in `pixeltable/catalog/table_version.py`, each of which marks the version as modified.

### <a id="catalog-2"></a>CATALOG-2: Locks are taken in a fixed order before the transaction snapshot is set

- **Why:** concurrent reads, writes and schema changes must not deadlock, read stale metadata, or write under a
  missing lock. Failures are intermittent and hard to reproduce.
- **Breaks when:** metadata or store data is read before locks are acquired, including a get-or-create path (such as
  `if_exists='ignore'`) that returns an existing object it found without the locks its write path takes and without
  handling a concurrent drop, replace or rename; locks are acquired in a different order; a write happens without a
  write lock; a transaction changes the default `REPEATABLE READ` isolation level
  without a stated reason, as the deliberate exceptions in `pixeltable/catalog/catalog.py` give. See
  `docs/design/catalog-locking.md`.
- **Enforced in:** lock acquisition in `pixeltable/catalog/locking.py`; lock-set resolution and validation, the
  metadata cache refresh, and the write-lock assertions in `pixeltable/catalog/catalog.py`.

### <a id="catalog-3"></a>CATALOG-3: Each user operation is atomic

A data operation runs in one transaction. A schema operation commits its metadata in one transaction and finishes
or undoes its remaining steps through the pending-op log. Either way the operation takes effect completely or not
at all, and creates at most one new table version.

- **Why:** an operation that fails or is interrupted must not leave part of its effect behind; a half-applied
  operation produces a state the user never asked for and cannot tell from correct data.
- **Breaks when:** an operation commits in more than one transaction; a write runs outside the operation's
  transaction; a schema step runs outside both the transaction and the pending-op log; an op that runs outside a
  transaction is not idempotent or not safe to run concurrently; a table with unfinished pending ops is used; a
  callback that runs during transaction setup or commit writes outside the transaction or takes locks the
  transaction did not.
- **Enforced in:** the read and write transaction entry points in `pixeltable/catalog/catalog.py` that every table
  operation uses; pending-op finalization in `pixeltable/catalog/catalog.py`; the pending ops in
  `pixeltable/catalog/tbl_ops.py`.

Known exceptions, where a failure can leave part of the operation applied:

- Model reconciliation (`create_all()`, `update_all()`) and the `pxt schema update` and `pxt schema prune` commands
  create, migrate or drop each table in a separate operation. On failure, the CLI commands name the tables already
  changed, and re-running reconciles the rest.
- `create_table()` with a `source`, and the `import_*()` functions built on it, create the table in one transaction
  and load the data in another.
- `revert()` deletes the reverted version's media before its transaction commits; if the commit fails, the media is
  gone.

### <a id="catalog-4"></a>CATALOG-4: Snapshots and past versions are immutable

- **Why:** users rely on snapshots and versioned reads to reproduce results.
- **Breaks when:** a mutating operation skips the mutability check; revert removes a version that a snapshot still
  references.
- **Enforced in:** the mutability check that every mutating table operation runs (`pixeltable/catalog/`); revert's
  refusal to remove a version that a snapshot references (`pixeltable/catalog/table_version.py`).

### <a id="catalog-5"></a>CATALOG-5: Schema reconciliation destroys only what it is authorized and scoped to destroy

- **Why:** atomicity does not stop an operation that succeeds from deleting the wrong data. A dropped column, index
  or table loses its data, and reverting the code does not bring it back. A plan applied to a schema that changed
  after it was computed can drop what someone else just added.
- **Breaks when:** a destructive change is applied without the flag, or the diff classifies a destructive change as
  additive; the schema-version check or the dropped-or-created check before applying a plan is weakened; update
  starts dropping tables; pruning reaches outside the catalog directory, includes a table the app file defines, or
  uses `force`; two paths that name different tables compare as equal, or two that name the same table do not.
- **Enforced in:** the diff and its destructive classification, the `allow_destructive` check and pruning in
  `pixeltable/catalog/model/`; the schema-version compare-and-swap when applying model updates in
  `pixeltable/catalog/catalog.py`.

Model reconciliation and pruning guarantee:

- **Explicit authorization:** a change that the diff classifies as destructive, such as dropping a column or an
  index, is applied only with `allow_destructive=True` or `--allow-destructive`. `create_all()` never changes an
  existing table, and `update_all()` never drops a table.
- **No stale plans:** a diff computed in one transaction is applied in a later one only if nothing it depends on
  moved: a table that was dropped, created or changed schema in between aborts the operation. On a hosted database,
  an update is refused while the deployed UDF sources differ from the local ones.
- **Scoped pruning:** pruning drops only tables under the given catalog directory that the app file does not
  define, and never with `force`, so a table that something outside the pruned set depends on stays.

**Higher-risk changes:** any change to `metadata/schema.py` or a converter; a new pending op; changes to lock
acquisition or transaction boundaries; changes to catalog caching or to in-place updates of table versions;
changes to destructive-change classification, plan concurrency checks or pruning scope; renaming a class that
metadata references by name.

**Lower-risk changes:** a clearer error message.

---

## INCREMENTAL: views and computed columns stay consistent with their bases

**Paths:** `pixeltable/catalog/table_version.py`, `pixeltable/catalog/view.py`, `pixeltable/plan.py`,
`pixeltable/exec/**`, `pixeltable/store.py`, `pixeltable/exprs/**` and `pixeltable/functions/**` (for INCR-2)

### <a id="incr-0"></a>INCR-0: Every data change propagates to all derived data

Derived data is every dependent view, computed column and index value. Insert, update, batch update, recompute and
delete cascade recursively to all of it, under one version bump of a data-versioned table, and in the same
transaction for an operational table. See `docs/design/view-propagation.md`.

- **Why:** derived data that silently misses a change returns wrong data with no error, and the wrong values persist;
  a stale index makes queries return wrong rows or miss rows.
- **Breaks when:** a write path bypasses propagation; the view load or update plans miss or duplicate rows; an
  update re-inserts a row before soft-deleting the old one (this breaks primary-key uniqueness); view membership is
  recomputed incorrectly; a write to an operational table with views leaves `xact_id` unset, or an operation writes
  and propagates the same operational table twice in one transaction; the `xact_id` column of an operational table
  is missing while the table has mutable views; an operational view deletes its rows after its base's, so its join to
  the base finds nothing.
- **Enforced in:** the insert, update, recompute and delete paths and their propagation to views in
  `pixeltable/catalog/table_version.py`; the view load and update plans in `pixeltable/plan.py`; soft deletion in
  `pixeltable/store.py`, which also moves index values to their undo columns so the store index sees only live rows;
  for operational tables, the `xact_id` column in `pixeltable/store.py`, which `Catalog._create_view()` and
  `Catalog.delete_tbl_md()` add and drop with the table's mutable views.

### <a id="incr-1"></a>INCR-1: Revert restores the previous version exactly

- **Why:** revert is the user's recovery tool. A partial revert leaves rows, indexes or views in a state that never
  existed.
- **Breaks when:** revert does not restore or remove some per-version state (a column, an index, an undo value,
  media); revert does not reach every dependent view.
- **Enforced in:** revert in `pixeltable/catalog/table_version.py`.

### <a id="incr-2"></a>INCR-2: A change to what a computation produces accounts for the values already stored

Stored computed columns hold the values that an expression or function produced when each row was written. A change
that makes the same inputs produce different values leaves the old values in place, so the column holds old and new
results side by side.

- **Why:** queries over such a column mix two definitions of the same value, nothing reports it, and only a
  recompute repairs it.
- **Breaks when:** a built-in function, an expression's evaluation or a default changes its result for inputs that
  stored columns may already hold; a result or return type depends on the machine it is computed on, for example on
  the device that `resolve_torch_device()` picks.
- **Enforced in:** nothing automated. A reviewer decides whether existing columns need `recompute_columns()`, a
  migration, or are left mixed on purpose, and the release notes say so.

**Higher-risk changes:** changes to propagation, update or revert logic; a new write path; changes to view
membership or iterator views; changes to what an expression or built-in function returns for the same inputs.

---

## QUERY: expression semantics and SQL translation

**Paths:** `pixeltable/exprs/**`, `pixeltable/_query.py`, `pixeltable/_query_base.py`, `pixeltable/plan.py`,
`pixeltable/query_clauses.py`, `pixeltable/exec/**`

### <a id="query-0"></a>QUERY-0: An expression gives the same result in SQL and in Python

The planner decides where an expression runs. The user must not be able to tell.

- **Why:** a difference shows up as wrong query results or as computed columns that disagree with queries, often
  only for edge cases such as negative numbers, nulls, empty strings or time zones.
- **Breaks when:** an expression's SQL translation and its Python evaluation disagree. New or edited translations
  and built-in functions with both forms are the usual source. No general SQL-versus-Python comparison test exists,
  so a new translation without its own comparison test is unverified.
- **Enforced in:** each expression class's SQL translation and Python evaluation in `pixeltable/exprs/`.

### <a id="query-1"></a>QUERY-1: Only fully translatable predicates are pushed to SQL

- **Why:** a partially translated filter returns wrong rows.
- **Breaks when:** only part of a predicate is pushed to SQL and the rest is dropped; an expression counts as
  translatable to SQL although its translation is incomplete.
- **Enforced in:** the analyzer in `pixeltable/plan.py`, which splits where clauses into SQL and Python parts; the
  SQL translation cache in `pixeltable/exprs/`.

### <a id="query-2"></a>QUERY-2: A query plan preserves the meaning of the query as a whole

The plan keeps which rows the result contains and how many times, the grouping and window partitions, and the
requested order. Filters, aggregation, limit and offset run at points in the plan where they keep that meaning.

- **Why:** expressions that are each correct still return wrong results, with no error, when the plan combines them
  wrongly.
- **Breaks when:** a limit or offset runs before a filter that is evaluated in Python; a join loses or duplicates
  matches, or binds a predicate to the wrong table; aggregation state resets at a batch boundary; window partitions
  or the requested order are lost.
- **Enforced in:** plan construction in `pixeltable/plan.py`; joins, ordering, filtering (which applies limit and
  offset after the filter) and aggregation in `pixeltable/exec/`.

**Higher-risk changes:** a new or changed SQL translation; changes to the planner's split between SQL and Python;
changes to null handling in comparisons; changes to where limit, offset, filters or aggregation run; changes to
joins or window functions; changes to batching, scheduling or ordering in expression evaluation.

---

## INDEX: B-tree and embedding indexes

**Paths:** `pixeltable/index/**`, `pixeltable/exprs/comparison.py`, `pixeltable/exprs/similarity_expr.py`,
`pixeltable/utils/dbms.py`

### <a id="index-0"></a>INDEX-0: A query that uses an index gets the answer the indexed values would give

Index data stands in for the values it indexes: comparing, ordering or ranking through an index returns what doing
the same with the stored values would return. The only exception is that vector search is approximate and may miss
some nearest neighbors.

- **Why:** an index that answers a different question than the query asks returns wrong rows or ranks them wrongly,
  with no error.
- **Breaks when:** a query treats index data as equivalent to the indexed value when it is not, for example a
  truncated B-tree prefix, or a query embedded with a different function, dimension, precision or metric than the
  index; the stored form of an index changes while existing indexes keep the old form.
- **Enforced in:** B-tree use in comparison translation in `pixeltable/exprs/` and truncation in
  `pixeltable/index/btree.py`; the metric, operator class and query embedding in
  `pixeltable/index/embedding_index.py`; vector index creation in `pixeltable/utils/dbms.py`.

**Higher-risk changes:** changes to index value or undo columns, B-tree truncation or its use in comparisons,
similarity scoring or ordering, embedding resolution, or vector index parameters; a new index type.

---

## TYPES_UDF: type system and UDF contracts

**Paths:** `pixeltable/type_system.py`, `pixeltable/func/**`, `pixeltable/exprs/function_call.py`,
`pixeltable/exceptions.py`

### <a id="types-0"></a>TYPES-0: UDF annotations determine column types

- **Why:** the type becomes part of the table schema and is persisted; a wrong type corrupts or rejects data.
- **Breaks when:** a Python type maps to a different column type than before; the supertype rules pick a different
  type; signature creation infers different parameter or return types.
- **Enforced in:** signature creation and the `@udf` decorator in `pixeltable/func/`; the Python-type mapping and
  supertype rules in `pixeltable/type_system.py`; the shared model helpers that built-in return types depend on,
  such as `resolve_torch_device()` in `pixeltable/functions/model_support.py` and the model caches of the model
  UDFs in `pixeltable/functions/`.

### <a id="types-1"></a>TYPES-1: Null arguments to non-nullable parameters short-circuit to null

A nullable parameter passes null to the UDF; `*args` and `**kwargs` are exempt.

- **Why:** changing this changes the result of every UDF call on nullable data.
- **Enforced in:** argument binding for function calls in `pixeltable/exprs/function_call.py`.

### <a id="types-2"></a>TYPES-2: Built-in functions never modify their arguments; user functions get a copy of constants

Built-ins receive the shared value of every argument. User functions receive a deep copy of a constant argument,
so modifying it does not change the value for later rows.

- **Why:** a function that modifies a shared value corrupts it for every later row and for other expressions that
  read it.
- **Breaks when:** a built-in modifies an argument, including a nested value inside a shallow copy; a user function
  is treated as a built-in; the defensive copy for user functions is removed or made shallow.
- **Enforced in:** argument passing in `pixeltable/exprs/function_call.py`; the defensive copy of constants in
  `pixeltable/exprs/`.

### <a id="types-3"></a>TYPES-3: User errors use a specific `Error` subclass with the matching `ErrorCode`

- **Why:** applications and the HTTP layer map error codes to behavior and status codes.
- **Enforced in:** the `Error` constructor in `pixeltable/exceptions.py`.

**Higher-risk changes:** changes to type inference, nullability handling or argument passing; changing the return
type of an existing built-in (stored columns already use it).

---

## STORAGE: store tables and media files

**Paths:** `pixeltable/store.py`, `pixeltable/utils/object_stores.py`, `pixeltable/utils/*_store.py`,
`pixeltable/utils/filecache.py`, `pixeltable/exec/object_store_save_node.py`,
`pixeltable/exec/cell_materialization_node.py`, and for STORAGE-2 the functions and iterators that write temp files,
such as `pixeltable/functions/video/**`, `pixeltable/functions/audio.py` and `pixeltable/functions/document.py`

### <a id="storage-0"></a>STORAGE-0: Stored values keep their meaning

- **Why:** stored rows outlive the code that wrote them.
- **Breaks when:** store column naming (`col_<id>`, `col_<id>_cellmd`), row identity (`rowid`) or the
  `v_min`/`v_max` version semantics are redefined; live rows share a primary key; a stored type's encoding changes.
- **Enforced in:** store column naming in `pixeltable/catalog/column.py`; the row identity columns in
  `pixeltable/store.py`; column destinations in `pixeltable/metadata/schema.py`.

### <a id="storage-1"></a>STORAGE-1: Pixeltable deletes only media that a table owns, and only when nothing still needs it

- **Why:** deleted media cannot be recovered by a code revert. User files outside a table's prefix must never be
  deleted.
- **Breaks when:** a deletion reaches objects the table does not own, for example after object naming
  (`{tbl_hex}_{col_id}_{tbl_version}_{uuid}`) changes; revert proceeds while a snapshot references the version; a
  table with dependents is dropped without `force`.
- **Enforced in:** object naming in `pixeltable/utils/object_stores.py` and each object store's delete; media
  deletion in `pixeltable/catalog/table_version.py` and its pending op in `pixeltable/catalog/tbl_ops.py`; table
  drop in `pixeltable/catalog/catalog.py`.

### <a id="storage-2"></a>STORAGE-2: Temporary files reach their destination or are removed; the file cache is advisory

- **Why:** leaked temp files and an unbounded cache fill users' disks.
- **Breaks when:** a UDF or iterator that writes to the temp store leaves its file behind on a failure path, not only
  on the exceptions it expects; the file cache stops evicting.
- **Enforced in:** file placement in `pixeltable/utils/object_stores.py`, which moves or deletes only temp-store
  files; `TempStore` in `pixeltable/utils/local_store.py`; every UDF and iterator that writes temp files, for example
  in `pixeltable/functions/video/` and the media functions in `pixeltable/functions/`; the file cache in
  `pixeltable/utils/filecache.py`.

**Higher-risk changes:** any change to deletion, object naming, destinations or stored encodings; a new object
store backend.

**Lower-risk changes:** a retry tweak in an object store client.

---

## PUBLIC_API: SDK and CLI contracts

**Paths:** `pixeltable/__init__.py`, `pixeltable/api.py`, the public methods of the table classes in
`pixeltable/catalog/`, `pixeltable/functions/**`, `pixeltable/io/**`, `pixeltable_cli/**`, `docs/public_api.opml`,
`docs/release/docs.json`, `tool/generate_type_stubs.py`

### <a id="api-0"></a>API-0: Public names and behavior stay compatible

- **Why:** users' code and stored computed columns call these functions. A removed name, a changed signature or a
  changed default breaks them on upgrade.
- **Breaks when:** a public name is removed or renamed; a parameter's meaning, order or default changes; observable
  behavior changes.
- **Enforced in:** module `__all__` lists; `docs/public_api.opml` decides which elements are documented (no
  automated check).

### <a id="api-1"></a>API-1: CLI commands, flags and output formats stay compatible

- **Why:** scripts and CI pipelines parse CLI output.

### <a id="api-2"></a>API-2: Built-in UDFs are consistent in shape; provider UDFs are unopinionated

Built-in UDFs, including provider UDFs, follow the same signature and behavior conventions as similar built-ins.
Provider UDFs expose the provider's API as fully and accurately as possible, with no default model, parameter value
or prompt of their own.

- **Why:** a released signature or default is public API. Changing a default later silently changes results for
  every caller who relied on it, and a default model goes stale when the provider retires it. Built-ins that differ
  in shape make users learn each one separately.
- **Breaks when:** a new or changed built-in departs from the shape of similar built-ins; a provider UDF sets its own
  default model, parameter value or prompt, or hides, renames or reinterprets a provider parameter.
- **Enforced in:** nothing automated; review.

**Higher-risk changes:** every public API change, including additions: a new or removed public name or parameter,
a rename, a new or changed default, a changed parameter meaning, and changed CLI output.

---

## IO: imports, exports and media parsing

Data that enters or leaves Pixeltable through these paths becomes, or comes from, stored schemas and stored values.

**Paths:** `pixeltable/io/**`, `pixeltable/utils/documents.py`, the `validate_media()` implementations in
`pixeltable/type_system.py`, the iterators that parse media files (`pixeltable/functions/document.py`,
`pixeltable/functions/audio.py`, `pixeltable/functions/video/iterators.py`)

### <a id="io-0"></a>IO-0: Imports infer the same column types from the same source

- **Why:** the types that an `import_*()` function infers from a source (Parquet, pandas, CSV, Hugging Face datasets
  and others) become a stored table schema. A different inference for the same source changes the schema of every
  table imported later, and code written against the old types breaks.
- **Breaks when:** a source type maps to a different column type or nullability than before.
- **Enforced in:** the schema inference in `pixeltable/io/`.

### <a id="io-1"></a>IO-1: Exports keep their format and round-trip through the matching import

- **Why:** other systems read exported files. A changed schema or encoding breaks them, and data that does not
  survive a round trip is lost or altered.
- **Breaks when:** an export changes column names, types or encodings, or how it writes empty results or JSON
  columns; a file that an export writes can no longer be read by the matching import.
- **Enforced in:** the export functions in `pixeltable/io/` and their round-trip tests.

### <a id="io-2"></a>IO-2: A media column accepts and parses the same files

- **Why:** what `validate_media()` accepts decides which rows an insert stores, and what a parser produces from a
  stored file decides what iterators and functions return for it.
- **Breaks when:** a media type accepts or rejects a different set of files; a document, audio or video parser
  produces different content for the same file.
- **Enforced in:** `validate_media()` in `pixeltable/type_system.py`; `pixeltable/utils/documents.py`; the media
  iterators.

**Higher-risk changes:** changes to type inference in an import; changes to an export's schema or encoding; changes
to media validation or parsing.

---

## CLOUD_API: the client side of the Pixeltable Cloud boundary

The pixeltable client talks to Pixeltable Cloud only through the protocol modules below. That boundary is the
contract between the two repositories. Behind it, each side may change freely.

**Paths (the boundary):** `pixeltable/service/management_protocol.py`, `pixeltable/service/proxy_protocol.py`,
`pixeltable/service/pxtfs_protocol.py`, `pixeltable/utils/cloud_utils.py` (request and response models)
**Paths (client side):** `pixeltable/service/**`, `pixeltable/utils/pxt_store.py`

### <a id="cloud-0"></a>CLOUD-0: Changes to the Cloud boundary are deliberate and coordinated

The client and Cloud deploy independently, so changing a request or response between them, or what an operation
does, changes a contract between two systems. Such a change is made on purpose: Cloud supports it through a matching pixeltable-cloud change,
and its effect on released clients is a stated choice rather than a side effect. Which released clients Cloud keeps
supporting is a product decision outside this register.

- **Why:** an unintended incompatibility breaks installed clients or a Cloud deploy at once, and a client release
  cannot be recalled.
- **Breaks when:** a change to the boundary modules alters what the client sends or accepts, such as a field, its
  type, meaning or optionality, an operation's semantics, or a protocol or metadata version, without a matching
  pixeltable-cloud PR, or without the PR description stating that Cloud needs none and which released clients the
  change affects.
- **Enforced in:** the pydantic models in the boundary modules, including the management models' tolerance of
  unknown fields; protocol version checking in the proxy daemon and client in `pixeltable/service/`.

### <a id="cloud-1"></a>CLOUD-1: Credentials are chosen by a fixed precedence and kept private

When an API key is configured, the client uses it and ignores any cached session or trial; the cache holds at most
one of the two per control plane. Only idempotent operations are retried. The session cache is private to the user
and written atomically.

- **Why:** a wrong precedence acts as the wrong identity or organization. A readable cache leaks sessions.
- **Enforced in:** credential selection and the retry rules in `pixeltable/service/management_client.py`; the
  session cache in `pixeltable/service/session_cache.py`.

### <a id="cloud-2"></a>CLOUD-2: A client and a server of different releases interoperate or refuse clearly

A client and the server it talks to (Pixeltable Cloud, the proxy daemon, the local daemon) may run different
releases. Each side either handles what the other sends or rejects it with a clear error.

- **Why:** a silent mismatch runs an operation with different semantics than the user asked for, or applies
  arguments prepared for a schema that has since changed.
- **Breaks when:** a request model ignores a field it no longer supports instead of rejecting it; an `ErrorCode` or
  other enum value reaches clients that cannot read it; a hosted mutation runs against a schema other than the one
  its arguments were prepared for; a missing or outdated optional dependency, such as telemetry, stops a daemon or a
  served app from starting instead of disabling that feature.
- **Enforced in:** the request and response models in the boundary modules and in `pixeltable_cli/server/`; the
  staleness check and client retry for hosted mutations in `pixeltable/service/proxy_dispatch.py` and
  `pixeltable/service/proxy_client.py`; `ErrorCode` in `pixeltable/exceptions.py`.

**Higher-risk changes:** any field removal, rename or type change; a new required field; a protocol version
change; changes to credential precedence, retries or the session cache; a new `ErrorCode` or enum value sent to
clients.

**Lower-risk changes:** client-side refactoring behind the boundary with unchanged messages; a new optional response
field that the client ignores when absent.

---

## SERVING: HTTP serving and the local daemon

**Paths:** `pixeltable/serving/**`, `pixeltable/utils/http_server.py`, `pixeltable_cli/server/**`; rules in
`.github/instructions/serving.instructions.md`

### <a id="serve-0"></a>SERVE-0: Error responses do not leak diagnostics

- **Why:** stack traces, secrets and private paths in responses reach untrusted callers.
- **Enforced in:** error serialization without detail in `pixeltable/exceptions.py`; HTTP error handling in
  `pixeltable/serving/`.

### <a id="serve-1"></a>SERVE-1: A server reachable beyond the local machine authenticates its callers

A server that Pixeltable starts either accepts connections only from the local machine or authenticates every
caller, itself or through an authenticating proxy in front of it. Exposing a server without authentication beyond
loopback is an explicit choice of the user or the deployment, never a default; `pxt daemon --host` is such a
choice for the CLI daemon.

- **Why:** these servers act with the user's credentials, read local files and serve destructive routes; reachable
  without authentication, they expose the user's machine and data.
- **Breaks when:** a server without its own authentication becomes reachable beyond the local machine by default
  or through a setting that does not say so; a server's authentication is weakened; a loopback server's defenses
  against requests from web pages on other origins are weakened.
- **Enforced in:** the CLI daemon's default bind address, `--host` warning and Host-header check in
  `pixeltable_cli/server/`; loopback binding in `pixeltable/serving/service_manager.py` and
  `pixeltable/utils/http_server.py`; the shared-secret check in `pixeltable/serving/udf_server.py`.

**Higher-risk changes:** changes to authentication, error serialization, bind addresses or request validation.

---

## CONFIG_SECRETS: configuration, credentials and telemetry

**Paths:** `pixeltable/config.py`, `pixeltable/env.py`, `pixeltable/utils/http.py`, `pixeltable/utils/sql.py`,
`pixeltable/telemetry.py`, `pixeltable/telemetry_schemas.py`, `docs/release/docs.json`

### <a id="secrets-0"></a>SECRETS-0: Configuration is resolved in a fixed order and unknown keys are rejected

`pxt.init()` overrides, then environment variables, then the config file.

- **Enforced in:** value lookup and the list of known options in `pixeltable/config.py`.

### <a id="secrets-1"></a>SECRETS-1: Secrets are redacted before they are logged, displayed or exported

- **Why:** logs, telemetry and CLI output end up in bug reports and third-party systems.
- **Breaks when:** a URL, connection string, header or config value is logged without redaction; a telemetry
  attribute can carry one.
- **Enforced in:** the redaction helpers in `pixeltable/utils/http.py` and `pixeltable/utils/sql.py`, and their uses
  in `pixeltable/env.py` and `pixeltable_cli/`.

### <a id="secrets-2"></a>SECRETS-2: `integrations.telemetry.enabled` in `docs/release/docs.json` stays `true`

- **Enforced in:** nothing automated; AGENTS.md states the rule.

---

## RELEASE: packaging and dependencies

**Paths:** `pyproject.toml`, `uv.lock`, `packages/**`, `Makefile`

### <a id="release-0"></a>RELEASE-0: Dependencies stay installable at their declared minimums, and the lockfile matches

- **Why:** users install Pixeltable next to other packages. A raised floor or a new required dependency can break
  their environment, and a bad release cannot be recalled.
- **Breaks when:** a required dependency is added; a version bound is raised or removed; `uv.lock` is edited by
  hand.
- **Enforced in:** `.github/workflows/pytest.yml` (`uv lock --check`); `tool/ci_tool.py` (the minimum-dependencies
  configuration installs the lowest direct versions).

### <a id="release-1"></a>RELEASE-1: The package version comes from git tags

- **Enforced in:** `pyproject.toml` (a dynamic version from git tags) and the build hook that writes
  `pixeltable/_version.py`.

**Higher-risk changes:** a new required dependency; a raised minimum version of a core dependency; packaging
changes.

**Lower-risk changes:** a new optional extra; a lockfile refresh with no bound changes.

---

## DEV_PROCESS: checks, review policy and agent instructions

These files do not run in production, but they decide what reaches it.

**Paths:** `.github/**`, `.claude/**`, `AGENTS.md`, `CLAUDE.md`, `scripts/**`, `tool/ci_tool.py` (the CI matrix)
and the other `tool/` files that workflows run, `Makefile` (check targets), `pyproject.toml` (`[tool.ruff]`,
`[tool.mypy]`, `[tool.pytest]`), `tests/conftest.py`, this file

### <a id="process-0"></a>PROCESS-0: A change that weakens a check needs scrutiny of what the check protected

- **Why:** a disabled test, a loosened lint rule or a skipped CI job lets later changes break guarantees silently.
- **Breaks when:** tests are deleted, skipped or marked as expected failures; CI triggers or matrices narrow; lint
  or type-checking rules loosen; a workflow or agent gets wider permissions.

### <a id="process-1"></a>PROCESS-1: Review policy, agent instructions and this register change only with human judgment

- **Why:** they decide how much human review every later change gets.
- **Breaks when:** this register, the risk-assessment check, `.claude/` commands and skills, `AGENTS.md` or
  `CLAUDE.md`, CODEOWNERS, or a workflow that runs an agent or holds secrets is edited without human review.

### <a id="process-2"></a>PROCESS-2: Every change to CI and automation gets a second human

- **Why:** CI and automation run with secrets and write tokens, decide which checks run, and fail only after merge. A
  changed trigger or permission can let an untrusted PR start a privileged job; an unpinned or unallowed action can
  stop a workflow or run code nobody reviewed; a one-character YAML mistake disables a workflow; agent instructions
  are text that agents act on.
- **Breaks when:** any file in this component's paths changes, including comments and formatting: workflow triggers,
  permissions, secrets, actions and their versions, who may start a job, the CI matrix, the scripts that workflows
  run, review automation, and agent instructions.
- **Enforced in:** nothing automated; review.

**Higher-risk changes:** every change in this component.

---

## Lower-risk changes

Examples of lower-risk changes outside the components above, as long as they do not reach a component through its
callers, its data or its configuration:

- Documentation, notebooks, examples and sample apps.
- Internal changes to provider integrations under `pixeltable/functions/` that leave their signatures and results
  unchanged and do not touch shared helpers or type handling.
- New tests and test utilities that add coverage.
- Dashboard presentation changes that do not touch dashboard-facing server APIs.
- Logging, progress reporting and comments.
