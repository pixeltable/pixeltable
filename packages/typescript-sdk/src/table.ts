/**
 * Tables and queries over /rpc. A table handle holds the table's metadata, as the Python client does: column ids for
 * the expressions it sends, and the table version that a write is checked against.
 */

import { PixeltableError } from './errors.ts';
import {
  ColumnDef,
  Expr,
  newExpr,
  UnknownExpr,
  type AnyExpr,
  type BoolExpr,
  type SimilarityQuery,
  type TypeName,
  type TypeSpec,
  type ValueOf,
} from './expr.ts';
import type { UntypedMethods } from './generated/methods.ts';
import { encodeMediaInput, MediaRef, type MediaInput, type MediaSource } from './media.ts';
import { NDArray, ndarray, type DType } from './ndarray.ts';
import { encode, literal, type PyDict, type Scope } from './pyexpr.ts';
import { call, decodeValue, encodeValue, type DecodeContext, type RpcResponse } from './rpc.ts';
import { parseUri, transportFor, type PxtUri, type Transport } from './transport.ts';

interface ColumnMd {
  readonly name: string;
  readonly tblId: string;
  readonly colId: number;
  readonly type: TypeSpec | undefined;
  readonly isComputed: boolean;
  /** The version its table is pinned at, or null for the live table. */
  readonly tblEffectiveVersion: number | null;
}

interface ChainEntry {
  readonly id: string;
  readonly version: number;
  /** The version a snapshot pins this table at, or null for the live table. */
  readonly effectiveVersion: number | null;
  readonly isComponentView: boolean;
}

interface TableMd {
  /** The table opened: for a pure snapshot, a table outside the chain. */
  readonly tableId: string;
  /** The tables a query reads, the table first, as Python's TableMdPath has them. */
  readonly chain: readonly ChainEntry[];
  readonly columns: ReadonlyMap<string, ColumnMd>;
  /** The names of the embedding indexes on each column, by `<table id>/<column id>`. */
  readonly embeddingIndexes: ReadonlyMap<string, readonly string[]>;
}

interface ViewMd {
  readonly is_snapshot?: boolean;
  readonly predicate?: unknown;
  readonly sample_clause?: unknown;
  readonly iterator_call?: unknown;
  readonly include_base_columns?: boolean;
  /** Each base's id and the version the view pins it at, or null for the live base. */
  readonly base_versions?: readonly (readonly [string, number | null])[];
}

type VersionMd = Record<string, Record<string, unknown>>;

const TYPE_NAMES: Record<string, TypeName> = {
  StringType: 'string',
  IntType: 'int',
  FloatType: 'float',
  BoolType: 'bool',
  TimestampType: 'timestamp',
  DateType: 'date',
  UUIDType: 'uuid',
  JsonType: 'json',
  ArrayType: 'array',
  BinaryType: 'binary',
  ImageType: 'image',
  VideoType: 'video',
  AudioType: 'audio',
  DocumentType: 'document',
};

const MEDIA_TYPES: ReadonlySet<TypeName> = new Set(['image', 'video', 'audio', 'document']);

/** The TypeSpec of a ColumnType dict, with an array's dtype; undefined for a type the SDK does not know. */
function typeSpec(colType: { _classname: string; nullable: boolean; numpy_dtype?: string | null }): TypeSpec | undefined {
  const type = TYPE_NAMES[colType._classname];
  if (type === undefined) {
    return undefined;
  }
  const dtype = colType.numpy_dtype;
  return type === 'array' && dtype != null ? { type, nullable: colType.nullable, dtype: dtype as DType } : { type, nullable: colType.nullable };
}

/**
 * The tables a query reads and the version each is pinned at, as Python's TableMdPath.from_md() works them out. A pure
 * snapshot (a snapshot with no filter, sample or columns of its own) has no table of its own, so it reads its bases
 * at the versions it pins. Another snapshot pins itself and every base at the versions the metadata holds. A live view
 * pins a base only where its base_versions pins it.
 */
function pinnedChain(mds: readonly VersionMd[]): { levels: readonly VersionMd[]; versions: (number | null)[] } {
  const tblMd = mds[0]!['tbl_md']!;
  const viewMd = tblMd['view_md'] as ViewMd | null | undefined;
  const baseVersions = (viewMd?.base_versions ?? []).map(([, version]) => version);
  const pure =
    viewMd?.is_snapshot === true &&
    viewMd.predicate == null &&
    viewMd.sample_clause == null &&
    Object.keys((tblMd['column_md'] ?? {}) as object).length === 0;
  if (pure) {
    return { levels: mds.slice(1), versions: baseVersions };
  }
  if (viewMd?.is_snapshot === true) {
    return { levels: mds, versions: mds.map((md) => Number(md['version_md']!['version'])) };
  }
  return { levels: mds, versions: [null, ...baseVersions] };
}

function parseMd(mdList: unknown[]): TableMd {
  const mds = mdList.map((tagged) => (tagged as { v: VersionMd }).v);
  const { levels, versions } = pinnedChain(mds);
  const chain: ChainEntry[] = [];
  const columns = new Map<string, ColumnMd>();
  const embeddingIndexes = new Map<string, string[]>();
  // a view made from a select list hides its base's columns, and so every level below, as in TablePath.column_md()
  let visible = true;
  for (const [level, md] of levels.entries()) {
    const tblMd = md['tbl_md']!;
    const tblId = String(tblMd['tbl_id']);
    const viewMd = tblMd['view_md'] as ViewMd | null | undefined;
    const effectiveVersion = versions[level] ?? null;
    chain.push({
      id: tblId,
      version: Number(md['version_md']!['version']),
      effectiveVersion,
      isComponentView: viewMd?.iterator_call != null,
    });
    const columnMd = tblMd['column_md'] as Record<string, { schema_version_drop: number | null }>;
    const indexMd = (tblMd['index_md'] ?? {}) as Record<
      string,
      { name: string; indexed_col_tbl_id: string; indexed_col_id: number; schema_version_drop: number | null; class_fqn: string }
    >;
    for (const idx of Object.values(indexMd)) {
      if (idx.schema_version_drop === null && idx.class_fqn.endsWith('EmbeddingIndex')) {
        const key = `${idx.indexed_col_tbl_id}/${idx.indexed_col_id}`;
        embeddingIndexes.set(key, [...(embeddingIndexes.get(key) ?? []), idx.name]);
      }
    }
    const schemaCols = md['schema_version_md']!['columns'] as Record<
      string,
      { name: string | null; col_type: { _classname: string; nullable: boolean }; value_expr: unknown }
    >;
    for (const [id, col] of Object.entries(schemaCols)) {
      if (!visible || col.name === null || columnMd[id]?.schema_version_drop != null || columns.has(col.name)) {
        continue;
      }
      columns.set(col.name, {
        name: col.name,
        tblId,
        colId: Number(id),
        type: typeSpec(col.col_type),
        isComputed: col.value_expr !== null,
        tblEffectiveVersion: effectiveVersion,
      });
    }
    visible &&= viewMd?.include_base_columns !== false;
  }
  return { tableId: String(mds[0]!['tbl_md']!['tbl_id']), chain, columns, embeddingIndexes };
}

/** The result of a write: the rows it touched, and the cells that failed to compute. */
export interface UpdateStatus<R = Record<string, unknown>> {
  readonly insertedRows: number;
  readonly updatedRows: number;
  readonly deletedRows: number;
  /** Rows an insert skipped, because their primary key was in the table already. */
  readonly skippedRows: number;
  /** Rows the change reached in the table's views. */
  readonly cascadedRows: number;
  /** Cells that failed to compute, in the table and its views. */
  readonly numExcs: number;
  readonly updatedColumns: readonly string[];
  readonly columnsWithErrors: readonly string[];
  /** The rows the write produced, computed columns included, with `returnRows: true`. */
  readonly rows?: readonly R[];
}

interface RowCounts {
  readonly inserted_rows?: number;
  readonly updated_rows?: number;
  readonly deleted_rows?: number;
  readonly skipped_rows?: number;
  readonly num_excs?: number;
}

/** Why a cell of a computed row has no value. */
export interface CellError {
  readonly type: string;
  readonly message: string;
}

/** The key under which a row from compute() holds its cell errors, by column, with `onError: 'ignore'`. */
export const cellErrors: unique symbol = Symbol('pixeltable.cellErrors');

/** A row from compute(): its values, and the errors of the cells that failed. */
export type Computed<R> = R & { readonly [cellErrors]?: Readonly<Record<string, CellError>> };

export interface InsertOptions {
  /** 'abort', the default, fails the insert where a computed cell fails; 'ignore' leaves such a cell null. */
  readonly onError?: 'abort' | 'ignore';
  /** For a row whose primary key is in the table already: 'error', the default, or 'ignore', which skips it. */
  readonly ifExists?: 'error' | 'ignore';
  readonly returnRows?: boolean;
}

export interface BatchUpdateOptions {
  /** For a row whose primary key is not in the table: 'error', the default, 'ignore', or 'insert'. */
  readonly ifNotExists?: 'error' | 'ignore' | 'insert';
  readonly returnRows?: boolean;
}

/** A value that is in its wire form already, such as an expression. */
class Encoded {
  readonly value: unknown;

  constructor(value: unknown) {
    this.value = value;
  }
}

/** One table in one database, and the metadata the client last read for it. */
export class TableHandle {
  readonly uri: string;
  readonly #transport: Transport;
  readonly #media: MediaSource;
  #md: TableMd;

  private constructor(uri: string, parsed: PxtUri, transport: Transport, md: TableMd) {
    this.uri = uri;
    this.#transport = transport;
    this.#media = { transport, uri: parsed };
    this.#md = md;
  }

  /** The table at uri, through transport, by default the one the URI's database is reached by. */
  static async open(uri: string, transport?: Transport): Promise<TableHandle> {
    const parsed: PxtUri = parseUri(uri);
    if (parsed.path.length === 0) {
      throw new PixeltableError('INVALID_ARGUMENT', `${uri} names a database, not a table`);
    }
    transport ??= transportFor(parsed);
    const response = await call(transport, {
      class_name: 'CatalogBase',
      method: 'get_table',
      args: {
        path: { $pxt: 'Path', v: { components: parsed.path, version: null } },
        if_not_exists: { $pxt: 'IfNotExistsParam', v: 'ERROR' },
      },
    });
    return new TableHandle(uri, parsed, transport, parseMd(response.result as unknown[]));
  }

  columnNames(): string[] {
    return [...this.#md.columns.keys()];
  }

  column(name: string): ColumnMd | undefined {
    return this.#md.columns.get(name.toLowerCase());
  }

  columnRef(name: string): PyDict {
    const col = this.column(name);
    if (col === undefined) {
      throw new PixeltableError('NOT_FOUND', `${this.uri} has no column '${name}'`);
    }
    return {
      _classname: 'ColumnRef',
      tbl_id: this.#md.chain[0]!.id,
      effective_version: this.#md.chain[0]!.effectiveVersion,
      col_tbl_id: col.tblId,
      col_tbl_effective_version: col.tblEffectiveVersion,
      col_id: col.colId,
      perform_validation: false,
    };
  }

  /** The table's rowid components, as Python's Query._rowid_order_by() refers to them: its insertion order. */
  rowidRefs(): PyDict[] {
    const chain = this.#md.chain;
    const count = (level: number): number =>
      chain[level]!.isComponentView && level + 1 < chain.length ? 1 + count(level + 1) : 1;
    return Array.from({ length: count(0) }, (_, idx) => {
      // the lowest base that carries the component, as TablePath.rowid_normalized_base() finds it
      let level = 0;
      while (level + 1 < chain.length && count(level + 1) > idx) {
        level++;
      }
      return {
        _classname: 'RowidRef',
        tbl_id: chain[0]!.id,
        effective_version: chain[0]!.effectiveVersion,
        normalized_base_id: chain[level]!.id,
        normalized_base_effective_version: chain[level]!.effectiveVersion,
        idx,
      };
    });
  }

  /** What a SimilarityExpr names: this table, the indexed column, and the embedding index on it. */
  similarityRef(name: string, idx: string | undefined): PyDict {
    const col = this.column(name);
    if (col === undefined) {
      throw new PixeltableError('NOT_FOUND', `${this.uri} has no column '${name}'`);
    }
    const names = this.#md.embeddingIndexes.get(`${col.tblId}/${col.colId}`) ?? [];
    if (idx !== undefined && !names.includes(idx)) {
      throw new PixeltableError('NOT_FOUND', `column '${name}' has no embedding index named '${idx}'`);
    }
    if (idx === undefined && names.length !== 1) {
      throw new PixeltableError(
        'INVALID_ARGUMENT',
        names.length === 0
          ? `column '${name}' has no embedding index, so similarity() cannot search it`
          : `column '${name}' has embedding indexes ${names.join(', ')}; pick one with similarity({ ..., idx })`,
      );
    }
    return {
      idx_name: idx ?? names[0],
      table_version_key: { id: this.#md.chain[0]!.id, effective_version: this.#md.chain[0]!.effectiveVersion },
      qcol_id: { tbl_id: col.tblId, col_id: col.colId },
    };
  }

  /** TablePathKey.as_dict() of the tables a query reads, each at the version it is pinned at, or live. */
  pathKey(): PyDict | null {
    return this.#chainKey((entry) => entry.effectiveVersion);
  }

  /** The versions of the tables that this client last read, which the daemon checks a write against. */
  snapshotKey(): PyDict | null {
    return this.#chainKey((entry) => entry.version);
  }

  #chainKey(version: (entry: ChainEntry) => number | null): PyDict | null {
    let key: PyDict | null = null;
    for (const entry of [...this.#md.chain].reverse()) {
      key = { tbl_version: { id: entry.id, effective_version: version(entry) }, base: key };
    }
    return key;
  }

  /**
   * A table method, retried against refreshed metadata when the daemon reports that this client's is behind. build
   * encodes its arguments, with their binary parts appended to parts, against the metadata of each attempt, since a
   * column's id or type can differ in the refreshed metadata.
   */
  async mutate(method: string, build: (parts: Uint8Array[]) => Promise<Record<string, unknown>>): Promise<RpcResponse> {
    for (;;) {
      const parts: Uint8Array[] = [];
      const args = await build(parts);
      const response = await call(
        this.#transport,
        {
          class_name: 'Table',
          method,
          args,
          // the table this handle opened, as Python's TableProxy names it
          path_key: { tbl_version: { id: this.#md.tableId, effective_version: null }, base: null },
          snapshot_path_key: this.snapshotKey(),
        },
        parts,
      );
      if (response.current_md != null) {
        this.#md = parseMd(response.current_md);
      }
      if (response.is_stale_md !== true) {
        return response;
      }
    }
  }

  /** A row's values as the protocol carries them, with its files, bytes and arrays appended to parts. */
  async encodeRow(row: object, parts: Uint8Array[]): Promise<Record<string, unknown>> {
    const out: Record<string, unknown> = {};
    for (const [name, value] of Object.entries(row)) {
      if (value === undefined) {
        continue;
      }
      if (value instanceof Encoded) {
        out[name] = value.value;
        continue;
      }
      const type = this.column(name)?.type;
      if (value === null || type === undefined) {
        out[name] = encodeValue(value, parts);
      } else if (MEDIA_TYPES.has(type.type)) {
        // a media value that is a local file or bytes travels as a binary part of the request
        out[name] = await encodeMediaInput(value as MediaInput, parts);
      } else if (type.type === 'array' && !(value instanceof NDArray)) {
        out[name] = encodeValue(ndarray(value as readonly unknown[], type.dtype), parts);
      } else {
        out[name] = encodeValue(value, parts);
      }
    }
    return out;
  }

  async #encodeRows(rows: readonly object[], parts: Uint8Array[]): Promise<Record<string, unknown>[]> {
    const encoded: Record<string, unknown>[] = [];
    for (const row of rows) {
      encoded.push(await this.encodeRow(row, parts));
    }
    return encoded;
  }

  async insert(rows: readonly object[], options: InsertOptions = {}): Promise<UpdateStatus> {
    const response = await this.mutate('insert', async (parts) => ({
      rows: await this.#encodeRows(rows, parts),
      on_error: options.onError ?? 'abort',
      if_exists: options.ifExists ?? 'error',
      print_stats: false,
      return_rows: options.returnRows ?? false,
    }));
    return this.#status(response);
  }

  /** The Expr argument of a filter, or null for every row. */
  #where(where: AnyExpr | undefined, columnNames: ColumnNames): PyDict | null {
    return where === undefined ? null : { $pxt: 'Expr', v: encodeFor(this, columnNames, where) };
  }

  /** Sets columns to values, or to expressions over the row, where `where` holds; values maps column to value. */
  async update(
    values: object,
    where: AnyExpr | undefined,
    columnNames: ColumnNames,
    options: { returnRows?: boolean } = {},
  ): Promise<UpdateStatus> {
    const response = await this.mutate('update', async (parts) => {
      const spec = Object.fromEntries(
        Object.entries(values).map(([name, value]) => [
          name,
          value instanceof Expr ? encodedExpr(encodeFor(this, columnNames, value as AnyExpr)) : value,
        ]),
      );
      return {
        value_spec: await this.encodeRow(spec, parts),
        where: this.#where(where, columnNames),
        return_rows: options.returnRows ?? false,
      };
    });
    return this.#status(response);
  }

  async batchUpdate(rows: readonly object[], options: BatchUpdateOptions = {}): Promise<UpdateStatus> {
    const response = await this.mutate('batch_update', async (parts) => ({
      rows: await this.#encodeRows(rows, parts),
      if_not_exists: options.ifNotExists ?? 'error',
      return_rows: options.returnRows ?? false,
    }));
    return this.#status(response);
  }

  async recomputeColumns(
    columns: readonly string[],
    where: AnyExpr | undefined,
    columnNames: ColumnNames,
    errorsOnly: boolean,
  ): Promise<UpdateStatus> {
    const response = await this.mutate('recompute_columns', async () => ({
      columns: [...columns],
      where: this.#where(where, columnNames),
      errors_only: errorsOnly,
    }));
    return this.#status(response);
  }

  /** The rows with their computed columns, which compute() evaluates without storing them. */
  async compute(
    rows: readonly object[],
    outputs: readonly string[] | undefined,
    onError: 'abort' | 'ignore',
  ): Promise<Computed<Record<string, unknown>>[]> {
    const response = await this.mutate('compute', async (parts) => ({
      rows: await this.#encodeRows(rows, parts),
      outputs: outputs === undefined ? null : [...outputs],
      on_error: onError,
    }));
    const batch = (
      response.result as {
        v: {
          schema: Record<string, { _classname: string }>;
          rows: unknown[][];
          errors: (Record<string, { errortype: string; errormsg: string }> | null)[];
        };
      }
    ).v;
    const decoded = this.#rows(batch.schema, batch.rows, { parts: response.parts, media: this.#media });
    return decoded.map((row, i) => {
      const errors = batch.errors[i];
      if (errors == null || Object.keys(errors).length === 0) {
        return row;
      }
      const cells = Object.fromEntries(
        Object.entries(errors).map(([column, e]) => [column, { type: e.errortype, message: e.errormsg }]),
      );
      // not enumerable, so that the row's own values are all that a spread or a comparison sees
      return Object.defineProperty(row, cellErrors, { value: cells, enumerable: false });
    });
  }

  async delete(where: AnyExpr | undefined, columnNames: ColumnNames): Promise<UpdateStatus> {
    return this.#status(await this.mutate('delete', async () => ({ where: this.#where(where, columnNames) })));
  }

  async count(query: PyDict, parts: readonly Uint8Array[] = []): Promise<number> {
    const response = await call(this.#transport, { class_name: 'Query', method: 'count', args: { query } }, parts);
    return response.result as number;
  }

  /** The rows of a query, each as an object keyed by output name; media values become MediaRefs. */
  async collect(query: PyDict, parts: readonly Uint8Array[] = []): Promise<Record<string, unknown>[]> {
    const response = await call(
      this.#transport,
      { class_name: 'Query', method: 'collect', args: { query, args: null } },
      parts,
    );
    const result = response.result as { schema: Record<string, { v: { _classname: string } }>; rows: unknown[][] };
    const schema = Object.fromEntries(Object.entries(result.schema).map(([name, type]) => [name, type.v]));
    return this.#rows(schema, result.rows, { parts: response.parts, media: this.#media });
  }

  #rows(schema: Record<string, { _classname: string }>, rows: unknown[][], ctx: DecodeContext): Record<string, unknown>[] {
    const columns = Object.entries(schema).map(([name, type]) => {
      const typeName = TYPE_NAMES[type._classname];
      return { name, isMedia: typeName !== undefined && MEDIA_TYPES.has(typeName) };
    });
    return rows.map((row) =>
      Object.fromEntries(
        columns.map(({ name, isMedia }, i) => {
          const value = decodeValue(row[i], ctx);
          // stored media arrives as the address Pixeltable keeps it under
          return [name, isMedia && typeof value === 'string' ? new MediaRef(value, this.#media) : value];
        }),
      ),
    );
  }

  #status(response: RpcResponse): UpdateStatus {
    const v = (
      response.result as {
        v: {
          row_count_stats: RowCounts;
          cascade_row_count_stats: RowCounts;
          updated_cols?: string[];
          cols_with_excs?: string[];
          rows?: unknown[] | null;
        };
      }
    ).v;
    const stats = v.row_count_stats;
    const cascade = v.cascade_row_count_stats ?? {};
    const ctx: DecodeContext = { parts: response.parts, media: this.#media };
    const rows = v.rows?.map((raw) => {
      const row = decodeValue(raw, ctx) as Record<string, unknown>;
      for (const [name, value] of Object.entries(row)) {
        const type = this.column(name)?.type?.type;
        if (typeof value === 'string' && type !== undefined && MEDIA_TYPES.has(type)) {
          row[name] = new MediaRef(value, this.#media);
        }
      }
      return row;
    });
    return {
      insertedRows: stats.inserted_rows ?? 0,
      updatedRows: stats.updated_rows ?? 0,
      deletedRows: stats.deleted_rows ?? 0,
      skippedRows: stats.skipped_rows ?? 0,
      cascadedRows: (cascade.inserted_rows ?? 0) + (cascade.updated_rows ?? 0) + (cascade.deleted_rows ?? 0),
      numExcs: (stats.num_excs ?? 0) + (cascade.num_excs ?? 0),
      updatedColumns: v.updated_cols ?? [],
      columnsWithErrors: v.cols_with_excs ?? [],
      ...(rows === undefined ? {} : { rows }),
    };
  }
}

/** An expression for the update of a column: in its wire form, so that encodeRow() passes it through. */
export function encodedExpr(dict: PyDict): object {
  return new Encoded({ $pxt: 'Expr', v: dict });
}

/** Which column of a table each of its column expressions reads. */
export type ColumnNames = (expr: AnyExpr) => string | undefined;

type Selected<S> = { [K in keyof S]: ValueOf<S[K]> };

/** How sample() draws its rows: exactly one of n, nPerStratum and fraction, as Python's Query.sample() takes them. */
export interface SampleOptions {
  /** The number of rows. */
  readonly n?: number;
  /** The number of rows from each stratum; it needs stratifyBy. */
  readonly nPerStratum?: number;
  /** The fraction of the rows, from 0 to 1. */
  readonly fraction?: number;
  /** The seed of the shuffle, for a sample that repeats. */
  readonly seed?: number;
  /** The scalar expressions whose values define the strata. */
  readonly stratifyBy?: AnyExpr | readonly AnyExpr[];
}

interface Clauses {
  readonly where?: AnyExpr;
  readonly select?: readonly (readonly [AnyExpr, string | null])[];
  readonly groupBy?: readonly AnyExpr[];
  readonly distinct?: boolean;
  readonly orderBy?: readonly (readonly [AnyExpr, boolean])[];
  /** Insertion order, after orderBy: true for ascending. */
  readonly rowidOrder?: boolean;
  readonly limit?: number;
  readonly offset?: number;
  readonly sample?: SampleOptions;
}

/** A query over one table, built like a Python Query and run on the daemon. */
export class Query<R> {
  readonly #table: TableHandle;
  readonly #columnNames: ColumnNames;
  readonly #clauses: Clauses;

  constructor(table: TableHandle, columnNames: ColumnNames, clauses: Clauses = {}) {
    this.#table = table;
    this.#columnNames = columnNames;
    this.#clauses = clauses;
  }

  #with<R2 = R>(clauses: Clauses): Query<R2> {
    return new Query<R2>(this.#table, this.#columnNames, { ...this.#clauses, ...clauses });
  }

  where(predicate: Expr<boolean, boolean>): Query<R> {
    const prior = this.#clauses.where as BoolExpr<boolean> | undefined;
    return this.#with({ where: prior === undefined ? predicate : prior.and(predicate) });
  }

  /** The named outputs of `select({ name: expr, ... })` are typed; those of `select(expr, ...)` are not. */
  select<S extends Record<string, AnyExpr>>(columns: S): Query<Selected<S>>;
  select(...exprs: AnyExpr[]): Query<Record<string, unknown>>;
  select(...args: unknown[]): Query<unknown> {
    const named = args.length === 1 && !(args[0] instanceof Expr);
    const select: (readonly [AnyExpr, string | null])[] = named
      ? Object.entries(args[0] as Record<string, AnyExpr>).map(([name, e]) => [e, name] as const)
      : (args as AnyExpr[]).map((e) => [e, null] as const);
    return this.#with({ select });
  }

  groupBy(...exprs: AnyExpr[]): Query<R> {
    return this.#with({ groupBy: exprs });
  }

  /** The distinct rows: the query grouped by its selected expressions, or by every column without select(). */
  distinct(): Query<R> {
    if (this.#clauses.groupBy !== undefined) {
      throw unsupported('distinct() cannot be used with groupBy()');
    }
    return this.#with({ distinct: true });
  }

  orderBy(expr: AnyExpr, options: { asc?: boolean } = {}): Query<R> {
    return this.#with({ orderBy: [...(this.#clauses.orderBy ?? []), [expr, options.asc ?? true] as const] });
  }

  limit(n: number): Query<R> {
    return this.#with({ limit: n });
  }

  offset(n: number): Query<R> {
    return this.#with({ offset: n });
  }

  /** A sample of the rows, drawn in a shuffled order. */
  sample(options: SampleOptions): Query<R> {
    const c = this.#clauses;
    for (const [clause, used] of [
      ['groupBy()', c.groupBy !== undefined || c.distinct === true],
      ['orderBy()', c.orderBy !== undefined],
      ['limit()', c.limit !== undefined],
      ['sample()', c.sample !== undefined],
    ] as const) {
      if (used) {
        throw unsupported(`sample() cannot be used with ${clause}`);
      }
    }
    const given = [options.n, options.nPerStratum, options.fraction].filter((v) => v !== undefined).length;
    if (given !== 1) {
      throw new PixeltableError('MISSING_REQUIRED', 'Exactly one of `n`, `nPerStratum`, or `fraction` must be given.');
    }
    if (options.nPerStratum !== undefined && options.stratifyBy === undefined) {
      throw unsupported('`nPerStratum` needs `stratifyBy`');
    }
    return this.#with({ sample: options });
  }

  async collect(): Promise<R[]> {
    const parts: Uint8Array[] = [];
    return (await this.#table.collect(this.#dict(parts), parts)) as R[];
  }

  async count(): Promise<number> {
    const parts: Uint8Array[] = [];
    return this.#table.count(this.#dict(parts), parts);
  }

  /** The first n rows, in the order of insertion, as Python's Query.head() returns them. */
  async head(n = 10): Promise<R[]> {
    this.#checkInsertionOrder('head');
    return this.#with({ rowidOrder: true, limit: n }).collect();
  }

  /** The last n rows, in the order of insertion. */
  async tail(n = 10): Promise<R[]> {
    this.#checkInsertionOrder('tail');
    return (await this.#with({ rowidOrder: false, limit: n }).collect()).reverse();
  }

  /**
   * The rows, a page of batchSize at a time, for a result too large to collect() at once. The pages are queries of
   * their own, ordered by orderBy() and then by insertion, so a write between two of them can shift the rows of the
   * next. A grouped, sampled or limited query has no such order, and is one page.
   */
  async *cursor(options: { batchSize?: number } = {}): AsyncGenerator<R> {
    const batchSize = options.batchSize ?? 1000;
    if (!Number.isInteger(batchSize) || batchSize < 1) {
      throw new PixeltableError('INVALID_ARGUMENT', `cursor() takes a batchSize of 1 or more, not ${batchSize}`);
    }
    const c = this.#clauses;
    if (c.groupBy !== undefined || c.distinct === true || c.sample !== undefined || c.limit !== undefined || c.offset !== undefined) {
      yield* await this.collect();
      return;
    }
    const ordered = this.#with({ rowidOrder: true });
    for (let offset = 0; ; offset += batchSize) {
      const page = await ordered.#with({ limit: batchSize, offset }).collect();
      yield* page;
      if (page.length < batchSize) {
        return;
      }
    }
  }

  #checkInsertionOrder(method: string): void {
    const c = this.#clauses;
    if (c.orderBy !== undefined) {
      throw unsupported(`${method}() cannot be used with orderBy(): it returns rows in insertion order`);
    }
    if (c.groupBy !== undefined || c.distinct === true) {
      throw unsupported(`${method}() cannot be used with groupBy()`);
    }
    if (c.sample !== undefined) {
      throw unsupported(`${method}() cannot be used with sample()`);
    }
  }

  /** Python's Query.as_dict(), with the binary parts it refers to appended to parts. */
  #dict(parts: Uint8Array[]): PyDict {
    const enc = (e: AnyExpr): PyDict => encodeFor(this.#table, this.#columnNames, e, parts);
    const c = this.#clauses;
    const tuple = (v: unknown[]) => ({ $pxt: 'tuple', v });
    const order = [
      ...(c.orderBy ?? []).map(([e, asc]) => tuple([enc(e), asc])),
      ...(c.rowidOrder === undefined ? [] : this.#table.rowidRefs().map((ref) => tuple([ref, c.rowidOrder]))),
    ];
    // as in Python, distinct() groups by the selected expressions, or by every column
    const groupBy = c.distinct
      ? (c.select?.map(([e]) => enc(e)) ?? this.#table.columnNames().map((name) => this.#table.columnRef(name)))
      : c.groupBy?.map(enc);
    const sample = c.sample;
    const strata = sample?.stratifyBy === undefined ? [] : [sample.stratifyBy].flat();
    return {
      _classname: 'Query',
      from_clause: { tbls: [this.#table.pathKey()], join_clauses: [] },
      select_list: c.select?.map(([e, name]) => tuple([enc(e), name])) ?? null,
      where_clause: c.where === undefined ? null : enc(c.where),
      group_by_clause: groupBy ?? null,
      grouping_tbl: null,
      order_by_clause: order.length === 0 ? null : order,
      limit_val: c.limit === undefined ? null : literal(c.limit, 'int'),
      offset_val: c.offset === undefined ? null : literal(c.offset, 'int'),
      sample_clause:
        sample === undefined
          ? null
          : {
              _classname: 'SampleClause',
              version: 1,
              n: sample.n ?? null,
              n_per_stratum: sample.nPerStratum ?? null,
              fraction: sample.fraction ?? null,
              seed: sample.seed ?? null,
              stratify_exprs: strata.map(enc),
            },
    };
  }
}

function unsupported(message: string): PixeltableError {
  return new PixeltableError('UNSUPPORTED_OPERATION', message);
}

function encodeFor(table: TableHandle, columnNames: ColumnNames, expr: AnyExpr, parts?: Uint8Array[]): PyDict {
  const scope: Scope = {
    columnName: columnNames,
    columnRef: (name) => table.columnRef(name),
    similarity: (name, idx) => table.similarityRef(name, idx),
    ...(parts === undefined ? {} : { parts }),
  };
  return encode(expr, scope);
}


/**
 * A column of a table opened with getTable(), whose type is known only at run time. It offers every expression
 * method; one that does not apply to the column's type fails when called, as an attribute error does in Python.
 */
export interface Column extends Expr<any, boolean>, UntypedMethods<Column> {
  and(other: unknown): BoolExpr<boolean>;
  or(other: unknown): BoolExpr<boolean>;
  not(): BoolExpr<boolean>;
  concat(other: unknown): Column;
  add(other: unknown): Column;
  sub(other: unknown): Column;
  mul(other: unknown): Column;
  div(other: unknown): Column;
  mod(other: unknown): Column;
  floorDiv(other: unknown): Column;
  pow(other: unknown): Column;
  neg(): Column;
  get(key: string): Column;
  at(index: number): Column;
  slice(start?: number, stop?: number, step?: number): Column;
  similarity(query: SimilarityQuery): Column;
}

export type Columns = { readonly [name: string]: Column };

/**
 * A table: the one `pxt.getTable()` opens, with columns of run-time types, or the one a bound model's `table()`
 * returns, with the model's own column types. Its columns are also its properties (see TableOf).
 */
export class Table<R = Record<string, unknown>, I = Record<string, unknown>> {
  readonly #handle: TableHandle;
  readonly #columns: ReadonlyMap<string, AnyExpr>;
  readonly #columnNames: ColumnNames;

  constructor(handle: TableHandle, columns: ReadonlyMap<string, AnyExpr>, columnNames: ColumnNames) {
    this.#handle = handle;
    this.#columns = columns;
    this.#columnNames = columnNames;
  }

  get uri(): string {
    return this.#handle.uri;
  }

  columns(): string[] {
    return this.#handle.columnNames();
  }

  /** The column of that name, for one whose name a method of Table takes, as `t['name']` in Python. */
  col(name: string): Column {
    const expr = this.#columns.get(name) ?? this.#columns.get(name.toLowerCase());
    if (expr === undefined) {
      throw new PixeltableError('NOT_FOUND', `${this.uri} has no column '${name}'`);
    }
    return expr as Column;
  }

  #query(): Query<R> {
    return new Query<R>(this.#handle, this.#columnNames);
  }

  insert(rows: readonly I[], options?: InsertOptions): Promise<UpdateStatus<R>> {
    return this.#handle.insert(rows as readonly object[], options) as Promise<UpdateStatus<R>>;
  }

  /**
   * Sets columns, where `where` holds, to values or to expressions over the row, as Python's update() does:
   * `t.update({ budget: t.budget.mul(1.1) }, t.year.lt(2000))`.
   */
  update(values: UpdateValues<I>, where?: Expr<boolean, boolean>, options?: { returnRows?: boolean }): Promise<UpdateStatus<R>> {
    return this.#handle.update(values, where, this.#columnNames, options) as Promise<UpdateStatus<R>>;
  }

  /** Updates each row by its primary key, which each row includes, to the other values it gives. */
  batchUpdate(rows: readonly Partial<I>[], options?: BatchUpdateOptions): Promise<UpdateStatus<R>> {
    return this.#handle.batchUpdate(rows as readonly object[], options) as Promise<UpdateStatus<R>>;
  }

  /** Recomputes computed columns, by name or by expression, where `where` holds; errorsOnly, only their failed cells. */
  recomputeColumns(
    columns: readonly (string | AnyExpr)[],
    options: { where?: Expr<boolean, boolean>; errorsOnly?: boolean } = {},
  ): Promise<UpdateStatus<R>> {
    const names = columns.map((c) => {
      const name = typeof c === 'string' ? c : this.#columnNames(c);
      if (name === undefined) {
        throw new PixeltableError('INVALID_ARGUMENT', 'recomputeColumns() takes columns of this table');
      }
      return name;
    });
    return this.#handle.recomputeColumns(names, options.where, this.#columnNames, options.errorsOnly ?? false) as Promise<
      UpdateStatus<R>
    >;
  }

  /**
   * The rows, with their computed columns, which the daemon evaluates without storing them: the outputs named, or
   * all of them. With `onError: 'ignore'`, a cell that fails is null, and the row's `[pxt.cellErrors]` says why.
   */
  compute<K extends keyof R & string>(
    rows: readonly I[],
    options: { outputs: readonly K[]; onError?: 'abort' | 'ignore' },
  ): Promise<Computed<Pick<R, K>>[]>;
  compute(rows: readonly I[], options?: { onError?: 'abort' | 'ignore' }): Promise<Computed<R>[]>;
  compute(rows: readonly I[], options: { outputs?: readonly string[]; onError?: 'abort' | 'ignore' } = {}): Promise<unknown> {
    return this.#handle.compute(rows as readonly object[], options.outputs, options.onError ?? 'abort');
  }

  delete(where?: Expr<boolean, boolean>): Promise<UpdateStatus<R>> {
    return this.#handle.delete(where, this.#columnNames) as Promise<UpdateStatus<R>>;
  }

  where(predicate: Expr<boolean, boolean>): Query<R> {
    return this.#query().where(predicate);
  }

  select<S extends Record<string, AnyExpr>>(columns: S): Query<Selected<S>>;
  select(...exprs: AnyExpr[]): Query<Record<string, unknown>>;
  select(...args: unknown[]): Query<unknown> {
    const query = this.#query();
    return (query.select as (...a: unknown[]) => Query<unknown>).apply(query, args);
  }

  groupBy(...exprs: AnyExpr[]): Query<R> {
    return this.#query().groupBy(...exprs);
  }

  distinct(): Query<R> {
    return this.#query().distinct();
  }

  orderBy(expr: AnyExpr, options?: { asc?: boolean }): Query<R> {
    return this.#query().orderBy(expr, options);
  }

  limit(n: number): Query<R> {
    return this.#query().limit(n);
  }

  sample(options: SampleOptions): Query<R> {
    return this.#query().sample(options);
  }

  collect(): Promise<R[]> {
    return this.#query().collect();
  }

  count(): Promise<number> {
    return this.#query().count();
  }

  head(n?: number): Promise<R[]> {
    return this.#query().head(n);
  }

  tail(n?: number): Promise<R[]> {
    return this.#query().tail(n);
  }

  cursor(options?: { batchSize?: number }): AsyncGenerator<R> {
    return this.#query().cursor(options);
  }
}

/** The values update() sets: for each column, a value of the column's type, or an expression over the row. */
export type UpdateValues<I> = { readonly [K in keyof I]?: I[K] | Expr<any, boolean> };

/** A table whose columns are also its properties, `t.title`, as in Python; a method of Table wins over a column. */
export function withColumns<T extends Table<unknown, unknown>, C>(table: T): T & C {
  return new Proxy(table, {
    get(target, prop) {
      if (typeof prop === 'symbol' || prop in target) {
        // the target, not the proxy, has the private fields its getters and methods read
        const value = Reflect.get(target, prop, target) as unknown;
        return typeof value === 'function' ? (value as (...a: unknown[]) => unknown).bind(target) : value;
      }
      if (prop === 'then') {
        return undefined; // not a thenable
      }
      return target.col(prop);
    },
  }) as T & C;
}

/** The table at a `pxt://org:db/dir/table` URI, as `pxt.get_table()` returns it in Python: `t.year.gt(2000)`. */
export async function getTable(uri: string): Promise<Table & Columns> {
  return tableOf(await TableHandle.open(uri));
}

/** The table that handle reaches, with its columns as properties. */
export function tableOf(handle: TableHandle): Table & Columns {
  const columns = new Map<string, AnyExpr>();
  const names = new Map<AnyExpr, string>();
  for (const name of handle.columnNames()) {
    const md = handle.column(name)!;
    const def = new ColumnDef(md.type ?? { type: 'json', nullable: true });
    def.name = name;
    const node = { kind: 'col', def } as const;
    const expr = md.type === undefined ? new UnknownExpr(node) : newExpr(md.type.type, node);
    def.model = handle;
    columns.set(name, expr);
    names.set(expr, name);
  }
  return withColumns<Table, Columns>(new Table(handle, columns, (e) => names.get(e)));
}
