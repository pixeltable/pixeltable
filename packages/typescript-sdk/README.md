# Pixeltable TypeScript SDK (prototype)

Define Pixeltable tables in TypeScript. As in Python, models extend a model base; a table is a class, each field is a
column, and a computed column is an expression over the fields above it:

```ts
import * as pxt from 'pixeltable';

export const TableModel = pxt.modelBase();

export class Films extends TableModel('films') {
  title = pxt.string();
  budget = pxt.float().orNull();
  revenue = pxt.float().orNull();
  title_upper = this.title.upper();
  profit = this.revenue.sub(this.budget);
}

type Film = pxt.Row<Films>; // { title: string; budget: number | null; ...; profit: number | null }
```

The `pxt` CLI applies a TypeScript schema file the same way it applies a Python one:

```bash
npm install pixeltable
npx pxt install
npx pxt schema diff app.tsx pxt://org:db
npx pxt schema update app.tsx pxt://org:db
```

The CLI runs Node.js once to evaluate the file. `src/export.ts` prints each exported model as data: its columns in
order, with each computed value as a tree of names (`{"method": "upper", "on": {"col": "title"}}`). The CLI replays
that tree through the Python expression DSL, so types, function signatures and error messages are Python's own, and
then reconciles the tables as it does for a Python schema.

The schema is the models the file exports. A file that exports its model base must export a class for each of the
base's tables, so that a table cannot drop out of the schema because its `export` went missing; to take a table out,
delete its class, and `pxt schema prune` then drops it.

## Functions

Every function in `pixeltable.functions` has a wrapper, generated from its Python signature. A function that Python
registers as a method or property of a column type is a method or property of that type's expressions
(`this.title.upper()`, `this.poster.width`), and every function is in its module's namespace in
`pixeltable/functions` (`string.format()`, `openai.chatCompletions()`). The aggregates, such as `pxt.count()`, are
in `pixeltable` as well.

A call takes the parameters that Python requires positionally as arguments, and the others in an options object,
under their camelCase names:

```ts
import { openai } from 'pixeltable/functions';

export class Questions extends TableModel('questions') {
  prompt = pxt.string();
  opening = this.prompt.slice({ stop: 80 }); // string.slice(self, start=None, stop=None, step=None)
  answer = openai.chatCompletions([{ role: 'user', content: this.prompt }], { model: 'gpt-4o-mini' });
}
```

Result types follow Python's. `answer` is Json, typed by the schema of the response (`openai.ChatCompletionsResult`),
and a result can be null where the function declares it so, or where an argument that can be null goes to a parameter
that cannot. A list or object that holds expressions, such as the messages above, is Python's `[...]` or `{...}` over
expressions.

The build generates the wrappers, with `tool/generate_ts_functions.py`, into `src/generated/`, which git ignores. The
wrappers in `src/functions/*.manual.ts` are hand-written: `coalesce()`, whose result has the type of its arguments,
and `document.documentSplitter()`, whose output columns depend on its options.

## Media, views and indexes

A media column is `pxt.image()`, `video()`, `audio()` or `document()`. A view passes a `base`, a model or a filter
over one, and optionally an `iterator`; its class body refers to the base's columns and the iterator's outputs through
`this`. An `indexes()` method declares a model's indexes, the counterpart of `__indexes__`:

```ts
import { huggingface, image } from 'pixeltable/functions';

const clip = huggingface.clip.using({ modelId: 'openai/clip-vit-base-patch32' });

export class Films extends TableModel('films') {
  title = pxt.string();
  year = pxt.int();
  poster = pxt.image().orNull();
  thumbnail = this.poster.resize([64, 64]);

  indexes() {
    return [pxt.btreeIndex(this.year), pxt.embeddingIndex(this.poster, { embedding: clip })];
  }
}

const films = Films.cols(); // films.year is the counterpart of Python's Films.year

export class RecentFilms extends TableModel('recent_films', { base: Films.where(films.year.gte(1990)) }) {
  decade = this.year.floorDiv(10).mul(10);
}

export class PosterTiles extends TableModel('poster_tiles', {
  base: Films,
  iterator: image.tileIterator(films.poster, [80, 80]),
}) {
  tile_width = this.tile.width;
}
```

An embedding function is a generated function, such as `huggingface.clip`, with `.using()` binding its options ahead
of time, as in Python. A project's own UDF is one by path: `pxt.fn('udfs.my_embedding')`. The films example indexes
its titles and posters with CLIP, and searches them by a string, an image and a vector.

## Reading and writing rows

Programs read and write tables directly over the daemon's `/rpc` protocol, the one the Python client uses, so they
need no Python. As in Python, a table opened by path has its columns as properties:

```ts
const t = await pxt.getTable('pxt://org:db/films');
await t.insert([{ title: 'Heat', year: 1995, budget: 60, revenue: 187.4 }]);
const rows = await t.where(t.year.gt(1990)).select(t.title, t.margin).orderBy(t.margin, { asc: false }).collect();
```

A model base binds its models to their tables, as `TableModel.bind_all()` does in Python. `Films.table()`, the
counterpart of Python's `Films.table`, is then the same kind of table, with its columns and rows typed by the class:

```ts
await TableModel.bindAll('pxt://org:db');
const f = Films.table();
await f.insert([{ title: 'Heat', year: 1995 }]); // typed by pxt.Insert<Films>
const hits = await f.where(f.is_hit).select({ title: f.title, roi: f.margin.mul(100) }).collect();
// hits: { title: string; roi: number | null }[]
```

It is a method because TypeScript types a static method, but not a static property, by the class it is called on.
A base learns which class extends `TableModel('films')` only when that class first asks for its table, so a field
missing from the table is reported then; a missing table is reported by `bindAll()`.

The client keeps each table's metadata, as the Python client does: the column ids its queries refer to, and the
table version a write is checked against. The daemon refuses a write against an older version and returns the current
metadata, and the client retries. A local proxy is `pxt://local:<db>`. A hosted database is reached over HTTPS
through the Pixeltable Cloud gateway, as from Python, with `PIXELTABLE_API_KEY` on each request. Node's `fetch()`
uses `HTTPS_PROXY` only when `NODE_USE_ENV_PROXY=1` is set. `examples/films/demo.ts` runs both forms:

```bash
node --import pixeltable/register demo.ts pxt://org:db
```

`pixeltable/register` lets Node import `app.tsx`.

A media value to insert is a URL, a local file path, bytes (`Uint8Array`, `Blob`), or `pxt.file(bytes, 'name.ext')`.
A URL travels as is and the daemon fetches it; a file or bytes travel inside the request. A row holds a `MediaRef`,
whose `fetch()` reads the bytes: from the daemon for a local proxy, through a URL that Pixeltable Cloud signs for a
hosted database's home bucket, or from the original URL. Media computed in a query, such as `f.poster.rotate(90)`,
arrives with the row. An image in a mode that PNG cannot store, such as HSV, arrives as its raw pixels, which the
MediaRef's `rawImage` describes.

`similarity()` on a column with an embedding index scores each row against a string, an image (bytes or a local file)
or a vector, for `orderBy()`:

```ts
const like = f.title.similarity({ string: 'brazilian' });
await f.select({ title: f.title, score: like }).orderBy(like, { asc: false }).limit(5).collect();
const looksLike = f.poster.similarity({ image: 'posters/brazil.jpg' });
```

### Writes

The other writes of Python's Table take the same arguments, under camelCase names:

```ts
await f.insert(rows, { onError: 'ignore', ifExists: 'ignore', returnRows: true });
await f.update({ budget: f.budget.mul(1.1), label: 'x' }, f.year.lt(2000)); // values, or expressions over the row
await t.batchUpdate([{ id: 3, score: 30 }], { ifNotExists: 'insert' }); // by primary key
await f.recomputeColumns([f.thumbnail], { where: f.year.gt(2000), errorsOnly: true });
const computed = await f.compute([{ title: 'Heat', year: 1995 }], { outputs: ['label'] }); // nothing stored
```

Each returns an `UpdateStatus`: the rows inserted, updated, deleted and skipped, the rows it reached in views, the
cells that failed, and the rows themselves with `returnRows`. With `onError: 'ignore'`, a row from `compute()` holds
the errors of its failed cells under `row[pxt.cellErrors]`.

### Queries

Besides `where`, `select`, `groupBy`, `orderBy`, `limit`, `collect` and `count`, a query has `offset(n)`,
`distinct()`, `sample({ n | nPerStratum | fraction, seed?, stratifyBy? })`, and `head(n)` and `tail(n)`, which return
rows in insertion order as Python's do. `cursor({ batchSize })` reads a large result a page at a time:

```ts
for await (const film of f.cursor({ batchSize: 500 })) { ... }
```

The protocol has no streaming cursor, nor does the Python client over it, so each page is a query of its own, ordered
by `orderBy()` and then by insertion; a write between two pages can shift the rows of the next. A grouped, sampled or
limited query is one page.

### Values

| Column | Factory | A row holds | An insert also takes |
|---|---|---|---|
| String, Float, Bool | `pxt.string()`, `float()`, `bool()` | `string`, `number`, `boolean` | |
| Int | `pxt.int()` | `number`, or a `bigint` past 2^53 | `bigint` |
| Timestamp, Date, UUID | `pxt.timestamp()`, `date()`, `uuid()` | `Date`, `'YYYY-MM-DD'`, a UUID string | |
| Json | `pxt.json()`, `pxt.json<T>()`, `pxt.json(schema)` | its value | |
| Array | `pxt.array('float32', [null, 512])` | `pxt.NDArray` | a typed array, or nested arrays |
| Binary | `pxt.binary()` | `Uint8Array` | |
| Image, Video, Audio, Document | `pxt.image({ size, mode })`, `video()`, ... | `pxt.MediaRef` | a URL, a file, bytes |

`pxt.json({ title: pxt.string(), tags: [pxt.string()] })` gives a column the schema that Pixeltable checks each value
against, `pxt.Json[{'title': pxt.String, 'tags': [pxt.String]}]` in Python, and types its values by it. An array
travels as numpy writes it, an `.npy` file; `pxt.ndarray(values, dtype?)` makes one, and an `NDArray` has its
`dtype`, `shape`, its elements in a typed array, and `toList()`. Integers travel exactly, as JSON numbers: a row
holds an Int past 2^53 as a `bigint`, though its static type says `number`.

## Installing

`npm install pixeltable` installs the SDK, which has no dependencies and needs Node.js 22.19 or later.

`npx pxt install` installs the Pixeltable CLI, which is written in Python, and `npx pxt` runs it. You need no Python,
pip or virtual environment of your own:

```bash
npm install pixeltable
npx pxt install
npx pxt ls
```

The CLI goes into this package's folder in your project, `node_modules/pixeltable/cli`, and takes about 1 GB. To get a
fresh copy, run `npx pxt install` again. Because it is part of the package's folder, `npm uninstall pixeltable` removes
it, and so does anything else that replaces the folder, such as `npm ci` or an upgrade of the SDK; `npx pxt` then asks
you to run `npx pxt install` again.

`npx pxt install` takes these steps:
1. It downloads micromamba and checks it against a SHA-256 shipped in the package. A `micromamba` on `PATH` is used
   instead, if there is one.
2. It creates an environment with Python 3.12 and ffmpeg 7.1.1 from conda-forge, the ffmpeg Pixeltable's tests use.
3. It installs the Pixeltable release of the SDK's own version, with the serve extra that `pxt localproxy` needs:
   npm's `pixeltable` 0.7.28 installs PyPI's `pixeltable[serve]==0.7.28`. The SDK and the CLI are released together,
   from the same tag.
4. It loads Pixeltable once. macOS checks each new binary as it is first loaded, which takes about half a minute.

`PXT_TS_PIN` replaces the Pixeltable it installs with any pip requirement, such as
`pixeltable[serve] @ git+https://github.com/pixeltable/pixeltable@<commit>`, or with `-e <absolute path>[serve]` for a
pixeltable checkout; leave out `[serve]` if you won't run `pxt localproxy`. A dev build of the SDK needs it to install
the CLI.

A few of Pixeltable's functions need an optional package to work out their type, which `pxt schema` does as it reads
the schema: `huggingface.clip` needs `transformers`, `huggingface.sentence_transformer` needs `sentence-transformers`,
and `gemini.embedContent` needs `google-genai`. The first time a schema calls one, `npx pxt` adds the package to the
CLI, with `torch` from PyTorch's CPU builds where the package needs it, and then carries on. It installs only
Pixeltable's own optional packages: a project's own Python functions bring their own Python environment.

Run `npx pxt` in a project that depends on the SDK. Anywhere else, it runs npm's `pxt` package, which is
Microsoft MakeCode's CLI.

Bun and Deno run the SDK as Node does: `bun main.ts`, or `deno run --allow-all main.ts`. Where the
`pixeltable/register` hook lets Node import `.tsx` files, they import them themselves. `pxt schema` still
evaluates a schema file with Node.js.

## Development

The package ships JavaScript and type declarations in `dist/`, which `npm run build` makes: it generates the function
wrappers into `src/generated/`, which takes Python with this repository's `pixeltable` importable, then compiles
`src/` with `tsc`. Nothing it writes is checked in.

```bash
npm run build        # generate the wrappers, then compile src/ to dist/
npm run typecheck    # type-check src/, test/types.ts and examples/
npm test             # every test, the proxy tests included
npm run generate     # the wrappers alone, which typecheck needs
```

`test/proxy.test.ts` starts a local proxy with `pxt localproxy start`, creates the tables of `test/proxy/app.tsx` in it
with `pxt schema update`, reads and writes them, and deletes the proxy, so that a change on the Python side that breaks
the SDK fails it. It needs the build, which `test/proxy/app.tsx` imports as `pixeltable`, and `pxt` on PATH with
the serve extra. The other tests run from the sources.

`test/types.ts` is never run: each `@ts-expect-error` in it must catch a schema mistake at compile time.
`examples/films/` is a project to apply with `pxt schema update app.tsx <target>`; its `file:` dependency on this
package takes the built `dist/`. `tests/test_typescript_models.py` checks that every built-in function still has a
wrapper form, and that `src/rpc.ts` speaks this Pixeltable's protocol version.

The `typescript` legs of `.github/workflows/pytest.yml` (on Node 22.19 and 24) run on every pull request and in the
merge queue, since a change on the Python side can break the SDK. They build the package and run `npm test`, then pack
it and run `test/smoke/smoke.mjs` from the packed package under Node, and under Bun and Deno on one leg.

`typescript-sdk-installer.yml` runs `npx pxt install` and `npx pxt` from the packed package when the installer changes.

`make release` publishes the package to npm after it publishes Pixeltable to PyPI, at the same version, with a script
in the admin repository. A pre-release, such as `0.4.0-pre.1`, is not published to npm.

## Not in the prototype

A streaming cursor, which needs a protocol change; similarity searches by audio, video or document, whose Python
form keeps a local file path; out-of-band uploads of large media; `json.listIterator()`, whose output columns depend
on its arguments; and the named arguments of `string.format()`. The client speaks /rpc protocol version 12 and must
match the daemon's exactly.

