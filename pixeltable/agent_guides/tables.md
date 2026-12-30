# Tables

Declaring tables, writing rows, and changing a table's schema.

## Declaring a table

An application declares its tables as `TableModel` classes in `app.py`; `pxt schema update app.py TARGET` creates
them under the catalog directory `TARGET`.

```python
import pixeltable as pxt
import pixeltable.functions as pxtf

TableModel = pxt.model_base()


class Docs(TableModel, name='docs'):
    id = pxt.Column(value=pxtf.uuid.uuid7(), primary_key=True)
    title: pxt.String
    body: pxt.String | None
    tags: pxt.Json[list[str]]
    cover: pxt.Image | None
    title_upper = pxtf.string.upper(title)
    thumbnail = pxt.Column(value=cover.resize((64, 64)), stored=False)
```

- `name=` in the class statement is the table name without a directory, such as `name='docs'`.
- An annotation declares an input column; an assignment declares a computed column.
- `pxt.String` declares a non-nullable column: an insert that omits it fails with `Missing required column(s)`, and
  an explicit null fails with `expected non-None value`.
- `pxt.String | None` declares a nullable column.
- `pxt.Column()` takes what an annotation cannot express: `primary_key=True`, `stored=False` (computed when a query
  reads it, never stored), `media_validation='on_read'` (the default is `'on_write'`), `destination=` (where media
  files go), `comment=` and `custom_metadata=`.
- An annotation does not set the type of a `pxt.Column()`: `id: pxt.Int = pxt.Column(primary_key=True)` raises
  `` defines neither `type` nor `value` ``; write `id = pxt.Column(type=pxt.Int, primary_key=True)`.
- Types: `String`, `Int`, `Float`, `Bool`, `Timestamp`, `Date`, `UUID`, `Binary`, `Json`, `Array[(3, 4), pxt.Float]`,
  `Image`, `Video`, `Audio`, `Document`.
- A type is written without parentheses: `pxt.Image`, not `pxt.Image()`.
- `pxt.Json[...]` takes a TypedDict, a Pydantic model or `list[...]`; paths into the column, such as `tags[0]`, are
  typed (`pxt guide json`).
- In a script, `TableModel.bind_all('my_app')` binds each class to its table in `my_app`; then `Docs.insert(...)` and
  `Docs.select(...)` work.
- `bind_all()` binds existing tables and creates no table: `pxt schema update app.py my_app` creates them.
- To try the models in a scratch directory, run `pxt schema update app.py my_app_test`, then
  `bind_all('my_app_test')`.
- A model binds to one directory per process: after `bind_all('my_app')`, `bind_all('my_app_test')` raises
  `already bound`, and `pxt.get_table('my_app_test/docs')` opens the table in the other directory.
- Before `bind_all()`, a method that reads or writes rows, such as `Docs.insert()`, raises
  `` `Docs` is not bound to a table ``.
- A service started by `pxt service update` binds its models itself (`pxt guide serving`).
- `pxt.get_table('my_app/docs')` returns the same table as a `Table`.

## Primary keys

- A primary key is declared when the table is created.
- `pxt schema update` refuses a model that adds a primary key to an existing table:
  `Cannot add primary key column ... after table creation`.
- To add a primary key to an existing table `t`, create a new table from its rows, such as
  `pxt.create_table('my_project/keyed', source=t.select(t.id, t.title), primary_key='id')`.
- `batch_update()`, `pxt get`, `pxt errors`, `add_update_route()` and `add_delete_route()` require a primary key.
- Inserting a row whose key already exists fails with `CONSTRAINT_VIOLATION` (`Duplicate primary key value`).

## Writing rows

```python
pxt.create_dir('my_project', if_exists='ignore')
docs = pxt.create_table(
    'my_project/docs', {'id': pxt.Int, 'title': pxt.String, 'body': pxt.String | None}, primary_key='id'
)
docs.add_computed_column(title_upper=pxtf.string.upper(docs.title))

status = docs.insert([{'id': 1, 'title': 'a'}, {'id': 2, 'title': 'b', 'body': 'text'}], return_rows=True)
docs.insert(id=3, title='c')
docs.insert([{'id': 3, 'title': 'c2'}, {'id': 5, 'title': 'e'}], if_exists='ignore')
docs.update({'body': 'reviewed'}, where=docs.id == 1)
docs.batch_update([{'id': 2, 'title': 'b2'}, {'id': 4, 'title': 'd'}], if_not_exists='insert')
docs.delete(where=docs.id == 3)
```

- The schema of `create_table()` maps each column name to a type, an expression, or a dict with a `type` or `value`
  key; `pxt.Column()` applies only in a `TableModel` class.
- `create_dir()`, `create_table()`, `create_view()` and `create_snapshot()` take `if_exists=`: `'ignore'` returns the
  existing object without comparing its schema, and `'replace'` drops it and creates a new one.
- `insert()` takes a list of dicts, one row as keyword arguments, a file path or URL, or a query.
- To insert the rows of a `ResultSet` from `collect()`, pass `list(result_set)`.
- For a file path or URL, `source_format=` is `'csv'`, `'excel'`, `'parquet'` or `'json'`.
- When `source_format=` is omitted or `None`, Pixeltable infers the format from the extension of the file name (the last component of a path or URL), after removing one trailing compression suffix (`.gz`, `.bz2`, `.xz`, `.zst`, or `.zip`). A directory name is not an extension.
- For a file path or URL, `schema_overrides=` sets column types.
- JSON imports recognize `.jsonl` from the filename, including when a URL has a query string or fragment.
- `insert()` refuses a row with a key that is not a column name (`Unknown column name`); add the column first.
- `insert()` refuses a value for a computed column, such as a primary key declared with `value=uuid7()`: leave the
  column out, and read its values with `return_rows=True`.
- Known issue (PXT-1749): an insert from a query leaves the computed columns of the new rows null.
- `if_exists='ignore'` skips each row whose primary key is already in the table and computes nothing for it.
- `status.row_count_stats.skipped_rows` counts the skipped rows.
- With `if_exists='ignore'`, a batch that repeats a new key inserts only the first of those rows.
- With `if_exists='ignore'`, concurrent inserts of the same key store one row.
- The default, `if_exists='error'`, fails the insert.
- `return_rows=True` returns the inserted rows, computed columns included, in `status.rows`.
- If the expression of a computed column raises, the whole insert fails and stores nothing.
- With `on_error='ignore'` the row is stored, the failed cell is null, and `col.errortype` and `col.errormsg` record
  the error.
- `update()` and `batch_update()` recompute the computed columns that depend on the updated columns, in the table and
  in its views.
- `batch_update()` matches rows by primary key.
- `batch_update(if_not_exists='insert')` inserts the rows with unknown keys; `'ignore'` skips them.
- `update()` and `batch_update()` take a media value in the same forms as `insert()`: a local path (`str` or
  `pathlib.Path`), a URL, a `PIL.Image.Image`, or the bytes of an image.
- With `media_validation='on_write'` (the default), `update()` and `batch_update()` fail on an invalid media file and
  change no row.
- With `'on_read'`, an invalid media file is an error only in the computed columns that read it. `update()` stores the
  error; `batch_update()` fails if it recomputes such a column, even when the batch doesn't set the media column.
- `update()` and `batch_update()` fail on a media URL that can't be downloaded, and change no row.
- If the expression of a computed column raises, `batch_update()` fails and applies none of the rows; `update()` stores
  the error, as an insert with `on_error='ignore'` does.
- If a view's computed column raises, `insert()`, `update()` and `batch_update()` on the base table succeed, and the
  view stores the error.
- Known issue (PXT-1720): on a table in a `pxt://` database, `update()` doesn't upload a local file; pass a URL or
  use `batch_update()`.
- Each row inserted by `batch_update()` needs every non-nullable input column; a missing one raises
  `Missing required column(s)`, and `batch_update()` applies none of the rows.
- `batch_update()` recomputes the dependent computed columns of every matched row, even when the new values equal the
  old ones; a column that calls a paid model runs again.
- `delete()` without `where` deletes every row.
- The `where` of `update()`, `delete()` and `recompute_columns()` must run in SQL: a comparison with a Json path, a
  media property such as `img.width`, or a `@pxt.udf` call fails with `Filter not expressible in SQL`.
- For such a condition on a table with a single primary key column, such as `id`, collect the keys of the matching
  rows, as in `keys = t.where(t.img.width > 100).select(t.id).collect()['id']`, then pass `where=t.id.isin(keys)`.
- On a table with a composite primary key, such as `(sku, region)`, collect the keys of the matching rows, as in
  `rows = t.where(t.img.width > 100).select(t.sku, t.region).collect()`, then combine one condition per row with `|`:
  `where=functools.reduce(operator.or_, [(t.sku == r['sku']) & (t.region == r['region']) for r in rows])`. If `rows`
  is empty, skip the call: `functools.reduce()` raises `TypeError` on an empty list.
- Known issue (PXT-1889): building that condition with `|` takes time quadratic in the number of rows. Split more than
  a few thousand rows over several calls.
- On a table without a primary key, add a computed column with the condition, as in
  `t.add_computed_column(wide=t.img.width > 100)`, then pass `where=t.wide == True`.
- Known issue (PXT-1760): an insert or an update that changes 0 rows still creates a table version; a delete that
  matches no row does not.
- Each `insert()`, `update()`, `batch_update()` and `delete()` is atomic.
- Writes to one table run one at a time.
- `status.num_rows` counts the changed rows.
- For a compare-and-set, put the expected current value in the `where` of `update()` and check `status.num_rows`.

## Computed columns

- An insert computes the computed columns of the new rows in the same operation.
- An update recomputes, in the same operation, the computed columns that depend on the changed columns.
- Adding a computed column computes it for every existing row.
- If the expression raises for an existing row, `add_computed_column()` fails and adds nothing; with
  `on_error='ignore'` it adds the column, the failed cells are null, and `col.errortype` and `col.errormsg` record the
  errors.
- `pxt schema update` fails if the expression of a new computed column raises for an existing row.
- A computed column cannot reference `col.errortype` or `col.errormsg`; a query reads them, as in
  `t.where(t.img.errortype != None)`.
- A computed column that references no column, such as `uuid7()`, gets its value at insert; updates never recompute
  it.
- `recompute_columns('summary', errors_only=True)` recomputes the failed cells of `summary`; `errors_only=True` takes
  one column.
- The `where=` argument of `recompute_columns()` restricts the rows.
- `recompute_columns()` also recomputes the columns that depend on the recomputed column, in the table and in its
  views.
- The CLI form is `pxt recompute PATH COLUMN`, with `--errors-only`.

## Media destinations

Pixeltable stores the files of media columns at a destination: the `destination=` of a stored computed column, or
the default destination for input or computed media.

- `destination=` applies only to stored computed columns; the files of an input column go to the default input
  destination.
- The defaults come from the first of these that sets them:
  1. `db_input_media_dest` and `db_output_media_dest` in the database entry of `pixeltable.toml`
  2. `pxt.init({'pixeltable.input_media_dest': ..., 'pixeltable.output_media_dest': ...})`
  3. the environment variables `PIXELTABLE_INPUT_MEDIA_DEST` and `PIXELTABLE_OUTPUT_MEDIA_DEST`
  4. `input_media_dest` and `output_media_dest` in the `[pixeltable]` section of the project's `pixeltable.toml`, or
     in `[tool.pixeltable]` of its `pyproject.toml`
  5. the same keys in the `[pixeltable]` section of `$PIXELTABLE_HOME/config.toml`
- Without a destination, a local database stores media in `$PIXELTABLE_HOME/media`, and a hosted database in its
  home bucket (`pxt guide cloud`).
- A destination is a local directory outside the project directory, or an object store URL: `s3://bucket/prefix`,
  `gs://bucket/prefix`, `wasbs://container@account.blob.core.windows.net/prefix`, or the https endpoint URL of an
  R2, B2 or Tigris bucket, such as `https://ACCOUNT.r2.cloudflarestorage.com/bucket/prefix`.
- A local directory inside the project directory is refused, because `pxt db update` uploads the project directory.
- A hosted table refuses a local directory as its `destination=`.
- S3 uses the AWS credentials of the environment, or the profile set by `s3_profile` in the `[pixeltable]` section;
  R2, B2 and Tigris use the profiles set by `r2_profile`, `b2_profile` and `tigris_profile`.
- Google Cloud Storage uses the Application Default Credentials, and Azure the account set by
  `storage_account_name` and `storage_account_key` in the `[azure]` section.

## Changing the schema

`pxt schema diff app.py TARGET` shows what `pxt schema update app.py TARGET` would change in each table:

| Change in `app.py` | Classified as | Effect of `pxt schema update` |
|---|---|---|
| A new column | additive | Added; a new computed column is computed for every existing row |
| A new expression for a computed column | additive | Existing rows keep their values; `pxt schema update` prints the `pxt recompute` command for them |
| An input column becoming nullable (`pxt.String` to `pxt.String \| None`) | additive; unsupported if a non-nullable computed column in the table or in one of its views references the column | Altered in place; the refusal lists those computed columns |
| A removed column | destructive | Applied only with `--allow-destructive`; the column's data is dropped |
| Any other change to a column: its type, `primary_key`, `stored`, `media_validation`, `destination`, `comment` or `custom_metadata` | unsupported | Refused |
| A change to the model's `base=` (adding or removing it, or its `where()` or `sample()`), `iterator=`, `has_default_idxs=`, `media_validation=`, `comment=` or `custom_metadata=` | unsupported | Refused |

A new input column on a table with rows must be nullable, as in `pxt.String | None`; a non-nullable one is refused.

To make an unsupported change to a column, declare a column with the new properties under another name, and run
`pxt schema update`. For an input column, copy the values into the new column with `update()`. Then remove the old
declaration and run `pxt schema update --allow-destructive`, which drops the old column and its data. A primary key
cannot be added this way (see Primary keys above). On a table with rows, the new input column stays nullable.

To make an unsupported change to the model itself, or to keep a changed input column non-nullable, give the model a
new table name: `pxt schema update` creates a new table or view. Copy the rows of the old table into the new one with
`insert()`, as in `new_t.insert(old_t.select(...))`.

If `pxt schema update` refuses one change, it applies none of the changes of that `pxt.model_base()`; in an app file
with several bases, the bases before it stay updated. Each table changes in its own transaction: an error while
applying leaves the earlier tables changed, and running the command again applies the rest.

A computed column that references a non-nullable column is non-nullable unless its expression can return null, so it
blocks making that column nullable.

`pxt schema diff` and `pxt schema update` ignore a UDF return type that becomes narrower, such as `str | None` to `str`.

In a notebook, `add_column()`, `add_computed_column()`, `drop_column()`, `rename_column()`, `alter_column()` and
`alter_computed_column()` change the schema directly:

- `add_column()`, `add_columns()` and `add_computed_column()` take `if_exists='ignore'`, which keeps an existing column
  of that name unchanged, or `if_exists='replace'`, which drops it and adds the new one.
- `alter_column(col, type_=pxt.String | None)` makes a column nullable; a non-nullable computed column that references
  the column blocks the change.
- `alter_column()` refuses any other type change.
- `alter_computed_column()` recomputes the column by default; `recompute=False` keeps the old values.

## Versions

- Each change creates a new version of the table.
- `t.history()` and `pxt history PATH` list the versions.
- `t.revert()` and `pxt revert PATH --steps N` undo the last operation, or the last `N`, for every user of the table.
- A revert fails when the current version is 0 (`Cannot revert version 0`) or when a snapshot needs the current
  version (`Current version is needed for 1 snapshot: (docs_v3)`).
- `pxt.get_table('my_app/docs:3')` opens version 3, read-only.
- `pxt.create_snapshot('my_app/docs_v3', docs)` keeps the current rows as a read-only snapshot.

```bash
pxt schema diff app.py my_app
pxt schema update app.py my_app
pxt errors my_app/docs
pxt recompute my_app/docs title_upper --errors-only -f
pxt get my_app/docs 2
pxt history my_app/docs
pxt revert my_app/docs --steps 2 -n
```
