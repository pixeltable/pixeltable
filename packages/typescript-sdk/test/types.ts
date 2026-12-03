// Compile-time checks only: `tsc -p .` must report no errors, and each @ts-expect-error must catch one. Never run.

import { openai, string } from '../src/generated/functions/index.ts';
import * as pxt from '../src/index.ts';
import { Films, type Film, type NewFilm, type PosterTiles, type RecentFilms } from '../examples/films/app.tsx';

type Equals<A, B> = (<X>() => X extends A ? 1 : 2) extends <X>() => X extends B ? 1 : 2 ? true : false;
function assertType<T extends true>(): T | void {}

// row types derive from the class
assertType<Equals<Film['title'], string>>();
assertType<Equals<Film['budget'], number | null>>();
assertType<Equals<Film['title_len'], number>>();
assertType<Equals<Film['profit'], number | null>>();
assertType<Equals<Film['is_hit'], boolean>>();
assertType<Equals<Film['label'], string>>();
assertType<Equals<Film['poster'], pxt.MediaRef | null>>();
assertType<Equals<Film['poster_width'], number | null>>();

// a media column takes a URL, a local path, bytes or a file
const withPoster: NewFilm = { title: 'Arrival', year: 2016, poster: 'posters/arrival.jpg' };
const withBytes: NewFilm = { title: 'Arrival', year: 2016, poster: new Uint8Array(4) };
// @ts-expect-error: a number is not media
const badPoster: NewFilm = { title: 'Arrival', year: 2016, poster: 42 };

// expression types follow Python's result types
assertType<Equals<Films['title_len'], pxt.IntExpr<false>>>();
assertType<Equals<Films['profit'], pxt.FloatExpr<true>>>();
assertType<Equals<Films['decade'], pxt.IntExpr<false>>>();

const newFilm: NewFilm = { title: 'Arrival', year: 2016 };
const withBudget: NewFilm = { title: 'Arrival', year: 2016, budget: 47, revenue: null };

// @ts-expect-error: a required column is missing
const missingYear: NewFilm = { title: 'Arrival' };

// @ts-expect-error: a computed column cannot be inserted
const computed: NewFilm = { title: 'Arrival', year: 2016, title_upper: 'ARRIVAL' };

declare const film: Film;
// @ts-expect-error: a nullable column can be null
const budget: number = film.budget;

const CheckModel = pxt.modelBase();

export class Checks extends CheckModel('checks') {
  n = pxt.int().orNull();
  s = pxt.string();

  plus_int = this.n.add(1);
  plus_float = this.n.add(0.5);
  ratio = this.s.len().div(2);
  squared = this.s.len().pow(2);
  root = this.s.len().pow(0.5);
  as_text = this.n.cast(pxt.string().orNull());
  either = this.n.isNull().or(this.s.eq('x'));

  // @ts-expect-error: a typo in a column name
  typo = this.ss.upper();

  // @ts-expect-error: a reference to a column declared further down
  forward = this.later.upper();

  // @ts-expect-error: a string operand to an arithmetic operator
  bad_operand = this.n.add('1');

  // @ts-expect-error: upper() is a string method
  bad_method = this.n.upper();

  // @ts-expect-error: comparing a string with a number
  bad_comparison = this.s.gt(3);

  later = pxt.string();
}

assertType<Equals<Checks['plus_int'], pxt.IntExpr<true>>>();
assertType<Equals<Checks['plus_float'], pxt.FloatExpr<true>>>();
assertType<Equals<Checks['ratio'], pxt.FloatExpr<false>>>();
assertType<Equals<Checks['squared'], pxt.IntExpr<false>>>();
assertType<Equals<Checks['root'], pxt.FloatExpr<false>>>();
assertType<Equals<Checks['as_text'], pxt.StringExpr<true>>>();
assertType<Equals<Checks['either'], pxt.BoolExpr<false>>>();

// the wrappers generated from Python's signatures: positional parameters, then an options object
const FnModel = pxt.modelBase();

export class Calls extends FnModel('calls') {
  s = pxt.string();
  ns = pxt.string().orNull();
  n = pxt.int();
  f = pxt.float().orNull();
  img = pxt.image();
  clip = pxt.video();

  replaced = this.s.replace('a', 'b');
  // as in Python, an argument that can be null, for a parameter that cannot be, makes the result nullable
  replaced_by_nullable = this.s.replace(this.ns, 'b');
  on_nullable = this.ns.upper();
  option_nullable = this.s.center(10, { fillchar: this.ns });
  // a result the function declares nullable
  duration = this.clip.getDuration();
  // a Float method applies to an Int, as in Python
  root = this.n.sqrt();
  rounded = this.f.round({ digits: 1 });
  words = this.s.split({ sep: ' ' });
  width = this.img.width;
  label = string.format('{0}!', this.s);
  answer = openai.chatCompletions([{ role: 'user', content: this.s }], { model: 'gpt-4o-mini' });
  either = pxt.coalesce(this.f, 0);
  neither = pxt.coalesce(this.f, this.f);

  // @ts-expect-error: an option the function does not have
  bad_option = this.s.contains('x', { cases: false });

  // @ts-expect-error: a required argument is missing
  missing_arg = this.s.contains();

  // @ts-expect-error: an Int for a String parameter
  wrong_type = this.s.contains(this.n);

  // @ts-expect-error: a required option is missing
  missing_model = openai.chatCompletions([], {});
}

assertType<Equals<Calls['replaced'], pxt.StringExpr<false>>>();
assertType<Equals<Calls['replaced_by_nullable'], pxt.StringExpr<true>>>();
assertType<Equals<Calls['on_nullable'], pxt.StringExpr<true>>>();
assertType<Equals<Calls['option_nullable'], pxt.StringExpr<true>>>();
assertType<Equals<Calls['duration'], pxt.FloatExpr<true>>>();
assertType<Equals<Calls['root'], pxt.FloatExpr<false>>>();
assertType<Equals<Calls['rounded'], pxt.FloatExpr<true>>>();
assertType<Equals<pxt.Row<Calls>['words'], string[]>>();
assertType<Equals<Calls['width'], pxt.IntExpr<false>>>();
assertType<Equals<Calls['label'], pxt.StringExpr<false>>>();
assertType<Equals<pxt.Row<Calls>['answer']['choices'][number]['message']['content'], string | null | undefined>>();
assertType<Equals<Calls['either'], pxt.FloatExpr<false>>>();
assertType<Equals<Calls['neither'], pxt.FloatExpr<true>>>();

// an aggregate's result type follows its argument's, as Python's overloads do
declare const calls: Calls;
const total = pxt.sum(calls.n);
const longest = pxt.max(calls.s);
assertType<Equals<typeof total, pxt.IntExpr<true>>>();
assertType<Equals<typeof longest, pxt.StringExpr<true>>>();

// arrays, bytes, images of a size, and Json with a schema
const TypesModel = pxt.modelBase();

export class Typed extends TypesModel('typed') {
  id = pxt.int().primaryKey();
  emb = pxt.array('float32', [3]).orNull();
  blob = pxt.binary();
  thumb = pxt.image({ size: [32, 32], mode: 'RGB' }).orNull();
  tags = pxt.json({ name: pxt.string(), labels: [pxt.string()], score: pxt.float().orNull() });
}

assertType<Equals<pxt.Row<Typed>['emb'], pxt.NDArray | null>>();
assertType<Equals<pxt.Row<Typed>['blob'], Uint8Array>>();
assertType<Equals<pxt.Row<Typed>['tags'], { name: string; labels: string[]; score: number | null }>>();
const typedRow: pxt.Insert<Typed> = {
  id: 2n ** 60n,
  emb: [1, 2, 3],
  blob: new Uint8Array(1),
  tags: { name: 'a', labels: [], score: null },
};
// @ts-expect-error: a Json field has the type its schema gives it
const badTags: pxt.Insert<Typed> = { id: 1, blob: new Uint8Array(1), tags: { name: 1, labels: [], score: null } };

// writes and queries on a bound model's table are typed by its class
async function writes(): Promise<void> {
  const t = Films.table();
  await t.update({ budget: t.budget.mul(1.1) }, t.year.lt(2000));
  // @ts-expect-error: a typo in a column name
  await t.update({ budgte: 1 });
  const labels = await t.compute([{ title: 'Heat', year: 1995 }], { outputs: ['label'] });
  assertType<Equals<typeof labels, pxt.Computed<{ label: string }>[]>>();
  // @ts-expect-error: compute() outputs are columns of the table
  await t.compute([{ title: 'Heat', year: 1995 }], { outputs: ['lable'] });
  const first = await t.head(2);
  assertType<Equals<typeof first, Film[]>>();
  for await (const row of t.sample({ n: 2 }).cursor()) {
    assertType<Equals<typeof row, Film>>();
  }
}

// a view's rows hold its base's columns, its iterator's outputs and its own; none of them is inserted
assertType<Equals<pxt.Row<RecentFilms>['roi_pct'], number | null>>();
assertType<Equals<pxt.Row<RecentFilms>['title'], string>>();
assertType<Equals<pxt.Row<PosterTiles>['tile'], pxt.MediaRef>>();
assertType<Equals<pxt.Row<PosterTiles>['tile_width'], number>>();
assertType<Equals<keyof pxt.Insert<RecentFilms>, never>>();

// a bound model's table is typed by the class
async function boundModel(): Promise<void> {
  const t = Films.table();
  await t.insert([{ title: 'Arrival', year: 2016 }]);
  // @ts-expect-error: a required column is missing
  await t.insert([{ title: 'Arrival' }]);

  const all = await t.collect();
  assertType<Equals<typeof all, Film[]>>();

  const selected = await t.where(t.is_hit).select({ title: t.title, roi: t.margin.mul(100) }).collect();
  assertType<Equals<typeof selected, { title: string; roi: number | null }[]>>();

  // @ts-expect-error: a filter must be a boolean expression
  t.where(t.year);

  // @ts-expect-error: a typo in a column name
  t.where(t.is_hitt);

  const like = t.title.similarity({ string: 'aliens' });
  assertType<Equals<typeof like, pxt.FloatExpr<false>>>();
  // @ts-expect-error: similarity() searches a string or image column
  t.year.similarity({ string: 'aliens' });
}

// a table opened by path has its columns as properties, typed only at run time, as in Python
async function byPath(): Promise<void> {
  const t = await pxt.getTable('pxt://local:tsdemo/films');
  const rows = await t.where(t.year.gt(2000)).select(t.title, t.margin).collect();
  assertType<Equals<typeof rows, Record<string, unknown>[]>>();
  const n: number = await t.count();
}

export { newFilm, withBudget, missingYear, computed, budget, withPoster, withBytes, badPoster, boundModel, byPath, total, longest, typedRow, badTags, writes };
