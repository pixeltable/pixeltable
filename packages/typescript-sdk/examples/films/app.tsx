import * as pxt from '@pixeltable/sdk';
import { huggingface, image, string } from '@pixeltable/sdk/functions';

export const TableModel = pxt.modelBase();

// CLIP embeds text and images in one space, so it indexes both titles and posters, and either index takes a string,
// an image or a vector to search by; the daemon runs the model
export const CLIP_MODEL = 'openai/clip-vit-base-patch32';
const clip = huggingface.clip.using({ modelId: CLIP_MODEL });

export class Films extends TableModel('films', { comment: 'Films and their box office, defined in TypeScript' }) {
  title = pxt.string();
  year = pxt.int();
  budget = pxt.float().orNull().comment('production budget, in USD millions');
  revenue = pxt.float().orNull().comment('worldwide gross, in USD millions');
  poster = pxt.image().orNull().comment('inserted from a URL, a local file or bytes');

  // each computed column builds on the columns above it
  title_upper = this.title.upper();
  title_len = this.title_upper.len();
  profit = this.revenue.sub(this.budget);
  margin = this.profit.div(this.budget);
  is_hit = this.margin.gt(1);
  decade = this.year.floorDiv(10).mul(10);
  is_recent_hit = this.year.gte(2010).and(this.is_hit);
  label = string.format('{0} ({1})', this.title, this.year);
  poster_width = this.poster.width;
  thumbnail = this.poster.resize([64, 64]);

  indexes() {
    return [
      pxt.btreeIndex(this.year),
      pxt.embeddingIndex(this.title, { embedding: clip }),
      pxt.embeddingIndex(this.poster, { embedding: clip }),
    ];
  }
}

const films = Films.cols();

// a filtered view: its rows are the films since 1990, and its class body builds on their columns
export class RecentFilms extends TableModel('recent_films', { base: Films.where(films.year.gte(1990)) }) {
  roi_pct = this.margin.mul(100).round({ digits: 1 });
}

// an iterator view: one row per 80x80 tile of each poster
export class PosterTiles extends TableModel('poster_tiles', {
  base: Films,
  iterator: image.tileIterator(films.poster, [80, 80]),
}) {
  tile_width = this.tile.width;
}

export type Film = pxt.Row<Films>;
export type NewFilm = pxt.Insert<Films>;
