/**
 * What `pxt schema` runs to read a TypeScript schema file: Node imports the file and prints each exported model as
 * data, which the Python CLI turns into TableModel classes.
 */

import { pathToFileURL } from 'node:url';

import { EXPORT_VERSION, modelSpec, type ModelExport } from './codec.ts';
import { PixeltableError } from './errors.ts';
import { isModelClass, unexportedTables } from './model.ts';
import { hookTsx } from './register.ts';
import { freezeCatalog } from './rpc.ts';

/** Every model class the file at appFile exports, as data for `pxt schema`. */
export async function exportModels(appFile: string): Promise<ModelExport> {
  hookTsx();
  // a schema file only defines tables, as an app.py does under Catalog.freeze(): the daemon refuses its writes
  freezeCatalog();
  const module = (await import(pathToFileURL(appFile).href)) as Record<string, unknown>;
  const missing = unexportedTables(Object.values(module));
  if (missing.length > 0) {
    const names = missing.map((name) => `'${name}'`).join(', ');
    throw new PixeltableError(
      'INVALID_SCHEMA',
      `${appFile}: the model base defines ${missing.length === 1 ? 'table' : 'tables'} ${names}, but the file exports no ` +
        'class for it, and pxt schema reads only exported models. Export the class, or delete it and its ' +
        'TableModel() call to take the table out of the schema.',
    );
  }
  const models = Object.values(module).filter(isModelClass);
  return { v: EXPORT_VERSION, models: models.map(modelSpec) };
}
