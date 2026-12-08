/**
 * Lets Node import .tsx files the way it imports .ts files, with their types stripped; a schema file holds no JSX.
 * `node --import @pixeltable/sdk/register main.ts` runs a program that imports `app.tsx`. Bun and Deno import .tsx
 * files themselves, so there this does nothing.
 */

import { readFileSync } from 'node:fs';
// a namespace import, since a named import of a function that Bun's or Deno's node:module lacks fails to link
import * as nodeModule from 'node:module';
import { fileURLToPath } from 'node:url';

let hooked = false;

export function hookTsx(): void {
  if (hooked || process.versions['bun'] !== undefined || process.versions['deno'] !== undefined) {
    return;
  }
  hooked = true;
  nodeModule.registerHooks({
    load(url, context, nextLoad) {
      if (url.startsWith('file:') && url.endsWith('.tsx')) {
        const source = readFileSync(fileURLToPath(url), 'utf8');
        return { format: 'module', source: nodeModule.stripTypeScriptTypes(source), shortCircuit: true };
      }
      return nextLoad(url, context);
    },
  });
}

hookTsx();
