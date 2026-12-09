#!/usr/bin/env node
// `npx pxt`: the Pixeltable CLI, from the environment that its first run sets up
import { main } from '../dist/installer.js';

await main(process.argv.slice(2));
