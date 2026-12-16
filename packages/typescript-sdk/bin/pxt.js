#!/usr/bin/env node
// `npx pxt`: the Pixeltable CLI, which `npx pxt install` installs
import { main } from '../dist/installer.js';

await main(process.argv.slice(2));
