#!/usr/bin/env node
// `npx pxt`: the Pixeltable CLI that `npx pxt-install` installed
import { pxtMain } from '../dist/installer.js';

await pxtMain(process.argv.slice(2));
