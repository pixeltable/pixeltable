#!/usr/bin/env node
// `npx pxt-install`: installs the Pixeltable CLI into this package's folder
import { installMain } from '../dist/installer.js';

await installMain();
