import path from 'node:path';
import { getAgentDir, type ExtensionAPI } from '@earendil-works/pi-coding-agent';
import { readCatalog, parseCatalog } from '../src/provider/catalog.js';
import { registerWarpCatalog } from '../src/provider/management.js';

export default async function warp(pi: ExtensionAPI): Promise<void> {
  const filename = path.join(getAgentDir(), 'extensions', 'warp.json');
  let catalog, error;
  try { catalog = await readCatalog(filename); }
  catch (cause) {
    error = 'Warp configuration ' + filename + ': ' + String(cause);
    catalog = await parseCatalog({ version: 2, models: [] }, filename);
  }
  registerWarpCatalog(pi, filename, catalog, error);
}
