import path from 'node:path';
import { getAgentDir, type ExtensionAPI } from '@earendil-works/pi-coding-agent';
import { hostPiProblem } from '../src/pi-version.js';

export default async function warp(pi: ExtensionAPI): Promise<void> {
  // Check Pi before loading the rest of lemon-pi, which relies on APIs an older Pi lacks.
  const problem = hostPiProblem(pi);
  if (problem) throw new Error(problem);
  const { readCatalog, parseCatalog } = await import('../src/provider/catalog.js');
  const { registerWarpCatalog } = await import('../src/provider/management.js');
  const filename = path.join(getAgentDir(), 'extensions', 'warp.json');
  let catalog, error;
  try { catalog = await readCatalog(filename); }
  catch (cause) {
    error = 'Warp configuration ' + filename + ': ' + String(cause);
    catalog = await parseCatalog({ version: 2, models: [] }, filename);
  }
  registerWarpCatalog(pi, filename, catalog, error);
}
