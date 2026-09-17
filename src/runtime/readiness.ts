import { fileURLToPath } from 'node:url';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import type { WarpConfiguration } from '../provider/models.js';
import { verifyVendor } from './vendor.js';
export interface ReadinessCheck { name: string; ok: boolean; detail: string }
export interface RuntimeReadiness { ready: boolean; checks: ReadinessCheck[] }
export async function packageRoot(): Promise<string> {
  let directory = path.dirname(fileURLToPath(import.meta.url));
  while (true) {
    try { if (JSON.parse(await readFile(path.join(directory, 'package.json'), 'utf8')).name === '@sipphq/pi-warp') return directory; } catch { /* Walk to package root. */ }
    const parent = path.dirname(directory); if (parent === directory) throw new Error('Cannot locate pi-warp package root'); directory = parent;
  }
}
/** Static checks only: Pi owns the model load on its first request. */
export async function inspectNativeReadiness(configuration?: WarpConfiguration): Promise<RuntimeReadiness> {
  const checks: ReadinessCheck[] = [];
  const check = async (name: string, action: () => Promise<string>) => {
    try { checks.push({ name, ok: true, detail: await action() }); }
    catch (error) { checks.push({ name, ok: false, detail: error instanceof Error ? error.message : String(error) }); }
  };
  const root = await packageRoot();
  await check('Vendored Sipp', async () => { await verifyVendor(path.join(root, 'vendor/sipp')); return 'Complete build; checksums and LFS materialization verified'; });
  await check('Installed Sipp', async () => {
    const entry = fileURLToPath(import.meta.resolve('@sipphq/sipp-server'));
    await verifyVendor(path.join(root, 'vendor/sipp'), path.dirname(path.dirname(entry)));
    return entry;
  });
  await check('Platform', async () => { if (process.platform !== 'win32' || process.arch !== 'x64') throw new Error('Vendored build requires Windows x64 and CUDA'); return 'Windows x64 / CUDA target'; });
  await check('Artifact file', async () => { if (!configuration || !(await stat(configuration.artifactPath)).isFile()) throw new Error('Run npm run setup -- --artifact <local.uma>'); return configuration.artifactPath; });
  checks.push({ name: 'Native adapter', ok: true, detail: `Tools: ${configuration?.model.capabilities.tools ? 'supported' : 'unavailable'}. Thinking: ${!configuration?.model.capabilities.thinking ? 'unavailable' : configuration.model.capabilities.thinkingSwitchable ? 'off/model-default (Pi high)' : 'model-default only (Pi high); cannot disable or grade effort'}.` });
  checks.push({ name: 'Model loading', ok: true, detail: 'Deferred to first Pi request; static checks do not prove GPU usability or artifact execution.' });
  return { ready: checks.every(check => check.ok), checks };
}
