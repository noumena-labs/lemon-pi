import { fileURLToPath } from 'node:url';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import type { WarpConfiguration } from '../provider/models.js';
import { vendorTargets, verifyVendor } from './vendor.js';
export interface ReadinessCheck { name: string; ok: boolean; detail: string }
export interface VendorManifest { sourceRevision?: string; sourceDirty?: boolean; versions?: Record<string, string> }
export interface RuntimeReadiness { ready: boolean; checks: ReadinessCheck[]; manifest?: VendorManifest }
export async function packageRoot(): Promise<string> {
  let directory = path.dirname(fileURLToPath(import.meta.url));
  while (true) {
    try { if (JSON.parse(await readFile(path.join(directory, 'package.json'), 'utf8')).name === '@sipphq/pi-warp') return directory; } catch { /* Walk to package root. */ }
    const parent = path.dirname(directory); if (parent === directory) throw new Error('Cannot locate pi-warp package root'); directory = parent;
  }
}
/** Static checks only: they do not prove the GPU can load or run the artifact. */
export async function inspectNativeReadiness(configuration?: WarpConfiguration): Promise<RuntimeReadiness> {
  const checks: ReadinessCheck[] = [];
  const check = async (name: string, action: () => Promise<string>) => {
    try { checks.push({ name, ok: true, detail: await action() }); }
    catch (error) { checks.push({ name, ok: false, detail: error instanceof Error ? error.message : String(error) }); }
  };
  const root = await packageRoot();
  let manifest: VendorManifest | undefined;
  await check('Vendored Sipp', async () => { manifest = await verifyVendor(path.join(root, 'vendor/sipp')) as VendorManifest; return 'Complete build'; });
  await check('Installed Sipp', async () => {
    const entry = fileURLToPath(import.meta.resolve('@sipphq/sipp-server'));
    await verifyVendor(path.join(root, 'vendor/sipp'), path.dirname(path.dirname(entry)));
    return 'Installed copy matches the vendored build';
  });
  await check('Platform', async () => {
    const backend = configuration?.backend;
    const required = backend === 'metal' && process.platform === 'darwin' && process.arch === 'arm64' ? 'sipp-server-darwin-arm64'
      : backend === 'cuda' && process.platform === 'win32' && process.arch === 'x64' ? 'sipp-server-win32-x64-msvc'
        : backend === 'cuda' && process.platform === 'linux' && process.arch === 'x64' ? 'sipp-server-linux-x64-gnu' : undefined;
    if (required && manifest && vendorTargets(manifest).includes(required)) return `${process.platform} ${process.arch} / ${backend} target`;
    throw new Error(`No vendored Warp runtime for ${process.platform} ${process.arch} and ${backend ?? 'unconfigured backend'}`);
  });
  await check('Model file', async () => {
    if (!configuration) throw new Error('No Warp model selected; pick or add one with /warp models, or download one with /warp hub');
    const info = await stat(configuration.artifactPath).catch(() => undefined);
    if (!info?.isFile()) throw new Error(`Model file not found: ${configuration.artifactPath}`);
    return configuration.artifactPath;
  });
  return { ready: checks.every(check => check.ok), checks, ...(manifest ? { manifest } : {}) };
}
