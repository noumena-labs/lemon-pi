import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import type { WarpConfiguration } from '../provider/models.js';
import { hostTarget, nativePath, vendorTargets, verifyVendor } from './vendor.js';
import { resolveRuntime } from './sipp.js';
export interface ReadinessCheck { name: string; ok: boolean; detail: string }
export interface VendorManifest { sourceRevision?: string; sourceDirty?: boolean; versions?: Record<string, string> }
export interface RuntimeReadiness { ready: boolean; checks: ReadinessCheck[]; manifest?: VendorManifest }
export const packageName = '@sipphq/lemon-pi';
export async function packageRoot(): Promise<string> {
  let directory = path.dirname(fileURLToPath(import.meta.url));
  while (true) {
    try { if (JSON.parse(await readFile(path.join(directory, 'package.json'), 'utf8')).name === packageName) return directory; } catch { /* Walk to package root. */ }
    const parent = path.dirname(directory); if (parent === directory) throw new Error('Cannot locate the lemon-pi package root'); directory = parent;
  }
}

/**
 * An install from npm: lemon-pi's `sipp/` folder carries Sipp's router and the vendored manifest it was
 * staged from, and npm installed only this machine's `@sipphq/lemon-pi-<platform>` package beside it.
 */
async function installedRuntime(): Promise<{ manifest: VendorManifest & { targets?: string[] }; detail: string }> {
  const { name, entry } = resolveRuntime();
  if (name !== 'bundled') throw new Error('This lemon-pi install has no Sipp runtime. Reinstall it: pi install npm:@sipphq/lemon-pi');
  const router = JSON.parse(await readFile(path.join(path.dirname(entry), 'package.json'), 'utf8')) as { sippManifest?: VendorManifest & { targets?: string[] } };
  if (!router.sippManifest) throw new Error('lemon-pi\'s Sipp runtime has no manifest. Reinstall it: pi install npm:@sipphq/lemon-pi');
  const host = hostTarget();
  if (!host || !vendorTargets(router.sippManifest).includes(host.name)) throw new Error(`lemon-pi has no runtime for ${process.platform} ${process.arch}`);
  const platform = `@sipphq/lemon-pi-${host.platform}`;
  let directory: string;
  try { directory = path.dirname(createRequire(entry).resolve(`${platform}/package.json`)); }
  catch { throw new Error(`${platform} is not installed; npm skips it when optional dependencies are omitted. Reinstall lemon-pi: pi install npm:@sipphq/lemon-pi`); }
  const native = path.join(directory, path.relative(host.name, nativePath(host.name)));
  if (!(await stat(native).catch(() => undefined))?.isFile()) throw new Error(`${platform} is incomplete: ${native} is missing. Reinstall lemon-pi.`);
  const { version } = JSON.parse(await readFile(path.join(directory, 'package.json'), 'utf8')) as { version: string };
  return { manifest: router.sippManifest, detail: `${platform} ${version}, Sipp ${router.sippManifest.sourceRevision?.slice(0, 12) ?? 'unknown'}` };
}
/** Static checks only: they do not prove the GPU can load or run the artifact. */
export async function inspectNativeReadiness(configuration?: WarpConfiguration): Promise<RuntimeReadiness> {
  const checks: ReadinessCheck[] = [];
  const check = async (name: string, action: () => Promise<string>) => {
    try { checks.push({ name, ok: true, detail: await action() }); }
    catch (error) { checks.push({ name, ok: false, detail: error instanceof Error ? error.message : String(error) }); }
  };
  const root = await packageRoot();
  const vendor = path.join(root, 'vendor/sipp');
  let manifest: VendorManifest | undefined;
  // A development checkout vendors every target and copies them all into node_modules; an install from npm has neither.
  if (await stat(path.join(vendor, 'manifest.json')).catch(() => undefined)) {
    await check('Vendored Sipp', async () => { manifest = await verifyVendor(vendor) as VendorManifest; return 'Complete build'; });
    await check('Installed Sipp', async () => {
      await verifyVendor(vendor, path.dirname(path.dirname(resolveRuntime().entry)));
      return 'Installed copy matches the vendored build';
    });
  } else {
    await check('Installed runtime', async () => { const installed = await installedRuntime(); manifest = installed.manifest; return installed.detail; });
  }
  await check('Platform', async () => {
    // Before any model is set up, this machine's own target is the one that matters.
    const backend = configuration?.backend ?? hostTarget()?.backend;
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
