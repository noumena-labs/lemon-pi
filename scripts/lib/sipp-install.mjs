import { cp, copyFile, mkdir, mkdtemp, readFile, rename, rm } from 'node:fs/promises';
import path from 'node:path';
import { root, exists } from './env.mjs';
import { packageDirectories, verifyVendor } from '../../src/runtime/vendor.js';

/**
 * npm may retain a local dependency when its version is unchanged, so the installed copy records the
 * manifest of the vendored build it came from. Every import writes a new manifest.
 */
export async function ensureSippInstalled(base = root) {
  const vendor = path.join(base, 'vendor/sipp');
  const vendorManifest = await verifyVendor(vendor);
  const directories = packageDirectories(vendorManifest);
  const scope = path.join(base, 'node_modules/@sipphq');
  const manifest = path.join(vendor, 'manifest.json'), installedManifest = path.join(scope, 'pi-warp-sipp-manifest.json');
  if (await exists(installedManifest) && await readFile(installedManifest, 'utf8') === await readFile(manifest, 'utf8')) { await verifyVendor(vendor, scope); return false; }
  await mkdir(scope, { recursive: true });
  const staging = await mkdtemp(path.join(scope, '.pi-warp-install-'));
  const moved = [], installed = [];
  let keepBackup = false;
  try {
    for (const name of directories) await cp(path.join(vendor, name), path.join(staging, name), { recursive: true });
    await verifyVendor(vendor, staging);
    for (const name of directories) {
      const target = path.join(scope, name);
      if (await exists(target)) { await rename(target, path.join(staging, name + '-previous')); moved.push(name); }
      await rename(path.join(staging, name), target); installed.push(name);
    }
    await verifyVendor(vendor, scope);
    await copyFile(manifest, installedManifest);
    console.log('Installed copies of the repository-vendored Sipp build.');
    return true;
  } catch (error) {
    try {
      for (const name of installed) await rename(path.join(scope, name), path.join(staging, name));
      for (const name of moved) await rename(path.join(staging, name + '-previous'), path.join(scope, name));
    } catch { keepBackup = true; throw new Error(`Install rollback failed; previous packages preserved at ${staging}`, { cause: error }); }
    throw error;
  } finally {
    if (path.dirname(staging) !== scope || !path.basename(staging).startsWith('.pi-warp-install-')) throw new Error('Unsafe install cleanup');
    if (!keepBackup) await rm(staging, { recursive: true, force: true });
  }
}
