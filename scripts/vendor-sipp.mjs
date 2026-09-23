import { cp, mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { root, runNode, exists } from './environment.mjs';
import { packageDirectories, verifyVendor } from '../src/runtime/vendor.js';

export const sippSource = path.resolve(root, '../Sipp-Internal');
export async function vendorSipp({ stage = true, inPlace = false, source = sippSource } = {}) {
const staging = path.join(source, '.build/artifacts/npm');
const destination = path.join(root, 'vendor/sipp');
// The upstream script replaces only its sipp-server staging directories here.
if (!staging.startsWith(source + path.sep)) throw new Error('Invalid upstream staging path');
if (stage && await runNode([path.join(source, 'lib/node/scripts/stage-package.mjs')], { cwd: source, env: { ...process.env, SIPP_NODE_PACKAGE_NAME: '@sipphq/sipp-server' } })) throw new Error('Sipp packaging failed; existing vendor preserved');
for (const required of ['sipp-server/package.json', 'sipp-server-win32-x64-msvc/package.json', 'sipp-server-win32-x64-msvc/native/sipp_node_cuda.win32-x64-msvc.node']) {
  if (!await exists(path.join(staging, required))) throw new Error(`Staged Sipp CUDA build is incomplete: missing ${path.join(staging, required)}. Sipp's Node build clears earlier backends, so build CUDA last: run "cargo xtask build node --backend cuda" in ${source}, then "npm run vendor:sipp" here. Or rerun setup and answer No to keep the vendored build.`);
}
await mkdir(path.join(root, 'vendor'), { recursive: true });
const temporary = await mkdtemp(path.join(root, 'vendor/.sipp-staging-'));
const backup = temporary + '-previous';
let keepBackup = false;
try {
  for (const directory of packageDirectories) await cp(path.join(staging, directory), path.join(temporary, directory), { recursive: true });
  const filename = path.join(temporary, 'sipp-server/package.json');
  const wrapper = JSON.parse(await readFile(filename, 'utf8'));
  delete wrapper.optionalDependencies;
  wrapper.dependencies = { '@sipphq/sipp-server-win32-x64-msvc': 'file:../sipp-server-win32-x64-msvc' };
  await writeFile(filename, JSON.stringify(wrapper, null, 2) + '\n');
  const git = (...args) => execFileSync('git', ['-c', `safe.directory=${source.replaceAll('\\', '/')}`, '-C', source, ...args], { encoding: 'utf8' }).trim();
  const versions = {};
  for (const directory of packageDirectories) versions[directory] = JSON.parse(await readFile(path.join(temporary, directory, 'package.json'), 'utf8')).version;
  await writeFile(path.join(temporary, 'manifest.json'), JSON.stringify({ schema: 1, sourceRevision: git('rev-parse', 'HEAD'), sourceDirty: Boolean(git('status', '--porcelain')), sourceStateRecordedAt: new Date().toISOString(), importMode: stage ? 'restaged' : 'existing-staged-packages', provenanceNote: 'Source checkout state recorded at import; not proof of binary build revision.', platform: 'win32-x64-msvc', backend: 'cuda', versions }, null, 2) + '\n');
  await verifyVendor(temporary);
  const previous = await exists(destination);
  if (inPlace && previous) {
    // Windows file watchers can deny renaming a package directory even when its files remain
    // writable. Keep a complete rollback copy until the in-place replacement validates.
    await cp(destination, backup, { recursive: true });
    keepBackup = true;
    try {
      for (const directory of packageDirectories) await cp(path.join(temporary, directory), path.join(destination, directory), { recursive: true, force: true });
      await cp(path.join(temporary, 'manifest.json'), path.join(destination, 'manifest.json'), { force: true });
      await verifyVendor(destination);
    } catch (error) {
      try { await cp(backup, destination, { recursive: true, force: true }); keepBackup = false; }
      catch { throw new Error(`In-place replacement failed; previous build preserved at ${backup}`, { cause: error }); }
      throw error;
    }
  } else {
    if (previous) await rename(destination, backup);
    try { await rename(temporary, destination); }
    catch (error) {
      if (previous) try { await rename(backup, destination); } catch { keepBackup = true; throw new Error(`Replacement failed; previous build preserved at ${backup}`, { cause: error }); }
      throw error;
    }
  }
  const lockPath = path.join(root, 'package-lock.json');
  const lock = JSON.parse(await readFile(lockPath, 'utf8'));
  for (const name of packageDirectories) {
    const metadata = JSON.parse(await readFile(path.join(destination, name, 'package.json'), 'utf8'));
    lock.packages[`node_modules/@sipphq/${name}`] = { version: metadata.version, resolved: `file:vendor/sipp/${name}`, inBundle: true, license: metadata.license, ...(metadata.dependencies ? { dependencies: metadata.dependencies } : {}), ...(metadata.os ? { os: metadata.os, cpu: metadata.cpu } : {}) };
  }
  await writeFile(lockPath + '.tmp', JSON.stringify(lock, null, 2) + '\n');
  await rename(lockPath + '.tmp', lockPath);
  keepBackup = false;
  console.log('Vendored Sipp validated and replaced. Next setup/dev refreshes installed copies. No compilation, commit or push performed.');
} finally {
  for (const target of [temporary, backup]) {
    if (target === backup && keepBackup) continue;
    if (path.dirname(target) !== path.join(root, 'vendor') || !path.basename(target).startsWith('.sipp-staging-')) throw new Error('Unsafe staging cleanup');
    await rm(target, { recursive: true, force: true });
  }
}
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  if (process.argv.slice(2).some(arg => arg !== '--staged' && arg !== '--in-place')) throw new Error('Usage: npm run vendor:sipp -- [--staged] [--in-place]');
  await vendorSipp({ stage: !process.argv.includes('--staged'), inPlace: process.argv.includes('--in-place') });
}
