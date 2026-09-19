import { readFile, lstat, open, stat } from 'node:fs/promises';
import path from 'node:path';

export const packageDirectories = ['sipp-server', 'sipp-server-win32-x64-msvc'];
export const nativeFile = 'sipp-server-win32-x64-msvc/native/sipp_node_cuda.win32-x64-msvc.node';
const requiredFiles = ['sipp-server/router.js', 'sipp-server/index.d.ts', 'sipp-server/router.d.ts', 'sipp-server/LICENSE', 'sipp-server/package.json',
  'sipp-server-win32-x64-msvc/LICENSE', 'sipp-server-win32-x64-msvc/package.json', nativeFile];

/**
 * A Sipp build is usable when it is complete, its native library is a real binary rather than a Git LFS
 * pointer, and both packages are the versions the manifest names. Nothing is hashed: this runs on every Pi
 * start, and the native library alone is over 150 MB.
 */
export async function verifyVendor(directory, installedRoot) {
  const manifest = JSON.parse(await readFile(path.join(directory, 'manifest.json'), 'utf8'));
  if (manifest.schema !== 1 || manifest.platform !== 'win32-x64-msvc' || manifest.backend !== 'cuda') throw new Error('Unsupported vendored Sipp manifest');
  const packages = installedRoot ?? directory;
  for (const required of requiredFiles) {
    if (!(await stat(path.join(packages, required)).catch(() => undefined))?.isFile()) throw new Error(`Incomplete Sipp build: ${required}${installedRoot ? '. Run npm run setup to refresh installed copies.' : '. Restore the vendored build or run npm run vendor:sipp.'}`);
  }
  const handle = await open(path.join(packages, nativeFile), 'r');
  try {
    const buffer = Buffer.alloc(128); await handle.read(buffer, 0, 128, 0);
    if (buffer.toString().startsWith('version https://git-lfs.github.com/spec/v1')) throw new Error('Sipp LFS object is missing. Run: git lfs pull --include="vendor/sipp/**"');
  } finally { await handle.close(); }
  for (const name of packageDirectories) {
    if ((await lstat(path.join(packages, name))).isSymbolicLink()) throw new Error(`Sipp must be installed as a copy: ${name}`);
  }
  const wrapper = JSON.parse(await readFile(path.join(packages, 'sipp-server/package.json'), 'utf8'));
  const platform = JSON.parse(await readFile(path.join(packages, 'sipp-server-win32-x64-msvc/package.json'), 'utf8'));
  if (wrapper.name !== '@sipphq/sipp-server' || platform.name !== '@sipphq/sipp-server-win32-x64-msvc' || !wrapper.version || wrapper.version !== platform.version || manifest.versions?.['sipp-server'] !== wrapper.version || manifest.versions?.['sipp-server-win32-x64-msvc'] !== platform.version) throw new Error('Sipp wrapper/platform versions do not match the manifest');
  if (wrapper.dependencies?.['@sipphq/sipp-server-win32-x64-msvc'] !== 'file:../sipp-server-win32-x64-msvc' || wrapper.optionalDependencies) throw new Error('Sipp wrapper must resolve its native dependency exclusively from a relative path');
  return manifest;
}
