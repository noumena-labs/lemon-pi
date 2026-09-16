import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile, readdir, lstat, open } from 'node:fs/promises';
import path from 'node:path';

export const packageDirectories = ['sipp-server', 'sipp-server-win32-x64-msvc'];
export const nativeFile = 'sipp-server-win32-x64-msvc/native/sipp_node_cuda.win32-x64-msvc.node';
export async function checksum(filename) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(filename)) hash.update(chunk);
  return hash.digest('hex');
}
export async function inventory(directory, prefix = '') {
  const result = {};
  for (const entry of await readdir(path.join(directory, prefix), { withFileTypes: true })) {
    const relative = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isSymbolicLink()) throw new Error(`Unexpected symbolic link: ${relative}`);
    if (entry.isDirectory()) Object.assign(result, await inventory(directory, relative));
    else result[relative] = await checksum(path.join(directory, relative));
  }
  return result;
}
export async function verifyVendor(directory, installedRoot) {
  const manifest = JSON.parse(await readFile(path.join(directory, 'manifest.json'), 'utf8'));
  if (manifest.schema !== 1 || manifest.platform !== 'win32-x64-msvc' || manifest.backend !== 'cuda' || !manifest.files || typeof manifest.files !== 'object') throw new Error('Unsupported vendored Sipp manifest');
  for (const required of ['sipp-server/router.js', 'sipp-server/index.d.ts', 'sipp-server/router.d.ts', 'sipp-server/LICENSE', 'sipp-server/package.json', 'sipp-server-win32-x64-msvc/LICENSE', 'sipp-server-win32-x64-msvc/package.json', nativeFile]) {
    if (!manifest.files[required]) throw new Error(`Incomplete vendored Sipp: ${required}`);
  }
  for (const [relative, expected] of Object.entries(manifest.files)) {
    if (relative.includes('..') || relative.includes('\\') || path.isAbsolute(relative) || !packageDirectories.includes(relative.split('/')[0]) || !/^[a-f0-9]{64}$/.test(expected)) throw new Error('Invalid manifest file path or checksum');
    const filename = path.join(installedRoot ?? directory, relative);
    if (relative.endsWith('.node')) {
      const handle = await open(filename, 'r');
      try {
        const buffer = Buffer.alloc(128); await handle.read(buffer, 0, 128, 0);
        if (buffer.toString().startsWith('version https://git-lfs.github.com/spec/v1')) throw new Error('Sipp LFS object is missing. Run: git lfs pull --include="vendor/sipp/**"');
      } finally { await handle.close(); }
    }
    if (await checksum(filename) !== expected) throw new Error(`Sipp checksum mismatch: ${filename}${installedRoot ? '. Run npm run setup to refresh installed copies.' : '. Restore the vendored build or run npm run vendor:sipp.'}`);
  }
  for (const name of packageDirectories) {
    if ((await lstat(path.join(installedRoot ?? directory, name))).isSymbolicLink()) throw new Error(`Sipp must be installed as a copy: ${name}`);
  }
  const wrapper = JSON.parse(await readFile(path.join(installedRoot ?? directory, 'sipp-server/package.json'), 'utf8'));
  const platform = JSON.parse(await readFile(path.join(installedRoot ?? directory, 'sipp-server-win32-x64-msvc/package.json'), 'utf8'));
  if (wrapper.name !== '@sipphq/sipp-server' || platform.name !== '@sipphq/sipp-server-win32-x64-msvc' || !wrapper.version || wrapper.version !== platform.version || manifest.versions?.['sipp-server'] !== wrapper.version || manifest.versions?.['sipp-server-win32-x64-msvc'] !== platform.version) throw new Error('Sipp wrapper/platform versions do not match the manifest');
  if (wrapper.dependencies?.['@sipphq/sipp-server-win32-x64-msvc'] !== 'file:../sipp-server-win32-x64-msvc' || wrapper.optionalDependencies) throw new Error('Sipp wrapper must resolve its native dependency exclusively from a relative path');
  return manifest;
}
