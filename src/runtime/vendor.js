import { readFile, lstat, open, stat } from 'node:fs/promises';
import path from 'node:path';

export const nativeFile = 'sipp-server-win32-x64-msvc/native/sipp_node_cuda.win32-x64-msvc.node';
const targets = {
  'sipp-server-win32-x64-msvc': { backend: 'cuda', platform: 'win32-x64-msvc', os: 'win32', cpu: 'x64' },
  'sipp-server-darwin-arm64': { backend: 'metal', platform: 'darwin-arm64', os: 'darwin', cpu: 'arm64' },
  'sipp-server-linux-x64-gnu': { backend: 'cuda', platform: 'linux-x64-gnu', os: 'linux', cpu: 'x64' },
};

export function vendorTargets(manifest) {
  if (manifest.schema === 1 && manifest.platform === 'win32-x64-msvc' && manifest.backend === 'cuda') return ['sipp-server-win32-x64-msvc'];
  if (manifest.schema === 2 && Array.isArray(manifest.targets) && manifest.targets.length && manifest.targets.every(name => Object.hasOwn(targets, name)) && new Set(manifest.targets).size === manifest.targets.length) return manifest.targets;
  throw new Error('Unsupported vendored Sipp manifest');
}

export function packageDirectories(manifest) { return ['sipp-server', ...vendorTargets(manifest)]; }
/** The target built for this machine's os and cpu, or undefined where none is. */
export function hostTarget(platform = process.platform, arch = process.arch) {
  const found = Object.entries(targets).find(([, target]) => target.os === platform && target.cpu === arch);
  return found && { name: found[0], ...found[1] };
}
export function nativePath(name) {
  const target = targets[name];
  if (!target) throw new Error(`Unsupported Sipp target: ${name}`);
  return `${name}/native/sipp_node_${target.backend}.${target.platform}.node`;
}

/** Verify each vendored runtime before it is installed or used. */
export async function verifyVendor(directory, installedRoot) {
  const manifest = JSON.parse(await readFile(path.join(directory, 'manifest.json'), 'utf8'));
  const names = packageDirectories(manifest), packages = installedRoot ?? directory;
  const incomplete = file => new Error(`Incomplete Sipp build: ${file}${installedRoot ? '. Run npm run setup to refresh installed copies.' : '. Restore the vendored build or run npm run vendor:sipp.'}`);
  // The wrapper lists the files its router needs; router.js requires some of them at import.
  const wrapperFiles = await readFile(path.join(packages, 'sipp-server/package.json'), 'utf8')
    .then(text => JSON.parse(text).files, () => { throw incomplete('sipp-server/package.json'); });
  if (!Array.isArray(wrapperFiles) || !wrapperFiles.length) throw new Error('Invalid vendored Sipp wrapper: it lists no files');
  for (const required of [...wrapperFiles.map(file => `sipp-server/${file}`), ...vendorTargets(manifest).flatMap(name => [`${name}/LICENSE`, `${name}/package.json`, nativePath(name)])]) {
    if (!(await stat(path.join(packages, required)).catch(() => undefined))?.isFile()) throw incomplete(required);
  }
  for (const name of vendorTargets(manifest)) {
    const handle = await open(path.join(packages, nativePath(name)), 'r');
    try {
      const buffer = Buffer.alloc(128); await handle.read(buffer, 0, 128, 0);
      if (buffer.toString().startsWith('version https://git-lfs.github.com/spec/v1')) throw new Error('Sipp LFS object is missing. Run: git lfs pull --include="vendor/sipp/**"');
    } finally { await handle.close(); }
  }
  for (const name of names) {
    if ((await lstat(path.join(packages, name))).isSymbolicLink()) throw new Error(`Sipp must be installed as a copy: ${name}`);
  }
  const wrapper = JSON.parse(await readFile(path.join(packages, 'sipp-server/package.json'), 'utf8'));
  if (wrapper.name !== '@sipphq/sipp-server' || !wrapper.version || (manifest.schema === 2 && Object.keys(wrapper.dependencies ?? {}).length)) throw new Error('Invalid vendored Sipp wrapper');
  const dependencies = manifest.schema === 1 ? wrapper.dependencies : wrapper.optionalDependencies;
  if (Object.keys(dependencies ?? {}).sort().join(',') !== vendorTargets(manifest).map(name => `@sipphq/${name}`).sort().join(',')) throw new Error('Sipp wrapper target dependencies do not match the manifest');
  for (const name of names) {
    const metadata = JSON.parse(await readFile(path.join(packages, name, 'package.json'), 'utf8'));
    if (metadata.name !== `@sipphq/${name}` || metadata.version !== wrapper.version || manifest.versions?.[name] !== wrapper.version) throw new Error('Sipp wrapper/platform versions do not match the manifest');
    if (name !== 'sipp-server' && (dependencies?.[`@sipphq/${name}`] !== `file:../${name}` || !metadata.os?.includes(targets[name].os) || !metadata.cpu?.includes(targets[name].cpu))) throw new Error(`Invalid vendored Sipp target: ${name}`);
  }
  return manifest;
}
