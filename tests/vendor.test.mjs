import { mkdtemp, mkdir, writeFile, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { verifyVendor, nativeFile } from '../src/runtime/vendor.js';
import { ensureSippInstalled } from '../scripts/lib/sipp-install.mjs';
async function fixture(action) {
  const base = await mkdtemp(path.join(tmpdir(), 'pi-warp-vendor-'));
  const vendor = path.join(base, 'vendor/sipp');
  try {
    const files = { 'sipp-server/router.js': 'wrapper', 'sipp-server/gateway-profile.js': 'profile', 'sipp-server/router.d.ts': 'types', 'sipp-server/index.d.ts': 'types', 'sipp-server/LICENSE': 'license', 'sipp-server/package.json': JSON.stringify({ files: ['router.js', 'gateway-profile.js', 'router.d.ts', 'index.d.ts', 'LICENSE'], dependencies: { '@sipphq/sipp-server-win32-x64-msvc': 'file:../sipp-server-win32-x64-msvc' } }), 'sipp-server-win32-x64-msvc/package.json': '{}', 'sipp-server-win32-x64-msvc/LICENSE': 'license', [nativeFile]: 'native-fixture' };
    for (const name of ['sipp-server', 'sipp-server-win32-x64-msvc']) files[name + '/package.json'] = JSON.stringify({ ...JSON.parse(files[name + '/package.json']), name: '@sipphq/' + name, version: '0.1.0', ...(name === 'sipp-server' ? {} : { os: ['win32'], cpu: ['x64'] }) });
    for (const [name, text] of Object.entries(files)) { await mkdir(path.dirname(path.join(vendor, name)), { recursive: true }); await writeFile(path.join(vendor, name), text); }
    const manifest = { schema: 1, backend: 'cuda', platform: 'win32-x64-msvc', sourceStateRecordedAt: 'first import', versions: { 'sipp-server': '0.1.0', 'sipp-server-win32-x64-msvc': '0.1.0' } };
    await writeFile(path.join(vendor, 'manifest.json'), JSON.stringify(manifest));
    await action({ base, vendor, manifest });
  } finally { if (path.dirname(base) !== path.resolve(tmpdir()) || !path.basename(base).startsWith('pi-warp-vendor-')) throw new Error('Unsafe cleanup'); await rm(base, { recursive: true, force: true }); }
}
it('installs without a sibling checkout or registry and refreshes a newly imported build of the same version', async () => fixture(async ({ base, vendor, manifest }) => {
  expect(await ensureSippInstalled(base)).toBe(true); expect(await ensureSippInstalled(base)).toBe(false);
  const installed = path.join(base, 'node_modules/@sipphq');
  await writeFile(path.join(vendor, nativeFile), 'replacement native');
  await writeFile(path.join(vendor, 'manifest.json'), JSON.stringify({ ...manifest, sourceStateRecordedAt: 'second import' }));
  expect(await ensureSippInstalled(base)).toBe(true);
  expect(await readFile(path.join(installed, nativeFile), 'utf8')).toBe('replacement native');
  expect(await ensureSippInstalled(base)).toBe(false);
}));
it('installs Windows and Metal packages from a shared manifest', async () => fixture(async ({ base, vendor, manifest }) => {
  const metal = 'sipp-server-darwin-arm64';
  const native = `${metal}/native/sipp_node_metal.darwin-arm64.node`;
  for (const [name, value] of Object.entries({ [`${metal}/package.json`]: JSON.stringify({ name: `@sipphq/${metal}`, version: '0.1.0', os: ['darwin'], cpu: ['arm64'] }), [`${metal}/LICENSE`]: 'license', [native]: 'metal-native' })) {
    await mkdir(path.dirname(path.join(vendor, name)), { recursive: true }); await writeFile(path.join(vendor, name), value);
  }
  const wrapper = path.join(vendor, 'sipp-server/package.json');
  await writeFile(wrapper, JSON.stringify({ ...JSON.parse(await readFile(wrapper, 'utf8')), dependencies: undefined, optionalDependencies: { '@sipphq/sipp-server-win32-x64-msvc': 'file:../sipp-server-win32-x64-msvc', [`@sipphq/${metal}`]: `file:../${metal}` } }));
  await writeFile(path.join(vendor, 'manifest.json'), JSON.stringify({ ...manifest, schema: 2, targets: ['sipp-server-win32-x64-msvc', metal], versions: { ...manifest.versions, [metal]: '0.1.0' } }));
  expect(await ensureSippInstalled(base)).toBe(true);
  expect(await readFile(path.join(base, 'node_modules/@sipphq', native), 'utf8')).toBe('metal-native');
}));
it('blocks pointers, incomplete packages and wrong targets before changing installed files', async () => fixture(async ({ base, vendor, manifest }) => {
  await ensureSippInstalled(base);
  await writeFile(path.join(vendor, nativeFile), 'version https://git-lfs.github.com/spec/v1\noid sha256:missing');
  await expect(ensureSippInstalled(base)).rejects.toThrow('git lfs pull');
  await rm(path.join(vendor, nativeFile));
  await expect(ensureSippInstalled(base)).rejects.toThrow('Incomplete');
  await writeFile(path.join(vendor, nativeFile), 'native-fixture');
  await rm(path.join(base, 'node_modules/@sipphq/sipp-server/router.js'));
  await expect(verifyVendor(vendor, path.join(base, 'node_modules/@sipphq'))).rejects.toThrow('npm run setup');
  // A file the wrapper lists, such as a new router dependency, must be there too.
  const wrapper = path.join(vendor, 'sipp-server/package.json'), listed = JSON.parse(await readFile(wrapper, 'utf8'));
  await writeFile(wrapper, JSON.stringify({ ...listed, files: [...listed.files, 'cuda.js'] }));
  await expect(verifyVendor(vendor)).rejects.toThrow('Incomplete Sipp build: sipp-server/cuda.js');
  await writeFile(wrapper, JSON.stringify(listed));
  manifest.platform = 'linux-x64'; await writeFile(path.join(vendor, 'manifest.json'), JSON.stringify(manifest));
  await expect(verifyVendor(vendor)).rejects.toThrow('Unsupported');
  expect(await readFile(path.join(base, 'node_modules/@sipphq', nativeFile), 'utf8')).toBe('native-fixture');
}));
