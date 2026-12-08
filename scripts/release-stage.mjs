#!/usr/bin/env node
// Stages the npm packages a release publishes, from this checkout, without compiling anything native:
//   @sipphq/lemon-pi-<platform>  one per vendored target: that platform's Sipp binary
//   @sipphq/lemon-pi             the Pi package: compiled JavaScript and Sipp's router in sipp/; npm installs
//                                the platform package that matches the machine as an optional dependency
// All share lemon-pi's version. vendor/sipp keeps the layout the Sipp-Internal import produces; only the
// staged copies are renamed.
import { execFileSync } from 'node:child_process';
import { cp, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { nativePath, vendorTargets, verifyVendor } from '../src/runtime/vendor.js';
import ts from 'typescript';
import { npmCli } from './lib/env.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const releaseDir = path.join(root, '.build/release');
const packagesDir = path.join(releaseDir, 'packages'), tarballsDir = path.join(releaseDir, 'tarballs');
const repository = { type: 'git', url: 'git+https://github.com/noumena-labs/lemon-pi.git' };
const publishConfig = { registry: 'https://registry.npmjs.org', access: 'public' };
const readJson = async file => JSON.parse(await readFile(file, 'utf8'));
const writeJson = (file, value) => writeFile(file, JSON.stringify(value, null, 2) + '\n');

/** `sipp-server-win32-x64-msvc` → `win32-x64-msvc`. */
const platformOf = target => target.slice('sipp-server-'.length);
/** The Pi package ships runtime JavaScript only. */
const forbidden = /\.(ts|mts|cts|map)$/;
async function* walk(directory) {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) yield* walk(full); else yield full;
  }
}

export async function stageRelease() {
  const vendor = path.join(root, 'vendor/sipp');
  const manifest = await verifyVendor(vendor);
  const targets = vendorTargets(manifest);
  const project = await readJson(path.join(root, 'package.json'));
  // The release workflow passes the version it picked (scripts/release-version.mjs); a local stage uses package.json's.
  const { name } = project, version = process.env.RELEASE_VERSION || project.version;
  if (!/^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$/.test(version)) throw new Error(`Invalid release version: ${version}`);

  if (path.basename(releaseDir) !== 'release' || path.dirname(releaseDir) !== path.join(root, '.build')) throw new Error('Unsafe release directory');
  await rm(releaseDir, { recursive: true, force: true });
  await mkdir(packagesDir, { recursive: true });
  await mkdir(tarballsDir, { recursive: true });
  const staged = [];
  const sipp = manifest.sourceRevision?.slice(0, 12) ?? 'unknown';

  // One package per platform: the vendored native binary, renamed.
  for (const target of targets) {
    const platform = platformOf(target), platformName = `${name}-${platform}`;
    const directory = path.join(packagesDir, `lemon-pi-${platform}`);
    const binary = path.relative(target, nativePath(target));
    await mkdir(path.dirname(path.join(directory, binary)), { recursive: true });
    await cp(path.join(vendor, nativePath(target)), path.join(directory, binary));
    await cp(path.join(vendor, target, 'LICENSE'), path.join(directory, 'LICENSE'));
    const source = await readJson(path.join(vendor, target, 'package.json'));
    await writeJson(path.join(directory, 'package.json'), {
      name: platformName, version, description: `The ${platform} Sipp runtime for lemon-pi (Sipp ${sipp})`,
      license: source.license, repository, os: source.os, cpu: source.cpu, ...(source.libc ? { libc: source.libc } : {}),
      files: ['native', 'LICENSE', 'README.md'], publishConfig,
    });
    await writeFile(path.join(directory, 'README.md'), `# ${platformName}\n\nThe ${platform} runtime of [lemon-pi](https://www.npmjs.com/package/${name}). npm installs it with lemon-pi on matching machines; install lemon-pi in Pi instead:\n\n\`\`\`sh\npi install npm:${name}\n\`\`\`\n`);
    staged.push({ name: platformName, version, directory });
  }

  // The Pi package: the compiled extension and runtime, the CLI, Sipp's router, and no native binaries.
  // Pi loads the compiled extension.
  const lemon = path.join(packagesDir, 'lemon-pi');
  execFileSync(process.execPath, [path.join(root, 'node_modules/typescript/bin/tsc'), '-p', 'tsconfig.release.json', '--outDir', path.join(lemon, 'dist')], { cwd: root, stdio: 'inherit' });
  // The CLI, and the postinstall that downloads NVIDIA's CUDA libraries when no CUDA 13 is installed.
  await mkdir(path.join(lemon, 'scripts'), { recursive: true });
  for (const script of ['warp-cli.mjs', 'postinstall.mjs']) {
    const source = await readFile(path.join(root, 'scripts', script), 'utf8');
    const { outputText } = ts.transpileModule(source, { fileName: script, compilerOptions: { removeComments: true, target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } });
    await writeFile(path.join(lemon, 'scripts', script), outputText);
  }
  await cp(path.join(root, 'LICENSE'), path.join(lemon, 'LICENSE'));
  await cp(path.join(root, 'release/README.md'), path.join(lemon, 'README.md'));
  // The router loads `<its package name>-<platform>`, so its own package.json names lemon-pi; it is CommonJS
  // inside an ES module package. lemon-pi's readiness check and /warp info read the Sipp build it came from.
  // The router files are the wrapper's own `files`, unchanged, less its type declarations.
  const routerFiles = (await readJson(path.join(vendor, 'sipp-server/package.json'))).files.filter(file => !forbidden.test(file));
  for (const file of routerFiles) await cp(path.join(vendor, 'sipp-server', file), path.join(lemon, 'sipp', file));
  await writeJson(path.join(lemon, 'sipp/package.json'), { name, version, private: true, type: 'commonjs', main: 'router.js', sippManifest: manifest });
  const dependencies = { ...project.dependencies };
  delete dependencies['@sipphq/sipp-server'];
  await writeJson(path.join(lemon, 'package.json'), {
    name, version, description: project.description, type: project.type, license: project.license,
    engines: project.engines, keywords: project.keywords, repository, pi: { extensions: ['./dist/extensions/warp.js'] }, bin: project.bin,
    scripts: { postinstall: 'node scripts/postinstall.mjs' },
    files: ['dist', 'scripts/warp-cli.mjs', 'scripts/postinstall.mjs', 'sipp', 'LICENSE', 'README.md'], peerDependencies: project.peerDependencies, dependencies,
    optionalDependencies: Object.fromEntries(targets.map(target => [`${name}-${platformOf(target)}`, version])),
    publishConfig,
  });
  for await (const file of walk(lemon)) if (forbidden.test(file)) throw new Error(`${name} must ship JavaScript only: ${path.relative(lemon, file)}`);
  staged.push({ name, version, directory: lemon });

  // Publish order: the platform packages, then lemon-pi that depends on them.
  const npm = npmCli();
  if (!npm) throw new Error('Cannot find npm beside this Node');
  const relative = file => path.relative(root, file).split(path.sep).join('/');
  const list = [];
  for (const entry of staged) {
    const [packed] = JSON.parse(execFileSync(process.execPath, [npm, 'pack', entry.directory, '--pack-destination', tarballsDir, '--json'], { cwd: root, encoding: 'utf8' }));
    if (entry.name === name && packed.files.some(file => file.path.endsWith('.node'))) throw new Error(`${name} must not contain native binaries`);
    list.push({ ...entry, directory: relative(entry.directory), tarball: relative(path.join(tarballsDir, packed.filename)), size: packed.size });
  }
  await writeJson(path.join(releaseDir, 'packages.json'), list);
  return list;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const list = await stageRelease();
  for (const entry of list) console.log(`${`${entry.name}@${entry.version}`.padEnd(44)}${(entry.size / 2 ** 20).toFixed(1).padStart(7)} MiB  ${entry.tarball}`);
}
