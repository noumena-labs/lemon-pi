#!/usr/bin/env node
// Installs the staged release tarballs the way `pi install npm:@sipphq/lemon-pi` installs the published
// packages, then proves the install works on this machine without a GPU:
//   - npm installed this platform's runtime package and no other,
//   - lemon-pi's readiness checks pass from the installed copy (Sipp router, platform binary),
//   - stock Pi loads the installed package and registers /warp.
// Usage: node scripts/release-smoke.mjs [<release dir, default .build/release>]
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, readdir, rm, writeFile, mkdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { hostTarget } from '../src/runtime/vendor.js';
import { npmCli } from './lib/env.mjs';
import { PiRpc } from './lib/pi-rpc.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const releaseDir = path.resolve(root, process.argv[2] ?? '.build/release');
const assert = (condition, message) => { if (!condition) throw new Error(message); };

const packages = JSON.parse(await readFile(path.join(releaseDir, 'packages.json'), 'utf8'));
const host = hostTarget();
assert(host, `lemon-pi has no runtime for ${process.platform} ${process.arch}`);
const platformName = `@sipphq/lemon-pi-${host.platform}`;
const wanted = ['@sipphq/lemon-pi', platformName];
// Tarballs are found by name so a release artifact downloaded elsewhere works as well as the staging directory.
const tarballs = await readdir(path.join(releaseDir, 'tarballs'));
const tarball = name => {
  const entry = packages.find(item => item.name === name);
  assert(entry, `${name} was not staged`);
  const file = path.basename(entry.tarball);
  assert(tarballs.includes(file), `Missing tarball ${file}`);
  return path.join(releaseDir, 'tarballs', file);
};

const project = await mkdtemp(path.join(tmpdir(), 'lemon-pi-smoke-'));
let rpc;
try {
  await writeFile(path.join(project, 'package.json'), JSON.stringify({ name: 'lemon-pi-smoke', private: true }));
  // The platform package is named explicitly because it is not on the registry yet; --omit=optional keeps npm
  // from fetching the other platforms' packages, which a registry install skips by os and cpu anyway. Pi's own
  // peer packages come from the registry.
  console.log(`Installing ${wanted.join(', ')} into ${project}`);
  execFileSync(process.execPath, [npmCli(), 'install', '--no-audit', '--no-fund', '--omit=optional', ...wanted.map(tarball)], { cwd: project, stdio: 'inherit' });

  const scope = path.join(project, 'node_modules/@sipphq');
  const installed = (await readdir(scope)).map(name => `@sipphq/${name}`).sort();
  assert(JSON.stringify(installed) === JSON.stringify([...wanted].sort()), `Expected exactly ${wanted.join(', ')}; installed ${installed.join(', ')}`);

  const lemon = path.join(scope, 'lemon-pi');
  const { inspectNativeReadiness } = await import(pathToFileURL(path.join(lemon, 'dist/src/runtime/readiness.js')).href);
  const readiness = await inspectNativeReadiness();
  for (const check of readiness.checks) console.log(`  ${check.ok ? 'ok  ' : 'FAIL'} ${check.name}: ${check.detail}`);
  for (const name of ['Installed runtime', 'Platform']) assert(readiness.checks.find(check => check.name === name)?.ok, `Readiness check failed: ${name}`);

  // Stock Pi from the smoke project, with the installed package registered the way `pi install` records it.
  const agent = path.join(project, 'agent');
  await mkdir(path.join(agent, 'extensions'), { recursive: true });
  await writeFile(path.join(agent, 'settings.json'), JSON.stringify({ packages: [lemon] }));
  const cli = path.join(project, 'node_modules/@earendil-works/pi-coding-agent/dist/cli.js');
  rpc = new PiRpc([cli, '--offline', '--no-tools', '--mode', 'rpc', '--no-session'], { cwd: project, env: { ...process.env, PI_CODING_AGENT_DIR: agent, PI_OFFLINE: '1', PI_TELEMETRY: '0' } }, 120000);
  await rpc.command('get_state');
  const { commands } = await rpc.command('get_commands');
  assert(commands?.some(command => command.name === 'warp' && command.source === 'extension'), 'Pi did not register /warp from the installed package');
  console.log(`Smoke test passed on ${process.platform} ${process.arch}: ${installed.join(', ')}; Pi registered /warp.`);
} finally {
  await rpc?.close();
  await rm(project, { recursive: true, force: true }).catch(() => {});
}
