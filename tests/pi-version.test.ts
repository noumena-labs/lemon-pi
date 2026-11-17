import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { it, expect } from 'vitest';
import { MIN_PI_VERSION, hostPiProblem, hostPiVersion, piVersionProblem } from '../src/pi-version.js';

/** A Pi package holding dist/cli.js, as npm and Pi's managed install lay it out; returns the entry script. */
async function fakePi(root: string, version: string, name = '@earendil-works/pi-coding-agent') {
  const pkg = path.join(root, 'node_modules', ...name.split('/'));
  await mkdir(path.join(pkg, 'dist'), { recursive: true });
  await writeFile(path.join(pkg, 'package.json'), JSON.stringify({ name, version }));
  await writeFile(path.join(pkg, 'dist', 'cli.js'), '');
  return path.join(pkg, 'dist', 'cli.js');
}

const modernApi = { registerProvider() {}, registerVirtualModel() {} };
const oldApi = { registerProvider() {} };

it('accepts Pi 1.0.0 and newer', () => {
  for (const version of ['1.0.0', '1.0.4', '1.5.2', '2.0.0', '1.0.0-rc.1', 'v1.2.3', 'dev']) expect(piVersionProblem(version)).toBeUndefined();
});

it('tells an older Pi to upgrade, naming both versions', () => {
  for (const version of ['0.99.2', '0.80.10', '0.74.2', '0.0.0']) {
    const problem = piVersionProblem(version);
    expect(problem).toContain(`this is Pi ${version}`);
    expect(problem).toContain(`Pi ${MIN_PI_VERSION} or newer`);
    expect(problem).toContain('pi update self');
  }
});

it('reads the version of the Pi package holding the entry script, ignoring other packages on the way', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'lemon-pi-version-'));
  try {
    const entry = await fakePi(root, '0.80.10');
    await writeFile(path.join(root, 'package.json'), JSON.stringify({ name: 'someone-else', version: '9.9.9' }));
    expect(hostPiVersion(entry)).toBe('0.80.10');
    expect(hostPiVersion(await fakePi(path.join(root, 'old'), '0.70.0', '@mariozechner/pi-coding-agent'))).toBe('0.70.0');
    expect(hostPiVersion(path.join(root, 'nowhere.js'))).toBeUndefined();
    expect(hostPiVersion(undefined)).toBeUndefined();
  } finally { await rm(root, { recursive: true, force: true }); }
});

it('judges the running Pi by its version, even when its API looks current', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'lemon-pi-version-'));
  try {
    expect(hostPiProblem(modernApi, await fakePi(path.join(root, 'a'), '0.99.2'))).toContain('this is Pi 0.99.2');
    expect(hostPiProblem(oldApi, await fakePi(path.join(root, 'b'), '1.5.2'))).toBeUndefined();
  } finally { await rm(root, { recursive: true, force: true }); }
});

it('falls back to the extension API when the version cannot be found', () => {
  expect(hostPiProblem(oldApi, undefined)).toContain(`lemon-pi needs Pi ${MIN_PI_VERSION} or newer, and this Pi is older`);
  expect(hostPiProblem(modernApi, undefined)).toBeUndefined();
});

it('matches the Pi peer dependency range', async () => {
  const project = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'));
  for (const name of ['@earendil-works/pi-agent-core', '@earendil-works/pi-ai', '@earendil-works/pi-coding-agent']) {
    expect(project.peerDependencies[name]).toBe(`^${MIN_PI_VERSION}`);
  }
});
