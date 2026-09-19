import { mkdtemp, mkdir, rm, writeFile, readFile, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { beforeAll, expect, it, vi } from 'vitest';
import { paths, root, build, readJson, writeJson, checkNode, launchArguments, piEnvironment, dependenciesPresent } from '../scripts/environment.mjs';
import { prepareWorkspace, legacyWalkthrough, walkthrough, saveDevelopment } from '../scripts/workspace.mjs';
import { setup, launch, parseArgs } from '../scripts/development.mjs';
import { inspectDevelopment, probeRegistration } from '../scripts/doctor.mjs';
import { writeUmaFixture } from './uma-fixture.ts';
import { PiRpc } from '../scripts/pi-rpc.mjs';

beforeAll(async () => { await build(); }, 20000);

async function temporary(action) {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-dev space-'));
  try { return await action(paths(dir)); }
  finally {
    if (path.dirname(dir) !== path.resolve(tmpdir()) || !path.basename(dir).startsWith('pi-warp-dev space-')) throw new Error('Unexpected cleanup target');
    await rm(dir, { recursive: true, force: true });
  }
}

it('migrates saved playground defaults and generated walkthroughs while preserving custom edits', async () => temporary(async location => {
  await prepareWorkspace(location);
  await writeJson(location.development, { project: location.project, descriptor: 'keep.json' });
  await writeFile(path.join(location.project, 'README.md'), legacyWalkthrough);
  await prepareWorkspace(location);
  expect(await readFile(path.join(location.project, 'README.md'), 'utf8')).toBe(walkthrough);
  expect(await saveDevelopment(location)).toMatchObject({ project: location.root, descriptor: 'keep.json' });
  await writeFile(path.join(location.project, 'README.md'), 'developer walkthrough');
  await writeJson(location.development, { project: 'custom project' });
  await prepareWorkspace(location);
  expect(await readFile(path.join(location.project, 'README.md'), 'utf8')).toBe('developer walkthrough');
  expect((await saveDevelopment(location)).project).toBe('custom project');
}));

it('sets up a fresh environment and preserves edits, sessions and descriptor on repeat setup', async () => temporary(async location => {
  const log = vi.spyOn(console, 'log').mockImplementation(() => {});
  try {
    const source = path.join(location.root, 'supplied.json');
    const artifact = path.join(location.root, 'fixture.uma');
    await writeUmaFixture(artifact);
    await writeJson(source, { artifactPath: 'fixture.uma', backend: 'cuda', model: 'registration-fixture', contextWindow: 4096, maxTokens: 128 });
    expect(await setup(location, { artifact })).toBe(0);
    const config = await readJson(location.descriptor);
    expect(config.artifactPath).toBe(artifact);
    const settings = await readJson(path.join(location.agent, 'settings.json'));
    expect(settings.packages).toContain(root);
    await writeFile(path.join(location.project, 'message.txt'), 'developer changes');
    await writeFile(path.join(location.agent, 'session-sentinel'), 'keep');
    await setup(location, {});
    expect(await readFile(path.join(location.project, 'message.txt'), 'utf8')).toBe('developer changes');
    expect(await readFile(path.join(location.agent, 'session-sentinel'), 'utf8')).toBe('keep');
    expect(await readJson(location.descriptor)).toEqual(config);
    expect((await readJson(path.join(location.agent, 'settings.json'))).packages.filter(entry => entry === root)).toHaveLength(1);
    const before = await readdir(location.agent);
    const report = await inspectDevelopment(location);
    expect(await readdir(location.agent)).toEqual(before);
    expect(report.checks.find(check => check.name === 'Pi Package')?.ok).toBe(true);
    expect(report.checks.find(check => check.name === 'Artifact file')?.ok).toBe(true);
    expect(report.checks.find(check => check.name === 'Native adapter')?.ok).toBe(true);
    expect(report.ready).toBe(true);
    await rm(artifact);
    expect(await launch(location, {}, false)).toBe(2);
  } finally { log.mockRestore(); }
}), 40000);

it('reports missing setup/configuration and blocks production without opening a demo', async () => temporary(async location => {
  expect(await dependenciesPresent(location.root)).toBe(false);
  const report = await inspectDevelopment(location);
    expect(report.ready).toBe(false);
  expect(report.checks.find(check => check.name === 'Configuration')?.ok).toBe(false);
  await expect(launch(location, {}, false)).rejects.toThrow('npm run setup');
}));

it('loads the production Pi Package from an unrelated working directory containing spaces', async () => temporary(async location => {
  await prepareWorkspace(location);
  await writeUmaFixture(path.join(location.state, 'missing.uma'), { revision: 'package-fixture' });
  await writeJson(location.descriptor, { model: 'package-fixture', artifactPath: 'missing.uma', backend: 'cuda', contextWindow: 4096, maxTokens: 128 });
  expect(await probeRegistration(location.agent, location.descriptor, 'package-fixture', location.project)).toContain('registered /warp');
  const settings = await readJson(path.join(location.agent, 'settings.json'));
  expect(settings.packages).not.toContain(path.join(root, 'tests/demo'));
}), 20000);

it('keeps demo registration separate and uses stable absolute launch paths', async () => temporary(async location => {
  await prepareWorkspace(location);
  await prepareWorkspace(location, { demo: true });
  expect((await readJson(path.join(location.demoAgent, 'settings.json'))).packages).toEqual([path.join(root, 'tests/demo')]);
  expect((await readJson(path.join(location.agent, 'settings.json'))).packages).toEqual([root]);
  const args = launchArguments('fixture', { continuing: true });
  expect(path.isAbsolute(args[0])).toBe(true);
  expect(args).toContain('--continue');
  expect(args).not.toContain('-e');
  const env = piEnvironment(location.agent, location.descriptor);
  expect(env.PI_CODING_AGENT_DIR).toBe(location.agent);
  expect(env.PI_OFFLINE).toBeUndefined();
  expect(env.PI_CODING_AGENT_SESSION_DIR).toBeUndefined();
}));

it('validates bootstrap version and command arguments', () => {
  expect(() => checkNode('22.18.0')).toThrow('22.19');
  expect(() => checkNode('20.0.0')).toThrow('22.19');
  expect(() => checkNode('22.19.0')).not.toThrow();
  expect(() => parseArgs(['dev', '--runtime', 'fake'])).toThrow('Unknown option');
  expect(() => parseArgs(['setup', '--config'])).toThrow('requires a path');
  expect(parseArgs(['dev', '--project', 'directory with spaces', '--continue'])).toMatchObject({ project: path.resolve('directory with spaces'), continuing: true });
});

it('defaults to full Pi discovery and reserves restrictions for explicit safe mode', () => {
  vi.stubEnv('PI_OFFLINE', '1');
  vi.stubEnv('PI_TELEMETRY', '1');
  try {
    const normal = launchArguments('fixture');
    for (const flag of ['--offline', '--no-tools', '--no-skills', '--no-prompt-templates', '--no-themes', '--no-extensions', '--no-context-files', '--no-approve']) expect(normal).not.toContain(flag);
    const env = piEnvironment('agent', 'descriptor');
    expect(env.PI_OFFLINE).toBeUndefined();
    expect(env.PI_TELEMETRY).toBe('1');
    const options = parseArgs(['dev', '--safe-mode', '--continue', '--project', 'space directory']);
    const safe = launchArguments('fixture', options);
    for (const flag of ['--offline', '--no-tools', '--no-skills', '--no-prompt-templates', '--no-themes', '--no-extensions', '--no-context-files', '--no-approve', '--continue']) expect(safe).toContain(flag);
    expect(safe[safe.indexOf('-e') + 1]).toBe(path.join(root, 'extensions/warp.ts'));
    expect(piEnvironment('agent', 'descriptor', options)).toMatchObject({ PI_OFFLINE: '1', PI_TELEMETRY: '0' });
  } finally { vi.unstubAllEnvs(); }
});

it('stock Pi discovers skills normally and isolates safe mode while keeping Warp loaded', async () => temporary(async location => {
  await prepareWorkspace(location);
  await writeUmaFixture(path.join(location.state, 'model.uma'));
  await writeJson(location.descriptor, { artifactPath: 'model.uma' });
  const skill = path.join(location.agent, 'skills/fixture-skill');
  await mkdir(skill, { recursive: true });
  await writeFile(path.join(skill, 'SKILL.md'), '---\nname: fixture-skill\ndescription: Fixture skill for discovery verification\n---\nRead message.txt.\n');
  for (const safeMode of [false, true]) {
    // Offline only in this test; normal discovery remains enabled in the first run.
    const mode = { safeMode, offline: true, rpc: true };
    const rpc = new PiRpc(launchArguments('registration-fixture', mode), { cwd: location.project, env: piEnvironment(location.agent, location.descriptor, mode) });
    try {
      expect((await rpc.command('get_state')).model.id).toBe('registration-fixture');
      const { commands } = await rpc.command('get_commands');
      expect(commands.some(command => command.name === 'warp')).toBe(true);
      expect(commands.some(command => command.name === 'skill:fixture-skill')).toBe(!safeMode);
    } finally { await rpc.close(); }
  }
}), 30000);
