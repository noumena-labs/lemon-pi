import { mkdtemp, mkdir, rm, writeFile, readFile, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { beforeAll, expect, it, vi } from 'vitest';
import { paths, root, build, readJson, writeJson, checkNode, launchArguments, piEnvironment, dependenciesPresent } from '../scripts/environment.mjs';
import { prepareWorkspace, legacyWalkthrough, walkthrough, saveDevelopment, configureDevObservability } from '../scripts/workspace.mjs';
import { setup, launch, parseArgs, resolveWindow, deviceBudget } from '../scripts/development.mjs';
import { inspectDevelopment, probeRegistration } from '../scripts/doctor.mjs';
import { writeUmaFixture } from './uma-fixture.ts';
import { PiRpc } from '../scripts/pi-rpc.mjs';

beforeAll(async () => { await build(); });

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
  await writeJson(location.development, { project: location.project });
  await writeFile(path.join(location.project, 'README.md'), legacyWalkthrough);
  await prepareWorkspace(location);
  expect(await readFile(path.join(location.project, 'README.md'), 'utf8')).toBe(walkthrough);
  expect(await saveDevelopment(location)).toEqual({ project: location.root });
  await writeFile(path.join(location.project, 'README.md'), 'developer walkthrough');
  await writeJson(location.development, { project: 'custom project' });
  await prepareWorkspace(location);
  expect(await readFile(path.join(location.project, 'README.md'), 'utf8')).toBe('developer walkthrough');
  expect((await saveDevelopment(location)).project).toBe('custom project');
}));

it('sets up a fresh environment and preserves edits, sessions and descriptor on repeat setup', async () => temporary(async location => {
  const messages = [];
  const log = vi.spyOn(console, 'log').mockImplementation((...args) => { messages.push(args.join(' ')); });
  try {
    const artifact = path.join(location.root, 'fixture.uma');
    await writeUmaFixture(artifact);
    // The fit plans against a real GPU and artifact; here it states what a 16 GiB card would admit.
    const fit = vi.fn(async (_artifact, vramFraction) => ({ gpu: 'Test GPU', totalBytes: 16 * 2 ** 30, weightBytes: 4 * 2 ** 30, deviceBytes: deviceBudget(16 * 2 ** 30, 4 * 2 ** 30, vramFraction), contextWindow: vramFraction < 0.75 ? 8192 : 16384 }));
    expect(await setup(location, { artifact }, fit), messages.join('\n')).toBe(0);
    expect(fit).toHaveBeenLastCalledWith(artifact, 0.75);
    const config = await readJson(location.descriptor);
    expect(config).toMatchObject({ version: 2, models: [{ id: 'fixture-family', artifactPath: artifact, vramFraction: 0.75, contextWindow: 16384 }] });
    expect(config.models[0].artifactIdentity).toBeUndefined();
    const settings = await readJson(path.join(location.agent, 'settings.json'));
    expect(settings.packages).toContain(root);
    expect(settings.compaction).toEqual({ enabled: true, reserveTokens: 8192, keepRecentTokens: 4096 });
    expect(settings.defaultModel).toBe('fixture-family');
    await writeFile(path.join(location.project, 'message.txt'), 'developer changes');
    await writeFile(path.join(location.agent, 'session-sentinel'), 'keep');
    await setup(location, {}, fit);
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

it('keeps the catalog unchanged when GPU fitting fails', async () => temporary(async location => {
  await writeUmaFixture(path.join(location.root, 'fixture.uma'));
  const original = JSON.stringify({ version: 2, models: [{ artifactPath: path.join(location.root, 'fixture.uma'), vramFraction: 0.75, contextWindow: 8192 }] });
  await writeFile(location.descriptor, original).catch(async error => {
    if (error.code !== 'ENOENT') throw error;
    await mkdir(path.dirname(location.descriptor), { recursive: true });
    await writeFile(location.descriptor, original);
  });
  const log = vi.spyOn(console, 'log').mockImplementation(() => {}), warning = vi.spyOn(console, 'warn').mockImplementation(() => {});
  try {
    expect(await setup(location, {}, async () => { throw new Error('Fixture GPU fitting failed'); })).toBe(2);
    expect(await readFile(location.descriptor, 'utf8')).toBe(original);
    expect(warning).toHaveBeenCalledWith(expect.stringContaining('Fixture GPU fitting failed'));
  } finally { log.mockRestore(); warning.mockRestore(); }
}), 40000);

it('budgets the weights plus a share of the memory they leave', () => {
  const gib = 2 ** 30;
  expect(deviceBudget(24 * gib, 12 * gib, 0.75)).toBe(21 * gib);
  expect(deviceBudget(24 * gib, 4 * gib, 0.75)).toBe(19 * gib);
  expect(deviceBudget(24 * gib, 12 * gib, 1)).toBe(24 * gib);
  expect(() => deviceBudget(24 * gib, 24 * gib, 0.75)).toThrow('do not fit');
});

it('fits the window to a share of the GPU, refits a fitted window and keeps a stated one', async () => {
  const log = vi.spyOn(console, 'log').mockImplementation(() => {});
  try {
    const fit = vi.fn(async (_artifact, vramFraction) => ({ gpu: 'Test GPU', totalBytes: 16 * 2 ** 30, weightBytes: 4 * 2 ** 30, deviceBytes: deviceBudget(16 * 2 ** 30, 4 * 2 ** 30, vramFraction), contextWindow: vramFraction < 0.75 ? 8192 : 16384 }));
    const artifactPath = path.resolve('model.uma');
    expect(await resolveWindow({}, {}, fit)).toBeUndefined();
    const fitted = await resolveWindow({}, { artifact: 'model.uma' }, fit);
    expect(fitted).toEqual({ artifactPath, vramFraction: 0.75, contextWindow: 16384 });
    expect(log.mock.calls.at(-1)[0]).toContain('4.00 GiB of weights + 75% of the 12.00 GiB they leave = 13.00 GiB');
    expect(await resolveWindow({ ...fitted, maxTokens: 512 }, { vram: 0.5 }, fit)).toEqual({ artifactPath, vramFraction: 0.5, contextWindow: 8192, maxTokens: 512 });
    expect(await resolveWindow(fitted, {}, fit)).toEqual(fitted);
    expect(fit).toHaveBeenCalledTimes(3);
    const stated = await resolveWindow(fitted, { context: 2048 }, fit);
    expect(stated).toEqual({ artifactPath, contextWindow: 2048 });
    expect(await resolveWindow(stated, {}, fit)).toEqual(stated);
    expect(await resolveWindow(stated, { vram: 0.75 }, fit)).toEqual(fitted);
    expect(fit).toHaveBeenCalledTimes(4);
    await expect(resolveWindow(fitted, { vram: 0.5, context: 2048 }, fit)).rejects.toThrow('either');
  } finally { log.mockRestore(); }
});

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
  await writeJson(location.descriptor, { version: 2, models: [{ artifactPath: path.relative(path.dirname(location.descriptor), path.join(location.state, 'missing.uma')), backend: 'cuda', contextWindow: 4096, maxTokens: 128 }] });
  expect(await probeRegistration(location.agent, 'fixture-family', location.project)).toContain('registered /warp');
  const settings = await readJson(path.join(location.agent, 'settings.json'));
  expect(settings.packages).not.toContain(path.join(root, 'tests/demo'));
}), 20000);

it('keeps demo registration separate and uses stable absolute launch paths', async () => temporary(async location => {
  await prepareWorkspace(location);
  await prepareWorkspace(location, { demo: true });
  expect((await readJson(path.join(location.demoAgent, 'settings.json'))).packages).toEqual([path.join(root, 'tests/demo')]);
  const defaults = await readJson(new URL('../scripts/dev-observability.json', import.meta.url));
  expect((await readJson(path.join(location.agent, 'settings.json'))).packages).toEqual([root, ...defaults.packages]);
  const args = launchArguments('fixture', { continuing: true });
  expect(path.isAbsolute(args[0])).toBe(true);
  expect(args).toContain('--continue');
  expect(args).not.toContain('-e');
  const env = piEnvironment(location.agent);
  expect(env.PI_CODING_AGENT_DIR).toBe(location.agent);
  expect(env.PI_OFFLINE).toBeUndefined();
  expect(env.PI_CODING_AGENT_SESSION_DIR).toBeUndefined();
}));

it('reconciles shared observability pins without duplicating packages or overwriting personal settings', async () => temporary(async location => {
  const filename = path.join(location.agent, 'settings.json');
  await writeJson(filename, {
    packages: [root, 'npm:personal-extension', 'git:github.com/leon-zym/pi-turn-metrics',
      { source: 'npm:pi-context-inspector@1.0.0', extensions: [] }],
    hideThinkingBlock: true, compaction: { enabled: false }, theme: 'light',
  });
  await configureDevObservability(location);
  const once = await readFile(filename, 'utf8');
  await configureDevObservability(location);
  expect(await readFile(filename, 'utf8')).toBe(once);
  const defaults = await readJson(new URL('../scripts/dev-observability.json', import.meta.url));
  expect(JSON.parse(once)).toEqual({ packages: [root, 'npm:personal-extension', ...defaults.packages],
    hideThinkingBlock: true, compaction: { enabled: false }, theme: 'light' });
}));

it('validates bootstrap version and command arguments', () => {
  expect(() => checkNode('22.18.0')).toThrow('22.19');
  expect(() => checkNode('20.0.0')).toThrow('22.19');
  expect(() => checkNode('22.19.0')).not.toThrow();
  expect(() => parseArgs(['dev', '--runtime', 'fake'])).toThrow('Unknown option');
  expect(() => parseArgs(['setup', '--artifact'])).toThrow('requires a path');
  expect(() => parseArgs(['setup', '--vram', '1.5'])).toThrow('fraction');
  expect(() => parseArgs(['setup', '--context', 'many'])).toThrow('token count');
  expect(parseArgs(['setup', '--vram', '0.5'])).toMatchObject({ vram: 0.5 });
  expect(parseArgs(['dev', '--project', 'directory with spaces', '--continue'])).toMatchObject({ project: path.resolve('directory with spaces'), continuing: true });
});

it('defaults to full Pi discovery and reserves restrictions for explicit safe mode', () => {
  vi.stubEnv('PI_OFFLINE', '1');
  vi.stubEnv('PI_TELEMETRY', '1');
  try {
    const normal = launchArguments('fixture');
    for (const flag of ['--offline', '--no-tools', '--no-skills', '--no-prompt-templates', '--no-themes', '--no-extensions', '--no-context-files', '--no-approve']) expect(normal).not.toContain(flag);
    const env = piEnvironment('agent');
    expect(env.PI_OFFLINE).toBeUndefined();
    expect(env.PI_TELEMETRY).toBe('1');
    const options = parseArgs(['dev', '--safe-mode', '--continue', '--project', 'space directory']);
    const safe = launchArguments('fixture', options);
    for (const flag of ['--offline', '--no-tools', '--no-skills', '--no-prompt-templates', '--no-themes', '--no-extensions', '--no-context-files', '--no-approve', '--continue']) expect(safe).toContain(flag);
    expect(safe[safe.indexOf('-e') + 1]).toBe(path.join(root, 'extensions/warp.ts'));
    expect(piEnvironment('agent', options)).toMatchObject({ PI_OFFLINE: '1', PI_TELEMETRY: '0' });
  } finally { vi.unstubAllEnvs(); }
});

it('stock Pi discovers skills normally and isolates safe mode while keeping Warp loaded', async () => temporary(async location => {
  await prepareWorkspace(location);
  await writeUmaFixture(path.join(location.state, 'model.uma'));
  await writeJson(location.descriptor, { version: 2, models: [{ artifactPath: path.join(location.state, 'model.uma'), contextWindow: 4096 }] });
  const skill = path.join(location.agent, 'skills/fixture-skill');
  await mkdir(skill, { recursive: true });
  await writeFile(path.join(skill, 'SKILL.md'), '---\nname: fixture-skill\ndescription: Fixture skill for discovery verification\n---\nRead message.txt.\n');
  for (const safeMode of [false, true]) {
    // Offline only in this test; normal discovery remains enabled in the first run.
    const mode = { safeMode, offline: true, rpc: true };
    const rpc = new PiRpc(launchArguments('fixture-family', mode), { cwd: location.project, env: piEnvironment(location.agent, mode) });
    try {
      expect((await rpc.command('get_state')).model.id).toBe('fixture-family');
      const { commands } = await rpc.command('get_commands');
      expect(commands.some(command => command.name === 'warp')).toBe(true);
      expect(commands.some(command => command.name === 'skill:fixture-skill')).toBe(!safeMode);
    } finally { await rpc.close(); }
  }
}), 30000);
