import { mkdtemp, mkdir, rm, writeFile, readFile, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { closeSync, existsSync, openSync, readSync } from 'node:fs';
import path from 'node:path';
import { beforeAll, expect, it, vi } from 'vitest';
import { paths, root, build, readJson, writeJson, checkNode, launchArguments, piEnvironment, dependenciesPresent } from '../scripts/lib/env.mjs';
import { setup, configureModels, launch, parseArgs, setupChoices, registerPackage, configureDevObservability, inspectDevelopment, probeRegistration } from '../scripts/dev.mjs';
import { assessRepositoryAnswer, parseArgs as parseNativeArgs } from '../scripts/native.mjs';
import { writeUmaFixture } from './uma-fixture.ts';
import { PiRpc } from '../scripts/lib/pi-rpc.mjs';
import { nativePath } from '../src/runtime/vendor.js';

beforeAll(async () => { await build(); });

const hostTarget = process.platform === 'darwin' && process.arch === 'arm64' ? 'sipp-server-darwin-arm64'
  : process.platform === 'win32' && process.arch === 'x64' ? 'sipp-server-win32-x64-msvc'
    : process.platform === 'linux' && process.arch === 'x64' ? 'sipp-server-linux-x64-gnu' : undefined;
// CI checks out the native binaries as Git LFS pointers, which setup rightly refuses to install.
const hostBinary = hostTarget && path.join(root, 'vendor/sipp', nativePath(hostTarget));
function isLfsPointer(file) {
  const handle = openSync(file, 'r'), buffer = Buffer.alloc(64);
  try { readSync(handle, buffer, 0, 64, 0); } finally { closeSync(handle); }
  return buffer.toString().startsWith('version https://git-lfs.github.com/spec/v1');
}
const hostBinaryPulled = !!hostBinary && existsSync(hostBinary) && !isLfsPointer(hostBinary);

async function temporary(action) {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-dev space-'));
  try { return await action(paths(dir)); }
  finally {
    if (path.dirname(dir) !== path.resolve(tmpdir()) || !path.basename(dir).startsWith('pi-warp-dev space-')) throw new Error('Unexpected cleanup target');
    await rm(dir, { recursive: true, force: true });
  }
}
const quiet = () => [vi.spyOn(console, 'log').mockImplementation(() => {}), vi.spyOn(console, 'warn').mockImplementation(() => {})];

it.skipIf(!hostBinaryPulled)('sets up a fresh environment and preserves sessions and the catalog on repeat setup', async () => temporary(async location => {
  const spies = quiet();
  try {
    const artifact = path.join(location.root, 'fixture.uma');
    await writeUmaFixture(artifact, { backend: process.platform === 'darwin' ? 'metal' : 'cuda' });
    // Setup loads nothing: the window is fitted to the GPU when Pi first loads the model.
    expect(await setup(location, { artifact })).toBe(0);
    const config = await readJson(location.descriptor);
    expect(config).toEqual({ version: 2, models: [{ id: 'fixture-family', artifactPath: artifact, fitted: true }] });
    const settings = await readJson(path.join(location.agent, 'settings.json'));
    expect(settings.packages).toContain(root);
    // Shared limits from the smallest model's provisional window, and each Warp model's own, which Pi prefers.
    expect(settings.compaction).toEqual({ enabled: true, reserveTokens: 12288, keepRecentTokens: 4096,
      modelOverrides: { 'warp/fixture-family': { reserveTokens: 12288, keepRecentTokens: 4096 } } });
    expect(settings.defaultModel).toBe('fixture-family');
    await writeFile(path.join(location.agent, 'session-sentinel'), 'keep');
    // A repeat setup changes nothing.
    await setup(location, {});
    expect(await readFile(path.join(location.agent, 'session-sentinel'), 'utf8')).toBe('keep');
    expect(await readJson(location.descriptor)).toEqual(config);
    expect((await readJson(path.join(location.agent, 'settings.json'))).packages.filter(entry => entry === root)).toHaveLength(1);
    const before = await readdir(location.agent);
    const report = await inspectDevelopment(location);
    expect(await readdir(location.agent)).toEqual(before);
    expect(report.checks.find(check => check.name === 'Pi Package')?.ok).toBe(true);
    expect(report.checks.find(check => check.name === 'Model file')?.ok).toBe(true);
    expect(report.ready).toBe(true);
  } finally { spies.forEach(spy => spy.mockRestore()); }
}), 60000);

it('drops fitted windows on --refit, keeps a stated window, and loads nothing', async () => temporary(async location => {
  const spies = quiet();
  try {
    const artifact = path.join(location.root, 'fixture.uma');
    await writeUmaFixture(artifact);
    const model = async () => (await readJson(location.descriptor)).models[0];
    expect(await configureModels(location, { artifact })).toBe(0);
    expect(await model()).toEqual({ id: 'fixture-family', artifactPath: artifact, fitted: true });
    await configureModels(location, { context: 2048 });
    expect(await model()).toEqual({ id: 'fixture-family', artifactPath: artifact, contextWindow: 2048 });
    // A stated window survives a repeat setup, an add of the same file and a refit.
    await configureModels(location, {});
    await configureModels(location, { artifact });
    await configureModels(location, { refit: true });
    expect((await model()).contextWindow).toBe(2048);
    // Pi's first load fits the window and saves it; --refit drops it so the next load fits it again.
    const fitted = await readJson(location.descriptor);
    fitted.models[0] = { ...fitted.models[0], fitted: true, contextWindow: 16384 };
    await writeFile(location.descriptor, JSON.stringify(fitted));
    await configureModels(location, {});
    expect((await model()).contextWindow).toBe(16384);
    await configureModels(location, { refit: true });
    expect(await model()).toEqual({ id: 'fixture-family', artifactPath: artifact, fitted: true });
  } finally { spies.forEach(spy => spy.mockRestore()); }
}));

it('keeps the catalog unchanged when a model cannot be refitted', async () => temporary(async location => {
  const original = JSON.stringify({ version: 2, models: [{ artifactPath: path.join(location.root, 'missing.uma'), fitted: true, contextWindow: 8192 }] });
  await mkdir(path.dirname(location.descriptor), { recursive: true });
  await writeFile(location.descriptor, original);
  const [log, warning] = quiet();
  try {
    expect(await configureModels(location, { refit: true })).toBe(1);
    expect(await readFile(location.descriptor, 'utf8')).toBe(original);
    expect(warning).toHaveBeenCalledWith(expect.stringContaining('missing.uma'));
  } finally { log.mockRestore(); warning.mockRestore(); }
}));

it('reports missing setup and configuration', async () => temporary(async location => {
  expect(await dependenciesPresent(location.root)).toBe(false);
  const report = await inspectDevelopment(location);
  expect(report.ready).toBe(false);
  expect(report.checks.find(check => check.name === 'Configuration')?.ok).toBe(false);
  await expect(launch(location, {})).rejects.toThrow('npm run setup');
}));

it('loads the production Pi Package from an unrelated working directory containing spaces', async () => temporary(async location => {
  await registerPackage(location);
  await writeUmaFixture(path.join(location.state, 'missing.uma'), { revision: 'package-fixture' });
  const project = path.join(location.root, 'some project');
  await mkdir(project);
  await writeJson(location.descriptor, { version: 2, models: [{ artifactPath: path.relative(path.dirname(location.descriptor), path.join(location.state, 'missing.uma')), backend: 'cuda', contextWindow: 4096 }] });
  expect(await probeRegistration(location.agent, 'fixture-family', project)).toContain('registered /warp');
}), 30000);

it('registers the package once beside shared observability and uses stable absolute launch paths', async () => temporary(async location => {
  await registerPackage(location);
  await registerPackage(location);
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

it('reconciles shared observability pins and keeps personal settings', async () => temporary(async location => {
  const filename = path.join(location.agent, 'settings.json');
  await writeJson(filename, {
    packages: [root, 'npm:personal-extension',
      'npm:pi-token-speed@0.10.2', { source: 'npm:pi-context-inspector@1.0.0', extensions: [] }],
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
  expect(() => parseArgs(['setup', '--vram', '0.5'])).toThrow('Unknown option');
  expect(() => parseArgs(['setup', '--context', 'many'])).toThrow('token count');
  expect(parseArgs(['setup', '--context', '2048'])).toMatchObject({ context: 2048 });
  expect(parseArgs(['setup', '--refit'])).toMatchObject({ refit: true });
  expect(parseArgs(['dev', '--project', 'directory with spaces', '--continue'])).toMatchObject({ project: path.resolve('directory with spaces'), continuing: true });
  expect(parseNativeArgs([])).toMatchObject({ suites: ['tools', 'repo'] });
  expect(() => parseNativeArgs(['--suite', 'switch'])).toThrow('--artifact');
  expect(() => parseNativeArgs(['--suite', 'bogus'])).toThrow('--suite');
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
  await registerPackage(location);
  await writeUmaFixture(path.join(location.state, 'model.uma'));
  await writeJson(location.descriptor, { version: 2, models: [{ artifactPath: path.join(location.state, 'model.uma'), contextWindow: 4096 }] });
  const skill = path.join(location.agent, 'skills/fixture-skill');
  await mkdir(skill, { recursive: true });
  await writeFile(path.join(skill, 'SKILL.md'), '---\nname: fixture-skill\ndescription: Fixture skill for discovery verification\n---\nRead message.txt.\n');
  for (const safeMode of [false, true]) {
    // Offline only in this test; normal discovery remains enabled in the first run.
    const mode = { safeMode, offline: true, rpc: true };
    const rpc = new PiRpc(launchArguments('fixture-family', mode), { cwd: location.root, env: piEnvironment(location.agent, mode) });
    try {
      expect((await rpc.command('get_state')).model.id).toBe('fixture-family');
      const { commands } = await rpc.command('get_commands');
      expect(commands.some(command => command.name === 'warp')).toBe(true);
      expect(commands.some(command => command.name === 'skill:fixture-skill')).toBe(!safeMode);
    } finally { await rpc.close(); }
  }
}), 30000);

async function promptFixture(action) {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-prompts-'));
  const location = paths(dir);
  await writeJson(location.descriptor, { version: 2, models: [{ id: 'old-model', artifactPath: 'old model.uma', contextWindow: 4096 }] });
  const log = vi.spyOn(console, 'log').mockImplementation(() => {});
  vi.stubEnv('SIPP_SOURCE', path.join(dir, 'sipp'));
  try { await action(location, log); }
  finally {
    vi.unstubAllEnvs();
    log.mockRestore();
    if (path.dirname(dir) !== path.resolve(tmpdir()) || !path.basename(dir).startsWith('pi-warp-prompts-')) throw Error('Unsafe cleanup');
    await rm(dir, { recursive: true, force: true });
  }
}
function answers(...values) { return vi.fn(async () => { if (!values.length) throw Error('Unexpected prompt'); return values.shift(); }); }

it('asks about Sipp and shows the model library while preserving both on No', async () => promptFixture(async (location, log) => {
  const ask = answers('no', 'no'), importer = vi.fn();
  expect(await setupChoices(location, {}, ask, importer)).toEqual({});
  expect(ask.mock.calls[0][0]).toContain('.build');
  expect(ask.mock.calls[1][0]).toContain('Add or reconfigure');
  expect(log).toHaveBeenCalledWith('Model library: old-model');
  expect(importer).not.toHaveBeenCalled();
}));

it('asks about Sipp only when SIPP_SOURCE names a checkout', async () => promptFixture(async location => {
  vi.stubEnv('SIPP_SOURCE', '');
  const ask = answers('no'), importer = vi.fn();
  expect(await setupChoices(location, {}, ask, importer)).toEqual({});
  expect(ask).toHaveBeenCalledOnce();
  expect(ask.mock.calls[0][0]).toContain('Add or reconfigure');
  expect(importer).not.toHaveBeenCalled();
}));

it('imports staged packages and selects a replacement UMA without mutating its descriptor yet', async () => promptFixture(async location => {
  const importer = vi.fn(), ask = answers('yes', 'y', '"new model.uma"');
  expect(await setupChoices(location, {}, ask, importer)).toEqual({ artifact: path.resolve('new model.uma') });
  expect(importer).toHaveBeenCalledWith({ stage: false });
  expect((await readJson(location.descriptor)).models[0].artifactPath).toBe('old model.uma');
}));

it('defaults to keeping existing files, reprompts invalid answers, and supports explicit automation', async () => promptFixture(async location => {
  const importer = vi.fn(), ask = answers('maybe', '', '');
  expect(await setupChoices(location, {}, ask, importer)).toEqual({});
  expect(ask).toHaveBeenCalledTimes(3);
  expect(await setupChoices(location, {}, undefined, importer)).toEqual({});
  expect(importer).not.toHaveBeenCalled();
  const options = parseArgs(['setup', '--update-sipp', '--artifact', 'new.uma']);
  expect(await setupChoices(location, options, undefined, importer)).toEqual(options);
  expect(importer).toHaveBeenCalledOnce();
}));

it('explicit artifact skips replacement questions, and failed import stops setup', async () => promptFixture(async location => {
  const ask = answers('n'), importer = vi.fn();
  expect(await setupChoices(location, { artifact: 'explicit.uma' }, ask, importer)).toEqual({ artifact: 'explicit.uma' });
  expect(ask).toHaveBeenCalledTimes(1);
  importer.mockRejectedValue(new Error('Incomplete staged CUDA package'));
  await expect(setupChoices(location, {}, answers('y'), importer)).rejects.toThrow('Incomplete');
  expect((await readJson(location.descriptor)).models[0].artifactPath).toBe('old model.uma');
}));

it('repository acceptance requires inspection, replay and grounded answers together', () => {
  const final = { type: 'message_end', message: { role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'fact-123 npm run checks' }] } };
  const executed = { type: 'tool_execution_end', toolName: 'read', toolCallId: 'read-1', isError: false };
  const traces = [{ kind: 'sipp-request', data: { request: { input: { messages: [{ role: 'tool', toolName: 'read', toolCallId: 'read-1', content: 'fact-123' }] } } } }];
  expect(assessRepositoryAnswer([executed, final], traces, 'fact-123', ['npm run checks']).passed).toBe(true);
  expect(assessRepositoryAnswer([final], traces, 'fact-123', ['npm run checks']).passed).toBe(false);
  expect(assessRepositoryAnswer([executed, final], [], 'fact-123', ['npm run checks']).passed).toBe(false);
  expect(assessRepositoryAnswer([executed, final], traces, 'other', ['npm run checks']).passed).toBe(false);
  const named = text => ({ ...final, message: { ...final.message, content: [{ type: 'text', text }] } });
  expect(assessRepositoryAnswer([executed, named('fact-123: the `checks` script')], traces, 'fact-123', ['npm run checks']).passed).toBe(true);
  expect(assessRepositoryAnswer([executed, named('fact-123: run the checks')], traces, 'fact-123', ['npm run checks']).passed).toBe(false);
});

it('runs the /warp grammar from the shell, treating Pi\'s startup model as the selected one', async () => temporary(async location => {
  const { main, parseCli } = await import('../scripts/warp-cli.mjs');
  expect(parseCli(['--agent-dir', 'some dir', 'config'], 'default')).toEqual({ agentDir: path.resolve('some dir'), words: ['config'] });
  expect(() => parseCli(['--agent-dir'])).toThrow('--agent-dir requires');
  const out = vi.spyOn(process.stdout, 'write').mockImplementation(() => true), err = vi.spyOn(process.stderr, 'write').mockImplementation(() => true);
  const printed = spy => spy.mock.calls.map(call => String(call[0])).join('');
  const run = (...words) => main(['--agent-dir', location.agent, ...words], location.root);
  try {
    const artifact = path.join(location.root, 'fixture.uma');
    await writeUmaFixture(artifact);
    expect(await run('models', 'add', artifact, '--context', '2048')).toBe(0);
    expect((await readJson(location.descriptor)).models[0]).toMatchObject({ id: 'fixture-family', contextWindow: 2048 });
    // No startup model yet: config says how to pick one and shows the global settings; a model setting needs one.
    expect(await run('config')).toBe(0);
    expect(printed(out)).toContain('No Warp model is selected');
    expect(printed(out)).toContain('Global settings (all models):');
    expect(await run('config', 'prefix-pool', '1GiB')).toBe(2);
    expect(printed(err)).toContain('No Warp model is selected');
    expect(await run('config', '--model', '1', 'gpu', '1')).toBe(0);
    expect(printed(out)).toContain('Saved fixture-family: gpu 1');
    // Selecting a model from the shell makes it Pi's startup model, which config then acts on.
    expect(await run('models', 'fixture')).toBe(0);
    expect((await readJson(path.join(location.agent, 'settings.json'))).defaultModel).toBe('fixture-family');
    expect(await run('config')).toBe(0);
    expect(printed(out)).toContain("Settings for fixture-family (Pi's startup model) · fixture.uma");
    expect(await run('config', 'preload', 'off')).toBe(0);
    expect((await readJson(location.descriptor)).settings).toEqual({ preload: 'off' });
    expect(await run('config', 'global', 'gpu-reserve', '1GiB')).toBe(0);
    expect(printed(out)).toContain(`Saved to ${location.descriptor}`);
    expect((await readJson(location.descriptor)).settings).toEqual({ preload: 'off', gpuReserveBytes: 2 ** 30 });
    expect(await run('config', 'load')).toBe(2);
    expect(printed(err)).toContain('runs inside Pi');
  } finally { out.mockRestore(); err.mockRestore(); }
}));
