import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { expect, it, vi } from 'vitest';
import { readCatalog } from '../src/provider/catalog.js';
import { WarpCatalogService, completeWarpArgument, executeWarpCommand, tokenizeWarpArguments, warpUsage } from '../src/provider/commands.js';
import { assertNoActivePi, markPiActive } from '../src/runtime/live-process.js';
import { writeUmaFixture } from './uma-fixture.js';

type Measure = NonNullable<ConstructorParameters<typeof WarpCatalogService>[2]>['measure'];
async function fixture(action: (state: { dir: string; filename: string; artifact: string; measure: ReturnType<typeof vi.fn> & Measure; service: WarpCatalogService }) => Promise<void>) {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-commands-'));
  const filename = path.join(dir, 'extensions', 'warp.json');
  const artifact = path.join(dir, 'Qwen model.uma');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
  try {
    await writeUmaFixture(artifact, { family: 'qwen38-fixture', checkpoint: 'checkpoint-1', continues: true, tools: true, thinking: true, efforts: ['low', 'medium', 'xhigh'], defaultEffort: 'xhigh', bakedPrompts: [1213],
      sampling: { temperature: 1, top_k: 0, top_p: 0.95 },
      tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 }, mtp_rows: { minimum: 4, maximum: 4, default: 4 }, window: { minimum: 16, maximum: 64, default: 16 } } });
    // Window 32 decodes fastest with the same text; 64 is faster still but writes different text.
    const speeds: Record<number, number> = { 16: 50, 32: 60, 64: 70 };
    const measure = vi.fn(async (_path: string, _context: number, _load: unknown, candidates: Record<string, number>[]) =>
      candidates.map(tuning => ({ tuning, decodeTokensPerSecond: speeds[tuning.window!]!, outputTokens: 256, loadMs: 10, text: tuning.window === 64 ? 'other' : 'same' }))) as ReturnType<typeof vi.fn> & Measure;
    const service = new WarpCatalogService(filename, await readCatalog(filename), { measure, gpuKey: async () => 'Fixture GPU · 24 GiB' });
    await action({ dir, filename, artifact, measure, service });
  } finally { vi.unstubAllEnvs(); await rm(dir, { recursive: true, force: true }); }
}
const savedModel = async (filename: string, index = 0) => JSON.parse(await readFile(filename, 'utf8')).models[index];

it('leads with the three jobs and rejects what it does not know', async () => fixture(async ({ dir, service }) => {
  const help = await executeWarpCommand([], service, { cwd: dir });
  expect(help).toBe(warpUsage);
  for (const line of ['/warp models <model>', '/warp hub [<query>]', '/warp config <setting> [<value> | reset]', '/warp config global', '--model <model>', "Pi's /model lists every Warp model"]) expect(help).toContain(line);
  expect(help).not.toContain('<id>');
  expect(await executeWarpCommand(['help'], service, { cwd: dir })).toBe(help);
  await expect(executeWarpCommand(['pull', 'x/y'], service, { cwd: dir })).rejects.toThrow('Unknown /warp command "pull"');
  expect(tokenizeWarpArguments('models add "D:/two words.uma" --context 2048')).toEqual(['models', 'add', 'D:/two words.uma', '--context', '2048']);
}));

it('lists, finds and selects models by number, name, file or fragment instead of IDs', async () => fixture(async ({ dir, service, artifact }) => {
  const select = vi.fn(async () => {});
  expect(await executeWarpCommand(['models', 'add', artifact, '--context', '2048'], service, { cwd: dir })).toBe('Set up qwen38-fixture: context 2,048 tokens (stated). Use it with /model or /warp models qwen38-fixture.');
  const second = path.join(dir, 'lfm.uma');
  await writeUmaFixture(second, { family: 'lfm-fixture', build: 'lfm-build' });
  await executeWarpCommand(['models', 'add', second, '--context', '4096'], service, { cwd: dir });
  const listing = await executeWarpCommand(['models'], service, { cwd: dir, selected: 'lfm-fixture' });
  expect(listing.split('\n')[0]).toBe("Local models (● in use); Pi's /model lists them too:");
  expect(listing).toMatch(/1 {3}qwen38-fixture\s+context 2,048 · Qwen model\.uma/);
  expect(listing).toMatch(/2 ● lfm-fixture\s+context 4,096 · lfm\.uma/);
  for (const reference of ['1', 'qwen38-fixture', 'QWEN38', 'Qwen model.uma', 'qwen model']) expect(service.idOf(reference)).toBe('qwen38-fixture');
  expect(service.idOf('lfm')).toBe('lfm-fixture');
  expect(() => service.idOf('fixture')).toThrow('"fixture" matches several models: 1. qwen38-fixture, 2. lfm-fixture. Use its number or file name.');
  expect(() => service.idOf('zzz')).toThrow('No Warp model matches "zzz". Models: 1. qwen38-fixture, 2. lfm-fixture');
  expect(await executeWarpCommand(['models', 'qwen'], service, { cwd: dir, select })).toBe('Using qwen38-fixture.');
  expect(select).toHaveBeenCalledWith('qwen38-fixture');
  await expect(executeWarpCommand(['models', '2'], service, { cwd: dir })).rejects.toThrow('runs inside Pi');
  // Two builds of one family share a name, so they are told apart by file.
  const twin = path.join(dir, 'lfm-q8.uma');
  await writeUmaFixture(twin, { family: 'lfm-fixture', build: 'q8-build' });
  await executeWarpCommand(['models', 'add', twin, '--context', '4096'], service, { cwd: dir });
  expect(service.reference(1)).toBe('lfm.uma');
  // The first build's ID still names it exactly, as dialogs and Pi pass it back; the shared name alone does not.
  expect(service.idOf('lfm-fixture')).toBe(service.idAt(1));
  expect(service.nameOf(service.idAt(1))).toBe('lfm-fixture');
  expect(() => service.idOf('LFM-Fixture')).toThrow('matches several models');
  expect(service.idOf('lfm-q8.uma')).toBe(service.idAt(2));
  // A number past the list is a downloaded file's, never a fragment of a name such as qwen38.
  expect(() => service.idOf('8')).toThrow('No Warp model matches "8"');
  expect(await executeWarpCommand(['models', 'unlist', 'lfm.uma'], service, { cwd: dir })).toBe('Unlisted lfm-fixture; lfm.uma was kept.');
  expect(await executeWarpCommand(['models', 'unlist', 'lfm-q8'], service, { cwd: dir })).toBe('Unlisted lfm-fixture; lfm-q8.uma was kept.');
  expect(await readFile(twin)).toBeDefined();
  // Files set up from elsewhere are not tracked as unlisted downloads.
  expect(service.settings().unlisted).toBeUndefined();
}));

it('sets up a downloaded file when it is selected, without loading it', async () => fixture(async ({ dir, service, artifact, filename }) => {
  await executeWarpCommand(['models', 'add', artifact, '--context', '2048'], service, { cwd: dir });
  const downloaded = path.join(dir, 'models/noumenalabs/tiny-uma/tiny-cuda.uma');
  await mkdir(path.dirname(downloaded), { recursive: true });
  await writeUmaFixture(downloaded, { family: 'tiny-model', build: 'tiny-build' });
  const listing = await executeWarpCommand(['models'], service, { cwd: dir });
  expect(listing).toContain(`Downloaded, not listed (${path.join(dir, 'models')}):`);
  expect(listing).toMatch(/2 {3}tiny-cuda\.uma/);
  const select = vi.fn(async () => {});
  expect(await executeWarpCommand(['models', '2'], service, { cwd: dir, select })).toBe('Set up tiny-model: context fitted to the GPU at the next load. Using tiny-model.');
  expect(await savedModel(filename, 1)).toEqual({ id: 'tiny-model', artifactPath: downloaded, fitted: true });
  expect(service.catalog.configurations[1]).toMatchObject({ pendingFit: true, model: { contextWindow: 32768 } });
  expect(select).toHaveBeenCalledWith('tiny-model');
  expect(await executeWarpCommand(['models'], service, { cwd: dir })).toMatch(/2 {3}tiny-model\s+context fitted at first load · tiny-cuda\.uma/);
  // The first load measures the window; saving it makes later loads state it.
  expect(await service.recordFit('tiny-model', 6144)).toBe(true);
  expect(await savedModel(filename, 1)).toEqual({ id: 'tiny-model', artifactPath: downloaded, fitted: true, contextWindow: 6144 });
  expect(await service.recordFit('tiny-model', 9999)).toBe(false);
  expect(await executeWarpCommand(['models'], service, { cwd: dir })).not.toContain('Downloaded, not listed');
}));

it('lists every runnable download without loading anything, and keeps unlisted ones off the list', async () => fixture(async ({ dir, service, filename }) => {
  const folder = path.join(dir, 'models/noumenalabs');
  await mkdir(path.join(folder, 'a'), { recursive: true }); await mkdir(path.join(folder, 'b'), { recursive: true }); await mkdir(path.join(folder, 'c'), { recursive: true });
  const first = path.join(folder, 'a/first.uma'), second = path.join(folder, 'b/second.uma'), other = path.join(folder, 'c/other.uma');
  await writeUmaFixture(first, { family: 'first-model', build: 'first-build' });
  await writeUmaFixture(second, { family: 'second-model', build: 'second-build' });
  // A build for another backend cannot run here, so it is not offered in /model.
  await writeUmaFixture(other, { family: 'other-model', build: 'other-build', backend: process.platform === 'darwin' ? 'cuda' : 'metal' });
  await writeFile(path.join(folder, 'a/partial.uma.partial'), 'unfinished');
  expect(await service.syncDownloads()).toEqual(['first-model', 'second-model']);
  expect(service.catalog.configurations.map(config => [config.model.id, config.pendingFit])).toEqual([['first-model', true], ['second-model', true]]);
  expect(await service.syncDownloads()).toEqual([]);
  // Unlisting a download remembers it, so it is not set up again by itself; adding it lists it again.
  expect(await executeWarpCommand(['models', 'unlist', 'second'], service, { cwd: dir })).toBe('Unlisted second-model; second.uma was kept and stays off the list until /warp models add sets it up again.');
  expect(service.settings().unlisted).toEqual([second]);
  expect(await service.syncDownloads()).toEqual([]);
  await executeWarpCommand(['models', 'add', second], service, { cwd: dir });
  expect(service.settings().unlisted).toBeUndefined();
  expect(JSON.parse(await readFile(filename, 'utf8')).settings).toBeUndefined();
}));

it('configures the selected model without naming it, and another one with --model', async () => fixture(async ({ dir, service, artifact }) => {
  await executeWarpCommand(['models', 'add', artifact, '--context', '2048', ], service, { cwd: dir });
  const env = { cwd: dir, selected: 'qwen38-fixture' };
  const page = await executeWarpCommand(['config'], service, env);
  expect(page.split('\n')[0]).toBe('Settings for qwen38-fixture (the model in use) · Qwen model.uma');
  expect(page).toMatch(/context\s+2,048 tokens \(stated\) — conversation window; prompt and response must fit/);
  expect(page).toMatch(/prefix-pool\s+0 \(off\) — GPU memory to keep other branches' prefixes; off is fastest/);
  expect(page).toContain('UMA tuning (declared by the model file):');
  expect(page).toMatch(/kv_format\s+0 \(UMA default\) — UMA tuning; this UMA does not describe it\./);
  expect(page).toMatch(/mtp_rows\s+4 \(fixed\)/);
  expect(page).toMatch(/window\s+16 \(UMA default\) — decode positions per GPU submission/);
  // The global settings follow the model's, so one page shows everything.
  expect(page).toContain('Global settings (all models):');
  expect(page).toMatch(/gpu-reserve\s+0\.50 GiB \(default\) — GPU memory left free for other apps/);
  // With no Warp model selected, config still opens: it says how to pick one and shows the global settings.
  const unselected = await executeWarpCommand(['config'], service, { cwd: dir });
  expect(unselected).toContain('No Warp model is selected. Pick one with /model or /warp models');
  expect(unselected).toContain('Global settings (all models):');
  await expect(executeWarpCommand(['config', 'gpu', '1'], service, { cwd: dir })).rejects.toThrow('No Warp model is selected');
  expect((await executeWarpCommand(['config', '--model', '1'], service, { cwd: dir })).split('\n')[0]).toBe('Settings for qwen38-fixture (not the model in use) · Qwen model.uma');
  expect((await executeWarpCommand(['config', 'model', '--model', '1'], service, { cwd: dir })).split('\n')[0]).toBe('Settings for qwen38-fixture (not the model in use) · Qwen model.uma');
  const context = await executeWarpCommand(['config', 'context'], service, env);
  expect(context).toContain('context — conversation window; prompt and response must fit');
  expect(context).toContain('Now: 2,048 tokens (stated).');
  expect(context).toContain('Default: the largest window that fits the GPU beside the weights, less the gpu-reserve, fitted when the model first loads.');
  expect(context).toContain('Change: /warp config context <value> · reset: /warp config context reset');
  expect(await executeWarpCommand(['config', 'gpu'], service, env)).not.toContain('refits');
  expect(await executeWarpCommand(['config', '--model', 'qwen', 'gpu'], service, { cwd: dir })).toContain('Change: /warp config --model qwen38-fixture gpu <value>');
  expect(await executeWarpCommand(['config', 'gpu', '1'], service, env)).toBe('Saved qwen38-fixture: gpu 1; context 2,048 tokens (stated).');
  expect(await executeWarpCommand(['config', 'context', 'reset'], service, env)).toBe('Reset qwen38-fixture: context fitted to the GPU at the next load.');
  expect(await executeWarpCommand(['config', 'gpu'], service, env)).toContain('Saving it refits the context window at the next load; nothing loads now.');
  expect(await executeWarpCommand(['config', 'gpu', 'reset'], service, env)).toBe('Reset qwen38-fixture: gpu 0; context fitted to the GPU at the next load.');
  await expect(executeWarpCommand(['config', 'kv_format', '2'], service, env)).rejects.toThrow('kv_format must');
  await expect(executeWarpCommand(['config', 'mtp_rows', '5'], service, env)).rejects.toThrow('mtp_rows must');
  await expect(executeWarpCommand(['config', 'bogus', '1'], service, env)).rejects.toThrow('Unknown setting bogus');
  // Names that every object inherits are not settings, presets or global settings.
  await expect(executeWarpCommand(['config', 'constructor', '5'], service, env)).rejects.toThrow('Unknown setting constructor');
  await expect(executeWarpCommand(['config', 'toString'], service, env)).rejects.toThrow('Unknown setting toString');
  await expect(executeWarpCommand(['config', 'preset', 'constructor'], service, env)).rejects.toThrow('Unknown preset constructor');
  await expect(executeWarpCommand(['config', 'global', 'constructor'], service, env)).rejects.toThrow('Unknown global setting constructor');
  const details = await executeWarpCommand(['config', 'details'], service, env);
  expect(details).toContain('Pi model ID: warp/qwen38-fixture (for /model and scripts)');
  expect(details).toContain('baked prompt 1,213 tokens');
  expect(details).toContain("reasoning levels low, medium, xhigh (default xhigh, Pi's high)");
  const setDefault = vi.fn(async () => {});
  expect(await executeWarpCommand(['config', 'default'], service, { ...env, setDefault })).toBe('Pi now starts with qwen38-fixture.');
  await expect(executeWarpCommand(['config', 'load'], service, env)).rejects.toThrow('runs inside Pi');
  const load = vi.fn(async () => 'loaded'), unload = vi.fn(async () => 'unloaded');
  expect(await executeWarpCommand(['config', 'load'], service, { ...env, load, unload })).toBe('loaded');
  expect(load).toHaveBeenCalledWith('qwen38-fixture');
  expect(await executeWarpCommand(['config', 'unload'], service, { ...env, load, unload })).toBe('unloaded');
}));

it('changes global settings under config global or by name alone', async () => fixture(async ({ dir, service, artifact, filename }) => {
  await executeWarpCommand(['models', 'add', artifact, '--context', '2048'], service, { cwd: dir });
  expect(await executeWarpCommand(['config', 'global'], service, { cwd: dir })).toMatch(/^Global settings \(all models\):\n {2}preload\s+tui \(in the interactive terminal \(default\)\) — when the selected model loads/);
  expect(await executeWarpCommand(['config', 'global', 'gpu-reserve'], service, { cwd: dir })).toContain('taken from what is free when it loads');
  expect(await executeWarpCommand(['config', 'global', 'gpu-reserve', '768MiB'], service, { cwd: dir })).toBe('Saved gpu-reserve: 0.75 GiB. It applies at the next load.');
  expect(JSON.parse(await readFile(filename, 'utf8')).settings).toEqual({ gpuReserveBytes: 768 * 2 ** 20 });
  // Every model loads with the reserve, so it is part of each load key.
  expect(service.catalog.configurations[0]!.load).toEqual({ gpuReserveBytes: 768 * 2 ** 20 });
  await expect(executeWarpCommand(['config', 'global', 'gpu-reserve', '256MiB'], service, { cwd: dir })).rejects.toThrow('at least 512MiB');
  await expect(executeWarpCommand(['config', 'gpu-reserve', 'auto'], service, { cwd: dir })).rejects.toThrow('byte count');
  expect(await executeWarpCommand(['config', 'gpu-reserve', 'reset'], service, { cwd: dir })).toBe('Saved gpu-reserve: 0.50 GiB (default). It applies at the next load.');
  expect(service.catalog.configurations[0]!.load).toBeUndefined();
  expect(await executeWarpCommand(['config', 'preload', 'off'], service, { cwd: dir })).toBe('Saved preload: off (on the first prompt only).');
  await expect(executeWarpCommand(['config', 'preload', 'sometimes'], service, { cwd: dir })).rejects.toThrow('preload must be tui, always, off');
  expect(await executeWarpCommand(['config', 'global', 'preload', 'reset'], service, { cwd: dir })).toBe('Saved preload: tui (in the interactive terminal (default)).');
  // The fixture sets SIPP_MODELS_DIR, which wins over the setting, and the value says so.
  expect(await executeWarpCommand(['config', 'models-dir', path.join(dir, 'elsewhere')], service, { cwd: dir })).toBe(`Saved models-dir: ${path.join(dir, 'models')} (from SIPP_MODELS_DIR, which overrides the setting).`);
  expect(service.settings().modelsDir).toBe(path.join(dir, 'elsewhere'));
  await expect(executeWarpCommand(['prefs'], service, { cwd: dir })).rejects.toThrow('Unknown /warp command "prefs"');
}));

it('saves load settings without loading, refitting a fitted window at its next load when they change its size', async () => fixture(async ({ dir, service, artifact, filename }) => {
  await executeWarpCommand(['models', 'add', artifact], service, { cwd: dir });
  expect(await savedModel(filename)).toEqual({ id: 'qwen38-fixture', artifactPath: artifact, fitted: true });
  const env = { cwd: dir, selected: 'qwen38-fixture' };
  await service.recordFit('qwen38-fixture', 4096);
  // The prefix pool and the GPU change what fits, so the window is fitted again.
  await executeWarpCommand(['config', 'prefix-pool', '2GiB'], service, env);
  expect(await savedModel(filename)).toEqual(expect.not.objectContaining({ contextWindow: expect.anything() }));
  await service.recordFit('qwen38-fixture', 4096);
  await executeWarpCommand(['config', 'gpu', '1'], service, env);
  expect((await savedModel(filename)).contextWindow).toBeUndefined();
  expect(service.catalog.configurations[0]!.load).toEqual({ kvCacheBytes: 2 * 2 ** 30, gpu: 1 });
  expect(await executeWarpCommand(['config', 'prefix-pool'], service, env)).toContain('Now: 2.00 GiB.');
  for (const name of ['prefix-pool', 'gpu']) await executeWarpCommand(['config', name, 'reset'], service, env);
  const saved = await savedModel(filename);
  expect(saved.kvCacheBytes).toBeUndefined(); expect(saved.gpu).toBeUndefined();
  await expect(executeWarpCommand(['config', 'prefix-pool', 'lots'], service, env)).rejects.toThrow('byte count');
  await expect(executeWarpCommand(['config', 'host-memory', '2GiB'], service, env)).rejects.toThrow('Unknown setting host-memory');
  await expect(executeWarpCommand(['config', 'path', 'reset'], service, env)).rejects.toThrow('path has no default');
}));

it('sets and resets UMA tunables, refitting a fitted window at its next load', async () => fixture(async ({ dir, service, artifact, filename }) => {
  await executeWarpCommand(['models', 'add', artifact], service, { cwd: dir });
  await service.recordFit('qwen38-fixture', 4096);
  const env = { cwd: dir, selected: 'qwen38-fixture' };
  expect(await executeWarpCommand(['config', 'kv_format', '1'], service, env)).toBe('Saved qwen38-fixture: kv_format 1; UMA default 0; context fitted to the GPU at the next load.');
  expect(service.catalog.configurations[0]!.load).toEqual({ tuning: { kv_format: 1 } });
  const explained = await executeWarpCommand(['config', 'window'], service, env);
  expect(explained).toContain('window — decode positions per GPU submission (UMA tuning)');
  expect(explained).toContain('Now: 16 (UMA default). Allowed: 16..64; UMA default 16.');
  expect(explained).toContain('Saving it refits the context window at the next load');
  // A value equal to the UMA default is the same as none, and saving it keeps the fitted window.
  await service.recordFit('qwen38-fixture', 8192);
  await executeWarpCommand(['config', 'window', '16'], service, env);
  expect(await savedModel(filename)).toMatchObject({ tuning: { kv_format: 1 }, contextWindow: 8192 });
  expect(await executeWarpCommand(['config', 'kv_format', 'reset'], service, env)).toBe('Reset qwen38-fixture: kv_format 0 (UMA default); context fitted to the GPU at the next load.');
  expect((await savedModel(filename)).tuning).toBeUndefined();
  expect(await executeWarpCommand(['config', 'mtp_rows'], service, env)).toContain('Fixed by this UMA.');
}));

it('tunes the decode window by measurement, keeping the fastest that writes the same text', async () => fixture(async ({ dir, service, artifact, measure, filename }) => {
  await executeWarpCommand(['models', 'add', artifact], service, { cwd: dir });
  const env = { cwd: dir, selected: 'qwen38-fixture' };
  // A window still to be fitted is measured by a load first; the shell cannot load, Pi loads once.
  await expect(executeWarpCommand(['config', 'tune'], service, env)).rejects.toThrow('fitted at its first load. Load it once in Pi');
  const load = vi.fn(async (id: string) => { await service.recordFit(id, 4096); return 'qwen38-fixture is loaded.'; });
  const report = await executeWarpCommand(['config', 'tune'], service, { ...env, load });
  expect(load).toHaveBeenCalledTimes(1);
  expect(measure.mock.calls[0]![3]).toEqual([{ window: 16 }, { window: 32 }, { window: 64 }]);
  expect(report).toContain('qwen38-fixture is loaded.\nTuned qwen38-fixture on Fixture GPU · 24 GiB at context 4,096 (3 loads):');
  expect(report).toMatch(/window 32\s+60\.0 tok\/s decode · kept/);
  expect(report).toMatch(/window 64\s+70\.0 tok\/s decode · different text, not used/);
  expect(report).toContain('Saved window 32: 20% faster decode than 16');
  const saved = await savedModel(filename);
  expect(saved).toMatchObject({ tuning: { window: 32 }, tunedOn: 'Fixture GPU · 24 GiB' });
  expect(service.settingValue('qwen38-fixture', 'window')).toBe('32 (tuned); UMA default 16');
  // A hand-set tunable is no longer a measured result.
  await executeWarpCommand(['config', 'kv_format', '1'], service, env);
  expect((await savedModel(filename)).tunedOn).toBeUndefined();

  // Presets are edits: default clears everything, speed reapplies what was measured on this GPU, context shrinks the KV cache.
  expect(await executeWarpCommand(['config', 'preset', 'default'], service, env)).toBe('Applied the default preset to qwen38-fixture: prefix-pool 0 (off), UMA tuning defaults; context fitted to the GPU at the next load.');
  expect((await savedModel(filename)).tuning).toBeUndefined();
  expect(await executeWarpCommand(['config', 'preset', 'speed'], service, env)).toContain('Applied the speed preset to qwen38-fixture: prefix-pool 0 (off), window 32;');
  expect(await savedModel(filename)).toMatchObject({ tuning: { window: 32 }, tunedOn: 'Fixture GPU · 24 GiB' });
  expect(await executeWarpCommand(['config', 'preset', 'context'], service, env)).toBe('Applied the context preset to qwen38-fixture: prefix-pool 0 (off), kv_format 1; context fitted to the GPU at the next load.');
  expect(await savedModel(filename)).toMatchObject({ tuning: { kv_format: 1 } });
  expect(await executeWarpCommand(['config', 'preset'], service, env)).toContain('speed    fastest decode');
  await expect(executeWarpCommand(['config', 'preset', 'turbo'], service, env)).rejects.toThrow('Unknown preset turbo; presets: speed, context, default');
}));

it('validates hand-edited tuning against the UMA and reloads manual edits', async () => fixture(async ({ dir, filename, artifact, service }) => {
  await executeWarpCommand(['models', 'add', artifact, '--context', '2048'], service, { cwd: dir });
  const original = JSON.parse(await readFile(filename, 'utf8'));
  original.models[0].tuning = { kv_format: 1 };
  await writeFile(filename, JSON.stringify(original));
  await service.reload();
  expect(service.catalog.configurations[0]!.load).toEqual({ tuning: { kv_format: 1 } });
  original.models[0].tuning = { no_such_knob: 1 };
  await writeFile(filename, JSON.stringify(original));
  await service.reload();
  expect(service.models()).toContain('This UMA declares no tuning no_such_knob; it declares kv_format, mtp_rows, window');
  original.models[0].tuning = { kv_format: 2 };
  await writeFile(filename, JSON.stringify(original));
  await service.reload();
  expect(service.models()).toContain('kv_format must be an integer');
  delete original.models[0].tuning;
  await writeFile(filename, JSON.stringify(original));
  await service.reload();
  expect(service.models()).toContain('context 2,048 · Qwen model.uma');
  await executeWarpCommand(['config', 'context', 'reset'], service, { cwd: dir, selected: 'qwen38-fixture' });
  expect(service.models()).toContain('context fitted at first load · Qwen model.uma');
}));

it('refuses shell GPU work while Pi is active for the same agent', async () => fixture(async ({ dir }) => {
  const clear = await markPiActive(dir);
  try { await expect(assertNoActivePi(dir)).rejects.toThrow('Pi process'); }
  finally { await clear(); }
  await expect(assertNoActivePi(dir)).resolves.toBeUndefined();
}));

it('completes model names, settings for the selected model, allowed values and Hugging Face repositories', async () => fixture(async ({ dir, service, artifact }) => {
  await executeWarpCommand(['models', 'add', artifact, '--context', '2048'], service, { cwd: dir });
  const complete = (prefix: string, hints = {}) => completeWarpArgument(prefix, service, { selected: 'qwen38-fixture', ...hints });
  const labels = async (prefix: string, hints = {}) => (await complete(prefix, hints))?.map(item => item.label) ?? [];
  const top = (await complete(''))!;
  expect(top.map(item => item.label)).toEqual(['models', 'hub', 'config', 'info', 'help']);
  expect(top.find(item => item.label === 'config')).toMatchObject({ value: 'config ', description: 'Settings: the selected model, and global ones' });
  expect(await labels('cfg')).toEqual(['config']);
  expect(await complete('zzz')).toBeNull();
  const models = (await complete('models ', { localModels: async () => ['D:/models/two words.uma'] }))!;
  expect(models.map(item => item.label)).toEqual(['qwen38-fixture', 'two words.uma', 'add', 'unlist', 'delete']);
  expect(models[0]!.description).toBe('in use · context 2,048 · Qwen model.uma');
  expect(models[1]!.value).toBe('models "two words.uma"');
  expect((await complete('models add ', { localModels: async () => ['D:/models/two words.uma'] }))!.map(item => item.value)).toEqual(['models add "D:/models/two words.uma"']);
  const settings = (await complete('config '))!;
  expect(settings.slice(0, 4).map(item => item.label)).toEqual(['context', 'prefix-pool', 'gpu', 'path']);
  expect(settings[0]).toMatchObject({ value: 'config context ', description: '2,048 tokens (stated) — conversation window; prompt and response must fit' });
  expect(settings.map(item => item.label)).toEqual(expect.arrayContaining(['kv_format', 'details', 'default', 'load', 'unload', 'global', 'preload', 'gpu-reserve', '--model']));
  expect(await labels('config context ')).toEqual(['32768', 'reset']);
  expect(await labels('config kv_format ')).toEqual(['0', '1', 'reset']);
  expect(await labels('config window ')).toEqual(['16', '32', '64', 'reset']);
  expect(await labels('config mtp_rows ')).toEqual([]);
  expect(await labels('config preset ')).toEqual(['speed', 'context', 'default']);
  expect((await complete('config prefix-pool a'))!.map(item => item.value)).toEqual(['config prefix-pool auto']);
  expect(await labels('config --model ')).toEqual(['qwen38-fixture']);
  expect(await labels('config --model qwen38-fixture gpu ')).toEqual(['0', '1', 'reset']);
  expect(await labels('config global ')).toEqual(['preload', 'models-dir', 'gpu-reserve']);
  expect(await labels('config global gpu-reserve ')).toEqual(['1GiB', '2GiB', 'reset']);
  expect(await labels('config preload ')).toEqual(['tui', 'always', 'off', 'reset']);
  expect(await labels('hub ', { repos: async () => [{ id: 'noumenalabs/tiny-uma', files: ['tiny-cuda.uma'] }] })).toEqual(['cancel', 'noumenalabs/tiny-uma']);
  expect(await labels('hub noumenalabs/tiny-uma --')).toEqual(['--revision']);
  expect(await complete('models "unclosed')).toBeNull();
}));

it('explains tunables by the descriptions their UMA declares on the settings page, help, details and completion', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-described-'));
  const filename = path.join(dir, 'extensions', 'warp.json');
  const artifact = path.join(dir, 'described.uma');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
  try {
    await writeUmaFixture(artifact, { family: 'described-fixture', sampling: { temperature: 1 }, servingTuning: [
      { name: 'kv_format', minimum: 0, maximum: 1, default: 0, description: 'KV cache format: 0 = f16, 1 = q8_0 (about half the bytes per position). A value other than the default misses the baked prompt.' },
      { name: 'sample_temp_think', minimum: 0, maximum: 4000, default: 375, description: 'Sampling temperature inside <think>, per mille (375 = 0.375). 0 is greedy.' },
      { name: 'window', minimum: 16, maximum: 64, default: 64, description: 'Decode steps run on the device before the host reads the committed tokens back.' },
    ] });
    const service = new WarpCatalogService(filename, await readCatalog(filename));
    await executeWarpCommand(['models', 'add', artifact, '--context', '2048'], service, { cwd: dir });
    const env = { cwd: dir, selected: 'described-fixture' };
    const page = await executeWarpCommand(['config'], service, env);
    expect(page).toMatch(/kv_format\s+0 \(UMA default\) — KV cache format: 0 = f16, 1 = q8_0 \(about half the bytes per position\)\n/);
    expect(page).toMatch(/sample_temp_think\s*375 \(UMA default\) — Sampling temperature inside <think>, per mille \(375 = 0\.375\)\n/);
    expect(page).toMatch(/window\s+64 \(UMA default\) — Decode steps run on the device before the host reads the committed tokens back\n/);
    const help = await executeWarpCommand(['config', 'sample_temp_think'], service, env);
    expect(help.split('\n').slice(0, 3)).toEqual(['sample_temp_think — Sampling temperature inside <think>, per mille (375 = 0.375) (UMA tuning)',
      'Sampling temperature inside <think>, per mille (375 = 0.375). 0 is greedy.', 'Now: 375 (UMA default). Allowed: 0..4000; UMA default 375.']);
    expect(await executeWarpCommand(['config', 'window'], service, env)).toContain('When to change it: Widen it for faster decode');
    expect(await executeWarpCommand(['config', 'details'], service, env)).toContain(`sampling defaults {"temperature":1} (Warp samples by the UMA's sample_* tuning instead)`);
    const settings = (await completeWarpArgument('config ', service, { selected: 'described-fixture' }))!;
    expect(settings.find(item => item.label === 'kv_format')?.description).toBe('0 (UMA default) — KV cache format: 0 = f16, 1 = q8_0 (about half the bytes per position)');
    expect(await executeWarpCommand(['config', 'preset', 'context'], service, env)).toBe('Applied the context preset to described-fixture: prefix-pool 0 (off), kv_format 1; context fitted to the GPU at the next load.');
  } finally { vi.unstubAllEnvs(); await rm(dir, { recursive: true, force: true }); }
});
