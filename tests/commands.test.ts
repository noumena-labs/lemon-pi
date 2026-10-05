import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { expect, it, vi } from 'vitest';
import { readCatalog } from '../src/provider/catalog.js';
import { WarpCatalogService, completeWarpArgument, executeWarpCommand, tokenizeWarpArguments, warpUsage } from '../src/provider/commands.js';
import { assertNoActivePi, markPiActive } from '../src/runtime/live-process.js';
import { writeUmaFixture } from './uma-fixture.js';

type Measure = NonNullable<ConstructorParameters<typeof WarpCatalogService>[2]>['measure'];
async function fixture(action: (state: { dir: string; filename: string; artifact: string; fit: ReturnType<typeof vi.fn>; measure: ReturnType<typeof vi.fn> & Measure; service: WarpCatalogService }) => Promise<void>) {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-commands-'));
  const filename = path.join(dir, 'extensions', 'warp.json');
  const artifact = path.join(dir, 'Qwen model.uma');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
  try {
    await writeUmaFixture(artifact, { family: 'qwen38-fixture', checkpoint: 'checkpoint-1', continues: true, tools: true, thinking: true, efforts: ['low', 'medium', 'xhigh'], defaultEffort: 'xhigh', bakedPrompts: [1213],
      sampling: { temperature: 1, top_k: 0, top_p: 0.95 },
      tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 }, mtp_rows: { minimum: 4, maximum: 4, default: 4 }, window: { minimum: 16, maximum: 64, default: 16 } } });
    // A fitted window grows with the decode window and with q8 KV, the way a real fit would change.
    const fit = vi.fn(async (_path: string, _vram: number, load: { tuning?: Record<string, number> } = {}) =>
      ({ gpu: 'fixture GPU', totalBytes: 1024, weightBytes: 64, deviceBytes: 784, contextWindow: 4096 * (load.tuning?.kv_format === 1 ? 2 : 1) }));
    // Window 32 decodes fastest with the same text; 64 is faster still but writes different text.
    const speeds: Record<number, number> = { 16: 50, 32: 60, 64: 70 };
    const measure = vi.fn(async (_path: string, _context: number, _load: unknown, candidates: Record<string, number>[]) =>
      candidates.map(tuning => ({ tuning, decodeTokensPerSecond: speeds[tuning.window!]!, outputTokens: 256, loadMs: 10, text: tuning.window === 64 ? 'other' : 'same' }))) as ReturnType<typeof vi.fn> & Measure;
    const service = new WarpCatalogService(filename, await readCatalog(filename), { fit, measure, gpuKey: async () => 'Fixture GPU · 24 GiB' });
    await action({ dir, filename, artifact, fit, measure, service });
  } finally { vi.unstubAllEnvs(); await rm(dir, { recursive: true, force: true }); }
}

it('leads with the three jobs and rejects what it does not know', async () => fixture(async ({ dir, service }) => {
  const help = await executeWarpCommand([], service, { cwd: dir });
  expect(help).toBe(warpUsage);
  for (const line of ['/warp models [<model>]', '/warp hub [<query>]', '/warp config [<setting> [<value> | reset]]', '--model <model>']) expect(help).toContain(line);
  expect(help).not.toContain('<id>');
  expect(await executeWarpCommand(['help'], service, { cwd: dir })).toBe(help);
  await expect(executeWarpCommand(['pull', 'x/y'], service, { cwd: dir })).rejects.toThrow('Unknown /warp command "pull"');
  expect(tokenizeWarpArguments('models add "D:/two words.uma" --vram 0.5')).toEqual(['models', 'add', 'D:/two words.uma', '--vram', '0.5']);
}));

it('lists, finds and selects models by number, name, file or fragment instead of IDs', async () => fixture(async ({ dir, service, artifact }) => {
  const select = vi.fn(async () => {});
  expect(await executeWarpCommand(['models', 'add', artifact, '--context', '2048'], service, { cwd: dir })).toBe('Set up qwen38-fixture: context 2,048 tokens (stated). Use it with /warp models qwen38-fixture.');
  const second = path.join(dir, 'lfm.uma');
  await writeUmaFixture(second, { family: 'lfm-fixture', build: 'lfm-build' });
  await executeWarpCommand(['models', 'add', second, '--context', '4096'], service, { cwd: dir });
  const listing = await executeWarpCommand(['models'], service, { cwd: dir, selected: 'lfm-fixture' });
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
  expect(await executeWarpCommand(['models', 'remove', 'lfm-q8'], service, { cwd: dir })).toBe('Unlisted lfm-fixture; lfm-q8.uma was kept.');
  expect(await readFile(twin)).toBeDefined();
}));

it('offers downloaded files in the list and sets one up when it is selected', async () => fixture(async ({ dir, service, artifact, fit }) => {
  await executeWarpCommand(['models', 'add', artifact, '--context', '2048'], service, { cwd: dir });
  const downloaded = path.join(dir, 'models/noumenalabs/tiny-uma/tiny-cuda.uma');
  await mkdir(path.dirname(downloaded), { recursive: true });
  await writeUmaFixture(downloaded, { family: 'tiny-model', build: 'tiny-build' });
  const listing = await executeWarpCommand(['models'], service, { cwd: dir });
  expect(listing).toContain(`Downloaded, not set up yet (${path.join(dir, 'models')}):`);
  expect(listing).toMatch(/2 {3}tiny-cuda\.uma/);
  const select = vi.fn(async () => {});
  expect(await executeWarpCommand(['models', '2'], service, { cwd: dir, select })).toBe('Set up tiny-model: context 4,096 tokens (fitted from vram 0.75). Using tiny-model.');
  expect(fit).toHaveBeenCalledWith(downloaded, 0.75, {});
  expect(select).toHaveBeenCalledWith('tiny-model');
  expect(await executeWarpCommand(['models'], service, { cwd: dir })).not.toContain('Downloaded, not set up');
}));

it('configures the selected model without naming it, and another one with --model', async () => fixture(async ({ dir, service, artifact }) => {
  await executeWarpCommand(['models', 'add', artifact, '--context', '2048', ], service, { cwd: dir });
  const env = { cwd: dir, selected: 'qwen38-fixture' };
  const page = await executeWarpCommand(['config'], service, env);
  expect(page.split('\n')[0]).toBe('Settings for qwen38-fixture (the model in use) · Qwen model.uma');
  expect(page).toMatch(/context\s+2,048 tokens \(stated\) — conversation window; prompt and response must fit/);
  expect(page).toMatch(/vram\s+off \(context is stated\) — share of free GPU memory after the weights, used to fit context/);
  expect(page).toMatch(/kv-cache-bytes\s+0 \(off\) — extra GPU memory to keep other branches' prefixes; off is fastest/);
  expect(page).toContain('UMA tuning (declared by the model file):');
  expect(page).toMatch(/kv_format\s+0 \(UMA default\) — UMA tuning; this UMA does not describe it\./);
  expect(page).toMatch(/mtp_rows\s+4 \(fixed\)/);
  expect(page).toMatch(/window\s+16 \(UMA default\) — decode positions per GPU submission/);
  await expect(executeWarpCommand(['config'], service, { cwd: dir })).rejects.toThrow('No Warp model is selected. Pick one with /warp models');
  expect((await executeWarpCommand(['config', '--model', '1'], service, { cwd: dir })).split('\n')[0]).toBe('Settings for qwen38-fixture (not the model in use) · Qwen model.uma');
  const vram = await executeWarpCommand(['config', 'vram'], service, env);
  expect(vram).toContain('vram — share of free GPU memory after the weights, used to fit context');
  expect(vram).toContain('Now: off (context is stated).');
  expect(vram).toContain('Default: 0.75. Allowed: a fraction above 0 and at most 1.');
  expect(vram).toContain('Saving it refits the context window');
  expect(vram).toContain('Change: /warp config vram <value> · reset: /warp config vram reset');
  expect(await executeWarpCommand(['config', '--model', 'qwen', 'max-tokens'], service, { cwd: dir })).toContain('Change: /warp config --model qwen38-fixture max-tokens <value>');
  expect(await executeWarpCommand(['config', 'max-tokens', '1024'], service, env)).toBe('Saved qwen38-fixture: max-tokens 1,024; context 2,048 tokens (stated).');
  expect(await executeWarpCommand(['config', 'vram', '0.5'], service, env)).toBe('Saved qwen38-fixture: vram 0.5; context 4,096 tokens (fitted from vram 0.5).');
  expect(await executeWarpCommand(['config', 'max-tokens', 'reset'], service, env)).toBe('Reset qwen38-fixture: max-tokens 1,024 (auto); context 4,096 tokens (fitted from vram 0.5).');
  await expect(executeWarpCommand(['config', 'kv_format', '2'], service, env)).rejects.toThrow('kv_format must');
  await expect(executeWarpCommand(['config', 'mtp_rows', '5'], service, env)).rejects.toThrow('mtp_rows must');
  await expect(executeWarpCommand(['config', 'bogus', '1'], service, env)).rejects.toThrow('Unknown setting bogus');
  // Names that every object inherits are not settings, presets or preferences.
  await expect(executeWarpCommand(['config', 'constructor', '5'], service, env)).rejects.toThrow('Unknown setting constructor');
  await expect(executeWarpCommand(['config', 'toString'], service, env)).rejects.toThrow('Unknown setting toString');
  await expect(executeWarpCommand(['config', 'preset', 'constructor'], service, env)).rejects.toThrow('Unknown preset constructor');
  await expect(executeWarpCommand(['prefs', 'constructor'], service, env)).rejects.toThrow('Unknown preference constructor');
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

it('sets and resets load settings, refitting a fitted window when they change its size', async () => fixture(async ({ dir, service, artifact, fit, filename }) => {
  await executeWarpCommand(['models', 'add', artifact], service, { cwd: dir });
  expect(fit).toHaveBeenLastCalledWith(artifact, 0.75, {});
  const env = { cwd: dir, selected: 'qwen38-fixture' };
  await executeWarpCommand(['config', 'kv-cache-bytes', '2GiB'], service, env);
  expect(fit).toHaveBeenLastCalledWith(artifact, 0.75, { kvCacheBytes: 2 * 2 ** 30 });
  await executeWarpCommand(['config', 'host-memory', '512MiB'], service, env);
  expect(fit).toHaveBeenCalledTimes(2);
  await executeWarpCommand(['config', 'gpu', '1'], service, env);
  expect(fit).toHaveBeenLastCalledWith(artifact, 0.75, { kvCacheBytes: 2 * 2 ** 30, hostMemoryBytes: 512 * 2 ** 20, gpu: 1 });
  expect(service.catalog.configurations[0]!.load).toEqual({ kvCacheBytes: 2 * 2 ** 30, hostMemoryBytes: 512 * 2 ** 20, gpu: 1 });
  expect(await executeWarpCommand(['config', 'kv-cache-bytes'], service, env)).toContain('Now: 2.00 GiB.');
  for (const name of ['kv-cache-bytes', 'host-memory', 'gpu']) await executeWarpCommand(['config', name, 'reset'], service, env);
  const saved = JSON.parse(await readFile(filename, 'utf8')).models[0];
  expect(saved.kvCacheBytes).toBeUndefined(); expect(saved.hostMemoryBytes).toBeUndefined(); expect(saved.gpu).toBeUndefined();
  await expect(executeWarpCommand(['config', 'host-memory', 'lots'], service, env)).rejects.toThrow('byte count');
  await expect(executeWarpCommand(['config', 'path', 'reset'], service, env)).rejects.toThrow('path has no default');
}));

it('sets and resets UMA tunables, refitting a fitted window and loading with them', async () => fixture(async ({ dir, service, artifact, fit, filename }) => {
  await executeWarpCommand(['models', 'add', artifact], service, { cwd: dir });
  const env = { cwd: dir, selected: 'qwen38-fixture' };
  expect(await executeWarpCommand(['config', 'kv_format', '1'], service, env)).toBe('Saved qwen38-fixture: kv_format 1; UMA default 0; context 8,192 tokens (fitted from vram 0.75).');
  expect(fit).toHaveBeenLastCalledWith(artifact, 0.75, { tuning: { kv_format: 1 } });
  expect(service.catalog.configurations[0]!.load).toEqual({ tuning: { kv_format: 1 } });
  const explained = await executeWarpCommand(['config', 'window'], service, env);
  expect(explained).toContain('window — decode positions per GPU submission (UMA tuning)');
  expect(explained).toContain('Now: 16 (UMA default). Allowed: 16..64; UMA default 16.');
  expect(explained).toContain('Saving it refits the context window');
  // A value equal to the UMA default is the same as none, and saving it changes nothing that needs a fit.
  const fits = fit.mock.calls.length;
  await executeWarpCommand(['config', 'window', '16'], service, env);
  expect(fit).toHaveBeenCalledTimes(fits);
  expect(JSON.parse(await readFile(filename, 'utf8')).models[0].tuning).toEqual({ kv_format: 1 });
  expect(await executeWarpCommand(['config', 'kv_format', 'reset'], service, env)).toBe('Reset qwen38-fixture: kv_format 0 (UMA default); context 4,096 tokens (fitted from vram 0.75).');
  expect(JSON.parse(await readFile(filename, 'utf8')).models[0].tuning).toBeUndefined();
  expect(await executeWarpCommand(['config', 'mtp_rows'], service, env)).toContain('Fixed by this UMA.');
}));

it('tunes the decode window by measurement, keeping the fastest that writes the same text', async () => fixture(async ({ dir, service, artifact, measure, filename }) => {
  await executeWarpCommand(['models', 'add', artifact], service, { cwd: dir });
  const env = { cwd: dir, selected: 'qwen38-fixture' };
  const report = await executeWarpCommand(['config', 'tune'], service, env);
  expect(measure.mock.calls[0]![3]).toEqual([{ window: 16 }, { window: 32 }, { window: 64 }]);
  expect(report).toContain('Tuned qwen38-fixture on Fixture GPU · 24 GiB at context 4,096 (3 loads):');
  expect(report).toMatch(/window 32\s+60\.0 tok\/s decode · kept/);
  expect(report).toMatch(/window 64\s+70\.0 tok\/s decode · different text, not used/);
  expect(report).toContain('Saved window 32: 20% faster decode than 16');
  const saved = JSON.parse(await readFile(filename, 'utf8')).models[0];
  expect(saved).toMatchObject({ tuning: { window: 32 }, tunedOn: 'Fixture GPU · 24 GiB' });
  expect(service.settingValue('qwen38-fixture', 'window')).toBe('32 (tuned); UMA default 16');
  // A hand-set tunable is no longer a measured result.
  await executeWarpCommand(['config', 'kv_format', '1'], service, env);
  expect(JSON.parse(await readFile(filename, 'utf8')).models[0].tunedOn).toBeUndefined();

  // Presets are edits: default clears everything, speed reapplies what was measured on this GPU, context takes the most memory.
  expect(await executeWarpCommand(['config', 'preset', 'default'], service, env)).toBe('Applied the default preset to qwen38-fixture: vram 0.75, kv-cache-bytes 0 (off), UMA tuning defaults; context 4,096 tokens (fitted from vram 0.75).');
  expect(JSON.parse(await readFile(filename, 'utf8')).models[0].tuning).toBeUndefined();
  expect(await executeWarpCommand(['config', 'preset', 'speed'], service, env)).toContain('Applied the speed preset to qwen38-fixture: vram 0.75, kv-cache-bytes 0 (off), window 32;');
  expect(JSON.parse(await readFile(filename, 'utf8')).models[0]).toMatchObject({ tuning: { window: 32 }, tunedOn: 'Fixture GPU · 24 GiB' });
  expect(await executeWarpCommand(['config', 'preset', 'context'], service, env)).toBe('Applied the context preset to qwen38-fixture: vram 1, kv-cache-bytes 0 (off), UMA tuning defaults; context 4,096 tokens (fitted from vram 1). This UMA offers no smaller KV format, so only the memory share changed.');
  expect(await executeWarpCommand(['config', 'preset'], service, env)).toContain('speed    fastest decode');
  await expect(executeWarpCommand(['config', 'preset', 'turbo'], service, env)).rejects.toThrow('Unknown preset turbo; presets: speed, context, default');
}));

it('validates hand-edited tuning against the UMA and reloads manual edits without build-ID gating', async () => fixture(async ({ dir, filename, artifact, service }) => {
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
  original.models[0].artifactIdentity = 'stale-build';
  await writeFile(filename, JSON.stringify(original));
  await service.reload();
  expect(service.models()).toContain('context 2,048 · Qwen model.uma');
  await executeWarpCommand(['config', 'vram', '0.5'], service, { cwd: dir, selected: 'qwen38-fixture' });
  expect(service.models()).toContain('context 4,096 · Qwen model.uma');
  expect(service.catalog.document.models[0]?.artifactIdentity).toBeUndefined();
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
  expect(top.map(item => item.label)).toEqual(['models', 'hub', 'config', 'info', 'prefs', 'help']);
  expect(top.find(item => item.label === 'config')).toMatchObject({ value: 'config ', description: 'Settings of the selected model' });
  expect(await labels('cfg')).toEqual(['config']);
  expect(await complete('zzz')).toBeNull();
  const models = (await complete('models ', { localModels: async () => ['D:/models/two words.uma'] }))!;
  expect(models.map(item => item.label)).toEqual(['qwen38-fixture', 'two words.uma', 'add', 'unlist', 'delete']);
  expect(models[0]!.description).toBe('in use · context 2,048 · Qwen model.uma');
  expect(models[1]!.value).toBe('models "two words.uma"');
  expect((await complete('models add ', { localModels: async () => ['D:/models/two words.uma'] }))!.map(item => item.value)).toEqual(['models add "D:/models/two words.uma"']);
  const settings = (await complete('config '))!;
  expect(settings.slice(0, 7).map(item => item.label)).toEqual(['context', 'vram', 'max-tokens', 'kv-cache-bytes', 'host-memory', 'gpu', 'path']);
  expect(settings[0]).toMatchObject({ value: 'config context ', description: '2,048 tokens (stated) — conversation window; prompt and response must fit' });
  expect(settings.map(item => item.label)).toEqual(expect.arrayContaining(['kv_format', 'details', 'default', 'load', 'unload', '--model']));
  expect(await labels('config vram ')).toEqual(['0.5', '0.75', '0.9', 'reset']);
  expect(await labels('config kv_format ')).toEqual(['0', '1', 'reset']);
  expect(await labels('config window ')).toEqual(['16', '32', '64', 'reset']);
  expect(await labels('config mtp_rows ')).toEqual([]);
  expect(await labels('config preset ')).toEqual(['speed', 'context', 'default']);
  expect((await complete('config kv-cache-bytes a'))!.map(item => item.value)).toEqual(['config kv-cache-bytes auto']);
  expect(await labels('config --model ')).toEqual(['qwen38-fixture']);
  expect(await labels('config --model qwen38-fixture max-tokens ')).toEqual(['auto', 'reset']);
  expect(await labels('hub ', { repos: async () => [{ id: 'noumenalabs/tiny-uma', files: ['tiny-cuda.uma'] }] })).toEqual(['cancel', 'noumenalabs/tiny-uma']);
  expect(await labels('hub noumenalabs/tiny-uma --')).toEqual(['--revision']);
  expect(await labels('prefs preload ')).toEqual(['tui', 'always', 'off', 'reset']);
  expect(await complete('models "unclosed')).toBeNull();
}));
