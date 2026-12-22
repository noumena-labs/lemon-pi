import { mkdir, mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { it, expect, vi } from 'vitest';
import { normalizeContext } from '@earendil-works/pi-ai';
import type { ExtensionAPI, ExtensionCommandContext } from '@earendil-works/pi-coding-agent';
import { readCatalog } from '../src/provider/catalog.js';
import { registerWarpCatalog } from '../src/provider/management.js';
import type { WarpConfiguration } from '../src/provider/models.js';
import type { WarpRuntimeHooks } from '../src/runtime/sipp-warp.js';
import { writeUmaFixture } from './uma-fixture.js';
import { FakeRuntime } from './fake-runtime.js';

type Handler = (args: string, ctx: ExtensionCommandContext) => Promise<void>;
type Completions = (prefix: string) => Promise<Array<{ value: string; label: string; description?: string }> | null>;

/** Pi's dialogs, scripted: each select picks the row starting with the next queued label; an empty queue is Esc. */
function scriptedUi() {
  const picks: string[] = [], inputs: string[] = [], confirms: boolean[] = [];
  const menus: Array<{ title: string; options: string[] }> = [];
  const notify = vi.fn(), setStatus = vi.fn();
  const ui = {
    select: vi.fn(async (title: string, options: string[]) => {
      menus.push({ title, options });
      const wanted = picks.shift();
      if (wanted === undefined) return undefined;
      const found = options.find(option => option.startsWith(wanted));
      if (!found) throw new Error(`No "${wanted}" in ${title}: ${options.join(' | ')}`);
      return found;
    }),
    input: vi.fn(async () => inputs.shift()),
    confirm: vi.fn(async () => confirms.length ? confirms.shift()! : true),
    notify, setStatus,
  };
  const messages = () => notify.mock.calls.map(call => String(call[0]));
  const footer = () => setStatus.mock.calls.filter(call => call[0] === 'warp').at(-1)?.[1];
  return { ui, picks, inputs, confirms, menus, notify, messages, footer, last: () => String(notify.mock.lastCall?.[0]), level: () => notify.mock.lastCall?.[1] };
}

/** Registers Warp against scripted dialogs; `pi.setModel` switches the context's model the way Pi does. */
async function registered(dir: string, filename: string, options: { fittedWindow?: number; free?: { window: number }; evicts?: number } = {}) {
  let handler!: Handler, completions!: Completions;
  const handlers = new Map<string, (event: unknown, ctx: unknown) => Promise<void>>();
  const script = scriptedUi();
  // Pi reloads its settings when Warp changes a model's compaction limits.
  const reload = vi.fn(async () => {});
  const ctx = { cwd: dir, hasUI: true, mode: 'tui', isIdle: () => true, getContextUsage: () => ({ tokens: 1200 }), reload, ui: script.ui } as unknown as ExtensionCommandContext;
  const setModel = vi.fn(async (model: { id: string }) => { Object.assign(ctx, { model: { provider: 'warp', id: model.id } }); return true; });
  const pi = { on: (name: string, fn: (event: unknown, ctx: unknown) => Promise<void>) => { handlers.set(name, fn); }, registerProvider: vi.fn(), setModel,
    registerCommand: (_name: string, command: { handler: Handler; getArgumentCompletions: Completions }) => { handler = command.handler; completions = command.getArgumentCompletions; } } as unknown as ExtensionAPI;
  // A fake endpoint that records a load time when it is warmed, as the Sipp runtime does, and fits a pending
  // window to what the "GPU" holds.
  const factory = (configuration: WarpConfiguration, hooks?: WarpRuntimeHooks) => {
    const runtime = new FakeRuntime() as FakeRuntime & { loadMs?: number };
    runtime.warm = async () => { runtime.loadMs = 1500; if (configuration.pendingFit || (configuration.fitted && options.free && configuration.model.contextWindow > options.free.window)) hooks?.onFitted?.(options.free?.window ?? options.fittedWindow ?? 2048);
      if (options.evicts) hooks?.onEvicted?.(options.evicts); };
    return runtime;
  };
  // A 16 GiB desktop card, so /warp info never loads the real runtime.
  const gpu = async () => ({ ordinal: 0, description: 'Fixture GPU', totalBytes: 16 * 2 ** 30, freeBytes: 15 * 2 ** 30, budgetBytes: 14 * 2 ** 30, reserveBytes: 2 ** 30 });
  const integration = registerWarpCatalog(pi, filename, await readCatalog(filename), undefined, { runtimeFactory: factory, gpu });
  return { pi, setModel, reload, handler, completions, handlers, integration, script, ctx, shutdown: () => handlers.get('session_shutdown')!({ type: 'session_shutdown', reason: 'quit' }, ctx) };
}

it('names the selected model everywhere and configures it without an ID', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-management-'));
  const filename = path.join(dir, 'agent/extensions/warp.json');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
  let shutdown: (() => Promise<void>) | undefined;
  try {
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(dir, 'one.uma'), { tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 } } });
    const source = JSON.stringify({ version: 2, models: [{ artifactPath: '../../one.uma', contextWindow: 8192 }] });
    await writeFile(filename, source);
    const downloaded = path.join(dir, 'models/noumenalabs/tiny-uma/tiny.uma');
    await mkdir(path.dirname(downloaded), { recursive: true });
    await writeUmaFixture(downloaded, { family: 'tiny-model', build: 'tiny-build' });
    const warp = await registered(dir, filename);
    shutdown = warp.shutdown;
    // Pi starts the session before any command: Warp sets up the downloaded file, so Pi's /model lists it, and
    // brings Pi's compaction limits in line with the catalog. Nothing loads.
    await warp.handlers.get('session_start')!({ type: 'session_start' }, warp.ctx);
    const { handler, script, ctx } = warp;
    expect(script.messages()).toContain('Warp set up tiny-model from the models folder; it is in /model.');
    const edited = JSON.parse(await readFile(filename, 'utf8'));
    expect(edited.models[1]).toEqual({ id: 'tiny-model', artifactPath: downloaded, fitted: true });
    const listed = JSON.stringify(edited);
    // No Warp model selected: the menu says so, and config offers model and global settings; model settings
    // asks for a model first, then opens its page.
    script.picks.push('config', 'Model settings', '  fixture-family');
    await handler('', ctx);
    expect(script.menus[0]!.title).toBe('Warp · no Warp model selected (Pi is using no model)');
    expect(script.menus[0]!.options.map(option => option.split(/\s+/)[0])).toEqual(['models', 'hub', 'config', 'info', 'help']);
    expect(script.menus[1]!.title).toBe('Settings');
    expect(script.menus[1]!.options.map(option => option.split(/\s{2,}/)[0])).toEqual(['Model settings', 'Global settings']);
    expect(script.messages()).toContain('Pi is using no model, not a Warp model — pick a Warp model to configure.');
    expect(script.menus[2]!.title).toBe('Models · Pi is using no model · /model switches too');
    expect(script.menus[2]!.options.map(option => option.trim().split(/\s+/)[0])).toEqual(['fixture-family', 'tiny-model', 'Add', 'Unlist', 'Delete']);
    expect(warp.setModel).toHaveBeenLastCalledWith(expect.objectContaining({ id: 'fixture-family' }));
    expect(script.messages()).toContain('Using fixture-family.');
    expect(script.menus[3]!.title).toBe('Settings · fixture-family (one.uma) · selected · not loaded');
    expect(script.footer()).toBe('Warp · fixture-family · not loaded');
    // A setting offers its values with its explanation a row away, refuses a bad value without writing, and
    // saves a good one for the selected model.
    script.picks.push('Model settings', 'gpu', 'Enter a CUDA device number'); script.inputs.push('first');
    await handler('config', ctx);
    const gpuMenu = script.menus.find(menu => menu.title.startsWith('fixture-family · gpu: 0'))!;
    expect(gpuMenu.title).toBe('fixture-family · gpu: 0 — CUDA device that runs the model');
    expect(gpuMenu.options.at(-1)).toBe('What does it do?');
    expect(script.level()).toBe('error');
    expect(JSON.stringify(JSON.parse(await readFile(filename, 'utf8')))).toBe(listed);
    script.picks.push('Model settings', 'gpu', 'Enter a CUDA device number'); script.inputs.push('1');
    await handler('config', ctx);
    expect(script.messages()).toContain('Saved fixture-family: gpu 1; context 8,192 tokens (stated).');
    // The page stays open for the next change; Esc goes back to the choice of settings.
    expect(script.menus.at(-2)!.title).toMatch(/^Settings · fixture-family/);
    expect(script.menus.at(-1)!.title).toBe('Settings');
    expect(warp.integration.runtime.configurationFor('fixture-family')?.load).toEqual({ gpu: 1 });
    script.ui.select.mockClear();
    await handler('config gpu reset', ctx);
    expect(script.ui.select).not.toHaveBeenCalled();
    expect(script.last()).toBe('Reset fixture-family: gpu 0; context 8,192 tokens (stated).');
    // A declared tunable is explained on request, offered within its UMA domain, and loaded with.
    script.picks.push('Model settings', 'kv_format', 'What does it do?', '1');
    await handler('config', ctx);
    expect(script.messages().some(text => text.startsWith('kv_format — UMA tuning'))).toBe(true);
    expect(script.menus.find(menu => menu.title.startsWith('fixture-family · kv_format'))!.options).toEqual(['0 — UMA default', '1', 'What does it do?']);
    expect(script.messages()).toContain('Saved fixture-family: kv_format 1; UMA default 0; context 8,192 tokens (stated).');
    expect(warp.integration.runtime.configurationFor('fixture-family')?.load).toEqual({ tuning: { kv_format: 1 } });
    script.picks.push('Model settings', 'kv_format', '0 — UMA default');
    await handler('config', ctx);
    expect(script.messages()).toContain('Reset fixture-family: kv_format 0 (UMA default); context 8,192 tokens (stated).');
    expect(await readFile(filename, 'utf8')).not.toContain('tuning');
    // The menu, info and footer name the model in use.
    await handler('', ctx);
    expect(script.menus.at(-1)!.title).toBe('Warp · using fixture-family (not loaded)');
    expect(script.menus.at(-1)!.options.find(option => option.startsWith('config'))).toContain('Settings for fixture-family');
    await handler('info', ctx);
    expect(script.last()).toContain('Warp · using fixture-family · one.uma');
    expect(script.last()).toContain('Context      1,200 of 8,192 tokens used\n');
    // Switching to the downloaded model loads nothing; its window is fitted at its first load.
    script.picks.push('  tiny-model');
    await handler('models', ctx);
    expect(script.menus.find(menu => menu.title === 'Models · Pi is using fixture-family · /model switches too')!.options[0]).toMatch(/^● fixture-family/);
    expect(script.messages()).toContain('Using tiny-model.');
    expect(script.footer()).toBe('Warp · tiny-model · not loaded');
    await handler('info', ctx);
    expect(script.last()).toContain('Context      fitted to the GPU at the first load (until then 32,768)');
    // Loading fits the window, saves it and moves the footer; the resident model is not loaded twice.
    await handler('config load', ctx);
    expect(script.messages()).toContain("Warp fitted tiny-model's context window to this GPU: 2,048 tokens.");
    expect(script.messages()).toContain('tiny-model is loaded (load 1.5 s); its context window was fitted to this GPU: 2,048 tokens.');
    // Pi's /reload would release the model just loaded, so the reload is left to the user.
    expect(script.last()).toBe("Warp updated Pi's compaction limits for tiny-model. Run /reload to apply them (it unloads tiny-model; the next prompt loads it again).");
    expect(warp.reload).not.toHaveBeenCalled();
    expect((await readCatalog(filename)).document.models[1]).toMatchObject({ fitted: true, contextWindow: 2048 });
    expect(warp.setModel).toHaveBeenLastCalledWith(expect.objectContaining({ id: 'tiny-model', contextWindow: 2048 }));
    expect(warp.integration.runtime.isResident('tiny-model')).toBe(true);
    expect(script.footer()).toBe('Warp · tiny-model · loaded');
    await handler('config unload', ctx);
    expect(script.last()).toBe('Unloaded tiny-model; its GPU memory is free. The next prompt loads it again.');
    expect(script.footer()).toBe('Warp · tiny-model · not loaded');
    // A hand edit to warp.json is picked up by the next /warp command.
    const handEdited = JSON.parse(await readFile(filename, 'utf8'));
    handEdited.models.find((entry: { id: string }) => entry.id === 'tiny-model').contextWindow = 1024;
    await writeFile(filename, JSON.stringify(handEdited));
    await handler('config context', ctx);
    const [window, reloaded] = script.messages().slice(-2);
    expect(window).toContain('Now: 1,024 tokens (fitted to the GPU).');
    expect(reloaded).toBe("Warp updated Pi's compaction limits for tiny-model to fit their context windows; reloading Pi to apply them.");
    // Removing asks which model and confirms; the file stays.
    script.picks.push('  Unlist a model', '  fixture-family');
    await handler('models', ctx);
    expect(script.messages().slice(-2)).toEqual(['Unlisted fixture-family; one.uma was kept.', "Warp updated Pi's compaction limits for fixture-family to fit their context windows; reloading Pi to apply them."]);
    expect((await readCatalog(filename)).configurations.map(config => config.model.id)).toEqual(['tiny-model']);
    // Global settings are a page of their own under config, and say they apply to all models.
    script.picks.push('Global settings', 'preload', 'off');
    await handler('config', ctx);
    expect(script.menus.find(menu => menu.title === 'Global settings (all models)')).toBeDefined();
    expect(script.messages()).toContain('Saved preload: off (on the first prompt only).');
    await handler('frobnicate', ctx);
    expect(script.last()).toContain('Unknown /warp command "frobnicate"');
  } finally { await shutdown?.(); vi.unstubAllEnvs(); await rm(dir, { recursive: true, force: true }); }
});

it('explains a tunable by the description its UMA declares, and completes /warp after Tab', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-option-help-'));
  const filename = path.join(dir, 'warp.json');
  let shutdown: (() => Promise<void>) | undefined;
  try {
    await writeUmaFixture(path.join(dir, 'qwen.uma'), { family: 'qwen38-27b-gsq-rco-iq3s-mtp',
      servingTuning: [{ name: 'kv_format', minimum: 0, maximum: 1, default: 0, description: 'KV cache format: 0 = f16, 1 = q8_0 (about half the bytes per position). A value other than the default misses the baked prompt.' }] });
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ artifactPath: 'qwen.uma', contextWindow: 8192 }] }));
    const warp = await registered(dir, filename);
    shutdown = warp.shutdown;
    Object.assign(warp.ctx, { model: { provider: 'warp', id: 'qwen38-27b-gsq-rco-iq3s-mtp' } });
    warp.script.picks.push('Model settings', 'kv_format', 'What does it do?');
    await warp.handler('config', warp.ctx);
    const help = warp.script.messages().find(text => text.startsWith('kv_format'))!;
    expect(help.split('\n')[0]).toBe('kv_format — KV cache format: 0 = f16, 1 = q8_0 (about half the bytes per position) (UMA tuning)');
    expect(help.split('\n')[1]).toBe('KV cache format: 0 = f16, 1 = q8_0 (about half the bytes per position). A value other than the default misses the baked prompt.');
    expect(help).toContain('When to change it: Use 1 (q8_0)');
    expect(help).not.toContain('Explanation source');
    expect(warp.script.ui.input).not.toHaveBeenCalled();
    // Tab after `/warp ` asks Pi's provider for files; the Warp wrapper answers with subcommands instead.
    let wrap!: (current: unknown) => { getSuggestions: (...args: unknown[]) => Promise<{ items: { value: string }[]; prefix: string } | null>; shouldTriggerFileCompletion(...args: unknown[]): boolean };
    const addAutocompleteProvider = vi.fn(factory => { wrap = factory; });
    await warp.handlers.get('session_start')!({ type: 'session_start' }, { ...warp.ctx, ui: { ...warp.ctx.ui, addAutocompleteProvider } });
    const current = { getSuggestions: vi.fn(async () => ({ items: [{ value: 'file.txt', label: 'file.txt' }], prefix: '' })), applyCompletion: vi.fn(), shouldTriggerFileCompletion: () => false };
    const provider = wrap(current);
    const signal = new AbortController().signal;
    const tab = await provider.getSuggestions(['/warp '], 0, 6, { force: true, signal });
    expect(tab!.prefix).toBe('');
    expect(tab!.items.map(item => item.value)).toEqual(['models ', 'hub ', 'config ', 'info', 'help']);
    expect(provider.shouldTriggerFileCompletion(['/warp '], 0, 6)).toBe(true);
    expect((await provider.getSuggestions(['/warp models q'], 0, 14, { force: true, signal }))!.items.map(item => item.value)).toEqual(['models qwen38-27b-gsq-rco-iq3s-mtp']);
    expect((await warp.completions('config kv'))!.map(item => item.value)).toEqual(['config kv_format ']);
    await provider.getSuggestions(['read @fi'], 0, 8, { force: true, signal });
    expect(current.getSuggestions).toHaveBeenCalledTimes(1);
  } finally { await shutdown?.(); await rm(dir, { recursive: true, force: true }); }
});

it('keeps the loaded model across a replaced session and releases it at quit', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-residency-'));
  const filename = path.join(dir, 'agent/extensions/warp.json');
  try {
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(dir, 'one.uma'));
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ artifactPath: '../../one.uma', contextWindow: 8192 }] }));
    const loads: FakeRuntime[] = [];
    const factory = () => { const runtime = new FakeRuntime([{ type: 'text', delta: 'hi' }]); loads.push(runtime); return runtime; };
    const session = async () => {
      const handlers = new Map<string, (event: unknown, ctx: unknown) => Promise<void>>();
      const pi = { on: (name: string, handler: (event: unknown, ctx: unknown) => Promise<void>) => { handlers.set(name, handler); }, registerProvider: vi.fn(), registerCommand: vi.fn() } as unknown as ExtensionAPI;
      const registered = registerWarpCatalog(pi, filename, await readCatalog(filename), undefined, { runtimeFactory: factory });
      const [model] = registered.integration.provider.getModels();
      expect((await registered.integration.provider.streamSimple(model!, normalizeContext({ messages: [{ role: 'user', content: 'hello', timestamp: 1 }] })).result()).stopReason).toBe('stop');
      return { registered, shutdown: (reason: string) => handlers.get('session_shutdown')!({ type: 'session_shutdown', reason }, {}) };
    };
    const first = await session();
    await first.shutdown('new');
    const second = await session();
    expect(second.registered.runtime).toBe(first.registered.runtime);
    expect(loads).toHaveLength(1);
    expect(loads[0]!.disposed).toBe(false);
    await second.shutdown('quit');
    expect(loads[0]!.disposed).toBe(true);
    const third = await session();
    expect(third.registered.runtime).not.toBe(first.registered.runtime);
    expect(loads).toHaveLength(2);
    await third.shutdown('quit');
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('rejects invalid catalog settings and saves preload and models-dir changes', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-settings-'));
  const filename = path.join(dir, 'warp.json');
  try {
    await writeFile(filename, JSON.stringify({ version: 2, settings: { preload: 'sometimes' }, models: [] }));
    await expect(readCatalog(filename)).rejects.toThrow('settings.preload');
    await writeFile(filename, JSON.stringify({ version: 2, models: [] }));
    const { WarpCatalogService, executeWarpCommand } = await import('../src/provider/commands.js');
    const service = new WarpCatalogService(filename, await readCatalog(filename));
    expect(await executeWarpCommand(['config', 'global'], service, { cwd: dir })).toMatch(/preload\s+tui/);
    await executeWarpCommand(['config', 'global', 'preload', 'off'], service, { cwd: dir });
    await executeWarpCommand(['config', 'global', 'models-dir', 'models'], service, { cwd: dir });
    expect(JSON.parse(await readFile(filename, 'utf8')).settings).toEqual({ preload: 'off', modelsDir: path.resolve('models') });
    await expect(executeWarpCommand(['config', 'global', 'preload', 'maybe'], service, { cwd: dir })).rejects.toThrow('preload must be tui, always, off');
    await executeWarpCommand(['config', 'global', 'preload', 'reset'], service, { cwd: dir });
    expect(JSON.parse(await readFile(filename, 'utf8')).settings).toEqual({ modelsDir: path.resolve('models') });
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('treats the model in use as unselected once it is unlisted, in every menu', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-unlisted-'));
  const filename = path.join(dir, 'agent/extensions/warp.json');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
  let shutdown: (() => Promise<void>) | undefined;
  try {
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(dir, 'one.uma'));
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ artifactPath: '../../one.uma', contextWindow: 8192 }] }));
    const state = await registered(dir, filename);
    shutdown = state.shutdown;
    const { handler, script, ctx } = state;
    await state.handlers.get('session_start')!({ type: 'session_start' }, ctx);
    await handler('models fixture-family', ctx);
    expect(script.last()).toBe('Using fixture-family.');
    await handler('models unlist fixture-family', ctx);
    // Its compaction limits go with it.
    expect(script.messages().slice(-2)).toEqual(['Unlisted fixture-family; one.uma was kept.', "Warp updated Pi's compaction limits for fixture-family to fit their context windows; reloading Pi to apply them."]);
    // Pi still names the unlisted model as its own; Warp no longer looks it up.
    const errors = () => script.notify.mock.calls.filter(call => call[1] === 'error').map(call => String(call[0]));
    for (const command of ['', 'models', 'config', 'info']) await handler(command, ctx);
    expect(errors()).toEqual([]);
    expect(script.menus.find(menu => menu.title.startsWith('Models · '))!.title).toBe('Models · Pi is using warp/fixture-family · /model switches too');
    expect(script.menus.find(menu => menu.title.startsWith('Warp · '))!.title).toBe('Warp · no Warp model selected (Pi is using warp/fixture-family)');
    script.picks.push('Model settings');
    await handler('config', ctx);
    expect(script.messages()).toContain('Pi is using warp/fixture-family, not a Warp model — pick a Warp model to configure.');
    expect(errors()).toEqual([]);
    expect(await state.completions('config ')).not.toBeNull();
  } finally { await shutdown?.(); vi.unstubAllEnvs(); await rm(dir, { recursive: true, force: true }); }
});

it("selects the Warp model Pi started without because Warp's auth had not settled", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-restore-'));
  const filename = path.join(dir, 'agent/extensions/warp.json');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
  let shutdown: (() => Promise<void>) | undefined;
  try {
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(dir, 'one.uma'));
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ artifactPath: '../../one.uma', contextWindow: 8192 }] }));
    const state = await registered(dir, filename);
    shutdown = state.shutdown;
    const start = (ctx: object) => state.handlers.get('session_start')!({ type: 'session_start' }, ctx);
    const placeholder = { provider: 'unknown', id: 'unknown', api: 'unknown' };
    const resumed = { getBranch: () => [{ type: 'model_change', provider: 'warp', modelId: 'fixture-family' }] };
    // A model Pi did resolve stays, whichever provider it belongs to.
    await start({ ...state.ctx, model: { provider: 'other', id: 'other-model' }, sessionManager: resumed });
    expect(state.setModel).not.toHaveBeenCalled();
    // Pi's placeholder: the resumed session's Warp model is selected.
    await start(Object.assign(state.ctx, { model: placeholder, sessionManager: resumed }));
    expect(state.setModel).toHaveBeenLastCalledWith(expect.objectContaining({ provider: 'warp', id: 'fixture-family' }));
    // With no selection in the session, the settings default is.
    state.setModel.mockClear();
    await writeFile(path.join(dir, 'agent/settings.json'), JSON.stringify({ defaultProvider: 'warp', defaultModel: 'fixture-family' }));
    await start(Object.assign(state.ctx, { model: placeholder, sessionManager: { getBranch: () => [] } }));
    expect(state.setModel).toHaveBeenLastCalledWith(expect.objectContaining({ provider: 'warp', id: 'fixture-family' }));
  } finally { await shutdown?.(); vi.unstubAllEnvs(); await rm(dir, { recursive: true, force: true }); }
});

it("keeps Pi's compaction limits in step with each model's window and reloads Pi only between turns", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-compaction-limits-'));
  const filename = path.join(dir, 'agent/extensions/warp.json');
  const settingsPath = path.join(dir, 'agent/settings.json');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
  let shutdown: (() => Promise<void>) | undefined;
  try {
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(dir, 'one.uma'));
    // Another provider's override and other settings stay as they are.
    await writeFile(settingsPath, JSON.stringify({ theme: 'dark', compaction: { modelOverrides: { 'anthropic/claude': { keepRecentTokens: 1 } } } }));
    const state = await registered(dir, filename, { fittedWindow: 9216 });
    shutdown = state.shutdown;
    const { handler, script, ctx, reload } = state;
    const overrides = async () => JSON.parse(await readFile(settingsPath, 'utf8')).compaction.modelOverrides;

    // Set up without a load, Pi plans with the provisional window: it keeps an eighth of it and reserves room
    // for a reply, then reloads to use them.
    await handler(`models add "${path.join(dir, 'one.uma')}"`, ctx);
    expect(await overrides()).toEqual({ 'anthropic/claude': { keepRecentTokens: 1 }, 'warp/fixture-family': { reserveTokens: 12288, keepRecentTokens: 4096 } });
    expect(JSON.parse(await readFile(settingsPath, 'utf8')).theme).toBe('dark');
    expect(reload).toHaveBeenCalledTimes(1);
    expect(script.messages()).toContain("Warp updated Pi's compaction limits for fixture-family to fit their context windows; reloading Pi to apply them.");
    // The first load fits the window, and the limits follow it; Pi is not reloaded while the model is loaded.
    await handler('config --model fixture-family load', ctx);
    expect((await overrides())['warp/fixture-family']).toEqual({ reserveTokens: 1152, keepRecentTokens: 1152 });
    expect(reload).toHaveBeenCalledTimes(1);
    // A stated window updates them too, and unloads the model, so Pi reloads; a command that changes no window reloads nothing.
    await handler('config --model fixture-family context 16384', ctx);
    expect((await overrides())['warp/fixture-family']).toEqual({ reserveTokens: 2048, keepRecentTokens: 2048 });
    expect(reload).toHaveBeenCalledTimes(2);
    await handler('info', ctx);
    expect(reload).toHaveBeenCalledTimes(2);
    // Mid-turn, the limits are saved and the reload is left for later.
    Object.assign(ctx, { isIdle: () => false });
    await handler('models unlist fixture-family', ctx);
    Object.assign(ctx, { isIdle: () => true });
    // The unlist itself refuses mid-turn, so nothing changed yet.
    expect((await overrides())['warp/fixture-family']).toBeDefined();
    await handler('models unlist fixture-family', ctx);
    expect(await overrides()).toEqual({ 'anthropic/claude': { keepRecentTokens: 1 } });
    expect(reload).toHaveBeenCalledTimes(3);
  } finally { await shutdown?.(); vi.unstubAllEnvs(); await rm(dir, { recursive: true, force: true }); }
});

it('saves a window fitted again over the fitted one, never over a stated one, and warns about memory moved out', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-refit-'));
  const filename = path.join(dir, 'agent/extensions/warp.json');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
  let shutdown: (() => Promise<void>) | undefined;
  try {
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(dir, 'one.uma'));
    const entry = { id: 'one', artifactPath: '../../one.uma', contextWindow: 8192 };
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ ...entry, fitted: true }] }));
    const state = await registered(dir, filename, { free: { window: 6144 }, evicts: 300 * 2 ** 20 });
    shutdown = state.shutdown;
    const { handler, script, ctx } = state;
    await handler('config --model one load', ctx);
    expect((await readCatalog(filename)).document.models[0]).toMatchObject({ fitted: true, contextWindow: 6144 });
    expect(script.messages()).toContain("fixture-family's context window of 8,192 tokens no longer fits in the free GPU memory, so Warp fitted it again: 6,144 tokens. If other GPU applications were using the memory, close them and run /warp config context reset to fit a larger one.");
    expect(script.messages()).toContain('fixture-family is loaded (load 1.5 s); its context window was fitted to this GPU: 6,144 tokens.');
    expect(script.messages()).toContain('Windows moved 0.29 GiB of fixture-family out of GPU memory during this response, which makes it slower. Close other GPU applications, or leave more memory free: /warp config gpu-reserve <size> (now 0.50 GiB).');
    // A window the user states replaces the fitted one, and no fit replaces it.
    await handler('config --model one context 8192', ctx);
    await handler('config --model one load', ctx);
    expect((await readCatalog(filename)).document.models[0]!.contextWindow).toBe(8192);
  } finally { await shutdown?.(); vi.unstubAllEnvs(); await rm(dir, { recursive: true, force: true }); }
});
