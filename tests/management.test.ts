import { mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { it, expect, vi } from 'vitest';
import type { ExtensionAPI, ExtensionCommandContext } from '@earendil-works/pi-coding-agent';
import { readCatalog } from '../src/provider/catalog.js';
import { registerWarpCatalog } from '../src/provider/management.js';
import { writeUmaFixture } from './uma-fixture.js';
import { FakeRuntime } from './fake-runtime.js';

it('cancels edits without writes, rejects invalid settings, and reloads changed artifacts', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-management-'));
  const filename = path.join(dir, 'warp.json');
  let integration: ReturnType<typeof registerWarpCatalog> | undefined;
  try {
    await writeUmaFixture(path.join(dir, 'one.uma'), { tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 } } });
    const source = JSON.stringify({ version: 2, models: [{ artifactPath: 'one.uma', contextWindow: 8192 }] });
    await writeFile(filename, source);
    let handler!: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
    let completions!: (prefix: string) => Array<{ value: string }>;
    const pi = { on: vi.fn(), registerProvider: vi.fn(), setModel: vi.fn(async () => true), registerCommand: (_name: string, command: { handler: typeof handler; getArgumentCompletions: typeof completions }) => { handler = command.handler; completions = command.getArgumentCompletions; } } as unknown as ExtensionAPI;
    const fit = vi.fn(async () => ({ gpu: 'fixture GPU', totalBytes: 1000, weightBytes: 100, deviceBytes: 500, contextWindow: 2048 }));
    integration = registerWarpCatalog(pi, filename, await readCatalog(filename), undefined, { runtimeFactory: () => new FakeRuntime(), fit });
    const select = vi.fn(), input = vi.fn(), notify = vi.fn();
    const ctx = { cwd: dir, hasUI: true, isIdle: () => true, ui: { select, input, notify, confirm: vi.fn(async () => true) } } as unknown as ExtensionCommandContext;
    await handler('', ctx);
    expect(notify).toHaveBeenLastCalledWith(expect.stringContaining('/warp info'), 'info');
    await handler('info', ctx);
    expect(notify).toHaveBeenLastCalledWith(expect.stringContaining('Configuration:'), 'info');
    integration.integration.state.last = { model: 'fixture-family', engine: 'Warp', backend: 'cuda',
      profileMatched: false, mode: 'generic', startedAt: 0, status: 'stop', durationMs: 3500,
      firstTokenMs: 110, wallTokensPerSecond: 72, nativeStats: { inputTokens: 73, outputTokens: 256,
        cacheHits: 0, prefillTokens: 73, ttftMs: 90, decodeTokensPerSecond: 78, decodeWindows: 25 } };
    await handler('info', ctx);
    expect(notify.mock.lastCall?.[0]).toContain('First token: 110.0 ms');
    expect(notify.mock.lastCall?.[0]).toContain('Native first token: 90.0 ms');
    expect(notify.mock.lastCall?.[0]).toContain('Pi wall after first token: 72.0 tok/s');
    expect(notify.mock.lastCall?.[0]).toContain('Native decode: 78.0 tok/s');
    expect(notify.mock.lastCall?.[0]).toContain('Native tokens/window: 10.24');
    expect(completions('con').map(item => item.value)).toContain('config');
    select.mockResolvedValueOnce(undefined);
    await handler('config', ctx); expect(await readFile(filename, 'utf8')).toBe(source);
    select.mockResolvedValueOnce('1. fixture-family').mockResolvedValueOnce('UMA: kv_format');
    await handler('config', ctx);
    expect(notify).toHaveBeenLastCalledWith(expect.stringContaining('provides no description or value labels'), 'info');
    expect(input).not.toHaveBeenCalled();
    expect(await readFile(filename, 'utf8')).toBe(source);
    select.mockResolvedValueOnce('1. fixture-family').mockResolvedValueOnce('max-tokens');
    input.mockResolvedValueOnce('999999');
    await handler('config', ctx); expect(await readFile(filename, 'utf8')).toBe(source);
    expect(notify).toHaveBeenLastCalledWith(expect.stringContaining('limits'), 'error');
    select.mockResolvedValueOnce('1. fixture-family').mockResolvedValueOnce('max-tokens'); input.mockResolvedValueOnce('1234');
    await handler('config', ctx);
    expect((await readCatalog(filename)).configurations[0]?.model.maxTokens).toBe(1234);
    expect(integration.runtime.modelFor('fixture-family')?.maxTokens).toBe(1234);
    select.mockClear(); input.mockClear();
    await handler('config fixture-family set max-tokens 1000', ctx);
    expect(select).not.toHaveBeenCalled(); expect(input).not.toHaveBeenCalled();
    expect((await readCatalog(filename)).configurations[0]?.model.maxTokens).toBe(1000);
    await writeUmaFixture(path.join(dir, 'one.uma'), { build: 'rebuilt' });
    // A recorded build identity is informational; a changed artifact remains selectable.
    const catalog = JSON.parse(await readFile(filename, 'utf8')); catalog.models[0].artifactIdentity = 'old-build';
    await writeFile(filename, JSON.stringify(catalog)); await handler('config reload', ctx);
    expect(integration.runtime.modelFor('fixture-family')?.contextWindow).toBe(8192);
    select.mockResolvedValueOnce('1. fixture-family').mockResolvedValueOnce('context');
    input.mockResolvedValueOnce('4096');
    await handler('config', ctx);
    expect((await readCatalog(filename)).configurations[0]?.metadata.artifactIdentity).toBe('rebuilt');
    expect(integration.runtime.modelFor('fixture-family')?.contextWindow).toBe(4096);
    const second = path.join(dir, 'second.uma');
    await writeUmaFixture(second, { build: 'second-build', revision: 'second-revision' });
    input.mockResolvedValueOnce(second);
    await handler('add', ctx);
    expect(fit).toHaveBeenCalledWith(second, 0.75);
    expect((await readCatalog(filename)).configurations.map(config => config.model.id)).toEqual(['fixture-family', 'fixture-family-second-b']);
    select.mockResolvedValueOnce('2. fixture-family-second-b');
    await handler('remove', ctx);
    expect((await readCatalog(filename)).configurations.map(config => config.model.id)).toEqual(['fixture-family']);
    expect(await readFile(second)).toBeDefined();
  } finally { await integration?.integration.dispose(); await rm(dir, { recursive: true, force: true }); }
});

it('shows the Qwen KV formats when that UMA option is selected', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-option-help-'));
  const filename = path.join(dir, 'warp.json');
  let integration: ReturnType<typeof registerWarpCatalog> | undefined;
  try {
    await writeUmaFixture(path.join(dir, 'qwen.uma'), { family: 'qwen38-27b-gsq-rco-iq3s-mtp',
      tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 } } });
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ artifactPath: 'qwen.uma', contextWindow: 8192 }] }));
    let handler!: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
    const pi = { on: vi.fn(), registerProvider: vi.fn(), registerCommand: (_name: string, command: { handler: typeof handler }) => { handler = command.handler; } } as unknown as ExtensionAPI;
    integration = registerWarpCatalog(pi, filename, await readCatalog(filename), undefined, { runtimeFactory: () => new FakeRuntime() });
    const input = vi.fn(), notify = vi.fn();
    const select = vi.fn().mockResolvedValueOnce('1. qwen38-27b-gsq-rco-iq3s-mtp').mockResolvedValueOnce('UMA: kv_format');
    const ctx = { cwd: dir, hasUI: true, isIdle: () => true, ui: { select, input, notify } } as unknown as ExtensionCommandContext;
    await handler('config', ctx);
    expect(notify).toHaveBeenLastCalledWith(expect.stringContaining('1 — ggml q8_0'), 'info');
    expect(notify.mock.lastCall?.[0]).toContain('0 — f16');
    expect(input).not.toHaveBeenCalled();
  } finally { await integration?.integration.dispose(); await rm(dir, { recursive: true, force: true }); }
});
