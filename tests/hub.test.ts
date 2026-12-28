import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { readCatalog } from '../src/provider/catalog.js';
import type { ExtensionAPI, ExtensionCommandContext } from '@earendil-works/pi-coding-agent';
import { WarpCatalogService, executeWarpCommand } from '../src/provider/commands.js';
import { registerWarpCatalog } from '../src/provider/management.js';
import { FakeRuntime } from './fake-runtime.js';
import { parseRepoSpec, searchModels } from '../src/hub/hf-api.js';
import { buildName, hostTargets, offeredBuilds, parseNvidiaGpus, unsupportedHost } from '../src/hub/target.js';
import { fitVerdict, resolvePull } from '../src/hub/pull.js';
import { readRemoteUmaMetadata } from '../src/hub/remote-uma.js';
import { downloadFile } from '../src/hub/download.js';
import { modelPath, partialPath } from '../src/hub/models-dir.js';
import { readUmaMetadata } from '../src/runtime/uma.js';
import { umaFixture } from './uma-fixture.js';
import { fixtureRevision, startHubFixture, type HubFixture } from './hf-server.js';

let hub: HubFixture, dir: string;
const small = umaFixture({ family: 'tiny-model', tools: true, weightBytes: 64 * 1024 });
const large = umaFixture({ family: 'large-model', weightBytes: 8 * 2 ** 20 });
const other = umaFixture({ family: 'tiny-model', build: 'q8-build', weightBytes: 32 * 1024 });
const gpu = { ordinal: 0, description: 'Fixture GPU', totalBytes: 24 * 2 ** 30, freeBytes: 23 * 2 ** 30, budgetBytes: 19 * 2 ** 30, reserveBytes: 4 * 2 ** 30 };

beforeEach(async () => {
  dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-hub-'));
  hub = await startHubFixture({
    'noumenalabs/tiny-uma': { 'tiny-cuda.uma': small },
    'noumenalabs/large-uma': { 'large-cuda.uma': large },
    'noumenalabs/variants-uma': { 'f16/tiny-f16-cuda.uma': small, 'q8/tiny-q8-cuda.uma': other },
    'noumenalabs/gguf-only': {},
    'noumenalabs/multi-uma': { 'tiny/tiny-cuda.uma': small, 'tiny/tiny-m4-metal.uma': small, 'tiny/tiny-m5-metal.uma': small },
    'noumenalabs/metal-only': { 'tiny/tiny-m5-metal.uma': small },
    'elsewhere/stated-uma': { 'stated-cuda.uma': umaFixture({ targetClass: 'cuda-ptx80' }) },
    'noumenalabs/older-only': { 'tiny/tiny-m4-metal.uma': small },
  });
  vi.stubEnv('HF_ENDPOINT', hub.url);
  vi.stubEnv('WARP_HUB_TARGET', 'cuda');
  vi.stubEnv('SIPP_MODELS_DIR', path.join(dir, 'models'));
});
afterEach(async () => { vi.unstubAllEnvs(); await hub.close(); await rm(dir, { recursive: true, force: true }); });

async function service() {
  const filename = path.join(dir, 'agent/extensions/warp.json');
  return { filename, service: new WarpCatalogService(filename, await readCatalog(filename)) };
}

it('parses repository specs and lists only repositories with .uma files', async () => {
  expect(parseRepoSpec('noumenalabs/tiny-uma')).toEqual({ repo: 'noumenalabs/tiny-uma' });
  expect(parseRepoSpec('hf://noumenalabs/variants-uma/q8/tiny-q8-cuda.uma')).toEqual({ repo: 'noumenalabs/variants-uma', file: 'q8/tiny-q8-cuda.uma' });
  expect(() => parseRepoSpec('noumenalabs')).toThrow('Expected');
  expect(() => parseRepoSpec('noumenalabs/tiny-uma/../escape.uma')).toThrow('Not a repository');
  // A models folder at a drive or filesystem root already ends with the separator.
  const root = path.parse(dir).root;
  expect(modelPath(root, 'noumenalabs/tiny-uma', 'tiny-cuda.uma')).toBe(path.join(root, 'noumenalabs', 'tiny-uma', 'tiny-cuda.uma'));
  expect((await searchModels()).map(repo => repo.id).sort()).toEqual(['noumenalabs/large-uma', 'noumenalabs/multi-uma', 'noumenalabs/tiny-uma', 'noumenalabs/variants-uma']);
  const { service: catalog } = await service();
  expect(await executeWarpCommand(['hub', 'tiny'], catalog, { cwd: dir })).toContain('noumenalabs/tiny-uma: tiny-cuda.uma');
  expect(await executeWarpCommand(['hub'], catalog, { cwd: dir })).toContain('Download one with /warp hub <org/repo>');
});

it('previews sealed metadata with range requests, reading a small fraction of the artifact', async () => {
  const url = `${hub.url}/noumenalabs/large-uma/resolve/${fixtureRevision}/large-cuda.uma`;
  const local = path.join(dir, 'large.uma');
  await writeFile(local, large);
  expect(await readRemoteUmaMetadata(url, large.length)).toEqual(await readUmaMetadata(local));
  expect(hub.served()).toBeLessThan(64 * 1024);
  hub.faults.ignoreRange = true;
  await expect(readRemoteUmaMetadata(url, large.length)).rejects.toThrow('must support byte ranges');
});

const chunk = 2 ** 20;
/** Bytes the listed chunks of `size` hold. */
const chunkBytes = (done: number[], size: number) => done.reduce((total, index) => total + Math.min(size, (index + 1) * chunk) - index * chunk, 0);
async function largeOptions(target: string) {
  const { createHash } = await import('node:crypto');
  const sha256 = createHash('sha256').update(large).digest('hex');
  return { url: `${hub.url}/noumenalabs/large-uma/resolve/${fixtureRevision}/large-cuda.uma`, target, size: large.length, sha256,
    source: { repo: 'noumenalabs/large-uma', revision: fixtureRevision, file: 'large-cuda.uma' }, chunkBytes: chunk, connections: 4, retryDelayMs: 1 };
}

it('downloads byte ranges over parallel connections and resumes only the chunks still missing', async () => {
  const target = path.join(dir, 'models/large.uma');
  const options = await largeOptions(target);
  hub.faults.throttleMs = 5;
  const controller = new AbortController();
  await expect(downloadFile({ ...options, signal: controller.signal, onProgress: progress => { if (progress.received > 4 * chunk) controller.abort(); } })).rejects.toThrow();
  expect(hub.peakConnections()).toBe(4);
  const record = JSON.parse(await readFile(`${partialPath(target)}.json`, 'utf8'));
  expect(record).toMatchObject({ identity: JSON.stringify({ size: large.length, sha256: options.sha256 }), chunkBytes: chunk });
  expect(record.done.length).toBeGreaterThan(0);
  expect(record.done.length).toBeLessThan(Math.ceil(large.length / chunk));
  delete hub.faults.throttleMs;
  const before = hub.served(), asked = hub.ranges.length;
  const phases = new Set<string>();
  await downloadFile({ ...options, onProgress: progress => { phases.add(progress.phase); } });
  // A finished chunk is never fetched again; every request names one chunk's range.
  expect(hub.served() - before).toBe(large.length - chunkBytes(record.done, large.length));
  expect(hub.ranges.slice(asked).every(range => /^bytes=\d+-\d+$/.test(range))).toBe(true);
  expect(phases.has('downloading')).toBe(true);
  expect(Buffer.compare(await readFile(target), large)).toBe(0);
  expect(JSON.parse(await readFile(`${target}.json`, 'utf8'))).toMatchObject({ repo: 'noumenalabs/large-uma', sha256: options.sha256, size: large.length });
  await expect(stat(`${partialPath(target)}.json`)).rejects.toThrow();

  // A partial from before downloads ran in parallel holds a prefix and records the identity alone; its whole chunks are kept.
  const legacy = path.join(dir, 'models/legacy.uma');
  await writeFile(partialPath(legacy), large.subarray(0, 3 * chunk + 100));
  await writeFile(`${partialPath(legacy)}.json`, JSON.stringify({ size: large.length, sha256: options.sha256 }));
  const legacyBefore = hub.served();
  await downloadFile({ ...options, target: legacy });
  expect(hub.served() - legacyBefore).toBe(large.length - 3 * chunk);
  expect(Buffer.compare(await readFile(legacy), large)).toBe(0);
});

it('retries a dropped range before giving up, and reads a server without ranges in one stream', async () => {
  const target = path.join(dir, 'models/dropped.uma');
  const options = await largeOptions(target);
  hub.faults.dropAfter = chunk / 2;
  await expect(downloadFile(options)).rejects.toThrow();
  // The first range was tried four times before the download gave up, keeping its partial for the next attempt.
  expect(hub.ranges.filter(range => range === `bytes=0-${chunk - 1}`)).toHaveLength(4);
  expect(JSON.parse(await readFile(`${partialPath(target)}.json`, 'utf8')).done).not.toContain(0);
  delete hub.faults.dropAfter;
  // A server that ignores Range answers with the whole file: the partial is rewritten from the start, not spliced.
  hub.faults.ignoreRange = true;
  await downloadFile(options);
  expect(Buffer.compare(await readFile(target), large)).toBe(0);
  delete hub.faults.ignoreRange;
  const fresh = path.join(dir, 'models/no-ranges.uma');
  hub.faults.ignoreRange = true;
  await downloadFile({ ...options, target: fresh });
  expect(Buffer.compare(await readFile(fresh), large)).toBe(0);
});

it('starts over a partial of other bytes, and deletes a download that fails its sha256', async () => {
  // A partial of other bytes (another revision, or a file updated since) is started over, never spliced.
  const target = path.join(dir, 'models/other.uma');
  const options = await largeOptions(target);
  hub.faults.dropAfter = chunk / 2;
  await expect(downloadFile({ ...options, sha256: 'f'.repeat(64) })).rejects.toThrow();
  delete hub.faults.dropAfter;
  const before = hub.served();
  await downloadFile(options);
  expect(hub.served() - before).toBe(large.length);
  expect(Buffer.compare(await readFile(target), large)).toBe(0);
  await expect(stat(`${partialPath(target)}.json`)).rejects.toThrow();
  hub.faults.corrupt = true;
  const corrupt = path.join(dir, 'models/corrupt.uma');
  await expect(downloadFile({ ...options, target: corrupt })).rejects.toThrow('does not match its published sha256');
  await expect(stat(partialPath(corrupt))).rejects.toThrow();
  await expect(stat(`${partialPath(corrupt)}.json`)).rejects.toThrow();
});

it('keeps a cancelled partial and refuses a concurrent transfer of the same file', async () => {
  const url = `${hub.url}/noumenalabs/large-uma/resolve/${fixtureRevision}/large-cuda.uma`;
  const target = path.join(dir, 'models/large.uma');
  const controller = new AbortController();
  const options = { url, target, size: large.length, source: { repo: 'noumenalabs/large-uma', revision: fixtureRevision, file: 'large-cuda.uma' } };
  hub.faults.throttleMs = 5;
  let holding!: () => void;
  const locked = new Promise<void>(resolve => { holding = resolve; });
  const first = downloadFile({ ...options, signal: controller.signal, onProgress: progress => { holding(); if (progress.received > 2 ** 20) controller.abort(); } });
  // Progress means the first transfer holds the lock.
  await locked;
  await expect(downloadFile(options)).rejects.toThrow('already being downloaded');
  await expect(first).rejects.toThrow();
  expect((await stat(partialPath(target))).size).toBeGreaterThan(0);
  delete hub.faults.throttleMs;
  await downloadFile(options);
  expect(Buffer.compare(await readFile(target), large)).toBe(0);
});

it('downloads into the shared models folder and sets it up without loading it, ready to use', async () => {
  const { service: catalog } = await service();
  const confirm = vi.fn(async (_message: string) => true);
  const useDownloaded = vi.fn(async (id: string) => `Now using ${id}.`);
  const result = await executeWarpCommand(['hub', 'noumenalabs/tiny-uma'], catalog, { cwd: dir, useDownloaded, hub: { confirm, gpu: async () => gpu } });
  const target = path.join(dir, 'models/noumenalabs/tiny-uma/tiny-cuda.uma');
  expect(result).toBe(`Downloaded and verified tiny-cuda.uma (0.00 GiB) to ${path.dirname(target)}. Now using tiny-model.`);
  expect(confirm.mock.calls[0]![0]).toContain('Fits: Weights');
  expect(useDownloaded).toHaveBeenCalledWith('tiny-model');
  // Set up, not loaded: its window is fitted at its first load.
  expect(catalog.catalog.document.models).toEqual([{ id: 'tiny-model', artifactPath: target, fitted: true }]);
  expect(catalog.catalog.configurations[0]!.pendingFit).toBe(true);
  expect(await executeWarpCommand(['models'], catalog, { cwd: dir })).toMatch(/1 {3}tiny-model\s+context fitted at first load · tiny-cuda\.uma/);
  expect(await catalog.details('tiny-model')).toContain(`From: noumenalabs/tiny-uma/tiny-cuda.uma @ ${fixtureRevision.slice(0, 12)} (sha256 verified)`);
  const served = hub.served();
  expect(await executeWarpCommand(['hub', 'noumenalabs/tiny-uma'], catalog, { cwd: dir, useDownloaded })).toContain('Already downloaded tiny-cuda.uma');
  expect(hub.served() - served).toBeLessThan(small.length);
  expect(useDownloaded).toHaveBeenCalledTimes(2);
  expect(catalog.catalog.document.models).toHaveLength(1);
});

it('asks for a variant, honors a declined confirmation, and refuses weights the GPU cannot hold', async () => {
  const { service: catalog } = await service();
  await expect(executeWarpCommand(['hub', 'noumenalabs/variants-uma'], catalog, { cwd: dir })).rejects.toThrow('q8/tiny-q8-cuda.uma');
  const choose = vi.fn(async (files: { path: string }[]) => files.find(file => file.path.startsWith('q8/')) as never);
  expect(await executeWarpCommand(['hub', 'noumenalabs/variants-uma', '--revision', 'main'], catalog, { cwd: dir, hub: { choose } })).toContain('Downloaded and verified tiny-q8-cuda.uma');
  expect(await executeWarpCommand(['hub', 'noumenalabs/tiny-uma'], catalog, { cwd: dir, hub: { confirm: async () => false } })).toContain('nothing was downloaded');
  const tinyGpu = { ...gpu, totalBytes: 4 * 2 ** 20, freeBytes: 4 * 2 ** 20, budgetBytes: 2 ** 20 };
  await expect(executeWarpCommand(['hub', 'noumenalabs/large-uma'], catalog, { cwd: dir, hub: { gpu: async () => tinyGpu } })).rejects.toThrow('Refused');
  await expect(executeWarpCommand(['hub', 'noumenalabs/tiny-uma', '--bogus'], catalog, { cwd: dir })).rejects.toThrow('Usage: /warp hub');
  await expect(executeWarpCommand(['hub', 'cancel'], catalog, { cwd: dir })).rejects.toThrow('press Ctrl+C');
  hub.faults.rateLimit = true;
  await expect(executeWarpCommand(['hub', 'noumenalabs/tiny-uma'], catalog, { cwd: dir })).rejects.toThrow('rate limit');
  await expect(executeWarpCommand(['hub'], catalog, { cwd: dir })).rejects.toThrow('rate limit');
  hub.faults.rateLimit = false;
  await expect(executeWarpCommand(['hub', 'noumenalabs/missing'], catalog, { cwd: dir })).rejects.toThrow();
});

it('downloads in the background inside Pi and cancels on request, keeping the partial', async () => {
  const filename = path.join(dir, 'agent/extensions/warp.json');
  let handler!: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
  const handlers = new Map<string, (event: unknown, ctx: unknown) => Promise<void>>();
  const pi = { on: (name: string, fn: (event: unknown, ctx: unknown) => Promise<void>) => { handlers.set(name, fn); }, registerProvider: vi.fn(), setModel: vi.fn(async () => true),
    registerCommand: (_name: string, command: { handler: typeof handler }) => { handler = command.handler; } } as unknown as ExtensionAPI;
  registerWarpCatalog(pi, filename, await readCatalog(filename), undefined, { runtimeFactory: () => new FakeRuntime() });
  const notify = vi.fn(), setStatus = vi.fn();
  const ctx = { cwd: dir, hasUI: false, mode: 'rpc', isIdle: () => true, reload: vi.fn(async () => {}), ui: { notify, setStatus } } as unknown as ExtensionCommandContext;
  const settled = (text: string) => vi.waitFor(() => expect(notify.mock.calls.map(call => String(call[0])).some(message => message.includes(text))).toBe(true), { timeout: 10_000 });
  await handler('hub cancel', ctx);
  expect(notify).toHaveBeenLastCalledWith('No Warp download is running.', 'info');
  await handler('hub noumenalabs/tiny-uma', ctx);
  expect(notify.mock.calls[1]![0]).toContain('Downloading noumenalabs/tiny-uma.');
  await settled('Downloaded and verified tiny-cuda.uma');
  // Set up and used at once; nothing loads in RPC mode until the first prompt.
  await settled('Now using tiny-model; it loads on the first prompt');
  expect((await readCatalog(filename)).document.models).toEqual([expect.objectContaining({ id: 'tiny-model', fitted: true })]);
  expect(pi.setModel).toHaveBeenCalledWith(expect.objectContaining({ id: 'tiny-model', provider: 'warp' }));
  hub.faults.throttleMs = 20;
  await handler('hub noumenalabs/large-uma', ctx);
  await vi.waitFor(() => expect(setStatus.mock.calls.some(call => call[0] === 'warp-download' && String(call[1]).includes('downloading noumenalabs/large-uma'))).toBe(true), { timeout: 10_000 });
  await handler('hub noumenalabs/tiny-uma', ctx);
  expect(notify).toHaveBeenLastCalledWith('Warp is already downloading noumenalabs/large-uma; /warp hub cancel stops it.', 'error');
  await handler('hub cancel', ctx);
  await settled('Download of noumenalabs/large-uma cancelled. The partial download is kept');
  expect((await stat(partialPath(path.join(dir, 'models/noumenalabs/large-uma/large-cuda.uma')))).size).toBeGreaterThan(0);
  await handlers.get('session_shutdown')!({ type: 'session_shutdown', reason: 'quit' }, ctx);
});

it('deletes a downloaded model, set up or not, with its provenance and partial, then downloads it again', async () => {
  const { service: catalog } = await service();
  const target = path.join(dir, 'models/noumenalabs/tiny-uma/tiny-cuda.uma');
  await executeWarpCommand(['hub', 'noumenalabs/tiny-uma'], catalog, { cwd: dir });
  await executeWarpCommand(['models', 'tiny-cuda'], catalog, { cwd: dir, select: async () => {} });
  await writeFile(partialPath(target), 'stale');
  expect(await executeWarpCommand(['models', 'delete', 'tiny-model'], catalog, { cwd: dir }))
    .toBe(`Deleted tiny-model and removed it from Warp; freed 0.00 GiB in ${path.dirname(target)}.`);
  for (const file of [target, `${target}.json`, partialPath(target)]) await expect(stat(file)).rejects.toThrow();
  expect((await readCatalog(catalog.filename)).document.models).toEqual([]);
  expect(await executeWarpCommand(['hub', 'noumenalabs/tiny-uma'], catalog, { cwd: dir })).toContain('Downloaded and verified tiny-cuda.uma');
  // A download is set up as it finishes, so it is deleted as a model; a cancelled download by its file name.
  expect(await executeWarpCommand(['models', 'delete', 'tiny-cuda'], catalog, { cwd: dir })).toMatch(/^Deleted tiny-model and removed it from Warp; freed/);
  const cancelled = path.join(dir, 'models/noumenalabs/large-uma/large-cuda.uma');
  await mkdir(path.dirname(cancelled), { recursive: true });
  await writeFile(partialPath(cancelled), 'partial'); await writeFile(`${partialPath(cancelled)}.json`, '{}');
  expect(await executeWarpCommand(['models', 'delete', 'large-cuda.uma'], catalog, { cwd: dir })).toMatch(/^Deleted large-cuda\.uma; freed/);
  await expect(stat(partialPath(cancelled))).rejects.toThrow();
  await expect(executeWarpCommand(['models', 'delete', 'large-cuda.uma'], catalog, { cwd: dir })).rejects.toThrow('No Warp model matches');
  await expect(executeWarpCommand(['models', 'delete'], catalog, { cwd: dir })).rejects.toThrow('Usage: /warp models delete <model>');
});

it('says how to restore a missing model file, and deletes only unheld files inside the models folder', async () => {
  const { service: catalog, filename } = await service();
  const target = path.join(dir, 'models/noumenalabs/tiny-uma/tiny-cuda.uma');
  await executeWarpCommand(['hub', 'noumenalabs/tiny-uma'], catalog, { cwd: dir });
  await executeWarpCommand(['models', 'tiny-cuda'], catalog, { cwd: dir, select: async () => {} });
  // Deleted by hand: the catalog names the command that downloads it again.
  await rm(target);
  const reread = new WarpCatalogService(filename, await readCatalog(filename));
  expect(reread.catalog.errors[0]!.message).toBe(`Model file not found: ${target}. Download it again with /warp hub noumenalabs/tiny-uma/tiny-cuda.uma, point Warp at another copy with /warp config --model tiny-model path <file.uma>, or take it off the list with /warp models unlist tiny-model.`);
  await executeWarpCommand(['hub', 'noumenalabs/tiny-uma'], reread, { cwd: dir });
  expect((await readCatalog(filename)).errors).toEqual([]);
  // A file set up from elsewhere is only forgotten, never deleted.
  const own = path.join(dir, 'mine.uma');
  await writeFile(own, small);
  await reread.add(own, dir);
  await expect(executeWarpCommand(['models', 'delete', 'mine.uma'], reread, { cwd: dir })).rejects.toThrow('is not in the models folder');
  expect((await stat(own)).isFile()).toBe(true);
  // A file that is being downloaded is not deleted under the transfer.
  await writeFile(`${target}.lock`, String(process.pid));
  await expect(executeWarpCommand(['models', 'delete', 'tiny-model'], reread, { cwd: dir })).rejects.toThrow('is being downloaded; stop that download first with /warp hub cancel');
  await rm(`${target}.lock`);
  // Deleting a set-up model's file runs as maintenance, so no loaded endpoint holds it; a failure keeps it set up.
  const maintained = new WarpCatalogService(filename, await readCatalog(filename), { maintenance: async () => { throw new Error('Pi is running'); } });
  await expect(executeWarpCommand(['models', 'delete', 'tiny-model'], maintained, { cwd: dir })).rejects.toThrow('Pi is running');
  expect((await stat(target)).isFile()).toBe(true);
  expect(maintained.catalog.document.models.map(entry => entry.id)).toContain('tiny-model');
});

it('inside Pi, a model whose file was downloaded again is usable without a restart', async () => {
  const filename = path.join(dir, 'agent/extensions/warp.json');
  const target = path.join(dir, 'models/noumenalabs/tiny-uma/tiny-cuda.uma');
  await mkdir(path.dirname(filename), { recursive: true });
  await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'tiny-model', artifactPath: target, contextWindow: 4096 }] }));
  let handler!: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
  const handlers = new Map<string, (event: unknown, ctx: unknown) => Promise<void>>();
  const pi = { on: (name: string, fn: (event: unknown, ctx: unknown) => Promise<void>) => { handlers.set(name, fn); }, registerProvider: vi.fn(), setModel: vi.fn(async () => true),
    registerCommand: (_name: string, command: { handler: typeof handler }) => { handler = command.handler; } } as unknown as ExtensionAPI;
  const { runtime } = registerWarpCatalog(pi, filename, await readCatalog(filename), undefined, { runtimeFactory: () => new FakeRuntime() });
  const notify = vi.fn();
  const ctx = { cwd: dir, hasUI: false, mode: 'rpc', isIdle: () => true, reload: vi.fn(async () => {}), ui: { notify, setStatus: vi.fn() } } as unknown as ExtensionCommandContext;
  // Startup names the model and the problem in one line; /warp models gives the fix.
  await handlers.get('session_start')!({ type: 'session_start' }, ctx);
  expect(notify).toHaveBeenCalledWith('Warp: a model needs attention: tiny-model (file not found). See /warp models.', 'warning');
  await handler('models', ctx);
  expect(String(notify.mock.lastCall![0])).toContain('Download it again with /warp hub noumenalabs/tiny-uma/tiny-cuda.uma');
  expect(runtime.modelFor('tiny-model')).toBeUndefined();
  await handler('hub noumenalabs/tiny-uma/tiny-cuda.uma', ctx);
  await vi.waitFor(() => expect(runtime.modelFor('tiny-model')).toBeDefined(), { timeout: 10_000 });
  await handler('models', ctx);
  expect(String(notify.mock.lastCall![0])).toContain('tiny-model');
  expect(String(notify.mock.lastCall![0])).toContain('context 4,096');
  await handlers.get('session_shutdown')!({ type: 'session_shutdown', reason: 'quit' }, ctx);
});

it('keeps two spaces between a long model or file name and the next column', async () => {
  const { service: catalog } = await service();
  const long = path.join(dir, 'models/noumenalabs/UMAHub/qwen38-gsq-rco-iq3s-dflash2/qwen38-gsq-rco-iq3s-dflash2-cuda.uma');
  await mkdir(path.dirname(long), { recursive: true });
  await writeFile(long, small);
  expect(await executeWarpCommand(['models'], catalog, { cwd: dir })).toMatch(/ 1 {3}qwen38-gsq-rco-iq3s-dflash2-cuda\.uma {2}0\.00 GiB/);
});

const mac = (cpu: string) => ({ platform: 'darwin' as const, arch: 'arm64', cpu });

it('detects the builds a host runs from its platform and Apple GPU family', () => {
  vi.stubEnv('WARP_HUB_TARGET', '');
  expect(hostTargets({ platform: 'win32', arch: 'x64', cpu: 'AMD Ryzen 9 7950X' })).toEqual(['cuda']);
  expect(hostTargets({ platform: 'linux', arch: 'x64', cpu: 'Intel(R) Xeon(R)' })).toEqual(['cuda']);
  expect(hostTargets({ platform: 'linux', arch: 'arm64', cpu: '' })).toEqual([]);
  expect(hostTargets({ platform: 'darwin', arch: 'x64', cpu: 'VirtualApple @ 2.50GHz' })).toEqual([]);
  for (const cpu of ['Apple M1', 'Apple M2 Ultra']) {
    expect(hostTargets(mac(cpu))).toEqual([]);
    expect(unsupportedHost(mac(cpu))).toBe(`Warp's GPU calculations are not supported on ${cpu}`);
  }
  for (const cpu of ['Apple M3', 'Apple M4', 'Apple M4 Pro', 'Apple processor']) expect(hostTargets(mac(cpu))).toEqual(['m4-metal']);
  for (const cpu of ['Apple M5 Max', 'Apple M6', 'Apple M10 Pro']) expect(hostTargets(mac(cpu))).toEqual(['m5-metal', 'm4-metal']);
  expect(unsupportedHost(mac('Apple M4'))).toBeUndefined();
  expect(unsupportedHost({ platform: 'linux', arch: 'arm64', cpu: '' })).toBe('Warp has no builds for linux/arm64');
});

it('offers the best build of each model that a host can run', () => {
  const files = ['a/a-cuda.uma', 'a/a-m4-metal.uma', 'a/a-m5-metal.uma', 'b/b-m4-metal.uma', 'c/c-m5-metal.uma', 'plain.uma'];
  expect(offeredBuilds(files, ['m5-metal', 'm4-metal'])).toEqual(['a/a-m5-metal.uma', 'b/b-m4-metal.uma', 'c/c-m5-metal.uma']);
  expect(offeredBuilds(files, ['m4-metal'])).toEqual(['a/a-m4-metal.uma', 'b/b-m4-metal.uma']);
  expect(offeredBuilds(files, ['cuda'])).toEqual(['a/a-cuda.uma']);
  expect(offeredBuilds(files, [])).toEqual([]);
});

it("refuses a file before the download when it needs a newer Apple GPU family than the Mac's", async () => {
  vi.stubEnv('WARP_HUB_TARGET', '');
  const file = path.join(dir, 'model.uma');
  const sealed = async (appleFamily?: number) => { await writeFile(file, umaFixture({ backend: 'metal', ...(appleFamily ? { appleFamily } : {}), build: `family-${appleFamily}` })); return readUmaMetadata(file); };
  const m4 = await sealed(9), m5 = await sealed(10), unstated = await sealed();
  expect([m4.appleFamily, m5.appleFamily, unstated.appleFamily]).toEqual([9, 10, undefined]);
  expect(fitVerdict(m4, gpu, mac('Apple M2'))).toEqual({ level: 'refuse', message: "This model's GPU calculations are not supported on Apple M2." });
  expect(fitVerdict(m5, gpu, mac('Apple M4 Pro'))).toEqual({ level: 'refuse', message: "This model's GPU calculations are not supported on Apple M4 Pro." });
  for (const [metadata, cpu] of [[m4, 'Apple M3'], [m4, 'Apple M5'], [m5, 'Apple M5'], [m5, 'Apple M6'], [unstated, 'Apple M4']] as const) expect(fitVerdict(metadata, gpu, mac(cpu)).level).toBe('ok');
});

it('refuses a CUDA file before the download on a PC without a new enough NVIDIA GPU', async () => {
  const file = path.join(dir, 'model.uma');
  await writeFile(file, umaFixture({ targetClass: 'cuda-ptx80' }));
  const metadata = await readUmaMetadata(file);
  expect(metadata.cudaCapability).toBe(80);
  const verdict = (found: number | undefined, card: typeof gpu | undefined = gpu) => fitVerdict(metadata, card, { platform: 'linux', arch: 'x64', cpu: '', cudaCapability: found });
  expect(verdict(75)).toEqual({ level: 'refuse', message: "This model's GPU calculations are not supported on Fixture GPU: they need compute capability 8.0 or higher." });
  for (const found of [80, 86, 120]) expect(verdict(found).level).toBe('ok');
  expect(fitVerdict(metadata, undefined, { platform: 'linux', arch: 'x64', cpu: '', cudaCapability: 0 })).toEqual({ level: 'refuse', message: 'This model needs an NVIDIA GPU, and none was found.' });
  // A GPU that Sipp reports counts without `nvidia-smi`, and a tool that gives no answer refuses nothing.
  expect(verdict(0).level).toBe('ok');
  expect(verdict(undefined).level).toBe('ok');
});

it("reads NVIDIA's GPUs from nvidia-smi, or nothing when a value is missing", () => {
  const card = { name: 'NVIDIA GeForce RTX 3090', totalBytes: 24576 * 2 ** 20, freeBytes: 22817 * 2 ** 20, cudaCapability: 86 };
  expect(parseNvidiaGpus('NVIDIA GeForce RTX 3090, 24576, 22817, 8.6\r\n')).toEqual([card]);
  expect(parseNvidiaGpus('NVIDIA GeForce RTX 3090, 24576, 22817, 8.6\nNVIDIA GeForce RTX 5090, 32607, 32000, 12.0\n')?.map(gpu => gpu.cudaCapability)).toEqual([86, 120]);
  expect(parseNvidiaGpus('NVIDIA GeForce RTX 3090, 24576, 22817, 8.6\nNVIDIA Card, [N/A], [N/A], 9.0\n')).toBeUndefined();
  expect(parseNvidiaGpus('')).toBeUndefined();
});

it('lets other work run while it checks a large metadata section', async () => {
  // Bytes that are not a tokenizer, but as many: the check of 8 MB may not run in one go.
  const file = path.join(dir, 'model.uma');
  await writeFile(file, umaFixture({ checkpoint: 'x'.repeat(8 * 2 ** 20) }));
  let turns = 0;
  const count = setInterval(() => { turns++; }, 0);
  try { await readUmaMetadata(file); } finally { clearInterval(count); }
  expect(turns).toBeGreaterThan(8);
});

it.runIf(process.arch === 'x64' && process.platform !== 'darwin')('downloads nothing on a PC without an NVIDIA driver', async () => {
  const { service: catalog } = await service();
  vi.stubEnv('PATH', dir);
  await expect(executeWarpCommand(['hub', 'elsewhere/stated-uma'], catalog, { cwd: dir })).rejects.toThrow('This model needs an NVIDIA GPU, and none was found.');
  await expect(stat(path.join(dir, 'models'))).rejects.toThrow();
});

it('names a model by its file name without the target', () => {
  expect(buildName('qwen38/qwen38-gsq-m5-metal.uma')).toBe('qwen38-gsq');
  expect(buildName('tiny-CUDA.uma')).toBe('tiny');
  expect(buildName('plain.uma')).toBe('plain');
});

it("lists this host's builds by model name in Pi's hub menu and downloads the one picked", async () => {
  const filename = path.join(dir, 'agent/extensions/warp.json');
  let handler!: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
  const handlers = new Map<string, (event: unknown, ctx: unknown) => Promise<void>>();
  const pi = { on: (name: string, fn: (event: unknown, ctx: unknown) => Promise<void>) => { handlers.set(name, fn); }, registerProvider: vi.fn(), setModel: vi.fn(async () => true),
    registerCommand: (_name: string, command: { handler: typeof handler }) => { handler = command.handler; } } as unknown as ExtensionAPI;
  registerWarpCatalog(pi, filename, await readCatalog(filename), undefined, { runtimeFactory: () => new FakeRuntime() });
  const menus: Array<{ title: string; options: string[] }> = [];
  const select = vi.fn(async (title: string, options: string[]) => { menus.push({ title, options }); return options.find(option => option === 'large'); });
  const notify = vi.fn();
  const ctx = { cwd: dir, hasUI: true, mode: 'tui', isIdle: () => true, reload: vi.fn(async () => {}), ui: { select, confirm: async () => true, notify, setStatus: vi.fn() } } as unknown as ExtensionCommandContext;
  await handler('hub uma', ctx);
  expect(menus[0]!.title).toBe('Hugging Face · "uma" in noumenalabs');
  // `tiny` is a build in two repositories, so each is shown by its path.
  expect(menus[0]!.options.sort()).toEqual(['large', 'noumenalabs/multi-uma/tiny/tiny-cuda.uma', 'noumenalabs/tiny-uma/tiny-cuda.uma', 'tiny-f16', 'tiny-q8']);
  await vi.waitFor(() => expect(notify.mock.calls.some(call => String(call[0]).includes('Downloaded and verified large-cuda.uma'))).toBe(true), { timeout: 10_000 });
  // The build was picked in the menu, so the download asks no variant question.
  expect(menus).toHaveLength(1);
  vi.stubEnv('WARP_HUB_TARGET', 'm4-metal');
  await handler('hub metal', ctx);
  expect(menus[1]!.title).toBe('Hugging Face · "metal" in noumenalabs (no matches)');
  await handlers.get('session_shutdown')!({ type: 'session_shutdown', reason: 'quit' }, ctx);
});

it("lists and downloads only this host's build", async () => {
  const { service: catalog } = await service();
  const listed = async () => Object.fromEntries((await searchModels()).map(repo => [repo.id, repo.files]));
  expect((await listed())['noumenalabs/multi-uma']).toEqual(['tiny/tiny-cuda.uma']);
  expect(await listed()).not.toHaveProperty('noumenalabs/metal-only');
  vi.stubEnv('WARP_HUB_TARGET', 'm5-metal');
  expect((await listed())['noumenalabs/multi-uma']).toEqual(['tiny/tiny-m5-metal.uma']);
  expect((await listed())['noumenalabs/metal-only']).toEqual(['tiny/tiny-m5-metal.uma']);
  // An M5 Mac also runs an M4 build: it is offered where there is no M5 build, and accepted by name.
  expect((await listed())['noumenalabs/older-only']).toEqual(['tiny/tiny-m4-metal.uma']);
  const resolved = async (spec: string) => (await resolvePull(spec, { modelsDir: dir })).chosen?.file.path;
  expect(await resolved('noumenalabs/multi-uma')).toBe('tiny/tiny-m5-metal.uma');
  expect(await resolved('noumenalabs/multi-uma/tiny/tiny-m4-metal.uma')).toBe('tiny/tiny-m4-metal.uma');
  vi.stubEnv('WARP_HUB_TARGET', 'm4-metal');
  expect(await listed()).not.toHaveProperty('noumenalabs/metal-only');
  vi.stubEnv('WARP_HUB_TARGET', 'cuda');
  // Several builds in one repository: the host's is chosen without asking.
  expect(await executeWarpCommand(['hub', 'noumenalabs/multi-uma'], catalog, { cwd: dir })).toContain('Downloaded and verified tiny-cuda.uma');
  await expect(executeWarpCommand(['hub', 'noumenalabs/multi-uma/tiny/tiny-m4-metal.uma'], catalog, { cwd: dir })).rejects.toThrow('built for a different machine; download noumenalabs/multi-uma/tiny/tiny-cuda.uma instead');
  await expect(executeWarpCommand(['hub', 'noumenalabs/metal-only'], catalog, { cwd: dir })).rejects.toThrow('noumenalabs/metal-only has no build for this machine');
  vi.stubEnv('WARP_HUB_TARGET', 'm3-metal');
  await expect(searchModels()).rejects.toThrow('WARP_HUB_TARGET must be one of');
});
