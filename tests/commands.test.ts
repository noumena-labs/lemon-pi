import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { expect, it, vi } from 'vitest';
import { readCatalog } from '../src/provider/catalog.js';
import { WarpCatalogService, completeWarpArgument, executeWarpCommand, tokenizeWarpArguments } from '../src/provider/commands.js';
import { assertNoActivePi, markPiActive } from '../src/runtime/live-process.js';
import { writeUmaFixture } from './uma-fixture.js';

async function fixture(action: (state: { dir: string; filename: string; artifact: string; fit: ReturnType<typeof vi.fn>; service: WarpCatalogService }) => Promise<void>) {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-commands-'));
  const filename = path.join(dir, 'extensions', 'warp.json');
  const artifact = path.join(dir, 'Qwen model.uma');
  try {
    await writeUmaFixture(artifact, { family: 'qwen38-fixture', checkpoint: 'checkpoint-1', continues: true, tools: true,
      sampling: { temperature: 1, top_k: 0, top_p: 0.95 },
      tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 }, mtp_rows: { minimum: 4, maximum: 4, default: 4 } } });
    const fit = vi.fn(async () => ({ gpu: 'fixture GPU', totalBytes: 1024, weightBytes: 64, deviceBytes: 784, contextWindow: 4096 }));
    const service = new WarpCatalogService(filename, await readCatalog(filename), { fit });
    await action({ dir, filename, artifact, fit, service });
  } finally { await rm(dir, { recursive: true, force: true }); }
}

it('shows discoverable help and completes IDs, flags, and declared tunables', async () => fixture(async ({ dir, service, artifact }) => {
  expect(tokenizeWarpArguments(`add "${artifact}" --vram 0.5`)).toEqual(['add', artifact, '--vram', '0.5']);
  const help = await executeWarpCommand([], service, { cwd: dir });
  expect(help).toContain('/warp info');
  expect(help).toContain('/warp add <file.uma>');
  expect(help).toContain('/warp remove <id>');
  expect(help).toContain('/warp config [id]');
  expect(help).not.toContain('/warp models');
  expect(help).not.toContain('/warp settings');
  expect(await executeWarpCommand(['info'], service, { cwd: dir })).toContain(service.filename);
  expect(completeWarpArgument('con', service).map(item => item.label)).toContain('config');
  await executeWarpCommand(tokenizeWarpArguments(`add "${artifact}" --context 2048 --max-tokens 512`), service, { cwd: dir });
  expect(completeWarpArgument('config qw', service)).toEqual([{ value: 'config qwen38-fixture', label: 'qwen38-fixture' }]);
  expect(completeWarpArgument(`add "${artifact}" --`, service).map(item => item.label)).toContain('--vram');
  expect(completeWarpArgument('config qwen38-fixture set kv', service)).toEqual([{ value: 'config qwen38-fixture set kv_format', label: 'kv_format' }]);
  expect(completeWarpArgument('config qwen38-fixture set ', service).map(item => item.label)).toContain('max-tokens');
  expect(completeWarpArgument('config qwen38-fixture kv', service).map(item => item.label)).toContain('kv_format');
  const details = await executeWarpCommand(['config', 'qwen38-fixture'], service, { cwd: dir });
  expect(details).toContain('checkpoint-1');
  expect(details).toContain('continuation: true');
  expect(details).toContain('top_p');
  expect(details).toContain('mtp_rows: 4..4, default 4');
  expect(details).toContain('kv_format: 0..1, default 0');
  expect(details).toContain('Sipp settings:');
  expect(details).toContain('UMA metadata:');
  expect(details).toContain('config qwen38-fixture set <name> <value>');
  expect(details).toContain('Purpose and value labels are not provided by this UMA.');
  expect(await executeWarpCommand(['config', 'qwen38-fixture', 'kv_format'], service, { cwd: dir })).toContain('This UMA declares the numeric domain but provides no description or value labels.');
  expect(await executeWarpCommand(['config', 'qwen38-fixture', 'vram'], service, { cwd: dir })).toContain('Fraction of GPU memory left after model weights');
  expect(await service.tune('qwen38-fixture')).not.toContain('0=f16 KV');
  const known = path.join(dir, 'known.uma');
  await writeUmaFixture(known, { family: 'qwen38-27b-gsq-rco-iq3s-mtp', build: 'known-build',
    tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 } } });
  await service.add(known, dir, { context: 2048 });
  const kv = await executeWarpCommand(['config', 'qwen38-27b-gsq-rco-iq3s-mtp', 'kv_format'], service, { cwd: dir });
  expect(kv).toContain('0 — f16: 16-bit floating-point K and V');
  expect(kv).toContain('1 — ggml q8_0: blocks of 32 signed 8-bit values');
  expect(kv).toContain('not embedded in the UMA');
  const setDefault = vi.fn(async () => {});
  expect(await executeWarpCommand(['config', 'qwen38-fixture', 'default'], service, { cwd: dir, setDefault })).toContain('warp/qwen38-fixture');
  expect(setDefault).toHaveBeenCalledWith('qwen38-fixture');
}));

it('applies argument changes without dialogs and keeps the catalog unchanged on errors', async () => fixture(async ({ dir, filename, artifact, fit, service }) => {
  await executeWarpCommand(['add', artifact], service, { cwd: dir });
  expect(fit).toHaveBeenCalledWith(artifact, 0.75);
  const before = await readFile(filename, 'utf8');
  await expect(executeWarpCommand(['config', 'qwen38-fixture', 'set', 'kv_format', '1'], service, { cwd: dir })).rejects.toThrow('cannot apply UMA deployment tuning');
  await expect(executeWarpCommand(['config', 'qwen38-fixture', 'reset', 'kv_format'], service, { cwd: dir })).rejects.toThrow('cannot apply UMA deployment tuning');
  await expect(executeWarpCommand(['config', 'qwen38-fixture', 'set', 'kv_format', '2'], service, { cwd: dir })).rejects.toThrow('kv_format must');
  await expect(executeWarpCommand(['config', 'qwen38-fixture', 'set', 'unknown', '0'], service, { cwd: dir })).rejects.toThrow('does not declare');
  await expect(executeWarpCommand(['remove'], service, { cwd: dir })).rejects.toThrow('<id>');
  await expect(executeWarpCommand(['add', 'https://example.com/model.uma'], service, { cwd: dir })).rejects.toThrow('local file');
  expect(await readFile(filename, 'utf8')).toBe(before);
  await executeWarpCommand(['config', 'qwen38-fixture', 'set', 'context', '1024'], service, { cwd: dir });
  await executeWarpCommand(['config', 'qwen38-fixture', 'reset', 'max-tokens'], service, { cwd: dir });
  expect((await readCatalog(filename)).configurations[0]?.model.maxTokens).toBe(256);
  await executeWarpCommand(['remove', 'qwen38-fixture'], service, { cwd: dir });
  expect((await readCatalog(filename)).document.models).toEqual([]);
  expect(await readFile(artifact)).toBeDefined();
}));

it('isolates nonempty tuning JSON and reloads manual edits without build-ID gating', async () => fixture(async ({ dir, filename, artifact, service }) => {
  await executeWarpCommand(['add', artifact, '--context', '2048'], service, { cwd: dir });
  const original = JSON.parse(await readFile(filename, 'utf8'));
  original.models[0].tuning = { kv_format: 1 };
  await writeFile(filename, JSON.stringify(original));
  expect(await executeWarpCommand(['config', 'reload'], service, { cwd: dir })).toContain('reloaded');
  expect(service.models()).toContain('cannot apply UMA deployment tuning');
  original.models[0].tuning = { kv_format: 2 };
  await writeFile(filename, JSON.stringify(original));
  await service.reload();
  expect(service.models()).toContain('kv_format must be an integer');
  delete original.models[0].tuning;
  original.models[0].artifactIdentity = 'stale-build';
  await writeFile(filename, JSON.stringify(original));
  await service.reload();
  expect(service.models()).toContain('ready');
  await executeWarpCommand(['config', 'qwen38-fixture', 'set', 'vram', '0.5'], service, { cwd: dir });
  expect(service.models()).toContain('ready');
  expect(service.catalog.document.models[0]?.artifactIdentity).toBeUndefined();
}));

it('refuses shell GPU work while Pi is active for the same agent', async () => fixture(async ({ dir }) => {
  const clear = await markPiActive(dir);
  try { await expect(assertNoActivePi(dir)).rejects.toThrow('Pi process'); }
  finally { await clear(); }
  await expect(assertNoActivePi(dir)).resolves.toBeUndefined();
}));
