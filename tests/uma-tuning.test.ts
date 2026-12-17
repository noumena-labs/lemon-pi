import { mkdtemp, rm, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { expect, it } from 'vitest';
import { readUmaMetadata } from '../src/runtime/uma.js';
import { firstSentence, tuningGuidance, tuningSummary } from '../src/provider/config-options.js';
import { writeUmaFixture } from './uma-fixture.js';

it('reads digest-checked ranged and fixed deployment domains plus read-only serving facts', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-tuning-'));
  const artifact = path.join(dir, 'fixture.uma');
  try {
    await writeUmaFixture(artifact, { continues: true, sampling: { top_p: 0.9, top_k: 0 },
      tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 }, mtp_rows: { minimum: 4, maximum: 4, default: 4 } } });
    const metadata = await readUmaMetadata(artifact);
    expect(metadata.tuningDomains).toEqual({ kv_format: { minimum: 0, maximum: 1, default: 0 }, mtp_rows: { minimum: 4, maximum: 4, default: 4 } });
    expect(metadata.samplingDefaults).toEqual({ top_p: 0.9, top_k: 0 });
    expect(metadata.continues).toBe(true);
    const corrupted = await readFile(artifact);
    const at = corrupted.indexOf(Buffer.from('kv_format'));
    corrupted[at] = 'x'.charCodeAt(0);
    await writeFile(artifact, corrupted);
    await expect(readUmaMetadata(artifact)).rejects.toThrow('digest mismatch');
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('rejects conflicting implementation domains', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-tuning-'));
  const artifact = path.join(dir, 'fixture.uma');
  try {
    await writeUmaFixture(artifact, { tuningImplementations: [
      { kv_format: { minimum: 0, maximum: 1, default: 0 } },
      { kv_format: { minimum: 0, maximum: 2, default: 0 } },
    ] });
    await expect(readUmaMetadata(artifact)).rejects.toThrow('Conflicting UMA tuning domain');
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('reuses parsed metadata until the artifact file changes', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-cache-'));
  const artifact = path.join(dir, 'fixture.uma');
  try {
    await writeUmaFixture(artifact, { build: 'first-build' });
    const first = await readUmaMetadata(artifact);
    first.tuningDomains.injected = { minimum: 0, maximum: 0, default: 0 };
    const again = await readUmaMetadata(artifact);
    expect(again.artifactIdentity).toBe('first-build');
    expect(again.tuningDomains.injected).toBeUndefined();
    await writeUmaFixture(artifact, { build: 'second-build-longer' });
    expect((await readUmaMetadata(artifact)).artifactIdentity).toBe('second-build-longer');
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('takes the tuning a package declares in serving, with descriptions, over the implementation domains', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-tuning-'));
  const artifact = path.join(dir, 'fixture.uma');
  try {
    await writeUmaFixture(artifact, {
      tuning: { kv_format: { minimum: 0, maximum: 1, default: 0 }, stale: { minimum: 0, maximum: 3, default: 1 } },
      servingTuning: [
        { name: 'window', minimum: 16, maximum: 64, default: 64, description: '  Decode steps run on the device before the host reads the committed tokens back. ' },
        { name: 'kv_format', minimum: 0, maximum: 1, default: 0, description: 'KV cache format: 0 = f16, 1 = q8_0.' },
        { name: 'quiet', minimum: 2, maximum: 2, default: 2 },
      ] });
    const metadata = await readUmaMetadata(artifact);
    expect(metadata.tuningDomains).toEqual({
      window: { minimum: 16, maximum: 64, default: 64, description: 'Decode steps run on the device before the host reads the committed tokens back.' },
      kv_format: { minimum: 0, maximum: 1, default: 0, description: 'KV cache format: 0 = f16, 1 = q8_0.' },
      quiet: { minimum: 2, maximum: 2, default: 2 },
    });
    expect(tuningSummary(metadata, 'window')).toBe('Decode steps run on the device before the host reads the committed tokens back');
    expect(tuningGuidance(metadata, 'window')?.when).toContain('/warp config tune');
    expect(tuningSummary(metadata, 'quiet')).toBe('UMA tuning; this UMA does not describe it.');
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('rejects malformed or duplicate serving tuning', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-tuning-'));
  const domain = { minimum: 0, maximum: 1, default: 0 };
  let cases = 0;
  try {
    for (const [servingTuning, message] of [
      [[{ name: 'kv_format', ...domain }, { name: 'kv_format', ...domain }], 'Duplicate UMA tuning domain: kv_format'],
      [[{ name: 'Bad-Name', ...domain }], 'Invalid UMA tuning name or domain'],
      [[{ ...domain }], 'Invalid UMA tuning name or domain'],
      [[{ name: 'kv_format', minimum: 0, maximum: 1, default: 2 }], 'Invalid UMA tuning domain: kv_format'],
      [[{ name: 'kv_format', ...domain, description: 7 }], 'Invalid UMA tuning description: kv_format'],
    ] as Array<[unknown[], string]>) {
      // A file per case: parsed metadata is cached by path, size and modification time.
      const file = path.join(dir, `case-${cases++}.uma`);
      await writeUmaFixture(file, { servingTuning });
      await expect(readUmaMetadata(file)).rejects.toThrow(message);
    }
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('summarizes a description by its first sentence', () => {
  expect(firstSentence('Sampling temperature inside <think>, per mille (375 = 0.375). 0 is greedy.')).toBe('Sampling temperature inside <think>, per mille (375 = 0.375)');
  expect(firstSentence('Temperature of the softmax that weighs a draft path, per mille (1500 = 1.5).')).toBe('Temperature of the softmax that weighs a draft path, per mille (1500 = 1.5)');
  expect(firstSentence('Rows one verification step runs: the committed token and fifteen drafts. Fixed at 16 by the kernels.')).toBe('Rows one verification step runs: the committed token and fifteen drafts');
  expect(firstSentence('No full stop here')).toBe('No full stop here');
});

it('counts only the weights the GPU must hold, not a sparse table that Warp keeps in system memory', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'pi-warp-sparse-'));
  const artifact = path.join(directory, 'model.uma');
  try {
    await writeUmaFixture(artifact, { weightBytes: 40960, sparseBytes: 24576 });
    expect((await readUmaMetadata(artifact)).weightBytes).toBe(16384);
    await writeUmaFixture(artifact, { weightBytes: 45056 });
    expect((await readUmaMetadata(artifact)).weightBytes).toBe(45056);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
