import { mkdtemp, rm, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { expect, it } from 'vitest';
import { readUmaMetadata } from '../src/runtime/uma.js';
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
