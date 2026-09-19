import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { readConfiguration, compactionSettings, toPiModel } from '../src/provider/models.js';
import { model } from './fixtures.js';
import { writeUmaFixture, umaFixture } from './uma-fixture.js';

it('requires real descriptor limits instead of supplying guesses', () => {
  for (const invalid of [0, -1, NaN, Infinity, 2.5]) expect(() => toPiModel({ ...model, contextWindow: invalid })).toThrow('explicit');
  expect(() => toPiModel({ ...model, maxTokens: model.contextWindow + 1 })).toThrow('explicit');
});

it('loads local descriptor paths and rejects network sources or incorrect backends', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-config-'));
  try {
    const file = path.join(dir, 'config.json');
    await writeUmaFixture(path.join(dir, 'model.uma'));
    const config = { artifactPath: 'model.uma', backend: 'cuda', contextWindow: 4096, maxTokens: 256 };
    await writeFile(file, JSON.stringify(config));
    expect(await readConfiguration(file)).toMatchObject({ artifactPath: path.join(dir, 'model.uma'), model: { id: 'registration-fixture' } });
    for (const artifactPath of ['https://example.com/model.uma', 'file:///model.uma', '\\\\server\\share\\model.uma', '//server/share', 's3:bucket']) {
      await writeFile(file, JSON.stringify({ ...config, artifactPath }));
      await expect(readConfiguration(file)).rejects.toThrow('local file');
    }
    await writeFile(file, JSON.stringify({ ...config, backend: 'cpu' }));
    await expect(readConfiguration(file)).rejects.toThrow('cuda');
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('derives identity/defaults from UMA and validates overrides, metadata hashes and version', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-'));
  const config = path.join(dir, 'warp.json'), artifact = path.join(dir, 'model.uma');
  try {
    await writeUmaFixture(artifact);
    await writeFile(config, JSON.stringify({ artifactPath: artifact, model: 'ignored' }));
    expect((await readConfiguration(config)).model).toMatchObject({ id: 'registration-fixture', name: 'fixture-family', contextWindow: 32768, maxTokens: 2048 });
    await writeUmaFixture(artifact, { maximumContext: 128000 });
    expect((await readConfiguration(config)).model).toMatchObject({ contextWindow: 128000, maxTokens: 2048 });
    await writeFile(config, JSON.stringify({ artifactPath: artifact, contextWindow: 16384 }));
    expect((await readConfiguration(config)).model).toMatchObject({ contextWindow: 16384, maxTokens: 2048 });
    await writeFile(config, JSON.stringify({ artifactPath: artifact }));
    await writeUmaFixture(artifact, { maximumContext: 7 });
    expect((await readConfiguration(config)).model).toMatchObject({ contextWindow: 7, maxTokens: 1 });
    await writeFile(config, JSON.stringify({ artifactPath: artifact, contextWindow: 8 }));
    await expect(readConfiguration(config)).rejects.toThrow('exceeds');
    await writeFile(config, JSON.stringify({ artifactPath: artifact }));
    const corrupt = umaFixture(); corrupt[80] = corrupt[80]! ^ 1; await writeFile(artifact, corrupt);
    await expect(readConfiguration(config)).rejects.toThrow('digest');
    const version = umaFixture(); version.writeUInt16LE(9, 4); await writeFile(artifact, version);
    await expect(readConfiguration(config)).rejects.toThrow('version');
    const range = umaFixture(); range.writeBigUInt64LE(99999999n, 16); await writeFile(artifact, range);
    await expect(readConfiguration(config)).rejects.toThrow('range');
    await writeUmaFixture(artifact, { backend: 'webgpu' });
    await expect(readConfiguration(config)).rejects.toThrow('backend');
  } finally { if (!path.basename(dir).startsWith('pi-warp-uma-')) throw new Error('Unsafe cleanup'); await rm(dir, { recursive: true, force: true }); }
});

it('offers tools and reasoning exactly when the artifact sealed their formats', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-'));
  const config = path.join(dir, 'warp.json'), artifact = path.join(dir, 'model.uma');
  try {
    await writeFile(config, JSON.stringify({ artifactPath: artifact }));
    await writeUmaFixture(artifact);
    expect((await readConfiguration(config)).model.capabilities).toEqual({ tools: false, thinking: false, thinkingSwitchable: false });
    expect(toPiModel((await readConfiguration(config)).model)).toMatchObject({ reasoning: false });
    await writeUmaFixture(artifact, { tools: true, thinking: true });
    const declared = (await readConfiguration(config)).model;
    expect(declared.capabilities).toEqual({ tools: true, thinking: true, thinkingSwitchable: true });
    // Reasoning is on or off; there is no graded effort to select.
    expect(toPiModel(declared)).toMatchObject({ reasoning: true, thinkingLevelMap: { minimal: null, low: null, medium: null } });
  } finally { if (!path.basename(dir).startsWith('pi-warp-uma-')) throw new Error('Unsafe cleanup'); await rm(dir, { recursive: true, force: true }); }
});

it('offers only truthful thinking controls in the actual Pi registry', async () => {
  const { getSupportedThinkingLevels } = await import('@earendil-works/pi-ai');
  expect(getSupportedThinkingLevels(toPiModel({ ...model, capabilities: { tools: true, thinking: true, thinkingSwitchable: false } }))).toEqual(['high']);
  expect(getSupportedThinkingLevels(toPiModel({ ...model, capabilities: { tools: true, thinking: true, thinkingSwitchable: true } }))).toEqual(['off', 'high']);
  expect(getSupportedThinkingLevels(toPiModel({ ...model, capabilities: { tools: true, thinking: false } }))).toEqual(['off']);
});

it('scales Pi compaction settings to the local window', () => {
  expect(compactionSettings(128000)).toEqual({ reserveTokens: 16000, keepRecentTokens: 32000 });
  expect(compactionSettings(32768)).toEqual({ reserveTokens: 4096, keepRecentTokens: 8192 });
  expect(compactionSettings(8192)).toEqual({ reserveTokens: 4096, keepRecentTokens: 2048 });
});
