import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { readConfiguration, compactionSettings, defaultMaxTokens, toPiModel } from '../src/provider/models.js';
import { namedEffort } from '../src/runtime/uma.js';
import { model } from './fixtures.js';
import { writeUmaFixture, umaFixture } from './uma-fixture.js';

const writeOne = (filename: string, entry: Record<string, unknown>) => writeFile(filename, JSON.stringify({ version: 2, models: [entry] }));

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
    await writeOne(file, config);
    expect(await readConfiguration(file)).toMatchObject({ artifactPath: path.join(dir, 'model.uma'), model: { id: 'fixture-family', revision: 'registration-fixture' } });
    for (const artifactPath of ['https://example.com/model.uma', 'file:///model.uma', '\\\\server\\share\\model.uma', '//server/share', 's3:bucket']) {
      await writeOne(file, { ...config, artifactPath });
      await expect(readConfiguration(file)).rejects.toThrow('local file');
    }
    await writeOne(file, { ...config, backend: 'cpu' });
    await expect(readConfiguration(file)).rejects.toThrow('cuda or metal');
    await writeUmaFixture(path.join(dir, 'model.uma'), { backend: 'metal' });
    await writeOne(file, { ...config, backend: 'metal' });
    expect((await readConfiguration(file)).backend).toBe('metal');
    await writeOne(file, config);
    await expect(readConfiguration(file)).rejects.toThrow('does not match UMA target');
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it('derives identity from UMA, requires a window, and validates limits, metadata hashes and version', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-'));
  const config = path.join(dir, 'warp.json'), artifact = path.join(dir, 'model.uma');
  try {
    await writeUmaFixture(artifact);
    // A session is allocated in full for its window, so no window is ever assumed from the artifact maximum.
    await writeOne(config, { artifactPath: artifact, model: 'ignored' });
    await expect(readConfiguration(config)).rejects.toThrow('contextWindow is not set');
    await writeOne(config, { artifactPath: artifact, model: 'ignored', contextWindow: 16384 });
    expect((await readConfiguration(config)).model).toMatchObject({ id: 'fixture-family', revision: 'registration-fixture', name: 'fixture-family', contextWindow: 16384, maxTokens: 4096 });
    const fitted = { artifactPath: artifact, vramFraction: 0.75, contextWindow: 32768, artifactIdentity: (await readConfiguration(config)).metadata.artifactIdentity };
    await writeOne(config, fitted);
    expect(await readConfiguration(config)).toMatchObject({ vramFraction: 0.75, model: { contextWindow: 32768 } });
    await writeOne(config, { ...fitted, artifactIdentity: 'another-build' });
    expect((await readConfiguration(config)).model.contextWindow).toBe(32768);
    await writeOne(config, { ...fitted, vramFraction: 1.5 });
    await expect(readConfiguration(config)).rejects.toThrow('vramFraction');
    await writeUmaFixture(artifact, { maximumContext: 7 });
    await writeOne(config, { artifactPath: artifact, contextWindow: 7 });
    expect((await readConfiguration(config)).model).toMatchObject({ contextWindow: 7, maxTokens: 1 });
    await writeOne(config, { artifactPath: artifact, contextWindow: 8 });
    await expect(readConfiguration(config)).rejects.toThrow('exceeds');
    await writeOne(config, { artifactPath: artifact, contextWindow: 7 });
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
    await writeOne(config, { artifactPath: artifact, contextWindow: 4096 });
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

it('offers the reasoning levels the artifact\'s template declares, with Pi\'s high as its default', async () => {
  const { getSupportedThinkingLevels } = await import('@earendil-works/pi-ai');
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-'));
  const config = path.join(dir, 'warp.json'), artifact = path.join(dir, 'model.uma');
  try {
    await writeOne(config, { artifactPath: artifact, contextWindow: 4096 });
    await writeUmaFixture(artifact, { tools: true, thinking: true, efforts: ['low', 'medium', 'xhigh'], defaultEffort: 'xhigh' });
    const declared = (await readConfiguration(config)).model;
    expect(declared.capabilities).toEqual({ tools: true, thinking: true, thinkingSwitchable: true, reasoningEfforts: ['low', 'medium', 'xhigh'], defaultReasoningEffort: 'xhigh' });
    expect(toPiModel(declared)).toMatchObject({ thinkingLevelMap: { off: 'off', minimal: null, low: 'low', medium: 'medium' } });
    // xhigh is the template's default, which Pi's high already selects.
    expect(getSupportedThinkingLevels(toPiModel(declared))).toEqual(['off', 'low', 'medium', 'high']);
    // A template with its own `high`: Pi's high names it, and the default is reachable by its own name.
    await writeUmaFixture(artifact, { tools: true, thinking: true, efforts: ['low', 'medium', 'high'], defaultEffort: 'medium' });
    const named = (await readConfiguration(config)).model;
    expect(toPiModel(named)).toMatchObject({ thinkingLevelMap: { low: 'low', medium: 'medium' } });
    expect(getSupportedThinkingLevels(toPiModel(named))).toEqual(['off', 'low', 'medium', 'high']);
    expect(namedEffort(named.capabilities, 'high')).toBe('high');
    expect(namedEffort(declared.capabilities, 'high')).toBeUndefined();
    expect(namedEffort(declared.capabilities, 'xhigh')).toBeUndefined();
    await writeUmaFixture(artifact, { tools: true, thinking: true, efforts: ['low', 'medium', 'xhigh'], defaultEffort: 'max' });
    await expect(readConfiguration(config)).rejects.toThrow('Invalid UMA default reasoning effort');
  } finally { if (!path.basename(dir).startsWith('pi-warp-uma-')) throw new Error('Unsafe cleanup'); await rm(dir, { recursive: true, force: true }); }
});

it('offers only truthful thinking controls in the actual Pi registry', async () => {
  const { getSupportedThinkingLevels } = await import('@earendil-works/pi-ai');
  expect(getSupportedThinkingLevels(toPiModel({ ...model, capabilities: { tools: true, thinking: true, thinkingSwitchable: false } }))).toEqual(['high']);
  expect(getSupportedThinkingLevels(toPiModel({ ...model, capabilities: { tools: true, thinking: true, thinkingSwitchable: true } }))).toEqual(['off', 'high']);
  expect(getSupportedThinkingLevels(toPiModel({ ...model, capabilities: { tools: true, thinking: false } }))).toEqual(['off']);
});

it('allows a response long enough to reason and write a file, within a quarter of a small window', () => {
  expect(defaultMaxTokens(131072)).toBe(16384);
  expect(defaultMaxTokens(32768)).toBe(8192);
  expect(defaultMaxTokens(8192)).toBe(2048);
  expect(defaultMaxTokens(7)).toBe(1);
});

it('scales Pi compaction settings to the local window and reserves the output limit with room to spare', () => {
  expect(compactionSettings(131072, 16384)).toEqual({ reserveTokens: 20480, keepRecentTokens: 16384 });
  expect(compactionSettings(131072, 2048)).toEqual({ reserveTokens: 16384, keepRecentTokens: 16384 });
  expect(compactionSettings(8192, 1024)).toEqual({ reserveTokens: 2048, keepRecentTokens: 1024 });
  expect(compactionSettings(4096, 1024)).toEqual({ reserveTokens: 1536, keepRecentTokens: 512 });
});

it('leaves a small window room after a compaction for what the compaction keeps', () => {
  // A fitted 9,216-token window: Pi's system prompt and four tools measured 1,597 tokens. Reserving 5,760 made
  // compaction due at 3,456, below what one leaves behind, so it ran before every turn.
  const { reserveTokens, keepRecentTokens } = compactionSettings(9216, 2304);
  expect({ reserveTokens, keepRecentTokens }).toEqual({ reserveTokens: 3456, keepRecentTokens: 1152 });
  const checkpoint = Math.min(Math.floor(0.8 * reserveTokens), 2304);
  expect(9216 - reserveTokens).toBeGreaterThan(1597 + checkpoint + keepRecentTokens);
});
