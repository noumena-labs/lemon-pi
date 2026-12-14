import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { readConfiguration, compactionSettings, responseReserve, toPiModel } from '../src/provider/models.js';
import { model } from './fixtures.js';
import { namedEffort } from '../src/runtime/uma.js';
import { writeUmaFixture, umaFixture } from './uma-fixture.js';

const writeOne = (filename: string, entry: Record<string, unknown>) => writeFile(filename, JSON.stringify({ version: 2, models: [entry] }));

it('requires a real descriptor window instead of supplying a guess', () => {
  for (const invalid of [0, -1, NaN, Infinity, 2.5]) expect(() => toPiModel({ ...model, contextWindow: invalid })).toThrow('explicit');
});

it('lets a response use the whole window, so Pi recovers every length stop as one the window ended', () => {
  expect(toPiModel(model)).toMatchObject({ contextWindow: 4096, maxTokens: 4096 });
});

it('loads local descriptor paths and rejects network sources or incorrect backends', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-config-'));
  try {
    const file = path.join(dir, 'config.json');
    await writeUmaFixture(path.join(dir, 'model.uma'));
    const config = { artifactPath: 'model.uma', backend: 'cuda', contextWindow: 4096 };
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

it('derives identity from UMA, fits a missing window at the next load, and validates limits, metadata hashes and version', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-'));
  const config = path.join(dir, 'warp.json'), artifact = path.join(dir, 'model.uma');
  try {
    await writeUmaFixture(artifact);
    // A session is allocated in full for its window, so a missing window is fitted by the next load; until
    // then Pi sees a provisional window, never the artifact maximum by assumption.
    await writeOne(config, { artifactPath: artifact, model: 'ignored' });
    expect(await readConfiguration(config)).toMatchObject({ pendingFit: true, model: { contextWindow: 32768 } });
    await writeOne(config, { artifactPath: artifact, fitted: true });
    expect(await readConfiguration(config)).toMatchObject({ pendingFit: true });
    await writeOne(config, { artifactPath: artifact, model: 'ignored', contextWindow: 16384 });
    expect((await readConfiguration(config)).model).toMatchObject({ id: 'fixture-family', revision: 'registration-fixture', name: 'fixture-family', contextWindow: 16384 });
    const fitted = { artifactPath: artifact, fitted: true, contextWindow: 32768 };
    await writeOne(config, fitted);
    const saved = await readConfiguration(config);
    expect(saved.model.contextWindow).toBe(32768);
    expect(saved.pendingFit).toBeUndefined();
    await writeOne(config, { ...fitted, fitted: 'yes' });
    await expect(readConfiguration(config)).rejects.toThrow('fitted must be true');
    await writeUmaFixture(artifact, { maximumContext: 7 });
    await writeOne(config, { artifactPath: artifact, contextWindow: 7 });
    expect((await readConfiguration(config)).model).toMatchObject({ contextWindow: 7 });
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

it('offers the reasoning levels the artifact\'s template declares, under its names', async () => {
  const { clampThinkingLevel, getSupportedThinkingLevels } = await import('@earendil-works/pi-ai');
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-uma-'));
  const config = path.join(dir, 'warp.json'), artifact = path.join(dir, 'model.uma');
  try {
    await writeOne(config, { artifactPath: artifact, contextWindow: 4096 });
    await writeUmaFixture(artifact, { tools: true, thinking: true, efforts: ['low', 'medium', 'xhigh'], defaultEffort: 'xhigh' });
    const declared = (await readConfiguration(config)).model;
    expect(declared.capabilities).toEqual({ tools: true, thinking: true, thinkingSwitchable: true, reasoningEfforts: ['low', 'medium', 'xhigh'] });
    expect(toPiModel(declared)).toMatchObject({ thinkingLevelMap: { off: 'off', minimal: null, low: 'low', medium: 'medium', high: null, xhigh: 'xhigh' } });
    expect(getSupportedThinkingLevels(toPiModel(declared))).toEqual(['off', 'low', 'medium', 'xhigh']);
    // A saved Pi level the template does not declare moves to the next one above.
    expect(clampThinkingLevel(toPiModel(declared), 'high')).toBe('xhigh');
    // A template that declares none reasons at one level, shown as high.
    await writeUmaFixture(artifact, { tools: true, thinking: true });
    expect(getSupportedThinkingLevels(toPiModel((await readConfiguration(config)).model))).toEqual(['off', 'high']);
    // So does one that declares only names Pi does not have.
    await writeUmaFixture(artifact, { tools: true, thinking: true, efforts: ['fast', 'deep'], defaultEffort: 'deep' });
    expect(getSupportedThinkingLevels(toPiModel((await readConfiguration(config)).model))).toEqual(['off', 'high']);
    await writeUmaFixture(artifact, { tools: true, thinking: true, efforts: ['low', 'medium', 'high'], defaultEffort: 'medium' });
    const named = (await readConfiguration(config)).model;
    expect(toPiModel(named)).toMatchObject({ thinkingLevelMap: { low: 'low', medium: 'medium' } });
    expect(getSupportedThinkingLevels(toPiModel(named))).toEqual(['off', 'low', 'medium', 'high']);
    expect(namedEffort(named.capabilities, 'high')).toBe('high');
    expect(namedEffort(declared.capabilities, 'high')).toBeUndefined();
    expect(namedEffort(declared.capabilities, 'xhigh')).toBe('xhigh');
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

it('keeps room for a response long enough to reason and write a file, within a quarter of a small window', () => {
  expect(responseReserve(131072)).toBe(16384);
  expect(responseReserve(32768)).toBe(8192);
  expect(responseReserve(8192)).toBe(2048);
  expect(responseReserve(7)).toBe(1);
});

it('scales Pi compaction settings to the local window and reserves room for a response with some to spare', () => {
  expect(compactionSettings(131072)).toEqual({ reserveTokens: 20480, keepRecentTokens: 16384 });
  expect(compactionSettings(32768)).toEqual({ reserveTokens: 12288, keepRecentTokens: 4096 });
  // A tiny window reserves an eighth: Warp writes its checkpoint itself, and Pi's count is the backstop.
  expect(compactionSettings(16385)).toEqual({ reserveTokens: 6144, keepRecentTokens: 2048 });
  expect(compactionSettings(16384)).toEqual({ reserveTokens: 2048, keepRecentTokens: 2048 });
  expect(compactionSettings(8192)).toEqual({ reserveTokens: 1024, keepRecentTokens: 1024 });
  expect(compactionSettings(4096)).toEqual({ reserveTokens: 512, keepRecentTokens: 512 });
});

it('leaves a small window room after a compaction for what the compaction keeps', () => {
  // A fitted 18,432-token window: Pi's system prompt and four tools measured 1,597 tokens. Reserving five eighths
  // made compaction due below what one leaves behind, so it ran before every turn.
  const { reserveTokens, keepRecentTokens } = compactionSettings(18432);
  expect({ reserveTokens, keepRecentTokens }).toEqual({ reserveTokens: 6912, keepRecentTokens: 2304 });
  const checkpoint = Math.floor(0.8 * reserveTokens);
  expect(18432 - reserveTokens).toBeGreaterThan(1597 + checkpoint + keepRecentTokens);
});
