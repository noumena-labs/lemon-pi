import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { readConfiguration, toPiModel } from '../src/provider/models.js';
import { model } from './fixtures.js';

it('requires real descriptor limits instead of supplying guesses', () => {
  for (const invalid of [0, -1, NaN, Infinity, 2.5]) expect(() => toPiModel({ ...model, contextWindow: invalid })).toThrow('explicit');
  expect(() => toPiModel({ ...model, maxTokens: model.contextWindow + 1 })).toThrow('explicit');
});

it('loads local descriptor paths and rejects network sources or incorrect backends', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-config-'));
  try {
    const file = path.join(dir, 'config.json');
    const config = { artifactPath: 'model.uma', backend: 'cuda', contextWindow: 4096, maxTokens: 256 };
    await writeFile(file, JSON.stringify(config));
    expect(await readConfiguration(file)).toMatchObject({ artifactPath: path.join(dir, 'model.uma'), model: { id: 'qwen38-27b-ud' } });
    for (const artifactPath of ['https://example.com/model.uma', 'file:///model.uma', '\\\\server\\share\\model.uma', '//server/share', 's3:bucket']) {
      await writeFile(file, JSON.stringify({ ...config, artifactPath }));
      await expect(readConfiguration(file)).rejects.toThrow('local file');
    }
    await writeFile(file, JSON.stringify({ ...config, backend: 'cpu' }));
    await expect(readConfiguration(file)).rejects.toThrow('cuda');
  } finally { await rm(dir, { recursive: true, force: true }); }
});
