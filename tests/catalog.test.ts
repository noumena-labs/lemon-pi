import { mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { it, expect } from 'vitest';
import { createModels } from '@earendil-works/pi-ai';
import { readCatalog, saveCatalog, newEntry } from '../src/provider/catalog.js';
import { assertLocalArtifactPath, readConfiguration } from '../src/provider/models.js';
import { WarpRuntimeCoordinator } from '../src/runtime/coordinator.js';
import { createWarpProvider } from '../src/provider/provider.js';
import { writeUmaFixture } from './uma-fixture.js';

async function fixture(run: (dir: string, filename: string) => Promise<void>) {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-catalog-'));
  try { await run(dir, path.join(dir, 'warp.json')); }
  finally { await rm(dir, { recursive: true, force: true }); }
}
it('preserves catalog overrides and readable metadata-derived IDs on save', async () => fixture(async (dir, filename) => {
  await writeUmaFixture(path.join(dir, 'arbitrary.uma'), { family: 'Qwen-Example', checkpoint: 'Original-IQ3.gguf' });
  const source = JSON.stringify({ version: 2, models: [{ artifactPath: 'arbitrary.uma', contextWindow: 8192, maxTokens: 1234, custom: 'preserved' }] });
  await writeFile(filename, source);
  const catalog = await readCatalog(filename);
  expect(catalog.configurations[0]?.model).toMatchObject({ id: 'qwen-example', revision: 'registration-fixture' });
  expect(catalog.configurations[0]?.metadata.sourceCheckpoint).toBe('Original-IQ3.gguf');
  expect(await readFile(filename, 'utf8')).toBe(source);
  const saved = await saveCatalog(filename, catalog.document, catalog);
  expect(saved.document.models[0]).toMatchObject({ id: 'qwen-example', maxTokens: 1234, custom: 'preserved' });
  expect((await readCatalog(filename)).document.version).toBe(2);
  await writeFile(filename, JSON.stringify({ artifactPath: 'arbitrary.uma', contextWindow: 8192 }));
  await expect(readCatalog(filename)).rejects.toThrow('version 2');
}));
it('reads a catalog saved with a byte-order mark and refuses network shares written with either separator', async () => fixture(async (dir, filename) => {
  await writeUmaFixture(path.join(dir, 'one.uma'));
  await writeFile(filename, `\uFEFF${JSON.stringify({ version: 2, models: [{ artifactPath: 'one.uma', contextWindow: 8192 }] })}`);
  expect((await readCatalog(filename)).configurations).toHaveLength(1);
  for (const refused of ['\\\\host\\share\\m.uma', '//host/share/m.uma', '\\/host/share/m.uma', '/\\host\\share\\m.uma', 'https://host/m.uma', 'c:m.uma']) {
    expect(() => assertLocalArtifactPath(refused)).toThrow('not a URL or network share');
  }
  for (const local of ['C:\\models\\m.uma', 'D:/models/m.uma', '\\\\?\\C:\\models\\m.uma', '/models/m.uma', 'm.uma']) expect(() => assertLocalArtifactPath(local)).not.toThrow();
}));
it('isolates missing models, disambiguates UMA families and keeps assigned IDs stable', async () => fixture(async (dir, filename) => {
  await writeUmaFixture(path.join(dir, 'one.uma'));
  await writeUmaFixture(path.join(dir, 'two.uma'), { build: 'different-build', revision: 'other-revision' });
  await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'missing', artifactPath: 'missing.uma', contextWindow: 4096 }, { artifactPath: 'one.uma', contextWindow: 8192 }] }));
  const catalog = await readCatalog(filename);
  expect(catalog.errors).toHaveLength(1);
  expect(catalog.configurations).toHaveLength(1);
  const entry = await newEntry(path.join(dir, 'two.uma'), catalog);
  expect(entry.id).toBe('fixture-family-differen');
  const saved = await saveCatalog(filename, { ...catalog.document, models: [...catalog.document.models, { ...entry, contextWindow: 4096 }] }, catalog);
  expect(saved.configurations.map(config => config.model.id)).toEqual(['fixture-family', 'fixture-family-differen']);
  expect((await readCatalog(filename)).document).toEqual(saved.document);
  expect((await readConfiguration(filename, 'fixture-family-differen')).metadata.modelRevision).toBe('other-revision');
  await expect(readConfiguration(filename, 'missing')).rejects.toThrow('not available');
}));
it('rejects failed edits and concurrent changes without overwriting the last configuration', async () => fixture(async (dir, filename) => {
  await writeUmaFixture(path.join(dir, 'one.uma'));
  await writeFile(filename, JSON.stringify({ version: 2, models: [{ artifactPath: 'one.uma', contextWindow: 8192 }] }));
  const catalog = await readCatalog(filename), source = await readFile(filename, 'utf8');
  await expect(saveCatalog(filename, { ...catalog.document, models: [{ ...catalog.document.models[0]!, maxTokens: 99999 }] }, catalog)).rejects.toThrow('limits');
  expect(await readFile(filename, 'utf8')).toBe(source);
  await writeFile(filename, source + '\n');
  await expect(saveCatalog(filename, catalog.document, catalog)).rejects.toThrow('changed on disk');
  expect(await readFile(filename, 'utf8')).toBe(source + '\n');
}));
it('registers only readable IDs, not revision aliases', async () => fixture(async (dir, filename) => {
  await writeUmaFixture(path.join(dir, 'one.uma'));
  await writeFile(filename, JSON.stringify({ version: 2, models: [{ artifactPath: 'one.uma', contextWindow: 8192 }] }));
  const catalog = await readCatalog(filename), runtime = new WarpRuntimeCoordinator(catalog.configurations);
  const { provider } = createWarpProvider(runtime, () => catalog.configurations.map(config => config.model));
  const registry = createModels(); registry.setProvider(provider);
  expect(registry.getModel('warp', 'registration-fixture')).toBeUndefined();
  expect((await registry.getAvailable('warp')).map(model => model.id)).toEqual(['fixture-family']);
  await runtime.dispose();
}));
