import { mkdir, readFile, writeFile, rename, unlink } from 'node:fs/promises';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { assertLocalArtifactPath, parseConfiguration, readableId, type WarpConfiguration } from './models.js';
import { readUmaMetadata } from '../runtime/uma.js';

export interface CatalogEntry extends Record<string, unknown> {
  id?: string;
  artifactPath: string;
  contextWindow?: number;
  maxTokens?: number;
  vramFraction?: number;
  tuning?: Record<string, number>;
}
export interface CatalogDocument extends Record<string, unknown> { version: 2; models: CatalogEntry[] }
export interface WarpCatalog {
  document: CatalogDocument;
  configurations: WarpConfiguration[];
  errors: { index: number; id: string; message: string }[];
  /** Exact source for optimistic concurrency checks. */
  source?: string;
}

export async function parseCatalog(value: unknown, filename: string): Promise<WarpCatalog> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Warp configuration must be a JSON object');
  const object = value as Record<string, unknown>;
  if (object.version !== 2 || !Array.isArray(object.models)) throw new Error('Expected Warp catalog version 2 with a models array');
  const entries = (object.models as unknown[]).map(entry => {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) throw new Error('Each Warp model must be an object');
    const copy = { ...entry } as CatalogEntry;
    delete copy.artifactIdentity;
    return copy;
  });
  const document: CatalogDocument = { ...object, version: 2, models: entries };
  const configurations: WarpConfiguration[] = [], errors: WarpCatalog['errors'] = [];
  const used = new Set<string>();
  for (const [index, entry] of entries.entries()) {
    try {
      if (entry.id) {
        if (used.has(entry.id)) throw new Error(`Duplicate model id: ${entry.id}`);
        used.add(entry.id);
      }
      const configuration = await parseConfiguration(entry, filename);
      if (!entry.id) {
        let id = readableId(configuration.metadata.family);
        if (used.has(id)) id += `-${configuration.metadata.artifactIdentity.slice(0, 8)}`;
        if (used.has(id)) throw new Error(`Duplicate artifact: ${id}`);
        entry.id = id; used.add(id); configuration.model.id = id;
      }
      configurations.push(configuration);
    } catch (error) {
      if (!entry.id && typeof entry.artifactPath === 'string' && !/^[a-z]+:\/\//i.test(entry.artifactPath)
        && !entry.artifactPath.startsWith('\\\\') && !entry.artifactPath.startsWith('//')) {
        try {
          const metadata = await readUmaMetadata(path.resolve(path.dirname(filename), entry.artifactPath));
          let id = readableId(metadata.family);
          if (used.has(id)) id += `-${metadata.artifactIdentity.slice(0, 8)}`;
          if (!used.has(id)) { entry.id = id; used.add(id); }
        } catch { /* A missing or malformed artifact keeps its numbered diagnostic. */ }
      }
      errors.push({ index, id: entry.id ?? `model ${index + 1}`, message: error instanceof Error ? error.message : String(error) });
    }
  }
  return { document, configurations, errors };
}

export async function readCatalog(filename: string): Promise<WarpCatalog> {
  let source: string;
  try { source = await readFile(filename, 'utf8'); }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
    return parseCatalog({ version: 2, models: [] }, filename);
  }
  return { ...await parseCatalog(JSON.parse(source), filename), source };
}

/** Validate only changed entries; a broken, untouched model must not prevent repairing another. */
export async function saveCatalog(filename: string, document: CatalogDocument, previous: WarpCatalog): Promise<WarpCatalog> {
  const next = await parseCatalog(document, filename);
  for (const error of next.errors) {
    const entry = document.models[error.index];
    if (!previous.document.models.some(old => JSON.stringify(old) === JSON.stringify(entry))) throw new Error(`${error.id}: ${error.message}`);
  }
  let source: string | undefined;
  try { source = await readFile(filename, 'utf8'); } catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error; }
  if (source !== previous.source) throw new Error('Warp configuration changed on disk; reload before saving');
  await mkdir(path.dirname(filename), { recursive: true });
  const text = `${JSON.stringify(next.document, null, 2)}\n`;
  const temporary = `${filename}.${randomUUID()}.tmp`;
  try { await writeFile(temporary, text, { flag: 'wx' }); await rename(temporary, filename); }
  finally { await unlink(temporary).catch(() => {}); }
  return { ...next, source: text };
}

/** Metadata-derived, stable identity for a newly added artifact. */
export async function newEntry(artifactPath: string, catalog: WarpCatalog): Promise<CatalogEntry> {
  // Reuse the configuration parser's path policy before reading any metadata.
  assertLocalArtifactPath(artifactPath);
  const metadata = await readUmaMetadata(artifactPath);
  let id = readableId(metadata.family);
  if (catalog.document.models.some(entry => entry.id === id)) id += `-${metadata.artifactIdentity.slice(0, 8)}`;
  if (catalog.document.models.some(entry => entry.id === id)) throw new Error(`Artifact already registered: ${id}`);
  return { id, artifactPath };
}
