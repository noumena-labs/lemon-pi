import { mkdir, readFile, writeFile, rename, unlink } from 'node:fs/promises';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { assertLocalArtifactPath, parseConfiguration, readableId, type WarpConfiguration } from './models.js';
import { readUmaMetadata } from '../runtime/uma.js';
import { modelsDir } from '../runtime/paths.js';
import { hubSpecFor } from '../hub/models-dir.js';
import { minimumReserveBytes } from '../runtime/sipp.js';

export interface CatalogEntry extends Record<string, unknown> {
  id?: string;
  artifactPath: string;
  /** The served window; absent, the next load fits the largest one the GPU admits and saves it here. */
  contextWindow?: number;
  /** The window was fitted to the GPU, so a change to what fits drops it; absent, a set window was stated. */
  fitted?: true;
  /** Prefix-state pool: bytes, or `auto` for Sipp's own sizing; absent means 0 (off). */
  kvCacheBytes?: number | 'auto';
  /** CUDA device ordinal. */
  gpu?: number;
  /** Values for the UMA's declared tuning domains; a name left out takes the UMA default. */
  tuning?: Record<string, number>;
  /** The GPU `/warp config tune` measured `tuning` on; absent when the values were set by hand. */
  tunedOn?: string;
}
/** When a Warp model loads ahead of its first prompt: in the terminal UI only (default), always, or never. */
export type PreloadMode = 'tui' | 'always' | 'off';
export interface CatalogSettings {
  preload?: PreloadMode;
  modelsDir?: string;
  /** Device bytes Warp leaves free beside a session on every GPU; absent, `minimumReserveBytes`. */
  gpuReserveBytes?: number;
  /** Files in the models folder taken off the list, which Warp does not set up again by itself. */
  unlisted?: string[];
}
export interface CatalogDocument extends Record<string, unknown> { version: 2; settings?: CatalogSettings; models: CatalogEntry[] }

export function catalogSettings(document: Pick<CatalogDocument, 'settings'>): Required<Pick<CatalogSettings, 'preload'>> & CatalogSettings {
  const settings: unknown = document.settings ?? {};
  if (!settings || typeof settings !== 'object' || Array.isArray(settings)) throw new Error('settings must be an object');
  const { preload = 'tui', modelsDir, gpuReserveBytes, unlisted } = settings as Record<string, unknown>;
  if (preload !== 'tui' && preload !== 'always' && preload !== 'off') throw new Error('settings.preload must be tui, always or off');
  if (modelsDir !== undefined && (typeof modelsDir !== 'string' || !modelsDir.trim())) throw new Error('settings.modelsDir must be a directory path');
  if (gpuReserveBytes !== undefined && !(Number.isSafeInteger(gpuReserveBytes) && (gpuReserveBytes as number) >= minimumReserveBytes)) throw new Error('gpu-reserve must be at least 512MiB: Sipp keeps that much free beside every load');
  if (unlisted !== undefined && !(Array.isArray(unlisted) && unlisted.every(file => typeof file === 'string'))) throw new Error('settings.unlisted must be a list of file paths');
  return { ...(settings as CatalogSettings), preload };
}
export interface WarpCatalog {
  document: CatalogDocument;
  configurations: WarpConfiguration[];
  errors: { index: number; id: string; message: string }[];
  /** Exact source for optimistic concurrency checks. */
  source?: string;
}

/** The same path policy as a configuration's, so a refused entry is never read to name it. */
function isLocalArtifactPath(value: unknown): boolean {
  try { assertLocalArtifactPath(value); return true; } catch { return false; }
}

export async function parseCatalog(value: unknown, filename: string): Promise<WarpCatalog> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Warp configuration must be a JSON object');
  const object = value as Record<string, unknown>;
  if (object.version !== 2 || !Array.isArray(object.models)) throw new Error('Expected Warp catalog version 2 with a models array');
  const entries = (object.models as unknown[]).map(entry => {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) throw new Error('Each Warp model must be an object');
    return { ...entry } as CatalogEntry;
  });
  const document: CatalogDocument = { ...object, version: 2, models: entries };
  catalogSettings(document);
  const configurations: WarpConfiguration[] = [], errors: WarpCatalog['errors'] = [];
  const used = new Set<string>();
  for (const [index, entry] of entries.entries()) {
    try {
      if (entry.id) {
        if (used.has(entry.id)) throw new Error(`Duplicate model id: ${entry.id}`);
        used.add(entry.id);
      }
      const configuration = await parseConfiguration(entry, filename);
      // The GPU reserve is global; it shapes every load, so each configuration carries it in its load key.
      const reserve = catalogSettings(document).gpuReserveBytes;
      if (reserve !== undefined) configuration.load = { ...configuration.load, gpuReserveBytes: reserve };
      if (!entry.id) {
        let id = readableId(configuration.metadata.family);
        if (used.has(id)) id += `-${configuration.metadata.artifactIdentity.slice(0, 8)}`;
        if (used.has(id)) throw new Error(`Duplicate artifact: ${id}`);
        entry.id = id; used.add(id); configuration.model.id = id;
      }
      configurations.push(configuration);
    } catch (error) {
      if (!entry.id && isLocalArtifactPath(entry.artifactPath)) {
        try {
          const metadata = await readUmaMetadata(path.resolve(path.dirname(filename), entry.artifactPath));
          let id = readableId(metadata.family);
          if (used.has(id)) id += `-${metadata.artifactIdentity.slice(0, 8)}`;
          if (!used.has(id)) { entry.id = id; used.add(id); }
        } catch { /* A missing or malformed artifact keeps its numbered diagnostic. */ }
      }
      errors.push({ index, id: entry.id ?? `model ${index + 1}`, message: entryError(error, entry, index, filename, document) });
    }
  }
  return { document, configurations, errors };
}

/** A missing file says how to get it back: a downloaded one names the `/warp hub` command that restores it. */
function entryError(error: unknown, entry: CatalogEntry, index: number, filename: string, document: CatalogDocument): string {
  if ((error as NodeJS.ErrnoException)?.code !== 'ENOENT' || !isLocalArtifactPath(entry.artifactPath)) return error instanceof Error ? error.message : String(error);
  const file = path.resolve(path.dirname(filename), entry.artifactPath);
  const spec = hubSpecFor(modelsDir(catalogSettings(document).modelsDir), file);
  const reference = entry.id ?? String(index + 1);
  return `Model file not found: ${file}. ${spec ? `Download it again with /warp hub ${spec}, point` : 'Point'} Warp at another copy with /warp config --model ${reference} path <file.uma>, or take it off the list with /warp models unlist ${reference}.`;
}

export async function readCatalog(filename: string): Promise<WarpCatalog> {
  let source: string;
  try { source = await readFile(filename, 'utf8'); }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
    return parseCatalog({ version: 2, models: [] }, filename);
  }
  // Windows editors and PowerShell 5.1 save UTF-8 with a byte-order mark, which JSON.parse refuses. `source`
  // keeps it: saving compares the file's exact text.
  return { ...await parseCatalog(JSON.parse(source.charCodeAt(0) === 0xfeff ? source.slice(1) : source), filename), source };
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
