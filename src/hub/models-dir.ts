import { readdir, readFile, rm, stat } from 'node:fs/promises';
import path from 'node:path';
import { assertFilePath, parseRepoSpec } from './hf-api.js';

/** Provenance written beside each pulled artifact as `<file>.uma.json`. */
export interface PulledModel { repo: string; revision: string; file: string; sha256?: string; size: number; downloadedAt: string }
export interface LocalModel { path: string; size: number; source?: PulledModel; partial: boolean }

/** `<modelsDir>/<org>/<repo>/<file>`: readable by people and by other Sipp tools. */
export function modelPath(modelsDir: string, repo: string, file: string): string {
  assertFilePath(file);
  const target = path.resolve(modelsDir, ...repo.split('/'), ...file.split('/'));
  // A root such as `D:\` already ends with the separator.
  const root = path.resolve(modelsDir);
  if (!target.startsWith(root.endsWith(path.sep) ? root : root + path.sep)) throw new Error(`Refusing a path outside ${modelsDir}: ${file}`);
  return target;
}

export const sidecarPath = (artifact: string) => `${artifact}.json`;
export const partialPath = (artifact: string) => `${artifact}.partial`;

/** Whether a file lies inside the models folder: the only files Warp deletes. */
export function insideModelsDir(modelsDir: string, file: string): boolean {
  const relative = path.relative(path.resolve(modelsDir), path.resolve(file));
  return !!relative && !relative.startsWith('..') && !path.isAbsolute(relative);
}

/** The `org/repo/file.uma` a models-folder path was downloaded from, by its `<org>/<repo>/<file>` layout. */
export function hubSpecFor(modelsDir: string, file: string): string | undefined {
  if (!insideModelsDir(modelsDir, file)) return undefined;
  const spec = path.relative(path.resolve(modelsDir), path.resolve(file)).split(path.sep).join('/');
  try { return parseRepoSpec(spec).file ? spec : undefined; } catch { return undefined; }
}

/**
 * Deletes an artifact with its provenance and any unfinished download of it; returns the bytes freed. A file
 * another process holds open (a model loaded elsewhere, on Windows) is reported rather than half-deleted.
 */
export async function deleteArtifact(artifact: string): Promise<number> {
  let freed = 0;
  for (const file of [artifact, partialPath(artifact), sidecarPath(artifact), `${partialPath(artifact)}.json`, `${partialPath(artifact)}.json.tmp`]) {
    const size = (await stat(file).catch(() => undefined))?.size;
    if (size === undefined) continue;
    try { await rm(file); }
    catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code === 'EBUSY' || code === 'EPERM') throw new Error(`${path.basename(file)} is in use by another program, perhaps a Pi with it loaded. Unload it there (/warp config unload) and retry.`);
      throw error;
    }
    freed += size;
  }
  return freed;
}

export async function readSidecar(artifact: string): Promise<PulledModel | undefined> {
  try { return JSON.parse(await readFile(sidecarPath(artifact), 'utf8')) as PulledModel; }
  catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return undefined; throw error; }
}

/** Artifacts and unfinished downloads under the models directory. */
export async function listLocalModels(modelsDir: string): Promise<LocalModel[]> {
  const found: LocalModel[] = [];
  const walk = async (directory: string, depth: number): Promise<void> => {
    let entries;
    try { entries = await readdir(directory, { withFileTypes: true }); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return; throw error; }
    for (const entry of entries) {
      const full = path.join(directory, entry.name);
      // A linked model or folder (a symlink, or a junction on Windows) is followed; a dangling link is skipped.
      const kind = entry.isSymbolicLink() ? await stat(full).catch(() => undefined) : entry;
      if (!kind) continue;
      if (kind.isDirectory() && depth < 8) await walk(full, depth + 1);
      else if (kind.isFile() && /\.uma(\.partial)?$/i.test(entry.name)) {
        const partial = entry.name.toLowerCase().endsWith('.partial');
        const artifact = partial ? full.slice(0, -'.partial'.length) : full;
        const source = await readSidecar(artifact).catch(() => undefined);
        found.push({ path: artifact, size: (await stat(full)).size, partial, ...(source ? { source } : {}) });
      }
    }
  };
  await walk(path.resolve(modelsDir), 0);
  return found.sort((a, b) => a.path.localeCompare(b.path));
}
