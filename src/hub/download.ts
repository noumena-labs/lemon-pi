import { createHash, type Hash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, open, readFile, rename, rm, stat, statfs, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import type { ReadableStream } from 'node:stream/web';
import { partialPath, sidecarPath, type PulledModel } from './models-dir.js';

export interface DownloadProgress { phase: 'verifying' | 'downloading'; received: number; total: number; bytesPerSecond: number }
export interface DownloadOptions {
  url: string;
  target: string;
  size: number;
  /** Expected content hash; Hugging Face publishes it for LFS files. */
  sha256?: string;
  source: Omit<PulledModel, 'downloadedAt' | 'sha256' | 'size'>;
  signal?: AbortSignal;
  onProgress?(progress: DownloadProgress): void;
}

const rate = (bytes: number, started: number) => bytes * 1000 / Math.max(1, performance.now() - started);
const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));
const age = async (filename: string) => Date.now() - ((await stat(filename).catch(() => undefined))?.mtimeMs ?? Date.now());
/** A process that exists but may not be signalled (EPERM) is running too. */
function running(pid: number): boolean {
  try { process.kill(pid, 0); return true; } catch (error) { return (error as NodeJS.ErrnoException).code === 'EPERM'; }
}

/** The live process downloading into `target`, if any. */
export async function downloadingProcess(target: string): Promise<number | undefined> {
  const pid = Number((await readFile(`${target}.lock`, 'utf8').catch(() => '')).trim());
  return pid && running(pid) ? pid : undefined;
}

/**
 * One transfer per target, across processes: the holder's pid is kept in `<target>.lock`. The lock file exists
 * before its pid is written, so an empty one is still being created. Only the process holding
 * `<target>.lock.break` deletes a dead holder's lock, and only while it still reads as that holder's: without
 * it, two racers could each delete the other's fresh lock and both download into one partial.
 */
async function lock(target: string): Promise<() => Promise<void>> {
  const filename = `${target}.lock`, breaker = `${filename}.break`;
  for (let attempt = 0; attempt < 50; attempt++) {
    try {
      await writeFile(filename, String(process.pid), { flag: 'wx' });
      return async () => { if (await readFile(filename, 'utf8').catch(() => undefined) === String(process.pid)) await unlink(filename).catch(() => {}); };
    } catch (error) { if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error; }
    const held = await readFile(filename, 'utf8').catch(() => undefined);
    if (held === undefined) continue;
    const pid = Number(held.trim());
    if (pid && running(pid)) throw new Error(`${path.basename(target)} is already being downloaded by process ${pid}. If no download is running, delete ${filename} and retry.`);
    // An empty lock is being written; one left empty for long belongs to a process that crashed creating it.
    if (!pid && await age(filename) < 10_000) { await sleep(100); continue; }
    try { await writeFile(breaker, String(process.pid), { flag: 'wx' }); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      // Another process is clearing the dead lock. A breaker is held for milliseconds, so an old one was left by a crash.
      if (await age(breaker) > 10_000) await unlink(breaker).catch(() => {});
      await sleep(100); continue;
    }
    try { if (await readFile(filename, 'utf8').catch(() => undefined) === held) await unlink(filename).catch(() => {}); }
    finally { await unlink(breaker).catch(() => {}); }
  }
  throw new Error(`Cannot lock ${filename}; retry the download`);
}

/**
 * Downloads to `<target>.partial`, resuming an earlier partial after re-hashing it, verifies size and sha256,
 * then renames into place and writes provenance beside it. A cancelled transfer keeps its partial for the
 * next attempt; a corrupt one is deleted. `<target>.partial.json` names the bytes a partial holds, so a
 * partial of another revision, or of a file updated since, is started over rather than spliced.
 */
export async function downloadFile(options: DownloadOptions): Promise<string> {
  const { url, target, size, sha256, signal, onProgress } = options;
  await mkdir(path.dirname(target), { recursive: true });
  const unlock = await lock(target);
  const partial = partialPath(target), origin = `${partial}.json`;
  // The published hash names the bytes wherever they are served; without one, the pinned URL does.
  const identity = JSON.stringify(sha256 ? { size, sha256 } : { size, url });
  try {
    let hash = createHash('sha256');
    let offset = 0;
    const existing = await stat(partial).catch(() => undefined);
    const resumable = existing && existing.size <= size && await readFile(origin, 'utf8').catch(() => undefined) === identity;
    if (resumable) {
      const started = performance.now();
      for await (const chunk of createReadStream(partial, { highWaterMark: 4 * 2 ** 20, signal })) {
        hash.update(chunk as Buffer);
        offset += (chunk as Buffer).length;
        onProgress?.({ phase: 'verifying', received: offset, total: size, bytesPerSecond: rate(offset, started) });
      }
    } else if (existing) await rm(partial);
    if (offset < size) {
      const { bavail, bsize } = await statfs(path.dirname(target));
      if (bavail * bsize < size - offset) throw new Error(`Not enough disk space in ${path.dirname(target)}: ${((size - offset) / 2 ** 30).toFixed(2)} GiB needed`);
      await writeFile(origin, identity);
      const response = await fetch(url, { headers: offset ? { range: `bytes=${offset}-` } : {}, signal: signal ?? null });
      // A server that ignores the range sends the whole file: start over rather than append it.
      if (response.status === 200 && offset) { offset = 0; hash = createHash('sha256'); }
      else if (response.status !== (offset ? 206 : 200)) {
        await response.body?.cancel();
        throw new Error(`Download of ${url} failed with HTTP ${response.status}`);
      }
      let received = offset;
      const started = performance.now(), base = offset;
      const meter = new Transform({ transform(chunk: Buffer, _encoding, callback) {
        hash.update(chunk);
        received += chunk.length;
        if (received > size) { callback(new Error(`Download of ${url} exceeds its declared ${size} bytes`)); return; }
        onProgress?.({ phase: 'downloading', received, total: size, bytesPerSecond: rate(received - base, started) });
        callback(null, chunk);
      } });
      await pipeline(Readable.fromWeb(response.body as ReadableStream), meter, createWriteStream(partial, { flags: offset ? 'a' : 'w', flush: true }), { signal });
    }
    const actual = (await stat(partial)).size;
    if (actual !== size) throw new Error(`Downloaded ${actual} of ${size} bytes; pull again to resume`);
    const hex = hash.digest('hex');
    if (sha256 && hex !== sha256) {
      await rm(partial, { force: true }); await rm(origin, { force: true });
      throw new Error(`Downloaded file does not match its published sha256 (${hex}, expected ${sha256}); the partial download was deleted`);
    }
    await rename(partial, target);
    await rm(origin, { force: true });
    const source: PulledModel = { ...options.source, sha256: hex, size, downloadedAt: new Date().toISOString() };
    await writeFile(sidecarPath(target), `${JSON.stringify(source, null, 2)}\n`);
    return target;
  } finally { await unlock(); }
}
