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

/** One transfer per target, across processes: the holder's pid is kept in `<target>.lock`. */
async function lock(target: string): Promise<() => Promise<void>> {
  const filename = `${target}.lock`;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      await writeFile(filename, String(process.pid), { flag: 'wx' });
      return () => unlink(filename).catch(() => {});
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      const pid = Number((await readFile(filename, 'utf8').catch(() => '')).trim());
      let alive = false;
      try { if (pid) { process.kill(pid, 0); alive = true; } } catch { /* The holder exited. */ }
      if (alive) throw new Error(`${path.basename(target)} is already being downloaded by process ${pid}`);
      await unlink(filename).catch(() => {});
    }
  }
  throw new Error(`Cannot lock ${filename}`);
}

/**
 * Downloads to `<target>.partial`, resuming an earlier partial after re-hashing it, verifies size and sha256,
 * then renames into place and writes provenance beside it. A cancelled transfer keeps its partial for the
 * next attempt; a corrupt one is deleted.
 */
export async function downloadFile(options: DownloadOptions): Promise<string> {
  const { url, target, size, sha256, signal, onProgress } = options;
  await mkdir(path.dirname(target), { recursive: true });
  const unlock = await lock(target);
  const partial = partialPath(target);
  try {
    let hash = createHash('sha256');
    let offset = 0;
    const existing = await stat(partial).catch(() => undefined);
    if (existing && existing.size <= size) {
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
      await rm(partial, { force: true });
      throw new Error(`Downloaded file does not match its published sha256 (${hex}, expected ${sha256}); the partial download was deleted`);
    }
    await rename(partial, target);
    const source: PulledModel = { ...options.source, sha256: hex, size, downloadedAt: new Date().toISOString() };
    await writeFile(sidecarPath(target), `${JSON.stringify(source, null, 2)}\n`);
    return target;
  } finally { await unlock(); }
}
