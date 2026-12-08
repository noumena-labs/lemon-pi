import { createHash } from 'node:crypto';
import { mkdir, open, readFile, rename, rm, stat, statfs, unlink, writeFile } from 'node:fs/promises';
import http, { type IncomingMessage } from 'node:http';
import https from 'node:https';
import path from 'node:path';
import { partialPath, sidecarPath, type PulledModel } from './models-dir.js';
import { gib } from '../runtime/bytes.js';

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
  /** Connections fetching byte ranges at once (default 16); 1 fetches the chunks one after another. */
  connections?: number;
  /** Bytes per range request (default 64 MiB): what a resumed download skips or fetches again. */
  chunkBytes?: number;
  /** Wait before retrying a chunk whose connection failed, doubled for each further attempt (default 1 s). */
  retryDelayMs?: number;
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

/** A failure retrying cannot fix: the server refused the request, or served other bytes than asked for. */
class FatalDownloadError extends Error {}
const defaultConnections = 16, defaultChunkBytes = 64 * 2 ** 20, attempts = 4;

/**
 * Range requests go through node:http(s) rather than fetch: on Windows, fetch held 8 connections to Hugging Face's
 * CDN to 5.5 MiB/s in all, where node:https carried 18 MiB/s over 8 and 27 MiB/s over 16, as curl does.
 */
function get(target: string, range: string, agents: { http: http.Agent; https: https.Agent }, signal: AbortSignal): Promise<IncomingMessage> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(target);
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') { reject(new FatalDownloadError(`Cannot download ${target}: only http and https are supported`)); return; }
    const client = parsed.protocol === 'https:' ? https : http;
    const request = client.get(parsed, { agent: parsed.protocol === 'https:' ? agents.https : agents.http, headers: { range }, signal }, resolve);
    request.on('error', reject);
  });
}

/** What a partial holds: the chunks finished so far, of the bytes `identity` names. */
interface PartialRecord { identity: string; chunkBytes: number; done: number[] }

/**
 * The finished chunks of a resumable partial, or nothing when it must start over. A record written before downloads
 * ran in parallel is the identity alone, for a partial that holds one contiguous prefix of the file.
 */
async function readRecord(origin: string, identity: string, prefixBytes: number, size: number, chunkBytes: number): Promise<{ chunkBytes: number; done: Set<number> } | undefined> {
  const text = await readFile(origin, 'utf8').catch(() => undefined);
  if (text === undefined) return undefined;
  if (text === identity) {
    const done = new Set<number>();
    for (let index = 0; index * chunkBytes < size && Math.min(size, (index + 1) * chunkBytes) <= prefixBytes; index++) done.add(index);
    return { chunkBytes, done };
  }
  try {
    const record = JSON.parse(text) as Partial<PartialRecord>;
    if (record.identity !== identity || !Number.isSafeInteger(record.chunkBytes) || record.chunkBytes! < 1 || !Array.isArray(record.done)) return undefined;
    const count = Math.ceil(size / record.chunkBytes!);
    return { chunkBytes: record.chunkBytes!, done: new Set(record.done.filter(index => Number.isSafeInteger(index) && index >= 0 && index < count)) };
  } catch { return undefined; }
}

/**
 * Downloads to `<target>.partial` over several connections at once, each fetching fixed-size byte ranges into place,
 * verifies size and sha256, then renames into place and writes provenance beside it. Hugging Face's CDN limits each
 * connection, so parallel ranges are what make a 13 GiB download take minutes rather than an hour.
 *
 * `<target>.partial.json` records which chunks are finished and names the bytes the partial holds, so a cancelled or
 * crashed transfer fetches only what is missing, while a partial of another revision, or of a file updated since,
 * is started over rather than spliced. The hash is taken over finished chunks in file order while later ones still
 * download. A server that ignores Range is read in one stream; a corrupt result is deleted.
 */
export async function downloadFile(options: DownloadOptions): Promise<string> {
  const { url, target, size, sha256, signal, onProgress } = options;
  await mkdir(path.dirname(target), { recursive: true });
  const unlock = await lock(target);
  const partial = partialPath(target), origin = `${partial}.json`;
  // The published hash names the bytes wherever they are served; without one, the pinned URL does.
  const identity = JSON.stringify(sha256 ? { size, sha256 } : { size, url });
  try {
    const existing = await stat(partial).catch(() => undefined);
    const record = existing && existing.size <= size ? await readRecord(origin, identity, existing.size, size, options.chunkBytes ?? defaultChunkBytes) : undefined;
    if (existing && !record) await rm(partial);
    const chunkBytes = record?.chunkBytes ?? options.chunkBytes ?? defaultChunkBytes;
    const count = Math.ceil(size / chunkBytes);
    const bounds = (index: number): [number, number] => [index * chunkBytes, Math.min(size, (index + 1) * chunkBytes)];
    const length = (index: number) => bounds(index)[1] - bounds(index)[0];
    const done = record?.done ?? new Set<number>();
    let doneBytes = [...done].reduce((total, index) => total + length(index), 0);
    const allocated = record ? existing!.size : 0;
    if (allocated < size) {
      const { bavail, bsize } = await statfs(path.dirname(target));
      if (bavail * bsize < size - allocated) throw new Error(`Not enough disk space in ${path.dirname(target)}: ${gib(size - allocated)} needed`);
    }
    const file = await open(partial, record ? 'r+' : 'w+');
    // One controller stops every connection: the caller's cancel, or the first failure that retries cannot fix.
    const internal = new AbortController();
    const cancel = () => internal.abort(signal?.reason);
    if (signal?.aborted) cancel(); else signal?.addEventListener('abort', cancel, { once: true });
    let saving: Promise<void> = Promise.resolve(), hashing: Promise<void> = Promise.resolve();
    let closeAgents = () => {};
    // The record and hash chains run beside the transfer and are awaited at its end; a cancel can reject them first,
    // so each link is marked handled when made and still rejects when awaited.
    const chained = (promise: Promise<void>) => { promise.catch(() => {}); return promise; };
    try {
      if ((await file.stat()).size !== size) await file.truncate(size);
      // A chunk is recorded only once its bytes are on disk, so a crash can lose a chunk but never claim one it lacks.
      const save = () => saving = chained(saving.then(async () => {
        await file.datasync();
        await writeFile(`${origin}.tmp`, JSON.stringify({ identity, chunkBytes, done: [...done].sort((a, b) => a - b) } satisfies PartialRecord));
        await rename(`${origin}.tmp`, origin);
      }));
      await save();

      // The hash follows finished chunks in file order, reading back bytes just written (still in the page cache).
      let hash = createHash('sha256'), hashed = 0, finishing = false;
      const buffer = Buffer.alloc(Math.max(1, Math.min(4 * 2 ** 20, chunkBytes)));
      const advance = () => hashing = chained(hashing.then(async () => {
        const verifyStarted = performance.now(), verifyFrom = hashed ? bounds(hashed)[0] : 0;
        while (hashed < count && done.has(hashed)) {
          const [start, end] = bounds(hashed);
          for (let at = start; at < end;) {
            if (internal.signal.aborted) throw internal.signal.reason ?? new Error('Download cancelled');
            const { bytesRead } = await file.read(buffer, 0, Math.min(buffer.length, end - at), at);
            if (!bytesRead) throw new Error(`${partial} is shorter than its recorded chunks`);
            hash.update(buffer.subarray(0, bytesRead));
            at += bytesRead;
            if (finishing) onProgress?.({ phase: 'verifying', received: at, total: size, bytesPerSecond: rate(at - verifyFrom, verifyStarted) });
          }
          hashed++;
        }
      }));
      advance();

      let inflight = 0, startedBytes = doneBytes;
      const started = performance.now();
      const report = () => onProgress?.({ phase: 'downloading', received: doneBytes + inflight, total: size, bytesPerSecond: rate(doneBytes + inflight - startedBytes, started) });
      // Hugging Face redirects every request to a signed CDN URL; the first answer's location serves the rest, and an
      // expired signature (401, 403 or 410 from the CDN) sends the next request back through Hugging Face.
      const agents = { http: new http.Agent({ keepAlive: true, maxSockets: 64 }), https: new https.Agent({ keepAlive: true, maxSockets: 64 }) };
      closeAgents = () => { agents.http.destroy(); agents.https.destroy(); };
      let resolved: string | undefined;
      const request = async (start: number, end: number): Promise<IncomingMessage> => {
        let target = resolved ?? url, cached = resolved !== undefined;
        for (let hop = 0; hop < 10; hop++) {
          const response = await get(target, `bytes=${start}-${end - 1}`, agents, internal.signal);
          const status = response.statusCode ?? 0;
          if (status >= 300 && status < 400 && response.headers.location) {
            response.resume();
            target = new URL(response.headers.location, target).href; cached = false;
            continue;
          }
          if (cached && (status === 401 || status === 403 || status === 410)) { response.resume(); target = url; cached = false; resolved = undefined; continue; }
          if (status === 206 || status === 200) resolved = target;
          return response;
        }
        throw new FatalDownloadError(`Download of ${url} was redirected too many times`);
      };
      const finished = (index: number) => { done.add(index); doneBytes += length(index); report(); void save(); advance(); };
      /** Writes a body at `start` as it arrives; nothing is held in memory beyond one network read. */
      const writeBody = async (response: IncomingMessage, start: number, end: number, onBytes: (bytes: number) => void) => {
        let position = start;
        for await (const piece of response as AsyncIterable<Buffer>) {
          if (position + piece.length > end) throw new FatalDownloadError(`Download of ${url} sent more than the ${end - start} bytes requested at ${start}`);
          for (let offset = 0; offset < piece.length;) offset += (await file.write(piece, offset, piece.length - offset, position + offset)).bytesWritten;
          position += piece.length;
          onBytes(piece.length);
        }
        if (position !== end) throw new Error(`Download of ${url} ended after ${position - start} of ${end - start} bytes at ${start}`);
      };
      const checkRange = (response: IncomingMessage, start: number, end: number) => {
        const status = response.statusCode ?? 0;
        if (status !== 206) {
          response.destroy();
          const retryable = status === 408 || status === 429 || status >= 500;
          throw new (retryable ? Error : FatalDownloadError)(`Download of ${url} failed with HTTP ${status}`);
        }
        const answered = response.headers['content-range'];
        const range = /^bytes (\d+)-(\d+)\/(\d+|\*)$/.exec(answered ?? '');
        if (!range || Number(range[1]) !== start || Number(range[2]) !== end - 1 || (range[3] !== '*' && Number(range[3]) !== size)) {
          response.destroy();
          throw new FatalDownloadError(`Download of ${url} answered bytes ${start}-${end - 1} with ${answered ?? 'no Content-Range'}; the file may have changed since it was listed`);
        }
      };
      /** One chunk, retried with backoff when a connection drops or the server falters. */
      const fetchChunk = async (index: number, opened?: IncomingMessage) => {
        const [start, end] = bounds(index);
        for (let attempt = 1; ; attempt++) {
          let received = 0;
          try {
            const response = opened ?? await request(start, end);
            opened = undefined;
            checkRange(response, start, end);
            await writeBody(response, start, end, bytes => { received += bytes; inflight += bytes; report(); });
            inflight -= received;
            finished(index);
            return;
          } catch (error) {
            inflight -= received;
            if (internal.signal.aborted || error instanceof FatalDownloadError || attempt >= attempts) throw error;
            await sleep((options.retryDelayMs ?? 1000) * 2 ** (attempt - 1));
          }
        }
      };
      /** A server that ignores Range sends the whole file from its first byte: start over and read it in one stream. */
      const streamWhole = async (response: IncomingMessage) => {
        const sent = Number(response.headers['content-length'] ?? size);
        if (sent !== size) { response.destroy(); throw new FatalDownloadError(`Download of ${url} is ${sent} bytes, not the ${size} listed`); }
        await hashing;
        hash = createHash('sha256'); hashed = 0; done.clear(); doneBytes = 0; startedBytes = 0;
        await save();
        let next = 0;
        await writeBody(response, 0, size, bytes => {
          inflight += bytes;
          while (next < count && length(next) <= inflight) { inflight -= length(next); finished(next++); }
          report();
        });
      };

      const pending = Array.from({ length: count }, (_, index) => index).filter(index => !done.has(index));
      if (pending.length) {
        const first = pending.shift()!;
        const probe = await request(...bounds(first));
        if (probe.statusCode === 200) await streamWhole(probe);
        else {
          let next = 0;
          const worker = async (opened?: IncomingMessage) => {
            if (opened) await fetchChunk(first, opened);
            while (next < pending.length) await fetchChunk(pending[next++]!);
          };
          const connections = Math.max(1, Math.min(options.connections ?? defaultConnections, pending.length + 1));
          const workers = [worker(probe), ...Array.from({ length: connections - 1 }, () => worker())];
          try { await Promise.all(workers); }
          catch (error) { internal.abort(error); await Promise.allSettled(workers); throw error; }
        }
      }
      finishing = true;
      await advance();
      await saving;
      if (hashed !== count) throw new Error(`Downloaded ${doneBytes} of ${size} bytes; pull again to resume`);
      const hex = hash.digest('hex');
      await file.close();
      if (sha256 && hex !== sha256) {
        await rm(partial, { force: true }); await rm(origin, { force: true });
        throw new Error(`Downloaded file does not match its published sha256 (${hex}, expected ${sha256}); the partial download was deleted`);
      }
      await rename(partial, target);
      await rm(origin, { force: true });
      const source: PulledModel = { ...options.source, sha256: hex, size, downloadedAt: new Date().toISOString() };
      await writeFile(sidecarPath(target), `${JSON.stringify(source, null, 2)}\n`);
      return target;
    } finally {
      signal?.removeEventListener('abort', cancel);
      internal.abort();
      closeAgents();
      await hashing.catch(() => {}); await saving.catch(() => {});
      await file.close().catch(() => {});
    }
  } finally { await unlock(); }
}
