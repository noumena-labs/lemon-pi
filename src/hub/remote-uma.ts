import { readUmaSource, type UmaMetadata, type UmaSource } from '../runtime/uma.js';

/**
 * Byte ranges of a remote file over HTTP. Hugging Face redirects a resolve URL to its CDN, which honors
 * `Range`; a server that answers a range with the whole body is refused rather than downloaded.
 */
export function httpRangeSource(url: string, options: { size: number; signal?: AbortSignal; maxBytes?: number }): UmaSource & { fetched(): number } {
  const maxBytes = options.maxBytes ?? 48 * 2 ** 20;
  let fetched = 0;
  return {
    size: options.size,
    fetched: () => fetched,
    async read(offset, length) {
      if (fetched + length > maxBytes) throw new Error(`Remote UMA metadata exceeds ${Math.round(maxBytes / 2 ** 20)} MiB`);
      const signal = options.signal ? AbortSignal.any([options.signal, AbortSignal.timeout(60_000)]) : AbortSignal.timeout(60_000);
      const response = await fetch(url, { headers: { range: `bytes=${offset}-${offset + length - 1}` }, signal });
      if (response.status !== 206) {
        await response.body?.cancel();
        throw new Error(`Range request for ${url} returned ${response.status}; the server must support byte ranges`);
      }
      const buffer = Buffer.from(await response.arrayBuffer());
      fetched += buffer.length;
      if (buffer.length !== length) throw new Error(`Range request for ${url} returned ${buffer.length} of ${length} bytes`);
      return buffer;
    },
  };
}

/** Reads a remote artifact's sealed metadata, a few megabytes, without downloading its weights. */
export async function readRemoteUmaMetadata(url: string, size: number, signal?: AbortSignal): Promise<UmaMetadata> {
  return readUmaSource(httpRangeSource(url, { size, signal }));
}
