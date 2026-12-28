import { readUmaSource, type UmaMetadata, type UmaSource } from '../runtime/uma.js';

const readAhead = 64 * 1024;

/**
 * Byte ranges of a remote file over HTTP. Hugging Face redirects a resolve URL to its CDN, which honors
 * `Range`; a server that answers a range with the whole body is refused rather than downloaded. A read fetches at least
 * `readAhead` bytes and later reads within them ask nothing, as an artifact's first sections are small and adjacent.
 */
export function httpRangeSource(url: string, options: { size: number; signal?: AbortSignal; maxBytes?: number }): UmaSource & { fetched(): number } {
  const maxBytes = options.maxBytes ?? 48 * 2 ** 20;
  let fetched = 0;
  const blocks: Array<{ offset: number; bytes: Buffer }> = [];
  return {
    size: options.size,
    fetched: () => fetched,
    async read(offset, wanted) {
      const block = blocks.find(({ offset: start, bytes }) => start <= offset && offset + wanted <= start + bytes.length);
      if (block) return block.bytes.subarray(offset - block.offset, offset - block.offset + wanted);
      const length = Math.max(wanted, Math.min(readAhead, options.size - offset));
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
      blocks.push({ offset, bytes: buffer });
      return buffer.subarray(0, wanted);
    },
  };
}

/**
 * Reads a remote artifact's sealed metadata without its tokenizer or weights. The download checks the whole file, and the
 * sections' own digests are checked when it is set up.
 */
export async function readRemoteUmaMetadata(url: string, size: number, signal?: AbortSignal): Promise<UmaMetadata> {
  return readUmaSource(httpRangeSource(url, { size, signal }), { preview: true });
}
