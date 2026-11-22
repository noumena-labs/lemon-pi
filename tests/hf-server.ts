import { createHash } from 'node:crypto';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

/** Test-only Hugging Face Hub: API listings, resolve redirects and a CDN with byte ranges and injected faults. */
export interface HubFixture {
  url: string;
  /** Body bytes the CDN has sent. */
  served(): number;
  /** The CDN requests' Range headers, in arrival order; `-` for a request without one. */
  ranges: string[];
  /** The most CDN responses that were in flight at once. */
  peakConnections(): number;
  faults: { dropAfter?: number; ignoreRange?: boolean; corrupt?: boolean; rateLimit?: boolean; throttleMs?: number };
  close(): Promise<void>;
}

export const fixtureRevision = 'c0ffee'.padEnd(40, '0');

export async function startHubFixture(repos: Record<string, Record<string, Buffer>>): Promise<HubFixture> {
  let served = 0, open = 0, peak = 0;
  const ranges: string[] = [];
  const faults: HubFixture['faults'] = {};
  const sha256 = (buffer: Buffer) => createHash('sha256').update(buffer).digest('hex');
  const json = (response: import('node:http').ServerResponse, value: unknown, status = 200) => { response.writeHead(status, { 'content-type': 'application/json' }); response.end(JSON.stringify(value)); };
  const server: Server = createServer((request, response) => {
    const url = new URL(request.url!, 'http://fixture');
    if (faults.rateLimit) { response.writeHead(429, { 'retry-after': '7' }); response.end(); return; }
    if (url.pathname === '/api/models') {
      const author = url.searchParams.get('author'), search = url.searchParams.get('search') ?? '';
      return json(response, Object.entries(repos).filter(([id]) => id.startsWith(`${author}/`) && id.includes(search))
        .map(([id, files]) => ({ id, siblings: [...Object.keys(files), 'README.md'].map(rfilename => ({ rfilename })) })));
    }
    let match = /^\/api\/models\/([^/]+\/[^/]+)\/revision\/([^/]+)$/.exec(url.pathname);
    if (match) return repos[match[1]!] ? json(response, { id: match[1], sha: fixtureRevision }) : json(response, { error: 'not found' }, 404);
    match = /^\/api\/models\/([^/]+\/[^/]+)\/tree\/([^/]+)$/.exec(url.pathname);
    if (match) {
      const files = repos[match[1]!];
      if (!files || match[2] !== fixtureRevision) return json(response, { error: 'not found' }, 404);
      return json(response, [{ type: 'file', path: 'README.md', size: 10 }, ...Object.entries(files).map(([path, bytes]) => ({ type: 'file', path, size: bytes.length, lfs: { oid: sha256(bytes), size: bytes.length } }))]);
    }
    match = /^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(url.pathname);
    if (match) { response.writeHead(302, { location: `/cdn/${match[1]}/${match[3]}` }); response.end(); return; }
    match = /^\/cdn\/([^/]+\/[^/]+)\/(.+)$/.exec(url.pathname);
    const file = match && repos[match[1]!]?.[decodeURIComponent(match[2]!)];
    if (!file) return json(response, { error: 'not found' }, 404);
    ranges.push(request.headers.range ?? '-');
    peak = Math.max(peak, ++open);
    response.once('close', () => { open--; });
    let body = file, status = 200;
    const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? '');
    if (range && !faults.ignoreRange) {
      const start = Number(range[1]), end = range[2] ? Number(range[2]) : file.length - 1;
      if (start >= file.length) { response.writeHead(416); response.end(); return; }
      body = file.subarray(start, end + 1); status = 206;
      response.setHeader('content-range', `bytes ${start}-${end}/${file.length}`);
    }
    if (faults.corrupt) { body = Buffer.from(body); body[body.length - 1]! ^= 0xff; }
    response.writeHead(status, { 'content-length': body.length, 'accept-ranges': 'bytes' });
    if (faults.dropAfter !== undefined && body.length > faults.dropAfter) {
      const part = body.subarray(0, faults.dropAfter);
      served += part.length;
      response.write(part, () => response.destroy());
      return;
    }
    if (faults.throttleMs) {
      // 256 KiB at a time, so a client can act in the middle of a transfer.
      let at = 0;
      const next = () => {
        if (response.destroyed) return;
        const part = body.subarray(at, at += 256 * 1024);
        served += part.length;
        if (at >= body.length) response.end(part); else response.write(part, () => setTimeout(next, faults.throttleMs));
      };
      next();
      return;
    }
    served += body.length;
    response.end(body);
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, served: () => served, ranges, peakConnections: () => peak, faults,
    close: () => new Promise(resolve => { server.closeAllConnections(); server.close(() => resolve()); }) };
}
