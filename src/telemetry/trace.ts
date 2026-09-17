import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** Explicit diagnostic opt-in. Never writes outside ignored repository development state. */
export function diagnosticTrace(kind: string, data: unknown, requestId?: string): void {
  const id = process.env.WARP_TRACE_ID;
  if (!id) return;
  if (!/^[a-zA-Z0-9_-]{1,100}$/.test(id)) throw new Error('Invalid WARP_TRACE_ID');
  let root = path.dirname(fileURLToPath(import.meta.url));
  while (true) {
    const manifest = path.join(root, 'package.json');
    if (existsSync(manifest) && JSON.parse(readFileSync(manifest, 'utf8')).name === '@sipphq/pi-warp') break;
    const parent = path.dirname(root); if (parent === root) throw new Error('Trace package root not found'); root = parent;
  }
  const directory = path.join(root, '.pi-warp/traces'); mkdirSync(directory, { recursive: true });
  appendFileSync(path.join(directory, id + '.jsonl'), JSON.stringify({ timestamp: new Date().toISOString(), warning: 'Contains conversation and source-file content', pid: process.pid, cwd: process.cwd(), requestId, kind, data }) + '\n');
}
