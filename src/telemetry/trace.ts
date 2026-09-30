import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

let directory: string | null | undefined;

/** The ignored development-state trace directory, resolved once; null when the package root cannot be found. */
function traceDirectory(): string | null {
  if (directory !== undefined) return directory;
  directory = null;
  let root = path.dirname(fileURLToPath(import.meta.url));
  while (true) {
    const manifest = path.join(root, 'package.json');
    try {
      if (existsSync(manifest) && JSON.parse(readFileSync(manifest, 'utf8')).name === '@sipphq/lemon-pi') return directory = path.join(root, '.pi-warp/traces');
    } catch { /* A malformed manifest on the way up is not ours. */ }
    const parent = path.dirname(root);
    if (parent === root) return directory;
    root = parent;
  }
}

/** Trace data is diagnostic: bigints become strings and cycles are cut instead of throwing. */
function serialize(record: unknown): string {
  const ancestors: unknown[] = [];
  return JSON.stringify(record, function (this: unknown, _key, value: unknown) {
    if (typeof value === 'bigint') return value.toString();
    if (!value || typeof value !== 'object') return value;
    // The replacer runs depth-first with `this` as the holder, so the stack ends at the current parent.
    while (ancestors.length && ancestors.at(-1) !== this) ancestors.pop();
    if (ancestors.includes(value)) return '[Circular]';
    ancestors.push(value);
    return value;
  });
}

/** Why tracing is off although `WARP_TRACE_ID` is set, for `/warp info`; undefined when it is on or not requested. */
export function traceProblem(): string | undefined {
  const id = process.env.WARP_TRACE_ID;
  if (!id) return undefined;
  if (!/^[a-zA-Z0-9_-]{1,100}$/.test(id)) return 'Tracing disabled: invalid WARP_TRACE_ID (use 1-100 letters, digits, _ or -)';
  if (!traceDirectory()) return 'Tracing disabled: lemon-pi package root not found';
  return undefined;
}

/**
 * Explicit diagnostic opt-in. Never writes outside ignored repository development state, and never throws:
 * a trace failure must not fail the request it describes.
 */
export function diagnosticTrace(kind: string, data: unknown, requestId?: string): void {
  if (!process.env.WARP_TRACE_ID || traceProblem()) return;
  try {
    const target = traceDirectory()!;
    mkdirSync(target, { recursive: true });
    appendFileSync(path.join(target, process.env.WARP_TRACE_ID + '.jsonl'), serialize({ timestamp: new Date().toISOString(), warning: 'Contains conversation and source-file content', pid: process.pid, cwd: process.cwd(), requestId, kind, data }) + '\n');
  } catch { /* Tracing is best-effort. */ }
}
