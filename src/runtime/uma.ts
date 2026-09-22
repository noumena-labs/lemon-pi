import { open } from 'node:fs/promises';
import { blake3 } from '@noble/hashes/blake3.js';

/** `weightBytes` is the length of the weight arena, which Warp keeps resident on the device. */
export interface UmaMetadata { modelRevision: string; family: string; artifactIdentity: string; backend: string; maximumContext: number; weightBytes: number; tools: boolean; thinking: boolean; thinkingSwitchable?: boolean }
const limit = 32 * 1024 * 1024;
/** Read only bounded metadata sections; weight bytes are never read or hashed here. */
export async function readUmaMetadata(filename: string): Promise<UmaMetadata> {
  const file = await open(filename, 'r');
  try {
    const size = (await file.stat()).size;
    const read = async (offset: number, length: number) => {
      if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(length) || offset < 0 || length < 1 || length > limit || offset + length > size) throw new Error('Invalid or oversized UMA metadata range');
      const buffer = Buffer.alloc(length);
      let done = 0;
      while (done < length) { const { bytesRead } = await file.read(buffer, done, length - done, offset + done); if (!bytesRead) throw new Error('Truncated UMA metadata'); done += bytesRead; }
      return buffer;
    };
    const header = await read(0, 64);
    if (header.toString('ascii', 0, 4) !== 'UMA!' || header.readUInt16LE(4) !== 1 || header.readUInt16LE(6) !== 64) throw new Error('Unsupported UMA container version or header');
    const tocOffset = Number(header.readBigUInt64LE(8)), tocLength = Number(header.readBigUInt64LE(16));
    if (tocOffset < 64) throw new Error('Invalid UMA table range');
    const toc: unknown = JSON.parse((await read(tocOffset, tocLength)).toString('utf8'));
    if (!Array.isArray(toc) || toc.length > 128) throw new Error('Invalid UMA table');
    const ranges: Array<[number, number]> = [[0, 64], [tocOffset, tocOffset + tocLength]];
    const sections = new Map<string, { codec: string; offset: number; len: number; blake3: string }>();
    for (const row of toc) {
      if (!row || typeof row.kind !== 'string' || sections.has(row.kind) || !Number.isSafeInteger(row.offset) || !Number.isSafeInteger(row.len) || row.offset < 64 || row.len < 1 || row.offset + row.len > size || !Number.isSafeInteger(row.offset + row.len)) throw new Error('Invalid UMA section range or duplicate kind');
      if (ranges.some(([a, b]) => row.offset < b && row.offset + row.len > a)) throw new Error('Overlapping UMA sections');
      ranges.push([row.offset, row.offset + row.len]); sections.set(row.kind, row);
    }
    const section = async (kind: string) => {
      const row = sections.get(kind);
      if (!row || row.codec !== 'json' || !/^[a-f0-9]{64}$/.test(row.blake3)) throw new Error(`Missing or invalid UMA ${kind} metadata`);
      const bytes = await read(row.offset, row.len);
      if (Buffer.from(blake3(bytes)).toString('hex') !== row.blake3) throw new Error(`UMA ${kind} metadata digest mismatch`);
      return JSON.parse(bytes.toString('utf8'));
    };
    const manifest = await section('manifest'), target = await section('target'), model = await section('model_interface');
    const text = (value: unknown, field: string): string => { if (typeof value !== 'string' || !value.trim()) throw new Error(`Missing UMA ${field}`); return value; };
    const maximumContext: unknown = model?.generation?.max_context;
    if (!Number.isSafeInteger(maximumContext) || (maximumContext as number) < 1) throw new Error('Invalid UMA maximum context');
    // The arena's range comes from the table; its bytes are never read here.
    const weights = sections.get('weights');
    if (!weights) throw new Error('Missing UMA weight arena');
    // The artifact states how its model writes tool calls and marks reasoning, sealed when it was
    // baked; Warp reads its output by the same record, so what Pi is told here is what it serves.
    const serving = model?.serving;
    return { modelRevision: text(manifest?.identity?.model_revision_id, 'model revision'), family: text(manifest?.identity?.model_family_id, 'family'), artifactIdentity: text(manifest?.identity?.artifact_build_id, 'artifact identity'), backend: text(target?.backend, 'backend target'), maximumContext: maximumContext as number, weightBytes: weights.len,
      tools: serving?.tools != null, thinking: serving?.thinking != null, thinkingSwitchable: serving?.thinking?.switchable === true };
  } finally { await file.close(); }
}
