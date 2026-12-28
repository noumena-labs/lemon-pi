import { open, stat } from 'node:fs/promises';
import path from 'node:path';
import { blake3 } from '@noble/hashes/blake3.js';
import type { WarpCapabilities } from './types.js';

/** `description` is the artifact's own explanation of the tunable, when its package declared one. */
export interface UmaTuningDomain { minimum: number; maximum: number; default: number; description?: string }
/**
 * `appleFamily` is the oldest Apple GPU family that a Metal artifact's kernels are correct on, when it states one.
 * `cudaCapability` is the lowest compute capability that a CUDA artifact's kernels run on, times ten.
 * `weightBytes` is the part of the weight arena that must fit on the device; Warp can keep the rest in system memory.
 */
export interface UmaMetadata { modelRevision: string; family: string; sourceCheckpoint?: string; artifactIdentity: string; backend: string; appleFamily?: number; cudaCapability?: number; maximumContext: number; weightBytes: number; tools: boolean; thinking: boolean; thinkingSwitchable?: boolean; reasoningEfforts?: string[]; defaultReasoningEffort?: string; continues: boolean; bakedPrompts?: number[]; samplingDefaults?: Record<string, unknown>; tuningDomains: Record<string, UmaTuningDomain> }
const limit = 32 * 1024 * 1024;

/**
 * Parsed metadata by path, size and modification time. Reading it hashes ~9 MB for a large artifact, and
 * catalog edits, `/warp config` and fitting ask repeatedly. It lives on globalThis because Pi re-imports
 * extensions for every session.
 */
const cache: Map<string, UmaMetadata> = ((globalThis as Record<symbol, unknown>)[Symbol.for('@sipphq/pi-warp/uma-metadata')] ??= new Map()) as Map<string, UmaMetadata>;

/** Read only bounded metadata sections; weight bytes are never read or hashed here. */
export async function readUmaMetadata(filename: string): Promise<UmaMetadata> {
  const info = await stat(filename);
  const key = `${path.resolve(filename)}|${info.size}|${info.mtimeMs}`;
  const cached = cache.get(key);
  if (cached) return structuredClone(cached);
  const metadata = await readUncached(filename);
  if (cache.size >= 32) cache.delete(cache.keys().next().value!);
  cache.set(key, metadata);
  return structuredClone(metadata);
}

/** Random access to an artifact's bytes: a local file, or HTTP range requests for a remote preview. */
export interface UmaSource { size: number; read(offset: number, length: number): Promise<Buffer> }

async function readUncached(filename: string): Promise<UmaMetadata> {
  const file = await open(filename, 'r');
  try {
    const size = (await file.stat()).size;
    return await readUmaSource({ size, async read(offset, length) {
      const buffer = Buffer.alloc(length);
      let done = 0;
      while (done < length) { const { bytesRead } = await file.read(buffer, done, length - done, offset + done); if (!bytesRead) throw new Error('Truncated UMA metadata'); done += bytesRead; }
      return buffer;
    } });
  } finally { await file.close(); }
}

/**
 * The part of a model interface behind its tokenizer, from the section's last bytes, or nothing when they do not hold
 * it. A quote inside a JSON string is escaped, so the key cannot match inside one; at another depth the rest does not parse.
 */
function modelTail(bytes: Buffer): any {
  const text = bytes.toString('utf8'), start = text.indexOf(',"generation":{');
  if (start < 0) return undefined;
  try {
    const model = JSON.parse(`{${text.slice(start + 1)}`);
    return model.serving === undefined ? undefined : model;
  } catch { return undefined; }
}
const tailBytes = 128 * 1024;

/**
 * The bounded, digest-checked metadata reader, over any byte source; the weight arena is never read. A `preview` leaves
 * out the tokenizer, nearly all of the metadata's bytes, and so cannot check the digest of the section that holds it.
 */
export async function readUmaSource(source: UmaSource, options: { preview?: boolean } = {}): Promise<UmaMetadata> {
  const size = source.size;
  const read = async (offset: number, length: number) => {
    if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(length) || offset < 0 || length < 1 || length > limit || offset + length > size) throw new Error('Invalid or oversized UMA metadata range');
    const buffer = await source.read(offset, length);
    if (buffer.length !== length) throw new Error('Truncated UMA metadata');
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
  const modelInterface = async () => {
    const row = sections.get('model_interface');
    const tail = options.preview && row?.codec === 'json' && row.len > tailBytes ? modelTail(await read(row.offset + row.len - tailBytes, tailBytes)) : undefined;
    return tail ?? section('model_interface');
  };
  // Together, as each is a round trip when the file is remote. A weight marked sparse is a table that a run reads a few rows
  // of, so Warp can leave it in system memory.
  const [manifest, target, model, weightTable] = await Promise.all([section('manifest'), section('target'), modelInterface(),
    sections.has('weight_table') ? section('weight_table') : []]);
  const text = (value: unknown, field: string): string => { if (typeof value !== 'string' || !value.trim()) throw new Error(`Missing UMA ${field}`); return value; };
  const appleFamily: unknown = target?.apple_family;
  if (appleFamily !== undefined && (!Number.isSafeInteger(appleFamily) || (appleFamily as number) < 1)) throw new Error('Invalid UMA Apple GPU family');
  // A CUDA target class names the capability its kernels were compiled for, e.g. `cuda-ptx80`.
  const ptx = typeof target?.class === 'string' ? /^cuda-ptx(\d+)$/.exec(target.class)?.[1] : undefined;
  const maximumContext: unknown = model?.generation?.max_context;
  if (!Number.isSafeInteger(maximumContext) || (maximumContext as number) < 1) throw new Error('Invalid UMA maximum context');
  // The arena's range comes from the table; its bytes are never read here.
  const weights = sections.get('weights');
  if (!weights) throw new Error('Missing UMA weight arena');
  if (!Array.isArray(weightTable)) throw new Error('Invalid UMA weight table');
  const sparseBytes = weightTable.reduce((total: number, entry) => {
    if (entry?.sparse !== true) return total;
    if (!Number.isSafeInteger(entry.len) || entry.len < 0) throw new Error('Invalid UMA weight table');
    return total + entry.len;
  }, 0);
  if (sparseBytes > weights.len) throw new Error('Invalid UMA weight table');
  // The artifact states how its model writes tool calls and marks reasoning, sealed when it was
  // baked; Warp reads its output by the same record, so what Pi is told here is what it serves.
  const serving = model?.serving;
  const tuningDomains: Record<string, UmaTuningDomain> = {};
  // A package that declares its deployment tuning lists every tunable once, with its domain and what it does; that list is
  // the artifact's tuning. Older artifacts declare domains only on the implementations that read them.
  if (serving?.tuning !== undefined && serving?.tuning !== null) {
    if (!Array.isArray(serving.tuning)) throw new Error('Invalid UMA serving tuning declaration');
    for (const raw of serving.tuning as unknown[]) {
      const name = (raw as { name?: unknown } | null)?.name;
      if (typeof name !== 'string') throw new Error('Invalid UMA tuning name or domain');
      const parsed = tuningDomain(name, raw);
      const description = (raw as { description?: unknown }).description;
      if (description !== undefined && typeof description !== 'string') throw new Error(`Invalid UMA tuning description: ${name}`);
      if (Object.hasOwn(tuningDomains, name)) throw new Error(`Duplicate UMA tuning domain: ${name}`);
      tuningDomains[name] = typeof description === 'string' && description.trim() ? { ...parsed, description: description.trim() } : parsed;
    }
  } else if (sections.has('execution_space')) {
    const execution = await section('execution_space');
    const implementations: unknown = execution?.sections?.interfaces?.implementations;
    if (!Array.isArray(implementations)) throw new Error('UMA execution_space has no implementation inventory');
    for (const implementation of implementations) {
      const tuning: unknown = implementation?.tuning;
      if (tuning === undefined || tuning === null) continue;
      if (typeof tuning !== 'object' || Array.isArray(tuning)) throw new Error('Invalid UMA tuning declaration');
      for (const [name, raw] of Object.entries(tuning)) {
        const parsed = tuningDomain(name, raw);
        if (Object.hasOwn(tuningDomains, name) && JSON.stringify(tuningDomains[name]) !== JSON.stringify(parsed)) throw new Error(`Conflicting UMA tuning domain: ${name}`);
        tuningDomains[name] = parsed;
      }
    }
  }
  const samplingDefaults = serving?.sampling && typeof serving.sampling === 'object' && !Array.isArray(serving.sampling)
    ? serving.sampling as Record<string, unknown> : undefined;
  // The lengths of the baked prompts the artifact carries (the state of a fixed request opening): a request that starts with
  // one skips its prefill.
  const bakedPrompts = Array.isArray(serving?.baked_prompts)
    ? serving.baked_prompts.map((prompt: { ids?: unknown }) => Array.isArray(prompt?.ids) ? prompt.ids.length : 0).filter((length: number) => length > 0)
    : [];
  // The levels the template takes for how hard a turn reasons, which Forge rendered each of at seal.
  const efforts = serving?.thinking?.efforts;
  if (efforts !== undefined && !(Array.isArray(efforts) && efforts.every((effort: unknown) => typeof effort === 'string' && effort))) throw new Error('Invalid UMA reasoning efforts');
  const defaultEffort = serving?.thinking?.default_effort;
  if (defaultEffort !== undefined && !(typeof defaultEffort === 'string' && Array.isArray(efforts) && efforts.includes(defaultEffort))) throw new Error('Invalid UMA default reasoning effort');
  return { modelRevision: text(manifest?.identity?.model_revision_id, 'model revision'), family: text(manifest?.identity?.model_family_id, 'family'),
    ...(typeof manifest?.identity?.source_checkpoint?.name === 'string' ? { sourceCheckpoint: manifest.identity.source_checkpoint.name } : {}),
    artifactIdentity: text(manifest?.identity?.artifact_build_id, 'artifact identity'), backend: text(target?.backend, 'backend target'), ...(appleFamily === undefined ? {} : { appleFamily: appleFamily as number }), ...(ptx ? { cudaCapability: Number(ptx) } : {}), maximumContext: maximumContext as number, weightBytes: weights.len - sparseBytes,
    tools: serving?.tools != null, thinking: serving?.thinking != null, thinkingSwitchable: serving?.thinking?.switchable === true,
    ...(efforts?.length ? { reasoningEfforts: efforts as string[] } : {}), ...(defaultEffort ? { defaultReasoningEffort: defaultEffort as string } : {}),
    continues: serving?.continues === true, ...(bakedPrompts.length ? { bakedPrompts } : {}),
    ...(samplingDefaults ? { samplingDefaults } : {}), tuningDomains };
}

/** One declared integer domain: a lowercase name and non-negative whole numbers with the default inside the range. */
function tuningDomain(name: string, raw: unknown): UmaTuningDomain {
  if (!/^[a-z][a-z0-9_]*$/.test(name) || !raw || typeof raw !== 'object') throw new Error('Invalid UMA tuning name or domain');
  const domain = raw as Record<string, unknown>;
  const { minimum, maximum } = domain;
  const defaultValue = domain.default;
  if (![minimum, maximum, defaultValue].every(value => Number.isSafeInteger(value) && (value as number) >= 0)
    || (minimum as number) > (defaultValue as number) || (defaultValue as number) > (maximum as number)) throw new Error(`Invalid UMA tuning domain: ${name}`);
  return { minimum: minimum as number, maximum: maximum as number, default: defaultValue as number };
}

/** Pi's thinking levels, from the least reasoning to the most. */
export const piLevels = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];

/** The template level a Pi thinking level names: the one of the same name, or nothing where the template declares none. */
export function namedEffort(capabilities: WarpCapabilities, level: string | undefined): string | undefined {
  return level !== undefined && capabilities.reasoningEfforts?.includes(level) ? level : undefined;
}
