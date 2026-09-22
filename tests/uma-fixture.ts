import { blake3 } from '@noble/hashes/blake3.js';
import { writeFile } from 'node:fs/promises';
export function umaFixture(overrides: { maximumContext?: number; backend?: string; revision?: string; tools?: boolean; thinking?: boolean; weightBytes?: number } = {}): Buffer {
  const sections = {
    manifest: { identity: { model_family_id: 'fixture-family', model_revision_id: overrides.revision ?? 'registration-fixture', artifact_build_id: 'fixture-build' } },
    target: { backend: overrides.backend ?? 'cuda' },
    model_interface: { generation: { max_context: overrides.maximumContext ?? 32768 }, serving: {
      template_kwargs: {}, system_prompt: null, sampling: null,
      ...(overrides.tools ? { tools: { family: 'hermes' } } : {}),
      ...(overrides.thinking ? { thinking: { open: '<think>', close: '</think>', switchable: true } } : {}),
    } },
  };
  let offset = 64;
  const buffers = Object.values(sections).map(value => Buffer.from(JSON.stringify(value)));
  const toc: Array<Record<string, unknown>> = Object.keys(sections).map((kind, i) => { const bytes = buffers[i]!; const row = { kind, codec: 'json', offset, len: bytes.length, blake3: Buffer.from(blake3(bytes)).toString('hex') }; offset += bytes.length; return row; });
  // The weight arena is sized by the table and never read, so the fixture's is zeros.
  const weights = Buffer.alloc(overrides.weightBytes ?? 4096);
  toc.push({ kind: 'weights', codec: 'raw', offset, len: weights.length });
  offset += weights.length;
  const table = Buffer.from(JSON.stringify(toc));
  const header = Buffer.alloc(64); header.write('UMA!'); header.writeUInt16LE(1, 4); header.writeUInt16LE(64, 6); header.writeBigUInt64LE(BigInt(offset), 8); header.writeBigUInt64LE(BigInt(table.length), 16);
  return Buffer.concat([header, ...buffers, weights, table]);
}
export async function writeUmaFixture(filename: string, overrides: Parameters<typeof umaFixture>[0] = {}) { await writeFile(filename, umaFixture(overrides)); }
