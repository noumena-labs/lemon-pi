import { blake3 } from '@noble/hashes/blake3.js';
import { writeFile } from 'node:fs/promises';
export function umaFixture(overrides: { maximumContext?: number; backend?: string; appleFamily?: number; targetClass?: string; tokenizerBytes?: number; revision?: string; family?: string; build?: string; checkpoint?: string; tools?: boolean; thinking?: boolean; efforts?: string[]; defaultEffort?: string; continues?: boolean; bakedPrompts?: number[]; sampling?: Record<string, number>; tuning?: Record<string, { minimum: number; maximum: number; default: number }>; tuningImplementations?: Array<Record<string, { minimum: number; maximum: number; default: number }>>; servingTuning?: unknown[]; weightBytes?: number; sparseBytes?: number } = {}): Buffer {
  const sections = {
    manifest: { identity: { model_family_id: overrides.family ?? 'fixture-family', model_revision_id: overrides.revision ?? 'registration-fixture', artifact_build_id: overrides.build ?? 'fixture-build', ...(overrides.checkpoint ? { source_checkpoint: { name: overrides.checkpoint, bytes: 4096 } } : {}) } },
    target: { backend: overrides.backend ?? 'cuda', ...(overrides.appleFamily ? { apple_family: overrides.appleFamily } : {}), ...(overrides.targetClass ? { class: overrides.targetClass } : {}) },
    model_interface: { ...(overrides.tokenizerBytes ? { tokenizer: 'x'.repeat(overrides.tokenizerBytes), chat_template: 'names "generation":{ itself' } : {}), generation: { max_context: overrides.maximumContext ?? 32768 }, serving: {
      template_kwargs: {}, system_prompt: null, sampling: overrides.sampling ?? null,
      ...(overrides.tools ? { tools: { family: 'hermes' } } : {}),
      ...(overrides.thinking ? { thinking: { open: '<think>', close: '</think>', switchable: true,
        ...(overrides.efforts ? { efforts: overrides.efforts } : {}), ...(overrides.defaultEffort ? { default_effort: overrides.defaultEffort } : {}) } } : {}),
      ...(overrides.continues ? { continues: true } : {}),
      ...(overrides.servingTuning ? { tuning: overrides.servingTuning } : {}),
      ...(overrides.bakedPrompts ? { baked_prompts: overrides.bakedPrompts.map(length => ({ ids: Array.from({ length }, (_, i) => i) })) } : {}),
    } },
    ...(overrides.tuning || overrides.tuningImplementations ? { execution_space: { sections: { interfaces: { implementations: (overrides.tuningImplementations ?? [overrides.tuning]).map(tuning => ({ tuning })) } } } } : {}),
    ...(overrides.sparseBytes ? { weight_table: [{ label: 'layers', offset: 0, len: (overrides.weightBytes ?? 4096) - overrides.sparseBytes, format: 'q4' }, { label: 'ngram', offset: (overrides.weightBytes ?? 4096) - overrides.sparseBytes, len: overrides.sparseBytes, format: 'q8', sparse: true }] } : {}),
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
