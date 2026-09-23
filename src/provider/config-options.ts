import type { UmaMetadata } from '../runtime/uma.js';

export const sippOptionDescriptions: Record<string, string> = {
  context: 'Conversation window in tokens, shared by the prompt and response. An explicit value replaces GPU-memory fitting and must not exceed the UMA maximum.',
  vram: 'Fraction of GPU memory left after model weights that Warp uses to fit the context window. Setting this refits the context; the default is 0.75.',
  'max-tokens': 'Maximum tokens in one model response, including reasoning. Auto uses the smaller of 16,384 and one quarter of the context window.',
  path: 'Local UMA file for this catalog entry. Its model capabilities, limits, and tuning options come from that file.',
};

interface TuningGuidance { description: string; values?: Record<number, string> }

// These explanations are verified against the Qwen3.8 CUDA package source. Current UMA
// execution_space records carry only integer domains, not these comments or value labels.
const qwen38Guidance: Record<string, TuningGuidance> = {
  ffn_dispatch_cap: { description: 'CUDA workgroup count for feed-forward launches.' },
  down_dispatch_cap: { description: 'CUDA workgroup count for down-projection launches.' },
  gdn_dispatch_cap: { description: 'CUDA workgroup count for gated-delta-network launches.' },
  qkv_dispatch_cap: { description: 'CUDA workgroup count for query/key/value projection launches.' },
  projection_dispatch_cap: { description: 'CUDA workgroup count for attention output-projection launches.' },
  vocab_dispatch_cap: { description: 'CUDA workgroup count for vocabulary/logit launches.' },
  window: { description: 'Number of decode-budget steps grouped into one execution chunk.' },
  mtp_rows: { description: 'Rows verified in one MTP speculative-decode step: one committed token and the remaining draft tokens.' },
  kv_format: { description: 'Key/value cache storage format. q8_0 uses roughly half the cache bytes per position; quantization can change model output.', values: {
    0: 'f16: 16-bit floating-point K and V (artifact default).',
    1: 'ggml q8_0: blocks of 32 signed 8-bit values with one f16 scale per block.',
  } },
};

export function tuningGuidance(metadata: UmaMetadata, name: string): TuningGuidance | undefined {
  return metadata.family === 'qwen38-27b-gsq-rco-iq3s-mtp' ? qwen38Guidance[name] : undefined;
}

export function tuningSummary(metadata: UmaMetadata, name: string): string {
  return tuningGuidance(metadata, name)?.description ?? 'Purpose and value labels are not provided by this UMA.';
}
