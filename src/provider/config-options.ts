import type { UmaMetadata } from '../runtime/uma.js';

/**
 * A model setting as the settings page and `/warp config <setting>` explain it. `refits` says when saving it
 * drops a fitted window, so the next load fits a new one: `set` on any change, `fitted` only while the window
 * is fitted from vram, `reset` only when it is reset. Nothing loads when a setting is saved.
 */
export interface SettingGuide { summary: string; what: string; defaults: string; allowed: string; when: string; refits: 'set' | 'fitted' | 'reset' | 'never' }

export const modelSettings: Record<string, SettingGuide> = {
  context: {
    summary: 'conversation window; prompt and response must fit',
    what: 'Tokens Warp holds for one conversation: the system prompt, history and the response together. The whole window is reserved on the GPU when the model loads.',
    defaults: 'fitted to the GPU from vram 0.75 when the model first loads',
    allowed: 'a token count up to the UMA maximum',
    when: 'State a smaller window to leave GPU memory for other work; reset it to fit the largest window again at the next load.',
    refits: 'reset',
  },
  vram: {
    summary: 'share of GPU memory after the weights used for context',
    what: 'When set, the context window is fitted at the next load: Warp takes the weights plus this fraction of the card they leave, capped by what is free less the gpu-reserve, and serves the largest window that fits.',
    defaults: '0.75',
    allowed: 'a fraction above 0 and at most 1',
    when: 'Lower it to leave room for other GPU applications; raise it for a longer window.',
    refits: 'set',
  },
  'prefix-pool': {
    summary: "GPU memory to keep other branches' prefixes; off is fastest",
    what: 'GPU memory for settled prefix state that later requests on other branches can reuse. The live conversation always reuses its own prefix without it.',
    defaults: '0 (off)',
    allowed: 'auto, or a size such as 0, 512MiB or 2GiB',
    when: 'Leave it off for speed: at a large window the pool slowed decode from ~75 to 15-40 tok/s on a 24 GiB card. auto lets Sipp size it from what the window leaves.',
    refits: 'fitted',
  },
  'host-memory': {
    summary: 'CPU memory Warp may use',
    what: 'Host (CPU) memory Warp may use for this model.',
    defaults: '1 GiB',
    allowed: 'a size such as 2GiB',
    when: 'Only if Warp reports that it needs more host memory.',
    refits: 'never',
  },
  gpu: {
    summary: 'CUDA device that runs the model',
    what: 'The CUDA device the model loads on (placement.main_gpu).',
    defaults: '0, the first GPU',
    allowed: 'a CUDA device number: 0, 1, ...',
    when: 'On a machine with several GPUs.',
    refits: 'fitted',
  },
  path: {
    summary: 'the .uma file',
    what: 'The local .uma file for this model; its capabilities, limits and tuning come from it.',
    defaults: 'set when the model is added',
    allowed: 'an existing local .uma file',
    when: 'After moving or rebuilding the file.',
    refits: 'never',
  },
};

export interface TuningGuidance {
  /** A few words for lists. */
  summary?: string;
  description: string;
  values?: Record<number, string>;
  when?: string;
  /** Where the explanation comes from, when it is not the engine itself. */
  source?: string;
}

// The engine reads `window` itself, as the number of decode positions one GPU submission covers,
// so its meaning is the same in every UMA that declares it.
const windowGuidance: TuningGuidance = {
  summary: 'decode positions per GPU submission',
  description: 'How many decode positions Warp computes in one GPU submission. A wider window spends less time launching work per token; text streams in bursts of one window, and a reply that stops partway through a window still computes the rest of it. The generated text does not change.',
  when: 'Widen it for faster decode on long replies; /warp config tune measures each window on this GPU and keeps the fastest.',
};

const qwen38Source = 'Explanation source: known Qwen3.8 CUDA package source; not embedded in the UMA.';
// These explanations are verified against the Qwen3.8 CUDA package source. Current UMA
// execution_space records carry only integer domains, not these comments or value labels.
const qwen38Guidance: Record<string, TuningGuidance> = {
  ffn_dispatch_cap: { description: 'CUDA workgroup count for feed-forward launches.' },
  down_dispatch_cap: { description: 'CUDA workgroup count for down-projection launches.' },
  gdn_dispatch_cap: { description: 'CUDA workgroup count for gated-delta-network launches.' },
  qkv_dispatch_cap: { description: 'CUDA workgroup count for query/key/value projection launches.' },
  projection_dispatch_cap: { description: 'CUDA workgroup count for attention output-projection launches.' },
  vocab_dispatch_cap: { description: 'CUDA workgroup count for vocabulary/logit launches.' },
  mtp_rows: { description: 'Rows verified in one MTP speculative-decode step: one committed token and the remaining draft tokens.' },
  kv_format: { summary: 'KV cache format: f16, or q8_0 for about twice the context', description: 'Key/value cache storage format. q8_0 uses roughly half the cache bytes per position; quantization can change model output.', values: {
    0: 'f16: 16-bit floating-point K and V (artifact default).',
    1: 'ggml q8_0: blocks of 32 signed 8-bit values with one f16 scale per block.',
  }, when: 'Use q8_0 (1) when you need a longer context window than f16 fits; a fitted window roughly doubles.' },
};

export function tuningGuidance(metadata: UmaMetadata, name: string): TuningGuidance | undefined {
  const known = metadata.family === 'qwen38-27b-gsq-rco-iq3s-mtp' ? qwen38Guidance[name] : undefined;
  if (known) return { ...known, source: qwen38Source };
  return name === 'window' ? windowGuidance : undefined;
}

export function tuningSummary(metadata: UmaMetadata, name: string): string {
  const guidance = tuningGuidance(metadata, name);
  return guidance?.summary ?? guidance?.description ?? 'UMA tuning; this UMA does not describe it.';
}
