import type { UmaMetadata } from '../runtime/uma.js';

/**
 * A model setting as the settings page and `/warp config <setting>` explain it. `refits` says when saving it
 * drops a fitted window, so the next load fits a new one: `set` on any change, `fitted` only while the window
 * is fitted to the GPU, `reset` only when it is reset. Nothing loads when a setting is saved.
 */
export interface SettingGuide { summary: string; what: string; defaults: string; allowed: string; when: string; refits: 'set' | 'fitted' | 'reset' | 'never' }

export const modelSettings: Record<string, SettingGuide> = {
  context: {
    summary: 'conversation window; prompt and response must fit',
    what: 'Tokens Warp holds for one conversation: the system prompt, history and the response together. The whole window is reserved on the GPU when the model loads.',
    defaults: 'the largest window that fits the GPU beside the weights, less the gpu-reserve, fitted when the model first loads',
    allowed: 'a token count up to the UMA maximum',
    when: 'State a smaller window to leave GPU memory for other work, or for a faster load; reset it to fit the largest window again at the next load.',
    refits: 'reset',
  },
  'prefix-pool': {
    summary: "GPU memory to keep other branches' prefixes; off is fastest",
    what: 'GPU memory for settled prefix state that later requests on other branches can reuse. The live conversation always reuses its own prefix without it.',
    defaults: '0 (off)',
    allowed: 'auto, or a size such as 0, 512MiB or 2GiB',
    when: 'Leave it off for speed: at a large window the pool slowed decode from ~75 to 15-40 tok/s on a 24 GiB card. auto lets Sipp size it from what the window leaves.',
    refits: 'fitted',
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
}

// The engine reads `window` itself, as the number of decode positions one GPU submission covers,
// so its meaning is the same in every UMA that declares it. A UMA that describes it is still preferred.
const windowGuidance: TuningGuidance = {
  summary: 'decode positions per GPU submission',
  description: 'How many decode positions Warp computes in one GPU submission. A wider window spends less time launching work per token; text streams in bursts of one window, and a reply that stops partway through a window still computes the rest of it. The generated text does not change.',
  when: 'Widen it for faster decode on long replies; /warp config tune measures each window on this GPU and keeps the fastest.',
};

// What Pi itself does with a tunable, beside what the UMA says it is.
const piAdvice: Record<string, string> = {
  window: windowGuidance.when!,
  kv_format: 'Use 1 (q8_0) when you need a longer context window than f16 fits: /warp config preset context sets it, and a fitted window roughly doubles.',
};

/** The description's first sentence, for list rows; the full description is one `/warp config <tunable>` away. */
export function firstSentence(text: string): string {
  const match = /^(.+?[.!?])(?:\s+(?=[A-Z0-9(<])|$)/s.exec(text.trim());
  return (match ? match[1]! : text.trim()).replace(/\.$/, '');
}

/** How a tunable is explained: by the UMA's own description when its package declared one, else by what Pi knows. */
export function tuningGuidance(metadata: UmaMetadata, name: string): TuningGuidance | undefined {
  const domain = Object.hasOwn(metadata.tuningDomains, name) ? metadata.tuningDomains[name] : undefined;
  const when = Object.hasOwn(piAdvice, name) ? piAdvice[name] : undefined;
  if (domain?.description) return { summary: firstSentence(domain.description), description: domain.description, ...(when ? { when } : {}) };
  return name === 'window' ? windowGuidance : undefined;
}

export function tuningSummary(metadata: UmaMetadata, name: string): string {
  const guidance = tuningGuidance(metadata, name);
  return guidance?.summary ?? guidance?.description ?? 'UMA tuning; this UMA does not describe it.';
}
