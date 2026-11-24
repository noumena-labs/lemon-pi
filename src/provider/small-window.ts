import type { WarpCapabilities } from '../runtime/types.js';
import { namedEffort } from '../runtime/uma.js';

/**
 * Windows at or below this are small enough that one reply can use up the whole window, so Warp works the
 * response in passes, cuts what earlier turns replay, and caps the checkpoint (docs/CONTEXT_RECOVERY.md).
 */
export const smallWindowTokens = 32768;

export function smallWindow(contextWindow: number): boolean {
  return contextWindow <= smallWindowTokens;
}

/**
 * Windows at or below this are too small to hold the code a task has written, so Warp works them from disk instead:
 * a lean prompt, a view of each written file every request, history culled to references, and a check before the
 * model finishes (docs/CONTEXT_RECOVERY.md, "Tiny windows").
 */
export const tinyWindowTokens = 16384;

export function tinyWindow(contextWindow: number): boolean {
  return contextWindow <= tinyWindowTokens;
}

/** Characters a token of a small window's model covers: about 2.8 measured on code and prose, rounded up. */
export const charsPerToken = 3;

/**
 * Whether a reply the limit cut off was writing a tool call. Sipp streams text and reasoning but returns a call
 * only once it finishes, so a call the limit cut off is lost whole: its tokens are output that never streamed.
 */
export function lostCall(outputTokens: number, streamedChars: number): boolean {
  return outputTokens > 0 && (outputTokens - Math.ceil(streamedChars / charsPerToken)) * 2 >= outputTokens;
}

const levels = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const;

/**
 * The reasoning a pass uses after its reasoning was stopped: none where the model can turn it off, else the
 * lowest level its template declares below the current one. Undefined when nothing is lower.
 */
export function reducedReasoning(capabilities: WarpCapabilities, level: string | undefined): { level: string | undefined } | undefined {
  if (!capabilities.thinking || !level || level === 'off') return undefined;
  if (capabilities.thinkingSwitchable) return { level: undefined };
  const current = levels.indexOf(level as typeof levels[number]);
  for (const candidate of levels.slice(0, Math.max(0, current))) if (namedEffort(capabilities, candidate)) return { level: candidate };
  return undefined;
}
