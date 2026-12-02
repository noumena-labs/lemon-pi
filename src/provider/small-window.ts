import type { AgentMessage } from '@earendil-works/pi-agent-core';
import type { SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpCapabilities } from '../runtime/types.js';
import { namedEffort } from '../runtime/uma.js';
import { stubMark } from './outline.js';

/**
 * Windows at or below this are small enough that one reply can use up the whole window, so Warp works the
 * response in passes, cuts what earlier turns replay, and caps the checkpoint (docs/CONTEXT_RECOVERY.md).
 */
const smallWindowTokens = 32768;

export function smallWindow(contextWindow: number): boolean {
  return contextWindow <= smallWindowTokens;
}

/**
 * Windows at or below this are too small to hold the code a task has written, so Warp works them from disk instead:
 * a lean prompt, the model's last turns as it made them, a checkpoint Warp writes from the files when the reply
 * runs out of room, and a check before the model finishes (docs/CONTEXT_RECOVERY.md, "Tiny windows").
 */
const tinyWindowTokens = 16384;

export function tinyWindow(contextWindow: number): boolean {
  return contextWindow <= tinyWindowTokens;
}

/** Marker appended to a small-window compaction summary that hit its output limit (compaction.ts). */
export const cutOffMarker = '[… the rest of this checkpoint was cut off at its output limit]';

/** Objective signals that a 16K–32K session hit output/truncation pressure and should engage Warp's guards and gate. */
export type EscalationReason = 'length' | 'summary-cutoff' | 'stub';

/**
 * Why a 16K–32K (`smallWindow && !tinyWindow`) session has auto-escalated on the current user request, derived
 * purely from `entries` on the branch (stateless, deterministic, survives /resume). Undefined outside 16K–32K or
 * before any trigger occurs.
 */
export function escalationReason(entries: readonly SessionEntry[], contextWindow: number): EscalationReason | undefined {
  if (!smallWindow(contextWindow) || tinyWindow(contextWindow)) return undefined;
  for (let at = entries.length - 1; at >= 0; at--) {
    const entry = entries[at]!;
    if (entry.type === 'compaction') {
      if (entry.summary.includes(cutOffMarker)) return 'summary-cutoff';
      continue;
    }
    if (entry.type !== 'message') continue;
    if (entry.message.role === 'assistant') {
      if (entry.message.stopReason === 'length') return 'length';
      for (const part of entry.message.content) {
        if (part.type !== 'toolCall' || (part.name !== 'write' && part.name !== 'edit')) continue;
        const args = part.arguments as { content?: unknown; newText?: unknown; edits?: unknown };
        const texts = [args.content, args.newText, ...(Array.isArray(args.edits) ? args.edits.map(e => (e as { newText?: unknown })?.newText) : [])];
        if (texts.some(value => typeof value === 'string' && stubMark.test(value))) return 'stub';
      }
    }
    if (entry.message.role === 'user') break;
  }
  return undefined;
}

/**
 * Whether Warp's protective guards, partial edits, and completion gate are active for `contextWindow`:
 * always on at `<= 16K`, off by default at `16K–32K` until an objective output/truncation trigger occurs on the
 * current request's branch, and always off above `32K`.
 */
export function smallWindowEscalated(entries: readonly SessionEntry[], contextWindow: number): boolean {
  if (tinyWindow(contextWindow)) return true;
  return escalationReason(entries, contextWindow) !== undefined;
}

/**
 * Characters a token of a tiny window's request covers: code, chat markup and tool JSON tokenize densely. A
 * 6,144-token window's requests of 8,549 characters measured 3,567 tokens.
 */
export const tinyCharsPerToken = 2.4;

/** Lower bound for empirically calibrated chars/token on dense code or non-ASCII text. */
const minCalibratedCharsPerToken = 1.8;

/**
 * Empirically calibrated chars-per-token ratio derived from the latest assistant message's exact Warp usage
 * (`input + cacheRead`) and the character count of the messages that preceded it. Clamped to
 * `[1.8, tinyCharsPerToken]` so dense code tightens checkpoint timing accurately without ever becoming overly
 * optimistic on loosely-tokenized prose.
 */
export function calibratedCharsPerToken(messages: readonly AgentMessage[], fixedChars: number, slackTokens: number,
  measureMessage: (message: AgentMessage) => number): number {
  for (let at = messages.length - 1; at >= 0; at--) {
    const message = messages[at]!;
    if (message.role !== 'assistant' || !message.usage) continue;
    const measured = (message.usage.input ?? 0) + (message.usage.cacheRead ?? 0);
    if (measured <= slackTokens + 200) continue;
    let priorChars = fixedChars;
    for (let i = 0; i < at; i++) priorChars += measureMessage(messages[i]!);
    if (priorChars <= 0) continue;
    const observed = priorChars / (measured - slackTokens);
    return Math.max(minCalibratedCharsPerToken, Math.min(tinyCharsPerToken, observed));
  }
  return tinyCharsPerToken;
}

/**
 * Characters of a reply's reasoning a tiny window sends again with that reply: up to an eighth of the window. Warp
 * reuses its live state only for a request whose prompt begins with the whole prompt before it, and that prompt ends
 * where the reply's reasoning starts. Sent without their reasoning, none of a run's 28 requests reused anything, and
 * each prefilled 2,100 to 4,200 tokens; the 9 requests of earlier runs that sent it reused the whole prompt before.
 * Longer reasoning is not sent whole, since the reply needs the room, and the request after it prefills in full: with
 * a twelfth, one reply of the next run reasoned for 1,449 characters and the request after it prefilled 4,883 tokens.
 */
const replayedReasoningChars = (contextWindow: number) => Math.floor(contextWindow / 8 * tinyCharsPerToken);

/** Characters at the start of a reasoning's kept end within which it begins at a new line, else at a new sentence. */
const cleanStart = 240;

/**
 * A reply's reasoning as a tiny window sends it again: whole within `replayedReasoningChars`. Longer reasoning of a
 * reply that wrote or edited (`changed`) is left out, since what it planned is on disk and in the file view. Longer
 * reasoning of a reply that only read or ran something is sent as its end, from a line or sentence start: what such a
 * reply found is nowhere else, and its conclusion comes last. Left out whole, one reply's 1,852 characters, 9 over the
 * limit, held the complete fix for a bug; the next reply began "The file looks complete" and took eight turns to find
 * the bug again.
 */
export function replayedReasoning(thinking: string, changed: boolean, contextWindow: number): string | undefined {
  const chars = replayedReasoningChars(contextWindow);
  if (thinking.length <= chars) return thinking;
  if (changed) return undefined;
  const end = thinking.slice(thinking.length - chars + 2), head = end.slice(0, cleanStart);
  const line = head.indexOf('\n'), sentence = head.search(/[.!?:]\s/), word = head.indexOf(' ');
  const from = line >= 0 ? line + 1 : sentence >= 0 ? sentence + 2 : word + 1;
  return `… ${end.slice(from).trimStart()}`;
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

/** The diagnostic a reply carries when its last pass lost its call; its details hold the reply's `outputTokens`. */
export const lostCallDiagnostic = 'warp_tool_call_lost';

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
