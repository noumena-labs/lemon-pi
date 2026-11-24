import type { AssistantMessage } from '@earendil-works/pi-ai';
import type { SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpCapabilities } from '../runtime/types.js';
import { namedEffort } from '../runtime/uma.js';

/**
 * Windows at or below this are small enough that one reply can use up the whole window. Warp then keeps the
 * task moving: the cut-off reply's work is carried into the checkpoint, the retry reasons less, and an
 * oversized reply is replayed trimmed. Larger windows keep Pi's stock recovery unchanged.
 */
export const smallWindowTokens = 32768;

export function smallWindow(contextWindow: number): boolean {
  return contextWindow <= smallWindowTokens;
}

/** A Warp reply that stopped because its own prompt and output filled the model's window. */
export function exhausting(message: AssistantMessage, model: { id: string; contextWindow: number }): boolean {
  const { input, cacheRead, output } = message.usage;
  return message.provider === 'warp' && message.model === model.id && message.stopReason === 'length'
    && input + cacheRead + output >= model.contextWindow;
}

/**
 * The reply Pi's overflow recovery just dropped from context (a `context_edit` to null) after it used up the
 * window. It is gone from the compaction preparation but still on the branch, after the latest checkpoint.
 */
export function droppedAttempt(entries: readonly SessionEntry[], model: { id: string; contextWindow: number }):
  { id: string; index: number; message: AssistantMessage } | undefined {
  let boundary = -1;
  for (let index = entries.length - 1; index >= 0; index--) if (entries[index]!.type === 'compaction') { boundary = index; break; }
  for (let index = entries.length - 1; index > boundary; index--) {
    const edit = entries[index]!;
    if (edit.type !== 'context_edit' || edit.replacement !== null) continue;
    const target = entries.findIndex(entry => entry.id === edit.targetId);
    const entry = entries[target];
    if (target <= boundary || entry?.type !== 'message' || entry.message.role !== 'assistant') continue;
    if (exhausting(entry.message, model)) return { id: entry.id, index: target, message: entry.message };
  }
  return undefined;
}

/** Characters a token of a small window's model covers, kept low so a trimmed reply errs on fitting. */
export const charsPerToken = 3;
const cutMarker = '[… earlier part cut off by the context limit]\n';
export const droppedCall = (tokens: number) => `[This reply was cut off after ${tokens.toLocaleString('en-US')} output tokens while writing a tool call that did not fit; none of it was kept. Write that content in smaller parts.]`;

/**
 * Whether a reply the limit cut off was writing a tool call. Sipp streams text and reasoning but returns a call
 * only once it finishes, so a call the limit cut off is lost whole: its tokens are output that never streamed.
 * Most of the output unstreamed is such a call, whether or not some text or reasoning came first.
 */
export function lostCall(outputTokens: number, streamedChars: number): boolean {
  return outputTokens > 0 && (outputTokens - Math.ceil(streamedChars / charsPerToken)) * 2 >= outputTokens;
}

/**
 * The work a cut-off reply had done, within about `tokens`: its answer text first, then the newest part of its
 * reasoning, where a model that ran out of room keeps its most developed plan or draft. A tool call the limit cut
 * off is named after it.
 */
export function partialWork(message: AssistantMessage, tokens: number): AssistantMessage {
  const streamed = message.content.reduce((sum, block) => sum + (block.type === 'text' ? block.text.length : block.type === 'thinking' ? block.thinking.length : 0), 0);
  const lost = !message.content.some(block => block.type === 'toolCall') && lostCall(message.usage.output, streamed)
    ? [{ type: 'text' as const, text: droppedCall(message.usage.output) }] : [];
  const visible = message.content.some(block => block.type === 'toolCall' || (block.type === 'text' ? block.text.trim() : block.type === 'thinking' && block.thinking.trim()));
  if (!visible && lost.length) return { ...message, content: lost };
  let room = Math.max(0, Math.floor(tokens) * charsPerToken);
  const tail = (value: string) => {
    if (value.length <= room) { room -= value.length; return value; }
    if (room <= cutMarker.length) { room = 0; return ''; }
    let kept = value.slice(value.length - (room - cutMarker.length));
    // Start at a line where one is near, so the kept part does not open mid-statement.
    const line = kept.indexOf('\n');
    if (line >= 0 && line < 200) kept = kept.slice(line + 1);
    room = 0;
    return cutMarker + kept;
  };
  const content = [...message.content];
  for (const kind of ['text', 'thinking'] as const) {
    for (let index = content.length - 1; index >= 0; index--) {
      const block = content[index]!;
      if (block.type === 'text' && kind === 'text') content[index] = { ...block, text: tail(block.text) };
      if (block.type === 'thinking' && kind === 'thinking') content[index] = { ...block, thinking: tail(block.thinking) };
    }
  }
  return { ...message, content: [...content.filter(block => block.type === 'text' ? block.text : block.type === 'thinking' ? block.thinking : true), ...lost] };
}

const levels = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const;

/**
 * The reasoning a retry uses after a reply used up a small window: none where the model can turn it off,
 * else the lowest level its template declares below the current one. Undefined when nothing is lower.
 */
export function reducedReasoning(capabilities: WarpCapabilities, level: string | undefined): { level: string | undefined } | undefined {
  if (!capabilities.thinking || !level || level === 'off') return undefined;
  if (capabilities.thinkingSwitchable) return { level: undefined };
  const current = levels.indexOf(level as typeof levels[number]);
  for (const candidate of levels.slice(0, Math.max(0, current))) if (namedEffort(capabilities, candidate)) return { level: candidate };
  return undefined;
}
