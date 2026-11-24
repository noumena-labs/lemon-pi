import { createAssistantMessageEventStream } from '@earendil-works/pi-ai';
import type { AssistantMessage } from '@earendil-works/pi-ai';
import { compact, estimateTokens, findCutPoint, sessionEntryToContextMessages } from '@earendil-works/pi-coding-agent';
import type { ExtensionAPI, ExtensionContext, SessionBeforeCompactEvent, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { AgentMessage, StreamFn } from '@earendil-works/pi-agent-core';
import type { WarpModel } from '../runtime/types.js';
import type { createWarpProvider } from './provider.js';
import { keepRecentTokens, reserveCeiling, responseReserve } from './models.js';
import { charsPerToken, droppedAttempt, partialWork, reducedReasoning, smallWindow } from './window-exhaustion.js';

class SummaryTokenLimit extends Error {}

/** Re-cut retained history through Pi's public boundary logic when switching to a smaller window. */
export function preparationForModel(event: SessionBeforeCompactEvent, model: WarpModel): SessionBeforeCompactEvent['preparation'] {
  const original = event.preparation;
  const settings = { ...original.settings,
    reserveTokens: Math.min(original.settings.reserveTokens, reserveCeiling(model.contextWindow)),
    keepRecentTokens: Math.min(original.settings.keepRecentTokens, keepRecentTokens(model.contextWindow)) };
  const preparation = { ...original, settings, fileOps: { read: new Set(original.fileOps.read), written: new Set(original.fileOps.written), edited: new Set(original.fileOps.edited) } };
  if (settings.keepRecentTokens === original.settings.keepRecentTokens || !event.branchEntries.some(entry => entry.id === original.firstKeptEntryId)) return preparation;
  const entries = event.branchEntries;
  let previousIndex = -1;
  for (let index = entries.length - 1; index >= 0; index--) if (entries[index]?.type === 'compaction') { previousIndex = index; break; }
  const previous = entries[previousIndex];
  let start = previous?.type === 'compaction' ? entries.findIndex(entry => entry.id === previous.firstKeptEntryId) : 0;
  if (start < 0) start = previousIndex + 1;
  const cut = findCutPoint(entries, start, entries.length, settings.keepRecentTokens);
  const kept = entries[cut.firstKeptEntryIndex];
  if (!kept) return preparation;
  const messages = (a: number, b: number) => entries.slice(a, b).flatMap(entry => entry.type === 'compaction' ? [] : sessionEntryToContextMessages(entry));
  preparation.firstKeptEntryId = kept.id;
  preparation.isSplitTurn = cut.isSplitTurn;
  preparation.messagesToSummarize = messages(start, cut.isSplitTurn ? cut.turnStartIndex : cut.firstKeptEntryIndex);
  preparation.turnPrefixMessages = cut.isSplitTurn ? messages(cut.turnStartIndex, cut.firstKeptEntryIndex) : [];
  collectFileOps([...preparation.messagesToSummarize, ...preparation.turnPrefixMessages], preparation.fileOps);
  return preparation;
}

/** Adds the files these messages' tool calls read, wrote or edited, as Pi does for the messages it summarizes. */
function collectFileOps(messages: readonly AgentMessage[], fileOps: SessionBeforeCompactEvent['preparation']['fileOps']): void {
  for (const message of messages) {
    if (message.role !== 'assistant') continue;
    for (const block of message.content) {
      if (block.type !== 'toolCall') continue;
      const filename = block.arguments.path ?? block.arguments.file_path;
      if (typeof filename !== 'string') continue;
      if (block.name === 'read') fileOps.read.add(filename);
      if (block.name === 'write') fileOps.written.add(filename);
      if (block.name === 'edit') fileOps.edited.add(filename);
    }
  }
}

/** What a summary request spends besides the history: Pi's summary prompt and Warp's instructions. */
const summaryOverheadTokens = 1024;

/**
 * The checkpoint for a retry after one reply used up a small window. Pi drops that reply and would summarize
 * only what came before it, so the retry would start the work over and use up the window again. Here the
 * reply's work is summarized too, with everything since the previous checkpoint, and nothing is kept
 * verbatim: the retry continues from the checkpoint alone. The summary request must itself fit the window, so
 * the reply's work is cut to its newest part first, then the oldest history goes; the latest request stays.
 */
export function carryForward(preparation: SessionBeforeCompactEvent['preparation'], entries: readonly SessionEntry[],
  attempt: NonNullable<ReturnType<typeof droppedAttempt>>, model: WarpModel): SessionBeforeCompactEvent['preparation'] {
  const window = model.contextWindow;
  // Pi estimates four characters a token; a small window's code and reasoning runs nearer three.
  const cost = (message: AgentMessage) => Math.ceil(estimateTokens(message) * 4 / charsPerToken);
  const kept = entries.findIndex(entry => entry.id === preparation.firstKeptEntryId);
  const between = kept >= 0 && kept < attempt.index
    ? entries.slice(kept, attempt.index).flatMap(entry => entry.type === 'compaction' ? [] : sessionEntryToContextMessages(entry)) : [];
  const history = [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages, ...between];
  const budget = Math.max(1, window - responseReserve(window) - Math.min(summaryOverheadTokens, Math.floor(window / 8))
    - Math.ceil((preparation.previousSummary?.length ?? 0) / charsPerToken));
  const most = Math.floor(window / 4);
  const historyCost = () => history.reduce((sum, message) => sum + cost(message), 0);
  let latest: AgentMessage | undefined;
  for (const message of history) if (message.role === 'user') latest = message;
  const least = Math.min(most, Math.max(1, Math.floor(window / 16)));
  while (historyCost() + least > budget) {
    const oldest = history.findIndex(message => message !== latest);
    if (oldest < 0) break;
    history.splice(oldest, 1);
  }
  const fileOps = { read: new Set(preparation.fileOps.read), written: new Set(preparation.fileOps.written), edited: new Set(preparation.fileOps.edited) };
  collectFileOps(between, fileOps);
  return { ...preparation, firstKeptEntryId: attempt.id, isSplitTurn: false, turnPrefixMessages: [], fileOps,
    messagesToSummarize: [...history, partialWork(attempt.message, Math.min(most, Math.max(least, budget - historyCost())))] };
}

const carryInstructions = ' Quote the latest user request verbatim. The last assistant message is unfinished work that the context limit cut off: nothing from it was written to any file, so list its decisions, plan, and drafted code or text under In Progress, never Done, and make the next action concrete: continue that work, writing files in parts, rather than planning it again.';
const reasoningStatus = 'warp-reasoning';

/** The retry after a reply used up a small window reasons less, and says so, until Pi settles the prompt. */
function reduceForRetry(ctx: ExtensionContext, model: WarpModel, integration: Pick<ReturnType<typeof createWarpProvider>, 'reduceReasoning'>): void {
  const reduction = reducedReasoning(model.capabilities, ctx.thinkingLevel);
  if (!reduction) return;
  integration.reduceReasoning(model.id, reduction.level);
  const now = reduction.level ? `at ${reduction.level}` : 'without reasoning';
  ctx.ui.notify(`Warp: one reply used up the ${model.contextWindow.toLocaleString('en-US')}-token window of ${model.name ?? model.id}, so it continues ${now} instead of at ${ctx.thinkingLevel} until this prompt finishes.`, 'info');
  ctx.ui.setStatus?.(reasoningStatus, `Warp · reasoning ${reduction.level ?? 'off'} to fit the window`);
}

/**
 * The same compaction with the previous checkpoint handed over as history instead of as a summary to update.
 * Pi's update prompt preserves every previous item and adds the new ones, so in a fixed output limit each
 * checkpoint is longer than the last until one cannot be written; asked again for a shorter one, it still must
 * keep all of it. Summarised as history under Pi's initial prompt, the checkpoint is rewritten and can shrink.
 */
export function consolidating(preparation: SessionBeforeCompactEvent['preparation']): SessionBeforeCompactEvent['preparation'] {
  const { previousSummary } = preparation;
  if (previousSummary === undefined) return preparation;
  return { ...preparation, previousSummary: undefined, messagesToSummarize: [
    { role: 'compactionSummary', summary: previousSummary, tokensBefore: preparation.tokensBefore, timestamp: 0 },
    ...preparation.messagesToSummarize] };
}

const cutOffNote = '[… the rest of this checkpoint was cut off at its output limit]';

/**
 * A checkpoint the output limit cut off, ended at its last complete line. A small window's model often writes
 * past any length it is asked for; failing the compaction would stop the task, so the last attempt keeps what
 * it wrote. Undefined when nothing complete was written.
 */
export function cutOffCheckpoint(message: AssistantMessage): AssistantMessage | undefined {
  const prose = message.content.filter(block => block.type === 'text').map(block => block.text).join('');
  const end = prose.trimEnd().lastIndexOf('\n');
  const kept = (end > 0 ? prose.slice(0, end) : '').trimEnd();
  if (!kept) return undefined;
  return { ...message, stopReason: 'stop', content: [{ type: 'text', text: `${kept}\n\n${cutOffNote}` }] };
}

/** Sections of Pi's checkpoint whose items go when it outgrows a small window, in order, and how many stay. */
const trimmed: readonly { heading: string; keep: number; from: 'oldest' | 'last' }[] = [
  { heading: '### Done', keep: 2, from: 'oldest' },
  { heading: '## Key Decisions', keep: 0, from: 'oldest' },
  { heading: '## Critical Context', keep: 4, from: 'last' },
  { heading: '## Constraints & Preferences', keep: 2, from: 'last' },
  { heading: '### Done', keep: 0, from: 'oldest' },
  { heading: '## Critical Context', keep: 0, from: 'last' },
];

/**
 * The checkpoint within about `chars`, for a small window. Each compaction adds to Pi's checkpoint until it fills
 * the window it is meant to free, and the next reply has no room: completed items and older decisions go first,
 * each section saying how many it lost, while the goal, the work in progress, what blocks it and the next steps
 * stay whole. The files hold what was done. A checkpoint not in Pi's format is left as it is.
 */
export function fitCheckpoint(text: string, chars: number, window: number): string {
  if (text.length <= chars) return text;
  const lines = text.split('\n');
  const sections: { heading: string; at: number; items: number[][] }[] = [];
  lines.forEach((line, at) => {
    if (/^#{2,3} /.test(line)) sections.push({ heading: line.trim(), at, items: [] });
    else if (sections.length && line.trim()) {
      const items = sections.at(-1)!.items;
      // An indented line continues the item above it.
      if (/^\s/.test(line) && items.length) items.at(-1)!.push(at); else items.push([at]);
    }
  });
  if (!sections.length) return text;
  const dropped = new Set<number>(), cut = new Map<number, number>();
  const marker = (items: number) => `- [… ${items.toLocaleString('en-US')} ${items === 1 ? 'item' : 'items'} cut to fit the ${window.toLocaleString('en-US')}-token window]`;
  const markers = () => [...cut.values()].reduce((sum, items) => sum + marker(items).length + 1, 0);
  let length = text.length;
  for (const rule of trimmed) {
    const section = sections.find(found => found.heading === rule.heading);
    if (!section) continue;
    const items = section.items.filter(item => !dropped.has(item[0]!));
    if (rule.from === 'last') items.reverse();
    while (length + markers() > chars && items.length > rule.keep) {
      const item = items.shift()!;
      for (const at of item) { dropped.add(at); length -= lines[at]!.length + 1; }
      cut.set(section.at, (cut.get(section.at) ?? 0) + 1);
    }
  }
  return lines.flatMap((line, at) => dropped.has(at) ? [] : cut.has(at) ? [line, marker(cut.get(at)!)] : [line]).join('\n');
}

/** Characters a small window's checkpoint keeps: an eighth of the window, as the kept history is. */
export function checkpointChars(contextWindow: number): number {
  return keepRecentTokens(contextWindow) * charsPerToken;
}

const smallInstructions = ' Keep each item to one short line, and list only the latest 3 items under Done.';

/** Pi owns boundaries and persistence; this hook owns only Warp's summary policy. */
export function registerWarpCompaction(pi: Pick<ExtensionAPI, 'on'>, source: WarpModel | ((id: string) => WarpModel | undefined),
  integration: Pick<ReturnType<typeof createWarpProvider>, 'streamCompaction' | 'setCompactionBlocked' | 'isCompactionBlocked' | 'reduceReasoning' | 'clearReducedReasoning'>): void {
  pi.on('session_start', async () => { integration.setCompactionBlocked(false); integration.clearReducedReasoning(); });
  pi.on('agent_settled', async (_event, ctx) => {
    if (integration.clearReducedReasoning()) try { ctx.ui.setStatus?.(reasoningStatus, undefined); } catch { /* Session replaced. */ }
  });
  const resolve = (id: string) => typeof source === 'function' ? source(id) : source.id === id ? source : undefined;
  pi.on('session_compact', async (_event, ctx) => {
    if (ctx.model?.provider === 'warp' && resolve(ctx.model.id)) integration.setCompactionBlocked(false);
  });
  pi.on('session_before_compact', async (event, ctx) => {
    if (ctx.model?.provider !== 'warp') return;
    const model = resolve(ctx.model.id);
    if (!model) return;
    // Pi may check again while settling an aborted run, or before a fresh prompt.
    if (integration.isCompactionBlocked() && event.reason !== 'manual') {
      ctx.abort();
      return { cancel: true };
    }
    try {
      // A reply that used up a small window is carried into the checkpoint instead of started over.
      const attempt = event.reason === 'overflow' && event.willRetry && smallWindow(model.contextWindow)
        ? droppedAttempt(event.branchEntries, model) : undefined;
      const preparation = attempt ? carryForward(preparationForModel(event, model), event.branchEntries, attempt, model) : preparationForModel(event, model);
      // Pi does not inherit file lists from hook-produced checkpoints itself.
      const previous = [...event.branchEntries].reverse().find(entry => entry.type === 'compaction');
      const details: unknown = previous?.details;
      if (details && typeof details === 'object') {
        for (const [key, target] of [['readFiles', preparation.fileOps.read], ['modifiedFiles', preparation.fileOps.edited]] as const) {
          const files = (details as Record<string, unknown>)[key];
          if (Array.isArray(files)) for (const file of files) if (typeof file === 'string') target.add(file);
        }
      }
      for (let retry = 0; retry < 2; retry++) {
        event.signal.throwIfAborted();
        const target = Math.max(1, Math.floor(Math.min(4000, responseReserve(model.contextWindow)) / (retry + 1)));
        const small = smallWindow(model.contextWindow);
        const parts = preparation.isSplitTurn && preparation.turnPrefixMessages.length > 0 && preparation.messagesToSummarize.length > 0 ? 2 : 1;
        const perPart = Math.max(1, Math.floor(target / parts));
        const stream: StreamFn = async (piModel, context, options) => {
          event.signal.throwIfAborted();
          const instructions = `Aim for ${perPart} characters of summary prose; prioritize a complete checkpoint over exact length. Preserve the task, constraints, verified findings, unresolved work, and next actions. Consolidate repeated material and superseded details; do not reproduce source files or repeated file inventories. File-operation lists are appended separately. ${retry ? 'The previous attempt hit its output token limit; produce a substantially shorter complete checkpoint.' : ''}${small ? smallInstructions : ''}${attempt ? carryInstructions : ''}`;
          // A later system message adds instructions to the prompt from that point on.
          const responseStream = integration.streamCompaction(piModel, {
            ...context, messages: [...context.messages, { role: 'system', content: instructions, timestamp: Date.now() }],
          }, { ...options, signal: event.signal, toolChoice: 'none',
            ...(model.capabilities.thinkingSwitchable ? { reasoning: undefined } : {}) });
          const response = await responseStream.result();
          event.signal.throwIfAborted();
          if (response.stopReason === 'aborted') throw new Error('Summary generation aborted');
          if (response.stopReason === 'error') throw new Error(response.errorMessage ?? 'Summary generation failed');
          if (response.content.some(block => block.type === 'toolCall')) throw new Error('Summary attempted to call a tool');
          let message = response;
          if (response.stopReason === 'length') {
            const kept = retry === 1 && small ? cutOffCheckpoint(response) : undefined;
            if (!kept) throw new SummaryTokenLimit('Summary reached its output token limit');
            message = kept;
          }
          const prose = message.content.filter(block => block.type === 'text').map(block => block.text).join('');
          if (!prose.trim()) throw new Error('Summary generation returned no text');
          // A small window's checkpoint must leave the next reply room: it is trimmed to its share.
          const fitted = small ? fitCheckpoint(prose, Math.floor(checkpointChars(model.contextWindow) / parts), model.contextWindow) : prose;
          if (message === response && fitted === prose) return responseStream;
          const events = createAssistantMessageEventStream();
          events.push({ type: 'done', reason: 'stop', message: { ...message, content: [{ type: 'text', text: fitted }] } });
          events.end();
          return events;
        };
        try {
          const result = await compact(retry ? consolidating(preparation) : preparation, ctx.model, undefined, undefined, event.customInstructions,
            event.signal, model.capabilities.thinkingSwitchable ? 'off' : ctx.thinkingLevel, stream);
          event.signal.throwIfAborted();
          if (attempt) reduceForRetry(ctx, model, integration);
          return { compaction: result };
        } catch (error) {
          if (!(error instanceof SummaryTokenLimit) || retry === 1 || event.signal.aborted) throw error;
        }
      }
    } catch (error) {
      // Throwing from a hook lets Pi fall through to its default summarizer.
      integration.setCompactionBlocked(true);
      if (!event.signal.aborted) ctx.ui.notify(`Warp compaction failed: ${error instanceof Error ? error.message : String(error)}. History is preserved. Run /compact to retry, or start a new session.`, 'warning');
      ctx.abort();
      return { cancel: true };
    }
  });
}
