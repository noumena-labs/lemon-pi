import { compact, findCutPoint, sessionEntryToContextMessages } from '@earendil-works/pi-coding-agent';
import type { ExtensionAPI, SessionBeforeCompactEvent } from '@earendil-works/pi-coding-agent';
import type { StreamFn } from '@earendil-works/pi-agent-core';
import type { WarpModel } from '../runtime/types.js';
import type { createWarpProvider } from './provider.js';
import { keepRecentTokens, reserveCeiling, responseReserve } from './models.js';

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
  for (const message of [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages]) {
    if (message.role !== 'assistant') continue;
    for (const block of message.content) {
      if (block.type !== 'toolCall') continue;
      const filename = block.arguments.path ?? block.arguments.file_path;
      if (typeof filename !== 'string') continue;
      if (block.name === 'read') preparation.fileOps.read.add(filename);
      if (block.name === 'write') preparation.fileOps.written.add(filename);
      if (block.name === 'edit') preparation.fileOps.edited.add(filename);
    }
  }
  return preparation;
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

/** Pi owns boundaries and persistence; this hook owns only Warp's summary policy. */
export function registerWarpCompaction(pi: Pick<ExtensionAPI, 'on'>, source: WarpModel | ((id: string) => WarpModel | undefined),
  integration: Pick<ReturnType<typeof createWarpProvider>, 'streamCompaction' | 'setCompactionBlocked' | 'isCompactionBlocked'>): void {
  pi.on('session_start', async () => { integration.setCompactionBlocked(false); });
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
      const preparation = preparationForModel(event, model);
      // Pi does not inherit file lists from hook-produced checkpoints itself.
      const previous = [...event.branchEntries].reverse().find(entry => entry.type === 'compaction');
      const details: unknown = previous?.details;
      if (details && typeof details === 'object') {
        for (const [key, target] of [['readFiles', preparation.fileOps.read], ['modifiedFiles', preparation.fileOps.edited]] as const) {
          const files = (details as Record<string, unknown>)[key];
          if (Array.isArray(files)) for (const file of files) if (typeof file === 'string') target.add(file);
        }
      }
      for (let attempt = 0; attempt < 2; attempt++) {
        event.signal.throwIfAborted();
        const target = Math.max(1, Math.floor(Math.min(4000, responseReserve(model.contextWindow)) / (attempt + 1)));
        const parts = preparation.isSplitTurn && preparation.turnPrefixMessages.length > 0 && preparation.messagesToSummarize.length > 0 ? 2 : 1;
        const perPart = Math.max(1, Math.floor(target / parts));
        const stream: StreamFn = async (piModel, context, options) => {
          event.signal.throwIfAborted();
          const instructions = `Aim for ${perPart} characters of summary prose; prioritize a complete checkpoint over exact length. Preserve the task, constraints, verified findings, unresolved work, and next actions. Consolidate repeated material and superseded details; do not reproduce source files or repeated file inventories. File-operation lists are appended separately. ${attempt ? 'The previous attempt hit its output token limit; produce a substantially shorter complete checkpoint.' : ''}`;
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
          if (response.stopReason === 'length') throw new SummaryTokenLimit('Summary reached its output token limit');
          const prose = response.content.filter(block => block.type === 'text').map(block => block.text).join('');
          if (!prose.trim()) throw new Error('Summary generation returned no text');
          return responseStream;
        };
        try {
          const result = await compact(attempt ? consolidating(preparation) : preparation, ctx.model, undefined, undefined, event.customInstructions,
            event.signal, model.capabilities.thinkingSwitchable ? 'off' : ctx.thinkingLevel, stream);
          event.signal.throwIfAborted();
          return { compaction: result };
        } catch (error) {
          if (!(error instanceof SummaryTokenLimit) || attempt === 1 || event.signal.aborted) throw error;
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
