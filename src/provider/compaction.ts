import { createAssistantMessageEventStream } from '@earendil-works/pi-ai';
import type { AssistantMessage } from '@earendil-works/pi-ai';
import { compact, findCutPoint, sessionEntryToContextMessages } from '@earendil-works/pi-coding-agent';
import type { ExtensionAPI, SessionBeforeCompactEvent, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { StreamFn } from '@earendil-works/pi-agent-core';
import type { WarpModel } from '../runtime/types.js';
import type { createWarpProvider } from './provider.js';
import { compactionSettings, keepRecentTokens, reserveCeiling, responseReserve } from './models.js';
import { buildCheckpoint, requestChars } from './checkpoint.js';
import { readOnlyFiles, renderFileView, touchedFiles } from './file-view.js';
import { writtenStubs } from './outline.js';
import { charsPerToken, cutOffMarker, smallWindow, tinyWindow } from './small-window.js';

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

/**
 * A checkpoint the output limit cut off, ended at its last complete line: a small window's model writes past
 * any length it is asked for, and failing the compaction would stop the task. Undefined when no line is complete.
 */
function cutOffCheckpoint(message: AssistantMessage): AssistantMessage | undefined {
  const prose = message.content.filter(block => block.type === 'text').map(block => block.text).join('');
  const end = prose.trimEnd().lastIndexOf('\n');
  const kept = (end > 0 ? prose.slice(0, end) : '').trimEnd();
  if (!kept) return undefined;
  return { ...message, stopReason: 'stop', content: [{ type: 'text', text: `${kept}\n\n${cutOffMarker}` }] };
}

/** Sections of Pi's checkpoint whose items go when it outgrows a small window, in order, and how many stay. */
const trimmed: readonly { heading: string; keep: number; from: 'oldest' | 'last' }[] = [
  { heading: '### Done', keep: 1, from: 'oldest' },
  { heading: '## Key Decisions', keep: 0, from: 'oldest' },
  { heading: '## Critical Context', keep: 4, from: 'last' },
  { heading: '## Constraints & Preferences', keep: 2, from: 'last' },
];

/**
 * A small window's checkpoint trimmed toward `chars`. Each update adds to Pi's checkpoint until it fills the window
 * it is meant to free, so completed items and older decisions go first, each section saying how many it lost; the
 * goal, the work in progress, what blocks it and the next steps stay whole. Text not in Pi's format is unchanged.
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

const smallInstructions = ' Keep each item to one short line, and list only the latest 3 items under Done. Under In Progress, list the parts of each file still to write or fill.';

/**
 * A small window's checkpoint section stating what each written or edited file holds on disk, so the next part is
 * written against the file rather than the summary's memory of it (file-view.ts), in at most about `chars`.
 * Pi's file lists cover only the history it summarizes, so the calls it keeps are read too. Empty when no file was written.
 */
function fileState(cwd: string, entries: readonly SessionEntry[], fileOps: SessionBeforeCompactEvent['preparation']['fileOps'], chars: number): string {
  const modified = [...new Set([...touchedFiles(entries), ...fileOps.written, ...fileOps.edited])];
  const read = [...new Set([...readOnlyFiles(entries, modified), ...[...fileOps.read].filter(file => !modified.includes(file))])];
  const view = renderFileView(cwd, modified, chars, writtenStubs(entries), read);
  return view ? `\n\n## File State\n${view}` : '';
}

/** Pi owns boundaries and persistence; this hook owns only Warp's summary policy. */
export function registerWarpCompaction(pi: Pick<ExtensionAPI, 'on' | 'getActiveTools' | 'getAllTools'>, source: WarpModel | ((id: string) => WarpModel | undefined),
  integration: Pick<ReturnType<typeof createWarpProvider>, 'streamCompaction' | 'setCompactionBlocked' | 'isCompactionBlocked'>): void {
  let staleLimits = false;
  pi.on('session_start', async () => { integration.setCompactionBlocked(false); staleLimits = false; });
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
      // A tiny window's checkpoint is Warp's own, written at once from the session and the files (checkpoint.ts). Warp
      // writes it at the end of a turn that leaves the reply too little room; Pi asks for one here when its own count
      // or the window says so, or the user does. After an overflow nothing before it is kept: the room is needed.
      if (tinyWindow(model.contextWindow)) {
        // Pi holds the limits it read when it started. One that asks well below the limit Warp set is still on older
        // ones and asks after nearly every turn: a 28-turn run got 22 checkpoints that way. Said once a session.
        if (event.reason === 'threshold' && !staleLimits && event.preparation.tokensBefore < (model.contextWindow - compactionSettings(model.contextWindow).reserveTokens) * 0.9) {
          staleLimits = true;
          ctx.ui.notify(`Pi is compacting ${model.name ?? model.id} on limits older than the ones Warp set for its context window, so checkpoints come more often than they need to. Run /reload to apply the new limits.`, 'warning');
        }
        const { summary, firstKeptEntryId, details } = buildCheckpoint(ctx.cwd, event.branchEntries, model.contextWindow, event.reason === 'threshold' ? requestChars(pi, ctx) : undefined);
        // Pi keeps nothing before a checkpoint whose kept entry it does not find; its type has no word for that.
        return { compaction: { summary, firstKeptEntryId: firstKeptEntryId as string, tokensBefore: event.preparation.tokensBefore, details } };
      }
      const preparation = preparationForModel(event, model);
      const small = smallWindow(model.contextWindow);
      // Pi does not inherit file lists from hook-produced checkpoints itself.
      const previous = [...event.branchEntries].reverse().find(entry => entry.type === 'compaction');
      const details: unknown = previous?.details;
      if (details && typeof details === 'object') {
        for (const [key, target] of [['readFiles', preparation.fileOps.read], ['modifiedFiles', preparation.fileOps.edited]] as const) {
          const files = (details as Record<string, unknown>)[key];
          if (Array.isArray(files)) for (const file of files) if (typeof file === 'string') target.add(file);
        }
      }
      // The checkpoint's share of a small window holds the file state first, then the summary.
      const state = small ? fileState(ctx.cwd, event.branchEntries, preparation.fileOps, Math.floor(checkpointChars(model.contextWindow) / 2)) : '';
      const share = Math.max(0, checkpointChars(model.contextWindow) - state.length);
      for (let attempt = 0; attempt < 2; attempt++) {
        event.signal.throwIfAborted();
        const target = Math.max(1, Math.floor(Math.min(4000, responseReserve(model.contextWindow)) / (attempt + 1)));
        const parts = preparation.isSplitTurn && preparation.turnPrefixMessages.length > 0 && preparation.messagesToSummarize.length > 0 ? 2 : 1;
        const perPart = Math.max(1, Math.floor(target / parts));
        const stream: StreamFn = async (piModel, context, options) => {
          event.signal.throwIfAborted();
          const instructions = `Aim for ${perPart} characters of summary prose; prioritize a complete checkpoint over exact length. Preserve the task, constraints, verified findings, unresolved work, and next actions. Consolidate repeated material and superseded details; do not reproduce source files or repeated file inventories. File-operation lists are appended separately. ${attempt ? 'The previous attempt hit its output token limit; produce a substantially shorter complete checkpoint.' : ''}${small ? smallInstructions : ''}`;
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
            const kept = attempt && small ? cutOffCheckpoint(response) : undefined;
            if (!kept) throw new SummaryTokenLimit('Summary reached its output token limit');
            message = kept;
          }
          const prose = message.content.filter(block => block.type === 'text').map(block => block.text).join('');
          if (!prose.trim()) throw new Error('Summary generation returned no text');
          // A small window's checkpoint must leave the next reply room: it is trimmed to its share.
          const fitted = small ? fitCheckpoint(prose, Math.floor(share / parts), model.contextWindow) : prose;
          if (message === response && fitted === prose) return responseStream;
          const events = createAssistantMessageEventStream();
          events.push({ type: 'done', reason: 'stop', message: { ...message, content: [{ type: 'text', text: fitted }] } });
          events.end();
          return events;
        };
        try {
          const result = await compact(attempt ? consolidating(preparation) : preparation, ctx.model, undefined, undefined, event.customInstructions,
            event.signal, model.capabilities.thinkingSwitchable ? 'off' : ctx.thinkingLevel, stream);
          event.signal.throwIfAborted();
          return { compaction: { ...result, summary: result.summary + state } };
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
