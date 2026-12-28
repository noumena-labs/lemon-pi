import { createAssistantMessageEventStream } from '@earendil-works/pi-ai';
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

/** The sections of a checkpoint, with the lines of each item. */
function sectionsOf(lines: readonly string[]): { heading: string; at: number; items: number[][] }[] {
  const sections: { heading: string; at: number; items: number[][] }[] = [];
  let fenced = false;
  lines.forEach((line, at) => {
    const code = fenced || line.startsWith('```');
    if (line.startsWith('```')) fenced = !fenced;
    if (!code && /^#{2,3} /.test(line)) sections.push({ heading: line.trim(), at, items: [] });
    else if (sections.length && line.trim()) {
      const items = sections.at(-1)!.items;
      // An indented line or a code block continues the item above it.
      if ((code || /^\s/.test(line)) && items.length) items.at(-1)!.push(at); else items.push([at]);
    }
  });
  return sections;
}

/** What Pi and Warp add after the summary itself, written again for each checkpoint. */
const checkpointEnd = /\n\n(?:---\n\n\*\*Turn Context|<(?:read|modified)-files>|## File State\n)/;

/**
 * A summary the output limit cut off, ended at its last complete line, with the sections it did not reach taken from
 * the checkpoint before it. Pi refuses a cut-off summary, because what it lacks is lost without a word: the next steps
 * come near its end. Warp decodes a summary at temperature 0, so another attempt writes the same text and the session
 * could not continue. The marker comes first, where trimming leaves it. Undefined when no line is complete.
 */
function cutOffCheckpoint(prose: string, previous = ''): string | undefined {
  // A heading with nothing under it was not reached either.
  let kept = prose.slice(0, Math.max(0, prose.trimEnd().lastIndexOf('\n'))).trimEnd().replace(/(?:(?:^|\n+)#{2,3} [^\n]*)+$/, '');
  if (!kept) return undefined;
  if ((kept.match(/^```/gm)?.length ?? 0) % 2) kept += '\n```';
  const reached = new Set(sectionsOf(kept.split('\n')).map(section => section.heading));
  const lines = previous.split(checkpointEnd)[0]!.split('\n');
  const sections = sectionsOf(lines);
  const last = sections.map(section => reached.has(section.heading)).lastIndexOf(true);
  const next = last < 0 ? undefined : sections[last + 1];
  if (!next) return `${cutOffMarker}\n\n${kept}`;
  return `${cutOffMarker}\n[From "${next.heading}" on, this is the checkpoint before it and may be out of date]\n\n${kept}\n\n${lines.slice(next.at).join('\n').trimEnd()}`;
}

/** Sections of Pi's checkpoint whose items go when it outgrows its share of the window, in order, and how many stay. */
const trimmed: readonly { heading: string; keep: number; from: 'oldest' | 'last' }[] = [
  { heading: '### Done', keep: 1, from: 'oldest' },
  { heading: '## Key Decisions', keep: 0, from: 'oldest' },
  { heading: '## Critical Context', keep: 4, from: 'last' },
  { heading: '## Constraints & Preferences', keep: 2, from: 'last' },
];

/**
 * A checkpoint trimmed toward `chars`. Pi's update prompt preserves every item, so each update adds to the checkpoint
 * until it fills the window it is meant to free: completed items and older decisions go first, each section saying
 * how many it lost; the goal, the work in progress, what blocks it and the next steps stay whole. Text not in Pi's format is unchanged.
 */
export function fitCheckpoint(text: string, chars: number, window: number): string {
  const lines = text.split('\n');
  const sections = sectionsOf(lines);
  if (!sections.length) return text;
  const dropped = new Set<number>(), cut = new Map<number, number>();
  const marker = (items: number) => `- [… ${items.toLocaleString('en-US')} ${items === 1 ? 'item' : 'items'} cut to fit the ${window.toLocaleString('en-US')}-token window]`;
  const markers = () => [...cut.values()].reduce((sum, items) => sum + marker(items).length + 1, 0);
  let length = text.length;
  // A summary that repeats itself keeps each list item once. Other lines, such as program output, may repeat.
  for (const section of sections) {
    const seen = new Set<string>();
    for (const item of section.items) {
      const key = item.map(at => lines[at]!.trim()).join('\n');
      if (!/^([-*]|\d+\.) /.test(key) || !seen.has(key)) { seen.add(key); continue; }
      for (const at of item) { dropped.add(at); length -= lines[at]!.length + 1; }
    }
  }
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

/** Characters a checkpoint keeps: an eighth of the window, as the kept history is. */
export function checkpointChars(contextWindow: number): number {
  return keepRecentTokens(contextWindow) * charsPerToken;
}

/** The share of the compaction reserve a summary may write. */
const summaryShare = 0.8;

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
      // The checkpoint's share of the window holds a small window's file state first, then the summary.
      const state = small ? fileState(ctx.cwd, event.branchEntries, preparation.fileOps, Math.floor(checkpointChars(model.contextWindow) / 2)) : '';
      const parts = preparation.isSplitTurn && preparation.turnPrefixMessages.length > 0 && preparation.messagesToSummarize.length > 0 ? 2 : 1;
      const share = Math.floor(Math.max(0, checkpointChars(model.contextWindow) - state.length) / parts);
      const target = Math.max(1, Math.floor(Math.min(4000, responseReserve(model.contextWindow)) / parts));
      const withoutThinking = !model.capabilities.thinking || model.capabilities.thinkingSwitchable;
      const instructions = `Aim for ${target} characters of summary prose; prioritize a complete checkpoint over exact length. Preserve the task, constraints, verified findings, unresolved work, and next actions. Consolidate repeated material and superseded details; do not reproduce source files or repeated file inventories. File-operation lists are appended separately.${small ? smallInstructions : ''}`;
      let cutOff = false;
      const stream: StreamFn = async (piModel, context, options) => {
        event.signal.throwIfAborted();
        // A later system message adds instructions to the prompt from that point on. Pi sets no limit, because thinking
        // could spend it before the summary is written; without thinking, a limit stops a summary that repeats itself.
        const response = await integration.streamCompaction(piModel, {
          ...context, messages: [...context.messages, { role: 'system', content: instructions, timestamp: Date.now() }],
        }, { ...options, signal: event.signal, toolChoice: 'none',
          ...(withoutThinking ? { reasoning: undefined, maxTokens: Math.max(1, Math.floor(preparation.settings.reserveTokens * summaryShare)) } : {}) }).result();
        event.signal.throwIfAborted();
        if (response.stopReason === 'aborted') throw new Error('Summary generation aborted');
        if (response.stopReason === 'error') throw new Error(response.errorMessage ?? 'Summary generation failed');
        if (response.content.some(block => block.type === 'toolCall')) throw new Error('Summary attempted to call a tool');
        const text = response.content.filter(block => block.type === 'text').map(block => block.text).join('');
        cutOff ||= response.stopReason === 'length';
        const prose = response.stopReason === 'length' ? cutOffCheckpoint(text, preparation.previousSummary) : text;
        if (prose === undefined) throw new Error('Summary was cut off before its first complete line');
        if (!prose.trim()) throw new Error('Summary generation returned no text');
        // The checkpoint must leave the work after it room: it is trimmed to its share.
        const events = createAssistantMessageEventStream();
        events.push({ type: 'done', reason: 'stop', message: { ...response, stopReason: 'stop', content: [{ type: 'text', text: fitCheckpoint(prose, share, model.contextWindow) }] } });
        events.end();
        return events;
      };
      const result = await compact(preparation, ctx.model, undefined, undefined, event.customInstructions,
        event.signal, withoutThinking ? 'off' : ctx.thinkingLevel, stream);
      event.signal.throwIfAborted();
      if (cutOff) ctx.ui.notify('The summary of the earlier conversation was cut off at its output limit. Its last part is missing or comes from the summary before it, so check that the next steps are still right.', 'warning');
      return { compaction: { ...result, summary: result.summary + state } };
    } catch (error) {
      // Throwing from a hook lets Pi fall through to its default summarizer.
      integration.setCompactionBlocked(true);
      if (!event.signal.aborted) ctx.ui.notify(`Warp compaction failed: ${error instanceof Error ? error.message : String(error)}. History is preserved. Run /compact to retry, or start a new session.`, 'warning');
      ctx.abort();
      return { cancel: true };
    }
  });
}
