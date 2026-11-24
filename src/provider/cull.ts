import type { AgentMessage } from '@earendil-works/pi-agent-core';
import type { AssistantMessage, ToolCall, ToolResultMessage } from '@earendil-works/pi-ai';
import type { ContextEditEntryDraft, ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { touchedFiles } from './file-view.js';
import { charsPerToken, tinyWindow } from './small-window.js';

/**
 * A tiny window's history is mostly payloads whose work is done: file parts already on disk, reads of a file the view
 * now shows, reasoning acted on. Warp replaces them in the stored session (Pi context edits) with one-line references,
 * so Pi's estimate of the window and the summarizer see the culled history; requests list it as steps (steps.ts). A write or edit is
 * culled as soon as it ran; a read, a long result or reasoning one turn later, after the model has used it. Tool
 * calls keep their ids and names, so every result stays paired with its call (docs/CONTEXT_RECOVERY.md).
 */

/** What culled text starts with; never written by the model (the guard below blocks it). */
export const cullMark = '[Warp:';
/** Characters of an earlier reply's text a culled message keeps. */
const textChars = 300;
/** The share of a tiny window a result may take before it is culled: an eighth. */
const resultShare = 8;

type Content = AssistantMessage['content'] | ToolResultMessage['content'];
const lineCount = (text: unknown) => typeof text === 'string' ? text.split('\n').length : 0;
const plural = (count: number, word: string) => `${count.toLocaleString('en-US')} ${word}${count === 1 ? '' : 's'}`;
const culled = (text: unknown) => typeof text === 'string' && text.startsWith(cullMark);

/** A write or edit call's arguments with the code replaced by its size; the call already ran. */
function cullArguments(name: string, input: Record<string, unknown>): ToolCall['arguments'] | undefined {
  if (name === 'write' && typeof input.content === 'string' && !culled(input.content))
    return { ...input as ToolCall['arguments'], content: `${cullMark} ${plural(lineCount(input.content), 'line')} written; on disk and in the file view]` };
  if (name !== 'edit') return undefined;
  const edits = Array.isArray(input.edits) ? input.edits as Record<string, unknown>[] : typeof input.oldText === 'string' ? [input] : [];
  if (!edits.length || edits.every(edit => culled(edit.newText))) return undefined;
  const { oldText: _old, newText: _new, ...rest } = input;
  return { ...rest as ToolCall['arguments'], edits: edits.map(edit => ({ oldText: firstLine(edit.oldText), newText: `${cullMark} ${plural(lineCount(edit.newText), 'line')}; on disk]` })) };
}

/** The first line of an edit's old text, which names what it replaced, and how many lines followed. */
function firstLine(text: unknown): string {
  const lines = typeof text === 'string' ? text.split('\n') : [''];
  const first = lines[0]!.length > textChars ? `${lines[0]!.slice(0, textChars)}…` : lines[0]!;
  return lines.length > 1 ? `${first} ${cullMark} ${plural(lines.length, 'line')} in all]` : first;
}

/** An assistant reply's content culled: reasoning dropped, text capped, write and edit code replaced. */
function cullAssistant(message: AssistantMessage): AssistantMessage['content'] | undefined {
  let changed = false;
  const content = message.content.flatMap((part): AssistantMessage['content'] => {
    if (part.type === 'thinking') { changed = true; return []; }
    if (part.type === 'text' && part.text.length > textChars && !culled(part.text)) { changed = true; return [{ ...part, text: `${part.text.slice(0, textChars)}… ${cullMark} rest of this reply not repeated]` }]; }
    if (part.type === 'toolCall') {
      const args = cullArguments(part.name, part.arguments);
      if (args) { changed = true; return [{ ...part, arguments: args }]; }
    }
    return [part];
  });
  return changed ? content : undefined;
}

/** A tool result's content culled: a read of a file the view shows, or a result over `chars`, to a reference. */
function cullResult(message: ToolResultMessage, chars: number, call: Record<string, unknown> | undefined, viewed: ReadonlySet<string>, current: ReadonlySet<string>): ToolResultMessage['content'] | undefined {
  const text = message.content.map(part => part.type === 'text' ? part.text : '').join('');
  if (culled(text) || message.isError || current.has(message.toolCallId)) return undefined;
  const path = typeof call?.path === 'string' ? call.path : undefined;
  if (message.toolName === 'read' && path && viewed.has(path)) {
    const from = typeof call?.offset === 'number' ? call.offset : 1, to = from + lineCount(text) - 1;
    return [{ type: 'text', text: `${cullMark} read ${path} lines ${from}–${to} earlier; the file view shows the file as it is now, read again for exact lines]` }];
  }
  if (text.length <= chars) return undefined;
  const first = text.slice(0, text.indexOf('\n') >= 0 ? text.indexOf('\n') : textChars).slice(0, textChars);
  return [{ type: 'text', text: `${cullMark} ${plural(lineCount(text), 'line')} of output not repeated; it began: ${first}]` }];
}

export interface CullOptions {
  contextWindow: number;
  /** Files the session wrote, whose reads the view replaces. */
  viewed: ReadonlySet<string>;
  /** The arguments of each tool call by id, to name what a result read. */
  calls: ReadonlyMap<string, Record<string, unknown>>;
  /** Reads, by call id, of files not written since: the step list may still show them (steps.ts). */
  current?: ReadonlySet<string>;
  /** Whether the message is the latest turn's: its reads and reasoning are still to be used. */
  latest: boolean;
}

/** The culled content of a message, or nothing when it stays as it is. */
export function cullMessage(message: AgentMessage, options: CullOptions): Content | undefined {
  if (message.role === 'assistant') return options.latest ? cullAssistantCalls(message) : cullAssistant(message);
  if (message.role === 'toolResult' && !options.latest)
    return cullResult(message, Math.floor(options.contextWindow / resultShare) * charsPerToken, options.calls.get(message.toolCallId), options.viewed, options.current ?? new Set());
  return undefined;
}

/** The latest reply culled only of the write and edit code it already ran; its text and reasoning stay one turn. */
function cullAssistantCalls(message: AssistantMessage): AssistantMessage['content'] | undefined {
  let changed = false;
  const content = message.content.map((part): AssistantMessage['content'][number] => {
    if (part.type !== 'toolCall') return part;
    const args = cullArguments(part.name, part.arguments);
    if (!args) return part;
    changed = true;
    return { ...part, arguments: args };
  });
  return changed ? content : undefined;
}

/** The arguments of every tool call in `messages`, by call id. */
export function callArguments(messages: readonly AgentMessage[]): Map<string, Record<string, unknown>> {
  const calls = new Map<string, Record<string, unknown>>();
  for (const message of messages) if (message.role === 'assistant')
    for (const part of message.content) if (part.type === 'toolCall') calls.set(part.id, part.arguments);
  return calls;
}

/** The call ids of reads whose file no later write or edit changed. */
export function currentReads(messages: readonly AgentMessage[]): Set<string> {
  const reads = new Map<string, string>(), current = new Set<string>();
  for (const message of messages) {
    if (message.role !== 'assistant') continue;
    for (const part of message.content) {
      if (part.type !== 'toolCall' || typeof part.arguments.path !== 'string') continue;
      if (part.name === 'read') reads.set(part.id, part.arguments.path);
      if (part.name === 'write' || part.name === 'edit') for (const [id, path] of reads) if (path === part.arguments.path) reads.delete(id);
    }
  }
  for (const id of reads.keys()) current.add(id);
  return current;
}

/** For tiny-window Warp models: culls each turn's spent payloads with context edits, and blocks calls that copy a cull. */
export function registerCulls(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  const tiny = (ctx: { model?: { provider: string; id: string } }) => {
    if (ctx.model?.provider !== 'warp') return undefined;
    const configured = model(ctx.model.id);
    return configured && tinyWindow(configured.contextWindow) ? configured : undefined;
  };
  pi.on('turn_end', (event, ctx) => {
    const configured = tiny(ctx);
    if (!configured) return;
    const latest = new Set([event.messageEntryId, ...event.toolResultEntryIds]);
    const entries = event.context.contextEntries.filter(entry => entry.sourceEntry.type === 'message' && entry.messages.length === 1);
    const options = {
      contextWindow: configured.contextWindow,
      viewed: new Set(touchedFiles(ctx.sessionManager.getBranch())),
      calls: callArguments(entries.map(entry => entry.messages[0]!)),
      current: currentReads(entries.map(entry => entry.messages[0]!)),
    };
    const drafts: ContextEditEntryDraft[] = [];
    for (const entry of entries) {
      const content = cullMessage(entry.messages[0]!, { ...options, latest: latest.has(entry.sourceEntry.id) });
      if (content) drafts.push({ type: 'context_edit', targetId: entry.sourceEntry.id, replacement: { content } });
    }
    return drafts.length ? { entries: [...event.entries, ...drafts] } : undefined;
  });
  pi.on('tool_call', (event, ctx) => {
    if (!tiny(ctx) || (event.toolName !== 'write' && event.toolName !== 'edit')) return;
    const input = event.input as { content?: unknown; newText?: unknown; edits?: unknown };
    const texts = [input.content, input.newText, ...(Array.isArray(input.edits) ? input.edits.map(edit => (edit as { newText?: unknown }).newText) : [])];
    if (texts.some(text => typeof text === 'string' && text.trimStart().startsWith(cullMark)))
      return { block: true, reason: `${cullMark} …] marks history Warp shortened; it is not code. Write the real code.` };
  });
}
