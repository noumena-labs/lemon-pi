import type { AgentMessage } from '@earendil-works/pi-agent-core';
import type { ToolResultMessage } from '@earendil-works/pi-ai';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { cullMark, currentReads } from './cull.js';
import { charsPerToken, tinyWindow } from './small-window.js';
import { leanTools } from './lean-prompt.js';

/**
 * A tiny window's model copies whatever its history shows. Shown its earlier tool calls with their code culled, it
 * wrote the culled placeholders as its next edit; shown its earlier reasoning, it repeated it word for word and read
 * the same lines again and again. So each request of a tiny window lists the model's earlier steps as one line each,
 * in place of its replies and their results. It shows in full the results of its latest call, and what it read of a
 * file it has not changed since. The stored session keeps every call; only the request changes (docs/CONTEXT_RECOVERY.md).
 */

/** Steps a list shows, the latest; the files on disk hold the work of the rest. */
const listedSteps = 12;
/** Characters of a step line, and of a reply's text a step keeps. */
const lineChars = 160;
/** The share of a tiny window kept for the reply: its reasoning and the code it writes. Filling eight stubs took 1,100
 * tokens of a 6,144-token window; nine at once were cut off at 1,230. */
const replyShare = 3;
/** Characters a step line takes in the list, about. */
const stepChars = 100;

const oneLine = (value: string) => value.replace(/\s+/g, ' ').trim();
const capped = (value: string, chars: number) => value.length > chars ? `${value.slice(0, chars - 1)}…` : value;
const resultText = (message: ToolResultMessage) => message.content.map(part => part.type === 'text' ? part.text : '').join('');
/** The characters of text a message holds. */
const messageChars = (message: AgentMessage) => !('content' in message) ? 0 : typeof message.content === 'string' ? message.content.length
  : (message.content as readonly { type: string; text?: string }[]).reduce((sum, part) => sum + (part.text?.length ?? 0), 0);
const plural = (count: number, word: string) => `${count.toLocaleString('en-US')} ${word}${count === 1 ? '' : 's'}`;

/** The lines of code `text` holds, or those a cull of it recorded. */
function codeLines(text: unknown): number {
  if (typeof text !== 'string') return 0;
  const recorded = text.startsWith(cullMark) ? /([\d,]+) lines?/.exec(text) : undefined;
  return recorded ? Number(recorded[1]!.replaceAll(',', '')) : text.split('\n').length;
}

/** What an edit replaced: the function its old text starts, or that text's first line. */
function replaced(oldText: unknown): string {
  const first = typeof oldText === 'string' ? oldText.trim().split('\n')[0]!.trim() : '';
  const named = /^(?:async\s+)?function\s*\*?\s*([\w$]+)|^(?:const|let|var)\s+([\w$]+)\s*=\s*(?:async\s*)?(?:function|\()/.exec(first);
  return named ? named[1] ?? named[2]! : `"${capped(first, 48)}"`;
}

/** One tool call in a line: the tool and what it acted on. */
export function stepLabel(name: string, args: Record<string, unknown>): string {
  const path = typeof args.path === 'string' ? args.path : typeof args.file_path === 'string' ? args.file_path : undefined;
  if (name === 'write' && path) return `write ${path}: ${plural(codeLines(args.content), 'line')}`;
  if (name === 'edit' && path) {
    const edits = Array.isArray(args.edits) ? args.edits as Record<string, unknown>[] : [args];
    const added = edits.reduce((sum, edit) => sum + codeLines(edit.newText), 0);
    return `edit ${path}: replaced ${edits.map(edit => replaced(edit.oldText)).join(', ')} (${plural(added, 'line')} now)`;
  }
  if (name === 'read' && path) {
    const from = typeof args.offset === 'number' ? args.offset : undefined, count = typeof args.limit === 'number' ? args.limit : undefined;
    return `read ${path}${count ? ` lines ${from ?? 1}–${(from ?? 1) + count - 1}` : from ? ` from line ${from}` : ''}`;
  }
  const target = typeof args.command === 'string' ? args.command : typeof args.pattern === 'string' ? `${args.pattern}${path ? ` in ${path}` : ''}` : path ?? JSON.stringify(args);
  return `${name} ${capped(oneLine(target), 100)}`;
}

/** How an earlier call ended, after its label: nothing for a success, the first line of a failure. */
function outcome(result: ToolResultMessage | undefined): string {
  return result?.isError ? ` → failed: ${capped(oneLine(resultText(result).replace(/^\[Tool execution failed\]\s*/, '')), 120)}` : '';
}

/** How the latest call ended: its result in full, up to `chars`, unless it only wrote what the file view shows. */
function shown(result: ToolResultMessage | undefined, chars: number): string {
  if (!result) return '';
  if (!result.isError && (result.toolName === 'write' || result.toolName === 'edit')) return ' → done';
  const text = resultText(result);
  return `${result.isError ? ' → failed:' : ':'}\n${text.length > chars ? `${text.slice(0, chars)}\n${cullMark} the rest of this result is not shown]` : text}`;
}

/** A request's messages with each run of replies and results replaced by a list of the steps they took. */
/**
 * `fixedChars` is what the request holds besides its messages: the system prompt and the tool declarations. Results
 * shown in full get the rest of the window once the reply's share is set aside.
 */
export function stepLog(messages: readonly AgentMessage[], contextWindow: number, fixedChars = 0): AgentMessage[] {
  const results = new Map<string, ToolResultMessage>(), calls = new Set<string>();
  for (const message of messages) {
    if (message.role === 'toolResult') results.set(message.toolCallId, message);
    if (message.role === 'assistant') for (const part of message.content) if (part.type === 'toolCall') calls.add(part.id);
  }
  const room = resultRoom(messages, contextWindow, fixedChars);
  // The latest result is always shown, cut to the room left or, when there is none, to the least a result keeps.
  const chars = Math.max(room, leastResultChars(contextWindow));
  // Shown in full: the latest call's results, then reads of files unchanged since, newest first, within the budget.
  // Shown only the latest result, the model read a file in two parts by turns, each read hiding the other, forever.
  const full = new Set<string>(), current = currentReads(messages), seen = new Set<string>();
  // The lines of each file the shown reads hold; an older read within them adds nothing.
  const held = new Map<string, Set<number>>();
  const lines = (args: Record<string, unknown>, result: ToolResultMessage) => {
    const from = typeof args.offset === 'number' ? args.offset : 1, count = resultText(result).split('\n').length;
    return Array.from({ length: count }, (_, index) => from + index);
  };
  const hold = (args: Record<string, unknown>, result: ToolResultMessage) => {
    if (typeof args.path !== 'string' || result.isError) return;
    const set = held.get(args.path) ?? new Set<number>();
    for (const line of lines(args, result)) set.add(line);
    held.set(args.path, set);
  };
  let budget = room, latest = true;
  for (const message of [...messages].reverse()) {
    if (message.role !== 'assistant') continue;
    for (const part of message.content) {
      const result = part.type === 'toolCall' ? results.get(part.id) : undefined;
      if (!result || part.type !== 'toolCall') continue;
      const size = Math.min(resultText(result).length, chars), label = stepLabel(part.name, part.arguments);
      if (latest) { full.add(part.id); budget -= size; seen.add(label); if (part.name === 'read') hold(part.arguments, result); continue; }
      if (!current.has(part.id) || result.isError || resultText(result).startsWith(cullMark) || seen.has(label) || size > budget) continue;
      const path = part.arguments.path;
      if (typeof path === 'string' && lines(part.arguments, result).every(line => held.get(path)?.has(line))) continue;
      full.add(part.id); budget -= size; seen.add(label); hold(part.arguments, result);
    }
    latest = false;
  }
  const done: { label: string; path?: string; wrote: boolean }[] = [];
  const output: AgentMessage[] = [];
  let run: string[] = [];
  const flush = () => {
    if (!run.length) return;
    const hidden = run.length - listedSteps;
    const listed = hidden > 0 ? [`(${plural(hidden, 'earlier step')} not listed)`, ...run.slice(hidden)] : run;
    output.push({ role: 'custom', customType: 'warp-steps', display: false, timestamp: Date.now(),
      content: `${cullMark} your steps, oldest first. What you read is shown until the file changes; other work is in the files on disk.]\n${listed.join('\n')}` });
    run = [];
  };
  const step = (label: string, path: string | undefined, wrote: boolean, ending: string) => {
    let repeat = '';
    if (!wrote) for (let index = done.length - 1; index >= 0; index--) {
      if (done[index]!.wrote && done[index]!.path === path) break;
      if (done[index]!.label === label) { repeat = ` (the same as step ${index + 1}; the file has not changed since)`; break; }
    }
    done.push({ label, path, wrote });
    run.push(`${done.length}. ${capped(label, lineChars)}${repeat}${ending}`);
  };
  messages.forEach(message => {
    if (message.role === 'toolResult') {
      // A result whose call is gone (cut by a checkpoint) still says what happened.
      if (!calls.has(message.toolCallId)) step(`${message.toolName} → ${capped(oneLine(resultText(message)), 120)}`, undefined, false, '');
      return;
    }
    if (message.role !== 'assistant') { flush(); output.push(message); return; }
    for (const part of message.content) {
      if (part.type === 'text' && part.text.trim()) run.push(`said: "${capped(oneLine(part.text), lineChars)}"`);
      if (part.type !== 'toolCall') continue;
      const result = results.get(part.id);
      const path = typeof part.arguments.path === 'string' ? part.arguments.path : undefined;
      step(stepLabel(part.name, part.arguments), path, part.name === 'write' || part.name === 'edit',
        full.has(part.id) ? shown(result, chars) : outcome(result));
    }
  });
  flush();
  return output;
}

/** Shows a tiny-window Warp model its earlier steps as a list, not as calls to copy. */
export function registerStepLog(pi: Pick<ExtensionAPI, 'on' | 'getActiveTools' | 'getAllTools'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('context', (event, ctx) => {
    if (ctx.model?.provider !== 'warp') return;
    const configured = model(ctx.model.id);
    if (!configured || !tinyWindow(configured.contextWindow)) return;
    if (!event.messages.some(message => message.role === 'assistant')) return;
    return { messages: stepLog(event.messages, configured.contextWindow, requestChars(pi, ctx)) };
  });
}

/** What a tiny window's request holds besides its messages: the system prompt and the tools as declared. */
export function requestChars(pi: Pick<ExtensionAPI, 'getActiveTools' | 'getAllTools'>, ctx: { getSystemPrompt(): string }): number {
  const active = new Set(pi.getActiveTools());
  const declared = leanTools(pi.getAllTools().filter(tool => active.has(tool.name))
    .map(({ name, description, parameters }) => ({ name, description, parameters: parameters as Record<string, unknown> })));
  return ctx.getSystemPrompt().length + JSON.stringify(declared).length;
}

/** The least a result shown in full is cut to: a sixteenth of the window. */
export const leastResultChars = (contextWindow: number) => Math.floor(contextWindow / 16) * charsPerToken;

/**
 * Characters a request leaves for results shown in full, once a third of the window is set aside for the reply and
 * `fixedChars` and the listed history are counted. When it falls below `leastResultChars`, the window is full.
 */
export function resultRoom(messages: readonly AgentMessage[], contextWindow: number, fixedChars: number): number {
  return (contextWindow - Math.floor(contextWindow / replyShare)) * charsPerToken - fixedChars - listedChars(messages);
}

/** About how many characters a request's history takes as a step list, not counting results shown in full. */
export function listedChars(messages: readonly AgentMessage[]): number {
  return messages.reduce((sum, message) => sum + (message.role === 'assistant' ? message.content.length * stepChars : message.role === 'toolResult' ? 0 : messageChars(message)), 0);
}
