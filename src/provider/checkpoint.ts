import type { AgentMessage } from '@earendil-works/pi-agent-core';
import type { CompactionEntryDraft, ExtensionAPI, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { renderFileView, touchedFiles } from './file-view.js';
import { leanTools } from './lean-prompt.js';
import { pathOutline, stubsLeft, syntaxPhrase, writtenStubs } from './outline.js';
import { lostCallDiagnostic, replayedReasoning, tinyCharsPerToken, tinyWindow } from './small-window.js';
import { warpMark } from './tiny-guard.js';

/**
 * A tiny window holds two or three of the model's turns beside its prompt. The model keeps those turns exactly as it
 * made them, so it sees what it just did and each request begins with the last one. When the next reply would have
 * less than a quarter of the window, Warp writes a checkpoint in their place, itself and at once: the user's requests,
 * the steps taken, the files as they are on disk now, and the next piece of work. No model writes it, so it costs no
 * request and states nothing that is not on disk or in the session (docs/CONTEXT_RECOVERY.md, "Tiny windows").
 */

export interface CheckpointDetails {
  readFiles: string[];
  modifiedFiles: string[];
}

/** The share of a tiny window a reply is always left: a quarter. Below it, a checkpoint is due. */
const floorShare = 4;
/** The share of a tiny window a checkpoint takes at most, and a last exchange that only changed files kept beside it: a fifth each. */
const checkpointShare = 5, keptShare = 5;
/** Characters of the first request a checkpoint keeps, of each later one, and how many later ones. */
const firstRequestChars = 900, laterRequestChars = 300, laterRequests = 3;
/** Characters the steps are always left, and the file view at the least. */
const leastStepsChars = 300, leastViewChars = 400;
/** Tokens a request takes beside its text: Warp's note of the room, and the template around each message. */
const requestSlack = 60;
/**
 * What a checkpoint says when the last step stays after it. The view is read after that step, so without this a model
 * that saw its own edit below a view already holding the edit's functions took the view for stale and read the file.
 * It says the step is done: "Your last step follows as you made it" was once read as a request to make it again.
 */
const keptNote = (view: boolean) => `Below is your last step with its result, as it happened. It is done: it is the last step listed${view ? ', and the file view already includes it' : ''}. Continue from its result.`;

const oneLine = (value: string) => value.replace(/\s+/g, ' ').trim();
const capped = (value: string, chars: number) => value.length > chars ? `${value.slice(0, chars - 1)}…` : value;
const plural = (count: number, word: string) => `${count.toLocaleString('en-US')} ${word}${count === 1 ? '' : 's'}`;
const text = (message: AgentMessage) => !('content' in message) ? '' : typeof message.content === 'string' ? message.content
  : (message.content as readonly { type: string; text?: string }[]).map(part => part.type === 'text' ? part.text ?? '' : '').join('');
const changes = (name: string) => name === 'write' || name === 'edit';

/** What an edit replaced: the function its old text starts, or that text's first line. */
function replaced(oldText: unknown): string {
  const first = typeof oldText === 'string' ? oldText.trim().split('\n')[0]!.trim() : '';
  const named = /^(?:async\s+)?function\s*\*?\s*([\w$]+)|^(?:const|let|var)\s+([\w$]+)\s*=\s*(?:async\s*)?(?:function|\()/.exec(first);
  return named ? named[1] ?? named[2]! : `"${capped(first, 48)}"`;
}

const codeLines = (code: unknown) => typeof code === 'string' ? code.split('\n').length : 0;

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

/** What a tiny window's request holds besides its messages: the system prompt and the tools as declared. */
export function requestChars(pi: Pick<ExtensionAPI, 'getActiveTools' | 'getAllTools'>, ctx: { getSystemPrompt(): string }): number {
  const active = new Set(pi.getActiveTools());
  const declared = leanTools(pi.getAllTools().filter(tool => active.has(tool.name))
    .map(({ name, description, parameters }) => ({ name, description, parameters: parameters as Record<string, unknown> })));
  return ctx.getSystemPrompt().length + JSON.stringify(declared).length;
}

/** Characters of a message as a tiny window's request sends it: its text, its calls, and as much of its reasoning as is sent again. */
export function sentChars(message: AgentMessage, contextWindow: number): number {
  if (message.role === 'compactionSummary') return message.summary.length + 110;
  if (message.role !== 'assistant') return text(message).length;
  const changed = message.content.some(part => part.type === 'toolCall' && changes(part.name));
  return message.content.reduce((sum, part) => sum + (part.type === 'text' ? part.text.length : part.type === 'toolCall' ? part.name.length + JSON.stringify(part.arguments).length
    : part.type === 'thinking' ? replayedReasoning(part.thinking, changed, contextWindow)?.length ?? 0 : 0), 0);
}

/** Tokens the request made of `messages` takes, about, with `fixedChars` of prompt and tools. */
export function requestTokens(messages: readonly AgentMessage[], fixedChars: number, contextWindow: number): number {
  return Math.ceil((fixedChars + messages.reduce((sum, message) => sum + sentChars(message, contextWindow), 0)) / tinyCharsPerToken) + requestSlack;
}

/** Whether the request made of `messages` leaves a reply less than a quarter of the window. */
export function checkpointDue(messages: readonly AgentMessage[], fixedChars: number, contextWindow: number): boolean {
  return contextWindow - requestTokens(messages, fixedChars, contextWindow) < Math.floor(contextWindow / floorShare);
}

/** The requests the user made on the branch, in order. */
function requestsOf(entries: readonly SessionEntry[]): string[] {
  return entries.flatMap(entry => entry.type === 'message' && entry.message.role === 'user' && text(entry.message).trim() ? [text(entry.message).trim()] : []);
}

/** One line per tool call on the branch with how it ended. A call made before with no file changed in between is marked, so a loop shows as one. */
function stepsOf(entries: readonly SessionEntry[]): string[] {
  const results = new Map<string, { isError: boolean; text: string }>();
  for (const entry of entries) if (entry.type === 'message' && entry.message.role === 'toolResult')
    results.set(entry.message.toolCallId, { isError: entry.message.isError, text: text(entry.message) });
  const steps: string[] = [], seen = new Set<string>();
  for (const entry of entries) {
    if (entry.type !== 'message' || entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content) {
      if (part.type !== 'toolCall') continue;
      const label = stepLabel(part.name, part.arguments), result = results.get(part.id);
      const failed = result?.isError ? ` → failed: ${capped(oneLine(result.text.replace(/^\[Tool execution failed\]\s*/, '')), 100)}` : '';
      // An edit Warp applied in part (file-check.ts) says which parts; the call still lists them all.
      const partly = /\[Warp: (applied only [^.]*)\./.exec(result?.text ?? '')?.[1];
      if (changes(part.name) && !result?.isError) { seen.clear(); steps.push(partly ? `${label} → ${partly}` : label); continue; }
      steps.push(`${label}${seen.has(label) ? ' (repeated)' : ''}${failed}`);
      seen.add(label);
    }
  }
  return steps;
}

/**
 * The next piece of work the files on disk show, where Warp can be certain of one: a file that does not parse, or
 * the first STUB line the session wrote and has not filled. Both are quoted in the view, and this says so.
 */
function nextWork(cwd: string, files: readonly string[], written: ReadonlySet<string>): string | undefined {
  const found = files.flatMap(file => { const outlined = pathOutline(cwd, file); return outlined ? [{ file, outlined }] : []; });
  for (const { file, outlined } of found)
    if (outlined.syntax) return `Next: fix in ${file}: ${syntaxPhrase(outlined.syntax)}.${outlined.syntax.text ? ' Its line is quoted above, exact; no read is needed.' : ''}`;
  for (const { file, outlined } of found) {
    const stub = stubsLeft(outlined, written)[0];
    if (stub) return `Next: fill the STUB lines in ${file} with edit, a few per call, starting at line ${stub.line}. A STUB line quoted above is its exact oldText; no read is needed.`;
  }
  return undefined;
}

/**
 * The checkpoint text in at most about `chars`: the requests, the steps (the latest that fit), the file view and the
 * next piece of work. The steps give way first; the requests, the view's stubs and syntax error, and the next work stay.
 */
export function renderCheckpoint(parts: { requests: readonly string[]; steps: readonly string[]; view?: string; next?: string }, chars: number): string {
  const [first, ...later] = parts.requests;
  const requests = first === undefined ? [] : ['## Requests', `- ${capped(first, firstRequestChars)}`,
    ...(later.length > laterRequests ? [`- (${plural(later.length - laterRequests, 'more request')})`] : []),
    ...later.slice(-laterRequests).map(request => `- ${capped(request, laterRequestChars)}`)];
  const rest = [...requests, ...(parts.view ? [parts.view] : []), ...(parts.next ? [parts.next] : [])];
  let room = chars - rest.join('\n').length - '## Steps so far\n'.length, shown = 0;
  while (shown < parts.steps.length) {
    const line = `${parts.steps.length - shown}. ${parts.steps[parts.steps.length - 1 - shown]!}`;
    if (shown >= 3 && line.length + 1 > room) break;
    room -= line.length + 1;
    shown++;
  }
  const from = parts.steps.length - shown;
  const steps = parts.steps.length ? ['## Steps so far', ...(from ? [`(${plural(from, 'earlier step')} not listed)`] : []),
    ...parts.steps.slice(from).map((step, at) => `${from + at + 1}. ${step}`)] : [];
  return [...requests, ...steps, ...(parts.view ? [parts.view] : []), ...(parts.next ? [parts.next] : [])].join('\n');
}

/** The last exchange on the branch: a reply that called tools and every result of it, with nothing after them. */
function lastExchange(entries: readonly SessionEntry[]): { id: string; messages: AgentMessage[] } | undefined {
  let at = entries.length - 1;
  const results: AgentMessage[] = [];
  for (; at >= 0; at--) {
    const entry = entries[at]!;
    if (entry.type !== 'message') continue;
    if (entry.message.role !== 'toolResult') break;
    results.unshift(entry.message);
  }
  const entry = entries[at];
  if (!results.length || entry?.type !== 'message' || entry.message.role !== 'assistant' || entry.message.stopReason !== 'toolUse') return undefined;
  return { id: entry.id, messages: [entry.message, ...results] };
}

/** Whether an exchange only changed files, with nothing said back but Warp's check: the view then holds all of it. */
function onlyChanged([reply, ...results]: readonly AgentMessage[]): boolean {
  return reply?.role === 'assistant' && reply.content.every(part => part.type !== 'toolCall' || changes(part.name))
    && results.every(result => result.role === 'toolResult' && !result.isError && !text(result).includes(warpMark));
}

/**
 * The reply a branch ends on, when the window's limit cut it off: it called no tool, so nothing follows it. `lost` is
 * its output tokens when it was writing a tool call, which is then lost whole (the runtime says so, stream.ts).
 */
export function cutOffReply(entries: readonly SessionEntry[]): { lost?: number } | undefined {
  const last = [...entries].reverse().find(entry => entry.type === 'message');
  if (last?.type !== 'message' || last.message.role !== 'assistant' || last.message.stopReason !== 'length') return undefined;
  const lost = last.message.diagnostics?.find(diagnostic => diagnostic.type === lostCallDiagnostic)?.details?.outputTokens;
  return typeof lost === 'number' ? { lost } : {};
}

/**
 * What a checkpoint says after a reply the limit cut off. The model does not see that reply again, and a lost call is
 * in no step listed, so without this it has no sign the step it meant to take never happened, or why.
 */
const cutOffNote = (lost?: number) => lost === undefined ? 'Your last reply was cut off at the window\'s limit before it finished. Keep this one shorter.'
  : `Your last reply was cut off at the window's limit while writing a tool call of about ${lost.toLocaleString('en-US')} tokens, and the call was lost: nothing of it was written, and it is not among the steps above. Write less in one call: one part now, and the rest left as STUB lines that say what is planned.`;

/**
 * The checkpoint of a branch for a tiny window, read from the session and from disk. With `keep`, the last exchange
 * stays as the model made it when it leaves the reply its quarter; otherwise nothing before the checkpoint stays. An
 * exchange that only changed files stays only within a fifth of the window, since the view holds what it did and the
 * next edit needs the room. One that read, or whose edit Warp answered, stays whatever its size: what it found and the
 * model's reasoning about it are nowhere else. Held to the fifth, a run dropped 15 of its 41 reads at the checkpoint
 * after them, the ones the model had reasoned about for more than 300 characters, and read the same file for 71 turns.
 */
export function buildCheckpoint(cwd: string, entries: readonly SessionEntry[], contextWindow: number, fixedChars: number, keep = true): { summary: string; firstKeptEntryId: string | null; details: CheckpointDetails } {
  const chars = Math.floor(contextWindow / checkpointShare * tinyCharsPerToken);
  const files = touchedFiles(entries), requests = requestsOf(entries), steps = stepsOf(entries), written = writtenStubs(entries);
  const cut = cutOffReply(entries);
  const next = [nextWork(cwd, files, written), ...(cut ? [cutOffNote(cut.lost)] : [])].filter(Boolean).join('\n') || undefined;
  const taken = renderCheckpoint({ requests, steps: [], ...(next ? { next } : {}) }, chars).length;
  const view = renderFileView(cwd, files, Math.max(leastViewChars, chars - taken - leastStepsChars), written);
  const render = (after?: string) => renderCheckpoint({ requests, steps, ...(view ? { view } : {}), ...(next || after ? { next: [next, after].filter(Boolean).join('\n') } : {}) }, chars);
  const exchange = keep ? lastExchange(entries) : undefined, kept = exchange ? render(keptNote(view !== undefined)) : undefined;
  const fits = exchange && kept !== undefined && (!onlyChanged(exchange.messages) || requestTokens(exchange.messages, 0, contextWindow) <= Math.floor(contextWindow / keptShare))
    && !checkpointDue([{ role: 'compactionSummary', summary: kept, tokensBefore: 0, timestamp: 0 }, ...exchange.messages], fixedChars, contextWindow);
  const summary = fits ? kept : render();
  const read = new Set<string>();
  for (const entry of entries) {
    if (entry.type === 'compaction') for (const file of (entry.details as { readFiles?: unknown } | undefined)?.readFiles as unknown[] ?? []) if (typeof file === 'string') read.add(file);
    if (entry.type === 'message' && entry.message.role === 'assistant') for (const part of entry.message.content)
      if (part.type === 'toolCall' && part.name === 'read' && typeof part.arguments.path === 'string') read.add(part.arguments.path);
  }
  return { summary, firstKeptEntryId: fits ? exchange.id : null, details: { readFiles: [...read], modifiedFiles: files } };
}

/** Writes a tiny-window Warp model's checkpoint at the end of the turn after which a reply would lack its room. */
export function registerCheckpoint(pi: Pick<ExtensionAPI, 'on' | 'getActiveTools' | 'getAllTools'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('turn_end', (event, ctx) => {
    // A turn that called no tool is the run's answer: it stays, for the user and for the completion gate.
    if (ctx.model?.provider !== 'warp' || !event.toolResults.length) return;
    const configured = model(ctx.model.id);
    if (!configured || !tinyWindow(configured.contextWindow)) return;
    const fixedChars = requestChars(pi, ctx);
    if (!checkpointDue(event.context.contextMessages, fixedChars, configured.contextWindow)) return;
    const { summary, firstKeptEntryId, details } = buildCheckpoint(ctx.cwd, ctx.sessionManager.getBranch(), configured.contextWindow, fixedChars);
    const draft: CompactionEntryDraft = { type: 'compaction', summary, firstKeptEntryId, details };
    return { entries: [...event.entries, draft] };
  });
}
