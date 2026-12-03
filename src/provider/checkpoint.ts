import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { AgentMessage } from '@earendil-works/pi-agent-core';
import type { CompactionEntryDraft, ExtensionAPI, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { readOnlyFiles, renderFileView, touchedFiles } from './file-view.js';
import { leanTools } from './lean-prompt.js';
import { capped, pathOutline, stubsLeft, syntaxPhrase, writtenStubs } from './outline.js';
import { calibratedCharsPerToken, lostCallDiagnostic, replayedReasoning, tinyCharsPerToken, tinyWindow } from './small-window.js';
import { actualReadRange, readMatchesDisk, shellReadRanges, warpMark } from './tiny-guard.js';

/**
 * A tiny window holds two or three of the model's turns beside its prompt. The model keeps those turns exactly as it
 * made them, so it sees what it just did and each request begins with the last one. When the next reply would have
 * less than a quarter of the window, Warp writes a checkpoint in their place, itself and at once: the user's requests,
 * the latest steps taken (capped so old reads do not bloat the checkpoint, with true clamped read ranges and merged
 * disk-verified read coverage), the compact diagnostic output of the active command/failure when relevant, the files as
 * they are on disk now (modified first, read-only in remaining room), and the next piece of work. No model writes it,
 * so it costs no request and states nothing that is not on disk or in the session (docs/CONTEXT_RECOVERY.md,
 * "Tiny windows").
 */

export interface CheckpointDetails {
  readFiles: string[];
  modifiedFiles: string[];
}

/** The share of a tiny window a reply is always left: a quarter. Below it, a checkpoint is due. */
const floorShare = 4;
/** The share of a tiny window a checkpoint takes at most, and a last exchange that only changed files kept beside it: a fifth each. */
const checkpointShare = 5, keptShare = 5;
/** Maximum trailing investigation exchanges kept across a checkpoint, and maximum step lines listed in `## Steps so far`. */
const maxKeptExchanges = 3, maxListedSteps = 8;
/** Characters of the first request a checkpoint keeps, of each later one, and how many later ones. */
const firstRequestChars = 900, laterRequestChars = 300, laterRequests = 3;
/** Characters the steps are always left, the file view at the least, and the verbatim excerpt of the active command. */
const leastStepsChars = 300, leastViewChars = 400, lastCommandChars = 700;
/** Minimum room required when keeping 2 or 3 trailing exchanges so post-compaction turns do not immediately re-compact. */
const twoExchangeRoom = (contextWindow: number) => Math.floor(contextWindow * 3 / 8);
const threeExchangeRoom = (contextWindow: number) => Math.floor(contextWindow * 7 / 16);
/** Tokens a request takes beside its text: Warp's note of the room, and the template around each message. */
const requestSlack = 60;
/** Characters Pi puts around a checkpoint's summary when it sends it. */
const summaryFrameChars = 110;
/**
 * What a checkpoint says when recent steps stay after it. The view is read after those steps, so without this a model
 * that saw its own edit below a view already holding the edit's functions took the view for stale and read the file.
 * It says the step is done: "Your last step follows as you made it" was once read as a request to make it again.
 */
const keptNote = (view: boolean, count = 1) => count === 1
  ? `Below is your last step with its result, as it happened. It is done: it is the last step listed${view ? ', and the file view already includes it' : ''}. Continue from its result.`
  : `Below are your last ${count} steps with their results, as they happened. They are done: they are the last steps listed${view ? ', and the file view already includes them' : ''}. Continue from their results.`;

const oneLine = (value: string) => value.replace(/\s+/g, ' ').trim();
const plural = (count: number, word: string) => `${count.toLocaleString('en-US')} ${word}${count === 1 ? '' : 's'}`;
const text = (message: AgentMessage) => !('content' in message) ? '' : typeof message.content === 'string' ? message.content
  : (message.content as readonly { type: string; text?: string }[]).map(part => part.type === 'text' ? part.text ?? '' : '').join('');
const changes = (name: string) => name === 'write' || name === 'edit';
const isShell = (name: string) => name === 'bash' || name === 'powershell';
const readOnlyTools = new Set(['read', 'grep', 'find', 'ls']);

/** What an edit replaced: the first line of its old text, quoted, in any language. */
const replaced = (oldText: unknown) => `"${capped(typeof oldText === 'string' ? oldText.trim().split('\n')[0]!.trim() : '', 48)}"`;

const codeLines = (code: unknown) => typeof code === 'string' ? code.split('\n').length : 0;

/** One tool call in a line: the tool and what it acted on (using actual returned read range when available). */
export function stepLabel(name: string, args: Record<string, unknown>, resultText?: string): string {
  const path = typeof args.path === 'string' ? args.path : typeof args.file_path === 'string' ? args.file_path : undefined;
  if (name === 'write' && path) return `write ${path}: ${plural(codeLines(args.content), 'line')}`;
  if (name === 'edit' && path) {
    const edits = Array.isArray(args.edits) ? args.edits as Record<string, unknown>[] : [args];
    const added = edits.reduce((sum, edit) => sum + codeLines(edit.newText), 0);
    return `edit ${path}: replaced ${edits.map(edit => replaced(edit.oldText)).join(', ')} (${plural(added, 'line')} now)`;
  }
  if (name === 'read' && path) {
    const range = actualReadRange(args, resultText);
    if (range) return `read ${path} lines ${range.from}–${range.to}`;
    const from = typeof args.offset === 'number' ? args.offset : undefined;
    return `read ${path}${from ? ` from line ${from}` : ''}`;
  }
  const target = typeof args.command === 'string' ? args.command : typeof args.pattern === 'string' ? `${args.pattern}${path ? ` in ${path}` : ''}` : path ?? JSON.stringify(args);
  return `${name} ${capped(oneLine(target), 72)}`;
}

/** Tool call IDs whose results were Warp guard refusals (reasoning on those turns is not replayed; messages.ts). */
function refusedCallIds(messages: readonly AgentMessage[]): Set<string> {
  const ids = new Set<string>();
  for (const message of messages) {
    if (message.role === 'toolResult' && message.isError && text(message).startsWith(warpMark)) ids.add(message.toolCallId);
  }
  return ids;
}

/** What a tiny window's request holds besides its messages: the system prompt and the tools as declared. */
export function requestChars(pi: Pick<ExtensionAPI, 'getActiveTools' | 'getAllTools'>, ctx: { getSystemPrompt(): string }): number {
  const active = new Set(pi.getActiveTools());
  const declared = leanTools(pi.getAllTools().filter(tool => active.has(tool.name))
    .map(({ name, description, parameters }) => ({ name, description, parameters: parameters as Record<string, unknown> })));
  return ctx.getSystemPrompt().length + JSON.stringify(declared).length;
}

/** Characters of a message as a tiny window's request sends it: its text, its calls, and as much of its reasoning as is sent again. */
function sentChars(message: AgentMessage, contextWindow: number, refused?: ReadonlySet<string>): number {
  if (message.role === 'compactionSummary') return message.summary.length + summaryFrameChars;
  if (message.role !== 'assistant') return text(message).length;
  const callIds = message.content.flatMap(part => part.type === 'toolCall' ? [part.id] : []);
  const onlyRefused = refused !== undefined && callIds.length > 0 && callIds.every(id => refused.has(id));
  const changed = message.content.some(part => part.type === 'toolCall' && changes(part.name));
  return message.content.reduce((sum, part) => sum + (part.type === 'text' ? part.text.length : part.type === 'toolCall' ? part.name.length + JSON.stringify(part.arguments).length
    : part.type === 'thinking' ? (onlyRefused ? 0 : replayedReasoning(part.thinking, changed, contextWindow)?.length ?? 0) : 0), 0);
}

/** Calibrated chars/token for `messages` using the latest measured Warp usage, or `tinyCharsPerToken` when unavailable. */
export function effectiveCharsPerToken(messages: readonly AgentMessage[], fixedChars: number, contextWindow: number): number {
  const refused = refusedCallIds(messages);
  return calibratedCharsPerToken(messages, fixedChars, requestSlack, message => sentChars(message, contextWindow, refused));
}

/** Tokens the request made of `messages` takes, about, with `fixedChars` of prompt and tools. */
export function requestTokens(messages: readonly AgentMessage[], fixedChars: number, contextWindow: number, ratio?: number): number {
  const refused = refusedCallIds(messages);
  const perToken = ratio ?? calibratedCharsPerToken(messages, fixedChars, requestSlack, message => sentChars(message, contextWindow, refused));
  return Math.ceil((fixedChars + messages.reduce((sum, message) => sum + sentChars(message, contextWindow, refused), 0)) / perToken) + requestSlack;
}

/** Whether the request made of `messages` leaves a reply less than a quarter of the window. */
export function checkpointDue(messages: readonly AgentMessage[], fixedChars: number, contextWindow: number, ratio?: number): boolean {
  return contextWindow - requestTokens(messages, fixedChars, contextWindow, ratio) < Math.floor(contextWindow / floorShare);
}

/** The requests the user made on the branch, in order. */
function requestsOf(entries: readonly SessionEntry[]): string[] {
  return entries.flatMap(entry => entry.type === 'message' && entry.message.role === 'user' && text(entry.message).trim() ? [text(entry.message).trim()] : []);
}

/** Builds a lookup map of toolCallId -> result for all toolResult entries on the branch. */
function toolResultsMap(entries: readonly SessionEntry[]): Map<string, { isError: boolean; text: string }> {
  const results = new Map<string, { isError: boolean; text: string }>();
  for (const entry of entries) if (entry.type === 'message' && entry.message.role === 'toolResult')
    results.set(entry.message.toolCallId, { isError: entry.message.isError, text: text(entry.message) });
  return results;
}

/** One line per tool call on the branch with how it ended. A call made before with no file changed in between is marked, so a loop shows as one. */
function stepsOf(entries: readonly SessionEntry[], results: ReadonlyMap<string, { isError: boolean; text: string }>): string[] {
  const steps: string[] = [], seen = new Set<string>();
  for (const entry of entries) {
    if (entry.type !== 'message' || entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content) {
      if (part.type !== 'toolCall') continue;
      const result = results.get(part.id);
      const label = stepLabel(part.name, part.arguments, result && !result.isError ? result.text : undefined);
      const deferred = result?.isError && result.text.includes("this step's reads already fill");
      const failed = deferred ? ' → deferred to next step'
        : result?.isError ? ` → failed: ${capped(oneLine(result.text.replace(/^\[Tool execution failed\]\s*/, '')), 100)}` : '';
      // An edit Warp applied in part (file-check.ts) says which parts; the call still lists them all.
      const partly = /\[Warp: (applied only [^.]*)\./.exec(result?.text ?? '')?.[1];
      if (changes(part.name) && !result?.isError) { seen.clear(); steps.push(partly ? `${label} → ${partly}` : label); continue; }
      steps.push(`${label}${seen.has(label) ? ' (repeated)' : ''}${failed}`);
      seen.add(label);
    }
  }
  return steps;
}

/** Merges overlapping or adjacent 1-based line intervals `[from, to]`. */
function mergeIntervals(intervals: readonly { from: number; to: number }[]): { from: number; to: number }[] {
  const sorted = [...intervals].sort((a, b) => a.from - b.from || a.to - b.to);
  const merged: { from: number; to: number }[] = [];
  for (const next of sorted) {
    const prev = merged.at(-1);
    if (prev && next.from <= prev.to + 1) prev.to = Math.max(prev.to, next.to);
    else merged.push({ ...next });
  }
  return merged;
}

/**
 * Merged line ranges of each file read two or more times since the last user message or change to that file. Ignores
 * edits to unrelated files, and when `cwd` is provided verifies reads prior to shell commands against disk verbatim
 * via `readMatchesDisk` (matching `tiny-guard.ts`).
 */
export function readCoverage(entries: readonly SessionEntry[], results: ReadonlyMap<string, { isError: boolean; text: string }> = toolResultsMap(entries), cwd?: string): string | undefined {
  const byFile = new Map<string, { name: string; ranges: { from: number; to: number }[] }>();
  const closed = new Set<string>();
  const diskCache = new Map<string, string[] | undefined>();
  const norm = (value: string) => value.replaceAll('\\', '/').replace(/^\.\//, '');
  const diskLinesOf = (file: string): string[] | undefined => {
    if (!cwd) return undefined;
    const key = norm(file);
    if (diskCache.has(key)) return diskCache.get(key);
    let lines: string[] | undefined;
    try {
      lines = readFileSync(resolve(cwd, file), 'utf8').replaceAll('\r', '').split('\n');
      if (lines.at(-1) === '') lines.pop();
    } catch { lines = undefined; }
    diskCache.set(key, lines);
    return lines;
  };
  let sawShell = false;
  walk: for (let at = entries.length - 1; at >= 0; at--) {
    const entry = entries[at]!;
    if (entry.type !== 'message' || entry.message.role === 'toolResult') continue;
    if (entry.message.role !== 'assistant') break;
    for (const part of [...entry.message.content].reverse()) {
      if (part.type !== 'toolCall') continue;
      const result = results.get(part.id);
      if (!result) continue;
      const notRun = result.isError && result.text.startsWith(warpMark);
      const target = typeof part.arguments.path === 'string' ? part.arguments.path : typeof part.arguments.file_path === 'string' ? part.arguments.file_path : undefined;
      const key = target ? norm(target) : '';
      if (part.name === 'read') {
        if (result.isError || !target || closed.has(key)) continue;
        const range = actualReadRange(part.arguments, result.text);
        if (!range) continue;
        if (sawShell) {
          const disk = diskLinesOf(target);
          if (!disk || !readMatchesDisk(disk, range, result.text)) { closed.add(key); continue; }
        }
        const slot = byFile.get(key) ?? { name: target, ranges: [] };
        slot.ranges.push(range);
        byFile.set(key, slot);
      } else if (!notRun) {
        if (changes(part.name)) {
          if (!result.isError && key) closed.add(key);
        } else if (isShell(part.name)) {
          const sedRanges = !result.isError && typeof part.arguments.command === 'string' ? shellReadRanges(part.arguments.command) : [];
          if (sedRanges.length) {
            for (const sr of sedRanges) {
              const sk = norm(sr.path);
              if (closed.has(sk)) continue;
              const disk = diskLinesOf(sr.path);
              const end = disk ? Math.min(sr.to, disk.length) : sr.to;
              if (end < sr.from) continue;
              if (sawShell && (sedRanges.length !== 1 || !disk || result.text.includes(warpMark) || !readMatchesDisk(disk, { from: sr.from, to: end }, result.text))) {
                closed.add(sk);
                continue;
              }
              const slot = byFile.get(sk) ?? { name: sr.path, ranges: [] };
              slot.ranges.push({ from: sr.from, to: end });
              byFile.set(sk, slot);
            }
          } else {
            if (!cwd) break walk;
            sawShell = true;
          }
        } else if (!readOnlyTools.has(part.name)) {
          break walk;
        }
      }
    }
  }
  const parts: string[] = [];
  for (const { name, ranges } of byFile.values()) {
    if (ranges.length < 2) continue;
    const merged = mergeIntervals(ranges).map(r => r.from === r.to ? `${r.from}` : `${r.from}–${r.to}`).join(', ');
    parts.push(`${name} lines ${merged}`);
  }
  return parts.length ? `Already read since last change: ${parts.join('; ')}.` : undefined;
}

/** Cuts command output biased 25%/75% toward its tail, where test runners and compilers put failures and tracebacks. */
function tailBiasedOutput(output: string, chars: number): string {
  if (output.length <= chars) return output;
  const headCap = Math.max(60, Math.floor(chars * 0.25));
  const tailCap = Math.max(120, chars - headCap - 16);
  const headSlice = output.slice(0, headCap);
  const headBreak = headSlice.lastIndexOf('\n');
  const head = (headBreak > 20 ? headSlice.slice(0, headBreak) : headSlice).trimEnd();
  const tailSlice = output.slice(output.length - tailCap);
  const tailBreak = tailSlice.indexOf('\n');
  const tail = (tailBreak >= 0 && tailBreak < tailCap / 2 ? tailSlice.slice(tailBreak + 1) : tailSlice).trimStart();
  return `${head}\n[… omitted …]\n${tail}`;
}

const decorativeLine = /^\s*[~^=\-*_─═]{4,}\s*$/;
const warpOmitLine = /^\[Warp: .*left out here;.*\]$/;
const frameLine = /(?:File "[^"]+", line \d+|\bat\s+\S+:\d+)/;
const diagnosticLine = /(?:^(?:ERROR|FAIL|FAILED|Traceback|panic:|error\[|✗|×)\b|\b(?:AssertionError|Exception|[A-Z][A-Za-z]*Error):|\bFile "[^"]+", line \d+|\bat\s+\S+:\d+|\bRan \d+ tests?\b|\bFAILED \(|\bCommand exited with code [1-9])/;

function stripCwd(value: string, cwd?: string): string {
  if (!cwd) return value;
  const fwd = `${cwd.replaceAll('\\', '/').replace(/\/+$/, '')}/`;
  const bwd = `${cwd.replaceAll('/', '\\').replace(/\\+$/, '')}\\`;
  const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return value.replace(new RegExp(`${esc(fwd)}|${esc(bwd)}`, 'gi'), '');
}

/**
 * Compacts command output verbatim into at most `chars`: strips purely decorative underline/separator lines and
 * repeated `cwd` path prefixes, then keeps diagnostic/failure lines (plus key caller/throw context lines) when the
 * output exceeds `chars` and contains errors, falling back to `tailBiasedOutput` for non-error output.
 */
export function compactCommandOutput(output: string, chars: number, cwd?: string): string {
  const rawLines = stripCwd(output.replaceAll('\r', ''), cwd).split('\n')
    .map(line => line.trimEnd())
    .filter(line => line.trim() && !decorativeLine.test(line) && !warpOmitLine.test(line.trim()));
  const cleaned = rawLines.join('\n');
  if (cleaned.length <= chars) return cleaned;

  const diagIdx: number[] = [];
  for (let i = 0; i < rawLines.length; i++) if (diagnosticLine.test(rawLines[i]!.trim())) diagIdx.push(i);
  if (!diagIdx.length) return tailBiasedOutput(cleaned, chars);

  const joinIdx = (indices: readonly number[]) => indices.map(i => rawLines[i]!).join('\n');
  const withContext = new Set<number>(diagIdx);
  for (const i of diagIdx) {
    if (frameLine.test(rawLines[i]!) && i + 1 < rawLines.length && !withContext.has(i + 1)) withContext.add(i + 1);
  }
  const full = joinIdx([...withContext].sort((a, b) => a - b));
  if (full.length <= chars) return full;

  const frameIndices = diagIdx.filter(i => frameLine.test(rawLines[i]!));
  const keyContext = new Set<number>(diagIdx);
  for (const i of [frameIndices[0], frameIndices.at(-1)]) {
    if (i !== undefined && i + 1 < rawLines.length) keyContext.add(i + 1);
  }
  const trimmedContext = joinIdx([...keyContext].sort((a, b) => a - b));
  if (trimmedContext.length <= chars) return trimmedContext;

  const coreOnly = joinIdx(diagIdx);
  if (coreOnly.length <= chars) return coreOnly;

  const kept = diagIdx.filter((i, pos) => !frameLine.test(rawLines[i]!) || pos === 0 || pos === diagIdx.length - 1 || i === frameIndices[0] || i === frameIndices.at(-1));
  const compact = joinIdx(kept);
  return compact.length <= chars ? compact : tailBiasedOutput(compact, chars);
}

/**
 * Compact verbatim note of the active shell command since the last user message (skipped when that command's exchange
 * is already kept verbatim after the checkpoint). Prefers an unfixed failing command (`isError: true`, no edit since)
 * over later passing lookup commands (such as `grep`), preserves multi-failure diagnostics verbatim within `maxChars`,
 * and reminds the model to re-run a failing command once it has edited a file.
 */
export function lastCommandNote(entries: readonly SessionEntry[], keptIds: ReadonlySet<string>, results: ReadonlyMap<string, { isError: boolean; text: string }> = toolResultsMap(entries), maxChars = lastCommandChars, cwd?: string): string | undefined {
  let start = 0;
  for (let at = entries.length - 1; at >= 0; at--) {
    const entry = entries[at]!;
    if (entry.type === 'message' && entry.message.role === 'user') { start = at + 1; break; }
  }
  let stepNum = 0;
  // Count earlier tool calls before `start` so step numbers match `## Steps so far`.
  for (let at = 0; at < start; at++) {
    const entry = entries[at]!;
    if (entry.type === 'message' && entry.message.role === 'assistant')
      for (const part of entry.message.content) if (part.type === 'toolCall') stepNum++;
  }
  type Cmd = { entryId: string; step: number; command: string; isError: boolean; output: string; editedAfter: boolean };
  let last: Cmd | undefined, lastFailed: Cmd | undefined;
  for (let at = start; at < entries.length; at++) {
    const entry = entries[at]!;
    if (entry.type !== 'message' || entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content) {
      if (part.type !== 'toolCall') continue;
      stepNum++;
      const result = results.get(part.id);
      if (!result) continue;
      const notRun = result.isError && result.text.startsWith(warpMark);
      if (isShell(part.name) && !notRun) {
        const command = typeof part.arguments.command === 'string' ? capped(oneLine(part.arguments.command), 72) : part.name;
        const cleaned = result.text.replace(/^\[Tool execution failed\]\s*/, '').trim();
        const cmd: Cmd = { entryId: entry.id, step: stepNum, command, isError: result.isError, output: cleaned === '(no output)' ? '' : cleaned, editedAfter: false };
        last = cmd;
        if (cmd.isError) lastFailed = cmd;
        else if (lastFailed && (lastFailed.editedAfter || lastFailed.command === cmd.command)) lastFailed = undefined;
      } else if (changes(part.name) && !result.isError) {
        if (last) last.editedAfter = true;
        if (lastFailed) lastFailed.editedAfter = true;
      }
    }
  }
  const chosen = lastFailed && !lastFailed.editedAfter ? lastFailed : last;
  if (!chosen || keptIds.has(chosen.entryId)) return undefined;
  if (chosen.editedAfter) {
    return chosen.isError ? `Note: step ${chosen.step} (${chosen.command}) failed before your later edit; re-run it to verify.` : undefined;
  }
  if (!chosen.isError && !chosen.output) return undefined;
  const header = `Last command (step ${chosen.step}${chosen.isError ? ', failed' : ''}): ${chosen.command}`;
  return chosen.output ? `${header}\n${compactCommandOutput(chosen.output, maxChars, cwd)}` : header;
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
    if (stub) return `Next: fill the STUB lines in ${file} with edit, a few per call, starting at line ${stub.line}. A STUB line quoted above is its exact oldText; check earlier helpers first if you need their exact fields or return values.`;
  }
  return undefined;
}

/**
 * The checkpoint text in at most about `chars`: the requests, the steps (the latest that fit, plus merged read
 * coverage), the compact latest command note, the file view and the next piece of work. The steps give way first;
 * the requests, the view's stubs and syntax error, and the next work stay.
 */
export function renderCheckpoint(parts: { requests: readonly string[]; steps: readonly string[]; coverage?: string; command?: string; view?: string; next?: string }, chars: number): string {
  const [first, ...later] = parts.requests;
  const requests = first === undefined ? [] : ['## Requests', `- ${capped(first, firstRequestChars)}`,
    ...(later.length > laterRequests ? [`- (${plural(later.length - laterRequests, 'more request')})`] : []),
    ...later.slice(-laterRequests).map(request => `- ${capped(request, laterRequestChars)}`)];
  const extras = [...(parts.coverage ? [parts.coverage] : []), ...(parts.command ? [parts.command] : []), ...(parts.view ? [parts.view] : []), ...(parts.next ? [parts.next] : [])];
  const overhead = [...requests, ...extras].join('\n').length + '## Steps so far\n'.length;
  let room = chars - overhead, shown = 0;
  const limit = Math.min(parts.steps.length, maxListedSteps);
  while (shown < limit) {
    const line = `${parts.steps.length - shown}. ${parts.steps[parts.steps.length - 1 - shown]!}`;
    if (shown >= 3 && line.length + 1 > room) break;
    room -= line.length + 1;
    shown++;
  }
  const from = parts.steps.length - shown;
  const listed = parts.steps.slice(from).map((step, at) => {
    const prefix = `${from + at + 1}. `;
    // When even the mandatory latest three steps exceed `chars`, cap each step line so the checkpoint stays bounded.
    return room < 0 && step.length > 72 ? `${prefix}${capped(step, 72)}` : `${prefix}${step}`;
  });
  const steps = parts.steps.length ? ['## Steps so far', ...(from ? [`(${plural(from, 'earlier step')} not listed)`] : []), ...listed] : [];
  return [...requests, ...steps, ...extras].join('\n');
}

interface Exchange { id: string; messages: AgentMessage[] }

/** Whether an exchange only changed files, with nothing said back but Warp's check: the view then holds all of it. */
function onlyChanged([reply, ...results]: readonly AgentMessage[]): boolean {
  return reply?.role === 'assistant' && reply.content.every(part => part.type !== 'toolCall' || changes(part.name))
    && results.every(result => result.role === 'toolResult' && !result.isError && !text(result).includes(warpMark));
}

/** Whether an exchange contains a tiny-guard refusal that refers to earlier reads or calls above it. */
function isGuardRefusal(messages: readonly AgentMessage[]): boolean {
  return messages.some(message => message.role === 'toolResult' && message.isError
    && (text(message).includes('are already above') || text(message).includes('not run. This same call') || text(message).includes('were already read')));
}

/**
 * Consecutive trailing tool exchanges on the branch, chronological (oldest first), stopping at a user message,
 * compaction, gate message, or non-tool reply. When the newest exchange only changed files, only that one is kept
 * (the view already holds disk state); during investigation (reads, searches, failed edits), up to `maxKeptExchanges`
 * non-change exchanges are collected so cross-section context survives a checkpoint together.
 */
function trailingExchanges(entries: readonly SessionEntry[], max = maxKeptExchanges): Exchange[] {
  const found: Exchange[] = [];
  let at = entries.length - 1;
  while (at >= 0 && found.length < max) {
    const results: AgentMessage[] = [];
    for (; at >= 0; at--) {
      const entry = entries[at]!;
      if (entry.type === 'compaction' || entry.type === 'custom_message') return found;
      if (entry.type !== 'message') continue;
      if (entry.message.role !== 'toolResult') break;
      results.unshift(entry.message);
    }
    const entry = entries[at];
    if (!results.length || entry?.type !== 'message' || entry.message.role !== 'assistant' || entry.message.stopReason !== 'toolUse') break;
    const exchange: Exchange = { id: entry.id, messages: [entry.message, ...results] };
    if (found.length === 0) {
      found.unshift(exchange);
      if (onlyChanged(exchange.messages)) break;
    } else {
      if (onlyChanged(exchange.messages)) break;
      // Never carry chains of consecutive guard refusals across checkpoints: keep at most one trailing refusal paired
      // with the single non-refusal exchange it refers to (a chain of refusals drops cleanly to a fresh checkpoint).
      if (isGuardRefusal(exchange.messages)) break;
      found.unshift(exchange);
      if (isGuardRefusal(found.at(-1)!.messages)) break;
    }
    at--;
  }
  return found;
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
 * The checkpoint of a branch for a tiny window (or an escalated small-window cut-off), read from the session and from
 * disk. Given `fixedChars`, the size of the request's prompt and tools, recent exchanges stay as the model made them
 * when they leave enough headroom for subsequent turns: a pure file-change exchange stays only within a fifth of the
 * window (the view holds what it did), while up to `maxKeptExchanges` investigation exchanges (reads, commands, failed
 * edits) stay together (3 exchanges require 7/16 of the window, 2 exchanges require 3/8 so the next read does not
 * immediately re-compact, and a single exchange — or a guard refusal paired with its referent — requires at least a
 * quarter). A guard refusal is never kept alone without the exchange it refers to.
 */
export function buildCheckpoint(cwd: string, entries: readonly SessionEntry[], contextWindow: number, fixedChars?: number, ratio = tinyCharsPerToken): { summary: string; firstKeptEntryId: string | null; details: CheckpointDetails } {
  const chars = Math.floor(contextWindow / checkpointShare * tinyCharsPerToken);
  const results = toolResultsMap(entries);
  const files = touchedFiles(entries), alsoRead = readOnlyFiles(entries, files);
  const requests = requestsOf(entries), steps = stepsOf(entries, results), written = writtenStubs(entries);
  const coverage = readCoverage(entries, results, cwd);
  const cut = cutOffReply(entries);
  const next = [nextWork(cwd, files, written), ...(cut ? [cutOffNote(cut.lost)] : [])].filter(Boolean).join('\n') || undefined;
  const noteAllowance = fixedChars === undefined ? 0 : keptNote(true, 2).length + 1;
  const renderWith = (keptIds: ReadonlySet<string>, after?: string) => {
    const command = lastCommandNote(entries, keptIds, results, next?.includes('STUB') ? Math.floor(lastCommandChars / 2) : lastCommandChars, cwd);
    const taken = renderCheckpoint({ requests, steps: [], ...(coverage ? { coverage } : {}), ...(command ? { command } : {}), ...(next ? { next } : {}) }, chars).length + noteAllowance;
    const view = renderFileView(cwd, files, Math.max(leastViewChars, chars - taken - leastStepsChars), written, alsoRead);
    const note = after ? keptNote(view !== undefined, Number(after)) : undefined;
    return renderCheckpoint({ requests, steps, ...(coverage ? { coverage } : {}), ...(command ? { command } : {}), ...(view ? { view } : {}), ...(next || note ? { next: [next, note].filter(Boolean).join('\n') } : {}) }, chars);
  };

  let chosen: { id: string; summary: string } | undefined;
  if (fixedChars !== undefined) {
    const exchanges = trailingExchanges(entries);
    for (let start = 0; start < exchanges.length; start++) {
      const suffix = exchanges.slice(start);
      const msgs = suffix.flatMap(ex => ex.messages);
      // Never orphan a tiny-guard refusal ("lines X-Y are already above" / "already read") by dropping what it refers to.
      if (suffix.length === 1 && isGuardRefusal(suffix[0]!.messages)) continue;
      if (suffix.length === 1 && onlyChanged(msgs) && requestTokens(msgs, 0, contextWindow, ratio) > Math.floor(contextWindow / keptShare)) continue;
      const keptIds = new Set(suffix.map(ex => ex.id));
      const kept = renderWith(keptIds, String(suffix.length));
      const tokens = requestTokens([{ role: 'compactionSummary', summary: kept, tokensBefore: 0, timestamp: 0 }, ...msgs], fixedChars, contextWindow, ratio);
      const minRoom = suffix.length >= 3
        ? threeExchangeRoom(contextWindow)
        : suffix.length === 2 && !isGuardRefusal(suffix.at(-1)!.messages)
          ? twoExchangeRoom(contextWindow)
          : Math.floor(contextWindow / floorShare);
      if (contextWindow - tokens >= minRoom) {
        chosen = { id: suffix[0]!.id, summary: kept };
        break;
      }
    }
  }

  const summary = chosen ? chosen.summary : renderWith(new Set());
  const read = new Set<string>();
  for (const entry of entries) {
    if (entry.type === 'compaction') for (const file of (entry.details as { readFiles?: unknown } | undefined)?.readFiles as unknown[] ?? []) if (typeof file === 'string') read.add(file);
    if (entry.type === 'message' && entry.message.role === 'assistant') for (const part of entry.message.content)
      if (part.type === 'toolCall' && part.name === 'read' && typeof part.arguments.path === 'string') read.add(part.arguments.path);
  }
  return { summary, firstKeptEntryId: chosen ? chosen.id : null, details: { readFiles: [...read], modifiedFiles: files } };
}

/** Writes a tiny-window Warp model's checkpoint at the end of the turn after which a reply would lack its room. */
export function registerCheckpoint(pi: Pick<ExtensionAPI, 'on' | 'getActiveTools' | 'getAllTools'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('turn_end', (event, ctx) => {
    // A turn that called no tool is the run's answer: it stays, for the user and for the completion gate.
    if (ctx.model?.provider !== 'warp' || !event.toolResults.length) return;
    const configured = model(ctx.model.id);
    if (!configured || !tinyWindow(configured.contextWindow)) return;
    const fixedChars = requestChars(pi, ctx);
    const ratio = effectiveCharsPerToken(event.context.contextMessages, fixedChars, configured.contextWindow);
    if (!checkpointDue(event.context.contextMessages, fixedChars, configured.contextWindow, ratio)) return;
    const { summary, firstKeptEntryId, details } = buildCheckpoint(ctx.cwd, ctx.sessionManager.getBranch(), configured.contextWindow, fixedChars, ratio);
    const draft: CompactionEntryDraft = { type: 'compaction', summary, firstKeptEntryId, details };
    return { entries: [...event.entries, draft] };
  });
}
