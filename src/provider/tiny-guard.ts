import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { ExtensionAPI, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { writtenTexts } from './outline.js';
import { smallWindowEscalated, tinyCharsPerToken } from './small-window.js';

/**
 * Everything a tiny window's history holds stays in it as it was made until the next checkpoint (checkpoint.ts), so
 * what enters it is bounded when it is made. Reads and passing tool output share an eighth of the window per turn (so
 * inspections fit in view together between checkpoints with KV-cache reuse); failing command output keeps a sixth,
 * keeping its first and last whole lines. A read whose exact lines are already in the request is refused once, and a
 * read where at least 80% of its lines have already been read twice on the unchanged file (even across shell calls or
 * shifted offset/limit) is refused once. In 16K–32K windows these guards stay dormant until an output/truncation
 * issue triggers escalation (docs/DESIGN.md).
 */

/** What Warp's own notes start with; never code for the model to write. */
export const warpMark = '[Warp:';
const warpNote = /^\s*\[Warp(?::| check of | file view)/;
/** The share of a window failing command output of one turn may take: a sixth. */
const turnShare = 6;
/** The share of a window reads and passing tool output of one turn may take: an eighth. */
const readShare = 8;
/** Characters below which what is left of a turn's share is not worth a read. */
const leastRead = 200;
/** Lines from which a read of lines already in the request (or already covered twice) is refused. */
const repeatLines = 3;
/** Runs of one call (or high-overlap coverage of a read range) with nothing changed after which it is not run again. */
const sameOutputs = 2;
/** Minimum fraction of requested lines already read `sameOutputs` times that triggers the repeat-read refusal. */
const overlapThreshold = 0.8;
/** Characters of that output a refusal quotes. */
const quotedOutput = 600;
/** Pi's tools that change nothing: one called between two runs of another call leaves the second as the first. */
export const readOnlyTools = new Set(['read', 'grep', 'find', 'ls']);
export const isShell = (name: string) => name === 'bash' || name === 'powershell';
export const normPath = (value: unknown) => typeof value === 'string' ? value.replaceAll('\\', '/').replace(/^\.\//, '') : '';
/** Whether a tool error text is one of Warp's repeat/redundant-read guard refusals. */
export const isGuardRefusalText = (value: string) => value.includes('are already above') || value.includes('not run. This same call') || value.includes('were already read');

/** Reads a text file as LF-normalized lines (without a trailing empty element), or undefined if unreadable. */
export function readDiskLines(cwd: string, file: string): string[] | undefined {
  try {
    const lines = readFileSync(resolve(cwd, file), 'utf8').replaceAll('\r', '').split('\n');
    if (lines.at(-1) === '') lines.pop();
    return lines;
  } catch { return undefined; }
}

/** Builds a lookup map of toolCallId -> result for all toolResult entries on the branch. */
export function toolResultsMap(entries: readonly SessionEntry[]): Map<string, { isError: boolean; text: string }> {
  const results = new Map<string, { isError: boolean; text: string }>();
  for (const entry of entries) if (entry.type === 'message' && entry.message.role === 'toolResult')
    results.set(entry.message.toolCallId, { isError: entry.message.isError, text: entry.message.content.map(part => part.type === 'text' ? part.text : '').join('') });
  return results;
}

/** Tool call IDs whose results were Warp guard refusals (reasoning on those turns is not replayed; messages.ts, checkpoint.ts). */
export function refusedCallIds(messages: readonly { role: string; isError?: boolean; toolCallId?: string; content?: unknown }[]): Set<string> {
  const ids = new Set<string>();
  for (const message of messages) {
    if (message.role !== 'toolResult' || !message.isError || typeof message.toolCallId !== 'string') continue;
    const content = message.content;
    if (typeof content === 'string' ? content.startsWith(warpMark)
      : Array.isArray(content) && content.some(part => part?.type === 'text' && typeof part.text === 'string' && part.text.startsWith(warpMark))) {
      ids.add(message.toolCallId);
    }
  }
  return ids;
}

/** Whether a single-range `sed -n` output still matches the current lines on disk verbatim (untruncated). */
export function sedRangeMatchesDisk(disk: readonly string[] | undefined, range: { from: number; to: number }, resultText: string, rangeCount: number): boolean {
  return rangeCount === 1 && disk !== undefined && !resultText.includes(warpMark) && readMatchesDisk(disk, range, resultText);
}

export const turnChars = (contextWindow: number) => Math.floor(contextWindow / turnShare * tinyCharsPerToken);
export const readChars = (contextWindow: number) => Math.floor(contextWindow / readShare * tinyCharsPerToken);

/**
 * The actual 1-based inclusive `[from, to]` line range returned by a `read` tool call, preferring Pi's exact
 * `Use offset=N to continue.` footer (which reflects `tiny-guard`'s clamped `limit`) or returned multi-line count
 * over the originally requested `args.limit`.
 */
export function actualReadRange(args: Record<string, unknown>, resultText?: string): { from: number; to: number } | undefined {
  const from = typeof args.offset === 'number' && args.offset > 0 ? Math.floor(args.offset) : 1;
  const asked = typeof args.limit === 'number' && args.limit > 0 ? Math.floor(args.limit) : undefined;
  if (resultText) {
    const cont = /Use offset=(\d+) to continue\./.exec(resultText);
    if (cont) {
      const next = Number(cont[1]);
      if (next > from) return { from, to: next - 1 };
    }
    const clean = resultText.replaceAll('\r', '').replace(/\n+\[(?:\d+ more lines|Warp:)[\s\S]*$/, '').replace(/\n$/, '');
    if (clean.includes('\n')) {
      const count = clean.split('\n').length;
      return { from, to: from + (asked ? Math.min(asked, count) : count) - 1 };
    }
  }
  return asked ? { from, to: from + asked - 1 } : undefined;
}

/** Whether an earlier `read` tool result still matches the current lines `[range.from, range.to]` of the file on disk. */
export function readMatchesDisk(diskLines: readonly string[], range: { from: number; to: number }, resultText: string): boolean {
  if (range.from < 1 || range.to < range.from || range.to > diskLines.length) return false;
  const clean = resultText.replaceAll('\r', '').replace(/\n+\[(?:\d+ more lines|Warp:)[\s\S]*$/, '').replace(/\n+$/, '');
  const diskSlice = diskLines.slice(range.from - 1, range.to).join('\n').replace(/\n+$/, '');
  return clean === diskSlice;
}

const sedPrint = /^sed\s+-n\s+['"]?(\d+)(?:,(\d+))?p['"]?\s+['"]?([^\s'"|;&><]+)['"]?$/;
const echoDivider = /^echo(?:\s+['"]?[^|;&><]*['"]?)?$/;

/**
 * Extracts `{ path, from, to }` line ranges when a shell command consists solely of `sed -n 'A,Bp' file` range reads
 * (optionally separated by plain `echo` dividers). Returns empty for any command containing pipes, redirections,
 * `grep`, `wc`, `sed -i`, or scripts, so real searches and commands are untouched.
 */
export function shellReadRanges(command: string): { path: string; from: number; to: number }[] {
  if (!command || /[|&><`]|\$\(/.test(command)) return [];
  const segments = command.split(';').map(part => part.trim()).filter(Boolean);
  if (!segments.length) return [];
  const ranges: { path: string; from: number; to: number }[] = [];
  for (const segment of segments) {
    const match = sedPrint.exec(segment);
    if (match) {
      const from = Number(match[1]), to = match[2] ? Number(match[2]) : from;
      if (from > 0 && to >= from) ranges.push({ path: match[3]!, from, to });
      continue;
    }
    if (echoDivider.test(segment)) continue;
    return [];
  }
  return ranges;
}

/** The lines `[from, from + count)` of a text, 1-based, that fit `chars` whole; at least one. */
export function linesThatFit(lines: readonly string[], from: number, count: number, chars: number): number {
  let fit = 0, used = 0;
  for (let at = from - 1; at < Math.min(lines.length, from - 1 + count); at++) {
    used += lines[at]!.length + 1;
    if (fit && used > chars) break;
    fit++;
  }
  return fit;
}

/**
 * `text` cut to its first and last whole lines within `chars`, with how many lines were left out between them;
 * unchanged when it fits. Both ends stay: a command says what it ran at the start, and a test run or a compiler puts
 * what failed at the end.
 */
export function fitOutput(text: string, chars: number): string {
  if (text.length <= chars) return text;
  const lines = text.split('\n'), half = Math.max(leastRead, Math.floor(chars / 2));
  const head = linesThatFit(lines, 1, lines.length, half);
  let tail = 0, used = 0;
  for (let at = lines.length - 1; at >= head; at--) {
    used += lines[at]!.length + 1;
    if (tail && used > half) break;
    tail++;
  }
  const left = lines.length - head - tail, count = (value: number) => value.toLocaleString('en-US');
  return [lines.slice(0, head).join('\n').slice(0, half),
    `${warpMark} ${left > 0 ? `${count(left)} of ${count(lines.length)} lines left out here` : 'part of this output left out here'}; this window holds no more of one step's output.]`,
    ...(tail ? [lines.slice(lines.length - tail).join('\n').slice(-half)] : [])].join('\n');
}

/** The longest cycle of steps looked for. */
const longestCycle = 8;
/** How the refusal of a repeated step starts. The request after it switches reasoning (messages.ts). */
export const repeatedStep = `${warpMark} not run. This same call`;

/**
 * The cycle a call would start a third time: the last steps since the user's message are the same `steps` calls made
 * twice in a row, each with the output it had before, and `name(input)` is the first of them. Undefined when there is
 * none, or when this call was just refused: asked again it runs, since something outside the session may have changed.
 *
 * Warp decodes calls greedily, so a model that comes back to the same steps with the same outputs takes them again: one
 * run made the same shell command 27 times in a row.
 */
export function stepCycle(entries: readonly SessionEntry[], name: string, input: unknown): { steps: number; output: string } | undefined {
  const results = toolResultsMap(entries), next = JSON.stringify([name, input]);
  const made: { call: string; output: string; isError: boolean }[] = [];
  for (const entry of entries) {
    if (entry.type !== 'message') continue;
    if (entry.message.role === 'user') made.length = 0;
    if (entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content) {
      const result = part.type === 'toolCall' ? results.get(part.id) : undefined;
      if (part.type === 'toolCall' && result) made.push({ call: JSON.stringify([part.name, part.arguments]), output: result.text, isError: result.isError });
    }
  }
  const refused = (step: typeof made[number]) => step.isError && step.output.startsWith(repeatedStep);
  const last = made.at(-1);
  if (last && refused(last) && last.call === next) return undefined;
  const ran = made.filter(step => !refused(step)), same = (a: typeof made[number], b: typeof made[number]) => a.call === b.call && a.output === b.output;
  for (let steps = 1; steps <= longestCycle && steps * 2 <= ran.length; steps++) {
    const round = ran.slice(-steps), before = ran.slice(-steps * 2, -steps);
    if (round[0]!.call === next && round.every((step, at) => same(step, before[at]!))) return { steps, output: round[0]!.output };
  }
  return undefined;
}

/**
 * Highest count `k` such that at least `overlapThreshold` (80%) of lines in `[from, to]` of `file` have already been
 * read `k` times since the last user message or change to `file`. Ignores edits to unrelated files, and across shell
 * commands (`bash`/`powershell`) verifies earlier reads against `diskLines` verbatim so read-only commands (`unittest`,
 * `grep`) do not wipe the counter while destructive shell edits do. Closes both the shifted-offset loophole
 * (`185+70` → `189+45`) and the shell-reset loophole.
 */
export function readRepeatCount(entries: readonly SessionEntry[], file: string, from: number, to: number, diskLines?: readonly string[]): { times: number; refused: boolean } {
  if (to < from || to - from + 1 < repeatLines) return { times: 0, refused: false };
  const results = toolResultsMap(entries);
  const want = normPath(file);
  const ranges: { from: number; to: number }[] = [];
  let refused: boolean | undefined, sawShell = false;
  walk: for (let at = entries.length - 1; at >= 0; at--) {
    const entry = entries[at]!;
    if (entry.type !== 'message' || entry.message.role === 'toolResult') continue;
    if (entry.message.role !== 'assistant') break;
    for (const part of [...entry.message.content].reverse()) {
      const result = part.type === 'toolCall' ? results.get(part.id) : undefined;
      if (part.type !== 'toolCall' || !result) continue;
      const notRun = result.isError && result.text.startsWith(warpMark);
      const target = normPath(part.arguments.path ?? part.arguments.file_path);
      if (part.name === 'read' && target === want) {
        if (notRun) {
          if (refused === undefined && (result.text.includes('were already read') || result.text.includes('not run. This same call'))) {
            const match = /Lines (\d+)–(\d+) of /.exec(result.text);
            const rr = match ? { from: Number(match[1]), to: Number(match[2]) } : actualReadRange(part.arguments);
            if (!rr || (rr.from <= to && rr.to >= from)) refused = true;
          }
          continue;
        }
        if (result.isError) continue;
        const range = actualReadRange(part.arguments, result.text);
        if (!range) continue;
        if (sawShell && (!diskLines || !readMatchesDisk(diskLines, range, result.text))) break walk;
        if (refused === undefined && range.from <= to && range.to >= from) refused = false;
        ranges.push(range);
      } else if (isShell(part.name)) {
        if (notRun) {
          if (refused === undefined && result.text.includes('were already read')) {
            const match = /Lines (\d+)–(\d+) of (\S+) were already read/.exec(result.text);
            if (match && normPath(match[3]) === want) {
              const rr = { from: Number(match[1]), to: Number(match[2]) };
              if (rr.from <= to && rr.to >= from) refused = true;
            }
          }
          continue;
        }
        const sedRanges = !result.isError && typeof part.arguments.command === 'string' ? shellReadRanges(part.arguments.command) : [];
        if (sedRanges.length) {
          for (const sr of sedRanges) {
            if (normPath(sr.path) !== want) continue;
            const end = diskLines ? Math.min(sr.to, diskLines.length) : sr.to;
            if (end < sr.from) continue;
            if (sawShell && !sedRangeMatchesDisk(diskLines, { from: sr.from, to: end }, result.text, sedRanges.length)) break walk;
            if (refused === undefined && sr.from <= to && end >= from) refused = false;
            ranges.push({ from: sr.from, to: end });
          }
        } else {
          if (!diskLines) break walk;
          sawShell = true;
        }
      } else if (!notRun) {
        if (part.name === 'write' || part.name === 'edit') {
          if (!result.isError && target === want) break walk;
        } else if (!readOnlyTools.has(part.name)) {
          break walk;
        }
      }
    }
  }
  if (!ranges.length) return { times: 0, refused: refused ?? false };
  const counts: number[] = [];
  for (let line = from; line <= to; line++) {
    let count = 0;
    for (const range of ranges) if (line >= range.from && line <= range.to) count++;
    counts.push(count);
  }
  counts.sort((a, b) => a - b);
  const cut = Math.max(0, counts.length - Math.ceil(counts.length * overlapThreshold));
  return { times: counts[cut]!, refused: refused ?? false };
}

/**
 * For every Warp model: refuses a call that starts the same steps a third time. For tiny-window (and escalated
 * 16K–32K) models also: bounds each turn's results, refuses a read of lines already in the request, refuses once a
 * read whose every line was already read twice since anything changed, and refuses code that copies a Warp note.
 */
export function registerTinyGuards(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  const guarded = (ctx: { model?: { provider: string; id: string }; sessionManager?: { getBranch(): SessionEntry[] } }) => {
    if (ctx.model?.provider !== 'warp') return undefined;
    const configured = model(ctx.model.id);
    if (!configured) return undefined;
    return smallWindowEscalated(ctx.sessionManager?.getBranch() ?? [], configured.contextWindow) ? configured : undefined;
  };
  // Characters this turn's results have taken, and the read ranges refused once ("already above"), which pass on retry.
  let spent = 0;
  const refused: { path: string; from: number; to: number }[] = [];
  const clearOverlaps = (path: string, from?: number, to?: number) => {
    for (let i = refused.length - 1; i >= 0; i--) {
      const r = refused[i]!;
      if (r.path === path && (from === undefined || to === undefined || (r.from <= to && r.to >= from))) refused.splice(i, 1);
    }
  };
  pi.on('session_start', () => { spent = 0; refused.length = 0; });
  pi.on('turn_start', () => { spent = 0; });
  pi.on('tool_call', (event, ctx) => {
    const cycle = ctx.model?.provider === 'warp' && model(ctx.model.id) ? stepCycle(ctx.sessionManager.getBranch(), event.toolName, event.input) : undefined;
    if (cycle) return { block: true, reason: `${repeatedStep} ${cycle.steps === 1 ? 'ran 2 times in a row and returned the same output each time.' : `starts the same ${cycle.steps} steps again: they ran 2 times in a row, each with the same output.`} ${cycle.output.trim() ? `The output:\n${fitOutput(cycle.output, quotedOutput)}\nAct on it, or take a different step.` : 'It printed nothing. Take a different step.'}]` };
    const configured = guarded(ctx);
    if (!configured) return;
    if (event.toolName === 'write' || event.toolName === 'edit') {
      const input = event.input as Record<string, unknown>;
      if (writtenTexts(input).some(code => warpNote.test(code)))
        return { block: true, reason: `${warpMark} text starting [Warp is a note from Warp, not code. Write the real code.]` };
      const changedPath = normPath(input.path ?? input.file_path);
      if (changedPath) clearOverlaps(changedPath);
      return;
    }
    const branch = ctx.sessionManager.getBranch();
    // Pure `sed -n 'A,Bp' file` shell commands are range reads: enforce the same repeat-read guard so refused `read`
    // loops cannot bypass it by switching to shifted `sed -n` slices of the same unchanged file.
    if (isShell(event.toolName)) {
      const cmd = (event.input as { command?: unknown }).command;
      const sedRanges = typeof cmd === 'string' ? shellReadRanges(cmd) : [];
      if (sedRanges.length) {
        const checked: { path: string; from: number; to: number; times: number; refused: boolean }[] = [];
        for (const sr of sedRanges) {
          const disk = readDiskLines(ctx.cwd, sr.path);
          if (!disk) { checked.length = 0; break; }
          const end = Math.min(sr.to, disk.length);
          if (end < sr.from || end - sr.from + 1 < repeatLines) { checked.length = 0; break; }
          const rep = readRepeatCount(branch, sr.path, sr.from, end, disk);
          checked.push({ path: sr.path, from: sr.from, to: end, ...rep });
        }
        if (checked.length === sedRanges.length && checked.every(item => item.times >= sameOutputs && !item.refused)) {
          const first = checked[0]!;
          return { block: true, reason: `${warpMark} not run. Lines ${first.from}–${first.to} of ${first.path} were already read ${first.times} times since the file last changed. Edit, search with grep, run a check, or finish — ask again if you need them once more.]` };
        }
      }
      return;
    }
    if (event.toolName !== 'read') return;
    const input = event.input as { path?: unknown; offset?: unknown; limit?: unknown };
    if (typeof input.path !== 'string') return;
    const lines = readDiskLines(ctx.cwd, input.path);
    if (!lines) return;
    const from = typeof input.offset === 'number' && input.offset > 0 ? Math.floor(input.offset) : 1;
    const asked = typeof input.limit === 'number' && input.limit > 0 ? Math.floor(input.limit) : lines.length;
    const left = readChars(configured.contextWindow) - spent;
    if (left < leastRead) return { block: true, reason: `${warpMark} this step's reads already fill what the window holds of one step. Read ${input.path} from line ${from} in your next step.]` };
    const fit = linesThatFit(lines, from, asked, left);
    if (!fit) return;
    const to = from + fit - 1;
    const slice = lines.slice(from - 1, from - 1 + fit).join('\n');
    const keyPath = normPath(input.path);
    const hadOverlapRefusal = refused.some(r => r.path === keyPath && r.from <= to && r.to >= from);
    // Only an earlier read of this file counts, and only for a few lines or more: one short line, such as a closing
    // brace, is in many results that are no read of these lines. Match prior refusals by overlapping range so nudging
    // `offset` by +1 does not trap greedy decoding in a chain of repeated refusals.
    const messages = fit >= repeatLines && !hadOverlapRefusal ? ctx.sessionManager.buildSessionProjection().messages : [];
    const reads = new Set(messages.flatMap(message => message.role !== 'assistant' ? [] : message.content.flatMap(part =>
      part.type === 'toolCall' && part.name === 'read' && normPath(part.arguments.path ?? part.arguments.file_path) === keyPath ? [part.id] : [])));
    if (slice.trim() && messages.some(message => message.role === 'toolResult' && reads.has(message.toolCallId) && !message.isError
      && message.content.some(part => part.type === 'text' && part.text.replaceAll('\r', '').includes(slice)))) {
      refused.push({ path: keyPath, from, to });
      return { block: true, reason: `${warpMark} lines ${from}–${to} of ${input.path} are already above, from your earlier read, and the file has not changed. Act on them now: edit, or read other lines.]` };
    }
    const repeat = readRepeatCount(branch, input.path, from, to, lines);
    if (repeat.times >= sameOutputs && !repeat.refused) {
      return { block: true, reason: `${warpMark} not run. Lines ${from}–${to} of ${input.path} were already read ${repeat.times} times since the file last changed. Edit, search with grep, run a check, or finish — ask again if you need them once more.]` };
    }
    clearOverlaps(keyPath, from, to);
    spent += Math.min(slice.length, readChars(configured.contextWindow));
    // Pi's read then says how many lines follow and the offset to continue from.
    if (from - 1 + fit < lines.length || typeof input.limit === 'number') input.limit = fit;
  });
  pi.on('tool_result', (event, ctx) => {
    const configured = guarded(ctx);
    if (!configured || event.toolName === 'write' || event.toolName === 'edit') return;
    if (event.content.some(part => part.type !== 'text')) return;
    const output = event.content.map(part => part.type === 'text' ? part.text : '').join('');
    if (event.toolName === 'read') {
      // Multi-line reads are bounded by `limit` in tool_call. Only catch a single minified line wider than the read budget.
      const limit = readChars(configured.contextWindow);
      if (!output.split('\n').some(line => line.length > limit)) return;
      const fitted = fitOutput(output, limit);
      return fitted === output ? undefined : { content: [{ type: 'text', text: `${fitted}\n${warpMark} a single line in this read is too long to fit this window; use grep to inspect specific parts or format across multiple lines.]` }] };
    }
    // Non-error shell/search output shares `readChars` (window / 8) so `sed`/`grep` loops do not trigger 1-turn
    // compaction spirals; failing commands (`isError: true`) keep the full `turnChars` (window / 6) for tracebacks.
    const budget = event.isError ? turnChars(configured.contextWindow) : readChars(configured.contextWindow);
    const fitted = fitOutput(output, Math.max(leastRead, budget - spent));
    spent += fitted.length;
    return fitted === output ? undefined : { content: [{ type: 'text', text: fitted }] };
  });
}
