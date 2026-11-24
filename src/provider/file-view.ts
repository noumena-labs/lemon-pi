import { readFileSync } from 'node:fs';
import { isAbsolute, relative, resolve } from 'node:path';
import type { ExtensionAPI, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { checkable, fileFacts, problems, type FileFacts } from './file-facts.js';
import { charsPerToken, tinyWindow } from './small-window.js';

/**
 * A tiny window cannot hold the code a task has written, and each part written from a summary of the others gets
 * their names, fields and arguments wrong. So every request of a tiny window ends with a view of each file the session
 * wrote, read from disk at that moment: its variables, the fields of its objects and of the objects it builds, its
 * functions with their lines, the stubs still to fill (exact, for an edit's oldText) and its problems. The view is
 * request-only: Pi never stores it, and the next request reads the files again (docs/CONTEXT_RECOVERY.md).
 */

/** The share of a tiny window the view may take: a sixth. */
const viewShare = 6;
/** Characters of one line of the view. */
const lineChars = 160;
/** Marks a line the view may drop to fit its budget; removed before the view is sent. */
const droppable = '\u0000';

/** The files the session wrote or edited, most recent first: from its write and edit calls, and earlier checkpoints. */
export function touchedFiles(entries: readonly SessionEntry[]): string[] {
  const files: string[] = [];
  const touch = (file: unknown) => { if (typeof file === 'string' && file) { const at = files.indexOf(file); if (at >= 0) files.splice(at, 1); files.push(file); } };
  for (const entry of entries) {
    if (entry.type === 'compaction') for (const file of (entry.details as { modifiedFiles?: unknown } | undefined)?.modifiedFiles as unknown[] ?? []) touch(file);
    if (entry.type !== 'message' || entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content)
      if (part.type === 'toolCall' && (part.name === 'write' || part.name === 'edit')) touch(part.arguments.path ?? part.arguments.file_path);
  }
  return files.reverse();
}

/** Items joined with ` · ` and wrapped into droppable lines of at most `lineChars` after a label. */
function wrapped(label: string, items: readonly string[]): string[] {
  const lines: string[] = [];
  let line = `${label}:`;
  for (const item of items) {
    const piece = item.length > lineChars - 4 ? `${item.slice(0, lineChars - 5)}…` : item;
    if (line.length + piece.length + 3 > lineChars) { lines.push(line); line = '  '; }
    line += line.endsWith(':') ? ` ${piece}` : line.trim() ? ` · ${piece}` : piece;
  }
  return items.length ? [...lines, line].map(text => droppable + text) : [];
}

/** How much of a file's facts a view shows: each level drops the least needed part. */
type Detail = 0 | 1 | 2 | 3;

function fileBlock(name: string, facts: FileFacts, detail: Detail): string[] {
  const issues = problems(facts);
  return [
    `${name} (${facts.lines} lines): ${facts.syntax ?? 'syntax OK'}`,
    ...wrapped('vars', facts.variables.map(entry => detail < 1 && entry.value ? `${entry.name}=${entry.value}` : entry.name)),
    ...facts.objects.flatMap(entry => wrapped(`${entry.name} (line ${entry.line})`, entry.keys)),
    ...(detail < 2 ? wrapped('built', facts.shapes.map(entry => `${entry.target} ← {${entry.keys.join(',')}} (${entry.line})`)) : []),
    ...wrapped('functions', facts.functions.map(entry => detail < 3 ? `${entry.name}(${entry.params}) ${entry.line}` : entry.name)),
    ...(facts.stubs.length ? ['stubs, exactly as on disk (each line is the whole oldText of an edit):', ...facts.stubs.map(stub => stub.text)] : []),
    ...(issues.length ? [`problems: ${issues.join('; ')}`] : []),
    // Names the stubs will use are not yet used; listing them sent a model hunting for callers that did not exist yet.
    ...(facts.unused.length && !facts.stubs.length ? wrapped('never used', facts.unused) : []),
  ];
}

/**
 * The view of `files` in at most about `chars` characters, or nothing when there are none. Over budget it drops
 * variables' values, then the objects built, then the functions' parameters, then cuts the list of functions; it
 * never drops stubs or problems.
 */
export function renderFileView(cwd: string, files: readonly string[], chars: number): string | undefined {
  if (!files.length) return undefined;
  const read = files.map(file => {
    const name = isAbsolute(file) ? relative(cwd, file) || file : file;
    try {
      const text = readFileSync(resolve(cwd, file), 'utf8');
      return { name, facts: checkable(file) ? fileFacts(file, text) : undefined, lines: text.split('\n').length };
    } catch { return { name, missing: true as const }; }
  });
  const render = (detail: Detail) => ['[Warp file view, read from disk now]', ...read.flatMap(file =>
    'missing' in file ? [`${file.name}: not on disk`] : file.facts ? fileBlock(file.name, file.facts, detail) : [`${file.name} (${file.lines} lines)`])].join('\n');
  let view = render(0);
  for (const detail of [1, 2, 3] as const) if (view.length > chars) view = render(detail);
  if (view.length <= chars) return view.replaceAll(droppable, '');
  // Still over: drop listed lines from the end, keeping every stub and problem.
  const lines = view.split('\n');
  let length = view.length;
  while (length > chars) {
    let at = lines.length - 1;
    while (at >= 0 && !lines[at]!.startsWith(droppable)) at--;
    if (at < 0) break;
    length -= lines.splice(at, 1)[0]!.length + 1;
  }
  return lines.join('\n').replaceAll(droppable, '');
}

export const fileViewChars = (contextWindow: number) => Math.floor(contextWindow / viewShare) * charsPerToken;

/** Ends each request of a tiny-window Warp model with the view of the files its session wrote. */
export function registerFileView(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('context', (event, ctx) => {
    if (ctx.model?.provider !== 'warp') return;
    const configured = model(ctx.model.id);
    if (!configured || !tinyWindow(configured.contextWindow)) return;
    const view = renderFileView(ctx.cwd, touchedFiles(ctx.sessionManager.getBranch()), fileViewChars(configured.contextWindow));
    if (!view) return;
    return { messages: [...event.messages, { role: 'custom', customType: 'warp-file-view', content: view, display: false, timestamp: Date.now() }] };
  });
}
