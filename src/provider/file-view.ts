import { isAbsolute, relative } from 'node:path';
import type { SessionEntry } from '@earendil-works/pi-coding-agent';
import { capped, onDisk, pathOutline, stubsLeft, syntaxPhrase, syntaxQuote, type Outline } from './outline.js';

/**
 * A small window cannot hold the files a task is working on, and a part written from a summary of the others gets
 * their names wrong. So each checkpoint holds a view of every file the session wrote or edited, read from disk at that
 * moment: its outline (outline.ts), the STUB lines still to fill, exact, for an edit's oldText, and a syntax error
 * where Warp can check for one. When budget remains (or when the session has only read files so far, as in a bug-fix
 * task), up to three recently read files are outlined after the modified files (docs/CONTEXT_RECOVERY.md).
 */

/** Characters of an outline line, of one cut short, and of a literal shown whole. */
const entryChars = 100, shortChars = 60, wholeChars = 300;
/**
 * Stubs a view over its budget still quotes exactly; it names the rest by line, then quotes as many more as its room
 * allows. A model fills several per edit: shown too few, it read the file for the others' lines.
 */
const quotedStubs = 4;
/** Maximum read-only files outlined in leftover budget, and minimum leftover room needed to add them. */
const maxReadOnlyFiles = 3, minReadOnlyBudget = 240;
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

/** Files the session read that are not in `modified`, most recent first: from its read calls and earlier checkpoints. */
export function readOnlyFiles(entries: readonly SessionEntry[], modified: readonly string[] = []): string[] {
  const excluded = new Set(modified);
  const files: string[] = [];
  const touch = (file: unknown) => {
    if (typeof file !== 'string' || !file || excluded.has(file)) return;
    const at = files.indexOf(file);
    if (at >= 0) files.splice(at, 1);
    files.push(file);
  };
  for (const entry of entries) {
    if (entry.type === 'compaction') for (const file of (entry.details as { readFiles?: unknown } | undefined)?.readFiles as unknown[] ?? []) touch(file);
    if (entry.type !== 'message' || entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content)
      if (part.type === 'toolCall' && part.name === 'read') touch(part.arguments.path ?? part.arguments.file_path);
  }
  return files.reverse();
}

/** How much of an outline a view shows: each level drops the least needed part. */
type Detail = 0 | 1 | 2 | 3 | 4;

interface FileInfo { name: string; found?: Outline; stubs: Outline['stubs']; gone: boolean; readOnly: boolean }

function fileBlock(file: FileInfo, detail: Detail, quote: number): string[] {
  const { name, found, stubs, readOnly } = file;
  if (!found) return [`${name}: ${file.gone ? 'not on disk now' : 'not shown (too large, or not text)'}`];
  const quoted = detail < 2 ? stubs : stubs.slice(0, quote), named = stubs.slice(quoted.length);
  const shown = found.entries.filter(entry => (detail < 3 || !entry.value) && (detail < 4 || !entry.nested));
  const status = readOnly ? ', read-only' : '';
  const check = readOnly ? '' : found.syntax ? `: ${syntaxPhrase(found.syntax)}` : found.checked ? ': syntax OK' : '';
  return [
    `${name} (${found.lines} line${found.lines === 1 ? '' : 's'}${status})${check}`,
    ...(readOnly ? [] : syntaxQuote(found.syntax)),
    ...shown.map(entry => `${droppable}${entry.nested ? '  ' : ''}${entry.line}${entry.endLine ? `–${entry.endLine}` : ''}: ${detail < 1 && entry.whole ? capped(entry.whole, wholeChars) : capped(entry.text, detail < 2 ? entryChars : shortChars)}`),
    ...(quoted.length ? [`STUB lines at ${quoted.map(stub => stub.line).join(', ')}, exactly as on disk (each is the whole oldText of an edit):`, ...quoted.map(stub => stub.text)] : []),
    ...(named.length ? [`more STUB lines at ${named.map(stub => stub.line).join(', ')}`] : []),
  ];
}

function fitGroup(items: readonly FileInfo[], chars: number, header?: string): string {
  const render = (detail: Detail, quote = quotedStubs) => [
    ...(header ? [header] : []),
    ...items.flatMap(file => fileBlock(file, detail, quote)),
  ].join('\n');
  let view = render(0), level: Detail = 0;
  for (const detail of [1, 2, 3, 4] as const) if (view.length > chars) view = render(level = detail);
  if (view.length <= chars) {
    const most = Math.max(0, ...items.map(file => file.stubs.length));
    for (let quote = quotedStubs + 1; level >= 2 && quote <= most; quote++) {
      const more = render(level, quote);
      if (more.length > chars) break;
      view = more;
    }
    return view.replaceAll(droppable, '');
  }
  // Still over: drop outline lines from the end, and say so.
  const lines = view.split('\n'), note = '(… more definitions not shown)';
  let length = view.length + note.length + 1, dropped = 0;
  while (length > chars) {
    let at = lines.length - 1;
    while (at >= 0 && !lines[at]!.startsWith(droppable)) at--;
    if (at < 0) break;
    length -= lines.splice(at, 1)[0]!.length + 1;
    dropped++;
  }
  return [...lines, ...(dropped ? [note.replace('…', `${dropped}`)] : [])].join('\n').replaceAll(droppable, '');
}

/**
 * The view of `files` in at most about `chars` characters, or nothing when there are none. `written` holds the STUB
 * lines the session wrote (outline.ts): only those are listed. Modified `files` always take full priority; any
 * `alsoRead` files (up to three most recent, readable text files only) render only into remaining budget after
 * modified files (or into the full budget when no file was modified yet).
 */
export function renderFileView(cwd: string, files: readonly string[], chars: number, written: ReadonlySet<string> = new Set(), alsoRead: readonly string[] = []): string | undefined {
  const header = '[Warp file view, read from disk now]';
  const inspect = (file: string, readOnly: boolean): FileInfo => {
    const name = isAbsolute(file) ? relative(cwd, file) || file : file, found = pathOutline(cwd, file);
    // A file the session wrote that is gone is said to be gone: told it was "not readable", a model that had just
    // written it looked for 27 turns for where its write had put it.
    return { name, found, stubs: found && !readOnly ? stubsLeft(found, written) : [], gone: !found && !onDisk(cwd, file), readOnly };
  };

  const primary = files.map(file => inspect(file, false));
  const seen = new Set(files);
  const secondary = alsoRead.filter(file => !seen.has(file)).slice(0, maxReadOnlyFiles)
    .map(file => inspect(file, true)).filter(file => file.found !== undefined);

  if (!primary.length && !secondary.length) return undefined;
  if (!primary.length) return fitGroup(secondary, chars, header);

  const main = fitGroup(primary, chars, header);
  const remaining = chars - main.length - 1;
  if (!secondary.length || remaining < minReadOnlyBudget) return main;
  const extra = fitGroup(secondary, remaining);
  return extra.length <= remaining ? `${main}\n${extra}` : main;
}
