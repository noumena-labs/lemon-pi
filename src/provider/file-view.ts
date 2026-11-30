import { isAbsolute, relative } from 'node:path';
import type { SessionEntry } from '@earendil-works/pi-coding-agent';
import { onDisk, pathOutline, stubsLeft, syntaxPhrase, type Outline } from './outline.js';

/**
 * A small window cannot hold the files a task has written, and a part written from a summary of the others gets
 * their names wrong. So each checkpoint holds a view of every file the session wrote or edited, read from disk at that
 * moment: its outline (outline.ts), the STUB lines still to fill, exact, for an edit's oldText, and a syntax error
 * where Warp can check for one (docs/CONTEXT_RECOVERY.md).
 */

/** Characters of an outline line, of one cut short, of a literal shown whole, and of a quoted line. */
const entryChars = 100, shortChars = 60, wholeChars = 300, quotedChars = 160;
/**
 * Stubs a view over its budget still quotes exactly; it names the rest by line, then quotes as many more as its room
 * allows. A model fills several per edit: shown too few, it read the file for the others' lines.
 */
const quotedStubs = 4;
/** Marks a line the view may drop to fit its budget; removed before the view is sent. */
const droppable = '\u0000';

const capped = (text: string, chars: number) => text.length > chars ? `${text.slice(0, chars - 1)}…` : text;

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

/** How much of an outline a view shows: each level drops the least needed part. */
type Detail = 0 | 1 | 2 | 3 | 4;

function fileBlock(name: string, found: Outline, stubs: Outline['stubs'], detail: Detail, quote: number): string[] {
  const quoted = detail < 2 ? stubs : stubs.slice(0, quote), named = stubs.slice(quoted.length);
  const shown = found.entries.filter(entry => (detail < 3 || !entry.value) && (detail < 4 || !entry.nested));
  return [
    `${name} (${found.lines} line${found.lines === 1 ? '' : 's'})${found.syntax ? `: ${syntaxPhrase(found.syntax)}` : found.checked ? ': syntax OK' : ''}`,
    ...(found.syntax?.text ? [`line ${found.syntax.line}, exactly as on disk:`, capped(found.syntax.text, quotedChars)] : []),
    ...shown.map(entry => `${droppable}${entry.nested ? '  ' : ''}${entry.line}: ${detail < 1 && entry.whole ? capped(entry.whole, wholeChars) : capped(entry.text, detail < 2 ? entryChars : shortChars)}`),
    ...(quoted.length ? [`STUB lines at ${quoted.map(stub => stub.line).join(', ')}, exactly as on disk (each is the whole oldText of an edit):`, ...quoted.map(stub => stub.text)] : []),
    ...(named.length ? [`more STUB lines at ${named.map(stub => stub.line).join(', ')}`] : []),
  ];
}

/**
 * The view of `files` in at most about `chars` characters, or nothing when there are none. `written` holds the STUB
 * lines the session wrote (outline.ts): only those are listed. Over budget the view shows a literal's first line in
 * place of the whole, cuts its lines shorter and names all but the first stubs by line, then drops the top-level
 * values, then the indented definitions, then lines from the end, saying how many; it never drops a stub or a syntax
 * error. Room left at the level that fits goes to quoting more stubs, in the file's order.
 */
export function renderFileView(cwd: string, files: readonly string[], chars: number, written: ReadonlySet<string> = new Set()): string | undefined {
  if (!files.length) return undefined;
  const read = files.map(file => {
    const name = isAbsolute(file) ? relative(cwd, file) || file : file, found = pathOutline(cwd, file);
    // A file the session wrote that is gone is said to be gone: told it was "not readable", a model that had just
    // written it looked for 27 turns for where its write had put it.
    return { name, found, stubs: found ? stubsLeft(found, written) : [], gone: !found && !onDisk(cwd, file) };
  });
  const render = (detail: Detail, quote = quotedStubs) => ['[Warp file view, read from disk now]', ...read.flatMap(file =>
    file.found ? fileBlock(file.name, file.found, file.stubs, detail, quote) : [`${file.name}: ${file.gone ? 'not on disk now' : 'not shown (too large, or not text)'}`])].join('\n');
  let view = render(0), level: Detail = 0;
  for (const detail of [1, 2, 3, 4] as const) if (view.length > chars) view = render(level = detail);
  if (view.length <= chars) {
    const most = Math.max(0, ...read.map(file => file.stubs.length));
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
