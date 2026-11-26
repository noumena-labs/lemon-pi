import { readFileSync } from 'node:fs';
import { isAbsolute, relative, resolve } from 'node:path';
import type { SessionEntry } from '@earendil-works/pi-coding-agent';
import { checkable, fileFacts, problems, sound, type FileFacts } from './file-facts.js';

/**
 * A small window cannot hold the code a task has written, and each part written from a summary of the others gets
 * their names, fields and arguments wrong. So each checkpoint holds a view of every file the session wrote, read from
 * disk at that moment: its variables, the fields of its objects and of the objects it builds, its functions with
 * their lines, the events it listens for, the stubs still to fill (exact, for an edit's oldText) and its problems (docs/CONTEXT_RECOVERY.md).
 */

/** Characters of one line of the view. */
const lineChars = 160;
/**
 * Stubs a view over its budget still quotes exactly; it names the rest with their lines, then quotes as many more as
 * its room allows. A model fills six or so per edit: shown four, it spent five of a run's first seven turns reading
 * the file for the others' lines.
 */
const quotedStubs = 4;
/** Characters of a variable's value a view short of room still shows: a number, not an expression. */
const shortValue = 8;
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
type Detail = 0 | 1 | 2 | 3 | 4 | 5;

function fileBlock(name: string, facts: FileFacts, detail: Detail, stubs: number): string[] {
  const issues = problems(facts);
  const quoted = detail < 3 ? facts.stubs : facts.stubs.slice(0, stubs), named = facts.stubs.slice(quoted.length);
  return [
    `${name} (${facts.lines} lines): ${facts.syntax ?? sound(facts)}`,
    ...wrapped('vars', facts.variables.map(entry => entry.value && (detail < 1 || (detail < 2 && entry.value.length <= shortValue)) ? `${entry.name}=${entry.value}` : entry.name)),
    ...facts.objects.flatMap(entry => wrapped(`${entry.name} (line ${entry.line})`, entry.keys)),
    ...(detail < 4 ? wrapped('built', facts.shapes.map(entry => `${entry.target} ← {${entry.keys.join(',')}} (${entry.line})`)) : []),
    ...wrapped('functions', facts.functions.map(entry => detail < 5 ? `${entry.name}(${entry.params}) ${entry.line}` : entry.name)),
    // A model looked through a file it could not see whole for the key handlers it believed it had written, for seven
    // turns; the file had none. What is not there is said outright.
    ...(facts.listens.length ? wrapped('listeners', facts.listens.map(entry => `${entry.type} ${entry.line}`)) : /[.]html?$/i.test(name) ? ['listeners: none'] : []),
    ...(quoted.length ? ['stubs, exactly as on disk (each line is the whole oldText of an edit):', ...quoted.map(stub => stub.text)] : []),
    ...(named.length ? [`more stubs: ${named.map(stub => `${stub.name} (line ${stub.line})`).join(', ')}`] : []),
    ...(issues.length ? [`problems: ${issues.join('; ')}`] : []),
    // Names the stubs will use are not yet used; listing them sent a model hunting for callers that did not exist yet.
    ...(facts.unused.length && !facts.stubs.length ? wrapped('never used', facts.unused) : []),
  ];
}

/**
 * The view of `files` in at most about `chars` characters, or nothing when there are none. Over budget it drops
 * variables' values that are expressions, then the numbers too, then names all but the first stubs by line instead of
 * quoting them, then drops the objects built, then the functions' parameters, then cuts the list of functions; it
 * never drops a stub or a problem. The objects built outlast the quoted stubs: a field named differently in two parts
 * is what broke a file, and a stub's line can be read. Room left at the level that fits goes to quoting more stubs, in
 * the file's order.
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
  const render = (detail: Detail, stubs = quotedStubs) => ['[Warp file view, read from disk now]', ...read.flatMap(file =>
    'missing' in file ? [`${file.name}: not on disk`] : file.facts ? fileBlock(file.name, file.facts, detail, stubs) : [`${file.name} (${file.lines} lines)`])].join('\n');
  let view = render(0), level: Detail = 0;
  for (const detail of [1, 2, 3, 4, 5] as const) if (view.length > chars) view = render(level = detail);
  if (view.length <= chars) {
    const most = Math.max(0, ...read.map(file => 'missing' in file ? 0 : file.facts?.stubs.length ?? 0));
    for (let stubs = quotedStubs + 1; level >= 3 && stubs <= most; stubs++) {
      const more = render(level, stubs);
      if (more.length > chars) break;
      view = more;
    }
    return view.replaceAll(droppable, '');
  }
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

