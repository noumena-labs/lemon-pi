import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import vm from 'node:vm';
import type { SessionEntry } from '@earendil-works/pi-coding-agent';

/**
 * A small window cannot hold the file a task is working on, so Warp shows the model an outline of it: the lines that
 * define something, each with its number, and the lines still to fill. Every line is quoted from the file as it is on
 * disk, in any language; nothing is inferred from it, so nothing Warp says about a file can be false. A rule that
 * misses costs one line too many or too few (docs/CONTEXT_RECOVERY.md, "Outline").
 */

export interface Outline {
  lines: number;
  /** Whether Warp compiled the file: only JavaScript it can be certain about. */
  checked: boolean;
  /** The first syntax error of a checked file, with the line it is on as that line is on disk. */
  syntax?: { line?: number; message: string; text?: string };
  /** The lines marked STUB, whole, as an edit's oldText needs them. */
  stubs: { line: number; text: string }[];
  /**
   * The lines that define something. `value` marks a top-level name given a value; `whole` is such a value's literal
   * on one line when it closes within a few lines, so the fields of a shared object show. `nested` marks an indented line.
   */
  entries: { line: number; text: string; nested: boolean; value: boolean; whole?: string }[];
}

/** The word that marks a line as still to fill. */
export const stubMark = /\bSTUB\b/;
/** Files larger than this are listed by name and size only. */
const outlineBytes = 400_000;
/** Lines within which a top-level value's literal must close to be shown on one line. */
const literalLines = 12;
/** STUB lines a phrase names by their line, and characters of a quoted line. */
const stubsNamed = 12, quotedChars = 160;

const modifiers = String.raw`(?:(?:export|default|declare|abstract|async|public|private|protected|internal|static|final|override|virtual|inline|extern|unsafe|const|pub(?:\([^)]*\))?)\s+)*`;
/** A line that starts a named definition: `def`, `class`, `fn`, `func`, `function` and their kin in most languages. */
const definition = new RegExp(String.raw`^${modifiers}(?:function\*?|def|class|interface|struct|enum|trait|impl|fn|func|type|module|namespace)(?:\s+|\s*[<*(])[A-Za-z_$<*(]`);
/** A block header with a signature and no keyword: a method in a C-like language. */
const signature = /^(?:(?:public|private|protected|internal|static|final|override|virtual|async|abstract|inline|export|get|set)\s+)*(?:[\w$<>[\],.?*&:]+\s+)*([A-Za-z_$~][\w$]*)\s*\([^()]*\)\s*(?:(?::|->)\s*[^{=;]+|const|noexcept|throws\s+[\w., ]+)?\s*\{$/;
const control = new Set(['if', 'for', 'while', 'switch', 'catch', 'else', 'do', 'try', 'return', 'with', 'function', 'new', 'await', 'yield', 'throw', 'typeof', 'case']);
/** A top-level name given a value: `const W = 800`, `MAX = 5`, `let keys = {}`, `x: int = 3`. */
const assignment = /^(?:(?:export|declare|pub|public|private|static|final|const|let|var|val|readonly)\s+)*[A-Za-z_$][\w$]*(?:\s*[:,][^=]*)?\s*=(?!=)/;
const comment = /^(?:\/\/|\/\*|\*|#|--|<!--|"""|''')/;
const markdown = /\.(?:md|mdx|markdown)$/i;

/** How many more brackets `line` opens than it closes. */
function opened(line: string): number {
  let depth = 0;
  for (const char of line) { if ('([{'.includes(char)) depth++; else if (')]}'.includes(char)) depth--; }
  return depth;
}

/** The scripts of a file that Warp can compile as JavaScript and be right about, with the line each starts on. */
function scripts(file: string, text: string): { code: string; line: number }[] {
  if (/\.c?js$/i.test(file)) return /^\s*(?:import|export)\b/m.test(text) ? [] : [{ code: text, line: 1 }];
  if (!/\.html?$/i.test(file)) return [];
  return [...text.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)]
    .filter(match => !/\bsrc\s*=/i.test(match[1]!) && (!/\btype\s*=/i.test(match[1]!) || /\btype\s*=\s*["']?(?:text|application)\/(?:java|ecma)script["']?/i.test(match[1]!)) && !/^\s*(?:import|export)\b/m.test(match[2]!))
    .map(match => ({ code: match[2]!, line: text.slice(0, match.index! + match[0].indexOf('>') + 1).split('\n').length }));
}

/** The first syntax error among `parts`. An error that only a module or a function body explains is not one. */
function syntaxError(parts: readonly { code: string; line: number }[]): Outline['syntax'] {
  for (const { code, line } of parts) {
    try { new vm.Script(code); } catch (error) {
      const message = (error as Error).message;
      if (/await is only valid|Illegal return|Cannot use import|import\.meta|Unexpected token 'export'/.test(message)) continue;
      const at = /:(\d+)\s*$/m.exec(String((error as Error).stack).split('\n')[0] ?? '');
      return { ...(at ? { line: line + Number(at[1]) - 1 } : {}), message };
    }
  }
  return undefined;
}

/** The outline of a file's text. */
export function outline(file: string, text: string): Outline {
  const lines = text.split('\n').map(line => line.replace(/\r$/, ''));
  if (lines.at(-1) === '') lines.pop();
  const parts = scripts(file, text), syntax = syntaxError(parts), at = syntax?.line ? lines[syntax.line - 1] : undefined;
  const result: Outline = { lines: lines.length, checked: parts.length > 0, ...(syntax ? { syntax: { ...syntax, ...(at?.trim() ? { text: at } : {}) } } : {}), stubs: [], entries: [] };
  const prose = markdown.test(file);
  let fenced = false, skipTo = 0;
  for (const [index, line] of lines.entries()) {
    const body = line.trim(), nested = line.length > line.trimStart().length;
    if (stubMark.test(line)) { result.stubs.push({ line: index + 1, text: line }); continue; }
    if (!body || index < skipTo) continue;
    if (prose) {
      if (body.startsWith('```') || body.startsWith('~~~')) fenced = !fenced;
      else if (!fenced && /^#{1,6}\s+\S/.test(body)) result.entries.push({ line: index + 1, text: body, nested: false, value: false });
      continue;
    }
    if (comment.test(body)) continue;
    if (definition.test(body) || (signature.test(body) && !control.has(signature.exec(body)![1]!))) { result.entries.push({ line: index + 1, text: body, nested, value: false }); continue; }
    if (nested || !assignment.test(body)) continue;
    // A literal that closes within a few lines is shown whole: the fields of a shared object are what parts written apart must agree on.
    let depth = opened(body), end = index;
    while (depth > 0 && end + 1 < lines.length && end - index < literalLines) depth += opened(lines[++end]!);
    const whole = end > index && depth <= 0 ? lines.slice(index, end + 1).map(part => part.trim()).join(' ') : undefined;
    if (whole) skipTo = end + 1;
    result.entries.push({ line: index + 1, text: body, nested: false, value: true, ...(whole ? { whole } : {}) });
  }
  return result;
}

/** The outline of a file on disk, or nothing for one that cannot be read as text or is too large to outline. */
export function pathOutline(cwd: string, file: string): Outline | undefined {
  try {
    const text = readFileSync(resolve(cwd, file), 'utf8');
    return text.length > outlineBytes || text.includes('\u0000') ? undefined : outline(file, text);
  } catch { return undefined; }
}

/** Whether a file is on disk. */
export function onDisk(cwd: string, file: string): boolean {
  try { return existsSync(resolve(cwd, file)); } catch { return false; }
}

/**
 * The STUB lines the session itself wrote, trimmed. Only these are asked for: a STUB comment that was in a repository
 * before the session is not the model's to fill.
 */
export function writtenStubs(entries: readonly SessionEntry[], also: readonly unknown[] = []): Set<string> {
  const found = new Set<string>();
  const take = (text: unknown) => { if (typeof text === 'string') for (const line of text.split('\n')) if (stubMark.test(line)) found.add(line.trim()); };
  const call = (args: Record<string, unknown>) => { take(args.content); take(args.newText); if (Array.isArray(args.edits)) for (const edit of args.edits) take((edit as { newText?: unknown })?.newText); };
  for (const entry of entries) {
    if (entry.type !== 'message' || entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content) if (part.type === 'toolCall' && (part.name === 'write' || part.name === 'edit')) call(part.arguments);
  }
  for (const args of also) if (args && typeof args === 'object') call(args as Record<string, unknown>);
  return found;
}

/** The stubs of an outline that the session wrote. */
export const stubsLeft = (found: Outline, written: ReadonlySet<string>) => found.stubs.filter(stub => written.has(stub.text.trim()));

/** `text` within `chars`, ending in an ellipsis when it was cut. */
export const capped = (text: string, chars: number) => text.length > chars ? `${text.slice(0, chars - 1)}…` : text;

/** How many stubs are left and where, naming the first `stubsNamed` by line. */
export const stubsPhrase = (stubs: Outline['stubs']) => `${stubs.length} STUB line${stubs.length === 1 ? '' : 's'} left, at ${stubs.slice(0, stubsNamed).map(stub => stub.line).join(', ')}${stubs.length > stubsNamed ? ', …' : ''}`;

/** A syntax error in one phrase. */
export const syntaxPhrase = (syntax: NonNullable<Outline['syntax']>) => `syntax error${syntax.line ? ` at line ${syntax.line}` : ''}: ${syntax.message}`;

/** The line a syntax error is on, quoted as it is on disk, where Warp knows it. */
export const syntaxQuote = (syntax: Outline['syntax']) => syntax?.text ? [`line ${syntax.line}, exactly as on disk:`, capped(syntax.text, quotedChars)] : [];
