import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import vm from 'node:vm';
import type { SessionEntry } from '@earendil-works/pi-coding-agent';

/**
 * A small window cannot hold the file a task is working on, so Warp shows the model an outline of it: the lines that
 * define something, each with its number (and span when multi-line), and the lines still to fill. Every line is quoted
 * from the file as it is on disk, in any language; nothing is inferred from it, so nothing Warp says about a file can
 * be false. A rule that misses costs one line too many or too few (docs/CONTEXT_RECOVERY.md, "Outline").
 */

export interface Outline {
  lines: number;
  /** Whether Warp compiled or validated the file: JavaScript it can be certain about, or JSON. */
  checked: boolean;
  /** The first syntax error of a checked file, with the line it is on as that line is on disk. */
  syntax?: { line?: number; message: string; text?: string };
  /** The lines marked STUB, whole, as an edit's oldText needs them. */
  stubs: { line: number; text: string }[];
  /**
   * The lines that define something. `endLine` is the 1-based closing line of a multi-line definition when structurally
   * clear. `value` marks a top-level name given a value; `whole` is such a value's literal on one line when it closes
   * within a few lines, so the fields of a shared object show. `nested` marks an indented line.
   */
  entries: { line: number; endLine?: number; text: string; nested: boolean; value: boolean; whole?: string }[];
}

/** The word that marks a line as still to fill. */
export const stubMark = /\bSTUB\b/;
/** Files larger than this are listed by name and size only. */
const outlineBytes = 400_000;
/** Lines within which a top-level value's literal must close to be shown on one line. */
const literalLines = 12;
/** Single-line definitions longer than this collapse to their signature header up to `{` so inline bodies do not crowd the view. */
const compactHeaderChars = 100;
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

/** Leading indentation width of `line`, counting a tab as four spaces. */
function indentOf(line: string): number {
  let width = 0;
  for (const char of line) {
    if (char === ' ') width++;
    else if (char === '\t') width += 4;
    else break;
  }
  return width;
}

/** How many more brackets `line` opens than it closes. */
function opened(line: string): number {
  let depth = 0;
  for (const char of line) { if ('([{'.includes(char)) depth++; else if (')]}'.includes(char)) depth--; }
  return depth;
}

/** Net `{` minus `}` on `line`, ignoring simple single/double/template strings and `//` line comments. */
function braceDelta(line: string): { delta: number; hasOpen: boolean } {
  let delta = 0, hasOpen = false, quote: string | undefined, escape = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]!;
    if (quote) {
      if (escape) { escape = false; continue; }
      if (ch === '\\') { escape = true; continue; }
      if (ch === quote) quote = undefined;
      continue;
    }
    if (ch === '/' && line[i + 1] === '/') break;
    if (ch === '\'' || ch === '"' || ch === '`') { quote = ch; continue; }
    if (ch === '{') { delta++; hasOpen = true; }
    else if (ch === '}') delta--;
  }
  return { delta, hasOpen };
}

/** 1-based closing line of a multi-line definition starting at 0-based `start`, or undefined for single-line / ambiguous blocks. */
function definitionEnd(lines: readonly string[], start: number): number | undefined {
  const line = lines[start]!, body = line.trim();
  const first = braceDelta(line);
  if (first.hasOpen) {
    if (first.delta <= 0) return undefined;
    let depth = first.delta;
    for (let at = start + 1; at < lines.length; at++) {
      depth += braceDelta(lines[at]!).delta;
      if (depth <= 0) return at + 1;
    }
    return undefined;
  }
  // Indentation-delimited block (e.g. Python `def ...:` / `class ...:`): strip trailing `#` comment before checking `:`.
  if (!/:(?:\s*#.*)?$/.test(body)) return undefined;
  const base = indentOf(line);
  let last = start;
  for (let at = start + 1; at < lines.length; at++) {
    const trimmed = lines[at]!.trim();
    if (!trimmed) continue;
    if (indentOf(lines[at]!) <= base) break;
    last = at;
  }
  return last > start ? last + 1 : undefined;
}

/** For a huge minified single-line definition (`> compactHeaderChars`), keep only its signature up to `{`. */
function compactDefinition(body: string): string {
  if (body.length <= compactHeaderChars) return body;
  const brace = body.indexOf('{');
  if (brace > 0 && brace < compactHeaderChars - 4) return `${body.slice(0, brace + 1)} …`;
  return body;
}

interface ScriptPart { code: string; line: number; endLine: number; baseIndent: number }

/** The scripts of a file that Warp can compile as JavaScript and be right about, with line span and base indentation. */
function scripts(file: string, text: string): ScriptPart[] {
  if (/\.c?js$/i.test(file)) {
    if (/^\s*(?:import|export)\b/m.test(text)) return [];
    return [{ code: text, line: 1, endLine: text.split('\n').length, baseIndent: 0 }];
  }
  if (!/\.html?$/i.test(file)) return [];
  return [...text.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)]
    .filter(match => !/\bsrc\s*=/i.test(match[1]!) && (!/\btype\s*=/i.test(match[1]!) || /\btype\s*=\s*["']?(?:text|application)\/(?:java|ecma)script["']?/i.test(match[1]!)) && !/^\s*(?:import|export)\b/m.test(match[2]!))
    .map(match => {
      const code = match[2]!;
      const start = text.slice(0, match.index! + match[0].indexOf('>') + 1).split('\n').length;
      const codeLines = code.split('\n').map(l => l.replace(/\r$/, ''));
      // Lines after the opening `<script>` tag determine the script's top-level indentation in an indented HTML file.
      const indents = codeLines.slice(1).filter(l => l.trim()).map(indentOf);
      const baseIndent = indents.length ? Math.min(...indents) : 0;
      return { code, line: start, endLine: start + codeLines.length - 1, baseIndent };
    });
}

function compilePart(code: string, line: number): { line?: number; message: string } | undefined {
  try { new vm.Script(code); return undefined; } catch (error) {
    const message = (error as Error).message;
    if (/await is only valid|Illegal return|Cannot use import|import\.meta|Unexpected token 'export'/.test(message)) return undefined;
    const at = /:(\d+)\s*$/m.exec(String((error as Error).stack).split('\n')[0] ?? '');
    return { ...(at ? { line: line + Number(at[1]) - 1 } : {}), message };
  }
}

/** The first syntax error among `parts`. An error that only a module or a function body explains is not one. */
function syntaxError(parts: readonly ScriptPart[]): Outline['syntax'] {
  for (const { code, line } of parts) {
    const first = compilePart(code, line);
    if (!first) continue;
    // A bare (uncommented) STUB line fails parsing first and would otherwise hide a real syntax error later in the file.
    if (first.line !== undefined) {
      const codeLines = code.split('\n');
      const local = codeLines[first.line - line];
      if (local && stubMark.test(local) && !comment.test(local.trim())) {
        const masked = codeLines.map(part => stubMark.test(part) && !comment.test(part.trim()) ? '/* STUB */' : part).join('\n');
        const real = compilePart(masked, line);
        if (real) return real;
      }
    }
    return first;
  }
  return undefined;
}

/** Validates JSON files with zero false positives. */
function jsonSyntaxError(text: string): Outline['syntax'] {
  try { JSON.parse(text); return undefined; } catch (error) {
    const message = (error as Error).message;
    const lineMatch = /\bline\s+(\d+)\b/i.exec(message);
    if (lineMatch) return { line: Number(lineMatch[1]), message };
    const posMatch = /\bposition\s+(\d+)\b/i.exec(message);
    if (posMatch) return { line: text.slice(0, Number(posMatch[1])).split('\n').length, message };
    return { message };
  }
}

/** The outline of a file's text. */
export function outline(file: string, text: string): Outline {
  const lines = text.split('\n').map(line => line.replace(/\r$/, ''));
  if (lines.at(-1) === '') lines.pop();
  const isJson = /\.json$/i.test(file);
  const parts = isJson ? [] : scripts(file, text);
  const syntax = isJson ? jsonSyntaxError(text) : syntaxError(parts);
  const at = syntax?.line ? lines[syntax.line - 1] : undefined;
  const result: Outline = { lines: lines.length, checked: isJson || parts.length > 0, ...(syntax ? { syntax: { ...syntax, ...(at?.trim() ? { text: at } : {}) } } : {}), stubs: [], entries: [] };
  const prose = markdown.test(file);
  let fenced = false, skipTo = 0;
  for (const [index, line] of lines.entries()) {
    const lineNo = index + 1;
    const body = line.trim();
    const script = parts.find(part => part.baseIndent > 0 && lineNo >= part.line && lineNo <= part.endLine);
    const nested = indentOf(line) > (script?.baseIndent ?? 0);
    if (stubMark.test(line)) { result.stubs.push({ line: lineNo, text: line }); continue; }
    if (!body || index < skipTo) continue;
    if (prose) {
      if (body.startsWith('```') || body.startsWith('~~~')) fenced = !fenced;
      else if (!fenced && /^#{1,6}\s+\S/.test(body)) result.entries.push({ line: lineNo, text: body, nested: false, value: false });
      continue;
    }
    if (comment.test(body)) continue;
    if (definition.test(body) || (signature.test(body) && !control.has(signature.exec(body)![1]!))) {
      const endLine = definitionEnd(lines, index);
      result.entries.push({ line: lineNo, ...(endLine ? { endLine } : {}), text: endLine ? body : compactDefinition(body), nested, value: false });
      continue;
    }
    if (nested || !assignment.test(body)) continue;
    // A literal that closes within a few lines is shown whole: the fields of a shared object are what parts written apart must agree on.
    let depth = opened(body), end = index;
    while (depth > 0 && end + 1 < lines.length && end - index < literalLines) depth += opened(lines[++end]!);
    const whole = end > index && depth <= 0 ? lines.slice(index, end + 1).map(part => part.trim()).join(' ') : undefined;
    if (whole) skipTo = end + 1;
    result.entries.push({ line: lineNo, text: body, nested: false, value: true, ...(whole ? { whole } : {}) });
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

/** Text payloads written or inserted by a `write` or `edit` tool call (`content`, `newText`, and `edits[].newText`). */
export function writtenTexts(args: Record<string, unknown>): string[] {
  const raw = [args.content, args.newText, ...(Array.isArray(args.edits) ? args.edits.map(edit => (edit as { newText?: unknown })?.newText) : [])];
  return raw.filter((value): value is string => typeof value === 'string');
}

/**
 * The STUB lines the session itself wrote, trimmed. Only these are asked for: a STUB comment that was in a repository
 * before the session is not the model's to fill.
 */
export function writtenStubs(entries: readonly SessionEntry[], also: readonly unknown[] = []): Set<string> {
  const found = new Set<string>();
  const call = (args: Record<string, unknown>) => {
    for (const text of writtenTexts(args)) for (const line of text.split('\n')) if (stubMark.test(line)) found.add(line.trim());
  };
  for (const entry of entries) {
    if (entry.type !== 'message' || entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content) if (part.type === 'toolCall' && (part.name === 'write' || part.name === 'edit')) call(part.arguments);
  }
  for (const args of also) if (args && typeof args === 'object') call(args as Record<string, unknown>);
  return found;
}

/** The stubs of an outline that the session wrote. */
export const stubsLeft = (found: Outline, written: ReadonlySet<string>) => found.stubs.filter(stub => written.has(stub.text.trim()));

/**
 * `text` within `chars`, ending in an ellipsis when it was cut. Never splits an identifier in half (which once turned
 * `else` into `els…` and sent a model grepping for a nonexistent `els` object).
 */
export function capped(text: string, chars: number): string {
  if (text.length <= chars) return text;
  let cut = text.slice(0, chars - 1);
  if (/[\w$]$/.test(cut) && /^[\w$]/.test(text.slice(chars - 1))) {
    const trimmed = cut.replace(/[\w$]+$/, '');
    if (trimmed.trim() && cut.length - trimmed.length <= 24) cut = trimmed;
  }
  return `${cut}…`;
}

/** How many stubs are left and where, naming the first `stubsNamed` by line. */
export const stubsPhrase = (stubs: Outline['stubs']) => `${stubs.length} STUB line${stubs.length === 1 ? '' : 's'} left, at ${stubs.slice(0, stubsNamed).map(stub => stub.line).join(', ')}${stubs.length > stubsNamed ? ', …' : ''}`;

/** A syntax error in one phrase. */
export const syntaxPhrase = (syntax: NonNullable<Outline['syntax']>) => `syntax error${syntax.line ? ` at line ${syntax.line}` : ''}: ${syntax.message}`;

/** The line a syntax error is on, quoted as it is on disk, where Warp knows it. */
export const syntaxQuote = (syntax: Outline['syntax']) => syntax?.text ? [`line ${syntax.line}, exactly as on disk:`, capped(syntax.text, quotedChars)] : [];
