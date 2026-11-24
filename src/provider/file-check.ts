import { readFileSync } from 'node:fs';
import { basename, resolve } from 'node:path';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { checkable, fileFacts, problems, stubsLeft } from './file-facts.js';
import { smallWindow, tinyWindow } from './small-window.js';

/**
 * In a small window a file is written in parts, each from a checkpoint rather than the code already written, so a
 * part can call a helper no part defines, read a field no part sets, or define something twice. After each write and
 * edit Warp states what the file on disk holds (file-facts.ts); a tiny window gets the same facts in its file view on
 * every request instead (file-view.ts). After an edit that matched nothing, Warp quotes the lines it was closest to.
 */

/** Characters of defined names a check lists. */
const definesChars = 600;
/** Lines of the file an edit-miss hint quotes, and characters per line. */
const hintLines = 6, hintLineChars = 160;

/** Warp's check of a file's text, or nothing for a file it does not check. */
export function checkFile(file: string, text: string): string | undefined {
  const facts = fileFacts(file, text);
  if (!facts) return undefined;
  const unique = [...new Set(facts.functions.map(entry => entry.name))];
  let listed = '';
  for (const [at, name] of unique.entries()) {
    if (listed.length + name.length > definesChars) { listed += `, and ${unique.length - at} more`; break; }
    listed += (listed ? ', ' : '') + name;
  }
  const stubs = stubsLeft(facts);
  const notes = [...(facts.syntax ? [] : ['syntax OK']), ...problems(facts), ...(stubs ? [stubs] : []), ...(listed ? [`defines ${listed}`] : [])];
  return `[Warp check of ${basename(file)}: ${notes.join('; ')}.]`;
}

/** Warp's check of a file on disk, or nothing for a file it does not check or cannot read. */
export function checkPath(cwd: string, file: string): string | undefined {
  if (!checkable(file)) return undefined;
  try { return checkFile(file, readFileSync(resolve(cwd, file), 'utf8')); } catch { return undefined; }
}

const words = (line: string) => new Set(line.match(/[A-Za-z_$][\w$]*|\d+/g) ?? []);

/**
 * Where an edit's old text that matched nothing comes closest in the file: the lines whose first line equals its
 * first line once trimmed, else the line sharing the most words with it. Quoted whole, so the next edit can copy them.
 */
export function editMissHint(file: string, text: string, edits: readonly { oldText?: unknown }[]): string | undefined {
  const lines = text.split('\n').map(line => line.replace(/\r$/, ''));
  const hints: string[] = [];
  for (const [index, edit] of edits.entries()) {
    if (typeof edit.oldText !== 'string' || !edit.oldText || text.split(edit.oldText).length === 2) continue;
    const wanted = edit.oldText.split('\n').map(line => line.replace(/\r$/, ''));
    const first = wanted.find(line => line.trim())?.trim();
    if (!first) continue;
    const exact = lines.flatMap((line, at) => line.trim() === first ? [at] : []);
    let start = exact[0];
    if (start === undefined) {
      const target = words(first);
      let best = 0;
      for (const [at, line] of lines.entries()) {
        const have = words(line), shared = [...target].filter(word => have.has(word)).length;
        const score = shared / Math.max(1, new Set([...target, ...have]).size);
        if (score > best) { best = score; start = at; }
      }
      if (start === undefined || best < 0.2) continue;
    }
    const quoted = lines.slice(start, start + Math.min(hintLines, Math.max(1, wanted.length))).map(line => line.length > hintLineChars ? `${line.slice(0, hintLineChars - 1)}…` : line);
    const repeated = text.split(edit.oldText).length > 2;
    const where = exact.length > 1 ? `its first line is at lines ${exact.map(at => at + 1).join(', ')}${repeated ? '; add a neighbouring line to make it unique' : ''}. Lines ${start + 1}–${start + quoted.length}` : `the closest lines are ${start + 1}–${start + quoted.length}`;
    hints.push(`edits[${index}] ${repeated ? 'matched more than once' : 'matched nothing exactly'}; ${where}:\n${quoted.join('\n')}`);
  }
  return hints.length ? `[Warp: in ${basename(file)}, ${hints.join('\n')}\nCopy oldText exactly from the file.]` : undefined;
}

/**
 * For a small-window Warp model: adds Warp's check to each successful write and edit (left to the file view in a tiny
 * window), and the closest lines to each edit that matched nothing.
 */
export function registerFileCheck(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('tool_result', async (event, ctx) => {
    if ((event.toolName !== 'write' && event.toolName !== 'edit') || ctx.model?.provider !== 'warp') return;
    const configured = model(ctx.model.id);
    const file = event.input.path ?? event.input.file_path;
    if (!configured || !smallWindow(configured.contextWindow) || typeof file !== 'string') return;
    let note: string | undefined;
    if (event.isError) {
      if (event.toolName !== 'edit' || !event.content.some(part => part.type === 'text' && /Could not find|must be unique/.test(part.text))) return;
      const input = event.input as { edits?: unknown; oldText?: unknown };
      const edits = Array.isArray(input.edits) ? input.edits as { oldText?: unknown }[] : [{ oldText: input.oldText }];
      try { note = editMissHint(file, readFileSync(resolve(ctx.cwd, file), 'utf8'), edits); } catch { return; }
    } else if (!tinyWindow(configured.contextWindow)) note = checkPath(ctx.cwd, file);
    return note ? { content: [...event.content, { type: 'text', text: note }] } : undefined;
  });
}
