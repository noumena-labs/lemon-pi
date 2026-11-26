import { readFileSync } from 'node:fs';
import { basename, resolve } from 'node:path';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { checkable, fileFacts, problems, sound, stubsLeft } from './file-facts.js';
import { smallWindow, tinyWindow } from './small-window.js';

/**
 * In a small window a file is written in parts, each from a checkpoint rather than the code already written, so a
 * part can call a helper no part defines, read a field no part sets, or define something twice. After each write and
 * edit Warp states what the file on disk holds (file-facts.ts), and what an HTML page with no stub left threw when
 * Warp ran it (page-run.ts); a tiny window gets the short form, since its checkpoints hold the whole view
 * (file-view.ts). After an edit that matched nothing, Warp quotes the lines it was
 * closest to.
 */

/** Characters of defined names a check lists. */
const definesChars = 600;
/** Names never used that a tiny window's check lists. */
const unusedNames = 8;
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
  const notes = [...(facts.syntax ? [] : [sound(facts)]), ...problems(facts), ...(stubs ? [stubs] : []), ...(listed ? [`defines ${listed}`] : [])];
  return `[Warp check of ${basename(file)}: ${notes.join('; ')}.]`;
}

/**
 * Warp's check for a tiny window: the file's length, the stubs left and its problems, without the names it defines.
 * It stays in the history until the next checkpoint, whose file view has the names. Once a page has no stub left it
 * names what nothing uses: `never used: startGame, launch` is how a model found that a finished page had no
 * listeners. A script may be used from another file, so only an HTML page is told.
 */
export function checkNote(file: string, text: string): string | undefined {
  const facts = fileFacts(file, text);
  if (!facts) return undefined;
  const stubs = stubsLeft(facts);
  const notes = [`${facts.lines} lines`, ...(facts.syntax ? [] : [sound(facts)]), ...(stubs ? [stubs] : ['no stubs left']), ...problems(facts),
    ...(!stubs && facts.unused.length && /\.html?$/i.test(file) ? [`never used: ${facts.unused.slice(0, unusedNames).join(', ')}${facts.unused.length > unusedNames ? ', …' : ''}`] : [])];
  return `[Warp check of ${basename(file)}: ${notes.join('; ')}.]`;
}

/** Warp's check of a file on disk, short for a tiny window, or nothing for a file it does not check or cannot read. */
export function checkPath(cwd: string, file: string, short = false): string | undefined {
  if (!checkable(file)) return undefined;
  try { return (short ? checkNote : checkFile)(file, readFileSync(resolve(cwd, file), 'utf8')); } catch { return undefined; }
}

const words = (line: string) => new Set(line.match(/[A-Za-z_$][\w$]*|\d+/g) ?? []);

/**
 * Where an edit's old text that matched nothing comes closest in the file: the lines whose first line equals its
 * first line once trimmed, else the line sharing the most words with it. Quoted whole, so the next edit can copy them.
 */
export function editMissHint(file: string, text: string, edits: readonly { oldText?: unknown }[], applied?: readonly number[]): string | undefined {
  const lines = text.split('\n').map(line => line.replace(/\r$/, ''));
  const hints: string[] = [];
  for (const [index, edit] of edits.entries()) {
    if (typeof edit.oldText !== 'string' || !edit.oldText || text.split(edit.oldText).length === 2) continue;
    const wanted = edit.oldText.split('\n').map(line => line.replace(/\r$/, ''));
    const first = wanted.find(line => line.trim())?.trim();
    const exact = first ? lines.flatMap((line, at) => line.trim() === first ? [at] : []) : [];
    let start = exact[0];
    if (first && start === undefined) {
      const target = words(first);
      let best = 0;
      for (const [at, line] of lines.entries()) {
        const have = words(line), shared = [...target].filter(word => have.has(word)).length;
        const score = shared / Math.max(1, new Set([...target, ...have]).size);
        if (score > best) { best = score; start = at; }
      }
      if (best < 0.2) start = undefined;
    }
    if (start === undefined) {
      // Nothing in the file is close. An edit left out of a call that was applied in part is still named.
      if (applied) hints.push(`edits[${index}] matched nothing in the file`);
      continue;
    }
    const quoted = lines.slice(start, start + Math.min(hintLines, Math.max(1, wanted.length))).map(line => line.length > hintLineChars ? `${line.slice(0, hintLineChars - 1)}…` : line);
    const repeated = text.split(edit.oldText).length > 2;
    const where = exact.length > 1 ? `its first line is at lines ${exact.map(at => at + 1).join(', ')}${repeated ? '; add a neighbouring line to make it unique' : ''}. Lines ${start + 1}–${start + quoted.length}` : `the closest lines are ${start + 1}–${start + quoted.length}`;
    hints.push(`edits[${index}] ${repeated ? 'matched more than once' : 'matched nothing exactly'}; ${where}:\n${quoted.join('\n')}`);
  }
  if (!hints.length) return undefined;
  return applied ? `[Warp: applied only ${applied.map(at => `edits[${at}]`).join(', ')}. In ${basename(file)}, ${hints.join('\n')}\nSend what was left out again, with oldText copied exactly from the file.]`
    : `[Warp: in ${basename(file)}, ${hints.join('\n')}\nCopy oldText exactly from the file.]`;
}

/** The lines an edit's old text may lose from its start and its end when the file has them nowhere: fewest first, two at most. */
const edgeCuts = [[0, 1], [1, 0], [0, 2], [1, 1], [2, 0]] as const;

/** A line's code without its comments and spacing, and the least of it that tells one line from another. */
const codeOf = (line: string) => line.replace(/\/\*.*?\*\/|\/\/.*$/g, '').replace(/\s+/g, ''), codeChars = 8;

/** Text without what Pi's edit overlooks when it matches (spacing, the style of quotes and dashes): what differs after this cannot match. */
const squashed = (text: string) => text.normalize('NFKC').replace(/[\s'"`‘-‟‐-―−-]/g, '');

/**
 * For a small-window Warp model: adds Warp's check to each successful write and edit (its short form in a tiny
 * window), and the closest lines to each edit that matched nothing.
 */
export function registerFileCheck(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  // Pi applies an edit's parts all or none. A tiny window's model edits lines it last saw before a checkpoint, so one
  // part of three often cannot match, and sending all three again took a run seven turns. There, the parts that
  // match exactly are applied and the result says which were left out, with the lines they were closest to. A part
  // Pi might still match loosely leaves the call as it was.
  //
  // Two slips of that memory leave no doubt about what the model means, and are mended rather than refused. It
  // quotes a stub with the comment worded differently: a line whose code is one line's of the file is that line. And
  // it ends an oldText with a line it believes it wrote: eleven stub lines and then `requestAnimationFrame(loop);`,
  // which the file never had, cost a 3,200-token edit of eleven functions. So a part whose first or last lines are
  // nowhere in the file, in code or in full, is matched without them; its newText goes in whole, since it holds what
  // the model meant to stand there.
  const partial = new Map<string, { edits: { oldText?: unknown }[]; applied: number[]; mended: string[]; text: string }>();
  pi.on('tool_call', (event, ctx) => {
    if (event.toolName !== 'edit' || ctx.model?.provider !== 'warp') return;
    const configured = model(ctx.model.id), input = event.input as { path?: unknown; file_path?: unknown; edits?: unknown };
    const file = input.path ?? input.file_path;
    if (!configured || !tinyWindow(configured.contextWindow) || typeof file !== 'string' || !Array.isArray(input.edits)) return;
    let text: string;
    try { text = readFileSync(resolve(ctx.cwd, file), 'utf8').replaceAll('\r\n', '\n'); } catch { return; }
    const edits = input.edits as { oldText?: unknown }[], flat = squashed(text), mended: string[] = [];
    const whole = text.split('\n'), exact = new Set(whole), byCode = new Map<string, string[]>();
    for (const line of whole) if (codeOf(line).length >= codeChars) byCode.set(codeOf(line), [...byCode.get(codeOf(line)) ?? [], line]);
    const fits = edits.map((edit, index) => {
      const old = typeof edit.oldText === 'string' ? edit.oldText.replaceAll('\r\n', '\n') : '';
      const count = old ? text.split(old).length - 1 : 0;
      if (count === 1) return edit;
      if (count > 1 || !old) return 'no';
      if (flat.includes(squashed(old))) return 'maybe';
      const lines = old.split('\n').map(line => exact.has(line) || byCode.get(codeOf(line))?.length !== 1 ? line : byCode.get(codeOf(line))![0]!);
      if (text.split(lines.join('\n')).length === 2) {
        mended.push(`edits[${index}] was matched by its code: a comment in its oldText is worded differently in the file`);
        return { ...edit, oldText: lines.join('\n') };
      }
      const absent = (line: string) => squashed(line) !== '' && !flat.includes(squashed(line)) && !byCode.has(codeOf(line));
      for (const [head, tail] of edgeCuts) {
        const rest = lines.slice(head, lines.length - tail).join('\n'), cut = [...lines.slice(0, head), ...lines.slice(lines.length - tail)];
        if (!rest.trim() || !cut.every(absent) || text.split(rest).length !== 2) continue;
        mended.push(`edits[${index}] was applied without ${cut.length > 1 ? 'these lines' : 'this line'} of its oldText, which ${cut.length > 1 ? 'are' : 'is'} not in the file: ${cut.map(line => line.trim()).join(' | ')}`);
        return { ...edit, oldText: rest };
      }
      return 'no';
    });
    if (fits.includes('maybe') || fits.every(fit => fit === 'no') || (!fits.includes('no') && !mended.length)) return;
    const applied = fits.flatMap((fit, at) => typeof fit === 'string' ? [] : [at]);
    partial.set(event.toolCallId, { edits: fits.map((fit, at) => typeof fit === 'string' ? edits[at]! : fit), applied: fits.includes('no') ? applied : [], mended, text });
    input.edits = fits.filter(fit => typeof fit !== 'string');
  });
  pi.on('tool_result', async (event, ctx) => {
    if ((event.toolName !== 'write' && event.toolName !== 'edit') || ctx.model?.provider !== 'warp') return;
    const configured = model(ctx.model.id);
    const file = event.input.path ?? event.input.file_path;
    const left = partial.get(event.toolCallId);
    partial.delete(event.toolCallId);
    if (!configured || !smallWindow(configured.contextWindow) || typeof file !== 'string') return;
    let note: string | undefined;
    if (event.isError) {
      if (event.toolName !== 'edit' || !event.content.some(part => part.type === 'text' && /Could not find|must be unique/.test(part.text))) return;
      const input = event.input as { edits?: unknown; oldText?: unknown };
      const edits = left?.edits ?? (Array.isArray(input.edits) ? input.edits as { oldText?: unknown }[] : [{ oldText: input.oldText }]);
      try { note = editMissHint(file, readFileSync(resolve(ctx.cwd, file), 'utf8'), edits); } catch { return; }
    } else note = [...(left?.mended.length ? [`[Warp: ${left.mended.join('\n')}]`] : []), ...(left?.applied.length ? [editMissHint(file, left.text, left.edits, left.applied)] : []),
      checkPath(ctx.cwd, file, tinyWindow(configured.contextWindow))].filter(Boolean).join('\n') || undefined;
    return note ? { content: [...event.content, { type: 'text', text: note }] } : undefined;
  });
}
