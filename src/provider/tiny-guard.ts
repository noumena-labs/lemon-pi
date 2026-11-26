import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { tinyCharsPerToken, tinyWindow } from './small-window.js';

/**
 * Everything a tiny window's history holds stays in it as it was made until the next checkpoint (checkpoint.ts), so
 * what enters it is bounded when it is made. The results of one turn share a sixth of the window: a read returns the
 * lines that fit, whole, and Pi says where to read on; other output keeps its first whole lines. A read whose exact
 * lines are already in the request is refused once, since the model then has them and reading them again was how a
 * run spent 23 turns in a row changing nothing (docs/CONTEXT_RECOVERY.md, "Tiny windows").
 */

/** What Warp's own notes start with; never code for the model to write. */
export const warpMark = '[Warp:';
const warpNote = /^\s*\[Warp(?::| check of | file view)/;
/** The share of a tiny window the results of one turn may take: a sixth. */
const turnShare = 6;
/** Characters below which what is left of a turn's share is not worth a read. */
const leastRead = 200;

export const turnChars = (contextWindow: number) => Math.floor(contextWindow / turnShare * tinyCharsPerToken);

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

/** `text` cut to its first whole lines within `chars`, with how many of its lines are shown; unchanged when it fits. */
export function fitOutput(text: string, chars: number): string {
  if (text.length <= chars) return text;
  const lines = text.split('\n'), shown = linesThatFit(lines, 1, lines.length, chars);
  return `${lines.slice(0, shown).join('\n').slice(0, Math.max(chars, leastRead))}\n${warpMark} the first ${shown.toLocaleString('en-US')} of ${lines.length.toLocaleString('en-US')} lines; this window holds no more of one step's output.]`;
}

/** For tiny-window Warp models: bounds each turn's results, refuses a read of lines already in the request, and refuses code that copies a Warp note. */
export function registerTinyGuards(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  const tiny = (ctx: { model?: { provider: string; id: string } }) => {
    if (ctx.model?.provider !== 'warp') return undefined;
    const configured = model(ctx.model.id);
    return configured && tinyWindow(configured.contextWindow) ? configured : undefined;
  };
  // Characters this turn's results have taken, and the reads refused once, which pass when asked again.
  let spent = 0;
  const refused = new Set<string>();
  pi.on('turn_start', () => { spent = 0; });
  pi.on('tool_call', (event, ctx) => {
    const configured = tiny(ctx);
    if (!configured) return;
    if (event.toolName === 'write' || event.toolName === 'edit') {
      const input = event.input as { content?: unknown; newText?: unknown; edits?: unknown };
      const texts = [input.content, input.newText, ...(Array.isArray(input.edits) ? input.edits.map(edit => (edit as { newText?: unknown }).newText) : [])];
      if (texts.some(code => typeof code === 'string' && warpNote.test(code)))
        return { block: true, reason: `${warpMark} text starting [Warp is a note from Warp, not code. Write the real code.]` };
      return;
    }
    if (event.toolName !== 'read') return;
    const input = event.input as { path?: unknown; offset?: unknown; limit?: unknown };
    if (typeof input.path !== 'string') return;
    let lines: string[];
    try { lines = readFileSync(resolve(ctx.cwd, input.path), 'utf8').replaceAll('\r', '').split('\n'); } catch { return; }
    if (lines.at(-1) === '') lines.pop();
    const from = typeof input.offset === 'number' && input.offset > 0 ? Math.floor(input.offset) : 1;
    const asked = typeof input.limit === 'number' && input.limit > 0 ? Math.floor(input.limit) : lines.length;
    const left = turnChars(configured.contextWindow) - spent;
    if (left < leastRead) return { block: true, reason: `${warpMark} this step's reads already fill what the window holds of one step. Read ${input.path} from line ${from} in your next step.]` };
    const fit = linesThatFit(lines, from, asked, left);
    if (!fit) return;
    const slice = lines.slice(from - 1, from - 1 + fit).join('\n');
    const key = `${input.path}:${from}:${fit}`;
    if (slice.trim() && !refused.has(key) && ctx.sessionManager.buildSessionProjection().messages.some(message =>
      message.role === 'toolResult' && !message.isError && message.content.some(part => part.type === 'text' && part.text.replaceAll('\r', '').includes(slice)))) {
      refused.add(key);
      return { block: true, reason: `${warpMark} lines ${from}–${from + fit - 1} of ${input.path} are already above, from your earlier read, and the file has not changed. Act on them now: edit, or read other lines.]` };
    }
    refused.delete(key);
    spent += slice.length;
    // Pi's read then says how many lines follow and the offset to continue from.
    if (from - 1 + fit < lines.length || typeof input.limit === 'number') input.limit = fit;
  });
  pi.on('tool_result', (event, ctx) => {
    const configured = tiny(ctx);
    if (!configured || event.toolName === 'write' || event.toolName === 'edit' || event.toolName === 'read') return;
    const output = event.content.map(part => part.type === 'text' ? part.text : '').join('');
    if (event.content.some(part => part.type !== 'text')) return;
    const fitted = fitOutput(output, Math.max(leastRead, turnChars(configured.contextWindow) - spent));
    spent += fitted.length;
    return fitted === output ? undefined : { content: [{ type: 'text', text: fitted }] };
  });
}
