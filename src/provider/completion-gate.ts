import type { CompactionEntryDraft, ExtensionAPI, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { buildCheckpoint, cutOffReply } from './checkpoint.js';
import { pathOutline, stubsLeft, syntaxPhrase, writtenStubs } from './outline.js';
import { tinyWindow } from './small-window.js';

/**
 * A tiny window's model cannot see the file it wrote, so it declares a file done that still has parts to fill. Before
 * a tiny window's run settles, Warp looks at each file written since the user's last message. One with a STUB line the
 * session wrote, or one that does not parse, gets the run continued with a message saying so, at most `gateLimit`
 * times per request, so something the model cannot fix never loops (docs/CONTEXT_RECOVERY.md, "Tiny windows").
 * Warp asks for nothing it is not certain of; whether the work is right is the model's to check with its tools.
 *
 * A run also ends when the window's limit cuts its last reply off: the runtime's passes are used up and Pi's one
 * compact-and-retry is spent, has nothing to compact, or is skipped (it takes a reply made in the same millisecond as
 * Warp's checkpoint for an older one). A reply cut off while writing a tool call took no step, and one cut off with
 * work unfinished on disk left it so; both are certain. The run is continued from a checkpoint that keeps nothing
 * before it, so the reply has all the room the window can give, and that says what happened (checkpoint.ts).
 */

const gateType = 'warp-gate';
/** Times one user request may be sent back to finish its files. */
export const gateLimit = 2;

/** The files written or edited since the last user message, and the gate messages sent since. */
function sinceLastRequest(entries: readonly SessionEntry[]): { files: string[]; gates: number } {
  const files = new Set<string>();
  let gates = 0;
  for (let at = entries.length - 1; at >= 0; at--) {
    const entry = entries[at]!;
    if (entry.type === 'custom_message' && entry.customType === gateType) gates++;
    if (entry.type !== 'message') continue;
    if (entry.message.role === 'user') break;
    if (entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content) {
      const file = part.type === 'toolCall' && (part.name === 'write' || part.name === 'edit') ? part.arguments.path ?? part.arguments.file_path : undefined;
      if (typeof file === 'string') files.add(file);
    }
  }
  return { files: [...files], gates };
}

/** What is unfinished in `files` on disk, one line per file, or nothing when they are done as far as Warp can tell. */
export function unfinished(cwd: string, files: readonly string[], written: ReadonlySet<string>): string | undefined {
  const lines = files.flatMap(file => {
    const found = pathOutline(cwd, file);
    if (!found) return [];
    const stubs = stubsLeft(found, written);
    const left = [...(found.syntax ? [syntaxPhrase(found.syntax)] : []), ...(stubs.length ? [`${stubs.length} STUB line${stubs.length === 1 ? '' : 's'} left, at ${stubs.map(stub => stub.line).join(', ')}`] : [])];
    return left.length ? [`${file}: ${left.join('; ')}`] : [];
  });
  return lines.length ? lines.join('\n') : undefined;
}

export function registerCompletionGate(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('agent_before_settle', (event, ctx) => {
    if (event.outcome !== 'completed' || ctx.model?.provider !== 'warp') return;
    const configured = model(ctx.model.id);
    if (!configured || !tinyWindow(configured.contextWindow)) return;
    // The branch, not the context: Pi's retry leaves the reply it could not recover out of the context.
    const branch = ctx.sessionManager.getBranch(), last = [...branch].reverse().find(entry => entry.type === 'message');
    if (last?.type !== 'message' || last.message.role !== 'assistant' || last.message.content.some(part => part.type === 'toolCall')) return;
    const cut = cutOffReply(branch);
    if (!cut && last.message.stopReason !== 'stop') return;
    const { files, gates } = sinceLastRequest(branch);
    if (gates >= gateLimit) return;
    const left = unfinished(ctx.cwd, files, writtenStubs(branch));
    if (!left && cut?.lost === undefined) return;
    const checkpoint: CompactionEntryDraft[] = cut ? [{ type: 'compaction', ...buildCheckpoint(ctx.cwd, branch, configured.contextWindow, 0, false) }] : [];
    return {
      entries: [...event.entries, ...checkpoint, { type: 'custom_message', customType: gateType, display: true,
        content: left ? `[Warp: the work is not finished. On disk:\n${left}\nFinish these, then say you are done.]`
          : '[Warp: the step your last reply was writing did not happen. Take it again, in smaller parts.]' }],
      continue: true,
    };
  });
}
