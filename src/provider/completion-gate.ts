import type { CompactionEntryDraft, ExtensionAPI, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { diagnosticTrace } from '../telemetry/trace.js';
import { buildCheckpoint, cutOffReply } from './checkpoint.js';
import { pathOutline, stubsLeft, stubsPhrase, syntaxPhrase, writtenStubs } from './outline.js';
import { escalationReason, smallWindowEscalated } from './small-window.js';

/**
 * A tiny window's model cannot see the file it wrote, so it declares a file done that still has parts to fill. Before
 * a tiny window's (or escalated 16K–32K window's) run settles, Warp looks at each file written since the user's last
 * message. One with a STUB line the session wrote, or one that does not parse, gets the run continued with a message
 * saying so, at most `gateLimit` times per request, so something the model cannot fix never loops.
 *
 * A run also ends when the window's limit cuts its last reply off: the runtime's passes are used up and Pi's one
 * compact-and-retry is spent, has nothing to compact, or is skipped (it takes a reply made in the same millisecond as
 * Warp's checkpoint for an older one). A reply cut off while writing a tool call took no step, and one cut off with
 * work unfinished on disk left it so; both are certain. Cut-off recoveries are counted separately from unfinished-file
 * gates and reset after a successful file edit, so an early cut-off never disables the completion gate later in a long
 * session (docs/DESIGN.md).
 *
 * In a larger window a cut-off reply is nearly always reasoning that never reached a step. Pi retries it at most
 * once, and not at all when the reply hit the model's own output limit or there is nothing to compact. Warp then
 * leaves the reply out of the context, says what happened and continues the run.
 */

const gateType = 'warp-gate';
const cutoffGateType = 'warp-gate-cutoff';
/** Times one user request may be sent back to finish its files, or consecutively after cut-off replies without progress. */
const gateLimit = 2;
const lostStep = '[Warp: the step your last reply was writing did not happen. Take it again, in smaller parts.]';
const thoughtTooLong = '[Warp: your last reply reached its length limit while still thinking, so it was cut off and removed, and no step was taken. Think briefly, then take the next step with a tool call. Work out the rest in later steps.]';

/**
 * The files written or edited since the last user message, the unfinished-file gates sent since, and the cut-off
 * recovery gates sent since the latest successful file edit (or since the last user message).
 */
function sinceLastRequest(entries: readonly SessionEntry[]): { files: string[]; unfinishedGates: number; cutoffGates: number } {
  const files = new Set<string>();
  const failed = new Set<string>();
  let unfinishedGates = 0, cutoffGates = 0, seenProgress = false;
  for (let at = entries.length - 1; at >= 0; at--) {
    const entry = entries[at]!;
    if (entry.type === 'custom_message') {
      if (entry.customType === gateType) unfinishedGates++;
      else if (entry.customType === cutoffGateType && !seenProgress) cutoffGates++;
      continue;
    }
    if (entry.type !== 'message') continue;
    if (entry.message.role === 'user') break;
    if (entry.message.role === 'toolResult') {
      if (entry.message.isError) failed.add(entry.message.toolCallId);
      continue;
    }
    if (entry.message.role !== 'assistant') continue;
    for (const part of entry.message.content) {
      if (part.type !== 'toolCall' || (part.name !== 'write' && part.name !== 'edit')) continue;
      const file = part.arguments.path ?? part.arguments.file_path;
      if (typeof file === 'string') files.add(file);
      if (!failed.has(part.id)) seenProgress = true;
    }
  }
  return { files: [...files], unfinishedGates, cutoffGates };
}

/** The cut-off recoveries sent since the last tool call that ran, or since the last user message. */
function recoveriesInARow(entries: readonly SessionEntry[]): number {
  let sent = 0;
  for (const entry of [...entries].reverse()) {
    if (entry.type === 'custom_message' && entry.customType === cutoffGateType) sent++;
    else if (entry.type === 'message' && (entry.message.role === 'user' || entry.message.role === 'toolResult')) break;
  }
  return sent;
}

/** What is unfinished in `files` on disk, one line per file, or nothing when they are done as far as Warp can tell. */
export function unfinished(cwd: string, files: readonly string[], written: ReadonlySet<string>): string | undefined {
  const lines = files.flatMap(file => {
    const found = pathOutline(cwd, file);
    if (!found) return [];
    const stubs = stubsLeft(found, written);
    const left = [...(found.syntax ? [syntaxPhrase(found.syntax)] : []), ...(stubs.length ? [stubsPhrase(stubs)] : [])];
    return left.length ? [`${file}: ${left.join('; ')}`] : [];
  });
  return lines.length ? lines.join('\n') : undefined;
}

export function registerCompletionGate(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('agent_before_settle', (event, ctx) => {
    if (event.outcome !== 'completed' || ctx.model?.provider !== 'warp') return;
    const configured = model(ctx.model.id);
    if (!configured) return;
    // The branch, not the context: Pi's retry leaves the reply it could not recover out of the context.
    const branch = ctx.sessionManager.getBranch();
    const last = [...branch].reverse().find(entry => entry.type === 'message');
    if (last?.type !== 'message' || last.message.role !== 'assistant' || last.message.content.some(part => part.type === 'toolCall')) return;
    const cut = cutOffReply(branch);
    if (!smallWindowEscalated(branch, configured.contextWindow)) {
      // Text without a lost call is an answer the user has read in part: it stays.
      const answered = last.message.content.some(part => part.type === 'text' && part.text.trim());
      if (!cut || (answered && cut.lost === undefined) || recoveriesInARow(branch) >= gateLimit) return;
      return {
        entries: [...event.entries, { type: 'context_edit', targetId: last.id, replacement: null },
          { type: 'custom_message', customType: cutoffGateType, display: true, content: cut.lost === undefined ? thoughtTooLong : lostStep }],
        continue: true,
      };
    }
    if (!cut && last.message.stopReason !== 'stop') return;
    const { files, unfinishedGates, cutoffGates } = sinceLastRequest(branch);
    if (cut ? cutoffGates >= gateLimit : unfinishedGates >= gateLimit) return;
    const left = unfinished(ctx.cwd, files, writtenStubs(branch));
    if (!left && cut?.lost === undefined) return;
    const escalated = escalationReason(branch, configured.contextWindow);
    if (escalated) diagnosticTrace('small-window-escalated', { reason: escalated, contextWindow: configured.contextWindow, gate: cut ? cutoffGateType : gateType });
    const checkpoint: CompactionEntryDraft[] = cut ? [{ type: 'compaction', ...buildCheckpoint(ctx.cwd, branch, configured.contextWindow) }] : [];
    return {
      entries: [...event.entries, ...checkpoint, { type: 'custom_message', customType: cut ? cutoffGateType : gateType, display: true,
        content: left ? `[Warp: the work is not finished. On disk:\n${left}\nFinish these, then say you are done.]`
          : lostStep }],
      continue: true,
    };
  });
}
