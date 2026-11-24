import type { ExtensionAPI, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import { pathFacts, problems, stubsLeft } from './file-facts.js';
import { tinyWindow } from './small-window.js';

/**
 * A tiny window's model cannot see the file it wrote, so it declares a file done that does not run. Before a tiny
 * window's run settles, Warp checks each file written since the user's last message; one with stubs left or problems
 * found (file-facts.ts) gets the run continued with a message saying what to fix, at most `gateLimit` times per
 * request, so a problem the model cannot fix never loops (docs/CONTEXT_RECOVERY.md, "Tiny windows").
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
export function unfinished(cwd: string, files: readonly string[]): string | undefined {
  const lines = files.flatMap(file => {
    const facts = pathFacts(cwd, file);
    if (!facts) return [];
    const issues = [...(stubsLeft(facts) ? [stubsLeft(facts)!] : []), ...problems(facts)];
    return issues.length ? [`${file}: ${issues.join('; ')}`] : [];
  });
  return lines.length ? lines.join('\n') : undefined;
}

export function registerCompletionGate(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('agent_before_settle', (event, ctx) => {
    if (event.outcome !== 'completed' || ctx.model?.provider !== 'warp') return;
    const configured = model(ctx.model.id);
    if (!configured || !tinyWindow(configured.contextWindow)) return;
    const last = event.context.contextMessages.at(-1);
    if (last?.role !== 'assistant' || last.stopReason !== 'stop' || last.content.some(part => part.type === 'toolCall')) return;
    const { files, gates } = sinceLastRequest(ctx.sessionManager.getBranch());
    if (gates >= gateLimit) return;
    const left = unfinished(ctx.cwd, files);
    if (!left) return;
    return {
      entries: [...event.entries, { type: 'custom_message', customType: gateType, display: true,
        content: `[Warp: the work is not finished. Warp's check of the files on disk found:\n${left}\nFix these, then finish.]` }],
      continue: true,
    };
  });
}
