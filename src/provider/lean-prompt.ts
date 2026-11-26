import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel, WarpTool } from '../runtime/types.js';
import { tinyWindow } from './small-window.js';

/**
 * Pi's prompt and tool declarations take about 1,840 tokens, 30% of a 6,144-token window, and its documentation
 * section is irrelevant to the model's task. A tiny window gets a short prompt about working from disk instead, and
 * short tool declarations: the room goes to the model's own turns and the reply (docs/CONTEXT_RECOVERY.md, "Tiny windows").
 */

/** Lines of code past which a tiny window's model writes a file as a skeleton first. */
export const skeletonLines = (contextWindow: number) => Math.max(40, Math.round(contextWindow / 100));

export function leanPrompt(contextWindow: number): string {
  return [
    'You are a coding agent with a small context window. Work through tools; the files on disk are the truth, not your memory.',
    'Your last steps are above as you made them. Older ones are summarized with a Warp file view of your files: variables, object fields, shapes built, functions with lines, stubs, problems. Use exactly the names, fields and argument order it shows.',
    `A file over about ${skeletonLines(contextWindow)} lines: first write a skeleton with every constant and shared variable (such as a canvas and its context), the state object with all its fields (comment units such as px/s), and every function as a one-line stub: function name(args){ /* STUB: what it does; fields it uses */ }, and last the lines that wire and start it (event listeners, the first call). Then replace stub lines with whole functions, a few per edit.`,
    'edit: oldText is one or a few whole lines copied exactly; the file view quotes stub lines exactly, so they need no read.',
    'read: returns as many lines as fit and says where to read on. Lines already above are not read again; act on them.',
    'A whole file may not fit: work on the part you can see. Fix a bug in the step you notice it; what you only note is forgotten. Text starting [Warp is Warp\'s, never code.',
    'Warp runs a finished HTML page (frames, keys, mouse) and reports what throws, what draws nothing and controls that change nothing, with the line: fix those. A page that runs without errors needs no rereading.',
    'Before you say you are done, fix every problem Warp lists and fill every stub.',
  ].join('\n');
}

/** Short descriptions of Pi's built-in tools; parameter descriptions are dropped. */
const leanDescriptions: Record<string, string> = {
  read: 'Read a text file. offset: first line (from 1); limit: number of lines.',
  bash: 'Run a shell command in the working directory.',
  powershell: 'Run a PowerShell command in the working directory.',
  edit: 'Edit a file: each edits[i].oldText must match the file exactly, once; it is replaced by newText.',
  write: 'Create or overwrite a file with content.',
  grep: 'Search file contents for a pattern.',
  find: 'Find files by glob pattern.',
  ls: 'List a directory.',
};

/** A schema without its descriptions, titles and examples. */
function bare(schema: unknown): unknown {
  if (Array.isArray(schema)) return schema.map(bare);
  if (!schema || typeof schema !== 'object') return schema;
  return Object.fromEntries(Object.entries(schema).filter(([key]) => key !== 'description' && key !== 'title' && key !== 'examples')
    .map(([key, value]) => [key, key === 'properties' && value && typeof value === 'object'
      ? Object.fromEntries(Object.entries(value).map(([name, property]) => [name, bare(property)])) : bare(value)]));
}

/** Pi's built-in tools with short declarations; other tools unchanged. */
export function leanTools(tools: WarpTool[]): WarpTool[] {
  return tools.map(tool => tool.name in leanDescriptions
    ? { name: tool.name, description: leanDescriptions[tool.name]!, parameters: bare(tool.parameters) as Record<string, unknown> }
    : tool);
}

/** Gives a tiny-window Warp model the lean prompt, unless the user set their own (a SYSTEM.md or --system-prompt). */
export function registerLeanPrompt(pi: Pick<ExtensionAPI, 'on'>, model: (id: string) => WarpModel | undefined): void {
  pi.on('before_agent_start', (event, ctx) => {
    if (ctx.model?.provider !== 'warp' || event.systemPromptOptions.customPrompt !== undefined) return;
    const configured = model(ctx.model.id);
    if (configured && tinyWindow(configured.contextWindow)) event.systemPromptOptions.customPrompt = leanPrompt(configured.contextWindow);
  });
}
