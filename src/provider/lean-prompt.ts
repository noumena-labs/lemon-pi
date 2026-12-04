import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel, WarpTool } from '../runtime/types.js';
import { tinyWindow } from './small-window.js';

/**
 * Pi's prompt and tool declarations take about 1,840 tokens, 30% of a 6,144-token window, and its documentation
 * section is irrelevant to the model's task. A tiny window gets a short prompt about working from disk instead, and
 * short tool declarations: the room goes to the model's own turns and the reply (docs/CONTEXT_RECOVERY.md, "Tiny windows").
 * The prompt names no language and no kind of program: it describes how to work when the window is small.
 */

/** Lines past which a tiny window's model writes a new file as an outline first. */
const skeletonLines = (contextWindow: number) => Math.max(40, Math.round(contextWindow / 100));

/**
 * What a model must know about the shell where it differs from what it assumes. On Windows Pi's bash tool runs a
 * Unix shell (Git Bash, else a bash.exe on PATH), and a path such as /tmp means another folder to that shell than to
 * a program it starts: one run spent six turns on `del`, and on a script that could not find the file bash had put in /tmp.
 */
const shellLine = (platform: string) => platform === 'win32'
  ? ['bash: a Unix shell on Windows. Use rm, cp and ls, not del, copy or dir. Keep scratch files in the working directory with relative paths, not in /tmp.'] : [];

export function leanPrompt(contextWindow: number, platform: string = process.platform): string {
  return [
    'You are a coding agent with a small context window. Work through tools; the files on disk are the truth, not your memory.',
    'Your last steps are above as you made them. Older ones are summarized, with a Warp file view of definitions and line spans from disk. Use the names it shows.',
    `A new file over about ${skeletonLines(contextWindow)} lines does not fit one tool call. Write its outline first: shared constants/state (with inline comments noting field names) and coarse section lines marked STUB (a comment in code) saying what each does. Replace STUBs a few per edit; plans kept only in reasoning are lost.`,
    'Write readable multi-line code (not minified onto single lines) so reads and edits stay small.',
    'edit: oldText is whole lines copied exactly; the file view quotes STUB lines as exact oldText, but read helpers before guessing their fields or return values.',
    'read: returns what fits and where to read on. Lines already above are not read again; act on them. To find something in a file, search for it (grep -n) before you read the file through.',
    ...shellLine(platform),
    'A whole file may not fit: work on what you see. Fix each bug when you find it; after an edit, re-run tests instead of re-reading unchanged files. Text starting [Warp is Warp\'s, never code.',
    'Warp checks only JS/JSON syntax and STUBs left. Verify behavior yourself by running or testing it (syntax alone does not check runtime logic or callers).',
    'Before you say you are done, fill every STUB line.',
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
