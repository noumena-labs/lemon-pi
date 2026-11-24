import type { AgentMessage } from '@earendil-works/pi-agent-core';
import { normalizeContext, type Api, type AssistantMessage, type Model } from '@earendil-works/pi-ai';
import { convertToLlm, serializeConversation } from '@earendil-works/pi-coding-agent';
import type { SessionBeforeCompactEvent, SessionEntry } from '@earendil-works/pi-coding-agent';
import type { WarpModel } from '../runtime/types.js';
import type { createWarpProvider } from './provider.js';
import { callArguments, cullMessage } from './cull.js';
import { pathFacts, problems } from './file-facts.js';
import { fileViewChars, renderFileView, touchedFiles } from './file-view.js';
import { charsPerToken } from './small-window.js';
import { stepLabel } from './steps.js';

/**
 * A tiny window's checkpoint (docs/CONTEXT_RECOVERY.md, "Tiny windows"). The history is culled first, as each turn
 * already culls it (cull.ts), and the model then summarizes only what the culled history and the file view show: the
 * goal, decisions, what is unfinished and the next step, in a few lines. Around that summary Warp writes what it knows
 * exactly: the user's requests verbatim, the steps taken, and each file's state on disk. If the summary fails, the
 * checkpoint is written without it, so a failed summary never stops the task. The full file view is not stored: each
 * request reads it fresh (file-view.ts).
 */

export interface TinyCheckpointDetails {
  requests: string[];
  steps: string[];
  readFiles: string[];
  modifiedFiles: string[];
}

/** Characters of the first request a checkpoint keeps, of each later one, and how many later ones. */
const firstRequestChars = 900, laterRequestChars = 300, laterRequests = 3;
/** Steps a checkpoint lists, the latest. */
const listedSteps = 8;
/** The share of a tiny window the summary may write: a twenty-fourth. */
const summaryShare = 24;

const summaryPrompt = 'You write the memory of a coding agent whose history is being cleared. In at most 6 short lines, state the user\'s goal, the decisions made, what is unfinished, and the next step. Use only facts shown below; never invent names or values, and do not write code. The Warp file view is the truth about the files.';

const text = (message: AgentMessage) => 'content' in message
  ? typeof message.content === 'string' ? message.content : message.content.map(part => part.type === 'text' ? part.text : '').join('') : '';
const capped = (value: string, chars: number) => value.length > chars ? `${value.slice(0, chars - 1)}…` : value;
const oneLine = (value: string) => value.replace(/\s+/g, ' ').trim();

/** One line per tool call in `messages`, with how it ended. */
function stepsOf(messages: readonly AgentMessage[]): string[] {
  const results = new Map<string, { isError: boolean; text: string }>();
  for (const message of messages) if (message.role === 'toolResult') results.set(message.toolCallId, { isError: message.isError, text: text(message) });
  return messages.flatMap(message => message.role !== 'assistant' ? [] : message.content.flatMap(part => {
    if (part.type !== 'toolCall') return [];
    const result = results.get(part.id);
    const outcome = result?.isError ? ` → failed: ${capped(oneLine(result.text.replace(/^\[Tool execution failed\]/, '')), 100)}` : '';
    return [`${stepLabel(part.name, part.arguments)}${outcome}`];
  }));
}

/** The previous tiny checkpoint's details, if the last checkpoint was one. */
function previousDetails(entries: readonly SessionEntry[]): Partial<TinyCheckpointDetails> {
  const previous = [...entries].reverse().find(entry => entry.type === 'compaction');
  return previous?.type === 'compaction' && previous.details && typeof previous.details === 'object' ? previous.details as Partial<TinyCheckpointDetails> : {};
}

/** The checkpoint text from its parts, cut toward `chars`: later requests, then steps, then the summary give way. */
export function tinyCheckpoint(parts: { requests: string[]; summary?: string; steps: string[]; files: string[] }, chars: number): string {
  const [first, ...later] = parts.requests;
  let laterShown = Math.min(laterRequests, later.length), stepsShown = Math.min(listedSteps, parts.steps.length), summary = parts.summary;
  const render = () => [
    ...(first === undefined ? [] : ['## Requests', `- ${capped(first, firstRequestChars)}`,
      ...(later.length > laterShown ? [`- (${later.length - laterShown} more requests)`] : []),
      ...later.slice(later.length - laterShown).map(request => `- ${capped(request, laterRequestChars)}`)]),
    ...(summary ? ['## Summary', summary] : []),
    ...(parts.steps.length ? ['## Steps', ...(parts.steps.length > stepsShown ? [`- (${parts.steps.length - stepsShown} earlier)`] : []),
      ...parts.steps.slice(parts.steps.length - stepsShown).map(step => `- ${step}`)] : []),
    ...(parts.files.length ? ['## Files', ...parts.files.map(file => `- ${file}`)] : []),
  ].join('\n');
  let checkpoint = render();
  while (checkpoint.length > chars && laterShown > 1) { laterShown--; checkpoint = render(); }
  while (checkpoint.length > chars && stepsShown > 2) { stepsShown--; checkpoint = render(); }
  if (checkpoint.length > chars && summary) { summary = capped(summary, Math.max(80, summary.length - (checkpoint.length - chars))); checkpoint = render(); }
  return checkpoint;
}

export async function tinyCompaction(event: SessionBeforeCompactEvent, cwd: string, model: WarpModel, piModel: Model<Api>,
  integration: Pick<ReturnType<typeof createWarpProvider>, 'streamCompaction'>): Promise<{ summary: string; firstKeptEntryId: string; tokensBefore: number; details: TinyCheckpointDetails }> {
  const { preparation, branchEntries } = event;
  const window = model.contextWindow;
  const history = [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages];
  // Cull what the turns have not culled yet: the history as the next request would see it.
  const options = { contextWindow: window, viewed: new Set(touchedFiles(branchEntries)), calls: callArguments(history), latest: false };
  const culled = history.map(message => {
    const content = cullMessage(message, options);
    return content ? { ...message, content } as AgentMessage : message;
  });
  const previous = previousDetails(branchEntries);
  const requests = [...previous.requests ?? [], ...culled.flatMap(message => message.role === 'user' && text(message).trim() ? [text(message).trim()] : [])];
  const steps = [...previous.steps ?? [], ...stepsOf(culled)];
  const files = touchedFiles(branchEntries);
  const states = files.map(file => {
    const facts = pathFacts(cwd, file);
    if (!facts) return file;
    const issues = problems(facts).length, stubs = facts.stubs.length;
    return `${file}: ${facts.lines} lines; ${stubs} stub${stubs === 1 ? '' : 's'} left; ${issues ? `${issues} problem${issues === 1 ? '' : 's'}` : 'no problems found'}`;
  });
  const view = renderFileView(cwd, files, fileViewChars(window)) ?? '';

  let summary: string | undefined;
  const maxTokens = Math.floor(window / summaryShare);
  // Room for the culled conversation: the window less the summary, the prompt and the view, with a margin.
  const earlier = preparation.previousSummary ? `<previous-checkpoint>\n${preparation.previousSummary}\n</previous-checkpoint>\n\n` : '';
  const room = Math.max(0, Math.floor((window - maxTokens) * charsPerToken * 0.8) - summaryPrompt.length - view.length - earlier.length);
  const conversation = earlier + serializeConversation(convertToLlm(culled)).slice(-room);
  try {
    const stream = integration.streamCompaction(piModel, normalizeContext({ systemPrompt: summaryPrompt, messages: [
      { role: 'user', content: [{ type: 'text', text: `<conversation>\n${conversation}\n</conversation>\n\n${view}` }], timestamp: Date.now() },
    ] }), { signal: event.signal, maxTokens, toolChoice: 'none' });
    const response: AssistantMessage = await stream.result();
    if (response.stopReason !== 'stop' && response.stopReason !== 'length') throw new Error(response.errorMessage ?? `summary ${response.stopReason}`);
    const prose = response.content.filter(block => block.type === 'text').map(block => block.text).join('').trim();
    // A summary the limit cut off keeps its complete lines.
    summary = (response.stopReason === 'length' ? prose.slice(0, Math.max(0, prose.lastIndexOf('\n'))).trim() : prose) || undefined;
  } catch {
    // The checkpoint is written without a summary; only an abort stops it.
    event.signal.throwIfAborted();
  }
  const chars = Math.floor(window / 8) * charsPerToken;
  return {
    summary: tinyCheckpoint({ requests, ...(summary ? { summary } : {}), steps, files: states }, chars),
    firstKeptEntryId: preparation.firstKeptEntryId,
    tokensBefore: preparation.tokensBefore,
    details: { requests, steps: steps.slice(-listedSteps * 4), readFiles: [...preparation.fileOps.read], modifiedFiles: files },
  };
}
