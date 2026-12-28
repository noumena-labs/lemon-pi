import { getCurrentSystemPrompt, getCurrentTools, type Message, type SimpleStreamOptions, type SystemMessage, type TranscriptContext } from '@earendil-works/pi-ai';
import type { WarpCapabilities, WarpContent, WarpMessage, WarpRequest } from '../runtime/types.js';
import { convertTools } from './tools.js';
import { leanTools } from './lean-prompt.js';
import { replayedReasoning } from './small-window.js';
import { refusedCallIds, repeatedStep } from './tiny-guard.js';

// Pi's own wording, so a Warp model reads an omitted image the way Pi's other text-only models do.
const userImagePlaceholder = '(image omitted: model does not support images)';
const toolImagePlaceholder = '(tool image omitted: model does not support images)';

/**
 * Warp models read text only. Pi keeps an image in history, such as a pasted picture or a read tool's result
 * that already told the model it would be omitted, and leaves the omission to the provider.
 */
function textOnly(content: readonly { type: string; text?: string }[], placeholder: string): { type: 'text'; text: string }[] {
  const blocks: { type: 'text'; text: string }[] = [];
  for (const block of content) {
    if (block.type === 'image') { if (blocks.at(-1)?.text !== placeholder) blocks.push({ type: 'text', text: placeholder }); continue; }
    if (block.type !== 'text' || typeof block.text !== 'string') throw new Error(`Unsupported input capability: ${block.type}`);
    blocks.push({ type: 'text', text: block.text });
  }
  return blocks;
}

/**
 * History as a Warp model reads it. An aborted or failed turn is incomplete, so it is left out and the model
 * resumes from the last finished one. Another model's reasoning is kept as text, and opaque signatures and
 * provider metadata, which no Warp model can use, are dropped. System messages carry the prompt and tools,
 * which Sipp takes separately: convertContext replays them. A tiny window (`leanWindow`, its size) replays a reply's
 * reasoning whole only when it is short, and else its end or nothing (`replayedReasoning` in small-window.ts): the
 * reply needs the room, but a prompt without the reasoning the last one led into does not extend it, and Warp then
 * prefills it from the start.
 */
export function convertMessages(context: TranscriptContext, capabilities: WarpCapabilities, model?: string, leanWindow?: number): WarpMessage[] {
  const conversation = context.messages.filter((message): message is Exclude<Message, SystemMessage> =>
    message.role !== 'system' && (message.role !== 'assistant' || (message.stopReason !== 'error' && message.stopReason !== 'aborted')));
  // Tool calls answered only by a Warp guard refusal did no real work; omitting their reasoning breaks greedy echo loops.
  const refusedCalls = leanWindow !== undefined ? refusedCallIds(conversation) : undefined;
  return conversation.map((message): WarpMessage => {
    if (message.role === 'user') {
      return { role: 'user', content: typeof message.content === 'string' ? [{ type: 'text', text: message.content }] : textOnly(message.content, userImagePlaceholder) };
    }
    if (message.role === 'toolResult') {
      if (!capabilities.tools) throw new Error('Unsupported input capability: tool results');
      return { role: 'toolResult', toolCallId: message.toolCallId, toolName: message.toolName, content: textOnly(message.content, toolImagePlaceholder), isError: message.isError };
    }
    const reasons = capabilities.thinking && message.provider === 'warp' && message.model === model;
    const callIds = message.content.flatMap(block => block.type === 'toolCall' ? [block.id] : []);
    const onlyRefused = refusedCalls !== undefined && callIds.length > 0 && callIds.every(id => refusedCalls.has(id));
    const changed = message.content.some(block => block.type === 'toolCall' && (block.name === 'write' || block.name === 'edit'));
    return { role: 'assistant', content: message.content.flatMap((block): WarpContent[] => {
      if (block.type === 'text') return [{ type: 'text', text: block.text }];
      if (block.type === 'thinking') {
        if (block.redacted || !block.thinking?.trim() || onlyRefused) return [];
        const thinking = leanWindow === undefined ? block.thinking : replayedReasoning(block.thinking, changed, leanWindow);
        if (thinking === undefined) return [];
        return [reasons ? { type: 'thinking', thinking } : { type: 'text', text: thinking }];
      }
      if (!capabilities.tools) throw new Error('Unsupported input capability: tool calls');
      return [{ type: 'toolCall', id: block.id, name: block.name, arguments: structuredClone(block.arguments) as Record<string, unknown> }];
    }) };
  });
}

export function convertContext(context: TranscriptContext, model: string, capabilities: WarpCapabilities, options: SimpleStreamOptions = {}, leanWindow?: number): WarpRequest {
  if (options.toolChoice !== undefined && options.toolChoice !== 'auto' && options.toolChoice !== 'none') throw new Error('Unsupported tool choice: Sipp supports auto and none only');
  // Pi chooses between auto and none; none means the model is offered nothing to call.
  // A tiny window declares Pi's built-in tools briefly (lean-prompt.ts).
  const declared = options.toolChoice === 'none' ? [] : convertTools(getCurrentTools(context.messages));
  const tools = leanWindow === undefined ? declared : leanTools(declared);
  if (tools.length && !capabilities.tools) throw new Error('Unsupported capability: runtime does not expose structured tools. This UMA artifact declares no tool-call family ([model] chat in its forge.toml); rebake it with one, or use npm run dev -- --safe-mode for text chat.');
  if (options.reasoning && !capabilities.thinking) throw new Error('Unsupported capability: reasoning');
  if (options.temperature !== undefined && (!Number.isFinite(options.temperature) || options.temperature < 0)) throw new Error('temperature must be finite and nonnegative');
  // After a refused repeat, the next reply is written with reasoning the other way: the refusal alone leaves the model on
  // the path that led to the repeat, and it repeats again.
  const messages = context.messages, answered = messages.slice(messages.map(message => message.role).lastIndexOf('assistant') + 1);
  const switched = capabilities.thinkingSwitchable && messages.at(-1)?.role === 'toolResult' && answered.some(message =>
    message.role === 'toolResult' && message.content.some(block => block.type === 'text' && block.text.startsWith(repeatedStep)));
  return {
    // Sipp takes one leading prompt: every system message replayed in order, as Pi does for such models.
    model, systemPrompt: getCurrentSystemPrompt(context.messages) || undefined, messages: convertMessages(context, capabilities, model, leanWindow), tools,
    // Pi sets a limit only for summaries; a turn's response may use whatever the window leaves.
    maxTokens: options.maxTokens, temperature: options.temperature, thinking: switched ? (options.reasoning ? undefined : 'medium') : options.reasoning, toolChoice: options.toolChoice,
  };
}
