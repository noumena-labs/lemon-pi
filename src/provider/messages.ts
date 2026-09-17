import type { Context, SimpleStreamOptions } from '@earendil-works/pi-ai';
import type { WarpCapabilities, WarpMessage, WarpRequest } from '../runtime/types.js';
import { convertTools } from './tools.js';

function textOnly(content: readonly { type: string; text?: string }[]): { type: 'text'; text: string }[] {
  return content.map(block => {
    if (block.type !== 'text' || typeof block.text !== 'string') throw new Error(`Unsupported input capability: ${block.type}`);
    return { type: 'text', text: block.text };
  });
}

export function convertMessages(context: Context, capabilities: WarpCapabilities): WarpMessage[] {
  return context.messages.map((message): WarpMessage => {
    if (message.role === 'user') {
      return { role: 'user', content: typeof message.content === 'string' ? [{ type: 'text', text: message.content }] : textOnly(message.content) };
    }
    if (message.role === 'toolResult') {
      if (!capabilities.tools) throw new Error('Unsupported input capability: tool results');
      return { role: 'toolResult', toolCallId: message.toolCallId, toolName: message.toolName, content: textOnly(message.content), isError: message.isError };
    }
    return { role: 'assistant', content: message.content.map(block => {
      if (block.type === 'text') return { type: 'text', text: block.text };
      if (block.type === 'thinking') {
        if (!capabilities.thinking || block.redacted || block.thinkingSignature) throw new Error('Unsupported input capability: thinking history or opaque thinking signature');
        return { type: 'thinking', thinking: block.thinking };
      }
      if (!capabilities.tools || block.namespace || block.thoughtSignature) throw new Error('Unsupported input capability: tool call or provider-specific tool metadata');
      return { type: 'toolCall', id: block.id, name: block.name, arguments: structuredClone(block.arguments) as Record<string, unknown> };
    }) };
  });
}

export function convertContext(context: Context, model: string, maxTokens: number, capabilities: WarpCapabilities, options: SimpleStreamOptions = {}): WarpRequest {
  if (options.toolChoice !== undefined && options.toolChoice !== 'auto' && options.toolChoice !== 'none') throw new Error('Unsupported tool choice: Sipp supports auto and none only');
  // Pi chooses between auto and none; none means the model is offered nothing to call.
  const tools = options.toolChoice === 'none' ? [] : convertTools(context.tools);
  if (tools.length && !capabilities.tools) throw new Error('Unsupported capability: runtime does not expose structured tools. This UMA artifact declares no tool-call family ([model] chat in its forge.toml); rebake it with one, or use npm run dev -- --safe-mode for text chat.');
  if (options.reasoning && !capabilities.thinking) throw new Error('Unsupported capability: reasoning');
  const limit = options.maxTokens ?? maxTokens;
  if (!Number.isSafeInteger(limit) || limit <= 0 || limit > maxTokens) throw new Error(`maxTokens must be an integer between 1 and ${maxTokens}`);
  if (options.temperature !== undefined && (!Number.isFinite(options.temperature) || options.temperature < 0)) throw new Error('temperature must be finite and nonnegative');
  return {
    model, systemPrompt: context.systemPrompt, messages: convertMessages(context, capabilities), tools,
    maxTokens: limit, temperature: options.temperature, thinking: options.reasoning, toolChoice: options.toolChoice,
  };
}
