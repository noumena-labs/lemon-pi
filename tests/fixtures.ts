import { normalizeContext, type AssistantMessage, type Context, type Tool } from '@earendil-works/pi-ai';
import type { WarpModel } from '../src/runtime/types.js';

export const model: WarpModel = { id: 'fixture', contextWindow: 4096, maxTokens: 256, capabilities: { tools: true, thinking: true } };
export const tool: Tool = { name: 'read', description: 'Read a fixture', parameters: {
  type: 'object', properties: { path: { type: 'string' }, options: { type: 'object', properties: { lines: { type: 'integer' } } } }, required: ['path'],
} as Tool['parameters'] };
/** Pi's request shape: a system prompt and tools beside the messages. Providers receive it normalized, as `context`. */
export const rawContext: Context = { systemPrompt: 'Use local tools.', messages: [{ role: 'user', content: 'Read hello.txt', timestamp: 1 }], tools: [tool] };
export const context = normalizeContext(rawContext);
export const transcript = normalizeContext;
export function assistant(): AssistantMessage {
  return { role: 'assistant', api: 'warp-local', provider: 'warp', model: 'fixture', timestamp: 1, stopReason: 'toolUse',
    content: [{ type: 'text', text: 'Reading' }, { type: 'toolCall', id: 'call-1', name: 'read', arguments: { path: 'hello.txt' } }],
    usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } };
}
