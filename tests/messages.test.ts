import { describe, expect, it } from 'vitest';
import { convertContext } from '../src/provider/messages.js';
import { assistant, context, model } from './fixtures.js';

describe('context conversion', () => {
  it('preserves system, ordered turns, calls and results without mutating input', () => {
    const input = structuredClone(context);
    input.messages.push(assistant(), { role: 'toolResult', toolCallId: 'call-1', toolName: 'read', content: [{ type: 'text', text: 'hello' }], isError: false, timestamp: 2 },
      { role: 'user', content: [{ type: 'text', text: 'Summarize' }], timestamp: 3 });
    const before = structuredClone(input);
    const request = convertContext(input, model.id, model.maxTokens, model.capabilities);
    expect(request.systemPrompt).toBe(input.systemPrompt);
    expect(request.messages.map(message => message.role)).toEqual(['user', 'assistant', 'toolResult', 'user']);
    expect(request.messages[1]).toMatchObject({ content: assistant().content });
    expect(request.messages[2]).toMatchObject({ toolCallId: 'call-1', toolName: 'read', isError: false, content: [{ type: 'text', text: 'hello' }] });
    expect(input).toEqual(before);
  });
  it('rejects images in user messages and tool results', () => {
    const image = { type: 'image' as const, data: 'AA==', mimeType: 'image/png' };
    for (const message of [
      { role: 'user' as const, content: [image], timestamp: 1 },
      { role: 'toolResult' as const, content: [image], timestamp: 1, toolCallId: '1', toolName: 'read', isError: false },
    ]) expect(() => convertContext({ messages: [message] }, model.id, 128, model.capabilities)).toThrow('image');
  });
  it('preserves supported thinking but rejects opaque signatures', () => {
    const message = assistant();
    message.content = [{ type: 'thinking', thinking: 'plan' }];
    expect(convertContext({ messages: [message] }, model.id, 128, model.capabilities).messages[0]).toMatchObject({ content: [{ type: 'thinking', thinking: 'plan' }] });
    message.content = [{ type: 'thinking', thinking: '', thinkingSignature: 'opaque' }];
    expect(() => convertContext({ messages: [message] }, model.id, 128, model.capabilities)).toThrow('signature');
  });
  it('offers tools for tool choice auto and none for none', () => {
    expect(convertContext(context, model.id, 128, model.capabilities, { toolChoice: 'auto' }).tools).toHaveLength(1);
    expect(convertContext(context, model.id, 128, { tools: false, thinking: false }, { toolChoice: 'none' }).tools).toEqual([]);
  });
  it('rejects missing tools capability and invalid token limits', () => {
    expect(() => convertContext(context, model.id, 128, { tools: false, thinking: false })).toThrow('structured tools');
    expect(() => convertContext(context, model.id, 128, model.capabilities, { maxTokens: 129 })).toThrow('maxTokens');
  });
});
