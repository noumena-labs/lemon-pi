import { describe, expect, it } from 'vitest';
import { convertContext } from '../src/provider/messages.js';
import { assistant, context, model, tool, transcript } from './fixtures.js';

describe('context conversion', () => {
  it('preserves system, ordered turns, calls and results without mutating input', () => {
    const input = structuredClone(context);
    input.messages.push(assistant(), { role: 'toolResult', toolCallId: 'call-1', toolName: 'read', content: [{ type: 'text', text: 'hello' }], isError: false, timestamp: 2 },
      { role: 'user', content: [{ type: 'text', text: 'Summarize' }], timestamp: 3 });
    const before = structuredClone(input);
    const request = convertContext(input, model.id, model.capabilities);
    expect(request.systemPrompt).toBe('Use local tools.');
    expect(request.messages.map(message => message.role)).toEqual(['user', 'assistant', 'toolResult', 'user']);
    expect(request.messages[1]).toMatchObject({ content: assistant().content });
    expect(request.messages[2]).toMatchObject({ toolCallId: 'call-1', toolName: 'read', isError: false, content: [{ type: 'text', text: 'hello' }] });
    expect(input).toEqual(before);
  });
  it('switches reasoning for the reply after a refused repeat only', () => {
    // Each text is one result of the last reply.
    const answered = (...texts: string[]) => transcript({ messages: [{ role: 'user', content: 'Go', timestamp: 1 }, assistant(),
      ...texts.map((text, i) => ({ role: 'toolResult' as const, toolCallId: `call-${i + 1}`, toolName: 'read', content: [{ type: 'text' as const, text }], isError: true, timestamp: 2 }))] });
    const thinking = (text: string, reasoning?: 'high', thinkingSwitchable = true) =>
      convertContext(answered(text), model.id, { ...model.capabilities, thinking: true, thinkingSwitchable }, { reasoning }).thinking;
    const refusal = '[Warp: not run. This same call ran 2 times in a row.]';
    expect([thinking(refusal), thinking(refusal, 'high')]).toEqual(['medium', undefined]);
    expect([thinking('ENOENT'), thinking('ENOENT', 'high')]).toEqual([undefined, 'high']);
    expect(thinking(refusal, 'high', false)).toBe('high');
    expect(convertContext(answered(refusal, 'ENOENT'), model.id, { ...model.capabilities, thinking: true, thinkingSwitchable: true }).thinking).toBe('medium');
  });
  it('replays Pi\'s system messages into one prompt and tool set, and sends none of them as a turn', () => {
    const request = convertContext(transcript({ systemPrompt: 'Base prompt.', tools: [tool], messages: [
      { role: 'user', content: 'hi', timestamp: 1 },
      { role: 'system', content: 'Also be brief.', toolsRemoved: [{ name: 'read' }], timestamp: 2 },
      { role: 'user', content: 'again', timestamp: 3 },
    ] }), model.id, model.capabilities);
    expect(request.systemPrompt).toContain('Base prompt.');
    expect(request.systemPrompt).toContain('Also be brief.');
    expect(request.tools).toEqual([]);
    expect(request.messages.map(message => message.role)).toEqual(['user', 'user']);
  });
  it('omits images from user messages and tool results, as Pi tells a text-only model it will', () => {
    const image = { type: 'image' as const, data: 'AA==', mimeType: 'image/png' };
    const request = convertContext(transcript({ messages: [
      { role: 'user', content: [{ type: 'text', text: 'Look' }, image, image], timestamp: 1 },
      { role: 'toolResult', content: [{ type: 'text', text: 'Read image file [image/png]' }, image], timestamp: 1, toolCallId: '1', toolName: 'read', isError: false },
    ] }), model.id, model.capabilities);
    expect(request.messages[0]).toMatchObject({ content: [{ type: 'text', text: 'Look' }, { type: 'text', text: '(image omitted: model does not support images)' }] });
    expect(request.messages[1]).toMatchObject({ content: [{ type: 'text', text: 'Read image file [image/png]' }, { type: 'text', text: '(tool image omitted: model does not support images)' }] });
  });
  it('keeps its own thinking, turns another model\'s into text and drops opaque parts', () => {
    const message = assistant();
    message.content = [{ type: 'thinking', thinking: 'plan' }];
    expect(convertContext(transcript({ messages: [message] }), model.id, model.capabilities).messages[0]).toMatchObject({ content: [{ type: 'thinking', thinking: 'plan' }] });
    const foreign = { ...assistant(), api: 'anthropic-messages', provider: 'anthropic', model: 'claude', content: [
      { type: 'thinking' as const, thinking: 'signed plan', thinkingSignature: 'opaque' }, { type: 'thinking' as const, thinking: '', thinkingSignature: 'opaque', redacted: true },
      { type: 'toolCall' as const, id: 'call-1', name: 'read', arguments: { path: 'a' }, thoughtSignature: 'opaque', namespace: 'tools' }] };
    expect(convertContext(transcript({ messages: [foreign] }), model.id, model.capabilities).messages[0]).toEqual({ role: 'assistant', content: [
      { type: 'text', text: 'signed plan' }, { type: 'toolCall', id: 'call-1', name: 'read', arguments: { path: 'a' } }] });
    // A tiny window replays a reply's reasoning whole only up to an eighth of the window, so the prompt extends the
    // last one. Longer reasoning of a reply that wrote or edited is left out: what it planned is on disk.
    const found = `${'I read the next lines and they look right. '.repeat(60)}So update() uses ball but the state holds balls: rename it there.`;
    const wrote = { ...assistant(), content: [{ type: 'thinking' as const, thinking: found }, { type: 'toolCall' as const, id: 'w', name: 'write', arguments: { path: 'a', content: 'x' } }] };
    const tiny = (...messages: ReturnType<typeof assistant>[]) => convertContext(transcript({ messages }), model.id, model.capabilities, {}, 6144).messages;
    expect(tiny(message, wrote)).toEqual([{ role: 'assistant', content: [{ type: 'thinking', thinking: 'plan' }] },
      { role: 'assistant', content: [{ type: 'toolCall', id: 'w', name: 'write', arguments: { path: 'a', content: 'x' } }] }]);
    // Of a reply that only read, its end is sent, from a sentence start: what it found is nowhere else.
    const read = { ...assistant(), content: [{ type: 'thinking' as const, thinking: found }, { type: 'toolCall' as const, id: 'r', name: 'read', arguments: { path: 'a' } }] };
    const kept = tiny(read)[0]!.content[0] as { type: string; thinking: string };
    expect(kept.type).toBe('thinking');
    expect(kept.thinking.startsWith('… I read the next lines and they look right. ')).toBe(true);
    expect(kept.thinking.endsWith('So update() uses ball but the state holds balls: rename it there.')).toBe(true);
    expect(kept.thinking.length).toBeLessThanOrEqual(1843); expect(kept.thinking.length).toBeGreaterThan(1780);
    // A larger window sends it all.
    expect(convertContext(transcript({ messages: [read] }), model.id, model.capabilities).messages[0]).toMatchObject({ content: [{ type: 'thinking', thinking: found }, { type: 'toolCall' }] });
    // In a tiny window, a turn whose calls were all refused by a Warp guard drops its reasoning to break greedy echo loops.
    const refusedTurn = { ...assistant(), content: [{ type: 'thinking' as const, thinking: 'Check lines 70-79 again.' }, { type: 'toolCall' as const, id: 'ref-1', name: 'read', arguments: { path: 'a' } }] };
    const refusedResult = { role: 'toolResult' as const, toolCallId: 'ref-1', toolName: 'read', content: [{ type: 'text' as const, text: '[Warp: lines 70–79 of a are already above.]' }], isError: true, timestamp: 2 };
    const convertedTiny = convertContext(transcript({ messages: [refusedTurn, refusedResult] }), model.id, model.capabilities, {}, 6144).messages;
    expect(convertedTiny[0]).toEqual({ role: 'assistant', content: [{ type: 'toolCall', id: 'ref-1', name: 'read', arguments: { path: 'a' } }] });
    const convertedLarge = convertContext(transcript({ messages: [refusedTurn, refusedResult] }), model.id, model.capabilities).messages;
    expect(convertedLarge[0]!.content[0]).toEqual({ type: 'thinking', thinking: 'Check lines 70-79 again.' });
  });
  it('leaves aborted and failed turns out of the history', () => {
    const partial = { ...assistant(), stopReason: 'aborted' as const, content: [{ type: 'text' as const, text: 'Half an ans' }] };
    const failed = { ...assistant(), stopReason: 'error' as const, content: [] };
    const request = convertContext(transcript({ messages: [{ role: 'user', content: 'Explain', timestamp: 1 }, partial, failed, { role: 'user', content: 'Shorter, please', timestamp: 2 }] }),
      model.id, model.capabilities);
    expect(request.messages.map(message => message.role)).toEqual(['user', 'user']);
  });
  it('offers tools for tool choice auto and none for none', () => {
    expect(convertContext(context, model.id, model.capabilities, { toolChoice: 'auto' }).tools).toHaveLength(1);
    expect(convertContext(context, model.id, { tools: false, thinking: false }, { toolChoice: 'none' }).tools).toEqual([]);
  });
  it('rejects a missing tools capability', () => {
    expect(() => convertContext(context, model.id, { tools: false, thinking: false })).toThrow('structured tools');
  });
  it('sets a response limit only when Pi asks for one, as it does for summaries', () => {
    expect(convertContext(context, model.id, model.capabilities).maxTokens).toBeUndefined();
    expect(convertContext(context, model.id, model.capabilities, { maxTokens: 512 }).maxTokens).toBe(512);
  });
});
