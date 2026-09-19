import { expect, it, vi } from 'vitest';
import { continueTruncatedResponses, continuationMessageType, maxContinuations } from '../src/provider/continuation.js';

const model = { id: 'revision', maxTokens: 16384 };
type Part = { type: 'thinking'; thinking: string } | { type: 'text'; text: string } | { type: 'toolCall'; id: string; name: string; arguments: object };
const assistant = (stopReason: string, output: number, content: Part[], provider = 'warp') =>
  ({ role: 'assistant', provider, model: model.id, stopReason, usage: { output }, content });

function harness() {
  let handler: (event: { messages: unknown[] }, ctx: { ui: { notify: typeof notify } }) => Promise<void> = async () => {};
  const notify = vi.fn(), sendMessage = vi.fn();
  const pi = { on: vi.fn((_name: string, registered: typeof handler) => { handler = registered; }), sendMessage };
  continueTruncatedResponses(pi as never, model);
  expect(pi.on).toHaveBeenCalledWith('agent_end', expect.any(Function));
  return { end: (...messages: unknown[]) => handler({ messages }, { ui: { notify } }), sendMessage, notify };
}

it('gives the model another turn when a response reaches the output limit', async () => {
  const h = harness();
  await h.end({ role: 'user' }, assistant('length', 16384, [{ type: 'text', text: 'partial' }]));
  expect(h.sendMessage).toHaveBeenCalledWith(
    { customType: continuationMessageType, display: true, content: expect.stringContaining('Continue from exactly where it stopped') },
    { triggerTurn: true, deliverAs: 'followUp' });
});

it('tells a model that finished neither an answer nor a tool call to act in small steps', async () => {
  const h = harness();
  await h.end(assistant('length', 16384, [{ type: 'thinking', thinking: 'round and round' }]));
  expect(h.sendMessage.mock.calls[0]?.[0].content).toContain('act now');
});

it('leaves everything else to Pi: finished responses, other providers, and length stops below the limit', async () => {
  const h = harness();
  await h.end(assistant('stop', 200, [{ type: 'text', text: 'done' }]));
  await h.end(assistant('toolUse', 16384, [{ type: 'toolCall', id: 'c', name: 'read', arguments: {} }]));
  await h.end(assistant('length', 16384, [{ type: 'text', text: 'partial' }], 'anthropic'));
  // Pi compacts and retries this one itself: the window, not the limit, ended it.
  await h.end(assistant('length', 900, [{ type: 'text', text: 'partial' }]));
  await h.end({ role: 'user' });
  await h.end();
  expect(h.sendMessage).not.toHaveBeenCalled();
});

it('stops after a bounded number of consecutive continuations and starts over once a response completes', async () => {
  const h = harness();
  const cutOff = assistant('length', 16384, [{ type: 'text', text: 'partial' }]);
  for (let turn = 0; turn < maxContinuations; turn++) await h.end(cutOff);
  expect(h.sendMessage).toHaveBeenCalledTimes(maxContinuations);
  await h.end(cutOff);
  expect(h.sendMessage).toHaveBeenCalledTimes(maxContinuations);
  expect(h.notify).toHaveBeenCalledWith(expect.stringContaining('maxTokens'), 'warning');
  await h.end(cutOff);
  expect(h.sendMessage).toHaveBeenCalledTimes(maxContinuations + 1);
  await h.end(assistant('stop', 50, [{ type: 'text', text: 'done' }]));
  for (let turn = 0; turn < maxContinuations; turn++) await h.end(cutOff);
  expect(h.sendMessage).toHaveBeenCalledTimes(2 * maxContinuations + 1);
});
