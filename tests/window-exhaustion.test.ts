import { expect, it } from 'vitest';
import type { AssistantMessage } from '@earendil-works/pi-ai';
import type { SessionEntry } from '@earendil-works/pi-coding-agent';
import { droppedAttempt, exhausting, partialWork, reducedReasoning, smallWindow } from '../src/provider/window-exhaustion.js';

const model = { id: 'small', contextWindow: 6144 };
const reply = (content: AssistantMessage['content'], usage = { input: 412, cacheRead: 1500, output: 4232 }, stopReason: AssistantMessage['stopReason'] = 'length'): AssistantMessage => ({
  role: 'assistant', api: 'warp-local', provider: 'warp', model: 'small', stopReason, timestamp: 1, content,
  usage: { ...usage, cacheWrite: 0, totalTokens: usage.input + usage.cacheRead + usage.output, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } });
const entry = (id: string, value: Record<string, unknown>) => ({ id, parentId: null, timestamp: '2026-11-23T00:00:00.000Z', ...value }) as unknown as SessionEntry;

it('counts a window as small up to 32K tokens', () => {
  expect(smallWindow(6144)).toBe(true);
  expect(smallWindow(32768)).toBe(true);
  expect(smallWindow(65536)).toBe(false);
});

it('recognizes only a Warp length stop of this model that filled its window', () => {
  expect(exhausting(reply([]), model)).toBe(true);
  expect(exhausting(reply([], { input: 412, cacheRead: 1500, output: 1000 }), model)).toBe(false);
  expect(exhausting(reply([], undefined, 'stop'), model)).toBe(false);
  expect(exhausting({ ...reply([]), model: 'other' }, model)).toBe(false);
  expect(exhausting({ ...reply([]), provider: 'other' }, model)).toBe(false);
});

it('keeps the answer text, then the newest reasoning, within the budget', () => {
  const thinking = 'HEAD plan.\n' + 'Reasoning about the paddle.\n'.repeat(600) + 'TAIL drafted code.';
  const trimmed = partialWork(reply([{ type: 'thinking', thinking }, { type: 'text', text: 'Answer so far.' }]), 100);
  const [kept, text] = trimmed.content as [{ type: 'thinking'; thinking: string }, { type: 'text'; text: string }];
  expect(text.text).toBe('Answer so far.');
  expect(kept.thinking).toContain('TAIL drafted code.');
  expect(kept.thinking).not.toContain('HEAD plan.');
  expect(kept.thinking.startsWith('[… earlier part cut off by the context limit]\n')).toBe(true);
  expect(kept.thinking.length + text.text.length).toBeLessThanOrEqual(300);
  // Within budget, the reply is unchanged; the original is never modified.
  expect(partialWork(reply([{ type: 'thinking', thinking: 'short' }], { input: 412, cacheRead: 1500, output: 2 }), 100).content).toEqual([{ type: 'thinking', thinking: 'short' }]);
  expect((reply([{ type: 'thinking', thinking }]).content[0] as { thinking: string }).thinking).toBe(thinking);
});

it('finds the attempt Pi dropped after the latest checkpoint', () => {
  const dropped = reply([{ type: 'thinking', thinking: 'work' }]);
  const branch = [
    entry('old', { type: 'message', message: dropped }),
    entry('old-edit', { type: 'context_edit', targetId: 'old', replacement: null }),
    entry('checkpoint', { type: 'compaction', summary: 'Earlier.', firstKeptEntryId: 'old', tokensBefore: 1 }),
    entry('user', { type: 'message', message: { role: 'user', content: 'Build it.', timestamp: 1 } }),
    entry('attempt', { type: 'message', message: dropped }),
    entry('edit', { type: 'context_edit', targetId: 'attempt', replacement: null }),
  ];
  expect(droppedAttempt(branch, model)).toMatchObject({ id: 'attempt', index: 4 });
  // An attempt before the latest checkpoint is already summarized; a replaced one was not dropped.
  expect(droppedAttempt(branch.slice(0, 4), model)).toBeUndefined();
  expect(droppedAttempt([...branch.slice(0, 5), entry('edit', { type: 'context_edit', targetId: 'attempt', replacement: { content: [] } })], model)).toBeUndefined();
  // A dropped reply that did not fill the window is left to Pi.
  const short = reply([], { input: 100, cacheRead: 0, output: 100 });
  expect(droppedAttempt([entry('a', { type: 'message', message: short }), entry('e', { type: 'context_edit', targetId: 'a', replacement: null })], model)).toBeUndefined();
});

it('reduces reasoning to none where switchable, else to the lowest declared level below the current one', () => {
  expect(reducedReasoning({ tools: true, thinking: true, thinkingSwitchable: true }, 'high')).toEqual({ level: undefined });
  expect(reducedReasoning({ tools: true, thinking: true, reasoningEfforts: ['low', 'medium', 'high'] }, 'high')).toEqual({ level: 'low' });
  expect(reducedReasoning({ tools: true, thinking: true, reasoningEfforts: ['low', 'medium', 'high'] }, 'low')).toBeUndefined();
  expect(reducedReasoning({ tools: true, thinking: true }, 'high')).toBeUndefined();
  expect(reducedReasoning({ tools: true, thinking: true, thinkingSwitchable: true }, 'off')).toBeUndefined();
  expect(reducedReasoning({ tools: true, thinking: false }, 'high')).toBeUndefined();
});

it('names a tool call the limit cut off, which Sipp drops whole', () => {
  // The session's retry: reasoning off, 3,280 tokens of output, nothing returned.
  const empty = reply([], { input: 2864, cacheRead: 0, output: 3280 });
  expect(partialWork(empty, 1536).content).toEqual([{ type: 'text',
    text: '[This reply was cut off after 3,280 output tokens while writing a tool call that did not fit; none of it was kept. Write that content in smaller parts.]' }]);
  // A line of text before the call: the text is kept and the call still named. A reply whose output is its text is no call.
  const announced = reply([{ type: 'thinking', thinking: 'Next, Part 5.' }, { type: 'text', text: 'Update loop is complete. Now Part 5: rendering.' }], { input: 4485, cacheRead: 0, output: 1655 });
  expect(partialWork(announced, 1536).content).toEqual([...announced.content,
    { type: 'text', text: '[This reply was cut off after 1,655 output tokens while writing a tool call that did not fit; none of it was kept. Write that content in smaller parts.]' }]);
  expect(partialWork(reply([{ type: 'text', text: 'Partial answer.' }], { input: 100, cacheRead: 0, output: 5 }), 1536).content).toEqual([{ type: 'text', text: 'Partial answer.' }]);
});
