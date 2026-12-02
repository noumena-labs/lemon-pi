import { expect, it } from 'vitest';
import { calibratedCharsPerToken, cutOffMarker, escalationReason, lostCall, reducedReasoning, smallWindow, smallWindowEscalated, tinyCharsPerToken, tinyWindow } from '../src/provider/small-window.js';

it('counts a window as small up to 32K tokens, and as tiny up to 16K', () => {
  expect(smallWindow(32768)).toBe(true);
  expect(smallWindow(65536)).toBe(false);
  expect(tinyWindow(6144)).toBe(true); expect(tinyWindow(16384)).toBe(true); expect(tinyWindow(16385)).toBe(false);
});

it('reads output that mostly never streamed as a tool call the limit cut off', () => {
  // As in the session: a line of text and some reasoning, then 1,655 output tokens.
  expect(lostCall(1655, 49 + 154)).toBe(true);
  expect(lostCall(1511, 0)).toBe(true);
  // An answer or reasoning that streamed, and a reply with no output, are not.
  expect(lostCall(1843, 6396)).toBe(false);
  expect(lostCall(0, 0)).toBe(false);
});

it('reduces reasoning to none where switchable, else to the lowest declared level below the current one', () => {
  expect(reducedReasoning({ tools: true, thinking: true, thinkingSwitchable: true }, 'high')).toEqual({ level: undefined });
  expect(reducedReasoning({ tools: true, thinking: true, reasoningEfforts: ['low', 'medium', 'high'] }, 'high')).toEqual({ level: 'low' });
  expect(reducedReasoning({ tools: true, thinking: true, reasoningEfforts: ['low', 'medium', 'high'] }, 'low')).toBeUndefined();
  expect(reducedReasoning({ tools: true, thinking: true }, 'high')).toBeUndefined();
  expect(reducedReasoning({ tools: true, thinking: true, thinkingSwitchable: true }, 'off')).toBeUndefined();
  expect(reducedReasoning({ tools: true, thinking: false }, 'high')).toBeUndefined();
});

it('auto-escalates 16K–32K sessions only once an objective output or truncation trigger occurs on the current request', () => {
  const user = (content: string) => ({ type: 'message', message: { role: 'user', content } }) as never;
  const reply = (stopReason: string, content: unknown[] = [{ type: 'text', text: 'ok' }]) => ({ type: 'message', message: { role: 'assistant', stopReason, content } }) as never;
  const write = (content: string) => reply('toolUse', [{ type: 'toolCall', id: 'w', name: 'write', arguments: { path: 'a.js', content } }]);
  const compact = (summary: string) => ({ type: 'compaction', summary }) as never;

  // <= 16K is always escalated; > 32K never is.
  expect(smallWindowEscalated([], 6144)).toBe(true);
  expect(smallWindowEscalated([], 16384)).toBe(true);
  expect(smallWindowEscalated([user('go'), reply('length')], 65536)).toBe(false);

  // 16K–32K starts unescalated and triggers on length stop, cut-off summary, or session-written STUB.
  const clean = [user('go'), write('const x = 1;\n')];
  expect(smallWindowEscalated(clean, 24576)).toBe(false);
  expect(escalationReason(clean, 24576)).toBeUndefined();

  expect(escalationReason([user('go'), reply('length')], 24576)).toBe('length');
  expect(smallWindowEscalated([user('go'), reply('length')], 24576)).toBe(true);
  expect(escalationReason([user('go'), compact(`## Goal\nGo\n\n${cutOffMarker}`)], 24576)).toBe('summary-cutoff');
  expect(escalationReason([user('go'), write('// STUB: implement\n')], 24576)).toBe('stub');

  // A new unrelated user request resets escalation until that request hits a trigger of its own.
  expect(smallWindowEscalated([user('old'), reply('length'), user('new'), write('const y = 2;\n')], 24576)).toBe(false);
});

it('calibrates chars per token downward for dense code while clamping safely within [1.8, 2.4]', () => {
  const msg = (chars: number, usage?: { input: number; cacheRead: number }) =>
    (usage ? { role: 'assistant', content: [{ type: 'text', text: 'x'.repeat(chars) }], usage }
      : { role: 'user', content: 'x'.repeat(chars) }) as never;
  const len = (m: unknown) => {
    const c = (m as { content?: unknown }).content;
    return typeof c === 'string' ? c.length : 10;
  };
  // Without measured usage, defaults to tinyCharsPerToken (2.4).
  expect(calibratedCharsPerToken([msg(2000)], 2000, 60, len)).toBe(tinyCharsPerToken);
  // Dense code: 4,200 chars measured 2,060 tokens (2,000 after 60 slack) => 2.1 chars/token.
  expect(calibratedCharsPerToken([msg(2200), msg(10, { input: 1060, cacheRead: 1000 })], 2000, 60, len)).toBeCloseTo(2.1, 4);
  // Extremely dense input clamps at 1.8; loosely tokenized prose clamps at 2.4 (never overly optimistic).
  expect(calibratedCharsPerToken([msg(1000), msg(10, { input: 3060, cacheRead: 0 })], 2000, 60, len)).toBe(1.8);
  expect(calibratedCharsPerToken([msg(8000), msg(10, { input: 1060, cacheRead: 0 })], 2000, 60, len)).toBe(tinyCharsPerToken);
});
