import { expect, it } from 'vitest';
import { lostCall, reducedReasoning, smallWindow, tinyWindow } from '../src/provider/small-window.js';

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
