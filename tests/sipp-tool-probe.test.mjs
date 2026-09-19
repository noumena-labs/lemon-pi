import { expect, it } from 'vitest';
import { validateCalls } from '../scripts/probe-sipp-tools.mjs';

const files = { 'README.md': 'unique fact', 'package.json': '{}' };
const read = (id, path) => ({ id, name: 'read', arguments: { path } });
const response = calls => ({ finishReason: 'tool_use', toolCalls: calls });

it('accepts complete sequential or multiple read calls', () => {
  expect(validateCalls(response([read('a', 'README.md')]), files)).toHaveLength(1);
  expect(validateCalls(response([read('a', 'README.md'), read('b', 'package.json')]), files)).toHaveLength(2);
  expect(validateCalls({ finishReason: 'stop', toolCalls: [] }, files)).toEqual([]);
});

it('rejects the whole batch when a call is malformed, duplicated or outside the fixture', () => {
  for (const invalid of [
    read('b', '../secret'), read('a', 'package.json'), read('', 'README.md'),
    { id: 'b', name: 'bash', arguments: { path: 'README.md' } },
    { id: 'b', name: 'read', arguments: {} },
    { id: 'b', name: 'read', arguments: { path: 'README.md', limit: 50 } },
  ]) expect(() => validateCalls(response([read('a', 'README.md'), invalid]), files)).toThrow();
});

it('never accepts incomplete calls or calls with an incompatible finish reason', () => {
  expect(() => validateCalls(response([]), files)).toThrow();
  expect(() => validateCalls(response('read(path='), files)).toThrow();
  for (const finishReason of ['stop', 'length', 'error', 'cancelled']) {
    expect(() => validateCalls({ finishReason, toolCalls: [read('a', 'README.md')] }, files)).toThrow();
  }
});
