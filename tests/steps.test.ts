import { expect, it } from 'vitest';
import type { AgentMessage } from '@earendil-works/pi-agent-core';
import { stepLog } from '../src/provider/steps.js';

const call = (id: string, name: string, args: Record<string, unknown>, thinking?: string) => ({ role: 'assistant', timestamp: 0,
  content: [...(thinking ? [{ type: 'thinking', thinking }] : []), { type: 'toolCall', id, name, arguments: args }] }) as unknown as AgentMessage;
const result = (id: string, toolName: string, text: string, isError = false) =>
  ({ role: 'toolResult', toolCallId: id, toolName, content: [{ type: 'text', text }], isError, timestamp: 0 }) as AgentMessage;
const user = (content: string) => ({ role: 'user', content, timestamp: 0 }) as AgentMessage;
const content = (message: AgentMessage | undefined) => (message as { content: string }).content;

it('lists earlier steps one line each, shows the latest result in full, and flags a read of lines that did not change', () => {
  const read = { path: 'game.html', offset: 178, limit: 10 };
  const messages = [user('Make breakout.'),
    call('w', 'write', { path: 'game.html', content: '[Warp: 58 lines written; on disk and in the file view]' }, 'Plan it all.'), result('w', 'write', 'Successfully wrote to game.html'),
    call('e', 'edit', { path: 'game.html', edits: [{ oldText: 'function moveBall(b,dt){ /* STUB: move */ }', newText: '[Warp: 32 lines; on disk]' }, { oldText: 'const S = {', newText: '[Warp: 3 lines; on disk]' }] }), result('e', 'edit', 'Successfully replaced 2 block(s) in game.html.'),
    call('r1', 'read', read, 'Let me read lines 178–187 to check what is there.'), result('r1', 'read', '[Warp: read game.html lines 178–187 earlier; the file view shows the file as it is now, read again for exact lines]'),
    call('r2', 'read', read, 'Let me read lines 178–187 to check what is there.'), result('r2', 'read', '  S.popups=S.popups.filter(p=>p.life>0);\n}\nfunction render(){')];
  const out = stepLog(messages, 6144);
  expect(out.map(message => message.role)).toEqual(['user', 'custom']);
  expect(content(out[1])).toBe(['[Warp: your steps, oldest first. What you read is shown until the file changes; other work is in the files on disk.]',
    '1. write game.html: 58 lines', '2. edit game.html: replaced moveBall, "const S = {" (35 lines now)', '3. read game.html lines 178–187',
    '4. read game.html lines 178–187 (the same as step 3; the file has not changed since):\n  S.popups=S.popups.filter(p=>p.life>0);\n}\nfunction render(){'].join('\n'));
  // Reasoning is never shown again: the model repeated it word for word.
  expect(JSON.stringify(out)).not.toContain('Let me read');
  // A write in between makes the same read new again.
  const again = stepLog([...messages.slice(0, 7), call('e2', 'edit', { path: 'game.html', edits: [{ oldText: 'x', newText: '[Warp: 1 line; on disk]' }] }), result('e2', 'edit', 'ok'), ...messages.slice(7)], 6144);
  expect(content(again.at(-1))).toContain('5. read game.html lines 178–187:\n');
});

it('keeps what was read of a file in view until the file changes, in the room the reply leaves', () => {
  // A run read a file in two halves by turns, each read hiding the other, for 30 turns.
  const half = (from: number) => Array.from({ length: 50 }, (_, i) => `line ${from + i} ${'x'.repeat(20)}`).join('\n');
  const messages = [user('Fill the stubs.'),
    call('w', 'write', { path: 'index.html', content: '[Warp: 104 lines written; on disk and in the file view]' }), result('w', 'write', 'ok'),
    call('a', 'read', { path: 'index.html', offset: 1, limit: 50 }), result('a', 'read', half(1)),
    call('b', 'read', { path: 'index.html', offset: 51, limit: 50 }), result('b', 'read', half(51)),
    call('n', 'read', { path: 'notes.md' }), result('n', 'read', 'Notes.')];
  const shown = content(stepLog(messages, 6144).at(-1));
  expect(shown).toContain(`2. read index.html lines 1–50:\n${half(1)}\n3. read index.html lines 51–100:\n${half(51)}\n4. read notes.md:\nNotes.`);
  // An edit makes both stale: they are listed only, and the stored session may cull them (cull.ts).
  const edited = [...messages, call('e', 'edit', { path: 'index.html', edits: [{ oldText: 'line 3', newText: '[Warp: 9 lines; on disk]' }] }), result('e', 'edit', 'ok')];
  expect(content(stepLog(edited, 6144).at(-1))).toContain('2. read index.html lines 1–50\n3. read index.html lines 51–100\n4. read notes.md:\nNotes.\n5. edit index.html');
  // Past the room the reply leaves, the oldest reads give way.
  expect(content(stepLog(messages, 1536).at(-1))).toContain('2. read index.html lines 1–50\n3. read index.html lines 51–100:\n');
  // An older read of lines a newer one shows adds nothing: the run read lines 55–104, then 56–104.
  const overlapping = [...messages.slice(0, 3), call('o', 'read', { path: 'index.html', offset: 52, limit: 49 }), result('o', 'read', half(52).split('\n').slice(0, 49).join('\n')), ...messages.slice(3)];
  expect(content(stepLog(overlapping, 6144).at(-1))).toContain('2. read index.html lines 52–100\n3. read index.html lines 1–50:\n');
});

it('keeps user messages in place, lists replies and lost calls, and shows only the latest steps', () => {
  const steps = Array.from({ length: 14 }, (_, i) => [call(`c${i}`, 'bash', { command: `ls dir${i}` }), result(`c${i}`, 'bash', i === 13 ? 'a.txt\nb.txt' : 'x')]).flat();
  const out = stepLog([result('gone', 'read', 'file text from before the checkpoint'), user('Next.'), ...steps,
    { role: 'assistant', content: [{ type: 'text', text: 'Done.' }], timestamp: 0 } as unknown as AgentMessage, user('Thanks.')], 6144);
  expect(out.map(message => message.role)).toEqual(['custom', 'user', 'custom', 'user']);
  expect(content(out[0])).toContain('1. read → file text from before the checkpoint');
  const listed = content(out[2]).split('\n');
  expect(listed[1]).toBe('(3 earlier steps not listed)');
  expect(listed.slice(-3)).toEqual(['14. bash ls dir12', '15. bash ls dir13', 'said: "Done."']);
});

it('shows the latest failure in full', () => {
  const out = stepLog([user('Fix it.'), call('e', 'edit', { path: 'a.js', edits: [{ oldText: 'let a = 1;', newText: '[Warp: 1 line; on disk]' }] }),
    result('e', 'edit', 'Could not find edits[0] in a.js.\n[Warp: the closest lines are 3–4]', true)], 6144);
  expect(content(out[1])).toContain('1. edit a.js: replaced "let a = 1;" (1 line now) → failed:\nCould not find edits[0] in a.js.\n[Warp: the closest lines are 3–4]');
});
