import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { buildCheckpoint, checkpointDue, renderCheckpoint, requestTokens, stepLabel } from '../src/provider/checkpoint.js';

const entry = (id: string, message: unknown) => ({ type: 'message', id, parentId: null, timestamp: '', message }) as never;
const user = (id: string, content: string) => entry(id, { role: 'user', content, timestamp: 0 });
const reply = (id: string, name: string, args: Record<string, unknown>) =>
  entry(id, { role: 'assistant', stopReason: 'toolUse', content: [{ type: 'thinking', thinking: 'Let me check the file. '.repeat(40) }, { type: 'toolCall', id: `call-${id}`, name, arguments: args }], timestamp: 0 });
const result = (id: string, toolName: string, text: string, isError = false) =>
  entry(`result-${id}`, { role: 'toolResult', toolCallId: `call-${id}`, toolName, content: [{ type: 'text', text }], isError, timestamp: 0 });
const exchange = (id: string, name: string, args: Record<string, unknown>, text = 'ok', isError = false) => [reply(id, name, args), result(id, name, text, isError)];

it('names a step in one line: the tool and what it acted on', () => {
  expect(stepLabel('write', { path: 'game.js', content: 'a\nb\nc' })).toBe('write game.js: 3 lines');
  expect(stepLabel('edit', { path: 'game.js', edits: [{ oldText: 'function draw(){ /* STUB */ }', newText: 'function draw(){\n  paint();\n}' }, { oldText: '  score = 0;', newText: '  score = 1;' }] }))
    .toBe('edit game.js: replaced draw, "score = 0;" (4 lines now)');
  expect(stepLabel('read', { path: 'game.js', offset: 55, limit: 50 })).toBe('read game.js lines 55–104');
  expect(stepLabel('read', { path: 'game.js', offset: 55 })).toBe('read game.js from line 55');
  expect(stepLabel('read', { path: 'game.js' })).toBe('read game.js');
  expect(stepLabel('bash', { command: 'node   --check\n game.js' })).toBe('bash node --check game.js');
  expect(stepLabel('grep', { pattern: 'burst', path: 'src' })).toBe('grep burst in src');
});

it('is due when the next reply would have less than a quarter of the window, counting what is sent: reasoning only when short', () => {
  const said = (chars: number) => [{ role: 'user', content: 'x'.repeat(chars), timestamp: 0 }] as never;
  // 2,400 characters of prompt and tools at 2.4 a token, and 60 tokens beside the text.
  expect(requestTokens(said(2400), 2400, 6144)).toBe(2060);
  expect(checkpointDue(said(8400), 2400, 6144)).toBe(false);
  expect(checkpointDue(said(8700), 2400, 6144)).toBe(true);
  // Reasoning over an eighth of the window is not sent again, so it takes no room; shorter reasoning is sent and counts.
  const reasoned = (chars: number) => [{ role: 'assistant', content: [{ type: 'thinking', thinking: 'x'.repeat(chars) }, { type: 'toolCall', id: 'a', name: 'read', arguments: { path: 'game.js' } }], timestamp: 0 }] as never;
  expect(checkpointDue(reasoned(9000), 2400, 6144)).toBe(false);
  expect(requestTokens(reasoned(9000), 0, 6144)).toBe(70);
  expect(requestTokens(reasoned(1200), 0, 6144)).toBe(570);
  expect(requestTokens(reasoned(1844), 0, 6144)).toBe(70);
});

it('writes the checkpoint of a loop of reads: each repeat marked, the stall stated, the next stub named', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-checkpoint-'));
  const stub = 'function update(dt) { /* STUB: move the balls */ }';
  await writeFile(join(cwd, 'game.js'), `const S = { balls: [] };\n${stub}\nupdate(1);\n`);
  const top = { path: 'game.js', offset: 1, limit: 54 }, rest = { path: 'game.js', offset: 55, limit: 50 };
  const entries = [user('ask', 'Build breakout in game.js.'), ...exchange('write', 'write', { path: 'game.js', content: 'x\ny' }),
    ...exchange('a', 'read', top), ...exchange('b', 'read', rest), ...exchange('c', 'read', top), ...exchange('d', 'read', rest, 'const S = { balls: [] };')];
  const checkpoint = buildCheckpoint(cwd, entries, 6144, 2400);
  expect(checkpoint.summary).toBe(['## Requests', '- Build breakout in game.js.', '## Steps so far', '1. write game.js: 2 lines', '2. read game.js lines 1–54',
    '3. read game.js lines 55–104', '4. read game.js lines 1–54 (repeated)', '5. read game.js lines 55–104 (repeated)',
    '[Warp file view, read from disk now]', 'game.js (4 lines): syntax OK', 'S (line 1): balls[]', 'functions: update(dt) 2',
    'stubs, exactly as on disk (each line is the whole oldText of an edit):', stub,
    'No file has changed in your last 4 steps. Next: fill the stubs in game.js with edit, a few per call, starting at update (line 2). A stub line quoted above is its exact oldText; no read is needed.',
    'Your last step follows as you made it. It is the last step listed, and the file view already includes it.'].join('\n'));
  // The last exchange stays as the model made it, so it sees what it just read; the checkpoint says so.
  expect(checkpoint.firstKeptEntryId).toBe('d');
  expect(checkpoint.details).toEqual({ readFiles: ['game.js'], modifiedFiles: ['game.js'] });

  // One too large for a fifth of the window does not stay, nor does any when the room is needed.
  const large = [...entries.slice(0, -1), result('d', 'read', 'x'.repeat(4000))];
  expect(buildCheckpoint(cwd, large, 6144, 2400).firstKeptEntryId).toBeNull();
  expect(buildCheckpoint(cwd, large, 6144, 2400).summary).not.toContain('Your last step follows');
  expect(buildCheckpoint(cwd, entries, 6144, 2400, false).firstKeptEntryId).toBeNull();
  // A final answer is not an exchange to keep.
  expect(buildCheckpoint(cwd, [...entries, entry('done', { role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Done.' }], timestamp: 0 })], 6144, 2400).firstKeptEntryId).toBeNull();

  // A change to a file ends the repeats and the stall; with no stub left the next work is the first problem.
  await writeFile(join(cwd, 'game.js'), 'function update(dt) { burst(dt); }\nupdate(1);\n');
  const edited = buildCheckpoint(cwd, [...entries, ...exchange('e', 'edit', { path: 'game.js', edits: [{ oldText: stub, newText: 'function update(dt) { burst(dt); }' }] }), ...exchange('f', 'read', top)], 6144, 2400);
  expect(edited.summary).toContain('6. edit game.js: replaced update (1 line now)\n7. read game.js lines 1–54\n');
  expect(edited.summary.endsWith('Next: fix in game.js: calls functions it never declares: burst.\nYour last step follows as you made it. It is the last step listed, and the file view already includes it.')).toBe(true);
  // A failed edit changed nothing.
  const failed = buildCheckpoint(cwd, [...entries, ...exchange('e', 'edit', { path: 'game.js', edits: [{ oldText: 'nope', newText: 'x' }] }, 'Could not find the exact text in game.js.', true)], 6144, 2400);
  expect(failed.summary).toContain('6. edit game.js: replaced "nope" (1 line now) → failed: Could not find the exact text in game.js.');
  expect(failed.summary).toContain('No file has changed in your last 5 steps.');
  // An edit Warp applied in part is listed with the parts that were applied.
  const partly = buildCheckpoint(cwd, [...entries, ...exchange('e', 'edit', { path: 'game.js', edits: [{ oldText: 'a', newText: 'b' }, { oldText: 'nope', newText: 'x' }] },
    'Successfully replaced 1 block(s) in game.js.\n[Warp: applied only edits[0]. In game.js, edits[1] matched nothing exactly; the closest lines are 1–1:\nconst S = {};\nSend what was left out again, with oldText copied exactly from the file.]')], 6144, 2400);
  expect(partly.summary).toContain('6. edit game.js: replaced "a", "nope" (2 lines now) → applied only edits[0]');
  // Finished files, and a session that wrote none, have no next work to name.
  await writeFile(join(cwd, 'game.js'), 'function update(dt) { return dt; }\nupdate(1);\n');
  expect(buildCheckpoint(cwd, entries.slice(0, 3), 6144, 2400).summary).not.toContain('Next:');
  expect(buildCheckpoint(cwd, [user('ask', 'What is in notes.md?'), ...exchange('a', 'read', { path: 'notes.md' })], 6144, 2400).summary)
    .toBe('## Requests\n- What is in notes.md?\n## Steps so far\n1. read notes.md\nYour last step follows as you made it. It is the last step listed.');
  await rm(cwd, { recursive: true, force: true });
});

it('keeps a checkpoint to its share: older steps and later requests give way, the view and the next work stay', () => {
  const parts = { requests: ['Build breakout.', ...Array.from({ length: 6 }, (_, at) => `Change ${at}: ${'make it brighter '.repeat(30)}`)],
    steps: Array.from({ length: 40 }, (_, at) => `edit game.js: replaced part${at} ${'x'.repeat(60)}`), view: '[Warp file view, read from disk now]\ngame.js (300 lines): syntax OK', next: 'Next: fix in game.js: nothing.' };
  const checkpoint = renderCheckpoint(parts, 2950);
  expect(checkpoint.length).toBeLessThanOrEqual(2950);
  expect(checkpoint).toMatch(/^## Requests\n- Build breakout\.\n- \(3 more requests\)\n- Change 3: /);
  expect(checkpoint).toContain('- Change 5: ');
  expect(checkpoint).toMatch(/## Steps so far\n\((\d+) earlier steps not listed\)\n(\d+)\. edit game\.js: replaced part/);
  const [, earlier, first] = /\((\d+) earlier steps not listed\)\n(\d+)\./.exec(checkpoint)!;
  expect(Number(first)).toBe(Number(earlier) + 1);
  expect(checkpoint).toContain('\n40. edit game.js: replaced part39 ');
  expect(checkpoint.endsWith('[Warp file view, read from disk now]\ngame.js (300 lines): syntax OK\nNext: fix in game.js: nothing.')).toBe(true);
  // With no room at all the latest three steps are still listed.
  expect(renderCheckpoint(parts, 100)).toMatch(/\(37 earlier steps not listed\)\n38\. [^\n]+\n39\. [^\n]+\n40\. /);
});
