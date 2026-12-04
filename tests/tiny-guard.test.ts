import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { actualReadRange, fitOutput, linesThatFit, readChars, readMatchesDisk, readRepeatCount, registerTinyGuards, sameRuns, shellReadRanges, turnChars } from '../src/provider/tiny-guard.js';
import { model } from './fixtures.js';

type Handler = (event: Record<string, unknown>, ctx: unknown) => { block?: boolean; reason?: string; content?: { type: string; text: string }[] } | undefined;

/** The guards registered for a 6,144-token and a 65,536-token model, with the request's messages and the session's entries to set. */
function guards(cwd: string) {
  const handlers = new Map<string, Handler>();
  const models: Record<string, typeof model> = { tiny: { ...model, id: 'tiny', contextWindow: 6144 }, small: { ...model, id: 'small', contextWindow: 24576 }, large: { ...model, id: 'large', contextWindow: 65536 } };
  registerTinyGuards({ on: ((name: string, handler: Handler) => handlers.set(name, handler)) } as never, id => models[id]);
  const state = { messages: [] as unknown[], entries: [] as unknown[] };
  const ctx = (id = 'tiny', provider = 'warp') => ({ cwd, model: { provider, id }, sessionManager: { buildSessionProjection: () => ({ messages: state.messages }), getBranch: () => state.entries } });
  return { state,
    turn: () => handlers.get('turn_start')!({}, ctx()),
    call: (toolName: string, input: Record<string, unknown>, id?: string, provider?: string) => handlers.get('tool_call')!({ toolName, input }, ctx(id, provider)),
    result: (toolName: string, text: string, id?: string, isError = false) => handlers.get('tool_result')!({ toolName, input: {}, content: [{ type: 'text', text }], isError }, ctx(id)) };
}
const numbered = (count: number, from = 1) => Array.from({ length: count }, (_, at) => `line ${String(from + at).padStart(3, '0')}: ${'const total = count(inventory);'.padEnd(50, ' ')}`);
const read = (text: string, id = 'r') => ({ role: 'toolResult', toolCallId: id, toolName: 'read', content: [{ type: 'text', text }], isError: false });
const asked = (path: string, id = 'r', name = 'read') => ({ role: 'assistant', content: [{ type: 'toolCall', id, name, arguments: { path } }] });

it('counts the whole lines that fit and cuts other output to them', () => {
  const lines = ['aaaa', 'bbbb', 'cccc', 'dddd'];
  expect(linesThatFit(lines, 1, 4, 100)).toBe(4);
  expect(linesThatFit(lines, 1, 4, 10)).toBe(2);
  expect(linesThatFit(lines, 2, 2, 100)).toBe(2);
  // One line is always read, however long.
  expect(linesThatFit(lines, 3, 4, 1)).toBe(1);
  expect(linesThatFit(lines, 9, 4, 100)).toBe(0);
  expect(fitOutput('short', 100)).toBe('short');
  // Both ends stay: a test run or a compiler puts what failed last.
  expect(fitOutput(numbered(300).join('\n'), 600)).toBe(`${numbered(4).join('\n')}\n[Warp: 292 of 300 lines left out here; this window holds no more of one step's output.]\n${numbered(4, 297).join('\n')}`);
  expect(fitOutput(`${'x'.repeat(900)}\nFAILED (errors=1)`, 600)).toBe(`${'x'.repeat(300)}\n[Warp: part of this output left out here; this window holds no more of one step's output.]\nFAILED (errors=1)`);
});

it('returns the lines of a read that fit an eighth of a tiny window, across the reads of one turn', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-guard-'));
  await writeFile(join(cwd, 'big.js'), `${numbered(100).join('\r\n')}\r\n`);
  await writeFile(join(cwd, 'small.js'), 'const a = 1;\nconst b = 2;\n');
  const g = guards(cwd);
  expect(turnChars(6144)).toBe(2457);
  expect(readChars(6144)).toBe(1843);
  // 61 characters a line: 30 lines fit an eighth of the window so two reads fit together between checkpoints.
  const first: Record<string, unknown> = { path: 'big.js' };
  expect(g.call('read', first)).toBeUndefined();
  expect(first).toEqual({ path: 'big.js', limit: 30 });
  // A second read in the same turn has nothing left to fit in.
  const second: Record<string, unknown> = { path: 'big.js', offset: 31 };
  expect(g.call('read', second)).toEqual({ block: true, reason: '[Warp: this step\'s reads already fill what the window holds of one step. Read big.js from line 31 in your next step.]' });
  g.turn();
  expect(g.call('read', second)).toBeUndefined();
  expect(second).toEqual({ path: 'big.js', offset: 31, limit: 30 });
  g.turn();
  // A read that asks for less, a whole short file and a missing file are left as asked.
  const few: Record<string, unknown> = { path: 'big.js', offset: 90, limit: 5 }, short: Record<string, unknown> = { path: 'small.js' }, missing: Record<string, unknown> = { path: 'none.js' };
  for (const input of [few, short, missing]) expect(g.call('read', input)).toBeUndefined();
  expect([few, short, missing]).toEqual([{ path: 'big.js', offset: 90, limit: 5 }, { path: 'small.js' }, { path: 'none.js' }]);
  // Other models (large, unescalated 16K–32K) and providers are untouched.
  g.turn();
  const large: Record<string, unknown> = { path: 'big.js' }, small: Record<string, unknown> = { path: 'big.js' }, other: Record<string, unknown> = { path: 'big.js' };
  expect(g.call('read', large, 'large')).toBeUndefined(); expect(g.call('read', small, 'small')).toBeUndefined(); expect(g.call('read', other, 'tiny', 'openai')).toBeUndefined();
  expect([large, small, other]).toEqual([{ path: 'big.js' }, { path: 'big.js' }, { path: 'big.js' }]);
  // Once a 16K–32K session escalates (e.g. after a length stop), guards activate scaled to its 24K window.
  g.turn();
  g.state.entries = [{ type: 'message', message: { role: 'user', content: 'go' } }, { type: 'message', message: { role: 'assistant', stopReason: 'length', content: [] } }];
  await writeFile(join(cwd, 'huge.js'), `${numbered(200).join('\n')}\n`);
  const escalated: Record<string, unknown> = { path: 'huge.js' };
  expect(g.call('read', escalated, 'small')).toBeUndefined();
  expect(escalated.limit).toBe(120);
  await rm(cwd, { recursive: true, force: true });
});

it('refuses once a read of lines the request already holds, and lets it through when the file changed', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-guard-'));
  await writeFile(join(cwd, 'big.js'), `${numbered(100).join('\n')}\n`);
  const g = guards(cwd);
  const earlier = `${numbered(30).join('\n')}\n\n[70 more lines in file. Use offset=31 to continue.]`;
  const again = () => g.call('read', { path: 'big.js', offset: 1, limit: 54 });
  // The same text in some other result is no read of these lines: a command's output, or a read of another file.
  g.state.messages = [asked('big.js', 'b', 'bash'), read(earlier, 'b'), asked('copy.js', 'c'), read(earlier, 'c')];
  expect(again()).toBeUndefined();
  g.turn();
  // Nor is a line or two refused: a closing brace is in many results.
  g.state.messages = [asked('big.js'), read(earlier)];
  expect(g.call('read', { path: 'big.js', offset: 1, limit: 2 })).toBeUndefined();
  g.turn();
  expect(again()).toEqual({ block: true, reason: '[Warp: lines 1–30 of big.js are already above, from your earlier read, and the file has not changed. Act on them now: edit, or read other lines.]' });
  // Other lines pass; so does the same read asked a second time, since the model insists.
  g.turn();
  expect(g.call('read', { path: 'big.js', offset: 31 })).toBeUndefined();
  g.turn();
  expect(again()).toBeUndefined();
  // It is refused again the next time round; nudging offset by +1 (overlapping range) passes immediately instead of looping.
  g.turn();
  expect(again()?.block).toBe(true);
  g.turn();
  expect(g.call('read', { path: 'big.js', offset: 2, limit: 29 })).toBeUndefined();
  // Once consumed, another read of the same range is refused again until the file differs from what was read.
  g.turn();
  expect(again()?.block).toBe(true);
  await writeFile(join(cwd, 'big.js'), `${['// changed', ...numbered(99, 2)].join('\n')}\n`);
  g.turn();
  expect(again()).toBeUndefined();
  // A failed result that quotes the lines is not a read of them.
  g.turn();
  g.state.messages = [asked('big.js'), { ...read(['// changed', ...numbered(39, 2)].join('\n')), isError: true }];
  expect(again()).toBeUndefined();
  await rm(cwd, { recursive: true, force: true });
});

it('cuts other tools\' output to the turn\'s share, and refuses code that copies a Warp note', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-guard-'));
  const g = guards(cwd);
  // Passing non-read tool output shares `readChars` (window / 8) so `sed`/`grep` loops don't trigger 1-turn compaction spirals.
  const output = numbered(300).join('\n');
  const cut = g.result('bash', output)!.content![0]!.text;
  expect(cut.startsWith(`${numbered(15).join('\n')}\n[Warp: 270 of 300 lines left out here;`)).toBe(true);
  expect(cut.endsWith(numbered(15, 286).join('\n'))).toBe(true);
  // The next output of the same turn gets what is left, and a new turn the whole share again.
  expect(g.result('grep', output)!.content![0]!.text.startsWith(`${numbered(3).join('\n')}\n[Warp: 294 of 300 lines left out here;`)).toBe(true);
  g.turn();
  expect(g.result('bash', output)!.content![0]!.text).toBe(cut);
  // Failing commands (`isError: true`) still keep the full `turnChars` (window / 6) for full test/compiler tracebacks.
  g.turn();
  const errCut = g.result('bash', output, undefined, true)!.content![0]!.text;
  expect(errCut.startsWith(`${numbered(20).join('\n')}\n[Warp: 260 of 300 lines left out here;`)).toBe(true);
  expect(errCut.endsWith(numbered(20, 281).join('\n'))).toBe(true);
  g.turn();
  for (const untouched of [g.result('bash', 'ok'), g.result('read', output), g.result('write', output), g.result('edit', output), g.result('bash', output, 'large')]) expect(untouched).toBeUndefined();
  // A single huge minified line in a read (which `linesThatFit` cannot split by line count) IS bounded cleanly.
  const minifiedRead = g.result('read', `function draw(){${'x'.repeat(3200)}}`)!.content![0]!.text;
  expect(minifiedRead).toContain('a single line in this read is too long to fit this window');
  expect(minifiedRead.length).toBeLessThan(2400);

  const refused = { block: true, reason: '[Warp: text starting [Warp is a note from Warp, not code. Write the real code.]' };
  expect(g.call('write', { path: 'game.js', content: '[Warp check of game.js: 5 lines; syntax OK.]' })).toEqual(refused);
  expect(g.call('write', { path: 'game.js', content: '\n[Warp file view, read from disk now]' })).toEqual(refused);
  expect(g.call('edit', { path: 'game.js', edits: [{ oldText: 'a', newText: 'b' }, { oldText: 'c', newText: '[Warp: lines 1–40 of big.js are already above]' }] })).toEqual(refused);
  expect(g.call('edit', { path: 'game.js', oldText: 'a', newText: '[Warp: 3 lines]' })).toEqual(refused);
  expect(g.call('write', { path: 'game.js', content: 'const warp = "[Warp: not a note here]";' })).toBeUndefined();
  expect(g.call('write', { path: 'game.js', content: '[Warp: 3 lines]' }, 'large')).toBeUndefined();
  await rm(cwd, { recursive: true, force: true });
});

it('does not run a third time a call that twice returned the same with nothing changed, and runs it when asked again', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-guard-'));
  const g = guards(cwd);
  const entry = (message: unknown) => ({ type: 'message', message }) as never;
  let calls = 0;
  const ran = (name: string, args: Record<string, unknown>, text: string, isError = false) => {
    const id = `call-${calls++}`;
    return [entry({ role: 'assistant', content: [{ type: 'toolCall', id, name, arguments: args }] }), entry({ role: 'toolResult', toolCallId: id, toolName: name, content: [{ type: 'text', text }], isError })];
  };
  const look = { command: 'ls -la traces' }, listing = 'total 0\n-rw-r--r-- 1 me 0 trace.jsonl';
  const again = () => g.call('bash', { ...look });
  // A run made 27 turns of this: the same command, the same output, the same reasoning. One earlier run is no loop.
  const once = [entry({ role: 'user', content: 'Find the trace.' }), ...ran('bash', look, listing)];
  g.state.entries = once;
  expect(again()).toBeUndefined();
  // Twice with the same output, and only a read between: the third is not run, and the refusal holds the output.
  const twice = [...once, { type: 'compaction' } as never, ...ran('read', { path: 'notes.md' }, 'notes'), ...ran('bash', look, listing)];
  g.state.entries = twice;
  const refusal = '[Warp: not run. This same call ran 2 times and returned the same output each time, and no step of yours has changed anything in between or since. The output:\ntotal 0\n-rw-r--r-- 1 me 0 trace.jsonl\nAct on it, or take a different step.]';
  expect(again()).toEqual({ block: true, reason: refusal });
  // Another call passes, and so does this one for a larger window.
  expect(g.call('bash', { command: 'ls -la' })).toBeUndefined(); expect(g.call('bash', { ...look }, 'large')).toBeUndefined();
  // Asked again right after the refusal it runs: something outside the session may have changed.
  const refused = [...twice, ...ran('bash', look, refusal, true)];
  g.state.entries = refused;
  expect(again()).toBeUndefined();
  // The same output once more, and the next is refused again with the count.
  g.state.entries = [...refused, ...ran('bash', look, listing)];
  expect(again()?.reason).toContain('This same call ran 3 times and returned the same output each time');
  // A different output ends it: the runs counted are the latest with one output.
  expect(sameRuns([...twice, ...ran('bash', look, 'total 1')], 'bash', look)).toEqual({ times: 1, output: 'total 1', refused: false });
  // So does anything that may have changed something: an edit that worked, another command, a request of the user's.
  // An edit that failed changed nothing.
  expect(sameRuns([...twice, ...ran('edit', { path: 'a.js' }, 'Could not find the exact text in a.js.', true)], 'bash', look).times).toBe(2);
  expect(sameRuns([...twice, ...ran('edit', { path: 'a.js' }, 'Successfully replaced 1 block(s) in a.js.')], 'bash', look).times).toBe(0);
  expect(sameRuns([...twice, ...ran('bash', { command: 'rm traces/trace.jsonl' }, '')], 'bash', look).times).toBe(0);
  expect(sameRuns([...twice, entry({ role: 'user', content: 'Look again.' })], 'bash', look).times).toBe(0);
  // A command that failed the same way twice is refused the same way; one that printed nothing says so.
  g.state.entries = [...ran('bash', { command: 'del a.js' }, 'bash: del: command not found', true), ...ran('bash', { command: 'del a.js' }, 'bash: del: command not found', true)];
  expect(g.call('bash', { command: 'del a.js' })?.reason).toContain('The output:\nbash: del: command not found\nAct on it');
  g.state.entries = [...ran('bash', { command: 'true' }, ''), ...ran('bash', { command: 'true' }, '')];
  expect(g.call('bash', { command: 'true' })?.reason).toBe('[Warp: not run. This same call ran 2 times and returned the same output each time, and no step of yours has changed anything in between or since. It printed nothing. Take a different step.]');
  await rm(cwd, { recursive: true, force: true });
});

it('catches shifted-offset repeated reads of lines already read twice since the last change, and allows immediate retry', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-range-guard-'));
  await writeFile(join(cwd, 'sheet.py'), `${numbered(260).join('\n')}\n`);
  const g = guards(cwd);
  const entry = (message: unknown) => ({ type: 'message', message }) as never;
  let calls = 0;
  const ran = (name: string, args: Record<string, unknown>, text: string, isError = false) => {
    const id = `rc-${calls++}`;
    return [entry({ role: 'assistant', content: [{ type: 'toolCall', id, name, arguments: args }] }), entry({ role: 'toolResult', toolCallId: id, toolName: name, content: [{ type: 'text', text }], isError })];
  };
  const chunk185 = `${numbered(48, 185).join('\n')}\n\n[28 more lines in file. Use offset=233 to continue.]`;
  expect(actualReadRange({ path: 'sheet.py', offset: 185, limit: 70 }, chunk185)).toEqual({ from: 185, to: 232 });
  // Two reads of lines 185–232 with nothing changed in between.
  const twice = [entry({ role: 'user', content: 'Fix sheet.py.' }), ...ran('read', { path: 'sheet.py', offset: 185, limit: 70 }, chunk185),
    { type: 'compaction' } as never, ...ran('read', { path: 'sheet.py', offset: 185, limit: 70 }, chunk185)];
  // Shifting offset by 4 lines (189+30 => 189–218) is still fully covered 2x and is refused once!
  expect(readRepeatCount(twice, 'sheet.py', 189, 218)).toEqual({ times: 2, refused: false });
  g.state.entries = twice;
  const shifted = g.call('read', { path: 'sheet.py', offset: 189, limit: 30 });
  expect(shifted).toEqual({ block: true, reason: '[Warp: not run. Lines 189–218 of sheet.py were already read 2 times since the file last changed. Edit, search with grep, run a check, or finish — ask again if you need them once more.]' });
  // Reading new uncovered lines (225–254) passes cleanly because lines 233–254 have count 0.
  g.turn();
  expect(g.call('read', { path: 'sheet.py', offset: 225, limit: 30 })).toBeUndefined();
  // Asking again right after the refusal passes through (escape hatch).
  g.turn();
  g.state.entries = [...twice, ...ran('read', { path: 'sheet.py', offset: 189, limit: 30 }, shifted!.reason!, true)];
  expect(g.call('read', { path: 'sheet.py', offset: 189, limit: 30 })).toBeUndefined();
  // Editing the same file resets the read count cleanly; editing an unrelated file does not.
  expect(readRepeatCount([...twice, ...ran('edit', { path: 'other.py' }, 'Successfully replaced 1 block(s).')], 'sheet.py', 189, 218).times).toBe(2);
  expect(readRepeatCount([...twice, ...ran('edit', { path: 'sheet.py' }, 'Successfully replaced 1 block(s).')], 'sheet.py', 189, 218).times).toBe(0);

  // High-overlap (>= 80%) catches 1-line offset shifts (184–223: 39/40 = 97.5% read twice), while ~55% overlap into unread lines passes.
  const disk = numbered(260);
  expect(readMatchesDisk(disk, { from: 185, to: 232 }, chunk185)).toBe(true);
  expect(readMatchesDisk(disk.map((line, idx) => idx === 190 ? 'changed!' : line), { from: 185, to: 232 }, chunk185)).toBe(false);
  expect(readRepeatCount(twice, 'sheet.py', 184, 223, disk)).toEqual({ times: 2, refused: false });
  expect(readRepeatCount(twice, 'sheet.py', 210, 249, disk)).toEqual({ times: 0, refused: false });

  // Shell commands (unittest, grep) do NOT reset the counter when disk lines still match, but DO reset when disk changed.
  const afterTest = [...twice, ...ran('bash', { command: 'python -m unittest -q' }, 'FAILED (failures=1)', true)];
  expect(readRepeatCount(afterTest, 'sheet.py', 189, 218, disk)).toEqual({ times: 2, refused: false });
  const modifiedDisk = disk.map((line, idx) => idx === 190 ? 'mutated by sed' : line);
  expect(readRepeatCount(afterTest, 'sheet.py', 189, 218, modifiedDisk)).toEqual({ times: 0, refused: false });

  // Range-scoped escape hatch: a refusal for 189–218 lets a retry of 189–218 pass, but does NOT let a DIFFERENT
  // already-read-twice range (1–30) skip its own refusal.
  const chunk1 = `${numbered(30, 1).join('\n')}\n\n[230 more lines in file. Use offset=31 to continue.]`;
  const bothRangesTwice = [
    entry({ role: 'user', content: 'Fix sheet.py.' }),
    ...ran('read', { path: 'sheet.py', offset: 1, limit: 30 }, chunk1),
    ...ran('read', { path: 'sheet.py', offset: 1, limit: 30 }, chunk1),
    ...ran('read', { path: 'sheet.py', offset: 185, limit: 70 }, chunk185),
    ...ran('read', { path: 'sheet.py', offset: 185, limit: 70 }, chunk185),
    ...ran('read', { path: 'sheet.py', offset: 189, limit: 30 }, shifted!.reason!, true),
  ];
  expect(readRepeatCount(bothRangesTwice, 'sheet.py', 189, 218, disk)).toEqual({ times: 2, refused: true });
  expect(readRepeatCount(bothRangesTwice, 'sheet.py', 1, 30, disk)).toEqual({ times: 2, refused: false });
  g.turn();
  g.state.entries = bothRangesTwice;
  expect(g.call('read', { path: 'sheet.py', offset: 1, limit: 30 })?.block).toBe(true);

  // Pure `sed -n 'A,Bp' file` shell commands are tracked as range reads too (closing the bash sed-n bypass),
  // while real commands (`grep`, `sed -i`, pipes, `wc`) are untouched.
  expect(shellReadRanges("sed -n '1,30p' sheet.py")).toEqual([{ path: 'sheet.py', from: 1, to: 30 }]);
  expect(shellReadRanges("sed -n '1,30p' sheet.py; echo ----; sed -n '185,220p' sheet.py")).toEqual([
    { path: 'sheet.py', from: 1, to: 30 }, { path: 'sheet.py', from: 185, to: 220 },
  ]);
  expect(shellReadRanges("sed -i 's/a/b/' sheet.py")).toEqual([]);
  expect(shellReadRanges("sed -n '1,30p' sheet.py | grep foo")).toEqual([]);
  expect(shellReadRanges("sed -n '1,30p' sheet.py; wc -l sheet.py")).toEqual([]);
  // Refused `read(189-218)` lets an overlapping `sed -n '185,220p'` pass once (escape hatch), while a DIFFERENT
  // already-read-twice range (`sed -n '1,30p'`) is blocked once and then passes on immediate retry.
  g.turn();
  expect(g.call('bash', { command: "sed -n '185,220p' sheet.py" })).toBeUndefined();
  g.turn();
  const sedBlocked = g.call('bash', { command: "sed -n '1,30p' sheet.py" });
  expect(sedBlocked?.block).toBe(true);
  expect(sedBlocked?.reason).toContain('Lines 1–30 of sheet.py were already read 2 times');
  g.turn();
  g.state.entries = [...bothRangesTwice, ...ran('bash', { command: "sed -n '1,30p' sheet.py" }, sedBlocked!.reason!, true)];
  expect(g.call('bash', { command: "sed -n '1,30p' sheet.py" })).toBeUndefined();
  // Two prior `sed -n` reads count toward readRepeatCount for a subsequent `read` or shifted `sed -n`.
  const sedTwice = [
    entry({ role: 'user', content: 'Inspect.' }),
    ...ran('bash', { command: "sed -n '50,90p' sheet.py" }, numbered(41, 50).join('\n')),
    ...ran('bash', { command: "sed -n '50,90p' sheet.py" }, numbered(41, 50).join('\n')),
  ];
  expect(readRepeatCount(sedTwice, 'sheet.py', 52, 88, disk)).toEqual({ times: 2, refused: false });
  await rm(cwd, { recursive: true, force: true });
});
