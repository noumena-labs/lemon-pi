import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { buildCheckpoint, checkpointDue, compactCommandOutput, lastCommandNote, readCoverage, renderCheckpoint, requestTokens, stepLabel } from '../src/provider/checkpoint.js';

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
    .toBe('edit game.js: replaced "function draw(){ /* STUB */ }", "score = 0;" (4 lines now)');
  expect(stepLabel('read', { path: 'game.js', offset: 55, limit: 50 })).toBe('read game.js lines 55–104');
  expect(stepLabel('read', { path: 'game.js', offset: 55 })).toBe('read game.js from line 55');
  expect(stepLabel('read', { path: 'game.js' })).toBe('read game.js');
  expect(stepLabel('bash', { command: 'node   --check\n game.js' })).toBe('bash node --check game.js');
  expect(stepLabel('grep', { pattern: 'burst', path: 'src' })).toBe('grep burst in src');
});

it('is due when the next reply would have less than a quarter of the window, counting what is sent: of long reasoning its end, or nothing after a change', () => {
  const said = (chars: number) => [{ role: 'user', content: 'x'.repeat(chars), timestamp: 0 }] as never;
  // 2,400 characters of prompt and tools at 2.4 a token, and 60 tokens beside the text.
  expect(requestTokens(said(2400), 2400, 6144)).toBe(2060);
  expect(checkpointDue(said(8400), 2400, 6144)).toBe(false);
  expect(checkpointDue(said(8700), 2400, 6144)).toBe(true);
  // Reasoning within an eighth of the window is sent again and counts. Longer reasoning of a reply that changed a
  // file is not sent, so it takes no room; of a reply that only read, the end is sent, an eighth of the window.
  const reasoned = (chars: number, name = 'read') => [{ role: 'assistant', content: [{ type: 'thinking', thinking: 'x'.repeat(chars) }, { type: 'toolCall', id: 'a', name, arguments: { path: 'game.js' } }], timestamp: 0 }] as never;
  expect(requestTokens(reasoned(1200), 0, 6144)).toBe(570);
  expect(requestTokens(reasoned(1200, 'edit'), 0, 6144)).toBe(570);
  expect(requestTokens(reasoned(9000, 'edit'), 0, 6144)).toBe(70);
  expect(requestTokens(reasoned(1844, 'write'), 0, 6144)).toBe(70);
  expect(requestTokens(reasoned(1844), 0, 6144)).toBe(838);
  expect(requestTokens(reasoned(9000), 0, 6144)).toBe(838);
  expect(checkpointDue(reasoned(9000), 2400, 6144)).toBe(false);
});

it('writes the checkpoint of a loop of reads: each repeat marked, the next STUB line named, the last read kept', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-checkpoint-'));
  const stub = 'def save(path, items):  # STUB: write the items as JSON, indented';
  const source = `ITEMS = []\n${stub}\n    pass\n`;
  await writeFile(join(cwd, 'store.py'), source);
  const top = { path: 'store.py', offset: 1, limit: 54 }, rest = { path: 'store.py', offset: 55, limit: 50 };
  const entries = [user('ask', 'Write store.py: load and save a list of items.'), ...exchange('write', 'write', { path: 'store.py', content: source }),
    ...exchange('a', 'read', top), ...exchange('b', 'read', rest), ...exchange('c', 'read', top), ...exchange('d', 'read', rest, 'ITEMS = []')];
  const checkpoint = buildCheckpoint(cwd, entries, 6144, 2400);
  expect(checkpoint.summary).toBe(['## Requests', '- Write store.py: load and save a list of items.', '## Steps so far', '1. write store.py: 4 lines', '2. read store.py lines 1–54',
    '3. read store.py lines 55–104', '4. read store.py lines 1–54 (repeated)', '5. read store.py lines 55–104 (repeated)',
    'Already read since last change: store.py lines 1–104.',
    '[Warp file view, read from disk now]', 'store.py (3 lines)', '1: ITEMS = []',
    'STUB lines at 2, exactly as on disk (each is the whole oldText of an edit):', stub,
    'Next: fill the STUB lines in store.py with edit, a few per call, starting at line 2. A STUB line quoted above is its exact oldText; check earlier helpers first if you need their exact fields or return values.',
    'Below are your last 3 steps with their results, as they happened. They are done: they are the last steps listed, and the file view already includes them. Continue from their results.'].join('\n'));
  // Up to three recent investigation exchanges stay together when they leave room, so cross-section reads survive together.
  expect(checkpoint.firstKeptEntryId).toBe('b');
  expect(checkpoint.details).toEqual({ readFiles: ['store.py'], modifiedFiles: ['store.py'] });

  // A large read steps down cleanly across tiered headroom floors: 3 exchanges (7/16 of window), 2 exchanges (3/8), 1 exchange (1/4), then none.
  const large = (chars: number) => [...entries.slice(0, -1), result('d', 'read', 'x'.repeat(chars))];
  expect(buildCheckpoint(cwd, large(1200), 6144, 2400).firstKeptEntryId).toBe('b');
  expect(buildCheckpoint(cwd, large(2600), 6144, 2400).firstKeptEntryId).toBe('c');
  expect(buildCheckpoint(cwd, large(4200), 6144, 2400).firstKeptEntryId).toBe('d');
  expect(buildCheckpoint(cwd, large(7000), 6144, 2400).firstKeptEntryId).toBeNull();
  expect(buildCheckpoint(cwd, large(7000), 6144, 2400).summary).not.toContain('Below is your last step');
  expect(buildCheckpoint(cwd, entries, 6144).firstKeptEntryId).toBeNull();

  // A tiny-guard refusal ("already above") is kept WITH the read it refers to when both fit, and never kept alone
  // without that read (preventing a checkpoint from telling the model lines are "above" right after evicting them).
  const readThenRefused = [user('ask', 'Read store.py.'), ...exchange('r1', 'read', top, 'y'.repeat(1800)),
    ...exchange('r2', 'read', top, '[Warp: lines 1–54 of store.py are already above, from your earlier read, and the file has not changed. Act on them now: edit, or read other lines.]', true)];
  expect(buildCheckpoint(cwd, readThenRefused, 6144, 2400).firstKeptEntryId).toBe('r1');
  const hugeReadThenRefused = [user('ask', 'Read store.py.'), ...exchange('r1', 'read', top, 'y'.repeat(7500)),
    ...exchange('r2', 'read', top, '[Warp: lines 1–54 of store.py are already above, from your earlier read, and the file has not changed. Act on them now: edit, or read other lines.]', true)];
  expect(buildCheckpoint(cwd, hugeReadThenRefused, 6144, 2400).firstKeptEntryId).toBeNull();
  // A chain of consecutive guard refusals is dropped cleanly to a fresh checkpoint instead of echoing refusal loops.
  const refusalChain = [
    user('ask', 'Read store.py.'),
    ...exchange('r1', 'read', top, 'y'.repeat(800)),
    ...exchange('r2', 'read', top, '[Warp: lines 1–54 of store.py are already above, from your earlier read, and the file has not changed. Act on them now: edit, or read other lines.]', true),
    ...exchange('r3', 'read', { path: 'store.py', offset: 2, limit: 53 }, '[Warp: lines 2–54 of store.py are already above, from your earlier read, and the file has not changed. Act on them now: edit, or read other lines.]', true),
  ];
  expect(buildCheckpoint(cwd, refusalChain, 6144, 2400).firstKeptEntryId).toBeNull();
  // requestTokens omits reasoning on a Warp-refused turn (matching convertMessages).
  const normalToks = requestTokens([...exchange('ok1', 'read', top, 'ok').map(e => (e as { message: unknown }).message)] as never, 0, 6144, 2.4);
  const refusedToks = requestTokens([...exchange('rf1', 'read', top, '[Warp: not run. Lines 1–54 were already read.]', true).map(e => (e as { message: unknown }).message)] as never, 0, 6144, 2.4);
  expect(refusedToks).toBeLessThan(normalToks - 300);
  // An exchange that only changed files stays within a fifth of the window: the view holds what it did, and the next
  // edit needs the room. One Warp answered, or that failed, stays together with its preceding reads when they fit.
  const edit = (chars: number, said = 'Successfully replaced 1 block(s) in store.py.\n[Warp check of store.py: 3 lines; 1 STUB line left, at 2.]', isError = false) =>
    buildCheckpoint(cwd, [...entries, ...exchange('e', 'edit', { path: 'store.py', edits: [{ oldText: 'x', newText: 'y'.repeat(chars) }] }, said, isError)], 6144, 2400).firstKeptEntryId;
  expect(edit(600)).toBe('e');
  expect(edit(3000)).toBeNull();
  expect(edit(3000, 'Successfully replaced 1 block(s) in store.py.\n[Warp: applied only edits[0]. In store.py, edits[1] matched nothing exactly; the closest lines are 1–1:\nITEMS = []]')).toBe('d');
  expect(edit(3000, 'Could not find the exact text in store.py.', true)).toBe('d');
  // A final answer is not an exchange to keep.
  expect(buildCheckpoint(cwd, [...entries, entry('done', { role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Done.' }], timestamp: 0 })], 6144, 2400).firstKeptEntryId).toBeNull();

  // A reply the limit cut off is the last thing on the branch, and the model does not see it again: the checkpoint
  // says what happened, with the size of the call it lost when it was writing one, and keeps nothing before it.
  const cut = (diagnostics?: unknown) => entry('cut', { role: 'assistant', stopReason: 'length', content: [{ type: 'thinking', thinking: 'All of save() in one edit.' }], ...(diagnostics ? { diagnostics } : {}), timestamp: 0 });
  const lost = buildCheckpoint(cwd, [...entries, cut([{ type: 'warp_tool_call_lost', timestamp: 0, details: { outputTokens: 1796 } }])], 6144, 2400);
  expect(lost.summary.endsWith('exact fields or return values.\nYour last reply was cut off at the window\'s limit while writing a tool call of about 1,796 tokens, and the call was lost: nothing of it was written, and it is not among the steps above. Write less in one call: one part now, and the rest left as STUB lines that say what is planned.')).toBe(true);
  expect(lost.firstKeptEntryId).toBeNull();
  expect(buildCheckpoint(cwd, [...entries, cut()], 6144, 2400).summary.endsWith('exact fields or return values.\nYour last reply was cut off at the window\'s limit before it finished. Keep this one shorter.')).toBe(true);
  // Once a step follows it, it is not said again.
  expect(buildCheckpoint(cwd, [...entries, cut(), ...exchange('e', 'read', top)], 6144, 2400).summary).not.toContain('cut off');

  // A change to a file ends the repeats. With the stub filled there is no next work to name: whether the code is
  // right is not Warp's to say.
  await writeFile(join(cwd, 'store.py'), 'ITEMS = []\ndef save(path, items):\n    dump(items)\n');
  const edited = buildCheckpoint(cwd, [...entries, ...exchange('e', 'edit', { path: 'store.py', edits: [{ oldText: stub, newText: 'def save(path, items):\n    dump(items)' }] }), ...exchange('f', 'read', top)], 6144, 2400);
  expect(edited.summary).toContain('6. edit store.py: replaced "def save(path, items):  # STUB: write the items…" (2 lines now)\n7. read store.py lines 1–54\n');
  expect(edited.summary.endsWith('2–3: def save(path, items):\nBelow is your last step with its result, as it happened. It is done: it is the last step listed, and the file view already includes it. Continue from its result.')).toBe(true);
  // A failed edit changed nothing.
  const failed = buildCheckpoint(cwd, [...entries, ...exchange('e', 'edit', { path: 'store.py', edits: [{ oldText: 'nope', newText: 'x' }] }, 'Could not find the exact text in store.py.', true)], 6144, 2400);
  expect(failed.summary).toContain('6. edit store.py: replaced "nope" (1 line now) → failed: Could not find the exact text in store.py.');
  // A file that does not parse comes first, with its line quoted so the fix needs no read.
  await writeFile(join(cwd, 'cli.js'), 'const store = require("./store");\nfunction main(argv) {\n  return argv +;\n}\n');
  const broken = buildCheckpoint(cwd, [...entries, ...exchange('e', 'write', { path: 'cli.js', content: 'x' })], 6144, 2400).summary;
  expect(broken).toContain("cli.js (4 lines): syntax error at line 3: Unexpected token ';'\nline 3, exactly as on disk:\n  return argv +;\n");
  expect(broken).toContain("Next: fix in cli.js: syntax error at line 3: Unexpected token ';'. Its line is quoted above, exact; no read is needed.\nBelow is your last step");
  // An edit Warp applied in part is listed with the parts that were applied.
  const partly = buildCheckpoint(cwd, [...entries, ...exchange('e', 'edit', { path: 'store.py', edits: [{ oldText: 'a', newText: 'b' }, { oldText: 'nope', newText: 'x' }] },
    'Successfully replaced 1 block(s) in store.py.\n[Warp: applied only edits[0]. In store.py, edits[1] matched nothing exactly; the closest lines are 1–1:\nITEMS = []\nSend what was left out again, with oldText copied exactly from the file.]')], 6144, 2400);
  expect(partly.summary).toContain('6. edit store.py: replaced "a", "nope" (2 lines now) → applied only edits[0]');
  // Finished files, and a session that wrote none, have no next work to name.
  expect(buildCheckpoint(cwd, entries.slice(0, 3), 6144, 2400).summary).not.toContain('Next:');
  expect(buildCheckpoint(cwd, [user('ask', 'What is in notes.md?'), ...exchange('a', 'read', { path: 'notes.md' })], 6144, 2400).summary)
    .toBe('## Requests\n- What is in notes.md?\n## Steps so far\n1. read notes.md\nBelow is your last step with its result, as it happened. It is done: it is the last step listed. Continue from its result.');
  await rm(cwd, { recursive: true, force: true });
});

it('keeps a checkpoint to its share: older steps and later requests give way, the view and the next work stay', () => {
  const parts = { requests: ['Write the tool.', ...Array.from({ length: 6 }, (_, at) => `Change ${at}: ${'make it brighter '.repeat(30)}`)],
    steps: Array.from({ length: 40 }, (_, at) => `edit app.js: replaced part${at} ${'x'.repeat(60)}`), view: '[Warp file view, read from disk now]\napp.js (300 lines): syntax OK', next: 'Next: fill the STUB lines in app.js.' };
  const checkpoint = renderCheckpoint(parts, 2950);
  expect(checkpoint.length).toBeLessThanOrEqual(2950);
  expect(checkpoint).toMatch(/^## Requests\n- Write the tool\.\n- \(3 more requests\)\n- Change 3: /);
  expect(checkpoint).toContain('- Change 5: ');
  expect(checkpoint).toMatch(/## Steps so far\n\((\d+) earlier steps not listed\)\n(\d+)\. edit app\.js: replaced part/);
  const [, earlier, first] = /\((\d+) earlier steps not listed\)\n(\d+)\./.exec(checkpoint)!;
  expect(Number(first)).toBe(Number(earlier) + 1);
  expect(checkpoint).toContain('\n40. edit app.js: replaced part39 ');
  expect(checkpoint.endsWith('[Warp file view, read from disk now]\napp.js (300 lines): syntax OK\nNext: fill the STUB lines in app.js.')).toBe(true);
  // With no room at all the latest three steps are still listed (with long step lines capped).
  expect(renderCheckpoint(parts, 100)).toMatch(/\(37 earlier steps not listed\)\n38\. [^\n]+\n39\. [^\n]+\n40\. /);
});

it('calibrates checkpointDue from measured Warp usage on dense code and keeps checkpoint length bounded with keptNote', async () => {
  // Dense code tokenizes around 2.0 chars/token: 4,000 prior chars measured 2,060 tokens (2,000 after 60 slack).
  const dense = [
    { role: 'user', content: 'x'.repeat(2000), timestamp: 0 },
    { role: 'assistant', content: [{ type: 'toolCall', id: 'c', name: 'read', arguments: { path: 'a.js' } }], usage: { input: 1060, cacheRead: 1000, output: 20 }, timestamp: 0 },
    { role: 'toolResult', toolCallId: 'c', toolName: 'read', content: [{ type: 'text', text: 'y'.repeat(5300) }], isError: false, timestamp: 0 },
  ] as never;
  // At 2.4 chars/token (9,350 / 2.4 + 60 = 3,956) this would NOT trigger; calibrated at 2.0 (9,350 / 2.0 + 60 = 4,735) it DOES.
  expect(checkpointDue(dense, 2000, 6144, 2.4)).toBe(false);
  expect(checkpointDue(dense, 2000, 6144)).toBe(true);
  const cwd = await mkdtemp(join(tmpdir(), 'warp-budget-'));
  await writeFile(join(cwd, 'big.js'), Array.from({ length: 40 }, (_, i) => `function f${i}(a, b) {\n  return a + b + ${i};\n}`).join('\n') + '\n');
  const entries = [user('ask', 'Build big.js cleanly.'), ...exchange('w', 'write', { path: 'big.js', content: 'x' }), ...exchange('r', 'read', { path: 'big.js', offset: 1, limit: 20 }, 'ok')];
  const cp = buildCheckpoint(cwd, entries, 6144, 2400);
  // Accounting for keptNote before sizing the view prevents the checkpoint from blowing past its fifth-of-window budget (~2,949 chars).
  expect(cp.summary.length).toBeLessThanOrEqual(2949);
  await rm(cwd, { recursive: true, force: true });
});

it('records clamped read ranges, merges read coverage, preserves last-command output, and reminds to re-run after edits', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-wave2-cp-'));
  await writeFile(join(cwd, 'ledger.py'), 'CREDIT = {"liability"}\nclass Ledger:\n    def post(self):\n        return 1\n');
  const clamped1 = 'line1\nline2\n\n[232 more lines in file. Use offset=41 to continue.]';
  const clamped2 = 'line41\nline42\n\n[200 more lines in file. Use offset=73 to continue.]';
  const testOut = 'total 8\n-rw-r--r-- dense_ledger.py\n' + 'trace detail\n'.repeat(25) + 'AssertionError: -1200.0 != 1200.0\nFAILED (failures=1, errors=2)';
  const entries = [
    user('u1', 'Fix dense_ledger.py without changing tests.'),
    ...exchange('b1', 'bash', { command: 'ls -la && python -m unittest -q 2>&1 | head -80' }, testOut, false),
    ...exchange('r1', 'read', { path: 'ledger.py', offset: 1, limit: 115 }, clamped1),
    ...exchange('r2', 'read', { path: 'ledger.py', offset: 41, limit: 115 }, clamped2),
    ...exchange('r3', 'read', { path: 'ledger.py', offset: 73, limit: 115 }, "[Warp: this step's reads already fill what the window holds of one step. Read ledger.py from line 73 in your next step.]", true),
  ];
  // Clamped read range prefers Pi's exact `Use offset=N` footer over the originally requested limit (115).
  expect(stepLabel('read', { path: 'ledger.py', offset: 1, limit: 115 }, clamped1)).toBe('read ledger.py lines 1–40');
  expect(readCoverage(entries)).toBe('Already read since last change: ledger.py lines 1–72.');
  // Piped command (isError=false) still keeps its tail-biased verbatim output when not already in kept exchanges.
  const cmd = lastCommandNote(entries, new Set(['r1', 'r2']));
  expect(cmd).toContain('Last command (step 1): ls -la && python -m unittest -q 2>&1 | head -80');
  expect(cmd).toContain('FAILED (failures=1, errors=2)');
  expect(lastCommandNote(entries, new Set(['b1']))).toBeUndefined();

  // Checkpoint includes read-only outline of ledger.py + verbatim test failure output + true clamped ranges.
  const cp = buildCheckpoint(cwd, entries, 6144, 2400);
  expect(cp.summary).toContain('2. read ledger.py lines 1–40');
  expect(cp.summary).toContain('3. read ledger.py lines 41–72');
  expect(cp.summary).toContain('4. read ledger.py lines 73–187 → deferred to next step');
  expect(cp.summary).toContain('Already read since last change: ledger.py lines 1–72.');
  expect(cp.summary).toContain('FAILED (failures=1, errors=2)');
  expect(cp.summary).toContain('ledger.py (4 lines, read-only)');

  // Once a file is edited after a failing command, stale output is replaced by a factual reminder to re-run it.
  const afterEdit = [
    user('u1', 'Fix tests.'),
    ...exchange('b1', 'bash', { command: 'python test_sheet.py' }, 'FAIL empty get got=0 want=None', true),
    ...exchange('e1', 'edit', { path: 'ledger.py', edits: [{ oldText: 'a', newText: 'b' }] }, 'Successfully replaced 1 block(s).'),
  ];
  expect(lastCommandNote(afterEdit, new Set(['e1']))).toBe('Note: step 1 (python test_sheet.py) failed before your later edit; re-run it to verify.');
  await rm(cwd, { recursive: true, force: true });
});

it('caps listed steps at 8, verifies read coverage across shell calls, and preserves active multi-failure diagnostics', async () => {
  // Even with abundant budget (5,000 chars), renderCheckpoint caps ## Steps so far at 8 steps instead of bloating with old reads.
  const manyReads = renderCheckpoint({
    requests: ['Fix dense_ledger.py.'],
    steps: Array.from({ length: 25 }, (_, i) => `read dense_ledger.py lines ${i * 10 + 1}–${i * 10 + 10}`),
  }, 5000);
  expect(manyReads).toContain('(17 earlier steps not listed)\n18. read dense_ledger.py lines 171–180');
  expect(manyReads).toContain('\n25. read dense_ledger.py lines 241–250');
  expect(manyReads).not.toContain('\n17. ');

  // readCoverage survives shell commands and unrelated edits when disk matches, and resets when disk changes.
  const cwd = await mkdtemp(join(tmpdir(), 'warp-wave3-cp-'));
  const fileLines = Array.from({ length: 20 }, (_, i) => `line_${i + 1} = ${i + 1}`);
  await writeFile(join(cwd, 'ledger.py'), `${fileLines.join('\n')}\n`);
  const r1Text = `${fileLines.slice(0, 10).join('\n')}\n\n[10 more lines in file. Use offset=11 to continue.]`;
  const r2Text = fileLines.slice(10, 20).join('\n');
  const covEntries = [
    user('u1', 'Fix ledger.py.'),
    ...exchange('r1', 'read', { path: 'ledger.py', offset: 1, limit: 10 }, r1Text),
    ...exchange('b1', 'bash', { command: 'python -m unittest -q' }, 'FAILED (failures=1)', true),
    ...exchange('eOther', 'edit', { path: 'notes.txt', edits: [{ oldText: 'a', newText: 'b' }] }, 'Successfully replaced 1 block(s).'),
    ...exchange('r2', 'read', { path: 'ledger.py', offset: 11, limit: 10 }, r2Text),
  ];
  expect(readCoverage(covEntries, undefined, cwd)).toBe('Already read since last change: ledger.py lines 1–20.');
  // Pure `sed -n` shell reads also merge into readCoverage cleanly.
  const sedCovEntries = [
    user('u1', 'Fix ledger.py.'),
    ...exchange('r1', 'read', { path: 'ledger.py', offset: 1, limit: 10 }, r1Text),
    ...exchange('s1', 'bash', { command: "sed -n '11,20p' ledger.py" }, r2Text),
  ];
  expect(readCoverage(sedCovEntries, undefined, cwd)).toBe('Already read since last change: ledger.py lines 1–20.');
  // Mutate line 2 on disk (simulating a destructive shell edit like sed -i): pre-shell read no longer matches disk.
  await writeFile(join(cwd, 'ledger.py'), `${['line_1 = 1', 'MUTATED', ...fileLines.slice(2)].join('\n')}\n`);
  expect(readCoverage(covEntries, undefined, cwd)).toBeUndefined();

  // lastCommandNote keeps an unfixed failing command across later passing grep/inspection commands.
  const workPath = 'C:\\Users\\dev\\project\\work\\dense-edit';
  const multiFail = [
    `  File "${workPath}\\test_dense_ledger.py", line 40, in test_fx`,
    '    led.post(date(2026, 2, 1), "EUR", [...])',
    '    ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^',
    `  File "${workPath}\\dense_ledger.py", line 143, in post`,
    '    if abs(base_dr - base_cr) > 0.01: raise LedgerError("out of balance")',
    '                                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^',
    'dense_ledger.LedgerError: Entry out of balance in USD: debits=90.91, credits=110.00',
    '======================================================================',
    '[Warp: 8 of 41 lines left out here; this window holds no more of one step\'s output.]',
    'dense_ledger.LedgerError: Entry out of balance in USD: debits=0.00, credits=3300.00',
    '======================================================================',
    'FAIL: test_revenue_normal_balance (test_dense_ledger.DenseLedgerTests)',
    '----------------------------------------------------------------------',
    'Traceback (most recent call last):',
    `  File "${workPath}\\test_dense_ledger.py", line 28, in test_revenue_normal_balance`,
    '    self.assertEqual(led.account_balance("4000"), 1200.00)',
    '    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^',
    'AssertionError: -1200.0 != 1200.0',
    '----------------------------------------------------------------------',
    'Ran 4 tests in 0.005s',
    'FAILED (failures=1, errors=2)',
  ].join('\n');
  const compact = compactCommandOutput(multiFail, 700, workPath);
  expect(compact.length).toBeLessThanOrEqual(700);
  expect(compact).not.toContain('^^^^^^');
  expect(compact).not.toContain(workPath);
  expect(compact).toContain('debits=90.91, credits=110.00');
  expect(compact).toContain('debits=0.00, credits=3300.00');
  expect(compact).toContain('AssertionError: -1200.0 != 1200.0');
  expect(compact).toContain('FAILED (failures=1, errors=2)');

  // Keeps the failing test run even when a passing `grep` ran afterward with no edit in between.
  const failThenGrep = [
    user('u1', 'Fix sheet.py.'),
    ...exchange('bFail', 'bash', { command: 'python test_sheet.py' }, `${'PASS formula evaluation check got=12345 want=12345\n'.repeat(20)}Traceback (most recent call last):\n  File "${workPath}\\test_sheet.py", line 69, in <module>\n    s2.set("B1", "=SUM(A1:A5)")\n  File "${workPath}\\sheet.py", line 154, in primary\n    raise ValueError("bad range end %r" % v2)\nValueError: bad range end '5'\nCommand exited with code 1`, true),
    ...exchange('bGrep', 'bash', { command: 'grep -n ":" test_sheet.py' }, '69:s2.set("B1", "=SUM(A1:A5)")', false),
  ];
  const preserved = lastCommandNote(failThenGrep, new Set(['bGrep']), undefined, 700, workPath);
  expect(preserved).toContain('Last command (step 1, failed): python test_sheet.py');
  expect(preserved).toContain('File "test_sheet.py", line 69');
  expect(preserved).toContain('s2.set("B1", "=SUM(A1:A5)")');
  expect(preserved).toContain("ValueError: bad range end '5'");
  expect(preserved).not.toContain('PASS formula');

  // Re-running the exact same failing command and having it pass clears lastFailed.
  const failThenPass = [
    ...failThenGrep,
    ...exchange('bPass', 'bash', { command: 'python test_sheet.py' }, 'ALL PASS', false),
  ];
  expect(lastCommandNote(failThenPass, new Set(), undefined, 700, workPath)).toBe('Last command (step 3): python test_sheet.py\nALL PASS');
  await rm(cwd, { recursive: true, force: true });
});
