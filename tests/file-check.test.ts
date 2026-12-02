import { mkdtempSync, writeFileSync } from 'node:fs';
import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { checkPath, editMissHint, registerFileCheck } from '../src/provider/file-check.js';
import { model } from './fixtures.js';

/** A session branch holding one write of `content`: what the session's own STUB lines are read from. */
const wrote = (content: string) => [{ type: 'message', message: { role: 'assistant', content: [{ type: 'toolCall', id: 'w', name: 'write', arguments: { path: 'app.js', content } }] } }];
const session = (entries: unknown[] = []) => ({ getBranch: () => entries });

it('checks a file for what it can be certain of: its length, whether its JavaScript parses, and the STUB lines the session wrote', () => {
  const stubs = new Set(['function draw() { /* STUB: paint */ }', '# STUB: parse the arguments']);
  const cwd = mkdtempSync(join(tmpdir(), 'warp-check-'));
  const checkFile = (file: string, text: string, written?: Set<string>) => { writeFileSync(join(cwd, file), text); return checkPath(cwd, file, written); };
  expect(checkFile('app.js', 'const a = 1;\nfunction draw() { /* STUB: paint */ }\n', stubs)).toBe('[Warp check of app.js: 2 lines; syntax OK; 1 STUB line left, at 2.]');
  expect(checkFile('app.js', 'const a = 1;\nfunction draw() {}\n', stubs)).toBe('[Warp check of app.js: 2 lines; syntax OK; no STUB left.]');
  expect(checkFile('app.js', 'const a = 1;\nfunction draw() {\n  return a +;\n}\n')).toBe("[Warp check of app.js: 4 lines; syntax error at line 3: Unexpected token ';'.]\nline 3, exactly as on disk:\n  return a +;");
  // The same for a language Warp does not compile: it says what is left to fill and nothing about the code.
  expect(checkFile('tool.py', 'import sys\n# STUB: parse the arguments\ndef main(): pass\n', stubs)).toBe('[Warp check of tool.py: 3 lines; 1 STUB line left, at 2.]');
  // With nothing certain to say, it says nothing: a file it did not compile, in a session that wrote no stub.
  expect(checkFile('tool.py', 'def main(): undefined_name()\n')).toBeUndefined();
  expect(checkFile('notes.md', '# Notes\n')).toBeUndefined();
  // A STUB comment the session did not write is not its to fill.
  expect(checkFile('app.js', 'function legacy() { /* STUB: kept on purpose */ }\n')).toBe('[Warp check of app.js: 1 line; syntax OK.]');
  expect(checkPath(cwd, 'missing-file.js')).toBeUndefined();
});

it('quotes the closest lines of the file for an edit that matched nothing, or more than once', () => {
  // An edit that guessed the line after an object literal.
  const file = 'const S = {\r\n  items: [],\r\n  parts: [],\r\n};\r\nfunction resetStore(){\r\n  S.items = [];\r\n}\r\nfunction draw(){}\r\n';
  expect(editMissHint('store.js', file, [{ oldText: '  parts: [],\n};\n// ---------- output' }]))
    .toBe('[Warp: in store.js, edits[0] matched nothing exactly; the closest lines are 3–5:\n  parts: [],\n};\nfunction resetStore(){\nCopy oldText exactly from the file.]');
  expect(editMissHint('store.js', file, [{ oldText: 'S.items = [] ;' }]))
    .toBe('[Warp: in store.js, edits[0] matched nothing exactly; the closest lines are 6–6:\n  S.items = [];\nCopy oldText exactly from the file.]');
  expect(editMissHint('store.js', 'a();\nb();\na();\n', [{ oldText: 'a();' }]))
    .toBe('[Warp: in store.js, edits[0] matched more than once; its first line is at lines 1, 3; add a neighbouring line to make it unique. Lines 1–1:\na();\nCopy oldText exactly from the file.]');
  // An edit that matched, or one sharing nothing with the file, gets no hint.
  expect(editMissHint('store.js', file, [{ oldText: 'function draw(){}' }, { oldText: 'zebra quokka' }])).toBeUndefined();
});

it('adds the check to a small Warp window\'s writes and edits, and the closest lines to its failed edits', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-check-'));
  await writeFile(join(cwd, 'game.js'), 'function draw() { burst(); }\n');
  const sessionManager = session();
  type Handler = (event: Record<string, unknown>, ctx: unknown) => Promise<{ content?: unknown[] } | undefined>;
  let handler: Handler | undefined;
  const models: Record<string, typeof model> = { tiny: { ...model, id: 'tiny', contextWindow: 6144 }, small: { ...model, id: 'small', contextWindow: 24576 }, large: { ...model, id: 'large', contextWindow: 65536 } };
  registerFileCheck({ on: ((name: string, registered: Handler) => { if (name === 'tool_result') handler = registered; }) } as never, id => models[id]);
  const result = (toolName: string, id = 'small', isError = false, provider = 'warp', text = 'Successfully wrote game.js', input: Record<string, unknown> = { path: 'game.js' }) =>
    handler!({ type: 'tool_result', toolName, input, content: [{ type: 'text', text }], isError }, { cwd, model: { provider, id }, sessionManager });
  expect((await result('write'))?.content).toEqual([{ type: 'text', text: 'Successfully wrote game.js' },
    { type: 'text', text: '[Warp check of game.js: 1 line; syntax OK.]' }]);
  expect((await result('edit'))?.content).toHaveLength(2);
  expect((await result('write', 'tiny'))?.content?.[1]).toEqual({ type: 'text', text: '[Warp check of game.js: 1 line; syntax OK.]' });
  // A stub the call itself writes counts as the session's, before the call is on the branch.
  const tool = 'def main():  # STUB: parse arguments, run\n    pass\n';
  await writeFile(join(cwd, 'tool.py'), tool);
  expect((await result('write', 'tiny', false, 'warp', 'Successfully wrote tool.py', { path: 'tool.py', content: tool }))?.content?.[1])
    .toEqual({ type: 'text', text: '[Warp check of tool.py: 2 lines; 1 STUB line left, at 1.]' });
  for (const other of [result('read'), result('write', 'large'), result('write', 'small', true), result('write', 'small', false, 'openai')])
    expect(await other).toBeUndefined();
  const missed = { path: 'game.js', edits: [{ oldText: 'function draw() { burst() }', newText: 'x' }] };
  for (const id of ['tiny', 'small'])
    expect((await result('edit', id, true, 'warp', 'Could not find edits[0] in game.js. The oldText must match exactly including all whitespace and newlines.', missed))?.content?.[1])
      .toEqual({ type: 'text', text: '[Warp: in game.js, edits[0] matched nothing exactly; the closest lines are 1–1:\nfunction draw() { burst(); }\nCopy oldText exactly from the file.]' });
  expect(await result('edit', 'large', true, 'warp', 'Could not find edits[0] in game.js.', missed)).toBeUndefined();
});

it('applies the parts of a tiny window\'s edit that match, and says which were left out', async () => {
  // Three edits in one call, the third written from memory of a line that was never on disk. Pi applied none, and
  // the model sent all of them four more times.
  const cwd = await mkdtemp(join(tmpdir(), 'warp-partial-'));
  await writeFile(join(cwd, 'game.js'), 'const S = { t: 0, keys: { l: false, r: false } };\nfunction update(dt) { S.t += dt; }\nfunction draw(ctx) { ctx.fillText("OVER", 100, 26); }\n');
  type Handler = (event: Record<string, unknown>, ctx: unknown) => Promise<{ content?: { text: string }[] } | undefined>;
  const handlers: Record<string, Handler> = {};
  const models: Record<string, typeof model> = { tiny: { ...model, id: 'tiny', contextWindow: 6144 }, small: { ...model, id: 'small', contextWindow: 24576 } };
  registerFileCheck({ on: ((name: string, registered: Handler) => { handlers[name] = registered; }) } as never, id => models[id]);
  const update = { oldText: 'function update(dt) { S.t += dt; }', newText: 'function update(dt) { S.t += dt; S.slow -= dt; }' };
  const keys = { oldText: 'keys: { l: false, r: false }', newText: 'keys: { l: false, r: false, u: false }' };
  const hud = { oldText: '  ctx.fillText("SLOW", 100, 26);', newText: '  ctx.fillText("SLOW", 100, 76);' };
  const called = async (id: string, edits: { oldText: string; newText: string }[]) => {
    const input = { path: 'game.js', edits };
    await handlers.tool_call!({ type: 'tool_call', toolName: 'edit', toolCallId: 'call-1', input }, { cwd, model: { provider: 'warp', id } });
    return input;
  };
  const input = await called('tiny', [update, hud, keys]);
  expect(input.edits).toEqual([update, keys]);
  const result = await handlers.tool_result!({ type: 'tool_result', toolName: 'edit', toolCallId: 'call-1', input, content: [{ type: 'text', text: 'Successfully replaced 2 block(s) in game.js.' }], isError: false }, { cwd, model: { provider: 'warp', id: 'tiny' }, sessionManager: session() });
  expect(result?.content?.[1]?.text).toBe('[Warp: applied only edits[0], edits[2]. In game.js, edits[1] matched nothing exactly; the closest lines are 3–3:\nfunction draw(ctx) { ctx.fillText("OVER", 100, 26); }\n'
    + 'Send what was left out again, with oldText copied exactly from the file.]\n[Warp check of game.js: 3 lines; syntax OK.]');
  // Left as it was: an edit none of whose parts match or all of them do, one with a part Pi may still match
  // loosely (its spacing differs), and any edit in a larger window.
  expect((await called('tiny', [hud, { ...hud, oldText: 'ctx.fillText("FAST", 1, 2);' }])).edits).toHaveLength(2);
  expect((await called('tiny', [update, keys])).edits).toHaveLength(2);
  expect((await called('tiny', [update, { ...keys, oldText: 'keys: {l: false, r: false}' }])).edits).toHaveLength(2);
  expect((await called('small', [update, hud, keys])).edits).toHaveLength(3);
  // Once a 16K–32K session escalates (e.g. after writing STUB lines), partial edit application activates automatically.
  const escalatedInput = { path: 'game.js', edits: [update, hud, keys] };
  await handlers.tool_call!({ type: 'tool_call', toolName: 'edit', toolCallId: 'call-esc', input: escalatedInput },
    { cwd, model: { provider: 'warp', id: 'small' }, sessionManager: session(wrote('// STUB: fill\n')) });
  expect(escalatedInput.edits).toEqual([update, keys]);
});

it('applies a tiny window\'s edit whose old text starts or ends with a line the file never had', async () => {
  // Eleven stub lines and then one line the model believed its outline had. Nothing matched, and eleven functions
  // (3,200 tokens) were lost.
  const cwd = await mkdtemp(join(tmpdir(), 'warp-trimmed-'));
  const stubs = 'function update(dt) { /* STUB: move */ }\nfunction draw() { /* STUB: paint */ }\nfunction loop(t) { /* STUB: rAF */ }';
  const filled = 'function update(dt) { S.t += dt; }\nfunction draw() {}\nfunction loop(t) { update(0.016); draw(); requestAnimationFrame(loop); }\nrequestAnimationFrame(loop);';
  const before = `const S = { t: 0 };\n${stubs}\n`;
  await writeFile(join(cwd, 'game.js'), before);
  type Handler = (event: Record<string, unknown>, ctx: unknown) => Promise<{ content?: { text: string }[] } | undefined>;
  const handlers: Record<string, Handler> = {};
  registerFileCheck({ on: ((name: string, registered: Handler) => { handlers[name] = registered; }) } as never, () => ({ ...model, id: 'tiny', contextWindow: 6144 }));
  const ctx = { cwd, model: { provider: 'warp', id: 'tiny' }, sessionManager: session(wrote(before)) };
  const called = async (edits: { oldText: string; newText: string }[]) => {
    const input = { path: 'game.js', edits };
    await handlers.tool_call!({ type: 'tool_call', toolName: 'edit', toolCallId: 'call-1', input }, ctx);
    return input;
  };
  const done = (input: unknown, count: number) => handlers.tool_result!({ type: 'tool_result', toolName: 'edit', toolCallId: 'call-1', input, content: [{ type: 'text', text: `Successfully replaced ${count} block(s) in game.js.` }], isError: false }, ctx);

  const input = await called([{ oldText: `${stubs}\nrequestAnimationFrame(loop);`, newText: filled }]);
  expect(input.edits).toEqual([{ oldText: stubs, newText: filled }]);
  await writeFile(join(cwd, 'game.js'), before.replace(stubs, filled));
  expect((await done(input, 1))?.content?.[1]?.text).toBe('[Warp: edits[0] was applied without this line of its oldText, which is not in the file: requestAnimationFrame(loop);]\n'
    + '[Warp check of game.js: 5 lines; syntax OK; no STUB left.]');

  // A first line the file never had, beside a part that matches nothing: both are said.
  await writeFile(join(cwd, 'game.js'), before);
  const both = await called([{ oldText: 'let score = 0;\nconst S = { t: 0 };', newText: 'const S = { t: 0, score: 0 };' }, { oldText: 'nope();', newText: 'yes();' }]);
  expect(both.edits).toEqual([{ oldText: 'const S = { t: 0 };', newText: 'const S = { t: 0, score: 0 };' }]);
  expect((await done(both, 1))?.content?.[1]?.text).toBe('[Warp: edits[0] was applied without this line of its oldText, which is not in the file: let score = 0;]\n'
    + '[Warp: applied only edits[0]. In game.js, edits[1] matched nothing in the file\nSend what was left out again, with oldText copied exactly from the file.]\n'
    + '[Warp check of game.js: 4 lines; syntax OK; 3 STUB lines left, at 2, 3, 4.]');

  // A STUB line quoted with its comment worded differently is that stub. Matched without it, the new function went
  // in beside the old stub and the file defined draw twice.
  const reworded = await called([{ oldText: 'function update(dt) { /* STUB: move */ }\nfunction draw() { /* STUB: clear, shake, layers */ }', newText: 'function update(dt) {}\nfunction draw() {}' }]);
  expect(reworded.edits).toEqual([{ oldText: 'function update(dt) { /* STUB: move */ }\nfunction draw() { /* STUB: paint */ }', newText: 'function update(dt) {}\nfunction draw() {}' }]);
  expect((await done(reworded, 1))?.content?.[1]?.text).toMatch(/^\[Warp: edits\[0\] was matched by its STUB line: the comment in its oldText is worded differently in the file\]\n\[Warp check of game\.js: /);

  // Left as it was: an end line that is elsewhere in the file, a line missing from the middle, and more than two lines.
  for (const oldText of [`${stubs}\nconst S = { t: 0 };`, stubs.replace('function draw() { /* STUB: paint */ }', 'function render() {}'), `${stubs}\na();\nb();\nc();`])
    expect((await called([{ oldText, newText: filled }])).edits).toEqual([{ oldText, newText: filled }]);
});
