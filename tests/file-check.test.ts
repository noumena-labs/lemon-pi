import { readFileSync } from 'node:fs';
import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { checkFile, checkPath, editMissHint, registerFileCheck } from '../src/provider/file-check.js';
import { fileFacts, problems } from '../src/provider/file-facts.js';
import { model } from './fixtures.js';

const page = (script: string) => `<!DOCTYPE html>\n<html>\n<body>\n<canvas id="c"></canvas>\n<script>\n${script}\n</script>\n</body>\n</html>`;
const generated = (name: string) => readFileSync(join(import.meta.dirname, 'generated', name), 'utf8');

it('names the functions a file calls but never declares, as in the small-window breakout runs', () => {
  // From the 01:39 run: Part 2 called a helper from a plan that no part wrote.
  const game = page([
    'const ctx = document.getElementById("c").getContext("2d");',
    'function hitBrick(b) { b.hp--; burst(b.x, b.y, b.hue, 14); if (b.hp <= 0) applyPow(b); }',
    'function applyPow(b) { pop(b.x, b.y, "WIDE!"); }',
    'function pop(x, y, text) { ctx.fillText(text, x, y); }',
    'function loop(t) { requestAnimationFrame(loop); }',
    'const bricks = [{ x: 1, y: 2, hp: 1, hue: 40 }];',
    'addEventListener("keydown", e => keys[e.key] = true);',
    'requestAnimationFrame(loop);',
  ].join('\n'));
  expect(checkFile('breakout.html', game)).toBe('[Warp check of breakout.html: syntax OK; calls functions it never declares: burst; defines hitBrick, applyPow, pop, loop.]');
});

it('does not mistake declarations, callbacks, globals, strings or comments for missing functions or fields', () => {
  const clean = [
    'import { clamp as fit } from "./math.js";',
    'const sfx = { paddle() { beep(220); }, brick: () => beep(440) };',
    'class Ball { constructor(x) { this.x = x; } step(dt) { this.x += dt; } }',
    'function beep(f) { const ac = new AudioContext(); return ac.currentTime + f; }',
    'function each(list, fn) { for (const item of list) fn(item); }',
    'const run = (cb) => cb(), twice = g => { g(); g(); };',
    'const { draw, update } = makeLoop();',
    'function makeLoop() { return { draw() {}, update() {} }; }',
    'let a = 0, b = function () {};',
    'try { b(); } catch (err) { console.error(err.message); }',
    'const text = "burst(1, 2)" + \'missing()\';  // burst() is in a comment, as is p.speed',
    '/* explode() */ const label = `score ${fit(a)} and missing() of ${sfx.brick.name}`;',
    'const keys = {}; addEventListener("keyup", e => { keys[e.code] = false; }); if (keys.ArrowLeft) a++;',
    // A computed key on a nested object: a run chased "nothing sets .ArrowLeft" for two checkpoints.
    'const S = { keys: {} }; addEventListener("keydown", e => { S.keys[e.key] = true; }); if (S.keys.ArrowRight || S.keys.d) a--;',
    'const re = /"(\\w+)\'/; new Ball(1).step(Math.max(1, parseInt("2")) + JSON.stringify(re).length);',
    'setTimeout(() => draw(), 10); update(); requestAnimationFrame(update); each([text, label], run); twice(sfx.paddle);',
  ].join('\n');
  expect(checkFile('game.mjs', clean)).toBe('[Warp check of game.mjs: syntax OK; defines beep, each, run, twice, makeLoop, b.]');
});

it('reports a syntax error at its line in the file, things defined or listened for twice, and stubs left', () => {
  const broken = page('function draw() {\n  ctx.fillRect(0, 0, 10, 10;\n}');
  expect(checkFile('breakout.html', broken)).toMatch(/^\[Warp check of breakout\.html: syntax error at line 7: missing \) after argument list; defines draw\.\]$/);
  // From the 23:44 run: a part written again redefined Part 1's functions and handlers.
  const repeated = 'function launch() {}\nfunction mkBall() { /* STUB: a ball {x,y,vx,vy} at the paddle */ }\n'
    + 'addEventListener("keydown", launch);\nfunction launch() {}\naddEventListener("keydown", launch);\nmkBall();\n';
  expect(checkFile('game.js', repeated)).toBe("[Warp check of game.js: syntax OK; defines more than once: launch; adds listeners more than once for 'keydown' (lines 3, 5); 1 stub left: mkBall (line 2); defines launch, mkBall.]");
});

it('finds the mismatched fields and handlers of the generated breakout games, and nothing else', () => {
  // The 02:51 run at 6,144 tokens: bricks store a hue that draw() reads as color; the paddle has no speed; Part 4
  // added the input handlers Part 1 had added; the constants Part 1 declared were never used.
  const run = fileFacts('breakout.html', generated('breakout-6k.html'))!;
  expect(run.syntax).toBeUndefined();
  expect(run.unset.map(entry => entry.name)).toEqual(['speed', 'color']);
  expect(run.listeners.map(entry => entry.type)).toEqual(['keydown', 'mousemove', 'mousedown']);
  expect(run.unused).toEqual(['PADDLE_H', 'BALL_R', 'BRICK_COLS', 'BRICK_ROWS', 'BRICK_PAD', 'BRICK_TOP', 'BRICK_SIDE']);
  expect(run.undeclared).toEqual([]); expect(run.duplicates).toEqual([]);
  // The facts the next part needs: the state's fields, the shapes built, the signatures.
  expect(run.objects.find(entry => entry.name === 'S')?.keys).toContain('paddle{x,w,targetW}');
  expect(run.shapes).toContainEqual({ target: 'S.bricks', keys: ['x', 'y', 'w', 'h', 'hp', 'max', 'hue', 'dead', 'wob'], line: 129 });
  expect(run.functions).toContainEqual({ name: 'burst', params: 'x,y,hue,n,spd', line: 144 });
  // An earlier run's parts: a helper never written, a function written twice, handlers added twice.
  const parts = fileFacts('game.js', generated('breakout-parts.js'))!;
  expect(problems(parts)).toEqual(['calls functions it never declares: burst', 'defines more than once: hitBrick',
    'reads properties nothing sets: .maxHp (line 150), .spd (line 187)',
    "adds listeners more than once for 'keydown' (lines 37, 221), 'keyup' (lines 45, 226), 'mousemove' (lines 46, 219), 'mousedown' (lines 47, 220)"]);
});

it('lists what a large file defines within its share, and leaves other files alone', async () => {
  const many = Array.from({ length: 120 }, (_, i) => `function helperNumber${i}() {}`).join('\n');
  const note = checkFile('big.js', many)!;
  expect(note).toMatch(/helperNumber\d+, and \d+ more\.\]$/);
  expect(note.length).toBeLessThan(800);
  expect(checkFile('notes.md', 'function x() { y(); }')).toBeUndefined();
  expect(checkFile('main.py', 'def x(): y()')).toBeUndefined();
  expect(checkPath(tmpdir(), 'missing-file.js')).toBeUndefined();
});

it('quotes the closest lines of the file for an edit that matched nothing, or more than once', () => {
  // From the 02:51 run: an edit guessed the line after the state object.
  const file = 'const S = {\r\n  balls: [],\r\n  parts: [],\r\n};\r\nfunction resetGame(){\r\n  S.balls = [];\r\n}\r\nfunction draw(){}\r\n';
  expect(editMissHint('breakout.html', file, [{ oldText: '  parts: [],\n};\n// ---------- audio' }]))
    .toBe('[Warp: in breakout.html, edits[0] matched nothing exactly; the closest lines are 3–5:\n  parts: [],\n};\nfunction resetGame(){\nCopy oldText exactly from the file.]');
  expect(editMissHint('breakout.html', file, [{ oldText: 'S.balls = [] ;' }]))
    .toBe('[Warp: in breakout.html, edits[0] matched nothing exactly; the closest lines are 6–6:\n  S.balls = [];\nCopy oldText exactly from the file.]');
  expect(editMissHint('breakout.html', 'a();\nb();\na();\n', [{ oldText: 'a();' }]))
    .toBe('[Warp: in breakout.html, edits[0] matched more than once; its first line is at lines 1, 3; add a neighbouring line to make it unique. Lines 1–1:\na();\nCopy oldText exactly from the file.]');
  // An edit that matched, or one sharing nothing with the file, gets no hint.
  expect(editMissHint('breakout.html', file, [{ oldText: 'function draw(){}' }, { oldText: 'zebra quokka' }])).toBeUndefined();
});

it('adds the check to a small Warp window\'s writes and edits, and the closest lines to its failed edits', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-check-'));
  await writeFile(join(cwd, 'game.js'), 'function draw() { burst(); }\n');
  type Handler = (event: Record<string, unknown>, ctx: unknown) => Promise<{ content?: unknown[] } | undefined>;
  let handler: Handler | undefined;
  const models: Record<string, typeof model> = { tiny: { ...model, id: 'tiny', contextWindow: 6144 }, small: { ...model, id: 'small', contextWindow: 24576 }, large: { ...model, id: 'large', contextWindow: 65536 } };
  registerFileCheck({ on: ((name: string, registered: Handler) => { if (name === 'tool_result') handler = registered; }) } as never, id => models[id]);
  const result = (toolName: string, id = 'small', isError = false, provider = 'warp', text = 'Successfully wrote game.js', input: Record<string, unknown> = { path: 'game.js' }) =>
    handler!({ type: 'tool_result', toolName, input, content: [{ type: 'text', text }], isError }, { cwd, model: { provider, id } });
  expect((await result('write'))?.content).toEqual([{ type: 'text', text: 'Successfully wrote game.js' },
    { type: 'text', text: '[Warp check of game.js: syntax OK; calls functions it never declares: burst; defines draw.]' }]);
  expect((await result('edit'))?.content).toHaveLength(2);
  // A tiny window sees the check in its file view instead.
  for (const other of [result('read'), result('write', 'tiny'), result('write', 'large'), result('write', 'small', true), result('write', 'small', false, 'openai')])
    expect(await other).toBeUndefined();
  const missed = { path: 'game.js', edits: [{ oldText: 'function draw() { burst() }', newText: 'x' }] };
  for (const id of ['tiny', 'small'])
    expect((await result('edit', id, true, 'warp', 'Could not find edits[0] in game.js. The oldText must match exactly including all whitespace and newlines.', missed))?.content?.[1])
      .toEqual({ type: 'text', text: '[Warp: in game.js, edits[0] matched nothing exactly; the closest lines are 1–1:\nfunction draw() { burst(); }\nCopy oldText exactly from the file.]' });
  expect(await result('edit', 'large', true, 'warp', 'Could not find edits[0] in game.js.', missed)).toBeUndefined();
});
