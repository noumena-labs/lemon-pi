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
  // With no stub left the page is also run: its key handler writes to a `keys` nothing declares.
  expect(checkFile('breakout.html', game)).toBe('[Warp check of breakout.html: syntax OK; fails when run (on keydown Space): ReferenceError: keys is not defined at line 12; calls functions it never declares: burst; defines hitBrick, applyPow, pop, loop.]');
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
  // From the 22:32 run: Node names the second declaration, and the model took two turns to find the first.
  expect(checkFile('game.js', 'let AC = null;\nfunction beep() {}\nlet AC = null, keys = {};\nbeep(keys);\n')).toContain("syntax error at line 3: Identifier 'AC' has already been declared (first declared at line 1)");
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
  // Its bricks and power-ups are drawn in a `col` only its particles have, and nothing sets the state `'dead'`.
  expect(problems(parts)).toEqual(['calls functions it never declares: burst', 'defines more than once: hitBrick',
    'reads properties nothing sets: .maxHp (line 150), .spd (line 187)',
    'reads properties its objects lack: bricks objects have no .col (line 141), pows objects have no .col (line 154)',
    "compares state with 'dead' (line 41), but it is only set to 'title', 'play', 'pause', 'over'",
    "adds listeners more than once for 'keydown' (lines 37, 221), 'keyup' (lines 45, 226), 'mousemove' (lines 46, 219), 'mousedown' (lines 47, 220)"]);
});

it('finds what parts written apart disagree on: what a collection\'s objects hold, and the values of a state', () => {
  // From the 18:52 run at 6,144 tokens, which finished with no brick showing and a blank title screen.
  const game = [
    'const S = { mode: \'title\', paddle: { x: 480, w: 120 }, balls: [], bricks: [], parts: [] };',
    'function build() { for (let c = 0; c < 12; c++) S.bricks.push({ x: c * 76, y: 92, hp: 1, color: \'#f38\', alive: true, flash: 0 }); }',
    'function spawn() { S.balls.push({ x: S.paddle.x, y: 500, vx: 0, vy: -380, trail: [] }); }',
    'function start() { S.mode = \'play\'; S.paddle.w = 120; build(); spawn(); }',
    'function update(dt) { for (const b of S.balls) move(b, dt); S.balls = S.balls.filter(b => !b.dead); S.parts = S.parts.filter(p => p.life > 0); if (!S.balls.length) S.mode = \'over\'; }',
    'function move(b, dt) {',
    '  b.x += b.vx * dt; b.y += b.vy * dt; b.trail.push({ x: b.x, y: b.y });',
    '  const bk = S.bricks[Math.floor(b.x / 76)];',
    '  if (bk && bk.alive) hit(bk);',
    '  if (b.y > 640) b.dead = true;',
    '}',
    'function hit(bk) { bk.hp--; bk.flash = 1; if (bk.hp <= 0) smash(bk); }',
    'function smash(bk) { bk.alive = false; S.parts.push({ x: bk.x + bk.w / 2, y: bk.y, life: 1 }); }',
    'function multi() { const b = S.balls[0]; if (b) S.balls.push({ x: b.x, y: b.y, vx: -b.vx, vy: b.vy }); }',
    'function draw(ctx) {',
    '  S.bricks.forEach(bk => { if (bk.alive) ctx.fillRect(bk.x, bk.y, bk.w, 24); });',
    '  for (const b of S.balls) for (const t of b.trail) ctx.fillRect(t.x, t.y, 2, 2);',
    '  for (const p of S.parts) ctx.fillRect(p.x, p.y, 2, 2);',
    '  if (S.mode === \'menu\') ctx.fillText(\'NEON BREAKER\', 480, 250);',
    '  else if (S.mode === \'over\' || \'win\' === S.mode) ctx.fillText(\'GAME OVER\', 480, 250);',
    '}',
  ];
  const facts = fileFacts('game.js', game.join('\n'))!;
  // A brick is followed from `S.bricks[…]` through hit(bk) into smash(bk), and from the forEach in draw.
  expect(facts.lacking).toEqual([{ collection: 'S.balls', name: 'trail', line: 7, built: 14 }, { collection: 'S.bricks', name: 'w', line: 13 }]);
  expect(facts.mismatched).toEqual([{ path: 'S.mode', values: [{ value: 'menu', line: 19 }, { value: 'win', line: 20 }], set: ['title', 'play', 'over'] }]);
  expect(problems(facts)).toEqual(['reads properties its objects lack: S.balls objects built at line 14 have no .trail (line 7), S.bricks objects have no .w (line 13)',
    'compares S.mode with \'menu\' (line 19), \'win\' (line 20), but it is only set to \'title\', \'play\', \'over\'']);
  // What is assigned after an object is built is there (`dead`, `flash`), and so is a field once every push has it.
  const fixed = game.join('\n').replace('alive: true,', 'alive: true, w: 70,').replace('vx: -b.vx, vy: b.vy }', 'vx: -b.vx, vy: b.vy, trail: [] }').replace('mode: \'title\'', 'mode: \'menu\'').replace(' || \'win\' === S.mode', '');
  expect(problems(fileFacts('game.js', fixed)!)).toEqual([]);
  // A collection also filled some other way, and a state also set to something that is no literal, are left alone.
  expect(fileFacts('game.js', `${game.join('\n')}\nS.bricks.push(load());\nfunction go(next) { S.mode = next; }`)!.lacking.map(entry => entry.collection)).toEqual(['S.balls']);
  expect(fileFacts('game.js', `${game.join('\n')}\nfunction go(next) { S.mode = next; }`)!.mismatched).toEqual([]);
});

it('counts as a stub any block or line that is only a comment naming STUB, not just a function', () => {
  // The same run's four input listeners were stubs the check did not see: it said "no stubs left" with no input written.
  const facts = fileFacts('game.html', page([
    'function update(dt) { /* STUB: move everything */ }',
    'addEventListener(\'mousemove\',e=>{ /* STUB: map to canvas x */ });',
    'canvas.addEventListener("keydown", event => {',
    '  // STUB: keys, space launches',
    '});',
    'const S = { score: 0 };',
    '// STUB: touch input',
    'function draw() { S.score++; } // not a STUB: this one is written',
  ].join('\n')))!;
  expect(facts.stubs).toEqual([
    { name: 'update', line: 6, text: 'function update(dt) { /* STUB: move everything */ }' },
    { name: 'mousemove listener', line: 7, text: 'addEventListener(\'mousemove\',e=>{ /* STUB: map to canvas x */ });' },
    { name: 'keydown listener', line: 8, text: 'canvas.addEventListener("keydown", event => {\n  // STUB: keys, space launches\n});' },
    { name: 'comment', line: 12, text: '// STUB: touch input' },
  ]);
  expect(facts.ran).toBe(false);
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
  // A tiny window gets the short form: its checkpoints hold the names.
  expect((await result('write', 'tiny'))?.content?.[1]).toEqual({ type: 'text', text: '[Warp check of game.js: 2 lines; syntax OK; no stubs left; calls functions it never declares: burst.]' });
  for (const other of [result('read'), result('write', 'large'), result('write', 'small', true), result('write', 'small', false, 'openai')])
    expect(await other).toBeUndefined();
  const missed = { path: 'game.js', edits: [{ oldText: 'function draw() { burst() }', newText: 'x' }] };
  for (const id of ['tiny', 'small'])
    expect((await result('edit', id, true, 'warp', 'Could not find edits[0] in game.js. The oldText must match exactly including all whitespace and newlines.', missed))?.content?.[1])
      .toEqual({ type: 'text', text: '[Warp: in game.js, edits[0] matched nothing exactly; the closest lines are 1–1:\nfunction draw() { burst(); }\nCopy oldText exactly from the file.]' });
  expect(await result('edit', 'large', true, 'warp', 'Could not find edits[0] in game.js.', missed)).toBeUndefined();
});

it('applies the parts of a tiny window\'s edit that match, and says which were left out', async () => {
  // From the 18:52 run: three edits in one call, the third written from memory of a HUD that was never on disk. Pi
  // applied none, and the model sent all of them four more times.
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
  const result = await handlers.tool_result!({ type: 'tool_result', toolName: 'edit', toolCallId: 'call-1', input, content: [{ type: 'text', text: 'Successfully replaced 2 block(s) in game.js.' }], isError: false }, { cwd, model: { provider: 'warp', id: 'tiny' } });
  expect(result?.content?.[1]?.text).toBe('[Warp: applied only edits[0], edits[2]. In game.js, edits[1] matched nothing exactly; the closest lines are 3–3:\nfunction draw(ctx) { ctx.fillText("OVER", 100, 26); }\n'
    + 'Send what was left out again, with oldText copied exactly from the file.]\n[Warp check of game.js: 4 lines; syntax OK; no stubs left.]');
  // Left as it was: an edit none of whose parts match or all of them do, one with a part Pi may still match
  // loosely (its spacing differs), and any edit in a larger window.
  expect((await called('tiny', [hud, { ...hud, oldText: 'ctx.fillText("FAST", 1, 2);' }])).edits).toHaveLength(2);
  expect((await called('tiny', [update, keys])).edits).toHaveLength(2);
  expect((await called('tiny', [update, { ...keys, oldText: 'keys: {l: false, r: false}' }])).edits).toHaveLength(2);
  expect((await called('small', [update, hud, keys])).edits).toHaveLength(3);
});

it('applies a tiny window\'s edit whose old text starts or ends with a line the file never had', async () => {
  // From the 22:32 run: eleven stub lines and then `requestAnimationFrame(loop);`, which the model believed its
  // skeleton had. Nothing matched, and eleven functions (3,200 tokens) were lost.
  const cwd = await mkdtemp(join(tmpdir(), 'warp-trimmed-'));
  const stubs = 'function update(dt) { /* STUB: move */ }\nfunction draw() { /* STUB: paint */ }\nfunction loop(t) { /* STUB: rAF */ }';
  const filled = 'function update(dt) { S.t += dt; }\nfunction draw() {}\nfunction loop(t) { update(0.016); draw(); requestAnimationFrame(loop); }\nrequestAnimationFrame(loop);';
  const before = `const S = { t: 0 };\n${stubs}\n`;
  await writeFile(join(cwd, 'game.js'), before);
  type Handler = (event: Record<string, unknown>, ctx: unknown) => Promise<{ content?: { text: string }[] } | undefined>;
  const handlers: Record<string, Handler> = {};
  registerFileCheck({ on: ((name: string, registered: Handler) => { handlers[name] = registered; }) } as never, () => ({ ...model, id: 'tiny', contextWindow: 6144 }));
  const ctx = { cwd, model: { provider: 'warp', id: 'tiny' } };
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
    + '[Warp check of game.js: 6 lines; syntax OK; no stubs left.]');

  // A first line the file never had, beside a part that matches nothing: both are said.
  await writeFile(join(cwd, 'game.js'), before);
  const both = await called([{ oldText: 'let score = 0;\nconst S = { t: 0 };', newText: 'const S = { t: 0, score: 0 };' }, { oldText: 'nope();', newText: 'yes();' }]);
  expect(both.edits).toEqual([{ oldText: 'const S = { t: 0 };', newText: 'const S = { t: 0, score: 0 };' }]);
  expect((await done(both, 1))?.content?.[1]?.text).toBe('[Warp: edits[0] was applied without this line of its oldText, which is not in the file: let score = 0;]\n'
    + '[Warp: applied only edits[0]. In game.js, edits[1] matched nothing in the file\nSend what was left out again, with oldText copied exactly from the file.]\n'
    + '[Warp check of game.js: 5 lines; syntax OK; 3 stubs left: update (line 2), draw (line 3), loop (line 4).]');

  // From the live check run: a stub quoted with its comment worded differently is that stub. Matched without it, the
  // new function went in beside the old stub and the file defined draw twice.
  const reworded = await called([{ oldText: 'function update(dt) { /* STUB: move */ }\nfunction draw() { /* STUB: clear, shake, layers */ }', newText: 'function update(dt) {}\nfunction draw() {}' }]);
  expect(reworded.edits).toEqual([{ oldText: 'function update(dt) { /* STUB: move */ }\nfunction draw() { /* STUB: paint */ }', newText: 'function update(dt) {}\nfunction draw() {}' }]);
  expect((await done(reworded, 1))?.content?.[1]?.text).toMatch(/^\[Warp: edits\[0\] was matched by its code: a comment in its oldText is worded differently in the file\]\n\[Warp check of game\.js: /);

  // Left as it was: an end line that is elsewhere in the file, a line missing from the middle, and more than two lines.
  for (const oldText of [`${stubs}\nconst S = { t: 0 };`, stubs.replace('function draw() { /* STUB: paint */ }', 'function render() {}'), `${stubs}\na();\nb();\nc();`])
    expect((await called([{ oldText, newText: filled }])).edits).toEqual([{ oldText, newText: filled }]);
});
