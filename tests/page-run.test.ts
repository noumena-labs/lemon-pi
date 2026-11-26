import { expect, it } from 'vitest';
import { checkNote } from '../src/provider/file-check.js';
import { fileFacts, problems } from '../src/provider/file-facts.js';
import { runPage } from '../src/provider/page-run.js';

// The script's first line is line 6 of the page.
const page = (script: string[], head = '<script>') => ['<!DOCTYPE html>', '<html>', '<body>', '<canvas id="cv" width="800" height="600"></canvas>', head, ...script, '</script>', '</body>', '</html>', ''].join('\n');
const setup = 'const canvas = document.getElementById("cv"), ctx = canvas.getContext("2d");';
const loop = ['function render() { ctx.clearRect(0, 0, canvas.width, canvas.height); ctx.fillText("score", 10, 20); }', 'function frame(now) { render(); requestAnimationFrame(frame); }', 'requestAnimationFrame(frame);'];
const game = (font: string) => [setup, `const FONT = ${font};`, 'const S = { state: "title", bricks: [], best: Number(localStorage.getItem("best")) || 0 };',
  'function build(text) { for (const letter of text) S.bricks.push({ on: FONT[letter][0] === "1" }); }',
  'addEventListener("keydown", event => { if (event.code === "Space" && S.state === "title") { build("PI"); S.state = "play"; new AudioContext().createOscillator().start(); } });',
  'if (canvas.width !== 800 || canvas.getBoundingClientRect().height !== 600) throw new Error("the canvas has no size");',
  'const sprite = new Image(); sprite.onload = () => { S.sprite = sprite; }; sprite.src = "ball.png";', 'setTimeout(() => { S.ready = true; }, 100);',
  'function render() { ctx.clearRect(0, 0, canvas.width, canvas.height); ctx.fillText(S.state, 10, 20); }', ...loop.slice(1)];
/** A page that draws with `draw` each frame. */
const drawing = (draw: string) => page([setup, 'const S = { bricks: [{ x: 10, y: 10 }] };', `function render() { ${draw} }`, ...loop.slice(1)]);
/** A paddle moved by `move` from a map of the keys held, with a mode that space changes. */
const paddle = (move: string) => page([setup, 'const S = { x: 400, keys: {}, mode: "title" };',
  'addEventListener("keydown", event => { S.keys[event.code] = true; if (event.code === "Space") S.mode = "play"; });',
  'addEventListener("keyup", event => { S.keys[event.code] = false; });', `function update() { ${move} }`,
  'function render() { ctx.clearRect(0, 0, 800, 600); ctx.fillText(S.mode, 10, 20); ctx.fillRect(S.x, 560, 80, 12); }',
  'function frame() { update(); render(); requestAnimationFrame(frame); }', 'requestAnimationFrame(frame);']);

it('runs a finished page and reports the first thing it throws, with its line', () => {
  // The 388-line game of a 6,144-token run: no part declared the canvas the others drew on, so its first frame threw.
  expect(runPage(page(loop))).toEqual({ problems: ['fails when run (in frame 1): ReferenceError: ctx is not defined at line 6 in render'] });
  // With that declared, its first level indexed a font that had no such letter: only pressing space shows it.
  expect(runPage(page(game('{ "3": "111" }')))).toEqual({ problems: ['fails when run (on keydown Space): TypeError: Cannot read properties of undefined (reading \'0\') at line 9 in build'] });
  // An id the markup does not have is null, as in a browser.
  expect(runPage(page([setup.replace('"cv"', '"game"'), ...loop]))).toEqual({ problems: ['fails when run (at load): TypeError: Cannot read properties of null (reading \'getContext\') at line 6'] });
  // What a promise rejects with and a handler that never returns are found too.
  expect(runPage(page(['async function go() { await 1; missing(); }', 'go();']))).toEqual({ problems: ['fails when run (in a promise): ReferenceError: missing is not defined at line 6 in go'] });
  expect(runPage(page([setup, 'canvas.addEventListener("click", () => { while (true) {} });']))).toEqual({ problems: ['fails when run (on click): does not return within a second (an endless loop?)'] });
  // A page that works runs clean: frames, timers, storage, audio, images and input all have stand-ins.
  expect(runPage(page(game('{ P: "101", I: "111" }')))).toEqual({ problems: [] });
});

it('reports a drawing call a canvas skips without a word, and throws what a browser throws', () => {
  // The next run's bricks were pushed without the width they were drawn with: nothing threw and no brick showed.
  expect(runPage(drawing('for (const bk of S.bricks) ctx.fillRect(bk.x, bk.y, bk.w, 20);'))).toEqual({ problems: ['when run at line 8 in render: fillRect was given undefined, so it draws nothing'] });
  expect(runPage(drawing('ctx.fillText("score", S.bricks[0].x / 0, 20);'))).toEqual({ problems: ['when run at line 8 in render: fillText was given the position Infinity, 20, so it draws nothing'] });
  expect(runPage(drawing('ctx.fillStyle = S.bricks[0].colour; ctx.fillRect(0, 0, 10, 10);'))).toEqual({ problems: ['when run at line 8 in render: fillStyle was set to undefined, so it is ignored'] });
  expect(runPage(drawing('ctx.arc(10, 10, S.bricks[0].x - 20, 0, 7);'))).toEqual({ problems: ['fails when run (in frame 1): IndexSizeError: arc was given the negative radius -10 at line 8 in render'] });
  expect(runPage(drawing('ctx.fillRect(10, 10);'))).toEqual({ problems: ['fails when run (in frame 1): TypeError: fillRect needs 4 arguments but was given 2 at line 8 in render'] });
  expect(runPage(drawing('const glow = ctx.createLinearGradient(0, 0, 0, 10); glow.addColorStop(0, S.bricks[0].colour);')))
    .toEqual({ problems: ['fails when run (in frame 1): SyntaxError: addColorStop was given \'undefined\', which is not a colour at line 8 in render'] });
  // Sound drawing, gradients included, is no problem.
  expect(runPage(drawing('const glow = ctx.createLinearGradient(0, 0, 0, 10); glow.addColorStop(0.5, "#fff"); ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(10, 10, 5, 0, 7); ctx.fill();'))).toEqual({ problems: [] });
});

it('reports controls that change nothing on screen', () => {
  expect(runPage(paddle('if (S.keys.ArrowLeft) S.x -= 5; if (S.keys.ArrowRight) S.x += 5;'))).toEqual({ problems: [] });
  // An earlier game kept its keys by their code and moved its paddle by `keys.left`: it ran clean and could not be played.
  expect(runPage(paddle('if (S.keys.left) S.x -= 5; if (S.keys.right) S.x += 5;'))).toEqual({ problems: ['when run, nothing on screen changes for the arrow keys, WASD, or moving the mouse or a touch'] });
  // Listeners that do nothing at all: a click that sets a flag no frame reads.
  expect(runPage(page([setup, 'let started = false;', 'canvas.addEventListener("mousedown", () => { started = true; });', ...loop])))
    .toEqual({ problems: ['when run, nothing on screen changes for keys (space, enter, arrows, WASD), the mouse or a touch'] });
  // A page that listens only for a key Warp does not press was not tried.
  expect(runPage(page([setup, 'addEventListener("keydown", event => { if (event.key === "f") document.body.requestFullscreen(); });', ...loop]))).toEqual({ problems: [] });
});

it('reports a page that throws nothing because nothing in it runs', () => {
  // From the 15:41 run: every function written, the loop defined and never started, and no listener. Nothing ran, so
  // nothing threw, and it was reported as running without errors.
  const [render, frame] = loop as [string, string, string];
  expect(runPage(page([setup, render, frame]))).toEqual({ problems: ['when run, nothing calls requestAnimationFrame: the loop that asks for it is never started'] });
  expect(runPage(page([setup, 'function render() { ctx.fillRect(0, 0, 10, 10); }']))).toEqual({ problems: ['when run, nothing is drawn on the canvas'] });
  // A loop the first click starts is started.
  expect(runPage(page([setup, render, frame, 'let on = false;', 'canvas.addEventListener("click", () => { if (!on) { on = true; requestAnimationFrame(frame); } });']))).toEqual({ problems: [] });
  // The check after an edit says so, and names what nothing uses: that is how the model found the page had no listeners.
  expect(checkNote('game.html', page([setup, render, frame, 'function start() { render(); }'])))
    .toMatch(/syntax OK; no stubs left; when run, nothing calls requestAnimationFrame: the loop that asks for it is never started; never used: start\.\]$/);
});

it('does not run what it cannot stand in for: scripts from elsewhere and modules', () => {
  expect(runPage(page(['THREE.start();'], '<script src="https://cdn.example/three.js"></script>\n<script>'))).toBeUndefined();
  expect(runPage(page(['import { start } from "./game.js";', 'start();'], '<script type="module">'))).toBeUndefined();
  expect(runPage('<p>No script.</p>')).toBeUndefined();
});

it('makes what running a finished page found a problem of the file, and says so when it runs clean', () => {
  const broken = fileFacts('game.html', page(loop))!;
  expect(broken.ran).toBe(true);
  expect(problems(broken)).toEqual(['fails when run (in frame 1): ReferenceError: ctx is not defined at line 6 in render']);
  expect(checkNote('game.html', page([setup, ...loop]))).toBe('[Warp check of game.html: 13 lines; syntax OK; runs without errors; no stubs left.]');
  expect(checkNote('game.html', drawing('ctx.fillRect(S.bricks[0].x, 10, S.bricks[0].w, 20);'))).toBe('[Warp check of game.html: 14 lines; syntax OK; no stubs left; when run at line 8 in render: fillRect was given undefined, so it draws nothing; reads properties nothing sets: .w (line 8).]');
  // A page with a stub left is not finished, and a script file is not a page: neither is run.
  const stubbed = fileFacts('game.html', page(['function render() { /* STUB: draw */ }', ...loop.slice(1)]))!;
  expect(stubbed.ran).toBe(false);
  expect(problems(stubbed)).toEqual([]);
  expect(fileFacts('game.js', loop.join('\n'))!.ran).toBe(false);
});
