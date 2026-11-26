import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { leanPrompt, leanTools, registerLeanPrompt } from '../src/provider/lean-prompt.js';
import { renderFileView, touchedFiles } from '../src/provider/file-view.js';
import { tinyWindow } from '../src/provider/small-window.js';
import { model } from './fixtures.js';

it('counts windows of 16K tokens or less as tiny', () => {
  expect(tinyWindow(6144)).toBe(true); expect(tinyWindow(16384)).toBe(true); expect(tinyWindow(16385)).toBe(false);
});

it('gives a tiny Warp window a short prompt in place of Pi\'s, unless the user set their own', () => {
  type Handler = (event: { systemPromptOptions: { customPrompt?: string } }, ctx: unknown) => void;
  let handler: Handler | undefined;
  const models: Record<string, typeof model> = { tiny: { ...model, id: 'tiny', contextWindow: 6144 }, small: { ...model, id: 'small', contextWindow: 24576 } };
  registerLeanPrompt({ on: ((name: string, registered: Handler) => { if (name === 'before_agent_start') handler = registered; }) } as never, id => models[id]);
  // Pi renders a custom prompt in place of its own preamble, tools, rules and docs (tiny-window.test.ts sees the result).
  const run = (id: string, customPrompt?: string, provider = 'warp') => {
    const event = { systemPromptOptions: customPrompt ? { customPrompt } : {} as { customPrompt?: string } };
    handler!(event, { model: { provider, id } });
    return event.systemPromptOptions.customPrompt;
  };
  expect(run('tiny')).toBe(leanPrompt(6144));
  expect(leanPrompt(6144).length).toBeLessThanOrEqual(1500);
  expect(leanPrompt(6144)).toContain('A file over about 61 lines: first write a skeleton');
  expect(leanPrompt(6144)).toContain('and last the lines that wire and start it (event listeners, the first call)');
  expect(run('tiny', 'My own prompt.')).toBe('My own prompt.');
  expect(run('small')).toBeUndefined(); expect(run('tiny', undefined, 'openai')).toBeUndefined();
});

it('declares Pi\'s built-in tools briefly with their schemas intact', () => {
  const tools = [
    { name: 'edit', description: 'Edit a single file using exact text replacement. '.repeat(6), parameters: { type: 'object', required: ['path', 'edits'], properties: {
      path: { type: 'string', description: 'Path to the file to edit' },
      edits: { type: 'array', description: 'One or more replacements', items: { type: 'object', required: ['oldText', 'newText'], properties: { oldText: { type: 'string', description: 'Exact text' }, newText: { type: 'string', description: 'New text' } } } } } } },
    { name: 'deploy', description: 'A tool of the user\'s own.', parameters: { type: 'object', properties: { target: { type: 'string', description: 'Where' } } } },
  ];
  const [edit, deploy] = leanTools(tools);
  expect(edit).toEqual({ name: 'edit', description: 'Edit a file: each edits[i].oldText must match the file exactly, once; it is replaced by newText.', parameters: { type: 'object', required: ['path', 'edits'], properties: {
    path: { type: 'string' }, edits: { type: 'array', items: { type: 'object', required: ['oldText', 'newText'], properties: { oldText: { type: 'string' }, newText: { type: 'string' } } } } } } });
  expect(deploy).toBe(tools[1]);
});

it('drops a variable\'s value from a view short of room when it is an expression, before any number', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-values-'));
  await writeFile(join(cwd, 'game.js'), 'const W = 900, LEFT = (W - 12 * 64) / 2 + 100;\nfunction width() { return W + LEFT; }\nwidth();\n');
  const full = renderFileView(cwd, ['game.js'], 100_000)!;
  expect(full).toContain('vars: W=900 · LEFT=(W - 12 * 64) / 2 + 100\n');
  expect(renderFileView(cwd, ['game.js'], full.length - 1)).toContain('vars: W=900 · LEFT\n');
  expect(renderFileView(cwd, ['game.js'], full.length - 23)).toContain('vars: W · LEFT\n');
  await rm(cwd, { recursive: true, force: true });
});

it('says in a view what a state holds, which fields are added later, and what the file listens for', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-facts-'));
  const script = ['const S = { mode: "menu", slow: 0 };', 'function start() { S.mode = "play"; S.slowT = 0; }', 'start();'];
  const page = (lines: string[]) => ['<!DOCTYPE html>', '<body>', '<script>', ...lines, '</script>', '</body>', ''].join('\n');
  await writeFile(join(cwd, 'page.html'), page(script));
  await writeFile(join(cwd, 'wired.html'), page([...script, 'addEventListener("keydown", start);', 'document.body.onclick = start;']));
  await writeFile(join(cwd, 'tool.js'), script.join('\n'));
  // From the 20:44 run: a model read a file three times for the values of S.mode, and took S.slowT for a misspelling of slow.
  expect(renderFileView(cwd, ['page.html'], 100_000)).toContain("S (line 4): mode='menu'|'play' · slow · slowT (added at line 5)\nfunctions: start() 5\nlisteners: none");
  // From the 22:32 run: seven turns of reads looking for key handlers the file did not have.
  expect(renderFileView(cwd, ['wired.html'], 100_000)).toContain('functions: start() 5\nlisteners: keydown 7 · click 8');
  expect(renderFileView(cwd, ['tool.js'], 100_000)).not.toContain('listeners');
  await rm(cwd, { recursive: true, force: true });
});

it('views the files a session wrote, most recent first, and keeps stubs and problems when it must cut', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-view-'));
  const stubs = Array.from({ length: 6 }, (_, i) => `function part${i}(state, dt) { /* STUB: part ${i} */ }`);
  await writeFile(join(cwd, 'game.js'), [`const SPEED = 300, GRAVITY = 9.8;`, 'const S = { paddle: { x: 0, w: 80 }, balls: [], score: 0 };',
    ...Array.from({ length: 40 }, (_, i) => `function helper${i}(a, b, c) { return S.score + a + b + c + ${i}; }`), ...stubs,
    'S.balls.push({ x: 1, y: 2, vx: SPEED, vy: GRAVITY });', 'helper0(S.paddle.speed);', ''].join('\n'));
  await writeFile(join(cwd, 'style.css'), 'body { margin: 0; }\n');
  const entry = (name: string, path: string) => ({ type: 'message', message: { role: 'assistant', content: [{ type: 'toolCall', id: path, name, arguments: { path } }] } }) as never;
  const files = touchedFiles([{ type: 'compaction', details: { modifiedFiles: ['old.js'] } } as never,
    entry('write', 'game.js'), entry('write', 'style.css'), entry('edit', 'game.js'), entry('read', 'notes.md')]);
  expect(files).toEqual(['game.js', 'style.css', 'old.js']);
  const full = renderFileView(cwd, files, 100_000)!;
  expect(full).toContain('game.js (51 lines): syntax OK\nvars: SPEED=300 · GRAVITY=9.8\nS (line 2): paddle{x,w} · balls[] · score\nbuilt: S.balls ← {x,y,vx,vy} (49)\nfunctions: helper0(a, b, c) 3');
  expect(full).toContain(`stubs, exactly as on disk (each line is the whole oldText of an edit):\n${stubs.join('\n')}\nproblems: reads properties nothing sets: .speed (line 50)`);
  expect(full.endsWith('style.css (2 lines)\nold.js: not on disk')).toBe(true);
  // A tight budget drops values, names all but the first stubs by line, drops shapes and parameters, then whole
  // lists; never a stub or a problem.
  const tight = renderFileView(cwd, files, 900)!;
  expect(tight.length).toBeLessThanOrEqual(900);
  expect(tight).not.toContain('SPEED=300'); expect(tight).not.toContain('built:');
  for (const line of [...stubs.slice(0, 4), 'more stubs: part4 (line 47), part5 (line 48)', 'problems: reads properties nothing sets: .speed (line 50)']) expect(tight).toContain(line);
  // Room left at the level that fits goes to quoting more stubs than the first four, in the file's order.
  const roomier = [1000, 1100, 1200, 1300, 1400, 1500].map(chars => renderFileView(cwd, files, chars)!).find(view => view.includes(stubs[4]!) && !view.includes('SPEED=300'));
  expect(roomier).toBeDefined();
  expect(roomier!.indexOf(stubs[3]!)).toBeLessThan(roomier!.indexOf(stubs[4]!));
  expect(renderFileView(cwd, [], 900)).toBeUndefined();
});
