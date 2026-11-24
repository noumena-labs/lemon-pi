import { mkdtemp, writeFile } from 'node:fs/promises';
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
  expect(leanPrompt(6144).length).toBeLessThanOrEqual(1100);
  expect(leanPrompt(6144)).toContain('A file over about 61 lines: first write a skeleton');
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
  // A tight budget drops values, shapes, parameters and then whole lists, never a stub or a problem.
  const tight = renderFileView(cwd, files, 900)!;
  expect(tight.length).toBeLessThanOrEqual(900);
  expect(tight).not.toContain('SPEED=300'); expect(tight).not.toContain('built:');
  for (const line of [...stubs, 'problems: reads properties nothing sets: .speed (line 50)']) expect(tight).toContain(line);
  expect(renderFileView(cwd, [], 900)).toBeUndefined();
});
