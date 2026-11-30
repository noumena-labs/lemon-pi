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
  expect(leanPrompt(6144, 'linux').length).toBeLessThanOrEqual(1500);
  expect(leanPrompt(6144)).toContain('A new file over about 61 lines does not fit one tool call. Write its outline first');
  expect(leanPrompt(6144)).toContain('To find something in a file, search for it (grep -n) before you read the file through.');
  // Only on Windows does the shell differ from what a model assumes of a tool named bash.
  const shell = 'bash: a Unix shell on Windows. Use rm, cp and ls, not del, copy or dir. Keep scratch files in the working directory with relative paths, not in /tmp.';
  expect(leanPrompt(6144, 'win32').split('\n')).toContain(shell);
  expect(leanPrompt(6144, 'win32').length).toBeLessThanOrEqual(1650);
  expect(leanPrompt(6144, 'linux')).not.toContain('Windows'); expect(leanPrompt(6144, 'darwin')).toBe(leanPrompt(6144, 'linux'));
  // The prompt is about working in a small window, whatever the task: it names no language and no kind of program.
  expect(leanPrompt(6144)).not.toMatch(/canvas|game|pixel|px\/s|listener|keys|mouse|frames|HTML|function name/i);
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

it('views the files a session wrote, most recent first, as their outlines with the STUB lines it wrote', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-view-'));
  const stubs = ['def load(path):  # STUB: open, parse JSON, return a list', 'def save(path, items):  # STUB: write JSON, indented'];
  await writeFile(join(cwd, 'store.py'), ['import json', 'LIMIT = 100', 'class Store:', '    def __init__(self, path):', '        self.path = path', stubs[0], '    pass', stubs[1], '    pass', '# STUB: older note, not this session\'s', ''].join('\n'));
  await writeFile(join(cwd, 'cli.js'), 'const store = require("./store");\nfunction main(argv) {\n  return argv +;\n}\n');
  await writeFile(join(cwd, 'README.md'), '# Store\n\nText.\n\n## Usage\n');
  const entry = (name: string, path: string) => ({ type: 'message', message: { role: 'assistant', content: [{ type: 'toolCall', id: path, name, arguments: { path } }] } }) as never;
  const files = touchedFiles([{ type: 'compaction', details: { modifiedFiles: ['gone.py'] } } as never,
    entry('write', 'store.py'), entry('write', 'README.md'), entry('write', 'cli.js'), entry('edit', 'store.py'), entry('read', 'notes.md')]);
  expect(files).toEqual(['store.py', 'cli.js', 'README.md', 'gone.py']);
  expect(renderFileView(cwd, files, 100_000, new Set(stubs))).toBe(['[Warp file view, read from disk now]',
    'store.py (10 lines)', '2: LIMIT = 100', '3: class Store:', '  4: def __init__(self, path):',
    'STUB lines at 6, 8, exactly as on disk (each is the whole oldText of an edit):', ...stubs,
    "cli.js (4 lines): syntax error at line 3: Unexpected token ';'", 'line 3, exactly as on disk:', '  return argv +;', '1: const store = require("./store");', '2: function main(argv) {',
    'README.md (5 lines)', '1: # Store', '5: ## Usage',
    'gone.py: not on disk now'].join('\n'));
  expect(renderFileView(cwd, [], 900)).toBeUndefined();
  await rm(cwd, { recursive: true, force: true });
});

it('cuts a view to its room by dropping detail, never a STUB line or a syntax error', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-view-'));
  const stubs = Array.from({ length: 6 }, (_, at) => `function part${at}(state, dt) { /* STUB: part ${at} */ }`);
  await writeFile(join(cwd, 'app.js'), ['const SPEED = 300, GRAVITY = 9.8;', 'const S = {', '  score: 0, lives: 3,', '  parser: { x: 0, w: 80 },', '};',
    ...Array.from({ length: 40 }, (_, at) => `function helper${at}(a, b, c) { return S.score + a + b + c + ${at}; }`), 'class Shape {', '  area(scale) {', '    return scale;', '  }', '}', ...stubs, ''].join('\n'));
  const written = new Set(stubs), full = renderFileView(cwd, ['app.js'], 100_000, written)!;
  expect(full).toContain('app.js (56 lines): syntax OK\n1: const SPEED = 300, GRAVITY = 9.8;\n2: const S = { score: 0, lives: 3, parser: { x: 0, w: 80 }, };\n6: function helper0(a, b, c) { return S.score + a + b + c + 0; }');
  expect(full).toContain(`46: class Shape {\n  47: area(scale) {\nSTUB lines at 51, 52, 53, 54, 55, 56, exactly as on disk (each is the whole oldText of an edit):\n${stubs.join('\n')}`);
  // Short of room: the literal's first line only, shorter lines, the later stubs named by line, then the values and
  // the indented definitions go, then lines from the end, with a count.
  const tight = renderFileView(cwd, ['app.js'], 1200, written)!;
  expect(tight.length).toBeLessThanOrEqual(1200);
  expect(tight).not.toContain('score: 0'); expect(tight).not.toContain('SPEED'); expect(tight).not.toContain('area(scale)');
  for (const line of [...stubs.slice(0, 4), 'more STUB lines at 55, 56', '6: function helper0(a, b, c) { return S.score + a + b + c + 0;…']) expect(tight).toContain(line);
  expect(tight).toMatch(/\(\d+ more definitions not shown\)$/);
  // Room left at the level that fits goes to quoting more stubs, in the file's order.
  const roomier = [2400, 2600, 2800, 3000, 3200].map(chars => renderFileView(cwd, ['app.js'], chars, written)!).find(view => view.includes(stubs[4]!) && !view.includes('score: 0'));
  expect(roomier).toBeDefined();
  expect(roomier!.indexOf(stubs[3]!)).toBeLessThan(roomier!.indexOf(stubs[4]!));
  await rm(cwd, { recursive: true, force: true });
});
