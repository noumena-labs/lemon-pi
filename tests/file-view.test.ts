import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { readOnlyFiles, renderFileView, touchedFiles } from '../src/provider/file-view.js';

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
    'store.py (10 lines)', '2: LIMIT = 100', '3–5: class Store:', '  4–5: def __init__(self, path):',
    'STUB lines at 6, 8, exactly as on disk (each is the whole oldText of an edit):', ...stubs,
    "cli.js (4 lines): syntax error at line 3: Unexpected token ';'", 'line 3, exactly as on disk:', '  return argv +;', '1: const store = require("./store");', '2–4: function main(argv) {',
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
  expect(full).toContain(`46–50: class Shape {\n  47–49: area(scale) {\nSTUB lines at 51, 52, 53, 54, 55, 56, exactly as on disk (each is the whole oldText of an edit):\n${stubs.join('\n')}`);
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

it('outlines read-only files when no file was modified yet or room remains, without displacing modified files', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-readonly-view-'));
  await writeFile(join(cwd, 'ledger.py'), ['CREDIT = {"liability"}', 'class Ledger:', '    def post(self):', '        return 1', ''].join('\n'));
  await writeFile(join(cwd, 'app.js'), 'const A = 1;\nfunction run() {\n  return A;\n}\n');
  const readCall = (path: string) => ({ type: 'message', message: { role: 'assistant', content: [{ type: 'toolCall', id: path, name: 'read', arguments: { path } }] } }) as never;
  expect(readOnlyFiles([readCall('ledger.py'), readCall('app.js')], ['app.js'])).toEqual(['ledger.py']);

  // No modified files yet (bugfix / dense-edit): read-only files get the full view budget with definitions and spans.
  const onlyRead = renderFileView(cwd, [], 2000, new Set(), ['ledger.py', 'missing.py'])!;
  expect(onlyRead).toBe(['[Warp file view, read from disk now]', 'ledger.py (4 lines, read-only)', '1: CREDIT = {"liability"}', '2–4: class Ledger:', '  3–4: def post(self):'].join('\n'));

  // With modified files and plenty of room: modified files come first, read-only files follow.
  const both = renderFileView(cwd, ['app.js'], 2000, new Set(), ['ledger.py'])!;
  expect(both).toContain('app.js (4 lines): syntax OK\n1: const A = 1;\n2–4: function run() {\nledger.py (4 lines, read-only)');

  // When modified files leave less than the minimum leftover room, read-only files are omitted rather than displacing them.
  const tight = renderFileView(cwd, ['app.js'], 200, new Set(), ['ledger.py'])!;
  expect(tight).toContain('app.js (4 lines): syntax OK');
  expect(tight).not.toContain('ledger.py');
  await rm(cwd, { recursive: true, force: true });
});
