import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { checkPath } from '../src/provider/file-check.js';
import { capped, outline, stubsLeft, writtenStubs } from '../src/provider/outline.js';

const shown = (file: string, text: string) => outline(file, text).entries.map(entry => `${entry.line}${entry.nested ? '+' : ''} ${entry.whole ?? entry.text}`);

it('outlines a file in any language by quoting the lines that define something', () => {
  expect(shown('stats.py', ['import math', '', 'LIMIT = 10', 'TABLE = {', '    "a": 1,', '    "b": 2,', '}', '', '# def old(): pass', 'class Stats(Base):', '    """Docs."""',
    '    def __init__(self, values):', '        self.values = values', '', '    async def mean(self) -> float:', '        return sum(self.values) / len(self.values)', '',
    'def main(argv=None):', '    if argv is None:', '        argv = []', ''].join('\n')))
    .toEqual(['3 LIMIT = 10', '4 TABLE = { "a": 1, "b": 2, }', '10 class Stats(Base):', '12+ def __init__(self, values):', '15+ async def mean(self) -> float:', '18 def main(argv=None):']);
  expect(shown('server.go', ['package main', '', 'type Server struct {', '\tport int', '}', '', 'var limit = 10', '', 'func (s *Server) Start(ctx context.Context) error {', '\tfor {', '\t}', '}', '',
    'func main() {', '\tif limit > 0 {', '\t}', '}', ''].join('\n')))
    .toEqual(['3 type Server struct {', '7 var limit = 10', '9 func (s *Server) Start(ctx context.Context) error {', '14 func main() {']);
  expect(shown('lib.rs', ['pub struct Point { x: f64 }', 'impl Point {', '    pub fn new(x: f64) -> Self {', '        Point { x }', '    }', '}', 'pub(crate) fn area(p: &Point) -> f64 { p.x }', ''].join('\n')))
    .toEqual(['1 pub struct Point { x: f64 }', '2 impl Point {', '3+ pub fn new(x: f64) -> Self {', '7 pub(crate) fn area(p: &Point) -> f64 { p.x }']);
  expect(shown('store.ts', ['import { readFile } from "node:fs/promises";', 'export interface Item { id: number }', 'const items: Item[] = [];', 'export class Store {', '  private path: string;',
    '  constructor(path: string) {', '    this.path = path;', '  }', '  async load(): Promise<Item[]> {', '    for (const item of items) {', '      if (item.id) {', '      }', '    }', '    return items;', '  }', '}',
    'export const find = (id: number) => items.find(item => item.id === id);', 'export async function save(store: Store) {', '  items.forEach(item => {', '  });', '}', ''].join('\n')))
    .toEqual(['2 export interface Item { id: number }', '3 const items: Item[] = [];', '4 export class Store {', '6+ constructor(path: string) {', '9+ async load(): Promise<Item[]> {',
      '17 export const find = (id: number) => items.find(item => item.id === id);', '18 export async function save(store: Store) {']);
  // Prose is outlined by its headings; a heading inside a code fence is code.
  expect(shown('GUIDE.md', ['# Guide', '', 'Text with def and class in it.', '', '## Setup', '```sh', '# not a heading', '```', '### Steps', ''].join('\n'))).toEqual(['1 # Guide', '5 ## Setup', '9 ### Steps']);
});

it('shows a top-level value whole when its literal closes within a few lines, and its first line when it does not', () => {
  const short = ['const W = 800, H = 600;', 'const S = {', '  score: 0, lives: 3,', '  parser: { x: 0, w: 120 },', '};', 'let keys = {}, pointer = W / 2;', ''].join('\n');
  expect(shown('app.js', short)).toEqual(['1 const W = 800, H = 600;', '2 const S = { score: 0, lives: 3, parser: { x: 0, w: 120 }, };', '6 let keys = {}, pointer = W / 2;']);
  const long = ['const TABLE = {', ...Array.from({ length: 20 }, (_, at) => `  row${at}: ${at},`), '};', 'function size() { return 20; }', ''].join('\n');
  expect(shown('app.js', long)).toEqual(['1 const TABLE = {', '23 function size() { return 20; }']);
});

it('counts as still to fill any line marked STUB that the session wrote, in any language', () => {
  const python = ['def load(path):  # STUB: open, parse JSON, return list', '    pass', 'def save(path, items):', '    pass  # STUB: write JSON', '# STUB: legacy shim, kept on purpose', ''].join('\n');
  const found = outline('store.py', python);
  expect(found.stubs).toEqual([{ line: 1, text: 'def load(path):  # STUB: open, parse JSON, return list' }, { line: 4, text: '    pass  # STUB: write JSON' }, { line: 5, text: '# STUB: legacy shim, kept on purpose' }]);
  // A stub line is not listed again among the definitions.
  expect(found.entries.map(entry => entry.line)).toEqual([3]);
  // Only what the session wrote is asked for: a STUB comment that was in the repository is not the model's to fill.
  const call = (name: string, args: Record<string, unknown>) => ({ type: 'message', message: { role: 'assistant', content: [{ type: 'toolCall', id: 'a', name, arguments: args }] } }) as never;
  const written = writtenStubs([call('write', { path: 'store.py', content: 'def load(path):  # STUB: open, parse JSON, return list\n    pass\n' }),
    call('edit', { path: 'store.py', edits: [{ oldText: 'x', newText: 'def save(path, items):\n    pass  # STUB: write JSON' }] }), call('read', { path: 'store.py' })]);
  expect([...written]).toEqual(['def load(path):  # STUB: open, parse JSON, return list', 'pass  # STUB: write JSON']);
  expect(stubsLeft(found, written).map(stub => stub.line)).toEqual([1, 4]);
  expect(stubsLeft(found, new Set())).toEqual([]);
  expect(outline('GUIDE.md', '# Guide\n<!-- STUB: section on branching: when to branch, naming -->\n').stubs).toEqual([{ line: 2, text: '<!-- STUB: section on branching: when to branch, naming -->' }]);
});

it('reports a syntax error only where it can be certain of one', () => {
  expect(outline('app.js', 'const a = 1;\nfunction f() {\n  return a +;\n}\n')).toMatchObject({ checked: true, syntax: { line: 3, message: "Unexpected token ';'", text: '  return a +;' } });
  expect(outline('app.js', 'const a = 1;\n')).toMatchObject({ checked: true });
  expect(outline('app.js', 'const a = 1;\n').syntax).toBeUndefined();
  // A module is not compiled, and what only a module or a function body explains is no error.
  expect(outline('app.mjs', 'const a = await load(;\n')).toMatchObject({ checked: false });
  expect(outline('app.js', 'import { a } from "./a.js";\nconst b = a +;\n')).toMatchObject({ checked: false });
  expect(outline('tool.js', 'const data = await load();\n').syntax).toBeUndefined();
  expect(outline('tool.cjs', 'if (!process.argv[2]) return;\n').syntax).toBeUndefined();
  // Other languages, and scripts in a page that are not JavaScript, are not checked at all.
  expect(outline('main.py', 'def f(:\n')).toMatchObject({ checked: false });
  const page = (attributes: string, body: string) => `<!DOCTYPE html>\n<html>\n<body>\n<script${attributes}>\n${body}\n</script>\n</body>\n</html>\n`;
  expect(outline('page.html', page('', 'const a = ;'))).toMatchObject({ checked: true, syntax: { line: 5 } });
  expect(outline('page.html', page(' type="application/ld+json"', '{ "a": 1 }'))).toMatchObject({ checked: false });
  expect(outline('page.html', page(' type="module"', 'const a = ;'))).toMatchObject({ checked: false });
  expect(outline('page.html', page(' src="https://cdn.example/lib.js"', ''))).toMatchObject({ checked: false });
});

it('says nothing false about the ordinary scripts of this repository', () => {
  // The checks this replaced reported problems in every one of these files, all of them wrong: `import.meta` and
  // `.on` as properties nothing sets, imported names as functions never declared, a top-level await as a syntax error.
  const directory = join(import.meta.dirname, '..', 'scripts');
  const files = readdirSync(directory).filter(name => name.endsWith('.mjs'));
  expect(files.length).toBeGreaterThan(8);
  for (const name of files) {
    const text = readFileSync(join(directory, name), 'utf8'), found = outline(name, text);
    expect(found.syntax, name).toBeUndefined();
    expect(found.entries.length, name).toBeGreaterThan(0);
    // Nothing to say about a file Warp did not compile and the session put no stub in.
    expect(checkPath(directory, name), name).toBeUndefined();
  }
});

it('never splits an identifier in half when capping text, collapses minified one-line functions, and records spans', () => {
  // Real failure from Run 2: cutting `else` at char 60 produced `els…` and sent the model grepping for `els`.
  const line = "function togglePause(){if(state==='play')state='paused';else if(state==='paused')state='play';}";
  expect(capped(line, 60)).toBe("function togglePause(){if(state==='play')state='paused';…");
  expect(capped('function spawn(dt) { /* STUB: spawn every ball */ }', 48)).toBe('function spawn(dt) { /* STUB: spawn every ball …');
  // Minified single-line definitions (>100 chars) collapse to their signature header; short helpers stay whole.
  const minified = `function short(a){return a+1;}\nfunction draw(){${'ctx.fillRect(0,0,10,10);'.repeat(10)}}\n`;
  expect(outline('app.js', minified).entries.map(e => `${e.line}${e.endLine ? `–${e.endLine}` : ''}: ${e.text}`))
    .toEqual(['1: function short(a){return a+1;}', '2: function draw(){ …']);
  // Multi-line definitions carry structural endLine spans in both brace and indentation languages.
  const js = ['function a() {', '  const x = "{";', '  return x;', '}', 'a();', ''].join('\n');
  expect(outline('app.js', js).entries).toEqual([{ line: 1, endLine: 4, text: 'function a() {', nested: false, value: false }]);
  const py = ['class C:', '    def f(self):', '        return 1', '', '# top-level comment', 'def g():', '    return 2', ''].join('\n');
  expect(outline('m.py', py).entries.map(e => `${e.line}${e.endLine ? `–${e.endLine}` : ''}${e.nested ? '+' : ''} ${e.text}`))
    .toEqual(['1–3 class C:', '2–3+ def f(self):', '6–7 def g():']);
});

it('sees top-level declarations inside indented HTML scripts, validates JSON, and unmasks syntax errors behind bare STUBs', () => {
  const html = [
    '<!DOCTYPE html>', '<html><body><canvas id="c"></canvas>', '<script>',
    '  const W = 800, H = 600;', '  let state = "menu";', '  function loop(t) {', '    const local = t;', '    function inner() {}', '  }',
    '</script>', '</body></html>', '',
  ].join('\n');
  expect(outline('game.html', html).entries.map(e => `${e.line}${e.endLine ? `–${e.endLine}` : ''}${e.nested ? '+' : ''} ${e.text}`))
    .toEqual(['4 const W = 800, H = 600;', '5 let state = "menu";', '6–9 function loop(t) {', '8+ function inner() {}']);
  const validJson = outline('config.json', '{"a": 1, "b": [2, 3]}');
  expect(validJson).toMatchObject({ checked: true });
  expect(validJson.syntax).toBeUndefined();
  expect(outline('config.json', '{\n  "a": 1,\n}\n')).toMatchObject({ checked: true, syntax: { message: expect.any(String) } });
  // A bare (uncommented) STUB line should not mask a real syntax error later in the script.
  const masked = 'STUB: init\nfunction broken() {\n  return 1 + ;\n}\n';
  expect(outline('app.js', masked).syntax).toMatchObject({ line: 3 });
});
