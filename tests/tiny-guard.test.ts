import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { fitOutput, linesThatFit, registerTinyGuards, turnChars } from '../src/provider/tiny-guard.js';
import { model } from './fixtures.js';

type Handler = (event: Record<string, unknown>, ctx: unknown) => { block?: boolean; reason?: string; content?: { type: string; text: string }[] } | undefined;

/** The guards registered for a 6,144-token and a 65,536-token model, with the request's messages to set. */
function guards(cwd: string) {
  const handlers = new Map<string, Handler>();
  const models: Record<string, typeof model> = { tiny: { ...model, id: 'tiny', contextWindow: 6144 }, large: { ...model, id: 'large', contextWindow: 65536 } };
  registerTinyGuards({ on: ((name: string, handler: Handler) => handlers.set(name, handler)) } as never, id => models[id]);
  const state = { messages: [] as unknown[] };
  const ctx = (id = 'tiny', provider = 'warp') => ({ cwd, model: { provider, id }, sessionManager: { buildSessionProjection: () => ({ messages: state.messages }) } });
  return { state,
    turn: () => handlers.get('turn_start')!({}, ctx()),
    call: (toolName: string, input: Record<string, unknown>, id?: string, provider?: string) => handlers.get('tool_call')!({ toolName, input }, ctx(id, provider)),
    result: (toolName: string, text: string, id?: string) => handlers.get('tool_result')!({ toolName, input: {}, content: [{ type: 'text', text }], isError: false }, ctx(id)) };
}
const numbered = (count: number, from = 1) => Array.from({ length: count }, (_, at) => `line ${String(from + at).padStart(3, '0')}: ${'const juice = shake(particles);'.padEnd(50, ' ')}`);
const read = (text: string) => ({ role: 'toolResult', toolCallId: 'r', toolName: 'read', content: [{ type: 'text', text }], isError: false });

it('counts the whole lines that fit and cuts other output to them', () => {
  const lines = ['aaaa', 'bbbb', 'cccc', 'dddd'];
  expect(linesThatFit(lines, 1, 4, 100)).toBe(4);
  expect(linesThatFit(lines, 1, 4, 10)).toBe(2);
  expect(linesThatFit(lines, 2, 2, 100)).toBe(2);
  // One line is always read, however long.
  expect(linesThatFit(lines, 3, 4, 1)).toBe(1);
  expect(linesThatFit(lines, 9, 4, 100)).toBe(0);
  expect(fitOutput('short', 100)).toBe('short');
  expect(fitOutput(numbered(300).join('\n'), 600)).toBe(`${numbered(9).join('\n')}\n[Warp: the first 9 of 300 lines; this window holds no more of one step's output.]`);
});

it('returns the lines of a read that fit a sixth of a tiny window, across the reads of one turn', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-guard-'));
  await writeFile(join(cwd, 'big.js'), `${numbered(100).join('\r\n')}\r\n`);
  await writeFile(join(cwd, 'small.js'), 'const a = 1;\nconst b = 2;\n');
  const g = guards(cwd);
  expect(turnChars(6144)).toBe(2457);
  // 61 characters a line: 40 lines fit, and Pi's read says where the rest starts.
  const first: Record<string, unknown> = { path: 'big.js' };
  expect(g.call('read', first)).toBeUndefined();
  expect(first).toEqual({ path: 'big.js', limit: 40 });
  // A second read in the same turn has nothing left to fit in.
  const second: Record<string, unknown> = { path: 'big.js', offset: 41 };
  expect(g.call('read', second)).toEqual({ block: true, reason: '[Warp: this step\'s reads already fill what the window holds of one step. Read big.js from line 41 in your next step.]' });
  g.turn();
  expect(g.call('read', second)).toBeUndefined();
  expect(second).toEqual({ path: 'big.js', offset: 41, limit: 40 });
  g.turn();
  // A read that asks for less, a whole short file and a missing file are left as asked.
  const few: Record<string, unknown> = { path: 'big.js', offset: 90, limit: 5 }, short: Record<string, unknown> = { path: 'small.js' }, missing: Record<string, unknown> = { path: 'none.js' };
  for (const input of [few, short, missing]) expect(g.call('read', input)).toBeUndefined();
  expect([few, short, missing]).toEqual([{ path: 'big.js', offset: 90, limit: 5 }, { path: 'small.js' }, { path: 'none.js' }]);
  // Other models and providers are untouched.
  g.turn();
  const large: Record<string, unknown> = { path: 'big.js' }, other: Record<string, unknown> = { path: 'big.js' };
  expect(g.call('read', large, 'large')).toBeUndefined(); expect(g.call('read', other, 'tiny', 'openai')).toBeUndefined();
  expect([large, other]).toEqual([{ path: 'big.js' }, { path: 'big.js' }]);
  await rm(cwd, { recursive: true, force: true });
});

it('refuses once a read of lines the request already holds, and lets it through when the file changed', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-guard-'));
  await writeFile(join(cwd, 'big.js'), `${numbered(100).join('\n')}\n`);
  const g = guards(cwd);
  g.state.messages = [read(`${numbered(40).join('\n')}\n\n[60 more lines in file. Use offset=41 to continue.]`)];
  const again = () => g.call('read', { path: 'big.js', offset: 1, limit: 54 });
  expect(again()).toEqual({ block: true, reason: '[Warp: lines 1–40 of big.js are already above, from your earlier read, and the file has not changed. Act on them now: edit, or read other lines.]' });
  // Other lines pass; so does the same read asked a second time, since the model insists.
  g.turn();
  expect(g.call('read', { path: 'big.js', offset: 41 })).toBeUndefined();
  g.turn();
  expect(again()).toBeUndefined();
  // It is refused again the next time round, and not once the file differs from what was read.
  g.turn();
  expect(again()?.block).toBe(true);
  await writeFile(join(cwd, 'big.js'), `${['// changed', ...numbered(99, 2)].join('\n')}\n`);
  g.turn();
  expect(again()).toBeUndefined();
  // A failed result that quotes the lines is not a read of them.
  g.turn();
  g.state.messages = [{ ...read(['// changed', ...numbered(39, 2)].join('\n')), isError: true }];
  expect(again()).toBeUndefined();
  await rm(cwd, { recursive: true, force: true });
});

it('cuts other tools\' output to the turn\'s share, and refuses code that copies a Warp note', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-guard-'));
  const g = guards(cwd);
  const output = numbered(300).join('\n');
  const cut = g.result('bash', output)!.content![0]!.text;
  expect(cut.startsWith(`${numbered(40).join('\n')}\n[Warp: the first 40 of 300 lines;`)).toBe(true);
  // The next output of the same turn gets what is left, and a new turn the whole share again.
  expect(g.result('grep', output)!.content![0]!.text.startsWith(`${numbered(3).join('\n')}\n[Warp: the first 3 of 300 lines;`)).toBe(true);
  g.turn();
  expect(g.result('bash', output)!.content![0]!.text).toBe(cut);
  g.turn();
  for (const untouched of [g.result('bash', 'ok'), g.result('read', output), g.result('write', output), g.result('edit', output), g.result('bash', output, 'large')]) expect(untouched).toBeUndefined();

  const refused = { block: true, reason: '[Warp: text starting [Warp is a note from Warp, not code. Write the real code.]' };
  expect(g.call('write', { path: 'game.js', content: '[Warp check of game.js: 5 lines; syntax OK.]' })).toEqual(refused);
  expect(g.call('write', { path: 'game.js', content: '\n[Warp file view, read from disk now]' })).toEqual(refused);
  expect(g.call('edit', { path: 'game.js', edits: [{ oldText: 'a', newText: 'b' }, { oldText: 'c', newText: '[Warp: lines 1–40 of big.js are already above]' }] })).toEqual(refused);
  expect(g.call('edit', { path: 'game.js', oldText: 'a', newText: '[Warp: 3 lines]' })).toEqual(refused);
  expect(g.call('write', { path: 'game.js', content: 'const warp = "[Warp: not a note here]";' })).toBeUndefined();
  expect(g.call('write', { path: 'game.js', content: '[Warp: 3 lines]' }, 'large')).toBeUndefined();
  await rm(cwd, { recursive: true, force: true });
});
