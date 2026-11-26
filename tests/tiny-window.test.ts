import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { createAgentSession, DefaultResourceLoader, SessionManager, SettingsManager } from '@earendil-works/pi-coding-agent';
import type { WarpRequest } from '../src/runtime/types.js';
import { readCatalog } from '../src/provider/catalog.js';
import { leanPrompt, leanTools } from '../src/provider/lean-prompt.js';
import { registerCompletionGate } from '../src/provider/completion-gate.js';
import { registerWarpCatalog } from '../src/provider/management.js';
import { toPiModel } from '../src/provider/models.js';
import { FakeRuntime, type Step } from './fake-runtime.js';
import { writeUmaFixture } from './uma-fixture.js';
import { model } from './fixtures.js';

/** Replies in order, one per request, so Pi's real tools and Warp's hooks run between them. */
class QueuedRuntime extends FakeRuntime {
  replies: { steps: Step[]; stopReason: 'stop' | 'toolUse' }[] = [];
  override async generate(request: WarpRequest, options: Parameters<FakeRuntime['generate']>[1]) {
    const next = this.replies.shift() ?? { steps: [{ type: 'text', delta: 'Out of replies.' }], stopReason: 'stop' as const };
    this.steps = next.steps;
    this.result = { stopReason: next.stopReason, usage: { inputTokens: 1000, outputTokens: 100 } };
    return super.generate(request, options);
  }
}
const call = (id: string, name: string, args: Record<string, unknown>, thinking?: string) =>
  ({ steps: [...(thinking ? [{ type: 'thinking' as const, delta: thinking }] : []), { type: 'tool-call' as const, id, name, arguments: args }], stopReason: 'toolUse' as const });
const say = (text: string) => ({ steps: [{ type: 'text' as const, delta: text }], stopReason: 'stop' as const });
const text = (message: WarpRequest['messages'][number] | undefined) => JSON.stringify(message?.content ?? '');

/** A real Pi session on a 6,144-token Warp model in a temporary directory, with read, write and edit. */
async function tinySession(run: (session: Awaited<ReturnType<typeof createAgentSession>>['session'], runtime: QueuedRuntime, directory: string) => Promise<void>): Promise<void> {
  const directory = await mkdtemp(path.join(tmpdir(), 'warp-tiny-'));
  const runtime = new QueuedRuntime();
  let session: Awaited<ReturnType<typeof createAgentSession>>['session'] | undefined;
  try {
    const filename = path.join(directory, 'agent/extensions/warp.json');
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(directory, 'model.uma'), { tools: true, thinking: true });
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'tiny-fixture', artifactPath: '../../model.uma', contextWindow: 6144 }] }));
    const catalog = await readCatalog(filename);
    const settings = SettingsManager.inMemory({ compaction: { enabled: false }, retry: { enabled: false } });
    const loader = new DefaultResourceLoader({ cwd: directory, agentDir: directory, settingsManager: settings,
      noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
      extensionFactories: [pi => { registerWarpCatalog(pi, filename, catalog, undefined, { runtimeFactory: () => runtime }); }] });
    await loader.reload();
    ({ session } = await createAgentSession({ cwd: directory, agentDir: directory, resourceLoader: loader,
      sessionManager: SessionManager.inMemory(directory), settingsManager: settings, model: toPiModel(catalog.configurations[0]!.model), tools: ['read', 'write', 'edit'] }));
    await session.bindExtensions({});
    await run(session, runtime, directory);
  } finally {
    session?.dispose();
    await runtime.dispose();
    if (path.dirname(directory) !== path.resolve(tmpdir()) || !path.basename(directory).startsWith('warp-tiny-')) throw new Error('Unsafe temporary path');
    await rm(directory, { recursive: true, force: true });
  }
}

it('works a tiny window from disk: lean prompt, the model\'s own turns, guards, and a gate before it finishes', () => tinySession(async (session, runtime, directory) => {
  const stub = 'function update(dt) { /* STUB: move each ball by its velocity */ }';
  const skeleton = ['const S = { balls: [] };', stub, 'function frame() { update(1); requestAnimationFrame(frame); }', 'frame();', ''].join('\n');
  runtime.replies = [
    call('write-1', 'write', { path: 'game.js', content: skeleton }, 'Plan: a skeleton first, then fill update.'),
    // A call that copies one of Warp's notes is refused.
    call('write-2', 'write', { path: 'game.js', content: '[Warp check of game.js: 5 lines]' }),
    call('read-1', 'read', { path: 'game.js' }),
    // Reading the same lines again is refused: they are above.
    call('read-2', 'read', { path: 'game.js' }),
    call('edit-1', 'edit', { path: 'game.js', edits: [{ oldText: stub, newText: 'function update(dt) { for (const b of S.balls) b.x += b.vx * dt; }' }] }),
    say('Done: game.js is complete.'),
    // The gate found a field nothing sets, and the run went on.
    // One part of this edit is of a line the file never had: Pi applies the part that matches.
    call('edit-2', 'edit', { path: 'game.js', edits: [{ oldText: 'function draw() { S.balls.forEach(paint); }', newText: 'function draw() {}' }, { oldText: 'const S = { balls: [] };', newText: 'const S = { balls: [{ x: 0, vx: 60 }] };' }] }),
    say('Done: every ball now has a velocity.'),
  ];
  await session.prompt('Write a tiny game loop in game.js.');
  const requests = runtime.requests;
  expect(requests).toHaveLength(8);

  // The lean prompt and tool declarations replace Pi's.
  expect(requests[0]!.systemPrompt).toContain(leanPrompt(6144));
  expect(requests[0]!.systemPrompt).not.toContain('Pi documentation');
  expect(requests[0]!.tools).toEqual(leanTools(requests[0]!.tools));
  // Pi's read, write and edit declarations take 2,200 characters; Warp's, under 900.
  expect(JSON.stringify(requests[0]!.tools).length).toBeLessThan(900);
  expect(requests[0]!.messages.map(message => message.role)).toEqual(['user']);

  // After the write the model sees its own reasoning, call and result as it made them, with Warp's short check.
  const afterWrite = requests[1]!.messages;
  expect(afterWrite.map(message => message.role)).toEqual(['user', 'assistant', 'toolResult']);
  expect(text(afterWrite[1])).toContain('"id":"write-1"');
  expect(text(afterWrite[1])).toContain('requestAnimationFrame');
  expect(text(afterWrite[2])).toContain('[Warp check of game.js: 5 lines; syntax OK; 1 stub left: update (line 2).]');
  expect(text(afterWrite[1])).toContain('Plan: a skeleton first, then fill update.');

  // Each request begins with the one before it: nothing already sent is rewritten.
  for (let at = 1; at < requests.length; at++)
    expect(requests[at]!.messages.slice(0, requests[at - 1]!.messages.length)).toEqual(requests[at - 1]!.messages);
  expect(session.sessionManager.getBranch().filter(entry => entry.type === 'context_edit' || entry.type === 'compaction')).toEqual([]);

  // Warp's note is never written as code, and lines already above are not read again.
  expect(text(requests[2]!.messages.at(-1))).toContain('[Warp: text starting [Warp is a note from Warp, not code.');
  expect(await readFile(path.join(directory, 'game.js'), 'utf8')).not.toContain('[Warp');
  expect(text(requests[3]!.messages.at(-1))).toContain('const S = { balls: [] };');
  expect(requests[4]!.messages.at(-1)).toMatchObject({ role: 'toolResult', isError: true });
  expect(text(requests[4]!.messages.at(-1))).toContain('[Warp: lines 1–4 of game.js are already above, from your earlier read, and the file has not changed.');

  // The model said it was done with a field nothing sets; the gate sent it back once, and it fixed it.
  const gates = session.sessionManager.getBranch().filter(entry => entry.type === 'custom_message' && entry.customType === 'warp-gate');
  expect(gates).toHaveLength(1);
  expect(JSON.stringify(gates[0])).toContain('reads properties nothing sets: .vx (line 2)');
  expect(text(requests[6]!.messages.at(-1))).toContain('not finished');
  expect(await readFile(path.join(directory, 'game.js'), 'utf8')).toContain('const S = { balls: [{ x: 0, vx: 60 }] };');
  expect(text(requests[7]!.messages.at(-1))).toContain('Successfully replaced 1 block(s) in game.js.');
  expect(text(requests[7]!.messages.at(-1))).toContain('[Warp: applied only edits[1]. In game.js, edits[0] matched nothing exactly; the closest lines are');
  expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Done: every ball now has a velocity.' }] });
}), 30_000);

it('writes a tiny window\'s checkpoint itself when the reply would lack room, and keeps the last exchange as it was', () => tinySession(async (session, runtime, directory) => {
  const names = ['spawn', 'move', 'collide', 'draw', 'score'];
  const stubs = names.map(name => `function ${name}(dt) { /* STUB: ${name} every ball */ }`);
  const body = (name: string) => [`function ${name}(dt) {`, ...Array.from({ length: 30 }, (_, at) => `  S.total += S.balls.length * dt * ${at + 1}; // ${name} step ${at + 1} of thirty, spelled out`), '}'].join('\n');
  const skeleton = ['const S = { balls: [], total: 0 };', ...stubs, ...names.map(name => `${name}(1);`), ''].join('\n');
  runtime.replies = [
    call('write-1', 'write', { path: 'game.js', content: skeleton }),
    ...names.map((name, at) => call(`edit-${at + 1}`, 'edit', { path: 'game.js', edits: [{ oldText: stubs[at]!, newText: body(name) }] })),
    say('Done: every function is written.'),
  ];
  await session.prompt('Write the ball functions in game.js.');
  const requests = runtime.requests;
  expect(requests).toHaveLength(7);
  // No request went to a model for the checkpoint: each of the seven is one of the model's turns.
  const checkpoints = session.sessionManager.getBranch().filter(entry => entry.type === 'compaction');
  expect(checkpoints.length).toBeGreaterThan(0);

  // The first request after a checkpoint: Warp's checkpoint, then the last exchange as the model made it.
  const at = requests.findIndex(request => text(request.messages[0]).includes('## Requests'));
  expect(at).toBeGreaterThan(1);
  const after = requests[at]!.messages;
  expect(after.map(message => message.role)).toEqual(['user', 'assistant', 'toolResult']);
  const checkpoint = text(after[0]);
  expect(checkpoint).toContain('## Requests\\n- Write the ball functions in game.js.');
  expect(checkpoint).toContain('## Steps so far\\n1. write game.js: 12 lines\\n2. edit game.js: replaced spawn (32 lines now)');
  expect(checkpoint).toContain('[Warp file view, read from disk now]\\ngame.js (');
  expect(checkpoint).toMatch(/Next: fill the stubs in game\.js with edit, a few per call, starting at (\w+) \(line \d+\)\. A stub line quoted above is its exact oldText; no read is needed\.\\nYour last step follows as you made it\./);
  // What it kept is the latest edit, whole.
  expect(text(after[1])).toContain(`"id":"edit-${at - 1}"`);
  expect(text(after[1])).toContain('step 30 of thirty');
  expect(text(after[2])).toContain('[Warp check of game.js:');
  // Before the checkpoint each request began with the one before it; a checkpoint leaves the reply its quarter.
  for (let index = 1; index < at; index++)
    expect(requests[index]!.messages.slice(0, requests[index - 1]!.messages.length)).toEqual(requests[index - 1]!.messages);
  for (const request of requests) expect(JSON.stringify(request.messages).length + JSON.stringify(request.tools).length + request.systemPrompt!.length).toBeLessThan((6144 - 1536) * 3);
  expect(await readFile(path.join(directory, 'game.js'), 'utf8')).not.toContain('STUB');
  expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop' });
}), 30_000);

it('sends a tiny window back at most twice per request, and never for an aborted run or a file with nothing to fix', async () => {
  const cwd = await mkdtemp(path.join(tmpdir(), 'warp-gate-'));
  await writeFile(path.join(cwd, 'game.js'), 'function update(dt) { /* STUB: move */ }\nupdate(1);\n');
  type Handler = (event: unknown, ctx: unknown) => { entries?: unknown[]; continue?: boolean } | undefined;
  let handler: Handler | undefined;
  registerCompletionGate({ on: ((name: string, registered: Handler) => { if (name === 'agent_before_settle') handler = registered; }) } as never, () => ({ ...model, contextWindow: 6144 }));
  const wrote = { type: 'message', message: { role: 'assistant', content: [{ type: 'toolCall', id: 'w', name: 'write', arguments: { path: 'game.js' } }] } };
  const gate = { type: 'custom_message', customType: 'warp-gate' };
  const settle = (entries: unknown[], outcome = 'completed') => handler!({ outcome, entries: [], context: { contextMessages: [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Done.' }] }] } },
    { cwd, model: { provider: 'warp', id: 'tiny' }, sessionManager: { getBranch: () => [{ type: 'message', message: { role: 'user', content: 'Go.' } }, ...entries] } });
  expect(settle([wrote])).toMatchObject({ continue: true, entries: [{ type: 'custom_message', customType: 'warp-gate', display: true,
    content: '[Warp: the work is not finished. Warp\'s check of the files on disk found:\ngame.js: 1 stub left: update (line 1)\nFix these, then finish.]' }] });
  expect(settle([wrote, gate])?.continue).toBe(true);
  expect(settle([wrote, gate, gate])).toBeUndefined();
  expect(settle([wrote], 'aborted')).toBeUndefined();
  await writeFile(path.join(cwd, 'game.js'), 'function update(dt) { return dt; }\nupdate(1);\n');
  expect(settle([wrote])).toBeUndefined();
  await rm(cwd, { recursive: true, force: true });
});
