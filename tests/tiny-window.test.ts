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

it('works a tiny window from disk: lean prompt, file view, culled history, and a gate before it finishes', async () => {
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

    const stub = 'function update(dt) { /* STUB: move each ball by its velocity */ }';
    const skeleton = ['const S = { balls: [] };', stub, 'function frame() { update(1); requestAnimationFrame(frame); }', 'frame();', ''].join('\n');
    runtime.replies = [
      call('write-1', 'write', { path: 'game.js', content: skeleton }, 'Plan: a skeleton first, then fill update.'),
      // A call that copies a culled placeholder is refused.
      call('write-2', 'write', { path: 'game.js', content: '[Warp: 5 lines written; on disk and in the file view]' }),
      call('read-1', 'read', { path: 'game.js' }),
      call('edit-1', 'edit', { path: 'game.js', edits: [{ oldText: stub, newText: 'function update(dt) { for (const b of S.balls) b.x += b.vx * dt; }' }] }),
      say('Done: game.js is complete.'),
      // The gate found a field nothing sets, and the run went on.
      call('edit-2', 'edit', { path: 'game.js', edits: [{ oldText: 'const S = { balls: [] };', newText: 'const S = { balls: [{ x: 0, vx: 60 }] };' }] }),
      say('Done: every ball now has a velocity.'),
    ];
    await session.prompt('Write a tiny game loop in game.js.');
    const requests = runtime.requests;
    expect(requests).toHaveLength(7);

    // The lean prompt and tool declarations replace Pi's.
    expect(requests[0]!.systemPrompt).toContain(leanPrompt(6144));
    expect(requests[0]!.systemPrompt).not.toContain('Pi documentation');
    expect(requests[0]!.tools).toEqual(leanTools(requests[0]!.tools));
    // Pi's read, write and edit declarations take 2,200 characters; Warp's, under 900.
    expect(JSON.stringify(requests[0]!.tools).length).toBeLessThan(900);
    expect(JSON.stringify(requests[0]!.tools)).not.toMatch(/"description":"[^"]*(?:Path to the file|Exact text)/);
    expect(requests[0]!.messages.at(-1)!.role).toBe('user');

    // After the write: no reply or call to copy, only the step it took, then the view with the stub to replace.
    const afterWrite = requests[1]!.messages;
    expect(afterWrite.map(message => message.role)).toEqual(['user', 'user', 'user']);
    expect(text(afterWrite[1])).toContain('1. write game.js: 5 lines → done');
    expect(JSON.stringify(afterWrite)).not.toContain('Plan: a skeleton first');
    expect(text(afterWrite[2])).toContain(`stubs, exactly as on disk (each line is the whole oldText of an edit):\\n${stub}`);
    // The stored call is culled too, keeping its id, so Pi's estimate of the window shrinks.
    expect(JSON.stringify(session.messages)).toContain('"id":"write-1","name":"write","arguments":{"path":"game.js","content":"[Warp: 5 lines written; on disk and in the file view]"}');
    expect(await readFile(path.join(directory, 'game.js'), 'utf8')).not.toContain('[Warp:');
    expect(text(requests[2]!.messages.at(-2))).toContain('2. write game.js: 5 lines → failed:\\n[Warp: …] marks history Warp shortened');

    // The latest read is shown in full, then listed by its lines only.
    expect(text(requests[3]!.messages.at(-2))).toContain('3. read game.js:\\nconst S = { balls: [] };');
    const later = requests[4]!.messages;
    expect(text(later.at(-2))).toContain('3. read game.js\\n4. edit game.js: replaced update (1 line now) → done');
    expect(JSON.stringify(later)).not.toContain('requestAnimationFrame');

    // The model said it was done with a field nothing sets; the gate sent it back once, and it fixed it.
    const gates = session.sessionManager.getBranch().filter(entry => entry.type === 'custom_message' && entry.customType === 'warp-gate');
    expect(gates).toHaveLength(1);
    expect(JSON.stringify(gates[0])).toContain('reads properties nothing sets: .vx (line 2)');
    expect(text([...requests[5]!.messages].reverse().find(message => message.role === 'user' && text(message).includes('not finished')))).toContain('.vx');
    expect(await readFile(path.join(directory, 'game.js'), 'utf8')).toContain('const S = { balls: [{ x: 0, vx: 60 }] };');
    expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Done: every ball now has a velocity.' }] });
  } finally {
    session?.dispose();
    await runtime.dispose();
    if (path.dirname(directory) !== path.resolve(tmpdir()) || !path.basename(directory).startsWith('warp-tiny-')) throw new Error('Unsafe temporary path');
    await rm(directory, { recursive: true, force: true });
  }
}, 30_000);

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
