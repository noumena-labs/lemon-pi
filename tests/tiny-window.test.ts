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
import { compactionSettings, toPiModel } from '../src/provider/models.js';
import { FakeRuntime, type Step } from './fake-runtime.js';
import { writeUmaFixture } from './uma-fixture.js';
import { model } from './fixtures.js';

/** Replies in order, one per request, so Pi's real tools and Warp's hooks run between them. */
class QueuedRuntime extends FakeRuntime {
  replies: { steps: Step[]; stopReason: 'stop' | 'toolUse' | 'length'; lostTokens?: number }[] = [];
  override async generate(request: WarpRequest, options: Parameters<FakeRuntime['generate']>[1]) {
    const next = this.replies.shift() ?? { steps: [{ type: 'text', delta: 'Out of replies.' }], stopReason: 'stop' as const };
    this.steps = next.steps;
    this.result = { stopReason: next.stopReason, usage: { inputTokens: 1000, outputTokens: next.lostTokens ?? 100 }, ...(next.lostTokens ? { lostTokens: next.lostTokens } : {}) };
    return super.generate(request, options);
  }
}
const call = (id: string, name: string, args: Record<string, unknown>, thinking?: string) =>
  ({ steps: [...(thinking ? [{ type: 'thinking' as const, delta: thinking }] : []), { type: 'tool-call' as const, id, name, arguments: args }], stopReason: 'toolUse' as const });
const say = (text: string) => ({ steps: [{ type: 'text' as const, delta: text }], stopReason: 'stop' as const });
const text = (message: WarpRequest['messages'][number] | undefined) => JSON.stringify(message?.content ?? '');

/** A real Pi session on a configured Warp model in a temporary directory, with configurable tools. */
async function tinySession(run: (session: Awaited<ReturnType<typeof createAgentSession>>['session'], runtime: QueuedRuntime, directory: string) => Promise<void>, compaction: object = { enabled: false }, contextWindow = 6144, tools: ('read' | 'write' | 'edit' | 'bash')[] = ['read', 'write', 'edit']): Promise<void> {
  const directory = await mkdtemp(path.join(tmpdir(), 'warp-tiny-'));
  const runtime = new QueuedRuntime();
  let session: Awaited<ReturnType<typeof createAgentSession>>['session'] | undefined;
  try {
    const filename = path.join(directory, 'agent/extensions/warp.json');
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(directory, 'model.uma'), { tools: true, thinking: true, maximumContext: 65536 });
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'tiny-fixture', artifactPath: '../../model.uma', contextWindow }] }));
    const catalog = await readCatalog(filename);
    const settings = SettingsManager.inMemory({ compaction, retry: { enabled: false } });
    const loader = new DefaultResourceLoader({ cwd: directory, agentDir: directory, settingsManager: settings,
      noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
      extensionFactories: [pi => { registerWarpCatalog(pi, filename, catalog, undefined, { runtimeFactory: () => runtime }); }] });
    await loader.reload();
    ({ session } = await createAgentSession({ cwd: directory, agentDir: directory, resourceLoader: loader,
      sessionManager: SessionManager.inMemory(directory), settingsManager: settings, model: toPiModel(catalog.configurations[0]!.model), tools }));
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
  const stub = 'function update(dt) { /* STUB: move each item by its speed */ }', second = 'function report() { /* STUB: print how many items there are */ }';
  const skeleton = ['const S = { items: [] };', stub, second, 'update(1); report();', ''].join('\n');
  runtime.replies = [
    call('write-1', 'write', { path: 'app.js', content: skeleton }, 'Plan: an outline first, then fill update.'),
    // A call that copies one of Warp's notes is refused.
    call('write-2', 'write', { path: 'app.js', content: '[Warp check of app.js: 4 lines]' }),
    call('read-1', 'read', { path: 'app.js' }),
    // Reading the same lines again is refused: they are above.
    call('read-2', 'read', { path: 'app.js' }),
    call('edit-1', 'edit', { path: 'app.js', edits: [{ oldText: stub, newText: 'function update(dt) { for (const item of S.items) item.x += item.speed * dt; }' }] }),
    say('Done: app.js is complete.'),
    // The gate found a STUB line still on disk, and the run went on.
    // One part of this edit is of a line the file never had: Pi applies the part that matches.
    call('edit-2', 'edit', { path: 'app.js', edits: [{ oldText: 'function total() { return S.items.length; }', newText: 'function total() {}' }, { oldText: second, newText: 'function report() { console.log(S.items.length); }' }] }),
    say('Done: both functions are written.'),
  ];
  await session.prompt('Write a small update loop in app.js.');
  const requests = runtime.requests;
  expect(requests).toHaveLength(8);

  // The lean prompt and tool declarations replace Pi's.
  expect(requests[0]!.systemPrompt).toContain(leanPrompt(6144));
  expect(requests[0]!.systemPrompt).not.toContain('Pi documentation');
  expect(requests[0]!.tools).toEqual(leanTools(requests[0]!.tools));
  // Pi's read, write and edit declarations take 2,200 characters; Warp's, under 900.
  expect(JSON.stringify(requests[0]!.tools).length).toBeLessThan(900);
  expect(requests[0]!.messages.map(message => message.role)).toEqual(['user']);

  // After the write the model sees its own reasoning, call and result as it made them, with Warp's check.
  const afterWrite = requests[1]!.messages;
  expect(afterWrite.map(message => message.role)).toEqual(['user', 'assistant', 'toolResult']);
  expect(text(afterWrite[1])).toContain('"id":"write-1"');
  expect(text(afterWrite[1])).toContain('update(1); report();');
  expect(text(afterWrite[2])).toContain('[Warp check of app.js: 4 lines; syntax OK; 2 STUB lines left, at 2, 3.]');
  expect(text(afterWrite[1])).toContain('Plan: an outline first, then fill update.');

  // Each request begins with the one before it: nothing already sent is rewritten.
  for (let at = 1; at < requests.length; at++)
    expect(requests[at]!.messages.slice(0, requests[at - 1]!.messages.length)).toEqual(requests[at - 1]!.messages);
  expect(session.sessionManager.getBranch().filter(entry => entry.type === 'context_edit' || entry.type === 'compaction')).toEqual([]);

  // Warp's note is never written as code, and lines already above are not read again.
  expect(text(requests[2]!.messages.at(-1))).toContain('[Warp: text starting [Warp is a note from Warp, not code.');
  expect(await readFile(path.join(directory, 'app.js'), 'utf8')).not.toContain('[Warp');
  expect(text(requests[3]!.messages.at(-1))).toContain('const S = { items: [] };');
  expect(requests[4]!.messages.at(-1)).toMatchObject({ role: 'toolResult', isError: true });
  expect(text(requests[4]!.messages.at(-1))).toContain('[Warp: lines 1–4 of app.js are already above, from your earlier read, and the file has not changed.');

  // The model said it was done with a STUB line it wrote still on disk; the gate sent it back once, and it filled it.
  const gates = session.sessionManager.getBranch().filter(entry => entry.type === 'custom_message' && entry.customType === 'warp-gate');
  expect(gates).toHaveLength(1);
  expect(JSON.stringify(gates[0])).toContain('app.js: 1 STUB line left, at 3');
  expect(text(requests[6]!.messages.at(-1))).toContain('not finished');
  expect(await readFile(path.join(directory, 'app.js'), 'utf8')).toContain('function report() { console.log(S.items.length); }');
  expect(text(requests[7]!.messages.at(-1))).toContain('Successfully replaced 1 block(s) in app.js.');
  expect(text(requests[7]!.messages.at(-1))).toContain('[Warp: applied only edits[1]. In app.js, edits[0] matched nothing exactly; the closest lines are');
  expect(text(requests[7]!.messages.at(-1))).toContain('[Warp check of app.js: 4 lines; syntax OK; no STUB left.]');
  expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Done: both functions are written.' }] });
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
  expect(checkpoint).toContain('## Steps so far\\n1. write game.js: 12 lines\\n2. edit game.js: replaced \\"function spawn(dt) { /* STUB: spawn every ball …\\" (32 lines now)');
  expect(checkpoint).toContain('[Warp file view, read from disk now]\\ngame.js (');
  expect(checkpoint).toMatch(/Next: fill the STUB lines in game\.js with edit, a few per call, starting at line \d+\. A STUB line quoted above is its exact oldText; check earlier helpers first if you need their exact fields or return values\.\\nBelow is your last step with its result, as it happened\. It is done:/);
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

it('sends a tiny window back at most twice per request, only for what it is certain of, and never for an aborted run', async () => {
  const cwd = await mkdtemp(path.join(tmpdir(), 'warp-gate-'));
  const stubbed = 'def load(path):  # STUB: open the file, parse JSON, return a list\n    pass\n';
  await writeFile(path.join(cwd, 'store.py'), stubbed);
  type Handler = (event: unknown, ctx: unknown) => { entries?: unknown[]; continue?: boolean } | undefined;
  let handler: Handler | undefined;
  registerCompletionGate({ on: ((name: string, registered: Handler) => { if (name === 'agent_before_settle') handler = registered; }) } as never, () => ({ ...model, contextWindow: 6144 }));
  const write = (file: string, content: string) => ({ type: 'message', message: { role: 'assistant', content: [{ type: 'toolCall', id: file, name: 'write', arguments: { path: file, content } }] } });
  const wrote = write('store.py', stubbed), gate = { type: 'custom_message', customType: 'warp-gate' };
  const cutoffGate = { type: 'custom_message', customType: 'warp-gate-cutoff' };
  const okResult = (id: string) => ({ type: 'message', message: { role: 'toolResult', toolCallId: id, toolName: 'write', content: [{ type: 'text', text: 'ok' }], isError: false } });
  const done = { type: 'message', message: { role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Done.' }] } };
  const settle = (entries: unknown[], outcome = 'completed', last: unknown = done) => handler!({ outcome, entries: [] },
    { cwd, model: { provider: 'warp', id: 'tiny' }, sessionManager: { getBranch: () => [{ type: 'message', message: { role: 'user', content: 'Go.' } }, ...entries, last] } });
  expect(settle([wrote])).toMatchObject({ continue: true, entries: [{ type: 'custom_message', customType: 'warp-gate', display: true,
    content: '[Warp: the work is not finished. On disk:\nstore.py: 1 STUB line left, at 1\nFinish these, then say you are done.]' }] });
  expect(settle([wrote, gate])?.continue).toBe(true);
  expect(settle([wrote, gate, gate])).toBeUndefined();
  expect(settle([wrote], 'aborted')).toBeUndefined();
  // Early cut-off recoveries do NOT consume the unfinished-file gate budget, and a successful edit resets cut-off count.
  expect(settle([cutoffGate, cutoffGate, wrote, okResult('store.py')])?.continue).toBe(true);
  // A STUB comment the session did not write is not its to fill: the same file, edited without writing that line.
  expect(settle([write('store.py', 'def load(path):\n    return []\n')])).toBeUndefined();
  // A file that does not parse is sent back; code that parses and is wrong is the model's to find with its tools.
  await writeFile(path.join(cwd, 'cli.js'), 'function main(argv) {\n  return argv +;\n}\n');
  expect(settle([write('cli.js', 'x')])).toMatchObject({ continue: true, entries: [{ content: "[Warp: the work is not finished. On disk:\ncli.js: syntax error at line 2: Unexpected token ';'\nFinish these, then say you are done.]" }] });
  await writeFile(path.join(cwd, 'cli.js'), 'function main(argv) {\n  return missing(argv).nothing;\n}\n');
  expect(settle([write('cli.js', 'x')])).toBeUndefined();
  // A reply the limit cut off ends a run too. With work unfinished on disk it is sent back from a checkpoint that
  // keeps nothing before it, so the next reply has the most room the window gives. Pi's own retry may have left the
  // reply out of the context, so the branch is what is read.
  const cut = (lost?: number) => ({ type: 'message', message: { role: 'assistant', stopReason: 'length', content: [{ type: 'thinking', thinking: 'All of it in one edit.' }],
    ...(lost ? { diagnostics: [{ type: 'warp_tool_call_lost', timestamp: 0, details: { outputTokens: lost } }] } : {}) } });
  const sent = settle([wrote], 'completed', cut())!;
  expect(sent).toMatchObject({ continue: true, entries: [{ type: 'compaction', firstKeptEntryId: null, details: { modifiedFiles: ['store.py'] } },
    { type: 'custom_message', customType: 'warp-gate-cutoff', content: '[Warp: the work is not finished. On disk:\nstore.py: 1 STUB line left, at 1\nFinish these, then say you are done.]' }] });
  expect((sent.entries![0] as { summary: string }).summary).toContain('Your last reply was cut off at the window\'s limit before it finished.');
  // One that lost a tool call took no step, whatever is on disk: a first write that did not fit leaves nothing there.
  const retried = settle([], 'completed', cut(1796))!;
  expect(retried).toMatchObject({ continue: true, entries: [{ type: 'compaction', firstKeptEntryId: null },
    { type: 'custom_message', customType: 'warp-gate-cutoff', content: '[Warp: the step your last reply was writing did not happen. Take it again, in smaller parts.]' }] });
  expect((retried.entries![0] as { summary: string }).summary).toBe('## Requests\n- Go.\nYour last reply was cut off at the window\'s limit while writing a tool call of about 1,796 tokens, and the call was lost: nothing of it was written, and it is not among the steps above. Write less in one call: one part now, and the rest left as STUB lines that say what is planned.');
  // An answer that ran out of room with nothing unfinished on disk is the answer, and the limit of two consecutive cut-offs holds.
  expect(settle([], 'completed', cut())).toBeUndefined();
  expect(settle([cutoffGate, cutoffGate], 'completed', cut(1796))).toBeUndefined();
  // After a successful file change, cut-off recovery is available again.
  expect(settle([cutoffGate, cutoffGate, wrote, okResult('store.py')], 'completed', cut(1796))?.continue).toBe(true);
  expect(settle([], 'aborted', cut(1796))).toBeUndefined();
  // In a 16K–32K window, the gate is dormant for clean runs and auto-activates when a cut-off or STUB occurs.
  let smallHandler: Handler | undefined;
  registerCompletionGate({ on: ((name: string, registered: Handler) => { if (name === 'agent_before_settle') smallHandler = registered; }) } as never, () => ({ ...model, contextWindow: 24576 }));
  const settle24k = (entries: unknown[], last: unknown = done) => smallHandler!({ outcome: 'completed', entries: [] },
    { cwd, model: { provider: 'warp', id: 'small' }, sessionManager: { getBranch: () => [{ type: 'message', message: { role: 'user', content: 'Go.' } }, ...entries, last] } });
  // Clean 24K run (no STUBs, no cut-off): stays dormant even if a syntax error is present in an unescalated edit.
  await writeFile(path.join(cwd, 'clean.js'), 'const a = ;\n');
  expect(settle24k([write('clean.js', 'const a = ;\n')])).toBeUndefined();
  // 24K run that hits a cut-off reply or wrote a STUB line auto-escalates and continues.
  expect(settle24k([], cut(2400))?.continue).toBe(true);
  expect(settle24k([wrote])?.continue).toBe(true);
  await rm(cwd, { recursive: true, force: true });
});

it('continues a tiny window\'s run from a fresh checkpoint when the limit cut its reply off', () => tinySession(async (session, runtime, directory) => {
  const stub = 'function update(dt) { /* STUB: move each item by its speed */ }';
  runtime.replies = [
    call('write-1', 'write', { path: 'app.js', content: ['const S = { items: [] };', stub, 'update(1);', ''].join('\n') }),
    // The whole function in one call did not fit: the runtime's passes ran out and the reply ended at the limit.
    { steps: [{ type: 'thinking', delta: 'All of update() in one edit.' }], stopReason: 'length', lostTokens: 1796 },
    call('edit-1', 'edit', { path: 'app.js', edits: [{ oldText: stub, newText: 'function update(dt) { for (const item of S.items) item.x += item.speed * dt; }' }] }),
    say('Done: update is written.'),
  ];
  await session.prompt('Write a small update loop in app.js.');
  const requests = runtime.requests;
  expect(requests).toHaveLength(4);
  // The request after the cut-off reply: Warp's checkpoint, which says what happened, then what is left on disk.
  const after = requests[2]!.messages;
  expect(after.map(message => message.role)).toEqual(['user', 'user']);
  expect(text(after[0])).toContain('## Requests\\n- Write a small update loop in app.js.\\n## Steps so far\\n1. write app.js: 4 lines\\n[Warp file view, read from disk now]');
  expect(text(after[0])).toContain('Your last reply was cut off at the window\'s limit while writing a tool call of about 1,796 tokens, and the call was lost');
  expect(JSON.stringify(after)).not.toContain('All of update() in one edit.');
  expect(text(after[1])).toContain('[Warp: the work is not finished. On disk:\\napp.js: 1 STUB line left, at 2');
  const branch = session.sessionManager.getBranch();
  expect(branch.filter(entry => entry.type === 'compaction')).toHaveLength(1);
  expect(branch.filter(entry => entry.type === 'custom_message' && entry.customType === 'warp-gate-cutoff')).toHaveLength(1);
  expect(await readFile(path.join(directory, 'app.js'), 'utf8')).not.toContain('STUB');
  expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Done: update is written.' }] });
}), 30_000);

// With Pi's compaction on, Pi leaves a cut-off reply out of the context and retries once from a checkpoint it asks
// Warp for. With little history it has nothing to compact and does not retry: the gate then continues the run.
it.each([[0, 'the gate'], [3, 'Pi']] as const)('continues a cut-off run after %i earlier files, through %s', (earlier, by) => tinySession(async (session, runtime, directory) => {
  const stub = 'function update(dt) { /* STUB: move each item by its speed */ }';
  const filler = (name: string) => Array.from({ length: 30 }, (_, at) => `export const ${name}${at} = ${at}; // one of thirty constants of ${name}`).join('\n');
  runtime.replies = [
    ...Array.from({ length: earlier }, (_, at) => call(`data-${at}`, 'write', { path: `data${at}.js`, content: filler(`d${at}`) })),
    call('write-1', 'write', { path: 'app.js', content: ['const S = { items: [] };', stub, 'update(1);', ''].join('\n') }),
    { steps: [{ type: 'thinking', delta: 'All of update() in one edit.' }], stopReason: 'length', lostTokens: 1796 },
    call('edit-1', 'edit', { path: 'app.js', edits: [{ oldText: stub, newText: 'function update(dt) { for (const item of S.items) item.x += item.speed * dt; }' }] }),
    say('Done: update is written.'),
  ];
  await session.prompt('Write a small update loop in app.js.');
  const requests = runtime.requests, branch = session.sessionManager.getBranch();
  expect(requests).toHaveLength(earlier + 4);
  expect(branch.filter(entry => entry.type === 'context_edit')).toHaveLength(1);
  expect(branch.filter(entry => entry.type === 'compaction')).toHaveLength(1);
  expect(branch.filter(entry => entry.type === 'custom_message' && entry.customType === 'warp-gate-cutoff')).toHaveLength(by === 'the gate' ? 1 : 0);
  // Either way the next request is a checkpoint that keeps nothing before it and says what happened.
  const after = requests[earlier + 2]!.messages;
  expect(after.map(message => message.role)).toEqual(by === 'the gate' ? ['user', 'user'] : ['user']);
  expect(text(after[0])).toContain('A STUB line quoted above is its exact oldText; check earlier helpers first if you need their exact fields or return values.\\nYour last reply was cut off at the window\'s limit while writing a tool call of about 1,796 tokens, and the call was lost');
  expect(await readFile(path.join(directory, 'app.js'), 'utf8')).not.toContain('STUB');
  expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop' });
}, { enabled: true, ...compactionSettings(6144) }), 30_000);

// A larger window has no passes: a reply that only reasons runs to its limit, and Pi retries it once at most.
it.each([['off', { enabled: false }], ['on', { enabled: true, ...compactionSettings(65536) }]] as const)('continues a 64K run whose reply was cut off while thinking, with compaction %s', (_name, compaction) => tinySession(async (session, runtime, directory) => {
  const cut = (thinking: string) => ({ steps: [{ type: 'thinking' as const, delta: thinking }], stopReason: 'length' as const });
  runtime.replies = [
    cut('First long thought.'), cut('Second long thought.'),
    call('write-1', 'write', { path: 'app.js', content: 'run();\n' }),
    // The call that ran starts the count again.
    cut('Third long thought.'), cut('Fourth long thought.'),
    say('Done.'),
  ];
  await session.prompt('Write app.js.');
  const requests = runtime.requests, branch = session.sessionManager.getBranch();
  expect(requests).toHaveLength(6);
  // The model does not see the reply again; it reads what happened after everything it saw before.
  expect(requests[1]!.messages.slice(0, 1)).toEqual(requests[0]!.messages);
  expect(requests[1]!.messages).toHaveLength(2);
  expect(text(requests[1]!.messages[1])).toContain('while still thinking, so it was cut off and removed, and no step was taken');
  expect(JSON.stringify(requests.at(-1)!.messages)).not.toContain('long thought');
  expect(branch.filter(entry => entry.type === 'custom_message' && entry.customType === 'warp-gate-cutoff')).toHaveLength(4);
  expect(branch.filter(entry => entry.type === 'compaction')).toEqual([]);
  expect(await readFile(path.join(directory, 'app.js'), 'utf8')).toBe('run();\n');
  expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop' });
}, compaction, 65536), 30_000);

it('stops a 64K run after two recoveries in a row, and keeps a text answer the limit cut off', async () => {
  const cut = { steps: [{ type: 'thinking' as const, delta: 'Too long.' }], stopReason: 'length' as const };
  await tinySession(async (session, runtime) => {
    runtime.replies = [cut, cut, cut, say('Never asked for.')];
    await session.prompt('Go.');
    expect(runtime.requests).toHaveLength(3);
  }, undefined, 65536);
  await tinySession(async (session, runtime) => {
    runtime.replies = [{ steps: [{ type: 'text', delta: 'A long answer' }], stopReason: 'length' }, say('Never asked for.')];
    await session.prompt('Go.');
    expect(runtime.requests).toHaveLength(1);
    expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'length', content: [{ type: 'text', text: 'A long answer' }] });
  }, undefined, 65536);
  // Text before a call the limit cut off is not an answer: the call is asked for again.
  await tinySession(async (session, runtime) => {
    runtime.replies = [{ steps: [{ type: 'text', delta: 'Now I write it.' }], stopReason: 'length', lostTokens: 30000 }, say('Done.')];
    await session.prompt('Go.');
    expect(runtime.requests).toHaveLength(2);
    expect(text(runtime.requests[1]!.messages.at(-1))).toContain('the step your last reply was writing did not happen');
  }, undefined, 65536);
}, 30_000);

it('keeps multiple recent reads together across a tiny-window checkpoint so cross-section edits stay in view', () => tinySession(async (session, runtime, directory) => {
  const lines = Array.from({ length: 180 }, (_, i) => `const v${i + 1} = ${i + 1}; // line ${i + 1} value definition for cross-section check`);
  await writeFile(path.join(directory, 'big.js'), `${lines.join('\n')}\n`);
  runtime.replies = [
    call('r1', 'read', { path: 'big.js', offset: 1, limit: 25 }),
    call('r2', 'read', { path: 'big.js', offset: 30, limit: 25 }),
    call('r3', 'read', { path: 'big.js', offset: 60, limit: 25 }),
    call('r4', 'read', { path: 'big.js', offset: 90, limit: 25 }),
    call('r5', 'read', { path: 'big.js', offset: 120, limit: 25 }),
    call('r6', 'read', { path: 'big.js', offset: 150, limit: 25 }),
    say('Inspected all sections.'),
  ];
  await session.prompt('Inspect big.js across sections.');
  const checkpointed = runtime.requests.find(req => text(req.messages[0]).includes('## Steps so far'));
  expect(checkpointed).toBeDefined();
  // After the checkpoint, at least TWO recent reads stayed together in context (not just the single last read).
  const keptReads = checkpointed!.messages.filter(m => m.role === 'toolResult');
  expect(keptReads.length).toBeGreaterThanOrEqual(2);
  expect(text(checkpointed!.messages[0])).toContain('Below are your last ');
}), 30_000);

it('leaves a 24K window on stock Pi until an output cut-off or STUB triggers escalation, then recovers and gates', () => tinySession(async (session, runtime, directory) => {
  const stub = 'function work() { /* STUB: return 42 */ }';
  runtime.replies = [
    // Normal 24K reply gets stock Pi prompt (not leanPrompt).
    call('w1', 'write', { path: 'app.js', content: `const x = 1;\n${stub}\n` }),
    // Now STUB escalated the 24K session: stopping with the STUB still on disk gets caught by the completion gate.
    say('All done!'),
    call('e1', 'edit', { path: 'app.js', edits: [{ oldText: stub, newText: 'function work() { return 42; }' }] }),
    say('Finished cleanly.'),
  ];
  await session.prompt('Write work() in app.js.');
  expect(runtime.requests).toHaveLength(4);
  expect(runtime.requests[0]!.systemPrompt).not.toContain(leanPrompt(24576));
  expect(session.sessionManager.getBranch().filter(e => e.type === 'custom_message' && e.customType === 'warp-gate')).toHaveLength(1);
  expect(await readFile(path.join(directory, 'app.js'), 'utf8')).toContain('return 42');
  expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Finished cleanly.' }] });
}, { enabled: false }, 24576), 30_000);

it('preserves read-only file outlines and latest failing command output across checkpoints during bug diagnosis', () => tinySession(async (session, runtime, directory) => {
  const code = ['const RATE = 2;', ...Array.from({ length: 140 }, (_, i) => `function helper${i}(x) {\n  return x + ${i}; // helper ${i} padding for window pressure\n}`)].join('\n') + '\n';
  await writeFile(path.join(directory, 'calc.js'), code);
  runtime.replies = [
    call('b1', 'bash', { command: 'node -e "console.error(\'FAIL calc.js:1 expected 3\'); process.exit(1)"' }),
    call('r1', 'read', { path: 'calc.js', offset: 1, limit: 60 }),
    call('r2', 'read', { path: 'calc.js', offset: 40, limit: 60 }),
    call('r3', 'read', { path: 'calc.js', offset: 80, limit: 60 }),
    call('r4', 'read', { path: 'calc.js', offset: 120, limit: 60 }),
    call('r5', 'read', { path: 'calc.js', offset: 160, limit: 60 }),
    say('Found the bug.'),
  ];
  await session.prompt('Diagnose the failing test in calc.js.');
  const checkpointed = runtime.requests.find(req => text(req.messages[0]).includes('## Steps so far'));
  expect(checkpointed).toBeDefined();
  const cp = text(checkpointed!.messages[0]);
  expect(cp).toContain('calc.js (');
  expect(cp).toContain('read-only)');
  expect(cp).toContain('FAIL calc.js:1 expected 3');
  expect(cp).toContain('Already read since last change: calc.js');
}, { enabled: false }, 6144, ['read', 'write', 'edit', 'bash']), 30_000);
