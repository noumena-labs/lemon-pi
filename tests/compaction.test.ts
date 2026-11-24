import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { compact } from '@earendil-works/pi-coding-agent';
import type { ExtensionContext, SessionBeforeCompactEvent } from '@earendil-works/pi-coding-agent';
import { checkpointChars, fitCheckpoint, preparationForModel, registerWarpCompaction } from '../src/provider/compaction.js';
import { createWarpProvider } from '../src/provider/provider.js';
import { tinyCheckpoint } from '../src/provider/tiny-compaction.js';
import { FakeRuntime } from './fake-runtime.js';
import { context, model as fixtureModel } from './fixtures.js';

const model = { ...fixtureModel, contextWindow: 19456, capabilities: { tools: true, thinking: true, thinkingSwitchable: true } };
const preparation = (): Parameters<typeof compact>[0] => ({
  firstKeptEntryId: 'kept', tokensBefore: 11032, isSplitTurn: false,
  messagesToSummarize: [{ role: 'user', content: 'Audit the source files. Preserve the pending findings.', timestamp: 1 }],
  turnPrefixMessages: [], previousSummary: 'Previously read old.ts.',
  fileOps: { read: new Set(['new.ts']), written: new Set(), edited: new Set() },
  settings: { enabled: true, reserveTokens: 8960, keepRecentTokens: 4864 },
});

function harness(runtime = new FakeRuntime([{ type: 'text', delta: 'Complete checkpoint.' }]), switchable = true, base: typeof model = model) {
  const configured = { ...base, capabilities: { ...base.capabilities, thinkingSwitchable: switchable } };
  const integration = createWarpProvider(runtime, configured);
  const piModel = integration.provider.getModels()[0]!;
  type Handler = (event: SessionBeforeCompactEvent, ctx: ExtensionContext) => Promise<{ compaction?: Awaited<ReturnType<typeof compact>>; cancel?: boolean } | void>;
  const handlers = new Map<string, Handler>();
  registerWarpCompaction({ on: ((name: string, handler: Handler) => handlers.set(name, handler)), getActiveTools: () => [], getAllTools: () => [] } as never, configured, integration);
  const abort = vi.fn(), notify = vi.fn();
  const ctx = { model: piModel, thinkingLevel: 'high', abort, ui: { notify }, getSystemPrompt: () => 'x'.repeat(1000) } as unknown as ExtensionContext;
  const event: SessionBeforeCompactEvent = { type: 'session_before_compact', preparation: preparation(), branchEntries: [], reason: 'threshold', willRetry: false, signal: new AbortController().signal };
  return { runtime, integration, piModel, event, ctx, abort, notify,
    run: () => handlers.get('session_before_compact')!(event, ctx),
    saved: () => handlers.get('session_compact')!(event, ctx),
    start: () => handlers.get('session_start')!(event, ctx),
    normal: () => integration.provider.streamSimple(piModel, context, { reasoning: 'high' }).result(),
  };
}

it('leaves prompt headroom when compacting after a switch to a small context', () => {
  const h = harness();
  h.event.preparation.settings = { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 };
  expect(preparationForModel(h.event, { ...model, contextWindow: 4096 }).settings)
    .toMatchObject({ reserveTokens: 2560, keepRecentTokens: 512 });
});

it.each(['manual', 'threshold', 'overflow'] as const)('uses stock Pi %s compaction with summary-only thinking disabled and preserves boundary and metadata', async reason => {
  const h = harness();
  h.event.reason = reason;
  h.event.branchEntries = [{ type: 'compaction', id: 'previous', parentId: null, timestamp: new Date().toISOString(), firstKeptEntryId: 'old', tokensBefore: 9000,
    summary: 'Old checkpoint', fromHook: true, details: { readFiles: ['old.ts'], modifiedFiles: ['changed.ts'] } }];
  const result = await h.run();
  expect(result?.compaction).toMatchObject({ firstKeptEntryId: 'kept', tokensBefore: 11032, details: { readFiles: ['new.ts', 'old.ts'], modifiedFiles: ['changed.ts'] } });
  // Pi bounds a summary by its reserve; a normal turn is bounded by the window alone.
  expect(h.runtime.requests[0]).toMatchObject({ maxTokens: 7168, thinking: undefined, tools: [] });
  expect(h.runtime.requests[0]?.systemPrompt).toContain('4000 characters');
  await h.saved();
  await h.normal();
  expect(h.runtime.requests[1]).toMatchObject({ thinking: 'high', maxTokens: undefined });
  expect(h.event.preparation.fileOps.read.has('old.ts')).toBe(false);
});

it('leaves mandatory thinking at its native policy', async () => {
  const h = harness(undefined, false);
  await h.run();
  expect(h.runtime.requests[0]?.thinking).toBe('high');
});

it('retries a token-cap stop once and accepts a complete retry beyond the shorter target', async () => {
  const checkpoint = 'Verified finding. '.repeat(180);
  const runtime = new FakeRuntime();
  const generate = runtime.generate.bind(runtime);
  runtime.generate = async (request, options) => {
    const first = runtime.requests.length === 0;
    runtime.steps = [{ type: 'text', delta: first ? 'Partial checkpoint' : checkpoint }];
    runtime.result = { stopReason: first ? 'length' : 'stop' };
    return generate(request, options);
  };
  const h = harness(runtime);
  expect(checkpoint.length).toBeGreaterThan(2000);
  expect((await h.run())?.compaction?.summary).toContain(checkpoint);
  expect(runtime.requests).toHaveLength(2);
  expect(runtime.requests[1]?.systemPrompt).toContain('2000 characters');
  expect(runtime.requests.map(r => r.maxTokens)).toEqual([7168, 7168]);
  expect(h.abort).not.toHaveBeenCalled();
});

it('rewrites rather than extends the previous checkpoint when an update reaches the token cap', async () => {
  const runtime = new FakeRuntime();
  const generate = runtime.generate.bind(runtime);
  runtime.generate = async (request, options) => {
    const first = runtime.requests.length === 0;
    runtime.steps = [{ type: 'text', delta: first ? 'Partial checkpoint' : 'Consolidated checkpoint.' }];
    runtime.result = { stopReason: first ? 'length' : 'stop' };
    return generate(request, options);
  };
  const h = harness(runtime);
  expect((await h.run())?.compaction?.summary).toContain('Consolidated checkpoint.');
  const [update, rewrite] = runtime.requests.map(request => JSON.stringify(request.messages));
  expect(update).toContain('<previous-summary>');
  expect(update).toContain('PRESERVE all existing information');
  // The retry still summarises the previous checkpoint and the new messages, as history to condense.
  expect(rewrite).not.toContain('<previous-summary>');
  expect(rewrite).not.toContain('PRESERVE all existing information');
  expect(rewrite).toContain('Previously read old.ts.');
  expect(rewrite).toContain('Audit the source files.');
});

it('trims a small window\'s checkpoint to an eighth of the window, oldest completed items and decisions first', () => {
  const items = (name: string, n: number) => Array.from({ length: n }, (_, i) => `- ${name} ${String(i + 1).padStart(2, '0')}: ${'detail '.repeat(13)}`);
  const checkpoint = ['## Goal', 'Build breakout.html in parts.', '', '## Constraints & Preferences', ...items('constraint', 4), '', '## Progress', '### Done', ...items('done', 12),
    '', '### In Progress', '- [ ] Part 3: update loop.', '', '### Blocked', '- None.', '', '## Key Decisions', ...items('decision', 8), '', '## Next Steps', '1. Replace //__PART3__ with Part 3.', '',
    '## Critical Context', ...items('fact', 9), '- fact 10: markers', '  - //__PART3__ ends the file'].join('\n');
  const fitted = fitCheckpoint(checkpoint, checkpointChars(6144), 6144);
  expect(fitted.length).toBeLessThanOrEqual(checkpointChars(6144));
  // The newest completed item stays; the oldest decisions go next; the rest is whole.
  expect(fitted).toContain('### Done\n- [… 11 items cut to fit the 6,144-token window]\n- done 12');
  expect(fitted).toMatch(/## Key Decisions\n- \[… \d items cut to fit the 6,144-token window\]\n/);
  expect(fitted).toContain('- decision 08');
  expect(fitted).not.toContain('- decision 01');
  for (const kept of ['## Goal\nBuild breakout.html in parts.', '### In Progress\n- [ ] Part 3: update loop.', '### Blocked\n- None.', '## Next Steps\n1. Replace //__PART3__ with Part 3.', '- constraint 04', '- fact 10: markers\n  - //__PART3__ ends the file'])
    expect(fitted).toContain(kept);
  // A checkpoint within its share, or not in Pi's format, is left as it is.
  expect(fitCheckpoint(checkpoint, checkpoint.length, 6144)).toBe(checkpoint);
  expect(fitCheckpoint('x'.repeat(5000), 2304, 6144)).toBe('x'.repeat(5000));
  // Past the decisions, the last facts go, then the last constraints, keeping a few of each.
  const tight = fitCheckpoint(checkpoint, 1200, 6144);
  expect(tight).not.toContain('decision');
  expect(tight).toContain('- fact 04');
  expect(tight).not.toContain('- fact 10');
  expect(tight).toContain('### In Progress\n- [ ] Part 3: update loop.');
});

it('trims a small window\'s summary before Pi saves it', async () => {
  const long = ['## Goal', 'Build it.', '## Progress', '### Done', ...Array.from({ length: 600 }, (_, i) => `- [x] Step ${i}.`), '### In Progress', '- [ ] Next part.'].join('\n');
  const h = harness(new FakeRuntime([{ type: 'text', delta: long }]));
  const summary = (await h.run())?.compaction?.summary ?? '';
  expect(long.length).toBeGreaterThan(checkpointChars(model.contextWindow));
  expect(summary).toContain('- [x] Step 599.');
  expect(summary).not.toContain('- [x] Step 0.');
  expect(summary).toContain('### In Progress\n- [ ] Next part.');
  expect(h.runtime.requests[0]?.systemPrompt).toContain('list only the latest 3 items under Done');
  // A large window keeps the whole summary.
  const large = harness(new FakeRuntime([{ type: 'text', delta: long }]), true, { ...model, contextWindow: 65536 });
  expect((await large.run())?.compaction?.summary).toContain('- [x] Step 0.');
  expect(large.runtime.requests[0]?.systemPrompt).not.toContain('latest 3 items');
});

it('states what a small window\'s written files hold on disk in the checkpoint, within its share', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-state-'));
  await writeFile(join(cwd, 'game.js'), 'function draw() { burst(); }\nfunction update(dt) { /* STUB: move the balls */ }\n');
  const long = ['## Goal', 'Build it.', '## Progress', '### Done', ...Array.from({ length: 600 }, (_, i) => `- [x] Step ${i}.`), '### In Progress', '- [ ] Part 2.'].join('\n');
  const h = harness(new FakeRuntime([{ type: 'text', delta: long }]));
  (h.ctx as { cwd: string }).cwd = cwd;
  // The write is in the history Pi keeps, which its file lists leave out.
  h.event.branchEntries = [{ type: 'message', id: 'write', parentId: null, timestamp: new Date().toISOString(),
    message: { role: 'assistant', content: [{ type: 'toolCall', id: 'call-1', name: 'write', arguments: { path: 'game.js', content: '…' } }] } } as never];
  const summary = (await h.run())?.compaction?.summary ?? '';
  expect(summary.slice(summary.indexOf('\n\n## File State'))).toBe('\n\n## File State\n[Warp file view, read from disk now]\ngame.js (3 lines): syntax OK\nfunctions: draw() 1 · update(dt) 2\n'
    + 'stubs, exactly as on disk (each line is the whole oldText of an edit):\nfunction update(dt) { /* STUB: move the balls */ }\nproblems: calls functions it never declares: burst');
  // The summary gives up the room the file state takes; Pi's file lists come on top.
  const prose = summary.slice(0, summary.indexOf('\n\n<read-files>'));
  const state = summary.slice(summary.indexOf('\n\n## File State'));
  expect(prose.length + state.length).toBeLessThanOrEqual(checkpointChars(model.contextWindow));
  expect(h.runtime.requests[0]?.systemPrompt).toContain('Under In Progress, list the functions of each file still to write or fill.');
  // A large window states nothing.
  const large = harness(new FakeRuntime([{ type: 'text', delta: 'Checkpoint.' }]), true, { ...model, contextWindow: 65536 });
  (large.ctx as { cwd: string }).cwd = cwd;
  large.event.preparation.fileOps.written.add('game.js');
  expect((await large.run())?.compaction?.summary).not.toContain('File State');
});

it('keeps a small window\'s cut-off checkpoint to its last complete line when the shorter retry is cut off too', async () => {
  const checkpoint = '## Goal\nBuild breakout.html.\n\n## Next Steps\n1. Write part 7.\n- `slow` is a seconds timer; `freeze';
  const runtime = new FakeRuntime([{ type: 'text', delta: checkpoint }], { stopReason: 'length' });
  const h = harness(runtime);
  const summary = (await h.run())?.compaction?.summary;
  expect(runtime.requests).toHaveLength(2);
  expect(summary).toContain('## Goal\nBuild breakout.html.\n\n## Next Steps\n1. Write part 7.\n\n[… the rest of this checkpoint was cut off at its output limit]');
  expect(summary).not.toContain('`freeze');
  expect(h.abort).not.toHaveBeenCalled();
  expect(h.notify).not.toHaveBeenCalled();
  // A cut-off attempt with no complete line still fails.
  runtime.steps = [{ type: 'text', delta: 'Partial checkpoint' }];
  expect(await harness(runtime).run()).toEqual({ cancel: true });
});

it.each(['length', 'empty', 'error', 'tool'] as const)('stops after %s failure, gates normal generation, and allows manual recovery', async failure => {
  const runtime = new FakeRuntime(failure === 'error' ? [{ type: 'error', message: 'native failed' }] : failure === 'tool'
    ? [{ type: 'tool-call', id: 'call', name: 'read', arguments: { path: 'x' } }]
    : [{ type: 'text', delta: failure === 'empty' ? '' : 'Partial checkpoint' }],
  { stopReason: failure === 'length' ? 'length' : failure === 'tool' ? 'toolUse' : 'stop' });
  // A small window keeps a cut-off checkpoint instead; a large one fails as Pi would.
  const h = harness(runtime, true, failure === 'length' ? { ...model, contextWindow: 65536 } : model);
  expect(await h.run()).toEqual({ cancel: true });
  const attempts = failure === 'length' ? 2 : 1;
  expect(runtime.requests).toHaveLength(attempts);
  expect(h.abort).toHaveBeenCalledOnce();
  expect((await h.normal()).errorMessage).toContain('Run /compact');
  expect(runtime.requests).toHaveLength(attempts);
  runtime.steps = [{ type: 'text', delta: 'Recovered.' }]; runtime.result = { stopReason: 'stop' };
  h.event.reason = 'manual';
  expect((await h.run())?.compaction?.summary).toContain('Recovered.');
  // Returning a proposed checkpoint does not unlock generation until Pi saves it.
  expect((await h.normal()).stopReason).toBe('error');
  await h.saved();
  expect((await h.normal()).stopReason).toBe('stop');
});

it('cancels without retry or warning and clears the gate on session replacement', async () => {
  const h = harness();
  h.event.signal = AbortSignal.abort();
  expect(await h.run()).toEqual({ cancel: true });
  expect(h.runtime.requests).toHaveLength(0);
  expect(h.notify).not.toHaveBeenCalled();
  expect((await h.normal()).stopReason).toBe('error');
  await h.start();
  expect((await h.normal()).stopReason).toBe('stop');
});

it.each([false, true])('accepts complete prose beyond the target without truncation or retry (split=%s)', async split => {
  const checkpoint = 'Verified finding. '.repeat(250);
  const h = harness(new FakeRuntime([{ type: 'text', delta: checkpoint }]));
  h.event.preparation.isSplitTurn = split;
  if (split) h.event.preparation.turnPrefixMessages = [{ role: 'user', content: 'More work.', timestamp: 2 }];
  expect(checkpoint.length).toBeGreaterThan(4000);
  const summary = (await h.run())?.compaction?.summary;
  expect(summary?.split(checkpoint)).toHaveLength(split ? 3 : 2);
  expect(h.runtime.requests).toHaveLength(split ? 2 : 1);
  expect(h.abort).not.toHaveBeenCalled();
  expect(h.notify).not.toHaveBeenCalled();
  await h.saved();
  expect((await h.normal()).stopReason).toBe('stop');
});

it('divides the prose target across history and turn prefix, applying instructions to both', async () => {
  const h = harness();
  h.event.preparation.isSplitTurn = true;
  h.event.preparation.turnPrefixMessages = [{ role: 'user', content: 'More work.', timestamp: 2 }];
  expect((await h.run())?.compaction?.summary).toContain('Turn Context');
  expect(h.runtime.requests).toHaveLength(2);
  expect(h.runtime.requests.every(r => r.systemPrompt?.includes('2000 characters'))).toBe(true);
  expect(h.runtime.requests.map(r => r.maxTokens)).toEqual([7168, 4480]);
});

it('leaves other active models to their own compaction policy', async () => {
  const h = harness();
  h.ctx.model = { ...h.piModel, provider: 'other' };
  expect(await h.run()).toBeUndefined();
  expect(h.runtime.requests).toHaveLength(0);
});

it('cancels during generation without saving a partial checkpoint or retrying', async () => {
  const runtime = new FakeRuntime([{ type: 'delay', ms: 1000 }, { type: 'text', delta: 'Too late.' }]);
  const h = harness(runtime);
  const controller = new AbortController();
  h.event.signal = controller.signal;
  const result = h.run();
  await new Promise(resolve => setTimeout(resolve, 10));
  controller.abort();
  expect(await result).toEqual({ cancel: true });
  expect(runtime.requests).toHaveLength(1);
  expect(h.notify).not.toHaveBeenCalled();
});

it('summary and normal requests share the native generation lease', async () => {
  const h = harness(new FakeRuntime([{ type: 'delay', ms: 30 }, { type: 'text', delta: 'Summary.' }]));
  const summary = h.run();
  expect((await h.normal()).errorMessage).toContain('already running');
  expect((await summary)?.compaction).toBeDefined();
  expect(h.runtime.requests).toHaveLength(1);
});

describe('a tiny window', () => {
  const tiny = { ...model, contextWindow: 6144 };
  const entry = (id: string, message: unknown) => ({ type: 'message', id, parentId: null, timestamp: new Date().toISOString(), message }) as never;
  const write = { role: 'assistant', content: [{ type: 'thinking', thinking: 'Plan the paddle and the bricks.' }, { type: 'text', text: 'Writing it.' },
    { type: 'toolCall', id: 'call-1', name: 'write', arguments: { path: 'game.js', content: 'function draw() {\n  burst();\n}' } }], timestamp: 2 };
  const setUp = async (runtime: FakeRuntime) => {
    const cwd = await mkdtemp(join(tmpdir(), 'warp-tiny-'));
    await writeFile(join(cwd, 'game.js'), 'function draw() { burst(); }\nfunction update(dt) { /* STUB: move the balls */ }\ndraw(); update(0);\n');
    const h = harness(runtime, true, tiny);
    (h.ctx as { cwd: string }).cwd = cwd;
    h.event.reason = 'overflow';
    h.event.preparation.messagesToSummarize = [
      { role: 'user', content: 'Build breakout in game.js.', timestamp: 1 }, write as never,
      { role: 'toolResult', toolCallId: 'call-1', toolName: 'write', content: [{ type: 'text', text: 'Successfully wrote to game.js' }], isError: false, timestamp: 3 },
      { role: 'assistant', content: [{ type: 'toolCall', id: 'call-2', name: 'edit', arguments: { path: 'game.js', edits: [{ oldText: 'draw()', newText: 'paint()' }] } }], timestamp: 4 } as never,
      { role: 'toolResult', toolCallId: 'call-2', toolName: 'edit', content: [{ type: 'text', text: 'Could not find edits[0] in game.js.' }], isError: true, timestamp: 5 }];
    h.event.branchEntries = [{ type: 'compaction', id: 'checkpoint', parentId: null, timestamp: new Date().toISOString(), summary: 'Earlier.', firstKeptEntryId: 'first', tokensBefore: 5000,
      details: { requests: ['Make a game.'], steps: ['read notes.md'] } } as never, entry('write', write)];
    return h;
  };

  it('summarizes the culled history in a few lines and writes the rest of its checkpoint from what it knows', async () => {
    const h = await setUp(new FakeRuntime([{ type: 'text', delta: 'Goal: breakout in game.js. Next: fill update.' }]));
    const result = (await h.run())?.compaction as { summary: string; firstKeptEntryId: string; details: Record<string, unknown> };
    // One short request: the culled history, the previous checkpoint and the file view, with no reasoning and no code.
    expect(h.runtime.requests).toHaveLength(1);
    const request = h.runtime.requests[0]!;
    expect(request.maxTokens).toBe(256);
    expect(request.systemPrompt).toContain('memory of a coding agent');
    const asked = JSON.stringify(request.messages);
    expect(asked).toContain('<previous-checkpoint>\\nPreviously read old.ts.');
    expect(asked).toContain('[Warp: 3 lines written; on disk and in the file view]');
    expect(asked).toContain('[Warp file view, read from disk now]');
    expect(asked).not.toContain('Plan the paddle'); expect(asked).not.toContain('burst();\\n}');
    expect(result.summary).toBe(['## Requests', '- Make a game.', '- Build breakout in game.js.', '## Summary', 'Goal: breakout in game.js. Next: fill update.',
      '## Steps', '- read notes.md', '- write game.js: 3 lines', '- edit game.js: replaced "draw()" (1 line now) → failed: Could not find edits[0] in game.js.',
      '## Files', '- game.js: 4 lines; 1 stub left; 1 problem'].join('\n'));
    expect(result.firstKeptEntryId).toBe('kept');
    expect(result.details).toMatchObject({ requests: ['Make a game.', 'Build breakout in game.js.'], modifiedFiles: ['game.js'] });
  });

  it('writes its checkpoint without a summary when the summary fails, so the task goes on', async () => {
    const h = await setUp(new FakeRuntime([{ type: 'error', message: 'native failed' }]));
    const result = await h.run();
    expect(result?.compaction?.summary).toMatch(/^## Requests\n- Make a game\.\n- Build breakout in game\.js\.\n## Steps\n/);
    expect(h.notify).not.toHaveBeenCalled(); expect(h.abort).not.toHaveBeenCalled();
    expect(h.integration.isCompactionBlocked()).toBe(false);
  });

  it('skips a threshold checkpoint until the request is full: no room for a result beside the listed history and the reply', async () => {
    const h = await setUp(new FakeRuntime([{ type: 'text', delta: 'Goal: breakout.' }]));
    h.event.reason = 'threshold';
    const read = (id: string) => [{ role: 'assistant', content: [{ type: 'toolCall', id, name: 'read', arguments: { path: 'game.js' } }], timestamp: 0 },
      { role: 'toolResult', toolCallId: id, toolName: 'read', content: [{ type: 'text', text: 'x'.repeat(4000) }], isError: false, timestamp: 0 }];
    let messages: unknown[] = [{ role: 'user', content: 'Build breakout.', timestamp: 0 }, ...read('a'), ...read('b')];
    (h.ctx as { sessionManager: unknown }).sessionManager = { buildSessionProjection: () => ({ messages }) };
    // Large results are shown only as room allows, so they do not count.
    expect(await h.run()).toEqual({ cancel: true });
    expect(h.runtime.requests).toHaveLength(0);
    // The user's own messages do count: past about 11,000 characters beside the prompt and the view, it is full.
    messages = [...messages, ...Array.from({ length: 12 }, () => ({ role: 'user', content: 'Change it. '.repeat(70), timestamp: 0 }))];
    expect(await h.run()).toEqual({ cancel: true });
    messages = [...messages, ...Array.from({ length: 3 }, () => ({ role: 'user', content: 'Change it. '.repeat(80), timestamp: 0 }))];
    expect((await h.run())?.compaction?.summary).toContain('## Summary\nGoal: breakout.');
  });

  it('keeps its checkpoint to an eighth of the window: later requests and older steps give way first', () => {
    const many = { requests: ['Build breakout.', ...Array.from({ length: 10 }, (_, i) => `Change ${i}: ${'make it brighter '.repeat(20)}`)],
      summary: 'Goal: breakout.', steps: Array.from({ length: 40 }, (_, i) => `edit game.js step ${i} ${'x'.repeat(150)}`), files: ['game.js: 300 lines; 0 stubs left; no problems found'] };
    const checkpoint = tinyCheckpoint(many, 2304);
    expect(checkpoint.length).toBeLessThanOrEqual(2304);
    expect(checkpoint).toMatch(/- Build breakout\.\n- \(\d more requests\)\n- Change \d:/);
    expect(checkpoint).toContain('- Change 9:');
    expect(checkpoint).toContain('## Summary\nGoal: breakout.');
    expect(checkpoint).toMatch(/- \(\d+ earlier\)\n- edit game\.js step \d+/);
    expect(checkpoint).toContain('step 39');
    expect(checkpoint.endsWith('## Files\n- game.js: 300 lines; 0 stubs left; no problems found')).toBe(true);
  });
});
