import { expect, it, vi } from 'vitest';
import { compact } from '@earendil-works/pi-coding-agent';
import type { ExtensionContext, SessionBeforeCompactEvent } from '@earendil-works/pi-coding-agent';
import { checkpointChars, fitCheckpoint, preparationForModel, registerWarpCompaction } from '../src/provider/compaction.js';
import { createWarpProvider } from '../src/provider/provider.js';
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
  registerWarpCompaction({ on: ((name: string, handler: Handler) => handlers.set(name, handler)) } as never, configured, integration);
  const abort = vi.fn(), notify = vi.fn(), setStatus = vi.fn();
  const ctx = { model: piModel, thinkingLevel: 'high', abort, ui: { notify, setStatus } } as unknown as ExtensionContext;
  const event: SessionBeforeCompactEvent = { type: 'session_before_compact', preparation: preparation(), branchEntries: [], reason: 'threshold', willRetry: false, signal: new AbortController().signal };
  return { runtime, integration, piModel, event, ctx, abort, notify, setStatus,
    run: () => handlers.get('session_before_compact')!(event, ctx),
    saved: () => handlers.get('session_compact')!(event, ctx),
    start: () => handlers.get('session_start')!(event, ctx),
    settled: () => handlers.get('agent_settled')!(event, ctx),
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
  expect(checkpointChars(6144)).toBe(2304);
  const fitted = fitCheckpoint(checkpoint, 2304, 6144);
  expect(fitted.length).toBeLessThanOrEqual(2304);
  // The newest two completed items stay; the oldest decisions go next; the rest is whole.
  expect(fitted).toContain('### Done\n- [… 10 items cut to fit the 6,144-token window]\n- done 11');
  expect(fitted).toContain('- done 12');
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

/** Pi's overflow recovery after one reply used up the window: the reply is dropped and the request is the turn prefix. */
function exhausted(h: ReturnType<typeof harness>, contextWindow: number, reason: SessionBeforeCompactEvent['reason'] = 'overflow') {
  const thinking = 'HEAD plan.\n' + 'Reasoning about the bricks.\n'.repeat(1500) + 'TAIL paddle code.';
  const usage = { input: 1912, output: contextWindow - 1912, cacheRead: 0, cacheWrite: 0, totalTokens: contextWindow, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
  const at = { parentId: null, timestamp: new Date().toISOString() };
  const request = { role: 'user' as const, content: 'Build a breakout game.', timestamp: 1 };
  h.event.reason = reason;
  h.event.willRetry = reason === 'overflow';
  h.event.branchEntries = [
    { type: 'message', id: 'request', ...at, message: request },
    { type: 'message', id: 'attempt', ...at, message: { role: 'assistant', api: 'warp-local', provider: 'warp', model: h.piModel.id, stopReason: 'length', timestamp: 2, usage, content: [{ type: 'thinking', thinking }] } },
    { type: 'context_edit', id: 'edit', ...at, targetId: 'attempt', replacement: null },
  ];
  h.event.preparation = { ...h.event.preparation, firstKeptEntryId: 'attempt', isSplitTurn: true, previousSummary: undefined,
    messagesToSummarize: [], turnPrefixMessages: [request], fileOps: { read: new Set(), written: new Set(), edited: new Set() } };
}
const small = { ...model, contextWindow: 6144 };

it('carries the work of a reply that used up a small window into the checkpoint and retries with less reasoning', async () => {
  const h = harness(undefined, true, small);
  exhausted(h, small.contextWindow);
  const result = await h.run();
  expect(result?.compaction).toMatchObject({ firstKeptEntryId: 'attempt' });
  expect(h.runtime.requests).toHaveLength(1);
  const summary = h.runtime.requests[0]!;
  const input = JSON.stringify(summary.messages);
  expect(input).toContain('Build a breakout game.');
  expect(input).toContain('TAIL paddle code.');
  expect(input).not.toContain('HEAD plan.');
  // The summary request fits the window with room for its response.
  expect(input.length).toBeLessThanOrEqual((small.contextWindow - 1536) * 3);
  expect(summary.systemPrompt).toContain('Quote the latest user request verbatim');
  expect(h.notify).toHaveBeenCalledWith(expect.stringContaining('continues without reasoning instead of at high'), 'info');
  expect(h.setStatus).toHaveBeenCalledWith('warp-reasoning', 'Warp · reasoning off to fit the window');
  await h.saved();
  await h.normal();
  expect(h.runtime.requests[1]?.thinking).toBeUndefined();
  // Once Pi settles the prompt, the model reasons at its own level again.
  await h.settled();
  expect(h.setStatus).toHaveBeenLastCalledWith('warp-reasoning', undefined);
  await h.normal();
  expect(h.runtime.requests[2]?.thinking).toBe('high');
});

it('carries the work forward without a notice when reasoning cannot go lower', async () => {
  const h = harness(undefined, false, small);
  exhausted(h, small.contextWindow);
  await h.run();
  expect(JSON.stringify(h.runtime.requests[0]!.messages)).toContain('TAIL paddle code.');
  expect(h.notify).not.toHaveBeenCalled();
  await h.saved();
  await h.normal();
  expect(h.runtime.requests[1]?.thinking).toBe('high');
});

it.each([
  ['a large window', { ...model, contextWindow: 65536 }, 'overflow'],
  ['threshold compaction', small, 'threshold'],
] as const)('leaves %s to stock recovery', async (_name, base, reason) => {
  const h = harness(undefined, true, base);
  exhausted(h, base.contextWindow, reason);
  const result = await h.run();
  expect(result?.compaction).toMatchObject({ firstKeptEntryId: 'attempt' });
  expect(h.runtime.requests.map(request => JSON.stringify(request.messages)).join()).not.toContain('paddle code');
  expect(h.runtime.requests[0]?.systemPrompt).not.toContain('Quote the latest user request verbatim');
  expect(h.notify).not.toHaveBeenCalled();
  await h.saved();
  await h.normal();
  expect(h.runtime.requests.at(-1)?.thinking).toBe('high');
});
