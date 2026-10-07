import { expect, it, vi } from 'vitest';
import { compact } from '@earendil-works/pi-coding-agent';
import type { ExtensionContext, SessionBeforeCompactEvent } from '@earendil-works/pi-coding-agent';
import { preparationForModel, registerWarpCompaction } from '../src/provider/compaction.js';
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

function harness(runtime = new FakeRuntime([{ type: 'text', delta: 'Complete checkpoint.' }]), switchable = true) {
  const configured = { ...model, capabilities: { ...model.capabilities, thinkingSwitchable: switchable } };
  const integration = createWarpProvider(runtime, configured);
  const piModel = integration.provider.getModels()[0]!;
  type Handler = (event: SessionBeforeCompactEvent, ctx: ExtensionContext) => Promise<{ compaction?: Awaited<ReturnType<typeof compact>>; cancel?: boolean } | void>;
  const handlers = new Map<string, Handler>();
  registerWarpCompaction({ on: ((name: string, handler: Handler) => handlers.set(name, handler)) } as never, configured, integration);
  const abort = vi.fn(), notify = vi.fn();
  const ctx = { model: piModel, thinkingLevel: 'high', abort, ui: { notify } } as unknown as ExtensionContext;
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

it.each(['length', 'empty', 'error', 'tool'] as const)('stops after %s failure, gates normal generation, and allows manual recovery', async failure => {
  const runtime = new FakeRuntime(failure === 'error' ? [{ type: 'error', message: 'native failed' }] : failure === 'tool'
    ? [{ type: 'tool-call', id: 'call', name: 'read', arguments: { path: 'x' } }]
    : [{ type: 'text', delta: failure === 'empty' ? '' : 'Partial checkpoint' }],
  { stopReason: failure === 'length' ? 'length' : failure === 'tool' ? 'toolUse' : 'stop' });
  const h = harness(runtime);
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
