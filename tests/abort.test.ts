import { afterEach, expect, it, vi } from 'vitest';
import { createWarpProvider } from '../src/provider/provider.js';
import type { WarpRuntime, WarpResult } from '../src/runtime/types.js';
import { FakeRuntime } from './fake-runtime.js';
import { context, model } from './fixtures.js';
import { collect } from './collect.js';

afterEach(() => vi.useRealTimers());

it('aborts before starting native generation', async () => {
  const runtime = new FakeRuntime();
  const { provider } = createWarpProvider(runtime, model);
  const result = await provider.streamSimple(provider.getModels()[0]!, context, { signal: AbortSignal.abort() }).result();
  expect(result.stopReason).toBe('aborted');
  expect(runtime.requests).toHaveLength(0);
});

it('propagates cancellation during loading/streaming, then permits another request', async () => {
  vi.useFakeTimers();
  const runtime = new FakeRuntime([{ type: 'text', delta: 'partial' }, { type: 'delay', ms: 1000 }]);
  const { provider } = createWarpProvider(runtime, model);
  const controller = new AbortController();
  const run = collect(provider.streamSimple(provider.getModels()[0]!, context, { signal: controller.signal }));
  await vi.advanceTimersByTimeAsync(1);
  controller.abort();
  const { events, result } = await run;
  expect(runtime.signals[0]?.aborted).toBe(true);
  expect(result.stopReason).toBe('aborted');
  expect(result.content).toEqual([{ type: 'text', text: 'partial' }]);
  expect(events.at(-1)?.type).toBe('error');
  runtime.steps = [];
  expect((await provider.streamSimple(provider.getModels()[0]!, context).result()).stopReason).toBe('stop');
});

it('closes on abort even if native code does not settle, suppresses late events and retains the lease', async () => {
  vi.useFakeTimers();
  let finish!: (result: WarpResult) => void;
  let onEvent!: Parameters<WarpRuntime['generate']>[1]['onEvent'];
  const runtime: WarpRuntime = {
    capabilities: model.capabilities, identity: { engine: 'test', backend: 'fake' },
    generate(_request, options) { onEvent = options.onEvent; return new Promise(resolve => { finish = resolve; }); },
    async dispose() {},
  };
  const { provider } = createWarpProvider(runtime, model);
  const piModel = provider.getModels()[0]!;
  const controller = new AbortController();
  const stream = provider.streamSimple(piModel, context, { signal: controller.signal });
  await Promise.resolve();
  controller.abort();
  const { result, events } = await collect(stream);
  onEvent({ type: 'text', delta: 'late' });
  expect(result.content).toEqual([]);
  expect(events.filter(event => event.type === 'error')).toHaveLength(1);
  const waiting = provider.streamSimple(piModel, context).result();
  await vi.advanceTimersByTimeAsync(5001);
  expect((await waiting).errorMessage).toContain('already running');
  finish({ stopReason: 'stop' });
  await Promise.resolve();
});

it('rejects concurrent calls and disposes the session idempotently', async () => {
  vi.useFakeTimers();
  const runtime = new FakeRuntime([{ type: 'delay', ms: 1000 }]);
  const dispose = vi.spyOn(runtime, 'dispose');
  const integration = createWarpProvider(runtime, model);
  const piModel = integration.provider.getModels()[0]!;
  const first = integration.provider.streamSimple(piModel, context);
  await vi.advanceTimersByTimeAsync(1);
  expect((await integration.provider.streamSimple(piModel, context).result()).errorMessage).toContain('already running');
  await integration.dispose();
  await integration.dispose();
  expect((await first.result()).stopReason).toBe('aborted');
  expect(dispose).toHaveBeenCalledTimes(1);
  expect((await integration.provider.streamSimple(piModel, context).result()).errorMessage).toContain('disposed');
});
