import { it, expect } from 'vitest';
import { WarpRuntimeCoordinator } from '../src/runtime/coordinator.js';
import type { WarpConfiguration } from '../src/provider/models.js';
import { createWarpProvider } from '../src/provider/provider.js';
import { FakeRuntime } from './fake-runtime.js';
import { model, context, rawContext, transcript } from './fixtures.js';

function configuration(id: string, tools = true): WarpConfiguration {
  return { artifactPath: id + '.uma', backend: 'cuda', model: { ...model, id, revision: id + '-revision', capabilities: { tools, thinking: false } },
    metadata: { modelRevision: id + '-revision', artifactIdentity: id + '-build', family: id, backend: 'cuda', maximumContext: model.contextWindow, weightBytes: 100, tools, thinking: false, continues: false, tuningDomains: {} } };
}
it('loads lazily, releases before switching or fitting, and routes model-specific capabilities', async () => {
  const configurations = [configuration('one'), configuration('two', false)], log: string[] = [];
  const runtime = new WarpRuntimeCoordinator(configurations, config => {
    log.push('load ' + config.model.id);
    const fake = new FakeRuntime([{ type: 'text', delta: config.model.id }]);
    fake.dispose = async () => { log.push('dispose ' + config.model.id); };
    return fake;
  });
  const integration = createWarpProvider(runtime, () => configurations.map(config => config.model));
  expect(log).toEqual([]);
  const [one, two] = integration.provider.getModels();
  expect((await integration.provider.streamSimple(one!, context).result()).stopReason).toBe('stop');
  expect((await integration.provider.streamSimple(two!, transcript({ ...rawContext, tools: [] })).result()).stopReason).toBe('stop');
  await runtime.maintenance(async () => { log.push('fit'); });
  expect(log).toEqual(['load one', 'dispose one', 'load two', 'dispose two', 'fit']);
  expect((await integration.provider.streamSimple(two!, context).result()).errorMessage).toContain('tool');
  await integration.dispose();
});
it('waits for non-cooperative cancellation before model switching and maintenance', async () => {
  let settle!: () => void;
  let markStarted!: () => void;
  const started = new Promise<void>(resolve => { markStarted = resolve; });
  const log: string[] = [], configurations = [configuration('one'), configuration('two')];
  const runtime = new WarpRuntimeCoordinator(configurations, config => ({
    identity: { engine: 'fake', backend: 'fake' }, capabilities: config.model.capabilities,
    async generate() { log.push('start ' + config.model.id); if (config.model.id === 'one') await new Promise<void>(resolve => { settle = resolve; markStarted(); }); log.push('end ' + config.model.id); return { stopReason: 'stop' }; },
    async dispose() { log.push('dispose ' + config.model.id); },
  }));
  const controller = new AbortController();
  const request = { model: 'one', messages: [], tools: [] };
  const first = runtime.generate(request, { signal: controller.signal, onEvent() {} });
  await started; controller.abort();
  const second = runtime.generate({ ...request, model: 'two' }, { signal: new AbortController().signal, onEvent() {} });
  const fit = runtime.maintenance(async () => { log.push('fit'); });
  await Promise.resolve(); expect(log).toEqual(['start one']);
  settle(); await Promise.all([first, second, fit]);
  expect(log).toEqual(['start one', 'end one', 'dispose one', 'start two', 'end two', 'dispose two', 'fit']);
  await runtime.dispose();
});
it('does not substitute a healthy model after a requested model fails', async () => {
  const configurations = [configuration('one'), configuration('two')];
  const runtime = new WarpRuntimeCoordinator(configurations, config => new FakeRuntime(config.model.id === 'two' ? [{ type: 'error', message: 'model load failed' }] : [{ type: 'text', delta: 'one' }]));
  const integration = createWarpProvider(runtime, () => configurations.map(config => config.model));
  const [one, two] = integration.provider.getModels();
  expect((await integration.provider.streamSimple(two!, context).result()).errorMessage).toBe('model load failed');
  integration.setCompactionBlocked(true);
  expect((await integration.provider.streamSimple(one!, context).result()).errorMessage).toContain('paused after failed compaction');
  await integration.dispose();
});

function tracked(log: string[]) {
  return (config: WarpConfiguration) => {
    log.push('load ' + config.model.id);
    const fake = new FakeRuntime([{ type: 'text', delta: config.model.id }]);
    fake.dispose = async () => { log.push('dispose ' + config.model.id); };
    fake.rebind = model => { log.push(['rebind', model.id, model.name].filter(Boolean).join(' ')); };
    return fake;
  };
}
const request = (model: string) => ({ model, messages: [], tools: [] });
const run = (runtime: WarpRuntimeCoordinator, model: string, signal = new AbortController().signal) => runtime.generate(request(model), { signal, onEvent() {} });

it('keeps the resident model across catalog edits that do not change what is loaded', async () => {
  const log: string[] = [];
  const one = configuration('one');
  const runtime = new WarpRuntimeCoordinator([one], tracked(log));
  await run(runtime, 'one');
  expect(runtime.isResident('one')).toBe(true);
  // A new display name and an unchanged reload rebuild the configuration objects but keep the load key.
  await runtime.update([{ ...one, model: { ...one.model, name: 'renamed' } }]);
  await runtime.update([structuredClone({ ...one, model: { ...one.model, name: 'renamed' } })]);
  await run(runtime, 'one');
  expect(log).toEqual(['load one', 'rebind one renamed', 'rebind one renamed']);
  // A different window is a different session: unload before the next load.
  await runtime.update([{ ...one, model: { ...one.model, contextWindow: 2048 } }]);
  expect(runtime.isResident('one')).toBe(false);
  await run(runtime, 'one');
  expect(log.slice(3)).toEqual(['dispose one', 'load one']);
  await runtime.dispose();
});

it('preloads once, lets a waiting request cancel promptly, and yields to another model', async () => {
  const log: string[] = [];
  let finishWarm!: () => void;
  const runtime = new WarpRuntimeCoordinator([configuration('one'), configuration('two')], config => {
    const fake = tracked(log)(config);
    fake.warm = signal => new Promise<void>((resolve, reject) => {
      log.push('warm ' + config.model.id);
      finishWarm = resolve;
      signal.addEventListener('abort', () => { log.push('warm aborted ' + config.model.id); reject(new Error('aborted')); }, { once: true });
    });
    return fake;
  });
  const preloaded = runtime.preload('one');
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(await runtime.preload('one')).toBe(true);
  // A request for the preloading model waits behind it; Esc releases the waiter without cancelling the load.
  const waiting = new AbortController();
  const queued = run(runtime, 'one', waiting.signal);
  waiting.abort();
  await expect(queued).rejects.toThrow();
  finishWarm();
  expect(await preloaded).toBe(true);
  expect(log).toEqual(['load one', 'warm one']);
  // A later request for it runs without a second load.
  expect((await run(runtime, 'one')).stopReason).toBe('stop');
  expect(log).toEqual(['load one', 'warm one']);
  // A request for another model aborts that model's preload instead of waiting it out.
  await runtime.release();
  const abandoned = runtime.preload('one');
  await new Promise(resolve => setTimeout(resolve, 0));
  expect((await run(runtime, 'two')).stopReason).toBe('stop');
  expect(await abandoned).toBe(false);
  expect(log.slice(2)).toEqual(['dispose one', 'load one', 'warm one', 'warm aborted one', 'dispose one', 'load two']);
  await runtime.dispose();
});

it('serves entries that share a load key from one model, and retries a failed release', async () => {
  const log: string[] = [];
  const one = configuration('one'), alias = { ...one, model: { ...one.model, id: 'alias' } };
  let failures = 1;
  const runtime = new WarpRuntimeCoordinator([one, alias, configuration('two')], config => {
    const fake = tracked(log)(config);
    fake.dispose = async () => { if (config.model.id === 'one' && failures-- > 0) throw new Error('release failed'); log.push('dispose ' + config.model.id); };
    return fake;
  });
  await run(runtime, 'one');
  // Another entry for the same artifact, window and settings is the loaded model under its own ID.
  expect(runtime.isResident('alias')).toBe(true);
  await run(runtime, 'alias');
  expect(log).toEqual(['load one', 'rebind alias']);
  // A failed release keeps the model from serving or being replaced; the next unload retries it.
  await expect(run(runtime, 'two')).rejects.toThrow('release failed');
  expect(runtime.isResident('one')).toBe(false);
  await run(runtime, 'two');
  expect(log.slice(2)).toEqual(['dispose one', 'load two']);
  await runtime.dispose();
});
it('keeps a model whose window its first load fitted resident when the fitted window is saved', async () => {
  const pending: WarpConfiguration = { ...configuration('one'), vramFraction: 0.75, pendingFit: true };
  const loads: string[] = [], fitted: Array<[string, number]> = [];
  const runtime = new WarpRuntimeCoordinator([pending], (config, hooks) => {
    loads.push(`${config.model.id} ${config.pendingFit ? 'fit' : config.model.contextWindow}`);
    const fake = new FakeRuntime([{ type: 'text', delta: 'hi' }]);
    fake.warm = async () => { if (config.pendingFit) hooks?.onFitted?.(4096); };
    return fake;
  });
  runtime.onFitted = (id, window) => { fitted.push([id, window]); };
  expect(await runtime.preload('one')).toBe(true);
  expect(fitted).toEqual([['one', 4096]]);
  // Until the catalog is saved, the coordinator already serves the fitted window.
  expect(runtime.modelFor('one')!.contextWindow).toBe(4096);
  expect(runtime.configurationFor('one')!.pendingFit).toBe(false);
  // The saved entry has the same load key, so adopting it keeps the loaded model.
  const saved: WarpConfiguration = { ...configuration('one'), vramFraction: 0.75, model: { ...configuration('one').model, contextWindow: 4096 } };
  await runtime.update([saved]);
  expect(runtime.isResident('one')).toBe(true);
  expect(await runtime.preload('one')).toBe(true);
  expect(loads).toEqual(['one fit']);
  // A changed share is a different load: the next load fits again.
  await runtime.update([{ ...saved, model: { ...saved.model, contextWindow: 32768 }, vramFraction: 0.5, pendingFit: true }]);
  expect(runtime.isResident('one')).toBe(false);
  await runtime.dispose();
});
