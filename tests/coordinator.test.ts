import { it, expect } from 'vitest';
import { WarpRuntimeCoordinator } from '../src/runtime/coordinator.js';
import type { WarpConfiguration } from '../src/provider/models.js';
import { createWarpProvider } from '../src/provider/provider.js';
import { FakeRuntime } from './fake-runtime.js';
import { model, context } from './fixtures.js';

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
  expect((await integration.provider.streamSimple(two!, { ...context, tools: [] }).result()).stopReason).toBe('stop');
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
  const request = { model: 'one', messages: [], tools: [], maxTokens: 1 };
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
