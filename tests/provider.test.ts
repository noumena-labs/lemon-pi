import { expect, it } from 'vitest';
import { createModels } from '@earendil-works/pi-ai';
import { createWarpProvider } from '../src/provider/provider.js';
import { SippWarpRuntime, SIPP_BLOCKER } from '../src/runtime/sipp-warp.js';
import { FakeRuntime } from './fake-runtime.js';
import { context, model } from './fixtures.js';

it('registers a complete keyless provider in the actual Pi model registry', async () => {
  const { provider } = createWarpProvider(new FakeRuntime([{ type: 'text', delta: 'local' }]), model);
  const registry = createModels();
  registry.setProvider(provider);
  const piModel = provider.getModels()[0]!;
  expect(await registry.getAuth(piModel)).toMatchObject({ auth: {}, source: 'local Warp configuration' });
  expect((await registry.completeSimple(piModel, context)).content).toEqual([{ type: 'text', text: 'local' }]);
  expect((await registry.complete(piModel, context)).stopReason).toBe('stop');
});

it('exposes the exact native prerequisite without attempting substitute inference', async () => {
  const runtime = new SippWarpRuntime();
  const { provider } = createWarpProvider(runtime, model, { unavailableReason: runtime.unavailableReason });
  expect((await provider.streamSimple(provider.getModels()[0]!, context).result()).errorMessage).toBe(SIPP_BLOCKER);
  await expect(runtime.generate()).rejects.toThrow(SIPP_BLOCKER);
});

it('does not invent a model when configuration is missing', async () => {
  const { provider } = createWarpProvider(new SippWarpRuntime());
  expect(provider.getModels()).toEqual([]);
});
