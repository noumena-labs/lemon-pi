import { createProvider } from '@earendil-works/pi-ai';
import type { WarpModel, WarpRuntime } from '../runtime/types.js';
import type { ApplicationProfile } from '../profiles/types.js';
import { createWarpStreams } from './stream.js';
import { toPiModel } from './models.js';

export function createWarpProvider(runtime: WarpRuntime, model?: WarpModel | (() => WarpModel[]), options: { profiles?: readonly ApplicationProfile[]; unavailableReason?: string } = {}) {
  const streams = createWarpStreams(runtime, undefined, options.profiles, options.unavailableReason);
  const models = () => typeof model === 'function' ? model() : model ? [model] : [];
  const provider = createProvider<'warp-local'>({
    id: 'warp', name: 'Warp', models: [],
    auth: { apiKey: { name: 'Local Warp configuration', async resolve() {
      // Pi requires an auth strategy; empty auth supports keyless local execution.
      return models().length ? { auth: {}, source: 'local Warp configuration' } : undefined;
    } } },
    api: streams,
  });
  provider.getModels = () => models().map(toPiModel);
  provider.filterModels = catalog => catalog.filter(item => models().some(model => model.id === item.id));
  return { provider, state: streams.state, dispose: streams.dispose,
    streamCompaction: streams.streamCompaction, setCompactionBlocked: streams.setCompactionBlocked,
    isCompactionBlocked: streams.isCompactionBlocked };
}
