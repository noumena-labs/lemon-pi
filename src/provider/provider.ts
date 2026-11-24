import { createProvider } from '@earendil-works/pi-ai';
import type { WarpModel, WarpRuntime } from '../runtime/types.js';
import { createWarpStreams } from './stream.js';
import { toPiModel } from './models.js';

export function createWarpProvider(runtime: WarpRuntime, model?: WarpModel | (() => WarpModel[]), options: { unavailableReason?: string } = {}) {
  const streams = createWarpStreams(runtime, undefined, options.unavailableReason);
  const models = () => typeof model === 'function' ? model() : model ? [model] : [];
  const provider = createProvider<'warp-local'>({
    id: 'warp', name: 'Warp', models: [],
    auth: { apiKey: { name: 'Local Warp configuration', async resolve() {
      // Pi requires an auth strategy; empty auth supports keyless local execution. It holds with no models too:
      // Pi checks auth again only after a re-registration settles, so a Warp that started without a usable model
      // would otherwise refuse to switch to the first one set up.
      return { auth: {}, source: 'local Warp configuration' };
    } } },
    api: streams,
  });
  provider.getModels = () => models().map(toPiModel);
  provider.filterModels = catalog => catalog.filter(item => models().some(model => model.id === item.id));
  return { provider, state: streams.state, dispose: streams.dispose, detach: streams.detach,
    streamCompaction: streams.streamCompaction, setCompactionBlocked: streams.setCompactionBlocked,
    isCompactionBlocked: streams.isCompactionBlocked, reduceReasoning: streams.reduceReasoning, clearReducedReasoning: streams.clearReducedReasoning };
}
