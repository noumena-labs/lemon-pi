import { createProvider } from '@earendil-works/pi-ai';
import type { WarpModel, WarpRuntime } from '../runtime/types.js';
import type { ApplicationProfile } from '../profiles/types.js';
import { createWarpStreams } from './stream.js';
import { toPiModel } from './models.js';

export function createWarpProvider(runtime: WarpRuntime, model?: WarpModel, options: { profiles?: readonly ApplicationProfile[]; unavailableReason?: string } = {}) {
  const streams = createWarpStreams(runtime, undefined, options.profiles, options.unavailableReason);
  const provider = createProvider({
    id: 'warp', name: 'Warp', models: model ? [toPiModel(model)] : [],
    auth: { apiKey: { name: 'Local Warp configuration', async resolve() {
      // Pi requires an auth strategy; empty auth supports keyless local execution.
      return model ? { auth: {}, source: 'local Warp configuration' } : undefined;
    } } },
    api: streams,
  });
  return { provider, state: streams.state, dispose: streams.dispose,
    streamCompaction: streams.streamCompaction, setCompactionBlocked: streams.setCompactionBlocked,
    isCompactionBlocked: streams.isCompactionBlocked };
}
