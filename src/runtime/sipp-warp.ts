import type { WarpRuntime } from './types.js';

export const SIPP_BLOCKER =
  'Warp inference is unavailable: the inspected Sipp Node API does not expose ' +
  'Warp artifact loading/identity or structured tool calls. Supply and manually ' +
  'link the compatible @sipphq/sipp-server package from Sipp-Internal, then implement ' +
  'this adapter against its verified declarations. See docs/UPSTREAM_NOTES.md. ' +
  'Linking the existing GGUF package alone does not enable Warp.';

/** Fail-closed boundary until the separately supplied native API is available. */
export class SippWarpRuntime implements WarpRuntime {
  readonly identity = { engine: 'unavailable', backend: 'unavailable' };
  readonly capabilities = { tools: false, thinking: false };
  readonly unavailableReason = SIPP_BLOCKER;

  async generate(): Promise<never> { throw new Error(SIPP_BLOCKER); }
  async dispose(): Promise<void> {}
}
