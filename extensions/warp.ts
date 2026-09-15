import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import { readConfiguration } from '../src/provider/models.js';
import { createWarpProvider } from '../src/provider/provider.js';
import { SippWarpRuntime, SIPP_BLOCKER } from '../src/runtime/sipp-warp.js';

export default async function warp(pi: ExtensionAPI): Promise<void> {
  let configuration: Awaited<ReturnType<typeof readConfiguration>> | undefined;
  let configurationError = 'Set WARP_CONFIG_PATH to a local JSON model descriptor; see README.md.';
  if (process.env.WARP_CONFIG_PATH) {
    try { configuration = await readConfiguration(process.env.WARP_CONFIG_PATH); configurationError = ''; }
    catch (error) { configurationError = `Warp configuration: ${error instanceof Error ? error.message : String(error)}`; }
  }
  const runtime = new SippWarpRuntime();
  const integration = createWarpProvider(runtime, configuration?.model, { unavailableReason: SIPP_BLOCKER });
  pi.registerProvider(integration.provider);
  pi.registerCommand('warp', { description: 'Show local Warp diagnostics', handler: async (_args, ctx) => {
    ctx.ui.notify([
      'Warp', `Model: ${configuration?.model.id ?? 'not configured'}`,
      'Backend: unavailable (requested target: CUDA)', 'Profile: generic', 'Specialize: no',
      'Local: yes (inference unavailable)', configurationError, SIPP_BLOCKER,
    ].filter(Boolean).join('\n'), 'info');
  } });
  pi.on('session_shutdown', async () => { await integration.dispose(); });
  pi.on('session_start', async (_event, ctx) => {
    if (configurationError) ctx.ui.notify(configurationError, 'warning');
  });
}
