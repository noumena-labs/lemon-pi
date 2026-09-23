import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel, WarpRuntime } from '../runtime/types.js';
import type { RuntimeReadiness } from '../runtime/readiness.js';
import { createWarpProvider } from './provider.js';
import { continueTruncatedResponses } from './continuation.js';
import { registerWarpCompaction } from './compaction.js';

export function registerWarpExtension(pi: ExtensionAPI, options: {
  runtime: WarpRuntime;
  model?: WarpModel;
  vramFraction?: number;
  configurationPath?: string;
  readiness: RuntimeReadiness;
  configurationError?: string;
  demo?: boolean;
}): void {
  const { runtime, model, vramFraction, configurationPath, readiness, configurationError, demo } = options;
  const unavailableReason = readiness.ready ? undefined : readiness.checks.filter(check => !check.ok).map(check => check.detail).join('\n');
  const integration = createWarpProvider(runtime, model, { unavailableReason });
  pi.registerProvider(integration.provider);
  if (model) continueTruncatedResponses(pi, model);
  if (model) registerWarpCompaction(pi, model, integration);
  pi.registerCommand('warp', { description: 'Show local Warp diagnostics', handler: async (_args, ctx) => {
    const metrics = integration.state.current ?? integration.state.last;
    const usage = ctx.getContextUsage();
    ctx.ui.notify([
      demo ? 'Warp DEMO — deterministic test runtime, no model inference' : 'Warp',
      `Model: ${model?.id ?? 'not configured'}`, `Backend: ${runtime.identity.engine} / ${runtime.identity.backend}`,
      'Profile: generic', 'Specialize: no', `Ready: ${readiness.ready ? 'yes' : 'no'}`, configurationError,
      ...readiness.checks.map(check => `${check.ok ? 'OK' : 'BLOCKED'} ${check.name}: ${check.detail}`),
      metrics ? `Last generation: ${metrics.status}, ${Math.round(metrics.durationMs ?? 0)} ms` : '',
      metrics?.firstTokenMs !== undefined ? `First token: ${metrics.firstTokenMs.toFixed(1)} ms (Pi request wall)` : '',
      metrics?.nativeStats?.ttftMs !== undefined ? `Native first token: ${metrics.nativeStats.ttftMs.toFixed(1)} ms` : '',
      metrics?.wallTokensPerSecond !== undefined ? `Pi wall after first token: ${metrics.wallTokensPerSecond.toFixed(1)} tok/s` : '',
      metrics?.nativeStats?.decodeTokensPerSecond !== undefined ? `Native decode: ${metrics.nativeStats.decodeTokensPerSecond.toFixed(1)} tok/s` : '',
      metrics?.nativeStats?.decodeWindows ? `Native tokens/window: ${(metrics.nativeStats.outputTokens / metrics.nativeStats.decodeWindows).toFixed(2)}` : '',
      `Context: ${usage?.tokens ?? 'unknown'} of ${model?.contextWindow ?? 'unconfigured'} tokens${vramFraction === undefined ? '' : ` (fitted to the weights + ${Math.round(vramFraction * 100)}% of the GPU memory they leave)`}`,
      configurationPath ? `Configuration: ${configurationPath}` : '',
      metrics?.usage ? `Last usage: ${JSON.stringify(metrics.usage)}` : '',
      `Compactions: ${ctx.sessionManager.getBranch().filter(entry => entry.type === 'compaction').length}`,
    ].filter(Boolean).join('\n'), 'info');
  } });
  pi.on('session_shutdown', async () => { await integration.dispose(); });
  pi.on('session_start', async (_event, ctx) => {
    if (configurationError) ctx.ui.notify(configurationError, 'warning');
    if (demo) ctx.ui.notify('DEMO: deterministic fixture interactions only. Try /warp or read the playground README.', 'warning');
  });
}
