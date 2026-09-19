import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { WarpModel, WarpRuntime } from '../runtime/types.js';
import type { RuntimeReadiness } from '../runtime/readiness.js';
import { createWarpProvider } from './provider.js';

export function registerWarpExtension(pi: ExtensionAPI, options: {
  runtime: WarpRuntime;
  model?: WarpModel;
  readiness: RuntimeReadiness;
  configurationError?: string;
  demo?: boolean;
}): void {
  const { runtime, model, readiness, configurationError, demo } = options;
  const unavailableReason = readiness.ready ? undefined : readiness.checks.filter(check => !check.ok).map(check => check.detail).join('\n');
  const integration = createWarpProvider(runtime, model, { unavailableReason });
  pi.registerProvider(integration.provider);
  pi.registerCommand('warp', { description: 'Show local Warp diagnostics', handler: async (_args, ctx) => {
    const metrics = integration.state.current ?? integration.state.last;
    const usage = ctx.getContextUsage();
    ctx.ui.notify([
      demo ? 'Warp DEMO — deterministic test runtime, no model inference' : 'Warp',
      `Model: ${model?.id ?? 'not configured'}`, `Backend: ${runtime.identity.engine} / ${runtime.identity.backend}`,
      'Profile: generic', 'Specialize: no', `Ready: ${readiness.ready ? 'yes' : 'no'}`, configurationError,
      ...readiness.checks.map(check => `${check.ok ? 'OK' : 'BLOCKED'} ${check.name}: ${check.detail}`),
      metrics ? `Last generation: ${metrics.status}, ${Math.round(metrics.durationMs ?? 0)} ms` : '',
      `Context: ${usage?.tokens ?? 'unknown'} of ${model?.contextWindow ?? 'unconfigured'} tokens`,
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
