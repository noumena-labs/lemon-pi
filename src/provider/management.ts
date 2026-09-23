import path from 'node:path';
import { SettingsManager, getAgentDir, type ExtensionAPI, type ExtensionCommandContext } from '@earendil-works/pi-coding-agent';
import { readCatalog, saveCatalog, type WarpCatalog } from './catalog.js';
import { WarpCatalogService, executeWarpCommand, completeWarpArgument, tokenizeWarpArguments, warpUsage } from './commands.js';
import { toPiModel } from './models.js';
import { fitContext } from '../runtime/fitting.js';
import { WarpRuntimeCoordinator } from '../runtime/coordinator.js';
import { createWarpProvider } from './provider.js';
import { continueTruncatedResponses } from './continuation.js';
import { registerWarpCompaction } from './compaction.js';
import { inspectNativeReadiness } from '../runtime/readiness.js';
import { markPiActive } from '../runtime/live-process.js';
import type { WarpConfiguration } from './models.js';
import type { WarpRuntime } from '../runtime/types.js';

/** Catalog ownership stays here; the provider and runtime resolve it on every request. */
export function registerWarpCatalog(pi: ExtensionAPI, filename: string, initial: WarpCatalog, initialError?: string, options: {
  runtimeFactory?: (configuration: WarpConfiguration) => WarpRuntime;
  fit?: typeof fitContext;
} = {}) {
  let catalog = initial;
  let activeContext: ExtensionCommandContext | undefined;
  const runtime = new WarpRuntimeCoordinator(catalog.configurations, options.runtimeFactory);
  let clearActiveMarker: (() => Promise<void>) | undefined;
  const compactionWarnings = new Set<string>();
  const warnCompaction = (ctx: { cwd: string; ui: { notify(message: string, level: 'warning'): void } }, modelId: string) => {
    const model = runtime.modelFor(modelId);
    if (!model) return;
    const settings = SettingsManager.create(ctx.cwd, getAgentDir()).getCompactionSettings();
    const key = `${model.id}:${model.contextWindow}:${settings.reserveTokens}:${settings.keepRecentTokens}`;
    if (settings.enabled && (settings.reserveTokens >= model.contextWindow || settings.keepRecentTokens > model.contextWindow - settings.reserveTokens) && !compactionWarnings.has(key)) {
      compactionWarnings.add(key);
      ctx.ui.notify(`Pi compaction settings leave too little room for ${model.id}. Adjust reserveTokens and keepRecentTokens in Pi settings.json for this context window.`, 'warning');
    }
  };
  const integration = createWarpProvider(runtime, () => catalog.configurations.map(config => config.model));
  const publish = () => pi.registerProvider(integration.provider);
  publish();
  continueTruncatedResponses(pi, id => runtime.modelFor(id));
  registerWarpCompaction(pi, id => runtime.modelFor(id), integration);
  pi.on('session_shutdown', async () => { try { await integration.dispose(); } finally { await clearActiveMarker?.(); clearActiveMarker = undefined; } });
  pi.on('session_start', async (_event, ctx) => {
    clearActiveMarker ??= await markPiActive(path.dirname(path.dirname(filename)));
    if (initialError) ctx.ui.notify(initialError, 'warning');
    if (catalog.errors.length) ctx.ui.notify(catalog.errors.map(error => `${error.id}: ${error.message}`).join('\n'), 'warning');
    if (ctx.model?.provider === 'warp') {
      warnCompaction(ctx, ctx.model.id);
    }
  });
  pi.on('model_select', async (event, ctx) => {
    if (ctx.isIdle()) await runtime.release();
    if (event.model.provider === 'warp') warnCompaction(ctx, event.model.id);
  });
  const assertIdle = (ctx: ExtensionCommandContext) => {
    if (!ctx.isIdle()) throw new Error('Wait for the current turn to finish or cancel it before changing Warp configuration');
  };
  const apply = async (next: WarpCatalog, ctx: ExtensionCommandContext) => {
    assertIdle(ctx);
    await runtime.update(next.configurations);
    catalog = next; service.adopt(next); publish();
    if (ctx.model?.provider === 'warp') {
      const selected = runtime.modelFor(ctx.model.id);
      if (selected) await pi.setModel(toPiModel(selected));
      else ctx.ui.notify('The selected Warp model is unavailable. Choose another with /model; it will not be substituted automatically.', 'warning');
      warnCompaction(ctx, ctx.model.id);
    }
  };
  const service = new WarpCatalogService(filename, initial, { fit: options.fit, maintenance: action => runtime.maintenance(action),
    persist: async (document, previous) => {
      const ctx = activeContext;
      if (!ctx) throw new Error('Warp catalog changes require an active command');
      assertIdle(ctx);
      await runtime.release();
      const next = await saveCatalog(filename, document, previous);
      await apply(next, ctx);
      return next;
    } });
  const run = (words: string[], ctx: ExtensionCommandContext) => executeWarpCommand(words, service, { cwd: ctx.cwd,
    setDefault: async id => {
      const settings = SettingsManager.create(ctx.cwd, getAgentDir());
      settings.setDefaultModelAndProvider('warp', id); await settings.flush();
      if (settings.drainErrors().length) throw new Error('Pi could not save the startup default');
    }, applyReload: next => apply(next, ctx) });
  pi.registerCommand('warp', { description: 'Warp guide, info, add, remove, config',
    getArgumentCompletions: prefix => completeWarpArgument(prefix, service), handler: async (args, ctx) => {
    activeContext = ctx;
    try {
      const [command = '', ...rest] = tokenizeWarpArguments(args);
      if (!command) { ctx.ui.notify(warpUsage, 'info'); return; }
      if (command === 'info') {
        if (rest.length) throw new Error('Usage: /warp info');
        const config = ctx.model?.provider === 'warp' ? runtime.configurationFor(ctx.model.id) : undefined;
        const readiness = await inspectNativeReadiness(config);
        const metrics = integration.state.current ?? integration.state.last;
        ctx.ui.notify([`Warp — ${config?.model.name ?? 'no Warp model selected'}`, `Configuration: ${filename}`,
          ...readiness.checks.map(check => `${check.ok ? 'OK' : 'BLOCKED'} ${check.name}: ${check.detail}`),
          config ? `Context: ${ctx.getContextUsage()?.tokens ?? 'unknown'} / ${config.model.contextWindow}; output: ${config.model.maxTokens}` : '',
          metrics ? `Last generation: ${metrics.model}, ${metrics.status}, ${Math.round(metrics.durationMs ?? 0)} ms` : '',
          metrics?.firstTokenMs !== undefined ? `First token: ${metrics.firstTokenMs.toFixed(1)} ms (Pi request wall)` : '',
          metrics?.nativeStats?.ttftMs !== undefined ? `Native first token: ${metrics.nativeStats.ttftMs.toFixed(1)} ms` : '',
          metrics?.wallTokensPerSecond !== undefined ? `Pi wall after first token: ${metrics.wallTokensPerSecond.toFixed(1)} tok/s` : '',
          metrics?.nativeStats?.decodeTokensPerSecond !== undefined ? `Native decode: ${metrics.nativeStats.decodeTokensPerSecond.toFixed(1)} tok/s` : '',
          metrics?.nativeStats?.decodeWindows ? `Native tokens/window: ${(metrics.nativeStats.outputTokens / metrics.nativeStats.decodeWindows).toFixed(2)}` : '',
          ...catalog.errors.map(error => `${error.id}: ${error.message}`),
          `Models:\n${service.models()}`].filter(Boolean).join('\n'), 'info');
        return;
      }
      if (rest.length || !ctx.hasUI) {
        ctx.ui.notify(await run([command, ...rest], ctx), 'info');
        return;
      }
      if (command === 'add') {
        const input = await ctx.ui.input('Local UMA path');
        if (!input) return;
        const entry = await service.add(input, ctx.cwd);
        ctx.ui.notify(`Saved ${entry.id}. Select it with /model.`, 'info'); return;
      }
      if (command !== 'config' && command !== 'remove') throw new Error(warpUsage);
      const labels = catalog.document.models.map((entry, index) => `${index + 1}. ${entry.id ?? entry.artifactPath}${catalog.errors.some(error => error.index === index) ? ' [needs attention]' : ''}`);
      if (!labels.length) { ctx.ui.notify('No models configured. Use /warp add <local.uma>.', 'info'); return; }
      const selected = await ctx.ui.select('Warp models', labels); if (!selected) return;
      const index = labels.indexOf(selected), entry = catalog.document.models[index]!;
      const id = service.idAt(index);
      if (command === 'remove') {
        if (!await ctx.ui.confirm('Remove catalog entry?', 'The UMA file will be kept.')) return;
        ctx.ui.notify(await run(['remove', id], ctx), 'info'); return;
      }
      const metadata = catalog.configurations.find(config => config.model.id === id)?.metadata;
      const tuning = Object.keys(metadata?.tuningDomains ?? {}).map(name => `UMA: ${name}`);
      const action = await ctx.ui.select(entry.id ?? 'Warp config', ['View settings', 'Select in Pi', 'Set startup default', 'context', 'vram', 'max-tokens', 'path', ...tuning]);
      if (!action) return;
      if (action === 'View settings') { ctx.ui.notify(await service.inspect(id), 'info'); return; }
      if (action === 'Select in Pi') {
        const model = entry.id ? runtime.modelFor(entry.id) : undefined;
        if (!model) throw new Error(await service.inspect(id));
        assertIdle(ctx);
        if (!await pi.setModel(toPiModel(model))) throw new Error('Pi could not select this model');
        return;
      }
      if (action === 'Set startup default') { ctx.ui.notify(await run(['config', id, 'default'], ctx), 'info'); return; }
      const option = action.startsWith('UMA: ') ? action.slice(5) : action;
      ctx.ui.notify(await service.describeOption(id, option), 'info');
      if (action.startsWith('UMA: ')) return;
      const initial = option === 'context' ? String(entry.contextWindow ?? '') : option === 'vram' ? String(entry.vramFraction ?? 0.75)
        : option === 'max-tokens' ? String(entry.maxTokens ?? 'auto') : entry.artifactPath;
      const value = await ctx.ui.input(`Set ${option}`, initial);
      if (value === undefined) return;
      ctx.ui.notify(await run(['config', id, 'set', option, value], ctx), 'info');
    } catch (error) { ctx.ui.notify(error instanceof Error ? error.message : String(error), 'error'); }
    finally { activeContext = undefined; }
  } });
  return { runtime, integration };
}
