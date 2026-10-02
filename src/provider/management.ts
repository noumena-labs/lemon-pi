import path from 'node:path';
import { readFile, stat } from 'node:fs/promises';
import { SettingsManager, type ExtensionAPI, type ExtensionCommandContext, type ExtensionContext } from '@earendil-works/pi-coding-agent';
import { catalogSettings, readCatalog, saveCatalog, type WarpCatalog } from './catalog.js';
import { WarpCatalogService, executeWarpCommand, completeWarpArgument, saveStartupDefault, tokenizeWarpArguments, warpSubcommands, warpUsage, type CompletionHints, type HubEnvironment } from './commands.js';
import { toPiModel } from './models.js';
import { createWarpMenus, defaultRepos, uncataloguedModels } from './menu.js';
import { fitContext } from '../runtime/fitting.js';
import { WarpRuntimeCoordinator } from '../runtime/coordinator.js';
import { forgetResident, residentCoordinator } from '../runtime/residency.js';
import { createWarpProvider } from './provider.js';
import { continueTruncatedResponses } from './continuation.js';
import { registerWarpCompaction } from './compaction.js';
import { syncCompactionSettings } from './compaction-settings.js';
import { inspectNativeReadiness } from '../runtime/readiness.js';
import { activePiProcesses, markPiActive } from '../runtime/live-process.js';
import { traceProblem } from '../telemetry/trace.js';
import { gpuInfo, loadSipp } from '../runtime/sipp.js';
import type { TuneProgress } from '../runtime/tune.js';
import { formatProgress } from '../hub/pull.js';
import type { WarpConfiguration } from './models.js';
import type { WarpRuntime } from '../runtime/types.js';

type AutocompleteProvider = ReturnType<Parameters<ExtensionContext['ui']['addAutocompleteProvider']>[0]>;
const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;
const count = (value: number) => value.toLocaleString('en-US');
const joined = (...parts: Array<string | false | undefined | 0>) => parts.filter(Boolean).join(' · ');

/** Catalog ownership stays here; the provider and runtime resolve it on every request. */
export function registerWarpCatalog(pi: ExtensionAPI, filename: string, initial: WarpCatalog, initialError?: string, options: {
  runtimeFactory?: (configuration: WarpConfiguration) => WarpRuntime;
  fit?: typeof fitContext;
} = {}) {
  let catalog = initial;
  // The catalog lives at <agentDir>/extensions/warp.json; its agent dir owns the Pi settings Warp reads and writes.
  const agentDir = path.dirname(path.dirname(filename));
  let activeContext: ExtensionContext | undefined;
  // A background download saves nothing to the catalog, but its dialogs outlive its command.
  let download: { controller: AbortController; label: string; percent?: number } | undefined;
  // One coordinator per catalog for the whole process, so /new, /resume and /fork keep the loaded model.
  const runtime = residentCoordinator(filename, () => new WarpRuntimeCoordinator(catalog.configurations, options.runtimeFactory));
  void runtime.update(catalog.configurations).catch(() => { /* A failed release resurfaces on the next request. */ });
  let clearActiveMarker: (() => Promise<void>) | undefined;
  const compactionWarnings = new Set<string>();
  const warnCompaction = (ctx: { cwd: string; ui: { notify(message: string, level: 'warning'): void } }, modelId: string) => {
    const model = runtime.modelFor(modelId);
    if (!model) return;
    const settings = SettingsManager.create(ctx.cwd, agentDir).getCompactionSettings({ provider: 'warp', id: model.id } as Parameters<SettingsManager['getCompactionSettings']>[0]);
    const key = `${model.id}:${model.contextWindow}:${settings.reserveTokens}:${settings.keepRecentTokens}`;
    if (settings.enabled && (settings.reserveTokens >= model.contextWindow || settings.keepRecentTokens > model.contextWindow - settings.reserveTokens) && !compactionWarnings.has(key)) {
      compactionWarnings.add(key);
      ctx.ui.notify(`Pi compaction settings leave too little room for ${model.name ?? model.id}. Run /reload to apply the limits Warp set for its context window.`, 'warning');
    }
  };
  /** Pi's compaction limits follow each Warp model's context window; returns the models whose limits changed. */
  const syncCompaction = () => syncCompactionSettings(agentDir, catalog.document.models);
  const integration = createWarpProvider(runtime, () => catalog.configurations.map(config => config.model));
  const publish = () => pi.registerProvider(integration.provider);
  publish();
  continueTruncatedResponses(pi, id => runtime.modelFor(id));
  registerWarpCompaction(pi, id => runtime.modelFor(id), integration);

  // A replaced session's context is stale; its status line and notices are best-effort.
  const setStatus = (ctx: ExtensionContext, text: string | undefined, key = 'warp') => { try { ctx.ui.setStatus(key, text); } catch { /* Session replaced. */ } };
  const notify = (ctx: ExtensionContext, text: string, level: 'info' | 'warning' | 'error' = 'info') => { try { ctx.ui.notify(text, level); } catch { /* Session replaced. */ } };
  /** The model whose endpoint has finished loading. */
  const loadedModel = () => { const resident = runtime.residentModel; return resident?.loadMs === undefined ? undefined : resident.id; };
  /** The Warp model Pi is using, while it is still in the catalog: Pi keeps naming a model after it is unlisted. */
  const selectedModel = (ctx: ExtensionContext) => ctx.model?.provider === 'warp' && catalog.document.models.some(entry => entry.id === ctx.model!.id) ? ctx.model.id : undefined;
  const piModel = (ctx: ExtensionContext) => ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined;
  const nameOf = (id: string) => runtime.modelFor(id)?.name ?? id;
  /**
   * The Warp model Pi would have started with: the branch's latest selection, else the settings default. Pi
   * restores either only once the provider's auth is known, and Warp's resolves asynchronously after it
   * registers, so on a busy host Pi can start before it settles and fall back to no model at all.
   */
  const intendedModel = (ctx: ExtensionContext) => {
    const settings = SettingsManager.create(ctx.cwd, agentDir);
    let selection = { provider: settings.getDefaultProvider(), id: settings.getDefaultModel() };
    for (const entry of ctx.sessionManager?.getBranch() ?? []) {
      if (entry.type === 'model_change') selection = { provider: entry.provider, id: entry.modelId };
      else if (entry.type === 'message' && entry.message.role === 'assistant') selection = { provider: entry.message.provider, id: entry.message.model };
    }
    return selection.provider === 'warp' && selection.id ? runtime.modelFor(selection.id) : undefined;
  };

  /** The footer always names the Warp model Pi is using and whether it is loaded; other providers clear it. */
  const showSelection = (ctx: ExtensionContext, id = selectedModel(ctx), state?: string) => {
    if (!id || !runtime.configurationFor(id)) { setStatus(ctx, undefined); return; }
    setStatus(ctx, `Warp · ${nameOf(id)} · ${state ?? (loadedModel() === id ? 'loaded' : runtime.loadingModel === id ? 'loading' : 'not loaded')}`);
  };

  /** Downloads in the background: a multi-gigabyte transfer must not hold Pi's prompt. */
  const startDownload = (ctx: ExtensionCommandContext, args: string[]) => {
    if (download) throw new Error(`Warp is already downloading ${download.label}; /warp hub cancel stops it.`);
    const controller = new AbortController();
    const label = args[0] ?? '';
    download = { controller, label };
    let shown = 0;
    const hub: HubEnvironment = {
      signal: controller.signal,
      gpu: async () => gpuInfo(await loadSipp()),
      progress: progress => {
        if (download) download.percent = progress.total ? Math.floor(progress.received * 100 / progress.total) : undefined;
        if (Date.now() - shown < 500 && progress.received < progress.total) return;
        shown = Date.now();
        setStatus(ctx, formatProgress(progress, `Warp · downloading ${label}`), 'warp-download');
      },
      ...(ctx.hasUI ? {
        choose: async files => {
          const labels = files.map(file => `${file.path.padEnd(40)}${(file.size / 2 ** 30).toFixed(2)} GiB`);
          const picked = await ctx.ui.select(`Download which variant of ${label}?`, labels);
          return picked ? files[labels.indexOf(picked)] : undefined;
        },
        confirm: message => ctx.ui.confirm('Download from Hugging Face', message),
      } : {}),
    };
    notify(ctx, `Downloading ${label}. Progress shows in the footer; /warp hub cancel stops it and keeps the partial download.`);
    void (async () => {
      try {
        notify(ctx, await run(['hub', ...args], ctx, hub));
        // A model set up before its file was deleted is usable again without another /warp command.
        await refreshCatalog(ctx);
      }
      catch (error) {
        // The same arguments resume it: a partial from another revision is started over, not continued.
        if (controller.signal.aborted) notify(ctx, `Download of ${label} cancelled. The partial download is kept; /warp hub ${args.join(' ')} resumes it.`, 'warning');
        else notify(ctx, error instanceof Error ? error.message : String(error), 'error');
      } finally { download = undefined; setStatus(ctx, undefined, 'warp-download'); }
    })();
  };
  /**
   * After a command that set up a model or changed a context window, Pi's compaction limits follow, and Pi
   * reloads its settings to use them. Commands run between turns; a running download would not survive the
   * reload, so then the reload is left to the user.
   */
  const applyCompactionLimits = async (ctx: ExtensionCommandContext) => {
    let updated: string[];
    try { updated = await syncCompaction(); }
    catch (error) { notify(ctx, `Warp could not update Pi's compaction limits: ${error instanceof Error ? error.message : String(error)}`, 'warning'); return; }
    if (!updated.length) return;
    const names = updated.map(nameOf).join(', ');
    if (download || !ctx.isIdle()) { notify(ctx, `Warp updated Pi's compaction limits for ${names}. Run /reload${download ? ' after the download finishes' : ''} to apply them.`); return; }
    notify(ctx, `Warp updated Pi's compaction limits for ${names} to fit their context windows; reloading Pi to apply them.`);
    await ctx.reload();
  };
  const cancelDownload = (ctx: ExtensionContext) => {
    if (!download) notify(ctx, 'No Warp download is running.');
    else download.controller.abort();
  };

  let preloadTimer: ReturnType<typeof setTimeout> | undefined;
  /** Loads a model now, ticking in the footer; resolves false when a newer request superseded it. */
  const load = async (ctx: ExtensionContext, id: string) => {
    const started = Date.now();
    const tick = () => setStatus(ctx, `Warp · ${nameOf(id)} · loading ${Math.round((Date.now() - started) / 1000)} s`);
    tick();
    const timer = setInterval(tick, 1000);
    timer.unref?.();
    try { return await runtime.preload(id); }
    finally { clearInterval(timer); showSelection(ctx); }
  };
  /** Loads the selected model before its first prompt, as the preload preference allows. */
  const schedulePreload = (ctx: ExtensionContext, id: string, delayMs: number) => {
    clearTimeout(preloadTimer);
    const mode = catalogSettings(catalog.document).preload;
    if (mode === 'off' || (mode === 'tui' && ctx.mode !== 'tui') || !runtime.configurationFor(id)) return;
    preloadTimer = setTimeout(async () => {
      try {
        // Another Pi on this agent directory may hold the GPU; its model would have to be evicted first.
        if ((await activePiProcesses(agentDir)).length) { showSelection(ctx, id, 'not loaded (another Pi process is active; loads on the first prompt)'); return; }
        await load(ctx, id);
      } catch (error) {
        notify(ctx, `Warp could not preload ${nameOf(id)}: ${error instanceof Error ? error.message : String(error)}. It will load on the first prompt.`, 'warning');
      }
    }, delayMs);
    preloadTimer.unref?.();
  };

  const hints = (ctx?: ExtensionContext): CompletionHints => ({ ...(ctx && selectedModel(ctx) ? { selected: selectedModel(ctx)! } : {}), ...(loadedModel() ? { loaded: loadedModel()! } : {}),
    localModels: async () => (await uncataloguedModels(service)).map(model => model.path), repos: () => defaultRepos() });
  let completionContext: ExtensionContext | undefined;
  /**
   * Pi offers argument suggestions while letters are typed; Tab after `/warp ` asks for file paths instead.
   * This wrapper answers that Tab with the /warp arguments, through Pi's supported provider hook.
   */
  const installAutocomplete = (ctx: ExtensionContext) => {
    if (ctx.mode !== 'tui' || typeof ctx.ui.addAutocompleteProvider !== 'function') return;
    const warpArguments = (lines: string[], line: number, col: number) => /^\s*\/warp\s(.*)$/s.exec((lines[line] ?? '').slice(0, col))?.[1];
    try {
      ctx.ui.addAutocompleteProvider((current): AutocompleteProvider => ({
        ...(current.triggerCharacters ? { triggerCharacters: current.triggerCharacters } : {}),
        async getSuggestions(lines, line, col, request) {
          const argumentsText = request.force ? warpArguments(lines, line, col) : undefined;
          if (argumentsText === undefined) return current.getSuggestions(lines, line, col, request);
          const items = await completeWarpArgument(argumentsText, service, hints(completionContext));
          return items ? { items, prefix: argumentsText } : null;
        },
        applyCompletion: (lines, line, col, item, prefix) => current.applyCompletion(lines, line, col, item, prefix),
        shouldTriggerFileCompletion: (lines, line, col) => warpArguments(lines, line, col) !== undefined || (current.shouldTriggerFileCompletion?.(lines, line, col) ?? true),
      }));
    } catch { /* Autocomplete is a convenience. */ }
  };

  const assertIdle = (ctx: ExtensionContext) => {
    if (!ctx.isIdle()) throw new Error('Wait for the current turn to finish, or press Esc to stop it, before changing Warp models.');
  };
  const apply = async (next: WarpCatalog, ctx: ExtensionContext) => {
    assertIdle(ctx);
    await runtime.update(next.configurations);
    catalog = next; service.adopt(next); publish();
    if (ctx.model?.provider === 'warp') {
      const selected = runtime.modelFor(ctx.model.id);
      if (selected) await pi.setModel(toPiModel(selected));
      else ctx.ui.notify('The selected Warp model is no longer available. Choose another with /warp models; none is substituted automatically.', 'warning');
      warnCompaction(ctx, ctx.model.id);
    }
    showSelection(ctx);
  };
  /** A model that needs attention because its file was missing, whose file is back (downloaded again, say). */
  const restored = async () => (await Promise.all(catalog.errors.map(error => catalog.document.models[error.index])
    .map(entry => entry ? stat(path.resolve(path.dirname(filename), entry.artifactPath)).then(info => info.isFile(), () => false) : false))).some(Boolean);
  /**
   * Picks up hand edits to warp.json, and model files that came back, before a command reads the catalog; an
   * unreadable edit is reported and ignored.
   */
  const refreshCatalog = async (ctx: ExtensionContext) => {
    const text = await readFile(filename, 'utf8').catch(() => undefined);
    if ((text === catalog.source && !await restored()) || !ctx.isIdle()) return;
    try { await apply(await readCatalog(filename), ctx); }
    catch (error) { notify(ctx, `Warp kept its previous catalog: ${filename} could not be read (${error instanceof Error ? error.message : String(error)}).`, 'warning'); }
  };
  const service = new WarpCatalogService(filename, initial, { fit: options.fit, maintenance: action => runtime.maintenance(action),
    persist: async (document, previous) => {
      const ctx = activeContext;
      if (!ctx) throw new Error('Warp catalog changes require an active command');
      assertIdle(ctx);
      const next = await saveCatalog(filename, document, previous);
      await apply(next, ctx);
      return next;
    } });

  const use = async (ctx: ExtensionContext, id: string) => {
    assertIdle(ctx);
    const model = runtime.modelFor(id);
    if (!model) throw new Error(`${nameOf(id)} is not ready; see /warp config --model ${id}`);
    if (!await pi.setModel(toPiModel(model))) throw new Error(`Pi could not switch to ${nameOf(id)}`);
    showSelection(ctx, id);
  };
  const loadNow = async (ctx: ExtensionContext, id: string) => {
    assertIdle(ctx);
    const loaded = await load(ctx, id);
    return loaded ? `${nameOf(id)} is loaded${runtime.residentModel?.loadMs === undefined ? '' : ` (load ${seconds(runtime.residentModel.loadMs)})`}.` : `Loading ${nameOf(id)} was cancelled.`;
  };
  const unloadNow = async (ctx: ExtensionContext) => {
    assertIdle(ctx);
    const was = runtime.residentModel?.id;
    await runtime.release();
    showSelection(ctx);
    return was ? `Unloaded ${nameOf(was)}; its GPU memory is free. The next prompt loads it again.` : 'No Warp model is loaded.';
  };
  const run = async (words: string[], ctx: ExtensionContext, hub?: HubEnvironment) => {
    // `config tune` loads the model once per candidate; the footer says which one it is on.
    const tune = { onProgress: (progress: TuneProgress) => setStatus(ctx, `Warp · tuning · window ${progress.tuning.window} (${progress.index + 1} of ${progress.total}) · ${progress.phase === 'load' ? 'loading' : 'measuring'}`, 'warp-tune') };
    try {
      return await executeWarpCommand(words, service, {
        cwd: ctx.cwd, ...(selectedModel(ctx) ? { selected: selectedModel(ctx)! } : {}), selectedLabel: 'the model in use',
        select: id => use(ctx, id), setDefault: id => saveStartupDefault(ctx.cwd, agentDir, id),
        load: id => loadNow(ctx, id), unload: () => unloadNow(ctx), tune, ...(hub ? { hub } : {}) });
    } finally { setStatus(ctx, undefined, 'warp-tune'); }
  };

  /** What `/warp info` shows: the selected model's state, the last request, and anything that blocks loading. */
  const info = async (ctx: ExtensionContext): Promise<string> => {
    const id = selectedModel(ctx);
    const config = id ? runtime.configurationFor(id) : undefined;
    const readiness = await inspectNativeReadiness(config);
    const loaded = loadedModel(), loading = runtime.loadingModel;
    const preload = catalogSettings(catalog.document).preload;
    const lines: string[] = [];
    if (config && id) {
      const { capabilities: caps, contextWindow, maxTokens } = config.model;
      const when = preload === 'always' || (preload === 'tui' && ctx.mode === 'tui') ? 'loads in the background when selected' : 'loads on the first prompt';
      const state = loaded === id ? `yes (load ${seconds(runtime.residentModel!.loadMs!)})` : loading === id ? 'loading now' : `no — ${loaded ? `${nameOf(loaded)} is loaded; ` : ''}it ${when}`;
      const used = ctx.getContextUsage()?.tokens;
      lines.push(`Warp · using ${nameOf(id)} · ${path.basename(config.artifactPath)}`,
        `  Loaded       ${state}`,
        `  Context      ${used === undefined || used === null ? 'unknown' : count(used)} of ${count(contextWindow)} tokens used · responses up to ${count(maxTokens)} tokens`,
        `  Model        tools ${caps.tools ? 'yes' : 'no'} · thinking ${caps.thinking ? caps.thinkingSwitchable ? 'yes (can be turned off)' : 'yes (always on)' : 'no'}`);
      const tuning = Object.entries(config.load?.tuning ?? {});
      if (tuning.length) lines.push(`  Tuning       ${tuning.map(([name, value]) => `${name} ${value}`).join(', ')}${((tunedOn) => tunedOn ? ` (measured on ${tunedOn})` : '')(catalog.document.models.find(entry => entry.id === id)?.tunedOn)}`);
    } else {
      lines.push(`Warp · no Warp model selected (Pi is using ${piModel(ctx) ?? 'no model'}) — ${catalog.configurations.length ? 'pick one with /warp models' : 'find one with /warp hub'}`);
      if (loaded) lines.push(`  Loaded       ${nameOf(loaded)}`);
    }
    const metrics = integration.state.current ?? integration.state.last;
    if (metrics) {
      const native = metrics.nativeStats;
      lines.push(`Last request · ${nameOf(metrics.model)} · ${metrics.status === 'running' ? 'running' : `${metrics.status} in ${count(Math.round(metrics.durationMs ?? 0))} ms`}`);
      const first = joined(metrics.firstTokenMs !== undefined && `${metrics.firstTokenMs.toFixed(0)} ms in Pi`, native?.ttftMs !== undefined && `${native.ttftMs.toFixed(0)} ms native`);
      const prefill = joined(native && `${count(native.prefillTokens)} tokens`, native?.prefillTokensPerSecond !== undefined && `${native.prefillTokensPerSecond.toFixed(0)} tok/s`,
        native && native.cacheHits > 0 && `reused ${count(native.cacheHits)} of ${count(native.inputTokens)} input tokens`);
      const decode = joined(native?.decodeTokensPerSecond !== undefined && `${native.decodeTokensPerSecond.toFixed(1)} tok/s native`,
        metrics.wallTokensPerSecond !== undefined && `${metrics.wallTokensPerSecond.toFixed(1)} tok/s in Pi`,
        native?.decodeWindows && `${(native.outputTokens / native.decodeWindows).toFixed(2)} tokens per decode window`);
      if (first) lines.push(`  First token  ${first}`);
      if (prefill) lines.push(`  Prefill      ${prefill}`);
      if (decode) lines.push(`  Decode       ${decode}`);
    }
    const blocked = readiness.checks.filter(check => !check.ok && (config || check.name !== 'Model file'));
    const manifest = readiness.manifest;
    lines.push(blocked.length ? 'Blocked:' : `Runtime · Sipp ${manifest?.versions?.['sipp-server'] ?? '?'}${manifest?.sourceRevision ? ` (${manifest.sourceRevision.slice(0, 7)}${manifest.sourceDirty ? ', dirty tree' : ''})` : ''} · ${readiness.checks.find(check => check.name === 'Platform')?.detail ?? 'platform unknown'} · ready`,
      ...blocked.map(check => `  ${check.name}: ${check.detail}`));
    const trace = traceProblem();
    if (trace) lines.push(trace);
    lines.push(`Models${id ? ' (● in use)' : ''}:`, service.models(loaded, id));
    return lines.join('\n');
  };

  const menus = createWarpMenus({
    service, loaded: loadedModel, loading: () => runtime.loadingModel, selected: selectedModel, piModel,
    run: (words, ctx) => run(words, ctx), info, use,
    download: (ctx, spec) => startDownload(ctx, [spec]), downloading: () => download && { label: download.label, ...(download.percent === undefined ? {} : { percent: download.percent }) },
    cancelDownload: () => download?.controller.abort(), status: (ctx, text) => setStatus(ctx, text, 'warp-fit'),
  });

  pi.on('session_shutdown', async event => {
    clearTimeout(preloadTimer);
    download?.controller.abort();
    try {
      // Quit ends the process and reload re-imports this code: release the model. A replaced session keeps it.
      if (event.reason === 'quit' || event.reason === 'reload') { await integration.dispose(); forgetResident(filename, runtime); }
      else await integration.detach();
    } finally { await clearActiveMarker?.(); clearActiveMarker = undefined; }
  });
  pi.on('session_start', async (_event, ctx) => {
    clearActiveMarker ??= await markPiActive(agentDir);
    completionContext = ctx;
    installAutocomplete(ctx);
    await refreshCatalog(ctx);
    if (initialError) ctx.ui.notify(initialError, 'warning');
    // Windows changed outside Pi (the shell, setup) apply at the next /reload.
    const updated = await syncCompaction().catch(error => { ctx.ui.notify(`Warp could not update Pi's compaction limits: ${error instanceof Error ? error.message : String(error)}`, 'warning'); return []; });
    if (updated.length) ctx.ui.notify(`Warp updated Pi's compaction limits for ${updated.map(nameOf).join(', ')} to fit their context windows. Run /reload to apply them.`, 'info');
    // One short line at startup; /warp models shows each problem in full with its fix.
    if (catalog.errors.length) {
      const reasons = catalog.errors.map(error => `${error.id} (${error.message.startsWith('Model file not found') ? 'file not found' : error.message.split(/(?<=\.)\s/)[0]})`);
      ctx.ui.notify(`Warp: ${reasons.length === 1 ? 'a model needs' : `${reasons.length} models need`} attention: ${reasons.join(', ')}. See /warp models.`, 'warning');
    }
    // Pi's placeholder when it found no usable model; select the Warp model it would have restored.
    const intended = !ctx.model || ctx.model.provider === 'unknown' ? intendedModel(ctx) : undefined;
    if (intended) {
      try { if (!await pi.setModel(toPiModel(intended))) throw new Error('Pi refused the switch'); }
      catch (error) { notify(ctx, `Warp could not restore ${nameOf(intended.id)}: ${error instanceof Error ? error.message : String(error)}`, 'warning'); }
    }
    if (ctx.model?.provider === 'warp') {
      warnCompaction(ctx, ctx.model.id);
      schedulePreload(ctx, ctx.model.id, 0);
    }
    showSelection(ctx);
  });
  pi.on('model_select', async (event, ctx) => {
    if (event.model.provider !== 'warp') {
      // Another provider does not need the GPU; free it for other work.
      clearTimeout(preloadTimer);
      setStatus(ctx, undefined);
      if (ctx.isIdle()) await runtime.release();
      return;
    }
    showSelection(ctx, event.model.id);
    warnCompaction(ctx, event.model.id);
    // Debounced so cycling through models does not start and abandon loads. A model passed over while cycling
    // must not load after all, evicting the one selected now.
    clearTimeout(preloadTimer);
    if (ctx.isIdle() && !runtime.isResident(event.model.id)) schedulePreload(ctx, event.model.id, 1500);
  });
  // A first prompt loads the model lazily; the footer catches up once the turn ends.
  pi.on('agent_end', async (_event, ctx) => { showSelection(ctx); });

  pi.registerCommand('warp', { description: 'Local Warp models: select one, find one on Hugging Face, adjust the selected model',
    getArgumentCompletions: prefix => completeWarpArgument(prefix, service, hints(completionContext)), handler: async (args, ctx) => {
    activeContext = ctx;
    completionContext = ctx;
    try {
      await refreshCatalog(ctx);
      const words = tokenizeWarpArguments(args);
      const [command, ...rest] = words;
      if (!command) { if (ctx.hasUI) await menus.main(ctx); else notify(ctx, warpUsage); return; }
      if (!warpSubcommands.some(entry => entry.name === command)) throw new Error(`Unknown /warp command "${command}". Run /warp for the menu or /warp help for the reference.`);
      if (command === 'hub' && rest[0] === 'cancel') { cancelDownload(ctx); return; }
      if (command === 'hub' && rest[0]?.includes('/')) { startDownload(ctx, rest); return; }
      if (command === 'hub' && rest.length && ctx.hasUI) { await menus.hub(ctx, rest.join(' ')); return; }
      // Without arguments, a subcommand opens its menu.
      if (!rest.length && ctx.hasUI && menus.has(command)) { await menus.open(command, ctx); return; }
      notify(ctx, command === 'info' && !rest.length ? await info(ctx) : await run(words, ctx));
    } catch (error) { notify(ctx, error instanceof Error ? error.message : String(error), 'error'); }
    // Every path, including menus that return early, may have set up a model or changed a window.
    finally { activeContext = undefined; await applyCompactionLimits(ctx); }
  } });
  return { runtime, integration };
}
