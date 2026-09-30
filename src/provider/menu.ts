import path from 'node:path';
import type { ExtensionCommandContext } from '@earendil-works/pi-coding-agent';
import { defaultOrg, searchModels, type HubRepo } from '../hub/hf-api.js';
import { insideModelsDir, listLocalModels, type LocalModel } from '../hub/models-dir.js';
import { modelsDir } from '../runtime/paths.js';
import { columnWidth, modelStatus, preloadModes, presets, settingNames, tuningValues, warpUsage, type WarpCatalogService } from './commands.js';
import { modelSettings, tuningGuidance, tuningSummary } from './config-options.js';
import { windowCandidates } from '../runtime/tune.js';

/** What the menus need from the extension that owns the catalog, the runtime and Pi's model selection. */
export interface WarpMenuHost {
  service: WarpCatalogService;
  /** The model whose endpoint is loaded, and the one a preload is loading. */
  loaded(): string | undefined;
  loading(): string | undefined;
  /** The Warp model Pi is using, and Pi's model as `provider/id` when it is not a Warp model. */
  selected(ctx: ExtensionCommandContext): string | undefined;
  piModel(ctx: ExtensionCommandContext): string | undefined;
  run(words: string[], ctx: ExtensionCommandContext): Promise<string>;
  info(ctx: ExtensionCommandContext): Promise<string>;
  use(ctx: ExtensionCommandContext, id: string): Promise<void>;
  download(ctx: ExtensionCommandContext, spec: string): void;
  downloading(): { label: string; percent?: number } | undefined;
  cancelDownload(): void;
  status(ctx: ExtensionCommandContext, text: string | undefined): void;
}

/** Menu rows: a name column, then what the row does or holds; a name wider than the column still keeps two spaces. */
const row = (name: string, text: string, width = 16) => `${name.padEnd(width)}${name.length + 2 > width ? '  ' : ''}${text}`;

async function pick<T>(ctx: ExtensionCommandContext, title: string, rows: Array<[label: string, value: T]>): Promise<T | undefined> {
  const labels = rows.map(([label]) => label);
  const picked = await ctx.ui.select(title, labels);
  return picked === undefined ? undefined : rows[labels.indexOf(picked)]?.[1];
}
async function ask(ctx: ExtensionCommandContext, title: string, placeholder?: string): Promise<string | undefined> {
  const value = (await ctx.ui.input(title, placeholder))?.trim().replace(/^"(.*)"$/, '$1');
  return value ? value : undefined;
}

/** Downloaded `.uma` files the catalog does not list yet. */
export async function uncataloguedModels(service: WarpCatalogService): Promise<LocalModel[]> {
  const known = new Set(service.catalog.document.models.map(entry => path.resolve(path.dirname(service.filename), entry.artifactPath).toLowerCase()));
  return (await listLocalModels(modelsDir(service.settings().modelsDir))).filter(model => !model.partial && !known.has(model.path.toLowerCase()));
}
const folder = (service: WarpCatalogService) => modelsDir(service.settings().modelsDir);

let repoCache: { at: number; repos: Promise<HubRepo[]> } | undefined;
/** Repositories in the default organization, cached for five minutes; an unreachable Hub yields none. */
export function defaultRepos(): Promise<HubRepo[]> {
  if (!repoCache || Date.now() - repoCache.at > 300_000) {
    const repos = searchModels({ signal: AbortSignal.timeout(8000) }).catch(() => { repoCache = undefined; return []; });
    repoCache = { at: Date.now(), repos };
  }
  return repoCache.repos;
}

/** Settings whose change refits the window, so saving them loads the model once. UMA tunables refit a fitted window. */
function refits(name: string, fitted: boolean, reset: boolean): boolean {
  const when = modelSettings[name]?.refits ?? 'fitted';
  return when === 'set' || (when === 'fitted' && fitted) || (when === 'reset' && reset);
}

export function createWarpMenus(host: WarpMenuHost) {
  const { service } = host;
  const notify = (ctx: ExtensionCommandContext, text: string, level: 'info' | 'warning' | 'error' = 'info') => ctx.ui.notify(text, level);
  const ready = (id: string) => service.catalog.configurations.some(config => config.model.id === id);
  const state = (id: string) => host.loaded() === id ? 'loaded' : host.loading() === id ? 'loading' : 'not loaded';
  const file = (id: string) => path.basename(service.catalog.document.models[service.resolve(id)]!.artifactPath);
  /** Who Pi is using, for titles: a Warp model by name, another provider's model, or nothing. */
  const using = (ctx: ExtensionCommandContext) => {
    const selected = host.selected(ctx);
    return selected ? service.nameOf(selected) : host.piModel(ctx) ?? 'no model';
  };

  /** Runs a catalog change that loads the model to fit its window, showing that the GPU is busy meanwhile. */
  async function fitting(ctx: ExtensionCommandContext, label: string, words: string[]): Promise<string> {
    host.status(ctx, `Warp · fitting ${label} to the GPU…`);
    try { return await host.run(words, ctx); } finally { host.status(ctx, undefined); }
  }

  /** Sets up a local file, fitting its window to the GPU or taking a stated one, and selects it. Returns the selection. */
  async function setUp(ctx: ExtensionCommandContext, filename: string): Promise<string | undefined> {
    if (!filename.toLowerCase().endsWith('.uma')) { notify(ctx, `${filename} is not a .uma file.`, 'error'); return undefined; }
    const mode = await pick(ctx, `Set up ${path.basename(filename)} · context window`, [['Fit it to the GPU (loads it once to measure)', 'fit'], ['Enter a window in tokens…', 'state']]);
    if (mode === undefined) return undefined;
    let words = ['models', filename];
    if (mode === 'state') {
      const tokens = await ask(ctx, 'Context window in tokens', '32768');
      if (tokens === undefined) return undefined;
      words = [...words, '--context', tokens];
    }
    notify(ctx, mode === 'fit' ? await fitting(ctx, path.basename(filename), words) : await host.run(words, ctx));
    return host.selected(ctx);
  }

  async function use(ctx: ExtensionCommandContext, id: string): Promise<string | undefined> {
    if (!ready(id)) { notify(ctx, `${service.nameOf(id)} needs attention: ${service.catalog.errors.find(error => error.id === id)?.message ?? 'unavailable'}`, 'error'); return undefined; }
    if (host.selected(ctx) === id) { notify(ctx, `Already using ${service.nameOf(id)}.`); return id; }
    await host.use(ctx, id);
    notify(ctx, `Using ${service.nameOf(id)}.`);
    return id;
  }

  /** The name column of model lists, shared by set-up model names and downloaded file names. */
  const nameWidth = (downloads: LocalModel[]) => columnWidth([...service.catalog.document.models.map((_entry, index) => service.name(index)), ...downloads.map(model => path.basename(model.path))], 30);

  /** (1) Select a local model: set-up models, then downloaded files, then add and remove. Returns the selection. */
  async function models(ctx: ExtensionCommandContext): Promise<string | undefined> {
    const selected = host.selected(ctx), loaded = host.loaded();
    const downloads = await uncataloguedModels(service).catch(() => []);
    const width = nameWidth(downloads);
    type Choice = { kind: 'model'; id: string } | { kind: 'file'; path: string } | { kind: 'add' | 'unlist' | 'delete' };
    const rows: Array<[string, Choice]> = [
      ...service.catalog.document.models.map((entry, index): [string, Choice] =>
        [`${entry.id === selected ? '● ' : '  '}${row(service.name(index), modelStatus(service.catalog, index, loaded), width)}`, { kind: 'model', id: service.idAt(index) }]),
      ...downloads.map((model): [string, Choice] => [`  ${row(path.basename(model.path), `downloaded, not set up · ${(model.size / 2 ** 30).toFixed(2)} GB${model.source ? ` · ${model.source.repo}` : ''}`, width)}`, { kind: 'file', path: model.path }]),
      ['  Add a file…', { kind: 'add' }],
      ...(service.catalog.document.models.length ? [['  Unlist a model…', { kind: 'unlist' }] as [string, Choice]] : []),
      ...(downloads.length || service.catalog.document.models.some((_entry, index) => insideModelsDir(folder(service), service.artifactAt(index)))
        ? [['  Delete a downloaded model…', { kind: 'delete' }] as [string, Choice]] : []),
    ];
    const choice = await pick(ctx, `Models · Pi is using ${using(ctx)}`, rows);
    if (!choice) return undefined;
    if (choice.kind === 'model') return use(ctx, choice.id);
    if (choice.kind === 'unlist') { await unlist(ctx); return undefined; }
    if (choice.kind === 'delete') { await deleteDownloaded(ctx, downloads); return undefined; }
    const filename = choice.kind === 'file' ? choice.path : await ask(ctx, 'Path to a .uma file', 'D:\\models\\model.uma');
    if (!filename) return undefined;
    return setUp(ctx, filename);
  }

  async function unlist(ctx: ExtensionCommandContext): Promise<void> {
    const id = await pick(ctx, 'Unlist which model? Its file is kept.', service.catalog.document.models.map((entry, index): [string, string] =>
      [`${entry.id === host.selected(ctx) ? '● ' : '  '}${row(service.name(index), path.basename(entry.artifactPath), nameWidth([]))}`, service.idAt(index)]));
    if (!id) return;
    if (!await ctx.ui.confirm(`Unlist ${service.nameOf(id)}?`, `${file(id)} is kept; set it up again from /warp models.`)) return;
    notify(ctx, await host.run(['models', 'unlist', id], ctx));
  }

  /** Downloaded models, set up or not, and their files; deleting frees the disk space. */
  async function deleteDownloaded(ctx: ExtensionCommandContext, downloads: LocalModel[]): Promise<void> {
    const width = nameWidth(downloads);
    const rows: Array<[string, { reference: string; name: string; file: string }]> = [
      ...service.catalog.document.models.flatMap((entry, index) => insideModelsDir(folder(service), service.artifactAt(index))
        ? [[`${entry.id === host.selected(ctx) ? '● ' : '  '}${row(service.name(index), path.basename(entry.artifactPath), width)}`,
          { reference: service.idAt(index), name: service.name(index), file: service.artifactAt(index) }] as [string, { reference: string; name: string; file: string }]] : []),
      ...downloads.map((model): [string, { reference: string; name: string; file: string }] =>
        [`  ${row(path.basename(model.path), `downloaded, not set up · ${(model.size / 2 ** 30).toFixed(2)} GB`, width)}`, { reference: path.basename(model.path), name: path.basename(model.path), file: model.path }]),
    ];
    const chosen = await pick(ctx, 'Delete which downloaded model from disk?', rows);
    if (!chosen) return;
    if (!await ctx.ui.confirm(`Delete ${chosen.name}?`, `${chosen.file} is deleted from disk and removed from Warp. /warp hub downloads it again.`)) return;
    notify(ctx, await host.run(['models', 'delete', chosen.reference], ctx));
  }

  /** Explains a setting, offers its allowed values, and saves the choice for the model on the page. */
  async function editSetting(ctx: ExtensionCommandContext, id: string, name: string): Promise<void> {
    const entry = service.catalog.document.models[service.resolve(id)]!;
    notify(ctx, await service.describeOption(id, name));
    const custom = Symbol('custom'), reset = Symbol('reset');
    const presets: Record<string, Array<[string, string | symbol]>> = {
      context: [['Enter a window in tokens…', custom], [`Fit to the GPU again (vram ${entry.vramFraction ?? 0.75})`, reset]],
      vram: [['0.5', '0.5'], ['0.75 (default)', '0.75'], ['0.9', '0.9'], ['Another fraction…', custom]],
      'max-tokens': [['auto — a quarter of the context, at most 16,384', 'auto'], ['Enter a limit…', custom]],
      'kv-cache-bytes': [['0 — off, fastest decode (default)', '0'], ['auto — Sipp sizes the pool', 'auto'], ['Enter a size (e.g. 1GiB)…', custom]],
      'host-memory': [['1GiB (default)', reset], ['2GiB', '2GiB'], ['4GiB', '4GiB'], ['Enter a size…', custom]],
      gpu: [['0 (default)', reset], ['Enter a CUDA device number…', custom]],
      path: [['Enter a path…', custom]],
    };
    const domain = service.catalog.configurations.find(value => value.model.id === id)?.metadata.tuningDomains[name];
    if (domain) {
      const labels = tuningGuidance(service.catalog.configurations.find(value => value.model.id === id)!.metadata, name)?.values ?? {};
      const values = tuningValues(name, domain);
      presets[name] = [[`${domain.default} — UMA default`, reset],
        ...values.filter(value => value !== domain.default).map((value): [string, string] => [labels[value] ? `${value} — ${labels[value]}` : String(value), String(value)]),
        ...(values.length < domain.maximum - domain.minimum + 1 ? [[`Enter a value (${domain.minimum}..${domain.maximum})…`, custom] as [string, symbol]] : [])];
    }
    const choice = await pick(ctx, `${service.nameOf(id)} · ${name}: ${service.settingValue(id, name)}`, presets[name] ?? []);
    if (choice === undefined) return;
    let words: string[];
    if (choice === reset) words = ['config', '--model', id, name, 'reset'];
    else {
      const value = choice === custom ? await ask(ctx, `New ${name} for ${service.nameOf(id)}`, service.settingValue(id, name)) : choice as string;
      if (value === undefined) return;
      words = ['config', '--model', id, name, value];
    }
    const refit = refits(name, entry.vramFraction !== undefined || name === 'vram', choice === reset);
    if (refit && !await ctx.ui.confirm(`Refit ${service.nameOf(id)}?`, 'Fitting loads the model once to measure the window, and unloads the current model first.')) return;
    notify(ctx, refit ? await fitting(ctx, service.nameOf(id), words) : await host.run(words, ctx));
  }

  /** Offers the presets with what each sets, and applies one; every preset refits the window. */
  async function applyPreset(ctx: ExtensionCommandContext, id: string): Promise<void> {
    const preset = await pick(ctx, `${service.nameOf(id)} · preset`, Object.entries(presets).map(([name, summary]): [string, string] => [row(name, summary, 10), name]));
    if (!preset) return;
    if (!await ctx.ui.confirm(`Apply ${preset} to ${service.nameOf(id)}?`, 'It refits the context window: Warp loads the model once to measure it, unloading the current model first.')) return;
    notify(ctx, await fitting(ctx, service.nameOf(id), ['config', '--model', id, 'preset', preset]));
  }

  /** Measures each decode window, one load apiece, and keeps the fastest; the footer shows progress. */
  async function tune(ctx: ExtensionCommandContext, id: string): Promise<void> {
    const domain = service.catalog.configurations.find(value => value.model.id === id)!.metadata.tuningDomains.window!;
    const loads = windowCandidates(domain).length;
    if (!await ctx.ui.confirm(`Tune ${service.nameOf(id)} for this GPU?`, `Warp loads it ${loads} times (windows ${windowCandidates(domain).join(', ')}) and times a fixed reply at each, then keeps the fastest that writes the same text. The current model is unloaded first. Large models take several minutes per load.`)) return;
    notify(ctx, await host.run(['config', '--model', id, 'tune'], ctx));
  }

  /** (3) Settings of one model, named in the title; changes return here so several can be made in a row. */
  async function settingsPage(ctx: ExtensionCommandContext, first: string): Promise<void> {
    let id = first;
    while (true) {
      if (!service.catalog.document.models.some(entry => entry.id === id)) return;
      const config = service.catalog.configurations.find(value => value.model.id === id);
      const domains = config?.metadata.tuningDomains ?? {};
      const tuning = Object.keys(domains).sort();
      const tunable = !!domains.window && domains.window.minimum < domains.window.maximum;
      type Action = { kind: 'setting' | 'tuning'; name: string } | { kind: 'load' | 'unload' | 'default' | 'details' | 'switch' | 'preset' | 'tune' };
      const rows: Array<[string, Action]> = [
        ...settingNames.map((name): [string, Action] => [row(name, `${service.settingValue(id, name)}${name === 'path' ? '' : ` — ${modelSettings[name]!.summary}`}`), { kind: 'setting', name }]),
        // Tunables the UMA fixes can only be explained; the rest are edited like any setting.
        ...tuning.map((name): [string, Action] => [row(name, `${service.settingValue(id, name)} — ${tuningSummary(config!.metadata, name)}`),
          { kind: domains[name]!.minimum === domains[name]!.maximum ? 'tuning' : 'setting', name }]),
        ...(config ? [['Apply a preset (speed, context, default)…', { kind: 'preset' }] as [string, Action]] : []),
        ...(config && tunable ? [['Tune for this GPU (measures each decode window)…', { kind: 'tune' }] as [string, Action]] : []),
        ...(config ? [host.loaded() === id ? ['Unload it from the GPU', { kind: 'unload' }] : ['Load it now', { kind: 'load' }]] as Array<[string, Action]> : []),
        ...(config ? [["Make it Pi's startup model", { kind: 'default' }] as [string, Action]] : []),
        ['Details (metadata, file origin, Pi model ID)', { kind: 'details' }],
        ['Switch model…', { kind: 'switch' }],
      ];
      const title = `Settings · ${service.nameOf(id)} (${file(id)}) · ${host.selected(ctx) === id ? 'selected' : 'not selected'} · ${config ? state(id) : 'needs attention'}`;
      const action = await pick(ctx, title, rows);
      if (!action) return;
      if (action.kind === 'switch') { id = await models(ctx) ?? id; continue; }
      if (action.kind === 'details') { notify(ctx, await service.details(id, host.loaded())); continue; }
      if (action.kind === 'tuning') { notify(ctx, await service.describeOption(id, action.name)); continue; }
      if (action.kind === 'preset') { await applyPreset(ctx, id); continue; }
      if (action.kind === 'tune') { await tune(ctx, id); continue; }
      if (action.kind === 'setting') { await editSetting(ctx, id, action.name); continue; }
      notify(ctx, await host.run(['config', '--model', id, action.kind], ctx));
      if (action.kind !== 'default') return;
    }
  }

  /** (2) Find models on Hugging Face and download one; setting it up happens in the models picker. */
  async function hub(ctx: ExtensionCommandContext, query?: string): Promise<void> {
    const running = host.downloading();
    const repos = query === undefined ? await defaultRepos() : await searchModels({ search: query, signal: AbortSignal.timeout(15_000) });
    type Choice = { kind: 'cancel' | 'search' | 'enter' } | { kind: 'repo'; id: string };
    const rows: Array<[string, Choice]> = [
      ...(running ? [[`Cancel downloading ${running.label}${running.percent === undefined ? '' : ` (${running.percent}%)`}`, { kind: 'cancel' }] as [string, Choice]] : []),
      ['Search…', { kind: 'search' }],
      ...repos.map((repo): [string, Choice] => [row(repo.id, repo.files.join(', '), 34), { kind: 'repo', id: repo.id }]),
      ['Enter a repository (org/repo)…', { kind: 'enter' }],
    ];
    const heading = query === undefined ? `Hugging Face · ${defaultOrg}${repos.length ? '' : ' (no .uma repositories yet)'}` : `Hugging Face · "${query}" in ${defaultOrg}${repos.length ? '' : ' (no matches)'}`;
    const choice = await pick(ctx, heading, rows);
    if (!choice) return;
    if (choice.kind === 'cancel') { host.cancelDownload(); return; }
    if (choice.kind === 'search') {
      const next = await ask(ctx, `Search ${defaultOrg} on Hugging Face`, 'model name');
      if (next) await hub(ctx, next);
      return;
    }
    const spec = choice.kind === 'repo' ? choice.id : await ask(ctx, 'Hugging Face repository', 'org/repo or org/repo/file.uma');
    if (spec) host.download(ctx, spec);
  }

  const flows: Record<string, (ctx: ExtensionCommandContext) => Promise<void>> = {
    models: async ctx => { await models(ctx); },
    hub: async ctx => hub(ctx),
    config: async ctx => {
      let id = host.selected(ctx);
      if (!id || !service.catalog.document.models.some(entry => entry.id === id)) {
        notify(ctx, `Pi is using ${using(ctx)}, not a Warp model — pick a Warp model to configure.`);
        id = await models(ctx);
        if (!id) return;
      }
      await settingsPage(ctx, id);
    },
    info: async ctx => notify(ctx, await host.info(ctx)),
    help: async ctx => notify(ctx, warpUsage),
    prefs: async ctx => {
      const prefs = service.settings();
      const which = await pick(ctx, 'Warp preferences (all models)', [[row('preload', `${prefs.preload} — ${preloadModes[prefs.preload]}`), 'preload'],
        [row('models-dir', modelsDir(prefs.modelsDir)), 'models-dir']]);
      if (which === 'preload') {
        const mode = await pick(ctx, 'Load the selected model before its first prompt', Object.entries(preloadModes).map(([name, text]): [string, string] => [row(name, text), name]));
        if (mode) notify(ctx, await host.run(['prefs', 'preload', mode], ctx));
      } else if (which === 'models-dir') {
        const choice = await pick(ctx, `Models folder: ${modelsDir(prefs.modelsDir)}`, [['Choose a folder…', 'set'], ['Reset to the default (~/.sipp/models)', 'reset']]);
        const directory = choice === 'set' ? await ask(ctx, 'Models folder', modelsDir(prefs.modelsDir)) : choice;
        if (directory) notify(ctx, await host.run(['prefs', 'models-dir', directory], ctx));
      }
    },
  };

  /** The Warp menu; its title says which model Pi is using and whether it is loaded. */
  async function main(ctx: ExtensionCommandContext): Promise<void> {
    const selected = host.selected(ctx);
    const running = host.downloading();
    const title = selected ? `Warp · using ${service.nameOf(selected)} (${state(selected)})` : `Warp · no Warp model selected (Pi is using ${host.piModel(ctx) ?? 'no model'})`;
    const rows: Array<[string, string]> = [
      [row('models', 'Select a local model'), 'models'],
      [row('hub', running ? `Downloading ${running.label}${running.percent === undefined ? '' : ` ${running.percent}%`} — open to cancel` : 'Find and download models from Hugging Face'), 'hub'],
      [row('config', selected ? `Settings for ${service.nameOf(selected)}` : 'Settings of a model (pick one first)'), 'config'],
      [row('info', 'Status and last-request speed'), 'info'],
      [row('prefs', 'Preload and models folder'), 'prefs'],
      [row('help', 'Command reference'), 'help'],
    ];
    const command = await pick(ctx, title, rows);
    if (command) await flows[command]!(ctx);
  }

  return { main, hub, open: (command: string, ctx: ExtensionCommandContext) => flows[command]?.(ctx), has: (command: string) => command in flows };
}
