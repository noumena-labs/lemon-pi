import path from 'node:path';
import { SettingsManager } from '@earendil-works/pi-coding-agent';
import { catalogSettings, readCatalog, saveCatalog, newEntry, type CatalogDocument, type CatalogEntry, type CatalogSettings, type WarpCatalog } from './catalog.js';
import { assertLocalArtifactPath, loadSettings, parseConfiguration, validateTuning } from './models.js';
import { highIsDefault, readUmaMetadata, type UmaMetadata } from '../runtime/uma.js';
import { defaultVramFraction } from '../runtime/fitting.js';
import { chooseTrial, currentGpuKey, measureTuning, readTuneRecords, saveTuneRecord, windowCandidates, type TuneOptions } from '../runtime/tune.js';
import { modelSettings, tuningGuidance, tuningSummary } from './config-options.js';
import { modelsDir } from '../runtime/paths.js';
import { evictableReserveBytes, type GpuInfo } from '../runtime/sipp.js';
import type { UmaFile } from '../hub/hf-api.js';
import type { DownloadProgress } from '../hub/download.js';
import { deleteArtifact, insideModelsDir, listLocalModels, readSidecar } from '../hub/models-dir.js';
import { downloadingProcess } from '../hub/download.js';
import { describeCandidate, fitVerdict, hubText, previewCandidate, pullCandidate, resolvePull } from '../hub/pull.js';

/**
 * The `/warp` subcommands, in menu order. Three jobs lead: select a local model, find models on Hugging
 * Face, and adjust settings. `more` marks those that take further arguments.
 */
export const warpSubcommands: ReadonlyArray<{ name: string; summary: string; more: boolean }> = [
  { name: 'models', summary: 'Manage local models (pick one with /model)', more: true },
  { name: 'hub', summary: 'Find and download models from Hugging Face', more: true },
  { name: 'config', summary: 'Settings: the selected model, and global ones', more: true },
  { name: 'info', summary: 'Status, GPU memory and last-request speed', more: false },
  { name: 'help', summary: 'Command reference', more: false },
];

export const warpUsage = `Warp — local .uma models. Pi's /model lists every Warp model; /warp manages them.

Models
  /warp models                       List local models and their state
  /warp models <model>               Use a model (by number, name or file)
  /warp models add <file.uma>        Set up a .uma file from anywhere
  /warp models unlist <model>        Take a model off the list; its file is kept
  /warp models delete <model>        Delete a downloaded model from disk

Hugging Face
  /warp hub [<query>]                Find .uma models (noumenalabs)
  /warp hub <org/repo>               Download one; it is set up and selected when it finishes
  /warp hub cancel                   Stop the running download (the partial file is kept)

Settings
  /warp config                       The selected model's settings and the global ones
  /warp config <setting> [<value> | reset]
  /warp config global                Global settings: preload, models-dir, gpu-reserve
  /warp config load | unload         Load the model now (fitting its window), or free the GPU
  /warp config tune                  Measure decode windows on this GPU; keep the fastest
  /warp config preset speed | context | default
  /warp config default | details     Make it Pi's startup model · show its metadata
  --model <model> configures a model other than the selected one.

Status
  /warp info                         The selected model, GPU memory, last request

Any subcommand without arguments opens a menu. From a shell: lemon-pi <command>.`;

/** Pi's startup model, saved in the agent directory's settings.json. */
export async function saveStartupDefault(cwd: string, agentDir: string, id: string): Promise<void> {
  const settings = SettingsManager.create(cwd, agentDir);
  settings.setDefaultModelAndProvider('warp', id); await settings.flush();
  if (settings.drainErrors().length) throw new Error('Pi could not save the startup default');
}

export const preloadModes: Record<string, string> = {
  tui: 'in the interactive terminal (default)',
  always: 'also in RPC and print modes',
  off: 'on the first prompt only',
};
const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(2)} GiB`;
/** Settings that apply to every model, saved under `settings` in warp.json. */
export const globalSettings: Record<string, { summary: string; what: string; defaults: string; allowed: string }> = {
  preload: {
    summary: 'when the selected model loads',
    what: 'When the selected Warp model starts loading before its first prompt: tui (in the interactive terminal), always (also in RPC and print modes), or off (on the first prompt).',
    defaults: 'tui', allowed: 'tui, always or off',
  },
  'models-dir': {
    summary: 'where downloads are stored',
    what: "Where /warp hub stores downloaded models; every complete .uma there is listed in Pi's /model. SIPP_MODELS_DIR overrides it.",
    defaults: '~/.sipp/models', allowed: 'a folder',
  },
  'gpu-reserve': {
    summary: 'GPU memory left free for other apps',
    what: 'GPU memory Warp leaves free beside a loaded model, taken from what is free when it loads (memory other applications already use is not counted again). Less reserve fits larger models and windows; too little lets Windows page the model out when other applications grow, which slows decode sharply.',
    defaults: `auto: ${gib(evictableReserveBytes)} on a Windows desktop GPU, Sipp's own reserve elsewhere`, allowed: 'auto, or a size of at least 512MiB such as 768MiB or 1GiB',
  },
};
export const globalSettingNames = Object.keys(globalSettings);
export const settingNames = Object.keys(modelSettings);

/** A record's own entry. Setting names are typed by people, and `constructor` must not find Object's. */
const own = <T>(record: Record<string, T>, key: string): T | undefined => Object.hasOwn(record, key) ? record[key] : undefined;
const count = (value: number) => value.toLocaleString('en-US');
const gibibytes = gib;
/** A name column as wide as its longest name, with two spaces before the next column. */
export const columnWidth = (names: string[], minimum = 16) => Math.max(minimum, ...names.map(name => name.length + 2));

/** One short line per model: whether it can be used, its window and its file. */
export function modelStatus(catalog: WarpCatalog, index: number, loaded?: string): string {
  const entry = catalog.document.models[index]!;
  const config = catalog.configurations.find(value => value.model.id === entry.id);
  if (!config) return `needs attention: ${catalog.errors.find(value => value.index === index)?.message ?? 'unavailable'}`;
  const window = config.pendingFit ? 'context fitted at first load' : `context ${count(config.model.contextWindow)}`;
  return `${config.model.id === loaded ? 'loaded · ' : ''}${window} · ${path.basename(entry.artifactPath)}`;
}

export function tokenizeWarpArguments(input: string): string[] {
  const tokens: string[] = [];
  let word = '', quoted = false, started = false;
  for (const char of input) {
    if (char === '"') { quoted = !quoted; started = true; continue; }
    if (/\s/.test(char) && !quoted) { if (started) { tokens.push(word); word = ''; started = false; } continue; }
    word += char; started = true;
  }
  if (quoted) throw new Error('Unclosed quote in Warp command');
  if (started) tokens.push(word);
  return tokens;
}

function positive(value: string, name: string): number {
  const number = Number(value);
  if (!Number.isSafeInteger(number) || number <= 0) throw new Error(`${name} requires a positive integer`);
  return number;
}
function unsigned(value: string, name: string): number {
  const number = Number(value);
  if (!Number.isSafeInteger(number) || number < 0) throw new Error(`${name} requires an unsigned integer`);
  return number;
}
const byteUnits: Record<string, number> = { b: 1, kb: 1e3, mb: 1e6, gb: 1e9, kib: 2 ** 10, mib: 2 ** 20, gib: 2 ** 30 };
/** Byte counts accept a unit: `2GiB`, `512MiB`, or plain bytes. */
export function parseBytes(value: string, name: string): number {
  const match = /^(\d+(?:\.\d+)?)\s*([kmg]i?b|b)?$/i.exec(value.trim());
  const bytes = match ? Math.floor(Number(match[1]) * byteUnits[(match[2] ?? 'b').toLowerCase()]!) : NaN;
  if (!Number.isSafeInteger(bytes) || bytes < 0) throw new Error(`${name} requires a byte count such as 2GiB, 512MiB or 1073741824`);
  return bytes;
}
function fraction(value: string): number {
  const number = Number(value);
  if (!Number.isFinite(number) || !(number > 0 && number <= 1)) throw new Error('vram requires a fraction above 0 and at most 1');
  return number;
}
/** `null` resets a load setting, or one UMA tunable, to its default. */
export interface ModelChanges { context?: number; vram?: number; artifactPath?: string;
  kvCacheBytes?: number | 'auto' | null; hostMemoryBytes?: number | null; gpu?: number | null;
  tuning?: Record<string, number | null>;
  /** The GPU a tune measured `tuning` on; a hand-set tunable clears it. */
  tunedOn?: string }

/** Named sets of load settings, applied as ordinary edits: nothing is resolved at load. */
export const presets = {
  speed: 'fastest decode: prefix pool off, f16 KV, and the decode window /warp config tune measured fastest on this GPU',
  context: 'largest window: all the GPU memory Warp may use, prefix pool off, and q8_0 KV where the UMA offers it (can change output)',
  default: 'defaults: vram 0.75, prefix pool off, 1 GiB host memory, and the UMA defaults for every tunable',
} as const;
export type PresetName = keyof typeof presets;

/** The values of a tunable worth offering: all of a small domain, else the default, the bounds and the powers of two between. */
export function tuningValues(name: string, domain: { minimum: number; maximum: number; default: number }): number[] {
  if (domain.maximum - domain.minimum <= 8) return Array.from({ length: domain.maximum - domain.minimum + 1 }, (_, index) => domain.minimum + index);
  return name === 'window' ? windowCandidates(domain) : [...new Set([domain.minimum, domain.default, domain.maximum])].sort((a, b) => a - b);
}

/** A tunable set to its UMA default is the same as leaving it out, so it is left out. */
function withoutDefaults(tuning: Record<string, number>, metadata: UmaMetadata): Record<string, number | null> {
  return Object.fromEntries(Object.entries(tuning).map(([name, value]) => [name, metadata.tuningDomains[name]?.default === value ? null : value]));
}
/** Load settings that change the fitted window; setting one refits a fitted entry at its next load. */
const sizingSettings = ['kvCacheBytes', 'gpu'] as const;
/** `--context N` states the window; `--vram F` fits it with another share. */
export function parseAddFlags(args: string[]): ModelChanges {
  const changes: ModelChanges = {};
  const seen = new Set<string>();
  for (let index = 0; index < args.length; index += 2) {
    const flag = args[index], value = args[index + 1];
    if (!flag?.startsWith('--') || value === undefined || value.startsWith('--') || seen.has(flag)) throw new Error(`Invalid or repeated option ${flag ?? ''}; run /warp help`);
    seen.add(flag);
    if (flag === '--context') changes.context = positive(value, flag);
    else if (flag === '--vram') changes.vram = fraction(value);
    else throw new Error(`Unknown option ${flag}; use --context <tokens> or --vram <fraction>`);
  }
  if (changes.context !== undefined && changes.vram !== undefined) throw new Error('Use either --context or --vram');
  return changes;
}

export interface CatalogServiceOptions {
  measure?: typeof measureTuning;
  /** The GPU tuning results are keyed by; reading it loads Sipp. */
  gpuKey?: (ordinal?: number) => Promise<string>;
  maintenance?: <T>(action: () => Promise<T>) => Promise<T>;
  persist?: (document: CatalogDocument, previous: WarpCatalog) => Promise<WarpCatalog>;
}
/** Catalog operations shared by Pi dialogs, slash arguments, setup and the shell CLI. */
export class WarpCatalogService {
  constructor(readonly filename: string, private current: WarpCatalog, private options: CatalogServiceOptions = {}) {}
  get catalog() { return this.current; }
  adopt(next: WarpCatalog) { this.current = next; }
  async reload() { this.current = await readCatalog(this.filename); return this.current; }
  private async commit(models: CatalogEntry[], settings = this.current.document.settings) {
    // Settings with nothing left in them are dropped, so warp.json keeps only what was set.
    const document: CatalogDocument = { ...this.current.document, models };
    if (settings && Object.keys(settings).length) document.settings = settings; else delete document.settings;
    this.current = await (this.options.persist ?? ((next, previous) => saveCatalog(this.filename, next, previous)))(document, this.current);
    return this.current;
  }
  settings() { return catalogSettings(this.current.document); }
  /** Changes one global setting; `undefined` resets it. */
  async setSetting(name: string, value: string | undefined): Promise<CatalogSettings> {
    const next: CatalogSettings = { ...this.current.document.settings };
    if (name === 'models-dir') { if (value === undefined) delete next.modelsDir; else next.modelsDir = path.resolve(value); }
    else if (name === 'preload') {
      if (value !== undefined && !own(preloadModes, value)) throw new Error(`preload must be ${Object.keys(preloadModes).join(', ')}`);
      if (value === undefined) delete next.preload; else next.preload = value as CatalogSettings['preload'];
    } else if (name === 'gpu-reserve') {
      if (value === undefined || value === 'auto') delete next.gpuReserveBytes;
      else next.gpuReserveBytes = parseBytes(value, name);
    } else throw new Error(`Unknown global setting ${name}; global settings: ${globalSettingNames.join(', ')}`);
    catalogSettings({ settings: next });
    await this.commit([...this.current.document.models], next);
    return next;
  }
  /** A global setting's value as the settings page shows it. */
  globalValue(name: string): string {
    const settings = this.settings();
    if (name === 'preload') return `${settings.preload} (${preloadModes[settings.preload]})`;
    if (name === 'models-dir') return `${modelsDir(settings.modelsDir)}${process.env.SIPP_MODELS_DIR ? ' (from SIPP_MODELS_DIR, which overrides the setting)' : ''}`;
    if (name === 'gpu-reserve') return settings.gpuReserveBytes === undefined ? `auto (${gibibytes(evictableReserveBytes)} on a Windows desktop GPU)` : gibibytes(settings.gpuReserveBytes);
    throw new Error(`Unknown global setting ${name}; global settings: ${globalSettingNames.join(', ')}`);
  }
  /** The global settings page as text. */
  globalText(command = '/warp config global'): string {
    const width = columnWidth(globalSettingNames, 14);
    return ['Global settings (all models):', ...globalSettingNames.map(name => `  ${name.padEnd(width)}${this.globalValue(name)} — ${globalSettings[name]!.summary}`),
      `Change: ${command} <setting> <value> · reset: ${command} <setting> reset · explain: ${command} <setting>`].join('\n');
  }
  describeGlobal(name: string, command = '/warp config global'): string {
    const guide = own(globalSettings, name);
    if (!guide) throw new Error(`Unknown global setting ${name}; global settings: ${globalSettingNames.join(', ')}`);
    return [`${name} — ${guide.summary}`, `Now: ${this.globalValue(name)}.`, guide.what, `Default: ${guide.defaults}. Allowed: ${guide.allowed}.`,
      `Change: ${command} ${name} <value> · reset: ${command} ${name} reset`].join('\n');
  }
  /** The name people see: the UMA family, or the file for a model that cannot be read. */
  name(index: number): string {
    const entry = this.current.document.models[index]!;
    return this.current.configurations.find(value => value.model.id === entry.id)?.model.name ?? entry.id ?? path.basename(entry.artifactPath);
  }
  nameOf(id: string): string { return this.name(this.resolve(id)); }
  /** A short reference that selects this model: its name, or its file when another model shares the name. */
  reference(index: number): string {
    const name = this.name(index);
    const shared = this.current.document.models.filter((_entry, other) => this.name(other).toLowerCase() === name.toLowerCase()).length > 1;
    return shared ? path.basename(this.current.document.models[index]!.artifactPath) : name;
  }
  /**
   * Finds a model by list number, name, file name, internal ID, or a fragment of one of those. A reference
   * that fits several models names them, so nobody has to know an ID.
   */
  resolve(reference: string): number {
    const models = this.current.document.models;
    const numbered = /^[1-9]\d*$/.test(reference);
    if (numbered && Number(reference) <= models.length) return Number(reference) - 1;
    // IDs are unique, and dialogs and Pi pass them back. A second build of a family takes the family name plus
    // a hash, so the first build's ID is also the name both share: the ID must still name the first alone.
    const identified = models.findIndex(entry => entry.id === reference);
    if (identified >= 0) return identified;
    const wanted = reference.toLowerCase();
    const keys = models.map((entry, index) => [entry.id, this.name(index), path.basename(entry.artifactPath), path.basename(entry.artifactPath, '.uma')]
      .filter((key): key is string => !!key).map(key => key.toLowerCase()));
    const exact = keys.flatMap((names, index) => names.includes(wanted) ? [index] : []);
    // A number past the list names a downloaded file (`/warp models` numbers them next), not a fragment of a name.
    const matches = exact.length || numbered ? exact : keys.flatMap((names, index) => names.some(name => name.includes(wanted)) ? [index] : []);
    if (matches.length === 1) return matches[0]!;
    if (!matches.length) throw new Error(`No Warp model matches "${reference}". ${models.length ? `Models: ${models.map((_entry, index) => `${index + 1}. ${this.reference(index)}`).join(', ')}` : 'Add one with /warp models add <file.uma>, or find one with /warp hub.'}`);
    throw new Error(`"${reference}" matches several models: ${matches.map(index => `${index + 1}. ${this.reference(index)}`).join(', ')}. Use its number or file name.`);
  }
  idAt(index: number) { return this.current.document.models[index]?.id ?? String(index + 1); }
  /** The internal ID for a reference; Pi's /model and sessions use it. */
  idOf(reference: string) { return this.idAt(this.resolve(reference)); }
  private artifact(entry: CatalogEntry) { return path.resolve(path.dirname(this.filename), entry.artifactPath); }
  artifactAt(index: number) { return this.artifact(this.current.document.models[index]!); }
  private async changed(entry: CatalogEntry, changes: ModelChanges, fresh: boolean): Promise<CatalogEntry> {
    let next: CatalogEntry = { ...entry };
    if (changes.artifactPath !== undefined) {
      assertLocalArtifactPath(changes.artifactPath);
      next.artifactPath = path.resolve(path.dirname(this.filename), changes.artifactPath);
    }
    for (const key of ['kvCacheBytes', 'hostMemoryBytes', 'gpu'] as const) {
      if (changes[key] === null) delete next[key];
      else if (changes[key] !== undefined) (next as Record<string, unknown>)[key] = changes[key];
    }
    const tuningBefore = JSON.stringify(entry.tuning ?? {});
    if (changes.tuning) {
      const tuning: Record<string, number> = { ...next.tuning };
      for (const [name, value] of Object.entries(changes.tuning)) { if (value === null) delete tuning[name]; else tuning[name] = value; }
      if (Object.keys(tuning).length) next.tuning = tuning; else delete next.tuning;
      if (changes.tunedOn !== undefined) next.tunedOn = changes.tunedOn; else delete next.tunedOn;
      if (!next.tuning) delete next.tunedOn;
    }
    // A pool, a different GPU or new tuning changes what fits, so a fitted window is refitted with it. Nothing
    // loads here: the window is dropped, and the next load fits a new one at the entry's share.
    const retuned = JSON.stringify(next.tuning ?? {}) !== tuningBefore;
    const resized = (sizingSettings.some(key => changes[key] !== undefined) || retuned) && next.vramFraction !== undefined;
    if (changes.context !== undefined) { next.contextWindow = changes.context; delete next.vramFraction; }
    else if (changes.vram !== undefined || fresh || resized) {
      next.vramFraction = changes.vram ?? (resized ? next.vramFraction! : defaultVramFraction);
      delete next.contextWindow;
    }
    await parseConfiguration(next, this.filename);
    return next;
  }
  async add(input: string, cwd: string, changes: ModelChanges = {}) {
    assertLocalArtifactPath(input);
    const artifactPath = path.resolve(cwd, input);
    const index = this.current.document.models.findIndex(entry => this.artifact(entry).toLowerCase() === artifactPath.toLowerCase());
    const existing = index >= 0 ? this.current.document.models[index] : undefined;
    const entry = existing ? { ...existing, artifactPath } : await newEntry(artifactPath, this.current);
    // Re-adding an artifact refits a fitted entry at its own share and keeps a stated window.
    const stated = changes.context !== undefined || changes.vram !== undefined;
    const next = await this.changed(entry, !stated && existing?.vramFraction !== undefined ? { ...changes, vram: existing.vramFraction } : changes, !stated && !existing);
    const models = [...this.current.document.models];
    if (index >= 0) models[index] = next; else models.push(next);
    await this.commit(models, this.listed(artifactPath)); return next;
  }
  /** Settings without `file` among the unlisted downloads: setting a file up lists it again. */
  private listed(file: string): CatalogSettings | undefined {
    const unlisted = this.current.document.settings?.unlisted;
    if (!unlisted?.some(other => other.toLowerCase() === file.toLowerCase())) return this.current.document.settings;
    const settings: CatalogSettings = { ...this.current.document.settings, unlisted: unlisted.filter(other => other.toLowerCase() !== file.toLowerCase()) };
    if (!settings.unlisted!.length) delete settings.unlisted;
    return settings;
  }
  /**
   * Sets up every complete `.uma` in the models folder that this host can run and nobody unlisted, so Pi's
   * /model lists it. Nothing loads; each window is fitted at its first load. Returns the IDs set up.
   */
  async syncDownloads(): Promise<string[]> {
    const folder = modelsDir(this.settings().modelsDir);
    const known = new Set(this.current.document.models.map(entry => this.artifact(entry).toLowerCase()));
    const skipped = new Set((this.settings().unlisted ?? []).map(file => file.toLowerCase()));
    const backend = process.platform === 'darwin' ? 'metal' : 'cuda';
    const added: CatalogEntry[] = [];
    const scratch: WarpCatalog = { ...this.current, document: { ...this.current.document, models: [...this.current.document.models] } };
    for (const model of await listLocalModels(folder)) {
      if (model.partial || known.has(model.path.toLowerCase()) || skipped.has(model.path.toLowerCase())) continue;
      try {
        if ((await readUmaMetadata(model.path)).backend !== backend) continue;
        const entry: CatalogEntry = { ...await newEntry(model.path, scratch), vramFraction: defaultVramFraction };
        await parseConfiguration(entry, this.filename);
        added.push(entry); scratch.document.models.push(entry);
      } catch { /* A file that cannot be set up stays under "downloaded" in /warp models, which explains it when picked. */ }
    }
    if (!added.length) return [];
    await this.commit([...this.current.document.models, ...added]);
    return added.map(entry => entry.id!);
  }
  async configure(id: string, changes: ModelChanges) {
    const index = this.resolve(id), models = [...this.current.document.models];
    models[index] = await this.changed(models[index]!, changes, false);
    await this.commit(models); return models[index]!;
  }
  /**
   * Saves the window a load fitted for an entry whose window was pending. A window stated or fitted since
   * stands. Returns whether it saved.
   */
  async recordFit(id: string, contextWindow: number): Promise<boolean> {
    const index = this.current.document.models.findIndex(entry => entry.id === id);
    const entry = this.current.document.models[index];
    if (!entry || entry.contextWindow !== undefined) return false;
    const models = [...this.current.document.models];
    models[index] = { ...entry, vramFraction: entry.vramFraction ?? defaultVramFraction, contextWindow };
    await this.commit(models);
    return true;
  }
  /** Drops a fitted window so the next load fits a new one; nothing loads now. */
  async refit(id: string, vram?: number) {
    const entry = this.current.document.models[this.resolve(id)]!;
    return this.configure(id, { vram: vram ?? entry.vramFraction ?? defaultVramFraction });
  }
  /** Takes a model off the list. A download stays unlisted, so it is not set up again by itself. */
  async remove(id: string) {
    const index = this.resolve(id), file = this.artifactAt(index), models = [...this.current.document.models];
    models.splice(index, 1);
    const settings = this.settings();
    const downloaded = insideModelsDir(modelsDir(settings.modelsDir), file) && !(settings.unlisted ?? []).some(other => other.toLowerCase() === file.toLowerCase());
    await this.commit(models, downloaded ? { ...this.current.document.settings, unlisted: [...settings.unlisted ?? [], file] } : this.current.document.settings);
  }
  /** Removes a model whose file is gone: there is nothing left to keep unlisted. */
  private async forget(id: string) { const models = [...this.current.document.models]; models.splice(this.resolve(id), 1); await this.commit(models); }
  /**
   * Deletes a set-up model's file once no endpoint holds it, then removes it from Warp. The file goes first:
   * if it cannot be deleted, the model stays set up.
   */
  async deleteModel(id: string, erase: (file: string) => Promise<number>): Promise<number> {
    const file = this.artifactAt(this.resolve(id));
    const freed = await (this.options.maintenance ?? (action => action()))(() => erase(file));
    await this.forget(id);
    return freed;
  }
  /** A change to one UMA tunable, checked against the domain the model's UMA declares; `null` resets it. */
  async tuningChange(id: string, name: string, value: number | null): Promise<ModelChanges> {
    const entry = this.current.document.models[this.resolve(id)]!;
    const metadata = await readUmaMetadata(this.artifact(entry));
    if (!own(metadata.tuningDomains, name)) throw new Error(`Unknown setting ${name}; settings: ${[...settingNames, ...Object.keys(metadata.tuningDomains).sort()].join(', ')}`);
    if (value === null) return { tuning: { [name]: null } };
    validateTuning({ [name]: value }, metadata);
    return { tuning: withoutDefaults({ [name]: value }, metadata) };
  }
  /**
   * Measures each decode window the model's UMA allows, on this GPU at the saved context, and keeps the
   * fastest that decodes the same text as the UMA default. Every candidate is one load; saving the winner
   * refits a fitted window.
   */
  async tune(id: string, options: TuneOptions = {}): Promise<string> {
    const index = this.resolve(id), entry = this.current.document.models[index]!, name = this.name(index);
    const config = this.current.configurations.find(value => value.model.id === entry.id);
    if (!config) throw new Error(`${name} needs attention before it can be tuned; see /warp config details`);
    if (config.pendingFit) throw new Error(`${name}'s window is fitted at its first load. Load it once in Pi (/warp config load), then tune it.`);
    const domain = config.metadata.tuningDomains.window;
    if (!domain || domain.minimum === domain.maximum) throw new Error(`${name}'s UMA declares no decode window to tune.`);
    // The UMA default goes first: it is the baseline the others must beat with the same text.
    const candidates = [domain.default, ...windowCandidates(domain).filter(window => window !== domain.default)].map(window => ({ window }));
    const load = loadSettings(entry);
    const { window: _window, ...others } = load.tuning ?? {};
    const operation = async () => ({
      trials: await (this.options.measure ?? measureTuning)(this.artifact(entry), config.model.contextWindow, { ...load, tuning: others }, candidates, options),
      gpu: await (this.options.gpuKey ?? currentGpuKey)(load.gpu),
    });
    const { trials, gpu } = this.options.maintenance ? await this.options.maintenance(operation) : await operation();
    const best = chooseTrial(trials)!, baseline = trials[0]!;
    await saveTuneRecord(config.metadata.artifactIdentity, { gpu, contextWindow: config.model.contextWindow, tuning: best.tuning,
      trials: trials.map(({ text: _text, ...trial }) => trial), measuredAt: new Date().toISOString() });
    await this.configure(id, { tuning: withoutDefaults(best.tuning, config.metadata), tunedOn: gpu });
    const gain = (best.decodeTokensPerSecond / baseline.decodeTokensPerSecond - 1) * 100;
    return [`Tuned ${name} on ${gpu} at context ${count(config.model.contextWindow)} (${trials.length} loads):`,
      ...trials.map(trial => `  window ${String(trial.tuning.window).padEnd(3)} ${trial.decodeTokensPerSecond.toFixed(1).padStart(6)} tok/s decode${trial.text !== baseline.text ? ' · different text, not used' : ''}${trial === best ? ' · kept' : ''}`),
      best === baseline ? `No window decoded at least 3% faster than the UMA default ${domain.default}, so ${name} keeps it.`
        : `Saved window ${best.tuning.window}: ${gain.toFixed(0)}% faster decode than ${domain.default}; context ${this.settingValue(id, 'context')}.`].join('\n');
  }
  /** Applies a preset as ordinary edits and reports what it set. */
  async applyPreset(id: string, preset: PresetName): Promise<string> {
    const index = this.resolve(id), entry = this.current.document.models[index]!, name = this.name(index);
    const metadata = await readUmaMetadata(this.artifact(entry));
    const clear = Object.fromEntries(Object.keys(entry.tuning ?? {}).map(tunable => [tunable, null]));
    const changes: ModelChanges = { kvCacheBytes: null, tuning: clear, vram: preset === 'context' ? 1 : defaultVramFraction };
    let note = '';
    if (preset === 'default') changes.hostMemoryBytes = null;
    if (preset === 'speed') {
      const gpu = await (this.options.gpuKey ?? currentGpuKey)(entry.gpu);
      const record = (await readTuneRecords(metadata.artifactIdentity))[gpu];
      if (record) { changes.tuning = { ...clear, ...withoutDefaults(record.tuning, metadata) }; changes.tunedOn = gpu; }
      else note = ` Nothing has been measured on ${gpu} yet, so the UMA defaults stay; /warp config tune measures them.`;
    }
    if (preset === 'context') {
      const kv = metadata.tuningDomains.kv_format;
      if (kv && kv.maximum >= 1 && tuningGuidance(metadata, 'kv_format')?.values?.[1]) changes.tuning = { ...clear, kv_format: 1 };
      else note = ' This UMA offers no smaller KV format, so only the memory share changed.';
    }
    await this.configure(id, changes);
    const tunables = Object.entries(this.current.document.models[index]!.tuning ?? {}).map(([tunable, value]) => `${tunable} ${value}`);
    return `Applied the ${preset} preset to ${name}: vram ${this.settingValue(id, 'vram')}, prefix-pool ${this.settingValue(id, 'prefix-pool')}, ${tunables.length ? tunables.join(', ') : 'UMA tuning defaults'}; context ${this.settingValue(id, 'context')}.${note}`;
  }
  /** What a setting does, its value now, its default, when to change it, and what saving costs. */
  async describeOption(id: string, name: string, command = '/warp config'): Promise<string> {
    const index = this.resolve(id), entry = this.current.document.models[index]!;
    const metadata = await readUmaMetadata(this.artifact(entry));
    const guide = own(modelSettings, name);
    if (guide) {
      const fitted = entry.vramFraction !== undefined;
      const refit = guide.refits === 'set' || (guide.refits === 'fitted' && fitted);
      const allowed = name === 'context' ? `a token count up to ${count(metadata.maximumContext)} (the UMA maximum)` : guide.allowed;
      return [`${name} — ${guide.summary}`,
        `Now: ${this.settingValue(id, name)}${name === 'vram' && fitted ? ` → ${entry.contextWindow === undefined ? 'context fitted at the next load' : `context ${count(entry.contextWindow)} tokens`}` : ''}.`,
        guide.what,
        `Default: ${guide.defaults}. Allowed: ${allowed}.`,
        `When to change it: ${guide.when}`,
        ...(refit ? ['Saving it refits the context window at the next load; nothing loads now.'] : []),
        ...(name === 'context' && fitted ? ['Setting a window stops fitting; resetting it fits one again at the next load.'] : []),
        `Change: ${command} ${name} <value>${name === 'path' ? '' : ` · reset: ${command} ${name} reset`}`].join('\n');
    }
    const domain = own(metadata.tuningDomains, name);
    if (!domain) throw new Error(`Unknown setting ${name}; settings: ${settingNames.join(', ')}`);
    const guidance = tuningGuidance(metadata, name);
    const values = guidance?.values ? Object.entries(guidance.values)
      .filter(([value]) => Number(value) >= domain.minimum && Number(value) <= domain.maximum)
      .map(([value, description]) => `  ${value} — ${description}`) : [];
    const fixed = domain.minimum === domain.maximum;
    return [`${name} — ${guidance ? `${tuningSummary(metadata, name)} (UMA tuning)` : 'UMA tuning'}`,
      guidance?.description ?? 'This UMA declares the numeric domain but provides no description or value labels.',
      `Now: ${this.settingValue(id, name)}. ${fixed ? 'Fixed by this UMA.' : `Allowed: ${domain.minimum}..${domain.maximum}; UMA default ${domain.default}.`}`,
      ...(values.length ? ['Values:', ...values] : []),
      ...(guidance?.when ? [`When to change it: ${guidance.when}`] : []),
      ...(entry.tunedOn && entry.tuning?.[name] !== undefined ? [`Measured fastest on ${entry.tunedOn} by /warp config tune.`] : []),
      ...(guidance?.source ? [guidance.source] : []),
      ...(fixed ? [] : [entry.vramFraction !== undefined ? 'Saving it refits the context window at the next load; nothing loads now.'
        : 'It applies at the next load; the stated window must still fit, or the load is refused.',
      `Change: ${command} ${name} <value> · reset: ${command} ${name} reset`])].join('\n');
  }
  /** The numbered list `/warp models` and its references use; ● marks the model in use. */
  models(loaded?: string, selected?: string, width = columnWidth(this.current.document.models.map((_entry, index) => this.name(index)))) {
    return this.current.document.models.map((entry, index) =>
      `  ${String(index + 1).padStart(2)} ${entry.id === selected ? '●' : ' '} ${this.name(index).padEnd(width)}${modelStatus(this.current, index, loaded)}`).join('\n')
      || '  No models set up yet. Find one with /warp hub, or set up a file with /warp models add <file.uma>.';
  }
  /** The current value of a setting, as the settings page shows it. */
  settingValue(id: string, name: string): string {
    const entry = this.current.document.models[this.resolve(id)]!;
    const config = this.current.configurations.find(value => value.model.id === entry.id);
    if (name === 'context') return entry.contextWindow === undefined ? `fitted at the next load (vram ${entry.vramFraction ?? defaultVramFraction})` : `${count(entry.contextWindow)} tokens${entry.vramFraction === undefined ? ' (stated)' : ` (fitted from vram ${entry.vramFraction})`}`;
    if (name === 'vram') return entry.vramFraction === undefined ? (entry.contextWindow === undefined ? String(defaultVramFraction) : 'off (context is stated)') : String(entry.vramFraction);
    if (name === 'prefix-pool') return entry.kvCacheBytes === undefined || entry.kvCacheBytes === 0 ? '0 (off)' : entry.kvCacheBytes === 'auto' ? 'auto' : gibibytes(entry.kvCacheBytes);
    if (name === 'host-memory') return entry.hostMemoryBytes === undefined ? '1 GiB (default)' : gibibytes(entry.hostMemoryBytes);
    if (name === 'gpu') return String(entry.gpu ?? 0);
    if (name === 'path') return entry.artifactPath;
    const domain = config && own(config.metadata.tuningDomains, name);
    if (domain) {
      const value = entry.tuning?.[name];
      if (domain.minimum === domain.maximum) return `${domain.default} (fixed)`;
      return value === undefined ? `${domain.default} (UMA default)` : `${value}${entry.tunedOn ? ' (tuned)' : ''}; UMA default ${domain.default}`;
    }
    throw new Error(`Unknown setting ${name}; settings: ${settingNames.join(', ')}`);
  }
  /** The settings page as text: every setting with its value and meaning. */
  settingsText(id: string, heading: string, command = '/warp config'): string {
    const index = this.resolve(id);
    const config = this.current.configurations.find(value => value.model.id === this.idAt(index));
    const problem = this.current.errors.find(error => error.index === index);
    const tuning = Object.keys(config?.metadata.tuningDomains ?? {}).sort();
    return [heading,
      ...(problem ? [`  Needs attention: ${problem.message}`] : []),
      ...settingNames.map(name => `  ${name.padEnd(15)} ${this.settingValue(id, name)}${name === 'path' ? '' : ` — ${modelSettings[name]!.summary}`}`),
      ...(tuning.length ? ['  UMA tuning (declared by the model file):',
        ...tuning.map(name => `  ${name.padEnd(15)} ${this.settingValue(id, name)} — ${tuningSummary(config!.metadata, name)}`)] : []),
      `Change: ${command} <setting> <value> · explain: ${command} <setting> · presets: ${command} preset <${Object.keys(presets).join('|')}>${config?.metadata.tuningDomains.window ? ` · measure: ${command} tune` : ''} · more: ${command} details`].join('\n');
  }
  /** Everything else about a model: sealed metadata, provenance, and the internal ID Pi uses. */
  async details(id: string, loaded?: string) {
    const index = this.resolve(id), entry = this.current.document.models[index]!;
    const name = this.name(index);
    let metadata;
    try { metadata = await readUmaMetadata(this.artifact(entry)); } catch (error) { return `${name} — needs attention\n  File: ${entry.artifactPath}\n  ${error instanceof Error ? error.message : String(error)}`; }
    const source = await readSidecar(this.artifact(entry)).catch(() => undefined);
    const domains = Object.entries(metadata.tuningDomains).sort(([a], [b]) => a.localeCompare(b));
    return [`${name} — ${modelStatus(this.current, index, loaded)}`,
      `  File: ${entry.artifactPath}`,
      ...(source ? [`  From: ${source.repo}/${source.file} @ ${source.revision.slice(0, 12)}${source.sha256 ? ' (sha256 verified)' : ''}`] : []),
      ...this.current.errors.filter(error => error.index === index).map(error => `  Problem: ${error.message}`),
      'Model (sealed in the UMA):',
      `  ${metadata.family}${metadata.sourceCheckpoint ? ` from ${metadata.sourceCheckpoint}` : ''} · revision ${metadata.modelRevision.slice(0, 16)} · build ${metadata.artifactIdentity.slice(0, 16)}`,
      `  tools ${metadata.tools ? 'yes' : 'no'} · thinking ${metadata.thinking ? metadata.thinkingSwitchable ? 'yes (can be turned off)' : 'yes (always on)' : 'no'} · continuation ${metadata.continues ? 'yes' : 'no'} · maximum context ${count(metadata.maximumContext)}`,
      ...(metadata.reasoningEfforts ? [`  reasoning levels ${metadata.reasoningEfforts.join(', ')}${metadata.defaultReasoningEffort ? ` (default ${metadata.defaultReasoningEffort}${highIsDefault(metadata) ? ", Pi's high" : ''})` : ''}`] : []),
      ...(metadata.bakedPrompts ? [`  baked prompt ${metadata.bakedPrompts.map(count).join(' / ')} tokens: a request that starts with it begins after it`] : []),
      ...(metadata.samplingDefaults ? [`  sampling defaults ${JSON.stringify(metadata.samplingDefaults)} (Warp decodes greedily)`] : []),
      ...(domains.length ? [`UMA tuning${entry.tunedOn ? ` (measured on ${entry.tunedOn})` : ''}:`,
        ...domains.map(([tunable]) => `  ${tunable.padEnd(15)} ${this.settingValue(id, tunable)} — ${tuningSummary(metadata, tunable)}`)] : []),
      `Pi model ID: warp/${this.idAt(index)} (for /model and scripts)`].join('\n');
  }
}

/** The interactive parts of a download, supplied by Pi dialogs or the shell. */
export interface HubEnvironment {
  choose?(files: UmaFile[]): Promise<UmaFile | undefined>;
  confirm?(message: string): Promise<boolean>;
  progress?(progress: DownloadProgress): void;
  gpu?(): Promise<GpuInfo | undefined>;
  signal?: AbortSignal;
}
export interface WarpCommandEnvironment {
  cwd: string;
  /** The model in use: Pi's current Warp model, or the shell's startup model. `config` acts on it. */
  selected?: string;
  /** How output refers to the selected model, e.g. "the model in use". */
  selectedLabel?: string;
  select?(id: string): Promise<void>;
  setDefault?(id: string): Promise<void>;
  load?(id: string): Promise<string>;
  unload?(): Promise<string>;
  /** After a download is set up: start using it (Pi), or make it the startup model (shell). Returns what it did. */
  useDownloaded?(id: string): Promise<string>;
  hub?: HubEnvironment;
  /** Progress and cancellation for `config tune`. */
  tune?: TuneOptions;
}

const insidePi = (what: string) => new Error(`${what} runs inside Pi, which owns the loaded model`);

/** Downloaded files not set up yet, numbered after the catalog so `/warp models <number>` reaches them. */
async function downloadedFiles(service: WarpCatalogService, partial = false) {
  const known = new Set(service.catalog.document.models.map(entry => path.resolve(path.dirname(service.filename), entry.artifactPath).toLowerCase()));
  return (await listLocalModels(modelsDir(service.settings().modelsDir))).filter(model => (partial || !model.partial) && !known.has(model.path.toLowerCase()));
}

/** A downloaded file not set up yet, by its number in `/warp models` or its file name, with or without `.uma`. */
async function findDownloaded(reference: string, service: WarpCatalogService, partial = false): Promise<string | undefined> {
  const downloads = await downloadedFiles(service, partial).catch(() => []);
  const complete = downloads.filter(model => !model.partial);
  const number = /^[1-9]\d*$/.test(reference) ? Number(reference) - service.catalog.document.models.length - 1 : -1;
  const wanted = reference.toLowerCase();
  return complete[number]?.path ?? downloads.find(model => path.basename(model.path).toLowerCase() === wanted || path.basename(model.path, '.uma').toLowerCase() === wanted)?.path;
}

/**
 * Deletes a downloaded model from the models folder: a set-up one is removed from Warp as well, and an
 * unfinished download goes with it. Files elsewhere were set up by hand, so Warp leaves them alone.
 */
async function deleteModel(reference: string, service: WarpCatalogService): Promise<string> {
  const folder = modelsDir(service.settings().modelsDir);
  let index: number | undefined, file: string;
  try { index = service.resolve(reference); file = service.artifactAt(index); }
  catch (error) {
    const found = await findDownloaded(reference, service, true);
    if (!found) throw error;
    file = found;
  }
  const name = index === undefined ? path.basename(file) : service.name(index);
  if (!insideModelsDir(folder, file)) throw new Error(`${name} is not in the models folder (${folder}), so Warp did not download it and will not delete it. /warp models unlist ${service.reference(index!)} takes it off the list and keeps ${path.basename(file)}.`);
  const pid = await downloadingProcess(file);
  if (pid) throw new Error(`${path.basename(file)} is being downloaded${pid === process.pid ? '' : ` by process ${pid}`}; stop that download first${pid === process.pid ? ' with /warp hub cancel' : ''}.`);
  const freed = index === undefined ? await deleteArtifact(file) : await service.deleteModel(service.idAt(index), deleteArtifact);
  if (!freed && index === undefined) throw new Error(`${path.basename(file)} is already gone`);
  return `Deleted ${name}${index === undefined ? '' : ' and removed it from Warp'}; freed ${gibibytes(freed)} in ${path.dirname(file)}.`;
}

async function modelsCommand(args: string[], service: WarpCatalogService, env: WarpCommandEnvironment): Promise<string> {
  const [first, ...rest] = args;
  if (!first) {
    const downloads = await downloadedFiles(service).catch(() => []);
    const offset = service.catalog.document.models.length;
    // One name column for set-up models and downloaded files, so both lists line up.
    const width = columnWidth([...service.catalog.document.models.map((_entry, index) => service.name(index)), ...downloads.map(model => path.basename(model.path))]);
    return [`Local models${env.selected ? ' (● in use)' : ''}; Pi's /model lists them too:`, service.models(undefined, env.selected, width),
      ...(downloads.length ? [`Downloaded, not listed (${modelsDir(service.settings().modelsDir)}):`,
        ...downloads.map((model, index) => `  ${String(offset + index + 1).padStart(2)}   ${path.basename(model.path).padEnd(width)}${gibibytes(model.size)}${model.source ? ` · from ${model.source.repo}` : ''}`)] : []),
      'Use one: /warp models <number or name> · set up a file: /warp models add <file.uma>'].join('\n');
  }
  const setUp = async (file: string, flags: string[]) => {
    const entry = await service.add(file, env.cwd, parseAddFlags(flags));
    return { id: entry.id!, text: `Set up ${service.nameOf(entry.id!)}: context ${service.settingValue(entry.id!, 'context')}` };
  };
  if (first === 'add') {
    if (!rest[0] || rest[0].startsWith('--')) throw new Error('Usage: /warp models add <file.uma> [--context <tokens> | --vram <fraction>]');
    const added = await setUp(rest[0], rest.slice(1));
    return `${added.text}. Use it with /model or /warp models ${service.reference(service.resolve(added.id))}.`;
  }
  if (first === 'unlist') {
    if (rest.length !== 1) throw new Error('Usage: /warp models unlist <model>');
    const index = service.resolve(rest[0]!), name = service.name(index), file = path.basename(service.catalog.document.models[index]!.artifactPath);
    const downloaded = insideModelsDir(modelsDir(service.settings().modelsDir), service.artifactAt(index));
    await service.remove(service.idAt(index));
    return `Unlisted ${name}; ${file} was kept${downloaded ? ' and stays off the list until /warp models add sets it up again' : ''}.`;
  }
  if (first === 'delete') {
    if (rest.length !== 1) throw new Error('Usage: /warp models delete <model>');
    return deleteModel(rest[0]!, service);
  }
  // Select: a set-up model, or a downloaded file that is set up first.
  let id: string, note = '';
  try { id = service.idOf(first); }
  catch (error) {
    const file = await findDownloaded(first, service) ?? (first.toLowerCase().endsWith('.uma') ? first : undefined);
    if (!file) throw error;
    const added = await setUp(file, rest);
    id = added.id; note = `${added.text}. `;
  }
  if (!service.catalog.configurations.some(config => config.model.id === id)) throw new Error(`${service.nameOf(id)} needs attention: ${service.catalog.errors.find(error => error.id === id)?.message ?? 'unavailable'}. See /warp config --model ${service.reference(service.resolve(id))}.`);
  if (!env.select) throw insidePi('Selecting a model');
  await env.select(id);
  return `${note}Using ${service.nameOf(id)}.`;
}

/** `config global`: settings that apply to every model. */
async function globalCommand(words: string[], service: WarpCatalogService): Promise<string> {
  const [name, value, extra] = words;
  if (!name) return service.globalText();
  if (extra !== undefined) throw new Error('Usage: /warp config global [<setting> [<value> | reset]]');
  if (!own(globalSettings, name)) throw new Error(`Unknown global setting ${name}; global settings: ${globalSettingNames.join(', ')}`);
  if (value === undefined) return service.describeGlobal(name);
  await service.setSetting(name, value === 'reset' ? undefined : value);
  return `Saved ${name}: ${service.globalValue(name)}.${name === 'gpu-reserve' ? ' It applies at the next load.' : ''}`;
}

async function configCommand(args: string[], service: WarpCatalogService, env: WarpCommandEnvironment): Promise<string> {
  const words = [...args];
  if (words[0] === 'global') return globalCommand(words.slice(1), service);
  if (words[0] === 'model') words.shift();
  const flag = words.indexOf('--model');
  // A global setting needs no model: `/warp config preload off`.
  if (flag < 0 && words[0] && own(globalSettings, words[0])) return globalCommand(words, service);
  let reference: string | undefined;
  if (flag >= 0) {
    reference = words[flag + 1];
    if (!reference) throw new Error('--model requires a model: a number, name or file');
    words.splice(flag, 2);
  }
  const id = reference ? service.idOf(reference) : env.selected;
  if (!id || !service.catalog.document.models.some(entry => entry.id === id)) {
    const why = env.selected ? `The model in use (${env.selected}) is not a Warp model.` : 'No Warp model is selected.';
    const pick = 'Pick one with /model or /warp models, or name one with /warp config --model <model>.';
    if (!words.length) return [`${why} ${pick}`, '', service.globalText()].join('\n');
    throw new Error(`${why} ${pick}`);
  }
  const name = service.nameOf(id);
  const inUse = id === env.selected;
  const command = inUse ? '/warp config' : `/warp config --model ${service.reference(service.resolve(id))}`;
  const [setting, value, extra] = words;
  if (extra !== undefined) throw new Error('Usage: /warp config [<setting> [<value> | reset]]');
  if (!setting) return [service.settingsText(id, `Settings for ${name} (${inUse ? env.selectedLabel ?? 'the model in use' : 'not the model in use'}) · ${path.basename(service.catalog.document.models[service.resolve(id)]!.artifactPath)}`, command),
    '', service.globalText()].join('\n');
  if (setting === 'details') return service.details(id);
  if (setting === 'default') {
    if (!service.catalog.configurations.some(config => config.model.id === id)) throw new Error(`${name} needs attention before Pi can start with it; see ${command}`);
    if (!env.setDefault) throw new Error('Pi default-model settings are unavailable');
    await env.setDefault(id);
    return `Pi now starts with ${name}.`;
  }
  if (setting === 'load') { if (!env.load) throw insidePi('Loading a model'); return env.load(id); }
  if (setting === 'unload') { if (!env.unload) throw insidePi('Unloading a model'); return env.unload(); }
  if (setting === 'tune') {
    if (value !== undefined) throw new Error(`Usage: ${command} tune`);
    // A window fitted at load must be measured first; in Pi that is one load.
    const pending = service.catalog.configurations.find(config => config.model.id === id)?.pendingFit;
    const loaded = pending && env.load ? `${await env.load(id)}\n` : '';
    return loaded + await service.tune(id, env.tune);
  }
  if (setting === 'preset') {
    if (value === undefined) return [`Presets for ${name} (${command} preset <name>):`, ...Object.entries(presets).map(([preset, summary]) => `  ${preset.padEnd(8)} ${summary}`)].join('\n');
    if (!own(presets, value)) throw new Error(`Unknown preset ${value}; presets: ${Object.keys(presets).join(', ')}`);
    return service.applyPreset(id, value as PresetName);
  }
  if (value === undefined) return service.describeOption(id, setting, command);
  if (value === 'reset') {
    if (setting === 'path') throw new Error('path has no default; set another file with /warp config path <file.uma>');
    if (setting === 'context' || setting === 'vram') await service.refit(id);
    else if (setting === 'prefix-pool' || setting === 'host-memory' || setting === 'gpu') await service.configure(id, { [setting === 'prefix-pool' ? 'kvCacheBytes' : setting === 'host-memory' ? 'hostMemoryBytes' : 'gpu']: null });
    else await service.configure(id, await service.tuningChange(id, setting, null));
    return `Reset ${name}: ${setting} ${service.settingValue(id, setting)}${setting === 'context' ? '' : `; context ${service.settingValue(id, 'context')}`}.`;
  }
  let changes: ModelChanges;
  if (setting === 'context') changes = { context: positive(value, setting) };
  else if (setting === 'vram') changes = { vram: fraction(value) };
  else if (setting === 'path') { assertLocalArtifactPath(value); changes = { artifactPath: path.resolve(env.cwd, value) }; }
  else if (setting === 'prefix-pool') changes = { kvCacheBytes: value === 'auto' ? 'auto' : parseBytes(value, setting) };
  else if (setting === 'host-memory') { const bytes = parseBytes(value, setting); if (!bytes) throw new Error('host-memory must be above 0'); changes = { hostMemoryBytes: bytes }; }
  else if (setting === 'gpu') changes = { gpu: unsigned(value, setting) };
  else changes = await service.tuningChange(id, setting, unsigned(value, setting));
  await service.configure(id, changes);
  return `Saved ${name}: ${setting} ${service.settingValue(id, setting)}${setting === 'context' || setting === 'path' ? '' : `; context ${service.settingValue(id, 'context')}`}.`;
}

/** Download a Hugging Face `.uma` into the models folder: resolve, choose, preview against the GPU, confirm, fetch. */
async function download(spec: string, rest: string[], service: WarpCatalogService, env: WarpCommandEnvironment): Promise<string> {
  let revision: string | undefined;
  for (let index = 0; index < rest.length; index++) {
    if (rest[index] === '--revision' && rest[index + 1] && !rest[index + 1]!.startsWith('--')) revision = rest[++index];
    else throw new Error('Usage: /warp hub <org/repo>[/<file.uma>] [--revision <branch, tag or commit>]');
  }
  const hub = env.hub ?? {};
  const resolved = await resolvePull(spec, { modelsDir: modelsDir(service.settings().modelsDir), ...(revision ? { revision } : {}), ...(hub.signal ? { signal: hub.signal } : {}) });
  let candidate = resolved.chosen;
  if (!candidate) {
    const file = await hub.choose?.(resolved.files);
    if (!file) throw new Error(`${resolved.repo} has several variants; choose one with /warp hub ${resolved.repo}/<file>:\n${resolved.files.map(entry => `  ${entry.path} (${gibibytes(entry.size)})`).join('\n')}`);
    candidate = resolved.candidate(file);
  }
  const metadata = await previewCandidate(candidate, hub.signal);
  const verdict = fitVerdict(metadata, await hub.gpu?.().catch(() => undefined));
  const description = describeCandidate(candidate, metadata, verdict);
  if (verdict.level === 'refuse') throw new Error(description);
  if (hub.confirm && !await hub.confirm(description)) return 'Download cancelled; nothing was downloaded.';
  const pulled = await pullCandidate(candidate, { ...(hub.signal ? { signal: hub.signal } : {}), ...(hub.progress ? { onProgress: hub.progress } : {}) });
  const fetched = `${pulled.reused ? 'Already downloaded' : 'Downloaded and verified'} ${path.basename(pulled.path)} (${gibibytes(candidate.file.size)}) to ${path.dirname(pulled.path)}.`;
  // Setting it up loads nothing, so a finished download is ready: it is listed in /model and, when Pi is free, used.
  const known = service.catalog.document.models.findIndex((_entry, index) => service.artifactAt(index).toLowerCase() === pulled.path.toLowerCase());
  const id = known >= 0 ? service.idAt(known) : (await service.add(pulled.path, env.cwd)).id!;
  const used = env.useDownloaded ? await env.useDownloaded(id) : `It is listed in Pi's /model as ${service.nameOf(id)}.`;
  return `${fetched} ${used}`;
}

export async function executeWarpCommand(words: string[], service: WarpCatalogService, env: WarpCommandEnvironment): Promise<string> {
  const [command, ...args] = words;
  if (!command || command === 'help') return warpUsage;
  if (command === 'info') {
    if (args.length) throw new Error('Usage: /warp info');
    return [`Warp catalog: ${service.filename}`, `Models${env.selected ? ` (● ${env.selectedLabel ?? 'in use'})` : ''}:`, service.models(undefined, env.selected), '', service.globalText()].join('\n');
  }
  if (command === 'models') return modelsCommand(args, service, env);
  if (command === 'config') return configCommand(args, service, env);
  if (command === 'hub') {
    if (args[0] === 'cancel') throw new Error('Only Pi runs downloads in the background; in the shell, press Ctrl+C to stop one (its partial download is kept).');
    if (args[0]?.includes('/')) return download(args[0], args.slice(1), service, env);
    return hubText({ ...(args.length ? { query: args.join(' ') } : {}), ...(env.hub?.signal ? { signal: env.hub.signal } : {}) });
  }
  throw new Error(`Unknown /warp command "${command}". Run /warp for the menu or /warp help for the reference.`);
}

export interface WarpCompletion { value: string; label: string; description?: string }
/** Context the completer cannot read from the catalog: the model in use, the loaded one, local files, Hugging Face. */
export interface CompletionHints {
  selected?: string;
  loaded?: string;
  localModels?(): Promise<string[]>;
  repos?(): Promise<{ id: string; files: string[] }[]>;
}
interface Choice { value: string; description?: string; more?: boolean }

/** Prefix beats substring beats subsequence, so `cfg` finds `config` as Pi's own completions do. */
function rank(query: string, text: string): number | undefined {
  if (!query) return 0;
  const q = query.toLowerCase(), t = text.toLowerCase();
  if (t.startsWith(q)) return 3;
  if (t.includes(q)) return 2;
  let at = 0;
  for (const char of t) if (char === q[at]) at++;
  return at === q.length ? 1 : undefined;
}

/** Where the last, possibly quoted, token starts in the argument text. */
function lastTokenStart(text: string): number {
  let start = 0, quoted = false;
  for (let index = 0; index < text.length; index++) {
    if (text[index] === '"') quoted = !quoted;
    else if (!quoted && /\s/.test(text[index]!)) start = index + 1;
  }
  return start;
}

const quote = (value: string) => /\s/.test(value) ? `"${value}"` : value;
const vramChoices: Choice[] = [{ value: '0.5', description: 'half of the memory the weights and reserve leave' }, { value: '0.75', description: 'the default' },
  { value: '0.9', description: 'a larger window; less headroom for other apps' }];

function globalChoices(service: WarpCatalogService): Choice[] {
  return globalSettingNames.map(name => ({ value: name, description: `${service.globalValue(name)} — ${globalSettings[name]!.summary}`, more: true }));
}
function globalValueChoices(name: string): Choice[] {
  if (name === 'preload') return [...Object.entries(preloadModes).map(([value, description]) => ({ value, description })), { value: 'reset', description: 'back to tui' }];
  if (name === 'models-dir') return [{ value: 'reset', description: 'back to ~/.sipp/models' }];
  if (name === 'gpu-reserve') return [{ value: 'auto', description: '1 GiB on a Windows desktop GPU (default)' }, { value: '512MiB', description: 'the least: more room for weights and context' }, { value: '2GiB', description: 'more headroom for other GPU applications' }];
  return [];
}

function modelChoices(service: WarpCatalogService, hints: CompletionHints, more = false): Choice[] {
  return service.catalog.document.models.map((entry, index) => ({ value: quote(service.reference(index)),
    description: `${entry.id === hints.selected ? 'in use · ' : ''}${modelStatus(service.catalog, index, hints.loaded)}`, more }));
}

function settingChoices(service: WarpCatalogService, id: string | undefined, more: boolean): Choice[] {
  const current = (name: string) => { try { return id ? service.settingValue(id, name) : undefined; } catch { return undefined; } };
  const config = id ? service.catalog.configurations.find(value => value.model.id === id) : undefined;
  return [...settingNames.map(name => ({ value: name, description: `${current(name) ? `${current(name)} — ` : ''}${modelSettings[name]!.summary}`, more })),
    ...Object.keys(config?.metadata.tuningDomains ?? {}).sort().map(name => ({ value: name, description: `UMA tuning, ${current(name)}`, more }))];
}

function valueChoices(service: WarpCatalogService, id: string | undefined, name: string): Choice[] {
  const config = id ? service.catalog.configurations.find(value => value.model.id === id) : undefined;
  const reset = name === 'path' ? [] : [{ value: 'reset', description: name === 'context' || name === 'vram' ? 'fit to the GPU again at the next load' : 'back to the default' }];
  if (name === 'vram') return [...vramChoices, ...reset];
  if (name === 'prefix-pool') return [{ value: '0', description: 'off: fastest decode (default)' }, { value: 'auto', description: 'Sipp sizes the pool' }, { value: '1GiB' }, { value: '2GiB' }, ...reset];
  if (name === 'host-memory') return [...['2GiB', '4GiB'].map(value => ({ value })), ...reset];
  if (name === 'gpu') return [{ value: '0', description: 'first CUDA device' }, { value: '1' }, ...reset];
  if (name === 'context' && config) return [{ value: String(config.metadata.maximumContext), description: 'UMA maximum' }, ...reset];
  const domain = config && own(config.metadata.tuningDomains, name);
  if (!domain) return reset;
  if (domain.minimum === domain.maximum) return [];
  const labels = tuningGuidance(config!.metadata, name)?.values ?? {};
  return tuningValues(name, domain).map(value => ({ value: String(value),
    ...(labels[value] || value === domain.default ? { description: [value === domain.default ? 'UMA default' : '', labels[value] ?? ''].filter(Boolean).join(': ') } : {}) })).concat(reset);
}

const valueFlags = new Set(['--context', '--vram', '--revision', '--model']);
function flagChoices(args: string[], flags: Record<string, string>, values: Record<string, Choice[]> = {}): Choice[] {
  const last = args.at(-1);
  if (last && valueFlags.has(last)) return values[last] ?? [];
  return Object.entries(flags).filter(([flag]) => !args.includes(flag)).map(([flag, description]) => ({ value: flag, description, more: valueFlags.has(flag) }));
}
const setUpFlags = { '--context': 'state the window instead of fitting it', '--vram': 'fit with another share of GPU memory' };

async function argumentChoices(parts: string[], service: WarpCatalogService, hints: CompletionHints): Promise<Choice[]> {
  const [command, ...rest] = parts;
  if (!command) return warpSubcommands.map(entry => ({ value: entry.name, description: entry.summary, more: entry.more }));
  if (command === 'models') {
    if (!rest.length) return [...modelChoices(service, hints),
      ...(await hints.localModels?.() ?? []).map(file => ({ value: quote(path.basename(file)), description: 'downloaded, not set up yet' })),
      { value: 'add', description: 'set up a local .uma file', more: true }, { value: 'unlist', description: 'take a model off the list; its file is kept', more: true },
      { value: 'delete', description: 'delete a downloaded model from disk', more: true }];
    if (rest[0] === 'add') return rest.length === 1 ? (await hints.localModels?.() ?? []).map(file => ({ value: quote(file), description: 'downloaded, not set up yet' })) : flagChoices(rest.slice(2), setUpFlags, { '--vram': vramChoices });
    if (rest[0] === 'unlist') return rest.length === 1 ? modelChoices(service, hints) : [];
    if (rest[0] === 'delete') return rest.length === 1 ? [...modelChoices(service, hints),
      ...(await hints.localModels?.() ?? []).map(file => ({ value: quote(path.basename(file)), description: 'downloaded, not set up yet' }))] : [];
    return flagChoices(rest.slice(1), setUpFlags, { '--vram': vramChoices });
  }
  if (command === 'config') {
    if (rest[0] === 'global' || (rest.length && own(globalSettings, rest[0]!))) {
      const words = rest[0] === 'global' ? rest.slice(1) : rest;
      if (!words.length) return globalChoices(service);
      if (words.length === 1) return globalValueChoices(words[0]!);
      return [];
    }
    const scoped = rest[0] === 'model' ? rest.slice(1) : rest;
    if (scoped.at(-1) === '--model') return modelChoices(service, hints);
    const flag = scoped.indexOf('--model');
    const words = flag >= 0 ? scoped.filter((_word, index) => index !== flag && index !== flag + 1) : scoped;
    let id = hints.selected;
    if (flag >= 0) { try { id = service.idOf(scoped[flag + 1]!); } catch { id = undefined; } }
    if (!words.length) return [...settingChoices(service, id, true), { value: 'details', description: 'sealed metadata, file provenance, internal ID' },
      { value: 'default', description: "make it Pi's startup model" }, { value: 'load', description: 'load it now (fits its window if needed)' }, { value: 'unload', description: "free the loaded model's GPU memory" },
      { value: 'tune', description: 'measure decode windows on this GPU and keep the fastest (several loads)' },
      { value: 'preset', description: Object.keys(presets).join(', '), more: true },
      ...(rest[0] === 'model' ? [] : [{ value: 'global', description: 'settings for all models: preload, models-dir, gpu-reserve', more: true }, ...globalChoices(service)]),
      ...(flag >= 0 ? [] : [{ value: '--model', description: 'configure a model other than the one in use', more: true }])];
    if (words.length === 1 && words[0] === 'preset') return Object.entries(presets).map(([value, description]) => ({ value, description }));
    if (words.length === 1 && (own(modelSettings, words[0]!) || id)) return valueChoices(service, id, words[0]!);
    return [];
  }
  if (command === 'hub') {
    if (!rest.length) return [{ value: 'cancel', description: 'stop a running download (the partial is kept)' },
      ...(await hints.repos?.() ?? []).map(repo => ({ value: repo.id, description: repo.files.join(', ') }))];
    return rest[0]!.includes('/') ? flagChoices(rest.slice(1), { '--revision': 'branch, tag or commit (default main)' }) : [];
  }
  return [];
}

/**
 * Suggestions for the text after `/warp `, which Pi replaces with the chosen value. A value that takes more
 * arguments ends with a space so the next level follows as soon as you type.
 */
export async function completeWarpArgument(prefix: string, service: WarpCatalogService, hints: CompletionHints = {}): Promise<WarpCompletion[] | null> {
  let parts: string[];
  try { parts = tokenizeWarpArguments(prefix); } catch { return null; }
  const start = lastTokenStart(prefix);
  const current = start < prefix.length ? parts.pop() ?? '' : '';
  const choices = await argumentChoices(parts, service, hints).catch(() => []);
  const stem = prefix.slice(0, start);
  const ranked = choices.map((choice, order) => ({ choice, order, score: rank(current, choice.value.replace(/^"/, '')) }))
    .filter((item): item is typeof item & { score: number } => item.score !== undefined)
    .sort((a, b) => b.score - a.score || a.order - b.order);
  if (!ranked.length) return null;
  return ranked.map(({ choice }) => ({ value: stem + choice.value + (choice.more ? ' ' : ''), label: choice.value.replace(/^"(.*)"$/, '$1'), ...(choice.description ? { description: choice.description } : {}) }));
}
