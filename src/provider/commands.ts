import path from 'node:path';
import { readCatalog, saveCatalog, newEntry, type CatalogDocument, type CatalogEntry, type WarpCatalog } from './catalog.js';
import { assertLocalArtifactPath, defaultMaxTokens, parseConfiguration, unsupportedTuning, validateTuning } from './models.js';
import { readUmaMetadata } from '../runtime/uma.js';
import { defaultVramFraction, fitContext } from '../runtime/fitting.js';
import { sippOptionDescriptions, tuningGuidance, tuningSummary } from './config-options.js';

export const warpUsage = `Warp — local UMA models
  /warp info              Status and model readiness
  /warp add <file.uma>    Add a model (75% VRAM fit)
  /warp remove <id>      Remove a model from the catalog
  /warp config [id]      View or change model settings

Run /warp config <id> to see available settings from Sipp and the UMA.
Use /model to switch. In the shell: npm run warp -- <command>.`;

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
function fraction(value: string): number {
  const number = Number(value);
  if (!Number.isFinite(number) || !(number > 0 && number <= 1)) throw new Error('--vram requires a fraction above 0 and at most 1');
  return number;
}
export interface ModelChanges { context?: number; vram?: number; maxTokens?: number | 'auto'; artifactPath?: string }
export function parseAddFlags(args: string[]): ModelChanges {
  const changes: ModelChanges = {};
  const seen = new Set<string>();
  for (let index = 0; index < args.length; index += 2) {
    const flag = args[index], value = args[index + 1];
    if (!flag?.startsWith('--') || value === undefined || value.startsWith('--') || seen.has(flag)) throw new Error(`Invalid or repeated option ${flag ?? ''}; run /warp for usage`);
    seen.add(flag);
    if (flag === '--context') changes.context = positive(value, flag);
    else if (flag === '--vram') changes.vram = fraction(value);
    else if (flag === '--max-tokens') changes.maxTokens = positive(value, flag);
    else throw new Error(`Unknown option ${flag}; run /warp for usage`);
  }
  if (changes.context !== undefined && changes.vram !== undefined) throw new Error('Use either --context or --vram');
  return changes;
}

export interface CatalogServiceOptions {
  fit?: typeof fitContext;
  maintenance?: <T>(action: () => Promise<T>) => Promise<T>;
  persist?: (document: CatalogDocument, previous: WarpCatalog) => Promise<WarpCatalog>;
}
/** Catalog operations shared by Pi dialogs, slash arguments, setup and the shell CLI. */
export class WarpCatalogService {
  constructor(readonly filename: string, private current: WarpCatalog, private options: CatalogServiceOptions = {}) {}
  get catalog() { return this.current; }
  adopt(next: WarpCatalog) { this.current = next; }
  async reload() { this.current = await readCatalog(this.filename); return this.current; }
  private async commit(models: CatalogEntry[]) {
    const document = { ...this.current.document, models };
    this.current = await (this.options.persist ?? ((next, previous) => saveCatalog(this.filename, next, previous)))(document, this.current);
    return this.current;
  }
  private index(id: string): number {
    const index = this.current.document.models.findIndex(entry => entry.id === id);
    if (index < 0 && /^[1-9]\d*$/.test(id) && Number(id) <= this.current.document.models.length) return Number(id) - 1;
    if (index < 0) throw new Error(`Unknown Warp model ${id}; run /warp config`);
    return index;
  }
  idAt(index: number) { return this.current.document.models[index]?.id ?? String(index + 1); }
  private artifact(entry: CatalogEntry) { return path.resolve(path.dirname(this.filename), entry.artifactPath); }
  private async fit(entry: CatalogEntry, vram: number) {
    const operation = () => (this.options.fit ?? fitContext)(this.artifact(entry), vram);
    return this.options.maintenance ? this.options.maintenance(operation) : operation();
  }
  private async changed(entry: CatalogEntry, changes: ModelChanges, fresh: boolean): Promise<CatalogEntry> {
    let next: CatalogEntry = { ...entry };
    if (changes.artifactPath !== undefined) {
      assertLocalArtifactPath(changes.artifactPath);
      const candidate = path.resolve(path.dirname(this.filename), changes.artifactPath);
      next.artifactPath = candidate;
    }
    if (changes.maxTokens === 'auto') delete next.maxTokens;
    else if (changes.maxTokens !== undefined) next.maxTokens = changes.maxTokens;
    if (changes.context !== undefined) { next.contextWindow = changes.context; delete next.vramFraction; }
    else if (changes.vram !== undefined || fresh) {
      const share = changes.vram ?? defaultVramFraction;
      next.contextWindow = (await this.fit(next, share)).contextWindow;
      next.vramFraction = share;
    }
    await parseConfiguration(next, this.filename);
    return next;
  }
  async add(input: string, cwd: string, changes: ModelChanges = {}) {
    assertLocalArtifactPath(input);
    const artifactPath = path.resolve(cwd, input);
    const index = this.current.document.models.findIndex(entry => this.artifact(entry).toLowerCase() === artifactPath.toLowerCase());
    const entry = index >= 0 ? { ...this.current.document.models[index]!, artifactPath } : await newEntry(artifactPath, this.current);
    const next = await this.changed(entry, changes, changes.context === undefined && changes.vram === undefined);
    const models = [...this.current.document.models];
    if (index >= 0) models[index] = next; else models.push(next);
    await this.commit(models); return next;
  }
  async configure(id: string, changes: ModelChanges) {
    const index = this.index(id), models = [...this.current.document.models];
    models[index] = await this.changed(models[index]!, changes, false);
    await this.commit(models); return models[index]!;
  }
  async refit(id: string, vram?: number) {
    const index = this.index(id), entry = this.current.document.models[index]!;
    return this.configure(id, { vram: vram ?? entry.vramFraction ?? defaultVramFraction });
  }
  async remove(id: string) { const models = [...this.current.document.models]; models.splice(this.index(id), 1); await this.commit(models); }
  async tune(id: string, action?: { name: string; value?: number }) {
    const entry = this.current.document.models[this.index(id)]!;
    const metadata = await readUmaMetadata(this.artifact(entry));
    if (action) {
      if (!(action.name in metadata.tuningDomains)) throw new Error(`UMA does not declare tuning ${action.name}`);
      if (action.value !== undefined) validateTuning({ [action.name]: action.value }, metadata);
      throw new Error(unsupportedTuning);
    }
    const domains = Object.entries(metadata.tuningDomains).sort(([a], [b]) => a.localeCompare(b));
    return domains.length ? domains.map(([name, domain]) => `${name}: ${domain.minimum}..${domain.maximum}, default ${domain.default}, configured ${entry.tuning?.[name] ?? '(artifact default)'}${domain.minimum === domain.maximum ? ' [fixed]' : ''}\n    ${tuningSummary(metadata, name)}`).join('\n') : 'This UMA declares no deployment tunables.';
  }
  async describeOption(id: string, name: string): Promise<string> {
    const entry = this.current.document.models[this.index(id)]!;
    const metadata = await readUmaMetadata(this.artifact(entry));
    const command = `/warp config ${entry.id ?? id}`;
    if (name in sippOptionDescriptions) {
      const current = name === 'context' ? `${entry.contextWindow ?? 'not fitted'} tokens (UMA maximum ${metadata.maximumContext})`
        : name === 'vram' ? entry.vramFraction === undefined ? 'explicit context; GPU fitting is off' : `${entry.vramFraction} of free-after-weights GPU memory`
          : name === 'max-tokens' ? entry.maxTokens === undefined ? `auto (${entry.contextWindow ? defaultMaxTokens(entry.contextWindow) : 'context not fitted'})` : String(entry.maxTokens)
            : entry.artifactPath;
      const allowed = name === 'context' ? `Allowed: 1..${metadata.maximumContext} tokens.`
        : name === 'vram' ? 'Allowed: a fraction above 0 and at most 1.'
          : name === 'max-tokens' ? `Allowed: auto or 1..${entry.contextWindow ?? metadata.maximumContext} tokens.`
            : 'Allowed: an existing local UMA path.';
      return [`${name} — Sipp setting`, sippOptionDescriptions[name], `Current: ${current}.`, allowed,
        `Change: ${command} set ${name} <value>`, ...(name === 'path' ? [] : [`Reset: ${command} reset ${name}`])].join('\n');
    }
    const domain = metadata.tuningDomains[name];
    if (!domain) throw new Error(`Unknown config option ${name}; run ${command} to list options`);
    const guidance = tuningGuidance(metadata, name);
    const values = guidance?.values ? Object.entries(guidance.values)
      .filter(([value]) => Number(value) >= domain.minimum && Number(value) <= domain.maximum)
      .map(([value, description]) => `  ${value} — ${description}`) : [];
    return [`${name} — UMA deployment tuning`,
      guidance?.description ?? 'This UMA declares the numeric domain but provides no description or value labels.',
      `Current: ${entry.tuning?.[name] ?? domain.default}${entry.tuning?.[name] === undefined ? ' (artifact default)' : ''}.`,
      `Allowed: ${domain.minimum}..${domain.maximum}; default ${domain.default}${domain.minimum === domain.maximum ? '; fixed' : ''}.`,
      ...(values.length ? ['Values:', ...values] : []),
      ...(guidance ? ['Explanation source: known Qwen3.8 CUDA package source; not embedded in the UMA.'] : []),
      'This Sipp build cannot apply tuning overrides; changing this option is unavailable.'].join('\n');
  }
  models() { return this.current.document.models.map((entry, index) => {
    const config = this.current.configurations.find(value => value.model.id === entry.id);
    const error = this.current.errors.find(value => value.index === index);
    return `${index + 1}. ${entry.id ?? entry.artifactPath}: ${config ? `ready, context ${config.model.contextWindow}, output ${config.model.maxTokens}` : `BLOCKED: ${error?.message ?? 'unavailable'}`}`;
  }).join('\n') || 'No Warp models. Use /warp add <local.uma>.'; }
  async inspect(id: string) {
    const index = this.index(id), entry = this.current.document.models[index]!;
    const displayId = entry.id ?? id;
    let metadata;
    try { metadata = await readUmaMetadata(this.artifact(entry)); } catch (error) { return `${displayId}\nArtifact: ${entry.artifactPath}\nBLOCKED: ${String(error)}`; }
    const config = this.current.configurations.find(value => value.model.id === displayId);
    return [`${displayId}${config ? ' [ready]' : ' [needs attention]'}`, `Artifact: ${entry.artifactPath}`,
      'Sipp settings:',
      `  context: ${entry.contextWindow ?? 'not fitted'} (UMA maximum ${metadata.maximumContext}) — conversation token window`,
      `  vram: ${entry.vramFraction === undefined ? 'explicit context' : `${entry.vramFraction} of free-after-weights GPU memory`} — automatic context fitting`,
      `  max-tokens: ${config?.model.maxTokens ?? entry.maxTokens ?? (entry.contextWindow ? `auto (${defaultMaxTokens(entry.contextWindow)})` : 'auto')} — response token limit`,
      '  path: local UMA file shown above',
      'UMA metadata:',
      `  family: ${metadata.family}; checkpoint: ${metadata.sourceCheckpoint ?? 'not declared'}`,
      `  revision: ${metadata.modelRevision}; build: ${metadata.artifactIdentity}`,
      `  tools: ${metadata.tools}; thinking: ${metadata.thinking}${metadata.thinkingSwitchable ? ' (switchable in Pi)' : ''}; continuation: ${metadata.continues}`,
      `  sampling defaults (read-only; Warp is greedy): ${JSON.stringify(metadata.samplingDefaults ?? {})}`,
      `  tunables (this Sipp build cannot apply overrides):\n${await this.tune(id)}`,
      ...this.current.errors.filter(error => error.index === index).map(error => `BLOCKED: ${error.message}`),
      `Details: /warp config ${displayId} <name>`,
      `Change: /warp config ${displayId} set <name> <value>`,
      `Reset: /warp config ${displayId} reset <name>`,
      `Startup default: /warp config ${displayId} default`].join('\n');
  }
}

export interface WarpCommandEnvironment {
  cwd: string;
  setDefault?: (id: string) => Promise<void>;
  applyReload?: (catalog: WarpCatalog) => Promise<void>;
}
export async function executeWarpCommand(words: string[], service: WarpCatalogService, env: WarpCommandEnvironment): Promise<string> {
  const [command, ...args] = words;
  if (!command) return warpUsage;
  if (command === 'info') {
    if (args.length) throw new Error('Usage: /warp info');
    return `Warp catalog: ${service.filename}\n${service.models()}`;
  }
  if (command === 'add') {
    if (!args[0] || args[0].startsWith('--')) throw new Error('Usage: /warp add <local.uma> [--context N | --vram F] [--max-tokens N]');
    const entry = await service.add(args[0], env.cwd, parseAddFlags(args.slice(1)));
    return `Saved ${entry.id}. Select it with /model warp/${entry.id}.`;
  }
  if (command === 'config') {
    if (!args.length) return `Warp catalog: ${service.filename}\n${service.models()}\nUse /warp config <id> to view Sipp settings and UMA options.`;
    if (args[0] === 'reload' && args.length === 1) {
      const next = await readCatalog(service.filename);
      if (env.applyReload) await env.applyReload(next);
      service.adopt(next);
      return `Warp catalog reloaded: ${service.filename}`;
    }
    if (args.length === 1) return service.inspect(args[0]!);
    if (args.length === 2 && args[1] === 'default') {
      const id = args[0]!;
      if (!service.catalog.configurations.some(config => config.model.id === id)) throw new Error(`Model ${id} is unavailable; view /warp config ${id}`);
      if (!env.setDefault) throw new Error('Pi default-model settings are unavailable');
      await env.setDefault(id);
      return `Pi startup default: warp/${id}.`;
    }
    if (args.length === 2) return service.describeOption(args[0]!, args[1]!);
    const [id, operation, name, value] = args;
    if (operation === 'set' && args.length === 4) {
      let changes: ModelChanges;
      if (name === 'context') changes = { context: positive(value!, name) };
      else if (name === 'vram') changes = { vram: fraction(value!) };
      else if (name === 'max-tokens') changes = { maxTokens: value === 'auto' ? 'auto' : positive(value!, name) };
      else if (name === 'path') { assertLocalArtifactPath(value); changes = { artifactPath: path.resolve(env.cwd, value) }; }
      else return service.tune(id!, { name: name!, value: unsigned(value!, name!) });
      const entry = await service.configure(id!, changes);
      return `Saved ${entry.id}.\n${await service.inspect(entry.id!)}`;
    }
    if (operation === 'reset' && args.length === 3) {
      if (name === 'context' || name === 'vram') {
        const entry = await service.refit(id!);
        return `Refitted ${entry.id}: ${entry.contextWindow} context tokens.`;
      }
      if (name === 'max-tokens') {
        const entry = await service.configure(id!, { maxTokens: 'auto' });
        return `Reset ${entry.id} max-tokens to auto.`;
      }
      if (name === 'path') throw new Error('path has no default; use /warp config <id> set path <local.uma>');
      return service.tune(id!, { name: name! });
    }
    throw new Error('Usage: /warp config <id> [<option> | set <option> <value> | reset <option> | default]');
  }
  if (command === 'remove') {
    if (args.length !== 1) throw new Error('Usage: /warp remove <id>');
    await service.remove(args[0]!); return `Removed ${args[0]} from the catalog; UMA file kept.`;
  }
  throw new Error(`Unknown Warp command ${command}.\n${warpUsage}`);
}

export function completeWarpArgument(prefix: string, service: WarpCatalogService): Array<{ value: string; label: string; description?: string }> {
  let parts: string[];
  try { parts = tokenizeWarpArguments(prefix); } catch { return []; }
  const endsSpace = /\s$/.test(prefix);
  const current = endsSpace ? '' : parts.pop() ?? '';
  const command = parts[0];
  const ids = service.catalog.document.models.map((entry, index) => entry.id ?? String(index + 1));
  let choices: string[] = [];
  if (!command) choices = ['info', 'add', 'remove', 'config'];
  else if (command === 'remove' && parts.length === 1) choices = ids;
  else if (command === 'config' && parts.length === 1) choices = [...ids, 'reload'];
  else if (command === 'config' && parts.length === 2) choices = ['set', 'reset', 'default', ...Object.keys(sippOptionDescriptions), ...Object.keys(service.catalog.configurations.find(config => config.model.id === parts[1])?.metadata.tuningDomains ?? {})];
  else if (command === 'config' && parts.length === 3 && ['set', 'reset'].includes(parts[2]!)) {
    choices = ['context', 'vram', 'max-tokens', 'path', ...Object.keys(service.catalog.configurations.find(config => config.model.id === parts[1])?.metadata.tuningDomains ?? {})];
  }
  else if (command === 'add' && parts.length >= 2) choices = ['--context', '--vram', '--max-tokens'].filter(flag => !parts.includes(flag));
  const stem = endsSpace ? prefix : prefix.slice(0, -current.length);
  return choices.filter(value => value.startsWith(current)).map(value => ({ value: stem + value, label: value }));
}
