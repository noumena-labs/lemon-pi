import path from 'node:path';
import type { Model } from '@earendil-works/pi-ai';
import type { WarpModel } from '../runtime/types.js';
import { namedEffort, readUmaMetadata, type UmaMetadata } from '../runtime/uma.js';
import { defaultVramFraction, provisionalContext } from '../runtime/fitting.js';
import type { WarpLoadSettings } from '../runtime/sipp.js';

export function assertLocalArtifactPath(value: unknown): asserts value is string {
  // Windows reads either separator, so `\/host/share` is as much a network share as `\\host\share`; a long
  // local path (`\\?\C:\…`) is not one. A drive-relative `C:file` stays refused: it resolves against that
  // drive's working directory, not the catalog's.
  if (typeof value !== 'string' || !value || (/^[a-z][a-z\d+.-]*:/i.test(value) && !/^[a-z]:[\\/]/i.test(value))
    || (/^[\\/]{2}/.test(value) && !/^[\\/]{2}\?[\\/][a-z]:[\\/]/i.test(value))) {
    throw new Error('artifactPath must identify a local file, not a URL or network share');
  }
}
/** Checks a catalog entry's tuning against the domains its UMA declares; Warp refuses anything else at load. */
export function validateTuning(value: unknown, metadata: UmaMetadata): Record<string, number> {
  const tuning = tuningShape(value);
  for (const [name, setting] of Object.entries(tuning)) {
    // An own domain only: a tuning named `constructor` must not find Object's and pass unchecked.
    const domain = Object.hasOwn(metadata.tuningDomains, name) ? metadata.tuningDomains[name] : undefined;
    if (!domain) throw new Error(`This UMA declares no tuning ${name}${Object.keys(metadata.tuningDomains).length ? `; it declares ${Object.keys(metadata.tuningDomains).sort().join(', ')}` : ''}`);
    if (setting < domain.minimum || setting > domain.maximum) throw new Error(`${name} must be an integer from ${domain.minimum} to ${domain.maximum}`);
  }
  return tuning;
}
function tuningShape(value: unknown): Record<string, number> {
  if (value === undefined) return {};
  if (!value || typeof value !== 'object' || Array.isArray(value) || Object.values(value).some(setting => !Number.isSafeInteger(setting) || (setting as number) < 0)) {
    throw new Error('tuning must be an object of unsigned integer values');
  }
  return value as Record<string, number>;
}

/**
 * `vramFraction` is set when the window is fitted to the GPU, absent when it was stated. `pendingFit` marks a
 * fitted window the next load measures: until then `model.contextWindow` is provisional.
 */
export interface WarpConfiguration { artifactPath: string; backend: 'cuda' | 'metal'; model: WarpModel; metadata: UmaMetadata; vramFraction?: number; pendingFit?: boolean; load?: WarpLoadSettings }

/**
 * What a loaded endpoint depends on. Configurations with equal keys share one resident model, so a new ID
 * rebinds it instead of reloading the weights and session.
 */
export function loadKey(configuration: WarpConfiguration): string {
  const artifact = path.resolve(configuration.artifactPath);
  const load = configuration.load ?? {};
  const tuning = Object.entries(load.tuning ?? {}).sort(([a], [b]) => a.localeCompare(b));
  // A window fitted at load is whatever that share yields, so the share stands for it until it is measured.
  const window = configuration.pendingFit ? `fit ${configuration.vramFraction}` : configuration.model.contextWindow;
  return JSON.stringify([process.platform === 'win32' ? artifact.toLowerCase() : artifact, configuration.metadata.artifactIdentity, window,
    load.kvCacheBytes ?? 0, load.hostMemoryBytes ?? null, load.gpu ?? 0, tuning, load.gpuReserveBytes ?? null]);
}

/** Validates the per-model load settings of a catalog entry. */
export function loadSettings(config: Record<string, unknown>): WarpLoadSettings {
  const { kvCacheBytes, hostMemoryBytes, gpu } = config;
  const tuning = tuningShape(config.tuning);
  if (kvCacheBytes !== undefined && kvCacheBytes !== 'auto' && !(Number.isSafeInteger(kvCacheBytes) && (kvCacheBytes as number) >= 0)) throw new Error('kvCacheBytes must be auto or an unsigned byte count');
  if (hostMemoryBytes !== undefined && !(Number.isSafeInteger(hostMemoryBytes) && (hostMemoryBytes as number) > 0)) throw new Error('hostMemoryBytes must be a positive byte count');
  if (gpu !== undefined && !(Number.isSafeInteger(gpu) && (gpu as number) >= 0)) throw new Error('gpu must be a CUDA device ordinal');
  return { ...(kvCacheBytes === undefined ? {} : { kvCacheBytes: kvCacheBytes as number | 'auto' }),
    ...(hostMemoryBytes === undefined ? {} : { hostMemoryBytes: hostMemoryBytes as number }), ...(gpu === undefined ? {} : { gpu: gpu as number }),
    ...(Object.keys(tuning).length ? { tuning } : {}) };
}

export function toPiModel(model: WarpModel): Model<'warp-local'> {
  if (!model.id || !Number.isSafeInteger(model.contextWindow) || model.contextWindow <= 0) throw new Error('Warp model requires an ID and an explicit positive contextWindow');
  return { id: model.id, name: `Warp · ${model.name ?? model.id}`, api: 'warp-local', provider: 'warp', baseUrl: '',
    reasoning: model.capabilities.thinking,
    // Pi's high is the model's default thinking (or the template's own `high`); another level is offered where the artifact's
    // template declares one of that name. Pi offers xhigh and max only when mapped, and the others unless mapped to null.
    ...(model.capabilities.thinking ? { thinkingLevelMap: { off: model.capabilities.thinkingSwitchable ? 'off' : null,
      minimal: namedEffort(model.capabilities, 'minimal') ?? null, low: namedEffort(model.capabilities, 'low') ?? null, medium: namedEffort(model.capabilities, 'medium') ?? null,
      ...Object.fromEntries((['xhigh', 'max'] as const).flatMap(level => namedEffort(model.capabilities, level) ? [[level, level]] : [])) } } : {}),
    // A response may use whatever the window leaves, so every length stop is one the window ended, which Pi
    // compacts and retries.
    input: ['text'], contextWindow: model.contextWindow, maxTokens: model.contextWindow,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } };
}

/**
 * Output tokens compaction keeps room for. A turn that reasons and then writes a file in a single tool call
 * needs thousands. It does not bound a response, which may use the whole window: Warp allocates nothing for
 * output, and a response that fills the window is one Pi compacts and retries.
 */
export function responseReserve(contextWindow: number): number {
  return Math.min(16384, Math.max(1, Math.floor(contextWindow / 4)));
}

/**
 * Recent tokens a compaction keeps verbatim. Pi cuts no earlier than the previous checkpoint's kept tail, so
 * a compaction finds something to summarize only once the history after that tail outgrows this; an eighth of
 * the window leaves that history room to do so before the input and output allowance outgrow a small window.
 */
export function keepRecentTokens(contextWindow: number): number {
  return Math.max(1, Math.floor(contextWindow / 8));
}

/**
 * Pi's compaction defaults (16384 reserved, 20000 kept) assume a very large window; these scale the same two
 * settings to a local one. The reserve holds the response reserve plus room for the messages Pi only estimates,
 * so a turn is compacted before that room stops fitting; it never takes more than five eighths of
 * the window. That room is 4096 tokens, or an eighth of a window too small to spare it: a fixed 4096 held every
 * window under about 11K at the ceiling, where compaction is due at three eighths of the window - less than the
 * system prompt, a checkpoint and the kept tail fill - so a compaction was due again as soon as it finished.
 */
export function compactionSettings(contextWindow: number): { reserveTokens: number; keepRecentTokens: number } {
  const estimated = Math.min(4096, Math.floor(contextWindow / 8));
  return { reserveTokens: Math.min(Math.max(Math.floor(contextWindow / 8), responseReserve(contextWindow) + estimated), reserveCeiling(contextWindow)), keepRecentTokens: keepRecentTokens(contextWindow) };
}

/** The most a model's window lets compaction reserve: all but a quarter for history and an eighth for headroom. */
export function reserveCeiling(contextWindow: number): number {
  return Math.max(1, contextWindow - Math.floor(contextWindow / 4) - Math.max(1, Math.floor(contextWindow / 8)));
}

export async function readConfiguration(filename: string, modelId?: string): Promise<WarpConfiguration> {
  const { readCatalog } = await import('./catalog.js');
  const catalog = await readCatalog(filename);
  const configuration = modelId ? catalog.configurations.find(entry => entry.model.id === modelId) : catalog.configurations[0];
  if (!configuration) throw new Error(modelId ? `Warp model ${modelId} is not available: ${catalog.errors.map(error => error.message).join('; ')}` : catalog.errors.map(error => error.message).join('\n') || 'No Warp models configured');
  return configuration;
}

export function readableId(family: string): string {
  const id = family.trim().toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '');
  if (!id) throw new Error('UMA family must contain a readable model name');
  return id;
}

export async function parseConfiguration(value: unknown, filename: string): Promise<WarpConfiguration> {
  if (!value || typeof value !== 'object') throw new Error('Warp configuration must be a JSON object');
  const config = value as Record<string, unknown>;
  assertLocalArtifactPath(config.artifactPath);
  if (config.backend !== undefined && config.backend !== 'cuda' && config.backend !== 'metal') throw new Error('Warp requires backend: cuda or metal');
  const artifactPath = path.resolve(path.dirname(filename), config.artifactPath);
  const metadata = await readUmaMetadata(artifactPath);
  validateTuning(config.tuning, metadata);
  if (metadata.backend !== 'cuda' && metadata.backend !== 'metal') throw new Error(`Unsupported UMA backend: ${metadata.backend}; this build requires cuda or metal`);
  if (config.backend !== undefined && config.backend !== metadata.backend) throw new Error(`Configured backend ${config.backend} does not match UMA target ${metadata.backend}`);
  if (config.vramFraction !== undefined && (typeof config.vramFraction !== 'number' || !(config.vramFraction > 0 && config.vramFraction <= 1))) throw new Error('vramFraction must be a number above 0 and at most 1');
  // A Warp session is allocated in full for its window. Without a saved window, the next load fits one to the
  // GPU at the entry's share; Pi works with a provisional window until then.
  const pendingFit = config.contextWindow === undefined;
  const vramFraction = (config.vramFraction as number | undefined) ?? (pendingFit ? defaultVramFraction : undefined);
  const contextWindow = pendingFit ? Math.min(metadata.maximumContext, provisionalContext) : config.contextWindow as number;
  if (config.id !== undefined && (typeof config.id !== 'string' || !/^[a-z0-9][a-z0-9._-]*$/.test(config.id))) throw new Error('Invalid readable model id');
  const model: WarpModel = { id: (config.id as string | undefined) ?? readableId(metadata.family), name: metadata.family, revision: metadata.modelRevision,
    contextWindow,
    capabilities: { tools: metadata.tools, thinking: metadata.thinking, thinkingSwitchable: metadata.thinkingSwitchable,
      ...(metadata.reasoningEfforts ? { reasoningEfforts: metadata.reasoningEfforts } : {}),
      ...(metadata.defaultReasoningEffort ? { defaultReasoningEffort: metadata.defaultReasoningEffort } : {}) } };
  toPiModel(model);
  if (contextWindow > metadata.maximumContext) throw new Error('contextWindow exceeds UMA maximum context');
  const load = loadSettings(config);
  return { artifactPath, backend: metadata.backend, model, metadata, ...(vramFraction === undefined ? {} : { vramFraction }), ...(pendingFit ? { pendingFit } : {}),
    ...(Object.keys(load).length ? { load } : {}) };
}
