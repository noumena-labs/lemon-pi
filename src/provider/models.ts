import { readFile } from 'node:fs/promises';
import path from 'node:path';
import type { Model } from '@earendil-works/pi-ai';
import type { WarpModel } from '../runtime/types.js';
import { readUmaMetadata, type UmaMetadata } from '../runtime/uma.js';

export interface WarpConfiguration { artifactPath: string; backend: 'cuda'; model: WarpModel; metadata: UmaMetadata }

export function toPiModel(model: WarpModel): Model<'warp-local'> {
  if (!model.id || !Number.isSafeInteger(model.contextWindow) || model.contextWindow <= 0 || !Number.isSafeInteger(model.maxTokens) || model.maxTokens <= 0 || model.maxTokens > model.contextWindow) {
    throw new Error('Warp model requires an ID and explicit positive contextWindow/maxTokens limits (maxTokens <= contextWindow)');
  }
  return { id: model.id, name: `Warp · ${model.name ?? model.id}`, api: 'warp-local', provider: 'warp', baseUrl: '',
    reasoning: model.capabilities.thinking,
    // Pi's high label represents model-default thinking, never graded effort.
    ...(model.capabilities.thinking ? { thinkingLevelMap: { off: model.capabilities.thinkingSwitchable ? 'off' : null, minimal: null, low: null, medium: null } } : {}),
    input: ['text'], contextWindow: model.contextWindow, maxTokens: model.maxTokens,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } };
}

/** Pi's compaction defaults (16384 reserved, 20000 kept) assume a very large window; these scale the same two settings to a local one. */
export function compactionSettings(contextWindow: number): { reserveTokens: number; keepRecentTokens: number } {
  return { reserveTokens: Math.max(4096, Math.floor(contextWindow / 8)), keepRecentTokens: Math.floor(contextWindow / 4) };
}

export async function readConfiguration(filename: string): Promise<WarpConfiguration> {
  const value: unknown = JSON.parse(await readFile(filename, 'utf8'));
  return parseConfiguration(value, filename);
}

export async function parseConfiguration(value: unknown, filename: string): Promise<WarpConfiguration> {
  if (!value || typeof value !== 'object') throw new Error('Warp configuration must be a JSON object');
  const config = value as Record<string, unknown>;
  if (typeof config.artifactPath !== 'string' || !config.artifactPath || (/^[a-z][a-z\d+.-]*:/i.test(config.artifactPath) && !/^[a-z]:[\\/]/i.test(config.artifactPath)) || config.artifactPath.startsWith('\\\\') || config.artifactPath.startsWith('//')) {
    throw new Error('artifactPath must identify a local file, not a URL or network share');
  }
  if (config.backend !== undefined && config.backend !== 'cuda') throw new Error('The initial Warp target requires backend: cuda');
  const artifactPath = path.resolve(path.dirname(filename), config.artifactPath);
  const metadata = await readUmaMetadata(artifactPath);
  if (metadata.backend !== 'cuda') throw new Error(`Unsupported UMA backend: ${metadata.backend}; this build requires cuda`);
  const contextWindow = (config.contextWindow ?? metadata.maximumContext) as number;
  const model: WarpModel = { id: metadata.modelRevision, name: metadata.family,
    contextWindow, maxTokens: (config.maxTokens ?? Math.min(2048, Math.max(1, Math.floor(contextWindow / 4)))) as number,
    capabilities: { tools: metadata.tools, thinking: metadata.thinking, thinkingSwitchable: metadata.thinkingSwitchable } };
  toPiModel(model);
  if (contextWindow > metadata.maximumContext) throw new Error('contextWindow exceeds UMA maximum context');
  return { artifactPath, backend: 'cuda', model, metadata };
}
