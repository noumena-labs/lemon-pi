import { readFile } from 'node:fs/promises';
import path from 'node:path';
import type { Model } from '@earendil-works/pi-ai';
import type { WarpModel } from '../runtime/types.js';

export interface WarpConfiguration { artifactPath: string; backend: 'cuda'; model: WarpModel }

export function toPiModel(model: WarpModel): Model<'warp-local'> {
  if (!model.id || !Number.isSafeInteger(model.contextWindow) || model.contextWindow <= 0 || !Number.isSafeInteger(model.maxTokens) || model.maxTokens <= 0 || model.maxTokens > model.contextWindow) {
    throw new Error('Warp model requires an ID and explicit positive contextWindow/maxTokens limits (maxTokens <= contextWindow)');
  }
  return { id: model.id, name: `Warp · ${model.id}`, api: 'warp-local', provider: 'warp', baseUrl: '',
    reasoning: model.capabilities.thinking, input: ['text'], contextWindow: model.contextWindow, maxTokens: model.maxTokens,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } };
}

export async function readConfiguration(filename: string): Promise<WarpConfiguration> {
  const value: unknown = JSON.parse(await readFile(filename, 'utf8'));
  if (!value || typeof value !== 'object') throw new Error('Warp configuration must be a JSON object');
  const config = value as Record<string, unknown>;
  if (typeof config.artifactPath !== 'string' || !config.artifactPath || (/^[a-z][a-z\d+.-]*:/i.test(config.artifactPath) && !/^[a-z]:[\\/]/i.test(config.artifactPath)) || config.artifactPath.startsWith('\\\\') || config.artifactPath.startsWith('//')) {
    throw new Error('artifactPath must identify a local file, not a URL or network share');
  }
  if (config.backend !== 'cuda') throw new Error('The initial Warp target requires backend: cuda');
  const model: WarpModel = { id: typeof config.model === 'string' ? config.model : 'qwen38-27b-ud',
    contextWindow: config.contextWindow as number, maxTokens: config.maxTokens as number,
    capabilities: { tools: false, thinking: false } };
  toPiModel(model);
  return { artifactPath: path.resolve(path.dirname(filename), config.artifactPath), backend: 'cuda', model };
}
