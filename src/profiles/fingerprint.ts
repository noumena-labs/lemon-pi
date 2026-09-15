import { createHash } from 'node:crypto';
import type { WarpTool } from '../runtime/types.js';
import type { ContextFingerprint } from './types.js';

function canonical(value: unknown): string {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return JSON.stringify(value);
  if (typeof value === 'number' && Number.isFinite(value)) return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (typeof value === 'object' && value && Object.getPrototypeOf(value) === Object.prototype) {
    return `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${canonical((value as Record<string, unknown>)[key])}`).join(',')}}`;
  }
  throw new Error('Fingerprint input must contain only JSON values');
}

export function createContextFingerprint(systemPrompt: string = '', tools: readonly WarpTool[] = []): ContextFingerprint {
  const hash = (text: string): string => createHash('sha256').update(text).digest('hex');
  return { systemPromptHash: hash(systemPrompt), toolSchemaHash: hash(canonical(tools)) };
}
