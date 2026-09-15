import type { WarpUsage } from '../runtime/types.js';

export interface GenerationMetrics {
  model: string;
  engine: string;
  backend: string;
  profile?: string;
  profileMatched: boolean;
  mode: 'generic';
  startedAt: number;
  firstTextMs?: number;
  firstToolCallMs?: number;
  durationMs?: number;
  usage?: WarpUsage;
  status: 'running' | 'stop' | 'length' | 'toolUse' | 'error' | 'aborted';
}
