import type { WarpNativeStats, WarpUsage } from '../runtime/types.js';

export interface GenerationMetrics {
  model: string;
  engine: string;
  backend: string;
  startedAt: number;
  firstTokenMs?: number;
  firstTextMs?: number;
  firstToolCallMs?: number;
  durationMs?: number;
  wallTokensPerSecond?: number;
  nativeStats?: WarpNativeStats;
  usage?: WarpUsage;
  status: 'running' | 'stop' | 'length' | 'toolUse' | 'error' | 'aborted';
}
