import type { GenerationMetrics } from './metrics.js';

export class MetricsState {
  current?: GenerationMetrics;
  last?: GenerationMetrics;

  start(metrics: GenerationMetrics): void { this.current = metrics; }
  finish(metrics: GenerationMetrics): void {
    this.last = structuredClone(metrics);
    this.current = undefined;
  }
}
