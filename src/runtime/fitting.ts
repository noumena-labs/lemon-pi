import { memoryBreakdown, memoryFixes, type GpuInfo } from './sipp.js';

/**
 * The window Pi is told about for a model whose window is fitted at its next load, until that load measures
 * it. A first prompt is far smaller, and the measured window replaces it as soon as the model loads.
 */
export const provisionalContext = 32768;
const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(2)} GiB`;

/** Refuses a load whose weights cannot fit the budget, showing where the GPU's memory goes and what frees it. */
export function assertWeightsFit(gpu: GpuInfo, weightBytes: number): void {
  if (weightBytes >= gpu.totalBytes) throw new Error(`The model's weights (${gib(weightBytes)}) are larger than ${gpu.description} (${gib(gpu.totalBytes)}); it cannot run on this GPU.`);
  if (weightBytes >= gpu.budgetBytes) throw new Error(`Not enough free GPU memory to load the model. ${memoryBreakdown(gpu, weightBytes)}.\n${memoryFixes(gpu)}`);
}
