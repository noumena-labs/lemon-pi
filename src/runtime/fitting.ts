import { memoryBreakdown, memoryFixes, type GpuInfo } from './sipp.js';

export const defaultVramFraction = 0.75;
/**
 * The window Pi is told about for a model whose window is fitted at its next load, until that load measures
 * it. A first prompt is far smaller, and the measured window replaces it as soon as the model loads.
 */
export const provisionalContext = 32768;
const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(2)} GiB`;

/**
 * The device budget a window is fitted in: the weights plus `fraction` of the memory they leave, capped by
 * `availableBytes`, the budget a load gets now (free memory less the reserve Warp keeps).
 */
export function deviceBudget(totalBytes: number, weightBytes: number, fraction: number, availableBytes: number): number {
  return Math.min(weightBytes + Math.floor((totalBytes - weightBytes) * fraction), availableBytes);
}

/** Refuses a load whose weights cannot fit the budget, showing where the GPU's memory goes and what frees it. */
export function assertWeightsFit(gpu: GpuInfo, weightBytes: number): void {
  if (weightBytes >= gpu.totalBytes) throw new Error(`The model's weights (${gib(weightBytes)}) are larger than ${gpu.description} (${gib(gpu.totalBytes)}); it cannot run on this GPU.`);
  if (weightBytes >= gpu.budgetBytes) throw new Error(`Not enough free GPU memory to load the model. ${memoryBreakdown(gpu, weightBytes)}.\n${memoryFixes(gpu)}`);
}

/**
 * The device bytes a load states to Sipp: for a window fitted at this load, the weights plus the `vram` share
 * of what they leave; otherwise the budget Warp sets when it keeps its own reserve, or none (Sipp's budget).
 */
export function loadBudget(gpu: GpuInfo, weightBytes: number, vramFraction?: number): number | undefined {
  if (vramFraction !== undefined) return deviceBudget(gpu.totalBytes, weightBytes, vramFraction, gpu.budgetBytes);
  return gpu.explicit ? gpu.budgetBytes : undefined;
}
