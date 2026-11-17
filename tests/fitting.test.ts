import { expect, it, vi } from 'vitest';
import { assertWeightsFit, deviceBudget, loadBudget } from '../src/runtime/fitting.js';
import { gpuInfo, memoryBreakdown, minimumReserveBytes, warpRuntimeConfig } from '../src/runtime/sipp.js';
import { chooseTrial, windowCandidates } from '../src/runtime/tune.js';

const gib = 2 ** 30;

it('fits the weights plus a share of the memory they leave, capped at the budget a load gets now', () => {
  expect(deviceBudget(24 * gib, 12 * gib, 0.75, 23 * gib)).toBe(21 * gib);
  expect(deviceBudget(24 * gib, 4 * gib, 0.75, 23 * gib)).toBe(19 * gib);
  expect(deviceBudget(24 * gib, 12 * gib, 1, 22 * gib)).toBe(22 * gib);
});

it('builds one Warp runtime shape for fitting and loading', () => {
  expect(warpRuntimeConfig({ deviceMemoryBytes: 1024 })).toEqual({ warp: { kv_cache_bytes: 0, device_memory_bytes: 1024 } });
  expect(warpRuntimeConfig({ contextWindow: 8192 })).toEqual({ context: { n_ctx: 8192 }, warp: { kv_cache_bytes: 0 } });
});

it('reads the selected CUDA device and the budget a Warp load gets there', () => {
  const observability = () => JSON.stringify({ devices: [
    { type: 'CPU', name: 'CPU', memoryTotalBytes: 1, memoryFreeBytes: 1 },
    { type: 'GPU', name: 'CUDA0', description: 'Test GPU', memoryTotalBytes: 24 * gib, memoryFreeBytes: 23 * gib },
  ] });
  // Sipp's budget: a stated one comes back as stated; its own keeps a sixth of a WDDM card free, less elsewhere.
  const device = (evictable: boolean) => vi.fn((runtime?: { warp?: { device_memory_bytes?: number } } | null) => ({ ordinal: 0, freeBytes: 23 * gib, totalBytes: 24 * gib, evictable,
    budgetBytes: runtime?.warp?.device_memory_bytes ?? (evictable ? 19 : 21) * gib }));
  // A WDDM card: Warp keeps 1 GiB rather than a sixth, and states the budget.
  const wddm = device(true);
  expect(gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: wddm })).toEqual({ ordinal: 0, description: 'Test GPU', totalBytes: 24 * gib, freeBytes: 23 * gib, budgetBytes: 22 * gib, reserveBytes: gib, explicit: true, evictable: true });
  expect(wddm).toHaveBeenCalledWith({ placement: { main_gpu: 0 }, warp: { device_memory_bytes: 0 } });
  expect(() => gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: wddm }, 1)).toThrow('no GPU 1');
  // A set reserve applies on any card; a resident card otherwise keeps Sipp's budget.
  expect(gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: device(false) }, 0, 2 * gib)).toMatchObject({ budgetBytes: 21 * gib, reserveBytes: 2 * gib, explicit: true });
  const resident = gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: device(false) });
  expect(resident).toMatchObject({ budgetBytes: 21 * gib, reserveBytes: 2 * gib, evictable: false });
  expect(resident.explicit).toBeUndefined();
  // No more free than Sipp's reserve: Sipp refuses, which is a budget of nothing.
  const refusing = vi.fn((runtime?: { warp?: { device_memory_bytes?: number } } | null) => {
    if (runtime?.warp?.device_memory_bytes === undefined) throw new Error('no more than the reserve');
    return { ordinal: 0, freeBytes: 23 * gib, totalBytes: 24 * gib, evictable: false, budgetBytes: 0 };
  });
  expect(gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: refusing }).budgetBytes).toBe(0);
  expect(minimumReserveBytes).toBe(512 * 2 ** 20);
});

it('passes tuning to Sipp', () => {
  expect(warpRuntimeConfig({ contextWindow: 4096, tuning: { window: 32 } })).toEqual({ context: { n_ctx: 4096 }, warp: { kv_cache_bytes: 0, tuning: { window: 32 } } });
  expect(warpRuntimeConfig({ contextWindow: 4096, tuning: {} })).toEqual({ context: { n_ctx: 4096 }, warp: { kv_cache_bytes: 0 } });
});

it('tries the UMA default and powers of two across a window domain, and keeps only a faster same-text window', () => {
  expect(windowCandidates({ minimum: 16, maximum: 64, default: 16 })).toEqual([16, 32, 64]);
  expect(windowCandidates({ minimum: 4, maximum: 20, default: 12 })).toEqual([4, 8, 12, 16]);
  const trial = (window: number, speed: number, text = 'same') => ({ tuning: { window }, decodeTokensPerSecond: speed, outputTokens: 1, loadMs: 1, text });
  expect(chooseTrial([trial(16, 50), trial(32, 51)])!.tuning.window).toBe(16);
  expect(chooseTrial([trial(16, 50), trial(32, 60), trial(64, 80, 'other')])!.tuning.window).toBe(32);
  expect(chooseTrial([])).toBeUndefined();
});

it('passes per-model load settings to Sipp, leaving the pool to Sipp only when asked', () => {
  expect(warpRuntimeConfig({ contextWindow: 4096, kvCacheBytes: 1024, hostMemoryBytes: 2048, gpu: 1 }))
    .toEqual({ context: { n_ctx: 4096 }, placement: { main_gpu: 1 }, warp: { kv_cache_bytes: 1024, host_memory_bytes: 2048 } });
  expect(warpRuntimeConfig({ contextWindow: 4096, kvCacheBytes: 'auto' })).toEqual({ context: { n_ctx: 4096 }, warp: {} });
});

it('the 13 GiB model on a 16 GiB desktop card: refused by a sixth, loaded with the 1 GiB reserve', () => {
  const card = { ordinal: 0, description: 'Desktop GPU', totalBytes: 16 * gib, freeBytes: 14.5 * gib, evictable: true };
  const sixth = { ...card, budgetBytes: 14.5 * gib - 16 * gib / 6, reserveBytes: 16 * gib / 6 };
  expect(() => assertWeightsFit(sixth, 12.5 * gib)).toThrow(/Not enough free GPU memory[\s\S]*in use 1\.50 GiB · reserve 2\.67 GiB · weights 12\.50 GiB → 0\.67 GiB short[\s\S]*gpu-reserve/);
  const reserved = { ...card, budgetBytes: 13.5 * gib, reserveBytes: gib, explicit: true };
  expect(() => assertWeightsFit(reserved, 12.5 * gib)).not.toThrow();
  expect(memoryBreakdown(reserved, 12.5 * gib)).toBe('Desktop GPU 16.00 GiB: in use 1.50 GiB · reserve 1.00 GiB · weights 12.50 GiB → 1.00 GiB left for the context window');
  expect(() => assertWeightsFit(reserved, 17 * gib)).toThrow('cannot run on this GPU');
  // A stated window takes the whole budget; a window fitted at load takes the weights plus the vram share.
  expect(loadBudget(reserved, 12.5 * gib)).toBe(13.5 * gib);
  expect(loadBudget(reserved, 12.5 * gib, 0.2)).toBe(12.5 * gib + Math.floor(3.5 * gib * 0.2));
  expect(loadBudget(reserved, 12.5 * gib, 0.75)).toBe(13.5 * gib);
  expect(loadBudget({ ...reserved, explicit: undefined }, 12.5 * gib)).toBeUndefined();
});
