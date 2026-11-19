import { expect, it, vi } from 'vitest';
import { assertWeightsFit } from '../src/runtime/fitting.js';
import { gpuInfo, memoryBreakdown, minimumReserveBytes, warpRuntimeConfig } from '../src/runtime/sipp.js';
import { chooseTrial, windowCandidates } from '../src/runtime/tune.js';

const gib = 2 ** 30;

it('builds one Warp runtime shape for fitting and loading', () => {
  expect(warpRuntimeConfig({ deviceMemoryBytes: 1024 })).toEqual({ warp: { kv_cache_bytes: 0, device_memory_bytes: 1024 } });
  expect(warpRuntimeConfig({ contextWindow: 8192 })).toEqual({ context: { n_ctx: 8192 }, warp: { kv_cache_bytes: 0 } });
});

it('reads the selected CUDA device and the budget a Warp load gets there', () => {
  const observability = () => JSON.stringify({ devices: [
    { type: 'CPU', name: 'CPU', memoryTotalBytes: 1, memoryFreeBytes: 1 },
    { type: 'GPU', name: 'CUDA0', description: 'Test GPU', memoryTotalBytes: 24 * gib, memoryFreeBytes: 23 * gib },
  ] });
  // A stated budget skips Sipp's own reserve, so Sipp reports the device as it is.
  const device = (freeBytes: number) => vi.fn(() => ({ ordinal: 0, freeBytes, totalBytes: 24 * gib, evictable: true, budgetBytes: 0 }));
  // Warp leaves 512 MiB free by default, on every card, rather than Sipp's share of the card.
  const free = device(23 * gib);
  expect(gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: free })).toEqual({ ordinal: 0, description: 'Test GPU', totalBytes: 24 * gib, freeBytes: 23 * gib, budgetBytes: 22.5 * gib, reserveBytes: minimumReserveBytes });
  expect(free).toHaveBeenCalledWith({ placement: { main_gpu: 0 }, warp: { device_memory_bytes: 0 } });
  expect(() => gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: free }, 1)).toThrow('no GPU 1');
  expect(gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: free }, 0, 2 * gib)).toMatchObject({ budgetBytes: 21 * gib, reserveBytes: 2 * gib });
  // No more free than the reserve: a budget of nothing.
  expect(gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: device(256 * 2 ** 20) }).budgetBytes).toBe(0);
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
  expect(warpRuntimeConfig({ contextWindow: 4096, kvCacheBytes: 1024, gpu: 1 }))
    .toEqual({ context: { n_ctx: 4096 }, placement: { main_gpu: 1 }, warp: { kv_cache_bytes: 1024 } });
  expect(warpRuntimeConfig({ contextWindow: 4096, kvCacheBytes: 'auto' })).toEqual({ context: { n_ctx: 4096 }, warp: {} });
});

it('the 13 GiB model on a 16 GiB desktop card: refused by a sixth, loaded with a 1 GiB reserve', () => {
  const card = { ordinal: 0, description: 'Desktop GPU', totalBytes: 16 * gib, freeBytes: 14.5 * gib };
  const sixth = { ...card, budgetBytes: 14.5 * gib - 16 * gib / 6, reserveBytes: 16 * gib / 6 };
  expect(() => assertWeightsFit(sixth, 12.5 * gib)).toThrow(/Not enough free GPU memory[\s\S]*in use 1\.50 GiB · reserve 2\.67 GiB · weights 12\.50 GiB → 0\.67 GiB short[\s\S]*gpu-reserve/);
  const reserved = { ...card, budgetBytes: 13.5 * gib, reserveBytes: gib };
  expect(() => assertWeightsFit(reserved, 12.5 * gib)).not.toThrow();
  expect(memoryBreakdown(reserved, 12.5 * gib)).toBe('Desktop GPU 16.00 GiB: in use 1.50 GiB · reserve 1.00 GiB · weights 12.50 GiB → 1.00 GiB left for the session');
  expect(() => assertWeightsFit(reserved, 17 * gib)).toThrow('cannot run on this GPU');
});
