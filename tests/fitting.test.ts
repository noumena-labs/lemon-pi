import { expect, it, vi } from 'vitest';
import { deviceBudget, deviceMarginBytes } from '../src/runtime/fitting.js';
import { assertWarpSupports, gpuInfo, warpRuntimeConfig } from '../src/runtime/sipp.js';
import { chooseTrial, windowCandidates } from '../src/runtime/tune.js';

const gib = 2 ** 30;

it('fits the weights plus a share of the memory they leave', () => {
  expect(deviceBudget(24 * gib, 12 * gib, 0.75)).toBe(21 * gib);
  expect(deviceBudget(24 * gib, 4 * gib, 0.75)).toBe(19 * gib);
  expect(() => deviceBudget(24 * gib, 24 * gib, 0.75)).toThrow('do not fit');
  expect(() => deviceBudget(24 * gib, 12 * gib, 0)).toThrow('VRAM fraction');
});

it('caps the budget at what Sipp gives a load now', () => {
  expect(deviceBudget(24 * gib, 12 * gib, 1)).toBe(24 * gib - deviceMarginBytes);
  // A WDDM desktop card with 23 GiB free: Warp keeps a sixth of it, so a load gets 19 GiB.
  expect(deviceBudget(24 * gib, 12 * gib, 0.75, 19 * gib)).toBe(19 * gib);
  expect(deviceBudget(24 * gib, 12 * gib, 0.5, 19 * gib)).toBe(18 * gib);
  expect(() => deviceBudget(24 * gib, 12 * gib, 0.75, 12 * gib)).toThrow('Warp can use only 12.00 GiB');
});

it('builds one Warp runtime shape for fitting and loading', () => {
  expect(warpRuntimeConfig({ deviceMemoryBytes: 1024 })).toEqual({ warp: { kv_cache_bytes: 0, device_memory_bytes: 1024 } });
  expect(warpRuntimeConfig({ contextWindow: 8192 })).toEqual({ context: { n_ctx: 8192 }, warp: { kv_cache_bytes: 0 } });
});

it('reads the selected CUDA device and the budget Sipp gives a Warp load there', () => {
  const observability = () => JSON.stringify({ devices: [
    { type: 'CPU', name: 'CPU', memoryTotalBytes: 1, memoryFreeBytes: 1 },
    { type: 'GPU', name: 'CUDA0', description: 'Test GPU', memoryTotalBytes: 24 * gib, memoryFreeBytes: 23 * gib },
  ] });
  // An older build without warpDeviceBudget: the free memory less Sipp's margin.
  expect(gpuInfo({ backendObservabilityJson: observability })).toEqual({ ordinal: 0, description: 'Test GPU', totalBytes: 24 * gib, freeBytes: 23 * gib, budgetBytes: 23 * gib - deviceMarginBytes });
  expect(() => gpuInfo({ backendObservabilityJson: observability }, 1)).toThrow('no GPU 1');
  const warpDeviceBudget = vi.fn(() => ({ freeBytes: 23 * gib, totalBytes: 24 * gib, evictable: true, budgetBytes: 19 * gib }));
  expect(gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget })).toEqual({ ordinal: 0, description: 'Test GPU', totalBytes: 24 * gib, freeBytes: 23 * gib, budgetBytes: 19 * gib, evictable: true });
  expect(warpDeviceBudget).toHaveBeenCalledWith({ placement: { main_gpu: 0 } });
  // No more free than the reserve: Sipp refuses, which is a budget of nothing.
  const refusing = () => { throw new Error('no more than the reserve'); };
  expect(gpuInfo({ backendObservabilityJson: observability, warpDeviceBudget: refusing }).budgetBytes).toBe(0);
});

it('passes tuning to Sipp only when the build applies it', () => {
  expect(warpRuntimeConfig({ contextWindow: 4096, tuning: { window: 32 } })).toEqual({ context: { n_ctx: 4096 }, warp: { kv_cache_bytes: 0, tuning: { window: 32 } } });
  expect(warpRuntimeConfig({ contextWindow: 4096, tuning: {} })).toEqual({ context: { n_ctx: 4096 }, warp: { kv_cache_bytes: 0 } });
  expect(() => assertWarpSupports({}, { tuning: { window: 32 } })).toThrow('This Sipp build cannot apply UMA tuning');
  expect(() => assertWarpSupports({ warpFeatures: () => ['deployment-tuning'] }, { tuning: { window: 32 } })).not.toThrow();
  expect(() => assertWarpSupports({}, {})).not.toThrow();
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
