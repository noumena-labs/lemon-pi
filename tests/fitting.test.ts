import { expect, it } from 'vitest';
import { assertWeightsFit } from '../src/runtime/fitting.js';
import { gpuInfo, memoryBreakdown, minimumReserveBytes, warpRuntimeConfig } from '../src/runtime/sipp.js';
import { chooseTrial, windowCandidates } from '../src/runtime/tune.js';

const gib = 2 ** 30;

it('builds one Warp runtime shape for fitting and loading', () => {
  expect(warpRuntimeConfig({ deviceMemoryBytes: 1024 })).toEqual({ engines: { warp: { kv_cache_bytes: 0, device_memory_bytes: 1024 } } });
  expect(warpRuntimeConfig({ contextWindow: 8192 })).toEqual({ context: { n_ctx: 8192 }, engines: { warp: { kv_cache_bytes: 0 } } });
});

it('reads the selected GPU and the budget a Warp load gets there', () => {
  const native = (...devices: object[]) => ({ backendObservabilityJson: () => JSON.stringify({ devices: [
    { type: 'CPU', name: 'CPU', memoryTotalBytes: 1, memoryFreeBytes: 1 }, ...devices] }) });
  const cuda = (name: string, freeBytes: number) => ({ type: 'GPU', name, description: `Test ${name}`, memoryTotalBytes: 24 * gib, memoryFreeBytes: freeBytes });
  // Warp leaves 512 MiB free by default, on every card, rather than Sipp's share of the card.
  expect(gpuInfo(native(cuda('CUDA0', 23 * gib)))).toEqual({ ordinal: 0, description: 'Test CUDA0', totalBytes: 24 * gib, freeBytes: 23 * gib, budgetBytes: 22.5 * gib, reserveBytes: minimumReserveBytes });
  expect(gpuInfo(native(cuda('CUDA0', 23 * gib)), 0, 2 * gib)).toMatchObject({ budgetBytes: 21 * gib, reserveBytes: 2 * gib });
  // The device is matched by its name, whatever order Sipp lists the devices in.
  expect(gpuInfo(native(cuda('CUDA1', 20 * gib), cuda('CUDA0', 23 * gib)), 1)).toMatchObject({ description: 'Test CUDA1', freeBytes: 20 * gib });
  expect(gpuInfo(native({ type: 'GPU', name: 'MTL0', memoryTotalBytes: 16 * gib, memoryFreeBytes: 12 * gib }))).toMatchObject({ description: 'MTL0', freeBytes: 12 * gib });
  // Warp opens only the system default Metal device.
  expect(() => gpuInfo(native({ type: 'GPU', name: 'MTL1', memoryTotalBytes: 16 * gib, memoryFreeBytes: 12 * gib }), 1)).toThrow('no GPU 1');
  expect(() => gpuInfo(native(cuda('CUDA0', 23 * gib)), 1)).toThrow('no GPU 1');
  expect(() => gpuInfo(native({ type: 'GPU', name: 'Vulkan0', memoryTotalBytes: 24 * gib, memoryFreeBytes: 23 * gib }))).toThrow('no GPU');
  // A failed memory probe reports nothing in total; it is refused, not read as a full card.
  expect(() => gpuInfo(native({ ...cuda('CUDA0', 0), memoryTotalBytes: 0 }))).toThrow('could not read the memory of CUDA0');
  // No more free than the reserve: a budget of nothing.
  expect(gpuInfo(native(cuda('CUDA0', 256 * 2 ** 20))).budgetBytes).toBe(0);
  expect(minimumReserveBytes).toBe(512 * 2 ** 20);
});

it('passes tuning to Sipp', () => {
  expect(warpRuntimeConfig({ contextWindow: 4096, tuning: { window: 32 } })).toEqual({ context: { n_ctx: 4096 }, engines: { warp: { kv_cache_bytes: 0, tuning: { window: 32 } } } });
  expect(warpRuntimeConfig({ contextWindow: 4096, tuning: {} })).toEqual({ context: { n_ctx: 4096 }, engines: { warp: { kv_cache_bytes: 0 } } });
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
    .toEqual({ context: { n_ctx: 4096 }, placement: { main_gpu: 1 }, engines: { warp: { kv_cache_bytes: 1024 } } });
  expect(warpRuntimeConfig({ contextWindow: 4096, kvCacheBytes: 'auto' })).toEqual({ context: { n_ctx: 4096 }, engines: { warp: {} } });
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
