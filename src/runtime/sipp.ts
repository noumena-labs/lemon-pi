import { existsSync, mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import type { NativeRuntimeConfig } from '@sipphq/sipp-server';
import { cudaDownloadBlocker, cudaDriverProblem, cudaMissingMessage, nvidiaDriver, otherCudaToolkits, prepareCudaRuntime } from './cuda.js';
import { sippStoreDir } from './paths.js';

export type SippNative = typeof import('@sipphq/sipp-server');

/**
 * The Sipp binding. An install from npm carries Sipp's router in its `sipp/` folder, and npm installed the
 * `@sipphq/lemon-pi-<platform>` package it loads beside lemon-pi; a development checkout uses the
 * repository-vendored `@sipphq/sipp-server` instead.
 */
export function resolveRuntime(from: string = import.meta.url): { name: 'bundled' | 'vendored'; entry: string } {
  // The nearest package.json above this file is lemon-pi's own root.
  for (let directory = path.dirname(fileURLToPath(from)); ; directory = path.dirname(directory)) {
    if (existsSync(path.join(directory, 'package.json'))) {
      const router = path.join(directory, 'sipp', 'router.js');
      if (existsSync(router)) return { name: 'bundled', entry: router };
      break;
    }
    if (path.dirname(directory) === directory) break;
  }
  try { return { name: 'vendored', entry: createRequire(from).resolve('@sipphq/sipp-server') }; }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'MODULE_NOT_FOUND') throw error;
    throw new Error('The Warp runtime is missing from this lemon-pi install. Reinstall it: pi install npm:@sipphq/lemon-pi');
  }
}

/** Load the binding for the artifact's backend. */
export async function loadSipp(backend: 'cuda' | 'metal' = process.platform === 'darwin' ? 'metal' : 'cuda'): Promise<SippNative> {
  process.env.SIPP_NODE_BACKEND = backend;
  delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
  const reachable = backend !== 'cuda' || prepareCudaRuntime();
  const { entry } = resolveRuntime();
  try {
    const module = await import(pathToFileURL(entry).href);
    return ('default' in module ? module.default : module) as SippNative;
  } catch (error) {
    if (backend === 'cuda') {
      // A driver too old for CUDA 13 is the first thing to fix, and the reason lemon-pi's install did not download
      // CUDA 13; it is reported alone. With a working driver, missing CUDA libraries are reported next.
      const driver = nvidiaDriver();
      const problem = cudaDriverProblem(driver)
        ?? (reachable ? undefined : cudaMissingMessage(process.platform, otherCudaToolkits(), cudaDownloadBlocker(driver)));
      if (problem) throw new Error(problem, { cause: error });
    }
    throw error;
  }
}

/** A client on the shared model registry, so registration hashes are reused across projects. */
export function createClient(native: Pick<SippNative, 'SippClient'>): InstanceType<SippNative['SippClient']> {
  const storageRoot = sippStoreDir();
  mkdirSync(storageRoot, { recursive: true });
  return new native.SippClient({ storageRoot });
}

/** The least `gpu-reserve`: Sipp's own residency safety margin, which a stated budget skips. */
export const minimumReserveBytes = 512 * 2 ** 20;
/**
 * The reserve Warp keeps free on a Windows desktop GPU (WDDM) unless `gpu-reserve` says otherwise. Sipp's own
 * rule there is a sixth of the card taken from memory that is already free, which double-counts what the
 * desktop holds: 2.67 GiB on a 16 GiB card, enough to refuse a 13 GiB model.
 */
export const evictableReserveBytes = 2 ** 30;

export interface GpuInfo {
  ordinal: number; description: string; totalBytes: number; freeBytes: number;
  /** Device bytes a Warp load gets there now: free memory less the reserve Warp keeps beside a session. */
  budgetBytes: number;
  /** The reserve that budget leaves free. */
  reserveBytes: number;
  /** Warp states `budgetBytes` to Sipp at load (a set or WDDM reserve); otherwise Sipp budgets the device itself. */
  explicit?: boolean;
  /** The OS can evict this device's memory (Windows under WDDM). */
  evictable: boolean;
}

/**
 * One device with the budget a Warp load gets there now. `reserveBytes` is the `gpu-reserve` setting; absent,
 * Warp keeps 1 GiB free on a WDDM GPU and leaves other GPUs to Sipp's own budget.
 */
export function gpuInfo(native: Pick<SippNative, 'backendObservabilityJson' | 'warpDeviceBudget'>, ordinal = 0, reserveBytes?: number): GpuInfo {
  const devices: { type: string; name?: string; description?: string }[] =
    JSON.parse(native.backendObservabilityJson(true)).devices.filter((device: { type: string }) => device.type === 'GPU');
  const gpu = devices.find(device => device.name === `CUDA${ordinal}`) ?? devices[ordinal];
  if (!gpu) throw new Error(ordinal ? `Sipp reports no GPU ${ordinal}` : 'Sipp reports no GPU');
  // A stated budget skips Sipp's own reserve, so this reports the device however little is free.
  const device = native.warpDeviceBudget({ placement: { main_gpu: ordinal }, warp: { device_memory_bytes: 0 } });
  const base = { ordinal, description: gpu.description ?? gpu.name ?? `GPU ${ordinal}`, totalBytes: device.totalBytes, freeBytes: device.freeBytes, evictable: device.evictable };
  const reserve = reserveBytes ?? (device.evictable ? evictableReserveBytes : undefined);
  if (reserve !== undefined) return { ...base, budgetBytes: Math.max(0, device.freeBytes - reserve), reserveBytes: reserve, explicit: true };
  // Sipp refuses a device with no more free memory than its reserve: nothing fits there.
  let budgetBytes = 0;
  try { budgetBytes = native.warpDeviceBudget({ placement: { main_gpu: ordinal } }).budgetBytes; } catch { /* Sipp's verdict: no budget. */ }
  return { ...base, budgetBytes, reserveBytes: device.freeBytes - budgetBytes };
}

const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(2)} GiB`;
/** Where a GPU's memory goes, for errors and `/warp info`: what others use, the reserve, the weights, and the rest. */
export function memoryBreakdown(gpu: GpuInfo, weightBytes?: number): string {
  const parts = [`in use ${gib(Math.max(0, gpu.totalBytes - gpu.freeBytes))}`, `reserve ${gib(gpu.reserveBytes)}`];
  if (weightBytes === undefined) return `${gpu.description} ${gib(gpu.totalBytes)}: ${parts.join(' · ')} → ${gib(gpu.budgetBytes)} for Warp`;
  const left = gpu.budgetBytes - weightBytes;
  return `${gpu.description} ${gib(gpu.totalBytes)}: ${parts.join(' · ')} · weights ${gib(weightBytes)} → ${left >= 0 ? `${gib(left)} left for the context window` : `${gib(-left)} short`}`;
}
/** What frees GPU memory for Warp, most effective first. */
export function memoryFixes(gpu: GpuInfo): string {
  const lower = gpu.reserveBytes > minimumReserveBytes ? `lower the reserve (/warp config gpu-reserve ${Math.max(512, Math.floor(gpu.reserveBytes / 2 ** 20 / 2))}MiB), ` : '';
  return `To make room: ${lower}close other GPU applications, or unload another model. A smaller context or kv_format 1 shrinks the window, not the weights.`;
}

/** Per-model load settings a catalog entry may state; they shape the session, so they are part of the load key. */
export interface WarpLoadSettings {
  /** Prefix-state pool bytes; `auto` leaves it to Sipp, absent means 0. */
  kvCacheBytes?: number | 'auto';
  /** Absent, Sipp budgets 1 GiB of host memory. */
  hostMemoryBytes?: number;
  /** Device ordinal; absent means 0. */
  gpu?: number;
  /** Values for the UMA's declared tuning domains; a name left out takes the UMA default. */
  tuning?: Record<string, number>;
  /** The global `gpu-reserve`: device bytes Warp leaves free beside a session. Absent, see `gpuInfo`. */
  gpuReserveBytes?: number;
}

export interface WarpLoadOptions extends WarpLoadSettings {
  /** The served window; absent, Warp fits the largest one the device budget admits. */
  contextWindow?: number;
  /** Absent, Sipp budgets the device's free memory less the reserve Warp keeps. */
  deviceMemoryBytes?: number;
}

/**
 * The one Sipp runtime shape for a Warp endpoint, shared by fitting and loading so both size the same session.
 *
 * The prefix-state pool is off by default: the full f16 KV window already occupies nearly all of a 24 GiB
 * card, and a settled-state pool cut short-prompt decode from ~75 to 15-40 tok/s in the 124,928-context
 * comparison. Live continuation still reuses the resident prefix without it.
 */
export function warpRuntimeConfig(options: WarpLoadOptions): NativeRuntimeConfig {
  const kvCacheBytes = options.kvCacheBytes ?? 0;
  return {
    ...(options.contextWindow === undefined ? {} : { context: { n_ctx: options.contextWindow } }),
    ...(options.gpu ? { placement: { main_gpu: options.gpu } } : {}),
    warp: {
      ...(kvCacheBytes === 'auto' ? {} : { kv_cache_bytes: kvCacheBytes }),
      ...(options.deviceMemoryBytes === undefined ? {} : { device_memory_bytes: options.deviceMemoryBytes }),
      ...(options.hostMemoryBytes === undefined ? {} : { host_memory_bytes: options.hostMemoryBytes }),
      ...(options.tuning && Object.keys(options.tuning).length ? { tuning: options.tuning } : {}),
    },
  };
}
