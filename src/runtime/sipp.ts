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

/**
 * The `gpu-reserve` default and least value: Sipp's own residency floor. Warp states every load's budget, which
 * skips Sipp's share-of-the-card reserve: on a Windows desktop GPU that is a sixth of the card taken from memory
 * already free, 2.67 GiB on a 16 GiB card, enough to refuse a 13 GiB model.
 */
export const minimumReserveBytes = 512 * 2 ** 20;

export interface GpuInfo {
  ordinal: number; description: string; totalBytes: number; freeBytes: number;
  /** Device bytes a Warp load gets there now: free memory less the reserve Warp keeps beside a session. */
  budgetBytes: number;
  /** The reserve that budget leaves free. */
  reserveBytes: number;
}

interface BackendDevice { type: string; name?: string; description?: string; memoryFreeBytes?: number; memoryTotalBytes?: number }

/**
 * One device with the budget a Warp load gets there now: free memory less `reserveBytes` (the `gpu-reserve`).
 * Warp uses CUDA device `ordinal`, or the system default Metal device at ordinal 0: Sipp reports them as `CUDA<n>`
 * and `MTL0`.
 */
export function gpuInfo(native: Pick<SippNative, 'backendObservabilityJson'>, ordinal = 0, reserveBytes?: number): GpuInfo {
  const devices: BackendDevice[] = JSON.parse(native.backendObservabilityJson(true)).devices;
  const gpu = devices.find(device => device.type === 'GPU' && (device.name === `CUDA${ordinal}` || (ordinal === 0 && device.name === 'MTL0')));
  if (!gpu) throw new Error(ordinal ? `Sipp reports no GPU ${ordinal}` : 'Sipp reports no GPU');
  const totalBytes = gpu.memoryTotalBytes ?? 0, freeBytes = gpu.memoryFreeBytes ?? 0;
  if (totalBytes <= 0) throw new Error(`Sipp could not read the memory of ${gpu.name}`);
  const reserve = reserveBytes ?? minimumReserveBytes;
  return { ordinal, description: gpu.description ?? gpu.name ?? `GPU ${ordinal}`, totalBytes, freeBytes,
    budgetBytes: Math.max(0, freeBytes - reserve), reserveBytes: reserve };
}

const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(2)} GiB`;
/** Where a GPU's memory goes, for errors and `/warp info`: what others use, the reserve, the weights, and the rest. */
export function memoryBreakdown(gpu: GpuInfo, weightBytes?: number): string {
  const parts = [`in use ${gib(Math.max(0, gpu.totalBytes - gpu.freeBytes))}`, `reserve ${gib(gpu.reserveBytes)}`];
  if (weightBytes === undefined) return `${gpu.description} ${gib(gpu.totalBytes)}: ${parts.join(' · ')} → ${gib(gpu.budgetBytes)} for Warp`;
  const left = gpu.budgetBytes - weightBytes;
  return `${gpu.description} ${gib(gpu.totalBytes)}: ${parts.join(' · ')} · weights ${gib(weightBytes)} → ${left >= 0 ? `${gib(left)} left for the session` : `${gib(-left)} short`}`;
}
/** What frees GPU memory for Warp, most effective first. */
export function memoryFixes(gpu: GpuInfo): string {
  return `To make room: ${lowerReserve(gpu)}close other GPU applications, or unload another model.`;
}
const lowerReserve = (gpu: GpuInfo) => gpu.reserveBytes > minimumReserveBytes ? `lower the reserve (/warp config gpu-reserve ${Math.max(512, Math.floor(gpu.reserveBytes / 2 ** 20 / 2))}MiB), ` : '';
/**
 * What makes room for the session once the weights fit: a session needs a fixed amount beside the weights
 * plus some per position, and q8_0 KV roughly halves the per-position part.
 */
export function sessionFixes(gpu: GpuInfo, smallerKv: boolean, stated: boolean): string {
  const kv = smallerKv ? 'store the KV cache as q8_0 (/warp config kv_format 1), ' : '';
  const window = stated ? 'state a smaller window (/warp config context <tokens>), ' : '';
  return `A session needs a fixed amount of GPU memory beside the weights, plus some for each position of its window. To make room: ${kv}${window}${lowerReserve(gpu)}or close other GPU applications.`;
}

/** Per-model load settings a catalog entry may state; they shape the session, so they are part of the load key. */
export interface WarpLoadSettings {
  /** Prefix-state pool bytes; `auto` leaves it to Sipp, absent means 0. */
  kvCacheBytes?: number | 'auto';
  /** Device ordinal; absent means 0. */
  gpu?: number;
  /** Values for the UMA's declared tuning domains; a name left out takes the UMA default. */
  tuning?: Record<string, number>;
  /** The global `gpu-reserve`: device bytes Warp leaves free beside a session. Absent, `minimumReserveBytes`. */
  gpuReserveBytes?: number;
}

export interface WarpLoadOptions extends WarpLoadSettings {
  /** The served window; absent, Warp fits the largest one the device budget admits. */
  contextWindow?: number;
  /** The device budget: free memory less the reserve Warp keeps (`GpuInfo.budgetBytes`). */
  deviceMemoryBytes?: number;
}

/**
 * The one Sipp runtime shape for a Warp endpoint, shared by fitting and loading so both size the same session.
 *
 * The prefix-state pool is off by default: the full f16 KV window already occupies nearly all of a 24 GiB
 * card, and a settled-state pool cut short-prompt decode from ~75 to 15-40 tok/s in the 124,928-context
 * comparison. A request that extends the last prompt still continues the live state without it.
 */
export function warpRuntimeConfig(options: WarpLoadOptions): NativeRuntimeConfig {
  const kvCacheBytes = options.kvCacheBytes ?? 0;
  return {
    ...(options.contextWindow === undefined ? {} : { context: { n_ctx: options.contextWindow } }),
    ...(options.gpu ? { placement: { main_gpu: options.gpu } } : {}),
    engines: {
      warp: {
        ...(kvCacheBytes === 'auto' ? {} : { kv_cache_bytes: kvCacheBytes }),
        ...(options.deviceMemoryBytes === undefined ? {} : { device_memory_bytes: options.deviceMemoryBytes }),
        ...(options.tuning && Object.keys(options.tuning).length ? { tuning: options.tuning } : {}),
      },
    },
  };
}
