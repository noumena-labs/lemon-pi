import { existsSync, mkdirSync, readdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import type { NativeRuntimeConfig } from '@sipphq/sipp-server';
import { sippStoreDir } from './paths.js';

export type SippNative = typeof import('@sipphq/sipp-server');

/** The CUDA runtime library the vendored Windows binding links; it changes with the CUDA major Sipp is built for. */
export const cudaRuntimeDll = 'cublas64_13.dll';

/**
 * Windows finds the binding's CUDA libraries through PATH, and a terminal opened before CUDA was installed
 * still has the old PATH. When no PATH entry holds the runtime, the installed toolkits are searched (CUDA_PATH
 * first, then the newest) and the one that has it is put in front, for this process only. Returns whether the
 * runtime is reachable.
 */
export function ensureCudaRuntimeOnPath(env: NodeJS.ProcessEnv = process.env, exists: (file: string) => boolean = existsSync,
  toolkits = (root: string) => { try { return readdirSync(root); } catch { return []; } }): boolean {
  const entries = (env.PATH ?? env.Path ?? '').split(path.win32.delimiter).filter(Boolean);
  if (entries.some(entry => exists(path.win32.join(entry, cudaRuntimeDll)))) return true;
  const root = path.win32.join(env.ProgramFiles ?? 'C:\\Program Files', 'NVIDIA GPU Computing Toolkit', 'CUDA');
  const versions = toolkits(root).filter(name => /^v\d+/.test(name)).sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
  const found = [env.CUDA_PATH, ...versions.map(name => path.win32.join(root, name))].filter((home): home is string => !!home)
    .flatMap(home => [path.win32.join(home, 'bin', 'x64'), path.win32.join(home, 'bin')])
    .find(directory => exists(path.win32.join(directory, cudaRuntimeDll)));
  if (!found) return false;
  env.PATH = [found, ...entries].join(path.win32.delimiter);
  return true;
}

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
  const reachable = process.platform === 'win32' && backend === 'cuda' ? ensureCudaRuntimeOnPath() : true;
  const { entry } = resolveRuntime();
  try {
    const module = await import(pathToFileURL(entry).href);
    return ('default' in module ? module.default : module) as SippNative;
  } catch (error) {
    if (!reachable) throw new Error(`Warp needs the CUDA 13 runtime (${cudaRuntimeDll}), which is neither on PATH nor in an installed CUDA toolkit. Install the CUDA 13 toolkit, then start Pi again.`, { cause: error });
    throw error;
  }
}

/** A client on the shared model registry, so registration hashes are reused across projects. */
export function createClient(native: Pick<SippNative, 'SippClient'>): InstanceType<SippNative['SippClient']> {
  const storageRoot = sippStoreDir();
  mkdirSync(storageRoot, { recursive: true });
  return new native.SippClient({ storageRoot });
}

/** Device memory Sipp keeps free beside a load at least: its default residency safety margin. */
export const deviceMarginBytes = 512 * 2 ** 20;

export interface GpuInfo {
  ordinal: number; description: string; totalBytes: number; freeBytes: number;
  /** Device bytes Sipp gives a Warp load now: free memory less the reserve Warp keeps beside a session. */
  budgetBytes: number;
  /** The OS can evict this device's memory (Windows under WDDM), so Warp keeps a sixth of it free. */
  evictable?: boolean;
}

/** What newer Sipp builds export for Warp; the calls are absent from builds that predate them. */
interface WarpQueries {
  warpFeatures?(): string[];
  warpDeviceBudget?(runtime?: NativeRuntimeConfig | null): { freeBytes: number; totalBytes: number; evictable: boolean; budgetBytes: number };
}

/** The Warp features the loaded Sipp build reports, such as `deployment-tuning`. */
export function warpFeatures(native: WarpQueries): string[] {
  return native.warpFeatures?.() ?? [];
}

/** Refuses UMA tuning a Sipp build would not apply, rather than loading defaults while claiming overrides. */
export function assertWarpSupports(native: WarpQueries, load: WarpLoadSettings | undefined): void {
  if (load?.tuning && Object.keys(load.tuning).length && !warpFeatures(native).includes('deployment-tuning')) {
    throw new Error('This Sipp build cannot apply UMA tuning. Update the vendored Sipp (npm run vendor:sipp), or reset the tuning with /warp config <setting> reset.');
  }
}

/**
 * One CUDA device as Sipp reports it, with the device budget a Warp load gets there now. Builds without
 * `warpDeviceBudget` budget the free memory less Sipp's margin.
 */
export function gpuInfo(native: Pick<SippNative, 'backendObservabilityJson'> & WarpQueries, ordinal = 0): GpuInfo {
  const devices: { type: string; name?: string; description?: string; memoryTotalBytes: number; memoryFreeBytes: number }[] =
    JSON.parse(native.backendObservabilityJson(true)).devices.filter((device: { type: string }) => device.type === 'GPU');
  const gpu = devices.find(device => device.name === `CUDA${ordinal}`) ?? devices[ordinal];
  if (!gpu) throw new Error(ordinal ? `Sipp reports no GPU ${ordinal}` : 'Sipp reports no GPU');
  const description = gpu.description ?? gpu.name ?? `GPU ${ordinal}`;
  if (!native.warpDeviceBudget) return { ordinal, description, totalBytes: gpu.memoryTotalBytes, freeBytes: gpu.memoryFreeBytes, budgetBytes: Math.max(0, gpu.memoryFreeBytes - deviceMarginBytes) };
  let budget;
  // A device with no more free memory than Warp's reserve has no budget at all; Sipp says so by throwing.
  try { budget = native.warpDeviceBudget({ placement: { main_gpu: ordinal } }); }
  catch { return { ordinal, description, totalBytes: gpu.memoryTotalBytes, freeBytes: gpu.memoryFreeBytes, budgetBytes: 0 }; }
  return { ordinal, description, totalBytes: budget.totalBytes, freeBytes: budget.freeBytes, budgetBytes: budget.budgetBytes, evictable: budget.evictable };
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
