import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { gpuBudget, gpuInfo, loadSipp, type GpuInfo } from '../runtime/sipp.js';
import { hostTargets } from './target.js';

/**
 * What a download is checked against: the GPU a load would use, and the best compute capability of this machine's NVIDIA
 * GPUs, 86 for 8.6 and 0 without one. A value that is not known is absent, and refuses nothing.
 */
export interface HostGpu { gpu?: GpuInfo | undefined; cudaCapability?: number | undefined }

interface NvidiaGpu { name: string; totalBytes: number; freeBytes: number; cudaCapability: number }

/** The GPUs that `nvidia-smi` lists, or none when a line does not state every value. */
export function parseNvidiaGpus(output: string): NvidiaGpu[] | undefined {
  const lines = output.split('\n').map(line => line.trim()).filter(Boolean);
  const gpus = lines.map(line => /^(.+), (\d+), (\d+), (\d+)\.(\d)$/.exec(line)).filter(match => match !== null)
    .map(([, name, total, free, major, minor]) => ({ name: name!, totalBytes: Number(total) * 2 ** 20, freeBytes: Number(free) * 2 ** 20, cudaCapability: Number(major) * 10 + Number(minor) }));
  return gpus.length && gpus.length === lines.length ? gpus : undefined;
}

/** This machine's NVIDIA GPUs: an empty list without NVIDIA's driver, which installs `nvidia-smi`. */
async function nvidiaGpus(): Promise<NvidiaGpu[] | undefined> {
  try {
    const { stdout } = await promisify(execFile)('nvidia-smi', ['--query-gpu=name,memory.total,memory.free,compute_cap', '--format=csv,noheader,nounits'], { timeout: 5000, windowsHide: true });
    return parseNvidiaGpus(stdout);
  } catch (error) { return (error as NodeJS.ErrnoException).code === 'ENOENT' ? [] : undefined; }
}

/**
 * Reads this machine's GPU before a download. `nvidia-smi` runs beside Pi, where loading Sipp to ask holds Pi's screen
 * for up to a second, so Sipp is asked only on a Mac, or with several GPUs, of which it knows CUDA's first. Temporary:
 * Sipp does not report the compute capability or the Apple GPU family yet.
 */
export async function readHostGpu(reserveBytes?: number): Promise<HostGpu> {
  const nvidia = hostTargets().includes('cuda') ? await nvidiaGpus() : undefined;
  const [card, ...others] = nvidia ?? [];
  const gpu = card && !others.length ? gpuBudget(0, card.name, card.totalBytes, card.freeBytes, reserveBytes)
    : await loadSipp().then(sipp => gpuInfo(sipp, 0, reserveBytes)).catch(() => undefined);
  return { gpu, cudaCapability: nvidia && Math.max(0, ...nvidia.map(found => found.cudaCapability)) };
}
