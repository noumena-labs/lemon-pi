import { execFile, execFileSync } from 'node:child_process';
import { cpus } from 'node:os';
import { promisify } from 'node:util';

/**
 * The Metal builds, named by the suffix of a hub file, each with the oldest Apple GPU family its kernels are correct on.
 * A newer GPU runs an older build too, so the newest comes first. Each file also states its family, which decides.
 */
const metalBuilds = { 'm5-metal': 10, 'm4-metal': 9 } as const;
export type HubTarget = 'cuda' | keyof typeof metalBuilds;
const metalTargets = Object.keys(metalBuilds) as (keyof typeof metalBuilds)[];
const hubTargets: readonly HubTarget[] = ['cuda', ...metalTargets];

/** `cudaCapability` is the best NVIDIA GPU's: 0 without one, and absent when it is not known. */
export interface HostDescription { platform: NodeJS.Platform; arch: string; cpu: string; cudaCapability?: number | undefined }

/** The CPU brand, e.g. `Apple M4 Pro`; macOS reports it through sysctl when Node's CPU list is empty. */
function cpuBrand(): string {
  const model = cpus()[0]?.model ?? '';
  if (model || process.platform !== 'darwin') return model;
  try { return execFileSync('sysctl', ['-n', 'machdep.cpu.brand_string'], { encoding: 'utf8', timeout: 2000 }).trim(); } catch { return ''; }
}

let detected: HostDescription | undefined;
/** This machine, read once. */
export function thisHost(): HostDescription {
  return detected ??= { platform: process.platform, arch: process.arch, cpu: cpuBrand() };
}

/** `WARP_HUB_TARGET` picks the builds of another machine, e.g. to fetch them or to test. */
function forcedTarget(): HubTarget | undefined {
  const forced = process.env.WARP_HUB_TARGET?.trim().toLowerCase();
  if (!forced) return undefined;
  if (!(hubTargets as readonly string[]).includes(forced)) throw new Error(`WARP_HUB_TARGET must be one of ${hubTargets.join(', ')}; got ${forced}`);
  return forced as HubTarget;
}

/**
 * The Apple GPU family a host's Metal builds are chosen for, from Apple's Metal feature set tables: M1 is 7, M2 is 8, M3
 * and M4 are 9, M5 is 10. A later chip has at least the family of the M5. A chip that is not named, as in a virtual
 * machine, counts as an M4; Warp checks the real family when it loads a model.
 */
export function appleFamily(host = thisHost()): number {
  const forced = forcedTarget();
  if (forced && forced !== 'cuda') return metalBuilds[forced];
  const chip = Number(/\bApple M(\d+)\b/i.exec(host.cpu)?.[1] ?? 4);
  return chip >= 5 ? 10 : chip >= 3 ? 9 : chip + 6;
}

const isAppleSilicon = (host: HostDescription) => host.platform === 'darwin' && host.arch === 'arm64';

/** The builds a host can run, best first: CUDA on x64 Windows and Linux, Metal by GPU family on native arm64 macOS. */
export function hostTargets(host = thisHost()): HubTarget[] {
  const forced = forcedTarget();
  if (forced === 'cuda') return ['cuda'];
  if (!forced) {
    if ((host.platform === 'win32' || host.platform === 'linux') && host.arch === 'x64') return ['cuda'];
    // Under Rosetta the arch is x64 and the brand reads VirtualApple; the Metal runtime needs native arm64 anyway.
    if (!isAppleSilicon(host)) return [];
  }
  const family = appleFamily(host);
  return metalTargets.filter(target => metalBuilds[target] <= family);
}

/** Why a host has no builds, e.g. `Warp has no builds for linux/arm64`; none when it has some. */
export function unsupportedHost(host = thisHost()): string | undefined {
  if (hostTargets(host).length) return undefined;
  return isAppleSilicon(host) ? `Warp's GPU calculations are not supported on ${host.cpu}` : `Warp has no builds for ${host.platform}/${host.arch}`;
}

/** One GPU as NVIDIA's driver describes it. `cudaCapability` is the number a file states: 86 for compute capability 8.6. */
export interface NvidiaGpu { name: string; totalBytes: number; freeBytes: number; cudaCapability: number }

/** The GPUs in the answer of `nvidiaGpus`' query, or none when a line does not state every value. */
export function parseNvidiaGpus(output: string): NvidiaGpu[] | undefined {
  const lines = output.split('\n').map(line => line.trim()).filter(Boolean);
  const gpus = lines.map(line => /^(.+), (\d+), (\d+), (\d+)\.(\d)$/.exec(line)).filter(match => match !== null)
    .map(([, name, total, free, major, minor]) => ({ name: name!, totalBytes: Number(total) * 2 ** 20, freeBytes: Number(free) * 2 ** 20, cudaCapability: Number(major) * 10 + Number(minor) }));
  return gpus.length && gpus.length === lines.length ? gpus : undefined;
}

/**
 * This machine's NVIDIA GPUs: an empty list without NVIDIA's driver, which installs `nvidia-smi`, and none when the tool
 * gives no full answer. It runs beside Pi, where loading Sipp to ask holds Pi's screen for up to a second. Temporary:
 * Sipp does not report the capability yet.
 */
export async function nvidiaGpus(): Promise<NvidiaGpu[] | undefined> {
  try {
    const { stdout } = await promisify(execFile)('nvidia-smi', ['--query-gpu=name,memory.total,memory.free,compute_cap', '--format=csv,noheader,nounits'], { timeout: 5000, windowsHide: true });
    return parseNvidiaGpus(stdout);
  } catch (error) { return (error as NodeJS.ErrnoException).code === 'ENOENT' ? [] : undefined; }
}

/** What a build is called in menus: its file name without the target suffix, e.g. `qwen38-gsq-rco-iq3s-dflash2`. */
export function buildName(file: string): string {
  return (file.split('/').pop() ?? file).replace(new RegExp(`(-(${hubTargets.join('|')}))?\\.uma$`, 'i'), '');
}

const targetOf = (file: string) => hubTargets.find(target => file.toLowerCase().endsWith(`-${target}.uma`));

/** Whether a file's name says that it is a build for one of these targets. */
export function matchesTarget(file: string, targets: readonly HubTarget[]): boolean {
  const target = targetOf(file);
  return target !== undefined && targets.includes(target);
}

/** The files a host is offered: of each model, the best build it can run. */
export function offeredBuilds(files: string[], targets: readonly HubTarget[]): string[] {
  const rank = (file: string) => targets.indexOf(targetOf(file)!);
  const model = (file: string) => file.slice(0, -`-${targetOf(file)}.uma`.length);
  const builds = files.filter(file => matchesTarget(file, targets));
  return builds.filter(file => !builds.some(other => model(other) === model(file) && rank(other) < rank(file)));
}
