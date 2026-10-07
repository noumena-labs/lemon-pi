import { execFileSync } from 'node:child_process';
import { cpus } from 'node:os';

/**
 * The build a host runs, named by the suffix of a hub file: `<model>-cuda.uma`, `<model>-m4-metal.uma`, `<model>-m5-metal.uma`.
 * An M5 Mac runs the M5 build; earlier Apple Silicon (M1 to M4) runs the M4 build.
 */
const hubTargets = ['cuda', 'm4-metal', 'm5-metal'] as const;
export type HubTarget = typeof hubTargets[number];

export interface HostDescription { platform: NodeJS.Platform; arch: string; cpu: string }

/** The CPU brand, e.g. `Apple M4 Pro`; macOS reports it through sysctl when Node's CPU list is empty. */
function cpuBrand(): string {
  const model = cpus()[0]?.model ?? '';
  if (model || process.platform !== 'darwin') return model;
  try { return execFileSync('sysctl', ['-n', 'machdep.cpu.brand_string'], { encoding: 'utf8', timeout: 2000 }).trim(); } catch { return ''; }
}

/** The target a host needs, or none: CUDA on x64 Windows and Linux, a Metal build on native arm64 macOS. */
export function detectTarget(host: HostDescription): HubTarget | undefined {
  if ((host.platform === 'win32' || host.platform === 'linux') && host.arch === 'x64') return 'cuda';
  // Under Rosetta the arch is x64 and the brand reads VirtualApple; the Metal runtime needs native arm64 anyway.
  if (host.platform !== 'darwin' || host.arch !== 'arm64') return undefined;
  return /\bApple M5\b/i.test(host.cpu) ? 'm5-metal' : 'm4-metal';
}

let detected: { target: HubTarget | undefined } | undefined;
/** This host's target, detected once; `WARP_HUB_TARGET` overrides it, e.g. to fetch another machine's build or to test. */
export function hostTarget(): HubTarget | undefined {
  const forced = process.env.WARP_HUB_TARGET?.trim().toLowerCase();
  if (forced) {
    if (!(hubTargets as readonly string[]).includes(forced)) throw new Error(`WARP_HUB_TARGET must be one of ${hubTargets.join(', ')}; got ${forced}`);
    return forced as HubTarget;
  }
  detected ??= { target: detectTarget({ platform: process.platform, arch: process.arch, cpu: cpuBrand() }) };
  return detected.target;
}

/** Why the hub offers nothing on a host without a build, e.g. `Warp has no builds for linux/arm64`; none when the host has one. */
export function unsupportedHost(target = hostTarget()): string | undefined {
  return target ? undefined : `Warp has no builds for ${process.platform}/${process.arch}`;
}

/** What a build is called in menus: its file name without the target suffix, e.g. `qwen38-gsq-rco-iq3s-dflash2`. */
export function buildName(file: string): string {
  return (file.split('/').pop() ?? file).replace(new RegExp(`(-(${hubTargets.join('|')}))?\\.uma$`, 'i'), '');
}

/** Whether a repository file is the build for a target: its file name ends in `-<target>.uma`. */
export function matchesTarget(file: string, target: HubTarget | undefined): boolean {
  return target !== undefined && (file.split('/').pop() ?? '').toLowerCase().endsWith(`-${target}.uma`);
}
