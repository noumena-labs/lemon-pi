import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, existsSync, readdirSync, readFileSync } from 'node:fs';
import { mkdir, rename, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { createGunzip } from 'node:zlib';
import { downloadFile, type DownloadProgress } from '../hub/download.js';
import { sidecarPath } from '../hub/models-dir.js';
import { cudaBundle } from './cuda-bundle.js';
import { sippHome } from './paths.js';

/** The CUDA runtime library the vendored Windows binding links; it changes with the CUDA major Sipp is built for. */
export const cudaRuntimeDll = 'cublas64_13.dll';
/** The CUDA libraries the vendored Linux binding links, dependencies first; sonames carry the CUDA major. */
export const cudaLinuxLibraries = ['libcudart.so.13', 'libcublasLt.so.13', 'libcublas.so.13'];
/** CUDA 13 runs on NVIDIA drivers from this major version on. */
export const minimumDriverMajor = 580;

export type CudaPlatform = 'win32-x64' | 'linux-x64';
/** One library of the CUDA bundle lemon-pi hosts, served gzipped as `<baseUrl>/<version>/<platform>/<name>.gz`. */
export interface CudaLibrary { name: string; size: number; sha256: string; gzipSize: number; gzipSha256: string }
/** NVIDIA's redistributable CUDA libraries the binding links, from one pinned CUDA redist release. */
export interface CudaBundle { version: string; baseUrl: string; platforms: Partial<Record<CudaPlatform, CudaLibrary[]>> }

const listDirectory = (directory: string) => { try { return readdirSync(directory); } catch { return []; } };
const newestFirst = (a: string, b: string) => b.localeCompare(a, undefined, { numeric: true });
const readLoaderCache = () => { try { return readFileSync('/etc/ld.so.cache', 'latin1'); } catch { return ''; } };
const pathEntries = (env: NodeJS.ProcessEnv) => (env.PATH ?? env.Path ?? '').split(path.win32.delimiter).filter(Boolean);
const windowsToolkits = (env: NodeJS.ProcessEnv) => path.win32.join(env.ProgramFiles ?? 'C:\\Program Files', 'NVIDIA GPU Computing Toolkit', 'CUDA');

export function cudaPlatform(platform: NodeJS.Platform = process.platform, arch: string = process.arch): CudaPlatform | undefined {
  if (arch !== 'x64') return undefined;
  return platform === 'win32' ? 'win32-x64' : platform === 'linux' ? 'linux-x64' : undefined;
}

/** `~/.sipp/cuda/<version>/<platform>`: outside lemon-pi's install, so an update does not download it again. */
export function cudaBundleDir(bundle: CudaBundle = cudaBundle, platform: CudaPlatform | undefined = cudaPlatform()): string {
  if (!platform) throw new Error(`lemon-pi has no CUDA download for ${process.platform} ${process.arch}`);
  return path.join(sippHome(), 'cuda', bundle.version, platform);
}

const completion = (directory: string) => path.join(directory, '.complete');
const completionText = (libraries: CudaLibrary[]) => JSON.stringify(libraries.map(({ name, sha256 }) => ({ name, sha256 })));

/** The downloaded libraries' folder once every file was verified there, so a load does not hash them again. */
export function readyCudaBundle(bundle: CudaBundle = cudaBundle, platform: CudaPlatform | undefined = cudaPlatform(), directory?: string): string | undefined {
  const libraries = platform && bundle.platforms[platform];
  if (!libraries?.length) return undefined;
  const folder = directory ?? cudaBundleDir(bundle, platform);
  try { return readFileSync(completion(folder), 'utf8') === completionText(libraries) && libraries.every(library => existsSync(path.join(folder, library.name))) ? folder : undefined; }
  catch { return undefined; }
}

/** Where CUDA 13 comes from: the loader's own search, an installed toolkit, or lemon-pi's download. */
export interface CudaLocation { kind: 'loader' | 'toolkit' | 'download'; directory?: string }
export interface CudaProbe {
  platform?: NodeJS.Platform;
  env?: NodeJS.ProcessEnv;
  exists?(file: string): boolean;
  toolkits?(directory: string): string[];
  loaderCache?(): string;
  /** The verified download folder; `readyCudaBundle()` when absent. */
  downloaded?: string | undefined;
}

/**
 * Finds CUDA 13 in the order a user expects: what the loader finds itself, then an installed toolkit
 * (CUDA_PATH first, then the newest), then lemon-pi's download. A toolkit found outside the loader's search
 * covers a terminal opened before CUDA was installed.
 */
export function locateCuda(probe: CudaProbe = {}): CudaLocation | undefined {
  const { platform = process.platform, env = process.env, exists = existsSync, toolkits = listDirectory, loaderCache = readLoaderCache } = probe;
  const downloaded = 'downloaded' in probe ? probe.downloaded : readyCudaBundle();
  if (platform === 'win32') {
    const entry = pathEntries(env).find(directory => exists(path.win32.join(directory, cudaRuntimeDll)));
    if (entry) return { kind: 'loader', directory: entry };
    const root = windowsToolkits(env);
    const toolkit = [env.CUDA_PATH, ...toolkits(root).filter(name => /^v\d+/.test(name)).sort(newestFirst).map(name => path.win32.join(root, name))]
      .filter((home): home is string => !!home)
      .flatMap(home => [path.win32.join(home, 'bin', 'x64'), path.win32.join(home, 'bin')])
      .find(directory => exists(path.win32.join(directory, cudaRuntimeDll)));
    if (toolkit) return { kind: 'toolkit', directory: toolkit };
  } else if (platform === 'linux') {
    const entries = (env.LD_LIBRARY_PATH ?? '').split(path.posix.delimiter).filter(Boolean);
    const cache = loaderCache();
    if (cudaLinuxLibraries.every(library => cache.includes(`${library}\0`) || entries.some(entry => exists(path.posix.join(entry, library))))) return { kind: 'loader' };
    const versions = toolkits('/usr/local').filter(name => /^cuda-13(\.|$)/.test(name)).sort(newestFirst);
    const toolkit = [env.CUDA_PATH, env.CUDA_HOME, ...versions.map(name => path.posix.join('/usr/local', name)), '/usr/local/cuda', '/opt/cuda']
      .filter((home): home is string => !!home)
      .flatMap(home => [path.posix.join(home, 'lib64'), path.posix.join(home, 'targets', 'x86_64-linux', 'lib')])
      .find(directory => cudaLinuxLibraries.every(library => exists(path.posix.join(directory, library))));
    if (toolkit) return { kind: 'toolkit', directory: toolkit };
  } else return undefined;
  return downloaded ? { kind: 'download', directory: downloaded } : undefined;
}

// glibc dlopen flags. RTLD_NODELETE keeps a preloaded library resident after Node closes it.
const RTLD_NOW = 0x2, RTLD_NODELETE = 0x1000;
const preload = (file: string) => { process.dlopen({ exports: {} }, file, RTLD_NOW | RTLD_NODELETE); };

/**
 * Makes CUDA 13 reachable for the binding about to load. Windows finds DLLs through PATH, so the folder goes
 * in front of it for this process. Linux reads LD_LIBRARY_PATH once at startup, so the libraries are loaded by
 * full path instead, dependencies first; the binding's own dependencies then resolve to them by soname.
 * Returns whether CUDA 13 is reachable.
 */
export function prepareCudaRuntime(probe: CudaProbe & { open?(file: string): void } = {}): boolean {
  const { platform = process.platform, env = process.env, open = preload } = probe;
  if (platform !== 'win32' && platform !== 'linux') return true;
  const location = locateCuda(probe);
  if (!location) return false;
  if (location.kind === 'loader' || !location.directory) return true;
  if (platform === 'win32') { env.PATH = [location.directory, ...pathEntries(env)].join(path.win32.delimiter); return true; }
  for (const library of cudaLinuxLibraries) {
    // Node loads the library, then rejects it as not being an addon; the load itself is what matters.
    try { open(path.posix.join(location.directory, library)); }
    catch (error) { if (!/did not self-register/.test(String(error))) return false; }
  }
  return true;
}

/** Installed CUDA toolkits other than CUDA 13, such as "CUDA 12.4": present, but unable to stand in for it. */
export function otherCudaToolkits(platform: NodeJS.Platform = process.platform, env: NodeJS.ProcessEnv = process.env, toolkits = listDirectory): string[] {
  const names = platform === 'win32'
    ? toolkits(windowsToolkits(env)).filter(name => /^v\d+/.test(name))
    : toolkits('/usr/local').filter(name => /^cuda-\d+/.test(name));
  return names.map(name => `CUDA ${name.replace(/^(v|cuda-)/, '')}`).filter(name => !/^CUDA 13(\.|$)/.test(name)).sort(newestFirst);
}

/**
 * Why the CUDA 13 libraries could not be found, naming any other installed CUDA that cannot stand in for them
 * and, when there is one, why lemon-pi's install could not download them. A driver unable to run CUDA 13 is
 * reported on its own first (`cudaDriverProblem`), so this message does not repeat it.
 */
export function cudaMissingMessage(platform: NodeJS.Platform = process.platform, others = otherCudaToolkits(platform), blocker?: string): string {
  const missing = platform === 'win32'
    ? `the CUDA 13 runtime (${cudaRuntimeDll}), which is neither on PATH nor in an installed CUDA toolkit`
    : `the CUDA 13 libraries (${cudaLinuxLibraries.join(', ')}), which are neither on the loader path nor in an installed CUDA toolkit`;
  const found = others.length
    ? ` Found ${others.join(', ')}, but CUDA libraries only serve their own major version; CUDA 13 installs beside ${others.length > 1 ? 'them' : 'it'}.`
    : '';
  // lemon-pi's npm install script downloads them; pnpm, bun and ignore-scripts skip it.
  const remedy = blocker ? `${blocker} Or install` : 'Reinstall lemon-pi with npm to download them (pi install npm:@sipphq/lemon-pi), or install';
  return `Warp needs ${missing}.${found} ${remedy} the CUDA 13 toolkit, then start Pi again.`;
}

/**
 * Why the NVIDIA driver cannot run CUDA 13, or undefined when it can. A driver whose version is unknown is let
 * through; whatever else is missing is reported separately.
 */
export function cudaDriverProblem(driver: NvidiaDriver | undefined): string | undefined {
  if (!driver) return `Warp needs an NVIDIA driver ${minimumDriverMajor} or newer to run CUDA 13, and no NVIDIA driver was found. Install the NVIDIA driver, then start Pi again.`;
  if (driver.major !== undefined && driver.major < minimumDriverMajor) {
    return `Warp needs NVIDIA driver ${minimumDriverMajor} or newer to run CUDA 13, but this machine has driver ${driver.version}. Update the NVIDIA driver, then start Pi again.`;
  }
  return undefined;
}

/** The installed NVIDIA driver: its version where nvidia-smi reports one, `{}` when only its library shows it is there. */
export interface NvidiaDriver { version?: string; major?: number }
export function nvidiaDriver(platform: NodeJS.Platform = process.platform, run = spawnSync, exists: (file: string) => boolean = existsSync,
  loaderCache = readLoaderCache): NvidiaDriver | undefined {
  const result = run('nvidia-smi', ['--query-gpu=driver_version', '--format=csv,noheader'], { encoding: 'utf8', timeout: 10_000, windowsHide: true });
  const version = result.status === 0 ? String(result.stdout).split(/\r?\n/)[0]?.trim() : undefined;
  if (version) return { version, major: Number.parseInt(version, 10) };
  // Without nvidia-smi on PATH, the driver's CUDA library still shows that a driver is installed.
  if (platform === 'win32') return exists(path.win32.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'nvcuda.dll')) ? {} : undefined;
  return loaderCache().includes('libcuda.so.1\0') || ['/usr/lib/wsl/lib/libcuda.so.1', '/usr/lib/x86_64-linux-gnu/libcuda.so.1', '/usr/lib64/libcuda.so.1'].some(exists) ? {} : undefined;
}

/** Why lemon-pi cannot download CUDA 13 here, or undefined when it can. */
export function cudaDownloadBlocker(driver: NvidiaDriver | undefined, bundle: CudaBundle = cudaBundle, platform: CudaPlatform | undefined = cudaPlatform()): string | undefined {
  if (!platform) return `lemon-pi downloads CUDA only for Windows x64 and Linux x64, not ${process.platform} ${process.arch}.`;
  if (!bundle.platforms[platform]?.length) return `This lemon-pi release has no CUDA ${bundle.version} download for ${platform}.`;
  if (!driver) return `No NVIDIA driver was found; install one (${minimumDriverMajor} or newer).`;
  if (driver.major !== undefined && driver.major < minimumDriverMajor) return `NVIDIA driver ${driver.version} is too old for CUDA 13; update it to ${minimumDriverMajor} or newer.`;
  return undefined;
}

export function cudaDownloadBytes(bundle: CudaBundle = cudaBundle, platform: CudaPlatform | undefined = cudaPlatform()): number {
  return (platform && bundle.platforms[platform] || []).reduce((sum, library) => sum + library.gzipSize, 0);
}

/** Gunzips `archive` into `target` through a temporary file, keeping it only when its size and sha256 match. */
async function inflateVerified(archive: string, target: string, library: CudaLibrary, signal?: AbortSignal): Promise<void> {
  const temporary = `${target}.${process.pid}.tmp`;
  const hash = createHash('sha256');
  let size = 0;
  const meter = new Transform({ transform(chunk: Buffer, _encoding, callback) { hash.update(chunk); size += chunk.length; callback(null, chunk); } });
  try {
    await pipeline(createReadStream(archive), createGunzip(), meter, createWriteStream(temporary), { signal });
    const hex = hash.digest('hex');
    if (size !== library.size || hex !== library.sha256) throw new Error(`${library.name} does not match its published sha256 (${hex}, expected ${library.sha256})`);
    await rename(temporary, target);
  } finally { await rm(temporary, { force: true }); }
}

async function verified(file: string, library: CudaLibrary): Promise<boolean> {
  if ((await stat(file).catch(() => undefined))?.size !== library.size) return false;
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk as Buffer);
  return hash.digest('hex') === library.sha256;
}

export interface CudaInstallOptions {
  signal?: AbortSignal;
  onProgress?(progress: DownloadProgress): void;
  bundle?: CudaBundle;
  platform?: CudaPlatform;
  directory?: string;
}

/**
 * Downloads this platform's CUDA libraries from lemon-pi's CDN into `cudaBundleDir()`. Each gzipped file is
 * resumable and checked against its published sha256 (the hub downloader), then inflated and checked again;
 * `.complete` is written last, so a folder without it is never used.
 */
export async function installCudaBundle(options: CudaInstallOptions = {}): Promise<string> {
  const bundle = options.bundle ?? cudaBundle, platform = options.platform ?? cudaPlatform();
  const libraries = platform && bundle.platforms[platform];
  if (!platform || !libraries?.length) throw new Error(cudaDownloadBlocker({}, bundle, platform)!);
  const directory = options.directory ?? cudaBundleDir(bundle, platform);
  if (readyCudaBundle(bundle, platform, directory)) return directory;
  const baseUrl = (process.env.LEMON_PI_CUDA_BASE_URL || bundle.baseUrl).replace(/\/+$/, '');
  const downloads = path.join(directory, '.download');
  await mkdir(downloads, { recursive: true });
  const total = cudaDownloadBytes(bundle, platform);
  let done = 0;
  for (const library of libraries) {
    const target = path.join(directory, library.name);
    if (!await verified(target, library)) {
      const archive = path.join(downloads, `${library.name}.gz`);
      await downloadFile({
        url: `${baseUrl}/${bundle.version}/${platform}/${library.name}.gz`, target: archive, size: library.gzipSize, sha256: library.gzipSha256,
        source: { repo: 'nvidia/cuda-redist', revision: bundle.version, file: `${platform}/${library.name}` },
        ...(options.signal ? { signal: options.signal } : {}),
        onProgress: progress => options.onProgress?.({ ...progress, received: done + progress.received, total }),
      });
      await inflateVerified(archive, target, library, options.signal);
      await rm(archive, { force: true }); await rm(sidecarPath(archive), { force: true });
    }
    done += library.gzipSize;
  }
  await rm(downloads, { recursive: true, force: true });
  await writeFile(completion(directory), completionText(libraries));
  return directory;
}
