import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { gzipSync } from 'node:zlib';
import { afterEach, expect, it, vi } from 'vitest';
import {
  cudaDownloadBlocker, cudaDriverProblem, cudaLinuxLibraries, cudaPlatform, cudaMissingMessage, cudaRuntimeDll, installCudaBundle, locateCuda, nvidiaDriver,
  otherCudaToolkits, prepareCudaRuntime, readyCudaBundle, type CudaBundle,
} from '../src/runtime/cuda.js';

const sha256 = (buffer: Buffer) => createHash('sha256').update(buffer).digest('hex');
const cleanup: (() => Promise<void>)[] = [];
afterEach(async () => { vi.unstubAllEnvs(); for (const step of cleanup.splice(0)) await step(); });

it('finds the CUDA runtime in an installed toolkit when a stale PATH lacks it', () => {
  const toolkit = String.raw`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA`, windows = String.raw`C:\Windows`;
  const cuda13 = String.raw`${toolkit}\v13.0\bin\x64`, cuda12 = String.raw`${toolkit}\v12.4\bin`;
  const present = new Set([[cuda13, cudaRuntimeDll].join('\\')]);
  const probe = { platform: 'win32' as const, exists: (file: string) => present.has(file), toolkits: () => ['v12.4', 'v13.0'], downloaded: undefined };
  // A terminal opened before CUDA 13 was installed: the newest toolkit that has the runtime goes first, for this process.
  const stale = { PATH: `${cuda12};${windows}`, ProgramFiles: String.raw`C:\Program Files` };
  expect(prepareCudaRuntime({ ...probe, env: stale })).toBe(true);
  expect(stale.PATH).toBe(`${cuda13};${cuda12};${windows}`);
  // A PATH that already reaches it is left alone.
  const current = { PATH: `${cuda13};${windows}` };
  expect(locateCuda({ ...probe, env: current })).toEqual({ kind: 'loader', directory: cuda13 });
  expect(prepareCudaRuntime({ ...probe, env: current })).toBe(true);
  expect(current.PATH).toBe(`${cuda13};${windows}`);
  // Only CUDA 12: lemon-pi's download is used, and without one nothing is reachable.
  const only12 = { PATH: `${cuda12};${windows}`, ProgramFiles: String.raw`C:\Program Files` };
  expect(prepareCudaRuntime({ ...probe, env: { ...only12 }, exists: () => false, toolkits: () => ['v12.4'] })).toBe(false);
  const downloaded = String.raw`C:\Users\me\.sipp\cuda\13.0.3\win32-x64`;
  expect(prepareCudaRuntime({ ...probe, env: only12, exists: () => false, toolkits: () => ['v12.4'], downloaded })).toBe(true);
  expect(only12.PATH).toBe(`${downloaded};${cuda12};${windows}`);
});

it('preloads the CUDA 13 libraries from a folder the Linux loader cannot reach', () => {
  const cuda13 = '/usr/local/cuda-13.0/lib64', cuda12 = '/usr/local/cuda-12.4/lib64';
  const present = new Set([...cudaLinuxLibraries.map(library => `${cuda13}/${library}`), `${cuda12}/libcublas.so.12`]);
  const opened: string[] = [];
  const open = (file: string) => { opened.push(file); throw new Error(`Module did not self-register: '${file}'.`); };
  const probe = { platform: 'linux' as const, exists: (file: string) => present.has(file), toolkits: () => ['cuda-12.4', 'cuda-13.0', 'cuda'], loaderCache: () => '', downloaded: undefined, open };
  // Only CUDA 12 on the loader path: CUDA 13 is loaded by full path, dependencies first.
  expect(prepareCudaRuntime({ ...probe, env: { LD_LIBRARY_PATH: cuda12 } })).toBe(true);
  expect(opened).toEqual(cudaLinuxLibraries.map(library => `${cuda13}/${library}`));
  // Libraries the loader already reaches, through LD_LIBRARY_PATH or the ld.so cache, are left to it.
  opened.length = 0;
  expect(prepareCudaRuntime({ ...probe, env: { LD_LIBRARY_PATH: cuda13 } })).toBe(true);
  expect(prepareCudaRuntime({ ...probe, env: {}, exists: () => false, toolkits: () => [], loaderCache: () => cudaLinuxLibraries.map(library => `${library}\0`).join('') })).toBe(true);
  expect(opened).toEqual([]);
  // lemon-pi's download stands in for a missing toolkit.
  const only12 = { ...probe, env: { LD_LIBRARY_PATH: cuda12 }, exists: (file: string) => file === `${cuda12}/libcublas.so.12`, toolkits: () => ['cuda-12.4'] };
  expect(prepareCudaRuntime(only12)).toBe(false);
  expect(prepareCudaRuntime({ ...only12, downloaded: '/home/me/.sipp/cuda/13.0.3/linux-x64' })).toBe(true);
  expect(opened).toEqual(cudaLinuxLibraries.map(library => `/home/me/.sipp/cuda/13.0.3/linux-x64/${library}`));
  // A library that fails to load for real is not reachable.
  expect(prepareCudaRuntime({ ...probe, env: {}, open: () => { throw new Error('libcublasLt.so.13: cannot open shared object file'); } })).toBe(false);
});

it('explains that another CUDA major cannot stand in for CUDA 13, and why none was downloaded', () => {
  expect(otherCudaToolkits('win32', { ProgramFiles: String.raw`C:\Program Files` }, () => ['v12.4', 'v13.0', 'v11.8'])).toEqual(['CUDA 12.4', 'CUDA 11.8']);
  expect(otherCudaToolkits('linux', {}, () => ['cuda', 'cuda-12.4', 'cuda-13.0', 'bin'])).toEqual(['CUDA 12.4']);
  expect(cudaMissingMessage('linux', ['CUDA 12.4'])).toBe('Warp needs the CUDA 13 libraries (libcudart.so.13, libcublasLt.so.13, libcublas.so.13), '
    + 'which are neither on the loader path nor in an installed CUDA toolkit. Found CUDA 12.4, but CUDA libraries only serve their own major version; '
    + 'CUDA 13 installs beside it. Reinstall lemon-pi with npm to download them (pi install npm:@sipphq/lemon-pi), or install the CUDA 13 toolkit, '
    + 'then start Pi again.');
  expect(cudaMissingMessage('win32', [], 'This lemon-pi release has no CUDA 13.0.3 download for win32-x64.')).toBe(
    `Warp needs the CUDA 13 runtime (${cudaRuntimeDll}), which is neither on PATH nor in an installed CUDA toolkit. `
    + 'This lemon-pi release has no CUDA 13.0.3 download for win32-x64. Or install the CUDA 13 toolkit, then start Pi again.');
  expect(cudaMissingMessage('win32', [])).not.toMatch(/driver/i);
});

it('reports a driver unable to run CUDA 13 on its own, naming its version', () => {
  expect(cudaDriverProblem({ version: '576.88', major: 576 })).toBe(
    'Warp needs NVIDIA driver 580 or newer to run CUDA 13, but this machine has driver 576.88. Update the NVIDIA driver, then start Pi again.');
  expect(cudaDriverProblem(undefined)).toBe(
    'Warp needs an NVIDIA driver 580 or newer to run CUDA 13, and no NVIDIA driver was found. Install the NVIDIA driver, then start Pi again.');
  for (const driver of [{ version: '580.65', major: 580 }, { version: '591.59', major: 591 }, {}]) expect(cudaDriverProblem(driver)).toBeUndefined();
  expect(cudaDriverProblem({ version: '576.88', major: 576 })).not.toMatch(/runtime|cublas|toolkit/i);
});

it('reads the NVIDIA driver, and downloads only for a driver that runs CUDA 13', () => {
  const smi = (stdout: string, status = 0) => (() => ({ status, stdout })) as unknown as typeof import('node:child_process').spawnSync;
  expect(nvidiaDriver('linux', smi('591.59\n'))).toEqual({ version: '591.59', major: 591 });
  expect(nvidiaDriver('linux', smi('', 1), () => false, () => 'libcuda.so.1\0')).toEqual({});
  expect(nvidiaDriver('win32', smi('', 1), () => false)).toBeUndefined();
  const bundle: CudaBundle = { version: '13.0.3', baseUrl: 'https://cdn.example/cuda', platforms: { 'linux-x64': [{ name: 'a', size: 1, sha256: 'x', gzipSize: 1, gzipSha256: 'y' }] } };
  expect(cudaDownloadBlocker({ version: '591.59', major: 591 }, bundle, 'linux-x64')).toBeUndefined();
  expect(cudaDownloadBlocker({}, bundle, 'linux-x64')).toBeUndefined();
  expect(cudaDownloadBlocker({ version: '560.35', major: 560 }, bundle, 'linux-x64')).toMatch(/560\.35 is too old/);
  expect(cudaDownloadBlocker(undefined, bundle, 'linux-x64')).toMatch(/No NVIDIA driver/);
  expect(cudaDownloadBlocker({}, bundle, 'win32-x64')).toMatch(/no CUDA 13\.0\.3 download for win32-x64/);
  expect([cudaPlatform('darwin', 'arm64'), cudaPlatform('linux', 'arm64'), cudaPlatform('win32', 'x64')]).toEqual([undefined, undefined, 'win32-x64']);
});

it('downloads, verifies and inflates the CUDA bundle once, and rejects a corrupted file', async () => {
  const home = await mkdtemp(path.join(tmpdir(), 'lemon-pi-cuda-'));
  vi.stubEnv('SIPP_HOME', home);
  const files: Record<string, Buffer> = { 'libcudart.so.13': Buffer.from('cudart'.repeat(1000)), 'NVIDIA-LICENSE.txt': Buffer.from('license') };
  const served: Record<string, Buffer> = {};
  let requests = 0;
  const server: Server = createServer((request, response) => {
    requests++;
    const body = served[request.url!];
    if (!body) { response.writeHead(404); response.end(); return; }
    response.writeHead(200, { 'content-length': body.length }); response.end(body);
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  cleanup.push(async () => { await new Promise(resolve => server.close(resolve)); await rm(home, { recursive: true, force: true }); });
  const baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}/cuda`;
  const libraries = Object.entries(files).map(([name, bytes]) => {
    const gzip = gzipSync(bytes);
    served[`/cuda/13.0.3/linux-x64/${name}.gz`] = gzip;
    return { name, size: bytes.length, sha256: sha256(bytes), gzipSize: gzip.length, gzipSha256: sha256(gzip) };
  });
  const bundle: CudaBundle = { version: '13.0.3', baseUrl, platforms: { 'linux-x64': libraries } };

  expect(readyCudaBundle(bundle, 'linux-x64')).toBeUndefined();
  const progress: number[] = [];
  const directory = await installCudaBundle({ bundle, platform: 'linux-x64', onProgress: event => progress.push(event.received) });
  expect(directory).toBe(path.join(home, 'cuda', '13.0.3', 'linux-x64'));
  expect(await readFile(path.join(directory, 'libcudart.so.13'))).toEqual(files['libcudart.so.13']);
  expect(readyCudaBundle(bundle, 'linux-x64')).toBe(directory);
  expect(progress.at(-1)).toBe(libraries.reduce((sum, library) => sum + library.gzipSize, 0));
  // A complete folder is not downloaded again.
  const before = requests;
  await installCudaBundle({ bundle, platform: 'linux-x64' });
  expect(requests).toBe(before);

  // Published bytes that inflate to something else are refused, and the folder stays incomplete.
  const other = { ...bundle, version: '13.0.4' };
  served['/cuda/13.0.4/linux-x64/libcudart.so.13.gz'] = gzipSync(Buffer.from('tampered'));
  const tampered = served['/cuda/13.0.4/linux-x64/libcudart.so.13.gz'];
  other.platforms = { 'linux-x64': [{ ...libraries[0]!, gzipSize: tampered.length, gzipSha256: sha256(tampered) }] };
  await expect(installCudaBundle({ bundle: other, platform: 'linux-x64' })).rejects.toThrow('does not match its published sha256');
  expect(readyCudaBundle(other, 'linux-x64')).toBeUndefined();
  // A folder whose completion record names other files is not used either.
  await writeFile(path.join(directory, '.complete'), '[]');
  expect(readyCudaBundle(bundle, 'linux-x64')).toBeUndefined();
});
