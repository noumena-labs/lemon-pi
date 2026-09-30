#!/usr/bin/env node
// Runs after npm installs the published lemon-pi. When no CUDA 13 is installed and the machine has an NVIDIA
// driver that can run it, it downloads NVIDIA's CUDA libraries once, into ~/.sipp/cuda, so the first model load
// does not wait for them. It is best-effort: it never fails the install, and a first load downloads whatever
// it could not (npm skips install scripts under pnpm, bun or ignore-scripts). LEMON_PI_SKIP_CUDA_DOWNLOAD=1
// skips it.
const log = message => process.stderr.write(`lemon-pi: ${message}\n`);

try {
  if (process.env.LEMON_PI_SKIP_CUDA_DOWNLOAD) process.exit(0);
  const { cudaDownloadBlocker, cudaDownloadBytes, installCudaBundle, locateCuda, nvidiaDriver } = await import('../dist/src/runtime/cuda.js');
  const location = locateCuda();
  if (location) process.exit(0);
  const blocker = cudaDownloadBlocker(nvidiaDriver());
  if (blocker) { log(`not downloading CUDA 13: ${blocker}`); process.exit(0); }
  log(`downloading NVIDIA's CUDA 13 libraries (${Math.round(cudaDownloadBytes() / 2 ** 20)} MiB), once`);
  let shown = Date.now();
  const directory = await installCudaBundle({
    onProgress: progress => {
      if (Date.now() - shown < 10_000) return;
      shown = Date.now();
      log(`CUDA 13: ${Math.floor(progress.received * 100 / progress.total)}%`);
    },
  });
  log(`CUDA 13 libraries ready in ${directory}`);
} catch (error) {
  log(`could not download CUDA 13 now (${error instanceof Error ? error.message : String(error)}); the first model load tries again`);
}
