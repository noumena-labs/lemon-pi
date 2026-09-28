import { readUmaMetadata } from './uma.js';
import { assertWarpSupports, createClient, deviceMarginBytes, gpuInfo, loadSipp, warpRuntimeConfig, type WarpLoadSettings } from './sipp.js';

export { deviceMarginBytes };
export const defaultVramFraction = 0.75;
const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(2)} GiB`;

/**
 * The device budget a window is fitted in: the weights plus `fraction` of the memory they leave, capped by
 * `availableBytes`, the budget Sipp gives a load now (free memory less the reserve Warp keeps), so a fitted
 * window is one a later load serves.
 */
export function deviceBudget(totalBytes: number, weightBytes: number, fraction: number, availableBytes = totalBytes - deviceMarginBytes): number {
  if (!(fraction > 0 && fraction <= 1)) throw new Error('VRAM fraction must be above 0 and at most 1');
  if (!(weightBytes < totalBytes)) throw new Error(`The artifact's weights (${gib(weightBytes)}) do not fit this GPU (${gib(totalBytes)})`);
  if (!(weightBytes < availableBytes)) throw new Error(`Warp can use only ${gib(Math.max(0, availableBytes))} of GPU memory now (it keeps a reserve free for the rest of the system); the artifact's weights need ${gib(weightBytes)}. Close other GPU applications or unload another model, then retry.`);
  return Math.min(weightBytes + Math.floor((totalBytes - weightBytes) * fraction), availableBytes);
}

/** Fits the largest window into the budget on the entry's GPU, with the same load settings a later load uses. */
export async function fitContext(artifactPath: string, fraction: number, load: WarpLoadSettings = {}) {
  const metadata = await readUmaMetadata(artifactPath);
  if (metadata.backend !== 'cuda' && metadata.backend !== 'metal') throw new Error('The UMA must target CUDA or Metal');
  const sipp = await loadSipp(metadata.backend);
  if (sipp.getActiveBackend() !== metadata.backend) throw new Error(`Sipp backend mismatch: ${metadata.backend} required`);
  assertWarpSupports(sipp, load);
  const gpu = gpuInfo(sipp, load.gpu);
  const weightBytes = metadata.weightBytes;
  const deviceBytes = deviceBudget(gpu.totalBytes, weightBytes, fraction, gpu.budgetBytes);
  const client = createClient(sipp);
  try {
    const endpoint = await client.add('pi-warp-fit', sipp.Endpoint.local(await client.models.add([artifactPath]), { runtime: warpRuntimeConfig({ ...load, deviceMemoryBytes: deviceBytes }) }));
    const { contextWindow } = await client.prepareChat({ endpoint, messages: [{ role: 'user', content: 'fit' }], options: { maxTokens: 1 } });
    return { gpu: gpu.description, totalBytes: gpu.totalBytes, weightBytes, deviceBytes, contextWindow };
  } finally { await client.remove('pi-warp-fit').catch(() => {}); }
}
