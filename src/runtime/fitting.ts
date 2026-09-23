import { readUmaMetadata } from './uma.js';

export const defaultVramFraction = 0.75;
const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(2)} GiB`;
export function deviceBudget(totalBytes: number, weightBytes: number, fraction: number): number {
  if (!(fraction > 0 && fraction <= 1)) throw new Error('VRAM fraction must be above 0 and at most 1');
  if (!(weightBytes < totalBytes)) throw new Error(`The artifact's weights (${gib(weightBytes)}) do not fit this GPU (${gib(totalBytes)})`);
  return weightBytes + Math.floor((totalBytes - weightBytes) * fraction);
}
export async function fitContext(artifactPath: string, fraction: number) {
  const metadata = await readUmaMetadata(artifactPath);
  if (metadata.backend !== 'cuda') throw new Error('The UMA must target CUDA');
  process.env.SIPP_NODE_BACKEND = 'cuda';
  delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
  const imported = await import('@sipphq/sipp-server');
  const sipp = ('default' in imported ? imported.default : imported) as typeof imported;
  const gpu = JSON.parse(sipp.backendObservabilityJson(true)).devices.find((device: { type: string }) => device.type === 'GPU');
  if (!gpu) throw new Error('Sipp reports no GPU');
  const totalBytes: number = gpu.memoryTotalBytes, weightBytes = metadata.weightBytes;
  const deviceBytes = deviceBudget(totalBytes, weightBytes, fraction);
  const client = new sipp.SippClient();
  try {
    const endpoint = await client.add('pi-warp-fit', sipp.Endpoint.local(await client.models.add([artifactPath]), { runtime: { warp: { device_memory_bytes: deviceBytes } } }));
    const { contextWindow } = await client.prepareChat({ endpoint, messages: [{ role: 'user', content: 'fit' }], options: { maxTokens: 1 } });
    return { gpu: gpu.description as string, totalBytes, weightBytes, deviceBytes, contextWindow };
  } finally { await client.remove('pi-warp-fit').catch(() => {}); }
}
