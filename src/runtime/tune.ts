import os from 'node:os';
import path from 'node:path';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { readUmaMetadata, type UmaTuningDomain } from './uma.js';
import { sippHome } from './paths.js';
import { createClient, gpuInfo, loadSipp, warpRuntimeConfig, type WarpLoadSettings } from './sipp.js';
import { assertWeightsFit, loadBudget } from './fitting.js';

/**
 * A prompt whose greedy answer is long and fixed, so every candidate decodes the same tokens and only the
 * speed differs.
 */
const prompt = 'Count from 1 to 300, separated by commas. Write only the numbers.';

/** One candidate's measurement: native decode speed, and the reasoning and text it produced (which must not change). */
export interface TuneTrial {
  tuning: Record<string, number>;
  decodeTokensPerSecond: number;
  outputTokens: number;
  loadMs: number;
  text: string;
}
export interface TuneProgress { index: number; total: number; tuning: Record<string, number>; phase: 'load' | 'measure' }
export interface TuneOptions {
  rounds?: number;
  maxTokens?: number;
  signal?: AbortSignal;
  onProgress?: (progress: TuneProgress) => void;
}

/** The decode windows worth trying: the UMA default, then powers of two across the declared domain. */
export function windowCandidates(domain: UmaTuningDomain): number[] {
  const values = new Set([domain.default]);
  for (let value = 1; value <= domain.maximum; value *= 2) if (value >= domain.minimum) values.add(value);
  return [...values].sort((a, b) => a - b);
}

const median = (values: number[]) => { const sorted = [...values].sort((a, b) => a - b); return sorted[Math.floor(sorted.length / 2)] ?? 0; };

/**
 * Loads the model once per candidate at the served window and measures greedy decode on a fixed prompt. Every
 * load is sized by Sipp with the candidate's tuning applied, so no candidate can exceed the device budget.
 */
export async function measureTuning(artifactPath: string, contextWindow: number, settings: WarpLoadSettings, candidates: Record<string, number>[], options: TuneOptions = {}): Promise<TuneTrial[]> {
  const { backend, weightBytes } = await readUmaMetadata(artifactPath);
  if (backend !== 'cuda' && backend !== 'metal') throw new Error(`Unsupported UMA backend: ${backend}`);
  const sipp = await loadSipp(backend);
  if (sipp.getActiveBackend() !== backend) throw new Error(`Sipp backend mismatch: ${backend} required`);
  // Every candidate loads in the budget a real load gets, with the same reserve.
  const { gpuReserveBytes, ...load } = settings;
  const gpu = gpuInfo(sipp, load.gpu, gpuReserveBytes);
  assertWeightsFit(gpu, weightBytes);
  const deviceMemoryBytes = loadBudget(gpu, weightBytes);
  const rounds = options.rounds ?? 3, maxTokens = Math.min(options.maxTokens ?? 256, contextWindow - 64);
  const client = createClient(sipp);
  const model = await client.models.add([artifactPath]);
  const trials: TuneTrial[] = [];
  for (const [index, candidate] of candidates.entries()) {
    options.signal?.throwIfAborted();
    const tuning = { ...load.tuning, ...candidate };
    options.onProgress?.({ index, total: candidates.length, tuning: candidate, phase: 'load' });
    const started = performance.now();
    const endpoint = await client.add('pi-warp-tune', sipp.Endpoint.local(model, { runtime: warpRuntimeConfig({ ...load, tuning, contextWindow, ...(deviceMemoryBytes === undefined ? {} : { deviceMemoryBytes }) }) }));
    try {
      const loadMs = performance.now() - started;
      options.onProgress?.({ index, total: candidates.length, tuning: candidate, phase: 'measure' });
      const speeds: number[] = [];
      let text = '', outputTokens = 0;
      // One warm-up turn, then the measured rounds. Each round is a fresh conversation, so none reuses another's state.
      for (let round = 0; round <= rounds; round++) {
        options.signal?.throwIfAborted();
        const run = client.chat([{ role: 'user', content: prompt }], { endpoint, maxTokens, contextKey: `tune-${round}` });
        const cancel = () => run.cancel('caller_cancelled');
        options.signal?.addEventListener('abort', cancel, { once: true });
        try {
          const response = await run.response;
          if (round === 0) continue;
          speeds.push(response.localStats?.decodeTokensPerSecond ?? 0);
          // Reasoning counts too: a model that thinks first may spend the whole reply on it.
          text = `${response.thinking ?? ''}
${response.text}`; outputTokens = response.usage?.outputTokens ?? 0;
        } finally { options.signal?.removeEventListener('abort', cancel); }
      }
      trials.push({ tuning: candidate, decodeTokensPerSecond: median(speeds), outputTokens, loadMs, text });
    } finally { await client.remove('pi-warp-tune').catch(() => {}); }
  }
  return trials;
}

/**
 * The fastest trial that decodes the same text as the first (the UMA default), when it beats it by at least
 * `margin`; otherwise the default. Different text means a candidate changed the model's output, so it never wins.
 */
export function chooseTrial(trials: TuneTrial[], margin = 0.03): TuneTrial | undefined {
  const [baseline, ...others] = trials;
  if (!baseline) return undefined;
  const best = others.filter(trial => trial.text === baseline.text).sort((a, b) => b.decodeTokensPerSecond - a.decodeTokensPerSecond)[0];
  return best && best.decodeTokensPerSecond >= baseline.decodeTokensPerSecond * (1 + margin) ? best : baseline;
}

/** A GPU named as a tuning result is keyed: measurements only transfer between identical cards. */
export function gpuKey(gpu: { description: string; totalBytes: number }): string {
  return `${gpu.description} · ${(gpu.totalBytes / 2 ** 30).toFixed(0)} GiB`;
}

/** The GPU a tune on `ordinal` measures, as its result is keyed. */
export async function currentGpuKey(ordinal?: number): Promise<string> {
  return gpuKey(gpuInfo(await loadSipp(), ordinal));
}

export interface TuneRecord { gpu: string; contextWindow: number; tuning: Record<string, number>; trials: Array<Omit<TuneTrial, 'text'>>; measuredAt: string }
const storePath = (identity: string) => path.join(sippHome(), 'tuning', `${identity}.json`);

/** Saved tuning results for one UMA build, by GPU; a speed preset reuses them without measuring again. */
export async function readTuneRecords(identity: string): Promise<Record<string, TuneRecord>> {
  try { return JSON.parse(await readFile(storePath(identity), 'utf8')) as Record<string, TuneRecord>; } catch { return {}; }
}

export async function saveTuneRecord(identity: string, record: TuneRecord): Promise<void> {
  const records = { ...await readTuneRecords(identity), [record.gpu]: record };
  const target = storePath(identity);
  await mkdir(path.dirname(target), { recursive: true });
  const temporary = `${target}.${process.pid}.${os.hostname()}.tmp`;
  await writeFile(temporary, `${JSON.stringify(records, null, 2)}\n`);
  await rename(temporary, target);
}
