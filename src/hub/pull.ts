import { stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import path from 'node:path';
import type { UmaMetadata } from '../runtime/uma.js';
import { memoryBreakdown, memoryFixes } from '../runtime/sipp.js';
import { gib } from '../runtime/bytes.js';
import { hfEndpoint, listUmaFiles, parseRepoSpec, resolveRevision, resolveUrl, searchModels, defaultOrg, type UmaFile } from './hf-api.js';
import type { HostGpu } from './gpu.js';
import { readRemoteUmaMetadata } from './remote-uma.js';
import { downloadFile, type DownloadProgress } from './download.js';
import { modelPath, readSidecar } from './models-dir.js';
import { appleFamily, hostTargets, matchesTarget, offeredBuilds, thisHost, unsupportedHost } from './target.js';


export interface PullCandidate { repo: string; revision: string; file: UmaFile; url: string; target: string }
export interface FitVerdict { level: 'ok' | 'warn' | 'refuse'; message: string }

/** Resolves `org/repo[/file.uma]` at a revision to its pinned commit and the `.uma` files there. */
export async function resolvePull(spec: string, options: { revision?: string; modelsDir: string; signal?: AbortSignal }) {
  const { repo, file } = parseRepoSpec(spec);
  // Only builds that this host can run are accepted, and of each model only the best one is offered.
  const targets = hostTargets();
  const unsupported = unsupportedHost();
  if (unsupported) throw new Error(`${unsupported}.`);
  const revision = await resolveRevision(repo, options.revision, options.signal);
  const all = await listUmaFiles(repo, revision, options.signal);
  if (!all.length) throw new Error(`${repo} has no .uma files at ${options.revision ?? 'main'}`);
  const offered = offeredBuilds(all.map(entry => entry.path), targets);
  const files = all.filter(entry => offered.includes(entry.path));
  if (file !== undefined && !matchesTarget(file, targets)) throw new Error(`${file} is built for a different machine${files.length ? `; download ${repo}/${files[0]!.path}${files.length > 1 ? ' or another of its builds' : ''} instead` : ''}.`);
  if (!files.length) throw new Error(`${repo} has no build for this machine.`);
  const chosen = file === undefined ? files.length === 1 ? files[0] : undefined : all.find(entry => entry.path === file);
  if (file !== undefined && !chosen) throw new Error(`${repo} has no ${file}; it has ${files.map(entry => entry.path).join(', ')}`);
  const candidate = (entry: UmaFile): PullCandidate => ({ repo, revision, file: entry, url: resolveUrl(repo, revision, entry.path), target: modelPath(options.modelsDir, repo, entry.path) });
  return { repo, revision, files, candidate, chosen: chosen && candidate(chosen) };
}

/** Whether an artifact can run on this GPU and its weights fit, judged from sealed metadata before any download. */
export function fitVerdict(metadata: UmaMetadata, { gpu, cudaCapability }: HostGpu = {}, host = thisHost()): FitVerdict {
  const supported = metadata.backend === 'metal' ? host.platform === 'darwin' && host.arch === 'arm64'
    : metadata.backend === 'cuda' && ((host.platform === 'win32' || host.platform === 'linux') && host.arch === 'x64');
  if (!supported) return { level: 'refuse', message: `The artifact targets ${metadata.backend}; this host needs a matching vendored Warp runtime.` };
  if (metadata.appleFamily !== undefined && metadata.appleFamily > appleFamily(host)) return { level: 'refuse', message: `This model's GPU calculations are not supported on ${host.cpu || 'this Mac'}.` };
  if (metadata.cudaCapability !== undefined && cudaCapability !== undefined && metadata.cudaCapability > cudaCapability) {
    if (cudaCapability) return { level: 'refuse', message: `This model's GPU calculations are not supported on ${gpu?.description ?? 'this NVIDIA GPU'}: they need compute capability ${(metadata.cudaCapability / 10).toFixed(1)} or higher.` };
    // Without `nvidia-smi`, as in some containers, a GPU that Sipp reports still counts.
    if (!gpu) return { level: 'refuse', message: 'This model needs an NVIDIA GPU, and none was found.' };
  }
  const weights = gib(metadata.weightBytes);
  if (!gpu) return { level: 'warn', message: `Weights ${weights}; the GPU was not checked.` };
  // The same reserve a load keeps: weights that cannot fit even an otherwise empty card are refused, and
  // weights that do not fit what is free now are a warning with the breakdown.
  if (metadata.weightBytes >= gpu.totalBytes - gpu.reserveBytes) return { level: 'refuse', message: `Weights ${weights} do not fit ${gpu.description} (${gib(gpu.totalBytes)}, of which Warp keeps ${gib(gpu.reserveBytes)} free; /warp config gpu-reserve changes that).` };
  if (metadata.weightBytes >= gpu.budgetBytes) return { level: 'warn', message: `Weights ${weights} do not fit the GPU memory free now. ${memoryBreakdown(gpu, metadata.weightBytes)}. ${memoryFixes(gpu)}` };
  return { level: 'ok', message: `Weights ${weights} of ${gib(gpu.totalBytes)} on ${gpu.description}; the rest goes to the context window.` };
}

/** The download prompt: the file, what the model supports, where it is saved, and whether it fits. */
export function describeCandidate(candidate: PullCandidate, metadata: UmaMetadata, verdict: FitVerdict): string {
  const home = homedir();
  const folder = path.dirname(candidate.target);
  const features = [...(metadata.tools ? ['tools'] : []), ...(metadata.thinking ? [`thinking${metadata.thinkingSwitchable ? ' (switchable)' : ''}`] : []),
    `${metadata.maximumContext.toLocaleString('en-US')}-token context`];
  const tunables = Object.keys(metadata.tuningDomains).sort();
  const rows: [string, string][] = [['Model', metadata.family], ['Supports', features.join(', ')], ...(tunables.length ? [['Tunables', tunables.join(', ')] as [string, string]] : []),
    ['Saves to', `${folder.startsWith(home + path.sep) ? `~${folder.slice(home.length)}` : folder}${path.sep}`]];
  return [`${path.basename(candidate.file.path)} · ${gib(candidate.file.size)}`, `from ${candidate.repo} @ ${candidate.revision.slice(0, 12)}`, '',
    ...rows.map(([label, value]) => `  ${label.padEnd(9)} ${value}`), '',
    `${verdict.level === 'ok' ? 'Fits' : verdict.level === 'warn' ? 'Check' : 'Refused'}: ${verdict.message}`].join('\n');
}

/** Reads the candidate's sealed metadata with a few small range requests. */
export function previewCandidate(candidate: PullCandidate, signal?: AbortSignal): Promise<UmaMetadata> {
  return readRemoteUmaMetadata(candidate.url, candidate.file.size, signal);
}

/** Downloads the candidate unless an identical copy is already in place. */
export async function pullCandidate(candidate: PullCandidate, options: { signal?: AbortSignal; onProgress?(progress: DownloadProgress): void } = {}): Promise<{ path: string; reused: boolean }> {
  const existing = await stat(candidate.target).catch(() => undefined);
  const source = await readSidecar(candidate.target).catch(() => undefined);
  if (existing?.size === candidate.file.size && source?.sha256 && (!candidate.file.sha256 || source.sha256 === candidate.file.sha256)) return { path: candidate.target, reused: true };
  const path = await downloadFile({ url: candidate.url, target: candidate.target, size: candidate.file.size, ...(candidate.file.sha256 ? { sha256: candidate.file.sha256 } : {}),
    source: { repo: candidate.repo, revision: candidate.revision, file: candidate.file.path }, ...options });
  // Hugging Face counts requests for config.json as downloads. A failed request must not fail the finished download.
  await fetch(`${hfEndpoint()}/${candidate.repo}/resolve/${candidate.revision}/config.json`, { method: 'HEAD', signal: AbortSignal.timeout(5_000) }).catch(() => {});
  return { path, reused: false };
}

export function formatProgress(progress: DownloadProgress, label: string): string {
  const percent = progress.total ? Math.floor(progress.received * 100 / progress.total) : 0;
  const remaining = progress.bytesPerSecond > 0 ? Math.round((progress.total - progress.received) / progress.bytesPerSecond) : undefined;
  const eta = remaining === undefined ? '' : ` · ${remaining >= 60 ? `${Math.floor(remaining / 60)}m${String(remaining % 60).padStart(2, '0')}s` : `${remaining}s`} left`;
  return `${label}: ${progress.phase === 'verifying' ? 'verifying partial ' : ''}${(progress.received / 2 ** 30).toFixed(2)}/${(progress.total / 2 ** 30).toFixed(2)} GiB ${percent}% · ${(progress.bytesPerSecond / 2 ** 20).toFixed(0)} MiB/s${eta}`;
}

/** The `/warp hub` listing: public repositories in the default organization that hold a `.uma` build for this host. */
export async function hubText(options: { query?: string; signal?: AbortSignal }): Promise<string> {
  const repos = await searchModels({ ...(options.query ? { search: options.query } : {}), ...(options.signal ? { signal: options.signal } : {}) });
  const scope = `${defaultOrg}${options.query ? ` matching "${options.query}"` : ''}`;
  if (!repos.length) return `${unsupportedHost() ?? `No public .uma repositories in ${scope}`}.`;
  return [`.uma repositories in ${scope}:`, ...repos.map(repo => `  ${repo.id}: ${repo.files.join(', ')}`),
    "Download one with /warp hub <org/repo>[/<file.uma>]; it is set up and listed in Pi's /model when it finishes."].join('\n');
}
