import { hostTarget, matchesTarget } from './target.js';

/** Hugging Face Hub access for public `.uma` distributions: one repository per model, one file per variant. */

export const defaultOrg = 'noumenalabs';

/** `HF_ENDPOINT` (the huggingface_hub convention) points at a mirror or a test server. */
export function hfEndpoint(): string {
  return (process.env.HF_ENDPOINT || 'https://huggingface.co').replace(/\/+$/, '');
}

export interface UmaFile { path: string; size: number; sha256?: string }
export interface HubRepo { id: string; files: string[]; lastModified?: string; downloads?: number }
export interface RepoSpec { repo: string; file?: string }

const repoPattern = /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/;

/** `org/repo` or `org/repo/path/to/file.uma`. */
export function parseRepoSpec(spec: string): RepoSpec {
  const parts = spec.replace(/^hf:\/\//, '').split('/');
  const repo = parts.slice(0, 2).join('/');
  if (!repoPattern.test(repo)) throw new Error(`Expected <org>/<repo>[/<file.uma>], got ${spec}`);
  const file = parts.slice(2).join('/') || undefined;
  if (file !== undefined) assertFilePath(file);
  return { repo, ...(file ? { file } : {}) };
}

export function assertFilePath(file: string): void {
  if (!file.toLowerCase().endsWith('.uma') || file.split('/').some(part => !part || part === '.' || part === '..') || /[\\:]/.test(file)) throw new Error(`Not a repository .uma path: ${file}`);
}

const encodePath = (file: string) => file.split('/').map(encodeURIComponent).join('/');

export class HubError extends Error {
  constructor(message: string, readonly status?: number) { super(message); }
}

async function request(url: string, signal?: AbortSignal): Promise<Response> {
  const response = await fetch(url, { signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(30_000)]) : AbortSignal.timeout(30_000), headers: { accept: 'application/json' } });
  if (response.ok) return response;
  if (response.status === 401 || response.status === 403 || response.status === 404) throw new HubError(`Not found or not public on Hugging Face: ${url}`, response.status);
  if (response.status === 429) throw new HubError(`Hugging Face rate limit reached; retry after ${response.headers.get('retry-after') ?? 'a minute'} seconds`, 429);
  throw new HubError(`Hugging Face request failed (${response.status}): ${url}`, response.status);
}

/** Repositories in an organization that hold a `.uma` build for this host, listing only those builds. */
export async function searchModels(options: { author?: string; search?: string; limit?: number; signal?: AbortSignal } = {}): Promise<HubRepo[]> {
  const target = hostTarget();
  const query = new URLSearchParams({ author: options.author ?? defaultOrg, full: 'true', limit: String(options.limit ?? 100) });
  if (options.search) query.set('search', options.search);
  const rows = await (await request(`${hfEndpoint()}/api/models?${query}`, options.signal)).json() as { id?: string; modelId?: string; siblings?: { rfilename: string }[]; lastModified?: string; downloads?: number }[];
  return rows.map(row => ({ id: row.id ?? row.modelId ?? '', files: (row.siblings ?? []).map(sibling => sibling.rfilename).filter(name => matchesTarget(name, target)),
    ...(row.lastModified ? { lastModified: row.lastModified } : {}), ...(row.downloads === undefined ? {} : { downloads: row.downloads }) }))
    .filter(repo => repo.id && repo.files.length);
}

/** The commit a branch, tag or commit names; downloads pin it so a resumed transfer reads the same bytes. */
export async function resolveRevision(repo: string, revision = 'main', signal?: AbortSignal): Promise<string> {
  const body = await (await request(`${hfEndpoint()}/api/models/${repo}/revision/${encodeURIComponent(revision)}`, signal)).json() as { sha?: string };
  if (!body.sha || !/^[0-9a-f]{40}$/.test(body.sha)) throw new HubError(`Hugging Face returned no commit for ${repo}@${revision}`);
  return body.sha;
}

/** Every `.uma` file at a commit, with its size and LFS sha256. */
export async function listUmaFiles(repo: string, sha: string, signal?: AbortSignal): Promise<UmaFile[]> {
  const files: UmaFile[] = [];
  let url: string | undefined = `${hfEndpoint()}/api/models/${repo}/tree/${sha}?recursive=true`;
  while (url) {
    const response = await request(url, signal);
    const rows = await response.json() as { type: string; path: string; size?: number; lfs?: { oid?: string; size?: number } }[];
    for (const row of rows) {
      if (row.type !== 'file' || !row.path.toLowerCase().endsWith('.uma')) continue;
      const size = row.lfs?.size ?? row.size;
      if (!Number.isSafeInteger(size)) continue;
      files.push({ path: row.path, size: size!, ...(row.lfs?.oid && /^[0-9a-f]{64}$/.test(row.lfs.oid) ? { sha256: row.lfs.oid } : {}) });
    }
    // Large trees page through an RFC 8288 `next` link.
    url = /<([^>]+)>;\s*rel="next"/.exec(response.headers.get('link') ?? '')?.[1];
  }
  return files.sort((a, b) => a.path.localeCompare(b.path));
}

/** The download URL for a file at a pinned commit. */
export function resolveUrl(repo: string, sha: string, file: string): string {
  assertFilePath(file);
  return `${hfEndpoint()}/${repo}/resolve/${sha}/${encodePath(file)}`;
}
