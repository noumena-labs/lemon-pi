import { homedir } from 'node:os';
import path from 'node:path';

/** Sipp's shared per-user directory: `SIPP_HOME`, or `~/.sipp`. */
export function sippHome(): string {
  return path.resolve(process.env.SIPP_HOME || path.join(homedir(), '.sipp'));
}

/**
 * Sipp's model registry, shared by every project and tool. Without it Sipp keeps a registry in each working
 * directory and hashes the whole artifact again, about 8 s for a 12.6 GB UMA, for every new project.
 */
export function sippStoreDir(): string {
  return path.join(sippHome(), 'store');
}

/** Where downloaded models live: `SIPP_MODELS_DIR`, the catalog's `settings.modelsDir`, or `~/.sipp/models`. */
export function modelsDir(configured?: string): string {
  return path.resolve(process.env.SIPP_MODELS_DIR || configured || path.join(sippHome(), 'models'));
}
