import { readFile, rename, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { compactionSettings, defaultMaxTokens } from './models.js';

/** Pi reads per-model compaction limits from `compaction.modelOverrides`, keyed `provider/modelId`. */
const prefix = 'warp/';

/**
 * Keeps Pi's compaction limits for each Warp model in step with its context window and response limit, in the
 * agent directory's settings.json. Pi's defaults keep 20,000 recent tokens, so in a smaller window it finds
 * nothing to compact and a request that outgrows the window fails instead. Entries for models Warp no longer
 * lists are removed; other providers' entries and settings are left alone. Pi reads the file at startup and on
 * /reload. Returns the models whose limits changed.
 */
export async function syncCompactionSettings(agentDir: string, models: ReadonlyArray<{ id?: string; contextWindow?: number; maxTokens?: number }>): Promise<string[]> {
  const filename = path.join(agentDir, 'settings.json');
  let settings: Record<string, unknown> = {};
  try { settings = JSON.parse((await readFile(filename, 'utf8')).replace(/^﻿/, '')) as Record<string, unknown>; }
  catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error; }

  const compaction = { ...(settings.compaction as Record<string, unknown> | undefined) };
  const current = { ...(compaction.modelOverrides as Record<string, unknown> | undefined) };
  const next: Record<string, unknown> = Object.fromEntries(Object.entries(current).filter(([key]) => !key.startsWith(prefix)));
  for (const model of models) {
    if (model.id && model.contextWindow) next[prefix + model.id] = compactionSettings(model.contextWindow, model.maxTokens ?? defaultMaxTokens(model.contextWindow));
  }

  const changed = [...new Set([...Object.keys(current), ...Object.keys(next)])]
    .filter(key => key.startsWith(prefix) && JSON.stringify(current[key]) !== JSON.stringify(next[key]));
  if (!changed.length) return [];
  if (Object.keys(next).length) compaction.modelOverrides = next; else delete compaction.modelOverrides;
  const output = { ...settings };
  if (Object.keys(compaction).length) output.compaction = compaction; else delete output.compaction;
  const temporary = `${filename}.${process.pid}.tmp`;
  await writeFile(temporary, JSON.stringify(output, null, 2));
  await rename(temporary, filename);
  return changed.map(key => key.slice(prefix.length));
}
