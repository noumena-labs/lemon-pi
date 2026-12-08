#!/usr/bin/env node
// The /warp grammar from a shell. There is no running Pi here, so "the selected model" is Pi's startup model.
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createInterface } from 'node:readline/promises';
import { getAgentDir, SettingsManager } from '@earendil-works/pi-coding-agent';
import { readCatalog } from '../dist/src/provider/catalog.js';
import { WarpCatalogService, executeWarpCommand, saveStartupDefault, warpUsage } from '../dist/src/provider/commands.js';
import { formatProgress } from '../dist/src/hub/pull.js';
import { syncCompactionSettings } from '../dist/src/provider/compaction-settings.js';
import { gpuInfo, loadSipp } from '../dist/src/runtime/sipp.js';
import { assertNoActivePi } from '../dist/src/runtime/live-process.js';
import { gib } from '../dist/src/runtime/bytes.js';

export function parseCli(argv, defaultAgent = getAgentDir()) {
  let agentDir = defaultAgent;
  const words = [];
  for (let index = 0; index < argv.length; index++) {
    if (argv[index] === '--agent-dir') {
      if (!argv[index + 1] || argv[index + 1].startsWith('--')) throw new Error('--agent-dir requires a directory');
      agentDir = path.resolve(argv[++index]);
    } else words.push(argv[index]);
  }
  return { agentDir, words };
}

/** Terminal prompts, progress on stderr, and Ctrl+C to stop a download while keeping its partial file. */
function shellHub(reserveBytes, interactive = process.stdin.isTTY && process.stderr.isTTY) {
  const controller = new AbortController();
  const stop = () => controller.abort();
  process.once('SIGINT', stop);
  // A log's first line waits for a measured rate; a terminal line is redrawn as the rate settles.
  let shown = process.stderr.isTTY ? 0 : Date.now();
  const ask = async question => {
    const readline = createInterface({ input: process.stdin, output: process.stderr });
    try { return (await readline.question(question)).trim(); } finally { readline.close(); }
  };
  return {
    signal: controller.signal,
    dispose: () => process.off('SIGINT', stop),
    gpu: async () => gpuInfo(await loadSipp(), 0, reserveBytes),
    // A terminal redraws one line; a log or pipe gets a line every ten seconds.
    progress: progress => {
      const done = progress.received === progress.total;
      if (Date.now() - shown < (process.stderr.isTTY ? 250 : 10_000) && !done) return;
      shown = Date.now();
      const text = formatProgress(progress, 'Downloading');
      process.stderr.write(process.stderr.isTTY ? `\r${text}   ${done ? '\n' : ''}` : `${text}\n`);
    },
    ...(interactive ? {
      choose: async files => {
        files.forEach((file, index) => process.stderr.write(`  ${index + 1}. ${file.path} (${gib(file.size)})\n`));
        const answer = Number(await ask('Variant number (blank cancels): '));
        return files[answer - 1];
      },
      confirm: async message => /^y(es)?$/i.test(await ask(`${message}\n[y/N]: `)),
    } : {}),
  };
}

export async function main(argv = process.argv.slice(2), cwd = process.cwd()) {
  const { agentDir, words } = parseCli(argv);
  const filename = path.join(agentDir, 'extensions', 'warp.json');
  try {
    const service = new WarpCatalogService(filename, await readCatalog(filename), {
      maintenance: async action => { await assertNoActivePi(agentDir); return action(); },
    });
    const settings = SettingsManager.create(cwd, agentDir);
    const selected = settings.getDefaultProvider() === 'warp' ? settings.getDefaultModel() : undefined;
    const hub = words[0] === 'hub' ? shellHub(service.settings().gpuReserveBytes) : undefined;
    // `config tune` loads the model once per candidate; Ctrl+C stops it without saving anything.
    const tuning = new AbortController(), stopTuning = () => tuning.abort();
    process.once('SIGINT', stopTuning);
    const tune = { signal: tuning.signal, onProgress: progress => process.stderr.write(`Tuning: window ${progress.tuning.window} (${progress.index + 1} of ${progress.total}), ${progress.phase === 'load' ? 'loading' : 'measuring'}
`) };
    let result;
    try {
      result = await executeWarpCommand(words, service, {
        cwd, ...(selected ? { selected } : {}), selectedLabel: "Pi's startup model",
        select: id => saveStartupDefault(cwd, agentDir, id), setDefault: id => saveStartupDefault(cwd, agentDir, id), tune, ...(hub ? { hub } : {}),
        // A finished download becomes Pi's startup model; its window is fitted when Pi first loads it.
        useDownloaded: async id => { await saveStartupDefault(cwd, agentDir, id); return `Pi now starts with ${service.nameOf(id)}; its context window is fitted to the GPU when Pi first loads it.`; } });
    } catch (error) {
      if (hub?.signal.aborted) throw new Error('Download cancelled; the partial download is kept. Run the same command to resume it.');
      if (tuning.signal.aborted) throw new Error('Tuning cancelled; nothing was saved.');
      throw error;
    } finally { hub?.dispose(); process.off('SIGINT', stopTuning); }
    process.stdout.write(`${result}\n`);
    // `config <setting> <value>` saves; `config --model <model> <setting>` only explains.
    const named = words.indexOf('--model');
    const setting = words.filter((_word, index) => index !== named && index !== named + 1).filter((word, index) => !(index === 1 && (word === 'global' || word === 'model')));
    const changed = (words[0] === 'models' && words[1]) || (words[0] === 'config' && (setting.length >= 3 || setting[1] === 'tune'))
      || (words[0] === 'hub' && words[1]?.includes('/'));
    if (changed) process.stdout.write(`Saved to ${words[0] === 'models' && !['add', 'unlist', 'remove', 'delete'].includes(words[1]) ? path.join(agentDir, 'settings.json') : filename}. A running Pi picks it up on its next /warp command.\n`);
    // Pi's compaction limits follow each model's context window; Pi reads them at startup and on /reload.
    const updated = await syncCompactionSettings(agentDir, service.catalog.configurations.map(config => config.model));
    if (updated.length) process.stdout.write(`Updated Pi's compaction limits for ${updated.join(', ')} to fit their context windows. A running Pi applies them after /reload.\n`);
    return 0;
  } catch (error) {
    process.stderr.write(`${error instanceof Error ? error.message : String(error)}\nConfiguration: ${filename}\n`);
    return 2;
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().then(code => { process.exitCode = code; }, error => { process.stderr.write(`${error}\n${warpUsage}\n`); process.exitCode = 2; });
}
