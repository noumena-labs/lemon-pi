#!/usr/bin/env node
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { getAgentDir, SettingsManager } from '@earendil-works/pi-coding-agent';
import { readCatalog } from '../dist/src/provider/catalog.js';
import { WarpCatalogService, executeWarpCommand, warpUsage } from '../dist/src/provider/commands.js';
import { assertNoActivePi } from '../dist/src/runtime/live-process.js';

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

export async function main(argv = process.argv.slice(2), cwd = process.cwd()) {
  const { agentDir, words } = parseCli(argv);
  const filename = path.join(agentDir, 'extensions', 'warp.json');
  try {
    const service = new WarpCatalogService(filename, await readCatalog(filename), {
      maintenance: async action => { await assertNoActivePi(agentDir); return action(); },
    });
    const result = await executeWarpCommand(words, service, { cwd, setDefault: async id => {
      const settings = SettingsManager.create(cwd, agentDir);
      settings.setDefaultModelAndProvider('warp', id); await settings.flush();
      if (settings.drainErrors().length) throw new Error('Pi could not save the startup default');
    } });
    process.stdout.write(`${result}\n`);
    if (['add', 'remove'].includes(words[0]) || (words[0] === 'config' && ['set', 'reset'].includes(words[2]))) {
      process.stdout.write(`Catalog: ${filename}\nIf Pi is running, use /warp config reload there.\n`);
    }
    if (words[0] === 'config' && words[2] === 'default') process.stdout.write(`Pi settings: ${path.join(agentDir, 'settings.json')}\n`);
    if (words[0] === 'config' && words[1] === 'reload') process.stdout.write('To refresh an active Pi process, run /warp config reload inside Pi.\n');
    return 0;
  } catch (error) {
    process.stderr.write(`${error instanceof Error ? error.message : String(error)}\nConfiguration: ${filename}\n`);
    return 2;
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().then(code => { process.exitCode = code; }, error => { process.stderr.write(`${error}\n${warpUsage}\n`); process.exitCode = 2; });
}
