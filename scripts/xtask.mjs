/** Explicit build and verification entry point for pi-warp. */
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const [task, ...args] = process.argv.slice(2);
const run = (command, commandArgs, cwd = root) => {
  const result = spawnSync(command, commandArgs, { cwd, stdio: 'inherit', shell: process.platform === 'win32' && command.endsWith('.cmd') });
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status ?? 1);
};
const npm = process.platform === 'win32' ? 'npm.cmd' : 'npm';
switch (task) {
  case 'read': for (const file of args) console.log(`FILE ${file}\n${readFileSync(path.resolve(root, file), 'utf8')}`); break;
  case 'search': run('rg', args); break;
  case 'status': for (const repo of ['.', '../Sipp-Internal', '../Sipp-Internal/vendor/Sipp-WarpEngine']) { const directory = path.resolve(root, repo); console.log(directory); run('git', ['-c', `safe.directory=${directory.replaceAll('\\', '/')}`, 'status', '--short'], directory); } break;
  case 'test': run(process.execPath, ['node_modules/vitest/vitest.mjs', 'run', ...args]); break;
  case 'check': run(npm, ['run', 'typecheck']); break;
  case 'build': run(npm, ['run', 'build']); break;
  case 'native-budget': run(process.execPath, ['scripts/context-budget-native.mjs', ...args]); break;
  case 'native-recovery': run(process.execPath, ['scripts/context-recovery-native.mjs', ...args]); break;
  case 'install': run(npm, ['install', '--ignore-scripts']); break;
  case 'npm-log': {
    const directory = path.join(process.env.LOCALAPPDATA, 'npm-cache/_logs');
    for (const file of readdirSync(directory).sort().slice(-2)) console.log(readFileSync(path.join(directory, file), 'utf8').split('\n').slice(-25).join('\n'));
    break;
  }
  case 'trace-results': {
    const directory = path.join(root, '.pi-warp/traces');
    for (const file of readdirSync(directory).filter(file => file.startsWith('context-')).sort().slice(-2)) {
      console.log(file);
      for (const line of readFileSync(path.join(directory, file), 'utf8').split('\n').filter(Boolean)) {
        const entry = JSON.parse(line);
        if (['sipp-response', 'provider-error'].includes(entry.kind)) console.log(JSON.stringify(entry));
      }
    }
    break;
  }
  case 'trace-summary': {
    const directory = path.join(root, '.pi-warp/traces');
    for (const file of readdirSync(directory).filter(file => file.startsWith(args[0] ?? 'context-')).sort((a, b) => statSync(path.join(directory, a)).mtimeMs - statSync(path.join(directory, b)).mtimeMs).slice(-3)) {
      const entries = readFileSync(path.join(directory, file), 'utf8').trim().split('\n').map(line => JSON.parse(line));
      console.log(JSON.stringify({ file, last: entries.at(-1)?.kind, time: entries.at(-1)?.timestamp,
        results: entries.filter(e => e.kind === 'sipp-response').map(e => ({ usage: e.data.usage, stop: e.data.finishReason, text: e.data.text.slice(0, 150) })) }));
    }
    break;
  }
  case 'vendor': run(process.execPath, ['scripts/vendor-sipp.mjs', ...args]); break;
  case 'refresh-sipp': {
    const { ensureSippInstalled } = await import('./install-sipp.mjs');
    await ensureSippInstalled();
    break;
  }
  default: throw new Error('Usage: node scripts/xtask.mjs test|check|build|install|vendor|refresh-sipp|native-budget|native-recovery|status [arguments]');
}
