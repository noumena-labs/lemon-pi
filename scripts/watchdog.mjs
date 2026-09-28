#!/usr/bin/env node
// Runs a native/GPU command under RAM, VRAM and wall-time limits, and kills its whole process tree on a breach.
// An unguarded native run once exhausted system memory and froze the machine; every GPU check goes through this.
import { spawn, execFile, execFileSync } from 'node:child_process';
import { appendFileSync, mkdirSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const units = { b: 1, kb: 1e3, mb: 1e6, gb: 1e9, kib: 2 ** 10, mib: 2 ** 20, gib: 2 ** 30 };

export function parseBytes(value) {
  const match = /^(\d+(?:\.\d+)?)\s*([kmg]i?b|b)?$/i.exec(String(value).trim());
  if (!match) throw new Error(`Invalid size: ${value}`);
  return Math.floor(Number(match[1]) * units[(match[2] ?? 'b').toLowerCase()]);
}

export function parseDuration(value) {
  const match = /^(\d+(?:\.\d+)?)\s*(ms|s|m|h)?$/i.exec(String(value).trim());
  if (!match) throw new Error(`Invalid duration: ${value}`);
  return Math.floor(Number(match[1]) * { ms: 1, s: 1e3, m: 6e4, h: 3.6e6 }[(match[2] ?? 'ms').toLowerCase()]);
}

export function parseArgs(argv) {
  // Loading a large model's weights briefly takes their size out of free RAM (a 27B model dips a 32 GB machine to
  // ~2.5 GiB free), so the floor sits below that; a runaway still crosses it long before the machine stalls.
  const options = { timeoutMs: parseDuration('20m'), minFreeRamBytes: parseBytes('1.5GiB'), minFreeVramBytes: parseBytes('256MiB'), command: [] };
  for (let index = 0; index < argv.length; index++) {
    const flag = argv[index];
    if (flag === '--') { options.command = argv.slice(index + 1); break; }
    const value = argv[++index];
    if (value === undefined) throw new Error(`${flag} requires a value`);
    if (flag === '--timeout') options.timeoutMs = parseDuration(value);
    else if (flag === '--min-free-ram') options.minFreeRamBytes = parseBytes(value);
    else if (flag === '--min-free-vram') options.minFreeVramBytes = parseBytes(value);
    else throw new Error(`Unknown option ${flag}`);
  }
  if (!options.command.length) throw new Error('Usage: node scripts/watchdog.mjs [--timeout 20m] [--min-free-ram 1.5GiB] [--min-free-vram 256MiB] -- <command...>');
  return options;
}

function queryGpu() {
  return new Promise(resolve => {
    execFile('nvidia-smi', ['--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'], { timeout: 5000, windowsHide: true }, (error, stdout) => {
      if (error) return resolve(undefined);
      const [used, total] = stdout.split('\n')[0].split(',').map(value => Number(value.trim()) * 2 ** 20);
      resolve(Number.isFinite(used) && Number.isFinite(total) ? { usedBytes: used, totalBytes: total } : undefined);
    });
  });
}

/**
 * RAM the system can hand out now. On macOS `os.freemem()` counts only untouched pages, so it falls to ~0 as
 * soon as a mapped model fills the file cache; the kernel's own measure (`memory_pressure`'s free percentage)
 * counts that cache as reclaimable.
 */
export function availableRamBytes() {
  if (process.platform === 'darwin') {
    try {
      const level = Number(execFileSync('sysctl', ['-n', 'kern.memorystatus_level'], { encoding: 'utf8', timeout: 2000 }));
      if (Number.isFinite(level) && level >= 0 && level <= 100) return Math.floor(os.totalmem() * level / 100);
    } catch { /* Fall back to the untouched pages. */ }
  }
  return os.freemem();
}

function killTree(child) {
  if (child.exitCode !== null || child.pid === undefined) return;
  if (process.platform === 'win32') execFile('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }, () => {});
  else { try { process.kill(-child.pid, 'SIGKILL'); } catch { child.kill('SIGKILL'); } }
}

export async function runGuarded(options) {
  const directory = path.join(root, '.pi-warp/watchdog');
  mkdirSync(directory, { recursive: true });
  const log = path.join(directory, `${new Date().toISOString().replace(/[:.]/g, '-')}.jsonl`);
  const record = entry => appendFileSync(log, JSON.stringify({ at: new Date().toISOString(), ...entry }) + '\n');
  const [name, ...args] = options.command;
  record({ event: 'start', command: options.command, limits: { timeoutMs: options.timeoutMs, minFreeRamBytes: options.minFreeRamBytes, minFreeVramBytes: options.minFreeVramBytes } });
  const file = name === 'node' ? process.execPath : name;
  // Only Windows .cmd shims (npm, npx) need a shell; their arguments are quoted for it.
  const shell = process.platform === 'win32' && file !== process.execPath && !/\.(exe|com)$/i.test(file);
  const quoted = shell ? args.map(arg => /[\s"&|<>^]/.test(arg) ? `"${arg.replace(/"/g, '\\"')}"` : arg) : args;
  const child = spawn(file, quoted, { stdio: 'inherit', shell, detached: process.platform !== 'win32' });
  let breach, lowVram = 0, gpuPending = false, peakVramBytes = 0, minRamBytes = availableRamBytes();
  const stop = reason => {
    if (breach) return;
    breach = reason;
    record({ event: 'breach', reason });
    process.stderr.write(`\n[watchdog] ${reason}; killing process tree ${child.pid}\n`);
    killTree(child);
  };
  const started = Date.now();
  const ram = setInterval(() => {
    const free = availableRamBytes();
    minRamBytes = Math.min(minRamBytes, free);
    if (free < options.minFreeRamBytes) stop(`free RAM ${(free / 2 ** 30).toFixed(2)} GiB below ${(options.minFreeRamBytes / 2 ** 30).toFixed(2)} GiB`);
    if (Date.now() - started > options.timeoutMs) stop(`timeout after ${Math.round(options.timeoutMs / 1000)} s`);
  }, 500);
  const vram = setInterval(async () => {
    if (gpuPending) return;
    gpuPending = true;
    const gpu = await queryGpu();
    gpuPending = false;
    if (!gpu) return;
    peakVramBytes = Math.max(peakVramBytes, gpu.usedBytes);
    record({ event: 'sample', freeRamBytes: availableRamBytes(), vramUsedBytes: gpu.usedBytes, vramTotalBytes: gpu.totalBytes });
    lowVram = gpu.totalBytes - gpu.usedBytes < options.minFreeVramBytes ? lowVram + 1 : 0;
    if (lowVram >= 3) stop(`free VRAM below ${(options.minFreeVramBytes / 2 ** 20).toFixed(0)} MiB for 3 samples`);
  }, 1000);
  const forward = () => stop('interrupted');
  process.once('SIGINT', forward);
  const code = await new Promise(resolve => child.on('exit', (exitCode, signal) => resolve(exitCode ?? (signal ? 1 : 0))));
  clearInterval(ram); clearInterval(vram); process.off('SIGINT', forward);
  const summary = { event: 'exit', code, breach, seconds: (Date.now() - started) / 1000, peakVramBytes, minFreeRamBytes: minRamBytes };
  record(summary);
  process.stderr.write(`[watchdog] exit ${code}${breach ? ` (${breach})` : ''}; peak VRAM ${(peakVramBytes / 2 ** 30).toFixed(2)} GiB, min free RAM ${(minRamBytes / 2 ** 30).toFixed(2)} GiB; log ${path.relative(process.cwd(), log)}\n`);
  if (breach) return breach.startsWith('timeout') ? 124 : 137;
  return code;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { process.exitCode = await runGuarded(parseArgs(process.argv.slice(2))); }
  catch (error) { console.error(error instanceof Error ? error.message : String(error)); process.exitCode = 2; }
}
