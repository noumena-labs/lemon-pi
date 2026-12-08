#!/usr/bin/env node
// Opt-in, on the GPU: runs a few different tasks through stock Pi at the configured tiny/small context window and
// prints the same measures for each, so a change to the small-window layer is judged on more than one kind of work.
//   node scripts/eval/tiny-tasks.mjs [--task python-tool,bugfix,node-cli,guide,game,py-engine,dense-edit] [--model <id>] [--window 24576] [--timeout 30m]
// Each task runs in .pi-warp/tiny-tasks/work/<task>, the same directory every run, in Pi's print mode under the
// watchdog, with the dev catalog (or a staged copy when --window is set). Its session, output and files are kept under
// .pi-warp/tiny-tasks/<time>/. What is measured comes from the session Pi wrote and from the task's own check.
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import { checkHtmlGame } from './browser-check.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const seeds = path.join(root, 'scripts', 'eval', 'tiny-tasks');
const run = (command, args, cwd) => spawnSync(command, args, { cwd, encoding: 'utf8', timeout: 60_000, windowsHide: true });
const python = process.platform === 'win32' ? 'python' : 'python3';
const sha = file => createHash('sha256').update(readFileSync(file)).digest('hex');

/** Matches src/provider/models.ts compactionSettings() so --window works without a TypeScript build step. */
function stagedCompactionSettings(contextWindow) {
  const keepRecentTokens = Math.max(1, Math.floor(contextWindow / 8));
  if (contextWindow <= 16384) return { reserveTokens: Math.max(1, Math.floor(contextWindow / 8)), keepRecentTokens };
  const responseReserve = Math.min(16384, Math.max(1, Math.floor(contextWindow / 4)));
  const estimated = Math.min(4096, Math.floor(contextWindow / 8));
  const ceiling = Math.max(1, contextWindow - Math.floor(contextWindow / 4) - Math.max(1, Math.floor(contextWindow / 8)));
  return { reserveTokens: Math.min(Math.max(Math.floor(contextWindow / 8), responseReserve + estimated), ceiling), keepRecentTokens };
}

/** Stages a temporary copy of `.pi-warp/agent` with `contextWindow` overridden for `modelId` and compaction limits synced. */
function stageWindowAgentDir(sourceAgent, destAgent, modelId, contextWindow) {
  cpSync(sourceAgent, destAgent, { recursive: true });
  const warpPath = path.join(destAgent, 'extensions', 'warp.json');
  const doc = JSON.parse(readFileSync(warpPath, 'utf8'));
  const entry = doc.models?.find(m => m.id === modelId);
  if (!entry) throw new Error(`Model ${modelId} not found in ${warpPath}`);
  // Resolve relative artifactPath against the original warp.json location so the staged copy finds the UMA.
  for (const m of doc.models ?? []) {
    if (typeof m.artifactPath === 'string' && !path.isAbsolute(m.artifactPath)) {
      m.artifactPath = path.resolve(path.dirname(path.join(sourceAgent, 'extensions', 'warp.json')), m.artifactPath);
    }
  }
  entry.contextWindow = contextWindow;
  writeFileSync(warpPath, JSON.stringify(doc, null, 2));

  const settingsPath = path.join(destAgent, 'settings.json');
  const settings = existsSync(settingsPath) ? JSON.parse(readFileSync(settingsPath, 'utf8').replace(/^\uFEFF/, '')) : {};
  settings.compaction = { ...(settings.compaction ?? {}), modelOverrides: { ...(settings.compaction?.modelOverrides ?? {}), [`warp/${modelId}`]: stagedCompactionSettings(contextWindow) } };
  writeFileSync(settingsPath, JSON.stringify(settings, null, 2));
  return destAgent;
}

/** The tasks: a prompt, the seed files it starts from, and a check that returns what is wrong, or nothing. */
const tasks = {
  'python-tool': {
    prompt: 'Write wordfreq.py: a command-line tool that reads the text file given as its argument and prints the 10 most common words with their counts, one per line as "word count", most common first and ties in alphabetical order, ignoring case and punctuation. Put the counting in a function top_words(text, n) that returns a list of (word, count) pairs. Also write test_wordfreq.py with unittest tests for top_words, and run them.',
    check(dir) {
      if (!existsSync(path.join(dir, 'wordfreq.py'))) return 'wordfreq.py was not written';
      const own = run(python, ['-m', 'unittest', '-q'], dir);
      if (own.status !== 0) return `its own tests fail: ${own.stderr.trim().split('\n').at(-1)}`;
      const probe = run(python, ['-c', "import wordfreq; r = [tuple(p) for p in wordfreq.top_words('b a a, B! c', 2)]; assert r == [('a', 2), ('b', 2)], r"], dir);
      return probe.status === 0 ? undefined : `top_words is wrong: ${probe.stderr.trim().split('\n').at(-1)}`;
    },
  },
  bugfix: {
    seed: ['inventory.py', 'test_inventory.py'],
    prompt: 'The tests in test_inventory.py fail. Run them with `python -m unittest -q`, find the bug in inventory.py and fix it. Do not change the tests.',
    check(dir) {
      if (sha(path.join(dir, 'test_inventory.py')) !== sha(path.join(seeds, 'test_inventory.py'))) return 'the tests were changed';
      const tests = run(python, ['-m', 'unittest', '-q'], dir);
      if (tests.status !== 0) return `the tests still fail: ${tests.stderr.trim().split('\n').at(-1)}`;
      const before = readFileSync(path.join(seeds, 'inventory.py'), 'utf8').split('\n'), after = new Set(readFileSync(path.join(dir, 'inventory.py'), 'utf8').replaceAll('\r', '').split('\n'));
      const lost = before.filter(line => !after.has(line)).length;
      return lost > 6 ? `${lost} lines of the module changed for a one-line bug` : undefined;
    },
  },
  'node-cli': {
    prompt: 'Create a to-do command-line tool for Node.js with no dependencies, in three CommonJS files: store.js (load and save the list as JSON in todo.json in the current directory), commands.js (add, list and done) and cli.js (reads process.argv and prints the result). `node cli.js add "buy milk"` adds an item; `node cli.js list` prints each item on its own line as `1. [ ] buy milk`, or `1. [x] buy milk` once done; `node cli.js done 1` marks item 1 done. Run it to check that it works.',
    check(dir) {
      for (const file of ['store.js', 'commands.js', 'cli.js']) if (!existsSync(path.join(dir, file))) return `${file} was not written`;
      rmSync(path.join(dir, 'todo.json'), { force: true });
      for (const args of [['add', 'buy milk'], ['add', 'write code'], ['done', '2']]) {
        const step = run(process.execPath, ['cli.js', ...args], dir);
        if (step.status !== 0) return `node cli.js ${args.join(' ')} failed: ${step.stderr.trim().split('\n').at(-1)}`;
      }
      const listed = run(process.execPath, ['cli.js', 'list'], dir).stdout.replaceAll('\r', '').split('\n').map(line => line.trim());
      return listed.includes('1. [ ] buy milk') && listed.includes('2. [x] write code') ? undefined : `list printed ${JSON.stringify(listed.filter(Boolean).slice(0, 4))}`;
    },
  },
  guide: {
    prompt: 'Write GUIDE.md, a practical guide to Git branching for a small team, about 200 lines long, with exactly these eight second-level sections in this order: Why branch, Naming branches, Creating a branch, Keeping a branch current, Resolving conflicts, Reviewing and merging, Cleaning up, Common mistakes. Each section needs explanation and at least one command example in a code block.',
    check(dir) {
      const file = path.join(dir, 'GUIDE.md');
      if (!existsSync(file)) return 'GUIDE.md was not written';
      const text = readFileSync(file, 'utf8').replaceAll('\r', ''), lines = text.split('\n');
      const wanted = ['Why branch', 'Naming branches', 'Creating a branch', 'Keeping a branch current', 'Resolving conflicts', 'Reviewing and merging', 'Cleaning up', 'Common mistakes'];
      const found = lines.filter(line => /^## /.test(line)).map(line => line.slice(3).trim().toLowerCase());
      if (JSON.stringify(found) !== JSON.stringify(wanted.map(title => title.toLowerCase()))) return `sections are ${JSON.stringify(found)}`;
      if (lines.length < 140) return `only ${lines.length} lines`;
      if ((text.match(/^```/gm) ?? []).length < 16) return 'fewer than eight code blocks';
      return /\bSTUB\b/.test(text) ? 'a STUB line is left' : undefined;
    },
  },
  game: {
    prompt: 'Create a simple breakout game in a single html file. Use game juice and be creative.',
    async check(dir) {
      const page = readdirSync(dir).find(name => /\.html?$/i.test(name));
      if (!page) return 'no HTML file was written';
      const text = readFileSync(path.join(dir, page), 'utf8');
      if (/\bSTUB\b/.test(text)) return 'a STUB line is left';
      for (const script of text.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        try { new vm.Script(script[1]); } catch (error) { return `its script does not parse: ${error.message}`; }
      }
      return await checkHtmlGame(dir, page);
    },
  },
  'py-engine': {
    prompt: 'Write sheet.py: a self-contained mini spreadsheet engine in Python (standard library only) with a CycleError exception and a Sheet class. Sheet must support: set(cell, raw) (case-insensitive cell refs like "A1"; numbers, strings, or formulas starting with "="), get(cell) (evaluated value or None; empty cells in arithmetic/functions treat as 0), raw(cell) (stored raw value or None), clear(cell), to_csv() and Sheet.from_csv(text) (preserving formulas across round-trips). Formulas must support +, -, *, /, unary -, parentheses, comparisons (==, !=, <, <=, >, >=), cell references, rectangular ranges (e.g. A1:B3), and functions SUM, AVG, MIN, MAX, COUNT, IF(cond, then_val, else_val). Track dependencies so changing or clearing a cell recalculates all transitive dependents; if set() would create a dependency cycle (including self-reference), raise CycleError and leave the sheet unchanged. Also support a CLI: `python sheet.py <csv_file> set <CELL> <RAW>`, `get <CELL>`, and `dump` (prints CELL=VALUE lines). Write test_sheet.py with unittest tests and run them.',
    check(dir) {
      if (!existsSync(path.join(dir, 'sheet.py'))) return 'sheet.py was not written';
      const text = readFileSync(path.join(dir, 'sheet.py'), 'utf8');
      if (/\bSTUB\b/.test(text)) return 'a STUB line is left';
      let ownFail;
      if (existsSync(path.join(dir, 'test_sheet.py'))) {
        const own = run(python, ['-m', 'unittest', 'test_sheet', '-q'], dir);
        if (own.status !== 0) {
          const lines = `${own.stderr}\n${own.stdout}`.trim().split('\n').filter(Boolean);
          ownFail = `its own tests fail: ${lines.slice(-2).join(' | ').slice(0, 140)}`;
        }
      }
      const probe = run(python, [path.join(seeds, 'check_sheet.py'), '-q'], dir);
      if (probe.status !== 0) {
        const lines = `${probe.stderr ?? ''}\n${probe.stdout ?? ''}`.trim().split('\n').filter(Boolean);
        const detail = lines.length ? lines.slice(-3).join(' | ').slice(0, 180)
          : probe.error?.code === 'ETIMEDOUT' || probe.signal ? `timed out (${probe.signal || 'ETIMEDOUT'})` : `exit ${probe.status}`;
        return `${ownFail ? `${ownFail}; ` : ''}hidden checks failed: ${detail}`;
      }
      return ownFail;
    },
  },
  'dense-edit': {
    seed: ['dense_ledger.py', 'test_dense_ledger.py'],
    prompt: 'The tests in test_dense_ledger.py fail. Run them with `python -m unittest -q`, diagnose and fix all bugs in dense_ledger.py without changing test_dense_ledger.py.',
    check(dir) {
      if (sha(path.join(dir, 'test_dense_ledger.py')) !== sha(path.join(seeds, 'test_dense_ledger.py'))) return 'the tests were changed';
      const tests = run(python, ['-m', 'unittest', '-q'], dir);
      if (tests.status !== 0) return `the tests still fail: ${tests.stderr.trim().split('\n').at(-1)}`;
      const before = readFileSync(path.join(seeds, 'dense_ledger.py'), 'utf8').replaceAll('\r', '').split('\n');
      const after = new Set(readFileSync(path.join(dir, 'dense_ledger.py'), 'utf8').replaceAll('\r', '').split('\n'));
      const lost = before.filter(line => !after.has(line)).length;
      return lost > 20 ? `${lost} lines of dense_ledger.py changed for three targeted bugs` : undefined;
    },
  },
};

function parse(argv) {
  const options = { tasks: Object.keys(tasks), timeout: '30m' };
  for (let index = 0; index < argv.length; index++) {
    const flag = argv[index], value = argv[++index];
    if (!value) throw new Error(`${flag} requires a value`);
    if (flag === '--task') options.tasks = value.split(',');
    else if (flag === '--model') options.model = value;
    else if (flag === '--window') {
      const parsed = Number(value);
      if (!Number.isSafeInteger(parsed) || parsed <= 0) throw new Error('--window must be a positive integer');
      options.window = parsed;
    } else if (flag === '--timeout') options.timeout = value;
    else throw new Error(`Unknown option ${flag}`);
  }
  const unknown = options.tasks.filter(name => !tasks[name]);
  if (unknown.length) throw new Error(`--task takes ${Object.keys(tasks).join(', ')}`);
  return options;
}

/** Longest single line among text files in `dir` (flags minified single-line output). */
function maxLineInDir(dir) {
  let max = 0;
  for (const name of readdirSync(dir)) {
    const full = path.join(dir, name);
    try {
      if (!statSync(full).isFile()) continue;
      const text = readFileSync(full, 'utf8');
      if (text.includes('\u0000')) continue;
      for (const line of text.split('\n')) if (line.length > max) max = line.length;
    } catch { /* ignore */ }
  }
  return max;
}

/** What a session shows of a run: turns, checkpoints, read/cache/guard health, and where it stood still. */
function measure(sessionDirectory, contextWindow, dir) {
  const file = existsSync(sessionDirectory) ? readdirSync(sessionDirectory).filter(name => name.endsWith('.jsonl')).map(name => path.join(sessionDirectory, name))[0] : undefined;
  if (!file) return undefined;
  const entries = readFileSync(file, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line));
  const failed = new Set(entries.flatMap(entry => entry.type === 'message' && entry.message.role === 'toolResult' && entry.message.isError ? [entry.message.toolCallId] : []));
  const result = {
    turns: 0, checkpoints: 0, gates: 0, changes: 0, failedEdits: 0, still: 0,
    reads: 0, cacheHitPct: 0, reasoningStops: 0, lostCalls: 0, guardRefusals: 0,
    escalated: false, minRoom: contextWindow, maxLine: maxLineInDir(dir),
    outputTokens: 0, finished: false, minutes: 0, warp: [],
  };
  let idle = 0, first, last, totalPrompt = 0, totalCache = 0;
  for (const entry of entries) {
    if (entry.type === 'compaction') {
      result.checkpoints++;
      if (String(entry.summary ?? '').includes('cut off at its output limit')) result.escalated = true;
    }
    if (entry.type === 'custom_message' && (entry.customType === 'warp-gate' || entry.customType === 'warp-gate-cutoff')) {
      result.gates++;
      if (contextWindow > 16384 && contextWindow <= 32768) result.escalated = true;
    }
    if (entry.type !== 'message') continue;
    const message = entry.message;
    if (message.role === 'toolResult') {
      for (const part of message.content) {
        const chunk = String(part.text ?? '');
        for (const note of chunk.match(/\[Warp check of [^\]]*\]/g) ?? []) result.warp.push(note);
        if (chunk.includes('are already above') || chunk.includes('not run. This same call') || chunk.includes('were already read')) result.guardRefusals++;
      }
    }
    if (message.role !== 'assistant') continue;
    first ??= entry.timestamp; last = entry.timestamp;
    result.turns++;
    const input = (message.usage?.input ?? 0) + (message.usage?.cacheRead ?? 0);
    totalPrompt += input;
    totalCache += message.usage?.cacheRead ?? 0;
    if (input > 0 && contextWindow) result.minRoom = Math.min(result.minRoom, contextWindow - input);
    result.outputTokens += message.usage?.output ?? 0;
    result.finished = message.stopReason === 'stop';
    if (message.stopReason === 'length') { result.lostCalls++; if (contextWindow > 16384 && contextWindow <= 32768) result.escalated = true; }
    for (const part of message.content) {
      if (part.type === 'thinking' && String(part.thinking ?? '').includes('[Warp: reasoning stopped')) result.reasoningStops++;
    }
    const calls = message.content.filter(part => part.type === 'toolCall');
    result.reads += calls.filter(part => part.name === 'read').length;
    const edits = calls.filter(part => part.name === 'write' || part.name === 'edit');
    result.failedEdits += edits.filter(part => failed.has(part.id)).length;
    if (edits.some(part => !failed.has(part.id))) { result.changes++; idle = 0; } else if (calls.length) result.still = Math.max(result.still, ++idle);
  }
  result.cacheHitPct = totalPrompt > 0 ? Math.round(totalCache * 100 / totalPrompt) : 0;
  if (result.minRoom === contextWindow) result.minRoom = undefined;
  result.minutes = first && last ? Math.round((new Date(last) - new Date(first)) / 6000) / 10 : 0;
  return result;
}

const options = parse(process.argv.slice(2));
const sourceAgent = path.join(root, '.pi-warp', 'agent');
const catalogDoc = JSON.parse(readFileSync(path.join(sourceAgent, 'extensions', 'warp.json'), 'utf8'));
const model = options.model ?? catalogDoc.models[0].id;
const modelEntry = catalogDoc.models.find(m => m.id === model) ?? catalogDoc.models[0];
const contextWindow = options.window ?? modelEntry.contextWindow;
const stamp = new Date().toISOString().replace(/[:.]/g, '-'), base = path.join(root, '.pi-warp', 'tiny-tasks', stamp);
mkdirSync(base, { recursive: true });
const agent = options.window ? stageWindowAgentDir(sourceAgent, path.join(base, 'agent'), model, options.window) : sourceAgent;
// Pi puts the working directory in the prompt, and decoding is greedy: a path that changed with each run sent every
// run down a different path. Each task works in the same directory every time and its files are kept afterwards.
const work = path.join(root, '.pi-warp', 'tiny-tasks', 'work'), pinned = new Date('2026-01-01T12:00:00Z');
const report = [];
for (const name of options.tasks) {
  const task = tasks[name], dir = path.join(work, name), sessions = path.join(base, `${name}-sessions`);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true }); mkdirSync(sessions, { recursive: true });
  for (const file of task.seed ?? []) copyFileSync(path.join(seeds, file), path.join(dir, file));
  // A listing shows when each folder and file last changed: the time in a first `ls -la` sent two runs of the same
  // code apart. What the task starts from is given one fixed time; what it writes itself still carries the clock.
  for (const made of [...(task.seed ?? []).map(file => path.join(dir, file)), dir, work]) utimesSync(made, pinned, pinned);
  console.log(`\n== ${name} (${contextWindow} tok): ${task.prompt.slice(0, 90)}…`);
  const started = Date.now();
  const child = spawnSync(process.execPath, [path.join(root, 'scripts', 'watchdog.mjs'), '--timeout', options.timeout, '--',
    process.execPath, path.join(root, 'node_modules', '@earendil-works', 'pi-coding-agent', 'dist', 'cli.js'),
    '--provider', 'warp', '--model', model, '--thinking', 'high', '--session-dir', sessions, '-p', task.prompt],
  { cwd: dir, encoding: 'utf8', env: { ...process.env, PI_CODING_AGENT_DIR: agent, WARP_TRACE_ID: `tiny-${name}` }, maxBuffer: 64 * 1024 * 1024, windowsHide: true });
  writeFileSync(path.join(base, `${name}.out`), `${child.stdout ?? ''}\n${child.stderr ?? ''}`);
  const measured = measure(sessions, contextWindow, dir);
  let wrong;
  try { wrong = await task.check(dir); } catch (error) { wrong = `the check threw: ${error.message}`; }
  cpSync(dir, path.join(base, name), { recursive: true });
  const row = { task: name, exit: child.status, wall: Math.round((Date.now() - started) / 6000) / 10, ...(measured ?? {}), check: wrong ?? 'passed' };
  report.push(row);
  console.log(`   exit ${row.exit}, ${row.wall} min, ${measured ? `${measured.turns} turns, ${measured.checkpoints} chkpts, ${measured.reads} reads, cache ${measured.cacheHitPct}%, still ${measured.still}, badEdits ${measured.failedEdits}, lost ${measured.lostCalls}, minRoom ${measured.minRoom ?? '-'}` : 'no session'}; check: ${row.check}`);
}
writeFileSync(path.join(base, 'report.json'), JSON.stringify({ model, contextWindow, report }, null, 2));
const column = (text, width) => String(text).padEnd(width);
console.log(`\n${column('task', 13)}${column('fin', 5)}${column('turns', 7)}${column('chk', 5)}${column('reads', 7)}${column('cache', 7)}${column('still', 7)}${column('lost', 6)}${column('minRm', 7)}${column('min', 6)}check`);
for (const row of report) {
  console.log(`${column(row.task, 13)}${column(row.finished ? 'yes' : 'no', 5)}${column(row.turns ?? '-', 7)}${column(row.checkpoints ?? '-', 5)}${column(row.reads ?? '-', 7)}${column(row.cacheHitPct !== undefined ? `${row.cacheHitPct}%` : '-', 7)}${column(row.still ?? '-', 7)}${column(row.lostCalls ?? '-', 6)}${column(row.minRoom ?? '-', 7)}${column(row.minutes ?? '-', 6)}${row.check}`);
}
console.log(`\nReport, sessions and the files each task wrote: ${path.relative(root, base)}`);
process.exitCode = report.every(row => row.check === 'passed') ? 0 : 1;
