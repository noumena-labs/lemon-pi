#!/usr/bin/env node
// Opt-in, on the GPU: runs a few different tasks through stock Pi at the configured tiny context window and prints
// the same measures for each, so a change to the small-window layer is judged on more than one kind of work.
//   node scripts/tiny-tasks.mjs [--task python-tool,bugfix,node-cli,guide,game] [--model <id>] [--timeout 30m]
// Each task runs in .pi-warp/tiny-tasks/work/<task>, the same directory every run, in Pi's print mode under the
// watchdog, with the dev catalog. Its session, output and files are kept under .pi-warp/tiny-tasks/<time>/. What is
// measured comes from the session Pi wrote and from the task's own check of the result.
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const seeds = path.join(root, 'scripts', 'tiny-tasks');
const run = (command, args, cwd) => spawnSync(command, args, { cwd, encoding: 'utf8', timeout: 60_000, windowsHide: true });
const python = process.platform === 'win32' ? 'python' : 'python3';
const sha = file => createHash('sha256').update(readFileSync(file)).digest('hex');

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
    check(dir) {
      const page = readdirSync(dir).find(name => /\.html?$/i.test(name));
      if (!page) return 'no HTML file was written';
      const text = readFileSync(path.join(dir, page), 'utf8');
      if (/\bSTUB\b/.test(text)) return 'a STUB line is left';
      for (const script of text.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        try { new vm.Script(script[1]); } catch (error) { return `its script does not parse: ${error.message}`; }
      }
      // Whether the game plays is not checked here: that takes a person or a browser.
      return undefined;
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
    else if (flag === '--timeout') options.timeout = value;
    else throw new Error(`Unknown option ${flag}`);
  }
  const unknown = options.tasks.filter(name => !tasks[name]);
  if (unknown.length) throw new Error(`--task takes ${Object.keys(tasks).join(', ')}`);
  return options;
}

/** What a session shows of a run: its turns, its checkpoints, and where it stood still. */
function measure(sessionDirectory) {
  const file = existsSync(sessionDirectory) ? readdirSync(sessionDirectory).filter(name => name.endsWith('.jsonl')).map(name => path.join(sessionDirectory, name))[0] : undefined;
  if (!file) return undefined;
  const entries = readFileSync(file, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line));
  const failed = new Set(entries.flatMap(entry => entry.type === 'message' && entry.message.role === 'toolResult' && entry.message.isError ? [entry.message.toolCallId] : []));
  const result = { turns: 0, checkpoints: 0, gates: 0, changes: 0, failedEdits: 0, still: 0, outputTokens: 0, finished: false, minutes: 0, warp: [] };
  let idle = 0, first, last;
  for (const entry of entries) {
    if (entry.type === 'compaction') result.checkpoints++;
    if (entry.type === 'custom_message' && entry.customType === 'warp-gate') result.gates++;
    if (entry.type !== 'message') continue;
    const message = entry.message;
    if (message.role === 'toolResult') for (const part of message.content) for (const note of String(part.text ?? '').match(/\[Warp check of [^\]]*\]/g) ?? []) result.warp.push(note);
    if (message.role !== 'assistant') continue;
    first ??= entry.timestamp; last = entry.timestamp;
    result.turns++;
    result.outputTokens += message.usage?.output ?? 0;
    result.finished = message.stopReason === 'stop';
    const calls = message.content.filter(part => part.type === 'toolCall');
    const edits = calls.filter(part => part.name === 'write' || part.name === 'edit');
    result.failedEdits += edits.filter(part => failed.has(part.id)).length;
    if (edits.some(part => !failed.has(part.id))) { result.changes++; idle = 0; } else if (calls.length) result.still = Math.max(result.still, ++idle);
  }
  result.minutes = first && last ? Math.round((new Date(last) - new Date(first)) / 6000) / 10 : 0;
  return result;
}

const options = parse(process.argv.slice(2));
const agent = path.join(root, '.pi-warp', 'agent');
const model = options.model ?? JSON.parse(readFileSync(path.join(agent, 'extensions', 'warp.json'), 'utf8')).models[0].id;
const stamp = new Date().toISOString().replace(/[:.]/g, '-'), base = path.join(root, '.pi-warp', 'tiny-tasks', stamp);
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
  console.log(`\n== ${name}: ${task.prompt.slice(0, 90)}…`);
  const started = Date.now();
  const child = spawnSync(process.execPath, [path.join(root, 'scripts', 'watchdog.mjs'), '--timeout', options.timeout, '--',
    process.execPath, path.join(root, 'node_modules', '@earendil-works', 'pi-coding-agent', 'dist', 'cli.js'),
    '--provider', 'warp', '--model', model, '--thinking', 'high', '--session-dir', sessions, '-p', task.prompt],
  { cwd: dir, encoding: 'utf8', env: { ...process.env, PI_CODING_AGENT_DIR: agent, WARP_TRACE_ID: `tiny-${name}` }, maxBuffer: 64 * 1024 * 1024, windowsHide: true });
  writeFileSync(path.join(base, `${name}.out`), `${child.stdout ?? ''}\n${child.stderr ?? ''}`);
  const measured = measure(sessions);
  let wrong;
  try { wrong = task.check(dir); } catch (error) { wrong = `the check threw: ${error.message}`; }
  cpSync(dir, path.join(base, name), { recursive: true });
  const row = { task: name, exit: child.status, wall: Math.round((Date.now() - started) / 6000) / 10, ...(measured ?? {}), check: wrong ?? 'passed' };
  report.push(row);
  console.log(`   exit ${row.exit}, ${row.wall} min, ${measured ? `${measured.turns} turns, ${measured.checkpoints} checkpoints, longest stretch without a change ${measured.still}, failed edits ${measured.failedEdits}` : 'no session'}; check: ${row.check}`);
}
writeFileSync(path.join(base, 'report.json'), JSON.stringify({ model, report }, null, 2));
const column = (text, width) => String(text).padEnd(width);
console.log(`\n${column('task', 13)}${column('finished', 10)}${column('turns', 7)}${column('chkpts', 8)}${column('still', 7)}${column('bad edits', 11)}${column('gates', 7)}${column('min', 7)}check`);
for (const row of report) console.log(`${column(row.task, 13)}${column(row.finished ? 'yes' : 'no', 10)}${column(row.turns ?? '-', 7)}${column(row.checkpoints ?? '-', 8)}${column(row.still ?? '-', 7)}${column(row.failedEdits ?? '-', 11)}${column(row.gates ?? '-', 7)}${column(row.minutes ?? '-', 7)}${row.check}`);
console.log(`\nReport, sessions and the files each task wrote: ${path.relative(root, base)}`);
process.exitCode = report.every(row => row.check === 'passed') ? 0 : 1;
