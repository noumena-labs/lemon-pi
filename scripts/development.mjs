import { stat } from 'node:fs/promises';
import { createInterface } from 'node:readline/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkNode, paths, root, exists, readJson, writeJson, ensureDependencies, build, runNode, launchArguments, piEnvironment } from './environment.mjs';
import { prepareWorkspace, saveDevelopment } from './workspace.mjs';
import { inspectDevelopment, printReport, library } from './doctor.mjs';
import { ensureSippInstalled } from './install-sipp.mjs';
import { setupChoices } from './setup-prompts.mjs';

export function parseArgs(argv) {
  const [command, ...args] = argv;
  const options = { command };
  const allowed = command === 'setup' ? ['--config', '--artifact', '--update-sipp'] : command === 'dev' || command === 'demo' ? ['--project', '--continue', '--safe-mode'] : [];
  for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    if (!allowed.includes(arg)) throw new Error(`Unknown option ${arg}. Usage: npm run ${command} -- ${allowed.join(' ')}`);
    if (arg === '--continue') options.continuing = true;
    else if (arg === '--safe-mode') options.safeMode = true;
    else if (arg === '--update-sipp') options.updateSipp = true;
    else {
      const value = args[++index];
      if (!value || value.startsWith('--')) throw new Error(`${arg} requires a path`);
      options[arg.slice(2)] = path.resolve(value);
    }
  }
  return options;
}

export async function setup(location, options) {
  if (options.config && options.artifact) throw new Error('Use either --artifact or --config');
  const readline = process.stdin.isTTY && process.stdout.isTTY ? createInterface({ input: process.stdin, output: process.stdout }) : undefined;
  try { options = await setupChoices(location, options, readline ? question => readline.question(question) : undefined); }
  finally { readline?.close(); }
  await ensureDependencies();
  await ensureSippInstalled();
  await build();
  const api = await library();
  await prepareWorkspace(location);
  const previous = await exists(location.development) ? await readJson(location.development) : {};
  const supplied = options.config ?? (!previous.descriptor ? process.env.WARP_CONFIG_PATH : undefined);
  let configuration;
  let persisted;
  if (options.artifact) {
    persisted = { artifactPath: path.resolve(options.artifact) };
    configuration = await api.parseConfiguration(persisted, location.descriptor);
  }
  else if (supplied) {
    configuration = await api.readConfiguration(path.resolve(supplied));
    const value = await readJson(supplied);
    persisted = { artifactPath: configuration.artifactPath, ...(value.contextWindow === undefined ? {} : { contextWindow: value.contextWindow }), ...(value.maxTokens === undefined ? {} : { maxTokens: value.maxTokens }) };
  }
  if (configuration) {
    await writeJson(location.descriptor, persisted);
    // Stock Pi sizes compaction for very large windows; the development agent gets settings that fit this artifact.
    const settings = path.join(location.agent, 'settings.json');
    const compaction = { enabled: true, ...api.compactionSettings(configuration.model.contextWindow) };
    await writeJson(settings, { ...await readJson(settings), compaction });
    console.log(`Context: ${configuration.model.contextWindow} tokens. Pi compaction for this window: ${JSON.stringify({ compaction })}`);
  }
  await saveDevelopment(location, configuration ? location.descriptor : undefined);
  console.log(`Development environment: ${location.state}\nPlayground: ${location.project}`);
  const report = await inspectDevelopment(location);
  printReport(report);
  return report.ready ? 0 : 2;
}

export async function launch(location, options, demo) {
  if (demo) { await ensureDependencies(); await build(); await prepareWorkspace(location, { demo: true }); }
  else {
    if (!(await exists(location.development))) throw new Error('Development setup is missing. Run npm run setup.');
    await ensureDependencies();
    await ensureSippInstalled();
    await build();
  }
  let development = { project: location.project };
  let model = 'pi-warp-demo';
  let descriptor;
  if (!demo) {
    const report = await inspectDevelopment(location, { project: options.project });
    if (!report.ready) { printReport(report); return 2; }
    development = report.development;
    model = report.configuration.model.id;
    descriptor = development.descriptor;
    console.log(report.checks.find(check => check.name === 'Native adapter')?.detail);
  }
  const project = options.project ?? development.project;
  if (!(await stat(project)).isDirectory()) throw new Error(`Project is not a directory: ${project}`);
  const agent = demo ? location.demoAgent : location.agent;
  console.log(`${demo ? 'DEMO — deterministic test runtime; no model inference' : 'Warp native development'}\nMode: ${options.safeMode ? 'safe — offline, tools and discovery disabled; only the provider extension loaded' : 'standard Pi — online startup, tools, skills and resource discovery enabled'}\nModel: warp/${model}\nBackend: ${demo ? 'test-only' : 'Warp/CUDA files verified; model loads on first prompt'}\nProject: ${project}\nPi configuration: ${agent}`);
  if (demo) console.log('Try: Say hello; read message.txt; change Hello to Hi in greeting.js; write a long response.');
  if (!process.stdin.isTTY || !process.stdout.isTTY) throw new Error('Interactive Pi needs a terminal. Run this command in your terminal, or use npm run test:e2e for headless checks.');
  const mode = { safeMode: options.safeMode };
  return runNode(launchArguments(model, { ...mode, continuing: options.continuing, extension: path.join(root, demo ? 'tests/demo/extension.ts' : 'extensions/warp.ts') }), { cwd: project, env: piEnvironment(agent, descriptor, mode) });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) try {
  checkNode();
  const options = parseArgs(process.argv.slice(2));
  const location = paths(root);
  if (options.command === 'setup') process.exitCode = await setup(location, options);
  else if (options.command === 'doctor') { const report = await inspectDevelopment(location); printReport(report); process.exitCode = report.ready ? 0 : 2; }
  else if (options.command === 'dev' || options.command === 'demo') process.exitCode = await launch(location, options, options.command === 'demo');
  else throw new Error('Commands: setup [--update-sipp] [--artifact path | --config path], dev [--project path] [--continue] [--safe-mode], doctor, demo [--project path] [--continue] [--safe-mode]');
} catch (error) {
  console.error(error.message);
  process.exitCode = 2;
}
