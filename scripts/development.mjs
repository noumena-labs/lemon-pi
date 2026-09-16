import { stat } from 'node:fs/promises';
import { createInterface } from 'node:readline/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkNode, paths, root, exists, readJson, writeJson, ensureDependencies, build, runNode, launchArguments, piEnvironment } from './environment.mjs';
import { prepareWorkspace, saveDevelopment } from './workspace.mjs';
import { inspectDevelopment, printReport, library } from './doctor.mjs';
import { ensureSippInstalled } from './install-sipp.mjs';

export function parseArgs(argv) {
  const [command, ...args] = argv;
  const options = { command };
  const allowed = command === 'setup' ? ['--config', '--artifact'] : command === 'dev' || command === 'demo' ? ['--project', '--continue'] : [];
  for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    if (!allowed.includes(arg)) throw new Error(`Unknown option ${arg}. Usage: npm run ${command} -- ${allowed.join(' ')}`);
    if (arg === '--continue') options.continuing = true;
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
  else if (!(await exists(previous.descriptor ?? location.descriptor)) && process.stdin.isTTY && process.stdout.isTTY) {
    const readline = createInterface({ input: process.stdin, output: process.stdout });
    try {
      console.log('Select a local CUDA UMA. Model identity and limits are read from its metadata.');
      const artifactPath = (await readline.question('Local Warp artifact path: ')).trim();
      if (artifactPath) {
        persisted = { artifactPath: path.resolve(artifactPath) };
        configuration = await api.parseConfiguration(persisted, location.descriptor);
      }
    } finally { readline.close(); }
  }
  if (configuration) await writeJson(location.descriptor, persisted);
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
  }
  const project = options.project ?? development.project;
  if (!(await stat(project)).isDirectory()) throw new Error(`Project is not a directory: ${project}`);
  const agent = demo ? location.demoAgent : location.agent;
  console.log(`${demo ? 'DEMO — deterministic test runtime; no model inference' : 'Warp native development — chat only; tools disabled'}\nModel: warp/${model}\nBackend: ${demo ? 'test-only' : 'Warp/CUDA files verified; model loads on first prompt'}\nProject: ${project}\nPi configuration: ${agent}`);
  if (demo) console.log('Try: Say hello; read message.txt; change Hello to Hi in greeting.js; write a long response.');
  if (!process.stdin.isTTY || !process.stdout.isTTY) throw new Error('Interactive Pi needs a terminal. Run this command in your terminal, or use npm run test:e2e for headless checks.');
  return runNode(launchArguments(model, { continuing: options.continuing, noTools: !demo }), { cwd: project, env: piEnvironment(agent, descriptor) });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) try {
  checkNode();
  const options = parseArgs(process.argv.slice(2));
  const location = paths(root);
  if (options.command === 'setup') process.exitCode = await setup(location, options);
  else if (options.command === 'doctor') { const report = await inspectDevelopment(location); printReport(report); process.exitCode = report.ready ? 0 : 2; }
  else if (options.command === 'dev' || options.command === 'demo') process.exitCode = await launch(location, options, options.command === 'demo');
  else throw new Error('Commands: setup [--config path], dev [--project path] [--continue], doctor, demo [--project path] [--continue]');
} catch (error) {
  console.error(error.message);
  process.exitCode = 2;
}
