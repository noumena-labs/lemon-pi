import { stat } from 'node:fs/promises';
import { createInterface } from 'node:readline/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkNode, paths, root, exists, readJson, writeJson, ensureDependencies, build, runNode, launchArguments, piEnvironment } from './environment.mjs';
import { prepareWorkspace, saveDevelopment, configureDevObservability } from './workspace.mjs';
import { inspectDevelopment, printReport, library } from './doctor.mjs';
import { ensureSippInstalled } from './install-sipp.mjs';
import { setupChoices } from './setup-prompts.mjs';

export function parseArgs(argv) {
  const [command, ...args] = argv;
  const options = { command };
  const allowed = command === 'setup' ? ['--artifact', '--vram', '--context', '--update-sipp'] : command === 'dev' || command === 'demo' ? ['--project', '--continue', '--safe-mode'] : [];
  for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    if (!allowed.includes(arg)) throw new Error(`Unknown option ${arg}. Usage: npm run ${command} -- ${allowed.join(' ')}`);
    if (arg === '--continue') options.continuing = true;
    else if (arg === '--safe-mode') options.safeMode = true;
    else if (arg === '--update-sipp') options.updateSipp = true;
    else if (arg === '--vram' || arg === '--context') {
      const value = Number(args[++index]);
      if (arg === '--vram' ? !(value > 0 && value <= 1) : !(Number.isSafeInteger(value) && value > 0)) throw new Error(arg === '--vram' ? '--vram requires a fraction, above 0 and at most 1, of the GPU memory the weights leave' : '--context requires a positive token count');
      options[arg.slice(2)] = value;
    }
    else {
      const value = args[++index];
      if (!value || value.startsWith('--')) throw new Error(`${arg} requires a path`);
      options[arg.slice(2)] = path.resolve(value);
    }
  }
  return options;
}

/** Default share of the GPU memory the weights leave that one session may use. */
export const defaultVramFraction = 0.75;

const gib = bytes => `${(bytes / 2 ** 30).toFixed(2)} GiB`;

/**
 * Warp's device budget on a GPU: the weights, which are always resident, plus `vramFraction` of the memory they
 * leave. The share scales with the model instead of the card: a large model is not squeezed into a fixed
 * fraction of the whole GPU, and a small one does not claim most of it.
 */
export function deviceBudget(totalBytes, weightBytes, vramFraction) {
  if (!(weightBytes < totalBytes)) throw new Error(`The artifact's weights (${gib(weightBytes)}) do not fit this GPU (${gib(totalBytes)})`);
  return weightBytes + Math.floor((totalBytes - weightBytes) * vramFraction);
}

/**
 * The context window Warp serves inside its device budget. With no window stated, Warp serves the largest one
 * whose session fits the device budget beside the weights, and reports it; the weights are loaded to ask.
 */
export async function fitContext(artifactPath, vramFraction) {
  process.env.SIPP_NODE_BACKEND = 'cuda';
  const imported = await import('@sipphq/sipp-server');
  const sipp = imported.default ?? imported;
  const gpu = JSON.parse(sipp.backendObservabilityJson(true)).devices.find(device => device.type === 'GPU');
  if (!gpu) throw new Error('Sipp reports no GPU');
  const { weightBytes } = await (await library()).readUmaMetadata(artifactPath);
  const totalBytes = gpu.memoryTotalBytes, deviceBytes = deviceBudget(totalBytes, weightBytes, vramFraction);
  const client = new sipp.SippClient();
  try {
    const endpoint = await client.add('pi-warp-fit', sipp.Endpoint.local(await client.models.add([artifactPath]), { runtime: { warp: { device_memory_bytes: deviceBytes } } }));
    const { contextWindow } = await client.prepareChat({ endpoint, messages: [{ role: 'user', content: 'fit' }], options: { maxTokens: 1 } });
    return { gpu: gpu.description, totalBytes, weightBytes, deviceBytes, contextWindow };
  } finally { await client.remove('pi-warp-fit').catch(() => {}); }
}

/**
 * The configuration setup persists. A stated window is kept as written; a fitted one is refitted on
 * every setup, because the artifact, the GPU or Warp may have changed since.
 */
export async function resolveWindow(previous, options, fit = fitContext) {
  if (options.vram !== undefined && options.context !== undefined) throw new Error('Use either --vram or --context');
  const artifactPath = options.artifact ? path.resolve(options.artifact) : previous.artifactPath;
  if (!artifactPath) return undefined;
  const maxTokens = previous.maxTokens === undefined ? {} : { maxTokens: previous.maxTokens };
  const stated = options.context ?? (options.vram === undefined && previous.vramFraction === undefined ? previous.contextWindow : undefined);
  if (stated !== undefined) return { artifactPath, contextWindow: stated, ...maxTokens };
  const vramFraction = options.vram ?? previous.vramFraction ?? defaultVramFraction;
  const fitted = await fit(artifactPath, vramFraction);
  console.log(`${fitted.gpu}: ${gib(fitted.totalBytes)}; Warp may use the ${gib(fitted.weightBytes)} of weights + ${Math.round(vramFraction * 100)}% of the ${gib(fitted.totalBytes - fitted.weightBytes)} they leave = ${gib(fitted.deviceBytes)} (npm run setup -- --vram <fraction> changes this)\nLargest context window that fits: ${fitted.contextWindow} tokens`);
  return { artifactPath, vramFraction, contextWindow: fitted.contextWindow, ...maxTokens };
}

export async function setup(location, options, fit = fitContext) {
  const readline = process.stdin.isTTY && process.stdout.isTTY ? createInterface({ input: process.stdin, output: process.stdout }) : undefined;
  try { options = await setupChoices(location, options, readline ? question => readline.question(question) : undefined); }
  finally { readline?.close(); }
  await ensureDependencies();
  await ensureSippInstalled();
  await build();
  const api = await library();
  await prepareWorkspace(location);
  const persisted = await resolveWindow(await exists(location.descriptor) ? await readJson(location.descriptor) : {}, options, fit);
  if (persisted) {
    const configuration = await api.parseConfiguration(persisted, location.descriptor);
    await writeJson(location.descriptor, { ...persisted, artifactIdentity: configuration.metadata.artifactIdentity });
    // Stock Pi sizes compaction for very large windows; the development agent gets settings that fit this one.
    const settings = path.join(location.agent, 'settings.json');
    const compaction = { enabled: true, ...api.compactionSettings(configuration.model.contextWindow, configuration.model.maxTokens) };
    await writeJson(settings, { ...await readJson(settings), compaction });
    console.log(`Context: ${configuration.model.contextWindow} tokens, up to ${configuration.model.maxTokens} per response. Pi compaction for this window: ${JSON.stringify({ compaction })}`);
  }
  await saveDevelopment(location);
  console.log(`Development environment: ${location.state}\nPlayground: ${location.project}`);
  const report = await inspectDevelopment(location);
  printReport(report);
  return report.ready ? 0 : 2;
}

export async function launch(location, options, demo) {
  const step = async (label, action) => {
    const started = Date.now();
    console.log(`${label}...`);
    const timer = setInterval(() => console.log(`${label} — still working (${Math.round((Date.now() - started) / 1000)}s)`), 10000);
    try {
      const result = await action();
      console.log(`${label} done (${((Date.now() - started) / 1000).toFixed(1)}s).`);
      return result;
    } finally { clearInterval(timer); }
  };
  if (demo) {
    await step('Checking dependencies', ensureDependencies);
    await step('Building development files', build);
    await step('Preparing demo workspace', () => prepareWorkspace(location, { demo: true }));
  }
  else {
    if (!(await exists(location.development))) throw new Error('Development setup is missing. Run npm run setup.');
    await step('Checking dependencies', ensureDependencies);
    await step('Verifying local Sipp installation', ensureSippInstalled);
    await step('Building development files', build);
    if (!options.safeMode) await step('Configuring shared dev observability', () => configureDevObservability(location));
  }
  let development = { project: location.project };
  let model = 'pi-warp-demo';
  if (!demo) {
    const report = await step('Checking model configuration and Pi registration', () => inspectDevelopment(location, { project: options.project }));
    if (!report.ready) { printReport(report); return 2; }
    development = report.development;
    model = report.configuration.model.id;
    console.log(report.checks.find(check => check.name === 'Native adapter')?.detail);
  }
  const project = options.project ?? development.project;
  if (!(await stat(project)).isDirectory()) throw new Error(`Project is not a directory: ${project}`);
  const agent = demo ? location.demoAgent : location.agent;
  console.log(`${demo ? 'DEMO — deterministic test runtime; no model inference' : 'Warp native development'}\nMode: ${options.safeMode ? 'safe — offline, tools and discovery disabled; only the provider extension loaded' : 'standard Pi — online startup, tools, skills and resource discovery enabled'}\nModel: warp/${model}\nBackend: ${demo ? 'test-only' : 'Warp/CUDA files verified; model loads on first prompt'}\nProject: ${project}\nPi configuration: ${agent}`);
  if (demo) console.log('Try: Say hello; read message.txt; change Hello to Hi in greeting.js; write a long response.');
  if (!process.stdin.isTTY || !process.stdout.isTTY) throw new Error('Interactive Pi needs a terminal. Run this command in your terminal, or use npm run test:e2e for headless checks.');
  const mode = { safeMode: options.safeMode };
  console.log('Starting interactive Pi...');
  if (!demo && !options.safeMode) console.log('Pi installs missing dev extensions on first launch (network access required).');
  return runNode(launchArguments(model, { ...mode, continuing: options.continuing, extension: path.join(root, demo ? 'tests/demo/extension.ts' : 'extensions/warp.ts') }), { cwd: project, env: piEnvironment(agent, mode) });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) try {
  checkNode();
  const options = parseArgs(process.argv.slice(2));
  const location = paths(root);
  if (options.command === 'setup') process.exitCode = await setup(location, options);
  else if (options.command === 'doctor') { const report = await inspectDevelopment(location); printReport(report); process.exitCode = report.ready ? 0 : 2; }
  else if (options.command === 'dev' || options.command === 'demo') process.exitCode = await launch(location, options, options.command === 'demo');
  else throw new Error('Commands: setup [--update-sipp] [--artifact path] [--vram fraction | --context tokens], dev [--project path] [--continue] [--safe-mode], doctor, demo [--project path] [--continue] [--safe-mode]');
} catch (error) {
  console.error(error.message);
  process.exitCode = 2;
}
