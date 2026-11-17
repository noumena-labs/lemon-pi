// Development entry point: `npm run setup`, `npm run dev` and `npm run doctor`.
import { mkdtemp, rm, stat } from 'node:fs/promises';
import { createInterface } from 'node:readline/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkNode, paths, root, exists, readJson, writeJson, absoluteArtifactPaths, ensureDependencies, dependenciesPresent, build, library, runNode, launchArguments, piEnvironment } from './lib/env.mjs';
import { ensureSippInstalled } from './lib/sipp-install.mjs';
import { PiRpc } from './lib/pi-rpc.mjs';
import { sippSource, vendorSipp } from './vendor-sipp.mjs';

export function parseArgs(argv) {
  const [command, ...args] = argv;
  const options = { command };
  const allowed = command === 'setup' ? ['--artifact', '--vram', '--context', '--refit', '--update-sipp']
    : command === 'dev' ? ['--project', '--continue', '--safe-mode', '--model'] : [];
  for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    if (!allowed.includes(arg)) throw new Error(`Unknown option ${arg}. Usage: npm run ${command} -- ${allowed.join(' ')}`);
    if (arg === '--continue') options.continuing = true;
    else if (arg === '--safe-mode') options.safeMode = true;
    else if (arg === '--update-sipp') options.updateSipp = true;
    else if (arg === '--refit') options.refit = true;
    else if (arg === '--vram' || arg === '--context') {
      const value = Number(args[++index]);
      if (arg === '--vram' ? !(value > 0 && value <= 1) : !(Number.isSafeInteger(value) && value > 0)) throw new Error(arg === '--vram' ? '--vram requires a fraction, above 0 and at most 1, of the GPU memory the weights leave' : '--context requires a positive token count');
      options[arg.slice(2)] = value;
    }
    else {
      const value = args[++index];
      if (!value || value.startsWith('--')) throw new Error(`${arg} requires a path`);
      options[arg.slice(2)] = arg === '--model' ? value : path.resolve(value);
    }
  }
  if (options.vram !== undefined && options.context !== undefined) throw new Error('Use either --vram or --context');
  return options;
}

export async function confirm(question, ask) {
  while (true) {
    const answer = (await ask(`${question} [y/N]: `)).trim().toLowerCase();
    if (['', 'n', 'no'].includes(answer)) return false;
    if (['y', 'yes'].includes(answer)) return true;
    console.log('Please answer Yes or No.');
  }
}

/** Interactive setup questions. Runs before dependency installation so npm sees newly imported local packages. */
export async function setupChoices(location, options, ask, importSipp = vendorSipp) {
  const selected = { ...options };
  const source = path.join(sippSource, '.build/artifacts/npm');
  const update = options.updateSipp || (ask && await confirm(`Pull the latest staged Sipp build from ${source} into this repository?`, ask));
  if (update) {
    await importSipp({ stage: false });
    if (!options.refit) console.log('A new Sipp may budget GPU memory differently; npm run setup -- --refit refits fitted windows at their next load.');
  }
  else if (!ask) console.log('Keeping vendored Sipp. Use --update-sipp to import the latest staged local build.');
  if (!ask || options.artifact) return selected;
  let hasLibrary = false;
  if (await exists(location.descriptor)) {
    try {
      const config = await readJson(location.descriptor);
      if (Array.isArray(config.models)) {
        hasLibrary = config.models.length > 0;
        console.log('Model library: ' + config.models.map(entry => entry.id ?? entry.artifactPath).join(', '));
      }
    } catch (error) { console.log(`Cannot read existing UMA configuration: ${error.message}`); }
  }
  if (hasLibrary && !await confirm('Add or reconfigure a UMA in the library?', ask)) return selected;
  const answer = (await ask('Local CUDA or Metal UMA path (blank keeps current configuration): ')).trim();
  const artifact = answer.replace(/^"(.*)"$/, '$1');
  if (artifact) selected.artifact = path.resolve(artifact);
  return selected;
}

/** Registers this checkout as a Pi Package in the development agent directory. */
export async function registerPackage(location, packageRoot = root) {
  const settingsPath = path.join(location.agent, 'settings.json');
  const settings = await exists(settingsPath) ? await readJson(settingsPath) : {};
  const packages = settings.packages ?? [];
  if (!Array.isArray(packages)) throw new Error(`${settingsPath}: packages must be an array`);
  if (!packages.some(entry => (typeof entry === 'string' ? entry : entry.source) === packageRoot)) packages.push(packageRoot);
  await writeJson(settingsPath, { ...settings, packages });
  await configureDevObservability(location);
}

/** Shared dev defaults only; downloaded packages and personal state remain local. Retired defaults are dropped. */
export async function configureDevObservability(location) {
  const defaults = await readJson(new URL('./dev-observability.json', import.meta.url));
  const settingsPath = path.join(location.agent, 'settings.json');
  const settings = await exists(settingsPath) ? await readJson(settingsPath) : {};
  const packages = settings.packages ?? [];
  if (!Array.isArray(packages)) throw new Error(`${settingsPath}: packages must be an array`);
  const identity = source => source.replace(/@[^@/]+$/, '');
  const managed = new Set(defaults.packages.map(identity));
  const otherPackages = packages.filter(entry => !managed.has(identity(typeof entry === 'string' ? entry : entry.source)));
  const next = { ...settings, packages: [...otherPackages, ...defaults.packages], hideThinkingBlock: settings.hideThinkingBlock ?? defaults.hideThinkingBlock };
  if (JSON.stringify(settings) !== JSON.stringify(next)) await writeJson(settingsPath, next);
}

/**
 * Adds `--artifact`, applies `--vram`/`--context` to every model, or with `--refit` drops every fitted window so
 * the next load fits it again; a stated window is kept as written. Nothing loads here: a fitted window is
 * measured by Pi's first load of the model. Returns the number of models that could not be updated.
 */
export async function configureModels(location, options) {
  const api = await library();
  const service = new api.WarpCatalogService(location.descriptor, await api.readCatalog(location.descriptor), {
    maintenance: async action => { await api.assertNoActivePi(location.agent); return action(); } });
  const changes = { ...(options.context === undefined ? {} : { context: options.context }), ...(options.vram === undefined ? {} : { vram: options.vram }) };
  const report = entry => {
    const configuration = service.catalog.configurations.find(config => config.model.id === entry.id);
    if (configuration) console.log(`${configuration.model.id}: ${configuration.pendingFit ? 'context window fitted to the GPU at its first load' : `${configuration.model.contextWindow} context tokens`}`);
  };
  let failures = 0;
  if (options.artifact) report(await service.add(options.artifact, process.cwd(), changes));
  else for (const [index, entry] of service.catalog.document.models.entries()) {
    try {
      const id = service.idAt(index);
      if (Object.keys(changes).length) report(await service.configure(id, changes));
      else if (options.refit && entry.vramFraction !== undefined) report(await service.refit(id));
    } catch (error) {
      failures++;
      console.warn(`Keeping ${entry.id ?? entry.artifactPath} unchanged: ${error.message}`);
    }
  }
  const saved = service.catalog;
  if (saved.configurations.length) {
    const settingsPath = path.join(location.agent, 'settings.json');
    const settings = await exists(settingsPath) ? await readJson(settingsPath) : {};
    const next = { ...settings };
    if (!next.defaultModel && !next.defaultProvider) Object.assign(next, { defaultProvider: 'warp', defaultModel: saved.configurations[0].model.id });
    if (next.compaction === undefined) {
      const smallest = saved.configurations.reduce((left, right) => left.model.contextWindow <= right.model.contextWindow ? left : right);
      next.compaction = { enabled: true, ...api.compactionSettings(smallest.model.contextWindow) };
    }
    if (JSON.stringify(next) !== JSON.stringify(settings)) await writeJson(settingsPath, next);
  }
  // Each model's own compaction limits, which Pi prefers to the shared ones above.
  await api.syncCompactionSettings(location.agent, saved.configurations.map(config => config.model));
  return failures;
}

export async function setup(location, options) {
  const readline = process.stdin.isTTY && process.stdout.isTTY ? createInterface({ input: process.stdin, output: process.stdout }) : undefined;
  try { options = await setupChoices(location, options, readline ? question => readline.question(question) : undefined); }
  finally { readline?.close(); }
  await ensureDependencies();
  await ensureSippInstalled();
  await build();
  await registerPackage(location);
  const failures = await configureModels(location, options);
  console.log(`Development environment: ${location.state}`);
  const inspection = await inspectDevelopment(location, { probe: false });
  printReport(inspection);
  if (inspection.ready) console.log('npm run doctor also checks that stock Pi loads the package.');
  return inspection.ready && failures === 0 ? 0 : 2;
}

/** Starts stock Pi on a disposable copy of the agent settings to prove the package registers; runs no inference. */
export async function probeRegistration(agent, model, project) {
  const tempRoot = await mkdtemp(path.join(tmpdir(), 'pi-warp-probe-'));
  let rpc;
  try {
    // Pi may write caches at startup. Probe a copy, leaving persistent settings and sessions untouched.
    await writeJson(path.join(tempRoot, 'settings.json'), await readJson(path.join(agent, 'settings.json')));
    const descriptor = path.join(agent, 'extensions', 'warp.json');
    await writeJson(path.join(tempRoot, 'extensions', 'warp.json'), absoluteArtifactPaths(await readJson(descriptor), descriptor));
    // Windows may delay Pi's first startup immediately after replacing the vendored package.
    rpc = new PiRpc([...launchArguments(model, { rpc: true, noTools: true, offline: true }), '--no-approve'], { cwd: project, env: piEnvironment(tempRoot, { offline: true }) }, 120000);
    const state = await rpc.command('get_state');
    if (state.model?.provider !== 'warp' || state.model?.id !== model) throw new Error('Pi did not select the requested Warp model');
    const commands = await rpc.command('get_commands');
    if (!commands.commands?.some(command => command.name === 'warp' && command.source === 'extension')) throw new Error('Pi did not register /warp');
    return `Stock Pi loaded the package, selected warp/${model}, and registered /warp.`;
  } finally {
    await rpc?.close();
    if (path.dirname(tempRoot) !== path.resolve(tmpdir()) || !path.basename(tempRoot).startsWith('pi-warp-probe-')) throw new Error('Invalid temporary probe path');
    await rm(tempRoot, { recursive: true, force: true });
  }
}

/** Static checks; `probe` also starts stock Pi (no model load) to prove the package registers. */
export async function inspectDevelopment(location, { project = location.root, probe = true } = {}) {
  const checks = [];
  if (!(await dependenciesPresent())) return { ready: false, checks: [{ name: 'Dependencies', ok: false, detail: 'Run npm run setup to install locked dependencies.' }] };
  const pi = await readJson(path.join(root, 'node_modules/@earendil-works/pi-coding-agent/package.json'));
  checks.push({ name: 'Pi', ok: true, detail: `Local version ${pi.version}` });
  if (!(await exists(path.join(root, 'dist/src/runtime/readiness.js')))) return { ready: false, checks: [...checks, { name: 'Build', ok: false, detail: 'Run npm run setup to build the development tools.' }] };
  const api = await library();
  let configuration, catalog;
  try {
    catalog = await api.readCatalog(location.descriptor);
    for (const entry of catalog.configurations) checks.push({ name: 'Model ' + entry.model.id, ok: true, detail: `${entry.model.name}: ${entry.pendingFit ? 'window fitted at the first load' : `${entry.model.contextWindow} tokens`}; ${entry.artifactPath}` });
    for (const error of catalog.errors) checks.push({ name: 'Unavailable model ' + error.id, ok: true, warning: true, detail: error.message });
    configuration = catalog.configurations[0];
    if (!configuration) throw new Error(catalog.errors.map(error => error.message).join('; ') || 'No configured models; use /warp models add <file.uma> or npm run setup -- --artifact <path>');
    checks.push({ name: 'Configuration', ok: true, detail: `${location.descriptor}: ${configuration.pendingFit ? 'window fitted at the first load' : `${configuration.model.contextWindow} tokens`}${configuration.vramFraction === undefined ? '' : `, fitted to the weights + ${Math.round(configuration.vramFraction * 100)}% of the GPU memory they leave`}` });
    const smallest = catalog.configurations.reduce((left, right) => left.model.contextWindow <= right.model.contextWindow ? left : right);
    const piSettings = await readJson(path.join(location.agent, 'settings.json'));
    const reserve = piSettings.compaction?.reserveTokens ?? 16384, recent = piSettings.compaction?.keepRecentTokens ?? 20000;
    if (piSettings.compaction?.enabled !== false && (reserve >= smallest.model.contextWindow || recent > smallest.model.contextWindow - reserve)) {
      checks.push({ name: 'Pi compaction', ok: true, warning: true,
        detail: `Current reserve/retained history (${reserve}/${recent}) leave too little room for ${smallest.model.id} (${smallest.model.contextWindow}). Adjust Pi settings.json for the smallest model.` });
    }
  } catch (error) {
    const message = error.message;
    checks.push({ name: 'Configuration', ok: false, detail: /run npm run setup/i.test(message) ? message : `${message} Run npm run setup -- --artifact <local.uma>.` });
  }
  if (probe) try {
    if (!configuration) throw new Error('Configure a model before checking discovery.');
    checks.push({ name: 'Pi Package', ok: true, detail: await probeRegistration(location.agent, configuration.model.id, project) });
  } catch (error) { checks.push({ name: 'Pi Package', ok: false, detail: error.message }); }
  checks.push(...(await api.inspectNativeReadiness(configuration)).checks);
  return { ready: checks.every(check => check.ok), checks, configuration, catalog };
}

export function printReport(report) {
  for (const check of report.checks) console.log(`${check.warning ? 'WARN' : check.ok ? 'OK' : 'BLOCKED'} ${check.name}: ${check.detail}`);
  console.log(report.ready ? '\nReady: run npm run dev' : '\nNative development is blocked; fix the items above, then run npm run setup.');
}

/**
 * Opens interactive stock Pi. Pi loads the extension from TypeScript source, so no build runs here; catalog
 * problems surface in Pi at session start. `npm run doctor` runs the full registration probe.
 */
export async function launch(location, options) {
  if (!(await exists(path.join(location.agent, 'settings.json')))) throw new Error('Development setup is missing. Run npm run setup.');
  await ensureDependencies();
  await ensureSippInstalled();
  if (!options.safeMode) await configureDevObservability(location);
  const project = options.project ?? location.root;
  if (!(await stat(project)).isDirectory()) throw new Error(`Project is not a directory: ${project}`);
  console.log(`Warp native development\nMode: ${options.safeMode ? 'safe — offline, tools and discovery disabled; only the provider extension loaded' : 'standard Pi — online startup, tools, skills and resource discovery enabled'}\nModel: ${options.model ? 'warp/' + options.model : 'Pi saved default / resumed session'}\nProject: ${project}\nPi configuration: ${location.agent}`);
  if (!process.stdin.isTTY || !process.stdout.isTTY) throw new Error('Interactive Pi needs a terminal. Run this command in your terminal.');
  const mode = { safeMode: options.safeMode };
  if (!options.safeMode) console.log('Pi installs missing dev extensions on first launch (network access required).');
  return runNode(launchArguments(options.model, { ...mode, continuing: options.continuing }), { cwd: project, env: piEnvironment(location.agent, mode) });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) try {
  checkNode();
  const options = parseArgs(process.argv.slice(2));
  const location = paths(root);
  if (options.command === 'setup') process.exitCode = await setup(location, options);
  else if (options.command === 'doctor') { const report = await inspectDevelopment(location); printReport(report); process.exitCode = report.ready ? 0 : 2; }
  else if (options.command === 'dev') process.exitCode = await launch(location, options);
  else throw new Error('Commands: setup [--update-sipp] [--artifact path] [--vram fraction | --context tokens] [--refit], dev [--project path] [--model id] [--continue] [--safe-mode], doctor');
} catch (error) {
  console.error(error.message);
  process.exitCode = 2;
}
