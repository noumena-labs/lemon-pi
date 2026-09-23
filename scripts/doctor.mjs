import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { exists, readJson, writeJson, absoluteArtifactPaths, root, dependenciesPresent, launchArguments, piEnvironment } from './environment.mjs';
import { PiRpc } from './pi-rpc.mjs';
import { resolveDevelopmentProject } from './workspace.mjs';

export async function library() {
  const models = await import(pathToFileURL(path.join(root, 'dist/src/provider/models.js')).href);
  const readiness = await import(pathToFileURL(path.join(root, 'dist/src/runtime/readiness.js')).href);
  const catalog = await import(pathToFileURL(path.join(root, 'dist/src/provider/catalog.js')).href);
  const fitting = await import(pathToFileURL(path.join(root, 'dist/src/runtime/fitting.js')).href);
  const uma = await import(pathToFileURL(path.join(root, 'dist/src/runtime/uma.js')).href);
  return { ...models, ...readiness, ...uma, ...catalog, ...fitting };
}

export async function probeRegistration(agent, model, project) {
  const tempRoot = await mkdtemp(path.join(tmpdir(), 'pi-warp-probe-'));
  let rpc;
  try {
    // Pi may write caches at startup. Probe a copy, leaving persistent settings and sessions untouched.
    await writeJson(path.join(tempRoot, 'settings.json'), await readJson(path.join(agent, 'settings.json')));
    const descriptor = path.join(agent, 'extensions', 'warp.json');
    await writeJson(path.join(tempRoot, 'extensions', 'warp.json'), absoluteArtifactPaths(await readJson(descriptor), descriptor));
    // Windows may delay Pi's first startup immediately after replacing the vendored package.
    // This probe does not run inference; allow package discovery to finish before failing setup.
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

export async function inspectDevelopment(location, { project } = {}) {
  const checks = [];
  if (!(await dependenciesPresent())) return { ready: false, checks: [{ name: 'Dependencies', ok: false, detail: 'Run npm run setup to install locked dependencies.' }] };
  const pi = await readJson(path.join(root, 'node_modules/@earendil-works/pi-coding-agent/package.json'));
  checks.push({ name: 'Pi', ok: true, detail: `Local version ${pi.version}` });
  if (!(await exists(path.join(root, 'dist/src/runtime/readiness.js')))) return { ready: false, checks: [...checks, { name: 'Build', ok: false, detail: 'Run npm run setup to build the development tools.' }] };
  const api = await library();
  let development;
  let configuration;
  let catalog;
  try {
    development = await readJson(location.development);
    development.project = resolveDevelopmentProject(location, development.project);
    if (typeof development.project !== 'string' || !path.isAbsolute(development.project)) throw new Error('The development project path must be absolute.');
    catalog = await api.readCatalog(location.descriptor);
    for (const entry of catalog.configurations) checks.push({ name: 'Model ' + entry.model.id, ok: true, detail: entry.model.name + ': ' + entry.model.contextWindow + ' tokens; ' + entry.artifactPath });
    for (const error of catalog.errors) checks.push({ name: 'Unavailable model ' + error.id, ok: true, warning: true, detail: error.message });
    configuration = catalog.configurations[0];
    if (!configuration) throw new Error(catalog.errors.map(error => error.message).join('; ') || 'No configured models; use /warp add or npm run setup -- --artifact <path>');
    checks.push({ name: 'Configuration', ok: true, detail: `${location.descriptor}: ${configuration.model.contextWindow} tokens${configuration.vramFraction === undefined ? '' : `, fitted to the weights + ${Math.round(configuration.vramFraction * 100)}% of the GPU memory they leave`}` });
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
  try {
    if (!configuration) throw new Error('Configure a model before checking discovery.');
    const detail = await probeRegistration(location.agent, configuration.model.id, project ?? development.project);
    checks.push({ name: 'Pi Package', ok: true, detail });
  } catch (error) { checks.push({ name: 'Pi Package', ok: false, detail: error.message }); }
  checks.push(...(await api.inspectNativeReadiness(configuration)).checks);
  return { ready: checks.every(check => check.ok), checks, development, configuration, catalog };
}

export function printReport(report) {
  for (const check of report.checks) console.log(`${check.warning ? 'WARN' : check.ok ? 'OK' : 'BLOCKED'} ${check.name}: ${check.detail}`);
  console.log(report.ready ? '\nReady: run npm run dev' : '\nNative development is blocked. npm run demo opens the explicit deterministic demo.');
}
