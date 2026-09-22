import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { exists, readJson, writeJson, root, dependenciesPresent, launchArguments, piEnvironment } from './environment.mjs';
import { PiRpc } from './pi-rpc.mjs';
import { resolveDevelopmentProject } from './workspace.mjs';

export async function library() {
  const models = await import(pathToFileURL(path.join(root, 'dist/src/provider/models.js')).href);
  const readiness = await import(pathToFileURL(path.join(root, 'dist/src/runtime/readiness.js')).href);
  const uma = await import(pathToFileURL(path.join(root, 'dist/src/runtime/uma.js')).href);
  return { ...models, ...readiness, ...uma };
}

export async function probeRegistration(agent, model, project) {
  const tempRoot = await mkdtemp(path.join(tmpdir(), 'pi-warp-probe-'));
  let rpc;
  try {
    // Pi may write caches at startup. Probe a copy, leaving persistent settings and sessions untouched.
    for (const file of ['settings.json', 'extensions/warp.json']) await writeJson(path.join(tempRoot, file), await readJson(path.join(agent, file)));
    rpc = new PiRpc([...launchArguments(model, { rpc: true, noTools: true, offline: true }), '--no-approve'], { cwd: project, env: piEnvironment(tempRoot, { offline: true }) });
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
  try {
    development = await readJson(location.development);
    development.project = resolveDevelopmentProject(location, development.project);
    if (typeof development.project !== 'string' || !path.isAbsolute(development.project)) throw new Error('The development project path must be absolute.');
    configuration = await api.readConfiguration(location.descriptor);
    checks.push({ name: 'Configuration', ok: true, detail: `${location.descriptor}: ${configuration.model.contextWindow} tokens${configuration.vramFraction === undefined ? '' : `, fitted to the weights + ${Math.round(configuration.vramFraction * 100)}% of the GPU memory they leave`}` });
  } catch (error) { checks.push({ name: 'Configuration', ok: false, detail: `${error.message} Run npm run setup -- --artifact <local.uma>.` }); }
  try {
    if (!configuration) throw new Error('Configure a model before checking discovery.');
    const detail = await probeRegistration(location.agent, configuration.model.id, project ?? development.project);
    checks.push({ name: 'Pi Package', ok: true, detail });
  } catch (error) { checks.push({ name: 'Pi Package', ok: false, detail: error.message }); }
  checks.push(...(await api.inspectNativeReadiness(configuration)).checks);
  return { ready: checks.every(check => check.ok), checks, development, configuration };
}

export function printReport(report) {
  for (const check of report.checks) console.log(`${check.ok ? 'OK' : 'BLOCKED'} ${check.name}: ${check.detail}`);
  console.log(report.ready ? '\nReady: run npm run dev' : '\nNative development is blocked. npm run demo opens the explicit deterministic demo.');
}
