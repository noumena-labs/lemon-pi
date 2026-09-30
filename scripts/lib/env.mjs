import { access, readFile, mkdir, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

export const root = fileURLToPath(new URL('../../', import.meta.url));
/** Development state lives under the ignored `.pi-warp/`; Pi's agent directory holds the Warp catalog. */
export const paths = (base = root) => ({
  root: base, state: path.join(base, '.pi-warp'), agent: path.join(base, '.pi-warp/agent'),
  descriptor: path.join(base, '.pi-warp/agent/extensions/warp.json'),
});
export const piCli = path.join(root, 'node_modules/@earendil-works/pi-coding-agent/dist/cli.js');
const compiler = path.join(root, 'node_modules/typescript/bin/tsc');

export async function exists(filename) { try { await access(filename); return true; } catch { return false; } }
export async function readJson(filename) { return JSON.parse(await readFile(filename, 'utf8')); }
export async function writeJson(filename, value) {
  await mkdir(path.dirname(filename), { recursive: true });
  await writeFile(filename, `${JSON.stringify(value, null, 2)}\n`);
}
/** Keep source-relative UMA paths valid when a diagnostic copies config to an isolated agent. */
export function absoluteArtifactPaths(value, descriptor) {
  const absolute = entry => entry && typeof entry.artifactPath === 'string'
    ? { ...entry, artifactPath: path.resolve(path.dirname(descriptor), entry.artifactPath) } : entry;
  return Array.isArray(value?.models) ? { ...value, models: value.models.map(absolute) } : absolute(value);
}
/** The built plugin modules scripts share with Pi; `npm run build` refreshes them. */
export async function library() {
  const load = file => import(pathToFileURL(path.join(root, 'dist/src', file)).href);
  const modules = await Promise.all(['provider/models.js', 'provider/catalog.js', 'provider/commands.js', 'runtime/readiness.js',
    'runtime/fitting.js', 'runtime/uma.js', 'runtime/live-process.js', 'provider/compaction-settings.js'].map(load));
  return Object.assign({}, ...modules);
}
export function checkNode(version = process.versions.node) {
  const [major, minor] = version.split('.').map(Number);
  if (major < 22 || (major === 22 && minor < 19)) throw new Error('Node >=22.19.0 is required.');
}
export async function dependenciesPresent(base = root) {
  const entrypoints = ['@earendil-works/pi-coding-agent/dist/cli.js', 'typescript/bin/tsc', 'vitest/vitest.mjs'];
  if (!(await Promise.all(entrypoints.map(file => exists(path.join(base, 'node_modules', file))))).every(Boolean)) return false;
  const manifest = await readJson(path.join(base, 'package.json'));
  const names = [...Object.keys(manifest.devDependencies), ...Object.keys(manifest.dependencies ?? {}).filter(name => !name.startsWith('@sipphq/'))];
  return (await Promise.all(names.map(name => exists(path.join(base, 'node_modules', name, 'package.json'))))).every(Boolean);
}
export function runNode(args, options = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, args, { cwd: root, stdio: 'inherit', ...options });
    const stop = () => { child.kill(); };
    const cleanup = () => { process.off('SIGINT', stop); process.off('SIGTERM', stop); };
    process.once('SIGINT', stop);
    process.once('SIGTERM', stop);
    child.once('error', error => { cleanup(); reject(error); });
    child.once('exit', (code, signal) => { cleanup(); resolve(code ?? (signal ? 1 : 0)); });
  });
}
/** npm's CLI script beside this Node, so it runs under the same Node on every platform; undefined when none is found. */
export function npmCli() {
  return [process.env.npm_execpath,
    path.join(path.dirname(process.execPath), 'node_modules/npm/bin/npm-cli.js'),
    path.resolve(path.dirname(process.execPath), '../lib/node_modules/npm/bin/npm-cli.js')]
    .find(candidate => candidate && /npm-cli\.js$/.test(candidate) && existsSync(candidate));
}
export async function ensureDependencies() {
  checkNode();
  if (await dependenciesPresent()) return;
  console.log('Installing locked dependencies, including repository-vendored Sipp copies.');
  const npm = npmCli();
  if (!npm) throw new Error('Run npm ci --legacy-peer-deps, then npm run setup.');
  if (await runNode([npm, 'ci', '--legacy-peer-deps', '--no-audit', '--no-fund']) !== 0) throw new Error('Dependency installation failed.');
}
export async function build() {
  if (!(await dependenciesPresent())) throw new Error('Development dependencies are missing. Run npm run setup.');
  if (await runNode([compiler, '-p', 'tsconfig.build.json']) !== 0) throw new Error('Build failed.');
}

/** The Warp extension reads its configuration from `<agent>/extensions/warp.json`. */
export function piEnvironment(agent, { safeMode = false, offline = false } = {}) {
  const env = { ...process.env, PI_CODING_AGENT_DIR: agent };
  delete env.PI_OFFLINE;
  if (safeMode || offline) { env.PI_OFFLINE = '1'; env.PI_TELEMETRY = '0'; }
  delete env.PI_CODING_AGENT_SESSION_DIR;
  delete env.PI_PACKAGE_DIR;
  return env;
}

export function launchArguments(model, { continuing = false, rpc = false, noTools = false, safeMode = false, offline = false, extension = path.join(root, 'extensions/warp.ts') } = {}) {
  return [piCli,
    ...(safeMode || offline ? ['--offline'] : []),
    ...(safeMode ? ['--no-approve', '--no-skills', '--no-prompt-templates', '--no-themes', '--no-context-files', '--no-extensions', '-e', extension] : []),
    ...(model ? ['--provider', 'warp', '--model', model] : []),
    ...(noTools || safeMode ? ['--no-tools'] : []), ...(continuing ? ['--continue'] : []), ...(rpc ? ['--mode', 'rpc', '--no-session'] : [])];
}
