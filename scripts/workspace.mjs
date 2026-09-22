import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { exists, readJson, writeJson, root } from './environment.mjs';

export const walkthrough = `# Pi + Warp playground

This persistent project is yours to edit. Setup never overwrites its files.

Native dev opens the pi-warp repository with normal tools and skills. To test this
playground with your configured native model, use npm run dev -- --project .pi-warp/playground.
Tool support depends on the selected artifact. Safe mode disables tools for diagnostics.

For the read/edit walkthrough, use npm run demo (deterministic inference):

1. Say hello.
2. Read message.txt and report its contents.
3. Edit greeting.js: change Hello to Hi.
4. Read greeting.js to inspect the edit.
5. Write a long response. Press Esc to interrupt, then say hello again.
6. Exit Pi and resume with the same project: npm run dev -- --project .pi-warp/playground --continue.

Use /warp for runtime diagnostics. In the explicit demo use npm run demo -- --continue.
Demo responses are scripted; supported operations are hello, read message.txt,
read greeting.js, change Hello to Hi (or Hi to Hello), and a long response.
The demo executes Pi's real read/edit tools but runs no model inference.
`;

// Upgrade only byte-for-byte generated content; customized walkthroughs stay intact.
export const legacyWalkthrough = walkthrough
  .replace(/Native dev opens[\s\S]*?1\. Say hello\./, 'Try these prompts in Pi:\n\n1. Say hello.')
  .replace('6. Exit Pi and resume with the same project: npm run dev -- --project .pi-warp/playground --continue.', '6. Exit Pi and run npm run dev -- --continue from pi-warp to resume.');

export async function prepareWorkspace(location, { demo = false, packageRoot = root } = {}) {
  await mkdir(location.project, { recursive: true });
  for (const [name, text] of Object.entries({ 'README.md': walkthrough,
    'message.txt': 'The Warp playground marker is violet-comet-42.\n',
    'greeting.js': 'export function greet(name) {\n  return `Hello, ${name}!`;\n}\n' })) {
    try { await writeFile(path.join(location.project, name), text, { flag: 'wx' }); }
    catch (error) {
      if (error.code !== 'EEXIST') throw error;
      if (name === 'README.md' && (await readFile(path.join(location.project, name), 'utf8')).replaceAll('\r\n', '\n') === legacyWalkthrough.replaceAll('\r\n', '\n')) {
        await writeFile(path.join(location.project, name), text);
      }
    }
  }
  const settingsPath = path.join(demo ? location.demoAgent : location.agent, 'settings.json');
  const settings = await exists(settingsPath) ? await readJson(settingsPath) : {};
  const packagePath = demo ? path.join(packageRoot, 'tests/demo') : packageRoot;
  const packages = settings.packages ?? [];
  if (!Array.isArray(packages)) throw new Error(`${settingsPath}: packages must be an array`);
  if (!packages.some(entry => (typeof entry === 'string' ? entry : entry.source) === packagePath)) packages.push(packagePath);
  await writeJson(settingsPath, { ...settings, packages });
  if (!demo) await configureDevObservability(location);
}

/** Shared dev defaults only; downloaded packages and personal state remain local. */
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

export async function saveDevelopment(location) {
  const previous = await exists(location.development) ? await readJson(location.development) : {};
  const development = { project: resolveDevelopmentProject(location, previous.project) };
  await writeJson(location.development, development);
  return development;
}

export function resolveDevelopmentProject(location, project) {
  if (!project) return path.resolve(location.root);
  if (path.resolve(project).toLowerCase() === path.resolve(location.project).toLowerCase()) {
    console.log(`Migrating legacy playground default to repository: ${location.root}. Playground sessions remain accessible with --project "${location.project}".`);
    return path.resolve(location.root);
  }
  return project;
}
