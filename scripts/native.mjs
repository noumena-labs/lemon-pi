// Opt-in real CUDA acceptance through stock Pi. Run it under the watchdog: `npm run test:native`.
//   node scripts/native.mjs [--suite tools,repo,cache,switch] [--model <id>] [--catalog <warp.json>] [--artifact <a.uma> --artifact <b.uma>]
// tools: read, edit, skill, thinking, abort and resume in one Pi session.
// repo: unchanged repository prompts, three fresh trials each, graded against request traces.
// cache: in-process, a request that extends the last one reads the last prompt from Warp's live state.
// switch: in-process load, switch and switch back between two artifacts, then release.
import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { root, paths, readJson, writeJson, absoluteArtifactPaths, build, library, launchArguments, piEnvironment } from './lib/env.mjs';
import { ensureSippInstalled } from './lib/sipp-install.mjs';
import { PiRpc } from './lib/pi-rpc.mjs';

const assert = (value, message) => { if (!value) throw new Error(message); };
const suites = ['tools', 'repo', 'cache', 'switch'];

export function parseArgs(argv) {
  const options = { suites: ['tools', 'repo'], artifacts: [] };
  for (let index = 0; index < argv.length; index++) {
    const flag = argv[index], value = argv[++index];
    if (!value || value.startsWith('--')) throw new Error(`${flag} requires a value`);
    if (flag === '--suite') options.suites = value.split(',');
    else if (flag === '--model') options.model = value;
    else if (flag === '--catalog') options.catalog = path.resolve(value);
    else if (flag === '--artifact') options.artifacts.push(path.resolve(value));
    else throw new Error(`Unknown option ${flag}`);
  }
  if (options.suites.some(suite => !suites.includes(suite))) throw new Error(`--suite takes ${suites.join(', ')}`);
  if (options.suites.includes('switch') && options.artifacts.length !== 2) throw new Error('--suite switch requires --artifact <first.uma> --artifact <second.uma>');
  return options;
}

/** Built modules, the configured model and a readiness gate; nothing here loads the GPU. */
async function prepare(modelId, descriptor = paths().descriptor) {
  await ensureSippInstalled(); await build();
  const api = await library();
  const configuration = await api.readConfiguration(descriptor, modelId);
  const readiness = await api.inspectNativeReadiness(configuration);
  assert(readiness.ready, readiness.checks.filter(check => !check.ok).map(check => check.detail).join('\n'));
  return { api, descriptor, configuration, manifest: await readJson(path.join(root, 'vendor/sipp/manifest.json')) };
}

/** A disposable Pi agent directory holding only this package and a copy of the catalog. */
async function isolatedAgent(directory, descriptor) {
  await writeJson(path.join(directory, 'settings.json'), { packages: [root] });
  await writeJson(path.join(directory, 'extensions/warp.json'), absoluteArtifactPaths(await readJson(descriptor), descriptor));
  return directory;
}

/**
 * Aborts a runaway agent loop once one prompt runs more than `limit` turns; `limited()` reports whether it
 * fired. Turns count per prompt, so a scenario's follow-up prompt starts again from zero.
 */
function limitTurns(rpc, limit = 6) {
  let turns = 0, limited = false;
  const accept = rpc.accept.bind(rpc);
  rpc.accept = event => {
    accept(event);
    if (event.type === 'agent_start') turns = 0;
    if (event.type === 'turn_end' && ++turns > limit) { limited = true; void rpc.command('abort').catch(() => {}); }
  };
  return { reset() { turns = 0; limited = false; }, limited: () => limited };
}

const toolSucceeded = (events, name) => events.some(event => event.type === 'tool_execution_end' && event.toolName === name && !event.isError);

async function toolsSuite({ descriptor, configuration, manifest }) {
  const output = path.join(root, '.pi-warp/native-acceptance');
  await mkdir(output, { recursive: true });
  const reportFile = path.join(output, new Date().toISOString().replaceAll(':', '-') + '.json');
  const report = { startedAt: new Date().toISOString(), configuration, manifest, scenarios: [], thinkingObserved: false };
  try { report.hardware = execFileSync('nvidia-smi', ['--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], { encoding: 'utf8' }).trim(); } catch (error) { report.hardware = error.message; }
  let rpc;
  try {
    const workspace = await mkdtemp(path.join(output, 'workspace-'));
    const agent = await isolatedAgent(path.join(workspace, 'agent'), descriptor), project = path.join(workspace, 'project');
    await mkdir(project);
    const marker = randomUUID(); await writeFile(path.join(project, 'marker.txt'), marker);
    await writeFile(path.join(project, 'sample.js'), 'export const answer = 7;\n');
    const skill = path.join(agent, 'skills/native-fixture'); await mkdir(skill, { recursive: true });
    await writeFile(path.join(skill, 'SKILL.md'), '---\nname: native-fixture\ndescription: Read the native acceptance fixture\n---\nUse the read tool to read marker.txt in the current working directory, then report its exact contents.\n');
    // A cold CUDA load with the full context can exceed two minutes before the first Pi event.
    const start = session => new PiRpc([...launchArguments(configuration.model.id), '--mode', 'rpc', ...(session ? ['--session', session] : [])], { cwd: project, env: piEnvironment(agent) }, 300000);
    rpc = start();
    report.initialState = await rpc.command('get_state');
    await rpc.command('set_auto_retry', { enabled: false });
    const capture = rpc.accept.bind(rpc);
    rpc.accept = event => { capture(event); if (event.type === 'message_update' && event.assistantMessageEvent?.type === 'thinking_delta') report.thinkingObserved = true; };
    const turns = limitTurns(rpc);
    let current;
    const scenario = async (name, action) => {
      const entry = { name, startedAt: new Date().toISOString() };
      const after = rpc.events.length; current = entry; turns.reset();
      console.log(`Native scenario: ${name}`);
      try { await action(after); assert(!turns.limited(), 'Six-turn limit reached'); entry.status = 'passed'; }
      catch (error) { entry.status = 'failed'; entry.error = error.message; await rpc.command('abort').catch(() => {}); }
      finally {
        current = undefined;
        entry.events = rpc.events.slice(after).filter(event => ['tool_execution_start', 'tool_execution_end', 'message_end', 'agent_end'].includes(event.type));
        entry.stderr = rpc.stderr; report.scenarios.push(entry); await writeJson(reportFile, report);
        console.log(`${name}: ${entry.status}${entry.error ? ' — ' + entry.error : ''}`);
      }
    };
    const prompt = async (message, after = rpc.events.length) => {
      await rpc.command('prompt', { message }); await rpc.waitFor(event => event.type === 'agent_end', after);
      const events = rpc.events.slice(after);
      const final = events.filter(event => event.type === 'message_end' && event.message?.role === 'assistant').at(-1)?.message;
      assert(final?.stopReason === 'stop', final?.errorMessage ?? `Unexpected final status ${final?.stopReason}`);
      return { events, text: final.content.filter(block => block.type === 'text').map(block => block.text).join('') };
    };
    await scenario('read-result-replay', async () => {
      const result = await prompt('Use the read tool to read marker.txt. Report the exact marker from the file.');
      assert(toolSucceeded(result.events, 'read'), 'No successful Pi read execution'); assert(result.text.includes(marker), 'Answer omitted the random marker');
    });
    await rpc.command('new_session');
    await scenario('edit-and-readback', async () => {
      const result = await prompt('Read sample.js, use the edit tool to change answer from 7 to 11, then read sample.js again to verify the edit.');
      assert(toolSucceeded(result.events, 'edit'), 'No successful Pi edit execution');
      const editIndex = result.events.findIndex(event => event.type === 'tool_execution_end' && event.toolName === 'edit' && !event.isError);
      current.unsolicitedReadback = toolSucceeded(result.events.slice(editIndex + 1), 'read');
      const verification = await prompt('Use the read tool now to read sample.js and report its exact contents.');
      assert(toolSucceeded(verification.events, 'read') && verification.text.includes('11'), 'Explicit follow-up did not read back the edit');
      assert(await readFile(path.join(project, 'sample.js'), 'utf8') === 'export const answer = 11;\n', 'Unexpected edited file');
    });
    await rpc.command('new_session');
    await scenario('skill-tool-flow', async () => {
      assert((await rpc.command('get_commands')).commands.some(command => command.name === 'skill:native-fixture'), 'Fixture skill not discovered');
      const result = await prompt('/skill:native-fixture');
      assert(toolSucceeded(result.events, 'read') && result.text.includes(marker), 'Skill did not complete the read/result loop');
    });
    await rpc.command('new_session');
    await scenario('thinking-output', async after => {
      await prompt('Solve carefully: three boxes contain 17, 24 and 38 items. We remove 9 from each. How many remain? Explain your calculation.');
      assert(rpc.events.slice(after).some(event => event.type === 'message_update' && event.assistantMessageEvent?.type === 'thinking_delta'), 'Thinking output not observed; capability remains unverified on hardware');
    });
    await rpc.command('new_session');
    await scenario('abort-and-recovery', async after => {
      await rpc.command('prompt', { message: 'Write a long numbered list of 200 distinct animals, one per line.' });
      await rpc.waitFor(event => event.type === 'message_update' && ['text_delta', 'thinking_delta'].includes(event.assistantMessageEvent?.type), after);
      await rpc.command('abort'); await rpc.waitFor(event => event.type === 'agent_end', after);
      assert(rpc.events.slice(after).some(event => event.type === 'message_end' && event.message?.stopReason === 'aborted'), 'Generation finished before interruption');
      // The aborted request stays in the history; a model that answers it again can fill a small window.
      await prompt('Never mind the list. Just say hello in one short sentence.');
    });
    const state = await rpc.command('get_state');
    await rpc.close(); report.cleanExit = !rpc.forced;
    assert(state.sessionFile, 'No persisted session');
    rpc = start(state.sessionFile);
    const resumed = await rpc.command('get_state');
    report.resume = { passed: resumed.sessionId === state.sessionId && resumed.messageCount === state.messageCount, messageCount: resumed.messageCount };
    await rpc.close(); report.cleanExit &&= !rpc.forced;
  } catch (error) { report.error = error.stack; }
  finally {
    await rpc?.close();
    report.finishedAt = new Date().toISOString();
    report.passed = !report.error && report.cleanExit && report.resume?.passed && report.scenarios.length === 5 && report.scenarios.every(entry => entry.status === 'passed');
    // Isolated fixtures and sessions stay beside the report for reproduction.
    await writeJson(reportFile, report); console.log(`Tools report: ${reportFile}`);
  }
  return report.passed;
}

export const repositoryPrompts = ['Summarize this repository and tell me how to run its checks.', 'Explain this repo.', 'Tell me how this current repo works.'];
export function assessRepositoryAnswer(events, traces, fact, commands) {
  const final = events.filter(event => event.type === 'message_end' && event.message?.role === 'assistant').at(-1)?.message;
  const text = final?.content.filter(block => block.type === 'text').map(block => block.text).join('') ?? '';
  const executions = events.filter(event => event.type === 'tool_execution_end' && !event.isError && ['read', 'bash', 'powershell', 'grep', 'find', 'ls'].includes(event.toolName));
  const replayed = traces.some(trace => trace.kind === 'sipp-request' && trace.data.request?.input?.messages?.some(message => message.role === 'tool' && executions.some(execution => execution.toolCallId === message.toolCallId && execution.toolName === message.toolName)));
  // An answer may name an npm script as code (`verify-relay`) rather than spell out `npm run verify-relay`.
  const named = command => text.includes(command) || (command.startsWith('npm run ') && text.includes(`\`${command.slice('npm run '.length)}\``));
  const checks = { stopped: final?.stopReason === 'stop', inspected: executions.length > 0, replayed, fact: text.includes(fact), commands: commands.every(named) };
  return { passed: Object.values(checks).every(Boolean), checks, text };
}

async function repositorySuite({ descriptor, configuration, manifest }) {
  const output = path.join(root, '.pi-warp/repository-acceptance'); await mkdir(output, { recursive: true });
  const workspace = await mkdtemp(path.join(output, 'run-'));
  const project = path.join(workspace, 'project'); await mkdir(project);
  // Short enough that a summary quotes it whole rather than abbreviating it; still random per run.
  const fact = `relay-${randomUUID().slice(0, 8)}`;
  await writeFile(path.join(project, 'README.md'), `# Parcel relay\n\nThis library attaches the routing code ${fact} to each parcel.\nThe implementation is in relay.js.\n\nChecks: npm run verify-relay and npm run audit-relay.\n`);
  await writeFile(path.join(project, 'relay.js'), `export const routingCode = '${fact}';\nexport const route = parcel => ({ ...parcel, routingCode });\n`);
  await writeJson(path.join(project, 'package.json'), { name: 'parcel-relay', private: true, type: 'module', scripts: { 'verify-relay': 'node --check relay.js', 'audit-relay': 'node --check relay.js' } });
  const report = { warning: 'Contains conversation and source-file content. Opt-in diagnostics only.', configuration, manifest, piVersion: (await readJson(path.join(root, 'node_modules/@earendil-works/pi-coding-agent/package.json'))).version, runs: [] };
  const reportFile = path.join(workspace, 'report.json');
  const cases = repositoryPrompts.flatMap(prompt => [1, 2, 3].map(attempt => ({ prompt, attempt, project, fact, commands: ['npm run verify-relay', 'npm run audit-relay'], control: false })));
  cases.push({ prompt: 'Use the read tool to read README.md and package.json, then summarize this repository and tell me how to run its checks.', attempt: 1, project, fact, commands: ['npm run verify-relay', 'npm run audit-relay'], control: true });
  cases.push({ prompt: repositoryPrompts[0], attempt: 1, project: root, fact: 'Warp', commands: ['npm run typecheck', 'npm test', 'npm run build'], control: false });
  for (const test of cases) {
    const id = randomUUID(), traceFile = path.join(root, '.pi-warp/traces', id + '.jsonl');
    const agent = await isolatedAgent(path.join(workspace, id), descriptor);
    const rpc = new PiRpc([...launchArguments(configuration.model.id), '--mode', 'rpc', '--no-session'], { cwd: test.project, env: { ...piEnvironment(agent), WARP_TRACE_ID: id } }, 300000);
    const result = { ...test, traceFile, startedAt: new Date().toISOString() };
    const turns = limitTurns(rpc);
    let timer;
    try {
      result.state = await rpc.command('get_state');
      await rpc.command('set_auto_retry', { enabled: false });
      const after = rpc.events.length;
      // The first prompt of each fresh process includes the model load.
      await Promise.race([(async () => { await rpc.command('prompt', { message: test.prompt }); await rpc.waitFor(event => event.type === 'agent_end', after); })(),
        new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Scenario exceeded 5 minutes')), 300000); })]);
      if (turns.limited()) throw new Error('Six-turn limit reached');
    } catch (error) { result.error = error.message; await rpc.command('abort').catch(() => {}); }
    finally { clearTimeout(timer); await rpc.close(); }
    result.cleanExit = !rpc.forced;
    result.events = rpc.events.filter(event => ['message_end', 'tool_execution_start', 'tool_execution_end', 'agent_end'].includes(event.type));
    result.stderr = rpc.stderr;
    let traces = [];
    try { traces = (await readFile(traceFile, 'utf8')).trim().split('\n').map(line => JSON.parse(line)); } catch (error) { result.traceError = error.message; }
    Object.assign(result, assessRepositoryAnswer(result.events, traces, test.fact, test.commands));
    result.providerErrors = traces.filter(trace => trace.kind === 'provider-error').map(trace => trace.data);
    if (result.error || result.traceError || !result.cleanExit) result.passed = false;
    report.runs.push(result); await writeJson(reportFile, report);
    console.log(`${test.control ? 'CONTROL' : 'REPOSITORY'} ${test.prompt} #${test.attempt}: ${result.passed ? 'PASS' : 'FAIL'} ${JSON.stringify(result.checks)}`);
  }
  report.passed = report.runs.every(run => run.passed);
  report.finishedAt = new Date().toISOString(); await writeJson(reportFile, report);
  console.log(`Repository report: ${reportFile}`);
  return report.passed;
}

/**
 * A tool step's next request extends the last one, so Warp continues its live state: the second request reads at
 * least the whole first prompt from it. In a small window both carry Warp's output-room notes.
 */
async function cacheSuite({ configuration }) {
  const { SippWarpRuntime } = await import(pathToFileURL(path.join(root, 'dist/src/runtime/sipp-warp.js')).href);
  const runtime = new SippWarpRuntime(configuration);
  const read = { name: 'read', description: 'Read a file.', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } };
  const first = { model: configuration.model.id, systemPrompt: 'You are a coding agent. Read files with the read tool.', tools: [read], maxTokens: 32,
    messages: [{ role: 'user', content: [{ type: 'text', text: 'What does notes.txt say?' }] }] };
  const next = { ...first, messages: [...first.messages,
    { role: 'assistant', content: [{ type: 'toolCall', id: 'call-1', name: 'read', arguments: { path: 'notes.txt' } }] },
    { role: 'toolResult', toolCallId: 'call-1', toolName: 'read', content: [{ type: 'text', text: 'The meeting moved to Thursday.' }], isError: false }] };
  const options = { signal: AbortSignal.timeout(600000), onEvent: () => {} };
  try {
    const opening = await runtime.generate(first, options), continued = await runtime.generate(next, options);
    console.log(JSON.stringify({ window: configuration.model.contextWindow, opening: opening.nativeStats, continued: continued.nativeStats }));
    const reused = continued.usage.cacheReadTokens ?? 0, prompt = opening.nativeStats?.inputTokens ?? Infinity;
    assert(reused >= prompt, `The continued request read ${reused} cached tokens; the prompt it extends had ${prompt}`);
    return true;
  } finally { await runtime.dispose(); }
}

/** Loads, switches and switches back without Pi; the developer's catalog is untouched. */
async function switchSuite(artifacts) {
  await ensureSippInstalled(); await build();
  const load = file => import(pathToFileURL(path.join(root, 'dist/src', file)).href);
  const [{ parseCatalog }, { WarpRuntimeCoordinator }, { createWarpProvider }, { loadSipp, gpuInfo }] = await Promise.all(
    ['provider/catalog.js', 'runtime/coordinator.js', 'provider/provider.js', 'runtime/sipp.js'].map(load));
  const catalog = await parseCatalog({ version: 2, models: artifacts.map(artifactPath => ({ artifactPath, contextWindow: 4096 })) }, path.join(root, 'native-model-check.json'));
  assert(!catalog.errors.length, catalog.errors.map(error => error.message).join('\n'));
  const runtime = new WarpRuntimeCoordinator(catalog.configurations);
  const integration = createWarpProvider(runtime, () => catalog.configurations.map(config => config.model));
  const models = integration.provider.getModels();
  const sipp = await loadSipp();
  try {
    for (const index of [0, 1, 0]) {
      const model = models[index];
      console.log(`Generating with ${model.id} (previous endpoint must be released first)…`);
      const response = await integration.provider.streamSimple(model, { messages: [{ role: 'user', content: 'Say hello in one sentence.', timestamp: Date.now() }], tools: [] }, { maxTokens: 64, signal: AbortSignal.timeout(300000) }).result();
      assert(['stop', 'length'].includes(response.stopReason), response.errorMessage ?? response.stopReason);
      console.log(JSON.stringify({ model: model.id, stopReason: response.stopReason, usage: response.usage, gpu: gpuInfo(sipp) }));
    }
    await runtime.release();
    console.log(JSON.stringify({ released: true, gpu: gpuInfo(sipp) }));
    return true;
  } finally { await integration.dispose(); }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    const options = parseArgs(process.argv.slice(2));
    let passed = true;
    if (['tools', 'repo', 'cache'].some(suite => options.suites.includes(suite))) {
      const prepared = await prepare(options.model, options.catalog);
      // Ordinary repository questions are a separate gate; transport controls cannot replace it.
      if (options.suites.includes('tools')) passed = await toolsSuite(prepared) && passed;
      if (options.suites.includes('repo')) passed = await repositorySuite(prepared) && passed;
      if (options.suites.includes('cache')) passed = await cacheSuite(prepared) && passed;
    }
    if (options.suites.includes('switch')) passed = await switchSuite(options.artifacts) && passed;
    process.exitCode = passed ? 0 : 1;
  } catch (error) { console.error(error); process.exitCode = 1; }
}
