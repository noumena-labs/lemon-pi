import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { root, paths, readJson, writeJson, absoluteArtifactPaths, build, launchArguments, piEnvironment } from './environment.mjs';
import { ensureSippInstalled } from './install-sipp.mjs';
import { library } from './doctor.mjs';
import { PiRpc } from './pi-rpc.mjs';

const output = path.join(root, '.pi-warp/native-acceptance');
await mkdir(output, { recursive: true });
const args = process.argv.slice(2);
const skipRepository = args.includes('--skip-repository');
const modelArgs = args.filter(arg => arg !== '--skip-repository');
if (modelArgs.length > 0 && (modelArgs.length !== 2 || modelArgs[0] !== '--model' || !modelArgs[1])) {
  throw new Error('Usage: npm run test:native -- [--model <id>] [--skip-repository]');
}
const runId = new Date().toISOString().replaceAll(':', '-');
const reportFile = path.join(output, runId + '.json');
const report = { startedAt: new Date().toISOString(), scenarios: [], thinkingObserved: false };
let rpc, workspace;
const assert = (value, message) => { if (!value) throw new Error(message); };
try {
  await ensureSippInstalled(); await build();
  const api = await library(), descriptor = paths().descriptor;
  const configuration = await api.readConfiguration(descriptor, modelArgs[1]);
  const readiness = await api.inspectNativeReadiness(configuration);
  assert(readiness.ready, readiness.checks.filter(c => !c.ok).map(c => c.detail).join('\n'));
  report.configuration = configuration;
  report.manifest = await readJson(path.join(root, 'vendor/sipp/manifest.json'));
  try { report.hardware = execFileSync('nvidia-smi', ['--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], { encoding: 'utf8' }).trim(); } catch (error) { report.hardware = error.message; }
  workspace = await mkdtemp(path.join(output, 'workspace-'));
  const agent = path.join(workspace, 'agent'), project = path.join(workspace, 'project');
  await mkdir(project); await writeJson(path.join(agent, 'settings.json'), { packages: [root] });
  await writeJson(path.join(agent, 'extensions/warp.json'), absoluteArtifactPaths(await readJson(descriptor), descriptor));
  const marker = randomUUID(); await writeFile(path.join(project, 'marker.txt'), marker);
  await writeFile(path.join(project, 'sample.js'), 'export const answer = 7;\n');
  const skill = path.join(agent, 'skills/native-fixture'); await mkdir(skill, { recursive: true });
  await writeFile(path.join(skill, 'SKILL.md'), '---\nname: native-fixture\ndescription: Read the native acceptance fixture\n---\nUse the read tool to read marker.txt, then report its exact contents.\n');
  // A cold CUDA load with the full context can exceed two minutes before the first Pi event.
  const start = (session) => new PiRpc([...launchArguments(configuration.model.id), '--mode', 'rpc', ...(session ? ['--session', session] : [])], { cwd: project, env: piEnvironment(agent) }, 300000);
  rpc = start();
  report.initialState = await rpc.command('get_state');
  await rpc.command('set_auto_retry', { enabled: false });
  let current;
  const capture = rpc.accept.bind(rpc);
  rpc.accept = event => {
    capture(event);
    if (event.type === 'message_update' && event.assistantMessageEvent?.type === 'thinking_delta') report.thinkingObserved = true;
    if (current && event.type === 'turn_end' && ++current.turns >= 6) {
      current.limit = true; void rpc.command('abort').catch(() => {});
    }
  };
  async function scenario(name, action) {
    const entry = { name, startedAt: new Date().toISOString(), turns: 0 };
    const after = rpc.events.length; current = entry;
    console.log(`Native scenario: ${name}`);
    try { await action(after); assert(!entry.limit, 'Six-turn limit reached'); entry.status = 'passed'; }
    catch (error) { entry.status = 'failed'; entry.error = error.message; await rpc.command('abort').catch(() => {}); }
    finally {
      current = undefined;
      entry.events = rpc.events.slice(after).filter(e => ['tool_execution_start', 'tool_execution_end', 'message_end', 'agent_end'].includes(e.type));
      entry.stderr = rpc.stderr; report.scenarios.push(entry); await writeJson(reportFile, report);
      console.log(`${name}: ${entry.status}${entry.error ? ' — ' + entry.error : ''}`);
    }
  }
  async function prompt(message, after = rpc.events.length) {
    await rpc.command('prompt', { message }); await rpc.waitFor(e => e.type === 'agent_end', after);
    const events = rpc.events.slice(after);
    const final = events.filter(e => e.type === 'message_end' && e.message?.role === 'assistant').at(-1)?.message;
    assert(final?.stopReason === 'stop', final?.errorMessage ?? `Unexpected final status ${final?.stopReason}`);
    return { events, text: final.content.filter(c => c.type === 'text').map(c => c.text).join('') };
  }
  const toolSucceeded = (events, name) => events.some(e => e.type === 'tool_execution_end' && e.toolName === name && !e.isError);
  await scenario('read-result-replay', async () => {
    const result = await prompt('Use the read tool to read marker.txt. Report the exact marker from the file.');
    assert(toolSucceeded(result.events, 'read'), 'No successful Pi read execution'); assert(result.text.includes(marker), 'Answer omitted the random marker');
  });
  await rpc.command('new_session');
  await scenario('edit-and-readback', async () => {
    const result = await prompt('Read sample.js, use the edit tool to change answer from 7 to 11, then read sample.js again to verify the edit.');
    assert(toolSucceeded(result.events, 'edit'), 'No successful Pi edit execution');
    const editIndex = result.events.findIndex(e => e.type === 'tool_execution_end' && e.toolName === 'edit' && !e.isError);
    current.unsolicitedReadback = toolSucceeded(result.events.slice(editIndex + 1), 'read');
    const verification = await prompt('Use the read tool now to read sample.js and report its exact contents.');
    assert(toolSucceeded(verification.events, 'read') && verification.text.includes('11'), 'Explicit follow-up did not read back the edit');
    assert(await readFile(path.join(project, 'sample.js'), 'utf8') === 'export const answer = 11;\n', 'Unexpected edited file');
  });
  await rpc.command('new_session');
  await scenario('skill-tool-flow', async () => {
    assert((await rpc.command('get_commands')).commands.some(c => c.name === 'skill:native-fixture'), 'Fixture skill not discovered');
    const result = await prompt('/skill:native-fixture');
    assert(toolSucceeded(result.events, 'read') && result.text.includes(marker), 'Skill did not complete the read/result loop');
  });
  await rpc.command('new_session');
  await scenario('thinking-output', async after => {
    await prompt('Solve carefully: three boxes contain 17, 24 and 38 items. We remove 9 from each. How many remain? Explain your calculation.');
    assert(rpc.events.slice(after).some(e => e.type === 'message_update' && e.assistantMessageEvent?.type === 'thinking_delta'), 'Thinking output not observed; capability remains unverified on hardware');
  });
  await rpc.command('new_session');
  await scenario('abort-and-recovery', async after => {
    await rpc.command('prompt', { message: 'Write a long numbered list of 200 distinct animals, one per line.' });
    await rpc.waitFor(e => e.type === 'message_update' && ['text_delta', 'thinking_delta'].includes(e.assistantMessageEvent?.type), after);
    await rpc.command('abort'); await rpc.waitFor(e => e.type === 'agent_end', after);
    assert(rpc.events.slice(after).some(e => e.type === 'message_end' && e.message?.stopReason === 'aborted'), 'Generation finished before interruption');
    await prompt('Say hello briefly.');
  });
  const state = await rpc.command('get_state');
  await rpc.close(); report.cleanExit = !rpc.forced;
  assert(state.sessionFile, 'No persisted session');
  rpc = start(state.sessionFile);
  const resumed = await rpc.command('get_state');
  report.resume = { passed: resumed.sessionId === state.sessionId && resumed.messageCount === state.messageCount, messageCount: resumed.messageCount };
  report.resumedState = resumed;
  await rpc.close(); report.cleanExit &&= !rpc.forced;
} catch (error) { report.error = error.stack; process.exitCode = 1; }
finally {
  await rpc?.close();
  report.finishedAt = new Date().toISOString();
  report.passed = !report.error && report.cleanExit && report.resume?.passed && report.scenarios.length === 5 && report.scenarios.every(s => s.status === 'passed');
  if (!report.passed) process.exitCode = 1;
  await writeJson(reportFile, report); console.log(`Native report: ${reportFile}`);
  // Retain isolated fixtures/sessions alongside the report for reproduction and inspection.
}

// Ordinary repository questions are a separate gate; transport controls cannot replace it.
if (!skipRepository) try {
  const { runRepositoryAcceptance } = await import('./repository-acceptance.mjs');
  if (!(await runRepositoryAcceptance(modelArgs[1])).report.passed) process.exitCode = 1;
} catch (error) { console.error(error); process.exitCode = 1; }
