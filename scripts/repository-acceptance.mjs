import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { root, paths, readJson, writeJson, absoluteArtifactPaths, build, launchArguments, piEnvironment } from './environment.mjs';
import { ensureSippInstalled } from './install-sipp.mjs';
import { library } from './doctor.mjs';
import { PiRpc } from './pi-rpc.mjs';

export const repositoryPrompts = ['Summarize this repository and tell me how to run its checks.', 'Explain this repo.', 'Tell me how this current repo works.'];
export function assessRepositoryAnswer(events, traces, fact, commands) {
  const final = events.filter(e => e.type === 'message_end' && e.message?.role === 'assistant').at(-1)?.message;
  const text = final?.content.filter(c => c.type === 'text').map(c => c.text).join('') ?? '';
  const executions = events.filter(e => e.type === 'tool_execution_end' && !e.isError && ['read', 'bash', 'powershell', 'grep', 'find', 'ls'].includes(e.toolName));
  const replayed = traces.some(t => t.kind === 'sipp-request' && t.data.request.messages.some(m => m.role === 'tool' && executions.some(e => e.toolCallId === m.toolCallId && e.toolName === m.toolName)));
  const checks = { stopped: final?.stopReason === 'stop', inspected: executions.length > 0, replayed, fact: text.includes(fact), commands: commands.every(c => text.includes(c)) };
  return { passed: Object.values(checks).every(Boolean), checks, text };
}

export async function runRepositoryAcceptance(modelId) {
  await ensureSippInstalled(); await build();
  const api = await library(), descriptor = paths().descriptor, config = await api.readConfiguration(descriptor, modelId);
  const readiness = await api.inspectNativeReadiness(config);
  if (!readiness.ready) throw new Error(readiness.checks.filter(c => !c.ok).map(c => c.detail).join('\n'));
  const output = path.join(root, '.pi-warp/repository-acceptance'); await mkdir(output, { recursive: true });
  const workspace = await mkdtemp(path.join(output, 'run-'));
  const project = path.join(workspace, 'project'); await mkdir(project);
  const fact = `relay-${randomUUID()}`;
  await writeFile(path.join(project, 'README.md'), `# Parcel relay\n\nThis library attaches the routing code ${fact} to each parcel.\nThe implementation is in relay.js.\n\nChecks: npm run verify-relay and npm run audit-relay.\n`);
  await writeFile(path.join(project, 'relay.js'), `export const routingCode = '${fact}';\nexport const route = parcel => ({ ...parcel, routingCode });\n`);
  await writeJson(path.join(project, 'package.json'), { name: 'parcel-relay', private: true, type: 'module', scripts: { 'verify-relay': 'node --check relay.js', 'audit-relay': 'node --check relay.js' } });
  const report = { warning: 'Contains conversation and source-file content. Opt-in diagnostics only.', configuration: config, manifest: await readJson(path.join(root, 'vendor/sipp/manifest.json')), piVersion: (await readJson(path.join(root, 'node_modules/@earendil-works/pi-coding-agent/package.json'))).version, runs: [] };
  const reportFile = path.join(workspace, 'report.json');
  const cases = repositoryPrompts.flatMap(prompt => [1, 2, 3].map(attempt => ({ prompt, attempt, project, fact, commands: ['npm run verify-relay', 'npm run audit-relay'], control: false })));
  cases.push({ prompt: 'Use the read tool to read README.md and package.json, then summarize this repository and tell me how to run its checks.', attempt: 1, project, fact, commands: ['npm run verify-relay', 'npm run audit-relay'], control: true });
  cases.push({ prompt: repositoryPrompts[0], attempt: 1, project: root, fact: 'Warp', commands: ['npm run typecheck', 'npm test', 'npm run build'], control: false });
  for (const test of cases) {
    const id = randomUUID(), traceFile = path.join(root, '.pi-warp/traces', id + '.jsonl');
    const agent = path.join(workspace, id); await writeJson(path.join(agent, 'settings.json'), { packages: [root] });
    await writeJson(path.join(agent, 'extensions/warp.json'), absoluteArtifactPaths(await readJson(descriptor), descriptor));
    const env = { ...piEnvironment(agent), WARP_TRACE_ID: id };
    const rpc = new PiRpc([...launchArguments(config.model.id), '--mode', 'rpc', '--no-session'], { cwd: test.project, env }, 60000);
    const result = { ...test, traceFile, startedAt: new Date().toISOString() };
    let turns = 0, limited = false;
    const accept = rpc.accept.bind(rpc);
    rpc.accept = event => { accept(event); if (event.type === 'turn_end' && ++turns >= 6) { limited = true; void rpc.command('abort').catch(() => {}); } };
    let timer;
    try {
      result.state = await rpc.command('get_state');
      await rpc.command('set_auto_retry', { enabled: false });
      const after = rpc.events.length;
      await Promise.race([(async () => { await rpc.command('prompt', { message: test.prompt }); await rpc.waitFor(e => e.type === 'agent_end', after); })(), new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Scenario exceeded 60 seconds')), 60000); })]);
      if (limited) throw new Error('Six-turn limit reached');
    } catch (error) { result.error = error.message; await rpc.command('abort').catch(() => {}); }
    finally { clearTimeout(timer); await rpc.close(); }
    result.cleanExit = !rpc.forced;
    result.events = rpc.events.filter(e => ['message_end', 'tool_execution_start', 'tool_execution_end', 'agent_end'].includes(e.type));
    result.stderr = rpc.stderr;
    let traces = [];
    try { traces = (await readFile(traceFile, 'utf8')).trim().split('\n').map(JSON.parse); } catch (error) { result.traceError = error.message; }
    Object.assign(result, assessRepositoryAnswer(result.events, traces, test.fact, test.commands));
    result.providerErrors = traces.filter(t => t.kind === 'provider-error').map(t => t.data);
    if (result.error || result.traceError || !result.cleanExit) result.passed = false;
    report.runs.push(result); await writeJson(reportFile, report);
    console.log(`${test.control ? 'CONTROL' : 'REPOSITORY'} ${test.prompt} #${test.attempt}: ${result.passed ? 'PASS' : 'FAIL'} ${JSON.stringify(result.checks)}`);
  }
  report.passed = report.runs.every(r => r.passed);
  report.finishedAt = new Date().toISOString(); await writeJson(reportFile, report);
  console.log(`Repository acceptance report: ${reportFile}`);
  return { report, reportFile };
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    if (process.argv.length > 2 && (process.argv.length !== 4 || process.argv[2] !== '--model' || !process.argv[3])) throw new Error('Usage: npm run test:native:repo -- --model <id>');
    if (!(await runRepositoryAcceptance(process.argv[3])).report.passed) process.exitCode = 1;
  }
  catch (error) { console.error(error); process.exitCode = 1; }
}
