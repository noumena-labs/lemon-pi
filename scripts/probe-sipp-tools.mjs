import { appendFileSync, createReadStream } from 'node:fs';
import { mkdir, mkdtemp, readFile } from 'node:fs/promises';
import { createHash, randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { root, paths, readJson, writeJson } from './environment.mjs';
import { library } from './doctor.mjs';

const script = fileURLToPath(import.meta.url);
const cases = ['single-call', 'round-trip', 'two-files'];
const tools = [{ name: 'read', description: 'Read the contents of a file.', parameters: {
  type: 'object', properties: { path: { type: 'string' } }, required: ['path'], additionalProperties: false,
} }];

export function validateCalls(response, files) {
  const calls = response.toolCalls ?? [];
  if (!Array.isArray(calls) || (response.finishReason === 'tool_use') !== (calls.length > 0)) {
    throw new Error('Tool calls and finish reason disagree');
  }
  const ids = new Set();
  for (const call of calls) {
    if (!call || typeof call.id !== 'string' || !call.id || ids.has(call.id) || call.name !== 'read'
      || !call.arguments || Object.keys(call.arguments).length !== 1
      || typeof call.arguments.path !== 'string' || !Object.hasOwn(files, call.arguments.path)) {
      throw new Error('Invalid read call: ' + JSON.stringify(call));
    }
    ids.add(call.id);
  }
  return calls;
}

async function checksum(filename) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(filename)) hash.update(chunk);
  return hash.digest('hex');
}

async function worker(directory, name) {
  const { configuration, fixtures } = await readJson(path.join(directory, 'input.json'));
  const log = (kind, data) => appendFileSync(path.join(directory, name + '.jsonl'),
    JSON.stringify({ timestamp: new Date().toISOString(), kind, data }) + '\n');
  let client, endpoint, run;
  let stage = 'initialization';
  const result = { name, passed: false, turns: 0 };
  log('case-start', { name });
  try {
    process.env.SIPP_NODE_BACKEND = 'cuda';
    delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
    const imported = await import('@sipphq/sipp-server');
    const native = imported.default ?? imported;
    if (native.getActiveBackend() !== 'cuda') throw new Error('Expected CUDA backend');
    client = new native.SippClient();
    const model = await client.models.add([configuration.artifactPath]);
    endpoint = await client.add('probe', native.Endpoint.local(model, {
      runtime: { context: { n_ctx: configuration.model.contextWindow } },
    }));
    const prompt = name === 'single-call' ? 'Use the read tool to read README.md.'
      : name === 'round-trip' ? 'Use the read tool to read README.md, then report its routing code.'
        : 'Use the read tool to read README.md and package.json, then report the routing code and the check command.';
    const messages = [{ role: 'user', content: prompt }];
    const inspected = new Set();
    const answeredIds = new Set();
    for (let turn = 1; turn <= 6; turn++) {
      result.turns = turn;
      const request = { messages, tools, emitTokens: true, options: { maxTokens: configuration.model.maxTokens } };
      log('request', { turn, request });
      stage = 'native-chat';
      run = client.chat({ ...request, endpoint });
      const response = run.response;
      void response.catch(() => {});
      for await (const batch of run.tokens) log('batch', { turn, kind: batch.kind, text: batch.text });
      const final = await response;
      log('response', { turn, ...final, endpoint: undefined });
      run = undefined;
      stage = 'call-validation';
      const calls = validateCalls(final, fixtures.files);
      if (calls.length) {
        if (name !== 'two-files' && (calls.length !== 1 || calls[0].arguments.path !== 'README.md')) {
          throw new Error('Expected exactly one read of README.md');
        }
        if (calls.some(call => answeredIds.has(call.id))) throw new Error('Reused an answered tool-call ID');
        if (name === 'single-call') { result.passed = true; break; }
        messages.push({ role: 'assistant', content: final.text, ...(final.thinking ? { thinking: final.thinking } : {}), toolCalls: calls });
        for (const call of calls) {
          answeredIds.add(call.id);
          inspected.add(call.arguments.path);
          const message = { role: 'tool', toolCallId: call.id, toolName: call.name, content: fixtures.files[call.arguments.path] };
          messages.push(message);
          log('tool-result', { turn, path: call.arguments.path, message });
        }
        if (name === 'round-trip' && turn === 1) messages.push({ role: 'user', content: 'What routing code was in the file?' });
      } else {
        stage = inspected.size ? 'result-use' : 'call-generation';
        const checks = {
          stopped: final.finishReason === 'stop',
          readReadme: inspected.has('README.md'),
          fact: final.text.includes(fixtures.fact),
          ...(name === 'two-files' ? { readPackage: inspected.has('package.json'), command: final.text.includes(fixtures.command) } : {}),
        };
        result.checks = checks;
        if (!Object.values(checks).every(Boolean)) throw new Error('Expected tool inspection and grounded final answer');
        result.passed = true;
        break;
      }
    }
    if (!result.passed) { stage = 'turn-limit'; throw new Error('Six inference turns exhausted'); }
  } catch (error) {
    result.failureStage = stage;
    result.error = error.stack ?? String(error);
    log('error', { stage, error: result.error });
    try { run?.cancel('caller_cancelled'); } catch { /* Retain the original failure. */ }
  } finally {
    log('case-result', result);
    try { if (endpoint) await client.remove('probe'); }
    catch (error) { result.passed = false; result.cleanupError = String(error); }
    log('case-complete', result);
  }
  process.exitCode = result.passed ? 0 : 1;
}

async function runCase(directory, name) {
  let timedOut = false, launchError;
  // Sipp maintains a cwd-local model registry. Keep it in ignored per-case state.
  const cwd = path.join(directory, name);
  await mkdir(cwd);
  const child = spawn(process.execPath, [script, '--worker', directory, name], { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
  child.stdout.on('data', data => appendFileSync(path.join(directory, name + '.stdout.log'), data));
  child.stderr.on('data', data => appendFileSync(path.join(directory, name + '.stderr.log'), data));
  const timer = setTimeout(() => { timedOut = true; child.kill(); }, 60000);
  const status = await new Promise(resolve => {
    child.once('error', error => { launchError = String(error); });
    child.once('close', (code, signal) => resolve({ code, signal }));
  });
  clearTimeout(timer);
  let records = [];
  try { records = (await readFile(path.join(directory, name + '.jsonl'), 'utf8')).trim().split('\n').filter(Boolean).map(JSON.parse); }
  catch (error) { launchError ??= String(error); }
  const completed = records.findLast(row => row.kind === 'case-complete')?.data;
  return { ...completed, name, passed: completed?.passed === true && status.code === 0 && !timedOut,
    timedOut, ...status, ...(launchError ? { launchError } : {}),
    ...(!completed ? { failureStage: timedOut ? 'timeout' : 'process-exit', lastRecord: records.at(-1) } : {}) };
}

async function main() {
  const api = await library();
  const development = await readJson(paths().development);
  const configuration = await api.readConfiguration(development.descriptor);
  const readiness = await api.inspectNativeReadiness(configuration);
  if (!readiness.ready) throw new Error(readiness.checks.filter(check => !check.ok).map(check => check.detail).join('\n'));
  const output = path.join(root, '.pi-warp/sipp-tool-probe');
  await mkdir(output, { recursive: true });
  const directory = await mkdtemp(path.join(output, 'run-'));
  const installed = path.join(root, 'node_modules/@sipphq');
  const manifest = await readJson(path.join(root, 'vendor/sipp/manifest.json'));
  const installedHashes = Object.fromEntries(await Promise.all(Object.keys(manifest.files).map(async file => [file, await checksum(path.join(installed, file))])));
  const fact = 'relay-' + randomUUID();
  const command = 'npm run check-' + randomUUID().slice(0, 8);
  const fixtures = { fact, command, files: {
    'README.md': `# Parcel relay\nRouting code: ${fact}\nCheck command is defined in package.json.\n`,
    'package.json': JSON.stringify({ name: 'parcel-relay', scripts: { [command.slice('npm run '.length)]: 'node --check relay.js' } }),
  } };
  await writeJson(path.join(directory, 'input.json'), { configuration, fixtures });
  const report = { schema: 1, startedAt: new Date().toISOString(), configuration, manifest, installedHashes,
    artifactSha256: await checksum(configuration.artifactPath), node: process.version,
    wrapperEntry: fileURLToPath(import.meta.resolve('@sipphq/sipp-server')),
    limits: { caseTimeoutMs: 60000, inferenceTurns: 6 }, generation: { maxTokens: configuration.model.maxTokens, temperature: 'omitted', reasoning: 'omitted' },
    warning: 'Contains diagnostic requests and model outputs. No Pi/provider inference or real tool execution.', cases: [] };
  await writeJson(path.join(directory, 'report.json'), report);
  console.log(`Probe output: ${directory}`);
  for (const name of cases) {
    const result = await runCase(directory, name);
    report.cases.push(result);
    await writeJson(path.join(directory, 'report.json'), report);
    console.log(`${name}: ${result.passed ? 'PASS' : 'FAIL'}${result.failureStage ? ' (' + result.failureStage + ')' : ''}`);
  }
  report.passed = report.cases.every(result => result.passed);
  report.finishedAt = new Date().toISOString();
  report.nextBoundary = report.passed ? 'Replay the captured repository request directly through Sipp.'
    : 'Stay below Pi: inspect the first failing Sipp operation against template/reference inference.';
  await writeJson(path.join(directory, 'report.json'), report);
  console.log(report.nextBoundary);
  process.exitCode = report.passed ? 0 : 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === script) {
  const action = process.argv[2] === '--worker' ? worker(process.argv[3], process.argv[4]) : main();
  action.catch(error => { console.error(error); process.exitCode = 1; });
}
