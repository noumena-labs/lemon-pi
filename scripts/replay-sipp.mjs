import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { root, writeJson } from './environment.mjs';
import { library } from './doctor.mjs';

const filename = process.argv[2];
if (!filename) throw new Error('Usage: node scripts/replay-sipp.mjs <trace.jsonl>');
const records = (await readFile(filename, 'utf8')).trim().split('\n').map(JSON.parse);
const captured = records.find(row => row.kind === 'sipp-request');
if (!captured) throw new Error('No Sipp request in trace');
const configuration = captured.data.configuration;
const api = await library();
const readiness = await api.inspectNativeReadiness(configuration);
if (!readiness.ready) throw new Error(readiness.checks.filter(c => !c.ok).map(c => c.detail).join('\n'));
process.env.SIPP_NODE_BACKEND = 'cuda'; delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
const imported = await import('@sipphq/sipp-server');
const native = imported.default ?? imported;
if (native.getActiveBackend() !== 'cuda') throw new Error('Expected CUDA');
const client = new native.SippClient();
let endpoint, run, timer;
const report = { warning: 'Contains conversation and source-file content', trace: path.resolve(filename), configuration, request: captured.data.request, batches: [] };
try {
  const model = await client.models.add([configuration.artifactPath]);
  endpoint = await client.add('replay', native.Endpoint.local(model, { runtime: { context: { n_ctx: configuration.model.contextWindow } } }));
  run = client.chat({ ...captured.data.request, endpoint });
  timer = setTimeout(() => run.cancel('deadline_exceeded'), 30000);
  const response = run.response; void response.catch(() => {});
  for await (const batch of run.tokens) report.batches.push({ kind: batch.kind, text: batch.text });
  const final = await response;
  report.response = { ...final, endpoint: undefined };
} catch (error) { report.error = error.stack; process.exitCode = 1; }
finally {
  clearTimeout(timer); if (endpoint) await client.remove('replay');
  const output = path.join(root, '.pi-warp/traces', path.basename(filename) + '.replay.json');
  await writeJson(output, report);
  console.log(JSON.stringify({ output, response: report.response, error: report.error }));
}
