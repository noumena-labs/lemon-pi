/** Native contract pi-warp relies on: exact usage, and an overflow error stock Pi recognises, on an endpoint that survives it. */
import assert from 'node:assert/strict';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { ensureSippInstalled } from './install-sipp.mjs';
import { paths } from './environment.mjs';
await ensureSippInstalled();
process.env.SIPP_NODE_BACKEND = 'cuda';
const imported = await import('@sipphq/sipp-server');
const { SippClient, Endpoint } = imported.default ?? imported;
const descriptor = JSON.parse(await readFile(paths().descriptor, 'utf8'));
const context = 8192;
const client = new SippClient();
const model = await client.models.add([descriptor.artifactPath]);
const endpoint = await client.add('budget', Endpoint.local(model, { runtime: { context: { n_ctx: context } } }));
const report = { artifact: descriptor.artifactPath, context, passed: false };
try {
  const request = { endpoint, messages: [{ role: 'system', content: 'Be concise.' }, { role: 'user', content: 'Say hello.' }], reasoning: false, options: { maxTokens: 32 } };
  const { inputTokens } = await client.prepareChat(request);
  const atBoundary = await client.chat({ ...request, options: { maxTokens: context - inputTokens } }).response;
  assert.equal(atBoundary.usage.inputTokens, inputTokens);
  await assert.rejects(client.chat({ ...request, options: { maxTokens: context - inputTokens + 1 } }).response, error => {
    assert.equal(error.code, 'context_length_exceeded');
    assert.match(error.message, /context[_ ]length[_ ]exceeded/i);
    assert.deepEqual([error.inputTokens, error.contextWindow], [inputTokens, context]);
    return true;
  });
  const afterOverflow = await client.chat(request).response;
  assert.equal(afterOverflow.usage.totalTokens, afterOverflow.usage.inputTokens + afterOverflow.usage.outputTokens);
  Object.assign(report, { inputTokens, usage: afterOverflow.usage, passed: true });
  console.log(JSON.stringify(report));
} finally {
  await client.remove('budget');
  await mkdir(new URL('../.pi-warp/context-budget/', import.meta.url), { recursive: true });
  await writeFile(new URL('../.pi-warp/context-budget/native.json', import.meta.url), JSON.stringify(report, null, 2));
}
