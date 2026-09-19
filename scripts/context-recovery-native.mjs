/** Stock Pi owns compaction. This drives a small window to its limit and requires the session to compact and carry on. */
import assert from 'node:assert/strict';
import { readFile, mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { PiRpc } from './pi-rpc.mjs';
import { root, build, paths } from './environment.mjs';
import { library } from './doctor.mjs';
await build();
const { compactionSettings } = await library();
const descriptor = JSON.parse(await readFile(paths().descriptor, 'utf8'));
const output = path.join(root, '.pi-warp/context-budget');
await mkdir(output, { recursive: true });
const contextWindow = 8192, maxTokens = 1024;
const workspace = await mkdtemp(path.join(output, 'rpc-'));
const agent = path.join(workspace, 'agent');
await mkdir(path.join(agent, 'extensions'), { recursive: true });
await writeFile(path.join(agent, 'extensions/warp.json'), JSON.stringify({ artifactPath: descriptor.artifactPath, contextWindow, maxTokens }));
await writeFile(path.join(agent, 'settings.json'), JSON.stringify({ compaction: { enabled: true, ...compactionSettings(contextWindow, maxTokens) }, retry: { enabled: false } }));
const cli = path.join(root, 'node_modules/@earendil-works/pi-coding-agent');
const rpc = new PiRpc([path.join(cli, 'dist/cli.js'), '--offline', '--no-extensions', '--no-skills', '--no-context-files', '--tools', 'read', '-e', path.join(root, 'extensions/warp.ts'), '--provider', 'warp', '--mode', 'rpc'],
  { cwd: workspace, env: { ...process.env, PI_CODING_AGENT_DIR: agent, WARP_TRACE_ID: `context-${Date.now()}`, PI_TELEMETRY: '0' } }, 300000);
const report = { contextWindow, workspace, piVersion: JSON.parse(await readFile(path.join(cli, 'package.json'), 'utf8')).version, turns: [], passed: false };
const turn = async message => {
  const after = rpc.events.length;
  await rpc.command('prompt', { message });
  await rpc.waitFor(event => event.type === 'agent_settled', after);
  const final = rpc.events.slice(after).filter(event => event.type === 'message_end' && event.message?.role === 'assistant').at(-1)?.message;
  report.turns.push({ stopReason: final?.stopReason, errorMessage: final?.errorMessage, usage: final?.usage });
  assert.equal(final?.stopReason, 'stop', final?.errorMessage);
};
try {
  const model = (await rpc.command('get_available_models')).models.find(model => model.provider === 'warp');
  assert.ok(model, 'Warp registration missing');
  assert.equal(model.contextWindow, contextWindow);
  await rpc.command('set_model', { provider: 'warp', modelId: model.id });
  const compactions = () => rpc.events.filter(event => event.type === 'compaction_end');
  for (let index = 0; index < 12 && !compactions().length; index++) {
    const records = Array.from({ length: 60 }, (_, line) => `Batch ${index} record ${line}: module-${line}.ts reviewed, accounting passed.`).join('\n');
    await turn(`Archived validation records follow. Reply with the single word READY. Do not use tools.\n${records}`);
  }
  report.compactions = compactions().map(({ reason, aborted, willRetry, errorMessage }) => ({ reason, aborted, willRetry, errorMessage }));
  assert.ok(compactions().some(event => event.result && !event.aborted), `Pi never compacted: ${JSON.stringify(report.compactions)}`);
  await turn('Reply with the single word READY. Do not use tools.');
  report.passed = true;
  console.log(`Stock Pi ${report.piVersion} compacted (${report.compactions.map(event => event.reason).join(', ')}) and continued at ${contextWindow}.`);
} catch (error) { report.error = error.stack; process.exitCode = 1; console.error(report.error); }
finally {
  await rpc.command('abort').catch(() => {});
  await rpc.close();
  report.stderr = rpc.stderr;
  await writeFile(path.join(output, 'recovery.json'), JSON.stringify(report, null, 2));
}
