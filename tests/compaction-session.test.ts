import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { createAgentSession, DefaultResourceLoader, SessionManager, SettingsManager } from '@earendil-works/pi-coding-agent';
import { readCatalog } from '../src/provider/catalog.js';
import { registerWarpCatalog } from '../src/provider/management.js';
import { toPiModel } from '../src/provider/models.js';
import { FakeRuntime } from './fake-runtime.js';
import { writeUmaFixture } from './uma-fixture.js';

it('stock Pi stops a growing read loop on summary failure and resumes after manual compaction', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'warp-compaction-'));
  const runtime = new FakeRuntime();
  const checkpoint = 'Verified source finding; continue reviewing pending work. '.repeat(80);
  let failSummary = true, normalCalls = 0, summaryCalls = 0, splitSeen = false;
  const generate = runtime.generate.bind(runtime);
  runtime.generate = async (request, options) => {
    if (runtime.requests.length >= 10) throw new Error('Fixture exceeded its request limit');
    const summary = request.systemPrompt?.includes('characters of summary prose');
    if (summary) {
      summaryCalls++;
      runtime.steps = [{ type: 'text', delta: failSummary ? 'Partial checkpoint' : checkpoint }];
      runtime.result = { stopReason: failSummary ? 'length' : 'stop', usage: { inputTokens: 2000, outputTokens: failSummary ? request.maxTokens : 20 } };
    } else {
      normalCalls++;
      runtime.steps = [{ type: 'tool-call', id: `read-${normalCalls}`, name: 'read', arguments: { path: 'fixture.txt' } }];
      runtime.result = { stopReason: 'toolUse', usage: { inputTokens: 10000, outputTokens: 100 } };
    }
    return generate(request, options);
  };
  const filename = path.join(directory, 'agent/extensions/warp.json');
  await mkdir(path.dirname(filename), { recursive: true });
  await writeUmaFixture(path.join(directory, 'model.uma'), { tools: true, thinking: true });
  await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'compaction-fixture', artifactPath: '../../model.uma', contextWindow: 19456, maxTokens: 4864 }] }));
  const catalog = await readCatalog(filename);
  const model = catalog.configurations[0]!.model;
  const settings = SettingsManager.inMemory({ compaction: { enabled: true, reserveTokens: 8960, keepRecentTokens: 2000 }, retry: { enabled: false } });
  const loader = new DefaultResourceLoader({ cwd: directory, agentDir: directory, settingsManager: settings,
    noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    extensionFactories: [pi => {
      registerWarpCatalog(pi, filename, catalog, undefined, { runtimeFactory: () => runtime });
      pi.on('session_before_compact', async event => { splitSeen ||= event.preparation.isSplitTurn; });
    }] });
  let session: Awaited<ReturnType<typeof createAgentSession>>['session'] | undefined;
  try {
    await writeFile(path.join(directory, 'fixture.txt'), 'Source evidence.\n'.repeat(250));
    await loader.reload();
    expect(loader.getExtensions().errors).toEqual([]);
    ({ session } = await createAgentSession({ cwd: directory, agentDir: directory, resourceLoader: loader,
      sessionManager: SessionManager.inMemory(directory), settingsManager: settings, model: toPiModel(model), thinkingLevel: 'high', tools: ['read'] }));
    const errors: string[] = [];
    await session.bindExtensions({ onError: error => errors.push(error.error) });
    await session.prompt('Read fixture.txt and audit it.');
    expect(errors).toEqual([]);
    expect(normalCalls).toBe(2);
    expect(summaryCalls).toBe(2);
    expect(session.sessionManager.getBranch().filter(e => e.type === 'compaction')).toHaveLength(0);
    expect(session.sessionManager.getBranch().some(e => e.type === 'message' && e.message.role === 'toolResult')).toBe(true);
    // A fresh prompt has a fresh abort signal; it must still not reach native generation.
    await session.prompt('Continue.');
    expect(normalCalls).toBe(2);
    expect(summaryCalls).toBe(2);
    failSummary = false;
    await session.compact();
    expect(session.sessionManager.getBranch().filter(e => e.type === 'compaction')).toHaveLength(1);
    runtime.generate = async (request, options) => {
      const summary = request.systemPrompt?.includes('characters of summary prose');
      if (summary) summaryCalls++;
      else normalCalls++;
      const read = !summary && request.messages.at(-1)?.role === 'user';
      runtime.steps = summary ? [{ type: 'text', delta: checkpoint }] : read
        ? [{ type: 'tool-call', id: `read-${normalCalls}`, name: 'read', arguments: { path: 'fixture.txt' } }]
        : [{ type: 'text', delta: 'Audit complete.' }];
      runtime.result = { stopReason: read ? 'toolUse' : 'stop', usage: { inputTokens: 1000, outputTokens: summary ? 1000 : 20 } };
      return generate(request, options);
    };
    await session.prompt('Finish the audit.');
    expect(normalCalls).toBe(4);
    expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop' });
    expect(runtime.requests.at(-1)?.thinking).toBe('high');
    for (let index = 0; index < 2; index++) {
      await session.prompt(`Keep auditing. ${'Evidence from the next module. '.repeat(400)}`);
      await session.compact();
    }
    const checkpoints = session.sessionManager.getBranch().filter(e => e.type === 'compaction');
    expect(checkpoints).toHaveLength(3);
    expect(checkpoint.length).toBeGreaterThan(4000);
    expect(splitSeen).toBe(true);
    for (const checkpoint of checkpoints) {
      expect(checkpoint.summary).toContain('Verified source finding;');
      expect(checkpoint.details).toMatchObject({ readFiles: ['fixture.txt'] });
      expect(session.sessionManager.getBranch().some(e => e.id === checkpoint.firstKeptEntryId)).toBe(true);
    }
  } finally {
    session?.dispose();
    await runtime.dispose();
    if (path.dirname(directory) !== path.resolve(tmpdir()) || !path.basename(directory).startsWith('warp-compaction-')) throw new Error('Unsafe temporary path');
    await rm(directory, { recursive: true, force: true });
  }
});
