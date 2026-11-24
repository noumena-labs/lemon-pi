import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import type { AssistantMessage } from '@earendil-works/pi-ai';
import { createAgentSession, DefaultResourceLoader, SessionManager, SettingsManager } from '@earendil-works/pi-coding-agent';
import { readCatalog } from '../src/provider/catalog.js';
import { registerWarpCatalog } from '../src/provider/management.js';
import { compactionSettings, toPiModel } from '../src/provider/models.js';
import { FakeRuntime } from './fake-runtime.js';
import { writeUmaFixture } from './uma-fixture.js';

type AssistantContent = AssistantMessage['content'];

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
  await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'compaction-fixture', artifactPath: '../../model.uma', contextWindow: 19456 }] }));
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

it('stock Pi drops a response that filled the window, compacts and retries it', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'warp-compaction-'));
  const runtime = new FakeRuntime();
  let normalCalls = 0, summaryCalls = 0;
  const generate = runtime.generate.bind(runtime);
  runtime.generate = async (request, options) => {
    if (runtime.requests.length >= 10) throw new Error('Fixture exceeded its request limit');
    if (request.systemPrompt?.includes('characters of summary prose')) {
      summaryCalls++;
      runtime.steps = [{ type: 'text', delta: 'Checkpoint: fixture.txt was read twice; write the report next.' }];
      runtime.result = { stopReason: 'stop', usage: { inputTokens: 2000, outputTokens: 20 } };
    } else if (++normalCalls <= 2) {
      runtime.steps = [{ type: 'tool-call', id: `read-${normalCalls}`, name: 'read', arguments: { path: 'fixture.txt' } }];
      runtime.result = { stopReason: 'toolUse', usage: { inputTokens: 2000 * normalCalls, outputTokens: 100 } };
    } else if (normalCalls === 3) {
      // Reasoning that ran until the window was full: far past the compaction reserve, so no limit stopped it.
      runtime.steps = [{ type: 'thinking', delta: 'Drafting the whole report in reasoning. '.repeat(400) }];
      runtime.result = { stopReason: 'length', usage: { inputTokens: 6000, outputTokens: 13456 } };
    } else {
      runtime.steps = [{ type: 'text', delta: 'Report written.' }];
      runtime.result = { stopReason: 'stop', usage: { inputTokens: 3000, outputTokens: 4 } };
    }
    return generate(request, options);
  };
  const filename = path.join(directory, 'agent/extensions/warp.json');
  await mkdir(path.dirname(filename), { recursive: true });
  await writeUmaFixture(path.join(directory, 'model.uma'), { tools: true, thinking: true });
  await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'window-fixture', artifactPath: '../../model.uma', contextWindow: 19456 }] }));
  const catalog = await readCatalog(filename);
  const model = catalog.configurations[0]!.model;
  const settings = SettingsManager.inMemory({ compaction: { enabled: true, reserveTokens: 8960, keepRecentTokens: 1000 }, retry: { enabled: false } });
  const loader = new DefaultResourceLoader({ cwd: directory, agentDir: directory, settingsManager: settings,
    noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    extensionFactories: [pi => { registerWarpCatalog(pi, filename, catalog, undefined, { runtimeFactory: () => runtime }); }] });
  let session: Awaited<ReturnType<typeof createAgentSession>>['session'] | undefined;
  try {
    await writeFile(path.join(directory, 'fixture.txt'), 'Source evidence.\n'.repeat(250));
    await loader.reload();
    ({ session } = await createAgentSession({ cwd: directory, agentDir: directory, resourceLoader: loader,
      sessionManager: SessionManager.inMemory(directory), settingsManager: settings, model: toPiModel(model), thinkingLevel: 'high', tools: ['read'] }));
    await session.bindExtensions({});
    await session.prompt('Read fixture.txt twice, then write a report.');
    expect(normalCalls).toBe(4);
    expect(summaryCalls).toBe(1);
    expect(runtime.requests.filter(request => !request.systemPrompt?.includes('characters of summary prose')).map(request => request.maxTokens)).toEqual([undefined, undefined, undefined, undefined]);
    expect(JSON.stringify(runtime.requests.at(-1)!.messages)).not.toContain('Drafting the whole report');
    expect(session.messages.some(message => message.role === 'custom')).toBe(false);
    expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Report written.' }] });
  } finally {
    session?.dispose();
    await runtime.dispose();
    if (path.dirname(directory) !== path.resolve(tmpdir()) || !path.basename(directory).startsWith('warp-compaction-')) throw new Error('Unsafe temporary path');
    await rm(directory, { recursive: true, force: true });
  }
});

it('finds history to summarise after a checkpoint in a small fitted window', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'warp-compaction-'));
  const runtime = new FakeRuntime([{ type: 'text', delta: 'Checkpoint: the review continues from the kept tool calls.' }]);
  const filename = path.join(directory, 'agent/extensions/warp.json');
  await mkdir(path.dirname(filename), { recursive: true });
  await writeUmaFixture(path.join(directory, 'model.uma'), { tools: true, thinking: true });
  await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'small-window', artifactPath: '../../model.uma', contextWindow: 9216 }] }));
  const catalog = await readCatalog(filename);
  const model = catalog.configurations[0]!.model;
  // The shape of a session that overflowed a 9,216-token window: the previous checkpoint kept one long reply,
  // and the tool calls after it stayed below a quarter of the window while the prompt grew.
  const seed = () => {
    const manager = SessionManager.inMemory(directory);
    const usage = { input: 4000, output: 100, cacheRead: 0, cacheWrite: 0, totalTokens: 4100, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
    const assistant = (content: AssistantContent, stopReason: 'stop' | 'toolUse' | 'length') => manager.appendMessage({ role: 'assistant', content, api: 'warp-local', provider: 'warp', model: model.id, usage, stopReason, timestamp: Date.now() });
    manager.appendMessage({ role: 'user', content: 'Review the repository.', timestamp: Date.now() });
    const kept = assistant([{ type: 'text', text: 'Findings so far. '.repeat(410) }], 'length');
    manager.appendCompaction('Earlier review checkpoint.', kept, 6152);
    for (let call = 1; call <= 3; call++) {
      assistant([{ type: 'text', text: (call === 1 ? 'Reasoned plan for the next file. '.repeat(160) : 'Next file.') }, { type: 'toolCall', id: `read-${call}`, name: 'read', arguments: { path: `file-${call}.ts` } }], 'toolUse');
      manager.appendMessage({ role: 'toolResult', toolCallId: `read-${call}`, toolName: 'read', content: [{ type: 'text', text: `export const value${call} = ${call};\n`.repeat(call === 3 ? 20 : 2) }], isError: false, timestamp: Date.now() });
    }
    return manager;
  };
  const open = async (settings: SettingsManager) => {
    const loader = new DefaultResourceLoader({ cwd: directory, agentDir: directory, settingsManager: settings,
      noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
      extensionFactories: [pi => { registerWarpCatalog(pi, filename, catalog, undefined, { runtimeFactory: () => runtime }); }] });
    await loader.reload();
    const { session } = await createAgentSession({ cwd: directory, agentDir: directory, resourceLoader: loader,
      sessionManager: seed(), settingsManager: settings, model: toPiModel(model), thinkingLevel: 'high', tools: ['read'] });
    await session.bindExtensions({});
    return session;
  };
  const sessions: Awaited<ReturnType<typeof open>>[] = [];
  try {
    // A quarter of the window keeps everything after the previous checkpoint's tail: Pi finds nothing to summarise.
    const quarter = await open(SettingsManager.inMemory({ compaction: { enabled: true, reserveTokens: 5760, keepRecentTokens: 2304 }, retry: { enabled: false } }));
    sessions.push(quarter);
    await expect(quarter.compact()).rejects.toThrow('Nothing to compact');
    const warp = await open(SettingsManager.inMemory({ compaction: { enabled: true, ...compactionSettings(model.contextWindow) }, retry: { enabled: false } }));
    sessions.push(warp);
    await warp.compact();
    const checkpoints = warp.sessionManager.getBranch().filter(entry => entry.type === 'compaction');
    expect(checkpoints).toHaveLength(2);
    expect(checkpoints[1]).toMatchObject({ summary: expect.stringContaining('Checkpoint: the review continues') });
    // A 9,216-token window is tiny: its checkpoint wraps a short summary of the culled history.
    expect(checkpoints[1]).toMatchObject({ summary: expect.stringMatching(/^## Summary\nCheckpoint: the review continues/) });
    expect(runtime.requests.some(request => request.systemPrompt?.includes('memory of a coding agent'))).toBe(true);
  } finally {
    for (const session of sessions) session.dispose();
    await runtime.dispose();
    if (path.dirname(directory) !== path.resolve(tmpdir()) || !path.basename(directory).startsWith('warp-compaction-')) throw new Error('Unsafe temporary path');
    await rm(directory, { recursive: true, force: true });
  }
});
