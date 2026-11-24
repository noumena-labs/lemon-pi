import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { createAgentSession, DefaultResourceLoader, SessionManager, SettingsManager } from '@earendil-works/pi-coding-agent';
import type { WarpRequest } from '../src/runtime/types.js';
import { readCatalog } from '../src/provider/catalog.js';
import { registerWarpCatalog } from '../src/provider/management.js';
import { toPiModel } from '../src/provider/models.js';
import { FakeRuntime, type Step } from './fake-runtime.js';
import { writeUmaFixture } from './uma-fixture.js';

/** Scripted inference: the latest message decides the next step, so Pi's real tools run between turns. */
class ScriptedRuntime extends FakeRuntime {
  script: (request: WarpRequest) => { steps: Step[]; stopReason: 'stop' | 'toolUse' } = () => ({ steps: [{ type: 'text', delta: 'Hello.' }], stopReason: 'stop' });
  override async generate(request: WarpRequest, options: Parameters<FakeRuntime['generate']>[1]) {
    const next = this.script(request);
    this.steps = next.steps;
    this.result = { stopReason: next.stopReason, usage: { inputTokens: 100, outputTokens: 10 } };
    return super.generate(request, options);
  }
}
/** The file view a tiny window's request ends with, after the message the script answers. */
const isView = (message: WarpRequest['messages'][number]) => message.role === 'user' && message.content.some(part => part.type === 'text' && part.text.startsWith('[Warp file view'));
/** A tiny window's list of the steps taken, in place of earlier replies and results. */
const isSteps = (message: WarpRequest['messages'][number]) => message.role === 'user' && message.content.some(part => part.type === 'text' && part.text.startsWith('[Warp: your steps'));
const lastText = (request: WarpRequest) => {
  const last = [...request.messages].reverse().find(message => !isView(message));
  const text = last?.content.map(part => part.type === 'text' ? part.text : '').join('') ?? '';
  return last?.role === 'toolResult' || last && isSteps(last) ? `tool:${text}` : text;
};

it('runs Pi read and edit tools through the production registration, aborts and recovers', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'warp-session-'));
  const runtime = new ScriptedRuntime();
  let session: Awaited<ReturnType<typeof createAgentSession>>['session'] | undefined;
  try {
    const filename = path.join(directory, 'agent/extensions/warp.json');
    await mkdir(path.dirname(filename), { recursive: true });
    await writeUmaFixture(path.join(directory, 'model.uma'), { tools: true });
    await writeFile(filename, JSON.stringify({ version: 2, models: [{ id: 'session-fixture', artifactPath: '../../model.uma', contextWindow: 8192 }] }));
    await writeFile(path.join(directory, 'message.txt'), 'The marker is violet-comet-42.\n');
    await writeFile(path.join(directory, 'greeting.js'), 'export const greeting = "Hello";\n');
    const catalog = await readCatalog(filename);
    const settings = SettingsManager.inMemory({ compaction: { enabled: false }, retry: { enabled: false } });
    const loader = new DefaultResourceLoader({ cwd: directory, agentDir: directory, settingsManager: settings,
      noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
      extensionFactories: [pi => { registerWarpCatalog(pi, filename, catalog, undefined, { runtimeFactory: () => runtime }); }] });
    await loader.reload();
    expect(loader.getExtensions().errors).toEqual([]);
    ({ session } = await createAgentSession({ cwd: directory, agentDir: directory, resourceLoader: loader,
      sessionManager: SessionManager.inMemory(directory), settingsManager: settings, model: toPiModel(catalog.configurations[0]!.model), tools: ['read', 'edit'] }));
    await session.bindExtensions({});

    runtime.script = request => lastText(request).startsWith('tool:')
      ? { steps: [{ type: 'text', delta: `File says: ${lastText(request).slice(5).trim()}` }], stopReason: 'stop' }
      : { steps: [{ type: 'tool-call', id: 'read-1', name: 'read', arguments: { path: 'message.txt' } }], stopReason: 'toolUse' };
    await session.prompt('Read message.txt.');
    expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop' });
    expect(JSON.stringify(session.messages.at(-1))).toContain('violet-comet-42');

    runtime.script = request => lastText(request).startsWith('tool:')
      ? { steps: [{ type: 'text', delta: 'Edited.' }], stopReason: 'stop' }
      : { steps: [{ type: 'tool-call', id: 'edit-1', name: 'edit', arguments: { path: 'greeting.js', edits: [{ oldText: 'Hello', newText: 'Hi' }] } }], stopReason: 'toolUse' };
    await session.prompt('Change Hello to Hi in greeting.js.');
    expect(await readFile(path.join(directory, 'greeting.js'), 'utf8')).toBe('export const greeting = "Hi";\n');
    // The 8,192-token window is tiny: the steps taken, then the view of the file the edit changed.
    expect(isSteps(runtime.requests.at(-1)!.messages.at(-2)!)).toBe(true);
    expect(JSON.stringify(runtime.requests.at(-1)!.messages.at(-2))).toContain('2. edit greeting.js: replaced \\"Hello\\" (1 line now) → done');
    expect(isView(runtime.requests.at(-1)!.messages.at(-1)!)).toBe(true);
    expect(JSON.stringify(runtime.requests.at(-1)!.messages.at(-1))).toContain('greeting.js (2 lines): syntax OK');

    runtime.script = () => ({ steps: [{ type: 'text', delta: 'One, ' }, { type: 'delay', ms: 10_000 }, { type: 'text', delta: 'two.' }], stopReason: 'stop' });
    const running = session.prompt('Count slowly.');
    await new Promise(resolve => setTimeout(resolve, 100));
    await session.abort();
    await running;
    expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'aborted' });

    runtime.script = () => ({ steps: [{ type: 'text', delta: 'Recovered.' }], stopReason: 'stop' });
    await session.prompt('Say hello.');
    expect(session.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'Recovered.' }] });
  } finally {
    session?.dispose();
    await runtime.dispose();
    if (path.dirname(directory) !== path.resolve(tmpdir()) || !path.basename(directory).startsWith('warp-session-')) throw new Error('Unsafe temporary path');
    await rm(directory, { recursive: true, force: true });
  }
}, 30_000);
