import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { compact } from '@earendil-works/pi-coding-agent';
import type { ExtensionContext, SessionBeforeCompactEvent } from '@earendil-works/pi-coding-agent';
import { checkpointChars, fitCheckpoint, preparationForModel, registerWarpCompaction } from '../src/provider/compaction.js';
import { createWarpProvider } from '../src/provider/provider.js';
import { FakeRuntime } from './fake-runtime.js';
import { context, model as fixtureModel } from './fixtures.js';

const model = { ...fixtureModel, contextWindow: 19456, capabilities: { tools: true, thinking: true, thinkingSwitchable: true } };
const preparation = (): Parameters<typeof compact>[0] => ({
  firstKeptEntryId: 'kept', tokensBefore: 11032, isSplitTurn: false,
  messagesToSummarize: [{ role: 'user', content: 'Audit the source files. Preserve the pending findings.', timestamp: 1 }],
  turnPrefixMessages: [], previousSummary: 'Previously read old.ts.',
  fileOps: { read: new Set(['new.ts']), written: new Set(), edited: new Set() },
  settings: { enabled: true, reserveTokens: 8960, keepRecentTokens: 4864 },
});

function harness(runtime = new FakeRuntime([{ type: 'text', delta: 'Complete checkpoint.' }]), switchable = true, base: typeof model = model) {
  const configured = { ...base, capabilities: { ...base.capabilities, thinkingSwitchable: switchable } };
  const integration = createWarpProvider(runtime, configured);
  const piModel = integration.provider.getModels()[0]!;
  type Handler = (event: SessionBeforeCompactEvent, ctx: ExtensionContext) => Promise<{ compaction?: Awaited<ReturnType<typeof compact>>; cancel?: boolean } | void>;
  const handlers = new Map<string, Handler>();
  registerWarpCompaction({ on: ((name: string, handler: Handler) => handlers.set(name, handler)), getActiveTools: () => [], getAllTools: () => [] } as never, configured, integration);
  const abort = vi.fn(), notify = vi.fn();
  const ctx = { model: piModel, thinkingLevel: 'high', abort, ui: { notify }, getSystemPrompt: () => 'x'.repeat(1000) } as unknown as ExtensionContext;
  const event: SessionBeforeCompactEvent = { type: 'session_before_compact', preparation: preparation(), branchEntries: [], reason: 'threshold', willRetry: false, signal: new AbortController().signal };
  return { runtime, integration, piModel, event, ctx, abort, notify,
    run: () => handlers.get('session_before_compact')!(event, ctx),
    saved: () => handlers.get('session_compact')!(event, ctx),
    start: () => handlers.get('session_start')!(event, ctx),
    normal: () => integration.provider.streamSimple(piModel, context, { reasoning: 'high' }).result(),
  };
}

it('leaves prompt headroom when compacting after a switch to a small context', () => {
  const h = harness();
  h.event.preparation.settings = { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 };
  expect(preparationForModel(h.event, { ...model, contextWindow: 4096 }).settings)
    .toMatchObject({ reserveTokens: 2560, keepRecentTokens: 512 });
});

it.each(['manual', 'threshold', 'overflow'] as const)('uses stock Pi %s compaction with summary-only thinking disabled and preserves boundary and metadata', async reason => {
  const h = harness();
  h.event.reason = reason;
  h.event.branchEntries = [{ type: 'compaction', id: 'previous', parentId: null, timestamp: new Date().toISOString(), firstKeptEntryId: 'old', tokensBefore: 9000,
    summary: 'Old checkpoint', fromHook: true, details: { readFiles: ['old.ts'], modifiedFiles: ['changed.ts'] } }];
  const result = await h.run();
  expect(result?.compaction).toMatchObject({ firstKeptEntryId: 'kept', tokensBefore: 11032, details: { readFiles: ['new.ts', 'old.ts'], modifiedFiles: ['changed.ts'] } });
  // Four fifths of the reserve bound a summary; a normal turn is bounded by the window alone.
  expect(h.runtime.requests[0]).toMatchObject({ maxTokens: 0.8 * h.event.preparation.settings.reserveTokens, thinking: undefined, tools: [] });
  expect(h.runtime.requests[0]?.systemPrompt).toContain('4000 characters');
  await h.saved();
  await h.normal();
  expect(h.runtime.requests[1]).toMatchObject({ thinking: 'high', maxTokens: undefined });
  expect(h.event.preparation.fileOps.read.has('old.ts')).toBe(false);
});

it('leaves mandatory thinking at its native policy', async () => {
  const h = harness(undefined, false);
  await h.run();
  // Thinking could spend a limit before the summary is written, so it gets none.
  expect(h.runtime.requests[0]).toMatchObject({ thinking: 'high', maxTokens: undefined });
});

it('limits the summary of a model that has no thinking', async () => {
  const h = harness(undefined, false, { ...model, capabilities: { ...model.capabilities, thinking: false } });
  await h.run();
  expect(h.runtime.requests[0]).toMatchObject({ thinking: undefined, maxTokens: 0.8 * h.event.preparation.settings.reserveTokens });
});

it('trims a small window\'s checkpoint to an eighth of the window, oldest completed items and decisions first', () => {
  const items = (name: string, n: number) => Array.from({ length: n }, (_, i) => `- ${name} ${String(i + 1).padStart(2, '0')}: ${'detail '.repeat(13)}`);
  const checkpoint = ['## Goal', 'Build wordfreq.html in parts.', '', '## Constraints & Preferences', ...items('constraint', 4), '', '## Progress', '### Done', ...items('done', 12),
    '', '### In Progress', '- [ ] Part 3: update loop.', '', '### Blocked', '- None.', '', '## Key Decisions', ...items('decision', 8), '', '## Next Steps', '1. Replace //__PART3__ with Part 3.', '',
    '## Critical Context', ...items('fact', 9), '- fact 10: markers', '  - //__PART3__ ends the file'].join('\n');
  const fitted = fitCheckpoint(checkpoint, checkpointChars(6144), 6144);
  expect(fitted.length).toBeLessThanOrEqual(checkpointChars(6144));
  // The newest completed item stays; the oldest decisions go next; the rest is whole.
  expect(fitted).toContain('### Done\n- [… 11 items cut to fit the 6,144-token window]\n- done 12');
  expect(fitted).toMatch(/## Key Decisions\n- \[… \d items cut to fit the 6,144-token window\]\n/);
  expect(fitted).toContain('- decision 08');
  expect(fitted).not.toContain('- decision 01');
  for (const kept of ['## Goal\nBuild wordfreq.html in parts.', '### In Progress\n- [ ] Part 3: update loop.', '### Blocked\n- None.', '## Next Steps\n1. Replace //__PART3__ with Part 3.', '- constraint 04', '- fact 10: markers\n  - //__PART3__ ends the file'])
    expect(fitted).toContain(kept);
  // A checkpoint within its share, or not in Pi's format, is left as it is.
  expect(fitCheckpoint(checkpoint, checkpoint.length, 6144)).toBe(checkpoint);
  expect(fitCheckpoint('x'.repeat(5000), 2304, 6144)).toBe('x'.repeat(5000));
  // Past the decisions, the last facts go, then the last constraints, keeping a few of each.
  const tight = fitCheckpoint(checkpoint, 1200, 6144);
  expect(tight).not.toContain('decision');
  expect(tight).toContain('- fact 04');
  expect(tight).not.toContain('- fact 10');
  expect(tight).toContain('### In Progress\n- [ ] Part 3: update loop.');
});

it('keeps a repeated item once, before it drops any other item', () => {
  const checkpoint = (done: string[]) => ['## Goal', 'Build it.', '', '## Progress', '### Done', ...done, '', '## Next Steps', '1. Next part.'].join('\n');
  const once = ['- [x] Step 1.', '- [x] Step 2.\n  - with a detail', '- [x] Step 3.'];
  const repeated = checkpoint([...once, ...once, ...once]);
  expect(fitCheckpoint(repeated, repeated.length, 65536)).toBe(checkpoint(once));
  expect(fitCheckpoint(repeated, checkpoint(once).length, 65536)).toBe(checkpoint(once));
});

it('keeps the repeated lines of code in a summary', () => {
  const code = ['## Critical Context', '- The parser:', '```js', 'function a() {', '}', 'function b() {', '}', '```', '- Its output:', '```', '- 1', '- 1', '```', 'exit 0', 'exit 0'].join('\n');
  expect(fitCheckpoint(code, code.length, 65536)).toBe(code);
});

it('trims a small window\'s summary before Pi saves it', async () => {
  const long = ['## Goal', 'Build it.', '## Progress', '### Done', ...Array.from({ length: 600 }, (_, i) => `- [x] Step ${i}.`), '### In Progress', '- [ ] Next part.'].join('\n');
  const h = harness(new FakeRuntime([{ type: 'text', delta: long }]));
  const summary = (await h.run())?.compaction?.summary ?? '';
  expect(long.length).toBeGreaterThan(checkpointChars(model.contextWindow));
  expect(summary).toContain('- [x] Step 599.');
  expect(summary).not.toContain('- [x] Step 0.');
  expect(summary).toContain('### In Progress\n- [ ] Next part.');
  expect(h.runtime.requests[0]?.systemPrompt).toContain('list only the latest 3 items under Done');
  // A large window's share holds all of it.
  const large = harness(new FakeRuntime([{ type: 'text', delta: long }]), true, { ...model, contextWindow: 65536 });
  expect((await large.run())?.compaction?.summary).toContain('- [x] Step 0.');
  expect(large.runtime.requests[0]?.systemPrompt).not.toContain('latest 3 items');
});

it('trims a large window\'s summary to an eighth of the window too', async () => {
  const contextWindow = 65536, long = ['## Goal', 'Build it.', '## Progress', '### Done', ...Array.from({ length: 3000 }, (_, i) => `- [x] Step ${i}.`), '## Next Steps', '1. Next part.'].join('\n');
  const summary = (await harness(new FakeRuntime([{ type: 'text', delta: long }]), true, { ...model, contextWindow }).run())?.compaction?.summary ?? '';
  expect(long.length).toBeGreaterThan(checkpointChars(contextWindow));
  expect(summary.slice(0, summary.indexOf('\n\n<read-files>')).length).toBeLessThanOrEqual(checkpointChars(contextWindow));
  expect(summary).toContain('- [x] Step 2999.\n## Next Steps\n1. Next part.');
});

it('states what a small window\'s written files hold on disk in the checkpoint, within its share', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'warp-state-'));
  await writeFile(join(cwd, 'game.js'), 'function draw() { burst(); }\nfunction update(dt) { /* STUB: move the balls */ }\n');
  const long = ['## Goal', 'Build it.', '## Progress', '### Done', ...Array.from({ length: 600 }, (_, i) => `- [x] Step ${i}.`), '### In Progress', '- [ ] Part 2.'].join('\n');
  const h = harness(new FakeRuntime([{ type: 'text', delta: long }]));
  (h.ctx as { cwd: string }).cwd = cwd;
  // The write is in the history Pi keeps, which its file lists leave out.
  h.event.branchEntries = [{ type: 'message', id: 'write', parentId: null, timestamp: new Date().toISOString(),
    message: { role: 'assistant', content: [{ type: 'toolCall', id: 'call-1', name: 'write', arguments: { path: 'game.js', content: 'function draw() { burst(); }\nfunction update(dt) { /* STUB: move the balls */ }\n' } }] } } as never];
  const summary = (await h.run())?.compaction?.summary ?? '';
  expect(summary.slice(summary.indexOf('\n\n## File State'))).toBe('\n\n## File State\n[Warp file view, read from disk now]\ngame.js (2 lines): syntax OK\n1: function draw() { burst(); }\n'
    + 'STUB lines at 2, exactly as on disk (each is the whole oldText of an edit):\nfunction update(dt) { /* STUB: move the balls */ }');
  // The summary gives up the room the file state takes; Pi's file lists come on top.
  const prose = summary.slice(0, summary.indexOf('\n\n<read-files>'));
  const state = summary.slice(summary.indexOf('\n\n## File State'));
  expect(prose.length + state.length).toBeLessThanOrEqual(checkpointChars(model.contextWindow));
  expect(h.runtime.requests[0]?.systemPrompt).toContain('Under In Progress, list the parts of each file still to write or fill.');
  // A large window states nothing.
  const large = harness(new FakeRuntime([{ type: 'text', delta: 'Checkpoint.' }]), true, { ...model, contextWindow: 65536 });
  (large.ctx as { cwd: string }).cwd = cwd;
  large.event.preparation.fileOps.written.add('game.js');
  expect((await large.run())?.compaction?.summary).not.toContain('File State');
});

it.each([19456, 65536])('keeps a cut-off checkpoint to its last complete line in a %i-token window', async contextWindow => {
  const checkpoint = '## Goal\nBuild wordfreq.html.\n\n## Next Steps\n1. Write part 7.\n- `slow` is a seconds timer; `freeze';
  const runtime = new FakeRuntime([{ type: 'text', delta: checkpoint }], { stopReason: 'length' });
  const h = harness(runtime, true, { ...model, contextWindow });
  const summary = (await h.run())?.compaction?.summary;
  expect(runtime.requests).toHaveLength(1);
  expect(summary).toContain('[This checkpoint was cut off at its output limit]\n\n## Goal\nBuild wordfreq.html.\n\n## Next Steps\n1. Write part 7.\n\n<read-files>');
  expect(summary).not.toContain('`freeze');
  expect(h.abort).not.toHaveBeenCalled();
  expect(h.notify).toHaveBeenCalledExactlyOnceWith(expect.stringContaining('cut off at its output limit'), 'warning');
});

it('takes the sections a cut-off checkpoint did not reach from the one before it', async () => {
  const start = '## Goal\nBuild it.\n\n## Progress\n### Done\n- [x] Part 1.';
  const rest = '### In Progress\n- [ ] Part 2.\n\n### Blocked\n- None.\n\n## Key Decisions\n- One file.\n\n## Next Steps\n1. Write part 2.\n\n## Critical Context\n- Port 80.';
  // Repeats Done until the limit; the second one stops right after the next heading.
  for (const written of [`${start}\n${'- [x] Part 2.\n'.repeat(500)}- [x] Pa`, `${start}\n- [x] Part 2.\n\n### In Progress\n- [ ] Pa`]) {
    const h = harness(new FakeRuntime([{ type: 'text', delta: written }], { stopReason: 'length' }));
    h.event.preparation.previousSummary = `${start}\n\n${rest}\n\n---\n\n**Turn Context (split turn):**\n\n## Original Request\nOld request.\n\n<read-files>\nold.ts\n</read-files>`;
    expect((await h.run())?.compaction?.summary).toBe('[This checkpoint was cut off at its output limit]\n[From "### In Progress" on, this is the checkpoint before it and may be out of date]\n\n'
      + `${start}\n- [x] Part 2.\n\n${rest}\n\n<read-files>\nnew.ts\n</read-files>`);
  }
});

it.each(['length', 'empty', 'error', 'tool'] as const)('stops after %s failure, gates normal generation, and allows manual recovery', async failure => {
  const runtime = new FakeRuntime(failure === 'error' ? [{ type: 'error', message: 'native failed' }] : failure === 'tool'
    ? [{ type: 'tool-call', id: 'call', name: 'read', arguments: { path: 'x' } }]
    : [{ type: 'text', delta: failure === 'empty' ? '' : 'Partial checkpoint' }],
  { stopReason: failure === 'length' ? 'length' : failure === 'tool' ? 'toolUse' : 'stop' });
  // A cut-off checkpoint with no complete line has nothing to keep.
  const h = harness(runtime);
  expect(await h.run()).toEqual({ cancel: true });
  expect(runtime.requests).toHaveLength(1);
  expect(h.abort).toHaveBeenCalledOnce();
  expect((await h.normal()).errorMessage).toContain('Run /compact');
  expect(runtime.requests).toHaveLength(1);
  runtime.steps = [{ type: 'text', delta: 'Recovered.' }]; runtime.result = { stopReason: 'stop' };
  h.event.reason = 'manual';
  expect((await h.run())?.compaction?.summary).toContain('Recovered.');
  // Returning a proposed checkpoint does not unlock generation until Pi saves it.
  expect((await h.normal()).stopReason).toBe('error');
  await h.saved();
  expect((await h.normal()).stopReason).toBe('stop');
});

it('cancels without retry or warning and clears the gate on session replacement', async () => {
  const h = harness();
  h.event.signal = AbortSignal.abort();
  expect(await h.run()).toEqual({ cancel: true });
  expect(h.runtime.requests).toHaveLength(0);
  expect(h.notify).not.toHaveBeenCalled();
  expect((await h.normal()).stopReason).toBe('error');
  await h.start();
  expect((await h.normal()).stopReason).toBe('stop');
});

it.each([false, true])('accepts complete prose beyond the target without truncation or retry (split=%s)', async split => {
  const checkpoint = 'Verified finding. '.repeat(250);
  const h = harness(new FakeRuntime([{ type: 'text', delta: checkpoint }]));
  h.event.preparation.isSplitTurn = split;
  if (split) h.event.preparation.turnPrefixMessages = [{ role: 'user', content: 'More work.', timestamp: 2 }];
  expect(checkpoint.length).toBeGreaterThan(4000);
  const summary = (await h.run())?.compaction?.summary;
  expect(summary?.split(checkpoint)).toHaveLength(split ? 3 : 2);
  expect(h.runtime.requests).toHaveLength(split ? 2 : 1);
  expect(h.abort).not.toHaveBeenCalled();
  expect(h.notify).not.toHaveBeenCalled();
  await h.saved();
  expect((await h.normal()).stopReason).toBe('stop');
});

it('divides the prose target across history and turn prefix, applying instructions to both', async () => {
  const h = harness();
  h.event.preparation.isSplitTurn = true;
  h.event.preparation.turnPrefixMessages = [{ role: 'user', content: 'More work.', timestamp: 2 }];
  expect((await h.run())?.compaction?.summary).toContain('Turn Context');
  expect(h.runtime.requests).toHaveLength(2);
  expect(h.runtime.requests.every(r => r.systemPrompt?.includes('2000 characters'))).toBe(true);
});

it('leaves other active models to their own compaction policy', async () => {
  const h = harness();
  h.ctx.model = { ...h.piModel, provider: 'other' };
  expect(await h.run()).toBeUndefined();
  expect(h.runtime.requests).toHaveLength(0);
});

it('cancels during generation without saving a partial checkpoint or retrying', async () => {
  const runtime = new FakeRuntime([{ type: 'delay', ms: 1000 }, { type: 'text', delta: 'Too late.' }]);
  const h = harness(runtime);
  const controller = new AbortController();
  h.event.signal = controller.signal;
  const result = h.run();
  await new Promise(resolve => setTimeout(resolve, 10));
  controller.abort();
  expect(await result).toEqual({ cancel: true });
  expect(runtime.requests).toHaveLength(1);
  expect(h.notify).not.toHaveBeenCalled();
});

it('summary and normal requests share the native generation lease', async () => {
  const h = harness(new FakeRuntime([{ type: 'delay', ms: 30 }, { type: 'text', delta: 'Summary.' }]));
  const summary = h.run();
  expect((await h.normal()).errorMessage).toContain('already running');
  expect((await summary)?.compaction).toBeDefined();
  expect(h.runtime.requests).toHaveLength(1);
});

describe('a tiny window', () => {
  const tiny = { ...model, contextWindow: 6144 };
  const entry = (id: string, message: unknown) => ({ type: 'message', id, parentId: null, timestamp: new Date().toISOString(), message }) as never;
  const setUp = async (reason: SessionBeforeCompactEvent['reason']) => {
    const cwd = await mkdtemp(join(tmpdir(), 'warp-tiny-'));
    await writeFile(join(cwd, 'game.js'), 'function draw() { burst(); }\nfunction update(dt) { /* STUB: move the balls */ }\ndraw(); update(0);\n');
    const h = harness(new FakeRuntime([{ type: 'text', delta: 'A summary nobody asked for.' }]), true, tiny);
    (h.ctx as { cwd: string }).cwd = cwd;
    h.event.reason = reason;
    h.event.branchEntries = [
      entry('ask', { role: 'user', content: 'Build wordfreq in game.js.', timestamp: 1 }),
      entry('write', { role: 'assistant', stopReason: 'toolUse', content: [{ type: 'thinking', thinking: 'Plan the parser and the tokens.' }, { type: 'text', text: 'Writing it.' },
        { type: 'toolCall', id: 'call-1', name: 'write', arguments: { path: 'game.js', content: 'function draw() {\n  burst();\n}\nfunction update(dt) { /* STUB: move the balls */ }' } }], timestamp: 2 }),
      entry('wrote', { role: 'toolResult', toolCallId: 'call-1', toolName: 'write', content: [{ type: 'text', text: 'Successfully wrote to game.js' }], isError: false, timestamp: 3 }),
      entry('edit', { role: 'assistant', stopReason: 'toolUse', content: [{ type: 'toolCall', id: 'call-2', name: 'edit', arguments: { path: 'game.js', edits: [{ oldText: 'draw()', newText: 'paint()' }] } }], timestamp: 4 }),
      entry('missed', { role: 'toolResult', toolCallId: 'call-2', toolName: 'edit', content: [{ type: 'text', text: 'Could not find edits[0] in game.js.' }], isError: true, timestamp: 5 })];
    return h;
  };

  it('writes its checkpoint itself from the session and the files, with no request to the model', async () => {
    const h = await setUp('threshold');
    const result = (await h.run())?.compaction as { summary: string; firstKeptEntryId: string | null; tokensBefore: number; details: Record<string, unknown> };
    expect(h.runtime.requests).toHaveLength(0);
    expect(result.summary).toBe(['## Requests', '- Build wordfreq in game.js.', '## Steps so far', '1. write game.js: 4 lines',
      '2. edit game.js: replaced "draw()" (1 line now) → failed: Could not find edits[0] in game.js.',
      '[Warp file view, read from disk now]', 'game.js (3 lines): syntax OK', '1: function draw() { burst(); }',
      'STUB lines at 2, exactly as on disk (each is the whole oldText of an edit):', 'function update(dt) { /* STUB: move the balls */ }',
      'Next: fill the STUB lines in game.js with edit, a few per call, starting at line 2. A STUB line quoted above is its exact oldText; check earlier helpers first if you need their exact fields or return values.',
      'Below is your last step with its result, as it happened. It is done: it is the last step listed, and the file view already includes it. Continue from its result.'].join('\n'));
    // The last exchange stays as the model made it; nothing of the reasoning or the written code is in the checkpoint.
    expect(result.firstKeptEntryId).toBe('edit');
    expect(result.tokensBefore).toBe(11032);
    expect(result.details).toEqual({ readFiles: [], modifiedFiles: ['game.js'] });
    expect(h.notify).not.toHaveBeenCalled(); expect(h.abort).not.toHaveBeenCalled();
  });

  it('says once when Pi asks on limits older than the ones Warp set', async () => {
    const h = await setUp('threshold');
    // Warp reserves an eighth of a tiny window, so Pi should not ask before 5,376 of 6,144 tokens.
    h.event.preparation = { ...h.event.preparation, tokensBefore: 4034 };
    await h.run(); await h.run();
    expect(h.notify).toHaveBeenCalledTimes(1);
    expect(h.notify).toHaveBeenCalledWith(expect.stringContaining('Run /reload to apply the new limits.'), 'warning');
  });

  it.each(['overflow', 'manual'] as const)('keeps nothing before a checkpoint Pi asks for after an %s', async reason => {
    const h = await setUp(reason);
    const result = (await h.run())?.compaction as { summary: string; firstKeptEntryId: string | null };
    expect(result.firstKeptEntryId).toBeNull();
    expect(result.summary).toContain('## Steps so far\n1. write game.js: 4 lines');
    expect(h.runtime.requests).toHaveLength(0);
  });
});
