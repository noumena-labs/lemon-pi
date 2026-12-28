import { describe, expect, it } from 'vitest';
import { isContextOverflow } from '@earendil-works/pi-ai';
import { createWarpProvider } from '../src/provider/provider.js';
import { FakeRuntime } from './fake-runtime.js';
import { context, model } from './fixtures.js';
import { collect } from './collect.js';
function setup(runtime: FakeRuntime) {
  const integration = createWarpProvider(runtime, model);
  return { ...integration, run: () => integration.provider.streamSimple(integration.provider.getModels()[0]!, context) };
}

describe('Pi stream contract', () => {
  it('shows stalled native generation as one error and never retries it', async () => {
    const runtime = new FakeRuntime();
    let calls = 0;
    runtime.generate = async () => { calls++; throw new Error('generation ended without EOS: phase prefill, cursor 0, generated 0 tokens'); };
    const { events, result } = await collect(setup(runtime).run());
    expect(result.stopReason).toBe('error');
    expect(result.errorMessage).toContain('phase prefill, cursor 0');
    expect(events.filter(event => event.type === 'error')).toHaveLength(1);
    expect(events.some(event => event.type === 'done')).toBe(false);
    expect(calls).toBe(1);
  });
  it('emits start, text and thinking lifecycles, final usage and zero cost', async () => {
    const runtime = new FakeRuntime([{ type: 'thinking', delta: 'Plan' }, { type: 'text', delta: 'Hel' }, { type: 'text', delta: 'lo' }], { stopReason: 'stop', usage: { inputTokens: 12, outputTokens: 3 } });
    const { run, state } = setup(runtime);
    const { events, result } = await collect(run());
    expect(events.map(event => event.type)).toEqual(['start', 'thinking_start', 'thinking_delta', 'thinking_end', 'text_start', 'text_delta', 'text_delta', 'text_end', 'done']);
    expect(result.content).toEqual([{ type: 'thinking', thinking: 'Plan' }, { type: 'text', text: 'Hello' }]);
    expect(result.usage).toMatchObject({ input: 12, output: 3, totalTokens: 15, cost: { total: 0 } });
    expect(state.current).toBeUndefined();
    expect(state.last).toMatchObject({ status: 'stop', usage: { inputTokens: 12, outputTokens: 3 } });
  });
  it('stores reasoning without a repeat the runtime took back', async () => {
    const { result } = await collect(setup(new FakeRuntime([{ type: 'thinking', delta: 'Plan. Again. Again.' }, { type: 'thinking-cut', chars: 14 }, { type: 'thinking', delta: ' [Warp: stopped]' }, { type: 'text', delta: 'Done' }])).run());
    expect(result.content).toEqual([{ type: 'thinking', thinking: 'Plan. [Warp: stopped]' }, { type: 'text', text: 'Done' }]);
  });
  it('keeps native decode speed distinct from Pi request wall speed', async () => {
    const nativeStats = { inputTokens: 8, outputTokens: 4, cacheHits: 0, prefillTokens: 8,
      ttftMs: 20, e2eMs: 80, decodeTokensPerSecond: 70, decodeWindows: 1 };
    const runtime = new FakeRuntime([{ type: 'thinking', delta: 'plan' }, { type: 'delay', ms: 10 }, { type: 'text', delta: 'answer' }],
      { stopReason: 'stop', usage: { inputTokens: 8, outputTokens: 4 }, nativeStats });
    const { state, run } = setup(runtime);
    await collect(run());
    expect(state.last?.nativeStats).toEqual(nativeStats);
    expect(state.last?.firstTokenMs).toBeTypeOf('number');
    expect(state.last?.wallTokensPerSecond).toBeGreaterThan(0);
  });
  it('preserves streamed JSON, completed calls and tool-result round trip', async () => {
    const runtime = new FakeRuntime([{ type: 'tool-start', id: 'c1', name: 'read' }, { type: 'tool-delta', id: 'c1', delta: '{"path":' }, { type: 'tool-delta', id: 'c1', delta: '"hello.txt"}' }, { type: 'tool-end', id: 'c1' }], { stopReason: 'toolUse' });
    const { provider } = setup(runtime);
    const piModel = provider.getModels()[0]!;
    const { events, result } = await collect(provider.streamSimple(piModel, context));
    expect(events.map(event => event.type)).toEqual(['start', 'toolcall_start', 'toolcall_delta', 'toolcall_delta', 'toolcall_end', 'done']);
    expect(result.content[0]).toEqual({ type: 'toolCall', id: 'c1', name: 'read', arguments: { path: 'hello.txt' } });
    runtime.steps = [{ type: 'text', delta: 'The fixture says hello.' }];
    runtime.result = { stopReason: 'stop' };
    await collect(provider.streamSimple(piModel, { ...context, messages: [...context.messages, result, { role: 'toolResult', toolCallId: 'c1', toolName: 'read', content: [{ type: 'text', text: 'hello' }], isError: false, timestamp: 2 }] }));
    expect(runtime.requests[1]?.messages[2]).toMatchObject({ role: 'toolResult', toolCallId: 'c1', content: [{ type: 'text', text: 'hello' }] });
  });
  it('adapts final-only calls to Pi lifecycle', async () => {
    const { run } = setup(new FakeRuntime([{ type: 'tool-call', id: 'c1', name: 'read', arguments: { path: 'hello.txt' } }], { stopReason: 'toolUse' }));
    expect((await collect(run())).events.map(event => event.type)).toEqual(['start', 'toolcall_start', 'toolcall_delta', 'toolcall_end', 'done']);
  });
  it.each(['model load failed', 'context_length_exceeded: capacity', 'native generation failed'])('terminates runtime errors: %s', async message => {
    const { run } = setup(new FakeRuntime([{ type: 'error', message }]));
    const { events, result } = await collect(run());
    expect(events.at(-1)?.type).toBe('error');
    expect(result.errorMessage).toBe(message);
  });
  it('records a tool call the limit cut off on the reply, where the checkpoint and the completion gate read it', async () => {
    const lost = new FakeRuntime([{ type: 'thinking', delta: 'All of it in one edit.' }], { stopReason: 'length', usage: { inputTokens: 4345, outputTokens: 1796 }, lostTokens: 1796 });
    const { result } = await collect(setup(lost).run());
    expect(result.stopReason).toBe('length');
    expect(result.diagnostics).toEqual([{ type: 'warp_tool_call_lost', timestamp: expect.any(Number), details: { outputTokens: 1796 } }]);
    expect((await collect(setup(new FakeRuntime([{ type: 'text', delta: 'A long answ' }], { stopReason: 'length' })).run())).result.diagnostics).toBeUndefined();
  });
  it('reports a native context overflow in the form Pi compacts and retries', async () => {
    const runtime = new FakeRuntime();
    runtime.generate = async () => { throw Object.assign(new Error('context_length_exceeded: 9000 input + 2048 output tokens exceeds 8192 context tokens'), { code: 'context_length_exceeded', inputTokens: 9000, outputTokens: 2048, contextWindow: 8192 }); };
    const { result } = await collect(setup(runtime).run());
    expect(result.stopReason).toBe('error');
    expect(isContextOverflow(result, 8192)).toBe(true);
    expect(result.diagnostics).toMatchObject([{ type: 'context_length_exceeded', details: { inputTokens: 9000, outputTokens: 2048, contextWindow: 8192 } }]);
  });
  it('rejects malformed final arguments, incomplete calls and missing stop reasons', async () => {
    const runtimes = [
      new FakeRuntime([{ type: 'tool-start', id: 'c', name: 'read' }, { type: 'tool-delta', id: 'c', delta: '{broken' }, { type: 'tool-end', id: 'c' }]),
      new FakeRuntime([{ type: 'tool-start', id: 'c', name: 'read' }]),
      new FakeRuntime([], {} as never),
    ];
    for (const runtime of runtimes) {
      const { events, result } = await collect(setup(runtime).run());
      expect(result.stopReason).toBe('error');
      expect(events.filter(event => event.type === 'done' || event.type === 'error')).toHaveLength(1);
    }
  });
  it('leaves unknown token measurements unset internally', async () => {
    const { run, state } = setup(new FakeRuntime());
    expect((await collect(run())).result.usage.totalTokens).toBe(0);
    expect(state.last?.usage).toBeUndefined();
  });
});
