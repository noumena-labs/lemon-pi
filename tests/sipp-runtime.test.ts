import { expect, it, vi } from 'vitest';
import { SippWarpRuntime, type SippModule } from '../src/runtime/sipp-warp.js';
import type { WarpConfiguration } from '../src/provider/models.js';
import type { WarpRequest } from '../src/runtime/types.js';
const configuration: WarpConfiguration = { artifactPath: 'fixture.uma', backend: 'cuda', model: { id: 'revision', contextWindow: 8192, capabilities: { tools: false, thinking: false } }, metadata: { family: 'fixture', modelRevision: 'revision', artifactIdentity: 'build', backend: 'cuda', maximumContext: 32768, weightBytes: 4096, tools: false, thinking: false, continues: false, tuningDomains: {} } };
const request: WarpRequest = { model: 'revision', systemPrompt: 'system', tools: [], messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }, { role: 'assistant', content: [{ type: 'text', text: 'hi' }] }, { role: 'user', content: [{ type: 'text', text: 'again' }] }] };
function harness(config: WarpConfiguration = configuration) {
  const cancel = vi.fn(), remove = vi.fn(async () => {}), local = vi.fn(() => ({}));
  const addModel = vi.fn(async () => ({ id: 'managed' })), add = vi.fn(async () => ({}));
  type Response = { text: string; thinking?: string; toolCalls?: { id: string; name: string; arguments: Record<string, unknown> }[]; finishReason: string; usage: { outputTokens: number } };
  type Run = { cancel: typeof cancel; response: Promise<Response>; tokens: AsyncIterable<{ kind?: string; text: string }> };
  const chat = vi.fn((_input: unknown, _options?: unknown): Run => ({ cancel, response: Promise.resolve({ text: 'hello!', thinking: '', toolCalls: [], finishReason: 'stop', usage: { outputTokens: 2 } }), tokens: (async function* () { yield { kind: 'text', text: 'hello' }; })() }));
  const prepareChat = vi.fn(async (_input: unknown, _options?: unknown) => ({ inputTokens: 100, outputTokens: 1, contextWindow: 8192, fits: true }));
  // A card with 1 GiB free: a load states that less the 512 MiB reserve.
  const native = { SippClient: class { models = { add: addModel }; add = add; remove = remove; chat = chat; prepareChat = prepareChat; }, Endpoint: { local }, getActiveBackend: () => 'cuda',
    backendObservabilityJson: () => JSON.stringify({ devices: [{ type: 'GPU', name: 'CUDA0', description: 'Fixture GPU' }] }),
    warpDeviceBudget: () => ({ ordinal: 0, freeBytes: 2 ** 30, totalBytes: 2 ** 30, evictable: false, budgetBytes: 2 ** 29 }) } as unknown as SippModule;
  const load = vi.fn(async () => native);
  return { runtime: new SippWarpRuntime(config, load), load, native, cancel, remove, local, addModel, add, chat, prepareChat };
}
const declaring: WarpConfiguration = { ...configuration, model: { ...configuration.model, capabilities: { tools: true, thinking: true, thinkingSwitchable: true } } };
const read = { name: 'read', description: 'Read a file.', parameters: { type: 'object', properties: { path: { type: 'string' } } } };
it('propagates native incomplete-generation failures without emitting a successful empty answer', async () => {
  const h = harness(), onEvent = vi.fn();
  const error = new Error('generation ended without EOS, cancellation or the output limit: phase prefill, window 0, cursor 0, generated 0 tokens');
  h.chat.mockImplementation(() => ({ cancel: h.cancel, response: Promise.reject(error), tokens: (async function* () {})() }));
  await expect(h.runtime.generate(request, { signal: new AbortController().signal, onEvent })).rejects.toThrow(error);
  expect(onEvent).not.toHaveBeenCalled();
  await h.runtime.dispose();
  expect(h.remove).toHaveBeenCalledTimes(1);
});
it('uses the shipped loading/chat API, preserves history, reconciles final text, reuses and releases resources', async () => {
  const h = harness(), onEvent = vi.fn(), signal = new AbortController().signal;
  expect(await h.runtime.generate(request, { signal, onEvent })).toEqual({ stopReason: 'stop', usage: { outputTokens: 2 } });
  expect(h.local).toHaveBeenCalledWith({ id: 'managed' }, { runtime: { context: { n_ctx: 8192 }, warp: { kv_cache_bytes: 0, device_memory_bytes: 2 ** 29 } } });
  expect(h.chat).toHaveBeenCalledWith(expect.objectContaining({ messages: [{ role: 'system', content: 'system' }, { role: 'user', content: 'hello' }, { role: 'assistant', content: 'hi' }, { role: 'user', content: 'again' }] }),
    expect.objectContaining({ endpoint: expect.anything(), emitTokens: true }));
  expect(onEvent.mock.calls.map(call => call[0].delta).join('')).toBe('hello!');
  await h.runtime.generate(request, { signal, onEvent }); expect(h.load).toHaveBeenCalledTimes(1);
  await h.runtime.dispose(); await h.runtime.dispose(); expect(h.remove).toHaveBeenCalledTimes(1);
});
it('passes native per-request decode and window measurements to the provider', async () => {
  const h = harness();
  const localStats = { inputTokens: 12, outputTokens: 2, cacheHits: 0, prefillTokens: 12,
    ttftMs: 80, e2eMs: 120, decodeTokensPerSecond: 50, decodeWindows: 1 };
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel,
    response: Promise.resolve({ text: 'hello', thinking: '', toolCalls: [], finishReason: 'stop', usage: { outputTokens: 2 }, localStats }),
    tokens: (async function* () { yield { kind: 'text', text: 'hello' }; })() }));
  const result = await h.runtime.generate(request, { signal: new AbortController().signal, onEvent: vi.fn() });
  expect(result.nativeStats).toEqual(localStats);
  await h.runtime.dispose();
});
it('rejects unsupported tools/backend, missing finish status and load failures', async () => {
  const options = { signal: new AbortController().signal, onEvent: vi.fn() };
  const h = harness();
  await expect(h.runtime.generate({ ...request, tools: [read] }, options)).rejects.toThrow('tool-call family');
  h.load.mockRejectedValueOnce(new Error('load failed'));
  await expect(h.runtime.generate(request, options)).rejects.toThrow('load failed');
  h.native.getActiveBackend = () => 'cpu';
  await expect(h.runtime.generate(request, options)).rejects.toThrow('mismatch');
  h.native.getActiveBackend = () => 'cuda';
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(), response: Promise.resolve({ text: '', finishReason: '', usage: { outputTokens: 0 } }) }));
  await expect(h.runtime.generate(request, options)).rejects.toThrow('finish reason');
  expect(h.remove).not.toHaveBeenCalled();
  await h.runtime.dispose(); expect(h.remove).toHaveBeenCalledTimes(1);
});
it('loads a Metal UMA through the Metal Sipp binding', async () => {
  const metal = { ...configuration, backend: 'metal' as const, metadata: { ...configuration.metadata, backend: 'metal' } };
  const h = harness(metal);
  h.native.getActiveBackend = () => 'metal';
  expect(h.runtime.identity.backend).toBe('metal');
  await h.runtime.generate(request, { signal: new AbortController().signal, onEvent: vi.fn() });
  await h.runtime.dispose();
});
it('explains a native UMA seal mismatch without suggesting catalog changes', async () => {
  const h = harness(), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  const declared = '5fcb94af48d39234c178e354ed0689004f6912897de05f2cb93776689edd7a4a';
  const actual = 'ed6795f4e19f51bef3056e378656d9e5b81b1af97126b2fcd8f6ae795ef15d17';
  h.addModel.mockRejectedValueOnce(new Error(`loading fixture.uma: artifact_build_id ${declared} does not match the sealed content identity ${actual}`));
  await expect(h.runtime.generate(request, options)).rejects.toThrow('Rebake the UMA with a Forge CLI built from the same Sipp source');
  expect(h.remove).toHaveBeenCalledTimes(1);
  await h.runtime.dispose();
});
it('handles abort before loading, while loading and during generation without late deltas', async () => {
  const h = harness(), onEvent = vi.fn(), controller = new AbortController();
  controller.abort();
  await expect(h.runtime.generate(request, { signal: controller.signal, onEvent })).rejects.toThrow();
  expect(h.load).not.toHaveBeenCalled();
  const duringLoad = new AbortController();
  h.add.mockImplementationOnce(async () => { duringLoad.abort(); return {}; });
  await expect(h.runtime.generate(request, { signal: duringLoad.signal, onEvent })).rejects.toThrow();
  expect(h.remove).toHaveBeenCalledTimes(1); expect(h.chat).not.toHaveBeenCalled();
  const duringRun = new AbortController();
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () { duringRun.abort(); yield { text: 'late' }; })(), response: Promise.resolve({ text: 'late', finishReason: 'stop', usage: { outputTokens: 1 } }) }));
  await expect(h.runtime.generate(request, { signal: duringRun.signal, onEvent })).rejects.toThrow();
  expect(h.cancel).toHaveBeenCalledWith('caller_cancelled'); expect(onEvent).not.toHaveBeenCalled();
  await h.runtime.generate(request, { signal: new AbortController().signal, onEvent });
  expect(h.add).toHaveBeenCalledTimes(2); expect(h.remove).toHaveBeenCalledTimes(1);
  await h.runtime.dispose(); expect(h.remove).toHaveBeenCalledTimes(2);
});
it('keeps the loaded endpoint across a context overflow so Pi can compact and retry', async () => {
  const h = harness(), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  // An input that alone outgrows the window still asks for one token, so Sipp's own overflow error reaches Pi.
  h.prepareChat.mockResolvedValueOnce({ inputTokens: 9000, outputTokens: 1, contextWindow: 8192, fits: false });
  const overflow = Object.assign(new Error('context_length_exceeded: 9000 input + 1 output tokens exceeds 8192 context tokens'), { code: 'context_length_exceeded' });
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(), response: Promise.reject(overflow) }));
  await expect(h.runtime.generate(request, options)).rejects.toBe(overflow);
  expect((h.chat.mock.calls[0]![1] as { maxTokens: number }).maxTokens).toBe(1);
  await h.runtime.generate(request, options);
  expect(h.add).toHaveBeenCalledTimes(1); expect(h.remove).not.toHaveBeenCalled();
  await h.runtime.dispose();
});
it('lets a response use the room the window leaves, and less only when the request sets its own limit', async () => {
  const h = harness(), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  h.prepareChat.mockResolvedValue({ inputTokens: 8180, outputTokens: 1, contextWindow: 8192, fits: true });
  await h.runtime.generate(request, options);
  await h.runtime.generate({ ...request, maxTokens: 4 }, options);
  await h.runtime.generate({ ...request, maxTokens: 32 }, options);
  expect(h.prepareChat).toHaveBeenCalledWith(h.chat.mock.calls[0]![0], expect.objectContaining({ endpoint: expect.anything(), maxTokens: 1 }));
  expect(h.chat.mock.calls.map(call => (call[1] as { maxTokens: number }).maxTokens)).toEqual([12, 4, 12]);
  await h.runtime.dispose();
});
it('removes an endpoint that finishes loading after dispose', async () => {
  const h = harness();
  let loaded = () => {};
  h.add.mockImplementationOnce(() => new Promise(resolve => { loaded = () => resolve({}); }));
  const generation = h.runtime.generate(request, { signal: new AbortController().signal, onEvent: vi.fn() });
  await vi.waitFor(() => expect(h.add).toHaveBeenCalled());
  const disposal = h.runtime.dispose();
  loaded();
  await expect(generation).rejects.toThrow('disposed');
  await disposal;
  expect(h.remove).toHaveBeenCalledTimes(1); expect(h.chat).not.toHaveBeenCalled();
});

it('carries tools, calls and results to Sipp and hands calls and reasoning back as Pi events', async () => {
  const h = harness(declaring), onEvent = vi.fn(), signal = new AbortController().signal;
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {
    yield { kind: 'thinking', text: 'need the file' }; yield { kind: 'text', text: 'Reading.' };
  })(), response: Promise.resolve({ text: 'Reading.', thinking: 'need the file', finishReason: 'tool_use', usage: { outputTokens: 9 },
    toolCalls: [{ id: 'call-2', name: 'read', arguments: { path: 'm.txt' } }] }) }));
  const history: WarpRequest = { ...request, tools: [read], thinking: 'high', messages: [
    { role: 'user', content: [{ type: 'text', text: 'Read m.txt' }] },
    { role: 'assistant', content: [{ type: 'thinking', thinking: 'plan' }, { type: 'text', text: 'Reading.' }, { type: 'toolCall', id: 'call-1', name: 'read', arguments: { path: 'm.txt' } }] },
    { role: 'toolResult', toolCallId: 'call-1', toolName: 'read', content: [{ type: 'text', text: 'marker: 42' }], isError: false },
  ] };

  expect(await h.runtime.generate(history, { signal, onEvent })).toEqual({ stopReason: 'toolUse', usage: { outputTokens: 9 } });
  expect(h.chat).toHaveBeenCalledWith(expect.objectContaining({ tools: [read], reasoning: true, messages: [
    { role: 'system', content: 'system' },
    { role: 'user', content: 'Read m.txt' },
    { role: 'assistant', content: 'Reading.', thinking: 'plan', toolCalls: [{ id: 'call-1', name: 'read', arguments: { path: 'm.txt' } }] },
    { role: 'tool', content: 'marker: 42', toolCallId: 'call-1', toolName: 'read' },
  ] }), expect.anything());
  const events = onEvent.mock.calls.map(call => call[0]);
  expect(events).toEqual([{ type: 'thinking', delta: 'need the file' }, { type: 'text', delta: 'Reading.' },
    { type: 'tool-call', id: 'call-2', name: 'read', arguments: { path: 'm.txt' } }]);
  await h.runtime.dispose();
});

it('turns reasoning off when Pi sends no level', async () => {
  const h = harness(declaring), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  await h.runtime.generate(request, options);
  expect(h.chat).toHaveBeenLastCalledWith(expect.objectContaining({ reasoning: false }), expect.anything());
  await h.runtime.dispose();
});

it('names the template level Pi asked for, and leaves Pi\'s high to the template\'s default', async () => {
  const h = harness({ ...declaring, model: { ...declaring.model, capabilities: { tools: true, thinking: true, thinkingSwitchable: true, reasoningEfforts: ['low', 'medium', 'xhigh'], defaultReasoningEffort: 'xhigh' } } });
  const options = { signal: new AbortController().signal, onEvent: vi.fn() };
  await h.runtime.generate({ ...request, thinking: 'low' }, options);
  expect(h.chat.mock.calls[0]?.[0]).toMatchObject({ reasoning: true, reasoningEffort: 'low' });
  await h.runtime.generate({ ...request, thinking: 'medium' }, options);
  expect(h.chat.mock.calls[1]?.[0]).toMatchObject({ reasoning: true, reasoningEffort: 'medium' });
  await h.runtime.generate({ ...request, thinking: 'high' }, options);
  expect(h.chat.mock.calls[2]?.[0]).not.toHaveProperty('reasoningEffort');
  await h.runtime.generate(request, options);
  expect(h.chat.mock.calls[3]?.[0]).toMatchObject({ reasoning: false });
  expect(h.chat.mock.calls[3]?.[0]).not.toHaveProperty('reasoningEffort');
  await h.runtime.dispose();
});


it('names no level for an artifact whose template declares none', async () => {
  const h = harness(declaring);
  await h.runtime.generate({ ...request, thinking: 'low' }, { signal: new AbortController().signal, onEvent: vi.fn() });
  expect(h.chat.mock.calls[0]?.[0]).not.toHaveProperty('reasoningEffort');
  await h.runtime.dispose();
});

it('keeps non-switchable thinking at model default regardless of Pi request level', async () => {
  const h = harness({ ...declaring, model: { ...declaring.model, capabilities: { tools: true, thinking: true, thinkingSwitchable: false } } });
  const options = { signal: new AbortController().signal, onEvent: vi.fn() };
  await h.runtime.generate(request, options);
  expect(h.chat.mock.calls[0]?.[0]).not.toHaveProperty('reasoning');
  await h.runtime.generate({ ...request, thinking: 'high' }, options);
  expect(h.chat.mock.calls[1]?.[0]).not.toHaveProperty('reasoning');
  await h.runtime.dispose();
});

it.each([
  ['duplicate IDs', [{ id: 'x', name: 'read', arguments: {} }, { id: 'x', name: 'read', arguments: {} }], 'tool_use'],
  ['array arguments', [{ id: 'x', name: 'read', arguments: [] }], 'tool_use'],
  ['inconsistent finish', [{ id: 'x', name: 'read', arguments: {} }], 'stop'],
  ['empty handoff', [], 'tool_use'],
])('rejects %s before emitting any executable call', async (_name, calls, finishReason) => {
  const h = harness(declaring), onEvent = vi.fn();
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(), response: Promise.resolve({ text: '', thinking: '', toolCalls: calls as never, finishReason, usage: { outputTokens: 1 } }) }));
  await expect(h.runtime.generate(request, { signal: new AbortController().signal, onEvent })).rejects.toThrow();
  expect(onEvent).not.toHaveBeenCalled();
});

it('rejects unknown stream kinds and unsupported tool policy', async () => {
  const h = harness(declaring), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  await expect(h.runtime.generate({ ...request, toolChoice: 'required' }, options)).rejects.toThrow('tool choice');
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () { yield { kind: 'unknown', text: '' }; })(), response: Promise.resolve({ text: '', finishReason: 'stop', usage: { outputTokens: 0 } }) }));
  await expect(h.runtime.generate(request, options)).rejects.toThrow('stream kind');
  expect(options.onEvent).not.toHaveBeenCalled();
});

it('preserves nested schemas and multiple calls, and explicitly marks failed tool results', async () => {
  const h = harness(declaring), onEvent = vi.fn();
  const tools = [{ ...read, parameters: { type: 'object', required: ['items'], additionalProperties: false, properties: { items: { type: 'array', items: { type: 'object', required: ['path'], properties: { path: { type: 'string' } } } } } } }];
  const calls = [{ id: 'a', name: 'read', arguments: { items: [{ path: 'x' }] } }, { id: 'b', name: 'read', arguments: { items: [{ path: 'y' }] } }];
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(), response: Promise.resolve({ text: '', toolCalls: calls, finishReason: 'tool_use', usage: { outputTokens: 1 } }) }));
  await h.runtime.generate({ ...request, tools, messages: [{ role: 'toolResult', toolCallId: 'old', toolName: 'read', content: [{ type: 'text', text: 'ENOENT' }], isError: true }] }, { signal: new AbortController().signal, onEvent });
  expect(h.chat).toHaveBeenCalledWith(expect.objectContaining({ tools, messages: expect.arrayContaining([{ role: 'tool', toolCallId: 'old', toolName: 'read', content: '[Tool execution failed]\nENOENT' }]) }), expect.anything());
  expect(onEvent.mock.calls.map(call => call[0])).toEqual(calls.map(call => ({ type: 'tool-call', ...call })));
  await h.runtime.dispose();
});
it('registers through the shared model store, warms once, and rebinds without reloading', async () => {
  const h = harness();
  const constructed: unknown[] = [];
  const Base = h.native.SippClient as unknown as new () => object;
  (h.native as { SippClient: unknown }).SippClient = class extends Base { constructor(options?: unknown) { super(); constructed.push(options); } };
  const signal = new AbortController().signal;
  await h.runtime.warm(signal);
  await h.runtime.warm(signal);
  expect(h.add).toHaveBeenCalledTimes(1);
  expect(constructed).toEqual([{ storageRoot: expect.stringContaining('pi-warp-test-sipp') }]);
  expect(h.runtime.loadMs).toBeGreaterThanOrEqual(0);
  h.runtime.rebind({ ...configuration.model, id: 'renamed' });
  await h.runtime.generate({ ...request, model: 'renamed' }, { signal, onEvent: vi.fn() });
  expect(h.add).toHaveBeenCalledTimes(1);
  expect(() => h.runtime.rebind({ ...configuration.model, contextWindow: 4096 })).toThrow('keep its loaded window');
  await h.runtime.dispose();
});
it('fits a pending window at load within the budget the GPU reserve leaves, and refuses weights that cannot fit', async () => {
  const gib = 2 ** 30, signal = new AbortController().signal;
  // A 16 GiB desktop card with 1.5 GiB in use: Sipp would keep a sixth free; Warp keeps 512 MiB.
  const desktop = (native: SippModule) => Object.assign(native, {
    backendObservabilityJson: () => JSON.stringify({ devices: [{ type: 'GPU', name: 'CUDA0', description: 'Desktop GPU', memoryTotalBytes: 16 * gib, memoryFreeBytes: 14.5 * gib }] }),
    warpDeviceBudget: () => ({ ordinal: 0, freeBytes: 14.5 * gib, totalBytes: 16 * gib, evictable: true, budgetBytes: 0 }) });
  const pending: WarpConfiguration = { ...configuration, pendingFit: true, metadata: { ...configuration.metadata, weightBytes: 12 * gib } };
  const h = harness(pending);
  desktop(h.native);
  const onFitted = vi.fn();
  const runtime = new SippWarpRuntime(pending, h.load, { onFitted });
  h.prepareChat.mockResolvedValueOnce({ inputTokens: 1, outputTokens: 1, contextWindow: 6144, fits: true });
  await runtime.warm(signal);
  // No window is stated: Sipp fits the largest one in free memory less the reserve.
  expect(h.local).toHaveBeenCalledWith({ id: 'managed' }, { runtime: { warp: { kv_cache_bytes: 0, device_memory_bytes: 14 * gib } } });
  expect(onFitted).toHaveBeenCalledWith(6144);
  // The loaded runtime now serves the fitted window, so the saved entry rebinds to it.
  expect(() => runtime.rebind({ ...pending.model, contextWindow: 6144 })).not.toThrow();
  await runtime.dispose();
  // A stated window gets the same budget.
  const stated = harness({ ...configuration, metadata: { ...configuration.metadata, weightBytes: 12 * gib } });
  desktop(stated.native);
  await stated.runtime.warm(signal);
  expect(stated.local).toHaveBeenCalledWith({ id: 'managed' }, { runtime: { context: { n_ctx: 8192 }, warp: { kv_cache_bytes: 0, device_memory_bytes: 14 * gib } } });
  await stated.runtime.dispose();
  // Weights that do not fit are refused before anything loads, with where the memory goes.
  const big = harness({ ...configuration, metadata: { ...configuration.metadata, weightBytes: 14.25 * gib } });
  desktop(big.native);
  await expect(big.runtime.warm(signal)).rejects.toThrow(/Not enough free GPU memory to load the model\. Desktop GPU 16\.00 GiB: in use 1\.50 GiB · reserve 0\.50 GiB · weights 14\.25 GiB → 0\.25 GiB short/);
  expect(big.addModel).not.toHaveBeenCalled();
  // Sipp's own refusal in bytes is explained the same way.
  const tight = harness({ ...configuration, metadata: { ...configuration.metadata, weightBytes: 12 * gib } });
  desktop(tight.native);
  tight.add.mockRejectedValueOnce(new Error('a 8192-position session needs 2000000000 device bytes and 1500000000 remain'));
  await expect(tight.runtime.warm(signal)).rejects.toThrow(/The weights fit, but a 8,192-token window does not fit beside them\. [\s\S]*2\.00 GiB left for the session[\s\S]*state a smaller window[\s\S]*needs 2000000000 device bytes/);
});
