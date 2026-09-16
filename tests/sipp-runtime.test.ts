import { expect, it, vi } from 'vitest';
import { SippWarpRuntime, type SippModule } from '../src/runtime/sipp-warp.js';
import type { WarpConfiguration } from '../src/provider/models.js';
import type { WarpRequest } from '../src/runtime/types.js';
const configuration: WarpConfiguration = { artifactPath: 'fixture.uma', backend: 'cuda', model: { id: 'revision', contextWindow: 8192, maxTokens: 2048, capabilities: { tools: false, thinking: false } }, metadata: { family: 'fixture', modelRevision: 'revision', artifactIdentity: 'build', backend: 'cuda', maximumContext: 32768 } };
const request: WarpRequest = { model: 'revision', systemPrompt: 'system', tools: [], maxTokens: 32, messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }, { role: 'assistant', content: [{ type: 'text', text: 'hi' }] }, { role: 'user', content: [{ type: 'text', text: 'again' }] }] };
function harness() {
  const cancel = vi.fn(), remove = vi.fn(async () => {}), local = vi.fn(() => ({}));
  const addModel = vi.fn(async () => ({ id: 'managed' })), add = vi.fn(async () => ({}));
  const chat = vi.fn(() => ({ cancel, response: Promise.resolve({ text: 'hello!', finishReason: 'stop', usage: { outputTokens: 2 } }), tokens: (async function* () { yield { text: 'hello' }; })() }));
  const native = { SippClient: class { models = { add: addModel }; add = add; remove = remove; chat = chat; }, Endpoint: { local }, getActiveBackend: () => 'cuda' } as unknown as SippModule;
  const load = vi.fn(async () => native);
  return { runtime: new SippWarpRuntime(configuration, load), load, native, cancel, remove, local, addModel, add, chat };
}
it('uses the shipped loading/chat API, preserves history, reconciles final text, reuses and releases resources', async () => {
  const h = harness(), onEvent = vi.fn(), signal = new AbortController().signal;
  expect(await h.runtime.generate(request, { signal, onEvent })).toEqual({ stopReason: 'stop', usage: { outputTokens: 2 } });
  expect(h.local).toHaveBeenCalledWith({ id: 'managed' }, { runtime: { context: { n_ctx: 8192 } } });
  expect(h.chat).toHaveBeenCalledWith(expect.objectContaining({ messages: [{ role: 'system', content: 'system' }, { role: 'user', content: 'hello' }, { role: 'assistant', content: 'hi' }, { role: 'user', content: 'again' }] }));
  expect(onEvent.mock.calls.map(call => call[0].delta).join('')).toBe('hello!');
  await h.runtime.generate(request, { signal, onEvent }); expect(h.load).toHaveBeenCalledTimes(1);
  await h.runtime.dispose(); await h.runtime.dispose(); expect(h.remove).toHaveBeenCalledTimes(1);
});
it('rejects unsupported tools/backend, missing finish status and load failures', async () => {
  const options = { signal: new AbortController().signal, onEvent: vi.fn() };
  const h = harness();
  await expect(h.runtime.generate({ ...request, tools: [{ name: 'read', description: '', parameters: {} }] }, options)).rejects.toThrow('text chat');
  h.load.mockRejectedValueOnce(new Error('load failed'));
  await expect(h.runtime.generate(request, options)).rejects.toThrow('load failed');
  h.native.getActiveBackend = () => 'cpu';
  await expect(h.runtime.generate(request, options)).rejects.toThrow('mismatch');
  h.native.getActiveBackend = () => 'cuda';
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(), response: Promise.resolve({ text: '', finishReason: '', usage: { outputTokens: 0 } }) }));
  await expect(h.runtime.generate(request, options)).rejects.toThrow('finish reason');
  expect(h.remove).toHaveBeenCalledTimes(1);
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
  await h.runtime.dispose();
});
