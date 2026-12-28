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
    backendObservabilityJson: () => JSON.stringify({ devices: [{ type: 'GPU', name: 'CUDA0', description: 'Fixture GPU', memoryTotalBytes: 2 ** 30, memoryFreeBytes: 2 ** 30 }] }) } as unknown as SippModule;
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
  expect(h.local).toHaveBeenCalledWith({ id: 'managed' }, { runtime: { context: { n_ctx: 8192 }, engines: { warp: { kv_cache_bytes: 0, device_memory_bytes: 2 ** 29 } } } });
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

it('states the output room on the final message of a small-window request that offers tools', async () => {
  const h = harness(declaring), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  h.prepareChat.mockResolvedValue({ inputTokens: 2864, outputTokens: 1, contextWindow: 8192, fits: true });
  await h.runtime.generate({ ...request, tools: [read] }, options);
  const sent = (call: number) => (h.chat.mock.calls[call]![0] as { messages: { role: string; content: string }[] }).messages;
  // Measured with the note in place, the window standing in for the room.
  expect((h.prepareChat.mock.calls[0]![0] as { messages: { content: string }[] }).messages.at(-1)!.content).toContain('Room for this reply: about 8,192 tokens');
  // A tiny window's prompt describes the skeleton workflow, so its note states only the room.
  expect(sent(0).at(-1)!.content).toBe(`again\n\n[Room for this reply: about 5,328 tokens; keep each tool call under about 2,664 tokens (about 200 lines). A call cut off at the limit is lost whole.]`);
  expect(sent(0).slice(0, -1).map(message => message.content)).toEqual(['system', 'hello', 'hi']);
  expect((h.chat.mock.calls[0]![1] as { maxTokens: number }).maxTokens).toBe(5328);
  // No tools (a summary), a chat that ends on an assistant message: no note.
  await h.runtime.generate(request, options);
  expect(sent(1).at(-1)!.content).toBe('again');
  await h.runtime.generate({ ...request, tools: [read], messages: request.messages.slice(0, 2) }, options);
  expect(sent(2).at(-1)!.content).toBe('hi');
  await h.runtime.dispose();
  // A small window above 16K tokens is told how to write a large file too.
  const small = harness({ ...declaring, model: { ...declaring.model, contextWindow: 24576 } });
  small.prepareChat.mockResolvedValue({ inputTokens: 2864, outputTokens: 1, contextWindow: 24576, fits: true });
  await small.runtime.generate({ ...request, tools: [read] }, options);
  expect((small.chat.mock.calls[0]![0] as { messages: { content: string }[] }).messages.at(-1)!.content).toBe('again\n\n[Output limit: this response has room for about 21,712 tokens (about 65,136 characters), counting reasoning and tool-call arguments. A tool call cut off at the limit is lost entirely, so keep each call under about 10,856 tokens (about 814 lines of code). For a larger file, first write its outline: every declaration, and each function or section as one line marked STUB that says what it must do; then replace the STUB lines with the real content, one or two per edit.]');
  await small.runtime.dispose();
  // A large window is left as it was.
  const large = harness({ ...declaring, model: { ...declaring.model, contextWindow: 65536 } });
  await large.runtime.generate({ ...request, tools: [read] }, options);
  expect((large.chat.mock.calls[0]![0] as { messages: { content: string }[] }).messages.at(-1)!.content).toBe('again');
  await large.runtime.dispose();
});

it('sends a small-window request that extends the last one that request\'s notes again, so its prompt extends the last prompt', async () => {
  const h = harness(declaring), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  h.prepareChat.mockResolvedValue({ inputTokens: 2864, outputTokens: 1, contextWindow: 8192, fits: true });
  const sent = (call: number) => (h.chat.mock.calls[call]![0] as { messages: { role: string; content: string }[] }).messages;
  const first: WarpRequest = { ...request, tools: [read], thinking: 'high' };
  await h.runtime.generate(first, options);
  const next: WarpRequest = { ...first, messages: [...first.messages,
    { role: 'assistant', content: [{ type: 'toolCall', id: 'call-1', name: 'read', arguments: { path: 'a.txt' } }] } as WarpRequest['messages'][number],
    { role: 'toolResult', toolCallId: 'call-1', toolName: 'read', content: [{ type: 'text', text: 'contents' }], isError: false } as WarpRequest['messages'][number]] };
  await h.runtime.generate(next, options);
  // Everything the first request sent, its note included, opens the second; the new last message has its own note.
  // The 8,192-token window is tiny, so the note states only the room (tiny windows' prompt holds the workflow).
  expect(sent(0).at(-1)!.content).toMatch(/^again\n\n\[Room for this reply:/);
  expect(sent(1).slice(0, sent(0).length)).toEqual(sent(0));
  expect(sent(1).at(-1)!.content).toMatch(/^contents\n\n\[Room for this reply:/);
  // A history that does not extend the last one, or one with other reasoning, is sent as Pi gave it.
  const noted = (call: number) => sent(call).filter(message => message.content.includes('[Room for this reply:')).length;
  const changed: WarpRequest = { ...next, messages: [{ role: 'user', content: [{ type: 'text', text: 'changed' }] }, ...next.messages.slice(1)] };
  await h.runtime.generate(changed, options);
  expect(sent(2)[1]!.content).toBe('changed');
  expect(noted(2)).toBe(1);
  await h.runtime.generate({ ...changed, messages: [...changed.messages, { role: 'user', content: [{ type: 'text', text: 'more' }] }], thinking: undefined }, options);
  expect(noted(3)).toBe(1);
  await h.runtime.dispose();
});

it('stops reasoning at a third of a small window\'s room and acts on it in a pass without reasoning', async () => {
  const h = harness(declaring), onEvent = vi.fn(), options = { signal: new AbortController().signal, onEvent };
  h.prepareChat.mockResolvedValue({ inputTokens: 2864, outputTokens: 1, contextWindow: 8192, fits: true });
  // The room is 5,328 tokens (tiny window: 2.4 chars/token), so reasoning stops at 1,776 tokens (4,262 characters).
  const chunks = Array.from({ length: 20 }, (_, i) => Array.from({ length: 20 }, (_, line) => `Plan part ${String(i * 20 + line).padStart(3, '0')} of the parser and tokens.\n`).join(''));
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () { for (const text of chunks) yield { kind: 'thinking', text }; })(),
    response: Promise.resolve({ text: '', thinking: chunks.join(''), finishReason: 'cancelled', usage: { outputTokens: 4000 } }) }));
  const write = { id: 'call-1', name: 'read', arguments: { path: 'index.html' } };
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(),
    response: Promise.resolve({ text: '', thinking: '', toolCalls: [write], finishReason: 'tool_use', usage: { outputTokens: 900 } }) }));
  const result = await h.runtime.generate({ ...request, tools: [read], thinking: 'high' }, options);
  expect(result.stopReason).toBe('toolUse');
  expect(h.cancel).toHaveBeenCalledWith('caller_cancelled');
  expect(h.chat).toHaveBeenCalledTimes(2);
  const second = h.chat.mock.calls[1]![0] as { reasoning?: boolean; messages: { content: string }[] };
  expect((h.chat.mock.calls[0]![0] as { reasoning?: boolean }).reasoning).toBe(true);
  expect(second.reasoning).toBe(false);
  const streamed = onEvent.mock.calls.filter(([event]) => event.type === 'thinking').map(([event]) => event.delta as string);
  const kept = streamed.slice(0, -1).join('');
  expect(kept.length).toBeGreaterThanOrEqual(4262); expect(kept.length).toBeLessThan(4262 + chunks[0]!.length);
  expect(streamed.at(-1)).toContain('[Warp: reasoning stopped at about 1,776 tokens, a third of the room this 8,192-token window leaves');
  expect(second.messages.at(-1)!.content).toBe(`again\n\n[Your reasoning for this response so far, stopped to leave room for the answer. Act on it now, without reasoning again:\n<reasoning>\n${kept}\n</reasoning>]\n\n`
    + '[Room for this reply: about 5,328 tokens; keep each tool call under about 2,664 tokens (about 200 lines). A call cut off at the limit is lost whole.]');
  expect(onEvent).toHaveBeenCalledWith({ type: 'tool-call', id: 'call-1', name: 'read', arguments: { path: 'index.html' } });
  // Reasoning that finishes within its budget, and a request without reasoning, take one pass.
  h.chat.mockClear();
  await h.runtime.generate({ ...request, tools: [read] }, options);
  expect(h.chat).toHaveBeenCalledTimes(1);
  await h.runtime.dispose();
});

it('stops reasoning that repeats itself in a large window and acts on what came before the repeat', async () => {
  const h = harness({ ...declaring, model: { ...declaring.model, contextWindow: 65536 } }), onEvent = vi.fn(), options = { signal: new AbortController().signal, onEvent };
  h.prepareChat.mockResolvedValue({ inputTokens: 5536, outputTokens: 1, contextWindow: 65536, fits: true });
  const stream = (thinking: string) => ({ cancel: h.cancel, tokens: (async function* () { for (const text of thinking.match(/[^]{1,50}/g)!) yield { kind: 'thinking', text }; })(),
    response: Promise.resolve({ text: '', thinking, finishReason: 'stop', usage: { outputTokens: 4000 } }) });
  const block = Array.from({ length: 6 }, (_, i) => `Then I would check part ${i} of the parser.\n`).join('');
  // The loop's fifth line also came up before it: the reasoning is not cut back to there.
  const start = `Read the file first.\n${block.split('\n')[4]}\nThen decide how to split the work.\n`;
  h.chat.mockImplementationOnce(() => stream(`${start}${block.repeat(20)}`));
  const call = { id: 'call-1', name: 'read', arguments: { path: 'index.html' } };
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(),
    response: Promise.resolve({ text: '', thinking: '', toolCalls: [call], finishReason: 'tool_use', usage: { outputTokens: 900 } }) }));
  expect((await h.runtime.generate({ ...request, tools: [read], thinking: 'high' }, options)).stopReason).toBe('toolUse');
  expect(h.cancel).toHaveBeenCalledWith('caller_cancelled');
  const second = h.chat.mock.calls[1]![0] as { reasoning?: boolean; messages: { content: string }[] };
  expect(second.reasoning).toBe(false);
  // Five repeated lines in a row are a loop; the reasoning is kept to where the last new one of them was first written.
  const sound = `${start}${block.split('\n').slice(0, 4).join('\n')}\n`;
  expect(second.messages.at(-1)!.content).toBe(`again\n\n[Your reasoning for this response so far, stopped to leave room for the answer. Act on it now, without reasoning again:\n<reasoning>\n${sound}\n</reasoning>]`);
  const streamed = onEvent.mock.calls.map(([event]) => event).filter(event => event.type === 'thinking').slice(0, -1).map(event => event.delta).join('');
  expect(onEvent).toHaveBeenCalledWith({ type: 'thinking-cut', chars: streamed.length - sound.length });
  // Lines that differ, and one line that comes back alone, are sound reasoning.
  h.chat.mockClear();
  h.chat.mockImplementationOnce(() => stream(Array.from({ length: 60 }, (_, i) => `Step ${i} looks at another part.\nSo the next thing to check is:\n`).join('')));
  await h.runtime.generate({ ...request, tools: [read], thinking: 'high' }, options);
  expect(h.chat).toHaveBeenCalledTimes(1);
  await h.runtime.dispose();
});

it('runs a small-window pass again when the window cut off its tool call, up to three passes', async () => {
  const h = harness(declaring), onEvent = vi.fn(), options = { signal: new AbortController().signal, onEvent };
  h.prepareChat.mockResolvedValue({ inputTokens: 3097, outputTokens: 1, contextWindow: 8192, fits: true });
  const lost = () => ({ cancel: h.cancel, tokens: (async function* () {})(), response: Promise.resolve({ text: '', thinking: '', toolCalls: [], finishReason: 'length', usage: { inputTokens: 3097, outputTokens: 3047 } }) });
  h.chat.mockImplementationOnce(lost);
  const result = await h.runtime.generate({ ...request, tools: [read] }, options);
  expect(result.stopReason).toBe('stop');
  expect(h.chat).toHaveBeenCalledTimes(2);
  expect((h.chat.mock.calls[1]![0] as { messages: { content: string }[] }).messages.at(-1)!.content)
    .toContain('again\n\n[Your previous attempt at this response was cut off after 3,047 output tokens while writing a tool call that did not fit, and the call was lost. Write less in one call this time: an outline with STUB lines, or one part now and the rest left as STUB lines. Put what you planned for each part you leave into its STUB line: what stays only in your reasoning is lost.]\n\n[Room for this reply:');
  // The part asked for halves with each lost call: a quarter of the room, then an eighth.
  expect((h.chat.mock.calls[1]![0] as { messages: { content: string }[] }).messages.at(-1)!.content).toContain('keep each tool call under about 1,273 tokens (about 95 lines)');
  expect(onEvent).toHaveBeenCalledWith({ type: 'thinking', delta: '\n\n[Warp: a tool call of about 3,047 tokens did not fit this 8,192-token window and was lost; writing it again in a smaller part.]\n' });
  // A line of text before the call does not hide it: most of the output never streamed.
  h.chat.mockClear();
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () { yield { kind: 'text', text: 'Update loop is complete. Now Part 5: rendering.\n\n' }; })(),
    response: Promise.resolve({ text: 'Update loop is complete. Now Part 5: rendering.\n\n', thinking: '', toolCalls: [], finishReason: 'length', usage: { inputTokens: 4485, outputTokens: 1655 } }) }));
  expect((await h.runtime.generate({ ...request, tools: [read] }, options)).stopReason).toBe('stop');
  expect(h.chat).toHaveBeenCalledTimes(2);
  expect((h.chat.mock.calls[1]![0] as { messages: { content: string }[] }).messages.at(-1)!.content).toContain('cut off after 1,655 output tokens');
  // A reply that answered, or that only reasoned, is not a lost call; the third lost pass goes to Pi as it is.
  h.chat.mockClear();
  h.chat.mockImplementationOnce(lost).mockImplementationOnce(lost).mockImplementationOnce(lost);
  const exhausted = await h.runtime.generate({ ...request, tools: [read] }, options);
  expect(exhausted).toMatchObject({ stopReason: 'length', usage: { inputTokens: 3097, outputTokens: 3047 }, lostTokens: 3047 });
  expect(h.chat).toHaveBeenCalledTimes(3);
  expect((h.chat.mock.calls[2]![0] as { messages: { content: string }[] }).messages.at(-1)!.content)
    .toContain('[Your previous 2 attempts at this response were each cut off while writing a tool call that did not fit (the last after 3,047 output tokens), and the calls were lost.');
  expect((h.chat.mock.calls[2]![0] as { messages: { content: string }[] }).messages.at(-1)!.content).toContain('keep each tool call under about 636 tokens (about 48 lines)');
  h.chat.mockClear();
  h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () { yield { kind: 'thinking', text: 'x'.repeat(9000) }; })(),
    response: Promise.resolve({ text: '', thinking: 'x'.repeat(9000), toolCalls: [], finishReason: 'length', usage: { outputTokens: 3047 } }) }));
  const reasoned = await h.runtime.generate({ ...request, tools: [read] }, options);
  expect(reasoned.stopReason).toBe('length'); expect(reasoned.lostTokens).toBeUndefined();
  expect(h.chat).toHaveBeenCalledTimes(1);
  // Turn-1 failure pattern: pass 0 stops reasoning, pass 1 carries that reasoning and loses its oversized call;
  // pass 2 must CLEAR the stale reasoning (reclaiming room) instead of re-sending the oversized plan.
  h.chat.mockClear();
  const planChunk = 'Write the entire game in one file.\n'.repeat(40);
  h.chat
    .mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () { for (let i = 0; i < 10; i++) yield { kind: 'thinking', text: planChunk }; })(),
      response: Promise.resolve({ text: '', thinking: planChunk.repeat(10), finishReason: 'cancelled', usage: { outputTokens: 2000 } }) }))
    .mockImplementationOnce(lost)
    .mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(),
      response: Promise.resolve({ text: '', thinking: '', toolCalls: [{ id: 'c-small', name: 'read', arguments: { path: 'a.js' } }], finishReason: 'tool_use', usage: { outputTokens: 200 } }) }));
  const recovered = await h.runtime.generate({ ...request, tools: [read], thinking: 'high' }, options);
  expect(recovered.stopReason).toBe('toolUse');
  expect(h.chat).toHaveBeenCalledTimes(3);
  const pass1Msg = (h.chat.mock.calls[1]![0] as { messages: { content: string }[] }).messages.at(-1)!.content;
  const pass2Call = h.chat.mock.calls[2]![0] as { reasoning?: boolean; messages: { content: string }[] };
  expect(pass1Msg).toContain('<reasoning>');
  expect(pass2Call.messages.at(-1)!.content).not.toContain('<reasoning>');
  expect(pass2Call.messages.at(-1)!.content).toContain('cut off after 3,047 output tokens');
  expect(pass2Call.reasoning).toBe(false);
  await h.runtime.dispose();
});

it('tells a small-window request whose context repeats an earlier one of its session exactly which calls it made from there', async () => {
  const h = harness(declaring), onEvent = vi.fn(), options = { signal: new AbortController().signal, onEvent };
  h.prepareChat.mockResolvedValue({ inputTokens: 3000, outputTokens: 1, contextWindow: 8192, fits: true });
  const calling = (command: string) => () => ({ cancel: h.cancel, tokens: (async function* () {})(),
    response: Promise.resolve({ text: '', thinking: '', toolCalls: [{ id: command, name: 'bash', arguments: { command } }], finishReason: 'tool_use', usage: { outputTokens: 40 } }) });
  const turn = (id: string, thinking: string): WarpRequest['messages'] => [
    { role: 'assistant', content: [{ type: 'thinking', thinking }, { type: 'toolCall', id, name: 'read', arguments: { path: '_smoke.js' } }] },
    { role: 'toolResult', toolCallId: id, toolName: 'read', content: [{ type: 'text', text: '  };' }], isError: false }];
  const looping: WarpRequest = { ...request, tools: [read], sessionId: 'session-1', messages: [...request.messages, ...turn('call-a', 'Check the stub.')] };
  // Call ids are random and reasoning is sampled: a context that differs only in those is the same one.
  const again: WarpRequest = { ...looping, messages: [...request.messages, ...turn('call-b', 'Check the stub, probably.')] };
  const last = (call: number) => (h.chat.mock.calls[call]![0] as { messages: { content: string }[] }).messages.at(-1)!.content;
  h.chat.mockImplementationOnce(calling("sed -n '28,40p' _smoke.js")).mockImplementationOnce(calling('node -e x')).mockImplementationOnce(calling('mv _smoke.js _smoke.cjs'));
  await h.runtime.generate(looping, options);
  expect(last(0)).not.toContain('came up before');
  // The same context again: the note lists the call made from it, and Pi sees that said.
  await h.runtime.generate(again, options);
  expect(last(1)).toMatch(/\n\n\[This exact context came up before in this session, and each step taken from it led back here:\n- bash \{"command":"sed -n '28,40p' _smoke\.js"\}\nRepeating one of them will loop again\. Take a different step toward the task, or stop if it is done\.\]\n\n\[Room for this reply:/);
  expect(onEvent).toHaveBeenCalledWith({ type: 'thinking', delta: '[Warp: this context repeats an earlier one of this session exactly, so the model is told the step it took from here before.]\n\n' });
  // Every call made from that context is listed, once each.
  await h.runtime.generate(looping, options);
  expect(last(2)).toContain('led back here:\n- bash {"command":"sed -n \'28,40p\' _smoke.js"}\n- bash {"command":"node -e x"}\nRepeating');
  // Another session, a different context, or a request without a session is not a repeat.
  const otherResult = { ...looping, messages: looping.messages.map(message => message.role === 'toolResult' ? { ...message, content: [{ type: 'text' as const, text: '  });' }] } : message) };
  for (const other of [{ ...looping, sessionId: 'session-2' }, otherResult, { ...looping, sessionId: undefined }]) {
    h.chat.mockClear();
    await h.runtime.generate(other, options);
    expect(last(0)).not.toContain('came up before');
  }
  await h.runtime.dispose();
});

it('cuts the largest tool result of a small-window request until a response has a quarter of the window', async () => {
  // The session: a checkpoint kept the read of a 540-line file whole, and the next request outgrew 24,576 tokens.
  const h = harness({ ...declaring, model: { ...declaring.model, contextWindow: 24576 } }), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  type Chat = { messages: { role: string; content: string }[] };
  const measure = (input: unknown, window = 24576, fixed = 14332) => ({ inputTokens: fixed + Math.ceil((input as Chat).messages.reduce((sum, message) => sum + message.content.length, 0) / 3), outputTokens: 1, contextWindow: window, fits: true });
  h.prepareChat.mockImplementation(async input => measure(input));
  const page = (count: number) => Array.from({ length: count }, (_, line) => `line ${line + 1}: ${'const total = count(inventory);'.padEnd(48, ' ')}`).join('\n'), file = page(540);
  const reading = (file: string): WarpRequest => ({ ...request, tools: [read], messages: [{ role: 'user', content: [{ type: 'text', text: 'Build it.' }] },
    { role: 'assistant', content: [{ type: 'toolCall', id: 'call-1', name: 'read', arguments: { path: 'wordfreq.html' } }] },
    { role: 'toolResult', toolCallId: 'call-1', toolName: 'read', content: [{ type: 'text', text: file }], isError: false }] });
  await h.runtime.generate(reading(file), options);
  const sent = h.chat.mock.calls[0]![0] as Chat;
  const result = sent.messages.find(message => message.role === 'tool')!.content;
  expect(result.startsWith('line 1: ')).toBe(true);
  expect(result).toContain('line 540: ');
  expect(result).toMatch(/\n\[Warp: lines (\d+)–(\d+) of this earlier result are not repeated here to leave room in the 24,576-token window; the file itself is unchanged, so read that range again if you need it\]\nline \d+: /);
  const [, first, last] = /lines (\d+)–(\d+)/.exec(result)!;
  expect(result).toContain(`line ${Number(first) - 1}: `); expect(result).not.toContain(`line ${first}: `);
  expect(result).not.toContain(`line ${last}: `); expect(result).toContain(`line ${Number(last) + 1}: `);
  // The response now has a quarter of the window, and no more: the model asked for this result. The rest of the
  // request is as Pi sent it.
  expect((h.chat.mock.calls[0]![1] as { maxTokens: number }).maxTokens).toBeGreaterThanOrEqual(6144);
  expect((h.chat.mock.calls[0]![1] as { maxTokens: number }).maxTokens).toBeLessThan(9216);
  expect(sent.messages.map(message => message.role)).toEqual(['system', 'user', 'assistant', 'tool']);
  expect(h.chat).toHaveBeenCalledTimes(1);
  await h.runtime.dispose();
  // A tiny window is never cut: its results are bounded when they are made, and Warp writes its checkpoint first.
  const tiny = harness({ ...declaring, model: { ...declaring.model, contextWindow: 6144 } });
  tiny.prepareChat.mockImplementation(async input => measure(input, 6144, 3000));
  await tiny.runtime.generate(reading(page(135)), options);
  const kept = (tiny.chat.mock.calls[0]![0] as Chat).messages.find(message => message.role === 'tool')!.content;
  expect(kept.startsWith(page(135))).toBe(true);
  expect(kept).not.toContain('not repeated here');
  expect(kept).toContain('[Room for this reply: about ');
  // A request without room still states its room and stops reasoning at a third of it: sent as it was, a
  // 6,144-token run reasoned through all of its 1,499 tokens and was cut off.
  tiny.chat.mockClear();
  tiny.prepareChat.mockImplementation(async input => measure(input, 6144, 3600));
  await tiny.runtime.generate({ ...request, tools: [read], thinking: 'high', messages: [{ role: 'user', content: [{ type: 'text', text: 'x'.repeat(6000) }] }] }, options);
  expect((tiny.chat.mock.calls[0]![0] as Chat).messages.at(-1)!.content.startsWith('x'.repeat(6000) + '\n\n[Room for this reply: about ')).toBe(true);
  expect(tiny.chat).toHaveBeenCalledTimes(1);
  await tiny.runtime.dispose();
});

it('carries tools, calls and results to Sipp and hands calls and reasoning back as Pi events', async () => {
  // A large window: a small one also states its output room (tested above).
  const h = harness({ ...declaring, model: { ...declaring.model, contextWindow: 65536 } }), onEvent = vi.fn(), signal = new AbortController().signal;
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

it('names the template level Pi asked for, and leaves one it does not declare to the template\'s default', async () => {
  const h = harness({ ...declaring, model: { ...declaring.model, capabilities: { tools: true, thinking: true, thinkingSwitchable: true, reasoningEfforts: ['low', 'medium', 'xhigh'] } } });
  const options = { signal: new AbortController().signal, onEvent: vi.fn() };
  await h.runtime.generate({ ...request, thinking: 'low' }, options);
  expect(h.chat.mock.calls[0]?.[0]).toMatchObject({ reasoning: true, reasoningEffort: 'low' });
  await h.runtime.generate({ ...request, thinking: 'medium' }, options);
  expect(h.chat.mock.calls[1]?.[0]).toMatchObject({ reasoning: true, reasoningEffort: 'medium' });
  await h.runtime.generate({ ...request, thinking: 'xhigh' }, options);
  expect(h.chat.mock.calls[2]?.[0]).toMatchObject({ reasoning: true, reasoningEffort: 'xhigh' });
  await h.runtime.generate({ ...request, thinking: 'high' }, options);
  expect(h.chat.mock.calls[3]?.[0]).not.toHaveProperty('reasoningEffort');
  await h.runtime.generate(request, options);
  expect(h.chat.mock.calls[4]?.[0]).toMatchObject({ reasoning: false });
  expect(h.chat.mock.calls[4]?.[0]).not.toHaveProperty('reasoningEffort');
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
  const h = harness({ ...declaring, model: { ...declaring.model, contextWindow: 65536 } }), onEvent = vi.fn();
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
    backendObservabilityJson: () => JSON.stringify({ devices: [{ type: 'GPU', name: 'CUDA0', description: 'Desktop GPU', memoryTotalBytes: 16 * gib, memoryFreeBytes: 14.5 * gib }] }) });
  const pending: WarpConfiguration = { ...configuration, pendingFit: true, metadata: { ...configuration.metadata, weightBytes: 12 * gib } };
  const h = harness(pending);
  desktop(h.native);
  const onFitted = vi.fn();
  const runtime = new SippWarpRuntime(pending, h.load, { onFitted });
  h.prepareChat.mockResolvedValueOnce({ inputTokens: 1, outputTokens: 1, contextWindow: 6144, fits: true });
  await runtime.warm(signal);
  // No window is stated: Sipp fits the largest one in free memory less the reserve.
  expect(h.local).toHaveBeenCalledWith({ id: 'managed' }, { runtime: { engines: { warp: { kv_cache_bytes: 0, device_memory_bytes: 14 * gib } } } });
  expect(onFitted).toHaveBeenCalledWith(6144);
  // The loaded runtime now serves the fitted window, so the saved entry rebinds to it.
  expect(() => runtime.rebind({ ...pending.model, contextWindow: 6144 })).not.toThrow();
  await runtime.dispose();
  // A stated window gets the same budget.
  const stated = harness({ ...configuration, metadata: { ...configuration.metadata, weightBytes: 12 * gib } });
  desktop(stated.native);
  await stated.runtime.warm(signal);
  expect(stated.local).toHaveBeenCalledWith({ id: 'managed' }, { runtime: { context: { n_ctx: 8192 }, engines: { warp: { kv_cache_bytes: 0, device_memory_bytes: 14 * gib } } } });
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

it('fits a fitted window again when it no longer fits, and refuses one the user stated', async () => {
  const signal = new AbortController().signal, full = new Error('no sub-extent in [1024, 512] fits a 8192-position session beside 100 weight bytes, the 268435456 bytes the driver holds beside the plan, and a 0-byte state pool in a 536870912-byte device budget');
  const fittedBefore: WarpConfiguration = { ...configuration, fitted: true };
  const h = harness(fittedBefore), onFitted = vi.fn();
  const runtime = new SippWarpRuntime(fittedBefore, h.load, { onFitted });
  h.add.mockRejectedValueOnce(full);
  h.prepareChat.mockResolvedValueOnce({ inputTokens: 1, outputTokens: 1, contextWindow: 6144, fits: true });
  await runtime.warm(signal);
  const budget = { kv_cache_bytes: 0, device_memory_bytes: 2 ** 29 };
  expect(h.local.mock.calls).toEqual([[{ id: 'managed' }, { runtime: { context: { n_ctx: 8192 }, engines: { warp: budget } } }], [{ id: 'managed' }, { runtime: { engines: { warp: budget } } }]]);
  expect(onFitted.mock.calls).toEqual([[6144]]);
  expect(() => runtime.rebind({ ...configuration.model, contextWindow: 6144 })).not.toThrow();
  await runtime.dispose();
  // When no window fits either, the refusal does not name the old one.
  const none = harness(fittedBefore);
  none.add.mockRejectedValueOnce(full).mockRejectedValueOnce(new Error('no context window fits'));
  await expect(none.runtime.warm(signal)).rejects.toThrow('no context window fits beside them');
  // Another failure is not a reason to fit again.
  const broken = harness(fittedBefore);
  broken.add.mockRejectedValueOnce(new Error('driver failure'));
  await expect(broken.runtime.warm(signal)).rejects.toThrow('driver failure');
  expect(broken.add).toHaveBeenCalledTimes(1);
  const stated = harness();
  stated.add.mockRejectedValueOnce(full);
  await expect(stated.runtime.warm(signal)).rejects.toThrow('a 8,192-token window does not fit beside them');
  expect(stated.add).toHaveBeenCalledTimes(1);
});
it('reports memory the OS moved out of the GPU once per load', async () => {
  const h = harness(), onEvicted = vi.fn(), mib = 2 ** 20;
  const runtime = new SippWarpRuntime(configuration, h.load, { onEvicted });
  const answer = (evictedBytes?: number) => h.chat.mockImplementationOnce(() => ({ cancel: h.cancel, tokens: (async function* () {})(),
    response: Promise.resolve({ text: '', finishReason: 'stop', usage: { outputTokens: 2 }, localStats: { evictedBytes } }) }));
  // The driver's own staging moves a little; an engine that does not measure it says nothing.
  for (const bytes of [undefined, 0, 10 * mib, 300 * mib, 400 * mib]) {
    answer(bytes);
    await runtime.generate(request, { signal: new AbortController().signal, onEvent: vi.fn() });
  }
  expect(onEvicted.mock.calls).toEqual([[300 * mib]]);
  await runtime.dispose();
});

it('cuts the file parts earlier calls replay when they leave a small-window response no room', async () => {
  // The session: Pi kept a write and an edit whole (it sizes them at 4 characters a token), and the next
  // response had 235 tokens of a 24,576-token window.
  const h = harness({ ...declaring, model: { ...declaring.model, contextWindow: 24576 } }), options = { signal: new AbortController().signal, onEvent: vi.fn() };
  type Chat = { messages: { role: string; content: string; thinking?: string; toolCalls?: { arguments: Record<string, unknown> }[] }[] };
  const size = (input: unknown) => (input as Chat).messages.reduce((sum, message) => sum + message.content.length + (message.thinking ?? '').length + JSON.stringify(message.toolCalls ?? []).length, 0);
  h.prepareChat.mockImplementation(async input => ({ inputTokens: 12000 + Math.ceil(size(input) / 3), outputTokens: 1, contextWindow: 24576, fits: true }));
  const part = (name: string) => Array.from({ length: 360 }, (_, line) => `// ${name} ${line + 1}: ${'draw(particles, shake);'.padEnd(36, ' ')}`).join('\n');
  const writing: WarpRequest = { ...request, tools: [read], messages: [{ role: 'user', content: [{ type: 'text', text: 'Build it.' }] },
    { role: 'assistant', content: [{ type: 'toolCall', id: 'call-1', name: 'write', arguments: { path: 'wordfreq.html', content: `${part('head')}\n// __PART2__` } }] },
    { role: 'toolResult', toolCallId: 'call-1', toolName: 'write', content: [{ type: 'text', text: 'Successfully wrote to wordfreq.html' }], isError: false },
    { role: 'assistant', content: [{ type: 'text', text: 'Part 1 done.' }, { type: 'toolCall', id: 'call-2', name: 'edit', arguments: { path: 'wordfreq.html', edits: [{ oldText: '// __PART2__', newText: `${part('logic')}\n// __PART3__` }] } }] },
    { role: 'toolResult', toolCallId: 'call-2', toolName: 'edit', content: [{ type: 'text', text: 'Successfully replaced 1 block(s) in wordfreq.html.' }], isError: false }] };
  await h.runtime.generate(writing, options);
  const sent = h.chat.mock.calls[0]![0] as Chat;
  // Calls that already ran are cut until a response has room for a whole part: three eighths of the window.
  expect((h.chat.mock.calls[0]![1] as { maxTokens: number }).maxTokens).toBeGreaterThanOrEqual(9216);
  const [write, edit] = [sent.messages[2]!.toolCalls![0]!.arguments, sent.messages[4]!.toolCalls![0]!.arguments];
  const newText = (edit.edits as { oldText: string; newText: string }[])[0]!;
  // The cut parts keep their start and their end marker, and say the call ran; the rest of each call is intact.
  for (const text of [write.content as string, newText.newText]) {
    expect(text).toMatch(/\n\[Warp: lines \d+–\d+ of this earlier call are not repeated here to leave room in the 24,576-token window; the call ran and the file on disk is complete\]\n/);
    expect(text).toMatch(/^\/\/ (head|logic) 1: /); expect(text).toMatch(/\/\/ __PART\d__$/);
  }
  expect(write.path).toBe('wordfreq.html'); expect(newText.oldText).toBe('// __PART2__');
  // Pi's own messages are untouched.
  expect(((writing.messages[1]!.content as unknown as { arguments: { content: string } }[])[0]!).arguments.content).not.toContain('[Warp:');
  await h.runtime.dispose();
});
