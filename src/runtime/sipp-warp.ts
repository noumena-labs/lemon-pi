import type { SippClient, EndpointRef, SippTextRun, ChatMessage } from '@sipphq/sipp-server';
import type { WarpConfiguration } from '../provider/models.js';
import type { WarpCapabilities, WarpRuntime, WarpRequest, WarpResult } from './types.js';
import { inspectNativeReadiness } from './readiness.js';
import { diagnosticTrace } from '../telemetry/trace.js';
export type SippModule = Pick<typeof import('@sipphq/sipp-server'), 'SippClient' | 'Endpoint' | 'getActiveBackend'>;
async function loadNative(): Promise<SippModule> {
  process.env.SIPP_NODE_BACKEND = 'cuda';
  delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
  const module = await import('@sipphq/sipp-server');
  return ('default' in module ? module.default : module) as SippModule;
}
function explainLoadError(error: unknown): unknown {
  if (!(error instanceof Error) || !/artifact_build_id [a-f0-9]{64} does not match the sealed content identity [a-f0-9]{64}/i.test(error.message)) return error;
  return new Error(`${error.message}\nThe UMA's manifest and sealed contents disagree. Rebake the UMA with a Forge CLI built from the same Sipp source as this runtime, then retry. Changing warp.json or refitting context cannot repair the UMA.`, { cause: error });
}
/** Pi's history, in the shape Sipp renders through the artifact's own chat template. */
function toSippMessages(request: WarpRequest): ChatMessage[] {
  const messages: ChatMessage[] = request.systemPrompt === undefined ? [] : [{ role: 'system', content: request.systemPrompt }];
  for (const message of request.messages) {
    const text = (parts: readonly { type: string; text?: string }[]) => parts.map(part => part.type === 'text' ? part.text ?? '' : '').join('');
    if (message.role === 'toolResult') { messages.push({ role: 'tool', content: (message.isError ? '[Tool execution failed]\n' : '') + text(message.content), toolCallId: message.toolCallId, toolName: message.toolName }); continue; }
    if (message.role === 'user') { messages.push({ role: 'user', content: text(message.content) }); continue; }
    const thinking = message.content.map(part => part.type === 'thinking' ? part.thinking : '').join('');
    const toolCalls = message.content.flatMap(part => part.type === 'toolCall' ? [{ id: part.id, name: part.name, arguments: part.arguments }] : []);
    messages.push({ role: 'assistant', content: text(message.content), ...(thinking ? { thinking } : {}), ...(toolCalls.length ? { toolCalls } : {}) });
  }
  return messages;
}
export class SippWarpRuntime implements WarpRuntime {
  readonly identity = { engine: 'Warp', backend: 'cuda' };
  private client?: SippClient;
  private endpoint?: EndpointRef;
  private run?: SippTextRun;
  private pending?: Promise<WarpResult>;
  private disposed = false;
  private readonly endpointId = 'pi-warp';
  constructor(private readonly configuration?: WarpConfiguration, private readonly load = loadNative) {}
  /** What the configured artifact sealed; nothing without one. */
  get capabilities(): WarpCapabilities {
    return this.configuration?.model.capabilities ?? { tools: false, thinking: false };
  }
  private validateRequest(request: WarpRequest): void {
    const configuration = this.configuration;
    if (!configuration) throw new Error('Configure a local UMA with npm run setup -- --artifact <path>');
    if (request.model !== configuration.model.id) throw new Error('Requested model does not match UMA identity');
    if (request.toolChoice !== undefined && request.toolChoice !== 'auto' && request.toolChoice !== 'none') throw new Error('Unsupported tool choice: Sipp supports auto and none only');
    if (request.tools.length && !this.capabilities.tools) throw new Error('This UMA artifact declares no tool-call family; structured tools are unavailable');
    if (!Number.isSafeInteger(request.maxTokens) || request.maxTokens < 1 || request.maxTokens > configuration.model.maxTokens) throw new Error('Invalid Warp output limit');
  }
  private chatRequest(request: WarpRequest) {
    return { messages: toSippMessages(request), emitTokens: true,
      ...(request.tools.length && request.toolChoice !== 'none' ? { tools: request.tools } : {}),
      ...(this.capabilities.thinking && this.capabilities.thinkingSwitchable ? { reasoning: request.thinking !== undefined } : {}),
      options: { maxTokens: request.maxTokens, temperature: request.temperature } };
  }
  private guard(signal: AbortSignal): void {
    signal.throwIfAborted();
    if (this.disposed) throw new Error('Warp runtime is disposed');
  }
  /** Loads the artifact once. The endpoint outlives failed and aborted requests; only dispose releases it. */
  private async initialize(signal: AbortSignal): Promise<void> {
    if (this.endpoint) return;
    const configuration = this.configuration!;
    if (this.load === loadNative) {
      const readiness = await inspectNativeReadiness(configuration);
      if (!readiness.ready) throw new Error(readiness.checks.filter(check => !check.ok).map(check => check.detail).join('\n'));
    }
    this.guard(signal);
    const native = await this.load(); this.guard(signal);
    if (native.getActiveBackend() !== 'cuda') throw new Error('Sipp backend mismatch: CUDA required');
    const client = new native.SippClient();
    this.client = client;
    try {
      const model = await client.models.add([configuration.artifactPath]); this.guard(signal);
      // The full f16 KV window already occupies nearly all of a 24 GiB card. A settled-state
      // pool cut matched short-prompt decode from ~75 to 15-40 tok/s in the 124,928-context
      // comparison; live continuation remains available without that pool.
      const endpoint = await client.add(this.endpointId, native.Endpoint.local(model, { runtime: {
        context: { n_ctx: configuration.model.contextWindow }, warp: { kv_cache_bytes: 0 },
      } }));
      this.guard(signal);
      this.endpoint = endpoint;
    } catch (error) {
      await client.remove(this.endpointId).catch(() => {});
      this.client = undefined;
      throw explainLoadError(error);
    }
  }
  generate(request: WarpRequest, options: Parameters<WarpRuntime['generate']>[1]): Promise<WarpResult> {
    if (this.disposed) return Promise.reject(new Error('Warp runtime is disposed'));
    if (this.pending) return Promise.reject(new Error('Overlapping Warp generation is not supported'));
    const pending = this.generateOnce(request, options);
    this.pending = pending;
    void pending.finally(() => { if (this.pending === pending) this.pending = undefined; }).catch(() => {});
    return pending;
  }
  private async generateOnce(request: WarpRequest, { signal, onEvent, traceId }: Parameters<WarpRuntime['generate']>[1]): Promise<WarpResult> {
    const guard = () => this.guard(signal);
    guard();
    this.validateRequest(request);
    const cancel = () => this.run?.cancel('caller_cancelled');
    signal.addEventListener('abort', cancel, { once: true });
    try {
      await this.initialize(signal);
      const sippRequest = this.chatRequest(request);
      diagnosticTrace('sipp-request', { configuration: this.configuration, request: sippRequest }, traceId);
      const run = this.client!.chat({ ...sippRequest, endpoint: this.endpoint });
      this.run = run;
      const response = run.response;
      void response.catch(() => {});
      let text = '', thinking = '';
      for await (const batch of run.tokens) {
        guard();
        if (batch.kind !== 'text' && batch.kind !== 'thinking') throw new Error(`Unknown Sipp stream kind: ${batch.kind}`);
        if (!batch.text) continue;
        if (batch.kind === 'thinking') { thinking += batch.text; onEvent({ type: 'thinking', delta: batch.text }); }
        else { text += batch.text; onEvent({ type: 'text', delta: batch.text }); }
      }
      const final = await response; guard();
      diagnosticTrace('sipp-response', { ...final, endpoint: undefined }, traceId);
      const calls = final.toolCalls ?? [];
      if (!Array.isArray(calls) || (final.finishReason === 'tool_use') !== (calls.length > 0)) throw new Error('Sipp calls and finish reason disagree');
      const ids = new Set<string>();
      for (const call of calls) {
        if (!call || typeof call.id !== 'string' || !call.id || ids.has(call.id) || typeof call.name !== 'string' || !call.name || !call.arguments || typeof call.arguments !== 'object' || Array.isArray(call.arguments)) throw new Error('Malformed Sipp tool call or duplicate ID');
        ids.add(call.id);
      }
      if (!final.text.startsWith(text)) throw new Error('Sipp final text differs from streamed text');
      if (!(final.thinking ?? '').startsWith(thinking)) throw new Error('Sipp final reasoning differs from streamed reasoning');
      if ((final.thinking ?? '').length > thinking.length) onEvent({ type: 'thinking', delta: final.thinking.slice(thinking.length) });
      if (final.text.length > text.length) onEvent({ type: 'text', delta: final.text.slice(text.length) });
      for (const call of calls) onEvent({ type: 'tool-call', id: call.id, name: call.name, arguments: call.arguments });
      const usage = { ...final.usage, cacheReadTokens: final.localStats?.cacheHits };
      const nativeStats = final.localStats;
      if (final.finishReason === 'tool_use') return { stopReason: 'toolUse', usage, nativeStats };
      if (final.finishReason !== 'stop' && final.finishReason !== 'length') throw new Error(`Unexpected Sipp finish reason: ${final.finishReason}`);
      return { stopReason: final.finishReason, usage, nativeStats };
    } catch (error) {
      this.run?.cancel('caller_cancelled');
      throw error;
    } finally { signal.removeEventListener('abort', cancel); this.run = undefined; }
  }
  async dispose(): Promise<void> {
    this.disposed = true; this.run?.cancel('server_shutdown');
    await this.pending?.catch(() => {});
    const client = this.client;
    this.endpoint = undefined; this.client = undefined;
    await client?.remove(this.endpointId);
  }
}
