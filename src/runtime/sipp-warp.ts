import type { SippClient, EndpointRef, SippTextRun, ChatMessage } from '@sipphq/sipp-server';
import type { WarpConfiguration } from '../provider/models.js';
import type { WarpCapabilities, WarpModel, WarpRuntime, WarpRequest, WarpResult, WarpUsage } from './types.js';
import { inspectNativeReadiness } from './readiness.js';
import { namedEffort } from './uma.js';
import { createClient, gpuInfo, loadSipp, memoryBreakdown, sessionFixes, warpRuntimeConfig, type GpuInfo, type SippNative } from './sipp.js';
import { assertWeightsFit } from './fitting.js';
import { diagnosticTrace } from '../telemetry/trace.js';
export type SippModule = Pick<SippNative, 'SippClient' | 'Endpoint' | 'getActiveBackend' | 'backendObservabilityJson' | 'warpDeviceBudget'>;
/** What a runtime reports to its owner: the window a load fitted, for a configuration whose window was pending. */
export interface WarpRuntimeHooks { onFitted?(contextWindow: number): void }
const loadNative: (backend: WarpConfiguration['backend']) => Promise<SippModule> = loadSipp;
function explainLoadError(error: unknown, gpu: GpuInfo, configuration: WarpConfiguration): unknown {
  if (!(error instanceof Error)) return error;
  // Sipp refuses a session that does not fit beside the weights in raw bytes; say where the GPU's memory goes
  // and what makes room. Weights that cannot fit were refused before the load.
  if (/device bytes|no context window fits/i.test(error.message)) {
    const kv = configuration.metadata.tuningDomains.kv_format;
    const smallerKv = !!kv && kv.maximum >= 1 && (configuration.load?.tuning?.kv_format ?? kv.default) === 0;
    const stated = !configuration.pendingFit;
    return new Error(`The weights fit, but ${stated ? `a ${configuration.model.contextWindow.toLocaleString('en-US')}-token window does not fit beside them` : 'no context window fits beside them'}. ${memoryBreakdown(gpu, configuration.metadata.weightBytes)}.
${sessionFixes(gpu, smallerKv, stated)}
(${error.message})`, { cause: error });
  }
  if (!/artifact_build_id [a-f0-9]{64} does not match the sealed content identity [a-f0-9]{64}/i.test(error.message)) return error;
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
  readonly identity: { engine: string; backend: string };
  private client?: SippClient;
  private endpoint?: EndpointRef;
  private run?: SippTextRun;
  private pending?: Promise<WarpResult>;
  private disposed = false;
  private readonly endpointId = 'pi-warp';
  /** Wall time of the completed artifact registration and endpoint load. */
  loadMs?: number;
  constructor(private configuration?: WarpConfiguration, private readonly load = loadNative, private readonly hooks: WarpRuntimeHooks = {}) {
    this.identity = { engine: 'Warp', backend: configuration?.backend ?? 'cuda' };
  }
  rebind(model: WarpModel): void {
    if (!this.configuration || model.contextWindow !== this.configuration.model.contextWindow) throw new Error('A rebound Warp model must keep its loaded window');
    this.configuration = { ...this.configuration, model };
  }
  /** What the configured artifact sealed; nothing without one. */
  get capabilities(): WarpCapabilities {
    return this.configuration?.model.capabilities ?? { tools: false, thinking: false };
  }
  private validateRequest(request: WarpRequest): void {
    const configuration = this.configuration;
    if (!configuration) throw new Error('No Warp model is configured; pick or add one with /warp models, or download one with /warp hub');
    if (request.model !== configuration.model.id) throw new Error('Requested model does not match UMA identity');
    if (request.toolChoice !== undefined && request.toolChoice !== 'auto' && request.toolChoice !== 'none') throw new Error('Unsupported tool choice: Sipp supports auto and none only');
    if (request.tools.length && !this.capabilities.tools) throw new Error('This UMA artifact declares no tool-call family; structured tools are unavailable');
    if (request.maxTokens !== undefined && (!Number.isSafeInteger(request.maxTokens) || request.maxTokens < 1)) throw new Error('Invalid Warp output limit');
  }
  /** What the template renders: the conversation, the offered tools, whether the model reasons and how hard. */
  private chatInput(request: WarpRequest) {
    const effort = namedEffort(this.capabilities, request.thinking);
    return { messages: toSippMessages(request),
      ...(request.tools.length && request.toolChoice !== 'none' ? { tools: request.tools } : {}),
      ...(this.capabilities.thinking && this.capabilities.thinkingSwitchable ? { reasoning: request.thinking !== undefined } : {}),
      ...(effort ? { reasoningEffort: effort } : {}) };
  }
  private guard(signal: AbortSignal): void {
    signal.throwIfAborted();
    if (this.disposed) throw new Error('Warp runtime is disposed');
  }
  async warm(signal: AbortSignal): Promise<void> {
    if (!this.configuration) throw new Error('No Warp model is configured; pick or add one with /warp models, or download one with /warp hub');
    if (this.pending) return;
    this.guard(signal);
    await this.initialize(signal);
  }
  /** Loads the artifact once. The endpoint outlives failed and aborted requests; only dispose releases it. */
  private async initialize(signal: AbortSignal): Promise<void> {
    if (this.endpoint) return;
    const configuration = this.configuration!;
    const started = performance.now();
    if (this.load === loadNative) {
      const readiness = await inspectNativeReadiness(configuration);
      if (!readiness.ready) throw new Error(readiness.checks.filter(check => !check.ok).map(check => check.detail).join('\n'));
    }
    this.guard(signal);
    const native = await this.load(configuration.backend); this.guard(signal);
    if (native.getActiveBackend() !== configuration.backend) throw new Error(`Sipp backend mismatch: ${configuration.backend} required`);
    // The device budget: free memory less the reserve Warp keeps. A window fitted at this load is the largest
    // that fits beside the weights; a stated window spends what it leaves on longer prefill submissions.
    const { gpuReserveBytes, ...load } = configuration.load ?? {};
    const gpu = gpuInfo(native, load.gpu, gpuReserveBytes);
    assertWeightsFit(gpu, configuration.metadata.weightBytes);
    const pending = configuration.pendingFit;
    const client = createClient(native);
    this.client = client;
    try {
      const model = await client.models.add([configuration.artifactPath]); this.guard(signal);
      const endpoint = await client.add(this.endpointId, native.Endpoint.local(model, {
        runtime: warpRuntimeConfig({ ...load, ...(pending ? {} : { contextWindow: configuration.model.contextWindow }), deviceMemoryBytes: gpu.budgetBytes }) }));
      this.guard(signal);
      if (pending) {
        // Sipp served the largest window the budget admits; this load measured it, and later loads state it.
        const { contextWindow } = await client.prepareChat([{ role: 'user', content: 'fit' }], { endpoint, maxTokens: 1 });
        this.configuration = { ...configuration, model: { ...configuration.model, contextWindow }, pendingFit: false };
        this.hooks.onFitted?.(contextWindow);
      }
      this.endpoint = endpoint;
      this.loadMs = performance.now() - started;
    } catch (error) {
      await client.remove(this.endpointId).catch(() => {});
      this.client = undefined;
      throw explainLoadError(error, gpu, configuration);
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
      const input = this.chatInput(request);
      // A response may use whatever the window leaves: Warp allocates nothing for output, so the window is the
      // only bound. A response that fills it ends below Pi's limit, which Pi compacts and retries; an input that
      // alone outgrows the window still asks for one token, so Sipp refuses it for Pi's overflow recovery.
      const budget = await this.client!.prepareChat(input, { endpoint: this.endpoint, maxTokens: 1 }); guard();
      const room = budget.contextWindow - budget.inputTokens;
      return await this.complete(input, Math.max(1, Math.min(request.maxTokens ?? room, room)), request.temperature, guard, onEvent, traceId);
    } catch (error) {
      this.run?.cancel('caller_cancelled');
      throw error;
    } finally { signal.removeEventListener('abort', cancel); this.run = undefined; }
  }
  /** One Sipp chat run, streamed to Pi as it decodes. */
  private async complete(input: ReturnType<SippWarpRuntime['chatInput']>, maxTokens: number, temperature: number | undefined, guard: () => void,
    onEvent: Parameters<WarpRuntime['generate']>[1]['onEvent'], traceId: string | undefined): Promise<WarpResult> {
    const options = { emitTokens: true, maxTokens, temperature };
    diagnosticTrace('sipp-request', { configuration: this.configuration, request: { input, options } }, traceId);
    const run = this.client!.chat(input, { ...options, endpoint: this.endpoint });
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
    const usage: WarpUsage = { inputTokens: final.usage?.inputTokens, outputTokens: final.usage?.outputTokens,
      totalTokens: final.usage?.totalTokens, cacheReadTokens: final.localStats?.cacheHits };
    for (const key of Object.keys(usage) as (keyof WarpUsage)[]) if (usage[key] === undefined) delete usage[key];
    const nativeStats = final.localStats;
    if (final.finishReason === 'tool_use') return { stopReason: 'toolUse', usage, nativeStats };
    if (final.finishReason !== 'stop' && final.finishReason !== 'length') throw new Error(`Unexpected Sipp finish reason: ${final.finishReason}`);
    return { stopReason: final.finishReason, usage, nativeStats };
  }
  async dispose(): Promise<void> {
    this.disposed = true; this.run?.cancel('server_shutdown');
    await this.pending?.catch(() => {});
    this.endpoint = undefined;
    // The client stays until its endpoint is removed, so a failed release can be retried.
    await this.client?.remove(this.endpointId);
    this.client = undefined;
  }
}
