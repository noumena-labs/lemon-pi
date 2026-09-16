import type { SippClient, EndpointRef, SippTextRun, ChatMessage } from '@sipphq/sipp-server';
import type { WarpConfiguration } from '../provider/models.js';
import type { WarpRuntime, WarpRequest, WarpResult } from './types.js';
import { inspectNativeReadiness } from './readiness.js';
export type SippModule = Pick<typeof import('@sipphq/sipp-server'), 'SippClient' | 'Endpoint' | 'getActiveBackend'>;
async function loadNative(): Promise<SippModule> {
  process.env.SIPP_NODE_BACKEND = 'cuda';
  delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
  const module = await import('@sipphq/sipp-server');
  return ('default' in module ? module.default : module) as SippModule;
}
export class SippWarpRuntime implements WarpRuntime {
  readonly identity = { engine: 'Warp', backend: 'cuda' };
  readonly capabilities = { tools: false, thinking: false };
  private client?: SippClient;
  private endpoint?: EndpointRef;
  private run?: SippTextRun;
  private pending?: Promise<WarpResult>;
  private disposed = false;
  private readonly endpointId = 'pi-warp';
  constructor(private readonly configuration?: WarpConfiguration, private readonly load = loadNative) {}
  generate(request: WarpRequest, options: Parameters<WarpRuntime['generate']>[1]): Promise<WarpResult> {
    if (this.disposed) return Promise.reject(new Error('Warp runtime is disposed'));
    if (this.pending) return Promise.reject(new Error('Overlapping Warp generation is not supported'));
    const pending = this.generateOnce(request, options);
    this.pending = pending;
    void pending.finally(() => { if (this.pending === pending) this.pending = undefined; }).catch(() => {});
    return pending;
  }
  private async generateOnce(request: WarpRequest, { signal, onEvent }: Parameters<WarpRuntime['generate']>[1]): Promise<WarpResult> {
    const guard = () => { signal.throwIfAborted(); if (this.disposed) throw new Error('Warp runtime is disposed'); };
    guard();
    const configuration = this.configuration;
    if (!configuration) throw new Error('Configure a local UMA with npm run setup -- --artifact <path>');
    if (request.model !== configuration.model.id) throw new Error('Requested model does not match UMA identity');
    if (request.tools.length || request.messages.some(message => message.role === 'toolResult' || message.content.some(part => part.type !== 'text'))) throw new Error('This Sipp build supports text chat only; tools and thinking are unavailable');
    if (!Number.isSafeInteger(request.maxTokens) || request.maxTokens < 1 || request.maxTokens > configuration.model.maxTokens) throw new Error('Invalid Warp output limit');
    const cancel = () => this.run?.cancel('caller_cancelled');
    signal.addEventListener('abort', cancel, { once: true });
    try {
      if (!this.endpoint) {
        if (this.load === loadNative) {
          const readiness = await inspectNativeReadiness(configuration);
          if (!readiness.ready) throw new Error(readiness.checks.filter(check => !check.ok).map(check => check.detail).join('\n'));
        }
        guard();
        const native = await this.load(); guard();
        if (native.getActiveBackend() !== 'cuda') throw new Error('Sipp backend mismatch: CUDA required');
        this.client = new native.SippClient();
        const model = await this.client.models.add([configuration.artifactPath]); guard();
        this.endpoint = await this.client.add(this.endpointId, native.Endpoint.local(model, { runtime: { context: { n_ctx: configuration.model.contextWindow } } }));
        guard();
      }
      const messages: ChatMessage[] = request.systemPrompt === undefined ? [] : [{ role: 'system', content: request.systemPrompt }];
      for (const message of request.messages) messages.push({ role: message.role, content: message.content.map(part => part.type === 'text' ? part.text : '').join('') });
      const run = this.client!.chat({ endpoint: this.endpoint, messages, emitTokens: true, options: { maxTokens: request.maxTokens, temperature: request.temperature } });
      this.run = run;
      const response = run.response;
      void response.catch(() => {});
      let streamed = '';
      for await (const batch of run.tokens) { guard(); if (batch.text) { streamed += batch.text; onEvent({ type: 'text', delta: batch.text }); } }
      const final = await response; guard();
      if (!final.text.startsWith(streamed)) throw new Error('Sipp final text differs from streamed text');
      if (final.text.length > streamed.length) onEvent({ type: 'text', delta: final.text.slice(streamed.length) });
      if (final.finishReason !== 'stop' && final.finishReason !== 'length') throw new Error(`Unexpected Sipp finish reason: ${final.finishReason}`);
      return { stopReason: final.finishReason, usage: final.usage };
    } catch (error) {
      this.run?.cancel('caller_cancelled');
      await this.release();
      throw error;
    } finally { signal.removeEventListener('abort', cancel); this.run = undefined; }
  }
  private async release(): Promise<void> {
    const client = this.client, endpoint = this.endpoint;
    this.endpoint = undefined; this.client = undefined;
    if (client && endpoint) await client.remove(this.endpointId);
  }
  async dispose(): Promise<void> {
    this.disposed = true; this.run?.cancel('server_shutdown');
    await this.pending?.catch(() => {});
    await this.release();
  }
}
