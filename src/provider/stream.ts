import { createAssistantMessageEventStream } from '@earendil-works/pi-ai';
import type { AssistantMessage, TranscriptContext, Model, Api, SimpleStreamOptions } from '@earendil-works/pi-ai';
import type { WarpRuntime } from '../runtime/types.js';
import type { GenerationMetrics } from '../telemetry/metrics.js';
import { MetricsState } from '../telemetry/state.js';
import { convertContext } from './messages.js';
import { ContentStream } from './content-stream.js';
import { randomUUID } from 'node:crypto';
import { diagnosticTrace } from '../telemetry/trace.js';

export function createWarpStreams(runtime: WarpRuntime, state = new MetricsState(), unavailableReason?: string) {
  let busy = false;
  let disposed = false;
  let runtimeDisposed = false;
  let compactionBlocked = false;
  // Models whose retry after a reply used up a small window reasons less (undefined: no reasoning), until Pi settles.
  const reducedReasoning = new Map<string, string | undefined>();
  let active: AbortController | undefined;
  let settled: Promise<void> = Promise.resolve();

  function generate(model: Model<Api>, context: TranscriptContext, options: SimpleStreamOptions = {}, summary = false) {
    const events = createAssistantMessageEventStream();
    const output: AssistantMessage = {
      role: 'assistant', content: [], api: model.api, provider: model.provider, model: model.id,
      usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
      stopReason: 'pending', timestamp: Date.now(),
    };
    void (async () => {
      let metrics: GenerationMetrics | undefined;
      let controller: AbortController | undefined;
      let terminal = false;
      let nativeStarted = false;
      let firstTokenAt: number | undefined;
      let ownsLease = false;
      let rejectFailure: (error: unknown) => void = () => {};
      const fail = new Promise<never>((_, reject) => { rejectFailure = reject; });
      const externalAbort = () => controller?.abort();
      const aborted = () => rejectFailure(new Error('Warp generation aborted'));
      const started = performance.now();
      const traceId = randomUUID();
      try {
        diagnosticTrace('pi-request', { model, context, options: { ...options, signal: undefined } }, traceId);
        if (options.signal?.aborted) throw new Error('Warp generation aborted');
        if (disposed) throw new Error('Warp session is disposed');
        if (compactionBlocked && !summary) throw new Error('Warp generation paused after failed compaction. Run /compact to recover, or start a new session.');
        if (busy && !active) {
          // Pi has already closed an aborted turn. Let native cleanup settle before
          // accepting its next prompt, without ever running two native requests.
          let timer: ReturnType<typeof setTimeout> | undefined;
          let stop: () => void = () => {};
          try {
            await Promise.race([settled, new Promise<never>((_, reject) => {
              stop = () => reject(new Error('Warp generation aborted'));
              options.signal?.addEventListener('abort', stop, { once: true });
              timer = setTimeout(() => reject(new Error('Warp generation is already running: native cancellation has not settled; retry after cleanup')), 5000);
            })]);
          } finally { clearTimeout(timer); options.signal?.removeEventListener('abort', stop); }
          if (disposed) throw new Error('Warp session is disposed');
          options.signal?.throwIfAborted();
        }
        if (busy) throw new Error('Warp generation is already running; concurrent requests are unsupported');
        if (unavailableReason) throw new Error(unavailableReason);
        // Pi passes the thinking budgets from its settings on every turn, whichever provider is in use. Warp has no token
        // budget to apply and ignores them; Pi's level reaches it as the template's own effort level (sipp-warp.ts).
        if (options.deferred) throw new Error('Unsupported capability: deferred generation');
        busy = true;
        ownsLease = true;
        controller = new AbortController();
        active = controller;
        controller.signal.addEventListener('abort', aborted, { once: true });
        options.signal?.addEventListener('abort', externalAbort, { once: true });
        const configured = runtime.modelFor?.(model.id);
        if (runtime.modelFor && !configured) throw new Error(`Warp model ${model.id} is unavailable; use /warp config`);
        const capabilities = configured?.capabilities ?? runtime.capabilities;
        const reduced = !summary && options.reasoning !== undefined && reducedReasoning.has(model.id);
        const request = convertContext(context, model.id, capabilities, reduced ? { ...options, reasoning: reducedReasoning.get(model.id) as SimpleStreamOptions['reasoning'] } : options,
          configured?.contextWindow ?? model.contextWindow);
        diagnosticTrace('warp-request', request, traceId);
        metrics = { model: model.id, engine: runtime.identity.engine, backend: runtime.identity.backend, startedAt: Date.now(), status: 'running' };
        state.start(metrics);
        events.push({ type: 'start', partial: output });
        const content = new ContentStream(output, events, capabilities);
        const signal = controller.signal;
        const native = Promise.resolve().then(() => {
          signal.throwIfAborted();
          return runtime.generate(request, { signal, traceId, onEvent(event) {
            diagnosticTrace('runtime-event', event, traceId);
            if (terminal || signal.aborted) return;
            try {
              if (metrics && firstTokenAt === undefined && (event.type === 'tool-start' || event.type === 'tool-call' || ((event.type === 'text' || event.type === 'thinking' || event.type === 'tool-delta') && event.delta))) {
                firstTokenAt = performance.now();
                metrics.firstTokenMs = firstTokenAt - started;
              }
              content.accept(event);
              if (metrics && event.type === 'text' && event.delta && metrics.firstTextMs === undefined) metrics.firstTextMs = performance.now() - started;
              if (metrics && (event.type === 'tool-start' || event.type === 'tool-call') && metrics.firstToolCallMs === undefined) metrics.firstToolCallMs = performance.now() - started;
            } catch (error) { rejectFailure(error); }
          } });
        });
        nativeStarted = true;
        // An aborted non-cooperative runtime keeps its lease until it settles.
        settled = native.then(() => { busy = false; }, () => { busy = false; });
        const result = await Promise.race([native, fail]);
        diagnosticTrace('runtime-result', result, traceId);
        signal.throwIfAborted();
        if (!result || !['stop', 'length', 'toolUse'].includes(result.stopReason)) throw new Error('Runtime ended without a valid stop reason');
        content.finish();
        const calls = output.content.filter(block => block.type === 'toolCall');
        if ((result.stopReason === 'toolUse') !== (calls.length > 0)) throw new Error('Runtime tool calls and stop reason disagree');
        for (const key of ['inputTokens', 'outputTokens', 'totalTokens', 'cacheReadTokens'] as const) {
          const count = result.usage?.[key];
          if (count !== undefined && (!Number.isSafeInteger(count) || count < 0)) throw new Error(`Invalid runtime token usage: ${key}`);
        }
        // Pi counts cache reads apart from input, and sums the two wherever it needs the prompt size.
        output.usage.cacheRead = result.usage?.cacheReadTokens ?? 0;
        // Cache reads are part of inputTokens, but a runtime could report them inconsistently; keep input non-negative.
        output.usage.input = Math.max(0, (result.usage?.inputTokens ?? 0) - output.usage.cacheRead);
        output.usage.output = result.usage?.outputTokens ?? 0;
        output.usage.totalTokens = result.usage?.totalTokens ?? output.usage.input + output.usage.cacheRead + output.usage.output;
        output.stopReason = result.stopReason;
        metrics.usage = result.usage;
        metrics.nativeStats = result.nativeStats;
        metrics.status = result.stopReason;
        terminal = true;
        events.push({ type: 'done', reason: result.stopReason, message: output });
      } catch (error) {
        diagnosticTrace('provider-error', String(error), traceId);
        terminal = true;
        const wasAborted = options.signal?.aborted || controller?.signal.aborted;
        output.stopReason = wasAborted ? 'aborted' : 'error';
        // Pi compacts and retries when this message reads as a context overflow; Sipp names it so.
        output.errorMessage = error instanceof Error ? error.message : String(error);
        if (error && typeof error === 'object' && 'code' in error && error.code === 'context_length_exceeded') {
          const counts = error as { inputTokens?: number; outputTokens?: number; contextWindow?: number };
          // Diagnostic details are JSON: a count Sipp did not report is left out.
          const details = Object.fromEntries((['inputTokens', 'outputTokens', 'contextWindow'] as const)
            .flatMap(key => typeof counts[key] === 'number' ? [[key, counts[key]]] : []));
          output.diagnostics = [{ type: 'context_length_exceeded', timestamp: Date.now(), details }];
        }
        if (metrics) metrics.status = output.stopReason;
        controller?.abort();
        events.push({ type: 'error', reason: output.stopReason, error: output });
      } finally {
        terminal = true;
        // Handle a setup-time failure before fail was included in Promise.race.
        void fail.catch(() => {});
        options.signal?.removeEventListener('abort', externalAbort);
        controller?.signal.removeEventListener('abort', aborted);
        if (ownsLease && !nativeStarted) busy = false;
        if (active === controller) active = undefined;
        if (metrics) {
          const finished = performance.now();
          metrics.durationMs = finished - started;
          const outputTokens = metrics.usage?.outputTokens ?? 0;
          if (firstTokenAt !== undefined && finished > firstTokenAt && outputTokens > 0) {
            metrics.wallTokensPerSecond = outputTokens * 1000 / (finished - firstTokenAt);
          }
          state.finish(metrics);
        }
        events.end();
      }
    })();
    return events;
  }

  const stream = (model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) => generate(model, context, options);
  return { stream, streamSimple: stream,
    streamCompaction: (model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) => generate(model, context, options, true),
    setCompactionBlocked: (blocked: boolean) => { compactionBlocked = blocked; },
    isCompactionBlocked: () => compactionBlocked,
    /** Has the model's next requests reason at `level` (undefined: not at all) until `clearReducedReasoning`. */
    reduceReasoning: (modelId: string, level: string | undefined) => { reducedReasoning.set(modelId, level); },
    /** Restores every model's own reasoning; returns whether any was reduced. */
    clearReducedReasoning: () => { const any = reducedReasoning.size > 0; reducedReasoning.clear(); return any; },
    state,
    /** Ends this session's streams; the runtime, and any loaded model, stays for the next session. */
    async detach() {
      disposed = true;
      active?.abort();
      // Let a cooperative cancellation settle before the next session queues behind it.
      await Promise.race([settled, new Promise(resolve => setTimeout(resolve, 5000).unref?.())]);
    },
    async dispose() {
      if (runtimeDisposed) return;
      disposed = runtimeDisposed = true;
      active?.abort();
      await runtime.dispose();
    } };
}
