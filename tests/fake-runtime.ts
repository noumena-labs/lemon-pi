import type { WarpRuntime, WarpRequest, WarpResult } from '../src/runtime/types.js';
import type { WarpRuntimeEvent } from '../src/runtime/events.js';

export type Step = WarpRuntimeEvent | { type: 'delay'; ms: number } | { type: 'error'; message: string };

/** Test-only; never exported by the package or selected through configuration. */
export class FakeRuntime implements WarpRuntime {
  identity = { engine: 'test-only', backend: 'fake', version: 'test-1' };
  capabilities = { tools: true, thinking: true };
  requests: WarpRequest[] = [];
  signals: AbortSignal[] = [];
  disposed = false;
  warm?: WarpRuntime['warm'];
  rebind?: WarpRuntime['rebind'];
  constructor(public steps: Step[] = [], public result: WarpResult = { stopReason: 'stop' }) {}

  async generate(request: WarpRequest, options: Parameters<WarpRuntime['generate']>[1]): Promise<WarpResult> {
    this.requests.push(request);
    this.signals.push(options.signal);
    options.signal.throwIfAborted();
    for (const step of this.steps) {
      if (step.type === 'error') throw new Error(step.message);
      if (step.type === 'delay') {
        await new Promise<void>((resolve, reject) => {
          const onAbort = () => { clearTimeout(timer); reject(new Error('Native cancelled')); };
          const timer = setTimeout(() => { options.signal.removeEventListener('abort', onAbort); resolve(); }, step.ms);
          options.signal.addEventListener('abort', onAbort, { once: true });
        });
      } else options.onEvent(step);
      options.signal.throwIfAborted();
    }
    return this.result;
  }
  async dispose(): Promise<void> { this.disposed = true; }
}
