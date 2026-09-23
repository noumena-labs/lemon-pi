import type { WarpConfiguration } from '../provider/models.js';
import type { WarpRuntime, WarpRequest, WarpModel } from './types.js';
import { SippWarpRuntime } from './sipp-warp.js';

/** One lease covers generation, unloading and fitting, including delayed cancellation cleanup. */
export class WarpRuntimeCoordinator implements WarpRuntime {
  readonly identity = { engine: 'Warp', backend: 'cuda' };
  readonly capabilities = { tools: false, thinking: false };
  private configurations = new Map<string, WarpConfiguration>();
  private resident?: { configuration: WarpConfiguration; runtime: WarpRuntime };
  private tail: Promise<unknown> = Promise.resolve();
  private disposed = false;
  private releaseError?: unknown;
  constructor(configurations: WarpConfiguration[], private readonly factory: (configuration: WarpConfiguration) => WarpRuntime = config => new SippWarpRuntime(config)) {
    this.setConfigurations(configurations);
  }
  private setConfigurations(configurations: WarpConfiguration[]) {
    this.configurations = new Map(configurations.map(config => [config.model.id, config]));
  }
  configurationFor(id: string) { return this.configurations.get(id); }
  modelFor(id: string): WarpModel | undefined { return this.configurationFor(id)?.model; }
  private exclusive<T>(action: () => Promise<T>): Promise<T> {
    const result = this.tail.then(action);
    this.tail = result.catch(() => {});
    return result;
  }
  private async unload() {
    if (this.releaseError) throw this.releaseError;
    if (!this.resident) return;
    // Retain the reference on failure: do not load another model if release failed.
    try { await this.resident.runtime.dispose(); }
    catch (error) { this.releaseError = error; throw error; }
    this.resident = undefined;
  }
  generate(request: WarpRequest, options: Parameters<WarpRuntime['generate']>[1]) {
    return this.exclusive(async () => {
      if (this.disposed) throw new Error('Warp runtime is disposed');
      options.signal.throwIfAborted();
      const configuration = this.configurationFor(request.model);
      if (!configuration) throw new Error(`Warp model ${request.model} is unavailable; use /warp config`);
      if (this.resident?.configuration !== configuration) {
        await this.unload();
        options.signal.throwIfAborted();
        this.resident = { configuration, runtime: this.factory(configuration) };
      }
      return this.resident.runtime.generate({ ...request, model: configuration.model.id }, options);
    });
  }
  async update(configurations: WarpConfiguration[]) {
    await this.exclusive(async () => { if (this.disposed) throw new Error('Warp runtime is disposed'); await this.unload(); this.setConfigurations(configurations); });
  }
  async maintenance<T>(action: () => Promise<T>): Promise<T> {
    return this.exclusive(async () => { if (this.disposed) throw new Error('Warp runtime is disposed'); await this.unload(); return action(); });
  }
  async release() { await this.exclusive(() => this.unload()); }
  async dispose() {
    this.disposed = true;
    // The stream layer aborts the active request before calling this method.
    // The queue must settle before its endpoint is released.
    await this.exclusive(() => this.unload());
  }
}
