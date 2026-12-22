import { loadKey, type WarpConfiguration } from '../provider/models.js';
import type { WarpRuntime, WarpRequest, WarpModel } from './types.js';
import { SippWarpRuntime, type WarpRuntimeHooks } from './sipp-warp.js';

/**
 * One lease covers generation, preloading, unloading and fitting, including delayed cancellation cleanup.
 * The resident model is identified by its load key, so catalog edits that do not change what is loaded
 * (an ID, an unchanged reload) keep it instead of paying another load.
 */
export class WarpRuntimeCoordinator implements WarpRuntime {
  get identity() { return { engine: 'Warp', backend: this.resident?.runtime.identity.backend ?? this.configurations.values().next().value?.backend ?? 'cuda' }; }
  readonly capabilities = { tools: false, thinking: false };
  private configurations = new Map<string, WarpConfiguration>();
  private resident?: { key: string; id: string; runtime: WarpRuntime };
  private preloading?: { key: string; id: string; controller: AbortController };
  private tail: Promise<unknown> = Promise.resolve();
  private disposed = false;
  private releaseError?: unknown;
  /**
   * Told when a load fitted a model's window, so its owner can save it: a pending window, or the fitted window
   * `replaced`, which no longer fits.
   */
  onFitted?: (id: string, contextWindow: number, replaced?: number) => void;
  /** Told, once per load, when the OS moved some of the loaded model out of GPU memory during a response. */
  onEvicted?: (id: string, bytes: number) => void;
  constructor(configurations: WarpConfiguration[], private readonly factory: (configuration: WarpConfiguration, hooks?: WarpRuntimeHooks) => WarpRuntime = (config, hooks) => new SippWarpRuntime(config, undefined, hooks)) {
    this.setConfigurations(configurations);
  }
  /**
   * A load fitted the window: the resident model is now that window, so it is keyed and configured as
   * the saved entry will be, and saving it rebinds instead of loading again.
   */
  private fitted(runtime: WarpRuntime, configuration: WarpConfiguration, contextWindow: number) {
    const fitted: WarpConfiguration = { ...configuration, model: { ...configuration.model, contextWindow }, pendingFit: false, fitted: true };
    if (this.resident?.runtime === runtime) this.resident.key = loadKey(fitted);
    if (this.configurations.get(configuration.model.id) === configuration) this.configurations.set(configuration.model.id, fitted);
    this.onFitted?.(configuration.model.id, contextWindow, configuration.pendingFit ? undefined : configuration.model.contextWindow);
  }
  private setConfigurations(configurations: WarpConfiguration[]) {
    this.configurations = new Map(configurations.map(config => [config.model.id, config]));
  }
  get isDisposed() { return this.disposed; }
  configurationFor(id: string) { return this.configurations.get(id); }
  modelFor(id: string): WarpModel | undefined { return this.configurationFor(id)?.model; }
  /** The model whose endpoint is loaded, and how long its load took once it has completed. */
  get residentModel(): { id: string; loadMs?: number } | undefined {
    return this.resident && { id: this.resident.id, loadMs: (this.resident.runtime as { loadMs?: number }).loadMs };
  }
  /** The model a preload is loading now; a cancelled one is still settling, not loading. */
  get loadingModel(): string | undefined { return this.preloading?.controller.signal.aborted ? undefined : this.preloading?.id; }
  isResident(id: string): boolean {
    const configuration = this.configurationFor(id);
    return !!configuration && !!this.residentFor(configuration);
  }
  /**
   * Runs `action` after every earlier lease item. A caller whose signal aborts while it is still waiting
   * is released at once and its action is skipped; a started action handles the signal itself.
   */
  private exclusive<T>(action: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    let started = false;
    const result = this.tail.then(() => { started = true; signal?.throwIfAborted(); return action(); });
    this.tail = result.catch(() => {});
    if (!signal) return result;
    return new Promise<T>((resolve, reject) => {
      const onAbort = () => { if (!started) reject(signal.reason instanceof Error ? signal.reason : new Error('Warp generation aborted')); };
      signal.addEventListener('abort', onAbort, { once: true });
      result.then(value => { signal.removeEventListener('abort', onAbort); resolve(value); }, error => { signal.removeEventListener('abort', onAbort); reject(error); });
    });
  }
  private cancelPreload(unlessKey?: string) {
    if (this.preloading && this.preloading.key !== unlessKey) this.preloading.controller.abort();
  }
  private async unload() {
    if (!this.resident) return;
    // Retain the reference on failure: do not load another model while this one may still hold the GPU. The
    // next unload retries the release, so one transient failure does not end Warp for the whole process.
    try { await this.resident.runtime.dispose(); }
    catch (error) { this.releaseError = error; throw error; }
    this.resident = undefined;
    this.releaseError = undefined;
  }
  /** The resident runtime for a configuration; one whose release failed serves nothing until it is released. */
  private residentFor(configuration: WarpConfiguration): WarpRuntime | undefined {
    return !this.releaseError && this.resident?.key === loadKey(configuration) ? this.resident.runtime : undefined;
  }
  private async ensureResident(configuration: WarpConfiguration, signal: AbortSignal): Promise<WarpRuntime> {
    const existing = this.residentFor(configuration);
    if (existing) {
      // Entries with one load key share the loaded model, which answers to whichever of them is asked for.
      if (this.resident!.id !== configuration.model.id) { existing.rebind?.(configuration.model); this.resident!.id = configuration.model.id; }
      return existing;
    }
    await this.unload();
    signal.throwIfAborted();
    const runtime: WarpRuntime = this.factory(configuration, { onFitted: contextWindow => this.fitted(runtime, configuration, contextWindow),
      onEvicted: bytes => this.onEvicted?.(this.resident?.id ?? configuration.model.id, bytes) });
    this.resident = { key: loadKey(configuration), id: configuration.model.id, runtime };
    return runtime;
  }
  generate(request: WarpRequest, options: Parameters<WarpRuntime['generate']>[1]) {
    const configuration = this.configurationFor(request.model);
    // A request for another model must not wait out a preload it would discard.
    this.cancelPreload(configuration && loadKey(configuration));
    return this.exclusive(async () => {
      if (this.disposed) throw new Error('Warp runtime is disposed');
      options.signal.throwIfAborted();
      const current = this.configurationFor(request.model);
      if (!current) throw new Error(`Warp model ${request.model} is unavailable; use /warp config`);
      const runtime = await this.ensureResident(current, options.signal);
      return runtime.generate({ ...request, model: current.model.id }, options);
    }, options.signal);
  }
  /**
   * Loads a model before its first request. Resolves false when the preload was skipped or cancelled;
   * a request for the same model waits behind it instead of loading twice.
   */
  preload(id: string): Promise<boolean> {
    const configuration = this.configurationFor(id);
    if (!configuration || this.disposed) return Promise.resolve(false);
    const key = loadKey(configuration);
    // A cancelled preload still settling loads nothing; this one queues behind it and whatever cancelled it.
    if (this.preloading?.key === key && !this.preloading.controller.signal.aborted) return Promise.resolve(true);
    this.cancelPreload();
    const controller = new AbortController();
    const entry = { key, id, controller };
    this.preloading = entry;
    return this.exclusive(async () => {
      try {
        if (this.disposed || controller.signal.aborted || this.configurationFor(id) !== configuration) return false;
        const runtime = await this.ensureResident(configuration, controller.signal);
        await runtime.warm?.(controller.signal);
        return true;
      } catch (error) {
        if (controller.signal.aborted) return false;
        throw error;
      } finally { if (this.preloading === entry) this.preloading = undefined; }
    });
  }
  /**
   * Adopts a new catalog. When no model is loaded, or a configuration keeps the loaded one's key, it applies
   * at once and the resident model is rebound; otherwise it waits its turn to unload first.
   */
  async update(configurations: WarpConfiguration[]) {
    if (this.disposed) throw new Error('Warp runtime is disposed');
    const keys = new Set(configurations.map(loadKey));
    if (this.preloading && !keys.has(this.preloading.key)) this.cancelPreload();
    const resident = this.resident;
    const keep = resident && configurations.find(config => loadKey(config) === resident.key);
    if (!resident || keep) {
      if (resident && keep) { resident.runtime.rebind?.(keep.model); resident.id = keep.model.id; }
      this.setConfigurations(configurations);
      return;
    }
    await this.exclusive(async () => {
      if (this.disposed) throw new Error('Warp runtime is disposed');
      await this.unload();
      this.setConfigurations(configurations);
    });
  }
  async maintenance<T>(action: () => Promise<T>): Promise<T> {
    this.cancelPreload();
    return this.exclusive(async () => { if (this.disposed) throw new Error('Warp runtime is disposed'); await this.unload(); return action(); });
  }
  async release() { this.cancelPreload(); await this.exclusive(() => this.unload()); }
  async dispose() {
    this.disposed = true;
    this.cancelPreload();
    // The stream layer aborts the active request before calling this method.
    // The queue must settle before its endpoint is released.
    await this.exclusive(() => this.unload());
  }
}
