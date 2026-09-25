import path from 'node:path';
import type { WarpRuntimeCoordinator } from './coordinator.js';

/**
 * Pi re-imports extensions for every `/new`, `/resume` and `/fork`, so module state does not survive a
 * session change. The coordinator, and with it the loaded model, is kept per catalog for the whole process
 * instead; reloading a 12.6 GB artifact and its session takes minutes. Bump `protocol` when the
 * coordinator's shape changes, so a newer module never drives an older instance.
 */
const protocol = 1;
interface Entry { protocol: number; coordinator: WarpRuntimeCoordinator }
const registry: Map<string, Entry> = ((globalThis as Record<symbol, unknown>)[Symbol.for('@sipphq/pi-warp/residency')] ??= new Map()) as Map<string, Entry>;
const keyOf = (filename: string) => path.resolve(filename).toLowerCase();

export function residentCoordinator(filename: string, create: () => WarpRuntimeCoordinator): WarpRuntimeCoordinator {
  const key = keyOf(filename);
  const existing = registry.get(key);
  if (existing?.protocol === protocol && !existing.coordinator.isDisposed) return existing.coordinator;
  if (existing && !existing.coordinator.isDisposed) void existing.coordinator.dispose().catch(() => {});
  const coordinator = create();
  registry.set(key, { protocol, coordinator });
  return coordinator;
}

/** Called once the coordinator is disposed at quit or reload. */
export function forgetResident(filename: string, coordinator: WarpRuntimeCoordinator): void {
  const key = keyOf(filename);
  if (registry.get(key)?.coordinator === coordinator) registry.delete(key);
}
