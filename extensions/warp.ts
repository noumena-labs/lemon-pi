import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import { readConfiguration } from '../src/provider/models.js';
import { registerWarpExtension } from '../src/provider/extension.js';
import { SippWarpRuntime } from '../src/runtime/sipp-warp.js';
import { inspectNativeReadiness } from '../src/runtime/readiness.js';

export default async function warp(pi: ExtensionAPI): Promise<void> {
  let configuration: Awaited<ReturnType<typeof readConfiguration>> | undefined;
  let configurationError = 'Set WARP_CONFIG_PATH to a local JSON model descriptor; see README.md.';
  if (process.env.WARP_CONFIG_PATH) {
    try { configuration = await readConfiguration(process.env.WARP_CONFIG_PATH); configurationError = ''; }
    catch (error) { configurationError = `Warp configuration: ${error instanceof Error ? error.message : String(error)}`; }
  }
  registerWarpExtension(pi, { runtime: new SippWarpRuntime(configuration), model: configuration?.model,
    readiness: await inspectNativeReadiness(configuration), configurationError });
}
