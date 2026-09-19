import path from 'node:path';
import { getAgentDir, type ExtensionAPI } from '@earendil-works/pi-coding-agent';
import { readConfiguration } from '../src/provider/models.js';
import { registerWarpExtension } from '../src/provider/extension.js';
import { SippWarpRuntime } from '../src/runtime/sipp-warp.js';
import { inspectNativeReadiness } from '../src/runtime/readiness.js';

export default async function warp(pi: ExtensionAPI): Promise<void> {
  // Pi has no per-extension settings; extensions keep their configuration under the agent directory.
  const configurationPath = path.join(getAgentDir(), 'extensions', 'warp.json');
  let configuration: Awaited<ReturnType<typeof readConfiguration>> | undefined;
  let configurationError = '';
  try { configuration = await readConfiguration(configurationPath); }
  catch (error) {
    configurationError = (error as NodeJS.ErrnoException).code === 'ENOENT'
      ? `No Warp configuration at ${configurationPath}; run npm run setup -- --artifact <local.uma>.`
      : `Warp configuration ${configurationPath}: ${error instanceof Error ? error.message : String(error)}`;
  }
  registerWarpExtension(pi, { runtime: new SippWarpRuntime(configuration), model: configuration?.model, vramFraction: configuration?.vramFraction,
    configurationPath, readiness: await inspectNativeReadiness(configuration), configurationError });
}
