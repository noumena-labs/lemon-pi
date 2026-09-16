import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import { registerWarpExtension } from '../../src/provider/extension.js';
import { DemoRuntime } from './runtime.js';

export default function demo(pi: ExtensionAPI): void {
  registerWarpExtension(pi, { runtime: new DemoRuntime(), demo: true,
    model: { id: 'pi-warp-demo', contextWindow: 16384, maxTokens: 2048, capabilities: { tools: true, thinking: false } },
    readiness: { ready: true, checks: [{ name: 'Demo', ok: true, detail: 'Scripted fixture interactions; real Pi tools, no model inference.' }] } });
}
