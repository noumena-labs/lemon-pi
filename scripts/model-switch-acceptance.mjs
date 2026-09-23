/** Opt-in real CUDA switching. Does not edit the developer's configuration or sessions. */
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { build, root } from './environment.mjs';

const artifacts = process.argv.slice(2);
if (artifacts.length !== 2) throw new Error('Usage: npm run test:native:models -- <first.uma> <second.uma>');
await build();
const { parseCatalog } = await import(pathToFileURL(path.join(root, 'dist/src/provider/catalog.js')));
const { WarpRuntimeCoordinator } = await import(pathToFileURL(path.join(root, 'dist/src/runtime/coordinator.js')));
const { createWarpProvider } = await import(pathToFileURL(path.join(root, 'dist/src/provider/provider.js')));
const catalog = await parseCatalog({ version: 2, models: artifacts.map(artifactPath => ({ artifactPath: path.resolve(artifactPath), contextWindow: 4096, maxTokens: 64 })) }, path.join(root, 'native-model-check.json'));
if (catalog.errors.length) throw new Error(catalog.errors.map(error => error.message).join('\n'));
const runtime = new WarpRuntimeCoordinator(catalog.configurations);
const integration = createWarpProvider(runtime, () => catalog.configurations.map(config => config.model));
const models = integration.provider.getModels();
try {
  for (const index of [0, 1, 0]) {
    const model = models[index];
    console.log(`Generating with ${model.id} (previous endpoint must be released first)…`);
    const response = await integration.provider.streamSimple(model, { messages: [{ role: 'user', content: 'Say hello in one sentence.', timestamp: Date.now() }], tools: [] }, { signal: AbortSignal.timeout(120000) }).result();
    if (!['stop', 'length'].includes(response.stopReason)) throw new Error(response.errorMessage ?? response.stopReason);
    const imported = await import('@sipphq/sipp-server');
    const sipp = imported.default ?? imported;
    console.log(JSON.stringify({ model: model.id, stopReason: response.stopReason, usage: response.usage, devices: JSON.parse(sipp.backendObservabilityJson(true)).devices }));
  }
  await runtime.release();
  const imported = await import('@sipphq/sipp-server');
  const sipp = imported.default ?? imported;
  console.log(JSON.stringify({ released: true, devices: JSON.parse(sipp.backendObservabilityJson(true)).devices }));
} finally { await integration.dispose(); }
