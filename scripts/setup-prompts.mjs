import path from 'node:path';
import { exists, readJson } from './environment.mjs';
import { sippSource, vendorSipp } from './vendor-sipp.mjs';

export async function confirm(question, ask) {
  while (true) {
    const answer = (await ask(`${question} [y/N]: `)).trim().toLowerCase();
    if (['', 'n', 'no'].includes(answer)) return false;
    if (['y', 'yes'].includes(answer)) return true;
    console.log('Please answer Yes or No.');
  }
}

/** Runs before dependency installation so npm sees the newly imported local packages. */
export async function setupChoices(location, options, ask, importSipp = vendorSipp) {
  const selected = { ...options };
  const source = path.join(sippSource, '.build/artifacts/npm');
  const update = options.updateSipp || (ask && await confirm(`Pull the latest staged Sipp build from ${source} into this repository?`, ask));
  if (update) await importSipp({ stage: false });
  else if (!ask) console.log('Keeping vendored Sipp. Use --update-sipp to import the latest staged local build.');
  if (!ask || options.artifact) return selected;
  const descriptor = location.descriptor;
  let hasLibrary = false;
  if (await exists(descriptor)) {
    try {
      const config = await readJson(descriptor);
      if (Array.isArray(config.models)) {
        hasLibrary = config.models.length > 0;
        console.log('Model library: ' + config.models.map(entry => entry.id ?? entry.artifactPath).join(', '));
      }
    } catch (error) { console.log(`Cannot read existing UMA configuration: ${error.message}`); }
  }
  if (hasLibrary) {
    if (!await confirm('Add or reconfigure a UMA in the library?', ask)) return selected;
  }
  const answer = (await ask('Local CUDA UMA path (blank keeps current configuration): ')).trim();
  const artifact = answer.replace(/^"(.*)"$/, '$1');
  if (artifact) selected.artifact = path.resolve(artifact);
  return selected;
}
