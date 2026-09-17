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
  if (!ask || options.artifact || options.config) return selected;
  const previous = await exists(location.development) ? await readJson(location.development) : {};
  const descriptor = previous.descriptor ?? location.descriptor;
  let current;
  if (await exists(descriptor)) {
    try {
      const config = await readJson(descriptor);
      if (typeof config.artifactPath === 'string') current = path.resolve(path.dirname(descriptor), config.artifactPath);
    } catch (error) { console.log(`Cannot read existing UMA configuration: ${error.message}`); }
  }
  if (current) {
    console.log(`Current UMA: ${current}`);
    if (!await confirm('Replace the configured UMA?', ask)) return selected;
  } else if (!previous.descriptor && process.env.WARP_CONFIG_PATH) return selected;
  const answer = (await ask('Local CUDA UMA path (blank keeps current configuration): ')).trim();
  const artifact = answer.replace(/^"(.*)"$/, '$1');
  if (artifact) selected.artifact = path.resolve(artifact);
  return selected;
}
