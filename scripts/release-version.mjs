#!/usr/bin/env node
// The version a release publishes: the highest @sipphq/lemon-pi release on npm, bumped. package.json's
// version wins only when it is higher than everything published, so a deliberate jump still works.
//   node scripts/release-version.mjs <patch|minor|major>   prints the version
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const release = /^(\d+)\.(\d+)\.(\d+)$/;
const parts = version => release.exec(version)?.slice(1).map(Number);
const compare = (a, b) => { const [x, y] = [parts(a), parts(b)]; return x[0] - y[0] || x[1] - y[1] || x[2] - y[2]; };

export function nextVersion(packageVersion, published, bump) {
  if (!['patch', 'minor', 'major'].includes(bump)) throw new Error(`bump must be patch, minor or major, not ${bump}`);
  if (!parts(packageVersion)) throw new Error(`package.json version ${packageVersion} is not x.y.z`);
  // Prereleases such as 0.2.0-beta.1 do not count as released.
  const highest = published.filter(version => parts(version)).sort(compare).at(-1);
  if (!highest || compare(packageVersion, highest) > 0) return packageVersion;
  const [major, minor, patch] = parts(highest);
  return bump === 'major' ? `${major + 1}.0.0` : bump === 'minor' ? `${major}.${minor + 1}.0` : `${major}.${minor}.${patch + 1}`;
}

/** Every version of `name` on npm; none when it was never published. */
export async function publishedVersions(name) {
  const response = await fetch(`https://registry.npmjs.org/${encodeURIComponent(name)}`);
  if (response.status === 404) return [];
  if (!response.ok) throw new Error(`npm registry: HTTP ${response.status} for ${name}`);
  return Object.keys((await response.json()).versions ?? {});
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const project = JSON.parse(await readFile(path.join(root, 'package.json'), 'utf8'));
  console.log(nextVersion(project.version, await publishedVersions(project.name), process.argv[2] ?? 'patch'));
}
