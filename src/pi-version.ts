import { readFileSync, realpathSync } from 'node:fs';
import path from 'node:path';

/**
 * The oldest Pi lemon-pi runs on; it matches the peer dependency range in package.json. Pi installs a package without
 * enforcing that range, and an older Pi fails later with an unrelated error: before 0.81, `registerProvider` takes a
 * name and a config, so the provider lemon-pi passes reads as a name and Pi fails reading `streamSimple` of a missing
 * config.
 */
export const MIN_PI_VERSION = '1.0.0';

const PI_PACKAGES = new Set(['@earendil-works/pi-coding-agent', '@mariozechner/pi-coding-agent']);
const UPGRADE = `Upgrade Pi to ${MIN_PI_VERSION} or newer (run \`pi update self\`), then start it again.`;

function parse(version: string): [number, number, number] | undefined {
  const match = /^v?(\d+)\.(\d+)\.(\d+)/.exec(version.trim());
  return match ? [Number(match[1]), Number(match[2]), Number(match[3])] : undefined;
}

/** Why lemon-pi cannot run on Pi `version`, or undefined when it can; a version that does not parse is let through. */
export function piVersionProblem(version: string): string | undefined {
  const current = parse(version), minimum = parse(MIN_PI_VERSION)!;
  if (!current) return undefined;
  for (let i = 0; i < 3; i++) {
    if (current[i]! > minimum[i]!) return undefined;
    if (current[i]! < minimum[i]!) return `lemon-pi needs Pi ${MIN_PI_VERSION} or newer, but this is Pi ${version}. ${UPGRADE}`;
  }
  return undefined;
}

/**
 * The version of the Pi running this process, read from the Pi package holding its entry script. Importing `VERSION`
 * from Pi does not work: an older Pi loads lemon-pi natively, so the import resolves to the Pi npm installed beside
 * lemon-pi as a peer dependency, not to the Pi running it.
 */
export function hostPiVersion(entry: string | undefined = process.argv[1]): string | undefined {
  if (!entry) return undefined;
  let directory;
  try { directory = path.dirname(realpathSync(entry)); } catch { directory = path.dirname(path.resolve(entry)); }
  for (;;) {
    try {
      const pkg = JSON.parse(readFileSync(path.join(directory, 'package.json'), 'utf8'));
      if (PI_PACKAGES.has(pkg?.name) && typeof pkg.version === 'string') return pkg.version;
    } catch { /* No readable package.json here; keep looking up. */ }
    const parent = path.dirname(directory);
    if (parent === directory) return undefined;
    directory = parent;
  }
}

/**
 * Why lemon-pi cannot run on the Pi that loaded it, or undefined when it can. When Pi's version cannot be found, such as
 * in a compiled Pi binary, the extension API tells a Pi older than 0.99 apart; 0.99 itself is let through.
 */
export function hostPiProblem(pi: object, entry: string | undefined = process.argv[1]): string | undefined {
  const version = hostPiVersion(entry);
  if (version !== undefined) return piVersionProblem(version);
  if (typeof (pi as { registerVirtualModel?: unknown }).registerVirtualModel !== 'function') {
    return `lemon-pi needs Pi ${MIN_PI_VERSION} or newer, and this Pi is older. ${UPGRADE}`;
  }
  return undefined;
}
