// Plain JavaScript so that scripts run by node without a build, such as the watchdog, share these with the plugin.
const units = { b: 1, kb: 1e3, mb: 1e6, gb: 1e9, kib: 2 ** 10, mib: 2 ** 20, gib: 2 ** 30 };

/**
 * A byte count with an optional unit: `2GiB`, `512MiB`, or plain bytes.
 * @param {string} value
 * @param {string} name the setting the error names
 * @returns {number}
 */
export function parseBytes(value, name) {
  const match = /^(\d+(?:\.\d+)?)\s*([kmg]i?b|b)?$/i.exec(String(value).trim());
  const bytes = match ? Math.floor(Number(match[1]) * units[(match[2] ?? 'b').toLowerCase()]) : NaN;
  if (!Number.isSafeInteger(bytes) || bytes < 0) throw new Error(`${name} requires a byte count such as 2GiB, 512MiB or 1073741824`);
  return bytes;
}

/**
 * @param {number} bytes
 * @returns {string} the size in GiB with two decimals, such as `1.50 GiB`
 */
export const gib = bytes => `${(bytes / 2 ** 30).toFixed(2)} GiB`;
