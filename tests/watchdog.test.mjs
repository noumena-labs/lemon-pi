import { expect, it } from 'vitest';
import { parseArgs, parseDuration, runGuarded } from '../scripts/watchdog.mjs';

it('parses limits and requires a command', () => {
  expect(parseArgs(['--min-free-ram', '3GiB', '--min-free-vram', '512MiB', '--', 'node'])).toMatchObject({ minFreeRamBytes: 3 * 2 ** 30, minFreeVramBytes: 512 * 2 ** 20 });
  expect(parseArgs(['--min-free-ram', '1000', '--', 'node'])).toMatchObject({ minFreeRamBytes: 1000 });
  expect(() => parseArgs(['--min-free-ram', 'lots', '--', 'node'])).toThrow('--min-free-ram requires a byte count');
  expect(parseDuration('20m')).toBe(20 * 60_000);
  expect(parseDuration('90s')).toBe(90_000);
  expect(parseArgs(['--timeout', '5s', '--', 'node', '-v'])).toMatchObject({ timeoutMs: 5000, command: ['node', '-v'] });
  expect(() => parseArgs(['--timeout', '5s'])).toThrow('Usage');
  expect(() => parseArgs(['--bogus', '1', '--', 'node'])).toThrow('Unknown option');
});

it('passes the exit code through and kills a command that outlives its timeout', async () => {
  const limits = { minFreeRamBytes: 0, minFreeVramBytes: 0 };
  expect(await runGuarded({ ...limits, timeoutMs: 30_000, command: ['node', '-e', 'process.exit(3)'] })).toBe(3);
  const started = Date.now();
  expect(await runGuarded({ ...limits, timeoutMs: 1000, command: ['node', '-e', 'setTimeout(() => {}, 60000)'] })).toBe(124);
  expect(Date.now() - started).toBeLessThan(20_000);
}, 40_000);
