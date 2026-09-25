import { expect, it } from 'vitest';
import { parseArgs, parseBytes, parseDuration, runGuarded } from '../scripts/watchdog.mjs';

it('parses limits and requires a command', () => {
  expect(parseBytes('3GiB')).toBe(3 * 2 ** 30);
  expect(parseBytes('512MiB')).toBe(512 * 2 ** 20);
  expect(parseBytes('1000')).toBe(1000);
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
