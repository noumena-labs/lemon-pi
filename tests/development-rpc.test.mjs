import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { PiRpc } from '../scripts/pi-rpc.mjs';

it.each([
  ['malformed output', "process.stdout.write('not JSON\\n'); process.stdin.resume();", /Invalid Pi RPC output/],
  ['process failure', 'process.exit(7);', /Pi exited/],
  ['missing response', 'process.stdin.resume();', /timed out/],
  ['rejected command', "process.stdin.once('data', chunk => { const request = JSON.parse(chunk); process.stdout.write(JSON.stringify({ type: 'response', id: request.id, success: false, error: 'fixture rejection' }) + '\\n'); });", /fixture rejection/],
])('surfaces %s and closes the child', async (_name, source, expected) => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-rpc-'));
  let rpc;
  try {
    const filename = path.join(dir, 'child.mjs');
    await writeFile(filename, source);
    rpc = new PiRpc([filename], { cwd: dir }, 500);
    await expect(rpc.command('get_state')).rejects.toThrow(expected);
    await rpc.close();
    expect(rpc.closed).toBe(true);
  } finally {
    await rpc?.close();
    if (path.dirname(dir) !== path.resolve(tmpdir()) || !path.basename(dir).startsWith('pi-warp-rpc-')) throw new Error('Invalid cleanup path');
    await rm(dir, { recursive: true, force: true });
  }
});
