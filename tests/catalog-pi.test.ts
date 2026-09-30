import { mkdtemp, mkdir, writeFile, readFile, rm } from 'node:fs/promises';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { it, expect } from 'vitest';
import { SessionManager } from '@earendil-works/pi-coding-agent';
import { PiRpc } from '../scripts/lib/pi-rpc.mjs';
import { launchArguments, piEnvironment } from '../scripts/lib/env.mjs';
import { writeUmaFixture } from './uma-fixture.js';
import { assistant } from './fixtures.js';

it('stock Pi lists two readable models, switches, honors defaults and resumes the selected model', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-catalog-pi-'));
  let rpc: PiRpc | undefined;
  try {
    await mkdir(path.join(dir, 'extensions'));
    await writeUmaFixture(path.join(dir, 'one.uma'), { family: 'First Model', revision: 'old-revision-one' });
    await writeUmaFixture(path.join(dir, 'two.uma'), { family: 'Second Model', revision: 'old-revision-two', build: 'second-build' });
    await writeFile(path.join(dir, 'extensions', 'warp.json'), JSON.stringify({ version: 2, models: [
      { artifactPath: '../one.uma', contextWindow: 8192 }, { artifactPath: '../two.uma', contextWindow: 4096 },
    ] }));
    await writeFile(path.join(dir, 'settings.json'), JSON.stringify({ defaultProvider: 'warp', defaultModel: 'second-model' }));
    const launch = (model?: string, extra: string[] = []) => new PiRpc([...launchArguments(model, { rpc: true, safeMode: true }), ...extra], { cwd: dir, env: piEnvironment(dir, { safeMode: true }) });
    rpc = launch();
    expect((await rpc.command('get_state')).model.id).toBe('second-model');
    expect((await rpc.command('get_available_models')).models.filter((model: { provider: string }) => model.provider === 'warp').map((model: { id: string }) => model.id)).toEqual(['first-model', 'second-model']);
    await rpc.command('set_model', { provider: 'warp', modelId: 'first-model' });
    expect((await rpc.command('get_state')).model.id).toBe('first-model');
    await rpc.close();
    rpc = launch('first-model');
    expect((await rpc.command('get_state')).model.id).toBe('first-model');
    await rpc.close();
    const manager = SessionManager.create(dir, path.join(dir, 'sessions'));
    manager.appendModelChange('warp', 'first-model');
    manager.appendMessage({ role: 'user', content: 'Historical message', timestamp: Date.now() });
    manager.appendMessage({ ...assistant(), model: 'first-model', stopReason: 'stop', content: [{ type: 'text', text: 'Historical answer' }] });
    const filename = manager.getSessionFile()!;
    const history = await readFile(filename, 'utf8');
    rpc = new PiRpc([...launchArguments(undefined, { safeMode: true }), '--mode', 'rpc', '--session', filename],
      { cwd: dir, env: piEnvironment(dir, { safeMode: true }) });
    expect((await rpc.command('get_state')).model.id).toBe('first-model');
    await rpc.close();
    expect((await readFile(filename, 'utf8')).startsWith(history)).toBe(true);
  } finally { await rpc?.close(); await rm(dir, { recursive: true, force: true }); }
}, 60000);

it('stock Pi that started with no usable Warp model switches to the first one set up', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-catalog-pi-'));
  let rpc: PiRpc | undefined;
  try {
    await mkdir(path.join(dir, 'extensions'));
    await writeUmaFixture(path.join(dir, 'one.uma'), { family: 'First Model' });
    // The only entry's file is gone, as after a Warp checkout moved; Pi starts with no usable Warp model.
    await writeFile(path.join(dir, 'extensions', 'warp.json'), JSON.stringify({ version: 2, models: [{ id: 'moved-model', artifactPath: '../moved.uma', contextWindow: 4096 }] }));
    rpc = new PiRpc([...launchArguments(undefined, { rpc: true, safeMode: true })], { cwd: dir, env: piEnvironment(dir, { safeMode: true }) });
    await rpc.command('get_state');
    await rpc.command('prompt', { message: `/warp models ${JSON.stringify(path.join(dir, 'one.uma'))} --context 4096` });
    await expect.poll(async () => (await rpc!.command('get_state')).model?.id, { timeout: 20_000 }).toBe('first-model');
    expect(rpc.events.some(event => event.type === 'extension_ui_request' && String(event.message).includes('could not switch'))).toBe(false);
  } finally { await rpc?.close(); await rm(dir, { recursive: true, force: true }); }
}, 60000);
