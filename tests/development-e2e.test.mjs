import { mkdtemp, rm, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { paths, launchArguments, piEnvironment } from '../scripts/environment.mjs';
import { prepareWorkspace } from '../scripts/workspace.mjs';
import { PiRpc } from '../scripts/pi-rpc.mjs';

it('runs text, real read/edit tools, cancellation and recovery in a stock Pi subprocess', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-interactive-'));
  const location = paths(dir);
  let rpc;
  try {
    await prepareWorkspace(location, { demo: true });
    rpc = new PiRpc([...launchArguments('pi-warp-demo', { rpc: true, offline: true }), '--tools', 'read,edit'], {
      cwd: location.project, env: piEnvironment(location.demoAgent, undefined, { offline: true }),
    });
    expect((await rpc.command('get_state')).model).toMatchObject({ provider: 'warp', id: 'pi-warp-demo' });
    expect((await rpc.command('get_commands')).commands.some(command => command.name === 'warp')).toBe(true);
    await rpc.command('set_auto_retry', { enabled: false });
    async function prompt(message) {
      const after = rpc.events.length;
      await rpc.command('prompt', { message });
      await rpc.waitFor(event => event.type === 'agent_end', after);
      const events = rpc.events.slice(after);
      const final = events.filter(event => event.type === 'message_end' && event.message?.role === 'assistant').at(-1)?.message;
      expect(final?.stopReason).toBe('stop');
      return { events, final };
    }
    const text = await prompt('Say hello');
    expect(text.final.content.some(block => block.type === 'text' && block.text.includes('DEMO'))).toBe(true);
    const read = await prompt('Read message.txt and report its contents');
    expect(read.events.some(event => event.type === 'tool_execution_end' && event.toolName === 'read' && !event.isError)).toBe(true);
    expect(read.final.content.some(block => block.text?.includes('violet-comet-42'))).toBe(true);
    const edit = await prompt('Edit greeting.js: change Hello to Hi');
    expect(edit.events.some(event => event.type === 'tool_execution_end' && event.toolName === 'edit' && !event.isError)).toBe(true);
    expect(await readFile(path.join(location.project, 'greeting.js'), 'utf8')).toBe('export function greet(name) {\n  return `Hi, ${name}!`;\n}\n');
    const after = rpc.events.length;
    await rpc.command('prompt', { message: 'Write a long response' });
    await rpc.waitFor(event => event.type === 'message_update' && event.assistantMessageEvent?.type === 'text_delta', after);
    await rpc.command('abort');
    await rpc.waitFor(event => event.type === 'agent_end', after);
    expect(rpc.events.slice(after).some(event => event.type === 'message_end' && event.message?.stopReason === 'aborted')).toBe(true);
    await prompt('Say hello again');
    await rpc.close();
    expect(rpc.forced).not.toBe(true);
  } finally {
    await rpc?.close();
    if (path.dirname(dir) !== path.resolve(tmpdir()) || !path.basename(dir).startsWith('pi-warp-interactive-')) throw new Error('Invalid cleanup target');
    await rm(dir, { recursive: true, force: true });
  }
}, 45000);
