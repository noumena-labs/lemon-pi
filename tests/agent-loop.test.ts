import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { Agent } from '@earendil-works/pi-agent-core';
import { createReadTool } from '@earendil-works/pi-coding-agent';
import { createWarpProvider } from '../src/provider/provider.js';
import type { WarpRequest, WarpRuntime } from '../src/runtime/types.js';
import { FakeRuntime } from './fake-runtime.js';
import { model } from './fixtures.js';

it('lets the real Pi agent execute its read tool and sends the result through subsequent inference', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-loop-'));
  class ToolLoopRuntime extends FakeRuntime {
    override async generate(request: WarpRequest, options: Parameters<WarpRuntime['generate']>[1]) {
      if (this.requests.length === 0) {
        this.steps = [{ type: 'tool-call', id: 'read-1', name: 'read', arguments: { path: 'hello.txt' } }];
        this.result = { stopReason: 'toolUse' };
      } else {
        this.steps = [{ type: 'text', delta: 'The file says hello from Pi.' }];
        this.result = { stopReason: 'stop' };
      }
      return super.generate(request, options);
    }
  }
  const runtime = new ToolLoopRuntime();
  const integration = createWarpProvider(runtime, model);
  try {
    await writeFile(path.join(dir, 'hello.txt'), 'hello from Pi');
    const agent = new Agent({ initialState: { model: integration.provider.getModels()[0]!, systemPrompt: 'Read the fixture.', tools: [createReadTool(dir)], thinkingLevel: 'off' },
      streamFn: (_piModel, context, options) => integration.provider.streamSimple(integration.provider.getModels()[0]!, context, options) });
    await agent.prompt('Read hello.txt and summarize.');
    expect(runtime.requests).toHaveLength(2);
    const result = runtime.requests[1]?.messages.find(message => message.role === 'toolResult');
    expect(result).toMatchObject({ role: 'toolResult', toolCallId: 'read-1', isError: false, content: [{ type: 'text', text: 'hello from Pi' }] });
    expect(agent.state.messages.at(-1)).toMatchObject({ role: 'assistant', stopReason: 'stop' });
  } finally { await integration.dispose(); await rm(dir, { recursive: true, force: true }); }
});
