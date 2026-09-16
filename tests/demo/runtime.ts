import { randomUUID } from 'node:crypto';
import { setTimeout } from 'node:timers/promises';
import type { WarpRuntime, WarpRequest, WarpResult } from '../../src/runtime/types.js';

/** Intentionally bounded interactive demonstration, never a production fallback. */
export class DemoRuntime implements WarpRuntime {
  readonly identity = { engine: 'DEMO', backend: 'deterministic' };
  readonly capabilities = { tools: true, thinking: false };
  private disposed = false;

  async generate(request: WarpRequest, { signal, onEvent }: Parameters<WarpRuntime['generate']>[1]): Promise<WarpResult> {
    signal.throwIfAborted();
    if (this.disposed) throw new Error('Demo is disposed');
    let lastUser = request.messages.length - 1;
    while (lastUser >= 0 && request.messages[lastUser]?.role !== 'user') lastUser--;
    const user = request.messages[lastUser];
    const prompt = user?.role === 'user' ? user.content.map(block => block.text).join('\n') : '';
    const results = request.messages.slice(lastUser + 1).filter(message => message.role === 'toolResult');
    const result = results.at(-1);
    const call = (name: string, args: Record<string, unknown>): WarpResult => {
      if (!request.tools.some(tool => tool.name === name)) throw new Error(`The demo needs Pi's ${name} tool enabled.`);
      onEvent({ type: 'tool-call', id: `demo-${randomUUID()}`, name, arguments: args });
      return { stopReason: 'toolUse' };
    };
    let answer;
    if (result?.isError) answer = `Pi reported a tool error: ${result.content.map(block => block.text).join('\n')}`;
    else if (/\b(edit|change)\b/i.test(prompt) && /greeting\.js/i.test(prompt)) {
      if (!result) return call('read', { path: 'greeting.js' });
      if (result.toolName === 'read') {
        const reverse = /Hi\s+to\s+Hello/i.test(prompt);
        return call('edit', { path: 'greeting.js', oldText: reverse ? 'Hi' : 'Hello', newText: reverse ? 'Hello' : 'Hi' });
      }
      answer = 'Pi completed the edit. Ask me to read greeting.js to inspect it.';
    } else if (/\bread\b/i.test(prompt) && /(?:message\.txt|greeting\.js)/i.test(prompt)) {
      if (!result) return call('read', { path: /greeting\.js/i.test(prompt) ? 'greeting.js' : 'message.txt' });
      answer = `Pi read the file:\n${result.content.map(block => block.text).join('\n')}`;
    } else if (/\blong\b/i.test(prompt)) {
      for (let index = 1; index <= 200; index++) {
        signal.throwIfAborted();
        onEvent({ type: 'text', delta: `Demo streaming line ${index}. Press Esc to interrupt.\n` });
        await setTimeout(100, undefined, { signal });
      }
      return { stopReason: 'stop' };
    } else answer = 'Hello from the pi-warp DEMO. Try: read message.txt; change Hello to Hi in greeting.js; read greeting.js; write a long response. This is scripted, not model inference.';
    for (const chunk of answer.match(/[\s\S]{1,48}/g) ?? [answer]) {
      signal.throwIfAborted();
      onEvent({ type: 'text', delta: chunk });
      await setTimeout(10, undefined, { signal });
    }
    return { stopReason: 'stop' };
  }
  async dispose(): Promise<void> { this.disposed = true; }
}
