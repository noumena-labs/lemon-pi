import type { AssistantMessage, AssistantMessageEventStream, JsonObject, ToolCall } from '@earendil-works/pi-ai';
import type { WarpRuntimeEvent } from '../runtime/events.js';
import type { WarpCapabilities } from '../runtime/types.js';

export class ContentStream {
  private active?: number;
  private calls = new Map<string, { index: number; json: string; ended: boolean }>();

  constructor(private output: AssistantMessage, private stream: AssistantMessageEventStream, private capabilities: WarpCapabilities) {}

  private closeText(): void {
    if (this.active === undefined) return;
    const index = this.active;
    const block = this.output.content[index];
    if (block?.type === 'text') this.stream.push({ type: 'text_end', contentIndex: index, content: block.text, partial: this.output });
    if (block?.type === 'thinking') this.stream.push({ type: 'thinking_end', contentIndex: index, content: block.thinking, partial: this.output });
    this.active = undefined;
  }

  accept(event: WarpRuntimeEvent): void {
    if (event.type === 'text' || event.type === 'thinking') {
      if (event.type === 'thinking' && !this.capabilities.thinking) throw new Error('Runtime emitted unsupported thinking');
      if (!event.delta) return;
      if (this.active === undefined || this.output.content[this.active]?.type !== event.type) {
        this.closeText();
        this.active = this.output.content.length;
        this.output.content.push(event.type === 'text' ? { type: 'text', text: '' } : { type: 'thinking', thinking: '' });
        this.stream.push({ type: event.type === 'text' ? 'text_start' : 'thinking_start', contentIndex: this.active, partial: this.output });
      }
      const block = this.output.content[this.active];
      if (block?.type === 'text') block.text += event.delta;
      if (block?.type === 'thinking') block.thinking += event.delta;
      this.stream.push({ type: event.type === 'text' ? 'text_delta' : 'thinking_delta', contentIndex: this.active, delta: event.delta, partial: this.output });
      return;
    }
    if (event.type === 'thinking-cut') {
      // Pi keeps the block as it stands when it ends, so the repeat is neither stored nor sent back to the model.
      const block = this.active === undefined ? undefined : this.output.content[this.active];
      if (block?.type === 'thinking') block.thinking = block.thinking.slice(0, block.thinking.length - event.chars);
      return;
    }
    if (!this.capabilities.tools) throw new Error('Runtime emitted unsupported tool calls');
    this.closeText();
    if (event.type === 'tool-call') {
      this.accept({ type: 'tool-start', id: event.id, name: event.name });
      this.accept({ type: 'tool-delta', id: event.id, delta: JSON.stringify(event.arguments) });
      this.accept({ type: 'tool-end', id: event.id });
      return;
    }
    if (event.type === 'tool-start') {
      if (!event.id || !event.name || this.calls.has(event.id)) throw new Error('Missing or duplicate tool call identity');
      const index = this.output.content.length;
      this.output.content.push({ type: 'toolCall', id: event.id, name: event.name, arguments: {} });
      this.calls.set(event.id, { index, json: '', ended: false });
      this.stream.push({ type: 'toolcall_start', contentIndex: index, partial: this.output });
      return;
    }
    const call = this.calls.get(event.id);
    if (!call || call.ended) throw new Error(`Invalid tool lifecycle: ${event.id}`);
    const block = this.output.content[call.index] as ToolCall;
    if (event.type === 'tool-delta') {
      call.json += event.delta;
      try {
        const parsed: unknown = JSON.parse(call.json);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) block.arguments = parsed as JsonObject;
      } catch { /* JSON may span several deltas. Final parsing is strict. */ }
      this.stream.push({ type: 'toolcall_delta', contentIndex: call.index, delta: event.delta, partial: this.output });
      return;
    }
    const parsed: unknown = JSON.parse(call.json);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error(`Tool arguments must be a JSON object: ${event.id}`);
    block.arguments = parsed as JsonObject;
    call.ended = true;
    this.stream.push({ type: 'toolcall_end', contentIndex: call.index, toolCall: block, partial: this.output });
  }

  finish(): void {
    this.closeText();
    if ([...this.calls.values()].some(call => !call.ended)) throw new Error('Runtime ended with an incomplete tool call');
  }
}
