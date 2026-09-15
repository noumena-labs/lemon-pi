import type { AssistantMessageEventStream } from '@earendil-works/pi-ai';

export async function collect(stream: AssistantMessageEventStream) {
  const events = [];
  for await (const event of stream) events.push(structuredClone(event));
  return { events, result: await stream.result() };
}
