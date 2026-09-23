import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';

/** Consecutive cut-off responses that are continued before the run is handed back to the user. */
export const maxContinuations = 3;
export const continuationMessageType = 'warp-continue';

/**
 * Keeps a run going when a response reaches the output limit.
 *
 * Pi compacts and retries a response that stopped short of its limit, which is how a full window looks.
 * One that reached the limit it leaves cut off and the run ends. Warp only produces the second kind, because
 * it refuses up front any request whose input and output limit do not fit the window together. So the model
 * is told what happened and given another turn; Pi compacts before that turn if the window needs it.
 */
export function continueTruncatedResponses(pi: Pick<ExtensionAPI, 'on' | 'sendMessage'>, source: { id: string; maxTokens: number } | ((id: string) => { id: string; maxTokens: number } | undefined)): void {
  let continued = 0;
  pi.on('model_select', async () => { continued = 0; });
  pi.on('agent_end', async (event, ctx) => {
    const last = event.messages.at(-1);
    const model = last?.role === 'assistant' ? (typeof source === 'function' ? source(last.model) : last.model === source.id ? source : undefined) : undefined;
    if (!last || last.role !== 'assistant' || last.provider !== 'warp' || !model
      || last.stopReason !== 'length' || last.usage.output < model.maxTokens) { continued = 0; return; }
    if (continued === maxContinuations) {
      continued = 0;
      ctx.ui.notify(`Warp: still cut off at ${model.maxTokens} output tokens after ${maxContinuations} continuations. Ask for smaller steps, or raise maxTokens in the Warp configuration.`, 'warning');
      return;
    }
    continued++;
    const acted = last.content.some(part => part.type === 'text' || part.type === 'toolCall');
    pi.sendMessage({ customType: continuationMessageType, display: true, content: acted
      ? `Your previous response reached the ${model.maxTokens}-token output limit and was cut off. Continue from exactly where it stopped, without repeating what you already wrote. Write a large file in several smaller parts.`
      : `Your previous response used its whole ${model.maxTokens}-token output limit and was cut off before it finished an answer or a tool call. Keep your reasoning short and act now: make one small tool call, or answer directly. Do not batch many tool calls into one response.`,
    }, { triggerTurn: true, deliverAs: 'followUp' });
  });
}
