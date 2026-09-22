import { compact } from '@earendil-works/pi-coding-agent';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
import type { StreamFn } from '@earendil-works/pi-agent-core';
import type { WarpModel } from '../runtime/types.js';
import type { createWarpProvider } from './provider.js';

class SummaryTokenLimit extends Error {}

/** Pi owns boundaries and persistence; this hook owns only Warp's summary policy. */
export function registerWarpCompaction(pi: Pick<ExtensionAPI, 'on'>, model: WarpModel,
  integration: Pick<ReturnType<typeof createWarpProvider>, 'streamCompaction' | 'setCompactionBlocked' | 'isCompactionBlocked'>): void {
  pi.on('session_start', async () => { integration.setCompactionBlocked(false); });
  pi.on('session_compact', async (_event, ctx) => {
    if (ctx.model?.provider === 'warp' && ctx.model.id === model.id) integration.setCompactionBlocked(false);
  });
  pi.on('session_before_compact', async (event, ctx) => {
    if (ctx.model?.provider !== 'warp' || ctx.model.id !== model.id) return;
    // Pi may check again while settling an aborted run, or before a fresh prompt.
    if (integration.isCompactionBlocked() && event.reason !== 'manual') {
      ctx.abort();
      return { cancel: true };
    }
    try {
      const preparation = { ...event.preparation, fileOps: {
        read: new Set(event.preparation.fileOps.read), written: new Set(event.preparation.fileOps.written),
        edited: new Set(event.preparation.fileOps.edited),
      } };
      // Pi does not inherit file lists from hook-produced checkpoints itself.
      const previous = [...event.branchEntries].reverse().find(entry => entry.type === 'compaction');
      const details: unknown = previous?.details;
      if (details && typeof details === 'object') {
        for (const [key, target] of [['readFiles', preparation.fileOps.read], ['modifiedFiles', preparation.fileOps.edited]] as const) {
          const files = (details as Record<string, unknown>)[key];
          if (Array.isArray(files)) for (const file of files) if (typeof file === 'string') target.add(file);
        }
      }
      for (let attempt = 0; attempt < 2; attempt++) {
        event.signal.throwIfAborted();
        const target = Math.max(1, Math.floor(Math.min(4000, model.maxTokens) / (attempt + 1)));
        const parts = preparation.isSplitTurn && preparation.turnPrefixMessages.length > 0 && preparation.messagesToSummarize.length > 0 ? 2 : 1;
        const perPart = Math.max(1, Math.floor(target / parts));
        const stream: StreamFn = async (piModel, context, options) => {
          event.signal.throwIfAborted();
          const instructions = `Aim for ${perPart} characters of summary prose; prioritize a complete checkpoint over exact length. Preserve the task, constraints, verified findings, unresolved work, and next actions. Consolidate repeated material and superseded details; do not reproduce source files or repeated file inventories. File-operation lists are appended separately. ${attempt ? 'The previous attempt hit its output token limit; produce a substantially shorter complete checkpoint.' : ''}`;
          const responseStream = integration.streamCompaction(piModel, {
            ...context, systemPrompt: `${context.systemPrompt ?? ''}\n\n${instructions}`,
          }, { ...options, signal: event.signal, toolChoice: 'none',
            ...(model.capabilities.thinkingSwitchable ? { reasoning: undefined } : {}) });
          const response = await responseStream.result();
          event.signal.throwIfAborted();
          if (response.stopReason === 'aborted') throw new Error('Summary generation aborted');
          if (response.stopReason === 'error') throw new Error(response.errorMessage ?? 'Summary generation failed');
          if (response.content.some(block => block.type === 'toolCall')) throw new Error('Summary attempted to call a tool');
          if (response.stopReason === 'length') throw new SummaryTokenLimit('Summary reached its output token limit');
          const prose = response.content.filter(block => block.type === 'text').map(block => block.text).join('');
          if (!prose.trim()) throw new Error('Summary generation returned no text');
          return responseStream;
        };
        try {
          const result = await compact(preparation, ctx.model, undefined, undefined, event.customInstructions,
            event.signal, model.capabilities.thinkingSwitchable ? 'off' : ctx.thinkingLevel, stream);
          event.signal.throwIfAborted();
          return { compaction: result };
        } catch (error) {
          if (!(error instanceof SummaryTokenLimit) || attempt === 1 || event.signal.aborted) throw error;
        }
      }
    } catch (error) {
      // Throwing from a hook lets Pi fall through to its default summarizer.
      integration.setCompactionBlocked(true);
      if (!event.signal.aborted) ctx.ui.notify(`Warp compaction failed: ${error instanceof Error ? error.message : String(error)}. History is preserved. Run /compact to retry, or start a new session.`, 'warning');
      ctx.abort();
      return { cancel: true };
    }
  });
}
