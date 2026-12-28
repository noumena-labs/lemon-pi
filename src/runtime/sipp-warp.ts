import { createHash } from 'node:crypto';
import type { SippClient, EndpointRef, SippTextRun, ChatMessage } from '@sipphq/sipp-server';
import type { WarpConfiguration } from '../provider/models.js';
import type { WarpCapabilities, WarpModel, WarpRuntime, WarpRequest, WarpResult, WarpNativeStats, WarpUsage } from './types.js';
import { inspectNativeReadiness } from './readiness.js';
import { namedEffort } from './uma.js';
import { createClient, gpuInfo, loadSipp, memoryBreakdown, sessionFixes, warpRuntimeConfig, type GpuInfo, type SippNative } from './sipp.js';
import { assertWeightsFit } from './fitting.js';
import { diagnosticTrace } from '../telemetry/trace.js';
import { RepeatedLines } from './repeated-lines.js';
import { charsPerToken, lostCall, reducedReasoning, smallWindow, tinyCharsPerToken, tinyWindow } from '../provider/small-window.js';
export type SippModule = Pick<SippNative, 'SippClient' | 'Endpoint' | 'getActiveBackend' | 'backendObservabilityJson'>;
/** What a runtime reports to its owner: the window a load fitted, when it was pending or its fitted window no longer fits. */
export interface WarpRuntimeHooks {
  onFitted?(contextWindow: number): void;
  /** The OS moved this much of the loaded model out of GPU memory during a response. Called once per load. */
  onEvicted?(bytes: number): void;
}
/** Below this, what moved is the driver's own staging memory, not the model. */
const evictionNoticeBytes = 64 * 2 ** 20;
const loadNative: (backend: WarpConfiguration['backend']) => Promise<SippModule> = loadSipp;
/** Sipp refused a session that does not fit beside the weights. */
const noRoom = (error: unknown) => error instanceof Error && /device bytes|no context window fits|no sub-extent in \[.*\] fits/i.test(error.message);
function explainLoadError(error: unknown, gpu: GpuInfo, configuration: WarpConfiguration, stated: boolean): unknown {
  if (!(error instanceof Error)) return error;
  // Sipp refuses a session that does not fit beside the weights in raw bytes; say where the GPU's memory goes
  // and what makes room. Weights that cannot fit were refused before the load.
  if (noRoom(error)) {
    const kv = configuration.metadata.tuningDomains.kv_format;
    const smallerKv = !!kv && kv.maximum >= 1 && (configuration.load?.tuning?.kv_format ?? kv.default) === 0;
    return new Error(`The weights fit, but ${stated ? `a ${configuration.model.contextWindow.toLocaleString('en-US')}-token window does not fit beside them` : 'no context window fits beside them'}. ${memoryBreakdown(gpu, configuration.metadata.weightBytes)}.
${sessionFixes(gpu, smallerKv, stated)}
(${error.message})`, { cause: error });
  }
  if (!/artifact_build_id [a-f0-9]{64} does not match the sealed content identity [a-f0-9]{64}/i.test(error.message)) return error;
  return new Error(`${error.message}\nThe UMA's manifest and sealed contents disagree. Rebake the UMA with a Forge CLI built from the same Sipp source as this runtime, then retry. Changing warp.json or refitting context cannot repair the UMA.`, { cause: error });
}
/** Pi's history, in the shape Sipp renders through the artifact's own chat template. */
function toSippMessages(request: WarpRequest): ChatMessage[] {
  const messages: ChatMessage[] = request.systemPrompt === undefined ? [] : [{ role: 'system', content: request.systemPrompt }];
  for (const message of request.messages) {
    const text = (parts: readonly { type: string; text?: string }[]) => parts.map(part => part.type === 'text' ? part.text ?? '' : '').join('');
    if (message.role === 'toolResult') { messages.push({ role: 'tool', content: (message.isError ? '[Tool execution failed]\n' : '') + text(message.content), toolCallId: message.toolCallId, toolName: message.toolName }); continue; }
    if (message.role === 'user') { messages.push({ role: 'user', content: text(message.content) }); continue; }
    const thinking = message.content.map(part => part.type === 'thinking' ? part.thinking : '').join('');
    const toolCalls = message.content.flatMap(part => part.type === 'toolCall' ? [{ id: part.id, name: part.name, arguments: part.arguments }] : []);
    messages.push({ role: 'assistant', content: text(message.content), ...(thinking ? { thinking } : {}), ...(toolCalls.length ? { toolCalls } : {}) });
  }
  return messages;
}
/**
 * What a small window's request carries into its notes: the calls earlier responses made from this same context,
 * and what its earlier passes left the next (reasoning to act on, a lost call's size).
 */
interface Carried { tried?: readonly string[]; reasoning?: string; lost?: number; lostTokens?: number }
const count = (value: number) => value.toLocaleString('en-US');
/** What the model is told after `lost` passes of this response lost their tool calls, the last after `tokens`. */
function lostNote(lost: number, tokens: number): string {
  const attempts = lost > 1 ? `Your previous ${count(lost)} attempts at this response were each cut off while writing a tool call that did not fit (the last after ${count(tokens)} output tokens), and the calls were lost.`
    : `Your previous attempt at this response was cut off after ${count(tokens)} output tokens while writing a tool call that did not fit, and the call was lost.`;
  return `[${attempts} Write less in one call this time: an outline with STUB lines, or one part now and the rest left as STUB lines. Put what you planned for each part you leave into its STUB line: what stays only in your reasoning is lost.]`;
}
/** The reasoning a stopped pass leaves the next, which acts on it. */
const reasoningNote = (reasoning: string) => `[Your reasoning for this response so far, stopped to leave room for the answer. Act on it now, without reasoning again:\n<reasoning>\n${reasoning}\n</reasoning>]`;
/** The chat with `notes` on its final user or tool message. */
function withNotes<T extends { messages: ChatMessage[] }>(input: T, notes: readonly string[]): T {
  const last = input.messages.at(-1)!;
  return { ...input, messages: [...input.messages.slice(0, -1), { ...last, content: `${last.content}\n\n${notes.join('\n\n')}` }] };
}
/** Characters in a typical line of code, to state a part's size in lines. */
const lineChars = 40;
/**
 * The chat with its output room stated on the final user or tool message. Sipp returns a tool call only once it
 * finishes, so a call the window cuts off is lost whole; a model that knows its room, and a part size, can write
 * an outline and fill it a STUB line at a time. A tiny window's prompt already describes that (lean-prompt.ts), so it is
 * told only its room. An earlier pass's reasoning and lost call are stated first. The notes stay off the system
 * prompt; Pi never stores them, so the requests that extend this one send them again (`continuing`).
 */
function withOutputLimit<T extends { messages: ChatMessage[] }>(input: T, room: number, window: number, carried: Carried = {}): T {
  // Each lost call halves the part asked for, so a pass after one differs from the last and asks for less.
  const part = Math.max(1, Math.floor(room / 2 ** (1 + (carried.lost ?? 0)))), lines = Math.max(1, Math.round(part * charsPerToken / lineChars));
  const notes = [
    ...(carried.tried?.length ? [`[This exact context came up before in this session, and each step taken from it led back here:\n${carried.tried.map(call => `- ${call}`).join('\n')}\nRepeating one of them will loop again. Take a different step toward the task, or stop if it is done.]`] : []),
    ...(carried.reasoning ? [reasoningNote(carried.reasoning)] : []),
    ...(carried.lostTokens ? [lostNote(carried.lost ?? 1, carried.lostTokens)] : []),
    tinyWindow(window)
      ? `[Room for this reply: about ${count(room)} tokens; keep each tool call under about ${count(part)} tokens (about ${count(lines)} lines). A call cut off at the limit is lost whole.]`
      : `[Output limit: this response has room for about ${count(room)} tokens (about ${count(room * charsPerToken)} characters), counting reasoning and tool-call arguments. A tool call cut off at the limit is lost entirely, so keep each call under about ${count(part)} tokens (about ${count(lines)} lines of code). For a larger file, first write its outline: every declaration, and each function or section as one line marked STUB that says what it must do; then replace the STUB lines with the real content, one or two per edit.]`,
  ];
  return withNotes(input, notes);
}
/** The share of a small window a response needs to work in at all: a quarter. */
const smallWindowShare = 4;
/**
 * The room a response needs to write a part whole, in eighths of a small window: at 6,144 tokens the model writes
 * parts of 1,500 to 2,000 tokens, ignoring smaller sizes it is asked for.
 */
const partEighths = 3;
/** Characters cut beyond a deficit, for the marker and the count's error. */
const cutSlack = 300;
/** Characters a cut text keeps at least, to show what it was. */
const keptChars = 600;
type Path = readonly (string | number)[];
type Replayed = 'result' | 'argument' | 'reasoning';
/** The text an earlier turn replays that can be cut: a tool result, a call's string arguments, its reasoning. */
function replayedTexts(messages: readonly ChatMessage[]): { message: number; path: Path; text: string; kind: Replayed }[] {
  const found: ReturnType<typeof replayedTexts> = [];
  const walk = (message: number, value: unknown, path: Path, kind: Replayed) => {
    if (typeof value === 'string') found.push({ message, path, text: value, kind });
    else if (Array.isArray(value)) value.forEach((item, at) => walk(message, item, [...path, at], kind));
    else if (value && typeof value === 'object') for (const [key, item] of Object.entries(value)) walk(message, item, [...path, key], kind);
  };
  messages.forEach((message, at) => {
    if (message.role === 'tool') walk(at, message.content, ['content'], 'result');
    if (message.role === 'assistant') { walk(at, message.thinking, ['thinking'], 'reasoning'); walk(at, message.toolCalls, ['toolCalls'], 'argument'); }
  });
  return found;
}
function replaced(value: unknown, path: Path, text: string): unknown {
  if (!path.length) return text;
  const [key, ...rest] = path;
  const copy = (Array.isArray(value) ? [...value] : { ...(value as object) }) as Record<string | number, unknown>;
  copy[key!] = replaced((value as Record<string | number, unknown>)[key!], rest, text);
  return copy;
}
/**
 * The chat with the largest text of the given kinds an earlier turn replays (a tool result, a call's argument such
 * as a file part already written, or reasoning) cut in the middle by about `chars`, at line boundaries, with a
 * marker naming what was cut. Undefined when nothing is long enough to cut.
 */
function withReplayCut<T extends { messages: ChatMessage[] }>(input: T, chars: number, window: number, kinds: readonly Replayed[]): { input: T; cut: { message: number; path: Path; lines: [number, number]; chars: number } } | undefined {
  const target = replayedTexts(input.messages).filter(found => kinds.includes(found.kind) && found.text.length > keptChars).sort((a, b) => b.text.length - a.text.length)[0];
  if (!target) return undefined;
  const content = target.text;
  const kept = Math.max(keptChars, content.length - Math.ceil(chars));
  // Keep more of the start, where a file's structure is, and the end, where its latest part is.
  let start = Math.floor(kept * 0.6), end = content.length - (kept - start);
  const before = content.lastIndexOf('\n', start - 1), after = content.indexOf('\n', end);
  if (before > 0) start = before + 1;
  if (after >= 0 && after < content.length - 1) end = after + 1;
  if (end <= start) return undefined;
  const line = (at: number) => content.slice(0, at).split('\n').length;
  const lines: [number, number] = [line(start), line(end) - 1];
  const room = `to leave room in the ${count(window)}-token window`;
  // Worded so the model cannot take a cut for damage to the file.
  const marker = target.kind === 'result' ? `[Warp: lines ${count(lines[0])}–${count(lines[1])} of this earlier result are not repeated here ${room}; the file itself is unchanged, so read that range again if you need it]\n`
    : target.kind === 'argument' ? `[Warp: lines ${count(lines[0])}–${count(lines[1])} of this earlier call are not repeated here ${room}; the call ran and the file on disk is complete]\n`
    : `[Warp: ${count(end - start)} characters of this earlier reasoning are not repeated here ${room}]\n`;
  const messages = input.messages.map((message, at) => at === target.message ? replaced(message, target.path, content.slice(0, start) + marker + content.slice(end)) as ChatMessage : message);
  return { input: { ...input, messages }, cut: { message: target.message, path: target.path, lines, chars: end - start } };
}
/** Reasoning a response's first pass may spend before it must act: a third of its room. */
const reasoningShare = 3;
/** What Pi shows where repeated reasoning was stopped. */
const repeatedNotice = 'this reasoning began to repeat itself, so it was stopped and acted on.';
/** Passes one small-window response may take: the first, one after its reasoning stops, one after a lost call. */
const smallWindowPasses = 3;
/** Contexts a small window remembers the calls of, across sessions, to recognize one that comes back exactly. */
const rememberedContexts = 256;
/** Characters of a call a repeat note quotes. */
const triedChars = 200;
/**
 * What a step acts on: the session, and its messages' text, calls and results. Call ids are random and replayed
 * reasoning is sampled, so neither is part of it: a context that differs only in those is the same one again.
 */
function contextKey(sessionId: string, messages: readonly ChatMessage[]): string {
  const acted = messages.map(({ role, content, toolName, toolCalls }) => ({ role, content, toolName,
    calls: toolCalls?.map(call => ({ name: call.name, arguments: call.arguments })) }));
  return createHash('sha256').update(sessionId).update('\0').update(JSON.stringify(acted)).digest('hex');
}
/** One Sipp run: Pi's result, the calls it made, and what the response's next pass needs. `thinking` ends where a repeat began. */
interface Pass { result: WarpResult; calls: string[]; thinking: string; reasoningStopped: boolean; repeated?: boolean; lostTokens: number }
export class SippWarpRuntime implements WarpRuntime {
  readonly identity: { engine: string; backend: string };
  private client?: SippClient;
  private endpoint?: EndpointRef;
  private run?: SippTextRun;
  private pending?: Promise<WarpResult>;
  private evictionReported = false;
  private disposed = false;
  private readonly endpointId = 'pi-warp';
  /** The calls responses made from each small-window context, keyed by session and context, oldest first. */
  private readonly tried = new Map<string, string[]>();
  /** The chat the last run sent Sipp, and Pi's history it was made from. */
  private sent?: { history: readonly ChatMessage[]; chat: ReturnType<SippWarpRuntime['chatInput']> };
  /** Wall time of the completed artifact registration and endpoint load. */
  loadMs?: number;
  constructor(private configuration?: WarpConfiguration, private readonly load = loadNative, private readonly hooks: WarpRuntimeHooks = {}) {
    this.identity = { engine: 'Warp', backend: configuration?.backend ?? 'cuda' };
  }
  rebind(model: WarpModel): void {
    if (!this.configuration || model.contextWindow !== this.configuration.model.contextWindow) throw new Error('A rebound Warp model must keep its loaded window');
    this.configuration = { ...this.configuration, model };
  }
  /** What the configured artifact sealed; nothing without one. */
  get capabilities(): WarpCapabilities {
    return this.configuration?.model.capabilities ?? { tools: false, thinking: false };
  }
  private validateRequest(request: WarpRequest): void {
    const configuration = this.configuration;
    if (!configuration) throw new Error('No Warp model is configured; pick or add one with /warp models, or download one with /warp hub');
    if (request.model !== configuration.model.id) throw new Error('Requested model does not match UMA identity');
    if (request.toolChoice !== undefined && request.toolChoice !== 'auto' && request.toolChoice !== 'none') throw new Error('Unsupported tool choice: Sipp supports auto and none only');
    if (request.tools.length && !this.capabilities.tools) throw new Error('This UMA artifact declares no tool-call family; structured tools are unavailable');
    if (request.maxTokens !== undefined && (!Number.isSafeInteger(request.maxTokens) || request.maxTokens < 1)) throw new Error('Invalid Warp output limit');
  }
  /** What the template renders: the conversation, the offered tools, whether the model reasons and how hard. */
  private chatInput(request: WarpRequest) {
    const effort = namedEffort(this.capabilities, request.thinking);
    return { messages: toSippMessages(request),
      ...(request.tools.length && request.toolChoice !== 'none' ? { tools: request.tools } : {}),
      ...(this.capabilities.thinking && this.capabilities.thinkingSwitchable ? { reasoning: request.thinking !== undefined } : {}),
      ...(effort ? { reasoningEffort: effort } : {}) };
  }
  private guard(signal: AbortSignal): void {
    signal.throwIfAborted();
    if (this.disposed) throw new Error('Warp runtime is disposed');
  }
  async warm(signal: AbortSignal): Promise<void> {
    if (!this.configuration) throw new Error('No Warp model is configured; pick or add one with /warp models, or download one with /warp hub');
    if (this.pending) return;
    this.guard(signal);
    await this.initialize(signal);
  }
  /** Loads the artifact once. The endpoint outlives failed and aborted requests; only dispose releases it. */
  private async initialize(signal: AbortSignal): Promise<void> {
    if (this.endpoint) return;
    const configuration = this.configuration!;
    const started = performance.now();
    if (this.load === loadNative) {
      const readiness = await inspectNativeReadiness(configuration);
      if (!readiness.ready) throw new Error(readiness.checks.filter(check => !check.ok).map(check => check.detail).join('\n'));
    }
    this.guard(signal);
    const native = await this.load(configuration.backend); this.guard(signal);
    if (native.getActiveBackend() !== configuration.backend) throw new Error(`Sipp backend mismatch: ${configuration.backend} required`);
    // The device budget: free memory less the reserve Warp keeps. A window fitted at this load is the largest
    // that fits beside the weights; a stated window spends what it leaves on longer prefill submissions.
    const { gpuReserveBytes, ...load } = configuration.load ?? {};
    const gpu = gpuInfo(native, load.gpu, gpuReserveBytes);
    assertWeightsFit(gpu, configuration.metadata.weightBytes);
    let fit = configuration.pendingFit;
    const client = createClient(native);
    this.client = client;
    try {
      const model = await client.models.add([configuration.artifactPath]); this.guard(signal);
      const serve = () => client.add(this.endpointId, native.Endpoint.local(model, {
        runtime: warpRuntimeConfig({ ...load, ...(fit ? {} : { contextWindow: configuration.model.contextWindow }), deviceMemoryBytes: gpu.budgetBytes }) }));
      const endpoint = await serve().catch(async error => {
        // A fitted window was the largest when it was saved. Where less is free now, or the engine needs more, the
        // one that fits today replaces it; a window the user stated is refused instead.
        if (fit || !configuration.fitted || !noRoom(error)) throw error;
        await client.remove(this.endpointId).catch(() => {}); this.guard(signal);
        fit = true;
        return serve();
      });
      this.guard(signal);
      if (fit) {
        // Sipp served the largest window the budget admits; this load measured it, and later loads state it.
        const { contextWindow } = await client.prepareChat([{ role: 'user', content: 'fit' }], { endpoint, maxTokens: 1 });
        this.configuration = { ...configuration, model: { ...configuration.model, contextWindow }, pendingFit: false, fitted: true };
        this.hooks.onFitted?.(contextWindow);
      }
      this.endpoint = endpoint;
      this.loadMs = performance.now() - started;
    } catch (error) {
      await client.remove(this.endpointId).catch(() => {});
      this.client = undefined;
      throw explainLoadError(error, gpu, configuration, !fit);
    }
  }
  generate(request: WarpRequest, options: Parameters<WarpRuntime['generate']>[1]): Promise<WarpResult> {
    if (this.disposed) return Promise.reject(new Error('Warp runtime is disposed'));
    if (this.pending) return Promise.reject(new Error('Overlapping Warp generation is not supported'));
    const pending = this.generateOnce(request, options);
    this.pending = pending;
    void pending.finally(() => { if (this.pending === pending) this.pending = undefined; }).catch(() => {});
    return pending;
  }
  private async generateOnce(request: WarpRequest, { signal, onEvent, traceId }: Parameters<WarpRuntime['generate']>[1]): Promise<WarpResult> {
    const guard = () => this.guard(signal);
    guard();
    this.validateRequest(request);
    const cancel = () => this.run?.cancel('caller_cancelled');
    signal.addEventListener('abort', cancel, { once: true });
    try {
      await this.initialize(signal);
      const input = this.chatInput(request);
      // A response may use whatever the window leaves: Warp allocates nothing for output, so the window is the
      // only bound. A response that fills it ends below Pi's limit, which Pi compacts and retries; an input that
      // alone outgrows the window still asks for one token, so Sipp refuses it for Pi's overflow recovery.
      const window = this.configuration!.model.contextWindow;
      const limit = (room: number) => Math.max(1, Math.min(request.maxTokens ?? room, room));
      const once = async (chat: typeof input, stopReasoning = false) => {
        const budget = await this.client!.prepareChat(chat, { endpoint: this.endpoint, maxTokens: 1 }); guard();
        const room = budget.contextWindow - budget.inputTokens;
        this.sent = { history: input.messages, chat };
        return this.complete(chat, limit(room), request.temperature, guard, onEvent, traceId, stopReasoning ? Math.floor(room / reasoningShare) : undefined);
      };
      const plain = async (chat: typeof input) => (await once(chat)).result;
      const last = input.messages.at(-1)?.role;
      if (!input.tools || (last !== 'user' && last !== 'tool')) return await plain(input);
      const reduced = reducedReasoning(this.capabilities, request.thinking);
      if (!smallWindow(window)) {
        // Reasoning that repeats itself, or takes a third of the room, does not end by itself, and the same prompt leads
        // back into it. It is stopped, and a pass without reasoning acts on what came before the repeat.
        const first = await once(input, reduced !== undefined);
        if (!first.reasoningStopped) return first.result;
        onEvent({ type: 'thinking', delta: `\n\n[Warp: ${first.repeated ? repeatedNotice : 'this reasoning took a third of the room this window leaves, so it was stopped and acted on.'}]\n` });
        return await plain(withNotes({ ...this.chatInput({ ...request, thinking: reduced!.level }), messages: input.messages }, [reasoningNote(first.thinking)]));
      }
      // A small window compacts often, and Warp decodes answers and calls greedily: a checkpoint the summarizer cannot
      // add to brings the same context back, and the task loops. A context that comes back exactly is answered with
      // the calls already made from it, so the next step differs.
      const carried: Carried = {};
      const key = request.sessionId ? contextKey(request.sessionId, input.messages) : undefined;
      carried.tried = key ? this.tried.get(key) : undefined;
      // The room left once the notes are in place, measured with the window as the stated room: never a shorter number.
      const measure = async (chat: typeof input) => {
        const budget = await this.client!.prepareChat(withOutputLimit(chat, window, window, carried), { endpoint: this.endpoint, maxTokens: 1 }); guard();
        return budget.contextWindow - budget.inputTokens;
      };
      // What earlier turns replay can leave a response no room: Pi keeps recent calls and results whole, sized at 4
      // characters a token, and skips a compaction that would cut into them. The largest texts are cut in the middle,
      // for this request and those that extend it, and the model is told which lines to read again if it needs them.
      // Earlier reasoning and the arguments of calls that already ran, whose files are on disk, go first, until a
      // response has room for a whole part; a result the model asked for is cut only until a response has a quarter
      // of the window. A response with less room than that still runs in passes, its reasoning stopped at a third of
      // its room: sent as it was, a 6,144-token request that left 1,499 tokens reasoned through all of them, and Pi's
      // compact-and-retry left it less room still. An input that outgrows the window goes to Sipp to refuse for Pi's
      // overflow recovery. A tiny window is never cut: its results are bounded when they are made and Warp writes its
      // checkpoint before the room runs out (provider/tiny-guard.ts, checkpoint.ts), and a cut would send the model
      // to read lines again and change the prompt the next request continues.
      const least = Math.floor(window / smallWindowShare), wanted = Math.floor(window * partEighths / 8);
      let fitted = this.continuing(input), room = await measure(fitted);
      for (let cuts = 0; !tinyWindow(window) && room < wanted && cuts < 6; cuts++) {
        const cut = withReplayCut(fitted, (wanted - room) * charsPerToken + cutSlack, window, ['reasoning', 'argument'])
          ?? (room < least ? withReplayCut(fitted, (least - room) * charsPerToken + cutSlack, window, ['result']) : undefined);
        if (!cut) break;
        diagnosticTrace('small-window-cut', { room, cut: cut.cut }, traceId);
        fitted = cut.input;
        room = await measure(fitted);
      }
      if (room <= 0) return await plain(fitted);
      if (carried.tried) {
        diagnosticTrace('small-window-repeat', { tried: carried.tried }, traceId);
        onEvent({ type: 'thinking', delta: `[Warp: this context repeats an earlier one of this session exactly, so the model is told the ${carried.tried.length === 1 ? 'step' : `${count(carried.tried.length)} steps`} it took from here before.]\n\n` });
      }
      // One response can use up a small window, so Warp keeps it moving within the response. Reasoning that passes a
      // third of the room is stopped and handed to a pass that acts on it without reasoning, and a pass whose tool
      // call the window cut off, which Sipp drops, runs again asking for a smaller part. Pi sees one response; its
      // usage is the last pass's, the context that pass ended with.
      const reasoningChars = tinyWindow(window) ? tinyCharsPerToken : charsPerToken;
      for (let pass = 0; ; pass++) {
        const canStopReasoning = pass < smallWindowPasses - 1;
        const replanning = carried.lostTokens !== undefined && carried.reasoning === undefined;
        const base = pass === 0 || !reduced || (replanning && canStopReasoning)
          ? fitted : { ...this.chatInput({ ...request, thinking: reduced.level }), messages: fitted.messages };
        if (pass > 0) room = Math.max(1, await measure(base));
        const reasoningBudget = canStopReasoning && reduced
          ? (pass === 0 ? Math.floor(room / reasoningShare) : replanning ? Math.floor(room / (reasoningShare * 2)) : undefined)
          : undefined;
        const chat = withOutputLimit(base, room, window, carried);
        this.sent = { history: input.messages, chat };
        const run = await this.complete(chat, limit(room), request.temperature, guard, onEvent, traceId, reasoningBudget, reasoningChars);
        if (pass === smallWindowPasses - 1 || (!run.reasoningStopped && !run.lostTokens)) {
          if (key) this.remember(key, run.calls);
          return run.result;
        }
        if (run.lostTokens) {
          // The prior plan led to an oversized call that did not fit; drop it so the retry reclaims room and plans smaller.
          carried.reasoning = undefined;
          carried.lostTokens = run.lostTokens;
          carried.lost = (carried.lost ?? 0) + 1;
        } else if (run.thinking) {
          carried.reasoning = (carried.reasoning ? `${carried.reasoning}\n` : '') + run.thinking;
        }
        onEvent({ type: 'thinking', delta: run.repeated ? `\n\n[Warp: ${repeatedNotice}]\n` : run.reasoningStopped
          ? `\n\n[Warp: reasoning stopped at about ${count(reasoningBudget!)} tokens, ${pass === 0 ? 'a third' : 'a sixth'} of the room this ${count(window)}-token window leaves, so the answer fits.]\n`
          : `\n\n[Warp: a tool call of about ${count(run.lostTokens)} tokens did not fit this ${count(window)}-token window and was lost; writing it again in a smaller part.]\n` });
      }
    } catch (error) {
      this.run?.cancel('caller_cancelled');
      throw error;
    } finally { signal.removeEventListener('abort', cancel); this.run = undefined; }
  }
  /**
   * The chat with what the last run sent in place of the history it was made from, when this history extends that
   * one with the same tools and reasoning. Warp keeps one live state, and a model with recurrent layers continues it
   * only from the exact end of the prompt that made it; the notes and cuts a small window adds are for one request
   * and Pi never stores them, so they are sent again. The prompt then extends the last one, and Warp prefills only
   * what was added since.
   */
  private continuing(input: ReturnType<SippWarpRuntime['chatInput']>): ReturnType<SippWarpRuntime['chatInput']> {
    const sent = this.sent, same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
    if (!sent || sent.history.length >= input.messages.length) return input;
    const { messages: sentMessages, ...sentSettings } = sent.chat, { messages, ...settings } = input;
    if (!same(settings, sentSettings) || sent.history.some((message, at) => !same(message, messages[at]))) return input;
    return { ...input, messages: [...sentMessages, ...messages.slice(sent.history.length)] };
  }
  /** Adds a response's calls to what its context has tried, keeping the most recently used contexts. */
  private remember(key: string, calls: readonly string[]): void {
    if (!calls.length) return;
    const tried = this.tried.get(key) ?? [];
    for (const call of calls) if (!tried.includes(call)) tried.push(call);
    this.tried.delete(key);
    this.tried.set(key, tried);
    for (const oldest of this.tried.keys()) { if (this.tried.size <= rememberedContexts) break; this.tried.delete(oldest); }
  }
  /**
   * One Sipp chat run, streamed to Pi as it decodes. With a reasoning budget, reasoning that reaches it or repeats
   * itself before any answer is stopped there, and a repeat is taken back from Pi.
   */
  private async complete(input: ReturnType<SippWarpRuntime['chatInput']>, maxTokens: number, temperature: number | undefined, guard: () => void,
    onEvent: Parameters<WarpRuntime['generate']>[1]['onEvent'], traceId: string | undefined, reasoningBudget?: number, reasoningChars = charsPerToken): Promise<Pass> {
    const options = { emitTokens: true, maxTokens, temperature };
    diagnosticTrace('sipp-request', { configuration: this.configuration, request: { input, options } }, traceId);
    const run = this.client!.chat(input, { ...options, endpoint: this.endpoint });
    this.run = run;
    const response = run.response;
    void response.catch(() => {});
    let text = '', thinking = '', reasoningStopped = false, sound: number | undefined;
    const repeats = new RepeatedLines();
    for await (const batch of run.tokens) {
      guard();
      if (batch.kind !== 'text' && batch.kind !== 'thinking') throw new Error(`Unknown Sipp stream kind: ${batch.kind}`);
      if (!batch.text) continue;
      if (batch.kind === 'thinking') { thinking += batch.text; onEvent({ type: 'thinking', delta: batch.text }); }
      else { text += batch.text; onEvent({ type: 'text', delta: batch.text }); }
      if (reasoningBudget === undefined || text) continue;
      sound = repeats.add(batch.text);
      if (sound !== undefined || thinking.length >= reasoningBudget * reasoningChars) { reasoningStopped = true; break; }
    }
    if (reasoningStopped) {
      run.cancel('caller_cancelled');
      const stopped = await response.catch(() => undefined); guard();
      diagnosticTrace('sipp-response', { ...stopped, endpoint: undefined, reasoningStopped, repeated: sound !== undefined }, traceId);
      // A pass that stops its reasoning is always followed by another pass, whose result is the one Pi sees.
      if (sound !== undefined) onEvent({ type: 'thinking-cut', chars: thinking.length - sound });
      return { result: { stopReason: 'length', usage: {} }, calls: [], thinking: thinking.slice(0, sound), reasoningStopped, repeated: sound !== undefined, lostTokens: 0 };
    }
    const final = await response; guard();
    diagnosticTrace('sipp-response', { ...final, endpoint: undefined }, traceId);
    const calls = final.toolCalls ?? [];
    if (!Array.isArray(calls) || (final.finishReason === 'tool_use') !== (calls.length > 0)) throw new Error('Sipp calls and finish reason disagree');
    const ids = new Set<string>();
    for (const call of calls) {
      if (!call || typeof call.id !== 'string' || !call.id || ids.has(call.id) || typeof call.name !== 'string' || !call.name || !call.arguments || typeof call.arguments !== 'object' || Array.isArray(call.arguments)) throw new Error('Malformed Sipp tool call or duplicate ID');
      ids.add(call.id);
    }
    if (!final.text.startsWith(text)) throw new Error('Sipp final text differs from streamed text');
    if (!(final.thinking ?? '').startsWith(thinking)) throw new Error('Sipp final reasoning differs from streamed reasoning');
    if ((final.thinking ?? '').length > thinking.length) onEvent({ type: 'thinking', delta: final.thinking.slice(thinking.length) });
    if (final.text.length > text.length) onEvent({ type: 'text', delta: final.text.slice(text.length) });
    for (const call of calls) onEvent({ type: 'tool-call', id: call.id, name: call.name, arguments: call.arguments });
    const usage: WarpUsage = { inputTokens: final.usage?.inputTokens, outputTokens: final.usage?.outputTokens,
      totalTokens: final.usage?.totalTokens, cacheReadTokens: final.localStats?.cacheHits };
    for (const key of Object.keys(usage) as (keyof WarpUsage)[]) if (usage[key] === undefined) delete usage[key];
    const nativeStats: WarpNativeStats | undefined = final.localStats;
    if (!this.evictionReported && (nativeStats?.evictedBytes ?? 0) >= evictionNoticeBytes) {
      this.evictionReported = true;
      this.hooks.onEvicted?.(nativeStats!.evictedBytes!);
    }
    const reasoning = final.thinking ?? '';
    if (final.finishReason === 'tool_use') {
      const made = calls.map(call => { const text = `${call.name} ${JSON.stringify(call.arguments)}`; return text.length > triedChars ? `${text.slice(0, triedChars)}…` : text; });
      return { result: { stopReason: 'toolUse', usage, nativeStats }, calls: made, thinking: reasoning, reasoningStopped, lostTokens: 0 };
    }
    if (final.finishReason !== 'stop' && final.finishReason !== 'length') throw new Error(`Unexpected Sipp finish reason: ${final.finishReason}`);
    // Output that mostly never streamed is a tool call the limit cut off, even after a line of text: Sipp drops it whole.
    const output = final.usage?.outputTokens ?? 0;
    const lostTokens = final.finishReason === 'length' && lostCall(output, final.text.length + reasoning.length) ? output : 0;
    return { result: { stopReason: final.finishReason, usage, nativeStats, ...(lostTokens ? { lostTokens } : {}) }, calls: [], thinking: reasoning, reasoningStopped, lostTokens };
  }
  async dispose(): Promise<void> {
    this.disposed = true; this.run?.cancel('server_shutdown');
    await this.pending?.catch(() => {});
    this.endpoint = undefined;
    // The client stays until its endpoint is removed, so a failed release can be retried.
    await this.client?.remove(this.endpointId);
    this.client = undefined;
  }
}
