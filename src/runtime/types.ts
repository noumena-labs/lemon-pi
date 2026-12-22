export interface WarpCapabilities {
  tools: boolean;
  thinking: boolean;
  thinkingSwitchable?: boolean;
  /** The levels the artifact's template takes for how hard a turn reasons (`low`, `medium`, …). */
  reasoningEfforts?: string[];
}

export interface WarpModel {
  id: string;
  name?: string;
  /** Semantic UMA identity, independent of the public Pi model ID. */
  revision?: string;
  contextWindow: number;
  capabilities: WarpCapabilities;
}

export type WarpContent =
  | { type: 'text'; text: string }
  | { type: 'thinking'; thinking: string }
  | { type: 'toolCall'; id: string; name: string; arguments: Record<string, unknown> };

export type WarpMessage =
  | { role: 'user'; content: { type: 'text'; text: string }[] }
  | { role: 'assistant'; content: WarpContent[] }
  | { role: 'toolResult'; toolCallId: string; toolName: string; content: { type: 'text'; text: string }[]; isError: boolean };

export interface WarpTool {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface WarpRequest {
  model: string;
  systemPrompt?: string;
  messages: WarpMessage[];
  tools: WarpTool[];
  /** A response's own limit, as Pi sets for summaries; without one it may use the rest of the window. */
  maxTokens?: number;
  temperature?: number;
  thinking?: string;
  toolChoice?: 'auto' | 'none' | 'required' | { name: string };
  /** Pi's session, which scopes what a small window remembers of earlier requests. */
  sessionId?: string;
}

export interface WarpUsage {
  inputTokens?: number;
  outputTokens?: number;
  totalTokens?: number;
  /** Input tokens the engine reused instead of prefilling; part of `inputTokens`. */
  cacheReadTokens?: number;
}

/** Native measurements (Sipp's `RequestStats`) are separate from Pi's observable request wall time. */
export interface WarpNativeStats {
  inputTokens: number;
  outputTokens: number;
  cacheHits: number;
  prefillTokens: number;
  cacheMode?: string;
  cacheSource?: string;
  ttftMs?: number;
  interTokenMs?: number;
  e2eMs?: number;
  e2eTokensPerSecond?: number;
  prefillMs?: number;
  prefillTokensPerSecond?: number;
  decodeMs?: number;
  decodeTokensPerSecond?: number;
  decodeWindows?: number;
  /** The most device memory the OS held in system memory during the run (Windows); absent where it never moves any. */
  evictedBytes?: number;
}

export interface WarpResult {
  stopReason: 'stop' | 'length' | 'toolUse';
  usage?: WarpUsage;
  nativeStats?: WarpNativeStats;
  /** Output tokens of a reply the limit cut off while it wrote a tool call: the call is lost whole. */
  lostTokens?: number;
}

export interface WarpRuntime {
  readonly identity: { engine: string; backend: string; version?: string };
  readonly capabilities: WarpCapabilities;
  modelFor?(id: string): WarpModel | undefined;
  generate(request: WarpRequest, options: {
    signal: AbortSignal;
    traceId?: string;
    onEvent(event: import('./events.js').WarpRuntimeEvent): void;
  }): Promise<WarpResult>;
  /** Load ahead of the first request; the endpoint then serves generation without a load. */
  warm?(signal: AbortSignal): Promise<void>;
  /** Adopt a new Pi-facing identity for the same loaded artifact and window. */
  rebind?(model: WarpModel): void;
  dispose(): Promise<void>;
}
