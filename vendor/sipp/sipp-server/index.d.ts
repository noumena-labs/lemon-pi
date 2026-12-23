/* Written by hand: keep it in step with bindings/node/src/lib.rs and router.js. */
/* eslint-disable */
/** Client facade for registered inference endpoints. */
export declare class SippClient {
  constructor(options?: SippClientOptions)
  readonly models: ModelStore
  /** Register or replace a local, gateway, or direct provider endpoint. */
  add(id: string, endpoint: Endpoint): Promise<EndpointRef>
  /** Remove a registered endpoint. */
  remove(id: string): Promise<void>
  /** Retire every endpoint; later calls reject and repeated closes succeed. */
  close(): Promise<void>
  /** Start raw-prompt text generation and return the run handle. */
  query(input: QueryInput, options?: QueryOptions): SippTextRun
  /** Start chat generation from ordered role/content messages. */
  chat(input: ChatInput, options?: QueryOptions): SippTextRun
  /** Measure the exact rendered chat without starting generation. */
  prepareChat(input: ChatInput, options?: QueryOptions): Promise<RequestBudget>
  /** Start a single-input embedding request. */
  embed(input: string, options?: EmbedOptions): SippEmbeddingRun
  /** Start speech recognition from encoded WAV, MP3, or FLAC audio. */
  listen(audio: Buffer, options?: ListenOptions): SippTextRun
  /** Start speech synthesis and return a WAV response. */
  speak(text: string, options?: SpeakOptions): SippAudioRun
}

/** Client storage configuration. */
export interface SippClientOptions {
  readonly storageRoot?: string
}

/** Exact token budget returned before generation. */
export interface RequestBudget {
  /** Complete input tokens, including the resident prefix once. */
  readonly inputTokens: number
  /** Requested output allowance. */
  readonly outputTokens: number
  /** Allocated session capacity. */
  readonly contextWindow: number
  /** Whether input and output fit together. */
  readonly fits: boolean
}

/** Model managed by a client model store. */
export interface ManagedModel {
  readonly id: string
  readonly name: string
  readonly bytes: number
  readonly modality: string
  readonly status: string
}

/** Models available to a Sipp client. */
export declare class ModelStore {
  /** Add a model from local paths or HTTP(S) URLs. */
  add(sources: readonly string[]): Promise<ManagedModel>
  /** List available models. */
  list(): Promise<ManagedModel[]>
  /** Remove a model that is not used by an endpoint. */
  remove(modelId: string): Promise<void>
}

/** Text generation handle with a final response and optional token stream. */
export declare class SippTextRun {
  readonly response: Promise<SippTextResponse>
  readonly tokens: AsyncIterable<TokenBatch>
  cancel(reason?: CancellationReason): void
  [Symbol.asyncIterator](): AsyncIterator<TokenBatch>
}

/** Embedding request handle with a final embedding response. */
export declare class SippEmbeddingRun {
  readonly response: Promise<SippEmbeddingResponse>
  cancel(reason?: CancellationReason): void
}

/** Speech-synthesis handle with a final WAV response. */
export declare class SippAudioRun {
  readonly response: Promise<SippAudioResponse>
  cancel(reason?: CancellationReason): void
}

/** Reason propagated when an in-flight inference request is cancelled. */
export type CancellationReason =
  | 'caller_cancelled'
  | 'client_disconnected'
  | 'server_shutdown'
  | 'deadline_exceeded'

/** Return JSON backend/device observability reported by the native runtime. */
export declare function backendObservabilityJson(includeDetails?: boolean | undefined | null): string

/** Return whether the native runtime reports a usable canonical backend. */
export declare function backendIsUsable(backend: string): boolean

/** Prefix KV-cache reuse and snapshot settings for local inference. */
export interface CacheRuntimeConfig {
  mode?: string
  retained_prefix_tokens?: number
  snapshot_interval_tokens?: number
  max_snapshot_entries?: number
  max_snapshot_bytes?: number
}

/** Chat message accepted by chat requests: `system`, `user`, `assistant`, or `tool` for a call's result. */
export interface ChatMessage {
  role: string
  content: string
  /** Reasoning an `assistant` turn produced, replayed for templates that render it. */
  thinking?: string
  /** Calls an `assistant` turn made, replayed so the model sees what it asked for. */
  toolCalls?: Array<ToolCall>
  /** The call a `tool` turn answers. */
  toolCallId?: string
  /** The tool that produced a `tool` turn. */
  toolName?: string
}

/** A tool a chat request offers the model. Sipp carries it and never runs it. */
export interface ToolDefinition {
  name: string
  description?: string
  /** JSON Schema for the arguments object, carried verbatim. */
  parameters: Record<string, unknown>
}

/** A call the model made, or a call an assistant turn replays. */
export interface ToolCall {
  /** Names the call so the `tool` turn answering it can say which call it answers. */
  id: string
  name: string
  arguments: Record<string, unknown>
}

declare const endpointRefBrand: unique symbol

/** Opaque reference returned by endpoint registration. */
export type EndpointRef = { readonly [endpointRefBrand]: true }

/** Raw prompt accepted by positional query calls. */
export type QueryInput = string | {
  readonly prompt: string
  readonly media?: readonly Buffer[]
}

/** Ordered messages accepted by positional chat calls. */
export type ChatInput = readonly ChatMessage[] | {
  readonly messages: readonly ChatMessage[]
  /** Tools offered to the model. Served by local endpoints whose model can call tools: a GGUF whose chat template renders tool calls, or a model of another local format whose package declared a tool-call family. On a GGUF, a call to a tool that was not offered fails the run. Another engine can return it as a call, for the caller to refuse. Gateway and provider endpoints refuse tools, and also messages with tool calls or tool results. */
  readonly tools?: readonly ToolDefinition[]
  /** `false` has a local model answer without reasoning first, where its chat template supports that; omit for the model's own default. A model that reasons and cannot turn it off refuses `false`. Gateway and provider endpoints refuse this field. */
  readonly reasoning?: boolean
  /** How hard a reasoning turn reasons: the level a local model's chat template reads as its `reasoning_effort` (`low`, `medium`, …); omit for the template's default. A model of another local format refuses a level its package did not declare. Refused with `reasoning: false`. Gateway and provider endpoints refuse this field. */
  readonly reasoningEffort?: string
  readonly media?: readonly Buffer[]
}

/** Options shared by positional query and chat calls. */
export interface QueryOptions {
  readonly endpoint?: EndpointRef
  readonly contextKey?: string
  readonly maxTokens?: number
  readonly temperature?: number
  readonly topP?: number
  readonly sampling?: SamplingRuntimeOverride
  readonly stop?: readonly string[]
  readonly emitTokens?: boolean
  readonly grammar?: string
  readonly extra?: Record<string, unknown>
}

/** Options for a positional embedding call. */
export interface EmbedOptions {
  readonly endpoint?: EndpointRef
  readonly normalize?: boolean
  readonly contextKey?: string
  readonly extra?: Record<string, unknown>
}

/** Options for a positional speech-recognition call. */
export interface ListenOptions {
  readonly endpoint?: EndpointRef
  readonly language?: string
  readonly maxTokens?: number
}

/** Options for a positional speech-synthesis call. */
export interface SpeakOptions {
  readonly endpoint?: EndpointRef
  readonly language?: string
  readonly speakerAudio?: Buffer
  readonly maxDurationMs?: number
}

/** Token accounting returned by an inference endpoint. */
export interface TokenUsage {
  inputTokens?: number
  outputTokens?: number
  totalTokens?: number
}

/** Final text response from query or chat generation. */
export interface SippTextResponse {
  endpoint: EndpointRef
  text: string
  /** Reasoning the model produced apart from its answer; empty when the endpoint does not separate it. */
  thinking: string
  /** Calls for the caller to run. For a local endpoint, non-empty exactly when `finishReason` is `tool_use`. A gateway returns no calls. */
  toolCalls: Array<ToolCall>
  /** `stop`, `length`, `tool_use`, `cancelled` or `error`. */
  finishReason: string
  usage?: TokenUsage
  localStats?: RequestStats
  metadata: SippResponseMetadata
}

/** Final embedding response from an embedding request. */
export interface SippEmbeddingResponse {
  endpoint: EndpointRef
  values: Array<number>
  usage?: TokenUsage
  localStats?: RequestStats
  pooling?: PoolingType
  normalized?: boolean
  metadata: SippResponseMetadata
}

/** Final mono PCM16 WAV response from speech synthesis. */
export interface SippAudioResponse {
  endpoint: EndpointRef
  audio: Buffer
  sampleRateHz: number
  channels: number
  durationMs: number
  metadata: SippResponseMetadata
}

/** Protocol correlation identifiers attached to an inference response. */
export interface SippResponseMetadata {
  requestId?: string
  upstreamRequestId?: string
  upstreamResponseId?: string
}

/** llama.cpp context, threading, attention, and embedding settings. */
export interface ContextRuntimeConfig {
  n_ctx?: number
  n_batch?: number
  n_ubatch?: number
  n_parallel?: number
  n_threads?: number
  n_threads_batch?: number
  flash_attention?: string
  kv_unified?: boolean
  cache_type_k?: string
  cache_type_v?: string
  offload_kqv?: boolean
  op_offload?: boolean
  swa_full?: boolean
  warmup?: boolean
  rope_scaling?: string
  rope_freq_base?: number
  rope_freq_scale?: number
  yarn_orig_ctx?: number
  yarn_ext_factor?: number
  yarn_attn_factor?: number
  yarn_beta_fast?: number
  yarn_beta_slow?: number
  embeddings?: boolean
  pooling?: PoolingType
}

/** Explicit GPU layer count for model placement. */
export interface GpuLayerCountConfig {
  count: number
}

/** Per-token logit bias applied during sampling. */
export interface LogitBiasConfig {
  token: number
  bias: number
}

/** Selects how model weights are loaded into host memory. */
export type ModelLoadMode =
  | 'auto'
  | 'none'
  | 'mmap'
  | 'mlock'
  | 'mmap_mlock'
  | 'direct_io'

/** Device placement and memory-mapping settings for local model loading. */
export interface ModelPlacementConfig {
  devices?: Array<string>
  gpu_layers?: string | GpuLayerCountConfig
  split_mode?: string
  main_gpu?: number
  tensor_split?: Array<number>
  load_mode?: ModelLoadMode
  fit_params_min_ctx?: number
  fit_params_target_bytes?: Array<number>
  check_tensors?: boolean
  no_extra_bufts?: boolean
  no_host?: boolean
}

/** Vision projector and image-token settings for multimodal models. */
export interface MultimodalRuntimeConfig {
  projector_path?: string
  use_gpu?: boolean
  image_min_tokens?: number
  image_max_tokens?: number
}

/** Complete local native runtime configuration. */
export interface NativeRuntimeConfig {
  placement?: ModelPlacementConfig
  context?: ContextRuntimeConfig
  sampling?: SamplingRuntimeConfig
  scheduler?: SchedulerRuntimeConfig
  cache?: CacheRuntimeConfig
  multimodal?: MultimodalRuntimeConfig
  residency?: ResidencyRuntimeConfig
  observability?: ObservabilityRuntimeConfig
  /**
   * The options of each local engine, by engine name, passed to the engine as JSON. An installed
   * engine checks its options when `Endpoint.local` describes the endpoint. The options of an
   * engine that this build does not have stay unchecked.
   */
  engines?: Record<string, Record<string, unknown>>
}

/** Local runtime metrics and backend profiling options. */
export interface ObservabilityRuntimeConfig {
  runtime_metrics?: boolean
  backend_profiling?: boolean
}

/** Embedding pooling strategy reported by or requested from the runtime. */
export declare const enum PoolingType {
  Unspecified = 'unspecified',
  None = 'none',
  Mean = 'mean',
  Cls = 'cls',
  Last = 'last',
  Rank = 'rank'
}

/** Authentication strategy used by a gateway endpoint. */
export interface GatewayAuthentication {
  readonly kind: 'none' | 'bearer' | 'header'
  readonly value?: string
  readonly headerName?: string
}

/** Options for a client-owned HTTP gateway endpoint. */
export interface GatewayEndpointOptions {
  readonly target: string
  readonly baseUrl: string
  readonly authentication?: GatewayAuthentication
  readonly staticHeaders?: readonly ProviderStaticHeader[]
  readonly timeoutMs?: number
  readonly queryRoute?: string
  readonly chatRoute?: string
  readonly embedRoute?: string
  readonly protocolOptions?: Readonly<Record<string, unknown>>
}

/** Static HTTP header attached to every request for a provider or gateway endpoint. */
export interface ProviderStaticHeader {
  readonly name: string
  readonly value: string
}

/** Options for a local model endpoint. */
export interface LocalEndpointOptions {
  readonly runtime?: NativeRuntimeConfig
}

/** Options for an explicitly selected external provider adapter. */
export interface ProviderEndpointOptions {
  readonly provider: 'openai' | 'anthropic' | 'openai_compatible'
  readonly model: string
  readonly apiKey?: string
  readonly baseUrl?: string
  readonly timeoutMs?: number
  readonly version?: string
  readonly authHeaderName?: string
  readonly authHeaderValue?: string
  readonly staticHeaders?: readonly ProviderStaticHeader[]
  readonly correlationHeader?: string
}

/** Unregistered endpoint configuration accepted by the client. */
export declare class Endpoint {
  private constructor()
  static local(model: ManagedModel, options?: LocalEndpointOptions): Endpoint
  static gateway(options: GatewayEndpointOptions): Endpoint
  static provider(options: ProviderEndpointOptions): Endpoint
}

/** Response that a gateway gives to its client for a failed call of `SippClient`. */
export interface GatewayFailure {
  readonly status: number
  readonly code: string
  /** Text for a remote client. A local failure has a general text. */
  readonly message: string
  readonly retryAfterSeconds?: number
}

/** Error raised when native model acquisition or lifecycle processing fails. */
export interface ModelLifecycleError extends Error {
  readonly code: string
  readonly status?: number
  readonly retryAfterMs?: number
  readonly gateway: GatewayFailure
}

/** Local runtime timing, cache, and throughput statistics. */
export interface RequestStats {
  inputTokens: number
  outputTokens: number
  decodeWindows?: number
  /** The most device memory that the operating system held in system memory during the request. */
  evictedBytes?: number
  cacheMode: string
  cacheSource: string
  cacheHits: number
  prefillTokens: number
  ttftMs?: number
  interTokenMs?: number
  e2eMs?: number
  e2eTokensPerSecond?: number
  decodeTokensPerSecond?: number
  prefillTokensPerSecond?: number
  prefillMs: number
  decodeMs: number
}

/** GPU residency limits for concurrently loaded local models. */
export interface ResidencyRuntimeConfig {
  max_gpu_models_per_device?: number
  require_gpu_lease?: boolean
  gpu_memory_safety_margin_bytes?: number
}

/** Sampling controls passed to llama.cpp for local generation. */
export interface SamplingRuntimeConfig {
  samplers?: Array<string>
  seed?: number
  top_k?: number
  top_p?: number
  min_p?: number
  typical_p?: number
  xtc_probability?: number
  xtc_threshold?: number
  top_n_sigma?: number
  temperature?: number
  dynatemp_range?: number
  dynatemp_exponent?: number
  repeat_last_n?: number
  repeat_penalty?: number
  frequency_penalty?: number
  presence_penalty?: number
  dry_multiplier?: number
  dry_base?: number
  dry_allowed_length?: number
  dry_penalty_last_n?: number
  dry_sequence_breakers?: Array<string>
  mirostat?: number
  mirostat_tau?: number
  mirostat_eta?: number
  min_keep?: number
  n_probs?: number
  logit_bias?: Array<LogitBiasConfig>
  ignore_eos?: boolean
  grammar_lazy?: boolean
  preserved_tokens?: Array<number>
  backend_sampling?: boolean
}

/** Request-level local sampler override applied over runtime defaults. */
export type SamplingRuntimeOverride = SamplingRuntimeConfig

/** Scheduler policy knobs for latency, balance, or throughput behavior. */
export interface SchedulerPolicyConfig {
  mode?: string
  decode_token_reserve?: number
  enable_adaptive_prefill_chunking?: boolean
}

/** Request scheduler settings. */
export interface SchedulerRuntimeConfig {
  policy?: SchedulerPolicyConfig
  prefill_chunk_size?: number
}

/** Enable or suppress llama.cpp native logging. */
export declare function setLlamaLogQuiet(quiet: boolean): void

/** Counters describing token batch emission through the native bridge. */
export interface TokenEmissionStats {
  framesSent: number
  bytesSent: number
  batchesSent: number
}

/** Incremental text emitted by a running generation request. */
export interface TokenBatch {
  requestId: string
  streamId: number
  sequenceStart: number
  /** `text` for answer text, `thinking` for reasoning. */
  kind: string
  text: string
  frameCount: number
  byteCount: number
  stats: TokenEmissionStats
}
