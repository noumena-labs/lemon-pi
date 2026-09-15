export type WarpRuntimeEvent =
  | { type: 'text'; delta: string }
  | { type: 'thinking'; delta: string }
  | { type: 'tool-start'; id: string; name: string }
  | { type: 'tool-delta'; id: string; delta: string }
  | { type: 'tool-end'; id: string }
  | { type: 'tool-call'; id: string; name: string; arguments: Record<string, unknown> };
