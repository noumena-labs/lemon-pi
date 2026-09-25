import { existsSync, readFileSync, unlinkSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import path from 'node:path';
import { expect, it, vi } from 'vitest';
import { diagnosticTrace, traceProblem } from '../src/telemetry/trace.js';
import { createWarpProvider } from '../src/provider/provider.js';
import { FakeRuntime } from './fake-runtime.js';
import { context, model } from './fixtures.js';
import { collect } from './collect.js';

it('completes the Pi request when tracing configuration is invalid', async () => {
  vi.stubEnv('WARP_TRACE_ID', '../invalid');
  try {
    expect(traceProblem()).toContain('invalid WARP_TRACE_ID');
    const { provider } = createWarpProvider(new FakeRuntime(), model);
    const { events, result } = await collect(provider.streamSimple(provider.getModels()[0]!, context));
    expect(events.at(-1)?.type).toBe('done');
    expect(result.stopReason).toBe('stop');
    expect(existsSync(path.resolve('.pi-warp/traces/../invalid.jsonl'))).toBe(false);
  } finally { vi.unstubAllEnvs(); }
});

it('requires explicit tracing and keeps exact diagnostic payloads under development state', () => {
  const id = `test-${randomUUID()}`;
  const filename = path.resolve('.pi-warp/traces', id + '.jsonl');
  try {
    vi.stubEnv('WARP_TRACE_ID', '');
    expect(() => diagnosticTrace('disabled', { circular: 1n })).not.toThrow();
    expect(traceProblem()).toBeUndefined();
    vi.stubEnv('WARP_TRACE_ID', '../escape');
    expect(() => diagnosticTrace('invalid', {})).not.toThrow();
    vi.stubEnv('WARP_TRACE_ID', id);
    const data = { system: 'exact\ntext', tools: [{ parameters: { required: ['x'], properties: { x: { enum: ['b', 'a'] } } } }] };
    diagnosticTrace('request', data, 'request-1');
    expect(JSON.parse(readFileSync(filename, 'utf8'))).toMatchObject({ kind: 'request', requestId: 'request-1', data, warning: 'Contains conversation and source-file content' });
  } finally { vi.unstubAllEnvs(); try { unlinkSync(filename); } catch {} }
});

it('writes cyclic and bigint data without throwing, keeping shared references', () => {
  const id = `test-${randomUUID()}`;
  const filename = path.resolve('.pi-warp/traces', id + '.jsonl');
  try {
    vi.stubEnv('WARP_TRACE_ID', id);
    const shared = { name: 'shared' };
    const cyclic: Record<string, unknown> = { count: 2n, first: shared, second: shared };
    cyclic.self = cyclic;
    expect(() => diagnosticTrace('cyclic', cyclic)).not.toThrow();
    expect(JSON.parse(readFileSync(filename, 'utf8')).data).toEqual({ count: '2', first: shared, second: shared, self: '[Circular]' });
  } finally { vi.unstubAllEnvs(); try { unlinkSync(filename); } catch {} }
});
