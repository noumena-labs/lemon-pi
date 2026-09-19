import { readFileSync, unlinkSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import path from 'node:path';
import { expect, it, vi } from 'vitest';
import { diagnosticTrace } from '../src/telemetry/trace.js';
import { createWarpProvider } from '../src/provider/provider.js';
import { FakeRuntime } from './fake-runtime.js';
import { context, model } from './fixtures.js';
import { collect } from './collect.js';

it('closes the Pi stream with a terminal error when tracing configuration is invalid', async () => {
  vi.stubEnv('WARP_TRACE_ID', '../invalid');
  try {
    const { provider } = createWarpProvider(new FakeRuntime(), model);
    const { events, result } = await collect(provider.streamSimple(provider.getModels()[0]!, context));
    expect(events.map(e => e.type)).toEqual(['error']);
    expect(result.errorMessage).toBe('Invalid WARP_TRACE_ID');
  } finally { vi.unstubAllEnvs(); }
});

it('requires explicit tracing and keeps exact diagnostic payloads under development state', () => {
  const id = `test-${randomUUID()}`;
  const filename = path.resolve('.pi-warp/traces', id + '.jsonl');
  try {
    vi.stubEnv('WARP_TRACE_ID', '');
    expect(() => diagnosticTrace('disabled', { circular: 1n })).not.toThrow();
    vi.stubEnv('WARP_TRACE_ID', '../escape');
    expect(() => diagnosticTrace('invalid', {})).toThrow('Invalid WARP_TRACE_ID');
    vi.stubEnv('WARP_TRACE_ID', id);
    const data = { system: 'exact\ntext', tools: [{ parameters: { required: ['x'], properties: { x: { enum: ['b', 'a'] } } } }] };
    diagnosticTrace('request', data, 'request-1');
    expect(JSON.parse(readFileSync(filename, 'utf8'))).toMatchObject({ kind: 'request', requestId: 'request-1', data, warning: 'Contains conversation and source-file content' });
  } finally { vi.unstubAllEnvs(); try { unlinkSync(filename); } catch {} }
});
