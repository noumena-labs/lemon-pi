import { expect, it, vi } from 'vitest';
import path from 'node:path';
import { paths } from '../scripts/environment.mjs';
import { resolveDevelopmentProject } from '../scripts/workspace.mjs';
import { assessRepositoryAnswer } from '../scripts/repository-acceptance.mjs';

it('migrates only the legacy playground default and preserves custom projects', () => {
  const location = paths(path.resolve('fixture checkout'));
  const log = vi.spyOn(console, 'log').mockImplementation(() => {});
  try {
    expect(resolveDevelopmentProject(location)).toBe(location.root);
    expect(resolveDevelopmentProject(location, location.project)).toBe(location.root);
    expect(log).toHaveBeenCalledWith(expect.stringContaining('legacy playground'));
    expect(resolveDevelopmentProject(location, path.resolve('custom project'))).toBe(path.resolve('custom project'));
    expect(location.project).toBe(path.join(location.root, '.pi-warp/playground'));
  } finally { log.mockRestore(); }
});
it('repository acceptance requires inspection, replay and grounded answers together', () => {
  const final = { type: 'message_end', message: { role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'fact-123 npm run checks' }] } };
  const executed = { type: 'tool_execution_end', toolName: 'read', toolCallId: 'read-1', isError: false };
  const traces = [{ kind: 'sipp-request', data: { request: { messages: [{ role: 'tool', toolName: 'read', toolCallId: 'read-1', content: 'fact-123' }] } } }];
  expect(assessRepositoryAnswer([executed, final], traces, 'fact-123', ['npm run checks']).passed).toBe(true);
  expect(assessRepositoryAnswer([final], traces, 'fact-123', ['npm run checks']).passed).toBe(false);
  expect(assessRepositoryAnswer([executed, final], [], 'fact-123', ['npm run checks']).passed).toBe(false);
  expect(assessRepositoryAnswer([executed, final], traces, 'other', ['npm run checks']).passed).toBe(false);
});
