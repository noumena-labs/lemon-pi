import { expect, it } from 'vitest';
import { convertTools } from '../src/provider/tools.js';
import { tool } from './fixtures.js';

it('preserves nested JSON schema and required fields with a detached copy', () => {
  const converted = convertTools([tool]);
  expect(converted[0]?.parameters).toEqual(tool.parameters);
  expect(converted[0]?.parameters).not.toBe(tool.parameters);
});
it('rejects duplicate names and unsupported required grammar', () => {
  expect(() => convertTools([tool, tool])).toThrow('duplicate');
  expect(() => convertTools([{ ...tool, constrainedSampling: { type: 'grammar', variants: { openai_regex: '.*' } } }])).toThrow('constrained');
});
