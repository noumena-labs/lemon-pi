import { expect, it } from 'vitest';
import { createContextFingerprint } from '../src/profiles/fingerprint.js';
import { resolveApplicationProfile } from '../src/profiles/resolver.js';
import type { ApplicationProfile } from '../src/profiles/types.js';

const tools = [{ name: 'read', description: 'Read', parameters: { type: 'object', properties: { a: { type: 'string', description: 'A' } }, required: ['a'] } }];
it('canonicalizes nested object keys and retains meaningful changes', () => {
  const fingerprint = createContextFingerprint('system', tools);
  expect(createContextFingerprint('system', [{ ...tools[0]!, parameters: { required: ['a'], properties: { a: { description: 'A', type: 'string' } }, type: 'object' } }])).toEqual(fingerprint);
  expect(createContextFingerprint('system ', tools)).not.toEqual(fingerprint);
  expect(createContextFingerprint('system', [{ ...tools[0]!, description: 'Changed' }])).not.toEqual(fingerprint);
  expect(createContextFingerprint('system', [{ ...tools[0]!, parameters: { required: ['a', 'b'] } }])).not.toEqual(fingerprint);
});
it('matches exact supported profiles but always executes generic; ambiguous matches fail closed', () => {
  const fingerprint = createContextFingerprint('system', tools);
  const profile: ApplicationProfile = { application: 'pi', name: 'candidate', profileVersion: 1, model: 'model', runtimeVersion: 'v1', fingerprint, capabilities: { prebakedPrefix: true } };
  expect(resolveApplicationProfile([profile], 'model', fingerprint, 'v1')).toMatchObject({ matched: true, mode: 'generic', specialized: false });
  for (const result of [resolveApplicationProfile([profile], 'other', fingerprint, 'v1'), resolveApplicationProfile([profile], 'model', fingerprint, 'v2'),
    resolveApplicationProfile([profile], 'model', createContextFingerprint('different', tools), 'v1'), resolveApplicationProfile([profile, profile], 'model', fingerprint, 'v1')]) expect(result.matched).toBe(false);
});
