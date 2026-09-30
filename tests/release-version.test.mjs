import { expect, it } from 'vitest';
import { nextVersion } from '../scripts/release-version.mjs';

it('bumps the highest published release, unless package.json names a higher one', () => {
  expect(nextVersion('0.1.0', ['0.1.0'], 'patch')).toBe('0.1.1');
  expect(nextVersion('0.1.0', ['0.1.0', '0.1.3', '0.1.2'], 'patch')).toBe('0.1.4');
  expect(nextVersion('0.1.0', ['0.1.3'], 'minor')).toBe('0.2.0');
  expect(nextVersion('0.1.0', ['0.1.3'], 'major')).toBe('1.0.0');
  // Prereleases do not count; package.json above everything published is a deliberate jump.
  expect(nextVersion('0.1.0', ['0.1.3', '0.2.0-beta.1'], 'patch')).toBe('0.1.4');
  expect(nextVersion('0.5.0', ['0.1.3'], 'patch')).toBe('0.5.0');
  // Never published: package.json's version as it is.
  expect(nextVersion('0.1.0', [], 'patch')).toBe('0.1.0');
  expect(() => nextVersion('0.1.0', [], 'huge')).toThrow('patch, minor or major');
});
