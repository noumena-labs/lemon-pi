import type { ApplicationProfile, ContextFingerprint } from './types.js';

export function resolveApplicationProfile(profiles: readonly ApplicationProfile[], model: string, fingerprint: ContextFingerprint, runtimeVersion?: string) {
  const matches = profiles.filter(profile => profile.application === 'pi' && profile.profileVersion === 1 && profile.model === model
    && (!profile.runtimeVersion || profile.runtimeVersion === runtimeVersion)
    && profile.fingerprint.systemPromptHash === fingerprint.systemPromptHash
    && profile.fingerprint.toolSchemaHash === fingerprint.toolSchemaHash);
  const profile = matches.length === 1 ? matches[0] : undefined;
  return { profile, matched: profile !== undefined, mode: 'generic' as const, specialized: false as const };
}
