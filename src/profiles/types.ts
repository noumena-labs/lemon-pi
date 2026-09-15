export interface ContextFingerprint {
  systemPromptHash: string;
  toolSchemaHash: string;
}

export interface ApplicationProfile {
  application: 'pi';
  name: string;
  profileVersion: 1;
  model: string;
  runtimeVersion?: string;
  fingerprint: ContextFingerprint;
  capabilities?: { prebakedPrefix?: boolean; toolGrammar?: boolean; specializedKernels?: boolean };
}
