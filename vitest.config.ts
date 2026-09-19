import { defineConfig } from "vitest/config";

export default defineConfig({
  // These suites build the package, import Pi and spawn it; a cold disk makes each of those slow, not wrong.
  test: { include: ["tests/**/*.{test,spec}.{ts,mjs,js}"], testTimeout: 60000, hookTimeout: 120000 },
});
