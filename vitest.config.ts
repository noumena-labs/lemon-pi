import { tmpdir } from "node:os";
import path from "node:path";
import { defineConfig } from "vitest/config";

export default defineConfig({
  // These suites build the package, import Pi and spawn it; a cold disk makes each of those slow, not wrong.
  test: { include: ["tests/**/*.{test,spec}.{ts,mjs,js}"], testTimeout: 60000, hookTimeout: 120000,
    // Tests never touch the developer's shared Sipp directory or downloaded models.
    env: { SIPP_HOME: path.join(tmpdir(), "pi-warp-test-sipp"), SIPP_MODELS_DIR: "" } },
});
