import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { writeUmaFixture } from './uma-fixture.js';

it('loads the source extension in stock Pi and lists the configured model offline', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-load-'));
  try {
    const config = path.join(dir, 'extensions', 'warp.json');
    await mkdir(path.dirname(config));
    await writeUmaFixture(path.join(dir, 'fixture.uma'));
    // Fixture limits verify registration, not Qwen model metadata or inference.
    await writeFile(config, JSON.stringify({ version: 2, models: [{ artifactPath: path.join(dir, 'fixture.uma'), backend: 'cuda', contextWindow: 4096, maxTokens: 256 }] }));
    const { stdout, stderr } = await promisify(execFile)(process.execPath, [
      path.resolve('node_modules/@earendil-works/pi-coding-agent/dist/cli.js'), '--offline', '--no-extensions',
      '--no-skills', '--no-context-files', '-e', path.resolve('extensions/warp.ts'), '--list-models', 'warp',
    ], { cwd: dir, env: { ...process.env, PI_CODING_AGENT_DIR: dir, PI_TELEMETRY: '0' }, timeout: 50000 });
    expect(stderr).not.toContain('Failed');
    expect(stdout).toContain('warp');
    expect(stdout).toContain('fixture-family');
    expect(stdout).not.toContain('registration-fixture');
  } finally { await rm(dir, { recursive: true, force: true }); }
});
