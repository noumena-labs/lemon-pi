import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it, vi } from 'vitest';
import { setupChoices } from '../scripts/setup-prompts.mjs';
import { paths, writeJson, readJson } from '../scripts/environment.mjs';
import { parseArgs } from '../scripts/development.mjs';

async function fixture(action) {
  const dir = await mkdtemp(path.join(tmpdir(), 'pi-warp-prompts-'));
  const location = paths(dir);
  await writeJson(location.development, { descriptor: location.descriptor });
  await writeJson(location.descriptor, { artifactPath: 'old model.uma', contextWindow: 4096 });
  const log = vi.spyOn(console, 'log').mockImplementation(() => {});
  try { await action(location, log); }
  finally {
    log.mockRestore();
    if (path.dirname(dir) !== path.resolve(tmpdir()) || !path.basename(dir).startsWith('pi-warp-prompts-')) throw Error('Unsafe cleanup');
    await rm(dir, { recursive: true, force: true });
  }
}
function answers(...values) { return vi.fn(async () => { if (!values.length) throw Error('Unexpected prompt'); return values.shift(); }); }

it('asks about Sipp and shows current UMA while preserving both on No', async () => fixture(async (location, log) => {
  const ask = answers('no', 'no'), importer = vi.fn();
  expect(await setupChoices(location, {}, ask, importer)).toEqual({});
  expect(ask.mock.calls[0][0]).toContain('.build');
  expect(ask.mock.calls[1][0]).toContain('Replace');
  expect(log).toHaveBeenCalledWith(`Current UMA: ${path.join(location.state, 'old model.uma')}`);
  expect(importer).not.toHaveBeenCalled();
  expect(await readJson(location.descriptor)).toEqual({ artifactPath: 'old model.uma', contextWindow: 4096 });
}));

it('imports staged packages and selects a replacement UMA without mutating its descriptor yet', async () => fixture(async location => {
  const importer = vi.fn(), ask = answers('yes', 'y', '"new model.uma"');
  expect(await setupChoices(location, {}, ask, importer)).toEqual({ artifact: path.resolve('new model.uma') });
  expect(importer).toHaveBeenCalledWith({ stage: false });
  expect((await readJson(location.descriptor)).artifactPath).toBe('old model.uma');
}));

it('defaults to keeping existing files, reprompts invalid answers, and supports explicit automation', async () => fixture(async location => {
  const importer = vi.fn(), ask = answers('maybe', '', '');
  expect(await setupChoices(location, {}, ask, importer)).toEqual({});
  expect(ask).toHaveBeenCalledTimes(3);
  expect(await setupChoices(location, {}, undefined, importer)).toEqual({});
  expect(importer).not.toHaveBeenCalled();
  const options = parseArgs(['setup', '--update-sipp', '--artifact', 'new.uma']);
  expect(await setupChoices(location, options, undefined, importer)).toEqual(options);
  expect(importer).toHaveBeenCalledOnce();
}));

it('explicit artifact skips replacement questions, and failed import stops setup', async () => fixture(async location => {
  const ask = answers('n'), importer = vi.fn();
  expect(await setupChoices(location, { artifact: 'explicit.uma' }, ask, importer)).toEqual({ artifact: 'explicit.uma' });
  expect(ask).toHaveBeenCalledTimes(1);
  importer.mockRejectedValue(new Error('Incomplete staged CUDA package'));
  await expect(setupChoices(location, {}, answers('y'), importer)).rejects.toThrow('Incomplete');
  expect((await readJson(location.descriptor)).artifactPath).toBe('old model.uma');
}));
