/** Compare the vendored Sipp Node path with Forge on the same CUDA UMA and chat prompt. */
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const cases = {
  short: 'List the integers from 1 to 500, separated by commas, without any other text.',
  '6k': 'The quick brown fox jumps over the lazy dog. '.repeat(600) + '\nList the integers from 1 to 500, separated by commas, without any other text.',
  '14k': 'The quick brown fox jumps over the lazy dog. '.repeat(1400) + '\nList the integers from 1 to 500, separated by commas, without any other text.',
};

function options(argv) {
  const result = { contexts: [4096, 124928], cases: ['short'], rounds: 5, warmup: 1, tokens: 256,
    forge: undefined, forgeRunner: undefined, native: undefined, reserveBytes: undefined, poolBytes: 0 };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i], value = argv[++i];
    if (!value) throw new Error(`${flag} requires a value`);
    if (flag === '--contexts') result.contexts = value.split(',').map(Number);
    else if (flag === '--cases') result.cases = value === 'all' ? Object.keys(cases) : value.split(',');
    else if (flag === '--rounds') result.rounds = Number(value);
    else if (flag === '--warmup') result.warmup = Number(value);
    else if (flag === '--tokens') result.tokens = Number(value);
    else if (flag === '--forge') result.forge = value;
    else if (flag === '--forge-runner') result.forgeRunner = value;
    else if (flag === '--native') result.native = value;
    else if (flag === '--reserve-bytes') result.reserveBytes = Number(value);
    else if (flag === '--pool-bytes') result.poolBytes = value === 'auto' ? undefined : Number(value);
    else throw new Error(`Unknown option ${flag}`);
  }
  if (Boolean(result.forge) !== Boolean(result.forgeRunner)) throw new Error('--forge and --forge-runner go together');
  if (result.contexts.some(value => !Number.isSafeInteger(value) || value < 1) ||
      result.cases.some(value => !Object.hasOwn(cases, value)) ||
      !Number.isSafeInteger(result.rounds) || result.rounds < 1 ||
      !Number.isSafeInteger(result.warmup) || result.warmup < 0 ||
      !Number.isSafeInteger(result.tokens) || result.tokens < 1 ||
      (result.reserveBytes !== undefined && (!Number.isSafeInteger(result.reserveBytes) || result.reserveBytes < 0)) ||
      (result.poolBytes !== undefined && (!Number.isSafeInteger(result.poolBytes) || result.poolBytes < 0))) throw new Error('Invalid benchmark options');
  return result;
}

async function sha256(filename) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(filename)) hash.update(chunk);
  return hash.digest('hex');
}

function execute(program, args, cwd) {
  return new Promise((resolve, reject) => {
    const child = spawn(program, args, { cwd, windowsHide: true });
    let stdout = '', stderr = '';
    child.stdout.setEncoding('utf8').on('data', chunk => { stdout += chunk; });
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr += chunk; });
    child.on('error', reject);
    child.on('close', code => code === 0 ? resolve({ stdout, stderr }) : reject(new Error(`${program} exited ${code}: ${stderr}`)));
  });
}

async function measure(client, endpoint, prompt, tokens, emitTokens) {
  const started = performance.now();
  const run = client.chat([{ role: 'user', content: prompt }], { endpoint, maxTokens: tokens, temperature: 0, emitTokens });
  let firstMs, batches = 0;
  if (emitTokens) for await (const batch of run.tokens) {
    if (firstMs === undefined && batch.text) firstMs = performance.now() - started;
    batches++;
  }
  const response = await run.response;
  const wallMs = performance.now() - started;
  const outputTokens = response.usage?.outputTokens;
  if (outputTokens !== tokens || response.finishReason !== 'length') throw new Error(`Expected ${tokens} generated tokens and length finish, got ${outputTokens} and ${response.finishReason}`);
  const output = JSON.stringify({ text: response.text, thinking: response.thinking, toolCalls: response.toolCalls });
  return { outputTokens, finishReason: response.finishReason, outputHash: createHash('sha256').update(output).digest('hex'),
    outputText: response.thinking + response.text,
    textBytes: Buffer.byteLength(response.text), thinkingBytes: Buffer.byteLength(response.thinking),
    wallMs, firstMs, wallAfterFirstTokPerSecond: firstMs === undefined ? undefined : outputTokens * 1000 / (wallMs - firstMs),
    batches, native: response.localStats && { ttftMs: response.localStats.ttftMs, e2eMs: response.localStats.e2eMs,
      decodeTokensPerSecond: response.localStats.decodeTokensPerSecond, decodeWindows: response.localStats.decodeWindows,
      cacheHits: response.localStats.cacheHits, inputTokens: response.localStats.inputTokens } };
}

function summary(rounds) {
  const mean = values => values.reduce((total, value) => total + value, 0) / values.length;
  return { wallTokPerSecond: mean(rounds.map(round => round.outputTokens * 1000 / round.wallMs)),
    wallAfterFirstTokPerSecond: rounds[0].firstMs === undefined ? undefined : mean(rounds.map(round => round.wallAfterFirstTokPerSecond)),
    nativeDecodeTokensPerSecond: mean(rounds.map(round => round.native?.decodeTokensPerSecond ?? 0)),
    outputTokens: rounds[0].outputTokens, outputHashesStable: rounds.every(round => round.outputHash === rounds[0].outputHash) };
}

async function main() {
  const opts = options(process.argv.slice(2));
  const config = JSON.parse(await readFile(path.join(root, '.pi-warp/agent/extensions/warp.json'), 'utf8')).models[0];
  if (!config?.artifactPath) throw new Error('No configured UMA in .pi-warp/agent/extensions/warp.json');
  const artifactPath = path.resolve(config.artifactPath);
  const binary = opts.native ? path.resolve(opts.native) : path.join(root, 'vendor/sipp/sipp-server-win32-x64-msvc/native/sipp_node_cuda.win32-x64-msvc.node');
  const forgeRunner = opts.forgeRunner ? path.resolve(opts.forgeRunner) : undefined;
  const promptDir = path.join(root, '.pi-warp/bench-prompts');
  await mkdir(promptDir, { recursive: true });
  const prompts = new Map();
  for (const name of opts.cases) {
    const filename = path.join(promptDir, `${name}.txt`);
    await writeFile(filename, cases[name]);
    prompts.set(name, filename);
  }
  console.log(JSON.stringify({ stage: 'provenance', artifactPath, artifactIdentity: config.artifactIdentity,
    artifactBytes: (await stat(artifactPath)).size, nativeBinary: binary, binarySha256: await sha256(binary),
    forgeBinarySha256: opts.forge ? await sha256(opts.forge) : undefined,
    forgeRunnerSha256: forgeRunner ? await sha256(forgeRunner) : undefined, contexts: opts.contexts,
    tokens: opts.tokens, warmup: opts.warmup, rounds: opts.rounds,
    reserveBytes: opts.reserveBytes, poolBytes: opts.poolBytes }));
  process.env.SIPP_NODE_BACKEND = 'cuda';
  if (opts.native) process.env.NAPI_RS_NATIVE_LIBRARY_PATH = binary;
  else delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
  const imported = await import('@sipphq/sipp-server');
  const sipp = 'default' in imported ? imported.default : imported;
  if (sipp.getActiveBackend() !== 'cuda') throw new Error('Sipp did not load CUDA');
  const client = new sipp.SippClient({ storageRoot: path.join(root, '.pi-warp/bench-store') });
  const registrationStart = performance.now();
  console.log(JSON.stringify({ stage: 'registration-start' }));
  const model = await client.models.add([artifactPath]);
  console.log(JSON.stringify({ stage: 'registration', ms: performance.now() - registrationStart }));
  const forgeJobs = [];
  const expectedOutputs = new Map();
  for (const context of opts.contexts) {
    const id = `pi-warp-bench-${context}`;
    const loadStart = performance.now();
    const endpoint = await client.add(id, sipp.Endpoint.local(model, { runtime: {
      context: { n_ctx: context },
      ...(opts.reserveBytes === undefined ? {} : { residency: { gpu_memory_safety_margin_bytes: opts.reserveBytes } }),
      ...(opts.poolBytes === undefined ? {} : { engines: { warp: { kv_cache_bytes: opts.poolBytes } } }),
    } }));
    console.log(JSON.stringify({ stage: 'load', context, ms: performance.now() - loadStart }));
    try {
      for (const name of opts.cases) {
        const promptFile = prompts.get(name), prompt = cases[name];
        const budget = await client.prepareChat([{ role: 'user', content: prompt }], { endpoint, maxTokens: opts.tokens });
        if (!budget.fits) {
          console.log(JSON.stringify({ stage: 'skipped', case: name, context, reason: 'prompt and output do not fit', promptTokens: budget.inputTokens }));
          continue;
        }
        let referenceHash;
        for (const emitTokens of [false, true]) {
          const rounds = [];
          for (let n = 0; n < opts.warmup + opts.rounds; n++) {
            const measured = await measure(client, endpoint, prompt, opts.tokens, emitTokens);
            if (n >= opts.warmup) rounds.push(measured);
          }
          const aggregate = summary(rounds);
          if (!aggregate.outputHashesStable) throw new Error(`Outputs varied in ${name}, context ${context}, stream ${emitTokens}`);
          if (referenceHash !== undefined && rounds[0].outputHash !== referenceHash) throw new Error(`Streaming changed the output in ${name}, context ${context}`);
          referenceHash = rounds[0].outputHash;
          const prior = expectedOutputs.get(name);
          if (prior !== undefined && prior !== rounds[0].outputText) throw new Error(`Context size changed the output in ${name}, context ${context}`);
          expectedOutputs.set(name, rounds[0].outputText);
          const publicRounds = rounds.map(({ outputText, ...round }) => round);
          console.log(JSON.stringify({ stage: 'node', case: name, context, emitTokens, promptTokens: budget.inputTokens,
            ...aggregate, rounds: publicRounds }));
        }
        const args = ['bench', 'inference', '--target', 'cuda', '--no-build', '--prompt', `@${promptFile}`,
          '--stop', 'respect', '-n', String(opts.tokens), '--rounds', String(opts.rounds), '--warmup', String(opts.warmup),
          '--backend-arg', `--context ${context}`, '--json'];
        forgeJobs.push({ name, context, promptTokens: budget.inputTokens, args });
      }
    } finally { await client.remove(id); }
  }
  for (const { name, context, promptTokens, args } of forgeJobs) {
    if (opts.forge) {
      const forge = await execute(opts.forge, args, path.dirname(artifactPath));
      const report = JSON.parse(forge.stdout.trim());
      if (report.generated_tokens !== opts.tokens) throw new Error(`Forge generated ${report.generated_tokens}, expected ${opts.tokens}`);
      if (report.prompt_tokens !== promptTokens) throw new Error(`Forge used ${report.prompt_tokens} prompt tokens; Node used ${promptTokens} in ${name}, context ${context}`);
      console.log(JSON.stringify({ stage: 'forge', case: name, context, report }));
      const run = JSON.parse((await execute(forgeRunner, ['run', '--artifact', artifactPath,
        '--prompt-file', prompts.get(name), '--max-new-tokens', String(opts.tokens), '--context', String(context)], path.dirname(artifactPath))).stdout.trim());
      if (run.prompt_ids?.length !== promptTokens || run.generated_ids?.length !== opts.tokens) throw new Error(`Forge run token counts differ in ${name}, context ${context}`);
      if (run.text !== expectedOutputs.get(name)) throw new Error(`Forge text differs from Node in ${name}, context ${context}: Forge ${Buffer.byteLength(run.text)} bytes, Node ${Buffer.byteLength(expectedOutputs.get(name))} bytes`);
      console.log(JSON.stringify({ stage: 'forge-text', case: name, context, promptTokens, outputTokens: run.generated_ids.length,
        outputSha256: createHash('sha256').update(run.text).digest('hex'), matchesNode: true }));
    } else console.log(JSON.stringify({ stage: 'forge-command', case: name, context, cwd: path.dirname(artifactPath), executable: 'forge', args }));
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
