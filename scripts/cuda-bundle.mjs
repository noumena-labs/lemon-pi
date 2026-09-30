#!/usr/bin/env node
// Builds the CUDA bundle lemon-pi downloads when no CUDA 13 is installed, from one NVIDIA CUDA redist release:
// only the libraries the vendored bindings link, plus NVIDIA's license, each gzipped. With --bucket it uploads
// them under cuda/<redist>/<platform>/ and never replaces a published file. It writes cuda-bundle.ts for
// src/runtime/. Runs on Linux (the "Publish CUDA bundle" workflow): it extracts with tar and unzip.
//   node scripts/cuda-bundle.mjs --redist 13.0.3 --base-url https://<cdn>/cuda --out <dir> [--bucket <name>]
import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, readdir, readFile, realpath, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { createGunzip, createGzip, constants } from 'node:zlib';

const redistBase = 'https://developer.download.nvidia.com/compute/cuda/redist';
/** What each platform's binding links, by NVIDIA redist package. Windows gets the CUDA runtime from the driver. */
export const layout = {
  'win32-x64': { redist: 'windows-x86_64', packages: { libcublas: ['cublas64_13.dll', 'cublasLt64_13.dll'] } },
  'linux-x64': { redist: 'linux-x86_64', packages: { cuda_cudart: ['libcudart.so.13'], libcublas: ['libcublas.so.13', 'libcublasLt.so.13'] } },
};
const licenseName = 'NVIDIA-LICENSE.txt';
const cacheControl = 'public, max-age=31536000, immutable';

function parseArgs(argv) {
  const options = {};
  for (let index = 0; index < argv.length; index += 2) {
    const [flag, value] = [argv[index], argv[index + 1]];
    if (!['--redist', '--base-url', '--out', '--bucket'].includes(flag) || !value) throw new Error('Usage: node scripts/cuda-bundle.mjs --redist <13.x.y> --base-url <url> --out <dir> [--bucket <name>]');
    options[flag.slice(2)] = value;
  }
  if (!options.redist || !options['base-url'] || !options.out) throw new Error('--redist, --base-url and --out are required');
  if (!/^13\.\d+\.\d+$/.test(options.redist)) throw new Error(`--redist must be a CUDA 13 redist release such as 13.0.3, not ${options.redist}`);
  return options;
}

async function hashFile(file) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return { sha256: hash.digest('hex'), size: (await stat(file)).size };
}

async function fetchTo(url, file) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`GET ${url}: HTTP ${response.status}`);
  await pipeline(Readable.fromWeb(response.body), createWriteStream(file));
}

async function* walk(directory) {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) yield* walk(full); else yield full;
  }
}

/** Downloads one redist archive, checks NVIDIA's sha256, and extracts it. */
async function extractPackage(manifest, name, redistPlatform, work) {
  const archive = manifest[name]?.[redistPlatform];
  if (!archive) throw new Error(`CUDA redist ${manifest.release_label} has no ${name} for ${redistPlatform}`);
  const file = path.join(work, path.basename(archive.relative_path));
  console.log(`Downloading ${archive.relative_path} (${Math.round(Number(archive.size) / 2 ** 20)} MiB)`);
  await fetchTo(`${redistBase}/${archive.relative_path}`, file);
  const { sha256 } = await hashFile(file);
  if (sha256 !== archive.sha256) throw new Error(`${archive.relative_path} does not match NVIDIA's sha256`);
  const directory = path.join(work, `${name}-${redistPlatform}`);
  await mkdir(directory, { recursive: true });
  // Paths relative to the work folder: GNU tar reads a drive letter such as C: as a remote host.
  const [archiveName, folder] = [path.basename(file), path.basename(directory)];
  if (file.endsWith('.zip')) execFileSync('unzip', ['-q', archiveName, '-d', folder], { cwd: work, stdio: 'inherit' });
  else execFileSync('tar', ['-xf', archiveName, '-C', folder], { cwd: work, stdio: 'inherit' });
  await rm(file);
  return directory;
}

/** Gzips `source` to `target` and measures both; a symlink such as libcublas.so.13 is followed to its library. */
async function gzipMeasured(source, target) {
  const real = await realpath(source);
  const plain = await hashFile(real);
  await pipeline(createReadStream(real), createGzip({ level: constants.Z_BEST_COMPRESSION }), createWriteStream(target));
  const packed = await hashFile(target);
  return { size: plain.size, sha256: plain.sha256, gzipSize: packed.size, gzipSha256: packed.sha256 };
}

/** The sha256 and size of a gzipped file once inflated. */
async function inflatedHash(file) {
  const hash = createHash('sha256');
  let size = 0;
  await pipeline(createReadStream(file), createGunzip(), new Transform({ transform(chunk, _encoding, callback) { hash.update(chunk); size += chunk.length; callback(); } }));
  return { sha256: hash.digest('hex'), size };
}

/**
 * Uploads with If-None-Match, so a published file never changes under a lemon-pi release that pinned it. When
 * the key exists already, the published file is used instead, provided it inflates to the same library.
 */
async function upload(bucket, key, file, library, baseUrl, work) {
  const put = spawnSync('aws', ['s3api', 'put-object', '--bucket', bucket, '--key', key, '--body', file, '--content-type', 'application/gzip',
    '--cache-control', cacheControl, '--if-none-match', '*'], { encoding: 'utf8' });
  if (put.status === 0) { console.log(`Uploaded s3://${bucket}/${key}`); return library; }
  if (!/PreconditionFailed|412/.test(`${put.stderr}${put.stdout}`)) throw new Error(`Uploading ${key} failed:\n${put.stderr}`);
  const existing = path.join(work, 'published.gz');
  await fetchTo(`${baseUrl}/${key.replace(/^cuda\//, '')}`, existing);
  const inflated = await inflatedHash(existing);
  if (inflated.sha256 !== library.sha256 || inflated.size !== library.size) throw new Error(`s3://${bucket}/${key} is published with other content; publish a new redist version instead`);
  const packed = await hashFile(existing);
  await rm(existing);
  console.log(`Kept published s3://${bucket}/${key}`);
  return { ...library, gzipSize: packed.size, gzipSha256: packed.sha256 };
}

export async function buildBundle(options) {
  const out = path.resolve(options.out), work = path.join(out, 'work'), baseUrl = options['base-url'].replace(/\/+$/, '');
  await mkdir(work, { recursive: true });
  const manifestFile = path.join(work, `redistrib_${options.redist}.json`);
  await fetchTo(`${redistBase}/redistrib_${options.redist}.json`, manifestFile);
  const manifest = JSON.parse(await readFile(manifestFile, 'utf8'));
  const platforms = {};
  for (const [platform, { redist, packages }] of Object.entries(layout)) {
    const folder = path.join(out, options.redist, platform);
    await mkdir(folder, { recursive: true });
    const libraries = [];
    for (const [name, wanted] of Object.entries(packages)) {
      const extracted = await extractPackage(manifest, name, redist, work);
      const files = [];
      for await (const file of walk(extracted)) files.push(file);
      for (const library of wanted) {
        const found = files.find(file => path.basename(file) === library);
        if (!found) throw new Error(`${name} for ${redist} has no ${library}`);
        libraries.push({ name: library, ...await gzipMeasured(found, path.join(folder, `${library}.gz`)) });
      }
      // Every CUDA redist archive carries the same CUDA Toolkit EULA; ship it once, beside the libraries.
      const license = files.find(file => /^LICENSE(\.txt)?$/.test(path.basename(file)));
      if (license && !libraries.some(library => library.name === licenseName)) libraries.push({ name: licenseName, ...await gzipMeasured(license, path.join(folder, `${licenseName}.gz`)) });
      await rm(extracted, { recursive: true, force: true });
    }
    if (!libraries.some(library => library.name === licenseName)) throw new Error(`No NVIDIA license found for ${platform}`);
    if (options.bucket) {
      for (const [index, library] of libraries.entries()) {
        libraries[index] = await upload(options.bucket, `cuda/${options.redist}/${platform}/${library.name}.gz`, path.join(folder, `${library.name}.gz`), library, baseUrl, work);
      }
    }
    platforms[platform] = libraries;
  }
  await rm(work, { recursive: true, force: true });
  const source = `import type { CudaBundle } from './cuda.js';

/**
 * The CUDA libraries lemon-pi downloads when no CUDA 13 is installed. Generated by the "Publish CUDA bundle"
 * workflow (scripts/cuda-bundle.mjs), which uploads them; replace this file with its output, do not edit it.
 */
export const cudaBundle: CudaBundle = ${JSON.stringify({ version: options.redist, baseUrl, platforms }, null, 2).replace(/"(\w+)":/g, '$1:').replaceAll('"', "'")};
`;
  await writeFile(path.join(out, 'cuda-bundle.ts'), source);
  return { platforms, file: path.join(out, 'cuda-bundle.ts') };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { platforms, file } = await buildBundle(parseArgs(process.argv.slice(2)));
  for (const [platform, libraries] of Object.entries(platforms)) {
    console.log(`${platform}: ${libraries.map(library => `${library.name} ${Math.round(library.gzipSize / 2 ** 20)} MiB`).join(', ')}`);
  }
  console.log(`Wrote ${file}`);
}
