import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * A small window's model cannot see the page it wrote, and a page that parses can still fail the moment it runs: a
 * 388-line game finished with no stub left drew nothing, because no part declared the canvas the others drew on, and
 * its first level indexed a font that had no such letter. Reading the file again found neither in eight turns. So
 * once an HTML page has no stub left, Warp runs its inline scripts against a stand-in browser, in a process of their
 * own (scripts/page-run.mjs), and reports the first error they throw (docs/CONTEXT_RECOVERY.md, "Small windows").
 * The next run finished a game that threw nothing and still showed no bricks, drawn with a width no part had set: a
 * canvas skips a call given NaN without a word. So the first such call is reported too, and so is a page whose
 * screen is the same whether or not its keys and pointer are used. A later page threw nothing because nothing in it
 * ran: it defined its loop and never started it, and was reported as running without errors. So a loop never
 * started and a canvas never drawn on are reported as well. That process runs under Node's permission model
 * with leave to read the runner and nothing else, and without Pi's environment: the page is code a model wrote, and
 * it gets no files, processes or keys.
 */

/** How long a page may take to run before it is given up on. */
const runMs = 5000;
/** Results kept, by page text: a check, a file view and the completion gate ask about the same text. */
const kept = 8;
const results = new Map<string, PageRun>();

/** How a page ran: nothing when it was not run, else what was wrong with it, one phrase each. */
export type PageRun = { problems: string[] } | undefined;

/** The runner beside this package's sources, when Pi runs on a Node that can start it. */
const runner = (() => {
  if (!/^node(?:\.exe)?$/i.test(path.basename(process.execPath))) return undefined;
  let directory = path.dirname(fileURLToPath(import.meta.url));
  for (let up = 0; up < 4; up++) {
    const file = path.join(directory, 'scripts', 'page-run.mjs');
    if (existsSync(file)) return file;
    directory = path.dirname(directory);
  }
  return undefined;
})();

/** What one run of the page printed (scripts/page-run.mjs). */
interface Found {
  skipped?: boolean; when?: string; message?: string; line?: number; fn?: string;
  flaw?: { what: string; line?: number; fn?: string };
  drawn: number; listens: boolean; steers: boolean; idle: boolean; blank: boolean;
}

/** One run of the page with all its input, only the input that starts a game, or none. */
function run(text: string, inputs: 'all' | 'start' | 'none'): Found {
  const env = Object.fromEntries(['SystemRoot', 'PATH', 'Path', 'TEMP', 'TMP'].flatMap(name => process.env[name] ? [[name, process.env[name]]] : []));
  const child = spawnSync(process.execPath, ['--permission', `--allow-fs-read=${runner}`, runner!, inputs], { input: text, encoding: 'utf8', timeout: runMs, windowsHide: true, env });
  return JSON.parse(child.stdout) as Found;
}

const at = (place: { line?: number; fn?: string }) => place.line ? ` at line ${place.line}${place.fn ? ` in ${place.fn}` : ''}` : '';

/**
 * Runs the inline scripts of an HTML page's text. Undefined when they could not be run here. A page that throws
 * nothing, starts its loop and draws soundly is run twice more with less input: one whose screen is the same without the keys and
 * the pointer has controls that do nothing, which reading it does not show either.
 */
export function runPage(text: string): PageRun {
  if (!runner) return undefined;
  if (results.has(text)) return results.get(text);
  let result: PageRun;
  try {
    const all = run(text, 'all');
    if (all.skipped) result = undefined;
    else if (all.message) result = { problems: [`fails when run (${all.when}): ${all.message}${at(all)}`] };
    else if (all.flaw) result = { problems: [`when run${at(all.flaw)}: ${all.flaw.what}`] };
    else if (all.idle) result = { problems: ['when run, nothing calls requestAnimationFrame: the loop that asks for it is never started'] };
    else if (all.blank) result = { problems: ['when run, nothing is drawn on the canvas'] };
    else if (all.listens && run(text, 'none').drawn === all.drawn) result = { problems: ['when run, nothing on screen changes for keys (space, enter, arrows, WASD), the mouse or a touch'] };
    else if (all.steers && run(text, 'start').drawn === all.drawn) result = { problems: ['when run, nothing on screen changes for the arrow keys, WASD, or moving the mouse or a touch'] };
    else result = { problems: [] };
  } catch { result = undefined; }
  results.set(text, result);
  for (const oldest of results.keys()) { if (results.size <= kept) break; results.delete(oldest); }
  return result;
}
