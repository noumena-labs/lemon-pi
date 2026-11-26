import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import vm from 'node:vm';
import { runPage } from './page-run.js';

/**
 * What a JavaScript file on disk holds, read lexically: its top-level variables with their values, the keys of its
 * objects and of the objects it builds, its functions with their parameters, the stubs still to fill, and the
 * problems a file written in parts tends to have. Small windows write a file in parts that cannot see each other, so
 * Warp states these facts to the model instead of trusting its memory of earlier parts (file-check.ts, file-view.ts).
 * JavaScript only: `.js`, `.mjs`, `.cjs`, and the inline scripts of `.html`. An HTML page with no stub left is also
 * run (page-run.ts): what it throws is a fact no reading of it shows.
 */
export interface FileFacts {
  lines: number;
  /** The first syntax error, with its file line; undefined when the scripts compile. */
  syntax?: string;
  /** Whether Warp ran the page: an HTML page that compiles and has no stub left. */
  ran: boolean;
  /** What running the page found: what it threw first, or a drawing call given NaN, or controls that change nothing. */
  runtime: string[];
  /** Top-level variables that hold a value rather than an object or a function. */
  variables: { name: string; value: string; line: number }[];
  /**
   * Top-level variables that hold an object literal, with its keys: `paddle{x,w}` for a nested object, `balls[]` for an
   * array, `mode='menu'|'play'` for a field only ever set to those strings, and `slowT (added at line 190)` for a field
   * first set outside the literal.
   */
  objects: { name: string; keys: string[]; line: number }[];
  /** Objects the code builds and stores: `S.bricks.push({…})`, `S.paddle = {…}`, `const b = {…}` inside a function. */
  shapes: { target: string; keys: string[]; line: number }[];
  /** Top-level functions with their parameters. */
  functions: { name: string; params: string; line: number }[];
  /**
   * What is still to fill, with its exact lines on disk: a function or any other block whose body is only a comment
   * naming STUB, such as a listener's, and a comment naming STUB that stands among code.
   */
  stubs: { name: string; line: number; text: string }[];
  /** Calls to functions nothing declares. */
  undeclared: string[];
  /** Top-level functions defined more than once. */
  duplicates: string[];
  /** Properties read but never set anywhere in the file, nor built into JavaScript or the browser, with their first line. */
  unset: { name: string; line: number }[];
  /**
   * Properties read on the objects of a collection that those objects lack, with the first line that reads each:
   * `bk.w` where every `S.bricks.push({…})` leaves `w` out, or only the one at line `built`.
   */
  lacking: { collection: string; name: string; line: number; built?: number }[];
  /** String values a state variable or field is compared with but never set to, and what it is set to. */
  mismatched: { path: string; values: { value: string; line: number }[]; set: string[] }[];
  /** Event types given a listener more than once, with their lines. */
  listeners: { type: string; lines: number[] }[];
  /** Every event the file listens for, in its order: `addEventListener('keydown', …)` and `canvas.onclick = …`. */
  listens: { type: string; line: number }[];
  /** Top-level variables and functions nothing uses. */
  unused: string[];
}

/** Words followed by `(` that are not calls. */
const keywords = new Set(['if', 'for', 'while', 'switch', 'catch', 'function', 'return', 'typeof', 'void', 'await', 'yield',
  'super', 'import', 'in', 'of', 'delete', 'throw', 'case', 'else', 'new', 'do', 'with']);
/** Browser functions a page may call that Node's `globalThis` lacks. */
const browserFunctions = new Set(['requestAnimationFrame', 'cancelAnimationFrame', 'requestIdleCallback', 'cancelIdleCallback', 'alert',
  'confirm', 'prompt', 'Image', 'Audio', 'AudioContext', 'webkitAudioContext', 'OfflineAudioContext', 'OffscreenCanvas', 'Path2D',
  'getComputedStyle', 'matchMedia', 'DOMParser', 'ResizeObserver', 'IntersectionObserver', 'MutationObserver', 'Worker', 'FileReader',
  'FontFace', 'Option', 'XMLHttpRequest', 'scrollTo', 'open', 'close', 'print', 'focus', 'blur', 'addEventListener', 'removeEventListener',
  'dispatchEvent', 'require']);
/** Objects whose properties are the platform's, not the file's. */
const platformObjects = new Set(['Math', 'JSON', 'Object', 'Array', 'Number', 'String', 'Date', 'Promise', 'Symbol', 'Reflect', 'console',
  'document', 'window', 'globalThis', 'navigator', 'performance', 'location', 'history', 'screen', 'localStorage', 'sessionStorage',
  'crypto', 'Intl', 'process', 'module', 'require', 'self']);
/** Browser properties Node lacks: DOM, events, canvas 2D, WebAudio and media. */
const browserProperties = `body head documentElement getElementById querySelector querySelectorAll createElement appendChild removeChild
  append prepend remove replaceWith classList add toggle contains style width height innerWidth innerHeight outerWidth outerHeight
  devicePixelRatio getContext getBoundingClientRect left top right bottom x y clientX clientY offsetX offsetY pageX pageY screenX screenY
  movementX movementY button buttons key code keyCode which repeat shiftKey ctrlKey altKey metaKey touches changedTouches targetTouches
  identifier preventDefault stopPropagation stopImmediatePropagation target currentTarget type deltaX deltaY deltaMode detail
  textContent innerHTML outerHTML innerText value checked disabled dataset hidden display opacity transform cursor src onload onerror
  onclick focus blur requestFullscreen exitFullscreen fullscreenElement hasFocus visibilityState now timeStamp setAttribute getAttribute
  removeAttribute addEventListener removeEventListener offsetWidth offsetHeight clientWidth clientHeight scrollTop scrollLeft scrollWidth
  scrollHeight title href localStorage getItem setItem removeItem matches pointerId pressure isPrimary pointerType setPointerCapture
  releasePointerCapture requestPointerLock exitPointerLock parentNode parentElement children firstChild lastChild nextSibling
  className id tagName nodeName fillStyle strokeStyle lineWidth lineCap lineJoin miterLimit font textAlign textBaseline globalAlpha
  globalCompositeOperation shadowBlur shadowColor shadowOffsetX shadowOffsetY imageSmoothingEnabled filter fillRect strokeRect clearRect
  beginPath closePath moveTo lineTo arc arcTo ellipse rect roundRect quadraticCurveTo bezierCurveTo fill stroke clip fillText strokeText
  measureText actualBoundingBoxAscent actualBoundingBoxDescent save restore translate rotate scale setTransform resetTransform getTransform
  drawImage createLinearGradient createRadialGradient createConicGradient createPattern addColorStop getImageData putImageData
  createImageData data setLineDash getLineDash lineDashOffset isPointInPath canvas letterSpacing currentTime destination sampleRate state
  resume suspend createOscillator createGain createBiquadFilter createBuffer createBufferSource createDynamicsCompressor createStereoPanner
  createDelay createConvolver createAnalyser createWaveShaper createPeriodicWave frequency detune gain Q pan delayTime buffer loop
  loopStart loopEnd playbackRate getChannelData numberOfChannels duration connect disconnect start stop onended setValueAtTime
  linearRampToValueAtTime exponentialRampToValueAtTime setTargetAtTime setValueCurveAtTime cancelScheduledValues curve threshold knee
  ratio attack release frequencyBinCount getByteFrequencyData getByteTimeDomainData fftSize play pause volume muted paused ended
  naturalWidth naturalHeight complete env argv exports vibrate getGamepads axes buttons pressed`.split(/\s+/);

/** Property names built into JavaScript, plus the browser's. */
const builtinProperties = (() => {
  const names = new Set(browserProperties);
  const typed = Object.getPrototypeOf(Float32Array.prototype);
  for (const owner of [globalThis, Math, JSON, Number, Object, Array, String, Date, Promise, Symbol, Reflect, Map, Set, RegExp, Error,
    Function.prototype, Object.prototype, Array.prototype, String.prototype, Number.prototype, Date.prototype, Map.prototype, Set.prototype,
    WeakMap.prototype, Promise.prototype, RegExp.prototype, Error.prototype, typed, ArrayBuffer.prototype, console, performance])
    for (const name of Object.getOwnPropertyNames(owner)) names.add(name);
  return names;
})();

const identifier = /[A-Za-z_$][\w$]*/g;
const names = (text: string) => text.match(identifier) ?? [];
const collapse = (text: string) => text.replace(/\s+/g, ' ').trim();
const capped = (text: string, chars: number) => text.length > chars ? `${text.slice(0, chars - 1)}…` : text;
/** Characters of the values a state field holds that an object's keys show; a longer list is left out. */
const stateChars = 60;

/** The code with comments, string and template text, and regex literals blanked, so only code is scanned. */
export function codeOnly(source: string): string {
  const out = source.split('');
  const blank = (from: number, to: number) => { for (let at = from; at < to; at++) if (out[at] !== '\n') out[at] = ' '; };
  const templates: number[] = [];
  let at = 0, previous = '';
  while (at < source.length) {
    const char = source[at]!, next = source[at + 1];
    if (templates.length && char === '}' && templates.at(-1) === 0) { templates.pop(); at = template(at + 1); continue; }
    if (templates.length && char === '{') templates[templates.length - 1]!++;
    if (templates.length && char === '}') templates[templates.length - 1]!--;
    if (char === '/' && next === '/') { const end = source.indexOf('\n', at); blank(at, end < 0 ? source.length : end); at = end < 0 ? source.length : end; continue; }
    if (char === '/' && next === '*') { const end = source.indexOf('*/', at + 2); const stop = end < 0 ? source.length : end + 2; blank(at, stop); at = stop; continue; }
    if (char === '"' || char === "'") { const stop = closing(at, char); blank(at + 1, stop - 1); at = stop; previous = 'x'; continue; }
    if (char === '`') { at = template(at + 1); previous = 'x'; continue; }
    // A slash after an operator or at the start of an expression opens a regex literal.
    if (char === '/' && (!previous || '(,=:[!&|?{};+-*%<>~^'.includes(previous))) { const stop = closing(at, '/'); blank(at + 1, stop - 1); at = stop; previous = 'x'; continue; }
    if (!/\s/.test(char)) previous = char;
    at++;
  }
  return out.join('');

  function closing(start: number, quote: string): number {
    let at = start + 1;
    while (at < source.length && source[at] !== quote && source[at] !== '\n') at += source[at] === '\\' ? 2 : 1;
    return Math.min(source.length, at + 1);
  }
  /** Blanks template text from `start` up to its end or its next `${`, which resumes scanning code. */
  function template(start: number): number {
    let at = start;
    while (at < source.length && source[at] !== '`' && !(source[at] === '$' && source[at + 1] === '{')) at += source[at] === '\\' ? 2 : 1;
    blank(start, at);
    if (source[at] === '$') { templates.push(0); return at + 2; }
    return at + 1;
  }
}

/** The index just past the bracket that closes the one at `open`. */
function pastClose(code: string, open: number): number {
  const opener = code[open]!, closer = ({ '(': ')', '[': ']', '{': '}' } as Record<string, string>)[opener]!;
  let depth = 0;
  for (let at = open; at < code.length; at++) {
    if (code[at] === opener) depth++;
    else if (code[at] === closer && --depth === 0) return at + 1;
  }
  return code.length;
}

/** The scripts of a file with the line each starts on, or nothing for a file Warp does not check. */
export function scripts(file: string, text: string): { code: string; line: number }[] | undefined {
  if (/\.(?:m|c)?js$/i.test(file)) return [{ code: text, line: 1 }];
  if (!/\.html?$/i.test(file)) return undefined;
  return [...text.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)].filter(match => !/\bsrc\s*=/.test(match[1]!))
    .map(match => ({ code: match[2]!, line: text.slice(0, match.index! + match[0].indexOf('>') + 1).split('\n').length }));
}

export const checkable = (file: string) => scripts(file, '') !== undefined;

/** The first syntax error among the scripts, as a file line and message. Modules are not compiled here. */
/** Where `source` declares `name` with `const`, `let`, `var`, `function` or `class`, in its order. */
function declarations(source: string, name: string): number[] {
  const code = codeOnly(source), found: number[] = [];
  for (const match of code.matchAll(/\b(?:const|let|var)\s+(?=[A-Za-z_$])/g))
    if (declarators(code, match.index + match[0].length).some(entry => entry.name === name)) found.push(match.index);
  for (const match of code.matchAll(/\b(?:function\s*\*?|class)\s*([A-Za-z_$][\w$]*)/g)) if (match[1] === name) found.push(match.index);
  return found.sort((a, b) => a - b);
}

function syntaxError(parts: readonly { code: string; line: number }[]): string | undefined {
  for (const { code, line } of parts) {
    if (/^\s*(?:import|export)\b/m.test(code)) continue;
    try { new vm.Script(code); } catch (error) {
      const at = /:(\d+)\s*$/m.exec(String((error as Error).stack).split('\n')[0] ?? ''), where = at ? line + Number(at[1]) - 1 : undefined;
      // Node names the second declaration's line. A model with ten lines in view took two turns to find the first.
      const twice = /^Identifier '([^']+)' has already been declared$/.exec((error as Error).message)?.[1];
      const first = twice ? declarations(code, twice).map(index => line + code.slice(0, index).split('\n').length - 1).find(found => found !== where) : undefined;
      return `syntax error${where ? ` at line ${where}` : ''}: ${(error as Error).message}${first ? ` (first declared at line ${first})` : ''}`;
    }
  }
  return undefined;
}

/**
 * The keys of the object literal opening at `open`: `name`, `name{a,b}` for a nested object literal, `name[]` for an
 * array. Spreads, computed and quoted keys are skipped.
 */
function literalKeys(code: string, open: number, nested = true): string[] {
  const keys: string[] = [], close = pastClose(code, open) - 1;
  let at = open + 1;
  while (at < close) {
    const key = /^\s*(?:(?:async|get|set|static)\s+(?=[A-Za-z_$]))?\*?\s*([A-Za-z_$][\w$]*)\s*([:,}(]|$)/.exec(code.slice(at, close + 1));
    if (key) {
      const after = at + key[0].length - 1;
      if (key[2] === ':') {
        const value = after + 1 + (/^\s*/.exec(code.slice(after + 1))?.[0].length ?? 0);
        keys.push(code[value] === '{' && nested ? `${key[1]}{${literalKeys(code, value, false).join(',')}}` : code[value] === '[' ? `${key[1]}[]` : key[1]!);
      } else keys.push(key[1]!);
      at = after;
    }
    // On to the comma that ends this entry.
    let depth = 0;
    for (; at < close; at++) {
      const char = code[at]!;
      if ('([{'.includes(char)) depth++;
      else if (')]}'.includes(char)) depth--;
      else if (char === ',' && depth === 0) { at++; break; }
    }
  }
  return keys;
}

/** The declarators of the `const`/`let`/`var` statement whose names start at `start`, split at top-level commas. */
function declarators(code: string, start: number): { name?: string; init?: number; end: number }[] {
  const found: { name?: string; init?: number; end: number }[] = [];
  let depth = 0, from = start, at = start;
  const finish = (end: number) => {
    const text = code.slice(from, end), match = /^\s*([A-Za-z_$][\w$]*)\s*(=)?/.exec(text);
    found.push({ ...(match ? { name: match[1]! } : {}), ...(match?.[2] ? { init: from + match[0].length } : {}), end });
  };
  for (; at < code.length; at++) {
    const char = code[at]!;
    if ('([{'.includes(char)) depth++;
    else if (')]}'.includes(char)) { if (--depth < 0) break; }
    else if (depth === 0 && char === ',') { finish(at); from = at + 1; }
    else if (depth === 0 && char === ';') break;
    else if (depth === 0 && char === '\n') {
      const before = code.slice(from, at).trimEnd().at(-1) ?? '', after = code.slice(at).trimStart()[0] ?? '';
      if (before && !',=+-*/%&|^?:<>(!'.includes(before) && !',.?:+-*/%&|^=)'.includes(after)) break;
    }
  }
  finish(at);
  return found;
}

/** Facts of one script, with lines counted from `first`, the file line the script starts on. */
function scriptFacts(source: string, first: number) {
  const code = codeOnly(source);
  const lineAt = new Int32Array(code.length + 1), depthAt = new Int32Array(code.length + 1);
  for (let at = 0, line = first, depth = 0; at <= code.length; at++) {
    lineAt[at] = line; depthAt[at] = depth;
    const char = code[at];
    if (char === '\n') line++; else if (char === '{') depth++; else if (char === '}') depth--;
  }
  const variables: FileFacts['variables'] = [], objects: FileFacts['objects'] = [], shapes: FileFacts['shapes'] = [];
  const functions: FileFacts['functions'] = [], stubs: { name: string; first: number; last: number }[] = [];
  const declared = new Set<string>(), called = new Map<string, number>(), set = new Set<string>();
  const reads = new Map<string, { line: number; owner?: string }>(), listeners: { type: string; line: number }[] = [], topLevel: string[] = [];
  const add = (list: Iterable<string>) => { for (const name of list) declared.add(name); };
  const params = (open: number) => collapse(source.slice(open + 1, pastClose(code, open) - 1));
  const fn = (name: string, open: number, at: number) => {
    functions.push({ name, params: capped(params(open), 60), line: lineAt[at]! });
    const body = code.indexOf('{', pastClose(code, open));
    if (body < 0) return;
    const end = pastClose(code, body) - 1;
    if (!code.slice(body + 1, end).trim() && /\bSTUB\b/.test(source.slice(body + 1, end))) stubs.push({ name, first: lineAt[at]!, last: lineAt[end]! });
  };

  for (const match of code.matchAll(/\b(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(/g)) {
    declared.add(match[1]!);
    if (depthAt[match.index!] === 0) { fn(match[1]!, match.index! + match[0].length - 1, match.index!); topLevel.push(match[1]!); }
  }
  for (const match of code.matchAll(/\bclass\s+([A-Za-z_$][\w$]*)/g)) { declared.add(match[1]!); if (depthAt[match.index!] === 0) topLevel.push(match[1]!); }
  for (const match of code.matchAll(/\b(?:const|let|var)\s+(?=[A-Za-z_$])/g)) {
    const top = depthAt[match.index!] === 0;
    for (const { name, init, end } of declarators(code, match.index! + match[0].length)) {
      if (!name) continue;
      declared.add(name);
      if (init === undefined) { if (top) { topLevel.push(name); variables.push({ name, value: '', line: lineAt[match.index!]! }); } continue; }
      const start = init + (/^\s*/.exec(code.slice(init))?.[0].length ?? 0), line = lineAt[start]!;
      const arrow = /^(?:async\s*)?(?:function\b[^(]*(\()|(\()[^()]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)/.exec(code.slice(start, end));
      if (code[start] === '{') (top ? objects.push({ name, keys: literalKeys(code, start), line }) : shapes.push({ target: name, keys: literalKeys(code, start), line }));
      if (!top) continue;
      topLevel.push(name);
      if (arrow) {
        if (arrow[1] || arrow[2]) fn(name, start + arrow[0].indexOf('('), start);
        else functions.push({ name, params: /^(?:async\s*)?([A-Za-z_$][\w$]*)/.exec(code.slice(start))![1]!, line });
      } else if (code[start] !== '{') variables.push({ name, value: capped(collapse(source.slice(start, end)), 40), line });
    }
  }
  // Every other comment naming STUB: the empty block around it, such as a listener's body, or else its own lines. A
  // page whose four input listeners were such blocks was reported finished, and ran clean, with no input at all.
  for (const match of source.matchAll(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g)) {
    const from = match.index!, to = from + match[0].length;
    if (!/\bSTUB\b/.test(match[0]) || code.slice(from, to).trim()) continue;
    const open = code.slice(0, from).trimEnd().length - 1, close = to + /^\s*/.exec(code.slice(to))![0].length;
    const block = code[open] === '{' && code[close] === '}', start = block ? open : from;
    const first = lineAt[start]!, last = lineAt[block ? close : to]!;
    const lineStart = code.lastIndexOf('\n', start) + 1;
    // A comment after code on its line is a remark about that code, not something left to fill.
    if (stubs.some(stub => stub.first <= first && first <= stub.last) || (!block && code.slice(lineStart, from).trim())) continue;
    const type = /addEventListener\s*\(\s*['"`]([\w-]+)['"`]/.exec(source.slice(lineStart, start))?.[1];
    stubs.push({ name: type ? `${type} listener` : names(code.slice(lineStart, start)).find(name => !keywords.has(name) && !/^(?:const|let|var|async|this)$/.test(name)) ?? 'comment', first, last });
  }
  stubs.sort((a, b) => a.first - b.first);
  for (const match of code.matchAll(/\b(?:const|let|var)\s*[{[]([^}\]]*)[}\]]/g)) add(names(match[1]!).filter(name => name !== 'as'));
  for (const match of code.matchAll(/([A-Za-z_$][\w$]*)\s*=(?![=>])/g)) declared.add(match[1]!);
  for (const match of code.matchAll(/\bfunction\b[^(]*\(([^)]*)\)/g)) add(names(match[1]!));
  for (const match of code.matchAll(/\(([^()]*)\)\s*=>/g)) add(names(match[1]!));
  for (const match of code.matchAll(/([A-Za-z_$][\w$]*)\s*=>/g)) declared.add(match[1]!);
  for (const match of code.matchAll(/\bcatch\s*\(\s*([A-Za-z_$][\w$]*)/g)) declared.add(match[1]!);
  for (const match of code.matchAll(/\bimport\s+([^;]+?)\s+from\b/g)) add(names(match[1]!).filter(name => name !== 'as'));
  for (const match of code.matchAll(/(^|[^.\w$])([A-Za-z_$][\w$]*)\s*\(/g)) {
    const name = match[2]!, at = match.index! + match[1]!.length;
    if (keywords.has(name) || /\bfunction\s*\*?\s*$/.test(code.slice(Math.max(0, at - 12), at))) continue;
    const after = code.slice(pastClose(code, code.indexOf('(', at))).trimStart();
    // `name(...) {` is a method being defined, not a call.
    if (after.startsWith('{')) { declared.add(name); set.add(name); continue; }
    if (!called.has(name)) called.set(name, at);
  }

  // Objects built and stored. A collection is `built` from the literals pushed to it.
  const built: Built = new Map();
  for (const match of code.matchAll(/([A-Za-z_$][\w$.]*(?:\[[^\]\n]*\])?)\s*\.\s*(?:push|unshift)\(\s*\{/g)) {
    const open = match.index! + match[0].length - 1, keys = literalKeys(code, open), line = lineAt[match.index!]!;
    shapes.push({ target: match[1]!, keys, line });
    // A literal with a spread, or pushed beside something else, does not say what its collection holds.
    const whole = !code.slice(open, pastClose(code, open)).includes('...') && /^\s*\)/.test(code.slice(pastClose(code, open)));
    built.set(match[1]!, [...built.get(match[1]!) ?? [], { keys: whole ? new Set(keys.map(key => key.replace(/[{[].*$/, ''))) : undefined, line }]);
  }
  for (const match of code.matchAll(/(?<![\w$.])([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\]\n]*\])*)\s*(?<![=!<>+\-*/%&|^])=(?![=>])\s*\{/g)) {
    if (/\b(?:const|let|var)\s*$/.test(code.slice(Math.max(0, match.index! - 8), match.index!))) continue;
    shapes.push({ target: match[1]!, keys: literalKeys(code, match.index! + match[0].length - 1), line: lineAt[match.index!]! });
  }

  // Properties set: assigned or updated, keys of any literal or destructuring, and methods.
  for (const match of code.matchAll(/\.\s*([A-Za-z_$][\w$]*)\s*(?:(?:[+\-*/%&|^]|\*\*|<<|>>>?|&&|\|\||\?\?)?=(?!=)|\+\+|--)/g)) set.add(match[1]!);
  for (const match of code.matchAll(/(?:\+\+|--)\s*[\w$.]*\.([A-Za-z_$][\w$]*)/g)) set.add(match[1]!);
  for (const match of code.matchAll(/[{,]\s*(?:\.\.\.)?([A-Za-z_$][\w$]*)\s*(?=[:,}=])/g)) set.add(match[1]!);
  // Properties read: member access on anything but a platform object.
  for (const match of code.matchAll(/(?<=[\w$)\]]\s*\??)\.\s*([A-Za-z_$][\w$]*)/g)) {
    const owner = /([A-Za-z_$][\w$]*)\s*\??$/.exec(code.slice(Math.max(0, match.index! - 40), match.index!))?.[1];
    if (owner && platformObjects.has(owner)) continue;
    if (!reads.has(match[1]!)) reads.set(match[1]!, { line: lineAt[match.index!]!, ...(owner ? { owner } : {}) });
  }
  // Objects whose keys are set by computed name, like `keys[e.code] = true` or `S.keys[e.key] = true`, or that come
  // from a module.
  const open = new Set<string>();
  for (const match of code.matchAll(/(?<![\w$])([A-Za-z_$][\w$]*)\s*\[[^\]\n]+\]\s*(?:[+\-*/%&|^]|\?\?|&&|\|\|)?=(?!=)/g)) open.add(match[1]!);
  for (const match of code.matchAll(/\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:await\s+)?(?:require|import)\s*\(/g)) open.add(match[1]!);
  for (const match of code.matchAll(/\bimport\s+(?:\*\s+as\s+)?([A-Za-z_$][\w$]*)/g)) open.add(match[1]!);
  for (const match of code.matchAll(/\baddEventListener\s*\(\s*(['"`])/g)) {
    const quote = match.index! + match[0].length - 1, type = source.slice(quote + 1, source.indexOf(source[quote]!, quote + 1));
    listeners.push({ type, line: lineAt[match.index!]! });
  }
  const handlers = [...code.matchAll(/\.\s*on([a-z]{3,})\s*=(?![=>])/g)].map(match => ({ type: match[1]!, line: lineAt[match.index!]! }));
  const lacking = lackingProperties(code, lineAt, depthAt, built, new Set(topLevel));
  const { mismatched, held } = mismatchedStates(code, source, lineAt, depthAt, new Set(objects.map(entry => entry.name)), new Set(topLevel));
  // An object's keys say what a state field holds and which fields are added outside its literal. A model read a
  // file three times for the values of `S.mode`, and took `S.slowT`, set by one function, for a misspelling of the
  // literal's `slow`: the keys had listed neither.
  for (const object of objects) {
    const own = new Set(object.keys.map(key => /^[\w$]+/.exec(key)![0]));
    object.keys = object.keys.map(key => {
      const values = held.get(`.${key}`)?.map(value => `'${value}'`).join('|');
      return values && values.length <= stateChars ? `${key}=${values}` : key;
    });
    const added = new Map<string, number>();
    for (const match of code.matchAll(new RegExp(String.raw`(?<![\w$.])${escaped(object.name)}\s*\.\s*([A-Za-z_$][\w$]*)\s*=(?![=>])`, 'g')))
      if (!own.has(match[1]!) && !added.has(match[1]!)) added.set(match[1]!, lineAt[match.index!]!);
    object.keys.push(...[...added].map(([name, line]) => `${name} (added at line ${line})`));
  }
  return { code, variables, objects, shapes, functions, stubs, declared, called, set, reads, open, listeners, handlers, topLevel, lacking, mismatched };
}

/** The literals pushed to each collection, by its path as written: their keys, or nothing for one that does not say. */
type Built = Map<string, { keys: Set<string> | undefined; line: number }[]>;

const pathPattern = String.raw`[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*`;
const escaped = (name: string) => name.replace(/\$/g, '\\$');
/** A plain assignment follows: `= value`, not a comparison, an arrow or `+=`. */
const assigns = (after: string) => /^\s*=(?![=>])/.test(after);

/** The index just past the statement that starts at `at`: a block, or up to its `;` or the end of the block it is in. */
function statementEnd(code: string, at: number): number {
  while (at < code.length) {
    const char = code[at]!;
    if (char === ';') return at + 1;
    if (char === '}' || char === ')' || char === ']') return at;
    if ('([{'.includes(char)) {
      const close = pastClose(code, at);
      if (char === '{' && !/^\s*else\b/.test(code.slice(close))) return close;
      at = close;
    } else at++;
  }
  return code.length;
}

/** `text` split at the commas outside its brackets. */
function splitTop(text: string): string[] {
  const parts: string[] = [];
  let from = 0;
  for (let at = 0; at < text.length; at++) {
    if ('([{'.includes(text[at]!)) at = pastClose(text, at) - 1;
    else if (text[at] === ',') { parts.push(text.slice(from, at)); from = at + 1; }
  }
  return [...parts, text.slice(from)];
}

/**
 * Properties read on the objects of a collection that those objects lack. Parts of a file written apart agree on a
 * collection's name and disagree on what is in it: one run's bricks were pushed as `{x,y,hp,…}` and drawn with
 * `bk.w`, so none showed, and its extra balls were pushed without the `trail` the ball code pushed to. Only a
 * collection every part can reach is followed (a dotted path or a top-level variable), filled only with object
 * literals; an object is followed through `for…of`, the array callbacks, `C[i]` and `C.find()`, and into a function
 * every call of which passes one.
 */
function lackingProperties(code: string, lineAt: Int32Array, depthAt: Int32Array, built: Built, topLevel: ReadonlySet<string>): FileFacts['lacking'] {
  const collections = new Set([...built].filter(([path, sites]) => (path.includes('.') || topLevel.has(path)) && sites.every(site => site.keys)).map(([path]) => path));
  // Filled some other way too: with a value that is no literal, by index, by an insert, or assigned from elsewhere.
  for (const match of code.matchAll(new RegExp(String.raw`(?<![\w$.])(${pathPattern})\s*(?:\.\s*(push|unshift|splice)\s*\((?!\s*\{)|\[[^\]\n]*\]\s*=(?!=)|=(?![=>])(?!\s*\[\s*\]))`, 'g'))) {
    const path = match[1]!, end = match.index! + match[0].length;
    if (match[2] === 'splice' && splitTop(code.slice(end, pastClose(code, end - 1) - 1)).length < 3) continue;
    if (!match[2] && new RegExp(String.raw`^\s*${escaped(path)}\s*\.\s*(?:filter|slice|sort|reverse)\b`).test(code.slice(end))) continue;
    collections.delete(path);
  }
  if (!collections.size) return [];

  const ranges: { name: string; from: number; to: number; collection: string }[] = [];
  const bind = (name: string, from: number, to: number, collection: string) => { if (collections.has(collection)) ranges.push({ name, from, to, collection }); };
  const blockEnd = (at: number) => { let end = at; while (end < code.length && depthAt[end]! >= depthAt[at]!) end++; return end; };
  for (const match of code.matchAll(new RegExp(String.raw`\bfor\s*\(\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s+of\s+(${pathPattern})\s*\)`, 'g')))
    bind(match[1]!, match.index!, statementEnd(code, match.index! + match[0].length + /^\s*/.exec(code.slice(match.index! + match[0].length))![0].length), match[2]!);
  const callbacks = String.raw`forEach|filter|some|every|find|findIndex|findLast|findLastIndex|map|flatMap`;
  for (const match of code.matchAll(new RegExp(String.raw`(?<![\w$.])(${pathPattern})\s*\.\s*(?:${callbacks})\s*\(\s*(?:async\s+)?(?:function\s*\(\s*|\(\s*)?([A-Za-z_$][\w$]*)`, 'g'))) {
    const open = code.indexOf('(', match.index! + match[1]!.length);
    bind(match[2]!, open, pastClose(code, open), match[1]!);
  }
  for (const match of code.matchAll(new RegExp(String.raw`\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(${pathPattern})\s*(?:\[|\.\s*(?:find|findLast|at|pop|shift)\s*\()`, 'g'))) {
    const close = pastClose(code, match.index! + match[0].length - 1);
    if (/^[ \t]*(?:[;,\n]|$)/.test(code.slice(close))) bind(match[1]!, match.index!, blockEnd(match.index!), match[2]!);
  }
  const objectOf = (name: string, at: number) => ranges.filter(range => range.name === name && range.from <= at && at < range.to).sort((a, b) => (a.to - a.from) - (b.to - b.from))[0]?.collection;
  // Into a top-level function, when every use of its name is a call that passes an object of one collection there,
  // or hands the function to that collection's own callback. Repeated, so an object is followed through two calls.
  const fns = [...code.matchAll(/\bfunction\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*\{/g)].filter(match => depthAt[match.index!] === 0).map(match => {
    const body = match.index! + match[0].length - 1;
    return { name: match[1]!, params: match[2]!.split(',').map(param => /^\s*([A-Za-z_$][\w$]*)/.exec(param)?.[1]), from: body, to: pastClose(code, body) };
  });
  for (let pass = 0; pass < 3; pass++) for (const fn of fns) {
    const uses = [...code.matchAll(new RegExp(String.raw`(?<![.\w$])${escaped(fn.name)}(?![\w$])`, 'g'))].map(use => use.index!)
      .filter(at => !/\bfunction\s*\*?\s*$/.test(code.slice(Math.max(0, at - 12), at)));
    for (const [index, param] of fn.params.entries()) {
      if (!param || ranges.some(range => range.name === param && range.from === fn.from)) continue;
      const passed = uses.map(at => {
        const open = at + fn.name.length + /^\s*/.exec(code.slice(at + fn.name.length))![0].length;
        if (code[open] === '(') {
          const arg = splitTop(code.slice(open + 1, pastClose(code, open) - 1))[index]?.trim();
          return arg && /^[A-Za-z_$][\w$]*$/.test(arg) ? objectOf(arg, at) : undefined;
        }
        return index === 0 ? new RegExp(String.raw`(?<![\w$.])(${pathPattern})\s*\.\s*(?:${callbacks})\s*\(\s*$`).exec(code.slice(Math.max(0, at - 80), at))?.[1] : undefined;
      });
      if (passed[0] && passed.every(collection => collection === passed[0])) bind(param, fn.from, fn.to, passed[0]);
    }
  }

  // What is assigned to an object after it is built counts as there, whether through a variable followed here or
  // one that is not, which may hold the same object.
  const assigned = new Map<string, Set<string>>(), loose = new Set<string>(), reads: { collection: string; name: string; at: number }[] = [];
  for (const match of code.matchAll(/(?<![.\w$])([A-Za-z_$][\w$]*)\s*\??\.\s*([A-Za-z_$][\w$]*)/g)) {
    const collection = objectOf(match[1]!, match.index!), set = assigns(code.slice(match.index! + match[0].length));
    if (!collection) { if (set && match[1] !== 'this') loose.add(match[2]!); continue; }
    if (set) assigned.set(collection, (assigned.get(collection) ?? new Set()).add(match[2]!));
    else reads.push({ collection, name: match[2]!, at: match.index! });
  }
  const found = new Map<string, FileFacts['lacking'][number]>();
  for (const { collection, name, at } of reads) {
    if (assigned.get(collection)?.has(name) || loose.has(name) || name in Object.prototype) continue;
    const sites = built.get(collection)!, without = sites.filter(site => !site.keys!.has(name));
    for (const site of without.length === sites.length ? [undefined] : without) {
      const key = `${collection}.${name}:${site?.line ?? ''}`;
      if (!found.has(key)) found.set(key, { collection, name, line: lineAt[at]!, ...(site ? { built: site.line } : {}) });
    }
  }
  return [...found.values()];
}

/**
 * String values a state is compared with but never set to: one part of a page started in the mode `'title'` and
 * another drew its title screen for `'menu'`, so the screen stayed blank. Only a top-level variable, or a field of a
 * top-level object literal, that is only ever set to string literals is checked.
 */
function mismatchedStates(code: string, source: string, lineAt: Int32Array, depthAt: Int32Array, objects: ReadonlySet<string>, topLevel: ReadonlySet<string>): { mismatched: FileFacts['mismatched']; held: Map<string, string[]> } {
  const literal = /(['"]) *\1/g;
  const text = (quote: number) => source.slice(quote + 1, code.indexOf(code[quote]!, quote + 1));
  // Values are kept by field name, whatever object it is set through, since two names may hold one object.
  const key = (path: string) => path.includes('.') ? path.slice(path.lastIndexOf('.')) : path;
  const set = new Map<string, Set<string>>(), open = new Set<string>(), compared = new Map<string, { value: string; line: number }[]>();
  /** Records what `path` is set to by the value in `code[from..to)`: string literals alone or as the arms of a `?:`, else anything. */
  const value = (path: string, from: number, to: number) => {
    const found = [...code.slice(from, to).matchAll(literal)], rest = code.slice(from, to).replace(literal, '').trim();
    if (!found.length || (rest && !/^[^?]*\?\s*:$/.test(rest))) { open.add(key(path)); return; }
    for (const match of found) set.set(key(path), (set.get(key(path)) ?? new Set()).add(text(from + match.index!)));
  };
  const valueEnd = (at: number) => { while (at < code.length && !';,\n)}]'.includes(code[at]!)) at = '([{'.includes(code[at]!) ? pastClose(code, at) : at + 1; return at; };
  for (const name of objects) for (const match of code.matchAll(new RegExp(String.raw`\b(?:const|let|var)\s+${escaped(name)}\s*=\s*\{`, 'g'))) {
    if (depthAt[match.index!] !== 0) continue;
    const start = match.index! + match[0].length - 1, close = pastClose(code, start) - 1;
    for (let at = start + 1; at < close;) {
      let end = at;
      while (end < close && code[end] !== ',') end = '([{'.includes(code[end]!) ? pastClose(code, end) : end + 1;
      const field = /^\s*([A-Za-z_$][\w$]*)\s*:/.exec(code.slice(at, end));
      if (field) value(`${name}.${field[1]}`, at + field[0].length, Math.min(end, close));
      at = end + 1;
    }
  }
  for (const match of code.matchAll(new RegExp(String.raw`(?<![\w$.])(${pathPattern})\s*(?:([+\-*/%&|^]|\*\*|<<|>>>?|&&|\|\||\?\?)=(?!=)|=(?![=>]))`, 'g'))) {
    const from = match.index! + match[0].length;
    if (match[2]) open.add(key(match[1]!)); else value(match[1]!, from, valueEnd(from));
  }
  const compare = (path: string, quote: number) => {
    const root = path.split('.')[0]!;
    if (path.includes('.') ? path.split('.').length === 2 && objects.has(root) : topLevel.has(path)) compared.set(path, [...compared.get(path) ?? [], { value: text(quote), line: lineAt[quote]! }]);
  };
  for (const match of code.matchAll(new RegExp(String.raw`(?<![\w$.])(${pathPattern})\s*[!=]==?\s*(?=['"] *['"])`, 'g'))) compare(match[1]!, match.index! + match[0].length);
  for (const match of code.matchAll(new RegExp(String.raw`(['"]) *\1\s*[!=]==?\s*(${pathPattern})(?![\w$.(\[])`, 'g'))) compare(match[2]!, match.index!);
  for (const match of code.matchAll(new RegExp(String.raw`\bswitch\s*\(\s*(${pathPattern})\s*\)\s*\{`, 'g'))) {
    const body = match.index! + match[0].length - 1;
    for (const found of code.slice(body, pastClose(code, body)).matchAll(/\bcase\s*(?=['"] *['"]\s*:)/g)) compare(match[1]!, body + found.index! + found[0].length);
  }
  // A top-level name that is also a parameter somewhere may be another variable there.
  const params = new Set([...code.matchAll(/\bfunction\b[^(]*\(([^)]*)\)|\(([^()]*)\)\s*=>|([A-Za-z_$][\w$]*)\s*=>/g)].flatMap(match => names(match[1] ?? match[2] ?? match[3] ?? '')));
  const mismatched = [...compared].flatMap(([path, values]) => {
    const known = set.get(key(path));
    if (!known || open.has(key(path)) || (!path.includes('.') && params.has(path))) return [];
    const unknown = values.filter((entry, at) => !known.has(entry.value) && values.findIndex(other => other.value === entry.value) === at);
    return unknown.length ? [{ path, values: unknown, set: [...known] }] : [];
  });
  return { mismatched, held: new Map([...set].filter(([name]) => !open.has(name)).map(([name, values]) => [name, [...values]])) };
}

/** The facts of a file's text, or nothing for a file Warp does not check. */
export function fileFacts(file: string, text: string): FileFacts | undefined {
  const parts = scripts(file, text);
  if (!parts) return undefined;
  const lines = text.split('\n');
  const found = parts.map(part => scriptFacts(part.code, part.line));
  const declared = new Set(found.flatMap(facts => [...facts.declared]));
  const set = new Set(found.flatMap(facts => [...facts.set]));
  const called = new Set(found.flatMap(facts => [...facts.called.keys()]));
  const functions = found.flatMap(facts => facts.functions.sort((a, b) => a.line - b.line)), defined = functions.map(entry => entry.name);
  const open = new Set(found.flatMap(facts => [...facts.open]));
  const unset = new Map<string, number>();
  for (const facts of found) for (const [name, { line, owner }] of facts.reads)
    if (!set.has(name) && !declared.has(name) && !builtinProperties.has(name) && !(owner && open.has(owner)) && !unset.has(name)) unset.set(name, line);
  const byType = new Map<string, number[]>();
  for (const { type, line } of found.flatMap(facts => facts.listeners)) byType.set(type, [...byType.get(type) ?? [], line]);
  // A name is used when it appears anywhere beyond its declaration: in any script or in the page's markup.
  const words = new Map<string, number>();
  const markup = parts.reduce((rest, part) => rest.replace(part.code, ''), text);
  for (const name of [...found.map(facts => facts.code).join('\n').matchAll(/(?<![.\w$])[A-Za-z_$][\w$]*/g), ...markup.matchAll(identifier)])
    words.set(name[0], (words.get(name[0]) ?? 0) + 1);
  const shapes = new Map<string, FileFacts['shapes'][number]>();
  for (const shape of found.flatMap(facts => facts.shapes)) if (shape.keys.length) {
    const key = `${shape.target}:${shape.keys.join(',')}`;
    if (!shapes.has(key)) shapes.set(key, shape);
  }
  const syntax = syntaxError(parts), stubs = found.flatMap(facts => facts.stubs);
  const run = !syntax && !stubs.length && /\.html?$/i.test(file) ? runPage(text) : undefined;
  return {
    lines: lines.length,
    ...(syntax ? { syntax } : {}),
    ran: run !== undefined,
    runtime: run?.problems ?? [],
    variables: found.flatMap(facts => facts.variables),
    objects: found.flatMap(facts => facts.objects),
    shapes: [...shapes.values()],
    functions,
    stubs: stubs.map(({ name, first, last }) => ({ name, line: first, text: lines.slice(first - 1, last).map(line => line.replace(/\r$/, '')).join('\n') })),
    undeclared: [...called].filter(name => !declared.has(name) && !(name in globalThis) && !browserFunctions.has(name)),
    duplicates: [...new Set(defined.filter((name, at) => defined.indexOf(name) !== at))],
    unset: [...unset].map(([name, line]) => ({ name, line })),
    lacking: found.flatMap(facts => facts.lacking).filter(entry => !unset.has(entry.name)),
    mismatched: found.flatMap(facts => facts.mismatched),
    listeners: [...byType].filter(([, at]) => at.length > 1).map(([type, at]) => ({ type, lines: at })),
    listens: found.flatMap(facts => [...facts.listeners, ...facts.handlers]).sort((a, b) => a.line - b.line),
    unused: [...new Set(found.flatMap(facts => facts.topLevel))].filter(name => (words.get(name) ?? 0) <= 1),
  };
}

/** The facts of a file on disk, or nothing for a file Warp does not check or cannot read. */
export function pathFacts(cwd: string, file: string): FileFacts | undefined {
  if (!checkable(file)) return undefined;
  try { return fileFacts(file, readFileSync(resolve(cwd, file), 'utf8')); } catch { return undefined; }
}

/** The problems to fix, one phrase each; empty when there are none. Stubs and unused names are progress, not problems. */
export function problems(facts: FileFacts, listed = 8): string[] {
  const list = (items: string[]) => items.length > listed ? `${items.slice(0, listed).join(', ')} and ${items.length - listed} more` : items.join(', ');
  return [
    ...(facts.syntax ? [facts.syntax] : []),
    ...facts.runtime,
    ...(facts.undeclared.length ? [`calls functions it never declares: ${list(facts.undeclared)}`] : []),
    ...(facts.duplicates.length ? [`defines more than once: ${list(facts.duplicates)}`] : []),
    ...(facts.unset.length ? [`reads properties nothing sets: ${list(facts.unset.map(({ name, line }) => `.${name} (line ${line})`))}`] : []),
    ...(facts.lacking.length ? [`reads properties its objects lack: ${list(facts.lacking.map(({ collection, name, line, built }) => `${collection} objects${built ? ` built at line ${built}` : ''} have no .${name} (line ${line})`))}`] : []),
    ...facts.mismatched.map(({ path, values, set }) => `compares ${path} with ${list(values.map(({ value, line }) => `'${value}' (line ${line})`))}, but it is only set to ${set.map(value => `'${value}'`).join(', ')}`),
    ...(facts.listeners.length ? [`adds listeners more than once for ${list(facts.listeners.map(({ type, lines }) => `'${type}' (lines ${lines.join(', ')})`))}`] : []),
  ];
}

/** What compiling the file showed when nothing failed, and running it when Warp ran it. */
export const sound = (facts: FileFacts) => facts.ran && !facts.runtime.length ? 'syntax OK; runs without errors' : 'syntax OK';

/** The stubs left to fill, as one phrase, or nothing. */
export function stubsLeft(facts: FileFacts, listed = 8): string | undefined {
  if (!facts.stubs.length) return undefined;
  const named = facts.stubs.slice(0, listed).map(stub => `${stub.name} (line ${stub.line})`).join(', ');
  return `${facts.stubs.length} stub${facts.stubs.length === 1 ? '' : 's'} left: ${named}${facts.stubs.length > listed ? ', …' : ''}`;
}
