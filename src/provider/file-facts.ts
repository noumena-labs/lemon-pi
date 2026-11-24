import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import vm from 'node:vm';

/**
 * What a JavaScript file on disk holds, read lexically: its top-level variables with their values, the keys of its
 * objects and of the objects it builds, its functions with their parameters, the stubs still to fill, and the
 * problems a file written in parts tends to have. Small windows write a file in parts that cannot see each other, so
 * Warp states these facts to the model instead of trusting its memory of earlier parts (file-check.ts, file-view.ts).
 * JavaScript only: `.js`, `.mjs`, `.cjs`, and the inline scripts of `.html`.
 */
export interface FileFacts {
  lines: number;
  /** The first syntax error, with its file line; undefined when the scripts compile. */
  syntax?: string;
  /** Top-level variables that hold a value rather than an object or a function. */
  variables: { name: string; value: string; line: number }[];
  /** Top-level variables that hold an object literal, with its keys: `paddle{x,w}` for a nested object, `balls[]` for an array. */
  objects: { name: string; keys: string[]; line: number }[];
  /** Objects the code builds and stores: `S.bricks.push({…})`, `S.paddle = {…}`, `const b = {…}` inside a function. */
  shapes: { target: string; keys: string[]; line: number }[];
  /** Top-level functions with their parameters. */
  functions: { name: string; params: string; line: number }[];
  /** Top-level functions whose body is only a comment naming STUB, with their exact lines on disk. */
  stubs: { name: string; line: number; text: string }[];
  /** Calls to functions nothing declares. */
  undeclared: string[];
  /** Top-level functions defined more than once. */
  duplicates: string[];
  /** Properties read but never set anywhere in the file, nor built into JavaScript or the browser, with their first line. */
  unset: { name: string; line: number }[];
  /** Event types given a listener more than once, with their lines. */
  listeners: { type: string; lines: number[] }[];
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
function syntaxError(parts: readonly { code: string; line: number }[]): string | undefined {
  for (const { code, line } of parts) {
    if (/^\s*(?:import|export)\b/m.test(code)) continue;
    try { new vm.Script(code); } catch (error) {
      const at = /:(\d+)\s*$/m.exec(String((error as Error).stack).split('\n')[0] ?? '');
      return `syntax error${at ? ` at line ${line + Number(at[1]) - 1}` : ''}: ${(error as Error).message}`;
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

  // Objects built and stored.
  for (const match of code.matchAll(/([A-Za-z_$][\w$.]*(?:\[[^\]\n]*\])?)\s*\.\s*(?:push|unshift)\(\s*\{/g))
    shapes.push({ target: match[1]!, keys: literalKeys(code, match.index! + match[0].length - 1), line: lineAt[match.index!]! });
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
  return { code, variables, objects, shapes, functions, stubs, declared, called, set, reads, open, listeners, topLevel };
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
  return {
    lines: lines.length,
    ...((error => error ? { syntax: error } : {})(syntaxError(parts))),
    variables: found.flatMap(facts => facts.variables),
    objects: found.flatMap(facts => facts.objects),
    shapes: [...shapes.values()],
    functions,
    stubs: found.flatMap(facts => facts.stubs).map(({ name, first, last }) => ({ name, line: first, text: lines.slice(first - 1, last).map(line => line.replace(/\r$/, '')).join('\n') })),
    undeclared: [...called].filter(name => !declared.has(name) && !(name in globalThis) && !browserFunctions.has(name)),
    duplicates: [...new Set(defined.filter((name, at) => defined.indexOf(name) !== at))],
    unset: [...unset].map(([name, line]) => ({ name, line })),
    listeners: [...byType].filter(([, at]) => at.length > 1).map(([type, at]) => ({ type, lines: at })),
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
    ...(facts.undeclared.length ? [`calls functions it never declares: ${list(facts.undeclared)}`] : []),
    ...(facts.duplicates.length ? [`defines more than once: ${list(facts.duplicates)}`] : []),
    ...(facts.unset.length ? [`reads properties nothing sets: ${list(facts.unset.map(({ name, line }) => `.${name} (line ${line})`))}`] : []),
    ...(facts.listeners.length ? [`adds listeners more than once for ${list(facts.listeners.map(({ type, lines }) => `'${type}' (lines ${lines.join(', ')})`))}`] : []),
  ];
}

/** The stubs left to fill, as one phrase, or nothing. */
export function stubsLeft(facts: FileFacts, listed = 8): string | undefined {
  if (!facts.stubs.length) return undefined;
  const named = facts.stubs.slice(0, listed).map(stub => `${stub.name} (line ${stub.line})`).join(', ');
  return `${facts.stubs.length} stub${facts.stubs.length === 1 ? '' : 's'} left: ${named}${facts.stubs.length > listed ? ', …' : ''}`;
}
