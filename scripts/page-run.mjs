#!/usr/bin/env node
// Runs an HTML page's inline scripts against a stand-in browser and prints, as JSON, the first error they throw, the
// first drawing call a browser would silently skip, and a hash of everything the page put on screen.
// src/provider/page-run.ts starts this in its own process, so a page that loops, crashes or rejects cannot touch Pi.
// The page text arrives on stdin. The stand-in draws nothing: every browser object accepts any call and remembers
// what is set on it. Time is virtual and Math.random is seeded, so two runs of a page differ only by their input:
// about twelve seconds of frames and timers, with keys, the mouse and touches tried six times, so the code behind
// "press space to start" runs too. The argument says which input is fired: `all` of it, only what would `start` a
// game (space, enter, a click or tap in the middle), or `none`.
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const inputs = process.argv[2] ?? 'all';
const text = readFileSync(0, 'utf8');
const scripts = [...text.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)].map(match => ({
  attributes: match[1], code: match[2], line: text.slice(0, match.index + match[0].indexOf('>') + 1).split('\n').length }));
// A script from elsewhere, or a module, is not run here; what the page's own code needs from it would be missing.
if (!scripts.length || scripts.some(script => /\bsrc\s*=|type\s*=\s*["']?module/i.test(script.attributes) || /^\s*(?:import|export)\b/m.test(script.code))) {
  process.stdout.write('{"skipped":true}');
  process.exit(0);
}

/** The page's line and function nearest the top of a stack, or nothing when no line of the page is on it. */
function pageFrame(stack) {
  const frame = /at (?:async )?(?:(?:new )?([\w$.<>]+) \()?page:(\d+):\d+\)?/.exec(String(stack ?? ''));
  return frame ? { line: Number(frame[2]), ...(frame[1] && !frame[1].includes('<') ? { fn: frame[1] } : {}) } : undefined;
}

let failure;
function fail(when, error) {
  if (failure) return;
  if (error?.code === 'ERR_SCRIPT_EXECUTION_TIMEOUT') { failure = { when, message: 'does not return within a second (an endless loop?)' }; return; }
  const frame = pageFrame(error?.stack);
  // An error with no line of the page came from the stand-in, not from the page.
  if (frame) failure = { when, message: `${error.name}: ${error.message}`, ...frame };
}
process.on('unhandledRejection', reason => fail('in a promise', reason));
process.on('uncaughtException', error => fail('later', error));

const listeners = [], heard = new Set();
const listen = (target, type, fn, options) => {
  const callable = typeof fn === 'function' || typeof fn?.handleEvent === 'function';
  if (!callable || listeners.some(entry => entry.target === target && entry.type === type && entry.fn === fn)) return;
  listeners.push({ target, type: String(type), fn, once: Boolean(options?.once) });
  heard.add(String(type));
};
const unlisten = (target, type, fn) => {
  const at = listeners.findIndex(entry => entry.target === target && entry.type === type && entry.fn === fn);
  if (at >= 0) listeners.splice(at, 1);
};

/**
 * An object that accepts anything: unknown properties are more of the same, calls return one, numbers read as 0.
 * `watch` is told of each method called on it and each property set; `called` answers a call to the object itself.
 */
function standIn(own = {}, watch, called) {
  const proxy = new Proxy(function () {}, {
    get(_target, key) {
      if (key in own) return own[key];
      if (key === Symbol.toPrimitive) return hint => hint === 'string' ? '' : 0;
      if (key === Symbol.iterator) return function* () {};
      if (typeof key === 'symbol' || key === 'then' || key === 'toJSON') return undefined;
      if (key === 'addEventListener') return (type, fn, options) => listen(proxy, type, fn, options);
      if (key === 'removeEventListener') return (type, fn) => unlisten(proxy, type, fn);
      if (key === 'length') return 0;
      return own[key] = standIn({}, undefined, watch && (args => watch.call(key, args)));
    },
    set(_target, key, value) {
      own[key] = value;
      if (typeof key === 'string') watch?.set(key, value);
      if (typeof key === 'string' && key.startsWith('on')) listen(proxy, key.slice(2), value);
      return true;
    },
    has: () => true,
    deleteProperty(_target, key) { delete own[key]; return true; },
    apply: (_target, _self, args) => called?.(args) ?? standIn(),
    construct: () => standIn(),
  });
  return proxy;
}

// What the page puts on screen, as one number: every canvas call and every property set on an element or its style.
let drawn = 0;
// Whether the page ran at all: the canvas contexts it took, the calls it made on them, and the frames it asked for.
let contexts = 0, strokes = 0, asked = 0;
const shown = value => value === null || (typeof value !== 'object' && typeof value !== 'function') ? String(value) : typeof value;
const mix = value => { drawn = Math.imul(drawn ^ value, 16777619); };
const see = (name, args) => {
  for (let at = 0; at < name.length; at++) mix(name.charCodeAt(at));
  for (const value of args) {
    if (typeof value === 'number') { mix(Math.round(value * 64)); continue; }
    const entry = shown(value);
    for (let at = 0; at < entry.length; at++) mix(entry.charCodeAt(at));
  }
};
const screen = { call: see, set: (name, value) => see(`${name}=`, [value]) };

// A canvas takes a call with NaN in it and draws nothing, without a word; the first such call is reported. What a
// browser does throw for (too few arguments, a negative radius, a gradient stop that is no colour) is thrown here too.
const numbers = { fillRect: 4, strokeRect: 4, clearRect: 4, rect: 4, roundRect: 4, arc: 5, arcTo: 5, ellipse: 7, moveTo: 2, lineTo: 2, quadraticCurveTo: 4,
  bezierCurveTo: 6, translate: 2, scale: 2, rotate: 1, createLinearGradient: 4, createRadialGradient: 6 };
const radii = { arc: [2], arcTo: [4], ellipse: [2, 3], createRadialGradient: [2, 5] };
const styles = new Set(['fillStyle', 'strokeStyle', 'shadowColor', 'font', 'globalAlpha', 'lineWidth', 'shadowBlur']);
const unusable = value => value === undefined || Number.isNaN(value) || (typeof value === 'string' && /\b(?:NaN|undefined)\b/.test(value));
const browserError = (name, message) => Object.assign(new Error(message), { name });
let flaw;
const flawed = what => { flaw ??= { what, ...pageFrame(new Error().stack) }; };
const gradient = () => standIn({}, { set() {}, call(name, [offset, colour]) {
  if (name !== 'addColorStop') return undefined;
  if (!Number.isFinite(Number(offset))) throw new TypeError(`addColorStop was given the offset ${shown(offset)}`);
  if (offset < 0 || offset > 1) throw browserError('IndexSizeError', `addColorStop was given the offset ${Number(offset)}, outside 0 to 1`);
  if (unusable(colour) || colour === null || colour === '') throw browserError('SyntaxError', `addColorStop was given '${shown(colour)}', which is not a colour`);
  return undefined;
} });
const brush = {
  set(name, value) {
    see(`${name}=`, [value]);
    if (styles.has(name) && unusable(value)) flawed(`${name} was set to ${shown(value)}, so it is ignored`);
  },
  call(name, args) {
    see(name, args);
    strokes++;
    const count = numbers[name], creates = name.startsWith('create');
    if (count) {
      if (args.length < count) throw new TypeError(`${name} needs ${count} arguments but was given ${args.length}`);
      const bad = args.slice(0, count).find(value => !Number.isFinite(Number(value)));
      if (bad !== undefined || args.slice(0, count).includes(undefined)) {
        if (creates) throw new TypeError(`${name} was given ${shown(bad)}`);
        flawed(`${name} was given ${shown(bad)}, so it draws nothing`);
      }
      const radius = (radii[name] ?? []).map(at => Number(args[at])).find(value => value < 0);
      if (radius !== undefined) throw browserError('IndexSizeError', `${name} was given the negative radius ${radius}`);
    }
    if ((name === 'fillText' || name === 'strokeText') && !(Number.isFinite(Number(args[1])) && Number.isFinite(Number(args[2])))) flawed(`${name} was given the position ${shown(args[1])}, ${shown(args[2])}, so it draws nothing`);
    return /^create(?:Linear|Radial|Conic)Gradient$/.test(name) ? gradient() : undefined;
  },
};

function element(tag, attributes = {}) {
  const canvas = tag === 'canvas';
  const own = { ...attributes, tagName: tag.toUpperCase(), id: attributes.id ?? '', width: Number(attributes.width) || (canvas ? 300 : 0), height: Number(attributes.height) || (canvas ? 150 : 0),
    textContent: '', innerHTML: '', value: '', children: [], dataset: {}, style: standIn({}, screen), classList: standIn({ contains: () => false }, screen),
    appendChild: child => child, setAttribute(name, value) { own[name] = String(value); }, getAttribute: name => own[name] ?? null,
    getBoundingClientRect: () => ({ left: 0, top: 0, x: 0, y: 0, width: own.width, height: own.height, right: own.width, bottom: own.height }),
    getContext: () => (contexts++, own.context ??= standIn({ canvas: self,
      measureText: value => ({ width: String(value).length * 8, actualBoundingBoxAscent: 8, actualBoundingBoxDescent: 2 }),
      getImageData: (_x, _y, width, height) => ({ width, height, data: new Uint8ClampedArray(Math.min(4 * width * height || 0, 1 << 22)) }) }, brush)) };
  for (const size of ['client', 'offset', 'scroll']) Object.defineProperties(own, {
    [`${size}Width`]: { get: () => own.width, enumerable: true }, [`${size}Height`]: { get: () => own.height, enumerable: true } });
  const self = standIn(own, screen);
  return self;
}

// The page's elements, from its markup. An id the scripts write themselves counts as present.
const markup = scripts.reduce((rest, script) => rest.replace(script.code, ''), text);
const elements = [...markup.matchAll(/<([a-zA-Z][\w-]*)\b([^<>]*)>/g)].filter(match => !/^(?:script|style|meta|link|title|html|head)$/i.test(match[1])).map(match => {
  const attributes = Object.fromEntries([...match[2].matchAll(/([\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))/g)].map(found => [found[1], found[2] ?? found[3] ?? found[4]]));
  return { tag: match[1].toLowerCase(), node: element(match[1].toLowerCase(), attributes), id: attributes.id };
});
const code = scripts.map(script => script.code).join('\n');
const written = new Map([...code.matchAll(/\bid\s*=\s*["'`]([\w-]+)/g)].map(match => [match[1], undefined]));
const byId = id => elements.find(entry => entry.id === id)?.node ?? (written.has(id) ? (written.get(id) ?? written.set(id, element('div', { id })).get(id)) : null);
const select = selector => {
  const simple = /^\s*(#)?([\w-]+)\s*$/.exec(String(selector));
  if (simple?.[1]) return byId(simple[2]);
  return elements.find(entry => entry.tag === simple?.[2]?.toLowerCase())?.node ?? element('div');
};
const document = standIn({ getElementById: id => byId(String(id)), querySelector: select,
  querySelectorAll: selector => elements.filter(entry => entry.tag === String(selector).trim().toLowerCase()).map(entry => entry.node),
  createElement: tag => element(String(tag).toLowerCase()), createElementNS: (_namespace, tag) => element(String(tag).toLowerCase()),
  body: element('body'), head: element('head'), documentElement: element('html'), readyState: 'loading', hidden: false, visibilityState: 'visible', hasFocus: () => true });

// Virtual time: timers and frames run when the driver below advances the clock.
let clock = 0, ids = 0;
const timers = new Map(), frames = new Map();
const timer = every => (fn, delay = 0, ...args) => {
  const wait = Math.max(every ? 1 : 0, Number(delay) || 0);
  if (typeof fn === 'function') timers.set(++ids, { at: clock + wait, fn, args, ...(every ? { every: wait } : {}) });
  return ids;
};
const storage = () => { const kept = new Map(); return { getItem: key => kept.get(String(key)) ?? null, setItem: (key, value) => { kept.set(String(key), String(value)); },
  removeItem: key => { kept.delete(String(key)); }, clear: () => kept.clear(), key: () => null, get length() { return kept.size; } }; };
const made = () => function () { return standIn(); };
const eventType = function (type, init) { return { type, ...init }; };
const sandbox = {
  document, console: standIn(), navigator: standIn({ userAgent: 'Warp page check', language: 'en', maxTouchPoints: 0 }), history: standIn(), screen: standIn({ width: 1280, height: 720 }),
  location: standIn({ href: 'file:///page.html', pathname: '/page.html', search: '', hash: '' }), visualViewport: standIn(), speechSynthesis: standIn(), indexedDB: standIn(), caches: standIn(),
  innerWidth: 1280, innerHeight: 720, outerWidth: 1280, outerHeight: 720, devicePixelRatio: 1, scrollX: 0, scrollY: 0, pageXOffset: 0, pageYOffset: 0,
  performance: { now: () => clock, mark() {}, measure() {} }, localStorage: storage(), sessionStorage: storage(), crypto: globalThis.crypto,
  setTimeout: timer(false), setInterval: timer(true), clearTimeout: id => { timers.delete(id); }, clearInterval: id => { timers.delete(id); },
  requestAnimationFrame: fn => { asked++; frames.set(++ids, fn); return ids; }, cancelAnimationFrame: id => { frames.delete(id); },
  requestIdleCallback: fn => timer(false)(fn, 1, standIn({ timeRemaining: () => 10 })), cancelIdleCallback: id => { timers.delete(id); }, queueMicrotask: fn => timer(false)(fn),
  addEventListener: (type, fn, options) => listen(sandbox, type, fn, options), removeEventListener: (type, fn) => unlisten(sandbox, type, fn), dispatchEvent: () => true,
  alert() {}, confirm: () => true, prompt: () => '', fetch: () => new Promise(() => {}), getComputedStyle: () => standIn(), matchMedia: () => standIn({ matches: false }),
  scrollTo() {}, scroll() {}, focus() {}, blur() {}, open: () => null, close() {}, print() {}, postMessage() {}, atob, btoa, structuredClone, TextEncoder, TextDecoder, URL, URLSearchParams,
  Image: function () { return element('img'); }, OffscreenCanvas: function (width, height) { return element('canvas', { width, height }); },
  Event: eventType, CustomEvent: eventType, KeyboardEvent: eventType, MouseEvent: eventType, PointerEvent: eventType, TouchEvent: eventType,
  ...Object.fromEntries(['Audio', 'AudioContext', 'webkitAudioContext', 'OfflineAudioContext', 'Path2D', 'ResizeObserver', 'IntersectionObserver', 'MutationObserver', 'XMLHttpRequest',
    'WebSocket', 'Worker', 'FontFace', 'DOMParser', 'FileReader', 'Notification', 'SpeechSynthesisUtterance', 'Blob', 'DOMMatrix', 'Gamepad'].map(name => [name, made()])),
};
// An element with an id is also a global of that name, as in a browser.
for (const { id, node } of elements) if (id && /^[A-Za-z_$][\w$]*$/.test(id) && !(id in sandbox)) sandbox[id] = node;
const context = vm.createContext(sandbox, { microtaskMode: 'afterEvaluate' });
for (const name of ['window', 'self', 'globalThis', 'top', 'parent', 'frames']) sandbox[name] = vm.runInContext('this', context);
// The page's clock is the virtual one, and its random numbers are the same on every run.
sandbox.__warp = { now: () => 1.7e12 + clock };
vm.runInContext('{ const { now } = __warp; let seed = 1; Date.now = () => now(); Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296; }', context);

const caller = new vm.Script('__warp.fn.apply(__warp.self, __warp.args)', { filename: 'warp' });
function call(when, fn, self, args) {
  if (failure) return;
  sandbox.__warp = { fn, self, args };
  try { caller.runInContext(context, { timeout: 1000 }); } catch (error) { fail(when, error); }
}
function fire(type, init = {}) {
  const handlers = listeners.filter(entry => entry.type === type);
  if (typeof sandbox[`on${type}`] === 'function') handlers.push({ target: sandbox, fn: sandbox[`on${type}`] });
  for (const entry of handlers) {
    if (entry.once) unlisten(entry.target, type, entry.fn);
    const event = { type, target: entry.target, currentTarget: entry.target, timeStamp: clock, preventDefault() {}, stopPropagation() {}, stopImmediatePropagation() {}, ...init };
    const fn = typeof entry.fn === 'function' ? entry.fn : entry.fn.handleEvent;
    call(`on ${type}${init.code ? ` ${init.code}` : ''}`, fn, typeof entry.fn === 'function' ? entry.target : entry.fn, [event]);
  }
}
function advance(count) {
  for (let step = 0; step < count && !failure; step++) {
    clock += 1000 / 60;
    for (const [id, entry] of [...timers]) {
      if (entry.at > clock || !timers.has(id)) continue;
      if (entry.every) entry.at = clock + entry.every; else timers.delete(id);
      call('in a timer', entry.fn, undefined, entry.args);
    }
    const due = [...frames.values()];
    frames.clear();
    for (const fn of due) call(`in frame ${Math.round(clock * 60 / 1000)}`, fn, undefined, [clock]);
  }
}

for (const script of scripts) {
  if (failure) break;
  try { new vm.Script(script.code, { filename: 'page', lineOffset: script.line - 1 }).runInContext(context, { timeout: 2000 }); } catch (error) { fail('at load', error); }
}
document.readyState = 'complete';
for (const type of ['DOMContentLoaded', 'readystatechange', 'load']) fire(type);
advance(30);

// Each round holds the keys that start a game and one direction, with the pointer on that side, then clicks and taps.
const canvas = elements.find(entry => entry.tag === 'canvas')?.node;
const width = canvas ? canvas.width : 1280, y = canvas ? canvas.height / 2 : 360;
const pointer = x => ({ clientX: x, clientY: y, pageX: x, pageY: y, offsetX: x, offsetY: y, screenX: x, screenY: y, movementX: 0, movementY: 0, button: 0, buttons: 1, pointerId: 1, isPrimary: true, pointerType: 'mouse' });
const touched = point => ({ ...point, touches: [{ identifier: 0, ...point }], changedTouches: [{ identifier: 0, ...point }], targetTouches: [{ identifier: 0, ...point }] });
const key = (name, code, keyCode) => ({ key: name, code, keyCode, which: keyCode, repeat: false, shiftKey: false, ctrlKey: false, altKey: false, metaKey: false });
const starts = [key(' ', 'Space', 32), key('Enter', 'Enter', 13)];
const directions = [[key('ArrowLeft', 'ArrowLeft', 37), key('a', 'KeyA', 65)], [key('ArrowRight', 'ArrowRight', 39), key('d', 'KeyD', 68)],
  [key('ArrowUp', 'ArrowUp', 38), key('w', 'KeyW', 87), key('ArrowDown', 'ArrowDown', 40), key('s', 'KeyS', 83)]];
const starting = inputs !== 'none', moving = inputs === 'all';
for (let round = 0; round < 6 && !failure; round++) {
  const point = pointer(width * (moving ? [0.25, 0.75, 0.5][round % 3] : 0.5));
  const held = [...(starting ? starts : []), ...(moving ? directions[round % 3] : [])];
  if (moving) for (const type of ['mousemove', 'pointermove']) fire(type, point);
  for (const pressed of held) fire('keydown', pressed);
  advance(5);
  for (const pressed of held) fire('keyup', pressed);
  if (starting) {
    for (const type of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click']) fire(type, point);
    for (const type of moving ? ['touchstart', 'touchmove', 'touchend'] : ['touchstart', 'touchend']) fire(type, touched(point));
  }
  advance(110);
}
// Whether the page takes the input fired here (a pointer, or a key it names), and whether it takes a direction: a
// pointer or touch that moves, or a key named for one or kept by its name, as in `keys[e.code] = true`. A page that
// only listens for some other key was not tried.
const directed = /Arrow(?:Left|Right|Up|Down)|\bKey[ADWS]\b|\bkeyCode\b|\[\s*[\w$]+\.(?:code|key)\s*\]/.test(code);
const listens = [...heard].some(type => /^(?:mouse|pointer|touch|click)/.test(type) || (type.startsWith('key') && (directed || /\bSpace\b|\bEnter\b|['"] ['"]/.test(code))));
const steers = [...heard].some(type => /^(?:mouse|pointer|touch)move$/.test(type) || (type.startsWith('key') && directed));
// A page can throw nothing because nothing in it ran: a loop that asks for its next frame and is never started, or
// a canvas nothing draws on.
const idle = code.includes('requestAnimationFrame') && !asked, blank = contexts > 0 && !strokes;
// A rejection is reported once this turn of the event loop ends; print after it.
setImmediate(() => { process.stdout.write(JSON.stringify({ ...failure, ...(flaw ? { flaw } : {}), drawn, listens, steers, idle, blank })); process.exit(0); });
