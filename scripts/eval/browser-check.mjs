// Zero-dependency headless Chrome/Edge CDP smoke check for HTML game tasks in scripts/eval/tiny-tasks.mjs.
// Test tooling only — never imported by Warp's runtime or provider extension.
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import path from 'node:path';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

const candidates = () => process.platform === 'win32'
  ? [
      process.env.WARP_BROWSER,
      'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
      'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
      'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
      'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    ]
  : process.platform === 'darwin'
    ? [
        process.env.WARP_BROWSER,
        '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
        '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
        '/Applications/Chromium.app/Contents/MacOS/Chromium',
      ]
    : [
        process.env.WARP_BROWSER,
        '/usr/bin/google-chrome',
        '/usr/bin/chromium',
        '/usr/bin/chromium-browser',
        '/usr/bin/microsoft-edge',
      ];

export function findBrowser() {
  return candidates().find(candidate => candidate && existsSync(candidate));
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function startStaticServer(dir) {
  return new Promise((resolve, reject) => {
    const root = path.resolve(dir);
    const server = createServer((req, res) => {
      const clean = decodeURIComponent((req.url ?? '/').split('?')[0]);
      const target = path.resolve(root, clean.replace(/^\/+/, ''));
      if (!target.startsWith(root) || !existsSync(target)) { res.writeHead(404).end('not found'); return; }
      try {
        const body = readFileSync(target);
        res.writeHead(200, { 'Content-Type': MIME[path.extname(target).toLowerCase()] ?? 'application/octet-stream' });
        res.end(body);
      } catch {
        res.writeHead(500).end('read error');
      }
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

function launchBrowser(binary, profileDir, timeoutMs = 15_000) {
  return new Promise((resolve, reject) => {
    const child = spawn(binary, [
      '--headless=new',
      '--remote-debugging-port=0',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      '--mute-audio',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--window-size=1024,768',
      `--user-data-dir=${profileDir}`,
      'about:blank',
    ], { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });

    let stderr = '';
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      child.kill();
      reject(new Error(`headless browser did not expose DevTools port within ${timeoutMs}ms`));
    }, timeoutMs);

    child.stderr.on('data', chunk => {
      stderr += chunk.toString('utf8');
      const match = /DevTools listening on (ws:\/\/127\.0\.0\.1:(\d+)\/[^\s]+)/.exec(stderr);
      if (match && !settled) {
        settled = true;
        clearTimeout(timer);
        resolve({ child, port: Number(match[2]), browserWsUrl: match[1] });
      }
    });
    child.on('error', error => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(error);
    });
    child.on('exit', code => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(new Error(`headless browser exited early with code ${code}: ${stderr.trim().slice(-200)}`));
    });
  });
}

async function connectCdp(wsUrl) {
  const ws = new WebSocket(wsUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
  });
  let nextId = 1;
  const pending = new Map();
  const listeners = new Map();
  ws.addEventListener('message', event => {
    const msg = JSON.parse(String(event.data));
    if (msg.id !== undefined) {
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      if (msg.error) entry.reject(new Error(msg.error.message ?? JSON.stringify(msg.error)));
      else entry.resolve(msg.result);
    } else if (msg.method) {
      for (const fn of listeners.get(msg.method) ?? []) fn(msg.params);
    }
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const on = (method, fn) => {
    const set = listeners.get(method) ?? new Set();
    set.add(fn);
    listeners.set(method, set);
  };
  return { send, on, close: () => ws.close() };
}

async function pageTargetWs(port) {
  const res = await fetch(`http://127.0.0.1:${port}/json/list`);
  const targets = await res.json();
  const page = targets.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
  if (page) return page.webSocketDebuggerUrl;
  const created = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' });
  const target = await created.json();
  return target.webSocketDebuggerUrl;
}

const CANVAS_PROBE = `(() => {
  const c = document.querySelector('canvas');
  if (!c) return { ok: false, reason: 'no <canvas> element found' };
  const rect = c.getBoundingClientRect();
  if (c.width <= 0 || c.height <= 0 || rect.width <= 0 || rect.height <= 0) {
    return { ok: false, reason: 'canvas has zero dimensions' };
  }
  const ctx = c.getContext('2d');
  if (!ctx) return { ok: false, reason: 'canvas 2d context unavailable' };
  const data = ctx.getImageData(0, 0, c.width, c.height).data;
  const step = Math.max(4, Math.floor(data.length / 16384) * 4);
  let hash = 2166136261 >>> 0;
  const seen = new Set();
  for (let i = 0; i < data.length; i += step) {
    const px = (data[i] << 24) | (data[i + 1] << 16) | (data[i + 2] << 8) | data[i + 3];
    hash = Math.imul(hash ^ px, 16777619) >>> 0;
    if (seen.size < 8) seen.add(px);
  }
  return {
    ok: true,
    width: c.width,
    height: c.height,
    centerX: Math.round(rect.left + rect.width / 2),
    centerY: Math.round(rect.top + rect.height / 2),
    distinctColors: seen.size,
    hash,
  };
})()`;

async function dispatchKey(cdp, key, code, keyCode) {
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key, code, windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode });
  await sleep(60);
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key, code, windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode });
}

/**
 * Loads `page` inside `dir` in headless Chrome/Edge and verifies it renders, ticks animation frames,
 * responds to input without throwing uncaught exceptions, and actually updates the canvas.
 * Returns `undefined` on pass, or a concise failure string.
 */
export async function checkHtmlGame(dir, page) {
  const binary = findBrowser();
  if (!binary) return 'no headless Chrome or Edge browser found for runtime verification';

  const profileDir = mkdtempSync(path.join(tmpdir(), 'warp-browser-check-'));
  let server;
  let browser;
  let cdp;
  try {
    const started = await startStaticServer(dir);
    server = started.server;
    browser = await launchBrowser(binary, profileDir);
    const wsUrl = await pageTargetWs(browser.port);
    cdp = await connectCdp(wsUrl);

    const exceptions = [];
    cdp.on('Runtime.exceptionThrown', params => {
      const detail = params?.exceptionDetails;
      const text = detail?.exception?.description || detail?.text || 'uncaught exception';
      exceptions.push(String(text).split('\n')[0]);
    });

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');

    // Wrap requestAnimationFrame before page load so we can count the page's own animation callbacks
    // (as opposed to our probe's own rAF calls!).
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', {
      source: `(() => {
        window.__warpPageRafCount = 0;
        const origRaf = window.requestAnimationFrame.bind(window);
        window.requestAnimationFrame = function(cb) {
          return origRaf(ts => { window.__warpPageRafCount++; return cb(ts); });
        };
      })();`,
    });

    const loaded = new Promise(resolve => cdp.on('Page.loadEventFired', resolve));
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${started.port}/${encodeURIComponent(page)}` });
    await Promise.race([loaded, sleep(5000)]);
    await sleep(500);

    if (exceptions.length) return `uncaught error on load: ${exceptions[0]}`;

    const evalValue = async (expression, awaitPromise = false) => {
      const res = await cdp.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise });
      if (res.exceptionDetails) {
        exceptions.push(res.exceptionDetails.exception?.description?.split('\n')[0] ?? res.exceptionDetails.text ?? 'evaluation error');
        return undefined;
      }
      return res.result?.value;
    };

    const initial = await evalValue(CANVAS_PROBE);
    if (!initial?.ok) return initial?.reason ?? 'canvas check failed';

    const rafBefore = (await evalValue('window.__warpPageRafCount')) ?? 0;
    await sleep(350);
    const rafAfter = (await evalValue('window.__warpPageRafCount')) ?? 0;

    // Click canvas center and send Space, Enter, and Arrow keys to start/launch and move paddle.
    await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: initial.centerX, y: initial.centerY, button: 'left', clickCount: 1 });
    await sleep(40);
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: initial.centerX, y: initial.centerY, button: 'left', clickCount: 1 });
    await sleep(120);
    await dispatchKey(cdp, ' ', 'Space', 32);
    await sleep(120);
    await dispatchKey(cdp, 'Enter', 'Enter', 13);
    await sleep(120);
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: initial.centerX + 120, y: initial.centerY });
    await dispatchKey(cdp, 'ArrowRight', 'ArrowRight', 39);
    await sleep(300);
    await dispatchKey(cdp, 'ArrowLeft', 'ArrowLeft', 37);
    await sleep(1200);

    if (exceptions.length) return `uncaught error during play: ${exceptions[0]}`;

    const rafDuringPlay = (await evalValue('window.__warpPageRafCount')) ?? 0;
    if (rafAfter - rafBefore < 2 && rafDuringPlay - rafAfter < 2) {
      return 'animation loop never ran (0 requestAnimationFrame callbacks from page)';
    }

    const after = await evalValue(CANVAS_PROBE);
    if (!after?.ok) return after?.reason ?? 'canvas disappeared during play';
    if (after.distinctColors < 2) return 'canvas is blank after start/input (single uniform color)';
    if (after.hash === initial.hash) {
      return 'canvas pixels did not change after start/input (game appears frozen)';
    }

    return undefined;
  } catch (error) {
    return `browser check failed: ${error instanceof Error ? error.message : String(error)}`;
  } finally {
    try { cdp?.close(); } catch { /* ignore */ }
    try { browser?.child?.kill(); } catch { /* ignore */ }
    try { server?.close(); } catch { /* ignore */ }
    await sleep(150);
    try { rmSync(profileDir, { recursive: true, force: true }); } catch { /* ignore */ }
  }
}
