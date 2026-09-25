import { spawn } from 'node:child_process';

/** Small LF-framed client shared by readiness probes and process-level tests. */
export class PiRpc {
  constructor(args, options, timeoutMs = 30000) {
    this.timeoutMs = timeoutMs;
    this.events = [];
    this.pending = new Map();
    this.waiters = new Set();
    this.stderr = '';
    this.sequence = 0;
    this.child = spawn(process.execPath, args, { ...options, stdio: ['pipe', 'pipe', 'pipe'] });
    this.exited = new Promise(resolve => this.child.once('close', (code, signal) => {
      this.closed = true;
      this.fail(new Error(`Pi exited (${code ?? signal}). ${this.stderr}`));
      resolve(code);
    }));
    this.child.once('error', error => this.fail(error));
    this.child.stdin.on('error', error => this.fail(error));
    this.child.stderr.setEncoding('utf8');
    this.child.stderr.on('data', chunk => { this.stderr = (this.stderr + chunk).slice(-65536); });
    let buffer = '';
    this.child.stdout.setEncoding('utf8');
    this.child.stdout.on('data', chunk => {
      buffer += chunk;
      let newline;
      while ((newline = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0, newline).replace(/\r$/, '');
        buffer = buffer.slice(newline + 1);
        if (!line) continue;
        try { this.accept(JSON.parse(line)); }
        catch (error) { this.fail(new Error(`Invalid Pi RPC output: ${error.message}`)); }
      }
      if (buffer.length > 4 * 1024 * 1024) this.fail(new Error('Pi RPC record exceeds 4 MiB'));
    });
  }
  accept(event) {
    this.events.push(event);
    if (event.type === 'response' && this.pending.has(event.id)) {
      const pending = this.pending.get(event.id);
      this.pending.delete(event.id);
      clearTimeout(pending.timer);
      event.success ? pending.resolve(event.data) : pending.reject(new Error(event.error ?? `Pi rejected ${event.command}`));
    }
    for (const waiter of this.waiters) if (this.events.length > waiter.after && waiter.predicate(event)) {
      clearTimeout(waiter.timer); this.waiters.delete(waiter); waiter.resolve(event);
    }
  }
  fail(error) {
    this.failure ??= error;
    for (const pending of this.pending.values()) { clearTimeout(pending.timer); pending.reject(error); }
    this.pending.clear();
    for (const waiter of this.waiters) { clearTimeout(waiter.timer); waiter.reject(error); }
    this.waiters.clear();
  }
  command(type, fields = {}) {
    if (this.failure) return Promise.reject(this.failure);
    const id = String(++this.sequence);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.pending.delete(id); reject(new Error(`Pi command timed out: ${type}. stderr: ${this.stderr}; last events: ${JSON.stringify(this.events.slice(-3))}`)); }, this.timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.child.stdin.write(`${JSON.stringify({ ...fields, id, type })}\n`);
    });
  }
  waitFor(predicate, after = 0) {
    const found = this.events.slice(after).find(predicate);
    if (found) return Promise.resolve(found);
    if (this.failure) return Promise.reject(this.failure);
    return new Promise((resolve, reject) => {
      const waiter = { predicate, after, resolve, reject };
      waiter.timer = setTimeout(() => { this.waiters.delete(waiter); reject(new Error('Pi event timed out')); }, this.timeoutMs);
      this.waiters.add(waiter);
    });
  }
  async close() {
    if (this.closed) return;
    this.child.stdin.end();
    const timer = setTimeout(() => { this.forced = true; this.child.kill(); }, 3000);
    await this.exited;
    clearTimeout(timer);
  }
}
