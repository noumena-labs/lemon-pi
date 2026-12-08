#!/usr/bin/env node
// Prints the first entry at which two Pi sessions differ, ignoring ids and timestamps. Decoding is greedy, so two
// runs of the same code repeat until some text the model was sent differs: this shows which text that was.
//   node scripts/eval/session-diff.mjs <session A> <session B>
// A session is a .jsonl file, or a directory holding one (.pi-warp/tiny-tasks/<time>/<task>-sessions).
import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';

const text = parts => typeof parts === 'string' ? parts : parts.map(part => part.text ?? part.thinking ?? '').join('');

/** What an entry said, without what differs between any two runs; nothing for an entry that says nothing. */
function said(entry) {
  if (entry.type === 'compaction') return `compaction kept=${entry.firstKeptEntryId ? 'yes' : 'no'}\n${entry.summary}`;
  if (entry.type === 'custom_message') return `custom ${JSON.stringify(entry.content)}`;
  if (entry.type !== 'message') return undefined;
  const message = entry.message;
  if (message.role === 'assistant') return `assistant ${message.stopReason} ${message.content.map(part => part.type === 'toolCall' ? `CALL ${part.name} ${JSON.stringify(part.arguments)}` : `${part.type}:${part.text ?? part.thinking ?? ''}`).join('\n')}`;
  if (message.role === 'toolResult') return `result ${message.toolName}${message.isError ? ' ERROR' : ''} ${text(message.content)}`;
  return `${message.role} ${text(message.content)}`;
}

function load(session) {
  const file = statSync(session).isDirectory() ? readdirSync(session).filter(name => name.endsWith('.jsonl')).map(name => path.join(session, name))[0] : session;
  if (!file) throw new Error(`No .jsonl session in ${session}`);
  return readFileSync(file, 'utf8').split('\n').filter(Boolean).map(line => said(JSON.parse(line))).filter(entry => entry !== undefined);
}

const [first, second] = process.argv.slice(2);
if (!first || !second) {
  console.error('Usage: node scripts/eval/session-diff.mjs <session A> <session B>');
  process.exit(2);
}
const a = load(first), b = load(second);
let at = 0;
while (at < a.length && at < b.length && a[at] === b[at]) at++;
if (at === a.length && at === b.length) console.log(`${a.length} entries each: identical`);
else {
  const left = a[at] ?? '(end)', right = b[at] ?? '(end)';
  let char = 0;
  while (char < left.length && char < right.length && left[char] === right[char]) char++;
  const around = entry => JSON.stringify(entry.slice(Math.max(0, char - 300), char + 400));
  console.log(`${a.length} and ${b.length} entries: first difference at entry ${at}, character ${char}`);
  console.log(`A: …${around(left)}`);
  console.log(`B: …${around(right)}`);
  process.exitCode = 1;
}
