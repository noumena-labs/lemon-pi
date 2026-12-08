#!/usr/bin/env node
// The opening every stock Pi conversation sends a Warp model, as a Warp chat request: Pi's coding
// tools in the order Pi offers them, and the part of Pi's system prompt every install and project
// shares (the preamble, tools and rules sections). A Forge package bakes the state of that opening
// into its artifact (`[serving.prefix] opening = "…"`), so a first turn does not prefill it.
//
//   node scripts/maintainer/pi-opening.mjs <opening.json> [<request.json>]
//
// The second file is one complete first turn as lemon-pi sends it — the rest of Pi's system prompt
// for this checkout and a user message after the opening — for checking that a real request opens
// with the baked prompt. Built from the Pi this checkout pins, through the functions Pi itself
// assembles its prompt with; another Pi version may render a different opening, which costs a
// cold prefill, never a different answer.
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [openingPath, requestPath] = process.argv.slice(2);
if (!openingPath) {
  console.error('usage: node scripts/maintainer/pi-opening.mjs <opening.json> [<request.json>]');
  process.exit(2);
}
// Pi exports its tool definitions but not its prompt builder, so both are read from the package's
// own modules.
const core = join(dirname(fileURLToPath(import.meta.resolve('@earendil-works/pi-coding-agent'))), 'core');
const { createCodingToolDefinitions } = await import(pathToFileURL(join(core, 'tools', 'index.js')).href);
const { buildSystemPromptSections } = await import(pathToFileURL(join(core, 'system-prompt.js')).href);
const { VERSION } = await import('@earendil-works/pi-coding-agent');

const cwd = process.cwd();
const definitions = createCodingToolDefinitions(cwd);
const sections = buildSystemPromptSections({
  cwd,
  selectedTools: definitions.map(tool => tool.name),
  toolSnippets: Object.fromEntries(definitions.filter(tool => tool.promptSnippet).map(tool => [tool.name, tool.promptSnippet])),
  toolGuidelines: Object.fromEntries(definitions.map(tool => [tool.name, tool.promptGuidelines ?? []])),
});
// What lemon-pi sends for each tool (src/provider/tools.ts).
const tools = definitions.map(tool => ({ name: tool.name, description: tool.description, parameters: JSON.parse(JSON.stringify(tool.parameters)) }));
// Pi joins its sections with a blank line (pi-ai getSystemMessageText). `docs` names install paths
// and everything after it is per project, so the shared opening ends with `rules`.
const join2 = parts => parts.join('\n\n');
const shared = join2(['preamble', 'tools', 'rules'].map(name => sections[name]));
const opening = { pi: VERSION, messages: [{ role: 'system', content: shared }], tools, reasoning: true };
writeFileSync(openingPath, `${JSON.stringify(opening, null, 2)}\n`);
console.log(`${openingPath}: Pi ${VERSION}, ${tools.length} tools, ${shared.length} system characters`);

if (requestPath) {
  const request = {
    messages: [
      { role: 'system', content: join2(Object.values(sections)) },
      { role: 'user', content: 'What does this repository do? Answer in two sentences.' },
    ],
    tools,
    reasoning: true,
  };
  writeFileSync(requestPath, `${JSON.stringify(request, null, 2)}\n`);
  console.log(`${requestPath}: ${request.messages[0].content.length} system characters`);
}
