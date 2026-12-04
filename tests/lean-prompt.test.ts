import { expect, it } from 'vitest';
import { leanPrompt, leanTools, registerLeanPrompt } from '../src/provider/lean-prompt.js';
import { model } from './fixtures.js';

it('gives a tiny Warp window a short prompt in place of Pi\'s, unless the user set their own', () => {
  type Handler = (event: { systemPromptOptions: { customPrompt?: string } }, ctx: unknown) => void;
  let handler: Handler | undefined;
  const models: Record<string, typeof model> = { tiny: { ...model, id: 'tiny', contextWindow: 6144 }, small: { ...model, id: 'small', contextWindow: 24576 } };
  registerLeanPrompt({ on: ((name: string, registered: Handler) => { if (name === 'before_agent_start') handler = registered; }) } as never, id => models[id]);
  // Pi renders a custom prompt in place of its own preamble, tools, rules and docs (tiny-window.test.ts sees the result).
  const run = (id: string, customPrompt?: string, provider = 'warp') => {
    const event = { systemPromptOptions: customPrompt ? { customPrompt } : {} as { customPrompt?: string } };
    handler!(event, { model: { provider, id } });
    return event.systemPromptOptions.customPrompt;
  };
  expect(run('tiny')).toBe(leanPrompt(6144));
  expect(leanPrompt(6144, 'linux').length).toBeLessThanOrEqual(1500);
  expect(leanPrompt(6144)).toContain('A new file over about 61 lines does not fit one tool call. Write its outline first');
  expect(leanPrompt(6144)).toContain('To find something in a file, search for it (grep -n) before you read the file through.');
  // Only on Windows does the shell differ from what a model assumes of a tool named bash.
  const shell = 'bash: a Unix shell on Windows. Use rm, cp and ls, not del, copy or dir. Keep scratch files in the working directory with relative paths, not in /tmp.';
  expect(leanPrompt(6144, 'win32').split('\n')).toContain(shell);
  expect(leanPrompt(6144, 'win32').length).toBeLessThanOrEqual(1650);
  expect(leanPrompt(6144, 'linux')).not.toContain('Windows'); expect(leanPrompt(6144, 'darwin')).toBe(leanPrompt(6144, 'linux'));
  // The prompt is about working in a small window, whatever the task: it names no language and no kind of program.
  expect(leanPrompt(6144)).not.toMatch(/canvas|game|pixel|px\/s|listener|keys|mouse|frames|HTML|function name/i);
  expect(run('tiny', 'My own prompt.')).toBe('My own prompt.');
  expect(run('small')).toBeUndefined(); expect(run('tiny', undefined, 'openai')).toBeUndefined();
});

it('declares Pi\'s built-in tools briefly with their schemas intact', () => {
  const tools = [
    { name: 'edit', description: 'Edit a single file using exact text replacement. '.repeat(6), parameters: { type: 'object', required: ['path', 'edits'], properties: {
      path: { type: 'string', description: 'Path to the file to edit' },
      edits: { type: 'array', description: 'One or more replacements', items: { type: 'object', required: ['oldText', 'newText'], properties: { oldText: { type: 'string', description: 'Exact text' }, newText: { type: 'string', description: 'New text' } } } } } } },
    { name: 'deploy', description: 'A tool of the user\'s own.', parameters: { type: 'object', properties: { target: { type: 'string', description: 'Where' } } } },
  ];
  const [edit, deploy] = leanTools(tools);
  expect(edit).toEqual({ name: 'edit', description: 'Edit a file: each edits[i].oldText must match the file exactly, once; it is replaced by newText.', parameters: { type: 'object', required: ['path', 'edits'], properties: {
    path: { type: 'string' }, edits: { type: 'array', items: { type: 'object', required: ['oldText', 'newText'], properties: { oldText: { type: 'string' }, newText: { type: 'string' } } } } } } });
  expect(deploy).toBe(tools[1]);
});
