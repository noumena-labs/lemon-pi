import { mkdir, readdir, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';

const marker = (agentDir: string, pid: number) => path.join(agentDir, 'extensions', `.warp-pi-${pid}.active`);

/** Mark an active Pi process so an out-of-process command does not fit a second GPU model. */
export async function markPiActive(agentDir: string): Promise<() => Promise<void>> {
  const filename = marker(agentDir, process.pid);
  await mkdir(path.dirname(filename), { recursive: true });
  await writeFile(filename, String(process.pid));
  return async () => { await unlink(filename).catch(error => { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error; }); };
}

/** Live Pi processes, other than this one, that have marked this agent directory; stale markers are removed. */
export async function activePiProcesses(agentDir: string, self = process.pid): Promise<number[]> {
  let names: string[];
  try { names = await readdir(path.join(agentDir, 'extensions')); }
  catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return []; throw error; }
  const active: number[] = [];
  for (const name of names) {
    const match = /^\.warp-pi-(\d+)\.active$/.exec(name);
    if (!match) continue;
    const pid = Number(match[1]);
    if (pid === self) continue;
    try { process.kill(pid, 0); active.push(pid); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ESRCH') throw error;
      await unlink(marker(agentDir, pid)).catch(() => {});
    }
  }
  return active;
}

export async function assertNoActivePi(agentDir: string): Promise<void> {
  const [pid] = await activePiProcesses(agentDir, -1);
  if (pid !== undefined) throw new Error(`Pi process ${pid} is active for ${agentDir}. Close it before GPU fitting, then retry. A running Pi picks up shell edits on its next /warp command.`);
}
