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

export async function assertNoActivePi(agentDir: string): Promise<void> {
  let names: string[];
  try { names = await readdir(path.join(agentDir, 'extensions')); }
  catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return; throw error; }
  for (const name of names) {
    const match = /^\.warp-pi-(\d+)\.active$/.exec(name);
    if (!match) continue;
    const pid = Number(match[1]);
    try {
      process.kill(pid, 0);
      throw new Error(`Pi process ${pid} is active for ${agentDir}. Close it before GPU fitting, then retry. After shell edits, run /warp config reload in Pi.`);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ESRCH') {
        await unlink(marker(agentDir, pid)).catch(() => {});
        continue;
      }
      throw error;
    }
  }
}
