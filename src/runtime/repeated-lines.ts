/** A shorter line, such as a brace or a blank one, repeats in sound reasoning too. */
const leastChars = 20;
/** How often each line has come before it counts as a repeat, and how many repeats in a row make a loop. */
const timesSeen = 3, linesInARow = 5;

/** Finds reasoning that repeats itself as it streams: a block of lines coming back, not one odd line. */
export class RepeatedLines {
  private readonly lines = new Map<string, { times: number; end: number }>();
  private rest = '';
  private end = 0;
  private streak = 0;
  private first = 0;

  /** Adds streamed text. Once the lines loop, returns the characters up to where they were first written. */
  add(delta: string): number | undefined {
    const lines = (this.rest + delta).split('\n');
    this.rest = lines.pop()!;
    for (const raw of lines) {
      this.end += raw.length + 1;
      const text = raw.trim();
      if (text.length <= leastChars) continue;
      const line = this.lines.get(text) ?? { times: 0, end: this.end };
      line.times++;
      this.lines.set(text, line);
      if (line.times < timesSeen) { this.streak = 0; continue; }
      // The latest first writing in the streak: a common line may have come up long before the loop.
      this.first = this.streak++ ? Math.max(this.first, line.end) : line.end;
      if (this.streak >= linesInARow) return this.first;
    }
    return undefined;
  }
}
