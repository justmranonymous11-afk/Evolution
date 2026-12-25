/** Sentences with a time and a source. */
export interface Cue {
  at: number
  /** Null: its source has not answered, so there is no sentence. */
  text: () => string | null
  /** Runs when the sentence is said. */
  with?: () => void
}

/** Says each sentence once, at its time. One whose source is silent is left out, not said later. */
export class Script {
  private readonly cues: Cue[]
  private next = 0

  constructor(cues: Cue[]) {
    this.cues = cues.toSorted((a, b) => a.at - b.at)
  }

  get done(): boolean {
    return this.next >= this.cues.length
  }

  /** At least one sentence was due, and none of those to come has a source. */
  get silent(): boolean {
    return this.next > 0 && this.cues.slice(this.next).every((c) => c.text() === null)
  }

  /** `t` milliseconds after the start of the script. */
  step(t: number, say: (sentence: string) => void): void {
    while (!this.done && t >= this.cues[this.next].at) {
      const cue = this.cues[this.next++]
      const text = cue.text()
      // After a pause of the page only the newest of the sentences that are due is said.
      if (text === null || (!this.done && t >= this.cues[this.next].at)) continue
      say(text)
      cue.with?.()
    }
  }
}
