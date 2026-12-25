/** Times that are counted in small steps, so that a page that stood still does not count its pause. */

/** The most that one step adds: a hidden tab or a slow picture is not time in which somebody looked or waited. */
export const MOST_STEP_MS = 500

export class Steps {
  private at: number | null = null

  /** Milliseconds since the last call, at most `MOST_STEP_MS`. */
  passed(now: number): number {
    const ms = this.at === null ? 0 : Math.min(Math.max(now - this.at, 0), MOST_STEP_MS)
    this.at = now
    return ms
  }
}

/** How long the picture has stood near the bodies of one place. */
export class Stay {
  ms = 0
  private cell: number | null = null
  private byPerson = false

  /** `cell`: the place in view while a body is near, else null. It begins anew at another place, and when a person takes over. */
  step(cell: number | null, byPerson: boolean, passedMs: number): number {
    const same = cell !== null && cell === this.cell && (this.byPerson || !byPerson)
    this.ms = same ? this.ms + passedMs : 0
    this.cell = cell
    this.byPerson = byPerson
    return this.ms
  }
}
