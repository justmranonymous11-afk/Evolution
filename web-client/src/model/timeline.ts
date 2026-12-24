/**
 * Playback clock over streamed states. Frames arrive in bursts, so the picture runs one burst
 * behind the newest frame and moves only between two states that were actually received.
 */
export interface Keyed {
  tick: number
}

export interface Span<T> {
  from: T
  to: T
  /** Position between `from` and `to`, 0-1. */
  t: number
}

const KEEP = 6
/** Lag beyond this many bursts is caught up smoothly instead of growing. */
const MAX_LAG = 1.6

export class Timeline<T extends Keyed> {
  private states: T[] = []
  private arrivals: number[] = []
  private head = 0
  private last = 0
  private rate = 0

  /** Returns false when the state does not advance the world. */
  push(state: T, now: number): boolean {
    const newest = this.states.at(-1)
    if (newest && state.tick < newest.tick) this.clear() // another world or a rewind
    else if (newest && state.tick === newest.tick) {
      this.states[this.states.length - 1] = state
      return false
    }
    this.advance(now)
    if (this.states.length === 0) this.head = state.tick
    this.states.push(state)
    this.arrivals.push(now)
    if (this.states.length > KEEP) {
      this.states.shift()
      this.arrivals.shift()
    }
    const n = this.states.length
    if (n > 1) {
      const seconds = Math.max((this.arrivals[n - 1] - this.arrivals[0]) / 1000, 1e-3)
      this.rate = (this.states[n - 1].tick - this.states[0].tick) / seconds
    }
    return true
  }

  clear(): void {
    this.states = []
    this.arrivals = []
    this.rate = 0
  }

  get newest(): T | null {
    return this.states.at(-1) ?? null
  }

  /** Where the playhead is. */
  get tick(): number {
    return this.head
  }

  /** Speed at which frames arrive here, ticks per wall second: sets the pace of the playhead only. */
  get ticksPerSecond(): number {
    return this.rate
  }

  /** Move the playhead to `now` and return its tick. */
  advance(now: number): number {
    const dt = Math.max(0, now - this.last) / 1000
    this.last = now
    const n = this.states.length
    if (n < 2) return this.head
    const newest = this.states[n - 1].tick
    const burst = newest - this.states[n - 2].tick
    const lag = newest - this.head
    if (lag > (KEEP - 1) * burst) this.head = this.states[n - 2].tick
    const speed = this.rate * (lag > MAX_LAG * burst ? 1.25 : 1)
    this.head = Math.min(newest, Math.max(this.states[0].tick, this.head + speed * dt))
    return this.head
  }

  /** The two streamed states around the playhead. */
  sample(): Span<T> | null {
    const n = this.states.length
    if (n === 0) return null
    let i = n - 1
    while (i > 0 && this.states[i].tick > this.head) i--
    const from = this.states[i]
    const to = this.states[Math.min(i + 1, n - 1)]
    const width = to.tick - from.tick
    return { from, to, t: width > 0 ? Math.min(1, Math.max(0, (this.head - from.tick) / width)) : 0 }
  }
}
