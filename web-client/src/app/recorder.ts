/** Keeps the last streamed frames of the place in view and plays them again at the speed of life. */
import { bodyLength } from '../hud/diagram'
import type { Creature, LifeState } from '../model/types'
import { type Span as Between, Timeline } from '../model/timeline'
import { type Playback, reading, type Span, TICKS_PER_SECOND } from '../sheets/host'

const HELD_TICKS = 512
/** Frames closer together than this are not kept: the picture goes smoothly from one to the next. */
const APART_TICKS = 2

export interface Moved {
  moved: number
  of: number
}

export class Recorder {
  readonly held = reading<Span | null>(null, (a, b) => a === b || (a !== null && b !== null && a.from_tick === b.from_tick && a.to_tick === b.to_tick))
  private states: LifeState[] = []
  private place = -1

  /** `cells`: the places in view, the first in its middle. Another place starts a new recording. */
  push(state: LifeState, cells: readonly number[]): void {
    if (cells[0] !== this.place) this.clear()
    this.place = cells[0]
    const last = this.states.at(-1)
    if (last && state.tick < last.tick) this.states = []
    if (last && state.tick >= last.tick && state.tick < last.tick + APART_TICKS) return
    const near = new Set(cells)
    this.states.push({ tick: state.tick, flora: [], creatures: new Map([...state.creatures].filter(([, c]) => near.has(c.cell))) })
    while (state.tick - this.states[0].tick > HELD_TICKS) this.states.shift()
    this.held.set(this.states.length < 2 ? null : { from_tick: this.states[0].tick, to_tick: state.tick })
  }

  /**
   * How many of `ids` moved by more than a tenth of their length in the last `ticks`, or into another
   * place, and of how many that is known; null while fewer ticks are held.
   */
  moved(ids: readonly bigint[], ticks: number): Moved | null {
    const now = this.states.at(-1)
    const then = this.states.findLast((s) => now !== undefined && now.tick - s.tick >= ticks)
    if (!now || !then) return null
    const known = ids.map((id) => [then.creatures.get(id), now.creatures.get(id)] as const).filter(([a, b]) => a && b) as [Creature, Creature][]
    // Whoever is in another place now has moved.
    const moved = known.filter(([a, b]) => a.cell !== b.cell
      || Math.hypot(b.nodes[0] - a.nodes[0], b.nodes[1] - a.nodes[1], b.nodes[2] - a.nodes[2]) > bodyLength(b.nodes) / 10)
    return { moved: moved.length, of: known.length }
  }

  clear(): void {
    this.states = []
    this.place = -1
    this.held.set(null)
  }

  /** The frames of `span`, or null when they are not all held. */
  cut(span: Span): Recording | null {
    const h = this.held.value
    if (!h || span.from_tick < h.from_tick || span.to_tick > h.to_tick || span.to_tick <= span.from_tick) return null
    const from = this.states.findLastIndex((s) => s.tick <= span.from_tick)
    const to = this.states.findIndex((s) => s.tick >= span.to_tick)
    return new Recording(this.states.slice(from, to + 1), span)
  }
}

/** A timeline whose playhead runs with the clock on the wall, `TICKS_PER_SECOND` ticks a second. */
export class Recording extends Timeline<LifeState> implements Playback {
  readonly span: Span
  readonly at_tick
  readonly done: Promise<boolean>
  private readonly frames: LifeState[]
  private started: number | null = null
  private settle: (whole: boolean) => void = () => {}
  /** Called once when it is over, however it ended. */
  ended: () => void = () => {}

  constructor(frames: LifeState[], span: Span) {
    super()
    this.frames = frames
    this.span = span
    this.at_tick = reading(span.from_tick)
    this.done = new Promise((resolve) => { this.settle = resolve })
  }

  override get newest(): LifeState {
    return this.frames[this.frames.length - 1]
  }

  override get tick(): number {
    return this.at_tick.value
  }

  override advance(now: number): number {
    this.started ??= now
    const { from_tick, to_tick } = this.span
    const at = Math.min(to_tick, from_tick + ((now - this.started) / 1000) * TICKS_PER_SECOND)
    this.at_tick.set(at)
    if (at >= to_tick) this.end(true)
    return at
  }

  override sample(): Between<LifeState> {
    const at = this.at_tick.value
    const i = Math.max(0, this.frames.findLastIndex((s) => s.tick <= at))
    const from = this.frames[i]
    const to = this.frames[Math.min(i + 1, this.frames.length - 1)]
    const width = to.tick - from.tick
    return { from, to, t: width > 0 ? Math.min(1, Math.max(0, (at - from.tick) / width)) : 0 }
  }

  stop(): void {
    this.end(false)
  }

  private end(whole: boolean): void {
    this.settle(whole)
    this.ended()
    this.ended = () => {}
  }
}
