/**
 * The server's own tick and speed, from `/api/health`. The browser times a request outside the
 * page's thread, so a page that is busy drawing still reads the right speed.
 */
import { health, type WorldHead } from './api'

const EVERY_MS = 5000
/** Speed is averaged over this long. */
const WINDOW_MS = 90_000
/** A shorter record says little about speed. */
const LEAST_MS = 8000

export class WorldClock {
  /** Worlds the server has; null until it answers. */
  heads: WorldHead[] | null = null
  /** Requests in a row without an answer. */
  failures = 0
  /** Two answers in a row had a higher tick, so the world goes on by itself. */
  went = false
  private readonly world: number
  private readonly onAnswer: () => void
  private samples: { tick: number; at: number }[] = []

  constructor(world: number, onAnswer: () => void = () => {}) {
    this.world = world
    this.onAnswer = onAnswer
  }

  start(): void {
    const poll = async (): Promise<void> => {
      try {
        const { heads, at } = await health()
        this.failures = 0
        this.heads = heads
        const head = heads.find((h) => h.id === this.world)
        if (head) this.record(head.tick, at)
      } catch {
        this.failures++
      }
      this.onAnswer()
      setTimeout(poll, EVERY_MS)
    }
    void poll()
  }

  /** The world was at `tick` at `at`, milliseconds of `performance.now()`. */
  record(tick: number, at: number): void {
    const last = this.samples.at(-1)
    if (last && (tick < last.tick || at <= last.at)) this.samples = []
    else if (last && tick > last.tick) this.went = true
    this.samples.push({ tick, at })
    while (at - this.samples[0].at > WINDOW_MS) this.samples.shift()
  }

  get head(): WorldHead | null {
    return this.heads?.find((h) => h.id === this.world) ?? null
  }

  get name(): string {
    return this.head?.name ?? ''
  }

  /** The server has answered and does not have this world. */
  get missing(): boolean {
    return this.heads !== null && !this.heads.some((h) => h.id === this.world)
  }

  /** Ticks per second, or null while the record is too short. */
  get ticksPerSecond(): number | null {
    if (this.head?.paused || this.head?.stopped) return 0
    const [first, last] = [this.samples[0], this.samples.at(-1)]
    if (!first || !last || last.at - first.at < LEAST_MS) return null
    return (last.tick - first.tick) / ((last.at - first.at) / 1000)
  }

  /** Where the world should be by now; null before the first answer. */
  tickAt(now: number): number | null {
    const last = this.samples.at(-1)
    if (!last) return null
    // An old answer is not stretched without limit: the world may have stopped since.
    const since = Math.min(Math.max(now - last.at, 0), 3 * EVERY_MS)
    return last.tick + ((this.ticksPerSecond ?? 0) * since) / 1000
  }
}
