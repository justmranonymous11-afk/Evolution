/** The numbers of the world as a whole: from `/api/status`, or on a server without it from the count of places. */
import type { Held } from './words'
import { ask, type Status } from '../net/api'
import { type Answer } from '../net/contract'

const STATUS_EVERY_MS = 5_000
const CELLS_EVERY_MS = 15_000
/** A server without an address is asked again this rarely, in case it was replaced by a newer one. */
const ABSENT_MS = 300_000

export class Vitals {
  status: Status | null = null
  /** Awake bodies in each place. */
  cells: Answer<'GET /api/cells/{world}'> | null = null
  private readonly world: number
  private readonly changed: () => void
  private statusAt = -Infinity
  private cellsAt = -Infinity
  private statusWait = 0
  private busy = 0

  constructor(world: number, changed: () => void) {
    this.world = world
    this.changed = changed
  }

  /** Ask for what is out of date. Call often. */
  poll(now: number): void {
    if (this.busy > 0) return
    if (now - this.statusAt >= this.statusWait) {
      this.statusAt = now
      void this.run(async () => {
        const r = await ask('GET /api/status/{world}', { world: this.world })
        this.statusWait = !r.ok && (r.why === 'absent' || r.why === 'unreadable') ? ABSENT_MS : STATUS_EVERY_MS
        if (r.ok) this.status = r.value
        else if (r.why !== 'lost') this.status = null
      })
    }
    if (now - this.cellsAt >= CELLS_EVERY_MS) {
      this.cellsAt = now
      void this.run(async () => {
        const r = await ask('GET /api/cells/{world}', { world: this.world })
        if (r.ok) this.cells = r.value
      })
    }
  }

  /** What is known is about a world that has ended: ask at once. */
  renew(): void {
    this.status = null
    this.cells = null
    this.statusAt = -Infinity
    this.cellsAt = -Infinity
  }

  private async run(work: () => Promise<void>): Promise<void> {
    this.busy++
    try {
      await work()
    } finally {
      this.busy--
    }
    this.changed()
  }

  /** The newest count of those awake and dormant; null until either source has answered. */
  get held(): Held | null {
    const { status, cells } = this
    if (status) return { tick: status.tick, living: status.living, dormant: status.dormant }
    return cells && { tick: cells.tick, living: cells.total_organisms, dormant: null }
  }
}
