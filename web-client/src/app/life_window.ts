/** The window of organisms the server streams, kept over the place in view. */
import { cellGrid } from '../geo/icosphere'
import { dot } from '../geo/vec'
import type { LifeState } from '../model/types'
import { type CellCensus, type Census, cellRange, PAGE, servedAround } from '../net/census'
import type { PacketStream, StreamRequest } from '../net/stream'
import { Channel } from '../wire/gns3'

/** Life this far from the middle of the picture still belongs to it, metres. */
const NEAR_M = 12

export class LifeWindow {
  /** The frames of the window asked for last have not arrived yet. */
  waiting = false
  /** While set, the window stays over this cell whatever the picture shows. */
  held: number | null = null
  private readonly world: number
  private readonly open: (request: StreamRequest) => PacketStream
  private stream: PacketStream | null = null
  /** Whether the server can put the window around a cell; null until a frame shows it. */
  private seeksCells: boolean | null = null
  /** The populated cell the window was last asked for. */
  private sought: CellCensus | null = null
  private aimed = -1

  constructor(world: number, open: (request: StreamRequest) => PacketStream) {
    this.world = world
    this.open = open
  }

  /** Put the window over the life nearest to `cell`, unless it is there already. */
  aim(cell: number, census: Census | null, newest: LifeState | null): void {
    if (!census || cell === this.aimed) return
    this.aimed = cell
    const entry = nearestLife(census, cell, NEAR_M)
    const target = entry?.cell ?? cell
    const { stream } = this
    if (stream && stream.state !== 'refused' && !this.waiting) {
      const [lo, hi] = cellRange(newest?.creatures.values() ?? [])
      if (lo < target && target < hi) return
    }
    const base = { world: this.world, channel: Channel.Macro, count: PAGE }
    const middle = entry ? entry.offset + entry.creatures.length / 2 : 0
    const start = Math.round(Math.max(0, Math.min(middle - PAGE / 2, census.population - PAGE)))
    const request = this.seeksCells === false ? { ...base, start } : { ...base, start: 0, aoiCell: target }
    this.sought = entry
    if (stream) {
      this.waiting = true
      stream.retarget(request)
    } else this.stream = this.open(request)
  }

  /** Ask again even for the cell the window was last put over, for example after a new count. */
  again(): void {
    this.aimed = -1
  }

  /** The world is gone: the stream was closed by its owner. */
  forget(): void {
    this.stream = null
    this.aimed = -1
    this.waiting = false
  }

  /**
   * What to do with a frame of life. `skip`: this server ignored the cell and sent the start of its
   * list, so the window was asked for again by position. `cut`: it shows another place than the last
   * frame, so there is nothing to interpolate between the two.
   */
  take(state: LifeState, census: Census | null): 'next' | 'cut' | 'skip' {
    if (this.sought && this.seeksCells === null) {
      this.seeksCells = servedAround(this.sought, state.creatures.values())
      if (this.seeksCells === false) {
        this.waiting = true
        this.again()
        this.aim(this.sought.cell, census, null)
        return 'skip'
      }
    }
    const cut = this.waiting
    this.waiting = false
    return cut ? 'cut' : 'next'
  }
}

/** The counted cell with life nearest to `cell`, itself included, within `reachM` along the ground. */
export function nearestLife(census: Census, cell: number, reachM: number, radiusM = 80): CellCensus | null {
  const here = census.cells.get(cell)
  if (here) return here
  const { body } = cellGrid()
  let best: CellCensus | null = null
  let near = Math.cos(reachM / radiusM)
  for (const c of census.cells.values()) {
    const d = dot(body[c.cell].up, body[cell].up)
    if (d > near) {
      near = d
      best = c
    }
  }
  return best
}
