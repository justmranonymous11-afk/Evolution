/**
 * Where life is. The macro stream sends a window over organisms sorted by cell, so one pass over
 * all windows tells which offset shows which cell, and which cells hold the richest bodies.
 */
import { CELLS, cellGrid } from '../geo/icosphere'
import { dot, type V3 } from '../geo/vec'
import { adaptV2 } from '../model/adapter_v2'
import type { Creature } from '../model/types'
import { Channel } from '../wire/gns3'
import { fetchPacket } from './stream'

/** Largest window the server sends. */
export const PAGE = 512

export interface CellCensus {
  cell: number
  /** Offset of the cell's first organism in the server's order. */
  offset: number
  creatures: Creature[]
}

export interface Census {
  tick: number
  population: number
  cells: Map<number, CellCensus>
  /** Anchored flora per cell. */
  flora: Map<number, number>
}

/** Pages asked for at a time. */
const AT_ONCE = 6

export async function takeCensus(world: number): Promise<Census> {
  const seen = new Set<bigint>()
  const cells = new Map<number, CellCensus>()
  // Every frame lists all anchored flora, whichever organisms it holds.
  const anchors = new Map<number, number>()
  let tick = 0
  for (let start = 0; ; start += AT_ONCE * PAGE) {
    const pages = await Promise.all(Array.from({ length: AT_ONCE }, async (_, k) => {
      const from = start + k * PAGE
      const update = adaptV2(await fetchPacket({ world, channel: Channel.Macro, start: from, count: PAGE }))
      if (update?.kind !== 'life') throw new Error('expected a macro frame')
      return { from, state: update.state }
    }))
    for (const { from, state } of pages) {
      tick = Math.max(tick, state.tick)
      for (const f of state.flora) anchors.set(f.id, f.cell)
      let i = 0
      for (const c of state.creatures.values()) {
        const entry = cells.get(c.cell) ?? { cell: c.cell, offset: from + i, creatures: [] }
        cells.set(c.cell, entry)
        // Births between two pages shift the window, so an organism can appear twice.
        if (!seen.has(c.id)) entry.creatures.push(c)
        seen.add(c.id)
        i++
      }
    }
    if (pages.some((p) => p.state.creatures.size < PAGE)) break
  }
  const flora = new Map<number, number>()
  for (const cell of anchors.values()) flora.set(cell, (flora.get(cell) ?? 0) + 1)
  return { tick, population: seen.size, cells, flora }
}

/** Branching pattern of a body: the parent list, which is the same for equal body plans. */
export const planKey = (c: Creature): string => c.parents.join(',')

/** Bodies this close together fit in one picture, metres. */
export const PATCH_M = 0.2

/**
 * How much there is to see in the liveliest patch of a cell: many-node bodies, different body plans,
 * and light. Uses only streamed values, so a different world picks a different cell. `slope` is the
 * tangent of the bed angle there: level ground lets the eye look past the bodies into open water.
 */
export function sceneScore(c: CellCensus, elevationM: number, seaLevelM: number, subsolar: V3, slope = 0): number {
  const depth = seaLevelM - elevationM
  if (depth < 0.3) return 0
  const large = c.creatures.filter((k) => k.parents.length >= 6)
  let patch = 0
  for (const at of large) {
    const plans = new Set<string>()
    let bodies = 0
    for (const k of large) {
      if (Math.hypot(k.nodes[0] - at.nodes[0], k.nodes[1] - at.nodes[1], k.nodes[2] - at.nodes[2]) > PATCH_M) continue
      plans.add(planKey(k))
      bodies += Math.min(k.parents.length, 24) / 12
    }
    patch = Math.max(patch, Math.sqrt(bodies) * plans.size)
  }
  const sun = Math.max(0, dot(cellGrid().body[c.cell].up, subsolar))
  return patch * (0.05 + sun) * Math.exp(-depth / 12 - (slope / 0.3) ** 2)
}

/** Height of the lowest point of a body, metres. `nodes`: x, y, z and radius of each part. */
export function lowestPoint(nodes: ArrayLike<number>): number {
  let z = Infinity
  for (let i = 0; i < nodes.length; i += 4) z = Math.min(z, nodes[i + 2] - nodes[i + 3])
  return z
}

/** Median height of the lowest point of each body above the streamed bed, metres. */
export function heightAboveBed(c: CellCensus, elevationM: number): number {
  const low = c.creatures.map((k) => lowestPoint(k.nodes) - elevationM).sort((a, b) => a - b)
  return low[low.length >> 1] ?? 0
}

/** Lowest and highest cell in a frame of organisms, which the server sends in cell order. */
export function cellRange(creatures: Iterable<Creature>): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const c of creatures) {
    lo = Math.min(lo, c.cell)
    hi = Math.max(hi, c.cell)
  }
  return [lo, hi]
}

/**
 * Whether a frame asked for around `entry` was in fact taken there. Null when the frame holds the
 * cell but would do so anyway, because the cell is near the start of the list.
 */
export function servedAround(entry: CellCensus, creatures: Iterable<Creature>): boolean | null {
  if (cellRange(creatures)[1] < entry.cell) return false
  return entry.offset < 2 * PAGE ? null : true
}

export function rankScenes(
  census: Census, elevationM: Float64Array, seaLevelM: number, subsolar: V3, slope: (cell: number) => number,
): CellCensus[] {
  return [...census.cells.values()]
    .filter((c) => c.cell < CELLS)
    .map((c) => ({ c, score: sceneScore(c, elevationM[c.cell], seaLevelM, subsolar, slope(c.cell)) }))
    .filter((s) => s.score > 0)
    .sort((a, b) => b.score - a.score || a.c.cell - b.c.cell)
    .map((s) => s.c)
}
