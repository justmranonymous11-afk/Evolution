/** Finds the places of the "Go to" list in the newest frames and the last count, never from a stored list. */
import { CELLS, cellGrid } from '../geo/icosphere'
import { dot, type V3 } from '../geo/vec'
import type { GeologyState, PlanetState } from '../model/types'
import type { CellCensus, Census } from '../net/census'

export type SiteKind = 'sunlit_water' | 'vents' | 'shore' | 'unseen'

export interface Site {
  cell: number
  /** Bodies awake there at the last count. */
  bodies: number
  /** Metres of water; negative above the sea. */
  depthM: number
}

export interface Known {
  planet: PlanetState
  geology: GeologyState
  subsolar: V3
  census: Census
  /** Populated places worth a visit, best first. */
  scenes: CellCensus[]
  /** Visits on record per place; null while the log has not answered. */
  visits: number[] | null
}

/** Cosine of the star's height from which a place counts as lit. */
const LIT = 0.3
/** Water with enough light for a reef, metres. */
const SHALLOW_M = 12

/** The best cell by `score`; null when none has one. */
function best(score: (cell: number) => number | null): number | null {
  let at: number | null = null
  let top = -Infinity
  for (let i = 0; i < CELLS; i++) {
    const s = score(i)
    if (s !== null && s > top) {
      top = s
      at = i
    }
  }
  return at
}

/** Null when this world has no such place now, or when the source has not answered. */
export function findSite(kind: SiteKind, k: Known): Site | null {
  const { body, neighbors } = cellGrid()
  const { elevationM } = k.planet.fields
  const depth = (i: number): number => k.planet.seaLevelM - elevationM[i]
  const bodies = (i: number): number => k.census.cells.get(i)?.creatures.length ?? 0
  const sun = (i: number): number => dot(body[i].up, k.subsolar)
  const site = (cell: number | null): Site | null => cell === null ? null : { cell, bodies: bodies(cell), depthM: depth(cell) }
  switch (kind) {
    case 'sunlit_water': {
      const scene = k.scenes.find((s) => sun(s.cell) > LIT && depth(s.cell) < SHALLOW_M)
      return site(scene?.cell ?? best((i) => depth(i) > 0.5 && depth(i) < SHALLOW_M && sun(i) > LIT
        ? Math.min(bodies(i), 40) / 10 + sun(i) - depth(i) / SHALLOW_M : null))
    }
    case 'vents':
      return site(best((i) => k.geology.vent[i] === 0 || depth(i) <= 0 ? null : Math.min(bodies(i), 60) / 60 + depth(i) / 200))
    case 'shore':
      return site(best((i) => {
        const above = -depth(i)
        if (above <= 0) return null
        const water = neighbors[i].filter((n) => depth(n) > 0)
        // A level beach in the light, with life in the water beside it, and a river if there is one.
        return water.length === 0 ? null : sun(i) - above / 4 + 0.4 * Math.min(1, 20 * k.geology.river[i])
          + Math.min(1, water.reduce((s, n) => s + bodies(n), 0) / 40)
      }))
    case 'unseen': {
      const { visits } = k
      if (!visits) return null
      return site(k.scenes.find((s) => visits[s.cell] === 0)?.cell
        ?? best((i) => visits[i] === 0 && bodies(i) > 0 ? bodies(i) + sun(i) : null))
    }
  }
}

/** Bodies awake where the star is below the horizon. */
export function awakeInTheDark(census: Census, subsolar: V3): number {
  const { body } = cellGrid()
  let n = 0
  for (const c of census.cells.values()) if (dot(body[c.cell].up, subsolar) < 0) n += c.creatures.length
  return n
}
