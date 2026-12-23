/**
 * The simulation's 2,562-cell icosphere. Vertex order, subdivision order and arithmetic follow
 * `sim-geo/src/mesh.rs`, so cell `i` here is cell `i` on the wire, at the same `f64` position.
 */
import { add, cross, dot, unit, type V3 } from './vec'

export const CELL_LEVEL = 4
export const CELLS = 2562

export interface Icosphere {
  level: number
  /** Unit positions, `x y z` per vertex. Vertices of coarser levels come first. */
  pos: Float64Array
  /** Vertex indices, three per face, counter-clockwise seen from outside. */
  faces: Uint32Array
}

const G = (1 + Math.sqrt(5)) / 2
const BASE_VERTICES: V3[] = [
  [-1, G, 0], [1, G, 0], [-1, -G, 0], [1, -G, 0],
  [0, -1, G], [0, 1, G], [0, -1, -G], [0, 1, -G],
  [G, 0, -1], [G, 0, 1], [-G, 0, -1], [-G, 0, 1],
]
const BASE_FACES: V3[] = [
  [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
]

export function icosphere(level: number): Icosphere {
  const pos = BASE_VERTICES.map(unit)
  let faces = BASE_FACES
  for (let l = 0; l < level; l++) {
    const cache = new Map<number, number>()
    const mid = (i: number, j: number): number => {
      const key = Math.min(i, j) * 0x200000 + Math.max(i, j)
      let ix = cache.get(key)
      if (ix === undefined) {
        ix = pos.length
        pos.push(unit(add(pos[i], pos[j])))
        cache.set(key, ix)
      }
      return ix
    }
    const next: V3[] = []
    for (const [a, b, c] of faces) {
      const ab = mid(a, b)
      const bc = mid(b, c)
      const ca = mid(c, a)
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca])
    }
    faces = next
  }
  return { level, pos: Float64Array.from(pos.flat()), faces: Uint32Array.from(faces.flat()) }
}

export interface TangentFrame {
  up: V3
  east: V3
  north: V3
}

export interface CellGrid {
  mesh: Icosphere
  /**
   * Axes of organism, flora and prop coordinates (`sim-life/src/sphere.rs`, `east` / `north`):
   * metres east and north of the cell centre, and elevation above the reference sphere.
   */
  body: TangentFrame[]
  /** Geographic axes of streamed wind and current vectors (`geo_east` / `geo_north`). */
  geo: TangentFrame[]
  neighbors: number[][]
}

function build(): CellGrid {
  const mesh = icosphere(CELL_LEVEL)
  const body: TangentFrame[] = []
  const geo: TangentFrame[] = []
  for (let i = 0; i < CELLS; i++) {
    const p = cellDir(mesh, i)
    const ref: V3 = Math.abs(p[2]) < 0.92 ? [0, 0, 1] : [1, 0, 0]
    const east = unit(cross(ref, p))
    body.push({ up: p, east, north: unit(cross(p, east)) })
    const geoEast: V3 = p[0] * p[0] + p[1] * p[1] > 1e-12 ? unit([-p[1], p[0], 0]) : [1, 0, 0]
    geo.push({ up: p, east: geoEast, north: unit(cross(p, geoEast)) })
  }
  const sets = Array.from({ length: CELLS }, () => new Set<number>())
  for (let f = 0; f < mesh.faces.length; f += 3) {
    const [a, b, c] = mesh.faces.subarray(f, f + 3)
    sets[a].add(b).add(c)
    sets[b].add(c).add(a)
    sets[c].add(a).add(b)
  }
  return { mesh, body, geo, neighbors: sets.map((s) => [...s].sort((x, y) => x - y)) }
}

const cellDir = (m: Icosphere, i: number): V3 => [m.pos[3 * i], m.pos[3 * i + 1], m.pos[3 * i + 2]]

let shared: CellGrid | null = null
export function cellGrid(): CellGrid {
  return (shared ??= build())
}

/** The cell whose centre is nearest to `dir`, by greedy descent from `hint`. */
export function nearestCell(dir: V3, hint = 0): number {
  const g = cellGrid()
  let at = hint
  let best = dot(g.body[at].up, dir)
  for (;;) {
    let next = at
    for (const n of g.neighbors[at]) {
      const d = dot(g.body[n].up, dir)
      if (d > best) {
        best = d
        next = n
      }
    }
    if (next === at) return at
    at = next
  }
}
