/**
 * Ground finer than a cell, for views from afar. Illustrative, and grown from what is streamed: the
 * coast and the hills between two cells are roughened, the streamed rain runs down the streamed
 * elevation, and the rivers it forms cut valleys. What it adds is balanced to zero in every cell, so
 * a cell keeps its streamed mean elevation. It sinks away as one comes near (`ground.ts`).
 */
import { cubeBetween, cubeDirections, cubeNeighbor } from '../geo/cube'
import { CELLS, cellGrid, nearestCell } from '../geo/icosphere'
import { kernelWeights, type Surface } from '../geo/surface'
import { smoothstep, unit, type V3 } from '../geo/vec'
import { noiseAt } from './noise'

/** Texels along a cube face: 0.31 m in the middle of a face and 0.16 m in its corners. */
export const TERRAIN_SIZE = 512

/** Coasts move sideways by up to about half a cell: repeat of the noise and reach, metres, and its channel. */
const FRAY = [[24, 3.2, 0], [8, 1.3, 1]] as const
/** Height of the first hills, metres. Most of the relief is what the rivers cut. */
const HILLS = 0.12
/** Rounds of flow and erosion, how fast a river cuts, and the square root of the least flow that does. */
const ROUNDS = 3
const CUT = 0.6
const SPRING = 0.7
/** Young mountains stand in harder rock: there a river cuts at this share of the pace. */
const HARD = 0.25
/** Steepest slope beside a river, metres per metre: anything steeper slides into it. */
const TALUS = 1.6
/** Share of what is too steep that slides in one round. */
const SLIDE = 0.5
/** Rounds that find the height to give back to each cell. */
const BALANCE_ROUNDS = 24
/** Share of a texel's unevenness that wears off in a round. */
const WEAR = 0.5
/** Depth of the steps in which land is drained, metres. */
const STEP_M = 0.004

/**
 * Per texel `x y z`: gradient of the added height, plus the direction times that height in metres;
 * `a`: river, 0-1.
 */
export type Terrain = Float32Array

/** Height the terrain adds at `d`, metres, read between its texels as the shader does. */
export function addedHeight(terrain: Terrain, d: V3, size = TERRAIN_SIZE): number {
  let h = 0
  for (const [i, share] of cubeBetween(d, size)) h += share * (terrain[4 * i] * d[0] + terrain[4 * i + 1] * d[1] + terrain[4 * i + 2] * d[2])
  return h
}

const EIGHT = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]] as const
/** A place without a neighbour on that side. */
const NONE = -1

/** A part of the cube grid, with the way to the eight texels around each. */
interface Patch {
  texel: Int32Array
  dir: Float32Array
  cell: Uint16Array
  around: Int32Array
}

function patch(size: number, wanted: Uint8Array): Patch {
  const dirs = cubeDirections(size)
  const slot = new Int32Array(dirs.length / 3).fill(NONE)
  const texel: number[] = []
  const cell: number[] = []
  let hint = 0
  for (let i = 0; i < slot.length; i++) {
    hint = nearestCell([dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]], hint)
    if (!wanted[hint]) continue
    slot[i] = texel.length
    texel.push(i)
    cell.push(hint)
  }
  const n = texel.length
  const dir = new Float32Array(3 * n)
  const around = new Int32Array(8 * n)
  for (let k = 0; k < n; k++) {
    const i = texel[k]
    for (let d = 0; d < 3; d++) dir[3 * k + d] = dirs[3 * i + d]
    const x = i % size
    const y = Math.floor(i / size) % size
    const inside = x > 0 && y > 0 && x < size - 1 && y < size - 1
    for (let e = 0; e < 8; e++) {
      const [dx, dy] = EIGHT[e]
      around[8 * k + e] = slot[inside ? i + dx + dy * size : cubeNeighbor(i, dx, dy, size)]
    }
  }
  return { texel: Int32Array.from(texel), dir, cell: Uint16Array.from(cell), around }
}

export function growTerrain(surface: Surface, precipMmH: ArrayLike<number>, seaLevelM: number, size = TERRAIN_SIZE): Terrain {
  const R = surface.radiusM
  // Cells with land in them, or within two cells of them.
  const { neighbors } = cellGrid()
  const spread = (from: Uint8Array): Uint8Array => from.map((v, c) => v || neighbors[c].some((j) => from[j]) ? 1 : 0)
  const wanted = spread(spread(Uint8Array.from({ length: CELLS }, (_, c) => (surface.cellElevation(c) > seaLevelM ? 1 : 0))))

  // The streamed ground, and the same ground with a frayed coast and low hills, on every other texel.
  const half = size / 2
  const rough = patch(half, wanted)
  const m = rough.texel.length
  const smooth = new Float32Array(m)
  const first = new Float32Array(m)
  const rain = new Float32Array(m)
  // How much a value given at one cell counts in the mean of another once it is spread between them.
  const share = new Float32Array(CELLS * CELLS)
  const area = new Float32Array(CELLS)
  const cells: number[] = []
  const weights: number[] = []
  const wetness = Float32Array.from(precipMmH, (v) => Math.min(1, Math.log10(1 + v) / 3))
  for (let k = 0; k < m; k++) {
    const d: V3 = [rough.dir[3 * k], rough.dir[3 * k + 1], rough.dir[3 * k + 2]]
    const [x, y, z] = [d[0] * R, d[1] * R, d[2] * R]
    smooth[k] = surface.smooth(d, rough.cell[k]).height
    const at: V3 = [x, y, z]
    const loose = smoothstep(-3, -1, smooth[k] - seaLevelM)
    for (const [tile, reach, channel] of FRAY) {
      at[0] += loose * reach * (noiseAt(x, y, z, tile, channel) - 0.5)
      at[1] += loose * reach * (noiseAt(y + 7, z, x, tile, channel) - 0.5)
      at[2] += loose * reach * (noiseAt(z, x + 13, y, tile, channel) - 0.5)
    }
    const base = loose > 0 ? surface.smooth(unit(at), rough.cell[k]).height : smooth[k]
    const rise = 0.6 * noiseAt(x, y, z, 31, 0) + 0.4 * noiseAt(x, y, z, 12, 1) - 0.5
    first[k] = base + rise * HILLS * (1 + 2 * smoothstep(3.5, 9, base - seaLevelM)) * smoothstep(-0.4, 0.8, base - seaLevelM)
    cells.length = weights.length = 0
    kernelWeights(d, rough.cell[k], cells, weights)
    let wet = 0
    const size = Math.max(Math.abs(d[0]), Math.abs(d[1]), Math.abs(d[2])) ** 3
    area[rough.cell[k]] += size
    for (let c = 0; c < cells.length; c++) {
      wet += weights[c] * wetness[cells[c]]
      share[rough.cell[k] * CELLS + cells[c]] += weights[c] * size
    }
    rain[k] = 0.3 + 1.7 * wet
  }

  const p = patch(size, wanted)
  const { dir, around, texel } = p
  const n = texel.length
  const slot = new Int32Array(6 * half * half).fill(NONE)
  rough.texel.forEach((i, k) => { slot[i] = k })
  const [ground, h, wet] = [smooth, first, rain].map((v) => finer(v, rough, slot, p, size))
  // A little unevenness, or water would run along the rows of the grid.
  for (let k = 0; k < n; k++) h[k] += 0.05 * (((Math.imul(texel[k], 0x9e3779b1) >>> 16) / 65536) - 0.5) * smoothstep(0, 0.5, h[k] - seaLevelM)
  // Width of a texel: the square root of its area.
  const wide = new Float32Array(n)
  for (let k = 0; k < n; k++) {
    const c = Math.max(Math.abs(dir[3 * k]), Math.abs(dir[3 * k + 1]), Math.abs(dir[3 * k + 2]))
    wide[k] = (2 * R / size) * c ** 1.5
  }
  const river = new Float32Array(n)
  for (let round = 0; round < ROUNDS; round++) drain(h, wet, river, around, wide, seaLevelM)

  // Give every cell back its mean elevation: the height per cell that, spread out, makes up for the loss.
  const lost = new Float64Array(CELLS)
  const sum = new Float64Array(CELLS)
  for (let k = 0; k < n; k++) {
    sum[p.cell[k]] += wide[k] * wide[k]
    lost[p.cell[k]] += (ground[k] - h[k]) * wide[k] * wide[k]
  }
  const given = new Float64Array(CELLS)
  for (let round = 0; round < BALANCE_ROUNDS; round++) {
    const step = new Float64Array(CELLS)
    for (let c = 0; c < CELLS; c++) {
      if (area[c] === 0) continue
      let has = 0
      for (let j = 0; j < CELLS; j++) has += share[c * CELLS + j] * given[j]
      step[c] = lost[c] / sum[c] - has / area[c]
    }
    for (let c = 0; c < CELLS; c++) given[c] += step[c]
  }
  for (let k = 0; k < m; k++) {
    cells.length = weights.length = 0
    kernelWeights([rough.dir[3 * k], rough.dir[3 * k + 1], rough.dir[3 * k + 2]], rough.cell[k], cells, weights)
    let back = 0
    for (let c = 0; c < cells.length; c++) back += weights[c] * given[cells[c]]
    first[k] = back
  }
  const back = finer(first, rough, slot, p, size)
  const added = h
  for (let k = 0; k < n; k++) added[k] += back[k] - ground[k]

  const out = new Float32Array(4 * 6 * size * size)
  for (let k = 0; k < n; k++) {
    const [e, w, s, o] = [around[8 * k], around[8 * k + 1], around[8 * k + 2], around[8 * k + 3]]
    const i = 4 * texel[k]
    if (e < 0 || w < 0 || s < 0 || o < 0) continue
    // Gradient in the plane of the ground from the two differences across the texel.
    const ax = R * (dir[3 * e] - dir[3 * w]), ay = R * (dir[3 * e + 1] - dir[3 * w + 1]), az = R * (dir[3 * e + 2] - dir[3 * w + 2])
    const bx = R * (dir[3 * s] - dir[3 * o]), by = R * (dir[3 * s + 1] - dir[3 * o + 1]), bz = R * (dir[3 * s + 2] - dir[3 * o + 2])
    const aa = ax * ax + ay * ay + az * az
    const bb = bx * bx + by * by + bz * bz
    const ab = ax * bx + ay * by + az * bz
    const da = added[e] - added[w]
    const db = added[s] - added[o]
    const u = (da * bb - db * ab) / (aa * bb - ab * ab)
    const v = (db * aa - da * ab) / (aa * bb - ab * ab)
    out[i] = u * ax + v * bx + dir[3 * k] * added[k]
    out[i + 1] = u * ay + v * by + dir[3 * k + 1] * added[k]
    out[i + 2] = u * az + v * bz + dir[3 * k + 2] * added[k]
    out[i + 3] = river[k]
  }
  return out
}

/** Values on every other texel, interpolated to all texels of `to`. */
function finer(v: Float32Array, from: Patch, slot: Int32Array, to: Patch, size: number): Float32Array {
  const half = size / 2
  const out = new Float32Array(to.texel.length)
  for (let k = 0; k < out.length; k++) {
    const i = to.texel[k]
    const x = i % size
    const y = Math.floor(i / size) % size
    const at = slot[(Math.floor(i / (size * size)) * half + (y >> 1)) * half + (x >> 1)]
    if (at < 0) continue
    // The nearest three of the eight around: 0/1 along x, 2/3 along y, then the corner between.
    const right = x & 1
    const down = y & 1
    const get = (e: number): number => {
      const j = from.around[8 * at + e]
      return j < 0 ? v[at] : v[j]
    }
    out[k] = 0.5625 * v[at] + 0.1875 * (get(right ? 0 : 1) + get(down ? 2 : 3)) + 0.0625 * get(down ? (right ? 4 : 5) : (right ? 6 : 7))
  }
  return out
}

/** One round: fill the hollows, let the rain run to the sea, cut the rivers in, wear the slopes. */
function drain(h: Float32Array, rain: Float32Array, river: Float32Array, around: Int32Array, wide: Float32Array, sea: number): void {
  const n = h.length
  let top = sea
  for (let k = 0; k < n; k++) if (h[k] > top) top = h[k]
  const levels = Math.ceil((top - sea) / STEP_M) + 64
  const first = new Int32Array(levels).fill(NONE)
  const last = new Int32Array(levels).fill(NONE)
  const next = new Int32Array(n).fill(NONE)
  // Where the water of a place goes: a place, or the sea, or not known yet.
  const SEA = -1
  const to = new Int32Array(n).fill(-2)
  const slant = new Uint8Array(n)
  const put = (k: number, at: number): void => {
    if (last[at] < 0) first[at] = k
    else next[last[at]] = k
    last[at] = k
  }
  for (let k = 0; k < n; k++) {
    if (h[k] <= sea) continue
    for (let e = 0; e < 8; e++) {
      const j = around[8 * k + e]
      if (j >= 0 && h[j] > sea) continue
      to[k] = SEA
      slant[k] = e >> 2
      put(k, Math.floor((h[k] - sea) / STEP_M))
      break
    }
  }
  // Land joins from the sea upwards, each place through the lowest neighbour that has joined.
  const order = new Int32Array(n)
  let joined = 0
  for (let at = 0; at < levels; at++) {
    for (let k = first[at]; k >= 0; k = next[k]) {
      order[joined++] = k
      for (let e = 0; e < 8; e++) {
        const j = around[8 * k + e]
        if (j < 0 || to[j] !== -2 || h[j] <= sea) continue
        to[j] = k
        slant[j] = e >> 2
        // Hollows fill unevenly, so the way out of them winds.
        put(j, Math.min(Math.max(at, Math.floor((h[j] - sea) / STEP_M)) + (Math.imul(j, 0x9e3779b1) >>> 29), levels - 1))
      }
    }
  }
  const flow = new Float32Array(n)
  for (let o = joined - 1; o >= 0; o--) {
    const k = order[o]
    flow[k] += rain[k] * wide[k] * wide[k]
    if (to[k] >= 0) flow[to[k]] += flow[k]
  }
  // Stream power law, solved from the mouth upwards (Braun and Willett 2013).
  for (let o = 0; o < joined; o++) {
    const k = order[o]
    const foot = to[k] >= 0 ? h[to[k]] : sea
    const way = wide[k] * (slant[k] ? Math.SQRT2 : 1)
    const hard = 1 + (HARD - 1) * smoothstep(3.5, 7, h[k] - sea)
    const f = (hard * CUT * Math.max(Math.sqrt(flow[k]) - SPRING, 0)) / way
    if (h[k] > foot) h[k] = (h[k] + f * foot) / (1 + f)
    const over = h[k] - foot - TALUS * way
    if (over > 0) h[k] -= SLIDE * over
    river[k] = Math.min(1, Math.max(0, Math.log2(flow[k] / 4) / 8))
  }
  const before = h.slice()
  for (let o = 0; o < joined; o++) {
    const k = order[o]
    let sum = 0
    for (let e = 0; e < 4; e++) sum += around[8 * k + e] < 0 ? before[k] : Math.max(before[around[8 * k + e]], sea)
    h[k] = Math.max(before[k] + WEAR * (sum / 4 - before[k]), sea + 0.002)
  }
}
