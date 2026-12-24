/**
 * The cloud pattern of `clouds.glsl` on the CPU, and the gain per cell that makes it carry the
 * streamed optical depth. How the depth is gathered into clouds inside a cell is illustrative;
 * how much of it a cell has is not.
 */
import type { V3 } from '../geo/vec'
import { noiseAt } from './noise'

/** Share of the optical depth that lies as an even veil, so no place is left without any. */
const VEIL = 0.35
/** Repeats of the noise and reach of the wind, metres. Cells are 5-6 m apart. */
const PUFF_M = 17
const PATCH_M = 13
const WISP_M = 3.1
const DRAW_M = 1.4

/** Share of a cell under cloud for a mean optical depth. Mirrors `clouds.glsl`. */
const cloudCover = (mean: number): number => Math.min(1, 0.16 + 0.34 * mean)

/** Raw pattern at `p`, metres, mirrored in `clouds.glsl`: soft lumps finer than a cell, drawn out along the wind. */
export function cloudLumps(p: V3, wind: V3): number {
  const speed = Math.hypot(...wind)
  const draw = DRAW_M / (2 + speed)
  const [x, y, z] = [wind[0] * draw, wind[1] * draw, wind[2] * draw]
  const puff = (noiseAt(p[0] - x, p[1] - y, p[2] - z, PUFF_M, 2) + noiseAt(p[0] + x, p[1] + y, p[2] + z, PUFF_M, 2)) / 2
  const patch = noiseAt(p[0], p[1], p[2], PATCH_M, 0)
  const wisp = (noiseAt(p[0] + 0.35 * x, p[1] + 0.35 * y, p[2] + 0.35 * z, WISP_M, 1)
    + noiseAt(p[0] - 0.35 * x, p[1] - 0.35 * y, p[2] - 0.35 * z, WISP_M, 1)) / 2
  return 0.35 * puff + 0.42 * patch + 0.23 * wisp
}

/**
 * Optical depth over its mean. `centre` and `spread` are those of the lumps around the place, so
 * every cell has its share of cloud and of gaps and nothing larger than a cell is made up.
 */
export function cloudShape(lumps: number, centre: number, spread: number, mean: number): number {
  const cover = cloudCover(mean)
  const rank = 1 / (1 + Math.exp((-1.7 * (lumps - centre)) / spread))
  const at = Math.max(0, (rank - 1 + cover) / cover)
  return VEIL + ((1 - VEIL) * 3 * at * at) / cover
}

/** Points of the sphere grouped by nearest cell, each with the kernel of the cells around it. */
export interface CloudSamples {
  /** Nearest cell of each point. */
  home: Uint16Array
  /** Solid angle of each point, any unit. */
  area: Float32Array
  start: Uint32Array
  cell: Uint16Array
  weight: Float32Array
}

/** Gains stay within this range; beyond it a cell would show a few blinding or invisible clouds. */
const LEAST = 0.4
const MOST = 2.5

export interface CloudBalance {
  centre: Float32Array
  spread: Float32Array
  gain: Float32Array
}

/** Value at sample point `i` of a field given per cell. */
const spreadOut = (s: CloudSamples, v: ArrayLike<number>, i: number): number => {
  let sum = 0
  for (let k = s.start[i]; k < s.start[i + 1]; k++) sum += s.weight[k] * v[s.cell[k]]
  return sum
}

/** Drawn optical depth at sample point `i`, as the shader draws it. */
export function drawnTau(s: CloudSamples, b: CloudBalance, lumps: Float32Array, streamed: Float32Array, i: number): number {
  return spreadOut(s, b.gain, i) * streamed[i]
    * cloudShape(lumps[i], spreadOut(s, b.centre, i), spreadOut(s, b.spread, i), streamed[i])
}

/**
 * Level and gain per cell with which the drawn clouds have the same mean over each cell as the
 * interpolated streamed optical depth. `lumps` and `streamed` are given at every sample point.
 */
export function balanceClouds(s: CloudSamples, lumps: Float32Array, streamed: Float32Array, cells: number, rounds = 16): CloudBalance {
  const points = s.home.length
  const area = new Float64Array(cells)
  const first = new Float64Array(cells)
  const second = new Float64Array(cells)
  const target = new Float64Array(cells)
  for (let i = 0; i < points; i++) {
    const c = s.home[i]
    area[c] += s.area[i]
    first[c] += s.area[i] * lumps[i]
    second[c] += s.area[i] * lumps[i] * lumps[i]
    target[c] += s.area[i] * streamed[i]
  }
  const centre = Float32Array.from(first, (v, c) => v / area[c])
  const spread = Float32Array.from(second, (v, c) => Math.max(Math.sqrt(Math.max(v / area[c] - centre[c] ** 2, 0)), 0.02))
  const gain = new Float32Array(cells).fill(1)
  const b = { centre, spread, gain }
  const drawn = Float32Array.from(lumps, (_, i) => drawnTau(s, b, lumps, streamed, i))
  const reach = new Float64Array(cells)
  for (let i = 0; i < points; i++) {
    for (let k = s.start[i]; k < s.start[i + 1]; k++) reach[s.cell[k]] += s.weight[k] * s.area[i] * drawn[i]
  }
  const sum = new Float64Array(cells)
  const lift = new Float64Array(cells)
  for (let round = 0; round < rounds; round++) {
    sum.fill(0)
    for (let i = 0; i < points; i++) sum[s.home[i]] += s.area[i] * drawn[i] * spreadOut(s, gain, i)
    // Every cell moves by the shortfall of the points it reaches, which cannot swing out of control.
    lift.fill(0)
    for (let i = 0; i < points; i++) {
      const short = (target[s.home[i]] / Math.max(sum[s.home[i]], 1e-9)) * s.area[i] * drawn[i]
      for (let k = s.start[i]; k < s.start[i + 1]; k++) lift[s.cell[k]] += s.weight[k] * short
    }
    for (let c = 0; c < cells; c++) {
      if (reach[c] > 0) gain[c] = Math.min(MOST, Math.max(LEAST, (gain[c] * lift[c]) / reach[c]))
    }
  }
  return b
}
