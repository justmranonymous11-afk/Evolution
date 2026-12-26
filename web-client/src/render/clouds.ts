/**
 * The cloud pattern of `clouds.glsl` on the CPU, and the gain per cell that makes it carry the
 * streamed optical depth. How the depth is spread inside a cell and across the edge of a cloud
 * system is illustrative; how much of it a cell has is not.
 */
import type { V3 } from '../geo/vec'
import { noiseAt } from './noise'

/** Every number the pattern is made of, under the names it has in `clouds.glsl`. Lengths in metres. */
export const CLOUD = {
  /** Repeats of the noise that frays the edges of cloud systems, and how far each moves them. */
  FRAY_WIDE_TILE: 40,
  FRAY_WIDE: 6,
  FRAY_FINE_TILE: 15,
  FRAY_FINE: 2.5,
  /** Slow turning of the wisps. */
  SWIRL_TILE: 43,
  SWIRL: 6,
  /** The wisps are means along the streamed wind: points per mean, longest reach, wind of half reach. */
  TAPS: 13,
  REACH: 6,
  CALM: 5,
  /** Repeats and shares of the masses, of two sizes of wisp and of the small puffs. */
  MASS_TILE: 40,
  MASS: 0.28,
  WISP_TILE: 26,
  WISP: 0.34,
  STRAND_TILE: 13,
  STRAND: 0.24,
  PUFF_TILE: 9,
  PUFF: 0.20,
  /** Log-normal spread of the depth inside a cell: thin haze is even, thick cloud is broken. */
  EVEN: 0.25,
  BROKEN: 0.75,
  /** Standard deviations at which the pattern levels off. */
  LEVEL: 1.5,
} as const

/** Three independent values around zero at `p`. */
const triple = (p: V3, tile: number, channel: number): V3 => [
  noiseAt(p[0], p[1], p[2], tile, channel) - 0.5,
  noiseAt(p[1] + 7, p[2], p[0], tile, channel) - 0.5,
  noiseAt(p[2], p[0] + 13, p[1], tile, channel) - 0.5,
]

/** Where the streamed depth drawn at `p` is read: up to half a cell away, so systems fray at the edge. */
export function cloudFray(p: V3): V3 {
  const a = triple(p, CLOUD.FRAY_WIDE_TILE, 0)
  const b = triple(p, CLOUD.FRAY_FINE_TILE, 1)
  return [0, 1, 2].map((d) => p[d] + CLOUD.FRAY_WIDE * a[d] + CLOUD.FRAY_FINE * b[d]) as V3
}

/** Raw pattern at `p`, metres: masses, and wisps drawn out along the wind. */
export function cloudLumps(p: V3, wind: V3): number {
  const turn = triple(p, CLOUD.SWIRL_TILE, 3)
  const x = p[0] + CLOUD.SWIRL * turn[0]
  const y = p[1] + CLOUD.SWIRL * turn[1]
  const z = p[2] + CLOUD.SWIRL * turn[2]
  const draw = CLOUD.REACH / (CLOUD.CALM + Math.hypot(...wind))
  let sum = 0
  let weight = 0
  for (let i = 0; i < CLOUD.TAPS; i++) {
    const t = (2 * i + 1) / CLOUD.TAPS - 1
    const w = 1 - 0.75 * Math.abs(t)
    const k = draw * t
    const [a, b, c] = [x + wind[0] * k, y + wind[1] * k, z + wind[2] * k]
    sum += w * (CLOUD.WISP * noiseAt(a, b, c, CLOUD.WISP_TILE, 0) + CLOUD.STRAND * noiseAt(a, b, c, CLOUD.STRAND_TILE, 0))
    weight += w
  }
  return CLOUD.MASS * noiseAt(x, y, z, CLOUD.MASS_TILE, 0) + sum / weight + CLOUD.PUFF * noiseAt(x, y, z, CLOUD.PUFF_TILE, 1)
}

/**
 * Optical depth over its mean. `centre` and `spread` are those of the pattern around the place, so
 * every cell has its share of thick and thin and nothing larger than a cell is made up.
 */
export function cloudShape(lumps: number, centre: number, spread: number, mean: number): number {
  const s = CLOUD.EVEN + CLOUD.BROKEN * Math.min(1, mean)
  const x = CLOUD.LEVEL * Math.tanh((lumps - centre) / (spread * CLOUD.LEVEL))
  return Math.exp(s * (x - 0.5 * s))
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

/** The gain stays within this range; beyond it a cell would show a few blinding or invisible clouds. */
const LEAST = Math.log(0.05)
const MOST = Math.log(10)

export interface CloudBalance {
  centre: Float32Array
  spread: Float32Array
  /** Logarithm of the gain. Between cells it is the logarithm that is interpolated, as for the depth
   * itself: thick cloud then does not leak into the clear cell beside it. */
  lift: Float32Array
}

/** Value at sample point `i` of a field given per cell. */
export const spreadOut = (s: CloudSamples, v: ArrayLike<number>, i: number): number => {
  let sum = 0
  for (let k = s.start[i]; k < s.start[i + 1]; k++) sum += s.weight[k] * v[s.cell[k]]
  return sum
}

/** Optical depth read at every point of `moved`, whose kernels stand where `cloudFray` moves them. */
export function frayedTau(moved: CloudSamples, tau: ArrayLike<number>): Float32Array {
  const log = Float32Array.from(tau, (v) => Math.log(Math.max(v, 1e-3)))
  return Float32Array.from(moved.home, (_, i) => Math.exp(spreadOut(moved, log, i)))
}

/** Drawn optical depth at sample point `i`, as the shader draws it. `frayed` is the depth read there. */
export function drawnTau(s: CloudSamples, b: CloudBalance, lumps: Float32Array, frayed: Float32Array, i: number): number {
  return Math.exp(spreadOut(s, b.lift, i)) * frayed[i]
    * cloudShape(lumps[i], spreadOut(s, b.centre, i), spreadOut(s, b.spread, i), frayed[i])
}

/**
 * Level and gain per cell with which the drawn clouds have the streamed optical depth `tau` as
 * their mean over each cell and over the planet. `lumps` and `frayed` are given at every sample point; `from` is an
 * earlier balance to start with.
 */
export function balanceClouds(
  s: CloudSamples, lumps: Float32Array, frayed: Float32Array, tau: ArrayLike<number>, from: CloudBalance | null = null,
): CloudBalance {
  const cells = tau.length
  const points = s.home.length
  const area = new Float64Array(cells)
  const first = new Float64Array(cells)
  const second = new Float64Array(cells)
  for (let i = 0; i < points; i++) {
    const c = s.home[i]
    area[c] += s.area[i]
    first[c] += s.area[i] * lumps[i]
    second[c] += s.area[i] * lumps[i] * lumps[i]
  }
  const centre = Float32Array.from(first, (v, c) => v / area[c])
  const spread = Float32Array.from(second, (v, c) => Math.max(Math.sqrt(Math.max(v / area[c] - centre[c] ** 2, 0)), 0.02))
  const flat = { centre, spread, lift: new Float32Array(cells) }
  const drawn = Float32Array.from(lumps, (_, i) => s.area[i] * drawnTau(s, flat, lumps, frayed, i))
  const lift = from ? from.lift.slice() : new Float32Array(cells)
  const sum = new Float64Array(cells)
  for (let round = 0; round < (from ? 5 : 12); round++) {
    sum.fill(0)
    for (let i = 0; i < points; i++) sum[s.home[i]] += drawn[i] * Math.exp(spreadOut(s, lift, i))
    for (let c = 0; c < cells; c++) {
      lift[c] = Math.min(MOST, Math.max(LEAST, lift[c] + Math.log(Math.max(tau[c], 1e-3) * area[c] / sum[c])))
    }
  }
  // A few cells reach the limits of the gain. The others make up for them, so the planet keeps its cloud.
  let streamed = 0
  let shown = 0
  for (let c = 0; c < cells; c++) streamed += tau[c] * area[c]
  for (let i = 0; i < points; i++) shown += drawn[i] * Math.exp(spreadOut(s, lift, i))
  const rest = Math.log(streamed / Math.max(shown, 1e-9))
  for (let c = 0; c < cells; c++) lift[c] += rest
  return { centre, spread, lift }
}
