/**
 * Continuous fields over the sphere from the 2,562 streamed cell values.
 *
 * Elevation is a compactly supported radial basis interpolant: it passes through every streamed
 * value and is smooth between them. Beside steep relief it would swing past the values around it, so
 * it is held within the range of the neighbouring cells. The other fields use a normalised kernel, which cannot leave
 * the range of the streamed values. Nothing finer than the 5-6 m cell spacing is added here.
 */
import { CELLS, cellGrid, nearestCell } from './icosphere'
import { clamp, dot, smoothstep, type V3 } from './vec'

/** Support radius of the elevation basis, as chord length on the unit sphere (about 4.3 cells). */
const SUPPORT = 0.3
/** Kernel width of the other fields (about 0.55 cells). */
const SIGMA = 0.039
const KERNEL_REACH = 3 * SIGMA
/** Farthest a point can be from its nearest cell centre (chord). */
const HALF_CELL = 0.044

/** Life sits on a flat bed at the streamed cell elevation; it is level out to here, metres. */
const LEVEL_RADIUS_M = 1.0
const BLEND_RADIUS_M = 2.4

/** Reach of the smoothed range of neighbouring cells, chord. Short of the second ring of cells. */
const RANGE_REACH = 0.105
/** The ground may pass that range by at most this, metres, so that it can turn smoothly. */
export const OVERSHOOT_M = 0.15

/** Wendland C2: `(1 - r)^4 (4r + 1)`. */
const basis = (r: number): number => {
  if (r >= 1) return 0
  const u = 1 - r
  return u * u * u * u * (4 * r + 1)
}

interface Near {
  start: Uint32Array
  cell: Uint16Array
}

/** Cells that can influence any point whose nearest cell is `i`. */
function reachLists(reach: number): Near {
  const { body } = cellGrid()
  const limit = 1 - ((reach + HALF_CELL) ** 2) / 2
  const start = new Uint32Array(CELLS + 1)
  const cell: number[] = []
  for (let i = 0; i < CELLS; i++) {
    for (let j = 0; j < CELLS; j++) if (dot(body[i].up, body[j].up) > limit) cell.push(j)
    start[i + 1] = cell.length
  }
  return { start, cell: Uint16Array.from(cell) }
}

let wide: Near | null = null
let narrow: Near | null = null

/** Kernel weights of `dir` over nearby cells, appended to `cells` / `weights` and summing to one. */
export function kernelWeights(dir: V3, hint: number, cells: number[], weights: number[]): number {
  narrow ??= reachLists(KERNEL_REACH)
  const { pos } = cellGrid().mesh
  const at = nearestCell(dir, hint)
  const first = weights.length
  let sum = 0
  for (let k = narrow.start[at]; k < narrow.start[at + 1]; k++) {
    const j = narrow.cell[k]
    const d2 = (pos[3 * j] - dir[0]) ** 2 + (pos[3 * j + 1] - dir[1]) ** 2 + (pos[3 * j + 2] - dir[2]) ** 2
    if (d2 > KERNEL_REACH * KERNEL_REACH) continue
    const w = Math.exp(-d2 / (2 * SIGMA * SIGMA))
    cells.push(j)
    weights.push(w)
    sum += w
  }
  for (let k = first; k < weights.length; k++) weights[k] /= sum
  return at
}

export interface Ground {
  /** Elevation above the reference sphere, metres. */
  height: number
  /** Outward unit normal, planet axes. */
  normal: V3
  cell: number
}

export class Surface {
  readonly radiusM: number
  /** Increases whenever the shape changes. */
  revision = 0
  private readonly elevation = new Float64Array(CELLS)
  private readonly coefficient = new Float64Array(CELLS)
  /** Lowest and highest elevation of each cell and its neighbours. */
  private readonly low = new Float64Array(CELLS)
  private readonly high = new Float64Array(CELLS)
  private mean = 0
  private matrix: Float64Array | null = null

  constructor(radiusM: number) {
    this.radiusM = radiusM
  }

  /** Take new cell elevations; ignores changes below `threshold` metres. */
  update(elevationM: Float64Array, threshold = 0.002): boolean {
    let change = this.revision === 0 ? Infinity : 0
    for (let i = 0; i < CELLS; i++) change = Math.max(change, Math.abs(elevationM[i] - this.elevation[i]))
    if (change <= threshold) return false
    this.elevation.set(elevationM)
    cellGrid().neighbors.forEach((around, i) => {
      this.low[i] = around.reduce((v, j) => Math.min(v, elevationM[j]), elevationM[i])
      this.high[i] = around.reduce((v, j) => Math.max(v, elevationM[j]), elevationM[i])
    })
    this.solve()
    this.revision++
    return true
  }

  cellElevation(cell: number): number {
    return this.elevation[cell]
  }

  /** Conjugate gradients on the sparse, symmetric positive definite interpolation matrix. */
  private solve(): void {
    const near = (wide ??= reachLists(SUPPORT))
    const { pos } = cellGrid().mesh
    if (!this.matrix) {
      this.matrix = new Float64Array(near.cell.length)
      for (let i = 0; i < CELLS; i++) {
        for (let k = near.start[i]; k < near.start[i + 1]; k++) {
          const j = near.cell[k]
          const r = Math.hypot(pos[3 * i] - pos[3 * j], pos[3 * i + 1] - pos[3 * j + 1], pos[3 * i + 2] - pos[3 * j + 2])
          this.matrix[k] = basis(r / SUPPORT)
        }
      }
    }
    const a = this.matrix
    this.mean = this.elevation.reduce((s, v) => s + v, 0) / CELLS
    const x = this.coefficient.fill(0)
    const r = Float64Array.from(this.elevation, (v) => v - this.mean)
    const p = r.slice()
    const ap = new Float64Array(CELLS)
    const norm = (v: Float64Array): number => v.reduce((s, e) => s + e * e, 0)
    let rr = norm(r)
    const stop = rr * 1e-20
    for (let it = 0; it < 600 && rr > stop && rr > 0; it++) {
      let pap = 0
      for (let i = 0; i < CELLS; i++) {
        let s = 0
        for (let k = near.start[i]; k < near.start[i + 1]; k++) s += a[k] * p[near.cell[k]]
        ap[i] = s
        pap += s * p[i]
      }
      const alpha = rr / pap
      for (let i = 0; i < CELLS; i++) {
        x[i] += alpha * p[i]
        r[i] -= alpha * ap[i]
      }
      const next = norm(r)
      const beta = next / rr
      rr = next
      for (let i = 0; i < CELLS; i++) p[i] = r[i] + beta * p[i]
    }
  }

  /** Smooth ground through every streamed cell elevation. */
  smooth(dir: V3, hint = 0): Ground {
    const near = (wide ??= reachLists(SUPPORT))
    const { pos } = cellGrid().mesh
    const c = this.coefficient
    const cell = nearestCell(dir, hint)
    let h = this.mean
    let gx = 0
    let gy = 0
    let gz = 0
    // Weighted sums for the range: weight, low, high, and the gradients of all three.
    let w = 0, lo = 0, hi = 0
    let wx = 0, wy = 0, wz = 0, lx = 0, ly = 0, lz = 0, hx = 0, hy = 0, hz = 0
    for (let k = near.start[cell]; k < near.start[cell + 1]; k++) {
      const j = near.cell[k]
      const x = dir[0] - pos[3 * j]
      const y = dir[1] - pos[3 * j + 1]
      const z = dir[2] - pos[3 * j + 2]
      const d2 = x * x + y * y + z * z
      if (d2 >= SUPPORT * SUPPORT) continue
      const r = Math.sqrt(d2) / SUPPORT
      const u = 1 - r
      const u3 = u * u * u
      h += c[j] * u3 * u * (4 * r + 1)
      // d(basis)/d(position) = -20 (1 - r)^3 / support^2 * offset
      const g = (-20 * c[j] * u3) / (SUPPORT * SUPPORT)
      gx += g * x
      gy += g * y
      gz += g * z
      const q = 1 - d2 / (RANGE_REACH * RANGE_REACH)
      if (q <= 0) continue
      const v = q * q * q
      const dv = (-6 * q * q) / (RANGE_REACH * RANGE_REACH)
      const a = this.low[j]
      const b = this.high[j]
      w += v
      lo += v * a
      hi += v * b
      wx += dv * x
      wy += dv * y
      wz += dv * z
      lx += dv * x * a
      ly += dv * y * a
      lz += dv * z * a
      hx += dv * x * b
      hy += dv * y * b
      hz += dv * z * b
    }
    lo /= w
    hi /= w
    if (h > hi) {
      const keep = Math.exp((hi - h) / OVERSHOOT_M)
      const give = (1 - keep) / w
      h = hi + OVERSHOOT_M * (1 - keep)
      gx = gx * keep + (hx - hi * wx) * give
      gy = gy * keep + (hy - hi * wy) * give
      gz = gz * keep + (hz - hi * wz) * give
    } else if (h < lo) {
      const keep = Math.exp((h - lo) / OVERSHOOT_M)
      const give = (1 - keep) / w
      h = lo - OVERSHOOT_M * (1 - keep)
      gx = gx * keep + (lx - lo * wx) * give
      gy = gy * keep + (ly - lo * wy) * give
      gz = gz * keep + (lz - lo * wz) * give
    }
    return { height: h, normal: this.normal(dir, h, gx, gy, gz), cell }
  }

  /** Normal of the surface `(R + h(dir)) dir`, given the gradient of `h` with respect to `dir`. */
  private normal(dir: V3, h: number, gx: number, gy: number, gz: number): V3 {
    const radial = gx * dir[0] + gy * dir[1] + gz * dir[2]
    const s = 1 / (this.radiusM + h)
    const nx = dir[0] - (gx - radial * dir[0]) * s
    const ny = dir[1] - (gy - radial * dir[1]) * s
    const nz = dir[2] - (gz - radial * dir[2]) * s
    const l = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz)
    return [nx * l, ny * l, nz * l]
  }

  /**
   * Ground used close up. The simulation gives each cell one level bed, and bodies rest on it, so
   * the bed is that exact plane around the cell centre and joins the smooth ground outside.
   */
  bed(dir: V3, hint = 0): Ground {
    const s = this.smooth(dir, hint)
    const up = cellGrid().body[s.cell].up
    const c = clamp(dot(up, dir), -1, 1)
    const distance = Math.acos(c) * this.radiusM
    if (distance >= BLEND_RADIUS_M) return s
    const w = smoothstep(LEVEL_RADIUS_M, BLEND_RADIUS_M, distance)
    const plane = (this.radiusM + this.elevation[s.cell]) / c - this.radiusM
    const n: V3 = [
      up[0] + (s.normal[0] - up[0]) * w,
      up[1] + (s.normal[1] - up[1]) * w,
      up[2] + (s.normal[2] - up[2]) * w,
    ]
    // Slope of the blend itself, radial about the cell centre.
    const width = BLEND_RADIUS_M - LEVEL_RADIUS_M
    const u = clamp((distance - LEVEL_RADIUS_M) / width, 0, 1)
    const slope = ((6 * u * (1 - u)) / width) * (s.height - plane)
    const outward: V3 = [dir[0] - up[0] * c, dir[1] - up[1] * c, dir[2] - up[2] * c]
    const len = Math.hypot(...outward)
    if (len > 1e-9) for (let d = 0; d < 3; d++) n[d] -= (slope * outward[d]) / len
    const l = Math.hypot(...n)
    return {
      height: plane + (s.height - plane) * w,
      normal: [n[0] / l, n[1] / l, n[2] / l],
      cell: s.cell,
    }
  }
}
