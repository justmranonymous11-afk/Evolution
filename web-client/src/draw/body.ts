/**
 * A picture of one stored body, computed point by point from its parts: the same welded surface as in
 * the live picture (the distance field of mesh/hull.ts), seen from one fixed side without perspective,
 * so that two drawings at one scale can be compared. The shape, the size, the tissues and the pigment
 * come from the record. The light, and how tissues are layered under the skin, are ours.
 */
import type { Body } from '../net/contract'
import type { V3 } from '../geo/vec'
import { smoothstep } from '../geo/vec'
import { TISSUE_COLORS } from '../render/palette'
import { pigmentReflectance } from '../render/spectrum'

/** From where a body is seen, degrees: turned around the vertical, and from how far above. */
export const VIEW = { turn: 28, above: 24 }
/** The star of the picture when no frame has named one yet. */
const STAR_K = 5778

export interface BodyJob {
  body: Body
  pigment_nm: number
  /** Width and height in device pixels. */
  width: number
  height: number
  mm_per_px: number
}

export interface BodyPixels {
  width: number
  height: number
  /** Red, green, blue and cover, not multiplied. */
  data: Uint8ClampedArray<ArrayBuffer>
}

/** Parts in the axes of the drawing: x right, y up, z towards the viewer, millimetres. */
export interface Laid {
  count: number
  at: Float64Array
  radius: Float64Array
  parent: Int32Array
}

export function lay(body: Body, view = VIEW): Laid {
  const t = view.turn * Math.PI / 180
  const a = view.above * Math.PI / 180
  const right: V3 = [Math.cos(t), Math.sin(t), 0]
  const up: V3 = [-Math.sin(a) * Math.sin(t), Math.sin(a) * Math.cos(t), Math.cos(a)]
  const near: V3 = [Math.sin(t) * Math.cos(a), -Math.cos(t) * Math.cos(a), Math.sin(a)]
  const count = body.parts.length
  const at = new Float64Array(3 * count)
  body.parts.forEach((p, i) => {
    const [x, y, z] = p.at_mm
    at[3 * i] = x * right[0] + y * right[1] + z * right[2]
    at[3 * i + 1] = x * up[0] + y * up[1] + z * up[2]
    at[3 * i + 2] = x * near[0] + y * near[1] + z * near[2]
  })
  return {
    count, at,
    radius: Float64Array.from(body.parts, (p) => p.radius_mm),
    parent: Int32Array.from(body.parts, (p, i) => p.parent ?? i),
  }
}

/** Left, bottom, right, top of the drawing, millimetres. */
export function extent(l: Laid): [number, number, number, number] {
  const e: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity]
  for (let i = 0; i < l.count; i++) {
    const [x, y, r] = [l.at[3 * i], l.at[3 * i + 1], l.radius[i]]
    e[0] = Math.min(e[0], x - r)
    e[1] = Math.min(e[1], y - r)
    e[2] = Math.max(e[2], x + r)
    e[3] = Math.max(e[3], y + r)
  }
  return e
}

/**
 * Signed distance to the skin at a point, over the limbs named in `among`. The same formula and order
 * as `sdf` in mesh/hull.ts for a grid of no width.
 */
export function field(l: Laid, among: ArrayLike<number>, count: number, x: number, y: number, z: number): number {
  let d = Infinity
  for (let k = 0; k < count; k++) {
    const i = among[k]
    const p = l.parent[i]
    const ax = l.at[3 * p], ay = l.at[3 * p + 1], az = l.at[3 * p + 2]
    const dx = l.at[3 * i] - ax, dy = l.at[3 * i + 1] - ay, dz = l.at[3 * i + 2] - az
    const ox = x - ax, oy = y - ay, oz = z - az
    const axis2 = dx * dx + dy * dy + dz * dz
    let t = axis2 <= 1e-18 ? 0 : (ox * dx + oy * dy + oz * dz) / axis2
    t = t < 0 ? 0 : t > 1 ? 1 : t
    const qx = ox - t * dx, qy = oy - t * dy, qz = oz - t * dz
    const ra = l.radius[p], rb = l.radius[i]
    const cap = Math.sqrt(qx * qx + qy * qy + qz * qz) - (ra * (1 - t) + rb * t)
    if (d === Infinity) d = cap
    else {
      const blend = 0.45 * Math.min(ra, rb)
      const h = Math.max(blend - Math.abs(d - cap), 0) / blend
      d = Math.min(d, cap) - h * h * blend * 0.25
    }
  }
  return d
}

/** Limbs that can reach the surface over a square of the drawing. The rest cannot change it. */
function reach(l: Laid, x: number, y: number, half: number, into: Int32Array): number {
  let kept = 0
  for (let i = 0; i < l.count; i++) {
    const p = l.parent[i]
    const ax = l.at[3 * p], ay = l.at[3 * p + 1]
    const dx = l.at[3 * i] - ax, dy = l.at[3 * i + 1] - ay
    const e2 = dx * dx + dy * dy
    const t = e2 < 1e-18 ? 0 : Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / e2))
    const wide = Math.max(l.radius[p], l.radius[i])
    if (Math.hypot(x - ax - t * dx, y - ay - t * dy) <= 1.46 * wide + half) into[kept++] = i
  }
  return kept
}

/** Radius and tissue at the skin, shared out between the limbs by how close they are, as in mesh/body.ts. */
function blend(l: Laid, among: ArrayLike<number>, count: number, x: number, y: number, z: number, tissue: Float64Array, share: Float64Array): number {
  let closest = Infinity
  for (let k = 0; k < count; k++) {
    const i = among[k]
    const p = l.parent[i]
    const ax = l.at[3 * p], ay = l.at[3 * p + 1], az = l.at[3 * p + 2]
    const dx = l.at[3 * i] - ax, dy = l.at[3 * i + 1] - ay, dz = l.at[3 * i + 2] - az
    const axis2 = dx * dx + dy * dy + dz * dz
    const t = axis2 <= 1e-18 ? 0 : Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / axis2))
    along[k] = t
    wide[k] = l.radius[p] * (1 - t) + l.radius[i] * t
    away[k] = Math.hypot(x - ax - t * dx, y - ay - t * dy, z - az - t * dz) / wide[k]
    closest = Math.min(closest, away[k])
  }
  share.fill(0)
  let sum = 0
  let radius = 0
  for (let k = 0; k < count; k++) {
    const w = Math.exp((closest - away[k]) / 0.22)
    const i = 8 * among[k]
    const p = 8 * l.parent[among[k]]
    sum += w
    radius += w * wide[k]
    for (let c = 0; c < 8; c++) share[c] += w * (tissue[p + c] * (1 - along[k]) + tissue[i + c] * along[k])
  }
  for (let c = 0; c < 8; c++) share[c] /= sum
  return radius / sum
}
const along = new Float64Array(256)
const wide = new Float64Array(256)
const away = new Float64Array(256)

const TILE = 8
const MARCH = 96
const DEEP = 6
const unit = (x: number, y: number, z: number): V3 => {
  const s = 1 / Math.hypot(x, y, z)
  return [x * s, y * s, z * s]
}
const KEY = unit(-0.55, 0.74, 0.46)
const BACK = unit(0.72, 0.30, -0.62)
const STORED: V3 = [0.62, 0.61, 0.50]
/** Water takes red first, so what comes from around is a little blue. */
const AROUND: V3 = [0.16, 0.24, 0.30]
const LIGHT: V3 = [2.9, 2.75, 2.5]
const EDGE: V3 = [0.62, 0.86, 1.0]

const encode = (v: number): number => 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)

/** The body in the middle of the picture, on nothing. */
export function drawBody(job: BodyJob): BodyPixels {
  const { width, height } = job
  const data = new Uint8ClampedArray(4 * width * height)
  const l = lay(job.body)
  const [left, low, right, high] = extent(l)
  const mm = job.mm_per_px
  const midX = (left + right) / 2
  const midY = (low + high) / 2
  let front = -Infinity
  let back = Infinity
  for (let i = 0; i < l.count; i++) {
    front = Math.max(front, l.at[3 * i + 2] + 1.2 * l.radius[i])
    back = Math.min(back, l.at[3 * i + 2] - 1.2 * l.radius[i])
  }
  const pigment = pigmentReflectance(job.pigment_nm, STAR_K)
  const tissue = Float64Array.from(job.body.parts.flatMap((p) => p.tissue))
  const among = new Int32Array(l.count)
  const everything = Int32Array.from({ length: l.count }, (_, i) => i)
  const share = new Float64Array(8)
  const out: V3 = [0, 0, 0]

  for (let ty = 0; ty < height; ty += TILE) {
    for (let tx = 0; tx < width; tx += TILE) {
      const cx = midX + (tx + TILE / 2 - width / 2) * mm
      const cy = midY - (ty + TILE / 2 - height / 2) * mm
      const count = reach(l, cx, cy, (TILE * Math.SQRT1_2 + 1) * mm, among)
      if (count === 0) continue
      for (let py = ty; py < Math.min(ty + TILE, height); py++) {
        for (let px = tx; px < Math.min(tx + TILE, width); px++) {
          const x = midX + (px + 0.5 - width / 2) * mm
          const y = midY - (py + 0.5 - height / 2) * mm
          let z = front
          let least = Infinity
          let leastZ = z
          let hit = false
          for (let k = 0; k < MARCH && z > back; k++) {
            const d = field(l, among, count, x, y, z)
            if (d < least) [least, leastZ] = [d, z]
            if (d < 0.05 * mm) {
              hit = true
              break
            }
            z -= Math.max(0.94 * d, 0.2 * mm)
          }
          // Skin that passes within a pixel covers a part of it.
          const cover = hit ? 1 : 1 - least / mm
          if (cover <= 0) continue
          shade(l, everything, x, y, leastZ, mm, pigment, tissue, share, out)
          const at = 4 * (py * width + px)
          for (let c = 0; c < 3; c++) data[at + c] = encode(1 - Math.exp(-1.35 * out[c]))
          data[at + 3] = 255 * cover
        }
      }
    }
  }
  return { width, height, data }
}

function shade(
  l: Laid, everything: Int32Array, x: number, y: number, z: number, mm: number,
  pigment: V3, tissue: Float64Array, share: Float64Array, out: V3,
): void {
  const at = (ax: number, ay: number, az: number): number => field(l, everything, l.count, ax, ay, az)
  const e = 0.35 * mm
  let nx = at(x + e, y, z) - at(x - e, y, z)
  let ny = at(x, y + e, z) - at(x, y - e, z)
  let nz = at(x, y, z + e) - at(x, y, z - e)
  const s = 1 / (Math.hypot(nx, ny, nz) || 1)
  nx *= s
  ny *= s
  nz = Math.max(nz * s, 0)
  const r = blend(l, everything, l.count, x, y, z, tissue, share)
  // How much room there is over the skin: folds between parts are darker.
  let open = 1
  for (const step of [0.35, 0.9, 1.9]) {
    open = Math.min(open, 0.12 + 0.88 * Math.max(0, at(x + nx * step * r, y + ny * step * r, z + nz * step * r) / (step * r)))
  }
  const key = nx * KEY[0] + ny * KEY[1] + nz * KEY[2]
  // A soft shadow of the other parts.
  let sun = 1
  for (let k = 0, s2 = 0.6 * r; k < 9 && sun > 0.02; k++) {
    const d = field(l, everything, l.count, x + nx * 0.1 * r + KEY[0] * s2, y + ny * 0.1 * r + KEY[1] * s2, z + nz * 0.1 * r + KEY[2] * s2)
    sun = Math.min(sun, Math.max(0, 0.5 + 0.5 * d / (0.22 * s2)))
    s2 += Math.max(d, 0.5 * r)
  }
  const behind = Math.max(0, nx * BACK[0] + ny * BACK[1] + nz * BACK[2])
  const wrap = Math.max(0, 0.30 + 0.70 * key) * (0.12 + 0.88 * sun)
  const sky = 0.5 + 0.5 * ny
  const [photo, chemo, gut, muscle, neural, bone, vascular, coat] = share
  const dense = 0.75 + 1.1 * photo + 1.6 * bone + 1.2 * (chemo + muscle + neural + coat) + gut - 0.5 * vascular
  const chord = r * Math.max(2 * nz, 0.7)
  const ds = chord / DEEP
  // Light bends towards the inside, so an edge is seen through its flesh and not past it.
  const inward = 1 / Math.hypot(nx, ny, nz + 1)
  const pass: V3 = [1, 1, 1]
  out[0] = out[1] = out[2] = 0
  for (let i = 0; i < DEEP; i++) {
    const deep = (i + 0.5) * ds
    const inside = Math.min(1, Math.max(0, -at(x - nx * inward * deep, y - ny * inward * deep, z - (nz + 1) * inward * deep) / r))
    // A clear skin, pigmented cells below it, gut and skeleton towards the axis; as in the live picture.
    const skin = smoothstep(0.02, 0.16, inside)
    const band = skin * (1 - smoothstep(0.35, 0.85, inside))
    const core = smoothstep(0.30, 0.75, inside)
    const flesh = 0.22 + 0.5 * skin
    const w = [
      flesh * 0.45, band * photo * 1.7, band * chemo * 1.8, core * gut * 3, skin * muscle * 2.2,
      smoothstep(0.70, 0.95, inside) * neural * 4, core * bone * 2.2, band * coat * 2,
    ]
    const sum = w[0] + w[1] + w[2] + w[3] + w[4] + w[5] + w[6] + w[7]
    const scatter = sum * dense * 0.52 / r
    for (let c = 0; c < 3; c++) {
      const hue = (STORED[c] * w[0] + pigment[c] * w[1] + TISSUE_COLORS[1][c] * w[2] + TISSUE_COLORS[2][c] * w[3]
        + TISSUE_COLORS[3][c] * w[4] + TISSUE_COLORS[4][c] * w[5] + TISSUE_COLORS[5][c] * w[6] + TISSUE_COLORS[7][c] * w[7]) / sum
      const absorb = ((1 - pigment[c]) * band * photo * 4.5 + 0.10 * flesh) / r
      const k = absorb + 0.55 * scatter
      const lit = LIGHT[c] * Math.exp(-k * r * (inside + 0.4 * (1 - wrap))) * wrap * (0.45 + 0.55 * open)
        + AROUND[c] * (0.25 + 0.75 * sky * sky) * open * Math.exp(-k * inside * r * 0.9)
        + EDGE[c] * 0.55 * behind * Math.exp(-k * r * inside)
      const t = Math.exp(-(absorb + scatter) * ds)
      out[c] += pass[c] * hue * lit * scatter / (absorb + scatter) * (1 - t)
      pass[c] *= t
    }
  }
  // Wet skin: a soft highlight, and a rim that shows the outline on a dark page.
  const hz = KEY[2] + 1
  const hs = 1 / Math.hypot(KEY[0], KEY[1], hz)
  const shine = Math.max(0, (nx * KEY[0] + ny * KEY[1] + nz * hz) * hs)
  const rim = (1 - nz) ** 3
  for (let c = 0; c < 3; c++) {
    out[c] += 0.16 * shine ** 60 * LIGHT[c] * open + 0.045 * shine ** 9 * LIGHT[c] * open + 0.22 * rim * EDGE[c] * (0.35 + 0.65 * sky)
  }
}

/** Steps for the common scale: the width of a drawing in millimetres. */
const WIDTHS = [12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400, 500]

/** The smallest step that holds every one of these lengths, so that a new body seldom changes the scale. */
export function commonWidth(lengths: number[]): number {
  const most = Math.max(0, ...lengths) * 1.04
  return WIDTHS.find((w) => w >= most) ?? Math.ceil(most)
}
