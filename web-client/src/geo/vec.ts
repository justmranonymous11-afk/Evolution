/** Plain `f64` vector and quaternion helpers. Quaternions are `[x, y, z, w]`. */
export type V3 = [number, number, number]
export type Q4 = [number, number, number, number]

export const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
export const scale = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k]
export const mix = (a: V3, b: V3, t: number): V3 => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
]
export const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
]
export const length = (a: V3): number => Math.sqrt(dot(a, a))
/** Same operation order as `unit` in `sim-geo/src/mesh.rs`, so results match bit for bit. */
export const unit = (a: V3): V3 => scale(a, 1 / Math.sqrt(dot(a, a)))

export const clamp = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x))
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t
export const smoothstep = (lo: number, hi: number, x: number): number => {
  const t = clamp((x - lo) / (hi - lo), 0, 1)
  return t * t * (3 - 2 * t)
}

/** Rotate `a` towards `b` along the great circle through both (unit vectors). */
export function slerpDir(a: V3, b: V3, t: number): V3 {
  const c = clamp(dot(a, b), -1, 1)
  if (c > 1 - 1e-12) return unit(mix(a, b, t))
  const angle = Math.acos(c)
  let side = sub(b, scale(a, c))
  if (length(side) < 1e-9) side = Math.abs(a[2]) < 0.9 ? cross(a, [0, 0, 1]) : cross(a, [1, 0, 0])
  return unit(add(scale(a, Math.cos(angle * t)), scale(unit(side), Math.sin(angle * t))))
}

export const qMul = (a: Q4, b: Q4): Q4 => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
]

export function qUnit(q: Q4): Q4 {
  const n = Math.hypot(q[0], q[1], q[2], q[3])
  return n > 1e-12 ? [q[0] / n, q[1] / n, q[2] / n, q[3] / n] : [0, 0, 0, 1]
}

export function qRotate(q: Q4, v: V3): V3 {
  const u: V3 = [q[0], q[1], q[2]]
  const t = scale(cross(u, v), 2)
  return add(add(v, scale(t, q[3])), cross(u, t))
}

/** Shortest-arc rotation from unit vector `a` to unit vector `b`. */
export function qArc(a: V3, b: V3): Q4 {
  const c = dot(a, b)
  if (c < -1 + 1e-9) {
    const axis = unit(Math.abs(a[2]) < 0.9 ? cross(a, [0, 0, 1]) : cross(a, [1, 0, 0]))
    return [axis[0], axis[1], axis[2], 0]
  }
  const v = cross(a, b)
  return qUnit([v[0], v[1], v[2], 1 + c])
}
