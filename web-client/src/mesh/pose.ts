/**
 * Body pose from streamed node positions. Bones are the node transforms that carry the rest pose
 * onto the current nodes: one rotation for the whole body, then the bend left at each node.
 */
import { add, cross, dot, length, type Q4, qArc, qMul, qRotate, qUnit, scale, sub, unit, type V3 } from '../geo/vec'

const at = (n: ArrayLike<number>, i: number): V3 => [n[4 * i], n[4 * i + 1], n[4 * i + 2]]

/** Best-fit rotation of `rest` onto `now` (Horn), both `x y z r` lists relative to node 0. */
export function fitRotation(rest: ArrayLike<number>, now: ArrayLike<number>): Q4 {
  const n = rest.length / 4
  const s = [0, 0, 0, 0, 0, 0, 0, 0, 0]
  const centre = (p: ArrayLike<number>): V3 => {
    let c: V3 = [0, 0, 0]
    for (let i = 0; i < n; i++) c = add(c, at(p, i))
    return scale(c, 1 / n)
  }
  const a = centre(rest)
  const b = centre(now)
  let size = 0
  for (let i = 0; i < n; i++) {
    const p = sub(at(rest, i), a)
    const q = sub(at(now, i), b)
    size += dot(p, p) + dot(q, q)
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) s[3 * r + c] += p[r] * q[c]
  }
  if (size < 1e-14) return [0, 0, 0, 1]
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = s
  // Horn's matrix ordered w x y z, shifted to be positive definite for power iteration.
  const m = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, yy - xx - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, zz - xx - yy],
  ]
  for (let i = 0; i < 4; i++) m[i][i] += size
  let best: number[] = [1, 0, 0, 0]
  let bestGain = -Infinity
  // Several starts: a half turn is orthogonal to the identity.
  for (const start of [[1, 0, 0, 0], [0.1, 1, 0, 0], [0.1, 0, 1, 0], [0.1, 0, 0, 1]]) {
    let v = start
    for (let k = 0; k < 40; k++) {
      const w = m.map((row) => row.reduce((t, e, j) => t + e * v[j], 0))
      const l = Math.hypot(...w)
      v = w.map((e) => e / l)
    }
    const gain = m.reduce((t, row, i) => t + v[i] * row.reduce((u, e, j) => u + e * v[j], 0), 0)
    if (gain > bestGain + 1e-9 * size) {
      bestGain = gain
      best = v
    }
  }
  return qUnit([best[1], best[2], best[3], best[0]])
}

/** Whether a body is an earlier one with nodes added at its end, so that a mesh of the earlier one still fits. */
export function grownFrom(earlier: Uint8Array, now: Uint8Array): boolean {
  return earlier.length <= now.length && earlier.every((p, i) => p === now[i])
}

/** Writes a unit dual quaternion (`x y z w`, dual `x y z w`) per node, `stride` floats apart. */
export function writePose(
  rest: ArrayLike<number>, now: ArrayLike<number>, parents: Uint8Array, out: Float32Array, offset: number, stride: number,
): void {
  const n = parents.length
  const whole = fitRotation(rest, now)
  const bend: V3[] = Array.from({ length: n }, () => [0, 0, 0])
  const joints = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    const p = parents[i]
    if (p === i) continue
    const a = sub(at(rest, i), at(rest, p))
    const b = sub(at(now, i), at(now, p))
    if (length(a) < 1e-9 || length(b) < 1e-9) continue
    const q = qArc(qRotate(whole, unit(a)), unit(b))
    const v: V3 = [q[0], q[1], q[2]] // small bends add up in half-angle space
    for (const j of [i, p]) {
      bend[j] = add(bend[j], v)
      joints[j]++
    }
  }
  for (let i = 0; i < n; i++) {
    const v = joints[i] > 0 ? scale(bend[i], 1 / joints[i]) : bend[i]
    const local = qUnit([v[0], v[1], v[2], Math.sqrt(Math.max(0, 1 - dot(v, v)))])
    const q = qMul(local, whole)
    const t = sub(at(now, i), qRotate(q, at(rest, i)))
    const xyz: V3 = [q[0], q[1], q[2]]
    const dual = scale(add(scale(t, q[3]), cross(t, xyz)), 0.5)
    out.set([q[0], q[1], q[2], q[3], dual[0], dual[1], dual[2], -0.5 * dot(t, xyz)], offset + i * stride)
  }
}
