import { describe, expect, it } from 'vitest'
import { add, cross, dot, type Q4, qRotate, qUnit, scale, type V3 } from '../src/geo/vec'
import { buildBody } from '../src/mesh/body'
import { fitRotation, grownFrom, writePose } from '../src/mesh/pose'

const rest = [0, 0, 0, 0.005, 0.012, 0, 0.003, 0.004, -0.006, 0.01, 0.003, 0.004, 0.018, 0.013, 0.011, 0.0035]
const parents = Uint8Array.of(0, 0, 0, 1)

/** The same reconstruction as `posed` in `creature.glsl`. */
const posed = (d: ArrayLike<number>, o: number, p: V3): V3 => {
  const q: Q4 = [d[o], d[o + 1], d[o + 2], d[o + 3]]
  const e: V3 = [d[o + 4], d[o + 5], d[o + 6]]
  const v: V3 = [q[0], q[1], q[2]]
  const t = scale(add(add(scale(e, q[3]), scale(v, -d[o + 7])), cross(v, e)), 2)
  return add(qRotate(q, p), t)
}
const move = (q: Q4, t: V3): number[] =>
  Array.from({ length: 4 }, (_, i) => [...add(qRotate(q, rest.slice(4 * i, 4 * i + 3) as V3), t), rest[4 * i + 3]]).flat()

describe('pose', () => {
  it.each<[string, Q4]>([
    ['identity', [0, 0, 0, 1]],
    ['a turn in heading', qUnit([0, 0, 0.8, 0.5])],
    ['a half turn', [0, 0, 1, 0]],
    ['a tumble', qUnit([0.4, -0.7, 0.2, -0.3])],
  ])('recovers %s', (_name, q) => {
    const fit = fitRotation(rest, move(q, [0.1, 0, -0.2]))
    expect(Math.abs(fit[0] * q[0] + fit[1] * q[1] + fit[2] * q[2] + fit[3] * q[3])).toBeCloseTo(1, 6)
  })

  it('carries every rest node exactly onto its streamed position, bent or not', () => {
    const now = move(qUnit([0.1, 0.2, 0.9, 0.3]), [0.3, -0.1, 0.02])
    now[12] += 0.006
    now[14] -= 0.004
    const out = new Float32Array(4 * 8)
    writePose(rest, now, parents, out, 0, 8)
    for (let i = 0; i < 4; i++) {
      const p = posed(out, 8 * i, rest.slice(4 * i, 4 * i + 3) as V3)
      for (let d = 0; d < 3; d++) expect(p[d]).toBeCloseTo(now[4 * i + d], 7)
      const q = out.subarray(8 * i, 8 * i + 4)
      expect(Math.hypot(...q)).toBeCloseTo(1, 5)
    }
  })

  it('poses the mesh of a body from before it grew on the nodes it still has', () => {
    const now = [...move(qUnit([0.1, 0.2, 0.9, 0.3]), [0.3, -0.1, 0.02]), 0.4, 0.4, 0.4, 0.002]
    expect(grownFrom(parents, Uint8Array.of(...parents, 3))).toBe(true)
    expect(grownFrom(parents, Uint8Array.of(0, 0, 1, 1, 3))).toBe(false)
    expect(grownFrom(parents, parents.subarray(0, 3))).toBe(false)
    const out = new Float32Array(4 * 8)
    writePose(rest, now, parents, out, 0, 8)
    for (let i = 0; i < 4; i++) {
      const p = posed(out, 8 * i, rest.slice(4 * i, 4 * i + 3) as V3)
      for (let d = 0; d < 3; d++) expect(p[d]).toBeCloseTo(now[4 * i + d], 7)
    }
  })
})

describe('body mesh', () => {
  const m = buildBody({ nodes: Float64Array.from(rest), parents, webs: new Uint8Array() }, 40)
  const count = m.positions.length / 3

  it('has over 500 welded vertices with outward unit normals', () => {
    expect(count).toBeGreaterThan(500)
    for (let f = 0; f < m.indices.length; f += 3) {
      const p = (k: number): V3 => m.positions.slice(3 * m.indices[f + k], 3 * m.indices[f + k] + 3) as unknown as V3
      const [a, b, c] = [p(0), p(1), p(2)]
      const face = cross([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]])
      const v = m.indices[f]
      const n: V3 = [m.normals[4 * v], m.normals[4 * v + 1], m.normals[4 * v + 2]]
      expect(Math.hypot(...n)).toBeGreaterThan(125)
      if (Math.hypot(...face) > 1e-9) expect(dot(face, n)).toBeGreaterThan(0)
    }
  })

  it('weights sum to 255 and name real nodes', () => {
    for (let v = 0; v < count; v++) {
      expect(m.weights.subarray(4 * v, 4 * v + 4).reduce((a, b) => a + b, 0)).toBe(255)
      for (const b of m.bones.subarray(4 * v, 4 * v + 4)) expect(b).toBeLessThan(4)
      expect(Math.hypot(...m.limbs.subarray(4 * v, 4 * v + 3))).toBeLessThan(128)
    }
  })

  it('knows at the tip of a limb which way the rest of the body lies', () => {
    let tips = 0
    for (let v = 0; v < count; v++) {
      const i = m.bones[4 * v]
      if (parents.includes(i) || m.weights[4 * v] < 254) continue
      const [a, b] = [parents[i], i].map((k) => rest.slice(4 * k, 4 * k + 3) as unknown as V3)
      const way: V3 = [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
      expect(dot(m.limbs.slice(4 * v, 4 * v + 3) as unknown as V3, way) / Math.hypot(...way) / 127).toBeGreaterThan(0.95)
      tips++
    }
    expect(tips).toBeGreaterThan(20)
  })
})
