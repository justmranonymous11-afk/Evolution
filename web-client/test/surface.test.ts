import { describe, expect, it } from 'vitest'
import { CELLS, cellGrid } from '../src/geo/icosphere'
import { kernelWeights, OVERSHOOT_M, Surface } from '../src/geo/surface'
import { add, dot, scale, unit, type V3 } from '../src/geo/vec'
import { placeBody } from '../src/model/world'

const relief = Float64Array.from({ length: CELLS }, (_, i) => {
  const p = cellGrid().body[i].up
  return 6 * Math.sin(4 * p[0] + 2 * p[1]) - 3 + 2 * Math.cos(9 * p[2]) + ((i * 7919) % 100) / 60
})
const surface = new Surface(80)
surface.update(relief)

describe('surface', () => {
  it('passes through every streamed elevation', () => {
    for (let i = 0; i < CELLS; i++) {
      const up = cellGrid().body[i].up
      expect(Math.abs(surface.smooth(up).height - relief[i])).toBeLessThan(1e-6)
      expect(Math.abs(surface.bed(up).height - relief[i])).toBeLessThan(1e-9)
    }
  })

  it('reproduces a level planet to within a few millimetres', () => {
    const flat = new Surface(80)
    flat.update(new Float64Array(CELLS).fill(-7))
    expect(flat.smooth(unit([0.3, -0.2, 0.7])).height).toBeCloseTo(-7, 9)
  })

  it('stays within the range of the cells around, also beside a lone peak', () => {
    const peak = new Surface(80)
    const e = new Float64Array(CELLS).fill(-9)
    e[700] = 18
    peak.update(e)
    const { up, east, north } = cellGrid().body[700]
    let lowest = 0
    for (let k = 0; k < 400; k++) {
      const r = 0.06 + 14 * Math.sqrt(k / 400)
      const a = k * 2.399963
      const dir = unit(add(up, add(scale(east, (r / 80) * Math.cos(a)), scale(north, (r / 80) * Math.sin(a)))))
      const h = peak.smooth(dir).height
      lowest = Math.min(lowest, h)
      expect(h).toBeLessThanOrEqual(18 + OVERSHOOT_M)
    }
    expect(lowest).toBeGreaterThanOrEqual(-9 - OVERSHOOT_M)
    expect(peak.smooth(up).height).toBeCloseTo(18, 6)
  })

  it('returns the normal of the surface it returns heights for', () => {
    for (const evaluate of [(d: V3) => surface.smooth(d), (d: V3) => surface.bed(d)]) {
      for (const cell of [17, 1423, 2309]) {
        const f = cellGrid().body[cell]
        for (const offset of [0.3, 1.6, 2.2, 2.7]) {
          const at = (x: number, y: number): V3 =>
            unit(add(f.up, add(scale(f.east, x / 80), scale(f.north, y / 80))))
          const point = (x: number, y: number): V3 => {
            const d = at(x, y)
            return scale(d, 80 + evaluate(d).height)
          }
          const e = 1e-3
          const a = point(offset + e, 0.2)
          const b = point(offset - e, 0.2)
          const n = evaluate(at(offset, 0.2)).normal
          const along = unit([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
          expect(Math.abs(dot(n, along))).toBeLessThan(0.02)
        }
      }
    }
  })

  it('keeps the bed level where the simulation keeps it level', () => {
    const f = cellGrid().body[1423]
    const d = unit(add(f.up, scale(f.east, 0.8 / 80)))
    const point = scale(d, 80 + surface.bed(d).height)
    expect(dot(point, f.up) - 80).toBeCloseTo(relief[1423], 6)
  })

  it('ignores changes too small to see', () => {
    const before = surface.revision
    expect(surface.update(relief.map((v) => v + 0.001))).toBe(false)
    expect(surface.revision).toBe(before)
  })
})

it('kernel weights sum to one and stay near the point', () => {
  const cells: number[] = []
  const weights: number[] = []
  const d = unit([0.2, 0.9, -0.4])
  kernelWeights(d, 0, cells, weights)
  expect(weights.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
  expect(cells.length).toBeGreaterThan(5)
  for (const c of cells) expect(dot(cellGrid().body[c].up, d)).toBeGreaterThan(0.99)
})

describe('bodies on a slope', () => {
  // Four nodes 3 cm apart resting on the level bed of the steepest cell, two metres from its centre.
  const tilt = (i: number): number => {
    const { up, east } = cellGrid().body[i]
    return dot(surface.bed(unit(add(up, scale(east, 2 / 80))), i).normal, up)
  }
  const cell = relief.reduce((best, _, i) => (tilt(i) < tilt(best) ? i : best), 0)
  const bed = relief[cell]
  const r = 0.004
  const body = (x: number, y: number, z: number): Float32Array =>
    Float32Array.from([[0, 0, 0], [0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03]].flatMap((p) => [x + p[0], y + p[1], z + p[2], r]))
  const f = cellGrid().body[cell]
  const height = (b: ReturnType<typeof placeBody>, i: number): number => {
    const n = b.nodes
    const at = add(b.root, add(scale(f.east, n[4 * i]), add(scale(f.north, n[4 * i + 1]), scale(f.up, n[4 * i + 2]))))
    const g = surface.bed(unit(at), cell)
    return (Math.hypot(...at) - 80 - g.height) * dot(g.normal, unit(at))
  }

  it('stand on the drawn bed with their shape unchanged', () => {
    let steepest = 1
    for (let k = 0; k < 12; k++) {
      const x = 2 * Math.cos(k * 0.52)
      const y = 2 * Math.sin(k * 0.52)
      const b = placeBody(surface, cell, body(x, y, bed + r), 20)
      const n = b.nodes
      steepest = Math.min(steepest, dot(surface.bed(unit(b.root), cell).normal, f.up))
      for (let i = 0; i < 3; i++) expect(Math.abs(height(b, i) - r)).toBeLessThan(0.002)
      expect(height(b, 3)).toBeCloseTo(r + 0.03, 2)
      expect(Math.hypot(n[4] - n[12], n[5] - n[13], n[6] - n[14])).toBeCloseTo(Math.hypot(0.03, 0.03), 6)
    }
    // The case is worth testing only where the drawn bed really slopes.
    expect(steepest).toBeLessThan(0.9)
  })

  it('leave the attitude of swimming bodies alone', () => {
    const b = placeBody(surface, cell, body(2, 0, bed + 1), 20)
    expect(b.nodes[4]).toBeCloseTo(0.03, 6)
    expect(b.nodes[6]).toBeCloseTo(0, 6)
  })
})
