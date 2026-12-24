import { describe, expect, it } from 'vitest'
import { CELLS, cellGrid } from '../src/geo/icosphere'
import { kernelWeights, Surface } from '../src/geo/surface'
import { add, dot, scale, unit, type V3 } from '../src/geo/vec'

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
