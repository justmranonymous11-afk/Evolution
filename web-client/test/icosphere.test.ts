import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { CELLS, cellGrid, icosphere, nearestCell } from '../src/geo/icosphere'
import { dot, unit, type V3 } from '../src/geo/vec'

/** Reference files come from `sim-geo/examples/emit_mesh_vectors.rs` and `sim-life/examples/emit_hull_vectors.rs`. */
const fixture = (name: string): Float64Array => {
  const b = readFileSync(new URL(`fixtures/${name}`, import.meta.url))
  return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))
}

describe('icosphere', () => {
  it('matches sim-geo cell order and positions bit for bit', () => {
    const rust = fixture('mesh_positions_f64le.bin')
    expect(rust.length).toBe(CELLS * 3)
    const bits = (a: Float64Array): BigUint64Array => new BigUint64Array(a.buffer, a.byteOffset, a.length)
    expect(bits(cellGrid().mesh.pos)).toEqual(bits(rust))
  })

  // `sphere.rs` normalises by division where `mesh.rs` multiplies, so the last bit can differ.
  it('matches the sim-life organism and geographic tangent frames within rounding', () => {
    const rust = fixture('tangent_frames_f64le.bin')
    const g = cellGrid()
    const ours = Float64Array.from(
      g.body.flatMap((b, i) => [...b.east, ...b.north, ...g.geo[i].east, ...g.geo[i].north]),
    )
    expect(ours.length).toBe(rust.length)
    expect(ours.reduce((worst, v, i) => Math.max(worst, Math.abs(v - rust[i])), 0)).toBeLessThan(4e-15)
  })

  it('has twelve five-neighbour cells and keeps coarse vertices first when refined', () => {
    const g = cellGrid()
    expect(g.neighbors.filter((n) => n.length === 5)).toHaveLength(12)
    expect(g.neighbors.filter((n) => n.length === 6)).toHaveLength(CELLS - 12)
    const fine = icosphere(6)
    expect(fine.pos.length / 3).toBe(40_962)
    expect(fine.pos.subarray(0, CELLS * 3)).toEqual(g.mesh.pos)
  })

  it('faces are wound outwards', () => {
    const { pos, faces } = cellGrid().mesh
    const v = (i: number): V3 => [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]]
    for (let f = 0; f < faces.length; f += 3) {
      const [a, b, c] = [v(faces[f]), v(faces[f + 1]), v(faces[f + 2])]
      const n: V3 = [
        (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
        (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
      ]
      expect(dot(n, a)).toBeGreaterThan(0)
    }
  })

  it('finds the nearest cell from any starting cell', () => {
    const g = cellGrid()
    let s = 7
    const rnd = (): number => ((s = (s * 48271) % 2147483647) / 2147483647) * 2 - 1
    for (let k = 0; k < 200; k++) {
      const d = unit([rnd(), rnd(), rnd()])
      let best = 0
      for (let i = 1; i < CELLS; i++) if (dot(g.body[i].up, d) > dot(g.body[best].up, d)) best = i
      expect(nearestCell(d, (k * 397) % CELLS)).toBe(best)
    }
  })
})
