import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { type BodyGraph, cubicGrid, type Hull, tightGrid, triangulate } from '../src/mesh/hull'

/** Written by `sim-life/examples/emit_hull_vectors.rs` from the eight developmental fixtures. */
interface Form {
  name: string
  nodes: [number, number, number, number, number][]
  webs: [number, number, number][]
  vertices: number
  triangles: number
  closed: boolean
  vertexHash: number
  triangleHash: number
}
const reference = JSON.parse(readFileSync(new URL('fixtures/hull_forms.json', import.meta.url), 'utf8')) as {
  res: number
  forms: Form[]
}

const graph = (f: Form): BodyGraph => ({
  nodes: Float64Array.from(f.nodes.flatMap((n) => n.slice(0, 4))),
  parents: Uint8Array.from(f.nodes.map((n, i) => (n[4] === 255 ? i : n[4]))),
  webs: Uint8Array.from(f.webs.flat()),
})

const fnv = (words: Uint32Array): number => {
  let h = 0x811c9dc5
  for (const w of words) h = Math.imul(h ^ w, 0x01000193) >>> 0
  return h
}

export function topology(h: Hull): { boundary: number; nonManifold: number; misoriented: number; components: number } {
  const edges = new Map<number, [number, number]>()
  const parent = Int32Array.from({ length: h.vertices.length / 3 }, (_, i) => i)
  const find = (i: number): number => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]]
    return i
  }
  for (let t = 0; t < h.triangles.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = h.triangles[t + k]
      const b = h.triangles[t + ((k + 1) % 3)]
      const key = Math.min(a, b) * 2 ** 26 + Math.max(a, b)
      const e = edges.get(key) ?? [0, 0]
      e[0]++
      e[1] += a < b ? 1 : -1
      edges.set(key, e)
      parent[find(a)] = find(b)
    }
  }
  const counts = [...edges.values()]
  return {
    boundary: counts.filter((e) => e[0] === 1).length,
    nonManifold: counts.filter((e) => e[0] > 2).length,
    misoriented: counts.filter((e) => e[1] !== 0).length,
    components: new Set(Array.from(parent, (_, i) => find(i))).size,
  }
}

const closed = { boundary: 0, nonManifold: 0, misoriented: 0, components: 1 }

describe('welded hull', () => {
  it.each(reference.forms)('$name equals hull.rs vertex for vertex', (form) => {
    const g = graph(form)
    const h = triangulate(g, cubicGrid(g, reference.res))
    expect(h.vertices.length / 3).toBe(form.vertices)
    expect(h.triangles.length / 3).toBe(form.triangles)
    expect(fnv(h.triangles)).toBe(form.triangleHash)
    expect(fnv(new Uint32Array(h.vertices.buffer))).toBe(form.vertexHash)
  })

  it.each(reference.forms)('$name stays one closed surface on the trimmed grid', (form) => {
    const g = graph(form)
    const h = triangulate(g, tightGrid(g, 40))
    expect(topology(h)).toEqual(closed)
    expect(h.vertices.length / 3).toBeGreaterThan(500)
  })

  it('meshes a single cell as a sphere of the streamed radius', () => {
    const g: BodyGraph = { nodes: Float64Array.of(0.1, -0.2, 0.3, 0.005), parents: Uint8Array.of(0), webs: new Uint8Array() }
    const h = triangulate(g, tightGrid(g, 30))
    expect(topology(h)).toEqual(closed)
    for (let i = 0; i < h.vertices.length; i += 3) {
      const r = Math.hypot(h.vertices[i] - 0.1, h.vertices[i + 1] + 0.2, h.vertices[i + 2] - 0.3)
      expect(Math.abs(r - 0.005)).toBeLessThan(0.00006)
    }
  })
})
