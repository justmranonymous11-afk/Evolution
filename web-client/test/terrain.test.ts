import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { cubeDirections, cubeNeighbor, cubeTexel } from '../src/geo/cube'
import { CELLS, cellGrid, nearestCell } from '../src/geo/icosphere'
import { Surface } from '../src/geo/surface'
import { dot, type V3 } from '../src/geo/vec'
import { terrainShare } from '../src/render/ground'
import { addedHeight, growTerrain } from '../src/render/terrain'
import { WATER_A, WATER_B } from '../src/render/water'

describe('cube grid', () => {
  const size = 16
  const dirs = cubeDirections(size)
  const at = (i: number): V3 => [dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]]

  it('finds every texel again from its direction', () => {
    for (let i = 0; i < 6 * size * size; i++) expect(cubeTexel(at(i), size)).toBe(i)
  })

  it('has neighbours beside each other, across the edges of the faces too', () => {
    for (let i = 0; i < 6 * size * size; i++) {
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const j = cubeNeighbor(i, dx, dy, size)
        expect(j).not.toBe(i)
        expect(Math.acos(Math.min(1, dot(at(i), at(j))))).toBeLessThan(2.3 / size)
      }
    }
  })
})

describe('terrain between the cells', () => {
  const R = 80
  const size = 256
  const { body } = cellGrid()
  // Two continents 3 m above the sea with a ridge, in a sea 5 m deep.
  const elevation = Float64Array.from(body, ({ up }) =>
    (Math.abs(up[0]) > 0.85 ? 3 + 0.4 * Math.sin(9 * up[1]) : -5) + (up[0] > 0.85 && Math.abs(up[2]) < 0.06 ? 7 : 0))
  const rain = Float32Array.from(body, ({ up }) => 40 + 30 * up[1])
  const surface = new Surface(R)
  surface.update(elevation)
  const terrain = growTerrain(surface, rain, 0, size)
  const dirs = cubeDirections(size)
  const at = (i: number): V3 => [dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]]
  const added = (i: number): number => dot(at(i), [terrain[4 * i], terrain[4 * i + 1], terrain[4 * i + 2]])

  it('leaves every cell its streamed mean elevation', () => {
    const sum = new Float64Array(CELLS)
    const area = new Float64Array(CELLS)
    let hint = 0
    let square = 0
    for (let i = 0; i < 6 * size * size; i++) {
      const d = at(i)
      hint = nearestCell(d, hint)
      const w = Math.max(...d.map(Math.abs)) ** 3
      sum[hint] += added(i) * w
      square += added(i) ** 2 * w
      area[hint] += w
    }
    const means = Array.from(sum, (v, c) => v / area[c])
    expect(Math.max(...means.map(Math.abs))).toBeLessThan(0.15)
    // And yet there is relief.
    expect(Math.sqrt(square / area.reduce((a, b) => a + b, 0))).toBeGreaterThan(0.2)
  })

  it('is read between its texels as smoothly as the shader reads it', () => {
    for (let i = 0; i < 6 * size * size; i += 97) expect(addedHeight(terrain, at(i), size)).toBeCloseTo(added(i), 5)
    // Across the shore of a continent and over the edge of a face, in steps of a centimetre.
    let last: number | null = null
    for (let a = 0.2; a < 1.2; a += 0.01 / R) {
      const h = addedHeight(terrain, [Math.cos(a), Math.sin(a), 0.02], size)
      if (last !== null) expect(Math.abs(h - last)).toBeLessThan(0.12)
      last = h
    }
  })

  it('stands in full where a click on land leads and leaves the ground as streamed close up', () => {
    expect(terrainShare(34)).toBe(1)
    expect(terrainShare(340)).toBe(1)
    expect(terrainShare(17)).toBeGreaterThan(0)
    expect(terrainShare(17)).toBeLessThan(1)
    expect(terrainShare(10)).toBe(0)
    expect(terrainShare(0.1)).toBe(0)
  })

  it('leaves the open sea alone and is the same every time', () => {
    for (let i = 0; i < 6 * size * size; i++) if (Math.abs(at(i)[0]) < 0.6) expect(terrain[4 * i] === 0 && terrain[4 * i + 3] === 0).toBe(true)
    expect(growTerrain(surface, rain, 0, size)).toEqual(terrain)
  }, 60_000)

  it('has rivers that grow towards the sea', () => {
    const inland: number[] = []
    const mouths: number[] = []
    for (let i = 0; i < 6 * size * size; i++) {
      const x = Math.abs(at(i)[0])
      if (x > 0.975) inland.push(terrain[4 * i + 3])
      else if (x > 0.86 && x < 0.90) mouths.push(terrain[4 * i + 3])
    }
    expect(Math.max(...mouths)).toBeGreaterThan(Math.max(...inland))
  })
})

describe('sea water', () => {
  it('has the same constants on the CPU and in the shader', () => {
    const glsl = readFileSync(new URL('../src/render/shaders/light.glsl', import.meta.url), 'utf8')
    const vector = (name: string): number[] => (glsl.match(new RegExp(`const vec3 ${name} = vec3\\(([^)]+)\\)`))?.[1] ?? '').split(',').map(Number)
    expect(vector('WATER_A')).toEqual(WATER_A)
    expect(vector('WATER_B')).toEqual(WATER_B)
  })
})
