import { describe, expect, it } from 'vitest'
import { differentPlans } from '../src/app/framing'
import { cellGrid } from '../src/geo/icosphere'
import type { V3 } from '../src/geo/vec'
import { length, scale } from '../src/geo/vec'
import { bodyDiagram, bodyLength, pie, widestAxes } from '../src/hud/diagram'
import { heightAboveBed, rankScenes, sceneScore, servedAround, type CellCensus } from '../src/net/census'
import { TISSUE_COUNT, type Creature } from '../src/model/types'
import { exposureFor } from '../src/render/meter'
import { cssColor, TISSUE_COLORS } from '../src/render/palette'
import { whiteBalance, daylightAt } from '../src/render/water'

const body = (id: number, parents: number[], cell = 0): Creature => {
  const n = parents.length
  const tissue = new Float32Array(n * TISSUE_COUNT)
  for (let i = 0; i < n; i++) tissue[i * TISSUE_COUNT] = 1
  return {
    id: BigInt(id), genome: 1n, cell, pigmentNm: 660, skinRgb: [0, 0, 0], biolumRgb: [0, 0, 0], gutFill: 0, energy: 1,
    nodes: Float32Array.from({ length: 4 * n }, (_, i) => (i % 4 === 3 ? 0.004 : i % 4 === 0 ? 0.01 * (i >> 2) : 0)),
    parents: Uint8Array.from(parents), webs: new Uint8Array(0), tissue, voltage: new Float32Array(n), mineral: new Float32Array(n),
  }
}
const chain = (n: number): number[] => Array.from({ length: n }, (_, i) => Math.max(0, i - 1))
const star = (n: number): number[] => Array.from({ length: n }, () => 0)

describe('choice of bodies', () => {
  it('takes one organism per plan and skips the simplest', () => {
    const picked = differentPlans([body(5, chain(12)), body(3, chain(12)), body(4, star(12)), body(6, [0, 0])], 5)
    expect(picked.map((c) => c.id)).toEqual([3n, 4n])
  })
})

describe('choice of scenes', () => {
  const sun = cellGrid().body[10].up
  const cell = (at: number, creatures: Creature[]): CellCensus => ({ cell: at, creatures } as CellCensus)

  it('prefers more plans, daylight and level ground, and never dry land', () => {
    const rich = cell(10, [body(1, chain(9)), body(2, star(9))])
    const poor = cell(10, [body(1, chain(9)), body(2, chain(9))])
    expect(sceneScore(rich, -5, 0, sun)).toBeGreaterThan(sceneScore(poor, -5, 0, sun))
    expect(sceneScore(rich, -5, 0, scale(sun, -1))).toBeLessThan(sceneScore(rich, -5, 0, sun))
    expect(sceneScore(rich, -5, 0, sun, 0.5)).toBeLessThan(sceneScore(rich, -5, 0, sun, 0))
    expect(sceneScore(rich, 2, 0, sun)).toBe(0)
  })

  it('prefers bodies that stand together to the same bodies far apart', () => {
    const near = [body(1, chain(9)), body(2, star(9))]
    const far = [body(1, chain(9)), body(2, star(9))]
    for (let i = 0; i < far[1].nodes.length; i += 4) far[1].nodes[i + 1] += 0.8
    expect(sceneScore(cell(10, near), -5, 0, sun)).toBeGreaterThan(sceneScore(cell(10, far), -5, 0, sun))
  })

  it('drops cells with nothing to show', () => {
    const cells = new Map([[10, cell(10, [body(1, chain(9))])], [11, cell(11, [body(2, [0])])]])
    const elevation = new Float64Array(2562).fill(-4)
    const ranked = rankScenes({ cells } as Parameters<typeof rankScenes>[0], elevation, 0, sun, () => 0)
    expect(ranked.map((c) => c.cell)).toEqual([10])
  })
})

describe('window around a cell', () => {
  const frame = (...cells: number[]): Creature[] => cells.map((c, i) => body(i + 1, [0], c))
  const wanted = (cell: number, offset: number): CellCensus => ({ cell, offset, creatures: [] })

  it('tells a server that seeks cells from one that ignores the request', () => {
    expect(servedAround(wanted(900, 4000), frame(700, 900, 950))).toBe(true)
    expect(servedAround(wanted(900, 4000), frame(1, 40, 120))).toBe(false)
    expect(servedAround(wanted(300, 700), frame(1, 40, 120))).toBe(false)
  })

  it('leaves it open when the start of the list holds the cell too', () => {
    expect(servedAround(wanted(40, 100), frame(1, 40, 120))).toBeNull()
  })
})

describe('height above the bed', () => {
  it('is the median lowest point, negative for bodies that reach into the bed', () => {
    const at = (id: number, z: number): Creature => {
      const c = body(id, [0, 0])
      c.nodes[2] = z
      c.nodes[6] = z + 0.01
      return c
    }
    const c = { cell: 10, creatures: [at(1, -4.996), at(2, -3), at(3, -5.02)] } as CellCensus
    expect(heightAboveBed(c, -5)).toBeCloseTo(0, 6)
    c.creatures = [at(3, -5.02)]
    expect(heightAboveBed(c, -5)).toBeCloseTo(-0.024, 6)
  })
})

describe('body diagram', () => {
  it('finds the long axis and measures the length with the end radii', () => {
    const c = body(1, chain(5))
    const [a, b] = widestAxes(Array.from({ length: 5 }, (_, i) => [0.01 * i, 0, 0] as V3))
    expect(Math.abs(a[0])).toBeCloseTo(1, 9)
    expect(length(b)).toBeCloseTo(1, 9)
    expect(bodyLength(c.nodes)).toBeCloseTo(0.048, 6)
  })

  it('shows a V as a V', () => {
    // Nodes of a five-node organism as streamed: all in one plane, at the same northing.
    const nodes: V3[] = [
      [0.1391, -0.5118, -6.0431], [0.1487, -0.5118, -6.0323], [0.1294, -0.5118, -6.0323],
      [0.1558, -0.5118, -6.0226], [0.1223, -0.5118, -6.0226],
    ]
    const [a, b] = widestAxes(nodes)
    expect(Math.abs(a[0])).toBeCloseTo(1, 2)
    expect(Math.abs(b[2])).toBeCloseTo(1, 2)
  })

  it('draws a body upright', () => {
    const c = body(1, [0, 0, 0])
    c.nodes.set([0, 0, 0, 0.004, 0.01, 0, 0.03, 0.004, -0.01, 0, 0.03, 0.004])
    const y = [...bodyDiagram(c, 'red', 200, 100).matchAll(/cy="([\d.]+)"/g)].map((m) => Number(m[1]))
    expect(y[0]).toBeGreaterThan(y[1])
    expect(y[1]).toBeCloseTo(y[2], 6)
  })

  it('colours a node by all its tissues, the largest underneath', () => {
    const c = body(1, [0])
    c.tissue.set([0.58, 0, 0.29, 0, 0, 0.13, 0, 0])
    const svg = bodyDiagram(c, 'rgb(1 2 3)', 200, 100)
    const gut = cssColor(TISSUE_COLORS[2])
    // Mostly photosynthetic, so the disc has the pigment colour and gut is a slice of a third.
    expect(svg.match(/<circle[^>]*fill="([^"]+)"/)?.[1]).toBe('rgb(1 2 3)')
    expect([...svg.matchAll(/<path[^>]*fill="([^"]+)"/g)].map((m) => m[1])).toEqual([gut, cssColor(TISSUE_COLORS[5])])
  })

  it('gives every slice of a pie its share of the disc', () => {
    const svg = pie([0.58, 0.29, 0.13], ['a', 'b', 'c'], 50, 50, 10.5)
    const arcs = [...svg.matchAll(/L([\d.]+) ([\d.]+)A10\.00 10\.00 0 [01] 1 ([\d.]+) ([\d.]+)Z/g)].map((m) => {
      const turn = (x: number, y: number): number => (Math.atan2(x - 50, 50 - y) / (2 * Math.PI) + 1) % 1
      return ((turn(Number(m[3]), Number(m[4])) - turn(Number(m[1]), Number(m[2]))) % 1 + 1) % 1
    })
    expect(arcs).toHaveLength(2)
    expect(arcs[0]).toBeCloseTo(0.29, 2)
    expect(arcs[1]).toBeCloseTo(0.13, 2)
    expect(pie([1, 0], ['a', 'b'], 5, 5, 4)).not.toContain('<path')
  })

  it('draws every node and one limb per joint', () => {
    const svg = bodyDiagram(body(1, chain(5)), 'rgb(1 2 3)', 200, 100)
    expect(svg.match(/<circle/g)).toHaveLength(5)
    expect(svg.match(/<line/g)).toHaveLength(4)
    expect(svg).not.toMatch(/NaN|Infinity/)
  })
})

describe('camera light', () => {
  it('lifts the median to a middle tone unless highlights would burn', () => {
    expect(exposureFor(new Float32Array(100))).toBe(0)
    const flat = exposureFor(new Float32Array(100).fill(0.1))
    expect(exposureFor(new Float32Array(100).fill(0.2))).toBeCloseTo(flat / 2, 6)
    const spiked = new Float32Array(100).fill(0.1).fill(50, 90)
    expect(exposureFor(spiked)).toBeLessThan(flat / 50)
    const small = new Float32Array(576).fill(0.1).fill(2, 564)
    expect(exposureFor(small)).toBeLessThan(flat / 3)
  })

  it('narrows the colour cast of deep water and keeps the brightness', () => {
    const light = daylightAt(6)
    const gain = whiteBalance(light, 0.5)
    const after = light.map((v, i) => v * gain[i])
    const y = (c: number[]): number => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    expect(after[2] / after[0]).toBeLessThan(light[2] / light[0])
    expect(after[2]).toBeGreaterThan(after[0])
    expect(y(after)).toBeCloseTo(y(light), 9)
  })
})
