import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { CELLS, cellGrid, icosphere, nearestCell } from '../src/geo/icosphere'
import { kernelWeights } from '../src/geo/surface'
import { scale, unit, type V3 } from '../src/geo/vec'
import { balanceClouds, CLOUD, type CloudBalance, cloudFray, cloudLumps, type CloudSamples, drawnTau, frayedTau } from '../src/render/clouds'
import { lifeTint } from '../src/render/tint'
import { wavesAt } from '../src/render/waves'
import type { Creature } from '../src/model/types'

const RADIUS = 84.6
/** A streamed field with structure from the whole planet down to single cells. */
const tau = Float32Array.from({ length: CELLS }, (_, i) => {
  const p = cellGrid().body[i].up
  return 1.2 + 0.8 * Math.sin(3 * p[0] + p[2]) + (((i * 7919) % 100) / 100) * 0.8
})
const windOf = (dir: V3): V3 => [-4 * dir[1], 4 * dir[0], 0]

interface Drawn { s: CloudSamples; lumps: Float32Array; frayed: Float32Array }

function sample(level: number): Drawn {
  const g = icosphere(level)
  const n = g.pos.length / 3
  const dirAt = (i: number): V3 => [g.pos[3 * i], g.pos[3 * i + 1], g.pos[3 * i + 2]]
  const kernels = (at: (i: number) => V3): CloudSamples => {
    const cells: number[] = []
    const weights: number[] = []
    const start = new Uint32Array(n + 1)
    const home = new Uint16Array(n)
    let hint = 0
    for (let i = 0; i < n; i++) {
      const dir = at(i)
      hint = kernelWeights(dir, nearestCell(dir, hint), cells, weights)
      home[i] = hint
      start[i + 1] = cells.length
    }
    return { home, area: new Float32Array(n).fill(1), start, cell: Uint16Array.from(cells), weight: Float32Array.from(weights) }
  }
  const moved = kernels((i) => unit(cloudFray(scale(dirAt(i), RADIUS))))
  return {
    s: kernels(dirAt),
    lumps: Float32Array.from({ length: n }, (_, i) => cloudLumps(scale(dirAt(i), RADIUS), windOf(dirAt(i)))),
    frayed: frayedTau(moved, tau),
  }
}

/** Drawn over streamed optical depth, mean per cell. */
function ratios({ s, lumps, frayed }: Drawn, b: CloudBalance): number[] {
  const drawn = new Float64Array(CELLS)
  const points = new Float64Array(CELLS)
  for (let i = 0; i < lumps.length; i++) {
    drawn[s.home[i]] += drawnTau(s, b, lumps, frayed, i)
    points[s.home[i]]++
  }
  return Array.from(drawn, (v, i) => v / points[i] / tau[i])
}

describe('clouds', () => {
  const coarse = sample(6)
  const balance = balanceClouds(coarse.s, coarse.lumps, coarse.frayed, tau)

  it('give cells the optical depth they stream', () => {
    // Measured on other points than those the balance was made on.
    const fine = sample(7)
    const ratio = ratios(fine, balance)
    expect(ratio.reduce((a, b) => a + b, 0) / CELLS).toBeCloseTo(1, 1)
    // The planet as a whole keeps its cloud.
    const total = (weight: (i: number) => number): number => tau.reduce((a, v, i) => a + v * weight(i), 0)
    expect(Math.abs(total((i) => ratio[i]) / total(() => 1) - 1)).toBeLessThan(0.01)
    ratio.sort((a, b) => a - b)
    expect(ratio[0]).toBeGreaterThan(0.35)
    expect(ratio[Math.floor(0.01 * CELLS)]).toBeGreaterThan(0.6)
    expect(ratio[Math.floor(0.05 * CELLS)]).toBeGreaterThan(0.8)
    expect(ratio[Math.floor(0.95 * CELLS)]).toBeLessThan(1.2)
    expect(ratio[CELLS - 1]).toBeLessThan(1.6)
    // The balance is what does it: the same pattern without it strays much further.
    const flat = (v: number): Float32Array => new Float32Array(CELLS).fill(v)
    const mean = fine.lumps.reduce((a, v) => a + v, 0) / fine.lumps.length
    const spread = Math.sqrt(fine.lumps.reduce((a, v) => a + (v - mean) ** 2, 0) / fine.lumps.length)
    const free = ratios(fine, { centre: flat(mean), spread: flat(spread), lift: flat(0) }).sort((a, b) => a - b)
    const width = (v: number[]): number => v[Math.floor(0.95 * CELLS)] - v[Math.floor(0.05 * CELLS)]
    expect(width(free)).toBeGreaterThan(3 * width(ratio))
  })

  it('vary inside a cell from thin veil to thick cloud, more so where there is more cloud', () => {
    const { s, lumps, frayed } = coarse
    const spreadOf = (low: number, high: number): number => {
      const v = [...lumps.keys()].filter((i) => tau[s.home[i]] >= low && tau[s.home[i]] < high)
        .map((i) => Math.log(drawnTau(s, balance, lumps, frayed, i) / tau[s.home[i]]))
      const mean = v.reduce((a, b) => a + b, 0) / v.length
      return Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length)
    }
    expect(spreadOf(1.2, 9)).toBeGreaterThan(0.5)
    expect(spreadOf(1.2, 9)).toBeGreaterThan(1.1 * spreadOf(0, 0.8))
  })

  it('have the same constants on the CPU and in the shader', () => {
    const glsl = readFileSync(new URL('../src/render/shaders/clouds.glsl', import.meta.url), 'utf8')
    const found = Object.fromEntries([...glsl.matchAll(/^const \w+ (\w+) = ([^;]+);/gm)].map((m) => [m[1], Number(m[2])]))
    expect(found).toEqual(CLOUD)
  })
})

describe('tint of living carbon', () => {
  const body = (pigmentNm: number, radius: number): Creature => ({ pigmentNm, nodes: Float32Array.of(0, 0, 0, radius) }) as Creature
  const color = (nm: number): V3 => (nm === 660 ? [0, 0.5, 1] : [1, 0, 0])

  it('comes from the organisms of the cell, weighted by their size', () => {
    const t = lifeTint([
      { cell: 5, creatures: [body(660, 0.004)] },
      { cell: 9, creatures: [body(500, 0.002), body(660, 0.004)] },
    ], color)
    expect([...t.rgb.subarray(15, 18)]).toEqual([0, 0.5, 1])
    expect(t.rgb[27]).toBeCloseTo(1 / 9, 6)
    expect(t.rgb[29]).toBeCloseTo(8 / 9, 6)
  })

  it('has no colour where nothing was counted', () => {
    const t = lifeTint([{ cell: 5, creatures: [body(660, 0.004)] }, { cell: 6, creatures: [] }], color)
    expect([t.known[5], t.known[6], t.known[7]]).toEqual([1, 0, 0])
    expect(t.known.reduce((a, b) => a + b, 0)).toBe(1)
  })
})

describe('waves', () => {
  it('keep their place at any age of the world and move evenly', () => {
    const a = wavesAt(1e6)
    const b = wavesAt(1e6 + 0.01)
    for (let i = 0; i < 9; i++) {
      expect(a.slice(4 * i, 4 * i + 3)).toEqual(b.slice(4 * i, 4 * i + 3))
      const omega = Math.sqrt(9.81 * Math.hypot(a[4 * i], a[4 * i + 1], a[4 * i + 2]))
      const step = (b[4 * i + 3] - a[4 * i + 3] + 2 * Math.PI) % (2 * Math.PI)
      expect(step).toBeCloseTo(omega * 0.01, 4)
      expect(a[4 * i + 3]).toBeLessThan(2 * Math.PI)
    }
  })
})
