import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { commonWidth, drawBody, extent, field, lay } from '../../src/draw/body'
import { sdf } from '../../src/mesh/hull'
import { parse } from '../../src/net/contract'

const load = (name: string) => {
  const parsed = parse('GET /api/portrait/{world}/{tick}/{id}', JSON.parse(readFileSync(new URL(`../fixtures/observatory/portrait.${name}.json`, import.meta.url), 'utf8')).answer)
  if (!parsed.ok || !parsed.value.body) throw new Error('no body')
  return { ...parsed.value, body: parsed.value.body }
}
const all = (n: number): number[] => Array.from({ length: n }, (_, i) => i)

describe('body drawing', () => {
  it.each(['awake', 'largest', 'single_cell'])('uses the surface of the live picture (%s)', (name) => {
    const l = lay(load(name).body)
    const nodes = Float64Array.from(all(l.count).flatMap((i) => [l.at[3 * i], l.at[3 * i + 1], l.at[3 * i + 2], l.radius[i]]))
    const graph = { nodes, parents: Uint8Array.from(l.parent), webs: new Uint8Array() }
    for (let k = 0; k < 200; k++) {
      const p = [31, 57, 83].map((m, d) => ((k * m) % 61 - 30) * (d + 2) / 3)
      expect(field(l, all(l.count), l.count, p[0], p[1], p[2])).toBeCloseTo(sdf(p[0], p[1], p[2], graph, 0), 10)
    }
  })

  // Where limbs join, the skin swells a little over the parts, as in the live picture.
  it('covers as much as the body is wide, at the scale asked for', () => {
    const { body, pigment_nm } = load('awake')
    const [left, low, right, high] = extent(lay(body))
    const mm = 0.6
    const p = drawBody({ body, pigment_nm, width: 120, height: 120, mm_per_px: mm })
    const seen = all(120 * 120).filter((i) => p.data[4 * i + 3] > 127)
    const xs = seen.map((i) => i % 120)
    const ys = seen.map((i) => Math.floor(i / 120))
    expect(Math.abs((Math.max(...xs) - Math.min(...xs) + 1) * mm - (right - left))).toBeLessThan(3 * mm)
    expect(Math.abs((Math.max(...ys) - Math.min(...ys) + 1) * mm - (high - low))).toBeLessThan(3 * mm)
  })

  it('draws one cell as one disc of its size', () => {
    const { body, pigment_nm } = load('single_cell')
    const p = drawBody({ body, pigment_nm, width: 100, height: 100, mm_per_px: 0.2 })
    const cover = all(100 * 100).reduce((s, i) => s + p.data[4 * i + 3] / 255, 0) * 0.04
    expect(cover).toBeGreaterThan(Math.PI * 25 * 0.98)
    expect(cover).toBeLessThan(Math.PI * 25 * 1.06)
  })

  it('chooses one scale that holds every body', () => {
    expect(commonWidth([])).toBe(12)
    expect(commonWidth([10])).toBe(12)
    expect(commonWidth([10, 55.31])).toBe(60)
    expect(commonWidth([58.75])).toBe(80)
    expect(commonWidth([900])).toBe(936)
  })
})
