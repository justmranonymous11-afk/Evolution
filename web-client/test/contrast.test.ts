import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

const css = readFileSync(new URL('../src/style.css', import.meta.url), 'utf8')
const token = (name: string): string => {
  const hit = new RegExp(`--${name}: (#[0-9a-f]{6});`).exec(css)
  if (!hit) throw new Error(`no token --${name}`)
  return hit[1]
}
type Rgb = [number, number, number]
const rgb = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as Rgb
const luminance = (c: Rgb): number => {
  const [r, g, b] = c.map((v) => v / 255).map((v) => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}
const contrast = (a: Rgb, b: Rgb): number => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)
  return (hi + 0.05) / (lo + 0.05)
}
/** `front` at `alpha` over `back`. */
const over = (front: Rgb, alpha: number, back: Rgb): Rgb => front.map((v, i) => v * alpha + back[i] * (1 - alpha)) as Rgb
const alphaOf = (name: string): number => {
  const hit = new RegExp(`--${name}: rgb\\(\\d+ \\d+ \\d+ / ([\\d.]+)\\);`).exec(css)
  if (!hit) throw new Error(`no token --${name}`)
  return Number(hit[1])
}

const WHITE: Rgb = [255, 255, 255]
const panel = rgb(token('panel'))

describe('colours', () => {
  it('has the contrast of the plan on a sheet', () => {
    const wanted = { text: 16.9, quiet: 10.3, person: 13.6, fault: 8.3, live: 12.4, rule: 5.6, chart: 6.4, 'chart-person': 6.7 }
    for (const [name, least] of Object.entries(wanted)) {
      expect(contrast(rgb(token(name)), panel), name).toBeGreaterThan(least - 0.06)
    }
  })

  it('stays readable on a sheet over the whitest picture', () => {
    const worst = over(panel, alphaOf('sheet'), WHITE)
    expect(contrast(rgb(token('text')), worst)).toBeGreaterThan(12)
    expect(contrast(rgb(token('quiet')), worst)).toBeGreaterThan(7)
    expect(contrast(rgb(token('person')), worst)).toBeGreaterThan(9)
    expect(contrast(rgb(token('rule')), worst)).toBeGreaterThan(3)
  })

  it('keeps narration readable over white cloud', () => {
    const worst = over(rgb(token('ink')), alphaOf('shade'), WHITE)
    expect(contrast(rgb(token('text')), worst)).toBeGreaterThan(8)
  })

  it('writes colours of text only as tokens', () => {
    const rules = css.slice(css.indexOf('/* --- picture --- */'))
    for (const [, value] of rules.matchAll(/(?:^|[;{\s])color: ([^;]+);/g)) expect(value).toMatch(/^var\(--/)
  })
})
