import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { expectedExposure, lightOnGround } from '../src/render/exposure'
import { exposureFor } from '../src/render/meter'
import { noiseData } from '../src/render/noise'
import { shaderSource } from '../src/render/shaders'
import { WATER_N } from '../src/render/water'

const text = (name: string): string => readFileSync(new URL(`../src/render/${name}`, import.meta.url), 'utf8')
const glsl = (name: string): string => text(`shaders/${name}`)
const constants = (source: string): Record<string, number> =>
  Object.fromEntries([...source.matchAll(/^const float (\w+) = ([\d.]+);/gm)].map((m) => [m[1], Number(m[2])]))

describe('exposure after a cut', () => {
  // Read by the light meter at tick 40,000 of the reference world, 0.52 m from the sea bed by daylight:
  // height of the star, depth, streamed cloud, what the meter asked for.
  const METERED = [
    [0.856, 4.93, 0.86, 1.956], [0.626, 6.17, 0.86, 3.257], [0.780, 6.56, 0.82, 2.608], [0.605, 5.62, 0.78, 3.81],
    [0.332, 5.68, 0.90, 7.117], [0.656, 7.01, 1.25, 2.847], [0.481, 6.38, 1.41, 4.822], [0.618, 4.60, 1.14, 4.245],
    [0.267, 4.21, 1.02, 6.271], [0.934, 4.90, 0.90, 1.955], [0.316, 5.73, 1.69, 8.228], [0.505, 6.69, 1.80, 5.376],
    [0.673, 6.56, 1.61, 3.202], [0.321, 6.74, 1.25, 5.947], [0.631, 7.63, 0.71, 2.304], [0.828, 5.94, 0.67, 1.871],
  ]

  it('expects what the meter then asks for by day', () => {
    const stops = METERED.map(([mu, depth, cloudTau, wanted]) =>
      Math.log2(expectedExposure({ mu, depth, cloudTau, luminosity: 1 }, 0.52, 0) / wanted))
    expect(Math.abs(stops.reduce((a, b) => a + b, 0) / stops.length)).toBeLessThan(0.3)
    for (const s of stops) expect(Math.abs(s)).toBeLessThan(1)
  })

  // The same by the light of the lamp: height of the star, distance, what the meter asked for. The bed is
  // basalt in some places and pale sediment in others, which the light alone does not tell.
  const BY_LAMP = [
    [-0.355, 0.52, 3.268], [-0.687, 0.52, 0.877], [-0.925, 0.52, 1.972], [-0.321, 0.52, 1.157], [-0.569, 0.52, 1.352],
    [-0.709, 0.52, 3.801], [0.005, 0.52, 1.293], [0.069, 0.52, 4.132], [-0.016, 0.52, 1.448], [-0.067, 0.52, 2.251],
    [0.002, 0.52, 1.433], [-0.059, 0.52, 2.078],
    [-0.355, 2, 7.268], [-0.687, 2, 4.794], [-0.925, 2, 4.287], [-0.321, 2, 2.644], [-0.569, 2, 3.199], [-0.709, 2, 9.522],
  ]

  it('expects the light of the lamp on the bed at dusk and at night', () => {
    const stops = BY_LAMP.map(([mu, distance, wanted]) =>
      Math.log2(expectedExposure({ mu, depth: 5.5, cloudTau: 0.3, luminosity: 1 }, distance, 7) / wanted))
    expect(Math.abs(stops.reduce((a, b) => a + b, 0) / stops.length)).toBeLessThan(0.3)
    for (const s of stops) expect(Math.abs(s)).toBeLessThan(1.6)
  })

  it('shows no picture of a new place before the meter has read it', () => {
    const renderer = text('renderer.ts')
    const order = ['this.arrive(b)', 'this.drawBloom(b)', 'programs.film.use()'].map((s) => renderer.indexOf(s))
    expect(order.every((at) => at > 0)).toBe(true)
    expect(order).toEqual([...order].sort((a, b) => a - b))
    // Bodies get their meshes some frames after a cut; placed ones without a mesh are not in the picture yet.
    expect(renderer).toContain('this.creatures.shown > this.bodiesRead')
    expect(renderer).toMatch(/isNaN\(this\.exposure\)\) \{[^}]*this\.arrived = false/)
  })

  it('follows the light: less under more water, more cloud and a lower star', () => {
    const place = { mu: 0.8, depth: 5, cloudTau: 0.8, luminosity: 1 }
    const light = lightOnGround(place)
    expect(lightOnGround({ ...place, depth: 9 })).toBeLessThan(light)
    expect(lightOnGround({ ...place, cloudTau: 3 })).toBeLessThan(light)
    expect(lightOnGround({ ...place, mu: 0.3 })).toBeLessThan(light)
    expect(lightOnGround({ ...place, luminosity: 0.5 })).toBeCloseTo(light / 2, 6)
    expect(lightOnGround({ ...place, mu: -0.5 })).toBeLessThan(1e-3)
  })

  it('does not turn night into day: only the lamp lights the picture there', () => {
    const night = { mu: -0.5, depth: 5, cloudTau: 0.8, luminosity: 1 }
    expect(expectedExposure(night, 0.5, 0)).toBe(40) // the most it may give, far too little to see by
    expect(expectedExposure(night, 0.5, 10)).toBeLessThan(1)
  })

  it('lets the path of the star on the sea burn out, but no body under water', () => {
    const picture = Float32Array.from({ length: 576 }, (_, i) => (i < 40 ? 12 : 0.1))
    expect(exposureFor(picture, 0.90)).toBeCloseTo(2, 5)
    expect(exposureFor(picture)).toBeLessThan(0.05)
  })
})

it('the print lifts the shade of land by no more than the README says, and nothing from orbit', () => {
  const film = glsl('film.frag')
  const [, orbit, lift] = film.match(/gamma = ([\d.]+) \* uWhite\.w - \(light < 0\.18 \? ([\d.]+) \* between/)?.map(Number) ?? []
  const darkest = Number(film.match(/max\(light, ([\d.]+)\) \/ 0\.18/)?.[1])
  const stops = (w: number): number => (orbit * w - lift * 4 * w * (1 - w)) * Math.log2(darkest / 0.18)
  const most = Math.max(...Array.from({ length: 101 }, (_, i) => stops(i / 100)))
  expect(most).toBeGreaterThan(1.7)
  expect(most).toBeLessThan(1.85)
  expect(stops(0)).toBeCloseTo(0, 6) // beside a body
  expect(stops(1)).toBeLessThan(0) // from orbit more contrast, not less
})

describe('net of light under the waves', () => {
  const net = constants(glsl('caustics.glsl'))
  const mesh = (depth: number): number =>
    Math.min(Math.max(net.NET_MESH * depth, net.NET_LEAST), net.NET_LEAST * 2 ** (net.NET_SIZES - 1))

  it('bends the light by the same water as the page does', () => {
    expect(constants(glsl('light.glsl')).WATER_N).toBe(WATER_N)
  })

  it('moves light about without adding any', () => {
    const noise = noiseData()
    let sum = 0
    for (let i = 2; i < noise.length; i += 4) sum += 1 / (1 + (noise[i] / 255 / net.NET_THREAD) ** 2)
    expect(sum / (noise.length / 4)).toBeCloseTo(net.NET_MEAN, 2)
  }, 60_000)

  it('has wide soft meshes on a deep bed and small ones in the shallows', () => {
    expect(mesh(0.5)).toBe(net.NET_LEAST)
    expect(mesh(6)).toBeCloseTo(0.96, 5)
    expect(net.NET_BLUR).toBeGreaterThan(0.0093) // the width of the star's disc alone
    expect(net.NET_BLUR).toBeLessThan(0.2 * net.NET_MESH)
  })
})

describe('surface of the sea', () => {
  const medium = glsl('medium.frag')
  const list = (from: string): number[] => {
    const at = medium.indexOf(from)
    expect(at, from).toBeGreaterThan(0)
    return [...medium.slice(at + from.length, medium.indexOf(')', at + from.length)).matchAll(/[\d.]+/g)].map(Number)
  }
  const share = list('vec4 share = vec4(')
  const ends = list('vec4(0.006, 0.012, 0.04, 0.004), vec4(')

  it('drops each size of chop before its repeats could show as a grid', () => {
    const tiles = [/ASLANT \* p \/ ([\d.]+) - t\)/, /eased\(p \/ ([\d.]+) \+/, /p\.yzx \/ ([\d.]+) \+/, /p \* ASLANT \/ ([\d.]+) -/]
      .map((r) => Number(medium.match(r)?.[1]))
    expect(tiles).toEqual([1.3, 4.7, 17, 0.43])
    // Metres per pixel at which it is gone: a repeat is then still this many pixels wide.
    for (let i = 0; i < 4; i++) expect(tiles[i] / ends[i]).toBeGreaterThan(30)
  })

  it('never draws more slope than the wind gives', () => {
    const waves = Number(medium.match(/float most = ([\d.]+) \* rough/)?.[1])
    expect(share.reduce((a, b) => a + b, 0) + waves).toBeLessThan(0.85) // the rest is left to the glare
    expect(medium).toContain('0.003 + 0.00512 * wind') // Cox and Munk (1954), clean sea
  })

  it('has a glitter of mean one', () => {
    const gain = Number(medium.match(/pow\(turn, 6\.0\) \* ([\d.]+)/)?.[1])
    let sum = 0
    for (let i = 0; i < 1000; i++) sum += (0.5 + 0.5 * Math.sin((2 * Math.PI * i) / 1000)) ** 6 * gain
    expect(sum / 1000).toBeCloseTo(1, 3)
  })
})

it('shadows widen as the disc of the star does, which is as wide in the sky', () => {
  const { STAR_SPREAD } = constants(glsl('light.glsl'))
  const { WATER_SPREAD } = constants(glsl('shadow.glsl'))
  expect(STAR_SPREAD).toBeCloseTo(Math.tan((0.53 / 2) * (Math.PI / 180)), 3)
  expect(WATER_SPREAD).toBeGreaterThan(STAR_SPREAD)
})

it('a shadow stands though no probe has found what casts it', () => {
  expect(glsl('shadow.glsl')).not.toMatch(/return 1\.0/)
})

it('the triangles of the ground take no part in its light', () => {
  expect(glsl('ground.frag')).not.toMatch(/dFd[xy]/)
})

describe('ripple marks', () => {
  const { RIPPLE, RIPPLE_PATCH, RIPPLE_TURN } = constants(glsl('ground.frag'))
  // `ripples()` of ground.frag on level ground whose normal is z, and the wind along x.
  const K = (2 * Math.PI) / RIPPLE
  let seed = 1
  const random = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647
  const patches = new Map<string, number[]>()
  const patch = (key: string): number[] => {
    const r = patches.get(key) ?? [random(), random(), random()]
    patches.set(key, r)
    return r
  }
  /** Gradient of the phase over K, or null where no crest is drawn. */
  const slope = (p: number[]): number[] | null => {
    const q = p.map((v) => v / RIPPLE_PATCH)
    const sum = [0, 0, 0, 0, 0, 0] // the wave, then its gradient
    let all = 0
    for (let k = 0; k < 8; k++) {
      const at = [k & 1, (k >> 1) & 1, k >> 2].map((o, i) => Math.floor(q[i]) + o)
      const d = at.map((v, i) => q[i] - v)
      const near = 1 - d.reduce((a, v) => a + v * v, 0)
      if (near <= 0) continue
      const r = patch(at.join())
      const turn = (Math.floor(r[0]) - r[0] + 0.5) * RIPPLE_TURN
      const run = [Math.cos(turn), Math.sin(turn)]
      const phase = K * at.reduce((a, v, i) => a + (p[i] - v * RIPPLE_PATCH) * (run[i] ?? 0), 0) + 2 * Math.PI * r[1]
      const [c, s, high] = [Math.cos(phase), Math.sin(phase), 0.4 + 1.2 * r[2]]
      const weight = high * near * near
      sum[0] += weight * c
      sum[1] += weight * s
      all += weight
      for (const i of [0, 1]) {
        const fade = high * near * (-4 / (RIPPLE_PATCH * K)) * d[i]
        sum[2 + i] += fade * c - weight * s * run[i]
        sum[4 + i] += fade * s + weight * c * run[i]
      }
    }
    const high = sum[0] ** 2 + sum[1] ** 2
    if (Math.sqrt(high) / all < 0.14) return null
    return [0, 1].map((i) => (sum[0] * sum[4 + i] - sum[1] * sum[2 + i]) / high)
  }
  const slopes = Array.from({ length: 20_000 }, () => slope([60 * random(), 60 * random(), 60 * random()])).filter((g) => g !== null)
  const share = (v: number[], q: number): number => v.sort((a, b) => a - b)[Math.floor(q * v.length)]

  it('are as far apart as the README says, nearly everywhere', () => {
    const apart = slopes.map((g) => (100 * RIPPLE) / Math.hypot(...g))
    expect(readFileSync(new URL('../README.md', import.meta.url), 'utf8')).toContain('ripple marks 11.5 cm apart')
    expect(share(apart, 0.5)).toBeCloseTo(11.5, 0)
    expect(share(apart, 0.05)).toBeGreaterThan(9)
    expect(share(apart, 0.95)).toBeLessThan(14)
  })

  it('lie across the wind, with no rings', () => {
    const off = slopes.map((g) => (Math.abs(Math.atan2(g[1], g[0])) * 180) / Math.PI)
    expect(share(off, 0.5)).toBeLessThan(12)
    expect(share(off, 0.95)).toBeLessThan(25)
    expect(slopes.length).toBeGreaterThan(18_000) // crests end in few places only
  })
})

it('the frame block is filled exactly', () => {
  const block = shaderSource('ground.frag').match(/uniform Frame \{([\s\S]*?)\};/)?.[1] ?? ''
  const size = (type: string): number => (type === 'mat4' ? 16 : 4)
  let floats = 0
  for (const [, type, , many] of block.matchAll(/^\s*(mat4|vec4) (\w+)(?:\[(\d+)\])?;/gm)) floats += size(type) * Number(many ?? 1)
  const [, whole] = text('renderer.ts').match(/FRAME_FLOATS = ([^\n]+)/) ?? []
  expect(floats).toBe(whole.split('+').map((t) => t.split('*').map(Number).reduce((a, b) => a * b, 1)).reduce((a, b) => a + b, 0))
})
