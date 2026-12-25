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

  it('starts near what the meter then asks for, so that nobody arrives in the dark', () => {
    const stops = METERED.map(([mu, depth, cloudTau, wanted]) =>
      Math.log2(expectedExposure({ mu, depth, cloudTau, luminosity: 1 }, 0.52, 0) / wanted))
    expect(Math.abs(stops.reduce((a, b) => a + b, 0) / stops.length)).toBeLessThan(0.3)
    for (const s of stops) expect(Math.abs(s)).toBeLessThan(1)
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
    expect(medium).toContain('0.006 + 0.00512 * wind')
  })

  it('has a glitter of mean one', () => {
    const gain = Number(medium.match(/pow\(turn, 6\.0\) \* ([\d.]+)/)?.[1])
    let sum = 0
    for (let i = 0; i < 1000; i++) sum += (0.5 + 0.5 * Math.sin((2 * Math.PI * i) / 1000)) ** 6 * gain
    expect(sum / 1000).toBeCloseTo(1, 3)
  })
})

it('shadows widen as the disc of the star does', () => {
  const { STAR_SPREAD, WATER_SPREAD } = constants(glsl('shadow.glsl'))
  expect(STAR_SPREAD).toBeCloseTo(Math.tan((0.53 / 2) * (Math.PI / 180)), 3)
  expect(WATER_SPREAD).toBeGreaterThan(STAR_SPREAD)
})

it('the frame block is filled exactly', () => {
  const block = shaderSource('ground.frag').match(/uniform Frame \{([\s\S]*?)\};/)?.[1] ?? ''
  const size = (type: string): number => (type === 'mat4' ? 16 : 4)
  let floats = 0
  for (const [, type, , many] of block.matchAll(/^\s*(mat4|vec4) (\w+)(?:\[(\d+)\])?;/gm)) floats += size(type) * Number(many ?? 1)
  const [, whole] = text('renderer.ts').match(/FRAME_FLOATS = ([^\n]+)/) ?? []
  expect(floats).toBe(whole.split('+').map((t) => t.split('*').map(Number).reduce((a, b) => a * b, 1)).reduce((a, b) => a + b, 0))
})
