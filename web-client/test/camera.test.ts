import { describe, expect, it } from 'vitest'
import { formatLength, scaleBar } from '../src/camera/scale'
import { clearGround, compass, Flight, metresPerPixel, poseOf, projection, screenRay, toScreen, type View } from '../src/camera/view'
import { add, cross, dot, length, scale, sub, unit, type V3 } from '../src/geo/vec'

const R = 80
const view = (o: Partial<View> = {}): View => ({
  dir: unit([0.3, -0.6, 0.4]), height: -5.86, distance: 0.4, heading: 0.7, tilt: 1.1, shift: [0, 0], ...o,
})

describe('pose', () => {
  it('has orthonormal axes and looks at the focus from the set distance', () => {
    for (const tilt of [0, 0.8, 1.7]) {
      const p = poseOf(view({ tilt }), R)
      expect(dot(p.right, p.up)).toBeCloseTo(0, 12)
      expect(dot(p.right, p.forward)).toBeCloseTo(0, 12)
      expect(cross(p.forward, p.up)).toEqual(p.right)
      expect(length(sub(p.focus, p.eye))).toBeCloseTo(0.4, 12)
      expect(dot(unit(sub(p.focus, p.eye)), p.forward)).toBeCloseTo(1, 12)
    }
  })

  it('shows north up when looking straight down with heading zero', () => {
    const v = view({ tilt: 0, heading: 0 })
    const { north, east } = compass(v.dir)
    const p = poseOf(v, R)
    expect(dot(p.up, north)).toBeCloseTo(1, 12)
    expect(dot(p.right, east)).toBeCloseTo(1, 12)
  })
})

describe('projection', () => {
  it('agrees with toScreen and inverts through screenRay, including lens shift', () => {
    const v = view({ shift: [0.2, -0.1] })
    const p = poseOf(v, R)
    const point = add(p.focus, add(scale(p.right, 0.03), scale(p.up, 0.05)))
    const s = toScreen(p, v.shift, point, 1600, 900)
    const m = projection(p, 1600 / 900, v.shift)
    const rel = sub(point, p.eye)
    const clip = [0, 1, 3].map((r) => m[r] * rel[0] + m[4 + r] * rel[1] + m[8 + r] * rel[2])
    expect((clip[0] / clip[2] * 0.5 + 0.5) * 1600).toBeCloseTo(s.x, 3)
    expect((0.5 - clip[1] / clip[2] * 0.5) * 900).toBeCloseTo(s.y, 3)
    const ray = screenRay(p, v.shift, s.x, s.y, 1600, 900)
    expect(dot(ray, unit(rel))).toBeCloseTo(1, 12)
  })

  it('keeps micrometre steps apart in eye-relative single precision', () => {
    // Stored directly as f32, planet-centred positions 80 m out cannot resolve these steps.
    const p = poseOf(view({ distance: 0.03 }), R)
    const step = scale(p.right, 1e-6)
    const a = sub(p.focus, p.eye).map(Math.fround) as V3
    const b = sub(add(p.focus, step), p.eye).map(Math.fround) as V3
    expect(length(sub(b, a))).toBeGreaterThan(0.99e-6)
    expect(length(sub(b, a))).toBeLessThan(1.01e-6)
    expect(length(sub(add(p.focus, step).map(Math.fround) as V3, p.focus.map(Math.fround) as V3))).not.toBeCloseTo(1e-6, 7)
  })
})

describe('scale bar', () => {
  it('matches what is on screen at every zoom', () => {
    for (let d = 0.02; d < 700; d *= 1.13) {
      const v = view({ distance: d })
      const p = poseOf(v, R)
      const bar = scaleBar(metresPerPixel(d, 900), 160)
      const a = toScreen(p, v.shift, p.focus, 1600, 900)
      const b = toScreen(p, v.shift, add(p.focus, scale(p.right, bar.metres)), 1600, 900)
      expect(b.x - a.x).toBeCloseTo(bar.pixels, 6)
      expect(bar.pixels).toBeLessThanOrEqual(160.001)
      expect(bar.pixels).toBeGreaterThan(160 / 2.6)
    }
  })

  it('writes round lengths in readable units', () => {
    expect(scaleBar(1, 160).label).toBe('100 m')
    expect(scaleBar(0.0001, 160).label).toBe('1 cm')
    expect(scaleBar(0.00001, 160).label).toBe('1 mm')
    expect(formatLength(0.0427)).toBe('4.3 cm')
    expect(formatLength(12.4, 3)).toBe('12.4 m')
    expect(formatLength(1500)).toBe('1.5 km')
  })
})

describe('flight', () => {
  const a = view({ distance: 260, tilt: 0 })
  const b = view({ dir: unit([-0.9, 0.2, 0.1]), distance: 0.3, heading: -3, tilt: 1.3 })

  it('starts and ends exactly at its views', () => {
    const f = new Flight(a, b, R)
    expect(f.at(0).distance).toBeCloseTo(a.distance, 9)
    expect(dot(f.at(0).dir, a.dir)).toBeCloseTo(1, 12)
    expect(f.at(f.durationMs)).toEqual(b)
  })

  it('is continuous and rises above both ends for a long hop', () => {
    const near = { ...a, distance: 0.5 }
    const f = new Flight(near, b, R)
    let top = 0
    let previous = f.at(0)
    for (let t = 0; t <= f.durationMs; t += 16) {
      const v = f.at(t)
      expect(Math.abs(Math.log(v.distance / previous.distance))).toBeLessThan(0.12)
      top = Math.max(top, v.distance)
      previous = v
    }
    expect(top).toBeGreaterThan(20)
  })
})

it('clearGround keeps the eye above the bed', () => {
  const bed = (): number => -5.88
  const v = clearGround(view({ distance: 1, tilt: 1.9 }), R, bed)
  expect(v.tilt).toBeLessThan(1.6)
  expect(length(poseOf(v, R).eye) - R).toBeGreaterThan(-5.88)
})
