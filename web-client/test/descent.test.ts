import { describe, expect, it } from 'vitest'
import { bearingInto, descend, Descent, evenly, Redirected } from '../src/camera/descent'
import { poseOf, type View } from '../src/camera/view'
import { dot, length, scale, sub, unit, type V3 } from '../src/geo/vec'

const R = 80
const BED = -5
const from: View = { dir: unit([0.3, -0.9, 0.1]), height: 0, distance: 150, heading: -1.6, tilt: 0.96, shift: [0, -0.16] }
const to: View = { dir: unit([0.9, -0.3, 0.3]), height: BED + 0.03, distance: 0.16, heading: 0.4, tilt: 1.3, shift: [-1 / 3, 0.08] }
const sea = (): number => BED
const way = descend(from, to, 14_000, R, 0, sea)
const frames = Array.from({ length: 841 }, (_, i) => way.at((i * 14_000) / 840))
const eye = (v: View): V3 => poseOf(v, R).eye

describe('descent', () => {
  it('starts and ends exactly', () => {
    expect(way.durationMs).toBe(14_000)
    expect(frames[0].distance).toBeCloseTo(150, 9)
    expect(dot(frames[0].dir, from.dir)).toBeCloseTo(1, 12)
    expect(way.at(14_000)).toEqual(to)
    expect(way.at(99_000)).toEqual(to)
  })

  it('has one speed in the logarithm of the distance, with soft ends of 1.2 s', () => {
    const steps = frames.slice(1).map((v, i) => Math.log(frames[i].distance / v.distance))
    const middle = steps.slice(73, -73)
    const mean = middle.reduce((a, b) => a + b, 0) / middle.length
    for (const s of middle) expect(s).toBeCloseTo(mean, 6)
    expect(steps[0]).toBeLessThan(0.02 * mean)
    expect(steps[steps.length - 1]).toBeLessThan(0.02 * mean)
    expect(evenly(0.5, 0.1)).toBeCloseTo(0.5, 12)
  })

  it('never jumps: neither the eye nor the direction of view', () => {
    let turn = 0
    for (let i = 1; i < frames.length; i++) {
      const [a, b] = [frames[i - 1], frames[i]]
      expect(length(sub(eye(b), eye(a))) / a.distance).toBeLessThan(0.05)
      turn = Math.max(turn, Math.acos(Math.min(1, dot(poseOf(a, R).forward, poseOf(b, R).forward))))
    }
    // A sixtieth of a second each: at most about 40 degrees in a second.
    expect(turn).toBeLessThan(0.7 / 60 * 1.05)
  })

  it('goes through the water surface about half way, looking down', () => {
    const at = frames.findIndex((v) => length(eye(v)) < R)
    expect(at / 840).toBeGreaterThan(0.42)
    expect(at / 840).toBeLessThan(0.66)
    expect(frames[at].tilt).toBeLessThan(1.1)
    // Once below, it stays below.
    expect(frames.slice(at).every((v) => length(eye(v)) < R)).toBe(true)
    expect(way.crossing(R, 0)).toBeCloseTo(evenly(at / 840, 1200 / 14_000), 2)
  })

  it('has the place in the picture from the shore to the bed', () => {
    for (const v of frames.slice(180)) {
      const p = poseOf(v, R)
      const rel = sub(scale(to.dir, R + BED), p.eye)
      expect(Math.acos(dot(unit(rel), p.forward))).toBeLessThan(0.36)
    }
  })

  it('keeps above a mountain on its way', () => {
    const top = unit([0.6, -0.62, 0.2])
    const hill = (d: V3): number => dot(d, top) > Math.cos(0.12) ? 9 : BED
    const over = descend(from, to, 14_000, R, 0, hill)
    for (let t = 0; t <= 14_000; t += 50) {
      const e = eye(over.at(t))
      expect(length(e) - R - hill(scale(e, 1 / length(e)))).toBeGreaterThan(0)
    }
  })

  it('has five stills for those who do not want motion', () => {
    const stills = way.stills(R, 0)
    expect(stills).toHaveLength(5)
    expect(stills[0]).toBe(from)
    expect(stills[4]).toBe(to)
    expect(length(eye(stills[1]))).toBeGreaterThan(R + 5)
    expect(length(eye(stills[2]))).toBeLessThan(R)
    stills.slice(1).forEach((v, i) => expect(v.distance).toBeLessThan(stills[i].distance))
  })

  it('bends to another body without a jump and arrives there on time', () => {
    const other: View = { ...to, dir: unit([0.901, -0.299, 0.3]), heading: 1.2 }
    const next = new Redirected(way, new Descent(from, other, 14_000, 0.72), 9000)
    let last = next.at(8950)
    expect(last).toEqual(way.at(8950))
    for (let t = 9000; t <= 14_000; t += 16) {
      const v = next.at(t)
      expect(length(sub(eye(v), eye(last))) / last.distance).toBeLessThan(0.06)
      last = v
    }
    expect(next.at(14_000).heading).toBe(1.2)
  })

  it('knows the compass direction into a place', () => {
    expect(bearingInto(unit([1, -0.1, 0]), [1, 0, 0])).toBeCloseTo(Math.PI / 2, 6)
  })
})
