import { describe, expect, it } from 'vitest'
import { carryHeading, focusHeight, naturalTilt, Navigator, type Terrain } from '../src/camera/navigator'
import { compass, MAX_DISTANCE, MIN_DISTANCE, metresPerPixel, poseOf, toScreen, type View } from '../src/camera/view'
import { add, dot, scale, sub, unit, type V3 } from '../src/geo/vec'

const BED = -6
const terrain: Terrain = { radiusM: 80, seaLevelM: 0, ground: () => BED }
const start: View = { dir: unit([0.3, -0.6, 0.4]), height: BED + 0.02, distance: 0.5, heading: 0.7, tilt: 1.2, shift: [0, 0] }
const nav = (v: Partial<View> = {}): Navigator => new Navigator(terrain, { ...start, ...v })
/** Frames of 16 ms until the view rests, plus the one that lands exactly on the goal. */
const settle = (n: Navigator, from: number): View => {
  let now = from
  n.update(now)
  for (let i = 0; i < 1000 && n.moving; i++) n.update((now += 16))
  return n.update(now + 16)
}

describe('navigator', () => {
  it('is still at its start and after a jump', () => {
    const n = nav()
    expect(n.update(0)).toMatchObject({ distance: 0.5, heading: 0.7 })
    expect(n.moving).toBe(false)
    n.jumpTo({ ...start, distance: 3, tilt: 0.9 })
    const v = n.update(16)
    expect(v.distance).toBe(3)
    expect(v.tilt).toBeCloseTo(0.9, 12)
    expect(n.moving).toBe(false)
  })

  it('flies to exactly the asked view and stops', () => {
    const n = nav()
    n.update(0)
    const to: View = { dir: unit([-0.8, 0.1, 0.2]), height: BED + 0.03, distance: 0.2, heading: -1.1, tilt: 1.3, shift: [0.1, 0] }
    n.flyTo(to, 0)
    expect(n.moving).toBe(true)
    const v = settle(n, 0)
    expect(n.moving).toBe(false)
    expect(dot(v.dir, to.dir)).toBeCloseTo(1, 12)
    expect(v.distance).toBeCloseTo(0.2, 9)
    expect(v.height).toBeCloseTo(to.height, 9)
    expect(v.heading).toBeCloseTo(-1.1, 6)
  })

  it('moves the ground with the pointer', () => {
    const n = nav({ tilt: 0, heading: 0 })
    n.update(0)
    n.pan(100, 0, 900)
    const v = settle(n, 0)
    const { east } = compass(start.dir)
    // Dragging right shows what lies to the west.
    expect(dot(sub(v.dir, start.dir), east) * 80).toBeCloseTo(-100 * metresPerPixel(0.5, 900), 5)
  })

  it('stays within its zoom limits and holds the point under the pointer', () => {
    const n = nav()
    n.update(0)
    n.zoom(1e-9, null)
    expect(settle(n, 0).distance).toBeCloseTo(MIN_DISTANCE, 6)
    n.zoom(1e9, null)
    expect(settle(n, 10_000).distance).toBeCloseTo(MAX_DISTANCE, 1)
    const at = unit([0.31, -0.6, 0.4])
    n.jumpTo(start)
    n.update(20_000)
    n.zoom(0.5, at)
    const v = settle(n, 20_000)
    const gap = (d: V3): number => Math.acos(Math.min(1, dot(d, at)))
    expect(gap(v.dir) / gap(start.dir)).toBeCloseTo(0.5, 3)
  })

  it.each([[0.5, 0.25], [0.66, 0.6], [0.42, 0.7]])('keeps a place at (%f, %f) in the picture from the planet to the bed', (x, y) => {
    const n = nav({ distance: 340, height: 0, tilt: 0 })
    let now = 0
    n.update(now)
    const seen = (v: View, at: V3): { x: number; y: number } => toScreen(poseOf(v, 80), [0, 0], scale(at, 80 + BED), 1, 1)
    // The ground under the pointer: the focus moved by the pointer's offset, seen straight from above.
    const { north, east } = compass(start.dir)
    const reach = 2 * 340 * Math.tan(Math.PI / 12)
    const at = unit(add(start.dir, scale(add(scale(east, (x - 0.5) * reach * 0.3), scale(north, (0.5 - y) * reach * 0.3)), 1 / 80)))
    n.jumpTo({ ...start, distance: 340, height: 0, heading: 0, tilt: 0 })
    let last = n.update((now += 16))
    while (last.distance > 0.8) {
      const from = seen(last, at)
      n.zoom(0.68, at)
      const v = settle(n, now)
      now += 100_000
      const to = seen(v, at)
      // It may drift slowly while the focus sinks from the surface, but stays in the middle half.
      expect(Math.hypot(to.x - from.x, to.y - from.y)).toBeLessThan(0.05)
      expect(Math.max(Math.abs(to.x - 0.5), Math.abs(to.y - 0.5))).toBeLessThan(0.25)
      expect((Math.acos(Math.min(1, dot(v.dir, last.dir))) * 80) / last.distance).toBeLessThan(0.6)
      last = v
    }
    expect(Math.acos(Math.min(1, dot(last.dir, at))) * 80).toBeLessThan(2)
    // The view has gone down to the bed with it, not stayed at the surface.
    expect(last.height).toBeCloseTo(BED, 2)
  })

  it('follows a moving body until the hand takes over or it is gone', () => {
    const n = nav()
    let at: V3 | null = scale(unit([0.3, -0.59, 0.4]), 74.01)
    n.jumpTo(start, () => at)
    n.update(0)
    expect(n.following).toBe(true)
    at = scale(unit([0.3, -0.58, 0.4]), 74.05)
    const v = settle(n, 16)
    expect(dot(v.dir, unit(at))).toBeCloseTo(1, 10)
    expect(v.height).toBeCloseTo(-5.95, 3)
    // A slowly drifting body stays in the middle without the view ever coming to rest.
    for (let i = 0; i < 60; i++) {
      at = scale(unit([0.3, -0.58 + i * 1e-6, 0.4]), 74.05)
      n.update(9000 + 16 * i)
    }
    expect(n.arrived).toBe(true)
    at = null
    n.update(9990)
    expect(n.following).toBe(false)
  })
})

describe('focus and heading', () => {
  it('rides on the bed close up and on the sea surface from afar', () => {
    expect(focusHeight(terrain, start.dir, 0.3, 0.02)).toBeCloseTo(BED + 0.02, 12)
    expect(focusHeight(terrain, start.dir, 200, 0.02)).toBe(0)
  })

  it('looks straight down on the planet', () => {
    expect(naturalTilt(300)).toBe(0)
    expect(naturalTilt(0.5)).toBeCloseTo(1.17, 12)
  })

  it('carries the heading over a pole', () => {
    const { north } = compass(unit([0.01, 0, 1]))
    const h = carryHeading(unit([0.01, 0, 1]), 0, unit([-0.01, 0, 1]))
    const b = compass(unit([-0.01, 0, 1]))
    const ahead = north.map((_, i) => b.north[i] * Math.cos(h) + b.east[i] * Math.sin(h)) as V3
    expect(dot(ahead, north)).toBeGreaterThan(0.999)
  })
})
