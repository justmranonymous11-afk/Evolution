import { describe, expect, it } from 'vitest'
import { carryHeading, focusHeight, naturalTilt, Navigator, type Terrain } from '../src/camera/navigator'
import { compass, MAX_DISTANCE, MIN_DISTANCE, metresPerPixel, type View } from '../src/camera/view'
import { dot, scale, sub, unit, type V3 } from '../src/geo/vec'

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

  const far: View = { dir: unit([-0.8, 0.1, 0.2]), height: BED + 0.03, distance: 0.2, heading: -1.1, tilt: 1.3, shift: [0.1, 0] }

  it('says how a flight ended', async () => {
    const n = nav()
    n.update(0)
    const whole = n.flyTo(far, 0)
    settle(n, 0)
    await expect(whole).resolves.toBe('arrived')
    const broken = n.flyTo(start, 20_000)
    n.update(20_300)
    n.zoom(1.2, null)
    await expect(broken).resolves.toBe('interrupted')
    const other = n.flyTo(start, 40_000)
    const next = n.flyTo(far, 40_100)
    await expect(other).resolves.toBe('interrupted')
    settle(n, 40_100)
    await expect(next).resolves.toBe('arrived')
  })

  it('ends a flight at its end point when asked to', async () => {
    const n = nav()
    n.update(0)
    const landing = n.flyTo(far, 0)
    n.update(100)
    n.finish()
    await expect(landing).resolves.toBe('arrived')
    const v = n.update(116)
    expect(v.distance).toBeCloseTo(0.2, 9)
    expect(dot(v.dir, far.dir)).toBeCloseTo(1, 12)
    expect(n.moving).toBe(false)
  })

  it('lets a flight end at another place at the same time', async () => {
    const n = nav()
    n.update(0)
    const landing = n.flyTo(far, 0)
    const before = n.update(200)
    const other: View = { ...far, dir: unit([-0.79, 0.14, 0.2]), distance: 0.3 }
    n.redirect(other, 200, null)
    expect(n.update(201).distance / before.distance).toBeCloseTo(1, 1)
    const v = settle(n, 217)
    await expect(landing).resolves.toBe('arrived')
    expect(dot(v.dir, other.dir)).toBeCloseTo(1, 12)
    expect(v.distance).toBeCloseTo(0.3, 9)
  })

  it('turns with the sky about the axis of the planet', () => {
    const n = nav({ distance: 150 })
    n.update(0)
    n.turnWest(0.1)
    const v = settle(n, 16)
    expect(v.dir[2]).toBeCloseTo(start.dir[2], 9)
    expect(Math.atan2(v.dir[1], v.dir[0]) - Math.atan2(start.dir[1], start.dir[0])).toBeCloseTo(0.1, 6)
    expect(v.heading).toBeCloseTo(0.7, 9)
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

  it('comes down on the bed, whatever lay under the middle of the planet', () => {
    const there = unit([0.5, -0.5, 0.4])
    for (const under of [3, -9]) {
      // Land or deep water where the zoom begins, a bed six metres down where it ends.
      const hilly: Terrain = { ...terrain, ground: (d) => dot(d, start.dir) > 0.999 ? under : BED }
      const n = new Navigator(hilly, { ...start, distance: 340, tilt: 0, height: 0 })
      n.update(0)
      let now = 0
      while (n.view.distance > 0.8) {
        n.zoom(0.5, there)
        for (let i = 0; i < 100; i++) n.update((now += 16))
      }
      expect(dot(n.view.dir, there)).toBeGreaterThan(0.9999)
      expect(n.view.height - BED, `from ${under} m`).toBeCloseTo(0.01, 2)
      expect(n.view.tilt).toBeCloseTo(naturalTilt(n.view.distance), 2)
    }
  })

  it('stays at the height of a body in open water when it lets go of it', () => {
    const n = nav()
    n.update(0)
    n.follow(() => scale(start.dir, 80 + BED + 1.5))
    settle(n, 16)
    n.release()
    expect(settle(n, 20_000).height).toBeCloseTo(BED + 1.5, 3)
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
