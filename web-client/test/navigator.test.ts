import { describe, expect, it } from 'vitest'
import { pickGround } from '../src/camera/pick'
import { carryHeading, focusHeight, naturalTilt, Navigator, type Grip, type Terrain } from '../src/camera/navigator'
import { compass, MAX_DISTANCE, MIN_DISTANCE, metresPerPixel, poseOf, toScreen, type View } from '../src/camera/view'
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

  const [width, height] = [1280, 720]
  /** The ground under a point of the picture, as a wheel or a pinch takes hold of it. */
  const gripIn = (t: Terrain, v: View, x: number, y: number): Grip => {
    const at = pickGround({ view: v, radiusM: t.radiusM, width, height }, t.ground, x * width, y * height)
    if (!at) throw new Error('no ground there')
    return { at, x: x * width, y: y * height, width, height }
  }
  /** Pixels between the place that is held and the pointer. */
  const slip = (t: Terrain, v: View, g: Grip): number => {
    const s = toScreen(poseOf(v, t.radiusM), v.shift, scale(g.at, t.radiusM + t.ground(g.at)), width, height)
    return s.depth > 0 ? Math.hypot(s.x - g.x, s.y - g.y) : Infinity
  }

  it('stays within its zoom limits and holds the point under the pointer', () => {
    const n = nav()
    n.update(0)
    n.zoom(1e-9, null)
    expect(settle(n, 0).distance).toBeCloseTo(MIN_DISTANCE, 6)
    n.zoom(1e9, null)
    expect(settle(n, 10_000).distance).toBeCloseTo(MAX_DISTANCE, 1)
    n.jumpTo(start)
    const g = gripIn(terrain, n.update(20_000), 0.7, 0.8)
    n.zoom(0.5, g)
    const v = settle(n, 20_000)
    expect(v.distance).toBeCloseTo(0.25, 9)
    expect(slip(terrain, v, g)).toBeLessThan(0.5)
  })

  // The pointer stays where it is from orbit to the bed: the place it took hold of stays under it.
  it.each([[0.5, 0.25], [0.66, 0.6], [0.42, 0.7]])('keeps the place under a pointer that stays at (%f, %f) from the planet to the bed', (x, y) => {
    const n = nav({ distance: 340, height: 0, heading: 0, tilt: 0, shift: [0, 0.05] })
    let now = 0
    let last = n.update(now)
    const g = gripIn(terrain, last, x, y)
    let turns = 0
    while (last.distance > 0.8) {
      n.zoom(0.85, g)
      expect(n.grip).toBe(g)
      const v = settle(n, now)
      now += 100_000
      expect(slip(terrain, v, g)).toBeLessThan(0.5)
      expect((Math.acos(Math.min(1, dot(v.dir, last.dir))) * 80) / last.distance).toBeLessThan(0.6)
      last = v
      turns++
    }
    expect(turns).toBeGreaterThan(30)
    expect(Math.acos(Math.min(1, dot(last.dir, g.at))) * 80).toBeLessThan(2)
    // The view has gone down to the bed with it, not stayed at the surface.
    expect(last.height).toBeCloseTo(BED, 2)
    while (last.distance < 300) {
      n.zoom(1 / 0.85, g)
      last = settle(n, now)
      now += 100_000
      expect(slip(terrain, last, g)).toBeLessThan(0.5)
    }
  })

  it('never loses the place beside steep mountains, where the ground holds the eye up', () => {
    // Peaks of 9 m in a sea 5 m deep, with slopes steeper than 45 degrees.
    const steep: Terrain = {
      radiusM: 80, seaLevelM: 0,
      ground: ([x, y, z]) => 2 + 7 * Math.sin(16 * x + 1) * Math.sin(15 * y) * Math.cos(14 * z + 2),
    }
    let held = 0
    let turns = 0
    for (let k = 0; k < 24; k++) {
      const dir = unit([Math.sin(k * 2.4), Math.cos(k * 2.4), Math.sin(k * 1.7)])
      const n = new Navigator(steep, { dir, height: 0, distance: 340, heading: k, tilt: 0, shift: [0, 0] })
      let now = 0
      let v = n.update(now)
      const g = gripIn(steep, v, 0.42 + 0.02 * (k % 9), 0.32 + 0.05 * (k % 8))
      while (v.distance > 0.8) {
        n.zoom(0.68, g)
        v = settle(n, now)
        now += 100_000
        const s = toScreen(poseOf(v, 80), v.shift, scale(g.at, 80 + steep.ground(g.at)), width, height)
        expect(s.depth).toBeGreaterThan(0)
        expect(s.x > 0 && s.x < width && s.y > 0 && s.y < height).toBe(true)
        turns++
        if (slip(steep, v, g) < 1) held++
      }
    }
    expect(held / turns).toBeGreaterThan(0.9)
  })

  it('lands on the ground after a view from afar that was over land at sea level', () => {
    const hill: Terrain = { radiusM: 80, seaLevelM: 0, ground: () => 2.5 }
    const n = new Navigator(hill, { ...start, height: 0, distance: 340, tilt: 0 })
    const g = gripIn(hill, n.update(0), 0.45, 0.6)
    let v = n.update(16)
    for (let now = 0; v.distance > 0.8; now += 100_000) {
      n.zoom(0.7, g)
      v = settle(n, now)
      expect(slip(hill, v, g)).toBeLessThan(0.5)
    }
    expect(v.height).toBeCloseTo(2.5, 6)
    // And after a flight that the hand has broken off on the way.
    n.jumpTo({ ...start, height: 0, distance: 340, tilt: 0 })
    n.update(0)
    n.flyTo({ ...start, dir: unit([0.5, -0.6, 0.4]), height: 2.52, distance: 0.4 }, 0)
    expect(n.update(1500).distance).toBeGreaterThan(6)
    n.zoom(1, null)
    for (let now = 2000; v.distance > 0.8 || now === 2000; now += 100_000) {
      n.zoom(0.7, null)
      v = settle(n, now)
    }
    expect(v.height).toBeCloseTo(2.5, 6)
  })

  it('lets go of the place once the view is moved in another way', () => {
    const n = nav()
    const g = gripIn(terrain, n.update(0), 0.6, 0.7)
    const ways: (() => void)[] = [
      () => n.pan(10, 0, 720), () => n.orbit(0.1, 0), () => n.flyTo(start, 0), () => n.jumpTo(start), () => n.zoom(0.9, null),
    ]
    for (const move of ways) {
      n.zoom(0.9, g)
      expect(n.grip).toBe(g)
      move()
      expect(n.grip).toBe(null)
    }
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
        n.zoom(0.5, { at: there, x: width / 2, y: height / 2, width, height })
        for (let i = 0; i < 100; i++) n.update((now += 16))
      }
      expect(dot(n.view.dir, there)).toBeGreaterThan(0.9999)
      expect(n.view.height - BED, `from ${under} m`).toBeCloseTo(0, 2)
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
