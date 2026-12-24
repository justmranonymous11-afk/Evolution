import { describe, expect, it } from 'vitest'
import { Navigator, type Terrain } from '../src/camera/navigator'
import { type Frame, inFrame, onScreen, pickBall, pickGround } from '../src/camera/pick'
import { clearGround, compass, type View } from '../src/camera/view'
import { add, dot, length, scale, sub, unit, type V3 } from '../src/geo/vec'

const BED = -6
const terrain: Terrain = { radiusM: 80, seaLevelM: 0, ground: () => BED }
const dir = unit([0.3, -0.6, 0.4])
const start: View = { dir, height: BED + 0.02, distance: 0.5, heading: 0.7, tilt: 1.3, shift: [0, 0] }
const { north, east } = compass(dir)
/** Bodies on the bed, metres east and north of the focus. */
const balls = [[0, 0], [0.09, 0.02], [-0.08, 0.05], [0.03, -0.09], [-0.05, -0.07], [0.12, 0.13]].map(([e, n]) => {
  const at = unit(add(dir, add(scale(east, e / 80), scale(north, n / 80))))
  return { centre: scale(at, 80 + BED + 0.01), radius: 0.01 }
})
const frameOf = (view: View): Frame => ({ view, radiusM: 80, width: 1280, height: 720 })
const rested = (n: Navigator): View => {
  let now = 0
  n.update(now)
  for (let i = 0; i < 1000 && n.moving; i++) n.update((now += 16))
  return n.update(now + 16)
}

describe('picking', () => {
  it('finds each body where the picture shows it, also after the ground has held the eye up', () => {
    const n = new Navigator(terrain, start)
    n.update(0)
    n.orbit(0, 0.5)
    const drawn = rested(n)
    // The hand asked for more than the ground allows.
    expect(drawn.tilt).toBeLessThan(1.7)
    expect(n.view).toBe(drawn)
    const f = frameOf(n.view)
    for (const b of balls) {
      const s = onScreen(f, b.centre)
      expect(inFrame(f, b.centre)).toBe(true)
      expect(pickBall(f, balls, s.x, s.y)).toBe(b)
    }
    // With the tilt that was asked for, the same pixels would name other bodies.
    const wrong = frameOf({ ...n.view, tilt: 1.8 })
    const missed = balls.filter((b) => {
      const s = onScreen(f, b.centre)
      return pickBall(wrong, balls, s.x, s.y) !== b
    })
    expect(missed.length).toBeGreaterThan(3)
  })

  it('turns back at once from where the ground held the eye', () => {
    const n = new Navigator(terrain, start)
    n.update(0)
    n.orbit(0, 0.6)
    const held = rested(n).tilt
    n.orbit(0, -0.05)
    expect(rested(n).tilt).toBeCloseTo(held - 0.05, 3)
  })

  it('hits the ground under a pixel of the picture', () => {
    const v = clearGround({ ...start, tilt: 1.8 }, 80, () => BED)
    const f = frameOf(v)
    const point = scale(balls[1].centre, (80 + BED) / length(balls[1].centre))
    const s = onScreen(f, point)
    const hit = pickGround(f, () => BED, s.x, s.y) as V3
    expect(length(sub(scale(hit, 74), point))).toBeLessThan(1e-3)
    expect(pickGround(f, () => BED, 640, 1)).toBeNull()
  })

  it('takes the nearer of two bodies in line and ignores those behind the eye', () => {
    const v: View = { ...start, height: BED + 0.05, tilt: 1.2 }
    const f = frameOf(v)
    const s = onScreen(f, scale(dir, 80 + v.height))
    expect(s.x).toBeCloseTo(640, 6)
    const n = new Navigator(terrain, v)
    n.update(0)
    const eyeSide = add(scale(dir, 80 + v.height), scale(dir, 0.0))
    const near = { centre: eyeSide, radius: 0.01 }
    const forward = unit(sub(eyeSide, sub(eyeSide, add(scale(dir, -Math.cos(1.2)), scale(add(scale(north, Math.cos(0.7)), scale(east, Math.sin(0.7))), Math.sin(1.2))))))
    const far = { centre: add(eyeSide, scale(forward, 0.4)), radius: 0.018 }
    const behind = { centre: add(eyeSide, scale(forward, -0.8)), radius: 0.02 }
    expect(dot(forward, forward)).toBeCloseTo(1, 9)
    expect(pickBall(f, [far, behind, near], s.x, s.y)).toBe(near)
    expect(pickBall(f, [behind], s.x, s.y)).toBeNull()
  })
})
