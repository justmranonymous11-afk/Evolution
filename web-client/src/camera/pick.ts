/** What lies under a screen point. Takes the view the picture was drawn with, never another one. */
import { add, dot, scale, unit, type V3 } from '../geo/vec'
import { metresPerPixel, poseOf, screenRay, type ScreenPoint, toScreen, type View } from './view'

export interface Frame {
  view: View
  radiusM: number
  /** CSS pixels. */
  width: number
  height: number
}

export interface Ball {
  centre: V3
  radius: number
}

export const onScreen = (f: Frame, point: V3): ScreenPoint =>
  toScreen(poseOf(f.view, f.radiusM), f.view.shift, point, f.width, f.height)

/** Whether a point is in front of the eye and inside the picture. */
export function inFrame(f: Frame, point: V3): boolean {
  const s = onScreen(f, point)
  return s.depth > 0 && s.x > 0 && s.x < f.width && s.y > 0 && s.y < f.height
}

/** The ball under `x`, `y`, favouring the nearer one; small ones have some room around them. */
export function pickBall<T extends Ball>(f: Frame, balls: Iterable<T>, x: number, y: number): T | null {
  const pose = poseOf(f.view, f.radiusM)
  let best: T | null = null
  let near = Infinity
  for (const b of balls) {
    const s = toScreen(pose, f.view.shift, b.centre, f.width, f.height)
    if (s.depth <= 0) continue
    const radius = b.radius / metresPerPixel(s.depth, f.height)
    if (radius < 1.5) continue
    const reach = Math.max(radius * 0.8, 9)
    const off = Math.hypot(s.x - x, s.y - y)
    const score = off / reach + 0.15 * (s.depth / f.view.distance)
    if (off < reach && score < near) {
      near = score
      best = b
    }
  }
  return best
}

/** Direction of the ground under `x`, `y`, or null beyond the limb. */
export function pickGround(f: Frame, ground: (dir: V3) => number, x: number, y: number): V3 | null {
  const pose = poseOf(f.view, f.radiusM)
  const ray = screenRay(pose, f.view.shift, x, y, f.width, f.height)
  const b = dot(pose.eye, ray)
  const c2 = dot(pose.eye, pose.eye)
  let height = ground(unit(add(pose.eye, scale(ray, f.view.distance))))
  let hit: V3 | null = null
  for (let i = 0; i < 6; i++) {
    const r = f.radiusM + height
    const h = b * b - c2 + r * r
    if (h < 0) return hit
    const t = -b - Math.sqrt(h)
    if (t <= 0) return hit
    hit = unit(add(pose.eye, scale(ray, t)))
    height = ground(hit)
  }
  return hit
}
