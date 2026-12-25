/**
 * Camera state and projection. A view is a focus point on the planet plus how it is looked at, so
 * one number (`distance`) zooms from the whole planet to a single creature. All positions are
 * `f64`, planet-centred; the GPU only ever receives positions relative to the eye.
 */
import { add, clamp, cross, dot, length, lerp, scale, slerpDir, smoothstep, sub, unit, type V3 } from '../geo/vec'

export interface View {
  /** Unit direction of the focus from the planet centre. */
  dir: V3
  /** Focus elevation above the reference sphere, metres. */
  height: number
  /** Eye to focus, metres. */
  distance: number
  /** Compass direction the camera faces, radians east of north. */
  heading: number
  /** 0 looks straight down, a quarter turn looks along the ground, more looks up. */
  tilt: number
  /** Where the focus sits on screen, in half-viewports from the centre. */
  shift: [number, number]
}

export const FOV_Y = (30 * Math.PI) / 180
export const TAN_HALF_FOV = Math.tan(FOV_Y / 2)
export const MIN_DISTANCE = 0.02
export const MAX_DISTANCE = 700

export interface Pose {
  eye: V3
  focus: V3
  right: V3
  up: V3
  forward: V3
}

/** North and east at `dir`; near a pole any fixed meridian serves. */
export function compass(dir: V3): { north: V3; east: V3 } {
  const pole: V3 = Math.abs(dir[2]) < 0.9999 ? [0, 0, 1] : [1, 0, 0]
  const east = unit(cross(pole, dir))
  return { east, north: cross(dir, east) }
}

export function poseOf(v: View, radiusM: number): Pose {
  const { north, east } = compass(v.dir)
  const ahead = add(scale(north, Math.cos(v.heading)), scale(east, Math.sin(v.heading)))
  const c = Math.cos(v.tilt)
  const s = Math.sin(v.tilt)
  const forward = add(scale(v.dir, -c), scale(ahead, s))
  const up = add(scale(v.dir, s), scale(ahead, c))
  const focus = scale(v.dir, radiusM + v.height)
  return { eye: sub(focus, scale(forward, v.distance)), focus, right: cross(forward, up), up, forward }
}

/** Column-major projection of eye-relative positions; w is the view depth. */
export function projection(p: Pose, aspect: number, shift: [number, number]): Float32Array {
  const fy = 1 / TAN_HALF_FOV
  const fx = fy / aspect
  const m = new Float32Array(16)
  for (let i = 0; i < 3; i++) {
    m[4 * i] = p.right[i] * fx + p.forward[i] * shift[0]
    m[4 * i + 1] = p.up[i] * fy + p.forward[i] * shift[1]
    m[4 * i + 3] = p.forward[i]
  }
  return m
}

export interface ScreenPoint {
  /** CSS pixels from the top left. */
  x: number
  y: number
  depth: number
}

export function toScreen(p: Pose, shift: [number, number], point: V3, width: number, height: number): ScreenPoint {
  const rel = sub(point, p.eye)
  const depth = dot(rel, p.forward)
  const k = 1 / (Math.max(depth, 1e-9) * TAN_HALF_FOV)
  const nx = (dot(rel, p.right) * k * height) / width + shift[0]
  const ny = dot(rel, p.up) * k + shift[1]
  return { x: (nx * 0.5 + 0.5) * width, y: (0.5 - ny * 0.5) * height, depth }
}

export function screenRay(p: Pose, shift: [number, number], x: number, y: number, width: number, height: number): V3 {
  const nx = ((x / width) * 2 - 1 - shift[0]) * TAN_HALF_FOV * (width / height)
  const ny = (1 - (y / height) * 2 - shift[1]) * TAN_HALF_FOV
  return unit(add(p.forward, add(scale(p.right, nx), scale(p.up, ny))))
}

/** Metres per CSS pixel on the plane through the focus, facing the camera. */
export const metresPerPixel = (distance: number, heightPx: number): number =>
  (2 * distance * TAN_HALF_FOV) / heightPx

export const wrap = (a: number): number => a - 2 * Math.PI * Math.round(a / (2 * Math.PI))
const ease = (t: number): number => t * t * t * (t * (t * 6 - 15) + 10)

/** A way of the camera from where it is to `to`, whose focus may move while it is under way. */
export interface Way {
  readonly durationMs: number
  to: View
  at(elapsedMs: number): View
}

/** A smooth path between two views that pulls back when the target is far across the surface. */
export class Flight implements Way {
  readonly from: View
  to: View
  readonly durationMs: number
  private readonly hop: number
  private readonly radiusM: number

  constructor(from: View, to: View, radiusM: number, durationMs?: number) {
    this.from = from
    this.to = to
    this.radiusM = radiusM
    const across = Math.acos(clamp(dot(from.dir, to.dir), -1, 1)) * radiusM
    const zoom = Math.abs(Math.log(to.distance / from.distance))
    const reach = Math.max(from.distance, to.distance)
    this.hop = Math.max(0, Math.log((0.9 * across) / reach))
    this.durationMs = durationMs ?? clamp(900 + 420 * zoom + 700 * Math.log1p(across / reach) + 350 * this.hop, 900, 6500)
  }

  at(elapsedMs: number): View {
    const u = clamp(elapsedMs / this.durationMs, 0, 1)
    if (u >= 1) return this.to
    const { from, to } = this
    const s = ease(u)
    // Travel across the surface happens while the camera is far out.
    const out = Math.log(to.distance / from.distance)
    const early = out < 0 ? 1 - (1 - s) ** 2.2 : s ** 2.2
    const across = lerp(s, early, smoothstep(0, 3, Math.abs(out)))
    return {
      dir: slerpDir(from.dir, to.dir, across),
      height: lerp(from.height, to.height, across),
      distance: Math.exp(lerp(Math.log(from.distance), Math.log(to.distance), s) + this.hop * 4 * s * (1 - s)),
      heading: from.heading + wrap(to.heading - from.heading) * s,
      tilt: lerp(from.tilt, to.tilt, s),
      shift: [lerp(from.shift[0], to.shift[0], s), lerp(from.shift[1], to.shift[1], s)],
    }
  }

  /** Metres travelled along the surface, for tests and the HUD. */
  get acrossM(): number {
    return Math.acos(clamp(dot(this.from.dir, this.to.dir), -1, 1)) * this.radiusM
  }
}

/** Lower the tilt until the eye clears the ground by `margin(distance)` metres. */
export function clearGround(v: View, radiusM: number, groundHeight: (dir: V3) => number): View {
  const margin = Math.min(0.35 * v.distance, 0.02 + 0.05 * v.distance)
  const clears = (tilt: number): boolean => {
    const { eye } = poseOf({ ...v, tilt }, radiusM)
    const r = length(eye)
    return r - radiusM - groundHeight(scale(eye, 1 / r)) >= margin
  }
  if (clears(v.tilt)) return v
  let lo = 0
  let hi = v.tilt
  for (let i = 0; i < 18; i++) {
    const mid = (lo + hi) / 2
    if (clears(mid)) lo = mid
    else hi = mid
  }
  return { ...v, tilt: lo }
}
