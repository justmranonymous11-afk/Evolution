/** Turns pans, zooms, flights and following into one smooth view. Knows nothing about the DOM. */
import { add, clamp, cross, dot, lerp, qArc, qRotate, scale, slerpDir, smoothstep, sub, unit, type V3 } from '../geo/vec'
import {
  clearGround, compass, Flight, MAX_DISTANCE, MIN_DISTANCE, metresPerPixel, poseOf, screenRay, toScreen, type View,
} from './view'

export interface Terrain {
  radiusM: number
  seaLevelM: number
  /** Bed or land elevation, metres. */
  ground(dir: V3): number
}

/** Seconds for the view to close most of the gap to where the controls point. */
const SETTLE_S = 0.09
const MAX_TILT = 1.95
/** A place held under the pointer comes down from the horizon to this many times the distance of the focus. */
const HELD_REACH = 3

/** Looking straight down on the planet, leaning over towards the ground close up. */
export const naturalTilt = (distance: number): number =>
  1.17 * (1 - smoothstep(Math.log(1.2), Math.log(70), Math.log(distance)))

/** The focus rides on the bed close up and on the sea surface or land from afar. */
export function focusHeight(t: Terrain, dir: V3, distance: number, lift: number): number {
  const ground = t.ground(dir)
  const far = smoothstep(Math.log(6), Math.log(60), Math.log(distance))
  const near = 1 - smoothstep(Math.log(1), Math.log(6), Math.log(distance))
  return lerp(ground + lift * near, Math.max(ground, t.seaLevelM), far)
}

const turn = (a: number): number => a - 2 * Math.PI * Math.round(a / (2 * Math.PI))

/** Heading that keeps facing the same way after the focus moves from `from` to `to`. */
export function carryHeading(from: V3, heading: number, to: V3): number {
  const a = compass(from)
  const ahead = add(scale(a.north, Math.cos(heading)), scale(a.east, Math.sin(heading)))
  const b = compass(to)
  const flat = sub(ahead, scale(to, dot(ahead, to)))
  return Math.atan2(dot(flat, b.east), dot(flat, b.north))
}

/** Distance along `ray` to the sphere of radius `r`, from outside; Infinity if it passes by. */
function toSphere(eye: V3, ray: V3, r: number): number {
  const b = dot(eye, ray)
  const c = dot(eye, eye) - r * r
  const d = b * b - c
  return c > 0 && b < 0 && d > 0 ? -b - Math.sqrt(d) : Infinity
}

/**
 * The view `to` with its focus moved so that the ground point `at` shows where it does in `from`. The
 * eye leans over and sinks from the sea surface to the bed as it nears, which would push the place out
 * of the picture.
 */
function holdPoint(t: Terrain, at: V3, from: View, to: View, lift: number): View {
  const middle: [number, number] = [0, 0]
  const r = t.radiusM + t.ground(at)
  const { x, y, depth } = toScreen(poseOf(from, t.radiusM), middle, scale(at, r), 1, 1)
  if (depth <= 0) return to
  const reach = Math.max(depth, HELD_REACH * to.distance)
  let v = to
  let high = y
  for (let i = 0; i < 24; i++) {
    const pose = poseOf(v, t.radiusM)
    const ray = screenRay(pose, middle, x, high, 1, 1)
    const far = toSphere(pose.eye, ray, r)
    if (far * dot(ray, pose.forward) > reach * 1.0001) {
      high = lerp(high, 0.5, 0.2)
      continue
    }
    const hit = unit(add(pose.eye, scale(ray, far)))
    const dir = unit(qRotate(qArc(hit, at), v.dir))
    const gap = Math.hypot(...sub(hit, at))
    v = { ...v, dir, heading: carryHeading(v.dir, v.heading, dir), height: focusHeight(t, dir, v.distance, lift) }
    if (gap * r < 1e-4 * v.distance) break
  }
  return v
}

export class Navigator {
  /** The view as drawn, after the ground has held the eye up. Picking and labels must use this one. */
  view: View
  /** How often a hand has moved the view. */
  touches = 0
  private goal: View
  /** On its way to `goal`, before the ground is taken into account. */
  private free: View
  private lift = 0.01
  /** Tilt added by hand or by a flight on top of `naturalTilt`. */
  private lean = 0
  private flight: { path: Flight; start: number } | null = null
  private target: (() => V3 | null) | null = null
  private last = 0
  /** The next update lands on the goal instead of gliding there. */
  private snap = true
  private readonly terrain: Terrain

  constructor(terrain: Terrain, start: View) {
    this.terrain = terrain
    this.view = start
    this.free = start
    this.goal = { ...start }
    this.adopt(start)
  }

  get moving(): boolean {
    const { free: v, goal: g } = this
    return this.snap || this.flight !== null || Math.hypot(...sub(v.dir, g.dir)) * this.terrain.radiusM > 2e-4 * v.distance
      || Math.abs(Math.log(v.distance / g.distance)) > 2e-4 || Math.abs(v.height - g.height) > 2e-4 * v.distance
      || Math.abs(turn(v.heading - g.heading)) > 2e-4 || Math.abs(v.tilt - g.tilt) > 2e-4
      || Math.abs(v.shift[0] - g.shift[0]) > 2e-4
  }

  /** At its goal to within a hundredth of the picture; a body that is followed may keep moving. */
  get arrived(): boolean {
    const { free: v, goal: g } = this
    return !this.snap && this.flight === null && Math.hypot(...sub(v.dir, g.dir)) * this.terrain.radiusM < 0.01 * v.distance
      && Math.abs(v.height - g.height) < 0.01 * v.distance && Math.abs(Math.log(v.distance / g.distance)) < 0.01
      && Math.abs(turn(v.heading - g.heading)) < 0.01 && Math.abs(v.tilt - g.tilt) < 0.01
  }

  get following(): boolean {
    return this.target !== null
  }

  private adopt(v: View): void {
    this.lean = v.tilt - naturalTilt(v.distance)
    this.keepLift(v)
  }

  /** Height of the focus over where it rides by itself. From afar that is the sea surface, not the bed. */
  private keepLift(v: View): void {
    this.lift = v.height - focusHeight(this.terrain, v.dir, v.distance, 0)
  }

  /** Fly to `to`. With `target`, the focus then stays on that moving planet-centred point. */
  flyTo(to: View, now: number, target: (() => V3 | null) | null = null): void {
    this.flight = { path: new Flight(this.view, { ...to }, this.terrain.radiusM), start: now }
    this.goal = { ...to }
    this.target = target
    this.adopt(to)
  }

  /** Be there at once. */
  jumpTo(to: View, target: (() => V3 | null) | null = null): void {
    this.flight = null
    this.view = to
    this.free = to
    this.goal = { ...to }
    this.target = target
    this.snap = true
    this.adopt(to)
  }

  release(): void {
    if (!this.target) return
    this.target = null
    this.keepLift(this.goal)
  }

  /** Shift the focus on screen, for example to make room for a panel. */
  setShift(x: number, y: number): void {
    this.goal.shift = [x, y]
    if (this.flight) this.flight.path.to.shift = [x, y]
  }

  private takeOver(): void {
    this.touches++
    if (!this.flight) return
    this.flight = null
    this.goal = { ...this.view, shift: this.goal.shift }
    this.adopt(this.view)
  }

  /** Drag the ground by `dx`, `dy` CSS pixels. */
  pan(dx: number, dy: number, heightPx: number): void {
    this.takeOver()
    this.release()
    const g = this.goal
    const { radiusM } = this.terrain
    const step = metresPerPixel(g.distance, heightPx) / radiusM
    const { north, east } = compass(g.dir)
    const ahead = add(scale(north, Math.cos(g.heading)), scale(east, Math.sin(g.heading)))
    const right = cross(ahead, g.dir)
    const reach = 1 / Math.max(Math.cos(g.tilt), 0.3)
    const move = add(scale(right, -dx * step), scale(ahead, dy * step * reach))
    const limited = scale(move, 1 / Math.max(1, Math.hypot(...move) / 0.25))
    const dir = unit(add(g.dir, limited))
    g.heading = carryHeading(g.dir, g.heading, dir)
    g.dir = dir
  }

  /** Swing around the focus. */
  orbit(dHeading: number, dTilt: number): void {
    this.takeOver()
    const g = this.goal
    g.heading += dHeading
    const natural = naturalTilt(g.distance)
    const top = lerp(MAX_TILT, 1.35, smoothstep(Math.log(2), Math.log(60), Math.log(g.distance)))
    // Where the ground holds the eye up, the way back starts from what is seen.
    const held = dTilt < 0 && this.view.tilt < this.free.tilt
    const from = held ? Math.min(natural + this.lean, this.view.tilt) : natural + this.lean
    this.lean = clamp(from + dTilt, 0, top) - natural
  }

  /** Multiply the distance by `factor`, holding the ground point `at` in place when given. */
  zoom(factor: number, at: V3 | null): void {
    this.takeOver()
    const g = this.goal
    const distance = clamp(g.distance * factor, MIN_DISTANCE, MAX_DISTANCE)
    const tilt = clamp(naturalTilt(distance) + this.lean, 0, MAX_TILT)
    if (at && !this.target) {
      const dir = slerpDir(g.dir, at, 1 - distance / g.distance)
      const near = { ...g, dir, heading: carryHeading(g.dir, g.heading, dir), distance }
      const height = focusHeight(this.terrain, dir, distance, this.lift)
      Object.assign(g, holdPoint(this.terrain, at, near, { ...near, tilt, height }, this.lift))
    }
    g.tilt = tilt
    g.distance = distance
  }

  /** Advance to `now` (milliseconds) and return the view to draw. */
  update(now: number): View {
    const dt = clamp((now - this.last) / 1000, 0, 1)
    this.last = now
    const { radiusM } = this.terrain
    const point = this.target?.() ?? null
    if (this.target && !point) this.release()
    const g = this.goal
    if (point) {
      const r = Math.hypot(...point)
      g.dir = scale(point, 1 / r)
      g.height = r - radiusM
    }
    if (this.flight) {
      const { path, start } = this.flight
      if (point) {
        path.to.dir = g.dir
        path.to.height = g.height
      }
      this.free = path.at(now - start)
      if (now - start >= path.durationMs) this.flight = null
    } else {
      g.tilt = clamp(naturalTilt(g.distance) + this.lean, 0, MAX_TILT)
      if (!point) g.height = focusHeight(this.terrain, g.dir, g.distance, this.lift)
      if (this.snap || !this.moving) {
        this.free = { ...g }
        this.snap = false
      } else {
        const k = 1 - Math.exp(-dt / SETTLE_S)
        const v = this.free
        this.free = {
          dir: slerpDir(v.dir, g.dir, k),
          height: lerp(v.height, g.height, k),
          distance: Math.exp(lerp(Math.log(v.distance), Math.log(g.distance), k)),
          heading: v.heading + turn(g.heading - v.heading) * k,
          tilt: lerp(v.tilt, g.tilt, k),
          shift: [lerp(v.shift[0], g.shift[0], k), lerp(v.shift[1], g.shift[1], k)],
        }
      }
    }
    this.view = clearGround(this.free, radiusM, (d) => this.terrain.ground(d))
    return this.view
  }
}
