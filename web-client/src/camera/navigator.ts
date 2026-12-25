/** Turns pans, zooms, flights and following into one smooth view. Knows nothing about the DOM. */
import { add, clamp, cross, dot, lerp, qArc, qRotate, scale, slerpDir, smoothstep, sub, unit, type V3 } from '../geo/vec'
import { Redirected } from './descent'
import {
  clearGround, compass, Flight, MAX_DISTANCE, MIN_DISTANCE, metresPerPixel, poseOf, screenRay, type View, type Way,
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
/** Closer than this the focus keeps its height over the ground, for example at a body in open water. */
const LIFTED_M = 6
/** A held place is seen no further off than this many times the distance of the focus, and no flatter than this. */
const HELD_REACH = 3
const HELD_COS = 0.1
/** How exactly the tilt that a place is held with has to be the one that is drawn, radians. */
const HELD_TILT = 1e-3

/** A ground point and where it belongs in the picture, CSS pixels from the top left. */
export interface Grip {
  /** Unit direction from the planet centre. */
  at: V3
  x: number
  y: number
  /** Size of the picture. */
  width: number
  height: number
}

/** Looking straight down on the planet, leaning over towards the ground close up. */
export const naturalTilt = (distance: number): number =>
  1.17 * (1 - smoothstep(Math.log(1.2), Math.log(70), Math.log(distance)))

/** 1 within a metre of the focus, 0 from six metres on. */
const closeness = (distance: number): number => 1 - smoothstep(Math.log(1), Math.log(LIFTED_M), Math.log(distance))

/** The focus rides on the bed close up and on the sea surface or land from afar. */
export function focusHeight(t: Terrain, dir: V3, distance: number, lift: number): number {
  const ground = t.ground(dir)
  const far = smoothstep(Math.log(6), Math.log(60), Math.log(distance))
  return lerp(ground + lift * closeness(distance), Math.max(ground, t.seaLevelM), far)
}

/**
 * How far above the bed a view keeps its focus. Only a close view says so: from afar the focus is on
 * the sea surface, and its height over the ground there would lead under the bed or into open water.
 */
export const liftOf = (t: Terrain, v: Pick<View, 'dir' | 'height' | 'distance'>): number =>
  Math.max(0, v.height - t.ground(v.dir)) * closeness(v.distance)

/** How a flight ended: at its end, or because a hand or another move took the camera. */
export type Landing = 'arrived' | 'interrupted'

const turn = (a: number): number => a - 2 * Math.PI * Math.round(a / (2 * Math.PI))

/** Heading that keeps facing the same way after the focus moves from `from` to `to`. */
export function carryHeading(from: V3, heading: number, to: V3): number {
  const a = compass(from)
  const ahead = add(scale(a.north, Math.cos(heading)), scale(a.east, Math.sin(heading)))
  const b = compass(to)
  const flat = sub(ahead, scale(to, dot(ahead, to)))
  return Math.atan2(dot(flat, b.east), dot(flat, b.north))
}

/**
 * `v` turned around the planet until the ground point `at`, `r` from the centre, shows at `x y`. Null
 * where the point cannot stand there: past the limb, at the horizon, or level with the eye.
 */
function turnUnder(v: View, radiusM: number, hold: Grip, r: number, x: number, y: number): View | null {
  const pose = poseOf(v, radiusM)
  const ray = screenRay(pose, v.shift, x, y, hold.width, hold.height)
  const b = dot(pose.eye, ray)
  const c = dot(pose.eye, pose.eye) - r * r
  const d = b * b - c
  if (c <= 0 || b >= 0 || d <= 0) return null
  const far = -b - Math.sqrt(d)
  if (far * dot(ray, pose.forward) > HELD_REACH * v.distance) return null
  const hit = scale(add(pose.eye, scale(ray, far)), 1 / r)
  if (-dot(ray, hit) < HELD_COS) return null
  // The whole camera turns with the ground, so its height, tilt and distance stay.
  const q = qArc(hit, hold.at)
  const { north, east } = compass(v.dir)
  const ahead = qRotate(q, add(scale(north, Math.cos(v.heading)), scale(east, Math.sin(v.heading))))
  const dir = unit(qRotate(q, v.dir))
  const to = compass(dir)
  return { ...v, dir, heading: Math.atan2(dot(ahead, to.east), dot(ahead, to.north)) }
}

/**
 * The view `to` with its focus moved so that the place that is held shows where it belongs once the
 * focus rides on the ground there and the ground has held the eye up. A place that cannot stand there
 * comes towards the focus as far as it must.
 */
function holdPlace(t: Terrain, hold: Grip, to: View, lift: number): View {
  const { radiusM } = t
  const r = radiusM + t.ground(hold.at)
  const middle = [(0.5 + to.shift[0] / 2) * hold.width, (0.5 - to.shift[1] / 2) * hold.height]
  const ride = (v: View): number => focusHeight(t, v.dir, v.distance, lift)
  /** Held with a given tilt: the height at which the focus is on the ground where the camera then stands. */
  const land = (tilt: number, x: number, y: number): View | null => {
    const at = (height: number): View | null => turnUnder({ ...to, tilt, height }, radiusM, hold, r, x, y)
    let low = focusHeight(t, hold.at, to.distance, lift)
    let v = at(low)
    if (!v) return null
    // Too low by this much; higher up it is too high, so somewhere between the two it fits.
    const short = ride(v) - low
    let step = short
    let high = low + step
    for (let i = 0; Math.abs(step) > 1e-6 * to.distance; i++) {
      v = at(high)
      if (!v || i > 24) return null
      if ((ride(v) - high) * short <= 0) break
      low = high
      step *= 2
      high += step
    }
    for (let i = 0; i < 40 && Math.abs(high - low) > 1e-6 * to.distance; i++) {
      const mid = (low + high) / 2
      v = at(mid)
      if (!v) return null
      if ((ride(v) - mid) * short > 0) low = mid
      else high = mid
    }
    return v && { ...v, height: ride(v) }
  }
  const held = (share: number): View | null => {
    const x = lerp(middle[0], hold.x, share)
    const y = lerp(middle[1], hold.y, share)
    // The ground may hold the eye up, which leans the camera back: find the tilt that brings itself about.
    let low = 0
    let high = to.tilt
    let tilt = high
    for (let i = 0; i < 12; i++) {
      const v = land(tilt, x, y)
      const drawn = v ? clearGround({ ...v, tilt: to.tilt }, radiusM, (d) => t.ground(d)).tilt : 0
      if (v && Math.abs(drawn - tilt) < HELD_TILT) return { ...v, tilt: to.tilt }
      if (drawn < tilt) high = tilt
      else low = tilt
      tilt = drawn > low && drawn < high && i < 3 ? drawn : (low + high) / 2
    }
    return null
  }
  const whole = held(1)
  if (whole) return whole
  let best: View = { ...to, dir: hold.at, heading: carryHeading(to.dir, to.heading, hold.at), height: focusHeight(t, hold.at, to.distance, lift) }
  let near = 0
  let far = 1
  for (let i = 0; i < 5; i++) {
    const mid = (near + far) / 2
    const v = held(mid)
    if (v) [near, best] = [mid, v]
    else far = mid
  }
  return best
}

export class Navigator {
  /** The view as drawn, after the ground has held the eye up. Picking and labels must use this one. */
  view: View
  /** How often a hand has moved the view. */
  touches = 0
  /** The last move came from a hand on the picture. */
  byHand = false
  /** While true a hand can move nothing, and nothing is followed. */
  locked = false
  /** What the last zoom held, until the view is moved in another way. */
  grip: Grip | null = null
  private goal: View
  /** On its way to `goal`, before the ground is taken into account. */
  private free: View
  private lift = 0
  /** Tilt added by hand or by a flight on top of `naturalTilt`. */
  private lean = 0
  private flight: { path: Way; from: View; start: number; land: (how: Landing) => void } | null = null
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
    return this.snap || this.flight !== null || (!this.locked && Math.hypot(...sub(v.dir, g.dir)) * this.terrain.radiusM > 2e-4 * v.distance
      || Math.abs(Math.log(v.distance / g.distance)) > 2e-4 || Math.abs(v.height - g.height) > 2e-4 * v.distance
      || Math.abs(turn(v.heading - g.heading)) > 2e-4 || Math.abs(v.tilt - g.tilt) > 2e-4
      || Math.abs(v.shift[0] - g.shift[0]) > 2e-4 || Math.abs(v.shift[1] - g.shift[1]) > 2e-4)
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
    this.lift = liftOf(this.terrain, v)
  }

  get flying(): boolean {
    return this.flight !== null
  }

  /**
   * Fly to `to`. With `target`, the focus then stays on that moving planet-centred point. `way` makes
   * the path from the view of now; left out, it is a short flight.
   */
  flyTo(to: View, now: number, target: (() => V3 | null) | null = null, way?: (from: View, to: View) => Way): Promise<Landing> {
    this.drop()
    this.byHand = false
    this.grip = null
    const end = { ...to, shift: [...to.shift] as [number, number] }
    const from = this.view
    const path = way ? way(from, end) : new Flight(from, end, this.terrain.radiusM)
    this.goal = { ...end }
    this.target = target
    this.adopt(to)
    return new Promise((land) => { this.flight = { path, from, start: now, land } })
  }

  /**
   * Let a flight under way end somewhere else, at the same time and without a jump. `way` as for
   * `flyTo`; left out, a short flight.
   */
  redirect(to: View, now: number, target: (() => V3 | null) | null, way?: (from: View, to: View) => Way): void {
    const { flight } = this
    if (!flight) return
    const end = { ...to, shift: [...to.shift] as [number, number] }
    const next = way ? way(flight.from, end) : new Flight(flight.from, end, this.terrain.radiusM, flight.path.durationMs)
    flight.path = new Redirected(flight.path, next, now - flight.start)
    this.goal = { ...end }
    this.target = target
    this.adopt(to)
  }

  /** Turn the whole view around the axis of the planet, for a camera that stands still while the planet turns. */
  turnWest(angle: number): void {
    const c = Math.cos(angle)
    const s = Math.sin(angle)
    const about = ([x, y, z]: V3): V3 => [c * x - s * y, s * x + c * y, z]
    this.grip = null
    this.goal.dir = about(this.goal.dir)
    this.free = { ...this.free, dir: about(this.free.dir) }
  }

  /** End the flight at its end point, now. */
  finish(): void {
    const { flight } = this
    if (!flight) return
    this.flight = null
    this.snap = true
    flight.land('arrived')
  }

  private drop(): void {
    const { flight } = this
    this.flight = null
    flight?.land('interrupted')
  }

  /** Be there at once. */
  jumpTo(to: View, target: (() => V3 | null) | null = null): void {
    this.drop()
    this.byHand = false
    this.grip = null
    this.view = to
    this.free = to
    this.goal = { ...to }
    this.target = target
    this.snap = true
    this.adopt(to)
  }

  /** Keep the focus on a moving planet-centred point from here on. */
  follow(target: () => V3 | null): void {
    this.target = target
  }

  release(): void {
    if (!this.target) return
    this.target = null
    this.lift = liftOf(this.terrain, this.goal)
  }

  /** Shift the focus on screen, for example to make room for a panel. */
  setShift(x: number, y: number): void {
    this.goal.shift = [x, y]
    if (this.flight) this.flight.path.to.shift = [x, y]
  }

  private takeOver(): void {
    this.touches++
    this.byHand = true
    this.grip = null
    if (!this.flight) return
    this.drop()
    this.goal = { ...this.view, shift: this.goal.shift }
    this.adopt(this.view)
  }

  /** Drag the ground by `dx`, `dy` CSS pixels. */
  pan(dx: number, dy: number, heightPx: number): void {
    if (this.locked) return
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
    if (this.locked) return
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

  /** Multiply the distance by `factor`, holding a ground point at its place in the picture when given. */
  zoom(factor: number, hold: Grip | null): void {
    if (this.locked) return
    this.takeOver()
    const g = this.goal
    g.distance = clamp(g.distance * factor, MIN_DISTANCE, MAX_DISTANCE)
    g.tilt = clamp(naturalTilt(g.distance) + this.lean, 0, MAX_TILT)
    if (!hold || this.target) return
    this.grip = hold
    Object.assign(g, holdPlace(this.terrain, hold, g, this.lift))
  }

  /** Advance to `now` (milliseconds) and return the view to draw. */
  update(now: number): View {
    const dt = clamp((now - this.last) / 1000, 0, 1)
    this.last = now
    if (this.locked) return this.view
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
      const { path, start, land } = this.flight
      if (point) {
        path.to.dir = g.dir
        path.to.height = g.height
      }
      this.free = path.at(now - start)
      if (now - start >= path.durationMs) {
        this.flight = null
        land('arrived')
      }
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
