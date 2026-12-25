/** Turns pans, zooms, flights and following into one smooth view. Knows nothing about the DOM. */
import { add, clamp, cross, dot, lerp, scale, slerpDir, smoothstep, sub, unit, type V3 } from '../geo/vec'
import { Redirected } from './descent'
import { clearGround, compass, Flight, MAX_DISTANCE, MIN_DISTANCE, metresPerPixel, type View, type Way } from './view'

export interface Terrain {
  radiusM: number
  seaLevelM: number
  /** Bed or land elevation, metres. */
  ground(dir: V3): number
}

/** Seconds for the view to close most of the gap to where the controls point. */
const SETTLE_S = 0.09
const MAX_TILT = 1.95

/** Looking straight down on the planet, leaning over towards the ground close up. */
export const naturalTilt = (distance: number): number =>
  1.17 * (1 - smoothstep(Math.log(1.2), Math.log(70), Math.log(distance)))

/** 1 within a metre of the focus, 0 from six metres on. */
const closeness = (distance: number): number => 1 - smoothstep(Math.log(1), Math.log(6), Math.log(distance))

/** The focus rides on the bed close up and on the sea surface or land from afar. */
export function focusHeight(t: Terrain, dir: V3, distance: number, lift: number): number {
  const ground = t.ground(dir)
  const far = smoothstep(Math.log(6), Math.log(60), Math.log(distance))
  return lerp(ground + lift * closeness(distance), Math.max(ground, t.seaLevelM), far)
}

/** Height of the focus above the bed when nothing else is known, metres. */
const LIFT = 0.01
/**
 * How far above the bed a view keeps its focus. Only a close view says so: from afar the focus is on
 * the sea surface, and its height over the ground there would lead under the bed or into open water.
 */
export const liftOf = (t: Terrain, v: Pick<View, 'dir' | 'height' | 'distance'>): number =>
  lerp(LIFT, Math.max(0, v.height - t.ground(v.dir)), closeness(v.distance))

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

export class Navigator {
  /** The view as drawn, after the ground has held the eye up. Picking and labels must use this one. */
  view: View
  /** How often a hand has moved the view. */
  touches = 0
  /** The last move came from a hand on the picture. */
  byHand = false
  /** While true a hand can move nothing, and nothing is followed. */
  locked = false
  private goal: View
  /** On its way to `goal`, before the ground is taken into account. */
  private free: View
  private lift = LIFT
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

  /** Multiply the distance by `factor`, holding the ground point `at` in place when given. */
  zoom(factor: number, at: V3 | null): void {
    if (this.locked) return
    this.takeOver()
    const g = this.goal
    const distance = clamp(g.distance * factor, MIN_DISTANCE, MAX_DISTANCE)
    if (at && !this.target) {
      const dir = slerpDir(g.dir, at, 1 - distance / g.distance)
      g.heading = carryHeading(g.dir, g.heading, dir)
      g.dir = dir
    }
    g.distance = distance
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
