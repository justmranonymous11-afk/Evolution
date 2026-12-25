/**
 * The one long move from the planet down to a body. Even in the logarithm of the distance, with soft
 * ends. It flies ahead over the ground with the horizon in sight, dives through the water surface, and
 * comes level beside the body, turned so that the light falls from the side.
 */
import { add, clamp, dot, length, lerp, qArc, qRotate, scale, slerpDir, smoothstep, type V3 } from '../geo/vec'
import { compass, poseOf, type View, type Way, wrap } from './view'

/** Time in which the move gathers speed, and in which it loses it. */
const SOFT_MS = 1200
/** Distance at which the camera looks down the most, metres: just above the water of a shallow sea. */
const STEEP_M = 11
/** 1 would keep the place at one angle before the camera all the way down. */
const CLOSING = 1.3
/** Clearance over land, metres, far out. */
const OVER_LAND_M = 1.5

/** Share of the way after the share `u` of the time: one speed, reached and left smoothly within `end`. */
export function evenly(u: number, end: number): number {
  const ramp = (x: number): number => x ** 3 - x ** 4 / 2
  const t = clamp(u, 0, 1)
  const way = t < end ? end * ramp(t / end) : t > 1 - end ? 1 - end - end * ramp((1 - t) / end) : t - end / 2
  return way / (1 - end)
}

const aheadOf = (v: View): V3 => {
  const { north, east } = compass(v.dir)
  return add(scale(north, Math.cos(v.heading)), scale(east, Math.sin(v.heading)))
}

/** Heading at `dir` after the camera has been carried there along a great circle without turning. */
function carried(from: View, dir: V3): number {
  const ahead = qRotate(qArc(from.dir, dir), aheadOf(from))
  const { north, east } = compass(dir)
  return Math.atan2(dot(ahead, east), dot(ahead, north))
}

/** Compass direction from `a` along the ground to `b`, as it is on arriving at `b`. */
export function bearingInto(a: V3, b: V3): number {
  const { north, east } = compass(b)
  return Math.atan2(-dot(a, east), -dot(a, north))
}

export class Descent implements Way {
  readonly from: View
  to: View
  readonly durationMs: number
  private readonly steep: number

  constructor(from: View, to: View, durationMs: number, steep: number) {
    this.from = from
    this.to = to
    this.durationMs = durationMs
    this.steep = steep
  }

  at(elapsedMs: number): View {
    const u = elapsedMs / this.durationMs
    if (u >= 1) return this.to
    return this.along(evenly(u, SOFT_MS / this.durationMs))
  }

  /** The view after the share `s` of the way. */
  along(s: number): View {
    const { from, to } = this
    const distance = Math.exp(lerp(Math.log(from.distance), Math.log(to.distance), s))
    // The ground still to cover shrinks a little faster than the distance, so the place comes from the
    // edge of the picture into its middle.
    const far = (to.distance / from.distance) ** CLOSING
    const across = 1 - clamp(((distance / from.distance) ** CLOSING - far) / (1 - far), 0, 1)
    const dir = slerpDir(from.dir, to.dir, across)
    const turn = wrap(to.heading - carried(from, to.dir))
    const middle = clamp(Math.log(from.distance / STEEP_M) / Math.log(from.distance / to.distance), 0.2, 0.7)
    return {
      dir,
      height: lerp(from.height, to.height, across),
      distance,
      heading: carried(from, dir) + turn * smoothstep(0.12, 0.94, s),
      tilt: lerp(lerp(from.tilt, this.steep, smoothstep(0, middle, s)), to.tilt, smoothstep(middle, 0.95, s)),
      shift: [lerp(from.shift[0], to.shift[0], smoothstep(0.35, 0.95, s)), lerp(from.shift[1], to.shift[1], smoothstep(0.1, 0.9, s))],
    }
  }

  /** Share of the way at which the eye goes through the water surface. */
  crossing(radiusM: number, seaLevelM: number): number {
    let lo = 0
    let hi = 1
    for (let i = 0; i < 30; i++) {
      const mid = (lo + hi) / 2
      if (length(poseOf(this.along(mid), radiusM).eye) > radiusM + seaLevelM) lo = mid
      else hi = mid
    }
    return hi
  }

  /** Five stills of the same way for those who do not want motion: planet, coast, water, sea bed, body. */
  stills(radiusM: number, seaLevelM: number): View[] {
    const { from, to } = this
    const at = (metres: number): number =>
      clamp(Math.log(from.distance / metres) / Math.log(from.distance / to.distance), 0, 1)
    return [from, this.along(at(45)), this.along(this.crossing(radiusM, seaLevelM) + 0.02), this.along(at(2.2)), to]
  }
}

/** The descent that looks forward the most and still passes over every hill on its way. */
export function descend(from: View, to: View, durationMs: number, radiusM: number, seaLevelM: number, ground: (dir: V3) => number): Descent {
  let way = new Descent(from, to, durationMs, 0.2)
  for (const steep of [1, 0.88, 0.74, 0.6, 0.45, 0.2]) {
    way = new Descent(from, to, durationMs, steep)
    let clear = true
    for (let s = 0.02; s < 0.98 && clear; s += 0.02) {
      const view = way.along(s)
      const { eye } = poseOf(view, radiusM)
      const r = length(eye)
      const height = ground(scale(eye, 1 / r))
      clear = r - radiusM - height > (height > seaLevelM ? OVER_LAND_M : Math.min(0.35 * view.distance, 0.02 + 0.05 * view.distance))
    }
    if (clear) break
  }
  return way
}

/** Goes over from one way to another that ends at another body, without a jump. */
export class Redirected implements Way {
  readonly durationMs: number
  private readonly old: Way
  private readonly next: Way
  private readonly since: number

  constructor(old: Way, next: Way, since: number) {
    this.old = old
    this.next = next
    this.since = since
    this.durationMs = next.durationMs
  }

  get to(): View {
    return this.next.to
  }

  set to(v: View) {
    this.next.to = v
  }

  at(elapsedMs: number): View {
    const a = this.old.at(elapsedMs)
    const b = this.next.at(elapsedMs)
    const k = smoothstep(this.since, lerp(this.since, this.durationMs, 0.8), elapsedMs)
    if (k >= 1) return b
    return {
      dir: slerpDir(a.dir, b.dir, k),
      height: lerp(a.height, b.height, k),
      distance: Math.exp(lerp(Math.log(a.distance), Math.log(b.distance), k)),
      heading: a.heading + wrap(b.heading - a.heading) * k,
      tilt: lerp(a.tilt, b.tilt, k),
      shift: [lerp(a.shift[0], b.shift[0], k), lerp(a.shift[1], b.shift[1], k)],
    }
  }
}
