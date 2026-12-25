/** Chooses views from live data: which side of the planet, which patch of bed, which angle on a body. */
import { poseOf, TAN_HALF_FOV, toScreen, type View } from '../camera/view'
import { type CellCensus, PATCH_M, planKey } from '../net/census'
import { cellGrid } from '../geo/icosphere'
import type { Surface } from '../geo/surface'
import { add, clamp, cross, dot, length, scale, slerpDir, sub, unit, type V3 } from '../geo/vec'
import { bodyLength } from '../hud/diagram'
import type { Creature, PlanetState } from '../model/types'
import { cellVector, placeBody, type PlacedBody } from '../model/world'
import { compass } from '../camera/view'

export interface Sky {
  subsolar: V3
  seaLevelM: number
}

const headingOf = (dir: V3, along: V3): number => {
  const { north, east } = compass(dir)
  return Math.atan2(dot(along, east), dot(along, north))
}

/** Rotate `v` about the unit axis `k`. */
function about(k: V3, v: V3, angle: number): V3 {
  const c = Math.cos(angle)
  return add(add(scale(v, c), scale(cross(k, v), Math.sin(angle))), scale(k, dot(k, v) * (1 - c)))
}

/** Cells this high above the sea stand out as peaks, metres. */
const PEAK_M = 5

/**
 * The lit side, well off noon so relief has shadows and night begins at one edge, turned to whichever
 * side shows the most coast, living carbon and weather. Relief is tall for so small a planet, so tall
 * peaks seen from the side count against it. Open sea where the star is mirrored counts for it.
 */
export function daySide(planet: PlanetState, subsolar: V3, radiusM: number): View {
  const { body } = cellGrid()
  const f = planet.fields
  const side = unit(Math.abs(subsolar[2]) < 0.9 ? cross(subsolar, [0, 0, 1]) : cross(subsolar, [1, 0, 0]))
  let best = subsolar
  let top = -Infinity
  for (const lean of [0.46, 0.62, 0.78]) {
    for (let k = 0; k < 24; k++) {
      const dir = about(subsolar, about(side, subsolar, lean), (k * Math.PI) / 12)
      const mirror = unit(add(dir, subsolar))
      let score = -0.5 * Math.abs(dir[2])
      let teeth = 0
      let past = 0
      let bright = 0
      let near = 0
      for (let i = 0; i < body.length; i++) {
        const facing = dot(body[i].up, dir)
        const above = f.elevationM[i] - planet.seaLevelM
        if (above > PEAK_M && facing > -0.5) {
          // Height of the peak as it shows in the picture, and how far it stands out past the limb.
          const across = Math.sqrt(1 - facing * facing)
          teeth += above * across
          past = Math.max(past, (radiusM + above) * across - radiusM)
        }
        if (dot(body[i].up, mirror) > 0.985) {
          near++
          if (above < 0) bright += Math.exp(-1.2 * f.cloudTau[i])
        }
        if (facing < 0.35) continue
        const coast = Math.exp(-((above / 1.5) ** 2))
        const lit = dot(body[i].up, subsolar) > 0.1 ? 1 : 0.2
        score += (facing * lit * (coast + Math.min(1, f.biomass[i] / 600) + 0.6 * Math.min(1, f.cloudTau[i]))) / 300
      }
      score += 0.5 * (bright / Math.max(near, 1)) - 0.0026 * teeth - 0.03 * Math.max(0, past - 2)
      if (score > top) {
        top = score
        best = dir
      }
    }
  }
  // Turned so that mountains near the edge stand up, not hang down, with the light from above.
  let ahead = scale(sub(subsolar, scale(best, dot(subsolar, best))), 1.2)
  for (let i = 0; i < body.length; i++) {
    const above = f.elevationM[i] - planet.seaLevelM
    const facing = dot(body[i].up, best)
    if (above > PEAK_M && facing > -0.25) ahead = add(ahead, scale(sub(body[i].up, scale(best, facing)), (above * (1 - Math.abs(facing))) / 220))
  }
  return { dir: best, height: 0, distance: 340, heading: headingOf(best, ahead), tilt: 0, shift: [0, 0.05] }
}

/**
 * Low over the edge of night, looking along the limb with day ahead: from the part of that edge with
 * coast and the mirrored star in the last light, glowing lava in the dark, and no peak standing
 * before the eye.
 */
export function terminator(planet: PlanetState, lavaFlux: Float32Array, subsolar: V3, radiusM: number, aspect: number): View {
  const { body } = cellGrid()
  const f = planet.fields
  const pole: V3 = Math.abs(subsolar[2]) < 0.8 ? [0, 0, 1] : [0, 1, 0]
  const along = unit(cross(pole, subsolar))
  let best: View | null = null
  let top = -Infinity
  for (let k = 0; k < 36; k++) {
    const dir = unit(add(scale(subsolar, 0.10), about(subsolar, along, (k * Math.PI) / 18)))
    for (const turned of [-0.30, 0.30]) {
      const view: View = { dir, height: 0, distance: 150, heading: headingOf(dir, subsolar) + turned, tilt: 0.96, shift: [0, -0.16] }
      const pose = poseOf(view, radiusM)
      const high = length(pose.eye)
      const zenith = scale(pose.eye, 1 / high)
      let score = 0
      for (let i = 0; i < body.length; i++) {
        const { up } = body[i]
        const above = f.elevationM[i] - planet.seaLevelM
        if (dot(up, zenith) < radiusM / high) continue
        const s = toScreen(pose, view.shift, scale(up, radiusM + Math.max(above, 0)), aspect, 1)
        if (s.depth <= 0 || s.x < 0 || s.x > aspect || s.y < 0 || s.y > 1) continue
        const mu = dot(up, subsolar)
        const lit = Math.exp(-(((mu - 0.12) / 0.16) ** 2))
        // Sheets of sea ice stream a high albedo; they are plain, so their shores do not count.
        const open = f.albedo[i] < 0.3 ? 1 : 0
        score += lit * open * Math.exp(-((above / 1.5) ** 2)) + 0.3 * lit * Math.min(1, f.cloudTau[i])
        const glint = dot(up, unit(add(subsolar, unit(sub(pose.eye, scale(up, radiusM))))))
        if (above < 0 && glint > 0.96) score += 1.5 * open * Math.exp(-1.2 * f.cloudTau[i])
        if (mu < 0.05 && above > -1) score += 1.5 * Math.min(1, 20 * lavaFlux[i])
        if (above > PEAK_M) score -= (0.6 * above) / PEAK_M * (70 / s.depth) ** 2
      }
      if (score > top) {
        top = score
        best = view
      }
    }
  }
  return best as View
}

/** A place on the ground seen from a moderate height, for clicks far from any life. */
export function place(dir: V3, distance: number, heading: number): View {
  return { dir, height: 0, distance, heading, tilt: distance > 40 ? 0.35 : 0.85, shift: [0, 0] }
}

/** Compass headings to try, and how well light falls from each: from the side, slightly behind. */
const HEADINGS = Array.from({ length: 24 }, (_, i) => (i * Math.PI) / 12)
function lightScore(dir: V3, heading: number, subsolar: V3): number {
  const { north, east } = compass(dir)
  const flat = sub(subsolar, scale(dir, dot(dir, subsolar)))
  const strength = length(flat)
  if (strength < 1e-6) return 0
  const ahead = add(scale(north, Math.cos(heading)), scale(east, Math.sin(heading)))
  // 1.9 rad between view and star: a three-quarter light that shows both form and rim.
  const angle = Math.acos(clamp(dot(ahead, flat) / strength, -1, 1))
  return strength * Math.exp(-(((angle - 1.9) / 0.7) ** 2))
}

/**
 * The share of the height that a body may fill, and where it stands: a window that is higher than wide
 * has no room beside the middle, and its width sets the size.
 */
export const fitted = (share: number, shift: [number, number], aspect: number): { share: number; shift: [number, number] } =>
  aspect >= 1 ? { share, shift } : { share: Math.min(share, 0.9 * aspect), shift: [0, shift[1]] }

const distanceFor = (radius: number, share: number): number => radius / (share * TAN_HALF_FOV)

const viewAt = (surface: Surface, point: V3, distance: number, heading: number, tilt: number): View => {
  const r = length(point)
  return { dir: scale(point, 1 / r), height: r - surface.radiusM, distance, heading, tilt, shift: [0, 0] }
}

export const bodyOf = (surface: Surface, c: Creature, seaLevelM: number): PlacedBody =>
  placeBody(surface, c.cell, c.nodes, seaLevelM)

/** Whether another body lies within one length of this one, so that a person has to be told which one is meant. */
export function hasNeighbour(surface: Surface, c: Creature, others: Iterable<Creature>, seaLevelM: number): boolean {
  const { centre } = bodyOf(surface, c, seaLevelM)
  const own = bodyLength(c.nodes)
  for (const o of others) {
    if (o.id !== c.id && length(sub(bodyOf(surface, o, seaLevelM).centre, centre)) < 1.5 * own + bodyLength(o.nodes) / 2) return true
  }
  return false
}

/** Camera heights to try for a body on the bed: low is the natural look, flat bodies need more. */
const TILTS = [1.30, 1.10, 0.92]
/** Share of the picture height that a body fills when nothing else is asked for. */
export const PORTRAIT = 0.52

/**
 * How much of its widest side a body shows along `right` and `top`, 0-1, and how flat it is: 0 for
 * a line or a body as deep as it is wide, near 1 for a disc. `points` are relative to its middle.
 */
function openness(points: V3[], right: V3, top: V3): { shown: number; plane: number } {
  const n = points.length
  const mid = points.reduce<V3>((s, p) => add(s, scale(p, 1 / n)), [0, 0, 0])
  const c = [0, 0, 0, 0, 0, 0]
  const q = [0, 0, 0]
  for (const p of points) {
    const [x, y, z] = sub(p, mid)
    const a = dot([x, y, z], right)
    const b = dot([x, y, z], top)
    ;[x * x, y * y, z * z, x * y, y * z, z * x].forEach((v, i) => { c[i] += v / n })
    ;[a * a, b * b, a * b].forEach((v, i) => { q[i] += v / n })
  }
  // Sum of the products of its three principal spreads, taken in pairs: for a flat body its area.
  const pairs = c[0] * c[1] + c[1] * c[2] + c[2] * c[0] - c[3] ** 2 - c[4] ** 2 - c[5] ** 2
  const trace = c[0] + c[1] + c[2]
  if (pairs <= 1e-9 * trace * trace) return { shown: 0, plane: 0 }
  const volume = c[0] * (c[1] * c[2] - c[4] ** 2) - c[3] * (c[3] * c[2] - c[4] * c[5]) + c[5] * (c[3] * c[4] - c[1] * c[5])
  return {
    shown: Math.sqrt(Math.max(q[0] * q[1] - q[2] ** 2, 0) / pairs),
    plane: Math.min(1, (2 * Math.sqrt(pairs)) / trace) * (1 - Math.min(1, Math.max(0, (27 * volume) / trace ** 3))),
  }
}

export interface Portrait {
  /** Share of the picture height that the body fills. */
  share?: number
  /** Heading of a camera on its way here: a side that asks for less turning is a little better. */
  coming?: number | null
  /** Where the body stands in the picture. With the shape of the window it makes a scene of it: seen from low down, with its neighbours behind it and none cut off in front. */
  shift?: [number, number]
  aspect?: number
}

/** Tilts for a scene: at the lowest the far bed runs out into the light of the water. */
const LOW_TILTS = [1.3, 1.22, 1.14]

/** How well a neighbour stands in a scene: whole behind the body, or cut off by the lower edge and under the words. */
function standing(x: number, y: number, r: number, depth: number): number {
  if (Math.abs(x) - r > 1 || y - r > 1 || y + r < -1) return 0
  if (y - r < -0.62) return -0.5 * Math.min(1, 4 * r)
  return depth > 1 && Math.abs(x) + r < 1 ? 0.22 : 0
}

/**
 * One body from the side with the best light, the widest silhouette and the clearest line of sight,
 * and high enough to show the plan of a flat one.
 */
export function frameBody(
  surface: Surface, who: Creature, others: Iterable<Creature>, sky: Sky, { share = PORTRAIT, coming = null, shift = [0, 0], aspect }: Portrait = {},
): View {
  const b = bodyOf(surface, who, sky.seaLevelM)
  const distance = clamp(distanceFor(b.radius, share), 0.05, 2)
  const up = unit(b.centre)
  const height = length(b.centre) - surface.radiusM - surface.bed(up, who.cell).height
  const points = Array.from({ length: b.nodes.length / 4 }, (_, i): V3 =>
    add(sub(b.root, b.centre), cellVector(who.cell, [b.nodes[4 * i], b.nodes[4 * i + 1], b.nodes[4 * i + 2]])))
  const near = [...others]
    .filter((o) => o.id !== who.id && o.cell === who.cell)
    .map((o) => bodyOf(surface, o, sky.seaLevelM))
    .filter((o) => length(sub(o.centre, b.centre)) < (aspect ? 4 : 1.6) * distance)
  let best = { heading: 0, tilt: TILTS[0] }
  let top = -Infinity
  const { north, east } = compass(up)
  const tilts = height > 0.2 ? [1.48] : aspect ? LOW_TILTS : TILTS
  const tries = tilts.flatMap((tilt) => HEADINGS.map((heading) => ({ heading, tilt })))
  for (const { heading, tilt } of tries) {
    const flat = add(scale(north, Math.cos(heading)), scale(east, Math.sin(heading)))
    const forward = add(scale(up, -Math.cos(tilt)), scale(flat, Math.sin(tilt)))
    const right = cross(flat, up)
    let width = 0
    points.forEach((p, i) => { width = Math.max(width, Math.abs(dot(p, right)) + b.nodes[4 * i + 3]) })
    const above = cross(right, forward)
    const { shown, plane } = openness(points, right, above)
    let blocked = 0
    let company = 0
    for (const o of near) {
      const rel = sub(o.centre, sub(b.centre, scale(forward, distance)))
      const depth = dot(rel, forward)
      if (aspect && depth > 0.02 * distance) {
        const k = 1 / (depth * TAN_HALF_FOV)
        company += standing(dot(rel, right) * k / aspect + shift[0], dot(rel, above) * k + shift[1], o.radius * k, depth / distance)
      }
      if (depth < 0.02 * distance || depth > distance) continue
      const off = length(sub(rel, scale(forward, depth))) * (distance / depth)
      blocked += clamp((b.radius + o.radius * (distance / depth) - off) / b.radius, 0, 1)
    }
    // On a slope: look along it with a level horizon, not into it.
    let buried = 0
    for (const t of [1, 0.7, 0.4]) {
      const p = sub(b.centre, scale(forward, t * distance))
      buried = Math.max(buried, surface.radiusM + surface.bed(unit(p), who.cell).height + 0.05 * t * distance - length(p))
    }
    const side = (d: number): number => surface.bed(unit(add(b.centre, scale(right, d))), who.cell).height
    const lean = Math.abs(side(0.3) - side(-0.3)) / 0.6
    const score = 1.1 * lightScore(up, heading, sky.subsolar) + (0.8 * width) / b.radius - 1.6 * blocked
      + 1.3 * shown * plane - 0.9 * (TILTS[0] - Math.min(tilt, TILTS[0])) + clamp(company, -1.5, 0.66)
      - (12 * Math.max(buried, 0)) / distance - 1.2 * lean
      - (coming === null ? 0 : 0.3 * (1 - Math.cos(heading - coming)))
    if (score > top) {
      top = score
      best = { heading, tilt }
    }
  }
  return viewAt(surface, b.centre, distance, best.heading, best.tilt)
}

interface Patch {
  focus: V3
  bodies: Creature[]
}

/** Bodies of one patch are at one height, to within this, metres: the middle between two heights is empty water. */
const LEVEL_M = 0.08
/** Higher above the bed than this a body is on its way up or down, metres. */
const AFLOAT_M = 0.1

const largest = (bodies: Creature[]): Creature | null =>
  bodies.reduce<Creature | null>((a, b) => a !== null && a.parents.length >= b.parents.length ? a : b, null)

/** The liveliest patch of bed in a cell: many large bodies of different plans close together. */
export function bestPatch(surface: Surface, cell: CellCensus, seaLevelM: number): Patch | null {
  const bodies = cell.creatures.map((c) => ({ c, b: bodyOf(surface, c, seaLevelM) }))
  let best: Patch | null = null
  let top = -Infinity
  for (const at of bodies) {
    const plans = new Set<string>()
    const near: Creature[] = []
    let score = 0
    let sum: V3 = [0, 0, 0]
    let weight = 0
    for (const { c, b } of bodies) {
      const away = length(sub(b.centre, at.b.centre))
      if (away > PATCH_M || Math.abs(length(b.centre) - length(at.b.centre)) > LEVEL_M) continue
      const size = Math.min(c.parents.length, 24)
      near.push(c)
      score += size / 12
      if (size >= 4) plans.add(planKey(c))
      sum = add(sum, scale(b.centre, size))
      weight += size
    }
    score = Math.sqrt(score) * (1 + plans.size)
    if (score > top) {
      top = score
      best = { focus: scale(sum, 1 / weight), bodies: near }
    }
  }
  return best
}

/** The largest body of the liveliest patch when it does not stand on the bed: it moves on, so the camera has to go with it. */
export function afloat(surface: Surface, cell: CellCensus, seaLevelM: number): Creature | null {
  const c = largest(bestPatch(surface, cell, seaLevelM)?.bodies ?? [])
  if (!c) return null
  const b = bodyOf(surface, c, seaLevelM)
  const dir = unit(b.centre)
  return length(b.centre) - b.radius - surface.radiusM - surface.bed(dir, c.cell).height > AFLOAT_M ? c : null
}

/** Whether a body is well inside a picture of the usual shape. */
function inside(view: View, radiusM: number, centre: V3): boolean {
  const s = toScreen(poseOf(view, radiusM), view.shift, centre, 1.4, 1)
  return s.depth > 0 && s.x > 0.1 && s.x < 1.3 && s.y > 0.1 && s.y < 0.8
}

/** The patch above, seen from close by; the middle of the place when nobody is there. */
export function frameScene(surface: Surface, cell: CellCensus, sky: Sky): View {
  const bodies = cell.creatures.map((c) => ({ c, b: bodyOf(surface, c, sky.seaLevelM) }))
  const patch = bestPatch(surface, cell, sky.seaLevelM)
  const focus = patch?.focus
    ?? scale(cellGrid().body[cell.cell].up, surface.radiusM + surface.cellElevation(cell.cell) + 0.02)
  const dir = unit(focus)
  const distance = 0.52
  const tilt = 1.32
  let heading = 0
  let best = -Infinity
  const height = length(focus) - surface.radiusM
  const ground = (d: V3): number => surface.bed(unit(add(dir, scale(d, 1 / surface.radiusM))), cell.cell).height
  for (const h of HEADINGS) {
    const { north, east } = compass(dir)
    const ahead = add(scale(north, Math.cos(h)), scale(east, Math.sin(h)))
    const right = cross(ahead, dir)
    // A level horizon, and nothing of the bed between the eye and the bodies.
    const lean = Math.abs(ground(scale(right, 1.2)) - ground(scale(right, -1.2))) / 2.4
    const eye = height + distance * Math.cos(tilt)
    const rise = Math.max(0, ground(scale(ahead, -distance * Math.sin(tilt))) - eye + 0.12)
      + Math.max(0, ground(add(scale(ahead, -0.3 * distance), scale(right, 0.25))) - height - 0.05)
      + Math.max(0, ground(add(scale(ahead, -0.3 * distance), scale(right, -0.25))) - height - 0.05)
    const crowd = bodies.filter(({ b }) => {
      const rel = sub(b.centre, add(focus, sub(scale(dir, distance * Math.cos(tilt)), scale(ahead, distance * Math.sin(tilt)))))
      return length(rel) < 0.35 * distance + b.radius
    }).length
    const score = lightScore(dir, h, sky.subsolar) - 2.2 * lean - 8 * rise - 0.6 * crowd
    if (score > best) {
      best = score
      heading = h
    }
  }
  const view = viewAt(surface, focus, distance, heading, tilt)
  const main = largest(patch?.bodies ?? [])
  if (!patch || !main || patch.bodies.some((c) => inside(view, surface.radiusM, bodyOf(surface, c, sky.seaLevelM).centre))) return view
  // Nobody would be in the picture: then the largest one alone.
  return frameBody(surface, main, cell.creatures, sky)
}

/** The largest body of each of the most different body plans, richest first. */
export function differentPlans(creatures: Iterable<Creature>, count: number): Creature[] {
  const byPlan = new Map<string, Creature>()
  for (const c of creatures) {
    const key = planKey(c)
    const old = byPlan.get(key)
    if (!old || c.id < old.id) byPlan.set(key, c)
  }
  const shape = (c: Creature): number[] => {
    const n = c.parents.length
    const kids = new Uint8Array(n)
    const deep = new Uint8Array(n)
    c.parents.forEach((p, i) => {
      if (p === i) return
      kids[p]++
      deep[i] = deep[p] + 1
    })
    return [Math.log2(n), 0.8 * Math.max(...deep), 0.8 * Math.max(...kids), (2 * kids.filter((k) => k === 0).length) / n]
  }
  const pool = [...byPlan.values()].filter((c) => c.parents.length >= 5).map((c) => ({ c, s: shape(c) }))
  pool.sort((a, b) => b.c.parents.length - a.c.parents.length || Number(a.c.id - b.c.id))
  const picked: typeof pool = []
  // Farthest-point choice in (size, depth, branching, tips).
  while (picked.length < count && pool.length > 0) {
    let at = 0
    let far = -1
    pool.forEach((p, i) => {
      const d = picked.length === 0 ? (i === 0 ? 1 : 0) : Math.min(...picked.map((q) => Math.hypot(...p.s.map((v, k) => v - q.s[k]))))
      if (d > far) {
        far = d
        at = i
      }
    })
    picked.push(pool.splice(at, 1)[0])
  }
  return picked.map((p) => p.c)
}

/** Interpolated direction to the star between two streamed states. */
export const subsolarBetween = (a: V3, b: V3, t: number): V3 => slerpDir(a, b, t)
