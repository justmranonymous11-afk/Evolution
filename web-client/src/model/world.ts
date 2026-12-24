/** Everything the client currently knows about one world, plus placement of life on its ground. */
import { cellGrid } from '../geo/icosphere'
import { Surface } from '../geo/surface'
import { add, clamp, dot, length, type Q4, qArc, qRotate, scale, smoothstep, sub, unit, type V3 } from '../geo/vec'
import { Timeline } from './timeline'
import type { Creature, GeologyState, LifeState, ModelUpdate, PlanetState, WeatherState, WorldScale } from './types'

export class WorldModel {
  readonly id: number
  readonly planet = new Timeline<PlanetState>()
  readonly life = new Timeline<LifeState>()
  geology: GeologyState | null = null
  weather: WeatherState | null = null
  scale: WorldScale | null = null
  surface: Surface | null = null

  constructor(id: number) {
    this.id = id
  }

  accept(u: ModelUpdate, now: number): void {
    if (u.world !== this.id) return
    switch (u.kind) {
      case 'planet':
        // The scale arrives once per connection, in the first orbital frame.
        if (u.scale && u.scale.radiusM !== this.scale?.radiusM) {
          this.scale = u.scale
          this.surface = new Surface(u.scale.radiusM)
        }
        this.planet.push(u.state, now)
        this.surface?.update(u.state.fields.elevationM)
        break
      case 'life':
        this.life.push(u.state, now)
        break
      case 'geology':
        this.geology = u.state
        break
      case 'weather':
        this.weather = u.state
        break
    }
  }

  /** True once every stream needed to draw the planet has answered. */
  get ready(): boolean {
    return this.surface !== null && this.planet.newest !== null && this.geology !== null && this.weather !== null
  }

  get radiusM(): number {
    if (!this.surface) throw new Error('no orbital frame with the world scale yet')
    return this.surface.radiusM
  }
}

/**
 * Planet-centred position of a point in the frame of `cell`. The simulation has one bed elevation
 * per cell; where the drawn ground joins the neighbouring cells, life keeps its height above the
 * bed and its depth below the surface (the usual terrain-following coordinate of ocean models).
 */
export function placeInCell(surface: Surface, cell: number, x: number, y: number, z: number, seaLevelM: number): V3 {
  const f = cellGrid().body[cell]
  const plane = add(scale(f.up, surface.radiusM + z), add(scale(f.east, x), scale(f.north, y)))
  const bed = surface.cellElevation(cell)
  if (x * x + y * y < 1) return plane
  const r = length(plane)
  const dir = scale(plane, 1 / r)
  const levelBed = (surface.radiusM + bed) / (dir[0] * f.up[0] + dir[1] * f.up[1] + dir[2] * f.up[2])
  const rise = surface.radiusM + surface.bed(dir, cell).height - levelBed
  const column = seaLevelM - bed
  const share = column > 0 ? 1 - clamp((z - bed) / column, 0, 1) : 1
  // Along the local vertical, which keeps the body over the same point of the ground.
  return add(plane, scale(dir, rise * share))
}

/** Node positions of a creature at `t` between two streamed states, still in its cell frame. */
export function nodesAt(from: Creature | undefined, to: Creature | undefined, t: number): Float32Array | null {
  if (!from || !to) return (from ?? to)?.nodes ?? null
  if (from === to || t <= 0) return from.nodes
  if (t >= 1) return to.nodes
  // Different cells have different frames, and a changed node count has no pairing.
  if (from.cell !== to.cell || from.nodes.length !== to.nodes.length) return t < 0.5 ? from.nodes : to.nodes
  const out = new Float32Array(from.nodes.length)
  for (let i = 0; i < out.length; i++) out[i] = from.nodes[i] + (to.nodes[i] - from.nodes[i]) * t
  return out
}

/** A body as it stands in the world: where it is, and its nodes relative to the first one. */
export interface PlacedBody {
  /** Planet-centred root node, metres. */
  root: V3
  /** Nodes `x y z r` relative to the root, in the axes of the cell. */
  nodes: Float32Array
  /** Bounding sphere, planet-centred. */
  centre: V3
  radius: number
}

/**
 * Between cells the drawn bed slopes while the simulation's is level. A body near the bed is turned
 * as a whole with the slope under it, so it stands on the bed as it does in the simulation; its
 * shape is unchanged. Swimming bodies keep their streamed attitude.
 */
export function placeBody(surface: Surface, cell: number, now: Float32Array, seaLevelM: number): PlacedBody {
  let root = placeInCell(surface, cell, now[0], now[1], now[2], seaLevelM)
  const n = now.length / 4
  let turned: Q4 | null = null
  if (now[0] * now[0] + now[1] * now[1] > 1) {
    const flat = surface.cellElevation(cell)
    let low = Infinity
    for (let i = 0; i < n; i++) low = Math.min(low, now[4 * i + 2] - now[4 * i + 3] - flat)
    const share = 1 - smoothstep(0.05, 0.4, low)
    if (share > 0) {
      const { up, east, north } = cellGrid().body[cell]
      const bed = surface.bed(unit(root), cell).normal
      const lean = unit(add(up, scale(sub(bed, up), share)))
      const height = now[2] - flat
      root = add(root, scale(sub(lean, up), height))
      turned = qArc([0, 0, 1], [dot(lean, east), dot(lean, north), dot(lean, up)])
    }
  }
  const nodes = new Float32Array(now.length)
  const low3: V3 = [Infinity, Infinity, Infinity]
  const high3: V3 = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < n; i++) {
    let rel: V3 = [now[4 * i] - now[0], now[4 * i + 1] - now[1], now[4 * i + 2] - now[2]]
    if (turned) rel = qRotate(turned, rel)
    const thick = now[4 * i + 3]
    for (let d = 0; d < 3; d++) {
      nodes[4 * i + d] = rel[d]
      low3[d] = Math.min(low3[d], rel[d] - thick)
      high3[d] = Math.max(high3[d], rel[d] + thick)
    }
    nodes[4 * i + 3] = thick
  }
  // The middle of the extent, not of the nodes: a tuft of small branches must not pull it aside.
  const mid = scale(add(low3, high3), 0.5)
  let radius = 0
  for (let i = 0; i < n; i++) {
    radius = Math.max(radius, Math.hypot(nodes[4 * i] - mid[0], nodes[4 * i + 1] - mid[1], nodes[4 * i + 2] - mid[2]) + nodes[4 * i + 3])
  }
  return { root, nodes, centre: add(root, cellVector(cell, mid)), radius }
}

/** A vector on the east, north and up axes of `cell`, turned to planet axes. */
export function cellVector(cell: number, v: V3): V3 {
  const f = cellGrid().body[cell]
  return add(scale(f.east, v[0]), add(scale(f.north, v[1]), scale(f.up, v[2])))
}
