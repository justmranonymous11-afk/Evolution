/** Worlds made of something stored, drawn by the same renderer in place of the living one. */
import { Surface } from '../geo/surface'
import { CELLS } from '../geo/icosphere'
import { TISSUE_COUNT, type Creature, type LifeState, type PlanetState } from '../model/types'
import { Timeline } from '../model/timeline'
import type { WorldModel } from '../model/world'
import type { GlobeFrame, StoredBody } from '../sheets/host'

/** The present world with some of its parts replaced. */
function instead(world: WorldModel, parts: Partial<Pick<WorldModel, 'planet' | 'life' | 'geology' | 'surface'>>): WorldModel {
  // The renderer only reads, so every part that is not replaced stays the live one.
  return Object.create(world, Object.fromEntries(
    Object.entries(parts).map(([k, value]) => [k, { value, enumerable: true, writable: true }]))) as WorldModel
}

const holding = <T extends { tick: number }>(state: T): Timeline<T> => {
  const line = new Timeline<T>()
  line.push(state, 0)
  return line
}

/** The present place with only this life in it. */
export const withLife = (world: WorldModel, life: Timeline<LifeState>): WorldModel => instead(world, { life })

/**
 * The body of a stored copy, standing where `at` stands: metres east, north and up in the frame of
 * `cell`. A stored body has a shape and a number, but not the exact spot, and the colours of skin and
 * glow are not stored either.
 */
export function storedCreature(b: StoredBody, cell: number, at: [number, number, number]): Creature | null {
  if (!b.body) return null
  const { parts } = b.body
  const n = parts.length
  const nodes = new Float32Array(4 * n)
  const tissue = new Float32Array(TISSUE_COUNT * n)
  parts.forEach((p, i) => {
    nodes.set([at[0] + p.at_mm[0] / 1000, at[1] + p.at_mm[1] / 1000, at[2] + p.at_mm[2] / 1000, p.radius_mm / 1000], 4 * i)
    tissue.set(p.tissue, TISSUE_COUNT * i)
  })
  return {
    id: BigInt(b.id), genome: BigInt(b.id), cell, pigmentNm: b.pigment_nm,
    skinRgb: [0, 0, 0], biolumRgb: [0, 0, 0], gutFill: 0, energy: 1,
    nodes, parents: Uint8Array.from(parts, (p, i) => p.parent ?? i), webs: new Uint8Array(0), tissue,
    voltage: new Float32Array(n).fill(-0.7), mineral: new Float32Array(n),
  }
}

export const withBody = (world: WorldModel, tick: number, c: Creature | null): WorldModel =>
  withLife(world, holding<LifeState>({ tick, creatures: new Map(c ? [[c.id, c]] : []), flora: [] }))

/** A stored planet. Rivers, lava, wind and the direction of the star are not stored: wind and star are those of now. */
export function withGlobe(world: WorldModel, f: GlobeFrame): WorldModel | null {
  const now = world.planet.newest
  if (!now || !world.surface) return null
  const elevationM = Float64Array.from(f.elevation_mm, (v) => v / 1000)
  const surface = new Surface(world.surface.radiusM)
  surface.update(elevationM)
  const planet: PlanetState = {
    ...now, tick: f.tick, seaLevelM: f.sea_level_m, tauDust: f.dust_tau, tauSulfate: f.sulfate_tau,
    fields: {
      ...now.fields, elevationM,
      temperatureK: Float32Array.from(f.temperature_centikelvin, (v) => v / 100),
      iceM: Float32Array.from(f.ice_mm, (v) => v / 1000),
      biomass: Float32Array.from(f.biomass_umol, (v) => Math.min(v, 65535)),
      cloudTau: Float32Array.from(f.cloud_q, (v) => v / 25.5),
      albedo: Float32Array.from(f.albedo_q, (v) => v / 255),
    },
  }
  const g = world.geology
  return instead(world, {
    planet: holding(planet), surface, life: new Timeline<LifeState>(),
    geology: g && { ...g, river: new Float32Array(CELLS), lavaFlux: new Float32Array(CELLS), ashM: new Float32Array(CELLS) },
  })
}
