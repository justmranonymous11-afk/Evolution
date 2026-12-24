/**
 * Render model: the stable, unit-bearing view of a world that camera, renderer and HUD use.
 * Wire formats are translated into it by a versioned adapter and never leak past that point.
 */
import type { V3 } from '../geo/vec'

/** One value per cell unless noted; vector fields hold `u v` pairs on the geographic axes. */
export interface PlanetFields {
  elevationM: Float64Array
  temperatureK: Float32Array
  iceM: Float32Array
  /** Living organic carbon per cell, as streamed (saturates at 65,535). */
  biomass: Float32Array
  cloudTau: Float32Array
  albedo: Float32Array
  precipMmH: Float32Array
  currentMs: Float32Array
  windMs: Float32Array
}

export interface PlanetState {
  tick: number
  seaLevelM: number
  starK: number
  luminosity: number
  /** Unit vector to the star, planet-fixed axes. */
  subsolar: V3
  tauDust: number
  tauSulfate: number
  ch4Co2: number
  fields: PlanetFields
}

export interface GeologyState {
  tick: number
  plate: Uint8Array
  continental: Uint8Array
  spreading: Uint8Array
  convergent: Uint8Array
  vent: Uint8Array
  crustAgeMyr: Float32Array
  orogenyM: Float32Array
  river: Float32Array
  lavaFlux: Float32Array
  lavaK: Float32Array
  ashM: Float32Array
}

export interface WeatherState {
  tick: number
  snowFraction: Float32Array
  humidity: Float32Array
  waveHeightM: Float32Array
}

export const TISSUES = [
  'photosynthetic',
  'chemosynthetic',
  'gut',
  'muscle',
  'neural',
  'structural',
  'hydrostatic + vascular',
  'lipid + adhesive + cuticle',
] as const
export const TISSUE_COUNT = TISSUES.length

export interface Creature {
  id: bigint
  genome: bigint
  cell: number
  pigmentNm: number
  /** Streamed chromatophore reflectance, 0-1. */
  skinRgb: V3
  biolumRgb: V3
  gutFill: number
  energy: number
  /** `x y z radius` per node: metres east, north, elevation, in the frame of `cell`. */
  nodes: Float32Array
  /** Valid parent index per node; roots point to themselves. */
  parents: Uint8Array
  /** Web triples with every index inside `nodes`. */
  webs: Uint8Array
  /** `TISSUE_COUNT` fractions per node. */
  tissue: Float32Array
  /** Membrane voltage per node, -1 to 1 (rest is near -0.7). */
  voltage: Float32Array
  mineral: Float32Array
}

export interface FloraAnchor {
  id: number
  cell: number
  pos: V3
}

export interface LifeState {
  tick: number
  creatures: Map<bigint, Creature>
  flora: FloraAnchor[]
}

export interface WorldScale {
  radiusM: number
  adultM: number
  oceanDepthM: number
  reliefM: number
  gravityMs2: number
}

export type ModelUpdate =
  | { kind: 'planet'; world: number; state: PlanetState; scale: WorldScale | null }
  | { kind: 'geology'; world: number; state: GeologyState }
  | { kind: 'weather'; world: number; state: WeatherState }
  | { kind: 'life'; world: number; state: LifeState }
