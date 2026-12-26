/** The exposure a place should need, from the light that reaches it: a start for the first picture, until the meter has read it. */
import { clamp, smoothstep, type V3 } from '../geo/vec'
import { WATER_A, WATER_B, WATER_N } from './water'

export interface Place {
  /** Cosine of the star's distance from the zenith. */
  mu: number
  /** Metres of water over the focus, 0 on land. */
  depth: number
  /** Streamed optical depth of the clouds above. */
  cloudTau: number
  luminosity: number
}

/** Irradiance of the star above the air, as `STAR_E` in `light.glsl`. */
const STAR = 10
/** Vertical optical depth of clear air and its haze: `RAYLEIGH_TAU`, `hazeTau`. */
const AIR: V3 = [0.050 + 0.045, 0.112 + 0.045, 0.262 + 0.045]
const LUMINANCE: V3 = [0.2126, 0.7152, 0.0722]

/** Light on level ground at a place, luminance of the irradiance: `lightAt` of `light.glsl` with the clouds. */
export function lightOnGround({ mu, depth, cloudTau, luminosity }: Place): number {
  const up = Math.max(mu, 0)
  const veil = (0.13 * cloudTau) / Math.max(mu, 0.25)
  const past = mu < 0.02 ? 1 : 1 / (1 + veil)
  const inWater = Math.max(Math.sqrt(1 - (1 - up * up) / (WATER_N * WATER_N)), 0.3)
  const enters = depth > 0 ? 1 - reflected(up) : 1
  let sum = 0
  for (let i = 0; i < 3; i++) {
    const scattered = 1 - Math.exp(-(AIR[i] - 0.045) * 1.3 - 0.35 * 0.045)
    const sky = scattered * smoothstep(-0.12, 0.35, mu) * (0.25 + 0.55 * up)
    // The way through the air of a small planet: long at the horizon, but not endless.
    const level = up * Math.exp(-AIR[i] / Math.max(up, 0.1)) * enters * smoothstep(-0.05, 0.12, mu)
    if (depth <= 0) sum += LUMINANCE[i] * (level * past + sky)
    else {
      const direct = Math.exp((-(WATER_A[i] + 0.15 * WATER_B[i]) * depth) / inWater)
      const diffuse = Math.exp(-(WATER_A[i] + 0.18 * WATER_B[i]) * 1.2 * depth)
      const turned = [0.10, 0.17, 0.24][i] * (1 - Math.exp(-0.5 * depth))
      sum += LUMINANCE[i] * (level * (direct * past + diffuse * turned) + 0.9 * sky * diffuse)
    }
  }
  return STAR * luminosity * sum
}

/** Fresnel reflectance of still water seen from the air. */
function reflected(c: number): number {
  const g = Math.sqrt(WATER_N * WATER_N - 1 + c * c)
  const a = (g - c) / (g + c)
  const b = (c * (g + c) - 1) / (c * (g - c) + 1)
  return 0.5 * a * a * (1 + b * b)
}

/** Exposure times light: measured with the meter at the sea bed, and over the sea and land from the air. */
const UNDER_WATER = 5.0
const IN_THE_AIR = 2.6
/** Light of the lamp at the focus against its power: on land, and under water, where each metre takes some. */
const LAMP_ON_LAND = 0.66
const LAMP_ON_BED = 0.75
const LAMP_LOSS = 0.8

/**
 * Exposure to expect at `place` from `distance` metres, with the observer lamp at `lamp`. How bright the
 * ground itself is it cannot know: between snow, sand and basalt the meter differs by up to four stops.
 */
export function expectedExposure(place: Place, distance: number, lamp: number): number {
  // From further off the lit air and the face of the sea fill the picture, not the ground below them.
  const off = place.depth > 0 ? smoothstep(Math.log(5), Math.log(32), Math.log(distance)) : 1
  const below = UNDER_WATER / Math.max(lightOnGround(place) + LAMP_ON_BED * lamp * Math.exp(-LAMP_LOSS * distance), 0.02)
  const above = IN_THE_AIR / Math.max(lightOnGround({ ...place, depth: 0 }) + LAMP_ON_LAND * lamp, 0.02)
  return clamp(Math.exp(Math.log(below) * (1 - off) + Math.log(above) * off), 0.02, 40)
}

/** What level ground needs at noon under a clear sky and a star of luminosity 1, for the words on the page. */
export const DAYLIGHT_EXPOSURE = expectedExposure({ mu: 1, depth: 0, cloudTau: 0, luminosity: 1 }, 100, 0)
