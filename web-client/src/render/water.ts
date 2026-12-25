/** Light in coastal sea water, on the CPU for exposure and white balance. Mirrors `light.glsl`. */
import type { V3 } from '../geo/vec'

/** Absorption and scattering per metre at 620 / 545 / 455 nm. */
export const WATER_A: V3 = [0.300, 0.070, 0.062]
export const WATER_B: V3 = [0.430, 0.460, 0.510]
export const WATER_N = 1.34

/** Share of the daylight above the surface that arrives at `depth` metres. */
export const daylightAt = (depth: number): V3 =>
  WATER_A.map((a, i) => Math.exp(-(a + 0.18 * WATER_B[i]) * Math.max(depth, 0))) as V3

/**
 * Gains of an underwater camera's white balance: it undoes part of the colour cast of the light at
 * the focus. Distant water keeps its blue, because its light has a longer way to go.
 */
export function whiteBalance(light: V3, strength: number): V3 {
  const luminance = 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2]
  const gain = light.map((v) => Math.min((luminance / Math.max(v, 1e-6)) ** strength, 3.2)) as V3
  const kept = 0.2126 * gain[0] * light[0] + 0.7152 * gain[1] * light[1] + 0.0722 * gain[2] * light[2]
  return gain.map((g) => (g * luminance) / kept) as V3
}
