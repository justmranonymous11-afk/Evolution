/** Wavelengths to display colour: CIE 1931 matching functions (Wyman et al. 2013), linear sRGB. */
import type { V3 } from '../geo/vec'

const lobe = (x: number, peak: number, left: number, right: number): number => {
  const t = (x - peak) * (x < peak ? left : right)
  return Math.exp(-0.5 * t * t)
}

export function cie1931(nm: number): V3 {
  return [
    0.362 * lobe(nm, 442.0, 0.0624, 0.0374) + 1.056 * lobe(nm, 599.8, 0.0264, 0.0323) - 0.065 * lobe(nm, 501.1, 0.0490, 0.0382),
    0.821 * lobe(nm, 568.8, 0.0213, 0.0247) + 0.286 * lobe(nm, 530.9, 0.0613, 0.0322),
    1.217 * lobe(nm, 437.0, 0.0845, 0.0278) + 0.681 * lobe(nm, 459.0, 0.0385, 0.0725),
  ]
}

const toLinearSrgb = ([x, y, z]: V3): V3 => [
  3.2406 * x - 1.5372 * y - 0.4986 * z,
  -0.9689 * x + 1.8758 * y + 0.0415 * z,
  0.0557 * x - 0.2040 * y + 1.0570 * z,
]

/** Relative spectral radiance of a black body. */
const planck = (nm: number, kelvin: number): number => 1 / (nm ** 5 * (Math.exp(1.4388e7 / (nm * kelvin)) - 1))

function integrate(spectrum: (nm: number) => number, starK: number): V3 {
  const xyz: V3 = [0, 0, 0]
  let white = 0
  for (let nm = 380; nm <= 780; nm += 5) {
    const c = cie1931(nm)
    const light = planck(nm, starK)
    for (let i = 0; i < 3; i++) xyz[i] += c[i] * light * spectrum(nm)
    white += c[1] * light
  }
  return toLinearSrgb([xyz[0] / white, xyz[1] / white, xyz[2] / white])
}

/** Colour of the star itself, scaled to unit luminance. */
export const starColor = (starK: number): V3 => integrate(() => 1, starK).map((v) => Math.max(v, 0)) as V3

/**
 * Reflectance of the genome's single absorption peak, `1 - 0.82 exp(-((nm - peak) / 65)^2 / 2)`
 * as in `sim-life/src/senses.rs::pigment_reflectance`, seen under the streamed star and expressed
 * relative to a white body.
 */
export function pigmentReflectance(peakNm: number, starK: number): V3 {
  const white = integrate(() => 1, starK)
  const c = integrate((nm) => 1 - 0.82 * Math.exp(-0.5 * ((nm - peakNm) / 65) ** 2), starK)
  return c.map((v, i) => Math.min(1, Math.max(0.03, v / white[i]))) as V3
}
