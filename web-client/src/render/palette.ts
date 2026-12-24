/**
 * Display colours of the streamed tissue channels, linear sRGB, in the order of `TISSUES`.
 * Amounts are data; these hues are ours, since tissues stream no colour of their own. The
 * photosynthetic channel is drawn in the colour of the streamed pigment instead.
 */
import type { V3 } from '../geo/vec'

export const TISSUE_COLORS: V3[] = [
  [0.20, 0.60, 0.40],
  [0.86, 0.40, 0.09],
  [0.80, 0.26, 0.10],
  [0.78, 0.16, 0.13],
  [0.52, 0.42, 0.95],
  [0.93, 0.86, 0.70],
  [0.45, 0.72, 0.90],
  [0.95, 0.68, 0.22],
]

/** CSS colour of a linear sRGB triple. */
export const cssColor = (c: ArrayLike<number>): string => {
  const encode = (v: number): number => {
    const x = Math.min(1, Math.max(0, v))
    return Math.round(255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055))
  }
  return `rgb(${encode(c[0])} ${encode(c[1])} ${encode(c[2])})`
}
