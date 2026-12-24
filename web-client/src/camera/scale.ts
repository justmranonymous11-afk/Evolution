/** Scale bar arithmetic, kept apart from the DOM so it can be tested at every zoom. */
export interface ScaleBar {
  metres: number
  pixels: number
  label: string
}

const UNITS: [number, string][] = [[1000, 'km'], [1, 'm'], [0.01, 'cm'], [0.001, 'mm'], [1e-6, 'µm']]

/** `0.05` to `5 cm`; keeps `digits` significant figures. */
export function formatLength(metres: number, digits = 2): string {
  const size = Math.abs(metres)
  const [unit, name] = UNITS.find(([u]) => size >= u * 0.99999) ?? UNITS[UNITS.length - 1]
  const v = metres / unit
  return `${Number(v.toPrecision(digits)).toLocaleString('en', { maximumFractionDigits: 3 })} ${name}`
}

/** The longest 1-2-5 length that fits in `maxPixels`. */
export function scaleBar(metresPerPixel: number, maxPixels: number): ScaleBar {
  const limit = metresPerPixel * maxPixels
  const decade = 10 ** Math.floor(Math.log10(limit) + 1e-9)
  const step = [5, 2, 1].find((s) => s * decade <= limit * (1 + 1e-9)) ?? 1
  const metres = step * decade
  return { metres, pixels: metres / metresPerPixel, label: formatLength(metres, 1) }
}
