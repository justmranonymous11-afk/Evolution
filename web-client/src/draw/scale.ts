/** From values to places on a drawing, and round numbers for the axes. */
export interface Scale {
  (value: number): number
  /** The value at a place. */
  at(place: number): number
  low: number
  high: number
  ticks: number[]
}

const make = (forth: (v: number) => number, back: (p: number) => number, low: number, high: number, ticks: number[]): Scale =>
  Object.assign((v: number) => forth(v), { at: back, low, high, ticks })

/** `1 2 5` steps, about `wanted` of them, all inside the range. */
export function roundTicks(low: number, high: number, wanted = 5): number[] {
  if (!(high > low)) return [low]
  const raw = (high - low) / Math.max(1, wanted)
  const decade = 10 ** Math.floor(Math.log10(raw))
  const step = ([1, 2, 5, 10].find((s) => s * decade >= raw * 0.999) ?? 10) * decade
  const out: number[] = []
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + 1e-9 * step; k++) out.push(Number((k * step).toPrecision(12)))
  return out
}

export function linear(low: number, high: number, from: number, to: number, wanted = 5): Scale {
  const span = high - low || 1
  return make((v) => from + ((v - low) / span) * (to - from), (p) => low + ((p - from) / (to - from)) * span,
    low, high, roundTicks(low, high, wanted))
}

/** Every decade gets the same room. Values at or below `low` sit on the edge. */
export function logarithmic(low: number, high: number, from: number, to: number): Scale {
  const a = Math.log10(low)
  const span = Math.log10(high) - a
  const ticks: number[] = []
  for (let k = Math.ceil(a - 1e-9); k <= a + span + 1e-9; k++) ticks.push(Number((10 ** k).toPrecision(12)))
  return make((v) => from + ((Math.log10(Math.max(v, low)) - a) / span) * (to - from),
    (p) => 10 ** (a + ((p - from) / (to - from)) * span), low, high, ticks)
}

/** The range of the values, widened to round numbers; never empty. */
export function roundRange(values: number[], options: { zero?: boolean; wanted?: number } = {}): [number, number] {
  const seen = values.filter(Number.isFinite)
  if (seen.length === 0) return [0, 1]
  let low = Math.min(...seen)
  let high = Math.max(...seen)
  if (options.zero) {
    low = Math.min(low, 0)
    high = Math.max(high, 0)
  }
  if (low === high) {
    const room = Math.abs(low) * 0.05 || 1
    low -= room
    high += room
  }
  const ticks = roundTicks(low, high, options.wanted)
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : high - low
  return [Math.floor(low / step + 1e-9) * step, Math.ceil(high / step - 1e-9) * step].map((v) => Number(v.toPrecision(12))) as [number, number]
}
