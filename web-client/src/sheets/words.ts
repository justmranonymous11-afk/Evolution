/** Numbers and sentences as the page writes them. */

/** Whole numbers with thousands separators. */
export const n = (v: number): string => Math.round(v).toLocaleString('en')

/** `1 part`, `9 parts`. */
export const counted = (v: number, one: string, many = `${one}s`): string => `${n(v)} ${v === 1 ? one : many}`

/** A minus sign as wide as a digit, which no line break tears off. */
const minus = (text: string): string => text.replace('-', '\u2212')

/** Three figures are as many as a measured value of a test carries: `0.297`, `1.99`, `13.3`. */
export const figures = (v: number, most = 3): string => minus(v.toLocaleString('en', { maximumSignificantDigits: most }))

/** Millimetres of a way: `0.2`, `330`, `1,240`. */
export const mm = (v: number): string => minus(v.toLocaleString('en', Math.abs(v) < 10 ? { maximumSignificantDigits: 2 } : { maximumFractionDigits: 0 }))

const inUtc = (utc: string, how: Intl.DateTimeFormatOptions): string => new Date(utc).toLocaleString('en-GB', { ...how, timeZone: 'UTC' })
/** `25 December 2026`; the log counts its days in UTC, so everyone reads the same date. */
export const dateOf = (utc: string): string => inUtc(utc, { day: 'numeric', month: 'long', year: 'numeric' })
/** `25 Dec 2026`. */
export const shortDate = (utc: string): string => `${inUtc(utc, { day: 'numeric' })} ${inUtc(utc, { month: 'short' }).slice(0, 3)} ${inUtc(utc, { year: 'numeric' })}`
/** `12:01`. */
export const clockOf = (utc: string): string => inUtc(utc, { hour: '2-digit', minute: '2-digit' })

/** How long something was, in its largest unit: `3 hours`. */
export function spanOf(ms: number): string {
  const [unit, one] = ([[86_400_000, 'day'], [3_600_000, 'hour'], [60_000, 'minute'], [1000, 'second']] as const)
    .find(([u]) => ms >= u) ?? [1000, 'second']
  return counted(Math.max(1, Math.round(ms / unit)), one)
}

/** A share as a whole percent, which never says 0 or 100 when that is not exactly so. */
export function percent(part: number, whole: number): string {
  if (whole === 0) return '0'
  const share = 100 * part / whole
  if (share > 0 && share < 1) return 'fewer than 1'
  if (share < 100 && share > 99) return 'more than 99'
  return String(Math.round(share))
}

/**
 * The text and the pieces between: `sentence('It died at tick {t}.', { t: figure(…) })` gives nodes in
 * order. A word without a piece is a mistake in the caller.
 */
export function sentence(text: string, pieces: Record<string, Node | string> = {}): (Node | string)[] {
  return text.split(/(\{\w+\})/).filter((s) => s !== '').map((s) => {
    const word = /^\{(\w+)\}$/.exec(s)?.[1]
    if (word === undefined) return s
    const piece = pieces[word]
    if (piece === undefined) throw new Error(`"${text}" needs ${word}`)
    return piece
  })
}

/**
 * A finished sentence with some of its words replaced, in the order they stand in it. For sentences
 * that come whole, from contract.ts or from the server.
 */
export function replaced(text: string, pieces: [word: string, piece: Node][]): (Node | string)[] {
  const out: (Node | string)[] = []
  let rest = text
  for (const [word, piece] of pieces) {
    const at = rest.indexOf(word)
    if (at < 0) continue
    if (at > 0) out.push(rest.slice(0, at))
    out.push(piece)
    rest = rest.slice(at + word.length)
  }
  if (rest !== '') out.push(rest)
  return out
}
