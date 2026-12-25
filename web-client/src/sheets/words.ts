/** Numbers and sentences as the page writes them. */

/** Whole numbers with thousands separators. */
export const n = (v: number): string => Math.round(v).toLocaleString('en')

/** `1 part`, `9 parts`. */
export const counted = (v: number, one: string, many = `${one}s`): string => `${n(v)} ${v === 1 ? one : many}`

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
