/** Small SVG helpers for the charts of the sheets. */
const NS = 'http://www.w3.org/2000/svg'

export function svg<K extends keyof SVGElementTagNameMap>(
  tag: K, attributes: Record<string, string | number> = {}, ...children: (Node | string)[]
): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, tag)
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, typeof v === 'number' ? short(v) : v)
  e.append(...children)
  return e
}

/** Hundredths of a pixel are enough. */
export const short = (v: number): string => String(Math.round(v * 100) / 100)

/** `M x y L x y …`; a null point starts a new piece. */
export function pathOfPoints(points: ([number, number] | null)[]): string {
  let out = ''
  let pen = false
  for (const p of points) {
    if (p) out += `${pen ? 'L' : 'M'}${short(p[0])} ${short(p[1])}`
    pen = p !== null
  }
  return out
}
