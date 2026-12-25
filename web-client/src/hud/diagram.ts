/**
 * Flat drawing of a body along its two widest directions, for the organism card. Every part
 * is a pie of its own tissue fractions, in the colours of the legend below it.
 */
import { cssColor, TISSUE_COLORS } from '../render/palette'
import type { Creature } from '../model/types'
import { TISSUE_COUNT } from '../model/types'
import type { V3 } from '../geo/vec'
import { add, cross, dot, length, scale, sub, unit } from '../geo/vec'

/** The two directions in which the points spread most. */
export function widestAxes(points: V3[]): [V3, V3] {
  const n = points.length
  const mid = points.reduce<V3>((s, p) => [s[0] + p[0] / n, s[1] + p[1] / n, s[2] + p[2] / n], [0, 0, 0])
  const rel = points.map((p) => sub(p, mid))
  const spread = (v: V3): V3 => rel.reduce<V3>((s, p) => {
    const d = dot(p, v)
    return [s[0] + d * p[0], s[1] + d * p[1], s[2] + d * p[2]]
  }, [0, 0, 0])
  const strongest = (start: V3, not: V3 | null): V3 | null => {
    let v = start
    for (let k = 0; k < 60; k++) {
      v = spread(v)
      if (not) v = sub(v, scale(not, dot(v, not)))
      const l = length(v)
      if (l < 1e-15) return null
      v = scale(v, 1 / l)
    }
    return v
  }
  const a = strongest([0.62, 0.55, 0.56], null) ?? [1, 0, 0]
  const other = unit(Math.abs(a[2]) < 0.9 ? cross(a, [0, 0, 1]) : cross(a, [1, 0, 0]))
  // Start between both directions left, so neither can hide the wider one.
  const start = unit(add(scale(other, 0.6), scale(cross(a, other), 0.8)))
  return [a, strongest(start, a) ?? other]
}

/** Greatest distance across the body, metres. */
export function bodyLength(nodes: ArrayLike<number>): number {
  const n = nodes.length / 4
  let most = 0
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const d = Math.hypot(nodes[4 * i] - nodes[4 * j], nodes[4 * i + 1] - nodes[4 * j + 1], nodes[4 * i + 2] - nodes[4 * j + 2])
      most = Math.max(most, d + nodes[4 * i + 3] + nodes[4 * j + 3])
    }
  }
  return most
}

/** Slices thinner than this are left out, as in the legend. */
const LEAST_SHARE = 0.005
/** Width of the dark rim around a node, as in the style sheet. */
const RIM = 1

/** A disc cut into slices that start at the top and run clockwise, largest first. */
export function pie(shares: ArrayLike<number>, colors: string[], x: number, y: number, r: number): string {
  const kept = Array.from(shares, (v, k) => ({ v, k })).filter((s) => s.v > 0)
  const total = kept.reduce((sum, s) => sum + s.v, 0)
  const slices = kept.filter((s) => s.v >= LEAST_SHARE * total).sort((a, b) => b.v - a.v || a.k - b.k)
  if (slices.length === 0) return ''
  // The largest slice is the whole disc under the others, so rounding leaves no gaps.
  let out = `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(2)}" fill="${colors[slices[0].k]}"/>`
  const inner = Math.max(r - RIM / 2, 0)
  const shown = slices.reduce((sum, s) => sum + s.v, 0)
  let turn = slices[0].v / shown
  const rim = (t: number): string =>
    `${(x + inner * Math.sin(2 * Math.PI * t)).toFixed(2)} ${(y - inner * Math.cos(2 * Math.PI * t)).toFixed(2)}`
  for (const s of slices.slice(1)) {
    const end = turn + s.v / shown
    out += `<path d="M${x.toFixed(2)} ${y.toFixed(2)}L${rim(turn)}A${inner.toFixed(2)} ${inner.toFixed(2)} 0 ${end - turn > 0.5 ? 1 : 0} 1 ${rim(end)}Z" fill="${colors[s.k]}"/>`
    turn = end
  }
  return out
}

export function bodyDiagram(c: Creature, pigment: string, width: number, height: number): string {
  const n = c.parents.length
  const points: V3[] = Array.from({ length: n }, (_, i) => [c.nodes[4 * i], c.nodes[4 * i + 1], c.nodes[4 * i + 2]])
  const [first, second] = widestAxes(points)
  // Up in the world is up on the card.
  const [a, rise] = Math.abs(first[2]) > Math.abs(second[2]) ? [second, first] : [first, second]
  const b = rise[2] < 0 ? scale(rise, -1) : rise
  const flat = points.map((p, i) => ({ x: dot(p, a), y: dot(p, b), r: c.nodes[4 * i + 3] }))
  const lo = [Math.min(...flat.map((p) => p.x - p.r)), Math.min(...flat.map((p) => p.y - p.r))]
  const hi = [Math.max(...flat.map((p) => p.x + p.r)), Math.max(...flat.map((p) => p.y + p.r))]
  const k = Math.min((width - 8) / (hi[0] - lo[0]), (height - 8) / (hi[1] - lo[1]))
  const x = (v: number): number => width / 2 + (v - (lo[0] + hi[0]) / 2) * k
  const y = (v: number): number => height / 2 - (v - (lo[1] + hi[1]) / 2) * k
  const colors = TISSUE_COLORS.map((c, k) => (k === 0 ? pigment : cssColor(c)))
  const limbs = flat.map((p, i) => {
    const q = flat[c.parents[i]]
    return c.parents[i] === i ? '' : `<line x1="${x(p.x).toFixed(1)}" y1="${y(p.y).toFixed(1)}" x2="${x(q.x).toFixed(1)}" y2="${y(q.y).toFixed(1)}" stroke-width="${(k * Math.min(p.r, q.r) * 0.9).toFixed(1)}"/>`
  })
  const nodes = flat.map((p, i) =>
    pie(c.tissue.subarray(TISSUE_COUNT * i, TISSUE_COUNT * (i + 1)), colors, x(p.x), y(p.y), k * p.r))
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Drawing of a body of ${n} ${n === 1 ? 'part' : 'parts'}, each with its shares of tissue">`
    + `<g class="limbs">${limbs.join('')}</g><g class="nodes">${nodes.join('')}</g></svg>`
}
