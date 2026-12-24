/** Flat drawing of a body graph along its two widest directions, for the organism card. */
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
  const x = (v: number): string => (width / 2 + (v - (lo[0] + hi[0]) / 2) * k).toFixed(1)
  const y = (v: number): string => (height / 2 - (v - (lo[1] + hi[1]) / 2) * k).toFixed(1)
  const color = (i: number): string => {
    const t = c.tissue.subarray(TISSUE_COUNT * i, TISSUE_COUNT * (i + 1))
    // The channel that stands out most against the photosynthetic ground tissue.
    let at = 0
    for (let j = 1; j < TISSUE_COUNT; j++) if (t[j] > 0.18 && (at === 0 || t[j] > t[at])) at = j
    return at === 0 ? pigment : cssColor(TISSUE_COLORS[at])
  }
  const limbs = flat.map((p, i) => {
    const q = flat[c.parents[i]]
    return c.parents[i] === i ? '' : `<line x1="${x(p.x)}" y1="${y(p.y)}" x2="${x(q.x)}" y2="${y(q.y)}" stroke-width="${(k * Math.min(p.r, q.r) * 0.9).toFixed(1)}"/>`
  })
  const nodes = flat.map((p, i) => `<circle cx="${x(p.x)}" cy="${y(p.y)}" r="${(k * p.r).toFixed(1)}" fill="${color(i)}"/>`)
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Body graph with ${n} nodes">`
    + `<g class="limbs">${limbs.join('')}</g><g class="nodes">${nodes.join('')}</g></svg>`
}
