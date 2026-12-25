/** Everyone then, everyone now, and thin lines only for those of whom something remains. */
import { make } from '../hud/dom'
import type { Drawn } from '../sheets/since_model'
import { short, svg } from './svg'

const WIDE = 100
const HIGH = 40
const COLUMN = 1.4

/** `then` and `now` stand beside their columns. */
export function remain(d: Drawn, label: string, then: Node[], now: Node[]): HTMLElement {
  const y = (share: number): number => share * HIGH
  const mid = WIDE / 2
  // Many lines are finer, so that they stay lines.
  const fine = Math.min(1, Math.sqrt(60 / Math.max(1, d.strands.length)))
  const lines = d.strands.map((s) => svg('path', {
    class: 'strand', 'stroke-width': short(fine * (0.5 + 2.3 * s.weight * s.weight)),
    d: `M${COLUMN} ${short(y(s.from))}C${mid} ${short(y(s.from))} ${mid} ${short(y(s.to))} ${WIDE - COLUMN} ${short(y(s.to))}`,
  }))
  const image = svg('svg', { viewBox: `0 0 ${WIDE} ${HIGH}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' },
    svg('g', { class: 'strands' }, ...lines),
    // Those who left nobody: an outline, no filling.
    svg('rect', { class: 'column gone', x: 0, y: 0, width: COLUMN, height: y(d.left) }),
    svg('rect', { class: 'column', x: 0, y: 0, width: COLUMN, height: Math.max(0.25, y(d.remain)) }),
    svg('rect', { class: 'column', x: WIDE - COLUMN, y: 0, width: COLUMN, height: y(d.right) }))
  return make('figure', { class: 'remain' },
    make('div', { class: 'remain-then' }, ...then),
    make('div', { class: 'remain-box', role: 'img', 'aria-label': label }, image),
    make('div', { class: 'remain-now' }, ...now))
}
