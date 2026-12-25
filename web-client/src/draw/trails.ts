/** Ways of a body, drawn from their common start at one scale in both directions, with a scale bar. */
import { formatLength, scaleBar } from '../camera/scale'
import { make } from '../hud/dom'
import { pathOfPoints, svg } from './svg'

export interface Trail {
  /** `own`: solid and white. `water`: dashed. `shuffled`: solid and blue. */
  kind: 'own' | 'water' | 'shuffled'
  points: [number, number][]
}

export interface TrailsOptions {
  /** Above the drawing: "From above". */
  title: string
  /** The accessible name, with the numbers. */
  label: string
  trails: Trail[]
  /** Something that stands still, such as food. */
  marks?: { at: [number, number]; name: string }[]
  /** Fix these to give two drawings one scale. */
  frame?: Frame
  round?: boolean
}

export interface Frame {
  x: number
  y: number
  /** Half of what the drawing is across, in millimetres. */
  half: number
}

/** The smallest square with some room around it that holds all points; never smaller than 2 mm. */
export function frameOf(points: [number, number][]): Frame {
  const xs = points.map((p) => p[0])
  const ys = points.map((p) => p[1])
  const [l, r, b, t] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  return { x: (l + r) / 2, y: (b + t) / 2, half: Math.max(1, 0.62 * Math.max(r - l, t - b)) }
}

/** Units across the drawing; strokes keep their width at every size. */
const SIZE = 100

export function trails(o: TrailsOptions): HTMLElement {
  const marks = o.marks ?? []
  const f = o.frame ?? frameOf([...o.trails.flatMap((t) => t.points), ...marks.map((m) => m.at)])
  const X = (x: number): number => SIZE / 2 + ((x - f.x) / f.half) * SIZE / 2
  const Y = (y: number): number => SIZE / 2 - ((y - f.y) / f.half) * SIZE / 2
  const place = (p: [number, number]): [number, number] => [X(p[0]), Y(p[1])]
  const drawn = o.trails.flatMap((t) => {
    const end = place(t.points[t.points.length - 1])
    return [svg('path', { class: `trail is-${t.kind}`, d: pathOfPoints(t.points.map(place)) }),
      svg('path', { class: `trail-end is-${t.kind}`, d: `M${end[0].toFixed(2)} ${end[1].toFixed(2)}h0` })]
  })
  const start = o.trails[0] ? place(o.trails[0].points[0]) : [SIZE / 2, SIZE / 2]
  const image = svg('svg', { viewBox: `0 0 ${SIZE} ${SIZE}`, 'aria-hidden': 'true' },
    ...marks.map((m) => svg('path', { class: 'trail-mark', d: `M${X(m.at[0]).toFixed(2)} ${Y(m.at[1]).toFixed(2)}h0` })),
    ...drawn,
    svg('path', { class: 'trail-start', d: `M${start[0].toFixed(2)} ${start[1].toFixed(2)}h0` }),
    svg('path', { class: 'trail-start-in', d: `M${start[0].toFixed(2)} ${start[1].toFixed(2)}h0` }))
  const bar = scaleBar((2 * f.half) / 1000 / 100, 38)
  const line = make('span', { class: 'bar-line' })
  line.style.width = `${bar.pixels.toFixed(2)}cqw`
  return make('figure', { class: `trails${o.round ? ' round' : ''}` },
    make('figcaption', {}, o.title),
    make('div', { class: 'trails-box', role: 'img', 'aria-label': `${o.title}. ${o.label} The scale bar is ${formatLength(bar.metres, 1)} long.` }, image,
      ...marks.map((m) => {
        const name = make('span', { class: 'trail-name' }, m.name)
        name.style.left = `${X(m.at[0]).toFixed(2)}%`
        name.style.top = `${Y(m.at[1]).toFixed(2)}%`
        return name
      })),
    make('p', { class: 'scale-bar', 'aria-hidden': 'true' }, bar.label, line))
}

/** Which line is which. */
export function trailKey(entries: [Trail['kind'] | 'start', string][]): HTMLElement {
  return make('ul', { class: 'legend trail-key' }, ...entries.map(([kind, name]) => make('li', {},
    svg('svg', { width: 28, height: 14, viewBox: '0 0 28 14', 'aria-hidden': 'true' }, ...(kind === 'start'
      ? [svg('path', { class: 'trail-start', d: 'M14 7h0' }), svg('path', { class: 'trail-start-in', d: 'M14 7h0' })]
      : [svg('path', { class: `trail is-${kind}`, d: 'M1 7H27' })])), name)))
}
