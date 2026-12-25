/**
 * A chart in SVG: axes, lines, bands, dots and fixed bars, drawn anew for every width so that text
 * keeps its size. Moving the pointer or the arrow keys reads out one place at a time.
 */
import { make } from '../hud/dom'
import { linear, logarithmic, type Scale } from './scale'
import { pathOfPoints, short, svg } from './svg'
import { type Table, type WithTable, withTable } from './table'

export interface Axis {
  /** With the unit: "Speed, multiples of drift". */
  label: string
  low: number
  high: number
  log?: boolean
  format?: (value: number) => string
  ticks?: number[]
}

export type Point = [x: number, y: number | null]

export type Mark =
  | { kind: 'line'; name: string; points: Point[]; ink?: Ink; dashed?: boolean }
  /** Between two curves with the same places. */
  | { kind: 'band'; name: string; points: [x: number, low: number, high: number][] }
  /** `hollow`: known with a reservation that the readout names. */
  | { kind: 'dots'; name: string; points: { x: number; y: number; hollow?: boolean; words: string[] }[]; ink?: Ink }
  /** A bar that does not move: a goal, or an event at a tick. */
  | { kind: 'rule'; name: string; axis: 'x' | 'y'; at: number }

/** `plain` for the measured, `accent` for a second measured thing, `person` for what people did. */
export type Ink = 'plain' | 'accent' | 'person'

export interface PlotOptions {
  /** The accessible name: what the chart shows, in one sentence. */
  title: string
  x: Axis
  y: Axis
  marks: Mark[]
  /** Height divided by width, or a height in rem. */
  shape: { ratio: number } | { rem: number }
  table: () => Table
  bar?: HTMLElement
}

const plain = (v: number): string => v.toLocaleString('en', { maximumFractionDigits: 6 })

const scaleOf = (a: Axis, from: number, to: number, wanted: number): Scale =>
  a.log ? logarithmic(a.low, a.high, from, to) : linear(a.low, a.high, from, to, wanted)

/** Places along x at which there is something to read. */
export function readable(marks: Mark[]): number[] {
  const all = marks.flatMap((m) => m.kind === 'line' ? m.points.filter((p) => p[1] !== null).map((p) => p[0]) : m.kind === 'band' ? m.points.map((p) => p[0]) : [])
  return [...new Set(all)].sort((a, b) => a - b)
}

/** What stands at one place, one text for each curve. */
export function readAt(o: Pick<PlotOptions, 'x' | 'y' | 'marks'>, x: number): string[] {
  const fx = o.x.format ?? plain
  const fy = o.y.format ?? plain
  const out = [fx(x)]
  for (const m of o.marks) {
    if (m.kind === 'line') {
      const p = m.points.find((q) => q[0] === x)
      if (p && p[1] !== null) out.push(`${m.name}: ${fy(p[1])}`)
    } else if (m.kind === 'band') {
      const p = m.points.find((q) => q[0] === x)
      if (p) out.push(`${m.name}: ${fy(p[1])} to ${fy(p[2])}`)
    }
  }
  return out
}

/** Which mark is which, once there is more than one. The sample has the mark's own shape, not only its colour. */
function legend(marks: Mark[]): HTMLElement | null {
  const named = marks.filter((m) => m.kind !== 'rule')
  if (named.length < 2) return null
  return make('ul', { class: 'legend' }, ...named.map((m) => {
    const sample = m.kind === 'band'
      ? svg('g', { class: 'band' }, svg('path', { class: 'wash', d: 'M1 2H27V12H1Z' }), svg('path', { d: 'M1 2H27M1 12H27' }))
      : m.kind === 'line'
        ? svg('path', { class: `line ink-${m.ink ?? 'plain'}${m.dashed ? ' dashed' : ''}`, d: 'M1 7H27' })
        : svg('g', { class: `dots ink-${m.ink ?? 'plain'}` }, svg('circle', { cx: 14, cy: 7, r: 5 }))
    return make('li', {}, svg('svg', { width: 28, height: 14, viewBox: '0 0 28 14', 'aria-hidden': 'true' }, sample), m.name)
  }))
}

export interface Plot extends WithTable {
  update(change: Partial<Pick<PlotOptions, 'x' | 'y' | 'marks' | 'title'>>): void
  stop(): void
}

export function plot(options: PlotOptions): Plot {
  const o = { ...options }
  const box = make('div', { class: 'plot', tabindex: '0', role: 'img', 'aria-label': o.title })
  const readout = make('p', { class: 'readout', role: 'status' })
  const names = make('div')
  const figure = make('figure', {}, names, box, readout)
  const explain = (): void => {
    const all = legend(o.marks)
    names.replaceChildren(...(all ? [all] : []))
  }
  explain()
  let place: ((x: number, y: number) => void) | null = null
  let step: ((by: number) => void) | null = null
  let clear: () => void = () => {}

  const draw = (): void => {
    const width = box.clientWidth
    if (width === 0) return
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize)
    const height = 'rem' in o.shape ? o.shape.rem * rem : o.shape.ratio * width
    const small = 0.85 * rem
    const fy = o.y.format ?? plain
    const fx = o.x.format ?? plain
    const ys = o.y.ticks ?? scaleOf(o.y, 0, 1, Math.max(2, Math.round(height / (3.4 * rem)))).ticks
    const left = Math.max(...ys.map((v) => fy(v).length), 1) * small * 0.6 + 0.8 * rem
    const top = 1.9 * rem
    const right = width - 0.6 * rem
    const bottom = height - 3.1 * rem
    const X = scaleOf(o.x, left, right, Math.max(2, Math.round((right - left) / (6 * rem))))
    const Y = scaleOf(o.y, bottom, top, 5)
    const xs = o.x.ticks ?? X.ticks
    const at = (p: Point): [number, number] | null => p[1] === null ? null : [X(p[0]), Y(p[1])]

    const axes = svg('g', { class: 'axes' },
      ...ys.map((v) => svg('line', { x1: left, x2: right, y1: Y(v), y2: Y(v) })),
      ...ys.map((v) => svg('text', { x: left - 0.5 * rem, y: Y(v), dy: '0.35em', 'text-anchor': 'end' }, fy(v))),
      ...xs.map((v) => svg('line', { x1: X(v), x2: X(v), y1: bottom, y2: bottom + 0.35 * rem })),
      ...xs.map((v) => svg('text', { x: X(v), y: bottom + 1.3 * rem, 'text-anchor': 'middle' }, fx(v))),
      svg('text', { class: 'axis-name', x: left, y: 0.9 * rem }, o.y.label),
      svg('text', { class: 'axis-name', x: right, y: height - 0.4 * rem, 'text-anchor': 'end' }, o.x.label))

    const drawn = o.marks.map((m): SVGElement => {
      if (m.kind === 'band') {
        const over = m.points.map((p): [number, number] => [X(p[0]), Y(p[2])])
        const under = m.points.map((p): [number, number] => [X(p[0]), Y(p[1])]).reverse()
        return svg('g', { class: 'band' }, svg('path', { class: 'wash', d: `${pathOfPoints([...over, ...under])}Z` }),
          svg('path', { d: pathOfPoints(over) }), svg('path', { d: pathOfPoints(under) }))
      }
      if (m.kind === 'line') {
        return svg('path', { class: `line ink-${m.ink ?? 'plain'}${m.dashed ? ' dashed' : ''}`, d: pathOfPoints(m.points.map(at)) })
      }
      if (m.kind === 'rule') {
        const flat = m.axis === 'y'
        return svg('g', { class: 'rule' }, svg('line', flat
          ? { x1: left, x2: right, y1: Y(m.at), y2: Y(m.at) }
          : { x1: X(m.at), x2: X(m.at), y1: top, y2: bottom }),
          svg('text', flat ? { x: right, y: Y(m.at) - 0.35 * rem, 'text-anchor': 'end' } : { x: X(m.at) + 0.35 * rem, y: top + 0.8 * rem }, m.name))
      }
      return svg('g', { class: `dots ink-${m.ink ?? 'plain'}` }, ...m.points.map((p) =>
        svg('circle', { cx: X(p.x), cy: Y(p.y), r: 5, ...(p.hollow ? { class: 'hollow' } : {}) })))
    })
    const cross = svg('line', { class: 'cross', y1: top, y2: bottom, visibility: 'hidden' })
    const ring = svg('circle', { class: 'ring', r: 9, visibility: 'hidden' })
    box.replaceChildren(svg('svg', { width, height, viewBox: `0 0 ${short(width)} ${short(height)}`, 'aria-hidden': 'true' },
      axes, ...drawn, cross, ring))

    // Curves are read along x; single dots by whichever is nearest.
    const spots = o.marks.flatMap((m) => m.kind === 'dots' ? m.points.map((p) => ({ ...p, px: X(p.x), py: Y(p.y) })) : [])
      .sort((a, b) => a.px - b.px)
    const along = spots.length > 0 ? [] : readable(o.marks)
    let index = -1
    const show = (i: number): void => {
      index = i
      if (spots.length > 0) {
        const s = spots[i]
        ring.setAttribute('cx', short(s.px))
        ring.setAttribute('cy', short(s.py))
        ring.setAttribute('visibility', 'visible')
        readout.textContent = s.words.join(' \u00b7 ')
      } else {
        cross.setAttribute('x1', short(X(along[i])))
        cross.setAttribute('x2', short(X(along[i])))
        cross.setAttribute('visibility', 'visible')
        readout.textContent = readAt(o, along[i]).join(' \u00b7 ')
      }
    }
    const count = spots.length || along.length
    clear = () => {
      index = -1
      ring.setAttribute('visibility', 'hidden')
      cross.setAttribute('visibility', 'hidden')
      readout.textContent = ''
    }
    place = count === 0 ? null : (x, y) => {
      let best = 0
      let least = Infinity
      for (let i = 0; i < count; i++) {
        const d = spots.length > 0 ? Math.hypot(spots[i].px - x, spots[i].py - y) : Math.abs(X(along[i]) - x)
        if (d < least) [best, least] = [i, d]
      }
      if (best !== index) show(best)
    }
    step = count === 0 ? null : (by) => show(index < 0 ? (by > 0 ? 0 : count - 1) : Math.min(count - 1, Math.max(0, index + by)))
  }

  box.addEventListener('pointermove', (e) => {
    const r = box.getBoundingClientRect()
    place?.(e.clientX - r.left, e.clientY - r.top)
  })
  box.addEventListener('pointerleave', () => { if (document.activeElement !== box) clear() })
  box.addEventListener('blur', () => clear())
  box.addEventListener('keydown', (e) => {
    const by = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
    if (by === 0 || !step) return
    step(by)
    e.preventDefault()
  })
  const sized = new ResizeObserver(draw)
  sized.observe(box)
  const pair = withTable(figure, o.table, o.bar)
  return {
    root: pair.root,
    changed: pair.changed,
    get on() { return pair.on },
    update(change) {
      Object.assign(o, change)
      box.setAttribute('aria-label', o.title)
      explain()
      draw()
      pair.changed()
    },
    stop: () => sized.disconnect(),
  }
}
