/**
 * Two bars that must both be passed: speed upwards on a logarithmic scale, steering across with zero in
 * the middle. The corner beyond both bars is an empty outline until something is in it. Every spot is a
 * button; the chart is one stop for the Tab key and the arrow keys go from spot to spot.
 */
import { make } from '../hud/dom'
import { linear, logarithmic, roundTicks } from './scale'
import { pathOfPoints, short, svg } from './svg'

export interface Spot {
  x: number
  y: number
  /** `world` 10 px, `past` and `repeat` smaller, `diamond` and `triangle` for tests apart. */
  shape: 'world' | 'past' | 'repeat' | 'small' | 'triangle' | 'diamond'
  hollow: boolean
  /** The accessible name, with both values. */
  name: string
  /** Written beside the spot. */
  label?: string
}

export interface QuadrantOptions {
  title: string
  /** Rem; the chart is square and never wider than its place. */
  side: number
  /** From minus this to plus this. */
  reach: number
  low: number
  top: number
  xBar: number
  yBar: number
  names: { x: string; y: string; left: string; right: string }
  /** What it means to be on this side of the bars. */
  notes?: { fast: string; steady: string }
  /** `taken`: a spot lies in it. `filled`: a world passed. */
  corner: { text: string; taken: boolean; filled: boolean }
  spots: Spot[]
  /** Joined in this order: the history of one world. */
  history?: number[]
  /** The spot that is described beside the chart. */
  chosen: number | null
  choose: (index: number) => void
  xFormat: (v: number) => string
}

export interface Quadrant {
  root: HTMLElement
  choose(index: number): void
  stop(): void
}

const yText = (v: number): string => v.toLocaleString('en', { maximumSignificantDigits: 3 })

export function quadrant(o: QuadrantOptions): Quadrant {
  const box = make('div', { class: 'quadrant', role: 'group', 'aria-label': `${o.title} Arrow keys go from test to test.` })
  box.style.maxWidth = `${o.side}rem`
  let chosen = o.chosen
  // From left to right, which is what the arrow keys mean.
  const order = o.spots.map((_, i) => i).sort((a, b) => o.spots[a].x - o.spots[b].x || o.spots[a].y - o.spots[b].y)
  const buttons = o.spots.map((s, i) => {
    const b = make('button', { type: 'button', class: 'spot', 'aria-label': s.name })
    b.addEventListener('focus', () => choose(i))
    b.addEventListener('click', () => choose(i))
    return b
  })
  const places: [number, number][] = []
  let ring: SVGElement | null = null

  const choose = (i: number): void => {
    const other = i !== chosen
    chosen = i
    mark()
    if (other) o.choose(i)
  }
  const mark = (): void => {
    buttons.forEach((b, i) => {
      b.tabIndex = i === (chosen ?? order[0]) ? 0 : -1
      if (i === chosen) b.setAttribute('aria-current', 'true')
      else b.removeAttribute('aria-current')
    })
    const at = chosen === null ? undefined : places[chosen]
    ring?.setAttribute('visibility', at ? 'visible' : 'hidden')
    if (at) {
      ring?.setAttribute('cx', short(at[0]))
      ring?.setAttribute('cy', short(at[1]))
    }
  }

  const draw = (): void => {
    const size = box.clientWidth
    if (size === 0) return
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize)
    const small = 0.85 * rem
    const left = 3.1 * rem
    const right = size - 0.4 * rem
    const top = 1.7 * rem
    // The three names under the axis stand beside each other only where there is room for them.
    const roomy = o.names.left === '' || right - left > 21.5 * rem
    const bottom = size - (roomy ? 2.9 : 4) * rem
    const X = linear(-o.reach, o.reach, left, right)
    const Y = logarithmic(o.low, o.top, bottom, top)
    const held = (v: number): number => Math.min(Math.max(v, o.low), o.top)
    const xs = roundTicks(-o.reach, o.reach, 4)
    const decades = Y.ticks.filter((v) => Math.abs(Y(v) - Y(o.yBar)) > 1.1 * small)
    const text = (x: number, y: number, words: string, more: Record<string, string> = {}): SVGElement => svg('text', { x, y, ...more }, words)
    const [bx, by] = [X(o.xBar), Y(o.yBar)]
    // As soon as somebody is beyond both bars the corner begins at the bars, so that it holds them all.
    const gap = o.corner.taken ? 0 : 0.45 * rem
    const corner = { x: bx + gap, y: top, width: right - bx - gap, height: by - gap - top }

    const axes = svg('g', { class: 'axes' },
      svg('rect', { class: 'floor', x: left, y: top, width: right - left, height: bottom - top }),
      ...decades.map((v) => svg('line', { x1: left, x2: right, y1: Y(v), y2: Y(v) })),
      ...decades.map((v) => text(left - 0.5 * rem, Y(v), yText(v), { dy: v === o.low ? '-1em' : '0.35em', 'text-anchor': 'end' })),
      // Anything lower sits on this edge.
      text(left - 0.5 * rem, bottom, 'or less', { dy: '0.1em', 'text-anchor': 'end' }),
      ...xs.map((v) => svg('line', { class: 'mark', x1: X(v), x2: X(v), y1: bottom, y2: bottom + 0.35 * rem })),
      ...xs.map((v) => text(X(v), bottom + 1.25 * rem, o.xFormat(v), { 'text-anchor': v === o.reach ? 'end' : 'middle', ...(v === o.xBar ? { class: 'bar-value' } : {}) })),
      text(0, 0.85 * rem, o.names.y),
      text(left, size - 0.35 * rem, o.names.left), text(bx, size - (roomy ? 0.35 : 1.5) * rem, o.names.x, { 'text-anchor': 'middle', class: 'axis-main' }),
      text(right, size - 0.35 * rem, o.names.right, { 'text-anchor': 'end' }))
    const bars = svg('g', { class: 'bars' },
      svg('line', { x1: left, x2: right, y1: by, y2: by }), svg('line', { x1: bx, x2: bx, y1: top, y2: bottom }),
      text(left - 0.5 * rem, by, yText(o.yBar), { class: 'bar-value', dy: '0.35em', 'text-anchor': 'end' }))
    const beyond = svg('g', { class: `corner${o.corner.filled ? ' filled' : ''}` },
      svg('rect', { ...corner, rx: 3 }),
      ...(o.corner.text === '' ? [] : [o.corner.taken ? text(right, 0.85 * rem, o.corner.text, { 'text-anchor': 'end' })
        : text(corner.x + corner.width / 2, corner.y + corner.height / 2, o.corner.text, { 'text-anchor': 'middle', dy: '0.35em', style: `font-size: ${short(Math.min(1.1 * rem, corner.width / (0.52 * o.corner.text.length)))}px` })]))
    const notes = o.notes ? svg('g', { class: 'notes' },
      text(left + 0.6 * rem, by - 0.6 * rem, o.notes.fast), text(right - 0.6 * rem, by + 1.3 * rem, o.notes.steady, { 'text-anchor': 'end' })) : null

    places.length = 0
    for (const s of o.spots) places.push([X(Math.min(o.reach, Math.max(-o.reach, s.x))), Y(held(s.y))])
    const line = svg('path', { class: 'history', d: pathOfPoints((o.history ?? []).map((i) => places[i])) })
    const dots = o.spots.map((s, i) => shapeOf(s, ...places[i]))
    // Above its spot, and never across the upright bar.
    const labels = o.spots.flatMap((s, i) => {
      if (!s.label) return []
      const [x, y] = places[i]
      const half = 0.24 * rem * s.label.length + 4
      const [from, to] = x < bx ? [left, bx] : [bx, right]
      const at = Math.min(Math.max(x, from + half), to - half)
      return [text(at, y + (y - top < 1.9 * rem ? 1.7 : -0.95) * rem, s.label, { class: 'spot-label', 'text-anchor': 'middle' })]
    })
    ring = svg('circle', { class: 'ring', r: 10, visibility: 'hidden' })
    box.style.height = `${size}px`
    box.querySelector('svg')?.remove()
    box.prepend(svg('svg', { width: size, height: size, viewBox: `0 0 ${short(size)} ${short(size)}`, 'aria-hidden': 'true' },
      axes, beyond, bars, line, ...(notes ? [notes] : []), ...dots, ring, ...labels))
    buttons.forEach((b, i) => { b.style.transform = `translate(${short(places[i][0])}px, ${short(places[i][1])}px) translate(-50%, -50%)` })
    mark()
  }

  box.append(...order.map((i) => buttons[i]))
  box.addEventListener('keydown', (e) => {
    const by = e.key === 'ArrowRight' || e.key === 'ArrowUp' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? -1 : 0
    if (by === 0 || order.length === 0) return
    const at = order.indexOf(buttons.indexOf(document.activeElement as HTMLButtonElement))
    buttons[order[Math.min(order.length - 1, Math.max(0, at + by))]].focus()
    e.preventDefault()
  })
  // Spots may lie on each other, so the nearest one is meant, not the one on top.
  const nearest = (e: PointerEvent | MouseEvent): number | null => {
    const r = box.getBoundingClientRect()
    let best: number | null = null
    let least = 28
    places.forEach(([x, y], i) => {
      const d = Math.hypot(x - (e.clientX - r.left), y - (e.clientY - r.top))
      if (d < least) [best, least] = [i, d]
    })
    return best
  }
  box.addEventListener('pointermove', (e) => {
    const i = nearest(e)
    box.classList.toggle('near', i !== null)
    if (i !== null) choose(i)
  })
  const sized = new ResizeObserver(draw)
  sized.observe(box)
  return { root: box, choose, stop: () => sized.disconnect() }
}

/** The mark of a spot, also for the key beside the chart. */
export function shapeOf(s: Pick<Spot, 'shape' | 'hollow'>, x: number, y: number): SVGElement {
  const kind = `spot-mark is-${s.shape}${s.hollow ? ' hollow' : ''}`
  if (s.shape === 'triangle') return svg('path', { class: kind, d: `M${short(x)} ${short(y - 5.5)}l5.2 9.4h-10.4Z` })
  if (s.shape === 'diamond') return svg('path', { class: kind, d: `M${short(x)} ${short(y - 5.8)}l5.8 5.8l-5.8 5.8l-5.8 -5.8Z` })
  return svg('circle', { class: kind, cx: x, cy: y, r: { world: 5, past: 2.75, repeat: 3.5, small: 4 }[s.shape] })
}

export const keyOf = (s: Pick<Spot, 'shape' | 'hollow'>, name: string): HTMLElement =>
  make('li', {}, svg('svg', { width: 18, height: 18, viewBox: '0 0 18 18', 'aria-hidden': 'true' }, shapeOf(s, 9, 9)), name)
