/** Card of the selected organism: streamed state at once, the server's record when it answers. */
import { formatLength } from '../camera/scale'
import { type Creature, TISSUE_COUNT, TISSUES } from '../model/types'
import { NotFound, type OrganismDetail, organism } from '../net/api'
import { cssColor, TISSUE_COLORS } from '../render/palette'
import { pigmentReflectance } from '../render/spectrum'
import { bodyDiagram, bodyLength } from './diagram'
import { count, make, Readings } from './dom'

/** How often the record is asked for again while the card is open. */
const RENEW_MS = 10_000

const percent = (v: number): string => `${Math.round(100 * v)}%`

export interface CardPlace {
  depthM: number
  aboveBedM: number
}

export class OrganismCard {
  private readonly root: HTMLElement
  private readonly onClose: () => void
  private live: Readings | null = null
  private record: Readings | null = null
  private status: HTMLElement | null = null
  private request = 0
  private waiting = false
  private shown: bigint | null = null
  private nodes = 0
  private last: OrganismDetail | null = null
  private world = 0
  /** Settles once the server's record is on the card or known to be unavailable. */
  loaded: Promise<void> = Promise.resolve()
  private settle: () => void = () => {}
  /** The record is asked for only once the organism is seen in a live frame, and then again and again. */
  private askedAt: number | null = null
  /** The server has said that it no longer has this organism, so there is nothing more to ask. */
  private gone = false

  constructor(root: HTMLElement, onClose: () => void) {
    this.root = root
    this.onClose = onClose
  }

  show(world: number, c: Creature, starK: number): void {
    if (this.shown === c.id && this.nodes === c.parents.length) return
    const fresh = this.shown !== c.id
    this.shown = c.id
    this.nodes = c.parents.length
    const pigment = cssColor(pigmentReflectance(c.pigmentNm, starK))
    const close = make('button', { type: 'button', class: 'close', 'aria-label': 'Close card' }, '\u00d7')
    close.addEventListener('click', this.onClose)
    const figure = make('figure')
    figure.innerHTML = bodyDiagram(c, pigment, 276, 118)
    const swatch = make('span', { class: 'swatch' })
    swatch.style.background = pigment
    const live = make('dl', { class: 'readings' })
    const record = make('dl', { class: 'readings' })
    this.live = new Readings(live)
    this.record = new Readings(record)
    this.status = make('p', { class: 'status' })
    this.root.replaceChildren(
      make('div', { class: 'title' }, make('h2', {}, `Organism ${c.id}`), close),
      figure,
      make('p', { class: 'pigment' }, swatch, `Pigment absorbs around ${c.pigmentNm} nm`),
      tissueBar(c, pigment),
      live, record, this.status,
    )
    this.root.hidden = false
    this.live.set('Length', formatLength(bodyLength(c.nodes)))
    this.live.set('Body nodes', String(c.parents.length))
    if (!fresh) {
      if (this.last) this.fill(this.last)
      return
    }
    this.world = world
    this.last = null
    this.askedAt = null
    this.gone = false
    this.request++
    this.settle()
    this.loaded = new Promise((resolve) => { this.settle = resolve })
    this.status.textContent = 'Waiting for the next frame'
  }

  hide(): void {
    this.request++
    this.settle()
    this.shown = null
    this.last = null
    this.root.hidden = true
  }

  /** Values that change while the creature is followed. */
  update(c: Creature | null, place: CardPlace | null): void {
    if (!this.live || this.shown === null) return
    if (!c) {
      if (this.status && !this.last) this.status.textContent = 'No longer in the stream: it died or left this window.'
      this.settle()
      return
    }
    const now = performance.now()
    if (this.askedAt === null || (now - this.askedAt > RENEW_MS && !this.waiting && !this.gone)) {
      this.askedAt = now
      void this.fetch(this.world, c.id).then(this.settle)
    }
    this.live.set('Energy', percent(c.energy))
    this.live.set('Gut fill', percent(c.gutFill))
    if (place) {
      this.live.set('Depth', place.depthM > 0 ? formatLength(place.depthM, 3) : 'above water')
      const h = place.aboveBedM
      // The stream lets a body reach a little into the bed; say so rather than hide it.
      this.live.set('Lowest point', h < -5e-4 ? `${formatLength(-h, 2)} into the bed` : h < 5e-4 ? 'on the bed' : `${formatLength(h, 2)} above the bed`)
    }
  }

  private async fetch(world: number, id: bigint): Promise<void> {
    const ticket = ++this.request
    if (!this.status) return
    if (!this.last) this.status.textContent = 'Waiting for the server record'
    this.waiting = true
    try {
      const d = await organism(world, id)
      if (ticket !== this.request) return
      this.last = d
      this.fill(d)
    } catch (e) {
      if (ticket !== this.request || !this.status) return
      const kept = this.last ? ` Last record from tick ${count(this.last.tick)}.` : ''
      this.gone = e instanceof NotFound
      this.status.textContent = (this.gone ? 'The server no longer has this organism.' : 'The server did not return its record.') + kept
    } finally {
      if (ticket === this.request) this.waiting = false
    }
  }

  private fill(d: OrganismDetail): void {
    if (!this.record || !this.status) return
    const r = this.record
    r.set('Generation', count(d.generation))
    r.set('Parents', parents(d))
    r.set('Body carbon', `${count(d.biomass)} \u00b5mol`)
    const [, mirror, rotational, branching] = d.phenotype
    r.set('Mirror symmetry', percent(mirror))
    r.set('Rotational symmetry', percent(rotational))
    r.set('Side branches per node', branching.toFixed(2))
    if (d.patho) {
      const hits = d.patho.infections.filter((i) => i !== null).length
      r.set('Infections', hits === 0 ? 'none' : String(hits))
    }
    this.status.textContent = `Server record at tick ${count(d.tick)}`
  }
}

function parents(d: OrganismDetail): string {
  const list = [d.parent, d.second_parent].filter((p): p is number => typeof p === 'number' && p > 0)
  return list.length > 0 ? list.join(' \u00d7 ') : 'none recorded'
}

/** Mean tissue make-up over the body, from the streamed node channels. */
function tissueBar(c: Creature, pigment: string): HTMLElement {
  const n = c.parents.length
  const mean = TISSUES.map((_, k) => {
    let s = 0
    for (let i = 0; i < n; i++) s += c.tissue[TISSUE_COUNT * i + k]
    return s / n
  })
  const total = mean.reduce((a, b) => a + b, 0) || 1
  const parts = mean.map((v, k) => ({ share: v / total, name: TISSUES[k], color: k === 0 ? pigment : cssColor(TISSUE_COLORS[k]) }))
    .filter((p) => p.share >= 0.005)
    .sort((a, b) => b.share - a.share)
  const bar = make('div', { class: 'tissue-bar' })
  const legend = make('ul', { class: 'tissue-key' })
  for (const p of parts) {
    const s = make('span')
    s.style.background = p.color
    s.style.flexGrow = String(p.share)
    bar.append(s)
    const dot = make('span', { class: 'swatch' })
    dot.style.background = p.color
    legend.append(make('li', {}, dot, p.name, make('b', {}, percent(p.share))))
  }
  return make('div', { class: 'tissue' }, bar, legend)
}
