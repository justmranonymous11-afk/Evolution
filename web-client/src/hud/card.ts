/** Card beside a body: streamed state at once, the server's record when it answers, and its end when it has one. */
import { formatLength } from '../camera/scale'
import { type Creature, TISSUE_COUNT, TISSUES } from '../model/types'
import { ask, type Fate, NotFound, type OrganismDetail, organism } from '../net/api'
import { cssColor, TISSUE_COLORS } from '../render/palette'
import { pigmentReflectance } from '../render/spectrum'
import { fateLines } from '../sheets/fate'
import { figure } from '../sheets/figure'
import type { SheetName } from '../sheets/host'
import { sheets } from '../sheets/index'
import { replaced } from '../sheets/words'
import { bodyDiagram, bodyLength } from './diagram'
import { alike, button, count, make, Readings, setText } from './dom'

/** How often the record is asked for again while the card is open. */
const RENEW_MS = 10_000
/** A frame this much newer than the answer that it is not awake shows that it woke up again, ticks. */
export const WOKE_TICKS = 32
/** Slower than this, up or down, is not worth a sentence, mm/s. */
const LEVEL_MM_S = 1

const percent = (v: number): string => `${Math.round(100 * v)}%`
const speed = (mmS: number): string => `${Number(mmS.toPrecision(2)).toLocaleString('en')} mm/s`

export interface CardPlace {
  depthM: number
  aboveBedM: number
  /** Streamed change of height, mm a second of its own time; null while there are too few frames. */
  risesMmS: number | null
  tick: number
}

export interface CardHost {
  close(): void
  open(sheet: SheetName, id: number): void
}

/** What the record says about its motion. Both speeds are level, so sinking is a sentence of its own. */
export function motionWords(d: OrganismDetail | null, risesMmS: number | null): string[] {
  const out: string[] = []
  if (d?.own_speed_mm_s !== undefined && d.drift_speed_mm_s !== undefined) {
    out.push(d.own_speed_mm_s > 0 ? `While pushing, it moves ${speed(d.own_speed_mm_s)} against the water.` : 'It is not pushing.')
    out.push(d.holds_bed ? 'It holds on to the bed.' : `The water carries it at ${speed(d.drift_speed_mm_s)}.`)
  }
  if (risesMmS !== null && Math.abs(risesMmS) >= LEVEL_MM_S && !d?.holds_bed) {
    out.push(`It ${risesMmS < 0 ? 'sinks' : 'rises'} at ${speed(Math.abs(risesMmS))}.`)
  }
  return out
}

export class OrganismCard {
  private readonly root: HTMLElement
  private readonly host: CardHost
  private live: Readings | null = null
  private record: Readings | null = null
  private since: HTMLElement | null = null
  private motion: HTMLElement | null = null
  private status: HTMLElement | null = null
  private acts: HTMLElement | null = null
  private request = 0
  private waiting = false
  private shown: bigint | null = null
  private parts = 0
  /** The button that had the focus when the card was written anew. */
  private held: Element | null = null
  /** What the card says about its level motion now. */
  private moved = ''
  private last: OrganismDetail | null = null
  private fate: Fate | null = null
  /** Why there is no fate, when the server says so. */
  private why = ''
  private world = 0
  private place: CardPlace | null = null
  /** Settles once the server's record is on the card or known to be unavailable. */
  loaded: Promise<void> = Promise.resolve()
  private settle: () => void = () => {}
  /** The record is asked for only once the body is seen in a live frame, and then again and again. */
  private askedAt: number | null = null
  /** The server has said that it is not awake. The card stays and says what became of it. */
  gone = false
  /** The newest tick known when the server said so. */
  private goneTick = 0

  constructor(root: HTMLElement, host: CardHost) {
    this.root = root
    this.host = host
  }

  show(world: number, c: Creature, starK: number, tick: number | null): void {
    if (this.shown === c.id && this.parts === c.parents.length) return
    const fresh = this.shown !== c.id
    this.shown = c.id
    this.parts = c.parents.length
    const id = Number(c.id)
    const pigment = cssColor(pigmentReflectance(c.pigmentNm, starK))
    const drawing = make('figure')
    drawing.innerHTML = bodyDiagram(c, pigment, 276, 118)
    const swatch = make('span', { class: 'swatch' })
    swatch.style.background = pigment
    const live = make('dl', { class: 'readings' })
    const record = make('dl', { class: 'readings' })
    this.live = new Readings(live)
    this.record = new Readings(record)
    this.since = make('p', { class: 'since' })
    this.motion = make('p', { class: 'motion' })
    this.status = make('div', { class: 'status', role: 'status' })
    this.acts = make('div', { class: 'card-acts' })
    const act = (name: SheetName, text: string, key: string | null): void => {
      if (sheets[name]) this.acts?.append(button(text, () => this.host.open(name, id), key ? { 'aria-keyshortcuts': key } : {}))
    }
    act('line', 'Follow its line back', 'L')
    act('signals', 'What reaches it', null)
    act('keep', 'Keep', 'K')
    // A body that grows gets a new card. Whoever is on one of its buttons stays on it.
    if (this.root.contains(document.activeElement)) this.held = document.activeElement
    this.root.replaceChildren(
      make('div', { class: 'title' }, make('h2', {}, `Organism ${count(id)}`), button('Close', this.host.close, { class: 'plain' })),
      drawing, tissueBar(c, pigment, tick), this.since, this.motion, this.status,
      live, record,
      make('p', { class: 'pigment' }, swatch, 'Pigment absorbs around ', figure('organism_pigment', `${c.pigmentNm} nm`, tick, { about: { id } })),
      this.acts,
    )
    this.root.hidden = false
    if (!fresh) {
      if (this.last) this.fill(this.last)
      this.tell()
      return
    }
    this.world = world
    this.last = null
    this.fate = null
    this.gone = false
    this.askedAt = null
    this.request++
    this.waiting = false
    this.settle()
    this.loaded = new Promise((resolve) => { this.settle = resolve })
    this.status.textContent = 'Waiting for the next frame'
  }

  hide(): void {
    this.request++
    this.waiting = false
    this.settle()
    this.shown = null
    this.last = null
    this.root.hidden = true
  }

  /** Values that change while the body is followed. */
  update(c: Creature, place: CardPlace): void {
    if (!this.live || this.shown === null) return
    if (this.gone && place.tick > this.goneTick + WOKE_TICKS) this.woke()
    const now = performance.now()
    if (!this.gone && (this.askedAt === null || (now - this.askedAt > RENEW_MS && !this.waiting))) void this.renew(now)
    const { tick } = place
    const id = Number(this.shown)
    this.place = place
    this.live.set('Length', formatLength(bodyLength(c.nodes)), { key: 'organism_length', tick, id })
    this.live.set('Parts', String(c.parents.length), { key: 'organism_nodes', tick, id })
    this.live.set('Energy', percent(c.energy), { key: 'organism_energy', tick, id })
    this.live.set('Gut fill', percent(c.gutFill), { key: 'organism_gut_fill', tick, id })
    this.live.set('Depth', place.depthM > 0 ? formatLength(place.depthM, 3) : 'above water', { key: 'organism_depth', tick, id })
    const h = place.aboveBedM
    // The stream lets a body reach a little into the bed; say so rather than hide it.
    this.live.set('Lowest point', h < -5e-4 ? `${formatLength(-h, 2)} into the bed` : h < 5e-4 ? 'on the bed' : `${formatLength(h, 2)} above the bed`,
      { key: 'organism_lowest_point', tick, id })
    this.move()
    if (this.held) alike(this.held, this.root)?.focus({ preventScroll: true })
    this.held = null
  }

  /** The body is missing from the live frames: ask the server what became of it. One that is not dead may wake. */
  missing(): void {
    if (this.shown === null || this.waiting || this.fate?.state === 'dead') return
    const now = performance.now()
    if (this.askedAt === null || now - this.askedAt > (this.gone ? RENEW_MS : 1000)) void this.renew(now)
  }

  private woke(): void {
    this.gone = false
    this.fate = null
    this.askedAt = null
    this.root.classList.remove('gone')
  }

  /** Where the server last had it, for a picture that has lost sight of it. */
  get lastCell(): number | null {
    return this.last?.cell ?? null
  }

  private async renew(now: number): Promise<void> {
    this.askedAt = now
    await this.fetch(this.world, this.shown as bigint)
    this.settle()
  }

  private async fetch(world: number, id: bigint): Promise<void> {
    const ticket = ++this.request
    if (!this.last && !this.gone && this.status) this.status.textContent = 'Waiting for the server record'
    this.waiting = true
    try {
      const d = await organism(world, id)
      if (ticket !== this.request) return
      this.last = d
      if (this.gone) this.woke()
      this.fill(d)
    } catch (e) {
      if (ticket !== this.request) return
      if (e instanceof NotFound) await this.end(world, id, ticket)
      else if (this.status && !this.gone) {
        this.status.textContent = `The server did not return its record.${this.kept}`
      }
    } finally {
      if (ticket === this.request) this.waiting = false
    }
  }

  private get kept(): string {
    return this.last ? ` Last record from tick ${count(this.last.tick)}.` : ''
  }

  private async end(world: number, id: bigint, ticket: number): Promise<void> {
    const r = await ask('GET /api/fate/{world}/{id}', { world, id: Number(id) })
    if (ticket !== this.request) return
    if (r.ok && r.value.state === 'awake') return
    const fate = r.ok ? r.value : null
    this.why = !r.ok && r.refusal?.text_key === 'record_offline' ? ` ${r.refusal.text}` : ''
    // A question that was lost does not take back what is known already.
    if (this.gone && (fate === null || JSON.stringify(fate) === JSON.stringify(this.fate))) return
    this.goneTick = Math.max(this.place?.tick ?? 0, fate?.tick ?? 0)
    this.gone = true
    this.fate = fate
    this.tell()
  }

  /** Say what became of it, in place of how it moves. Without a record only that it is not awake. */
  private tell(): void {
    if (!this.gone || !this.status || !this.motion) return
    this.motion.replaceChildren()
    this.moved = ''
    this.root.classList.add('gone')
    this.status.replaceChildren(...(this.fate ? fateLines(this.fate) : [`It is not awake any more.${this.why}${this.kept}`]))
  }

  /** The record changes every few seconds and the height all the time, so only the last sentence is written that often. */
  private move(): void {
    const { motion, last: d } = this
    if (!motion || this.gone) return
    const [level, up] = [motionWords(d, null).join(' '), motionWords(d, this.place?.risesMmS ?? null).slice(motionWords(d, null).length).join(' ')]
    if (level !== this.moved || !motion.firstChild) {
      this.moved = level
      const about = { about: { id: Number(this.shown) } }
      const held = document.activeElement instanceof HTMLElement && motion.contains(document.activeElement) ? document.activeElement.dataset.figure : null
      motion.replaceChildren(...(d?.own_speed_mm_s === undefined || d.drift_speed_mm_s === undefined ? [] : replaced(level, [
        [speed(d.own_speed_mm_s), figure('organism_own_speed', speed(d.own_speed_mm_s), d.tick, about)],
        [speed(d.drift_speed_mm_s), figure('organism_drift_speed', speed(d.drift_speed_mm_s), d.tick, about)],
      ])), make('span'))
      if (held) motion.querySelector<HTMLElement>(`[data-figure="${held}"]`)?.focus({ preventScroll: true })
    }
    setText(motion.lastElementChild as Element, up === '' || level === '' ? up : ` ${up}`)
    motion.hidden = level === '' && up === ''
  }

  private fill(d: OrganismDetail): void {
    if (!this.record || !this.status || !this.since) return
    this.root.classList.remove('gone')
    const r = this.record
    if (d.birth_tick !== undefined && !this.since.firstChild) {
      this.since.append('Alive since tick ', figure('organism_birth_tick', count(d.birth_tick), d.birth_tick, { about: { id: d.id } }))
    }
    r.set('Generation', count(d.generation), { key: 'organism_generation', tick: d.tick, id: d.id })
    r.set('Parents', parents(d), { key: 'organism_parents', tick: d.tick, id: d.id })
    r.set('Body carbon', `${count(d.biomass)} \u00b5mol`, { key: 'organism_biomass', tick: d.tick, id: d.id })
    const [, mirror, rotational, branching] = d.phenotype
    r.set('Mirror symmetry', percent(mirror), { key: 'organism_mirror_symmetry', tick: d.tick, id: d.id })
    r.set('Rotational symmetry', percent(rotational), { key: 'organism_rotational_symmetry', tick: d.tick, id: d.id })
    r.set('Side branches per part', branching.toFixed(2), { key: 'organism_side_branches', tick: d.tick, id: d.id })
    if (d.patho) {
      const hits = d.patho.infections.filter((i) => i !== null).length
      r.set('Infections', hits === 0 ? 'none' : String(hits), { key: 'organism_viral_load', tick: d.tick, id: d.id })
    }
    this.status.textContent = `Server record at tick ${count(d.tick)}`
    this.move()
  }
}

function parents(d: OrganismDetail): string {
  const list = [d.parent, d.second_parent].filter((p): p is number => typeof p === 'number' && p > 0)
  return list.length > 0 ? list.map(count).join(' \u00d7 ') : 'none recorded'
}

/** Mean tissue make-up over the body, from the streamed shares of its parts. */
function tissueBar(c: Creature, pigment: string, tick: number | null): HTMLElement {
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
  const bar = make('div', { class: 'tissue-bar', 'aria-hidden': 'true' })
  const legend = make('ul', { class: 'tissue-key' })
  for (const p of parts) {
    const s = make('span')
    s.style.background = p.color
    s.style.flexGrow = String(p.share)
    bar.append(s)
    const dot = make('span', { class: 'swatch' })
    dot.style.background = p.color
    legend.append(make('li', {}, dot, p.name, figure('organism_tissue', percent(p.share), tick, { label: `Tissue: ${p.name}`, about: { id: Number(c.id) } })))
  }
  return make('div', { class: 'tissue' }, bar, legend)
}
