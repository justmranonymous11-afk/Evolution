/**
 * The line (plan, section 5): one body, and the unbroken chain of bodies behind it. A held key runs
 * back along the thread; at every stored copy of the world the picture cuts to the one ancestor that
 * stood there. The camera does not move, and nothing is blended between two bodies.
 */
import { commonWidth } from '../draw/body'
import { type Portrait, portrait, scaleBarOf } from '../draw/portrait'
import { short, svg } from '../draw/svg'
import { tableOf } from '../draw/table'
import { make } from '../hud/dom'
import type { Answer } from '../net/contract'
import { marks } from '../net/people'
import { FOR_GOOD, type Got, type Records, records } from '../net/records'
import { figure } from './figure'
import { type CameraLock, CUTS_PER_S, type Host, type Sheet, type SheetName, type Stop, storedLabel, type WorldRef } from './host'
import {
  depthAt, followWords, joined, type Line, noBodies, NOT_IN_COPIES, NOT_LOADED, OFFLINE, partsOf, Run, stepAt, type StopAt, stepsBack, stopsOf, stopWords, storedBodyLabel,
  type Thread, threadOf, tickAt,
} from './line_model'
import { noAnswer, waiting } from './states'
import { n, percent, sentence } from './words'

type Stored = Answer<'GET /api/portrait/{world}/{tick}/{id}'>

const PAGE = 128
/** Pictures fetched ahead of the stop, and requests at a time. */
const AHEAD = 14
const AT_ONCE = 4

/** Rem. The pictures are 96 px at the smallest root size of the plan. */
const PICTURE = 7.4
const THREAD_X = 1.8
const PICTURE_X = 3.6
/** The marker rests this far down the window over the thread. */
const REST = 0.4
/** The larger picture for a page without the planet: rem. */
const STAGE = { wide: 29, high: 12 }

export function lineSheet(has: (sheet: SheetName) => boolean, source: Records = records): Sheet<'line'> {
  return {
    title: 'The line',
    size: 32,
    place: null,
    mount(root, host, { id }): Stop {
      let view: LineView | null = null
      // The world is known a moment after the page opens.
      let key: string | null = null
      const stopWorld = host.world.follow((world) => {
        // Another world after a restart uses the same numbers for other bodies.
        const other = key !== null && world?.key !== undefined && world.key !== null && world.key !== key
        key = world?.key ?? key
        if (!world || (view && !other)) return
        view?.stop()
        root.replaceChildren()
        view = new LineView(root, host, world, id, has, source)
      })
      if (!view) root.append(waiting())
      return () => {
        stopWorld()
        view?.stop()
      }
    },
  }
}

class LineView {
  private readonly root: HTMLElement
  private readonly host: Host
  private readonly world: WorldRef
  private readonly id: number
  private readonly has: (sheet: SheetName) => boolean
  private readonly source: Records
  private readonly gone = new AbortController()
  private readonly stops: Stop[] = []
  private readonly lock: CameraLock | null

  private readonly stage = make('figure', { class: 'line-stage double', hidden: '' })
  private readonly words = make('div', { class: 'line-words' })
  private readonly spoken = make('p', { class: 'unseen', role: 'status' })
  private readonly go: HTMLButtonElement
  private readonly other = make('button', { type: 'button', class: 'act' })
  private readonly tableSwitch = make('button', { type: 'button', class: 'act', 'aria-pressed': 'false' }, 'Table')
  private readonly about = make('p', { class: 'quiet line-about' })
  private readonly window = make('div', { class: 'line-window', role: 'region', 'aria-label': 'The thread' })
  private readonly foot = make('div', { class: 'line-foot' })
  private readonly legend = make('div', { class: 'line-scale' })
  private readonly lacks = make('span', { hidden: '' }, NOT_IN_COPIES)
  private readonly tail = make('div', { class: 'line-tail' })
  private readonly mark = make('span', { class: 'line-mark', 'aria-hidden': 'true' })
  private bright: SVGSVGElement | null = null
  private items: HTMLButtonElement[] = []

  private follow: Line['follow'] = 'first'
  /** Counts the ways followed, so pages of the one before are dropped. */
  private way = 0
  private pages: Line[] = []
  /** The tick to stand at again once its page is there; a person who goes elsewhere ends that. */
  private back: number | null = null
  private line: Line | null = null
  private at: StopAt[] = []
  private thread: Thread | null = null
  private readonly run = new Run()
  private readonly bodies = new Map<string, Stored | 'asked' | 'none'>()
  private readonly drawings = new Map<string, Portrait>()
  private staged: Portrait | null = null
  private asking = 0
  private frame = 0
  private before = 0
  private lastCut = -Infinity
  /** A step that came too soon after a cut. */
  private next: ReturnType<typeof setTimeout> | undefined
  private table = false
  private readonly still: boolean

  constructor(root: HTMLElement, host: Host, world: WorldRef, id: number, has: (sheet: SheetName) => boolean, source: Records) {
    this.root = root
    this.host = host
    this.world = world
    this.id = id
    this.has = has
    this.source = source
    this.still = host.reducedMotion.value
    this.lock = host.picture.drawn ? host.picture.lock(id) : null
    this.go = make('button', { type: 'button', class: 'act main hold' }, this.still ? 'Next' : 'Hold to go back', make('kbd', {}, 'Space'))
    root.classList.add('line')
    root.append(this.stage, this.words, this.spoken,
      make('div', { class: 'bar' }, this.go, this.other), this.about, this.window, this.foot)
    this.words.append(waiting())
    for (const e of [this.other, this.window, this.foot]) e.hidden = true
    this.foot.append(this.legend, make('p', { class: 'quiet' }, 'Each knot is a birth. A side thread is its other parent. ', this.lacks), this.tableSwitch)
    this.wire()
    // The main act is under the finger at once.
    this.go.focus({ preventScroll: true })
    this.load()
  }

  stop(): void {
    this.gone.abort()
    cancelAnimationFrame(this.frame)
    clearTimeout(this.next)
    for (const s of this.stops) s()
    for (const p of this.drawings.values()) p.drop()
    this.staged?.drop()
    this.lock?.release()
    this.root.classList.remove('line')
  }

  // --- what a person does -------------------------------------------------------------------

  private wire(): void {
    const { go } = this
    const press = (): void => {
      if (this.still) this.step(1)
      else this.hold()
    }
    const release = (): void => this.run.release()
    go.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return
      go.setPointerCapture(e.pointerId)
      press()
    })
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) go.addEventListener(type, release)
    go.addEventListener('contextmenu', (e) => e.preventDefault())
    // Enter, and a click from a screen reader, have no length: one copy at a time.
    go.addEventListener('click', (e) => { if (e.detail === 0) this.step(1) })
    this.other.addEventListener('click', () => this.turn())
    this.tableSwitch.addEventListener('click', () => {
      this.table = !this.table
      this.tableSwitch.setAttribute('aria-pressed', String(this.table))
      this.lay()
    })
    this.window.addEventListener('scroll', () => { if (this.run.resting) this.fetchBodies() }, { passive: true })
    const leave = (): void => release()
    addEventListener('blur', leave)
    document.addEventListener('visibilitychange', leave)
    const narrow = matchMedia('(max-width: 900px)')
    const staged = (): void => {
      this.stage.hidden = this.lock !== null && !narrow.matches
      this.show()
    }
    narrow.addEventListener('change', staged)
    this.stage.hidden = this.lock !== null && !narrow.matches
    this.stops.push(() => {
      removeEventListener('blur', leave)
      document.removeEventListener('visibilitychange', leave)
      narrow.removeEventListener('change', staged)
    }, this.host.keys((key, down) => this.key(key, down)))
  }

  private key(key: string, down: boolean): boolean {
    // Another sheet lies on top.
    if (this.root.closest('[hidden]')) return false
    if (key === ' ' || key === 'Space') {
      if (!down) {
        const was = this.run.held
        this.run.release()
        return was || document.activeElement === this.go
      }
      // On any other button Space presses that button.
      const on = document.activeElement
      if (on !== this.go && on?.matches('button:not(.line-stop), a[href], summary, input, select, textarea')) return false
      if (this.still) this.step(1)
      else if (!this.run.held) this.hold()
      return true
    }
    if (!down || this.table) return false
    if (key === 'ArrowDown') this.step(1)
    else if (key === 'ArrowUp') this.step(-1)
    else if (key === 'Home') this.jump(0)
    else if (key === 'End') this.jump(this.at.length - 1)
    else return false
    return true
  }

  private hold(): void {
    clearTimeout(this.next)
    this.back = null
    this.run.press()
    this.wake()
  }

  /** One stored copy further back, or towards now; no faster than the cuts of a held key, so an early step waits its turn. */
  private step(by: number): void {
    clearTimeout(this.next)
    const wait = this.lastCut + 1000 / CUTS_PER_S - performance.now()
    if (wait > 0) this.next = setTimeout(() => this.step(by), wait)
    else this.jump(this.run.at + by)
  }

  private jump(to: number): void {
    const next = Math.min(this.at.length - 1, Math.max(0, to))
    clearTimeout(this.next)
    if (this.at.length === 0) return
    this.back = null
    this.run.jump(next)
    this.show()
    this.rest()
  }

  /** The other parent, in the same stored copy where that line has one. */
  private turn(): void {
    this.back = this.at[this.run.at]?.tick ?? null
    this.follow = this.follow === 'first' ? 'second' : 'first'
    this.load()
    this.go.focus({ preventScroll: true })
  }

  // --- the record -----------------------------------------------------------------------------

  /** Reads the line from the start. */
  private load(): void {
    this.way++
    this.pages = []
    void this.page(0, this.way)
  }

  private async page(from: number, way: number): Promise<void> {
    let got: Got<Line>
    try {
      got = await this.source.get('GET /api/line/{world}/{id}', {
        words: { world: this.world.id, id: this.id },
        query: { follow: this.follow, from_step: from, limit: PAGE, world_key: this.world.key },
        signal: this.gone.signal,
      })
    } catch {
      return
    }
    if (way !== this.way) return
    if (got.state !== 'answered') {
      const box = noAnswer(got, OFFLINE, () => {
        // The button that was pressed goes away; the main one is next.
        this.go.hidden = false
        this.go.focus({ preventScroll: true })
        ;(from === 0 ? this.words : this.tail).replaceChildren(waiting())
        void this.page(from, way)
      })
      if (from > 0) {
        this.tail.replaceChildren(box)
        return
      }
      this.line = null
      this.at = []
      const held = document.activeElement === this.go || document.activeElement === this.other
      this.lay()
      this.words.replaceChildren(box)
      if (held) (box.querySelector('button') ?? this.root.closest('.sheet')?.querySelector('h2'))?.focus({ preventScroll: true })
      return
    }
    this.pages.push(got.value)
    // "Since you were last here" may say what became of it.
    if (from === 0 && this.host.mayStore) marks.add(got.value.world_key, this.id, 'followed')
    const line = joined(this.pages)
    const { back } = this
    this.line = line
    this.at = stopsOf(line)
    // Later pages only add stops behind those that are there.
    if (from === 0) this.run.jump(0)
    const same = back === null ? -1 : this.at.findIndex((s) => s.tick <= back)
    if (same >= 0) {
      this.back = null
      this.run.jump(same)
    }
    this.lay()
    this.show()
    this.rest()
    // A page that does not go on would be asked for again and again.
    if (line.next_step !== null && line.next_step > from) void this.page(line.next_step, way)
  }

  private keyOf(s: StopAt): string {
    return `${this.pages[0]?.world_key}/${s.tick}/${s.id}`
  }

  private stored(i: number): Stored | 'asked' | 'none' | undefined {
    const s = this.at[i]
    return s?.kind === 'copy' && s.portrait ? this.bodies.get(this.keyOf(s)) : 'none'
  }

  /** Its picture is there, and the cut before it is long enough ago. */
  private readonly ready = (i: number): boolean => {
    if (performance.now() - this.lastCut < 1000 / CUTS_PER_S) return false
    const b = this.stored(i)
    if (b === undefined || b === 'asked') return false
    // The picture inside the sheet begins with the small one from the thread.
    return Boolean(this.stage.hidden) || typeof b === 'string' || !b.body || this.drawings.get(this.keyOf(this.at[i]))?.root.dataset.drawn !== undefined
  }

  /** The first and last stop in the window over the thread, which a person may have moved by hand. */
  private seen(): [number, number] {
    const { thread } = this
    if (!thread || this.table) return [0, -1]
    const rem = remOf()
    const top = this.window.scrollTop / rem - PICTURE
    const bottom = top + this.window.clientHeight / rem + 2 * PICTURE
    return [thread.middles.findIndex((m) => m >= top), thread.middles.findLastIndex((m) => m <= bottom)]
  }

  /** Asks for the bodies around the stop, those ahead first, and for those in the window. */
  private fetchBodies(): void {
    const [top, bottom] = this.seen()
    const near = this.at.map((_, i) => i)
      .filter((i) => (i >= this.run.at - AT_ONCE && i <= this.run.at + AHEAD) || (i >= top && i <= bottom))
      .sort((a, b) => Number(a < this.run.at) - Number(b < this.run.at) || Math.abs(a - this.run.at) - Math.abs(b - this.run.at))
    for (const i of near) {
      if (this.asking >= AT_ONCE) return
      if (this.stored(i) === undefined) void this.fetchBody(this.at[i])
    }
  }

  private async fetchBody(s: StopAt): Promise<void> {
    const key = this.keyOf(s)
    this.bodies.set(key, 'asked')
    this.asking++
    try {
      const got = await this.source.get('GET /api/portrait/{world}/{tick}/{id}', {
        words: { world: this.world.id, tick: s.tick, id: s.id }, signal: this.gone.signal, keep_ms: FOR_GOOD,
      })
      this.bodies.set(key, got.state === 'answered' && got.value.world_key === this.line?.world_key ? got.value : 'none')
      if (got.state === 'offline') this.again(key)
    } catch {
      return
    } finally {
      this.asking--
    }
    this.hang(key)
    const shown = this.at[this.run.at]
    if (shown?.kind === 'copy' && this.keyOf(shown) === key) {
      this.show()
      this.rest()
    }
    this.fetchBodies()
  }

  /** A body that did not come because the server was away is asked for once more after a while. */
  private again(key: string): void {
    const timer = setTimeout(() => {
      this.bodies.delete(key)
      this.fetchBodies()
    }, 5000)
    this.gone.signal.addEventListener('abort', () => clearTimeout(timer), { once: true })
  }

  // --- the thread -------------------------------------------------------------------------------

  private half(s: StopAt): number {
    return s.kind !== 'copy' ? 1.6 : s.portrait && s.state === 'awake' ? PICTURE / 2 + 0.3 : 3.2
  }

  /** Builds the thread, or the table with the same numbers. */
  private lay(): void {
    const { line } = this
    this.window.replaceChildren()
    this.items = []
    this.bright = null
    for (const p of this.drawings.values()) p.drop()
    this.drawings.clear()
    this.about.replaceChildren()
    for (const e of [this.go, this.other, this.window, this.foot]) e.hidden = line === null
    this.legend.replaceChildren()
    if (!line) return
    this.go.disabled = this.table
    this.lacks.hidden = !this.at.some((s) => s.kind === 'copy' && s.portrait)
    this.other.textContent = this.follow === 'first' ? 'Follow the other parent' : 'Follow the first parent'
    this.other.hidden = line.births.with_two_parents === 0
    this.about.append(...sentence(followWords(line.follow, line.births), {
      share: figure('births_two_parents', percent(line.births.with_two_parents, line.births.total), line.tick),
    }))
    // The table is read by scrolling, the thread by its stops.
    this.window.tabIndex = this.table ? 0 : -1
    if (this.table) {
      this.window.append(tableOf(lineTable(line)))
      return
    }
    const thread = threadOf(line, this.at, (s) => this.half(s))
    this.thread = thread
    const inner = make('div', { class: 'line-thread' })
    const end = Math.max(thread.length, thread.middles[thread.middles.length - 1])
    const list = make('ol', { class: 'line-stops', 'aria-label': 'Stored copies, newest first' })
    this.at.forEach((s, i) => {
      const item = make('button', { type: 'button', class: `line-stop is-${s.kind}`, tabindex: '-1' })
      item.style.top = `${thread.middles[i].toFixed(3)}rem`
      item.append(make('span', { class: 'line-picture' }), stopLabel(s, line))
      item.addEventListener('click', () => this.jump(i))
      this.items[i] = item
      list.append(make('li', {}, item))
    })
    this.tail.replaceChildren()
    this.tail.style.top = `${(end + 2.8).toFixed(3)}rem`
    this.bright = this.strand(thread, true)
    inner.append(this.strand(thread, false), this.bright, list, this.mark, this.tail)
    if (line.end) this.tail.append(...this.endOf(line))
    else this.tail.append(waiting())
    this.window.append(inner)
    for (const s of this.at) this.hang(this.keyOf(s))
    this.fetchBodies()
  }

  /** The thread with its knots. The bright one lies over the quiet one and is cut at the marker. */
  private strand(t: Thread, bright: boolean): SVGSVGElement {
    const line = this.line as Line
    const high = t.length + 3
    const g = svg('g')
    g.append(svg('path', { class: 'strand', d: `M${THREAD_X} 0V${t.length}` }))
    if (line.end?.kind === 'record_cut') g.append(svg('path', { class: 'strand cut', d: `M${THREAD_X} ${t.length + 0.35}V${t.length + 2.2}` }))
    if (!bright) {
      this.at.forEach((s, i) => {
        if (s.kind === 'now') return
        const y = t.at(s.tick)
        g.append(svg('path', { class: 'leader', d: `M${THREAD_X} ${y}H${THREAD_X + 0.5}L${PICTURE_X - 0.8} ${t.middles[i]}H${PICTURE_X - 0.3}` }))
      })
    }
    // One path for all: a line has thousands of births. The parent that is not followed goes its own way.
    const births = line.steps.map((s) => ({ y: short(t.at(s.birth_tick)), two: s.second_parent !== null }))
    g.append(svg('path', { class: 'aside', d: births.filter((b) => b.two).map((b) => `M${THREAD_X} ${b.y}l-0.62 0.5`).join('') }),
      svg('path', { class: 'knots', d: births.map((b) => `M${THREAD_X} ${b.y}h0`).join('') }))
    const e = svg('svg', { class: `line-strand${bright ? ' bright' : ''}`, viewBox: `0 0 ${PICTURE_X} ${high}`, 'aria-hidden': 'true' }, g)
    e.style.width = `${PICTURE_X}rem`
    e.style.height = `${high}rem`
    return e
  }

  /** Puts a body that has arrived on the thread, at the common scale. The living one may share its tick with a copy. */
  private hang(key: string): void {
    const i = this.at.findIndex((s) => s.kind === 'copy' && this.keyOf(s) === key)
    const got = this.bodies.get(key)
    const item = this.items[i]
    if (!item || !got || typeof got === 'string' || !got.body || this.table) return
    if (!this.drawings.has(key)) {
      const p = portrait(key, got.body, got.pigment_nm, PICTURE, PICTURE, '')
      p.root.setAttribute('aria-hidden', 'true')
      this.drawings.set(key, p)
      item.querySelector('.line-picture')?.replaceChildren(p.root)
    }
    const width = this.width()
    for (const p of this.drawings.values()) p.scale(width)
    this.legend.replaceChildren(scaleBarOf(width, PICTURE))
  }

  /** One scale for every body of this line that is known so far. */
  private width(): number {
    const lengths: number[] = []
    for (const b of this.bodies.values()) if (typeof b !== 'string' && b.body) lengths.push(b.body.length_mm)
    return commonWidth(lengths)
  }

  private endOf(line: Line): HTMLElement[] {
    const out: HTMLElement[] = []
    const none = noBodies(line, this.at)
    if (none) out.push(make('p', { class: 'quiet' }, none))
    if (line.end?.kind === 'record_cut' && this.has('ground')) {
      const b = make('button', { type: 'button', class: 'act' }, 'Go down into the ground here')
      b.addEventListener('click', () => {
        const cell = this.cell()
        if (cell !== null) this.host.open('ground', { cell })
      })
      if (this.cell() !== null) out.push(b)
    }
    return out
  }

  /** Where the shown body stood; else where the oldest known one did. */
  private cell(): number | null {
    const s = this.at[this.run.at]
    if (s?.kind === 'copy') return s.cell
    const oldest = this.at.findLast((o) => o.kind === 'copy')
    return oldest?.kind === 'copy' ? oldest.cell : this.host.near.value?.cell ?? null
  }

  // --- what is shown ------------------------------------------------------------------------------

  private readonly tick = (now: number): void => {
    this.frame = 0
    const cut = this.run.move(this.before === 0 ? 16 : now - this.before, this.at.length, this.ready)
    this.before = now
    if (cut) this.show()
    else this.pull()
    if (this.run.resting) {
      this.before = 0
      this.rest()
    } else this.wake()
  }

  private wake(): void {
    if (this.frame === 0) this.frame = requestAnimationFrame(this.tick)
  }

  /** The stop in the picture: a hard cut. */
  private show(): void {
    const s = this.at[this.run.at]
    if (!s) return
    this.lastCut = performance.now()
    const got = this.stored(this.run.at)
    const body = got && typeof got !== 'string' ? got : null
    if (s.kind === 'now') this.lock?.live()
    else if (s.kind === 'copy') {
      if (body || s.state === 'dormant') {
        this.lock?.cut({ tick: s.tick, id: s.id, cell: s.cell, body: body?.body ?? null, pigment_nm: body?.pigment_nm ?? 0, label: storedBodyLabel(s.tick) })
      } else if (got === 'none') this.lock?.live()
    }
    this.fill(s, body)
    this.pull()
    // Behind the last stop is nothing to go back to. It keeps the focus: the arrows still work.
    this.go.setAttribute('aria-disabled', String(this.run.at === this.at.length - 1 && this.line?.next_step === null))
    this.items.forEach((item, i) => {
      if (i === this.run.at) item.setAttribute('aria-current', 'step')
      else item.removeAttribute('aria-current')
    })
    this.fetchBodies()
  }

  /** The larger picture inside the sheet, when the planet is not there to be seen. */
  private fill(s: StopAt, got: Stored | null): void {
    if (this.stage.hidden || s.kind === 'end') return
    this.staged?.drop()
    this.staged = null
    const width = this.width() * STAGE.wide / STAGE.high
    const label = make('figcaption', {}, s.kind === 'now' ? 'No living picture here.' : storedLabel(s.tick))
    if (got?.body && s.kind === 'copy') {
      const p = portrait(`${this.keyOf(s)}/stage`, got.body, got.pigment_nm, STAGE.wide, STAGE.high,
        `Body of organism ${n(s.id)} at tick ${n(s.tick)}, ${partsOf(got.body.parts.length)}`)
      const small = this.drawings.get(this.keyOf(s))
      if (small) p.begin(small.root, STAGE.high / PICTURE)
      p.scale(width)
      this.staged = p
      this.stage.replaceChildren(p.root, label, scaleBarOf(width, STAGE.wide, 0.3))
    } else {
      const empty = make('div', { class: 'line-empty' })
      this.stage.replaceChildren(empty, label)
    }
  }

  /** The marker, the bright part and the window follow the place on the thread. */
  private pull(): void {
    const { line, thread } = this
    if (!line || !thread || this.table) return
    const { place } = this.run
    const y = depthAt(thread, this.at, place)
    this.mark.style.transform = `translateY(${y.toFixed(3)}rem)`
    if (this.bright) this.bright.style.clipPath = `inset(0 0 calc(100% - ${(y + 0.02).toFixed(3)}rem) 0)`
    const rem = remOf()
    // The window follows what is shown, which on a crowded thread lies below its true tick.
    const i = Math.floor(place)
    const from = thread.middles[i]
    const to = thread.middles[Math.min(i + 1, thread.middles.length - 1)]
    this.window.scrollTop = Math.max(0, (from + (to - from) * (place - i)) * rem - REST * this.window.clientHeight)
    if (!this.run.resting) this.count(line, tickAt(this.at, place))
  }

  /** While the thread runs: the bodies that go by, counted birth by birth. */
  private count(line: Line, tick: number): void {
    const s = stepAt(line.steps, tick)
    let box = this.words.querySelector('.line-count')
    if (!box) {
      box = make('p', { class: 'line-count', 'aria-hidden': 'true' }, make('b'), make('span'), make('span', { class: 'quiet' }))
      this.words.replaceChildren(box)
    }
    const [steps, name, when] = box.children
    steps.textContent = n(s.step)
    name.textContent = s.step === 1 ? 'step back' : 'steps back'
    when.textContent = `tick ${n(tick)}`
  }

  /** At rest: the sentences of the stop, on the page and read out once. */
  private rest(): void {
    const s = this.at[this.run.at]
    if (!s || !this.line || !this.run.resting) return
    const said = stopWords(s, this.line).map((t, i) => make('p', { class: i === 0 ? 'line-said' : 'line-said more' }, ...this.pieces(t, s)))
    const missing = s.kind === 'copy' && s.portrait && this.bodies.get(this.keyOf(s)) === 'none'
    if (missing) said.push(make('p', { class: 'line-said more' }, `${NOT_LOADED}${this.lock ? ' The picture shows the living one.' : ''}`))
    const text = said.map((p) => p.textContent).join(' ')
    // A page that arrives changes nothing here, and must not take the focus from a number.
    if (this.words.querySelector('.line-said') && this.spoken.textContent === text) return
    // The button that was pressed goes away when its body has come.
    const held = this.words.contains(document.activeElement)
    this.words.replaceChildren(...said)
    if (missing) {
      const again = make('button', { type: 'button', class: 'act' }, 'Retry')
      again.addEventListener('click', () => {
        this.go.focus({ preventScroll: true })
        this.bodies.delete(this.keyOf(s))
        this.rest()
        this.fetchBodies()
      })
      this.words.append(again)
    }
    if (held && !this.words.contains(document.activeElement)) this.go.focus({ preventScroll: true })
    this.spoken.textContent = text
  }

  /** Fills the numbers of a sentence with buttons that open their method sheet. */
  private pieces(text: string, s: StopAt): (Node | string)[] {
    const line = this.line as Line
    const { end } = line
    const at = s.kind === 'copy' ? s : null
    const atEnd = s.kind === 'end' || (at?.last ?? false) || text.startsWith('The record')
    const tick = !atEnd && at ? at.tick : end?.kind === 'record_cut' ? line.record_from_tick : end?.tick ?? line.tick
    const steps = atEnd || !at ? line.steps_back : at.step
    const about = { id: s.id, ...(at ? { cell: at.cell } : {}) }
    const have: Record<string, () => Node> = {
      tick: () => figure('tick', n(tick), tick),
      steps: () => figure('line_steps', text.includes('{steps} back') ? stepsBack(steps) : n(steps), line.tick, { about: { id: line.id } }),
      parts: () => figure('organism_nodes', partsOf(at?.nodes ?? 0), tick, { label: `Parts of organism ${n(at?.id ?? 0)}`, about }),
      founders: () => figure('founders', n(end?.founders ?? 0), 0),
      generation: () => figure('organism_generation', n(line.generation), line.tick, { label: `Generation of organism ${n(line.id)}`, about: { id: line.id } }),
    }
    return sentence(text, Object.fromEntries(Object.keys(have).filter((k) => text.includes(`{${k}}`)).map((k) => [k, have[k]()])))
  }
}

const remOf = (): number => parseFloat(getComputedStyle(document.documentElement).fontSize)

/** What stands beside the picture of a stop. */
function stopLabel(s: StopAt, line: Line): HTMLElement {
  if (s.kind === 'end') return make('span', { class: 'line-label' }, make('b', {}, line.end?.kind === 'record_cut' ? 'The record starts here' : 'The line starts here'))
  if (s.kind === 'now') return make('span', { class: 'line-label' }, make('b', {}, 'Now'), make('span', {}, `tick ${n(s.tick)}`))
  return make('span', { class: 'line-label' }, make('b', {}, `Tick ${n(s.tick)}`), make('span', {}, `organism ${n(s.id)}`),
    make('span', {}, s.state === 'dormant' ? 'Dormant here. There is no body to show.' : s.nodes === null ? '' : partsOf(s.nodes)),
    ...(s.step === 0 ? [] : [make('span', {}, `${stepsBack(s.step)} back`)]))
}

/** Every step with the numbers of the drawing. */
export const lineTable = (line: Line): Parameters<typeof tableOf>[0] => ({
  caption: `The line behind organism ${n(line.id)}, by the ${line.follow} parent, at tick ${n(line.tick)}`,
  columns: ['Steps back', 'Organism', 'Born at tick', 'Generation', 'Genes at birth', 'Stored copies'],
  rows: line.steps.map((s) => [s.step, s.id, s.birth_tick, s.generation, s.genome_hash?.slice(0, 8) ?? 'not known',
    s.copies.length === 0 ? null : s.copies.map((c) => `${n(c.tick)}: ${c.state === 'dormant' ? 'dormant' : partsOf(c.nodes ?? 0)}`).join('; ')]),
})
