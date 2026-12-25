/**
 * A watch (plan, section 4.3): the server draws one living body, a person looks at it for 256 ticks
 * without any reading, says what they saw, and only then sees what was measured. A watch that is left
 * is stored as not finished, so nobody can throw away dull ones unseen.
 */
import { trailKey, trails } from '../draw/trails'
import { make, setText } from '../hud/dom'
import { NotFound, organism } from '../net/api'
import { fateWords, fill, REFUSALS, WATCH_TICKS, watchesThatTell, WORDS_MAX, type WatchAnswer } from '../net/contract'
import { marks, Once, type People, people, tidy } from '../net/people'
import { type Got, maybeStored, type Records, records } from '../net/records'
import { figure } from './figure'
import type { Host, Sheet, SheetFrameHost, SheetName, Stop, WorldRef } from './host'
import { personWords, wordField } from './person'
import { waiting, whyNot, whyNotStored } from './states'
import {
  aboutSeconds, type Answered, ASKED, beginTick, CHOICES, comparedWords, COUNT, diedBefore, diedWords, drawWords, ELSE, firstTick, fromAbove, fromTheSide,
  heightWords, LATE, leftOut, LIMIT, limitFrom, limitOf, LOG_AWAY, type Measured, measuredWords, OFFER, OFFER_HERE, type Opened, PAGE_PICKS, passed,
  pathKey, pathWords, PAUSED, purposeWords, SERVER_PICKS, UNCOUNTED, WHY,
} from './watch_model'
import { mm, n, sentence } from './words'

const NO_PICTURE = 'This browser cannot draw the planet, so there is nothing to watch here.'
const NOT_COUNTED = 'This watch was not counted.'
const WHAT_NOW = 'Watch what it does. When the line is full, you are asked.'
const WILL_NOT_COUNT = 'This watch will not be counted.'
const BY_PROGRAM = `A program runs this page. ${UNCOUNTED}`
const ANOTHER_WORLD = 'The world ended while you were watching. The watch was not finished.'
const LEFT = 'You left the page during the watch.'
const NO_LIST = 'The list of living bodies does not answer.'
const OPEN_LOST = 'No answer came. A watch may have been opened. Retry asks for the same one again.'
const GONE_AT_ONCE = 'The body that was picked is no longer awake.'
const PICK = 'Pick one for me'
/** How often to ask whether the body is still awake, and for how long to wait for it on the way. */
const ASK_EVERY_MS = 2000

type Phase = 'offer' | 'going' | 'watching' | 'question' | 'done'

/** The body that is watched. `opened` and `entry` are null for a watch that the log does not know. */
interface Watched {
  id: number
  cell: number
  opened: Opened | null
  /** What the person says about it, on its way into the log. */
  entry: Once<'POST /api/watch/{seq}/answer'> | null
  ticks: number
  /** The first tick at which it may begin. */
  first: number
  from: number | null
  /** Filled when it died before the ticks were over. */
  died: number | null
  /** Why the picture does not show it now, while the ticks go on. */
  lost: string | null
}

export function watchSheet(has: (sheet: SheetName) => boolean, log: People = people, source: Records = records): Sheet<'watch'> {
  return {
    title: 'Take a watch',
    size: 32,
    place: null,
    mount(root, host, argument, frame): Stop {
      const view = new WatchView(root, host, argument?.cell ?? null, frame, has, log, source)
      return () => view.stop()
    },
  }
}

class WatchView {
  private readonly root: HTMLElement
  private readonly host: Host
  private readonly cell: number | null
  private readonly frame: SheetFrameHost
  private readonly has: (sheet: SheetName) => boolean
  private readonly log: People
  private readonly source: Records
  private readonly gone = new AbortController()
  private readonly stops: Stop[] = []
  private readonly spoken = make('p', { class: 'unseen', role: 'status' })
  private readonly page = make('div', { class: 'watch-page' })
  private readonly bar = make('div', {
    class: 'watch-line', role: 'progressbar', 'aria-label': 'Ticks of this watch', 'aria-valuemin': '0', 'aria-valuemax': String(WATCH_TICKS),
  }, make('span'))

  private phase: Phase = 'offer'
  private world: WorldRef | null = null
  /** Null while it is not known whether the log answers. */
  private open: boolean | null = null
  /** What the server said when this browser had its share of the day. Then one can watch without the log. */
  private full: string | null = null
  private looking: Promise<void> = Promise.resolve()
  /** A place that nobody has looked at, with somebody in it. */
  private unseen: number | null = null
  private watched: Watched | null = null
  /** What the person chose, until it is in the log. */
  private chosen: WatchAnswer | null = null
  private field: HTMLInputElement | HTMLTextAreaElement | null = null
  private busy = false
  private show: Stop | null = null
  private follow: Stop | null = null
  private timer = 0

  constructor(root: HTMLElement, host: Host, cell: number | null, frame: SheetFrameHost, has: (sheet: SheetName) => boolean, log: People, source: Records) {
    this.root = root
    this.host = host
    this.cell = cell
    this.frame = frame
    this.has = has
    this.log = log
    this.source = source
    root.classList.add('watch')
    root.append(this.spoken, this.page)
    const leave = (): void => {
      if (this.watched === null) return
      void this.leave(true)
      // A browser may bring the page back as it was.
      this.finish(LEFT)
    }
    addEventListener('pagehide', leave)
    this.stops.push(
      () => removeEventListener('pagehide', leave),
      host.world.follow((w) => this.enter(w)),
      host.link.follow(() => this.changed()),
      host.speed.follow(() => this.changed()),
      host.picture.tick.follow((t) => this.pass(t)),
      host.keys((key, down) => this.key(key, down)),
    )
  }

  stop(): void {
    void this.leave(true)
    this.gone.abort()
    for (const s of this.stops) s()
    this.release()
    this.follow?.()
    this.root.classList.remove('watch')
    delete this.root.dataset.phase
  }

  private set(phase: Phase, ...inside: (Node | string)[]): void {
    this.phase = phase
    this.root.dataset.phase = phase
    this.page.replaceChildren(...inside)
  }

  /** Shows the readings again. */
  private release(): void {
    clearTimeout(this.timer)
    this.show?.()
    this.show = null
  }

  private enter(world: WorldRef | null): void {
    const another = this.world !== null && this.world.key !== null && world?.key != null && world.key !== this.world.key
    const first = this.world === null && world !== null
    if (another) this.retry = null
    const keyed = this.world?.key == null && world?.key != null
    this.world = world
    if (another && this.phase !== 'offer' && this.phase !== 'done') {
      // The new world does not know this body, so there is nothing to send.
      this.watched = null
      this.finish(ANOTHER_WORLD)
      return
    }
    if (this.phase !== 'offer') return
    if (first || another || keyed) this.looking = this.look()
    this.offer()
  }

  // --- the offer -------------------------------------------------------------------------------

  /** Whether the log answers, and where nobody has looked. What people answered so far is not shown before the watch. */
  private async look(): Promise<void> {
    const { world } = this
    if (!world || !this.host.mayStore) return
    const asked = { words: { world: world.id }, query: { world_key: world.key }, signal: this.gone.signal, keep_ms: 0 }
    try {
      const [log, looks] = await Promise.all([
        this.log.records.get('GET /api/watches/{world}', asked), this.log.records.get('GET /api/looks/{world}', asked),
      ])
      this.open = log.state === 'answered'
      const visits = looks.state === 'answered' ? looks.value.visits : null
      this.unseen = visits && (this.host.places.value?.find((p) => p.living > 0 && visits[p.cell] === 0)?.cell ?? null)
    } catch {
      return
    }
    if (this.phase === 'offer') this.offer()
  }

  private changed(): void {
    if (this.phase === 'offer') this.offer()
    else if (this.phase === 'watching') this.tell()
  }

  private paused(): boolean {
    return this.host.link.value.paused || this.host.speed.value === 0
  }

  // The offer is made once and then only changes its words: a button stays under the finger that presses it.
  private readonly lead = make('p', { class: 'lead' })
  private readonly off = make('p', { class: 'state', role: 'status', tabindex: '-1' })
  private readonly uncounted = make('p', { class: 'state', role: 'status' })
  private readonly said = make('p', { class: 'state said', role: 'status' })
  private readonly one = this.button(PICK, () => void this.pick(this.retry ? this.retry.cell : this.cell), 'act main')
  private readonly there = this.button('Go to a place nobody has looked at', () => void this.pick(this.unseen))
  private readonly choices = make('div', { class: 'bar' }, this.one, this.there)
  /** Had the focus when the buttons went away. */
  private held: HTMLElement | null = null
  /** Why the last watch did not come about, until the next one is asked for. */
  private why: string | null = null
  /** The list of bodies did not answer, or the answer to an opened watch was lost: what to ask again. */
  private retry: { cell: number | null; opening?: Once<'POST /api/watches'> } | null = null

  private offer(): void {
    const { host, world } = this
    if (!world) {
      this.set('offer', waiting())
      return
    }
    const off = !host.picture.drawn ? NO_PICTURE : this.paused() ? PAUSED : null
    const counted = host.mayStore && this.open !== false && this.full === null
    const first = !this.lead.isConnected
    const at = document.activeElement
    const begins = first && (at === null || at === document.body || this.page.contains(at) || at.matches('h2') || !this.root.closest('[data-sheet]')?.contains(at))
    if (first) this.set('offer', this.lead, make('p', { class: 'quiet' }, WHY), this.off, this.uncounted, this.said)
    setText(this.lead, fill(counted ? OFFER : OFFER_HERE, { ticks: n(WATCH_TICKS), about: aboutSeconds(WATCH_TICKS, host.speed.value) }))
    const line = (p: HTMLElement, text: string | null): void => {
      p.hidden = text === null
      setText(p, text ?? '')
    }
    line(this.off, off)
    line(this.uncounted, off !== null ? null : !host.mayStore ? BY_PROGRAM : this.open === false ? LOG_AWAY : this.full === null ? null : `${this.full} ${UNCOUNTED}`)
    this.uncounted.classList.toggle('said', this.full !== null)
    line(this.said, off === null ? this.why : null)
    setText(this.one, this.retry ? 'Retry' : PICK)
    this.there.hidden = this.unseen === null || this.cell !== null || this.retry?.opening !== undefined
    if (off !== null) {
      const held = this.choices.contains(at) ? at as HTMLElement : null
      this.choices.remove()
      if (held) this.held = held
      if (held || begins) this.off.focus({ preventScroll: true })
      return
    }
    if (!this.choices.isConnected) this.page.append(this.choices)
    // The focus is moved only at the beginning, or where its own button had gone.
    const back = this.held && (at === this.off || at === document.body) ? this.held : null
    this.held = null
    if (begins) this.one.focus({ preventScroll: true })
    else if (back) (back.hidden ? this.one : back).focus({ preventScroll: true })
    else if (at === this.there && this.there.hidden) this.one.focus({ preventScroll: true })
  }

  private button(text: string, run: () => void, kind = 'act'): HTMLButtonElement {
    const b = make('button', { type: 'button', class: kind }, text)
    b.addEventListener('click', run)
    return b
  }

  // --- the way there ----------------------------------------------------------------------------

  private async pick(cell: number | null): Promise<void> {
    const { host, world } = this
    if (!world || this.phase !== 'offer' || this.busy) return
    this.busy = true
    this.why = null
    const again = this.retry
    this.retry = null
    // Nothing may be read off on the way either.
    this.show ??= host.picture.hideReadings()
    const counts = (): boolean => host.mayStore && this.open !== false && this.full === null && world.key !== null
    const line = this.focused(counts() ? SERVER_PICKS : PAGE_PICKS)
    this.set('going', line)
    await this.looking
    const counted = counts()
    setText(line, counted ? SERVER_PICKS : PAGE_PICKS)
    let found: Watched | null = null
    let why: string | null = null
    if (counted) {
      const opening = again?.opening ?? new Once(this.log, 'POST /api/watches')
      const got = await opening.send({ world: world.id, world_key: world.key as string, cell })
      if (got.state === 'answered') {
        const { organism: id, cell: at, watch_ticks } = got.value
        const first = firstTick(got.value)
        found = {
          id, cell: at, opened: got.value, entry: new Once(this.log, 'POST /api/watch/{seq}/answer'), ticks: watch_ticks,
          first: first ?? got.value.draw.tick, from: null, died: null, lost: null,
        }
        if (first === null) why = GONE_AT_ONCE
      } else if (maybeStored(got) && !again?.opening) {
        this.retry = { cell, opening }
        why = OPEN_LOST
      } else {
        // Lost twice: a person can still watch without the log. A watch that was opened all the same ends as not finished.
        this.open = got.state === 'refused' && got.refusal.code !== 'offline'
        why = whyNot(got, LOG_AWAY)
        if (got.state === 'refused' && got.refusal.text_key === 'log_offline') why = LOG_AWAY
        if (got.state === 'refused' && got.refusal.text_key === 'limit_watches') this.full = got.refusal.text
      }
    } else {
      const drawn = await this.draw(world, cell)
      if (typeof drawn === 'string') why = drawn
      else found = drawn
    }
    this.busy = false
    if (this.gone.signal.aborted) {
      // The sheet was closed while the server was drawing: that watch exists, and nobody finished it.
      this.watched = found
      void this.leave(true)
      this.release()
      return
    }
    if (!found) {
      if (why === NO_LIST) this.retry = { cell }
      this.back(why ?? NO_LIST)
      return
    }
    this.watched = found
    if (why !== null) this.missed(why)
    else await this.travel()
  }

  /** Without the log the page itself draws one of all awake bodies, each with the same chance. Otherwise the reason. */
  private async draw(world: WorldRef, cell: number | null): Promise<Watched | string> {
    const at = (offset: number): Promise<Got<{ total: number; organisms: { id: number; cell: number }[] }>> =>
      this.source.get('GET /api/organisms/{world}', { words: { world: world.id }, query: { cell, offset, limit: 1 }, signal: this.gone.signal, keep_ms: 0 })
    try {
      const all = await at(0)
      if (all.state !== 'answered') return whyNot(all, NO_LIST)
      const { total, organisms } = all.value
      if (total === 0) return cell === null ? 'Nobody is awake here now.' : 'Nobody is awake there now.'
      const got = await at(Math.floor(Math.random() * total))
      if (got.state !== 'answered') return whyNot(got, NO_LIST)
      // One of them may have died between the two questions.
      const one = got.value.organisms[0] ?? organisms[0]
      return one ? { id: one.id, cell: one.cell, opened: null, entry: null, ticks: WATCH_TICKS, first: 0, from: null, died: null, lost: null } : NO_LIST
    } catch {
      return NO_LIST
    }
  }

  private async travel(): Promise<void> {
    const w = this.watched
    if (!w) return
    this.set('going', this.focused(`On the way to organism ${n(w.id)}.`), make('p', { class: 'quiet' }, 'The watch begins when you are there. It is the body that will have a ring around it.'))
    const arrival = await this.host.go({ to: 'body', id: w.id, cell: w.cell })
    if (this.gone.signal.aborted || this.watched !== w || this.phase !== 'going') return
    if (arrival === 'interrupted') {
      this.set('going', make('p', { class: 'lead', role: 'status' }, 'You took the camera.'), make('div', { class: 'bar' }, this.button('Go on to the body', () => void this.travel(), 'act main')))
      this.page.querySelector('button')?.focus({ preventScroll: true })
      return
    }
    const late = w.opened !== null && this.host.picture.tick.value > w.opened.begin_by_tick
    if (arrival !== 'arrived' || late) {
      this.missed(arrival === 'arrived' ? 'The way there took too long.' : 'It was no longer awake when you got there.')
      return
    }
    this.begin(w)
  }

  /** The watch did not come about. That it is stored as such is said once the log has said so. */
  private missed(why: string): void {
    const stored = this.leave(false)
    this.back(why)
    void stored.then((yes) => {
      if (!yes || this.why !== why || this.phase !== 'offer') return
      this.why = `${why} This watch is stored as not finished.`
      this.offer()
    })
  }

  /** Back at the offer, with a reason. */
  private back(why: string): void {
    this.release()
    this.follow?.()
    this.follow = null
    this.watched = null
    this.phase = 'offer'
    // The offer says by itself that the log does not answer, or takes no more today.
    this.why = why === LOG_AWAY || why === this.full ? null : why
    this.offer()
  }

  /** A line that has the focus while there is no button to have it. */
  private focused(text: string): HTMLElement {
    const p = make('p', { class: 'lead', tabindex: '-1' }, text)
    queueMicrotask(() => { if (!this.gone.signal.aborted) p.focus({ preventScroll: true }) })
    return p
  }

  // --- the watch ----------------------------------------------------------------------------------

  private begin(w: Watched): void {
    w.from = beginTick(w.first, this.host.picture.tick.value)
    this.follow?.()
    this.follow = this.host.picture.follow(w.id)
    this.bar.setAttribute('aria-valuemax', String(w.ticks))
    this.set('watching', this.focused(`${w.opened ? `Watch ${n(w.opened.number)}` : 'Your watch'}. The body in the ring.`), this.bar, make('p', { class: 'quiet watch-tell' }))
    this.spoken.textContent = 'The watch has begun.'
    if (w.opened && this.world?.key) marks.add(this.world.key, w.id, 'followed')
    this.tell()
    this.pass(this.host.picture.tick.value)
    this.ask(w)
  }

  /** Under the line: what leaving does, or why the line stands still. */
  private tell(): void {
    const { link } = this.host
    const p = this.page.querySelector('.watch-tell')
    // A picture that is a few seconds old still shows the watch; only a line that stands still needs a reason.
    const still = (!link.value.live && !link.value.late) || link.value.paused
    const text = still ? link.value.text : this.watched?.lost ? this.watched.lost : `${WHAT_NOW} ${this.watched?.opened ? 'Closing this stores the watch as not finished.' : WILL_NOT_COUNT}`
    if (p && p.textContent !== text) p.textContent = text
  }

  private pass(tick: number): void {
    const w = this.watched
    if (this.phase !== 'watching' || !w || w.from === null) return
    const share = passed(w.from, tick, w.ticks)
    ;(this.bar.firstElementChild as HTMLElement).style.transform = `scaleX(${share.toFixed(4)})`
    this.bar.setAttribute('aria-valuenow', String(Math.round(share * w.ticks)))
    if (share >= 1) this.question()
  }

  private on(phase: Phase, w: Watched): boolean {
    return this.phase === phase && this.watched === w
  }

  /** The picture does not say that a body died, so the server is asked while the ticks pass. */
  private ask(w: Watched): void {
    this.timer = window.setTimeout(async () => {
      const { world } = this
      if (!this.on('watching', w) || !world) return
      const awake = await organism(world.id, BigInt(w.id)).then(() => true, (e: unknown) => !(e instanceof NotFound))
      if (awake) w.lost = null
      else {
        try {
          const got = await this.source.get('GET /api/fate/{world}/{id}', { words: { world: world.id, id: w.id }, query: { world_key: world.key }, signal: this.gone.signal, keep_ms: 0 })
          if (!this.on('watching', w)) return
          const at = got.state === 'answered' && got.value.state === 'dead' ? got.value.death?.tick ?? null : null
          if (at !== null && w.from !== null && at < w.from) {
            this.missed(diedBefore(at))
            return
          }
          if (at !== null && w.from !== null && at < w.from + w.ticks) {
            w.died = at
            this.question()
            return
          }
          // A body that fell dormant is still a body: the watch goes on, and the empty picture needs a reason.
          const lost = got.state === 'answered' && got.value.state !== 'awake' ? fateWords(got.value).join(' ').replace(/^It /, 'The body of this watch ') : fill(REFUSALS.not_awake.text, { id: w.id })
          if (w.lost !== lost) this.spoken.textContent = lost
          w.lost = lost
        } catch {
          return
        }
      }
      this.tell()
      this.ask(w)
    }, ASK_EVERY_MS)
  }

  // --- the question -------------------------------------------------------------------------------

  private question(): void {
    const w = this.watched
    if (!w) return
    clearTimeout(this.timer)
    this.spoken.textContent = 'The watch is over.'
    const died = w.died !== null
    this.chosen = died ? 'died' : null
    const send = this.button(w.opened ? 'Put it in the log' : 'Done', () => void this.answer(), 'act main')
    const { root: more, input } = wordField(ELSE, WORDS_MAX, 3, 'You may leave this empty.', () => void this.answer())
    this.field = input
    const rest = make('div', { class: 'watch-rest' }, ...(w.opened ? [more] : []), make('div', { class: 'bar' }, send))
    if (died) {
      const p = make('p', { class: 'lead', tabindex: '-1' }, ...sentence(diedWords(w.died as number).replace(n(w.died as number), '{t}'), { t: figure('tick', n(w.died as number), w.died, { label: 'Tick of death' }) }))
      this.set('question', p, rest)
      p.focus({ preventScroll: true })
      return
    }
    rest.hidden = true
    const choices = make('div', { class: 'watch-choices', role: 'group', 'aria-label': ASKED }, ...CHOICES.map((c) => {
      const b = this.button(c.text, () => this.choose(c.answer), 'act')
      b.prepend(make('kbd', { 'aria-hidden': 'true' }, c.key))
      b.dataset.answer = c.answer
      b.setAttribute('aria-pressed', 'false')
      b.setAttribute('aria-keyshortcuts', c.key)
      return b
    }))
    const asked = make('p', { class: 'lead', tabindex: '-1' }, ASKED)
    // Others may lie in the picture where it was.
    this.set('question', ...(w.lost === null ? [] : [make('p', { class: 'quiet' }, w.lost)]), asked, choices, rest)
    asked.focus({ preventScroll: true })
  }

  private choose(answer: WatchAnswer): void {
    // An answer that may be stored already cannot be changed any more.
    if (this.busy || this.watched?.entry?.unsure) return
    this.chosen = answer
    for (const b of this.page.querySelectorAll<HTMLElement>('[data-answer]')) b.setAttribute('aria-pressed', String(b.dataset.answer === answer))
    const rest = this.page.querySelector<HTMLElement>('.watch-rest')
    if (!rest) return
    rest.hidden = false
    if (this.field?.isConnected) this.field.focus()
    else rest.querySelector('button')?.focus()
  }

  private key(key: string, down: boolean): boolean {
    if (this.frame.covered || !down) return false
    // W opens this sheet; pressed again on the way it would throw the watch away.
    if (key.toLowerCase() === 'w' && this.phase !== 'offer' && this.phase !== 'done') return true
    if (this.phase !== 'question' || this.busy || this.watched?.died != null) return false
    const choice = CHOICES.find((c) => c.key === key)
    if (choice) this.choose(choice.answer)
    return choice !== undefined
  }

  private body(w: Watched, answer: WatchAnswer, text: string): { answer: WatchAnswer; from_tick: number | null; to_tick: number | null; text: string } {
    // A watch that never began has neither tick.
    const to = answer === 'died' ? w.died : answer === 'not_finished' && w.from !== null
      ? Math.min(Math.max(w.from, Math.floor(this.host.picture.tick.value)), w.from + w.ticks) : null
    return { answer, from_tick: w.from, to_tick: to, text }
  }

  private async answer(): Promise<void> {
    const w = this.watched
    if (!w || this.chosen === null || this.busy) return
    const { opened, entry } = w
    if (!opened || !entry) {
      this.watched = null
      this.finish(NOT_COUNTED)
      return
    }
    this.busy = true
    const send = this.page.querySelector<HTMLButtonElement>('.watch-rest .act.main')
    const said = this.page.querySelector('.watch-said') ?? make('p', { class: 'state watch-said', role: 'status' })
    if (send) send.disabled = true
    said.textContent = 'Waiting for the log'
    send?.closest('.bar')?.append(said)
    const words = tidy(this.field?.value ?? '', WORDS_MAX)
    const got = await entry.send(this.body(w, this.chosen, words), { words: { seq: opened.seq }, keepalive: true })
    this.busy = false
    if (got.state === 'answered') {
      this.watched = null
      if (!this.gone.signal.aborted) this.result(w, got.value, words)
      return
    }
    if (this.gone.signal.aborted) return
    if (got.state === 'refused' && got.refusal.code !== 'offline' && got.refusal.code !== 'limit_reached') {
      // Asking again would change nothing.
      this.watched = null
      this.finish(got.refusal.text)
      return
    }
    if (this.field) this.field.readOnly = entry.unsure
    for (const b of this.page.querySelectorAll('[data-answer]')) b.setAttribute('aria-disabled', String(entry.unsure))
    said.textContent = whyNotStored(got, entry.unsure)
    if (send) {
      send.disabled = false
      send.textContent = 'Retry'
      send.focus({ preventScroll: true })
    }
  }

  /**
   * The person goes away. A watch with a chosen answer counts with that answer; words that were not
   * sent are dropped; anything else is stored as not finished. True once the log has it.
   */
  private async leave(keepalive: boolean): Promise<boolean> {
    const w = this.watched
    this.watched = null
    if (!w?.opened || !w.entry || this.busy) return false
    const answer = this.phase === 'question' && this.chosen !== null ? this.chosen : 'not_finished'
    const got = await w.entry.send(this.body(w, answer, ''), { words: { seq: w.opened.seq }, keepalive })
    return got.state === 'answered'
  }

  // --- afterwards ---------------------------------------------------------------------------------

  private again(): HTMLButtonElement {
    return this.button('Take another watch', () => {
      this.why = null
      this.follow?.()
      this.follow = null
      this.spoken.textContent = ''
      this.phase = 'offer'
      this.offer()
      this.looking = this.look()
    }, 'act main')
  }

  /** The end of a watch that has no measurement. */
  private finish(text: string): void {
    this.release()
    this.set('done', make('p', { class: 'lead', tabindex: '-1' }, text), make('div', { class: 'bar' }, this.again()))
    this.page.querySelector<HTMLElement>('.lead')?.focus({ preventScroll: true })
  }

  /** What can be done with the body afterwards. */
  private next(id: number, answer: WatchAnswer | null): HTMLElement {
    const next = make('div', { class: 'bar' }, this.again())
    if (this.has('keep') && answer !== 'died') next.append(this.button('Keep it', () => this.host.open('keep', { id })))
    if (this.has('line')) next.append(this.button('Follow its line back', () => this.host.open('line', { id })))
    return next
  }

  private result(w: Watched, a: Answered, text: string): void {
    this.release()
    const { counts: c } = a
    const count = (value: string, label: string): Node => figure('watch_counts', value, a.to_tick, { label })
    const parts: Node[] = []
    if (a.measured) parts.push(...measured(a.measured, a, w))
    else {
      parts.push(make('p', { class: 'lead', tabindex: '-1' }, a.late ? 'There is no measurement.'
        : w.lost !== null ? 'The body did not stay awake for the whole watch, so there is no measurement.' : 'The server could not follow this body, so there is no measurement.'))
    }
    const compared = comparedWords(a.answer, a.measured, a.disagree)
    if (compared) parts.push(make('p', { class: 'watch-compared' }, compared))
    if (a.late) parts.push(make('p', { class: 'state said' }, LATE))
    const words = personWords({ state: 'waiting', name: null, text: text || null, signed: null })
    if (words) parts.push(words)
    const all = watchesThatTell(c)
    const lot = a.counts_by_lot
    const limit = limitOf(lot)
    const from = lot && limitFrom(lot, c)
    const purpose = a.late ? null : purposeWords(lot)
    parts.push(make('div', { class: 'watch-count' },
      make('p', {}, ...sentence(COUNT, {
        number: n(a.number), moved: count(n(c.moved_by_itself), 'Watches in which a person saw a body move by itself'), all: count(n(all), 'Watches that tell'),
      })),
      ...(limit === null ? [] : [make('p', {}, ...sentence(LIMIT, { limit: figure('watch_limit', limit, a.to_tick) })), ...(from ? [make('p', { class: 'quiet' }, from)] : [])]),
      ...[purpose, leftOut(c)].filter((t) => t !== null).map((t) => make('p', { class: 'quiet' }, t)),
      ...(w.opened ? [make('p', { class: 'quiet' }, drawWords(w.opened.draw))] : [])))
    this.set('done', ...parts, this.next(a.organism, a.answer))
    this.page.querySelector<HTMLElement>('[tabindex="-1"]')?.focus({ preventScroll: true })
    this.root.scrollTop = 0
  }
}

/** What the instrument has, with the two ways from above and from the side. */
function measured(m: Measured, a: Answered, w: Watched): HTMLElement[] {
  const above = fromAbove(m)
  const side = fromTheSide(m)
  const label = pathWords(m)
  const about = { about: { id: a.organism, cell: w.cell } }
  const height = heightWords(m.rose_mm)
  return [
    make('p', { class: 'lead', tabindex: '-1' }, ...sentence(measuredWords(m.own_mm), {
      own: figure('watch_own_distance', mm(m.own_mm), a.to_tick, about), water: figure('watch_water_distance', mm(m.water_mm), a.to_tick, about),
    }), ...(height === null ? [] : [' ', ...sentence(height, { rose: figure('watch_rise', mm(Math.abs(m.rose_mm)), a.to_tick, about) })])),
    make('div', { class: 'watch-ways' },
      trails({ title: 'From the side', label, trails: [{ kind: 'own', points: side.body }, { kind: 'water', points: side.water }] }),
      trails({ title: 'From above', label, trails: [{ kind: 'own', points: above.body }, { kind: 'water', points: above.water }] }),
      trailKey(pathKey([side, above]))),
  ]
}
