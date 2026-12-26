/**
 * The first minute: the planet at the edge of night, one button, one uncut way down to a body, and what
 * is known about it. Every sentence has a time and a source; without the source there is no sentence.
 */
import type { Landing } from '../camera/navigator'
import { bodyLength } from '../hud/diagram'
import { button, find } from '../hud/dom'
import { ask, type OrganismDetail, organism } from '../net/api'
import type { Answer } from '../net/contract'
import { marks } from '../net/people'
import type { Sheets } from '../sheets/host'
import type { Shell } from './host'
import { CELL_VIEW_M, type Observatory } from './observatory'
import { Steps } from './near'
import { type Cue, Script } from './script'
import { type Choice, chooseBody } from './why'
import {
  anotherWords, AT_NIGHT, bodyLine, emptyLine, foundersLine, GOES_ON, goneWords, heldLine, lineLine, planetSize, timeLine, visitsLine,
} from './words'

const STORED = 'genesis.opened'
export const DESCENT_MS = 14_000
/** Share of the picture's height the body fills on arrival, and where it stands: at the left third. */
const SHARE = 0.36
const AT_THIRD: [number, number] = [-1 / 3, 0.08]

/** Milliseconds from the first picture. */
export const BEFORE = { size: 1500, choice: 2000, founders: 7000, held: 13_000, goesOn: 19_000 } as const
/** Milliseconds from the arrival. */
export const AFTER = { body: 3000, time: 8000, visits: 14_000, line: 20_000, acts: 26_000 } as const
/** A sentence that comes first moves the others back by this much. */
const LATER_MS = 5000
/** Between the acts and the corners. */
const CORNERS_MS = 900

type Phase = 'edge' | 'descent' | 'beside' | 'over'

export class Opening {
  phase: Phase = 'edge'
  /** The time line of the opening for scripts that watch it: what happened, in milliseconds of `performance.now()`. */
  readonly marks: Record<string, number> = {}
  private readonly app: Observatory
  private readonly shell: Shell
  private readonly sheets: Sheets
  private readonly offers = find('offers')
  private script: Script
  /** Milliseconds of the script. Time with a sheet open does not count, nor the time of a picture that takes long. */
  private time = 0
  private readonly pace = new Steps()
  /** Pictures drawn when the first one was shown. */
  private frames: number | null = null
  private choice: Choice | null = null
  private readonly lost = new Set<number>()
  /** The first body of this way down that was not awake any more, and what the server says about it. */
  private first: { state: string | null } | null = null
  /** Places whose visits were asked for in this visit: the next number would count this one. */
  private readonly places = new Set<number>()
  private descend: HTMLButtonElement | null = null
  private stopKeys: () => void = () => {}
  private detail: OrganismDetail | null = null
  private visits: Answer<'GET /api/looks/{world}/{cell}'> | null = null
  private steps: number | null = null
  private touches = 0
  private moves = 0
  private told = false
  /** The way on from a body that is gone. */
  private onward: HTMLButtonElement | null = null
  /** Questions to the server that may still give a sentence. */
  private asked = 0

  constructor(app: Observatory, shell: Shell, sheets: Sheets) {
    this.app = app
    this.shell = shell
    this.sheets = sheets
    const { vitals, clock } = app
    this.script = new Script([
      { at: BEFORE.size, text: () => app.world.surface && planetSize(app.world.radiusM) },
      { at: BEFORE.founders, text: () => emptyLine(vitals.held) ?? foundersLine(vitals.status?.founders ?? null) },
      { at: BEFORE.held, text: () => heldLine(vitals.held) },
      { at: BEFORE.goesOn, text: () => clock.went && clock.head?.stopped === null ? GOES_ON : null },
    ])
  }

  /** Whether this browser has seen the opening. */
  static get seen(): boolean {
    try {
      return localStorage.getItem(STORED) !== null
    } catch {
      return false
    }
  }

  private static remember(): void {
    try {
      localStorage.setItem(STORED, new Date().toISOString())
    } catch {
      // A browser that stores nothing sees the opening again.
    }
  }

  step(now: number): void {
    const { app } = this
    if (app.shownAt === null) return
    if (this.phase === 'over') {
      this.after()
      return
    }
    const passed = this.pace.passed(now)
    // The first picture is on screen for sure once two more have been drawn.
    this.frames ??= app.frames
    if (this.marks.shown === undefined) {
      if (app.renderer && app.frames < this.frames + 2) {
        app.wake()
        return
      }
      this.marks.shown = performance.now()
    } else if (!this.shell.sheetFrame.front) this.time += passed
    const t = this.time
    if (this.phase === 'edge') this.offer(t)
    if (this.phase === 'descent') this.watchOver()
    if (this.phase === 'beside') this.beside()
    if (this.phase === 'edge' || this.phase === 'beside') this.script.step(t, (s) => this.say(s))
  }

  private say(sentence: string): void {
    this.app.hud.narration.say(sentence)
  }

  /** The two ways on, from two seconds after the first picture until one is used. */
  private offer(t: number): void {
    const { app, offers } = this
    // Whoever is among the bodies already needs no way down.
    if (this.shell.selected.value || (app.nav?.view.distance ?? Infinity) < CELL_VIEW_M) {
      this.alone()
      return
    }
    if (t < BEFORE.choice) return
    if (!offers.firstChild) offers.append(button('Look around on my own', () => this.alone(), { class: 'plain', id: 'on-my-own' }))
    if (this.descend || app.vitals.held?.living === 0) return
    this.choice ??= chooseBody(app, this.lost)
    if (!this.choice) return
    // The bodies there are streamed from now on, so the way ends at one that is alive.
    app.window.held = this.choice.cell
    this.descend = button('Go down to a living body', () => {}, { class: 'main', id: 'go-down' })
    // A click made by a key has no count of clicks.
    this.descend.addEventListener('click', (e) => void this.goDown(e.detail === 0))
    const free = document.activeElement === document.body || document.activeElement === null || document.activeElement === find('scene')
    offers.prepend(this.descend)
    this.marks.button = performance.now()
    if (free) this.descend.focus({ preventScroll: true })
  }

  private alone(): void {
    Opening.remember()
    // The buttons go away, and the picture is what a person looks around in.
    if (this.offers.contains(document.activeElement)) find('scene').focus({ preventScroll: true })
    this.app.window.held = null
    this.end()
  }

  private async goDown(byKey: boolean): Promise<void> {
    const { app } = this
    this.choice = chooseBody(app, this.lost, this.choice?.cell ?? null) ?? this.choice
    if (!this.choice) return
    Opening.remember()
    this.learn(this.choice)
    this.phase = 'descent'
    document.body.classList.add('descent')
    app.hud.narration.clear()
    this.offers.replaceChildren()
    this.marks.down = performance.now()
    app.window.held = this.choice.cell
    const skip = (): void => app.finish()
    app.guided = skip
    // The key that pressed the button may still be held down and repeat itself.
    let held = byKey
    this.stopKeys = this.shell.keys((key, down) => {
      if (!down) held = false
      else if (!held || (key !== 'Enter' && key !== ' ')) skip()
      return true
    })
    find('scene').focus({ preventScroll: true })
    const landing = await (app.toBody(BigInt(this.choice.id), { durationMs: DESCENT_MS, share: SHARE, shift: AT_THIRD })
      ?? Promise.resolve<Landing>('interrupted'))
    app.guided = null
    this.stopKeys()
    document.body.classList.remove('descent')
    this.arrived(landing)
  }

  /** Ask during the way down for what is said beside the body. */
  private learn({ id, cell }: Choice): void {
    const world = this.app.world.id
    this.detail = null
    this.visits = null
    this.steps = null
    const mine = <T>(answer: Promise<T>, use: (value: T) => void): void => {
      this.asked++
      void answer.then((v) => { if (this.choice?.id === id) use(v) }, () => {}).finally(() => { this.asked-- })
    }
    mine(organism(world, BigInt(id)), (d) => { this.detail = d })
    // Asked on the way, before the look of this visit is stored.
    if (!this.places.has(cell)) mine(ask('GET /api/looks/{world}/{cell}', { world, cell }), (r) => { if (r.ok) this.visits = r.value })
    this.places.add(cell)
    mine(ask('GET /api/line/{world}/{id}', { world, id }, { limit: 1 }), (r) => { if (r.ok) this.steps = r.value.steps_back })
  }

  /** A body that dies on the way is replaced by the next one of the same rule, and the way bends to it. */
  private watchOver(): void {
    const { app, choice } = this
    if (!choice || !app.gone(BigInt(choice.id))) return
    this.lost.add(choice.id)
    const next = chooseBody(app, this.lost, choice.cell)
    if (!next || !app.redirect(BigInt(next.id), SHARE, AT_THIRD, DESCENT_MS)) return
    this.first ??= this.became(choice.id)
    this.choice = next
    this.learn(next)
    app.window.held = next.cell
  }

  /** What the server says about a body that is not awake: at once, or from its record while the way goes on. */
  private became(id: number): { state: string | null } {
    const became = { state: this.app.fallen(BigInt(id)) }
    if (became.state === null || became.state === 'unknown') {
      void ask('GET /api/fate/{world}/{id}', { world: this.app.world.id, id }).then((r) => {
        if (r.ok && r.value.state !== 'awake') became.state = r.value.state
      })
    }
    return became
  }

  private arrived(landing: Landing): void {
    const { app, choice } = this
    this.marks.arrived = performance.now()
    app.window.held = null
    if (landing === 'interrupted' || !choice) {
      this.end()
      return
    }
    this.phase = 'beside'
    this.time = 0
    this.touches = app.nav?.touches ?? 0
    this.moves = app.moves
    this.shell.choice = choice
    const key = this.shell.world.value?.key
    if (key && this.shell.mayStore) marks.add(key, choice.id, 'followed')
    const id = BigInt(choice.id)
    const lost = this.first
    const first = [...(lost ? [() => anotherWords(lost.state)] : []), ...(choice.day ? [] : [() => AT_NIGHT])]
    const later = first.length * LATER_MS
    const body = (): string | null => {
      const c = app.gone(id) ? null : app.find(id)
      return c && bodyLine(choice.id, c.parents.length, bodyLength(c.nodes))
    }
    this.script = new Script([
      ...first.map((text, i): Cue => ({ at: AFTER.body + i * LATER_MS, text })),
      {
        at: AFTER.body + later, text: body,
        with: () => {
          // Others may lie beside it: the words get something to point to.
          app.meant = id
          app.wake()
          this.offers.append(button('Why this body?', () => this.shell.open('why', { id: choice.id, cell: choice.cell }), { class: 'plain', id: 'why-this-one' }))
        },
      },
      { at: AFTER.time + later, text: () => timeLine(app.now.tick.value, this.detail?.birth_tick ?? null, app.clock.ticksPerSecond) },
      { at: AFTER.visits + later, text: () => visitsLine(this.visits) },
      {
        at: AFTER.line + later, text: () => lineLine(this.steps),
        with: () => {
          if (this.sheets.line) this.offers.append(button('Follow its line back', () => this.shell.open('line', { id: choice.id }), { class: 'main', id: 'follow-back', 'aria-keyshortcuts': 'L' }))
        },
      },
      { at: AFTER.acts + later, text: () => null },
    ])
  }

  private beside(): void {
    const { app, choice } = this
    if (choice && app.gone(BigInt(choice.id)) && !this.told) {
      this.farewell(choice)
      this.end()
      return
    }
    // A hand on the picture means that the person has taken over.
    if (this.script.done || this.nothingMore() || (app.nav?.touches ?? 0) !== this.touches || this.shell.selected.value) this.end()
  }

  /** Nothing more can be said about a body that is gone as if it were there: what became of it, and a way to the next one. */
  private farewell(choice: Choice): void {
    const { app, offers } = this
    this.told = true
    this.lost.add(choice.id)
    this.say(goneWords(choice.id, null))
    void ask('GET /api/fate/{world}/{id}', { world: app.world.id, id: choice.id }).then((r) => {
      if (r.ok && r.value.state !== 'awake' && this.choice === choice && !this.elsewhere) this.say(goneWords(choice.id, r.value))
    })
    this.onward = button('Go to another body', () => void this.another(), { class: 'main', id: 'go-to-another' })
    offers.replaceChildren(this.onward)
  }

  /** The next body by the same rule, in the same place if one is left there, and what is known about it. */
  private async another(): Promise<void> {
    const { app, choice } = this
    const next = chooseBody(app, this.lost, choice?.cell ?? null)
    this.withdraw()
    if (!next) return
    this.choice = next
    this.first = null
    this.told = false
    this.learn(next)
    find('scene').focus({ preventScroll: true })
    this.arrived(await (app.toBody(BigInt(next.id), { share: SHARE, shift: AT_THIRD }) ?? Promise.resolve<Landing>('interrupted')))
  }

  private withdraw(): void {
    if (this.onward && document.activeElement === this.onward) find('scene').focus({ preventScroll: true })
    this.onward?.remove()
    this.onward = null
  }

  /** The person has the page, but the picture may still hold the body of the opening. */
  private after(): void {
    const { app, choice, shell } = this
    // Whoever looked around alone has not been with it.
    if (!choice || this.marks.arrived === undefined) return
    const left = (app.nav?.touches ?? 0) !== this.touches || app.moves !== this.moves || shell.selected.value !== null
    if (left) this.withdraw()
    else if (!this.told && app.gone(BigInt(choice.id))) this.farewell(choice)
  }

  /** All sources have answered and none of them gives another sentence: do not let the person wait. */
  private nothingMore(): boolean {
    const { narration } = this.app.hud
    return this.asked === 0 && narration.now === null && !narration.waiting && this.script.silent
  }

  /** The person has the card of another body open. */
  private get elsewhere(): boolean {
    const { value } = this.shell.selected
    return value !== null && value.id !== this.choice?.id
  }

  /** The controls come up: first the three acts, then the corners. */
  private end(): void {
    if (this.phase === 'over') return
    if (this.phase === 'edge') this.offers.replaceChildren()
    this.phase = 'over'
    // What was said is about this body, not about the next one whose card opens.
    const stop = this.shell.selected.follow(() => {
      if (!this.elsewhere) return
      this.app.hud.narration.clear()
      queueMicrotask(() => stop())
    })
    // After a second body everything is there already.
    if (this.shell.ready) return
    this.marks.acts = performance.now()
    this.shell.reveal('acts')
    setTimeout(() => {
      this.marks.corners = performance.now()
      this.shell.reveal('all')
    }, this.app.reducedMotion ? 0 : CORNERS_MS)
  }
}
