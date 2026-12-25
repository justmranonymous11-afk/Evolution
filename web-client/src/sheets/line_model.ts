/** The line without the page: which copies show which ancestor, where they lie on the thread, what is said. */
import { type Answer, GENES_UNKNOWN, REFUSALS } from '../net/contract'
import { counted, n } from './words'

export type Line = Answer<'GET /api/line/{world}/{id}'>
export type Step = Line['steps'][number]
export type End = NonNullable<Line['end']>

/** A place to stand on the line: the living picture, a stored copy, or the end of the record. */
export type StopAt =
  | { kind: 'now'; tick: number; step: 0; id: number }
  | {
      kind: 'copy'; tick: number; step: number; id: number
      state: 'awake' | 'dormant'; cell: number; nodes: number | null
      /** Whether its body was stored. */
      portrait: boolean
      /** The line ends in this very copy: a founder at tick 0. */
      last: boolean
    }
  | { kind: 'end'; tick: number; step: number; id: number }

/** All pages read so far, joined. Pages come in order; one that does not fit is left out. */
export function joined(pages: Line[]): Line {
  const [first, ...more] = pages
  const steps = [...first.steps]
  let last = first
  for (const p of more) {
    if (p.steps[0].step !== steps.length || p.id !== first.id || p.follow !== first.follow || p.world_key !== first.world_key) continue
    steps.push(...p.steps)
    last = p
  }
  return { ...first, steps, next_step: last.next_step, end: last.end }
}

/** Newest first. The end is a stop of its own unless the oldest copy already shows it. */
export function stopsOf(line: Line): StopAt[] {
  const stops: StopAt[] = [{ kind: 'now', tick: line.tick, step: 0, id: line.id }]
  const { end } = line
  for (const s of line.steps) {
    for (const { tick, ...c } of s.copies) {
      stops.push({ kind: 'copy', tick, step: s.step, id: s.id, ...c, last: end?.kind === 'founder' && end.id === s.id && end.tick === tick })
    }
  }
  const oldest = stops[stops.length - 1]
  if (end && !(oldest.kind === 'copy' && oldest.last)) stops.push({ kind: 'end', tick: end.tick, step: line.steps.length - 1, id: end.id })
  return stops
}

/** The body of the line that lived at a tick: the youngest one born by then. */
export function stepAt(steps: Step[], tick: number): Step {
  let low = 0
  let high = steps.length - 1
  // Birth ticks fall from step to step.
  while (low < high) {
    const mid = (low + high) >> 1
    if (steps[mid].birth_tick <= tick) high = mid
    else low = mid + 1
  }
  return steps[low]
}

/** The tick at a place between two stops, for the reading while the thread runs. */
export function tickAt(stops: StopAt[], place: number): number {
  const i = Math.min(stops.length - 1, Math.max(0, Math.floor(place)))
  const j = Math.min(stops.length - 1, i + 1)
  return Math.round(stops[i].tick + (stops[j].tick - stops[i].tick) * (place - i))
}

// ---------------------------------------------------------------- the thread

/** Rem of thread for the ticks between two copies. */
const COPY_REM = 9.6
const COPY_EVERY = 8192
/** A short record is stretched to fill the sheet. */
const LEAST_REM = 24

export interface Thread {
  /** Place of a tick below the top of the thread, rem. */
  at(tick: number): number
  length: number
  /** Middle of what is shown for each stop. The copies keep their true place; what is shown makes room. */
  middles: number[]
}

/**
 * Now is at the top and time runs evenly. `half` is half the height a stop needs, rem. Stops that would
 * cover each other move down, and a leader joins each to its tick.
 */
export function threadOf(line: Line, stops: StopAt[], half: (s: StopAt) => number): Thread {
  const oldest = Math.min(line.steps[line.steps.length - 1].birth_tick, stops[stops.length - 1].tick)
  // The whole record sets the scale, so the thread does not stretch when the next page arrives.
  const span = Math.max(line.tick - Math.min(line.record_from_tick, oldest), 1)
  const perTick = Math.max(COPY_REM / COPY_EVERY, LEAST_REM / span)
  const at = (tick: number): number => (line.tick - tick) * perTick
  let floor = 0
  const middles = stops.map((s) => {
    const middle = s.kind === 'now' ? 0 : Math.max(at(s.tick), floor + half(s))
    floor = middle + half(s)
    return middle
  })
  return { at, length: at(oldest), middles }
}

/** Where the thread is at a place between two stops: at the true ticks, not at the pictures. */
export function depthAt(t: Thread, stops: StopAt[], place: number): number {
  return t.at(tickAt(stops, place))
}

// ---------------------------------------------------------------- holding

export const FASTEST = 8
const FIRST = 2
/** Seconds of holding until the thread runs at its fastest. */
const GROWS = 4

/**
 * The run along the stops while a person holds. A press always leads to the next stop, a release stays
 * at the last one reached. No stop is passed before `ready` says that its picture is there.
 */
export class Run {
  /** The stop that is shown. */
  at = 0
  /** Where the thread stands, between two stops while it runs. */
  place = 0
  held = false
  private owed = false
  private seconds = 0

  press(): void {
    this.held = true
    this.owed = true
    this.seconds = 0
  }

  release(): void {
    this.held = false
  }

  jump(to: number): void {
    this.at = to
    this.place = to
    this.owed = false
  }

  get resting(): boolean {
    return !this.held && !this.owed && this.place === this.at
  }

  /** Moves on by `ms`; true when another stop is reached. Never more than one at a time. */
  move(ms: number, count: number, ready: (stop: number) => boolean): boolean {
    const s = Math.min(ms, 100) / 1000
    if (this.at >= count - 1) this.owed = false
    if ((this.held || this.owed) && this.at < count - 1) {
      this.seconds += s
      const speed = FIRST + (FASTEST - FIRST) * Math.min(1, this.seconds / GROWS)
      this.place = Math.min(this.at + 1, this.place + speed * s)
      if (this.place < this.at + 1) return false
      if (!ready(this.at + 1)) {
        // It waits just before the stop, and shows that it does.
        this.place = this.at + 0.98
        return false
      }
      this.at++
      this.place = this.at
      this.owed = false
      return true
    }
    this.place += (this.at - this.place) * (1 - Math.exp(-s / 0.05))
    if (Math.abs(this.place - this.at) < 0.004) this.place = this.at
    return false
  }
}

// ---------------------------------------------------------------- words

export const OFFLINE = REFUSALS.record_offline.text

/** Each sentence with {words} for the numbers that open a method sheet. */
export function stopWords(s: StopAt, line: Line): string[] {
  const unknown = s.kind !== 'end' && line.steps[s.step]?.birth_genes === 'unknown'
  return [...placeWords(s, line), ...(unknown ? [GENES_UNKNOWN] : [])]
}

function placeWords(s: StopAt, line: Line): string[] {
  if (s.kind === 'end') return endWords(line)
  if (s.kind === 'now') {
    // The first cell of a line has nobody behind it.
    if (line.steps_back === 0 && line.end?.kind !== 'record_cut') return endWords(line)
    return [`Behind organism ${n(line.id)} is a line of parents without a gap. {steps} of them ${line.steps_back === 1 ? 'is' : 'are'} on record.`]
  }
  if (s.last) return endWords(line)
  const parts = s.nodes === null ? '' : ', {parts}'
  // The asked body itself stands in every copy it lived to see.
  const who = s.step === 0
    ? `The same body at tick {tick}: organism ${n(s.id)}${parts}.`
    : `Its ancestor at tick {tick}: organism ${n(s.id)}${parts}. {steps} back.`
  const where = `It was in place ${n(s.cell)}.`
  return s.state === 'dormant' ? [who, `${where} Dormant here. There is no body to show.`] : s.portrait ? [who, where] : [who, where, notStored(line)]
}

/** Beside a stored body that stands in the living place, in front of the living camera. */
export const storedBodyLabel = (tick: number): string => `Tick ${n(tick)}. A stored body, not live. The place and the light are of now.`
export const NOT_IN_COPIES = 'A stored body has its shape, its tissues and its pigment. The colour of its skin, its energy and its glow are not stored.'
export const NOT_LOADED = 'The stored body did not load.'

/** The honest end, one of three. Empty until the last page has come. */
export function endWords(line: Line): string[] {
  const { end } = line
  if (!end) return []
  if (end.kind === 'founder') {
    return [`Organism ${n(end.id)}, tick {tick}. One of {founders} single cells placed here by people.`, 'The line starts here.']
  }
  if (end.kind === 'vent_cell') return ['This cell formed at a vent at tick {tick}, from chemicals, when nothing else was alive.']
  return [
    'The record of this world starts at tick {tick}.',
    `{steps} back ${line.steps_back === 1 ? 'is' : 'are'} recorded. There were more: organism ${n(line.id)} is generation {generation}.`,
  ]
}

export const stepsBack = (steps: number): string => counted(steps, 'step')
export const partsOf = (nodes: number): string => counted(nodes, 'part')

export const followWords = (follow: Line['follow'], births: Line['births']): string =>
  (follow === 'first' ? 'This follows the first parent.' : 'This follows the second parent where there is one.')
  + (births.total > 0 ? ' {share} % of births here have two.' : '')

/** With no body stored at all, none was stored before now either. */
const notStored = (line: Line): string => `Bodies were not stored before tick ${n(line.portraits_from_tick ?? line.tick)}.`

/** Said at the end of the thread when a copy on it has no body to show, because bodies were not stored then. */
export const noBodies = (line: Line, stops: StopAt[]): string | null =>
  line.portraits_from_tick === null || stops.some((s) => s.kind === 'copy' && s.state === 'awake' && !s.portrait) ? notStored(line) : null
