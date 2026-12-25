/**
 * The seam between the picture and the sheets. The picture (lane A) gives every sheet one `Host`; the
 * sheets (lane B) are a table of `Sheet`s. Neither side reaches past this file into the other.
 *
 * Only interfaces and small pure helpers live here. Ids are plain numbers, as in net/contract.ts; the
 * render model keeps its own `bigint` ids behind the host.
 */
import type { Answer, Body, FigureKey, RefusalKey } from '../net/contract'
import { FIGURE_KEYS } from '../net/contract'
import type { WorldScale } from '../model/types'

export type Stop = () => void

/** A value that changes. `follow` calls at once with the present value and then after each change. */
export interface Reading<T> {
  readonly value: T
  follow(run: (value: T) => void): Stop
}

export interface Settable<T> extends Reading<T> {
  set(value: T): void
}

/** The one implementation both sides use, so a test can build a host from it. */
export function reading<T>(start: T, same: (a: T, b: T) => boolean = Object.is): Settable<T> {
  let value = start
  const runs = new Set<(value: T) => void>()
  return {
    get value() { return value },
    set(next) {
      if (same(value, next)) return
      value = next
      for (const run of [...runs]) run(next)
    },
    follow(run) {
      // A wrapper of its own, so the same function can follow twice and stop once.
      const own = (v: T): void => run(v)
      runs.add(own)
      run(value)
      return () => { runs.delete(own) }
    },
  }
}

// ---------------------------------------------------------------- what the picture knows

export interface WorldRef {
  id: number
  /** Null until `/api/status` has answered; nothing may be stored in the log before that. */
  key: string | null
  name: string
  kind: 'main' | 'copy' | 'prepared'
}

/** Whether what is on screen is happening now. */
export interface Link {
  live: boolean
  /** Connected, with a picture that is a few seconds old. Nothing is lost, so the acts stay on. */
  late: boolean
  /** The exact text of the link line. Without a connection it is also the text of every disabled act. */
  text: string
  /** Ticks from the picture to the world; null while unknown. */
  behind_ticks: number | null
  paused: boolean
}

export interface Selected {
  id: number
  /** False once the server says it is not awake any more. The card stays. */
  awake: boolean
}

/** What the camera is close to, for looks that count without a button. */
export interface Nearby {
  cell: number
  /** Eye to the nearest body, metres. */
  distance_m: number
  /** Milliseconds in a row at 3 m or nearer. */
  near_ms: number
  /**
   * True while a person steers, and after a move that began once somebody had used a pointer or a key on this
   * page. False where the page went before anybody touched it, however long the picture stays there.
   */
  by_person: boolean
}

/** A place in the browser's own census: `/api/cells` plus the bodies streamed since. */
export interface PlaceNow {
  cell: number
  living: number
  /** Metres of water above the bed; negative on land. */
  depth_m: number
}

/** One frame of what arrives at a body (predictive and acoustic streams). */
export interface Signals {
  tick: number
  id: number
  eye_hexels: number[]
  /** Left and right, 8 bands each. */
  sound: [number[], number[]]
  sensed: number[]
  predicted: number[]
  error: number[]
}

// ---------------------------------------------------------------- the camera

export type Target =
  | { to: 'planet' }
  | { to: 'night_edge' }
  | { to: 'sunlit_water' }
  | { to: 'vents' }
  | { to: 'shore' }
  | { to: 'place'; cell: number }
  | { to: 'body'; id: number; cell: number }

export interface GoOptions {
  /** Length of the move. Left out: the picture chooses by distance. The descent of the opening is 14,000. */
  duration_ms?: number
  /** A hard cut. Reduced motion always cuts, and shows stills on a long way. */
  cut?: boolean
}

/**
 * `arrived`; `interrupted`: a person took the camera or another move began; `gone`: the body is not
 * awake any more; `nobody`: there is no such place now ("no shore at this sea level").
 */
export type Arrival = 'arrived' | 'interrupted' | 'gone' | 'nobody'

/** Everything that is not live is drawn in a double frame with its label. */
export interface StoredBody {
  tick: number
  id: number
  cell: number
  /** Null when dormant: the place is shown and no body. */
  body: Body | null
  pigment_nm: number
  label: string
}

/** Holds the camera where it is. The person can look at the sheet but not move the picture. */
export interface CameraLock {
  /** The same camera, another time: a hard cut, never a fade. At most `CUTS_PER_S` a second are drawn. */
  cut(frame: StoredBody): void
  /** Back to the living picture, still locked. */
  live(): void
  release(): void
}

export type GlobeFrame = Answer<'GET /api/timeline/{world}/{tick}'>

export interface StoredGlobe {
  frame: GlobeFrame
  label: string
}

/** Two planets at one tick, one vertical wipe apart. */
export interface TwinView {
  /** 600 ms; at once with reduced motion. */
  wipe(to: 'left' | 'right'): void
  release(): void
}

export interface Span {
  from_tick: number
  to_tick: number
}

export interface Playback {
  readonly span: Span
  readonly at_tick: Reading<number>
  /** Resolves when it has played to the end, or false when it was stopped first. */
  readonly done: Promise<boolean>
  stop(): void
}

export interface Picture {
  /** Tick of the frame on screen. */
  tick: Reading<number>
  /** False without WebGL2: sheets work, and nothing below does anything. */
  drawn: boolean
  /** Turns and keeps the body in view until released, a person moves the camera, or it is gone. */
  follow(id: number): Stop
  /** Null when the body is not in the picture. */
  lock(id: number): CameraLock | null
  /** A stored planet in place of the living one, until released. */
  showGlobe(globe: StoredGlobe): Stop
  /** Refuses (null) two frames of different ticks. */
  compare(left: StoredGlobe, right: StoredGlobe): TwinView | null
  /** What the browser still holds of the place in view; null when it holds nothing. */
  held: Reading<Span | null>
  /** Plays held frames at `TICKS_PER_SECOND`; null when the span is not held. */
  play(span: Span): Playback | null
  /** Hides every reading but the scale bar and the link line, for a watch. */
  hideReadings(): Stop
}

// ---------------------------------------------------------------- host and sheets

/** What each sheet is opened with. `null`: it needs nothing. */
export interface SheetArguments {
  /** "Why this body?" of the opening. */
  why: { id: number; cell: number }
  /** `id` and `cell`: the body and the place the number is about, for the address of its raw answer. */
  method: { figure: FigureKey; label: string; value: string; tick: number | null; id?: number; cell?: number }
  watch: { cell: number } | null
  signals: { id: number }
  line: { id: number }
  time: { tick: number } | null
  ground: { cell: number }
  keep: { id: number }
  collection: { number: number } | null
  log: { seq: number } | null
  question: { test: string } | null
  expect: null
  what_if: { plan_seq: number } | null
}
export type SheetName = keyof SheetArguments

export interface Host {
  world: Reading<WorldRef | null>
  scale: Reading<WorldScale | null>
  /** Newest tick of the world, a whole number that never goes back within one world key. */
  tick: Reading<number>
  /** Ticks per second as measured; null while unknown, 0 when paused. */
  speed: Reading<number | null>
  link: Reading<Link>
  selected: Reading<Selected | null>
  near: Reading<Nearby | null>
  /** Populated places, most bodies first; null before the first census. */
  places: Reading<PlaceNow[] | null>
  reducedMotion: Reading<boolean>
  /** False for scripted browsers and in a prepared world: then nothing is ever sent to the log. */
  mayStore: boolean
  picture: Picture

  go(target: Target, options?: GoOptions): Promise<Arrival>
  /** Opens the card of a body, or closes it. */
  select(id: number | null): void
  /** One sheet at a time. Opening the same sheet again gives it the new argument. */
  open<N extends SheetName>(sheet: N, argument: SheetArguments[N]): void
  /** Closes the open sheet; the focus goes back to what opened it. */
  close(): void
  /** One sentence in the narration line, also read out by screen readers. */
  say(sentence: string): void
  /** Streams what arrives at a body while someone follows it. Null: the body is not awake any more. */
  signals(id: number, run: (frame: Signals | null) => void): Stop
  /**
   * Keys go to the newest listener first, wherever the focus is, except while a person types. Return
   * true to use the key up. Escape closes the sheet when nobody uses it up.
   */
  keys(run: (key: string, down: boolean) => boolean): Stop
}

/** What a sheet may ask of the frame around it. */
export interface SheetFrameHost {
  /** Another heading, when it follows from the argument or from an answer. */
  retitle(title: string): void
  /** Another sheet, such as the method of a number, lies on top of this one. */
  readonly covered: boolean
}

export interface Sheet<N extends SheetName = SheetName> {
  title: string
  /** Width in rem, or the band at the bottom that leaves the picture free. */
  size: 32 | 46 | 'band'
  /** Which of the four places at the top right is marked while it is open. */
  place: 'time' | 'question' | 'log' | null
  /** Fills `root`, which is empty and already in the page. The returned function takes everything back. */
  mount(root: HTMLElement, host: Host, argument: SheetArguments[N], frame: SheetFrameHost): Stop
}

/** A sheet that is missing here has no button. */
export type Sheets = { [N in SheetName]?: Sheet<N> }

/** Work of the sheets lane that needs no sheet, such as looks that count by themselves. Called once. */
export type Start = (host: Host) => Stop

// ---------------------------------------------------------------- small helpers

/** One second of the world. */
export const TICKS_PER_SECOND = 32
export const CUTS_PER_S = 8
/** Shorter recordings are not worth a button, and a fast world needs none. */
const LEAST_HELD_TICKS = 128
const NEARLY_NATURAL = 24

/** Whether to offer "Play the last {16} s at natural speed", and for how long. */
export function naturalSpeedOffer(held: Span | null, speed: number | null): { seconds: number } | null {
  if (!held || speed === null || speed >= NEARLY_NATURAL) return null
  const ticks = held.to_tick - held.from_tick
  return ticks < LEAST_HELD_TICKS ? null : { seconds: Math.round(ticks / TICKS_PER_SECOND) }
}

export const recordingLabel = (s: Span): string =>
  `Recording, ticks ${s.from_tick.toLocaleString('en')} to ${s.to_tick.toLocaleString('en')}, natural speed`

export const storedLabel = (tick: number): string => `Tick ${tick.toLocaleString('en')}. Stored picture, not live.`

/** "It has been alive for {13} seconds of its own time. One such second takes {2.5} seconds to watch." */
export function ownTime(tick: number, birthTick: number, speed: number | null): { alive_s: number; one_takes_s: number | null } {
  return { alive_s: (tick - birthTick) / TICKS_PER_SECOND, one_takes_s: speed ? TICKS_PER_SECOND / speed : null }
}

/** Why Look, Keep and Ask are off, or null when they are on. */
export const actsOffBecause = (link: Link, world: WorldRef | null): string | null =>
  !link.live && !link.late && !link.paused ? link.text : world === null ? 'Connecting' : null

/**
 * The attributes of a number that opens its method sheet. Both lanes write numbers as buttons with
 * these; the host listens once for clicks on `[data-figure]` and opens the sheet.
 */
export const figureAttributes = (
  figure: FigureKey, label: string, value: string, tick: number | null, about: { id?: number; cell?: number } = {},
): Record<string, string> => ({
  type: 'button',
  'data-figure': figure,
  'data-label': label,
  'data-value': value,
  ...(tick === null ? {} : { 'data-tick': String(tick) }),
  ...(about.id === undefined ? {} : { 'data-about-id': String(about.id) }),
  ...(about.cell === undefined ? {} : { 'data-about-cell': String(about.cell) }),
  'aria-label': `${label}, ${value}, how it was measured`,
})

/** The argument for the method sheet, from an element's `dataset`; null when it is not such a number. */
export function figureOf(data: Record<string, string | undefined>): SheetArguments['method'] | null {
  const figure = FIGURE_KEYS.find((k) => k === data.figure)
  if (!figure || data.label === undefined || data.value === undefined) return null
  const whole = (text: string | undefined): number | undefined =>
    text !== undefined && Number.isSafeInteger(Number(text)) ? Number(text) : undefined
  const id = whole(data.aboutId)
  const cell = whole(data.aboutCell)
  return {
    figure, label: data.label, value: data.value, tick: whole(data.tick) ?? null,
    ...(id === undefined ? {} : { id }), ...(cell === undefined ? {} : { cell }),
  }
}

/** Refusals after which the page must read `/api/status` again before it sends anything. */
export const isAnotherWorld = (key: RefusalKey): boolean => key === 'world_restarted' || key === 'unknown_world'
