/**
 * The sentences the frame itself says. Each is made from measured values, and is null while one is missing.
 * Each stands alone over the picture, so whatever it speaks of is named in it or is what the picture shows.
 */
import { formatLength } from '../camera/scale'
import { count } from '../hud/dom'
import { type Answer, fateWords, fill, REFUSALS } from '../net/contract'
import type { Fate } from '../net/api'
import { ownTime } from '../sheets/host'

const SMALL = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']
/** `6` to `six`; digits from thirteen on. */
export const inWords = (n: number): string => SMALL[n] ?? count(n)
const some = (n: number, one: string, more: string): string => `${count(n)} ${n === 1 ? one : more}`

/** Walking speed, metres a second. */
const WALK_MS = 1.4

export function planetSize(radiusM: number): string {
  const minutes = Math.round((2 * Math.PI * radiusM) / WALK_MS / 60)
  const time = minutes < 1 ? 'less than a minute' : `${inWords(minutes)} ${minutes === 1 ? 'minute' : 'minutes'}`
  return `This planet is ${count(2 * radiusM)} metres across. You could walk around it in ${time}.`
}

export const foundersLine = (founders: number | null): string | null => founders === null
  ? null : `People wrote this planet’s physics and placed ${some(founders, 'single cell', 'single cells')}. Nobody has designed a body since.`

export interface Held {
  tick: number
  living: number
  /** Null while the server does not count them. */
  dormant: number | null
}

export const heldLine = (h: Held | null): string | null => {
  if (h === null || h.living === 0) return null
  const living = some(h.living, 'living body', 'living bodies')
  return h.dormant === null
    ? `At tick ${count(h.tick)} of its time this planet held ${living}.`
    : `At tick ${count(h.tick)} of its time this planet held ${living} and ${count(h.dormant)} dormant ${h.dormant === 1 ? 'one' : 'ones'}.`
}

export const GOES_ON = 'This world goes on whether anybody looks or not.'

/** For a world in which nobody is awake; null while somebody is, or while nothing is known. */
export function emptyLine(h: Held | null): string | null {
  if (h === null || h.living > 0) return null
  if (h.dormant === 0) return 'Nothing is alive here.'
  const awake = `Nothing is awake on this planet at tick ${count(h.tick)}.`
  return h.dormant === null ? awake
    : `${awake} ${h.dormant === 1 ? '1 dormant body remains.' : `${count(h.dormant)} dormant bodies remain.`}`
}

export const bodyLine = (id: number, parts: number, lengthM: number): string =>
  `Organism ${count(id)}. ${some(parts, 'part', 'parts')}, ${formatLength(lengthM)} long.`

const seconds = (s: number): string => {
  const n = s < 10 ? Number(s.toPrecision(2)) : Math.round(s)
  return `${n.toLocaleString('en')} ${n === 1 ? 'second' : 'seconds'}`
}

export function timeLine(tick: number, birthTick: number | null, speed: number | null): string | null {
  const t = ownTime(tick, birthTick ?? tick, speed)
  const alive = birthTick === null ? null : `It has lived for ${seconds(t.alive_s)} of its own time.`
  if (t.one_takes_s === null) return alive
  if (t.one_takes_s < 1) {
    const times = 1 / t.one_takes_s
    const faster = `It lives ${times < 10 ? Number(times.toPrecision(2)) : Math.round(times)} times faster than you do.`
    return alive === null ? faster : `${alive} ${faster}`
  }
  return alive && `${alive} One such second takes ${seconds(t.one_takes_s)} to watch.`
}

export const dateOf = (utc: string): string =>
  new Date(utc).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' })

export function visitsLine(l: Answer<'GET /api/looks/{world}/{cell}'> | null): string | null {
  if (l === null) return null
  if (l.visits === 0) return `Nobody has looked at this place since visits were first counted, on ${dateOf(l.log_began_utc)}.`
  const last = l.last_utc === null ? '' : ` The last was on ${dateOf(l.last_utc)}.`
  return `People have looked at this place in ${some(l.visits, 'earlier visit', 'earlier visits')}.${last}`
}

/** `steps` counts the parents on record, from the body to where the record ends. */
export const lineLine = (steps: number | null): string | null => steps === null || steps === 0
  ? null : `Behind this body is a line of parents without a gap. ${count(steps)} of them ${steps === 1 ? 'is' : 'are'} on record.`

/** Why the body beside the camera is not the one the way down began with. A body can also have fallen dormant. */
export const anotherWords = (state: string | null): string =>
  `The body chosen for you ${state === 'dead' ? 'died on the way down' : state === 'dormant' ? 'fell dormant on the way down' : 'is no longer awake'}. This is another one.`
export const AT_NIGHT = 'It is night here. The lamp belongs to the camera and does not touch the world.'
/** Whoever goes to a vent looks for one, and the picture has none. */
export const AT_A_VENT = 'There is a warm vent in the sea bed here. The picture does not show the vent itself.'
export const NO_WEBGL = 'This browser cannot draw the planet. Everything measured is still here.'

/**
 * What became of a body that is no longer in the picture, by its name: "it" would point to nothing there.
 * A server without the record can only say that it is not awake.
 */
export const goneWords = (id: number, fate: Fate | null): string =>
  fate !== null && fate.state !== 'awake' ? fateWords(fate).join(' ').replace(/^It /, `Organism ${count(id)} `) : fill(REFUSALS.not_awake.text, { id })

type PreparedWorld = Answer<'GET /api/prepared'>['items'][number]
/** What people did in the open prepared world. Null when the list does not have it: another world's story would be false here. */
export const preparedLine = (items: readonly PreparedWorld[], open: string): string | null =>
  items.find((p) => p.name === open)?.sentence ?? null

const NOT_MADE = 'This prepared world has not been made yet.'
export const LIVING_WORLD = 'Back to the living world'
/** The second line of a prepared world in the list of places. */
export function preparedDetail(p: PreparedWorld): string {
  if (p.missing === null) return p.tick === null ? '' : `Paused at tick ${count(p.tick)}`
  return p.missing.startsWith(NOT_MADE) ? p.missing : `${NOT_MADE} ${p.missing}`
}

/** Prepared worlds for the list of places: those that can be opened first, the rest in one row. */
export function preparedRows(items: readonly PreparedWorld[]): { title: string; detail: string; world: PreparedWorld | null }[] {
  const opens = items.filter((p) => p.state === 'ready' || p.state === 'open')
  const missing = items.filter((p) => !opens.includes(p))
  return [
    ...opens.map((p) => ({ title: p.label, detail: preparedDetail(p), world: p })),
    ...(missing.length === 1 ? [{ title: missing[0].label, detail: preparedDetail(missing[0]), world: null }]
      : missing.length > 1 ? [{ title: `${count(missing.length)} prepared worlds have not been made yet.`, detail: `${missing.map((p) => p.label).join(', ')}.`, world: null }] : []),
  ]
}
