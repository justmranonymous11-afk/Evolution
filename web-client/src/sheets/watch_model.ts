/** The words and the rules of a watch (plan, section 4.3), apart from the page. */
import {
  type Answer, type WatchAnswer, type WatchCounts, watchLimit, watchesThatTell,
} from '../net/contract'
import { frameOf } from '../draw/trails'
import { figures, mm, n } from './words'

export type Answered = Answer<'POST /api/watch/{seq}/answer'>
export type Measured = NonNullable<Answered['measured']>
export type Opened = Answer<'POST /api/watches'>

export const OFFER = 'The server picks one living body at random. You watch it for {ticks} ticks{about}, and say what you saw. You do not see any measurements until you have answered.'
/** The same without the log: then the page draws the body, and nothing is measured. */
export const OFFER_HERE = 'This page picks one living body at random. You watch it for {ticks} ticks{about}, and say what you saw.'
export const SERVER_PICKS = 'The server picks a body.'
export const PAGE_PICKS = 'The page picks a body.'
export const WHY = 'An instrument finds what it was told to look for. You may see something nobody thought of measuring.'
export const PAUSED = 'The world is paused, so there is nothing to watch.'
export const UNCOUNTED = 'You can watch, but it will not be counted.'
export const LOG_AWAY = `The log does not answer. ${UNCOUNTED}`
export const ASKED = 'Did it move by itself?'
export const ELSE = 'Did you see anything else worth writing down?'

/** The four answers a person can give, in the order of their keys. */
export const CHOICES: { key: string; answer: WatchAnswer; text: string }[] = [
  { key: '1', answer: 'moved_by_itself', text: 'Yes, by itself' },
  { key: '2', answer: 'water_carried_it', text: 'No, the water carried it' },
  { key: '3', answer: 'did_not_move', text: 'It did not move' },
  { key: '4', answer: 'could_not_tell', text: 'I could not tell' },
]

/** ", about 20 seconds": only when the speed is known. */
export const aboutSeconds = (ticks: number, speed: number | null): string =>
  speed === null || speed <= 0 ? '' : `, about ${n(Math.max(1, ticks / speed))} seconds`

export const diedWords = (tick: number): string => `It died while you were watching, at tick ${n(tick)}. That is a complete watch.`

export const diedBefore = (tick: number): string => `It died at tick ${n(tick)}, before you got there.`

/** A way of 1 mm is the border of what counts as a movement. */
export const BORDER_MM = 1

/** Sinking and rising are in neither of the two level ways, so they are said on their own. */
export function heightWords(rose_mm: number): string | null {
  if (Math.abs(rose_mm) < BORDER_MM) return null
  return rose_mm < 0 ? 'It sank {rose} mm.' : 'It rose {rose} mm.'
}
/** A body that moved nothing by itself may not have pushed at all. */
export const measuredWords = (own_mm: number): string =>
  `${own_mm > 0 ? 'While pushing, it moved' : 'By its own force it moved'} {own} mm against the water. The water carried it {water} mm.`
export const DISAGREE = 'You and the instrument disagree. Both are in the log.'
/** What the person said, beside what was measured. Null when there is nothing to compare. */
export function comparedWords(answer: WatchAnswer, m: Measured | null, disagree: boolean | null): string | null {
  if (disagree) return DISAGREE
  if (m === null) return null
  switch (answer) {
    case 'moved_by_itself': return m.own_mm >= BORDER_MM ? 'You saw it move by itself. The instrument measured that too.' : null
    case 'did_not_move':
    case 'water_carried_it':
      return m.own_mm === 0 ? 'You saw no movement of its own. The instrument measured none either.'
        : m.own_mm < BORDER_MM ? `You saw no movement of its own. The instrument measured less than ${n(BORDER_MM)} mm.` : null
    case 'could_not_tell': return 'You could not tell. That is in the log too.'
    default: return null
  }
}

export const COUNT = 'Watch {number} is in the log. In {moved} of {all} watches a person saw a body move by itself.'

/**
 * 95 % limit in 100 bodies, only when nobody saw one and at least 30 watches tell. `lot` are the counts of
 * the watches whose body was drawn from all that were awake; where a server does not have them there is no limit.
 */
export function limitOf(lot: WatchCounts | null): string | null {
  if (lot === null) return null
  const all = watchesThatTell(lot)
  return lot.moved_by_itself > 0 || all < ENOUGH ? null : figures(100 * watchLimit(all), 2)
}
/** The fewest watches from which a limit is said. */
const ENOUGH = 30
/** What the count is for, until there are enough watches for the limit. */
export function purposeWords(lot: WatchCounts | null): string | null {
  if (lot === null || lot.moved_by_itself > 0 || watchesThatTell(lot) >= ENOUGH) return null
  return `What this count is for: if ${n(ENOUGH)} different bodies, drawn from all that are awake, have been watched and nobody saw one move by itself, then fewer than ${figures(100 * watchLimit(ENOUGH), 2)} in 100 living bodies do so visibly, if people miss nothing (95 % limit).`
}
export const LIMIT = 'If people miss nothing, fewer than {limit} in 100 living bodies move visibly by themselves (95 % limit).'
/** Which watches the limit comes from, when they are not all of those in the sentence before it. */
export function limitFrom(lot: WatchCounts, all: WatchCounts): string | null {
  const [some, every] = [watchesThatTell(lot), watchesThatTell(all)]
  return some === every ? null : `It is computed from ${n(some)} of these ${n(every)} watches: those whose body was drawn from all that were awake, each body once.`
}

export const LATE = 'Your answer came more than 30 minutes after the watch was opened. It is in the log, but it came too late to count.'

/** What the count leaves out, with its numbers. */
export function leftOut(c: WatchCounts): string | null {
  const parts = [
    c.could_not_tell > 0 ? `${n(c.could_not_tell)} could not tell` : null,
    c.not_finished > 0 ? `${n(c.not_finished)} not finished` : null,
    c.died > 0 ? `${n(c.died)} died while they were watched` : null,
  ].filter((p) => p !== null)
  return parts.length === 0 ? null : `Not counted here: ${parts.join(', ')}.`
}

/** Anybody can repeat the draw, but only once the secret of its day is out. A server without such a secret names none. */
export const drawWords = (d: Opened['draw']): string => {
  const body = `It was body ${n(d.index + 1)} of the ${n(d.candidates)} that were awake${d.cell === null ? '' : ' in that place'}, counted by number.`
  return d.secret_seq === null
    ? `${body} The draw follows from entry ${n(d.seq)} and tick ${n(d.tick)}, so anybody can repeat it.`
    : `${body} The draw follows from entry ${n(d.seq)}, tick ${n(d.tick)} and a secret of the day. Entry ${n(d.secret_seq)} has the hash of the secret. The secret itself is put into the log when the day is over, and then anybody can check the draw.`
}

/** What the words about the ways say in the drawing's own name, for people who do not see it. */
export function pathWords(m: Measured): string {
  const height = heightWords(m.rose_mm)?.replace('{rose}', mm(Math.abs(m.rose_mm)))
  return [`Its path: ${mm(m.own_mm)} mm by its own force.`, `The water: ${mm(m.water_mm)} mm.`, height].filter(Boolean).join(' ')
}

export type Flat = [number, number]

/** Whether a way is so short that the mark at its start hides it. The mark reaches 4 % of half the drawing. */
const underItsStart = (way: Flat[], half: number): boolean => way.every((p) => Math.hypot(p[0] - way[0][0], p[1] - way[0][1]) < 0.04 * half)

/** What the marks in both drawings mean. A way that nobody can see has no line here either. */
export function pathKey(drawings: { body: Flat[]; water: Flat[] }[]): ['start' | 'own' | 'water', string][] {
  const hidden = (which: 'body' | 'water'): boolean =>
    drawings.every((d) => underItsStart(d[which], frameOf([...d.body, ...d.water]).half))
  const water: ['water', string] = ['water', 'a drop of water from the same place']
  if (!hidden('body')) return [['start', 'start'], ['own', 'its path'], water]
  return hidden('water')
    ? [['start', 'start; the body and the water moved less than this mark is wide']]
    : [['start', 'start; its whole path is under this mark'], water]
}

/** East and north of both ways. */
export const fromAbove = (m: Measured): { body: Flat[]; water: Flat[] } => ({
  body: m.body_path_mm.map((p) => [p[0], p[1]]),
  water: m.water_path_mm.map((p) => [p[0], p[1]]),
})

/**
 * The same seen from the side: up, and along the level direction in which the two ways are longest.
 * It is turned so that the water goes to the right.
 */
export function fromTheSide(m: Measured): { body: Flat[]; water: Flat[] } {
  const all = [...m.body_path_mm, ...m.water_path_mm]
  let xx = 0
  let xy = 0
  let yy = 0
  for (const [x, y] of all) {
    xx += x * x
    xy += x * y
    yy += y * y
  }
  const turn = 0.5 * Math.atan2(2 * xy, xx - yy)
  let [c, s] = [Math.cos(turn), Math.sin(turn)]
  const end = [m.water_path_mm, m.body_path_mm].map((p) => p[p.length - 1]).find((p) => Math.hypot(p[0], p[1]) > 0)
  if (end && end[0] * c + end[1] * s < 0) [c, s] = [-c, -s]
  const side = (path: number[][]): Flat[] => path.map((p) => [p[0] * c + p[1] * s, p[2]])
  return { body: side(m.body_path_mm), water: side(m.water_path_mm) }
}

/**
 * The first tick whose way is measured, and so the first at which this watch may begin. Null when the body
 * was not awake any more. A server that names no such tick draws without a secret; there it is the tick of the draw.
 */
export const firstTick = (o: Opened): number | null => o.begin_from_tick ?? (o.draw.secret_seq === null ? o.draw.tick : null)

/** The tick at which a watch begins: what the person sees, but never before `first`. */
export const beginTick = (first: number, pictureTick: number): number => Math.max(first, Math.ceil(pictureTick))

/** 0 to 1 while the ticks pass. */
export const passed = (from: number, now: number, ticks: number): number => Math.min(1, Math.max(0, (now - from) / ticks))
