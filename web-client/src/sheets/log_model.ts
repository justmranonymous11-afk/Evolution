/** What each entry of the log says, in one fixed sentence for each kind (plan, section 7.2). */
import type { Answer, Change, Direction, Entry, LogKind, Measure, WatchAnswer } from '../net/contract'
import { counted, dateOf, figures, mm, n } from './words'

export type LogPage = Answer<'GET /api/log'>
export type Day = LogPage['look_days'][number]

/** The kinds as a person reads them, in the order of the plan. */
export const KIND_WORDS: Record<LogKind, [one: string, many: string]> = {
  lot: ['secret', 'Secrets of the draw'],
  look: ['look', 'Looks'],
  watch: ['watch', 'Watches'],
  specimen: ['specimen', 'Specimens'],
  note: ['note', 'Notes'],
  prediction: ['prediction', 'Predictions'],
  outcome: ['outcome', 'Outcomes'],
  plan: ['plan', 'Plans'],
  result: ['result', 'Results'],
  test: ['test', 'Tests'],
  correction: ['correction', 'Corrections'],
}

const MEASURE_WORDS: Record<Measure, string> = {
  living: 'living bodies',
  dormant: 'dormant bodies',
  births: 'births in 2,048 ticks',
  nodes_max: 'parts in the largest body',
  largest_family_share: 'share of the largest family',
  swim_speed: 'speed in the swim test',
}
/** "more living bodies", but "a larger share of the largest family". */
export function directionWords(d: Direction, m: Measure): string {
  const single = m === 'largest_family_share' || m === 'swim_speed'
  const word = { more: single ? 'a higher' : 'more', fewer: single ? 'a lower' : 'fewer', about_as_many: single ? 'about the same' : 'about as many' }[d]
  return `${word} ${MEASURE_WORDS[m]}`
}
const happened = (d: Direction, m: Measure): string =>
  m === 'largest_family_share' || m === 'swim_speed' ? { more: 'higher', fewer: 'lower', about_as_many: 'about the same' }[d] : { more: 'more', fewer: 'fewer', about_as_many: 'about as many' }[d]

export function measureValue(v: number, m: Measure): string {
  if (m === 'largest_family_share') return `${figures(100 * v, 2)} %`
  return m === 'swim_speed' ? `${figures(v)} times drift` : n(v)
}

const SAW: Record<Exclude<WatchAnswer, 'died' | 'not_finished'>, string> = {
  moved_by_itself: 'A person said: it moved by itself.',
  water_carried_it: 'A person said: the water carried it.',
  did_not_move: 'A person said: it did not move.',
  could_not_tell: 'A person could not tell whether it moved.',
}

const CHANGE_WORDS: Record<Change, string> = {
  less_light: 'the sun gives a quarter less light from tick {t} on',
  impact: 'a rock from space falls at tick {t}',
  great_eruption: 'a great eruption happens at tick {t}',
  virus: 'a virus is released at tick {t}',
}
const VERDICTS = {
  no_effect_seen: 'Inside the range of the others. No effect seen.',
  hint: 'Outside the range of the others. A hint, not a finding.',
  clear_difference: 'Clear difference.',
}

export const HEAD = '{total} entries since {date}. Nothing is removed: corrections are new entries.'
export const HEAD_ONE = HEAD.replace('entries since', 'entry since')
export const EMPTY = 'The log is empty. The first entry could be yours.'
/** Where only the server has written: the secret of the day is the first entry of every log. */
export const NO_PERSON = 'Nobody has written in this log yet. The first words could be yours.'

export const nobodyWrote = (p: LogPage): boolean => p.entries.length === p.total && p.entries.every((e) => e.kind === 'lot')

export const ABOUT_KEY = 'The log knows this browser only by a random key that it keeps here. No name, account or address is stored. Looks are counted without this key. Nobody can tell whose they were, so they are not in the file.'

/** After "Delete them now". `cleared` false: somebody read the log at that very moment. */
export function deletedWords(a: Answer<'POST /api/mine/delete_words'>): string {
  if (a.deleted === 0) return 'There were no words of yours in the log.'
  const gone = `The words of ${counted(a.deleted, 'entry', 'entries')} are deleted. The entries stay, and the chain still holds.`
  return a.cleared === false
    ? `${gone} Somebody was reading the log at that moment, so a file on the server's disk still has the words. No answer shows them, and the server removes them from the file as soon as that reading ends.` : gone
}

export const dayWords = (d: Day): string =>
  `${n(d.looks)} ${d.looks === 1 ? 'look' : 'looks'} at ${n(d.places)} ${d.places === 1 ? 'place' : 'places'}.`

export function entryWords(e: Entry): string {
  switch (e.kind) {
    case 'lot': {
      const { day_utc, ended } = e.data
      const begun = `On ${dateOf(day_utc)} the bodies for watches are drawn with a new secret. This entry has its hash.`
      if (ended === null) return begun
      return `${begun} ${ended.secret === null
        ? `The secret of ${dateOf(ended.day_utc)} was lost, so nobody can check which bodies were drawn that day.`
        : `The secret of ${dateOf(ended.day_utc)} is out: anybody can now check which bodies were drawn that day.`}`
    }
    case 'look': return 'A place was looked at.'
    case 'watch': {
      const d = e.data
      const who = e.organism === null ? 'a body' : `organism ${n(e.organism)}`
      if (d.stage === 'opened' || d.answer === null) return `Watch ${n(d.number)} was opened on ${who}.`
      if (d.answer === 'not_finished') return `Watch ${n(d.number)} of ${who} was not finished.`
      if (d.answer === 'died') return `Watch ${n(d.number)}: ${who} died while a person watched it.`
      const person = `Watch ${n(d.number)} of ${who}. ${SAW[d.answer]}`
      const own = d.own_mm === null ? '' : ` The instrument: ${mm(d.own_mm)}\u00a0mm by its own force.`
      return `${person}${own}${d.disagree ? ' They disagree.' : ''}${d.late ? ' The answer came too late to count.' : ''}`
    }
    case 'specimen': return `Specimen ${n(e.data.number)}${e.organism === null ? '' : `: organism ${n(e.organism)}`} was kept.`
    case 'note': return e.data.about_seq === null ? 'A note.' : `A note about entry ${n(e.data.about_seq)}.`
    case 'prediction': {
      const { direction: d, measure: m, base_tick, base_value, at_tick } = e.data
      const than = `tick ${n(base_tick)} (${measureValue(base_value, m)})`
      return d === null
        ? `Sealed: what a person expects of the ${MEASURE_WORDS[m]} at tick ${n(at_tick)}.`
        : `A person expects ${directionWords(d, m)} at tick ${n(at_tick)}${d === 'about_as_many' ? ' as at ' : ' than at '}${than}.`
    }
    case 'outcome': {
      const d = e.data
      if (d.value === null || d.happened === null) return `Cannot be answered${d.stopped_tick === null ? '.' : `. The world stopped at tick ${n(d.stopped_tick)}.`}`
      const right = d.happened === 'about_as_many' ? 'right' : 'wrong'
      return `It was ${happened(d.happened, d.measure)}: ${measureValue(d.value, d.measure)}, from ${measureValue(d.base_value, d.measure)}. `
        + `${n(d.expected_it)} of ${n(d.predictions)} expected this. The guess \u201cnothing changes\u201d was ${right}.`
    }
    case 'plan': {
      const d = e.data
      return `If ${CHANGE_WORDS[d.change].replace('{t}', n(d.from_tick))}, then after ${n(d.run_ticks)} ticks there will be ${directionWords(d.direction, d.measure)} ${d.direction === 'about_as_many' ? 'as' : 'than'} without it.`
    }
    case 'result': {
      const d = e.data
      const plan = `Plan ${n(d.plan_seq)}: `
      if (d.stopped_tick !== null) return `${plan}Stopped at tick ${n(d.stopped_tick)}: ${d.stopped_reason ?? 'no reason was recorded'}`
      return d.verdict === null ? `${plan}no verdict was recorded.` : `${plan}${VERDICTS[d.verdict]}`
    }
    case 'test': {
      const d = e.data
      if (d.speed_over_drift === null || d.steering_gain_mm === null) return 'Swim test: no body in this world could be tested.'
      return `Swim test: ${figures(d.speed_over_drift)} times drift, steering gain ${figures(d.steering_gain_mm)}\u00a0mm, ${n(d.bodies)} ${d.bodies === 1 ? 'body' : 'bodies'}. ${d.reached_both ? 'Both bars met.' : 'Not passed.'}`
    }
    case 'correction': return `${e.data.about_seq === null ? '' : `About entry ${n(e.data.about_seq)}: `}${e.data.text}`
  }
}

/** Words that wait are only for their writer. A note is nothing but its words, so its line says why it is empty. */
export const waitsUnseen = (e: Entry): boolean => e.kind === 'note' && e.words.state === 'waiting' && !e.mine
export const WAITS = 'The owner has not read it yet.'

export type Row = { day: Day } | { entry: Entry }

/** The looks of a day stand above its first entry. */
export function rowsOf(entries: Entry[], days: Day[]): Row[] {
  const out: Row[] = []
  const left = [...days].sort((a, b) => b.day_utc.localeCompare(a.day_utc))
  for (const entry of entries) {
    while (left[0] && left[0].day_utc >= entry.utc.slice(0, 10)) out.push({ day: left.shift() as Day })
    out.push({ entry })
  }
  return [...out, ...left.map((day) => ({ day }))]
}

/** Pages overlap in the days of looks, never in the entries. */
export function joinedDays(pages: LogPage[]): Day[] {
  const byDay = new Map<string, Day>()
  // Each page counts the whole day, so the newest answer is the right one.
  for (const p of pages) for (const d of p.look_days) if (!byDay.has(d.day_utc)) byDay.set(d.day_utc, d)
  return [...byDay.values()]
}

export function checkWords(c: Answer<'GET /api/log/check'>): string {
  return c.holds
    ? `The chain holds. All ${n(c.entries)} entries were computed again, and every one fits the one before it.`
    : `The chain does not hold. Entry ${n(c.first_bad_seq ?? 0)} is the first that does not fit the one before it.`
}
