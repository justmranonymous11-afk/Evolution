/** The question (plan, section 9): what may be said about the stored swim tests, and what is drawn. */
import type { Answer, SwimTest } from '../net/contract'
import { counted, dateOf, figures, n } from './words'

export type Question = Answer<'GET /api/question/{world}'>

export const TITLE = 'Will anything here learn to swim?'
export const PASSED_TITLE = 'Something here swims.'
export const LOOSER = 'Too few bodies fit the strict rule, so a looser one was used.'
export const RULE_UNKNOWN = 'The score does not say how the group was chosen.'
export const NOBODY = 'No body in this world could be tested.'
export const UNSTEADY = 'That one did not steer reliably.'
export const NONE_YET = 'Passing: none yet'
export const AWAY = 'The record of the swim tests does not answer.'

/** Rows that count under the present physics and are not repeats of another one. */
export const counting = (q: Question): SwimTest[] => q.tests.filter((t) => t.counts_now && t.repeat_of === null)
const newest = (tests: SwimTest[]): SwimTest | undefined => [...tests].sort((a, b) => b.tick - a.tick)[0]
export const passing = (q: Question): SwimTest | null => newest(counting(q).filter((t) => t.reached_both)) ?? null

/**
 * The first words under the title. "Nothing has yet" would be false as soon as an earlier world
 * reached both numbers in any stored test, so the page counts what it says.
 */
export function openingWords(q: Question): string {
  const { worlds, passed } = q.counted
  if (passed > 0) return ''
  const e = q.earlier_reached_both
  const parts = ['Nobody knows.']
  if (e === 0) parts.push(worlds === 0 ? 'No world has been tested yet.' : worlds === 1 ? 'The one world tested has not passed.' : `None of the ${n(worlds)} worlds tested has passed.`)
  else {
    parts.push(worlds === 0 ? 'No world has been tested under the present physics yet.'
      : worlds === 1 ? 'The one world tested under the present physics has not passed.'
        : `None of the ${n(worlds)} worlds tested under the present physics has passed.`,
    `${n(e)} earlier ${e === 1 ? 'world' : 'worlds'} reached both numbers in at least one stored test, under physics that is no longer used.`)
    if (q.tests.filter((t) => t.reached_both && !t.counts_now).every((t) => t.not_counted?.reason === 'variant')) parts.push('These were side tests.')
  }
  return parts.join(' ')
}

export function passedWords(t: SwimTest): string {
  const where = t.this_world ? '' : `, in the world with seed ${t.seed}`
  return `Passed at tick ${n(t.tick)}, in ${counted(t.bodies, 'body', 'bodies')}${where}. Here is the test, and here is what was done to show it was not luck.`
}

/** `more than 3 times the reference drift of 5 mm/s`; the steering bar is zero, so any gain is enough. */
export const barWords = (q: Question): string => {
  const { speed_over_drift_above: s, steering_gain_mm_above: g, drift_mm_s: d } = q.bars
  return `To pass, bodies must do both, in still water without gravity: move at more than ${figures(s)} times the reference drift of ${figures(d)} mm/s, and get ${g > 0 ? `more than ${figures(g)} mm ` : ''}closer to food than the same bodies with their senses shuffled.`
}
export const unchangedWords = (q: Question): string =>
  `This bar has not changed since ${dateOf(q.bars.unchanged_since)}. The way of measuring was changed once, on ${dateOf(q.bars.way_changed_on)}, so that a world is tested with its own settings.`

/** Always the first line under the chart, from the counted values only. */
export function countedWords(q: Question): string {
  const { worlds, passed, fastest } = q.counted
  const line = `Tested under the present physics: ${counted(worlds, 'world')}. Passed: ${n(passed)}.`
  const t = q.tests.find((x) => x.id === fastest)
  if (!t || t.speed_over_drift === null) return line
  const steady = t.directions === null || t.directions.positive >= t.directions.tested
  return `${line} Fastest: ${figures(t.speed_over_drift)} times drift.${steady ? '' : ` ${UNSTEADY}`}`
}

export function hereWords(q: Question): string {
  const { state, next_test_tick, newest_test } = q.here
  const next = next_test_tick === null ? '' : ` The next test is at tick ${n(next_test_tick)}.`
  if (state === 'not_tested_yet') return `This world has not been tested yet.${next}`
  if (state === 'nobody_fits') return `${NOBODY}${next}`
  if (state === 'not_testable') return 'This world is not tested: it is a prepared or a stopped one.'
  const t = q.tests.find((x) => x.id === newest_test)
  return t ? `This world was last tested at tick ${n(t.tick)}.${next}` : next.trim()
}

export type Met = 'met' | 'not met' | 'not known'
/** A test in which nobody fitted has no values, so it neither passed nor failed. */
export const tried = (t: SwimTest): boolean => t.speed_over_drift !== null || t.steering_gain_mm !== null
export const speedMet = (q: Question, t: SwimTest): Met => t.speed_over_drift === null ? 'not known' : t.speed_over_drift > q.bars.speed_over_drift_above ? 'met' : 'not met'
export const steeringMet = (q: Question, t: SwimTest): Met => t.steering_gain_mm === null ? 'not known' : t.steering_gain_mm > q.bars.steering_gain_mm_above ? 'met' : 'not met'

/** What the hollow marks among `tests` stand for. */
export const hollowWords = (tests: SwimTest[]): string[] =>
  [...new Set(tests.filter(hollow).map((t) => ruleWords(t) as string))].map((w) => `Hollow: ${w.charAt(0).toLowerCase()}${w.slice(1)}`)

/** Hollow: known with a reservation, which is said beside it. */
export const hollow = (t: SwimTest): boolean => t.group_rule !== 1
export const ruleWords = (t: SwimTest): string | null =>
  t.group_rule === null ? RULE_UNKNOWN : t.group_rule === 1 ? null : LOOSER

export const worldName = (t: SwimTest): string => t.this_world ? 'This world' : `World with seed ${t.seed}`
/** The same seed under other settings is another world. */
export const worldOf = (t: SwimTest): string => `${t.seed}/${t.profile}`

/** "{n} of 8 directions steer to food": in how many turned trials it came closer than its shuffled twin. */
export const directionWords = (t: SwimTest): string | null =>
  t.directions === null ? null : `${n(t.directions.positive)} of ${n(t.directions.tested)} directions steer to food`

/** Below a thousandth of the drift there is nothing to tell apart. */
export const FLOOR = 0.001
export const speedWords = (v: number): string => v < FLOOR ? '0.001 or less' : figures(v)
export const gainWords = (v: number): string => figures(v, Math.abs(v) < 0.001 ? 2 : 3)

// ---------------------------------------------------------------- what is drawn

export interface Dot {
  test: SwimTest
  /** `world`: the newest test of a world. `past`: an earlier one of this world. `repeat`: of a passing test. */
  kind: 'world' | 'past' | 'repeat'
  speed: number
  gain: number
}

const dot = (test: SwimTest, kind: Dot['kind']): Dot => ({ test, kind, speed: test.speed_over_drift as number, gain: test.steering_gain_mm as number })
const has = (t: SwimTest): boolean => t.speed_over_drift !== null && t.steering_gain_mm !== null

/**
 * One dot for each tested world, at its newest test; the earlier ones of this world as small dots;
 * a test that passed is never left out, and its repeats stand beside it.
 */
export function dotsOf(q: Question): { dots: Dot[]; history: Dot[] } {
  const rows = counting(q).filter(has)
  const here = rows.filter((t) => t.this_world).sort((a, b) => a.tick - b.tick)
  const seedHere = here[0]?.seed
  const dots: Dot[] = []
  for (const seed of new Set(rows.map((t) => t.seed))) {
    // An older test with the same seed but another key is not this world's score.
    const own = rows.filter((t) => t.seed === seed && (seed !== seedHere || t.this_world))
    const last = newest(own) as SwimTest
    dots.push(dot(last, 'world'))
    for (const t of own) if (t !== last && t.reached_both) dots.push(dot(t, 'world'))
  }
  const past = here.filter((t) => !dots.some((d) => d.test === t)).map((t) => dot(t, 'past'))
  const passed = new Set(rows.filter((t) => t.reached_both).map((t) => t.id))
  const repeats = q.tests.filter((t) => t.counts_now && t.repeat_of !== null && passed.has(t.repeat_of) && has(t)).map((t) => dot(t, 'repeat'))
  const history = here.map((t) => dots.find((d) => d.test === t) ?? past.find((d) => d.test === t) as Dot)
  return { dots: [...repeats, ...past, ...dots], history }
}

/** Worlds with counted tests in none of which a body could take part. */
export const untestable = (q: Question): SwimTest[] => {
  const rows = counting(q)
  return [...new Set(rows.map((t) => t.seed))].filter((s) => !rows.some((t) => t.seed === s && has(t)))
    .map((s) => newest(rows.filter((t) => t.seed === s)) as SwimTest)
    // For this world it stands above.
    .filter((t) => !t.this_world || q.here.state !== 'nobody_fits')
}

/** Tests that do not count now. They have a chart of their own. */
export const apart = (q: Question): SwimTest[] => q.tests.filter((t) => !t.counts_now)

/** The chart has no mark for a test without values, so it says how many there are. */
export function notDrawn(tests: SwimTest[]): string | null {
  const none = tests.filter((t) => !has(t))
  if (none.length === 0) return null
  const one = none.length === 1
  return `${counted(none.length, 'more test')} ${one ? 'has' : 'have'} no values${none.every((t) => t.bodies === 0) ? ', because no body could be tested' : ''}. ${one ? 'It is' : 'They are'} in the table.`
}

const STEPS = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]
/**
 * A round number of millimetres that holds every gain on both sides of zero, and never less than a
 * fifth of one: a gain of a few thousandths must not look like much.
 */
export function reachOf(gains: number[]): number {
  if (gains.length === 0) return 1
  const most = Math.max(0.2, ...gains.map((g) => 1.12 * Math.abs(g)))
  const decade = 10 ** Math.floor(Math.log10(most))
  return Number(((STEPS.find((s) => s * decade >= most) ?? 10) * decade).toPrecision(6))
}

/** Ten times drift, or more when a test was faster. */
export function topOf(speeds: number[]): number {
  const most = Math.max(0, ...speeds) * 1.12
  return [10, 20, 50, 100, 200, 500, 1000].find((v) => v >= most) ?? most
}

/** Failures first. */
export const repeatsOf = (q: Question, id: string): SwimTest[] =>
  q.tests.filter((t) => t.repeat_of === id).sort((a, b) => Number(a.reached_both) - Number(b.reached_both) || b.tick - a.tick)

/** The reasons why tests do not count, in fixed order, with their shape in the chart and how many there are. */
export const REASONS = {
  older_physics: 'Older physics',
  older_way: 'Older way of measuring',
  variant: 'Side tests and changed worlds',
  not_recorded: 'The score does not name its physics',
} as const
export type Reason = keyof typeof REASONS
export const reasonsOf = (tests: SwimTest[]): { reason: Reason; tests: SwimTest[] }[] =>
  (Object.keys(REASONS) as Reason[]).map((reason) => ({ reason, tests: tests.filter((t) => t.not_counted?.reason === reason) })).filter((r) => r.tests.length > 0)

export function tableRows(tests: SwimTest[]): (string | number | null)[][] {
  return tests.map((t) => [
    `${worldName(t)}, tick ${n(t.tick)}${t.repeat_of === null ? '' : ', a repeat'}`,
    t.speed_over_drift === null ? null : speedWords(t.speed_over_drift), t.steering_gain_mm === null ? null : gainWords(t.steering_gain_mm),
    t.directions === null ? null : `${t.directions.positive} of ${t.directions.tested}`, t.bodies, t.group_rule,
    t.reached_both ? 'both met' : tried(t) ? 'not passed' : 'not known', t.not_counted?.text ?? 'counts now',
  ])
}
export const COLUMNS = ['Test', 'Times drift', 'Steering gain, mm', 'Directions', 'Bodies', 'Group rule', 'Bars', 'Counts']
