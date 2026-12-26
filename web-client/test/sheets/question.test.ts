import { describe, expect, it } from 'vitest'
import {
  apart, barWords, countedWords, counting, directionWords, dotsOf, FLOOR, gainWords, hereWords, hollow, hollowWords, NONE_YET, openingWords, PASSED_TITLE, passedWords, passing,
  notDrawn, type Question, reachOf, reasonsOf, repeatsOf, ruleWords, speedMet, speedWords, steeringMet, tableRows, TITLE, topOf, tried, unchangedWords, untestable,
} from '../../src/sheets/question_model'
import noTests from '../fixtures/observatory/question.no_tests.json'
import nobodyFits from '../fixtures/observatory/question.nobody_fits.json'
import notTested from '../fixtures/observatory/question.not_tested_yet.json'
import passedNow from '../fixtures/observatory/question.passed.json'
import prepared from '../fixtures/observatory/question.prepared.json'
import tested from '../fixtures/observatory/question.tested.json'

const q = (f: { answer: unknown }): Question => f.answer as Question

describe('the words of the question', () => {
  it('count what they say, so that no sentence is false', () => {
    expect(TITLE).toBe('Will anything here learn to swim?')
    expect(openingWords(q(tested))).toBe('Nobody knows. None of the 2 worlds tested under the present physics has passed. 4 earlier worlds reached both numbers in at least one stored test, under physics that is no longer used. These were side tests.')
    expect(openingWords(q(noTests))).toBe('Nobody knows. No world has been tested yet.')
    expect(openingWords(q(nobodyFits))).toBe('Nobody knows. The one world tested has not passed.')
    expect(openingWords({ ...q(tested), earlier_reached_both: 1, counted: { worlds: 1, passed: 0, fastest: null } })).toMatch(/^Nobody knows\. The one world tested under the present physics has not passed\. 1 earlier world reached/)
    // Side tests are named only when every one of them was one.
    const other = { ...q(tested), tests: q(tested).tests.map((t) => t.reached_both ? { ...t, not_counted: { reason: 'older_physics' as const, text: 'x' } } : t) }
    expect(openingWords(other)).not.toContain('side tests')
  })

  it('say what is asked for, and that it has not changed', () => {
    expect(barWords(q(tested))).toBe('To pass, bodies must do both, in still water without gravity: move at more than 3 times the reference drift of 5 mm/s, and get closer to food than the same bodies with their senses shuffled.')
    expect(unchangedWords(q(tested))).toBe('This bar has not changed since 26 November 2026. The way of measuring was changed once, on 24 December 2026, so that a world is tested with its own settings.')
  })

  it('take the first line under the chart from the counted worlds only', () => {
    expect(countedWords(q(tested))).toBe('Tested under the present physics: 2 worlds. Passed: 0. Fastest: 0.297 times drift. That one did not steer reliably.')
    // An older test was faster, and it does not appear here.
    expect(Math.max(...q(tested).tests.map((t) => t.speed_over_drift ?? 0))).toBeGreaterThan(13)
    // All 8 of 8 directions steer: the last sentence is left out.
    expect(countedWords(q(passedNow))).toBe('Tested under the present physics: 2 worlds. Passed: 1. Fastest: 3.41 times drift.')
    expect(countedWords(q(noTests))).toBe('Tested under the present physics: 0 worlds. Passed: 0.')
  })

  it('say how this world stands', () => {
    expect(hereWords(q(tested))).toBe('This world was last tested at tick 100,000. The next test is at tick 114,688.')
    expect(hereWords(q(notTested))).toBe('This world has not been tested yet. The next test is at tick 16,384.')
    expect(hereWords(q(nobodyFits))).toMatch(/^No body in this world could be tested\./)
    expect(hereWords(q(prepared))).toBe('This world is not tested: it is a prepared or a stopped one.')
  })

  it('change when a world passes, with the failed repeats first', () => {
    const now = q(passedNow)
    const t = passing(now)!
    expect(PASSED_TITLE).toBe('Something here swims.')
    expect(passedWords(t)).toBe('Passed at tick 114,688, in 32 bodies. Here is the test, and here is what was done to show it was not luck.')
    expect(passedWords({ ...t, this_world: false })).toContain('in the world with seed 20261224.')
    expect(repeatsOf(now, t.id).map((r) => r.reached_both)).toEqual([false, true, true])
    expect(passing(q(tested))).toBeNull()
  })
})

describe('the chart', () => {
  it('has one dot for each counted world, at its newest test, and the history of this one', () => {
    const { dots, history } = dotsOf(q(tested))
    const worlds = dots.filter((d) => d.kind === 'world')
    expect(worlds.map((d) => [d.test.seed, d.test.tick])).toEqual([[20261221, 120000], [20261224, 100000]])
    expect(history.map((d) => d.test.tick)).toEqual([60000, 80000, 100000])
    expect(history.every((d) => d.test.this_world)).toBe(true)
    // Nothing that does not count is in it.
    expect(dots.every((d) => d.test.counts_now)).toBe(true)
    expect(dots.some((d) => d.speed > 3 && d.gain > 0)).toBe(false)
  })

  it('keeps every test that does not count apart, with its reason', () => {
    const rest = apart(q(tested))
    expect(rest.length + counting(q(tested)).length).toBe(q(tested).tests.length)
    expect(rest.every((t) => t.not_counted !== null)).toBe(true)
    const reasons = reasonsOf(rest)
    expect(reasons.map((r) => r.reason)).toEqual(['older_physics', 'older_way', 'variant'])
    expect(reasons.reduce((s, r) => s + r.tests.length, 0)).toBe(rest.length)
  })

  it('shows no repeat of a test that did not pass', () => {
    const now = q(passedNow)
    const failed = { ...now, tests: now.tests.map((t) => ({ ...t, reached_both: false })) }
    expect(dotsOf(failed).dots.some((d) => d.kind === 'repeat')).toBe(false)
  })

  it('says how many tests have no mark in the chart', () => {
    const rest = apart(q(tested))
    const none = rest.slice(0, 2).map((t) => ({ ...t, speed_over_drift: null, steering_gain_mm: null, bodies: 0 }))
    expect(notDrawn(rest)).toBeNull()
    expect(notDrawn([...rest, ...none])).toBe('2 more tests have no values, because no body could be tested. They are in the table.')
    expect(notDrawn(none.slice(1))).toBe('1 more test has no values, because no body could be tested. It is in the table.')
    // Without values for another reason, which the page does not know.
    expect(notDrawn([{ ...none[0], bodies: 5 }])).toBe('1 more test has no values. It is in the table.')
  })

  it('shows the repeats beside a test that passed', () => {
    const { dots } = dotsOf(q(passedNow))
    expect(dots.filter((d) => d.kind === 'repeat')).toHaveLength(3)
    expect(dots.filter((d) => d.kind === 'world' && d.test.reached_both)).toHaveLength(1)
  })

  it('keeps a test that passed in the drawing when a later one did not', () => {
    const now = q(passedNow)
    const later = { ...passing(now)!, id: 'later', tick: 131072, speed_over_drift: 1, reached_both: false }
    const { dots } = dotsOf({ ...now, tests: [later, ...now.tests] })
    expect(dots.filter((d) => d.test.this_world && d.kind === 'world').map((d) => d.test.tick)).toEqual([131072, 114688])
  })

  it('draws no dot for a world in which no body could be tested, and names it', () => {
    const f = q(nobodyFits)
    expect(dotsOf(f).dots).toHaveLength(0)
    // This world has its own sentence already.
    expect(untestable(f)).toHaveLength(0)
    expect(untestable({ ...f, here: { ...f.here, state: 'tested' } })).toHaveLength(1)
  })

  it('has a hollow dot and a reason for every group that was not chosen by the strict rule', () => {
    const [t] = q(tested).tests
    expect(hollow({ ...t, group_rule: 1 })).toBe(false)
    expect(ruleWords({ ...t, group_rule: 1 })).toBeNull()
    expect(ruleWords({ ...t, group_rule: 3 })).toBe('Too few bodies fit the strict rule, so a looser one was used.')
    expect(hollow({ ...t, group_rule: null })).toBe(true)
    expect(ruleWords({ ...t, group_rule: null })).toBe('The score does not say how the group was chosen.')
    expect(directionWords({ ...t, directions: { tested: 8, positive: 2 } })).toBe('2 of 8 directions steer to food')
  })

  it('has scales that do not make little look like much', () => {
    expect(reachOf([])).toBe(1)
    expect(reachOf([0.0003])).toBe(0.2)
    expect(reachOf([0.185, -0.02])).toBe(0.25)
    expect(reachOf([24.04, -9.6])).toBe(30)
    expect(reachOf([1.9])).toBeGreaterThan(1.9)
    expect([topOf([]), topOf([0.3]), topOf([13.28])]).toEqual([10, 10, 20])
    expect(FLOOR).toBe(0.001)
    expect([speedWords(1.5e-12), speedWords(0.297), gainWords(-0.185), gainWords(-4.964e-6), gainWords(0)]).toEqual(['0.001 or less', '0.297', '\u22120.185', '\u22120.000005', '0'])
  })

  it('needs more than the bar, not as much', () => {
    const f = q(tested)
    const [t] = f.tests
    expect(speedMet(f, { ...t, speed_over_drift: 3 })).toBe('not met')
    expect(speedMet(f, { ...t, speed_over_drift: 3.01 })).toBe('met')
    expect(steeringMet(f, { ...t, steering_gain_mm: 0 })).toBe('not met')
    expect(steeringMet(f, { ...t, steering_gain_mm: null })).toBe('not known')
  })

  it('has a table with every test, also those without a value', () => {
    const rows = tableRows(q(tested).tests)
    expect(rows).toHaveLength(q(tested).tests.length)
    expect(rows.some((r) => r[7] === 'counts now')).toBe(true)
  })

  it('says that no world passes', () => expect(NONE_YET).toBe('Passing: none yet'))
})

describe('a test without values', () => {
  const one = q(tested).tests[0]
  const none = { ...one, speed_over_drift: null, steering_gain_mm: null, directions: null, reached_both: false }
  it('neither passed nor failed', () => {
    expect(tried(none)).toBe(false)
    expect(tableRows([none])[0].slice(1, 4)).toEqual([null, null, null])
    expect(tableRows([none])[0][6]).toBe('not known')
    expect(tried({ ...none, speed_over_drift: 0 })).toBe(true)
  })
  it('names each reservation of the hollow marks once', () => {
    const looser = { ...one, group_rule: 2 }
    const unknown = { ...one, group_rule: null }
    expect(hollowWords([looser, looser, unknown, { ...one, group_rule: 1 }] as typeof one[])).toEqual([
      'Hollow: too few bodies fit the strict rule, so a looser one was used.', 'Hollow: the score does not say how the group was chosen.',
    ])
    expect(hollowWords([{ ...one, group_rule: 1 }])).toEqual([])
  })
})
