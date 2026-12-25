import { describe, expect, it } from 'vitest'
import type { Entry } from '../../src/net/contract'
import { type Specimen, statusWords } from '../../src/sheets/collection'
import {
  ABOUT_KEY, checkWords, dayWords, deletedWords, directionWords, EMPTY, entryWords, HEAD, HEAD_ONE, joinedDays, KIND_WORDS, type LogPage, measureValue, nobodyWrote,
  rowsOf, waitsUnseen,
} from '../../src/sheets/log_model'
import { changedOne, drawnOf, followedWords, LITTLE, mostDeaths, sameWords, type Since, sinceWords, STILL_KEPT } from '../../src/sheets/since_model'
import { LOG_AWAY } from '../../src/sheets/states'
import broken from '../fixtures/observatory/log_check.broken.json'
import holds from '../fixtures/observatory/log_check.holds.json'
import lots from '../fixtures/observatory/log.lots.json'
import newest from '../fixtures/observatory/log.newest.json'
import continued from '../fixtures/observatory/since.continued.json'
import fromZero from '../fixtures/observatory/since.from_zero.json'
import little from '../fixtures/observatory/since.little_changed.json'
import nothing from '../fixtures/observatory/since.no_time_passed.json'
import two from '../fixtures/observatory/collection.two.json'

const page = newest.answer as unknown as LogPage
const entry = (seq: number): Entry => page.entries.find((e) => e.seq === seq) as Entry
const since = (f: { answer: unknown }): Since => f.answer as Since

describe('the entries of the log', () => {
  it('have one sentence each', () => {
    expect(page.entries.map((e) => `${e.seq} ${e.kind}: ${entryWords(e).replaceAll('\u00a0', ' ')}`)).toMatchInlineSnapshot(`
      [
        "477 correction: About entry 469: The place of this note was wrong. It is the next one to the north.",
        "476 test: Swim test: 0.297 times drift, steering gain −0.185 mm, 25 bodies. Not passed.",
        "475 result: Plan 474: Outside the range of the others. A hint, not a finding.",
        "474 plan: If a great eruption happens at tick 40,000, then after 16,384 ticks there will be fewer living bodies than without it.",
        "473 outcome: Cannot be answered. The world stopped at tick 96,256.",
        "472 outcome: It was fewer: 4,702, from 5,569. 7 of 13 expected this. The guess “nothing changes” was wrong.",
        "471 prediction: A person expects fewer living bodies at tick 90,112 than at tick 81,920 (5,569).",
        "470 note: A note.",
        "469 note: A note about entry 468.",
        "468 note: A note.",
        "467 specimen: Specimen 2: organism 67,303 was kept.",
        "466 specimen: Specimen 1: organism 88,871 was kept.",
        "465 watch: Watch 17 of organism 88,938. A person said: it moved by itself. The instrument: 0 mm by its own force. They disagree.",
        "464 watch: Watch 17 was opened on organism 88,938.",
        "442 watch: Watch 16 was opened on organism 85,370.",
        "413 watch: Watch 15 was opened on organism 90,688.",
      ]
    `)
  })

  it('say of a secret of the day whether its draws can be checked', () => {
    const [next, first] = (lots.answer as unknown as LogPage).entries
    const words = (e: Entry): string => entryWords(e).replaceAll('\u00a0', ' ')
    expect(words(first)).toBe('On 25 December 2026 the bodies for watches are drawn with a new secret. This entry has its hash.')
    expect(words(next)).toMatch(/ The secret of 25 December 2026 is out: anybody can now check which bodies were drawn that day\.$/)
    const lost = { ...next, data: { ...next.data, ended: { seq: 1, day_utc: '2026-12-25', secret: null } } } as Entry
    expect(words(lost)).toMatch(/ The secret of 25 December 2026 was lost, so nobody can check which bodies were drawn that day\.$/)
  })

  it('call nobody wrong and say what people and the instrument say', () => {
    const w = entry(465)
    expect(w.kind === 'watch' && w.data.disagree && entryWords(w).replaceAll('\u00a0', ' ')).toBe('Watch 17 of organism 88,938. A person said: it moved by itself. The instrument: 0 mm by its own force. They disagree.')
  })

  it('say of an answer that came too late that it does not count', () => {
    const w = entry(465) as Extract<Entry, { kind: 'watch' }>
    expect(entryWords({ ...w, data: { ...w.data, late: true } })).toMatch(/ They disagree\. The answer came too late to count\.$/)
    expect(entryWords(w)).not.toContain('late')
  })

  it('are nobody\'s while there is only the secret of the day', () => {
    const l = lots.answer as unknown as LogPage
    const first = { ...l, total: 1, entries: l.entries.slice(1), look_days: [] }
    expect(nobodyWrote(first)).toBe(true)
    // More entries than the page shows: looks, or whatever is not on it.
    expect(nobodyWrote(l)).toBe(false)
    expect(nobodyWrote(page)).toBe(false)
    expect(HEAD_ONE).toBe('{total} entry since {date}. Nothing is removed: corrections are new entries.')
  })

  it('do not promise looks in the file, and say when deleted words are still on a disk', () => {
    expect(ABOUT_KEY).toContain('Nobody can tell whose they were, so they are not in the file.')
    expect(deletedWords({ deleted: 0, cleared: false })).toBe('There were no words of yours in the log.')
    const plain = 'The words of 3 entries are deleted. The entries stay, and the chain still holds.'
    expect(deletedWords({ deleted: 3, cleared: true })).toBe(plain)
    expect(deletedWords({ deleted: 3, cleared: null })).toBe(plain)
    expect(deletedWords({ deleted: 3, cleared: false })).toMatch(/still holds\. Somebody was reading the log at that moment, so a file on the server's disk still has the words\./)
  })

  it('show a waiting note only to its writer', () => {
    const note = entry(468)
    expect(waitsUnseen(note)).toBe(false)
    expect(waitsUnseen({ ...note, mine: false })).toBe(true)
  })

  it('stand under the looks of their day', () => {
    const rows = rowsOf(page.entries, [...page.look_days, { day_utc: '2026-12-23', looks: 1, places: 1 }])
    expect('day' in rows[0] && rows[0].day.day_utc).toBe('2026-12-25')
    expect(rows).toHaveLength(page.entries.length + 2)
    expect('day' in rows[rows.length - 1]).toBe(true)
    expect(dayWords({ day_utc: '2026-12-23', looks: 1, places: 1 })).toBe('1 look at 1 place.')
    expect(joinedDays([page, page])).toHaveLength(page.look_days.length)
  })

  it('have the kinds, the header and the empty words of the plan', () => {
    expect(Object.keys(KIND_WORDS)).toEqual(['lot', 'look', 'watch', 'specimen', 'note', 'prediction', 'outcome', 'plan', 'result', 'test', 'correction'])
    expect(HEAD).toBe('{total} entries since {date}. Nothing is removed: corrections are new entries.')
    expect(EMPTY).toBe('The log is empty. The first entry could be yours.')
    expect(LOG_AWAY).toBe('The log does not answer.')
  })

  it('say what the check of the chain found', () => {
    expect(checkWords(holds.answer as never)).toMatch(/^The chain holds\. All [\d,]+ entries were computed again/)
    expect(checkWords(broken.answer as never)).toMatch(/^The chain does not hold\. Entry [\d,]+ is the first/)
  })

  it('write measures with their units', () => {
    expect(directionWords('more', 'living')).toBe('more living bodies')
    expect(directionWords('more', 'largest_family_share')).toBe('a higher share of the largest family')
    expect(measureValue(0.1234, 'largest_family_share')).toBe('12 %')
    expect(measureValue(0.297, 'swim_speed')).toBe('0.297 times drift')
  })
})

describe('since you were last here', () => {
  it('says four sentences at most, in the order of the plan', () => {
    expect(sinceWords(since(fromZero)).map((s) => s.text)).toMatchInlineSnapshot(`
      [
        "1,100 were born and 502 died. Most deaths: out of energy, 86 %.",
        "Everyone here now comes from 3,194 of the 3,685 who were here when you left.",
        "Organism 2,442 died at tick 8,200. Its line has ended.",
      ]
    `)
    expect(sinceWords(since(continued)).map((s) => s.text)).toMatchInlineSnapshot(`
      [
        "3,800 were born and 904 died.",
        "Everyone here now comes from 55,921 of the 56,611 who were here when you left.",
        "Organism 79,644 woke between tick 40,512 and tick 40,576.",
      ]
    `)
    expect(sinceWords(since(little)).map((s) => s.text)).toMatchInlineSnapshot(`
      [
        "686 were born and 230 died. Most deaths: old age, 82 %.",
        "Everyone here now comes from 58,830 of the 59,051 who were here when you left.",
        "Organism 88,871, which you looked at or kept, now has 1 living and 2 dormant descendants.",
        "Little changed. That is a result too.",
      ]
    `)
    expect(sinceWords(since(nothing)).map((s) => s.text)).toEqual(['No tick has passed in this world since then.'])
    expect(LITTLE).toBe('Little changed. That is a result too.')
    expect(STILL_KEPT).toBe('What you kept is still in the collection.')
  })

  it('names a cause only when the deaths of unknown cause could not change it', () => {
    const s = since(continued)
    expect(mostDeaths(s)).toBeNull()
    expect(mostDeaths({ ...s, causes: [{ cause: 'senescence', count: 800 }, { cause: 'not_recorded', count: 100 }] })).toEqual({ cause: 'old age', share: '88' })
    expect(mostDeaths({ ...s, causes: [{ cause: 'senescence', count: 5 }, { cause: 'thermal', count: 5 }] })).toBeNull()
  })

  it('says one thing about a body that was kept or followed, a line that ended first', () => {
    const { followed } = since(fromZero)
    expect(followedWords(changedOne(followed)!)).toBe('Organism 2,442 died at tick 8,200. Its line has ended.')
    expect(followedWords(followed[1])).toBe('Organism 91 died at tick 8,200. 13 descendants live.')
    // Its line goes on in dormant bodies too: "0 descendants live" alone would sound like its end.
    const left = (living: number, dormant: number): string => followedWords({ ...followed[1], descendants: { ...followed[1].descendants, living, dormant } })
    expect(left(0, 1)).toBe('Organism 91 died at tick 8,200. 1 descendant is left, dormant.')
    expect(left(0, 4)).toBe('Organism 91 died at tick 8,200. 4 descendants are left, dormant.')
    expect(left(1, 1)).toBe('Organism 91 died at tick 8,200. 1 living and 1 dormant descendants are left.')
    expect(changedOne(followed.slice(2))).toBeNull()
    expect(followedWords({ ...followed[2], state: 'dormant' })).toBe('Organism 201 is dormant now. It keeps its number and may wake.')
    expect(followedWords({ ...followed[2], state: 'awake', woke_between: [8192, 8256] })).toBe('Organism 201 woke between tick 8,192 and tick 8,256.')
    // A server that does not say when.
    expect(followedWords({ ...followed[2], state: 'awake', woke_between: null })).toBe('Organism 201 is awake again.')
  })

  it('says how the bodies of this browser do when nothing became of them', () => {
    const { followed: [, , one] } = since(fromZero)
    const body = (id: number, living: number, dormant: number, state: typeof one.state = 'awake'): typeof one =>
      ({ ...one, id, state, changed: false, line_ended: false, descendants: { ...one.descendants, living, dormant } })
    expect(sameWords([body(90_552, 0, 0), body(85_370, 505, 996, 'dormant')])).toBe('Of 2 bodies you looked at or kept, organism 85,370 has the most descendants now: 505 living and 996 dormant.')
    expect(sameWords([body(85_370, 1, 0)])).toBe('Organism 85,370, which you looked at or kept, now has 1 living and 0 dormant descendants.')
    expect(sameWords([body(90_552, 0, 0)])).toBe('Organism 90,552, which you looked at or kept, is still awake. It has no descendants so far.')
    expect(sameWords([body(7, 0, 0, 'dead'), body(8, 0, 0, 'dormant')])).toBe('Organism 8, which you looked at or kept, is still dormant. It has no descendants so far.')
    // Nothing is left of any of them, and that was so before.
    expect(sameWords([body(7, 0, 0, 'dead')])).toBeNull()
    expect(sameWords([])).toBeNull()
    // News comes first.
    expect(sinceWords({ ...since(fromZero), followed: [body(5, 9, 9), { ...body(6, 0, 0, 'dormant'), changed: true }] }).find((s) => s.rule === 'followed')?.text)
      .toBe('Organism 6 is dormant now. It keeps its number and may wake.')
  })

  it('draws both columns to one scale and the lines only from the part that remains', () => {
    const s = since(fromZero)
    const d = drawnOf(s)
    expect(d.right).toBe(1)
    expect(d.left).toBeCloseTo(3685 / 4283)
    expect(d.remain).toBeCloseTo(3194 / 4283)
    expect(d.strands).toHaveLength(s.survivors.lines.length)
    expect(Math.max(...d.strands.map((t) => t.from))).toBeLessThan(d.remain)
    expect(Math.max(...d.strands.map((t) => t.weight))).toBe(1)
    expect(d.strands[0].weight).toBeGreaterThan(d.strands[d.strands.length - 1].weight)
  })
})

describe('the collection', () => {
  const [a] = two.answer.items as unknown as Specimen[]
  it('says what is known at the last stored copy', () => {
    const at = (s: Partial<NonNullable<Specimen['status']>>): string => statusWords({ ...a, status: { state: 'dead', living: 0, dormant: 0, at_tick: 9, line_ended: false, ...s } as Specimen['status'] })
    expect(at({ living: 12 })).toBe('{living} living descendants')
    expect(at({ living: 1 })).toBe('{living} living descendant')
    expect(at({ dormant: 1200 })).toBe('{living} living descendants, 1,200 dormant')
    expect(at({ line_ended: true })).toBe('Line ended')
    expect(statusWords({ ...a, status: null })).toBe('Its descendants are counted at the next stored copy.')
  })
})
