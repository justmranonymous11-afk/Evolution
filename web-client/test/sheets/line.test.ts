import { describe, expect, it } from 'vitest'
import type { Line, StopAt } from '../../src/sheets/line_model'
import {
  depthAt, endWords, FASTEST, followWords, joined, noBodies, Run, stepAt, stopsOf, stopWords, storedBodyLabel, threadOf, tickAt,
} from '../../src/sheets/line_model'
import { GENES_UNKNOWN } from '../../src/net/contract'
import { CUTS_PER_S } from '../../src/sheets/host'
import { lineTable } from '../../src/sheets/line'
import cut from './data/line_continued.json'
import zero from './data/line_from_zero.json'
import dormant from '../fixtures/observatory/line.dormant_step.json'
import founder from '../fixtures/observatory/line.founder.json'
import page1 from '../fixtures/observatory/line.founder_page1.json'
import page3 from '../fixtures/observatory/line.founder_page3.json'
import bare from '../fixtures/observatory/line.no_portraits.json'
import record from '../fixtures/observatory/line.record_cut.json'
import vent from '../fixtures/observatory/line.vent_cell.json'

const line = (f: { answer: unknown }): Line => f.answer as Line
const real = (f: { lines: Record<string, unknown> }, follow = 'first'): Line => f.lines[follow] as Line
const ticks = (stops: StopAt[]): number[] => stops.map((s) => s.tick)

describe('the stops of a line', () => {
  it('are now, then one body for every stored copy, newest first', () => {
    const l = real(cut)
    const stops = stopsOf(l)
    expect(stops.map((s) => s.kind)).toEqual(['now', 'copy', 'copy', 'copy', 'end'])
    expect(ticks(stops).slice(1, 4)).toEqual([49152, 40960, 40000])
    for (const s of stops) {
      // Whoever stands in a copy was born by then.
      const step = l.steps[s.step]
      expect(step.id).toBe(s.id)
      if (s.kind === 'copy') expect(step.birth_tick).toBeLessThanOrEqual(s.tick)
    }
  })
  it('end in the copy at tick 0 when the founder stands there, without a stop of its own', () => {
    const stops = stopsOf(real(zero))
    const last = stops[stops.length - 1]
    expect(last).toMatchObject({ kind: 'copy', tick: 0, last: true })
    expect(stops.filter((s) => s.kind === 'end')).toHaveLength(0)
  })
  it('have no end while pages are missing', () => {
    expect(stopsOf(line(page1)).some((s) => s.kind === 'end')).toBe(false)
  })
})

describe('pages', () => {
  it('are joined in order, and one that does not fit is left out', () => {
    const whole = line(founder)
    const parts = [0, 5, 10].map((from): Line => ({
      ...whole, steps: whole.steps.slice(from, from + 5), next_step: from + 5 < whole.steps.length ? from + 5 : null, end: from + 5 < whole.steps.length ? null : whole.end,
    })).filter((p) => p.steps.length > 0)
    expect(joined(parts).steps).toEqual(whole.steps.slice(0, 15))
    expect(joined([line(page1), line(page3)]).steps).toEqual(line(page1).steps)
    const other = { ...parts[1], follow: 'second' as const }
    expect(joined([parts[0], other]).steps).toHaveLength(parts[0].steps.length)
  })
})

describe('what is said', () => {
  const at = (l: Line, kind: StopAt['kind'], i = 0): string[] => stopWords(stopsOf(l).filter((s) => s.kind === kind)[i], l)
  it('names the ancestor in a stored copy', () => {
    expect(at(real(cut), 'copy', 1)).toEqual(['Its ancestor at tick {tick}: organism 87,891, {parts}. {steps} back.', expect.stringMatching(/^It was in place [\d,]+\.$/)])
    expect(at(real(cut), 'copy', 0)).toEqual(['The same body at tick {tick}: organism 114,947, {parts}.', expect.stringMatching(/^It was in place [\d,]+\.$/)])
  })
  it('do not call the place and the light stored when only the body is', () => {
    expect(storedBodyLabel(40_960)).toBe('Tick 40,960. A stored body, not live. The place and the light are of now.')
  })
  it('says that a dormant body cannot be shown', () => {
    const l = line(dormant)
    const s = stopsOf(l).find((o) => o.kind === 'copy' && o.state === 'dormant') as StopAt
    expect(stopWords(s, l)[1]).toMatch(/^It was in place [\d,]+\. Dormant here\. There is no body to show\.$/)
    expect(stopWords(s, l)[0]).not.toContain('{parts}')
  })
  it('calls genes that are not known not known', () => {
    const l = real(cut)
    const [, own, older] = stopsOf(l)
    const lost = { ...l, steps: l.steps.map((s, i) => i === older.step ? { ...s, genome_hash: null, birth_genes: 'unknown' as const } : s) }
    expect(stopWords(older, lost).at(-1)).toBe(GENES_UNKNOWN)
    expect(stopWords(older, l)).not.toContain(GENES_UNKNOWN)
    expect(stopWords(own, lost)).not.toContain(GENES_UNKNOWN)
    const t = lineTable(lost)
    const at = t.columns.indexOf('Genes at birth')
    expect(older.step).toBeGreaterThan(own.step)
    expect([t.rows[own.step][at], t.rows[older.step][at]]).toEqual([l.steps[0].genome_hash?.slice(0, 8), 'not known'])
  })
  it('has the three honest ends', () => {
    expect(endWords(line(founder))[0]).toMatch(/^Organism [\d,]+, tick \{tick\}\. One of \{founders\} single cells placed here by people\.$/)
    expect(endWords(line(founder))[1]).toBe('The line starts here.')
    expect(endWords(line(record)).join(' ')).toBe(`The record of this world starts at tick {tick}. {steps} back are recorded. There were more: organism ${line(record).id.toLocaleString('en')} is generation {generation}.`)
    expect(endWords(line(vent))).toEqual(['This cell formed at a vent at tick {tick}, from chemicals, when nothing else was alive.'])
    expect(endWords(line(page1))).toEqual([])
  })
  it('says which parent is followed, and nothing about births when there are none', () => {
    expect(followWords('first', { with_two_parents: 94, total: 100 })).toBe('This follows the first parent. {share} % of births here have two.')
    expect(followWords('second', { with_two_parents: 0, total: 0 })).toBe('This follows the second parent where there is one.')
  })
  it('says when bodies were not stored', () => {
    const l = line(bare)
    expect(noBodies(l, stopsOf(l))).toMatch(/^Bodies were not stored before tick [\d,]+\.$/)
    expect(noBodies(real(cut), stopsOf(real(cut)))).toBeNull()
    const s = stopsOf(l).find((o) => o.kind === 'copy' && !o.portrait) as StopAt
    expect(stopWords(s, l).at(-1)).toBe(noBodies(l, stopsOf(l)))
  })
})

describe('the thread', () => {
  it('puts every birth at its tick, and no two pictures on each other', () => {
    for (const l of [real(cut), real(cut, 'second'), real(zero), line(record)]) {
      const stops = stopsOf(l)
      const half = 4
      const t = threadOf(l, stops, () => half)
      const births = l.steps.map((s) => t.at(s.birth_tick))
      expect([...births].sort((a, b) => a - b)).toEqual(births)
      t.middles.forEach((m, i) => { if (i > 0) expect(m - t.middles[i - 1]).toBeGreaterThanOrEqual(2 * half - 1e-9) })
      // Time runs evenly.
      expect(t.at(l.tick - 1000) * 3).toBeCloseTo(t.at(l.tick - 3000), 9)
      expect(depthAt(t, stops, 1)).toBeCloseTo(t.at(stops[1].tick), 9)
    }
  })
  it('counts the bodies that go by', () => {
    const { steps } = real(cut)
    expect(stepAt(steps, steps[0].birth_tick).step).toBe(0)
    expect(stepAt(steps, steps[0].birth_tick - 1).step).toBe(1)
    expect(stepAt(steps, 0).step).toBe(steps.length - 1)
    expect(tickAt(stopsOf(real(cut)), 1)).toBe(49152)
  })
})

describe('holding', () => {
  const always = (): boolean => true
  it('goes one stop for a tap', () => {
    const run = new Run()
    run.press()
    run.release()
    let cuts = 0
    for (let ms = 0; ms < 3000; ms += 16) if (run.move(16, 50, always)) cuts++
    expect(cuts).toBe(1)
    expect(run.at).toBe(1)
    expect(run.resting).toBe(true)
  })
  it('never makes more than eight cuts a second, and rests where it was released', () => {
    expect(FASTEST).toBe(CUTS_PER_S)
    const run = new Run()
    run.press()
    const times: number[] = []
    for (let ms = 0; ms < 10_000; ms += 16) if (run.move(16, 500, always)) times.push(ms)
    for (let i = CUTS_PER_S; i < times.length; i++) expect(times[i] - times[i - CUTS_PER_S]).toBeGreaterThanOrEqual(990)
    expect(times.length).toBeGreaterThan(50)
    run.release()
    const { at } = run
    for (let ms = 0; ms < 1000; ms += 16) expect(run.move(16, 500, always)).toBe(false)
    expect(run.at).toBe(at)
    expect(run.resting).toBe(true)
  })
  it('waits before a picture that has not come, and stops at the end', () => {
    const run = new Run()
    run.press()
    for (let ms = 0; ms < 3000; ms += 16) run.move(16, 5, (i) => i < 3)
    expect(run.at).toBe(2)
    for (let ms = 0; ms < 3000; ms += 16) run.move(16, 5, always)
    expect(run.at).toBe(4)
    expect(run.move(16, 5, always)).toBe(false)
  })
})
