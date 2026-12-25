import { describe, expect, it } from 'vitest'
import { FIGURE_KEYS } from '../../src/net/contract'
import { logarithmic, linear, roundRange, roundTicks } from '../../src/draw/scale'
import { readable, readAt } from '../../src/draw/plot'
import { FIGURE_LABELS } from '../../src/sheets/figure'
import { type About, byStanding, missingDescriptions, originWords, rawAddress, unitValue } from '../../src/sheets/method'
import { mayChange } from '../../src/sheets/states'
import { counted, percent, replaced, sentence } from '../../src/sheets/words'
import about from '../fixtures/observatory/about.server.json'

const a = about.answer as unknown as About

describe('the method sheet', () => {
  it('has a name for every number', () => {
    expect(Object.keys(FIGURE_LABELS).sort()).toEqual([...FIGURE_KEYS].sort())
    expect(new Set(Object.values(FIGURE_LABELS)).size).toBe(FIGURE_KEYS.length)
  })
  it('lists the failures first and counts them as the report does', () => {
    const order = byStanding(a.checks.items).map((i) => i.standing)
    expect(order).toEqual([...order].sort((x, y) => ['fail', 'open', 'pass'].indexOf(x) - ['fail', 'open', 'pass'].indexOf(y)))
    expect(originWords(a)).toMatch(/^A computer model with rules written by people\. The planet is small on purpose; scale factors: planet radius 80 m, .+\. 68 of 78 checks pass, 9 fail, 1 is open\.$/)
  })
  it('links to the raw answer only when every part of the address is known', () => {
    expect(rawAddress('/api/organism/{world}/{id}', { world: 0, id: 73166 })).toBe('api/organism/0/73166')
    expect(rawAddress('/api/organism/{world}/{id}', { world: 0, id: undefined })).toBeNull()
    expect(rawAddress('the picture stream', {})).toBeNull()
  })
  it('knows which descriptions are missing', () => {
    const known = a.figures[0].key
    expect(missingDescriptions(a, [known])).toEqual([])
    expect(missingDescriptions({ ...a, figures: [] }, [known])).toEqual([known])
  })
  it('writes units as people do', () => {
    expect(unitValue(9.81, 'm/s2')).toBe('9.81 m/s\u00b2')
    expect(unitValue(16384, 'ticks')).toBe('16,384 ticks')
  })
})

describe('words', () => {
  it('never round a share to nothing or to everything', () => {
    expect(percent(1, 1000)).toBe('fewer than 1')
    expect(percent(999, 1000)).toBe('more than 99')
    expect(percent(0, 1000)).toBe('0')
    expect(percent(1000, 1000)).toBe('100')
    expect(percent(94, 100)).toBe('94')
  })
  it('count one and many', () => {
    expect(counted(1, 'step')).toBe('1 step')
    expect(counted(1200, 'step')).toBe('1,200 steps')
  })
  it('take pieces at their places', () => {
    expect(sentence('At tick {t}: {n} parts.', { t: '5', n: '9' }).join('')).toBe('At tick 5: 9 parts.')
    const piece = (text: string): Node => text as unknown as Node
    expect(replaced('It left 7 living and 7 dormant descendants.', [['7', piece('A')], ['7', piece('B')]])).toEqual(['It left ', 'A', ' living and ', 'B', ' dormant descendants.'])
    expect(replaced('Nothing here.', [['7', piece('A')]])).toEqual(['Nothing here.'])
  })
})

describe('asking again', () => {
  it('is offered only when the answer may change', () => {
    const refusal = (code: string, text_key: string): Parameters<typeof mayChange>[0] =>
      ({ state: 'refused', refusal: { code, text_key, text: '', values: {} } }) as unknown as Parameters<typeof mayChange>[0]
    expect(mayChange({ state: 'offline' })).toBe(true)
    expect(mayChange(refusal('offline', 'record_offline'))).toBe(true)
    expect(mayChange(refusal('not_found', 'not_on_record'))).toBe(false)
  })
})

describe('scales', () => {
  it('have round marks inside the range', () => {
    expect(roundTicks(0, 100, 5)).toEqual([0, 20, 40, 60, 80, 100])
    const [low, high] = roundRange([123, 8167], { zero: true })
    expect(low).toBe(0)
    expect(high).toBeGreaterThanOrEqual(8167)
    const s = linear(0, 10, 100, 0, 5)
    expect([s(0), s(5), s(10)]).toEqual([100, 50, 0])
    const l = logarithmic(0.01, 100, 0, 400)
    expect(l(1)).toBeCloseTo(200, 6)
  })
})

describe('reading a chart', () => {
  const marks: Parameters<typeof readable>[0] = [
    { kind: 'line', name: 'yours', points: [[1, 5], [2, null], [3, 7]] },
    { kind: 'band', name: 'other runs', points: [[1, 4, 6], [3, 5, 9]] },
  ]
  it('gives every curve at one place, and nothing for a gap', () => {
    expect(readable(marks)).toEqual([1, 3])
    const o = { x: { label: 'Tick', low: 0, high: 3 }, y: { label: 'Living', low: 0, high: 9 }, marks }
    expect(readAt(o, 3)).toEqual(['3', 'yours: 7', 'other runs: 5 to 9'])
    expect(readAt(o, 2)).toEqual(['2'])
  })
})
