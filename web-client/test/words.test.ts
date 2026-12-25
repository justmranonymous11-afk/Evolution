import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import {
  anotherWords, bodyLine, emptyLine, foundersLine, GOES_ON, goneWords, heldLine, lineLine, planetSize, preparedDetail, preparedLine, preparedRows, timeLine, visitsLine,
} from '../src/app/words'
import { describe as inWords, exposureWords, lightWords, movedWords } from '../src/app/description'
import { motionWords } from '../src/hud/card'
import { readingMs } from '../src/hud/narration'
import type { Fate, OrganismDetail, Status } from '../src/net/api'
import type { Answer } from '../src/net/contract'
import type { PlanetState } from '../src/model/types'
import { CELLS } from '../src/geo/icosphere'

const answer = <T>(name: string): T =>
  (JSON.parse(readFileSync(new URL(`./fixtures/observatory/${name}.json`, import.meta.url), 'utf8')) as { answer: T }).answer

describe('sentences of the first minute', () => {
  it('says how large the planet is', () => {
    expect(planetSize(80)).toBe('This planet is 160 metres across. You could walk around it in six minutes.')
    expect(planetSize(13)).toBe('This planet is 26 metres across. You could walk around it in one minute.')
  })

  it('says who placed the first cells only when the server knows', () => {
    const s = answer<Status>('status.running')
    expect(foundersLine(s.founders)).toBe('People wrote this planet’s physics and placed 16 single cells. Nobody has designed a body since.')
    expect(foundersLine(answer<Status>('status.prepared').founders)).toBeNull()
    expect(foundersLine(null)).toBeNull()
  })

  it('counts who is there, and leaves the dormant out until they are counted', () => {
    expect(heldLine({ tick: 46_484, living: 8167, dormant: 49_557 })).toBe('At tick 46,484 of its time this planet held 8,167 living bodies and 49,557 dormant ones.')
    expect(heldLine({ tick: 46_484, living: 1, dormant: 1 })).toBe('At tick 46,484 of its time this planet held 1 living body and 1 dormant one.')
    expect(heldLine({ tick: 46_484, living: 8167, dormant: null })).toBe('At tick 46,484 of its time this planet held 8,167 living bodies.')
    expect(heldLine(null)).toBeNull()
  })

  it('tells the story of the prepared world that is open, and of no other', () => {
    const { items } = answer<Answer<'GET /api/prepared'>>('prepared.one_open')
    expect(preparedLine(items, 'lip-eruption')).toBe('This is a prepared world. People started an eruption here at tick 200,001 to see what follows.')
    // One is marked open, but the world on screen has another name.
    expect(items.some((p) => p.state === 'open')).toBe(true)
    expect(preparedLine(items, 'evolved-40k')).toBeNull()
  })

  it('says once what a prepared world lacks', () => {
    const { items } = answer<Answer<'GET /api/prepared'>>('prepared.one_open')
    const of = (name: string): string => preparedDetail(items.find((p) => p.name === name) as typeof items[number])
    expect(of('snowball-glacier')).toBe('This prepared world has not been made yet.')
    expect(of('viral-2c')).toBe("This prepared world has not been made yet. The stored file has an old format. It must be made again with today's physics.")
    expect(of('bolide-impact')).toBe('Paused at tick 200,257')
  })

  it('puts the prepared worlds that open first, and the others into one row', () => {
    const { items } = answer<Answer<'GET /api/prepared'>>('prepared.one_open')
    const rows = preparedRows(items)
    const opens = items.filter((p) => p.state === 'open' || p.state === 'ready')
    const missing = items.filter((p) => !opens.includes(p))
    expect(rows.slice(0, opens.length).map((r) => r.world)).toEqual(opens)
    expect(rows).toHaveLength(opens.length + 1)
    expect(rows.at(-1)).toEqual({ title: `${missing.length} prepared worlds have not been made yet.`, detail: `${missing.map((p) => p.label).join(', ')}.`, world: null })
    // One alone keeps its name and what is missing.
    expect(preparedRows([missing[0]])).toEqual([{ title: missing[0].label, detail: preparedDetail(missing[0]), world: null }])
    expect(preparedRows([])).toEqual([])
  })

  it('has words for an empty planet', () => {
    expect(emptyLine({ tick: 9000, living: 0, dormant: 12 })).toBe('Nothing is awake on this planet at tick 9,000. 12 dormant bodies remain.')
    expect(emptyLine({ tick: 9000, living: 0, dormant: 0 })).toBe('Nothing is alive here.')
    // Without a count of the dormant nobody can say that nothing is alive.
    expect(emptyLine({ tick: 9000, living: 0, dormant: null })).toBe('Nothing is awake on this planet at tick 9,000.')
    expect(emptyLine({ tick: 9000, living: 3, dormant: 0 })).toBeNull()
    expect(heldLine({ tick: 9000, living: 0, dormant: 0 })).toBeNull()
  })

  it('names a body, its age in its own time, and how fast the computer is', () => {
    expect(bodyLine(88_404, 13, 0.0601)).toBe('Organism 88,404. 13 parts, 6 cm long.')
    expect(bodyLine(7, 1, 0.004)).toBe('Organism 7. 1 part, 4 mm long.')
    expect(timeLine(10_416, 10_000, 12.8)).toBe('It has lived for 13 seconds of its own time. One such second takes 2.5 seconds to watch.')
    expect(timeLine(10_416, 10_000, 512)).toBe('It has lived for 13 seconds of its own time. It lives 16 times faster than you do.')
    expect(timeLine(10_416, 10_000, null)).toBe('It has lived for 13 seconds of its own time.')
    // Without the tick of its birth there is nothing to say about its age.
    expect(timeLine(10_416, null, 12.8)).toBeNull()
    expect(timeLine(10_416, null, 512)).toBe('It lives 16 times faster than you do.')
  })

  it('says who looked here before, without a log that nobody has heard of', () => {
    const place = answer<Answer<'GET /api/looks/{world}/{cell}'>>('looks.place_unseen')
    expect(visitsLine(place)).toMatch(/^Nobody has looked at this place since visits were first counted, on \d+ \w+ \d{4}\.$/)
    expect(visitsLine({ ...place, visits: 3, last_utc: '2026-12-24T10:00:00Z' })).toBe('People have looked at this place in 3 earlier visits. The last was on 24 December 2026.')
    expect(visitsLine({ ...place, visits: 1, last_utc: null })).toBe('People have looked at this place in 1 earlier visit.')
    expect(visitsLine(null)).toBeNull()
  })

  it('counts the parents on record', () => {
    expect(lineLine(29)).toBe('Behind this body is a line of parents without a gap. 29 of them are on record.')
    expect(lineLine(0)).toBeNull()
    expect(lineLine(null)).toBeNull()
  })

  it('says by its name what became of a body that has left the picture', () => {
    const dead = answer<Fate>('fate.dead')
    expect(goneWords(dead.id, dead)).toMatch(/^Organism [\d,]+ died at tick [\d,]+: .+\. It left /)
    expect(goneWords(5300, answer<Fate>('fate.dormant'))).toBe('Organism 5,300 is dormant. It has the same number and may wake.')
    expect(goneWords(5300, null)).toBe('Organism 5,300 is not awake.')
  })

  it('says that the first body died only when it did', () => {
    expect(anotherWords('dead')).toBe('The body chosen for you died on the way down. This is another one.')
    expect(anotherWords('dormant')).toBe('The body chosen for you fell dormant on the way down. This is another one.')
    for (const unknown of ['unknown', null]) expect(anotherWords(unknown)).toBe('The body chosen for you is no longer awake. This is another one.')
  })

  it('leaves time to read', () => {
    expect(readingMs(GOES_ON)).toBe(2200 + 9 * 280)
    expect(GOES_ON).toBe('This world goes on whether anybody looks or not.')
  })
})

describe('card', () => {
  const d = answer<OrganismDetail>('organism.carried')
  it('says how it moves, and that most of the way down is sinking', () => {
    expect(motionWords({ ...d, own_speed_mm_s: 0.02, drift_speed_mm_s: 41, holds_bed: false }, -14))
      .toEqual(['While pushing, it moves 0.02 mm/s against the water.', 'The water carries it at 41 mm/s.', 'It sinks at 14 mm/s.'])
    expect(motionWords({ ...d, own_speed_mm_s: 0, drift_speed_mm_s: 0, holds_bed: true }, -14))
      .toEqual(['It is not pushing.', 'It holds on to the bed.'])
  })

  it('says nothing about speed on a server that does not send it', () => {
    const { own_speed_mm_s: _own, drift_speed_mm_s: _drift, ...old } = d
    expect(motionWords(old, 0.3)).toEqual([])
    expect(motionWords(null, null)).toEqual([])
  })
})

describe('description', () => {
  it('says of how many bodies the movement is known', () => {
    expect(movedWords({ moved: 0, of: 4 }, 4)).toBe('None of them moved by a tenth of its length in the last second of this world.')
    expect(movedWords({ moved: 1, of: 4 }, 4)).toBe('1 of them moved by more than a tenth of its length in the last second of this world, with the water or by itself.')
    expect(movedWords({ moved: 2, of: 3 }, 4)).toBe('2 of those moved by more than a tenth of their length in the last second of this world, with the water or by themselves. This is known of 3 of the 4.')
  })

  it('tells light and dark', () => {
    expect(lightWords(0.5, false)).toBe('The star stands 30\u00b0 above the horizon.')
    expect(lightWords(-0.5, true)).toBe('It is night; the star is 30\u00b0 below the horizon. The lamp is on. It belongs to the camera and does not touch the world.')
  })

  it('says that a dark place is exposed longer', () => {
    expect(exposureWords(1.2)).toBeNull()
    expect(exposureWords(2.04)).toBe('The picture is exposed 2.0 times longer than land at noon would need.')
    expect(exposureWords(12.4)).toBe('The picture is exposed 12 times longer than land at noon would need.')
    expect(exposureWords(0.4)).toBe('The picture is exposed 2.5 times shorter than land at noon would need.')
  })

  it('is made of streamed values only', () => {
    const flat = (v: number): Float32Array => new Float32Array(CELLS).fill(v)
    const planet = {
      seaLevelM: 0,
      fields: {
        elevationM: new Float64Array(CELLS).fill(-6), temperatureK: flat(293.15), iceM: flat(0), biomass: flat(0), cloudTau: flat(0),
        albedo: flat(0), precipMmH: flat(0), currentMs: new Float32Array(2 * CELLS).fill(0.1), windMs: new Float32Array(2 * CELLS),
      },
    } as unknown as PlanetState
    const words = inWords({
      planet, subsolar: [1, 0, 0], radiusM: 80, dir: [1, 0, 0], distanceM: 0.4, close: true, tick: 46_484, bodies: 1,
      inView: [{ id: 88_404, parts: 13, away: 0.4 }], lamp: false, longer: 16, moved: { moved: 0, of: 1 },
    }).join(' ')
    expect(words).toContain('sea bed under 6 m of water. 20.0 \u00b0C. Current 14 cm/s.')
    expect(words).toContain('1 body is awake in this place. 1 in the picture. The nearest is organism 88,404, 13 parts, 40 cm away.')
    expect(words).toContain('The picture is exposed 16 times longer than land at noon would need.')
    expect(words).not.toMatch(/creature|animal/)
  })
})
