import { describe, expect, it } from 'vitest'
import type { WatchCounts } from '../../src/net/contract'
import type { Host, Nearby } from '../../src/sheets/host'
import { countLooks, isLook } from '../../src/sheets/looks'
import {
  aboutSeconds, type Answered, beginTick, CHOICES, comparedWords, COUNT, diedBefore, diedWords, DISAGREE, drawWords, firstTick, fromAbove, fromTheSide, type Flat, heightWords, LATE,
  leftOut, limitFrom, limitOf, LIMIT, LOG_AWAY, measuredWords, OFFER, OFFER_HERE, type Opened, passed, pathKey, pathWords, PAUSED, purposeWords, WHY,
} from '../../src/sheets/watch_model'
import { People } from '../../src/net/people'
import answered from '../fixtures/observatory/watch.answered.json'
import opened from '../fixtures/observatory/watch.opened.json'
import look from '../fixtures/observatory/look.stored.json'

const counts = (c: Partial<WatchCounts>): WatchCounts => ({ moved_by_itself: 0, water_carried_it: 0, did_not_move: 0, could_not_tell: 0, died: 0, not_finished: 0, ...c } as WatchCounts)

describe('the words of a watch', () => {
  it('are those of the plan', () => {
    expect(OFFER).toBe('The server picks one living body at random. You watch it for {ticks} ticks{about}, and say what you saw. You do not see any measurements until you have answered.')
    expect(WHY).toBe('An instrument finds what it was told to look for. You may see something nobody thought of measuring.')
    expect(CHOICES.map((c) => `${c.key} ${c.text}`)).toEqual(['1 Yes, by itself', '2 No, the water carried it', '3 It did not move', '4 I could not tell'])
    expect(PAUSED).toBe('The world is paused, so there is nothing to watch.')
    expect(LOG_AWAY).toBe('The log does not answer. You can watch, but it will not be counted.')
    expect(diedWords(41056)).toBe('It died while you were watching, at tick 41,056. That is a complete watch.')
    expect(measuredWords(0.2)).toBe('While pushing, it moved {own} mm against the water. The water carried it {water} mm.')
    expect(measuredWords(0)).toBe('By its own force it moved {own} mm against the water. The water carried it {water} mm.')
    expect(DISAGREE).toBe('You and the instrument disagree. Both are in the log.')
    expect(COUNT).toBe('Watch {number} is in the log. In {moved} of {all} watches a person saw a body move by itself.')
    expect(LIMIT).toBe('If people miss nothing, fewer than {limit} in 100 living bodies move visibly by themselves (95 % limit).')
  })

  it('do not say that the server draws when this page does', () => {
    expect(OFFER_HERE).toBe('This page picks one living body at random. You watch it for {ticks} ticks{about}, and say what you saw.')
    expect(diedBefore(41_000)).toBe('It died at tick 41,000, before you got there.')
  })

  it('say how long it takes only when the speed is known', () => {
    expect(aboutSeconds(256, 13)).toBe(', about 20 seconds')
    expect(aboutSeconds(256, null)).toBe('')
    expect(aboutSeconds(256, 0)).toBe('')
  })

  it('give the limit only when nobody saw one and at least 30 watches tell', () => {
    // 1 - 0.05^(1/212)
    expect(limitOf(counts({ water_carried_it: 200, did_not_move: 12 }))).toBe('1.4')
    expect(limitOf(counts({ water_carried_it: 29 }))).toBeNull()
    expect(limitOf(counts({ water_carried_it: 30 }))).toBe('9.5')
    // Those who could not tell and unfinished watches do not help.
    expect(limitOf(counts({ water_carried_it: 29, could_not_tell: 50, not_finished: 50 }))).toBeNull()
    expect(limitOf(counts({ moved_by_itself: 1, water_carried_it: 200 }))).toBeNull()
  })

  it('say what the count is for until there is a limit', () => {
    expect(purposeWords(counts({ did_not_move: 2 }))).toBe('What this count is for: if 30 different bodies, drawn from all that are awake, have been watched and nobody saw one move by itself, then fewer than 9.5 in 100 living bodies do so visibly, if people miss nothing (95 % limit).')
    expect(purposeWords(counts({ did_not_move: 29 }))).not.toBeNull()
    expect(purposeWords(counts({ did_not_move: 30 }))).toBeNull()
    expect(purposeWords(counts({ did_not_move: 2, moved_by_itself: 1 }))).toBeNull()
    expect(purposeWords(null)).toBeNull()
  })

  it('set what the person said beside what was measured', () => {
    const m = (own_mm: number) => ({ ...(answered.answer as unknown as Answered).measured!, own_mm })
    expect(comparedWords('did_not_move', m(0), false)).toBe('You saw no movement of its own. The instrument measured none either.')
    expect(comparedWords('water_carried_it', m(0.2), false)).toBe('You saw no movement of its own. The instrument measured less than 1 mm.')
    expect(comparedWords('moved_by_itself', m(4), false)).toBe('You saw it move by itself. The instrument measured that too.')
    expect(comparedWords('moved_by_itself', m(0), true)).toBe(DISAGREE)
    expect(comparedWords('did_not_move', m(4), true)).toBe(DISAGREE)
    expect(comparedWords('could_not_tell', m(4), false)).toBe('You could not tell. That is in the log too.')
    expect(comparedWords('did_not_move', null, null)).toBeNull()
    expect(comparedWords('died', m(0), null)).toBeNull()
  })

  it('take the limit from nothing but the watches that were drawn from all', () => {
    // A server without these counts gives no limit, however many watches it has.
    expect(limitOf(null)).toBeNull()
    expect(limitFrom(counts({ water_carried_it: 104, did_not_move: 52 }), counts({ water_carried_it: 118, did_not_move: 61 })))
      .toBe('It is computed from 156 of these 179 watches: those whose body was drawn from all that were awake, each body once.')
    expect(limitFrom(counts({ did_not_move: 40 }), counts({ did_not_move: 40, not_finished: 3 }))).toBeNull()
  })

  it('say that an answer came too late to count', () => {
    expect(LATE).toBe('Your answer came more than 30 minutes after the watch was opened. It is in the log, but it came too late to count.')
  })

  it('print beside the count what it leaves out', () => {
    expect(leftOut(counts({ could_not_tell: 20, not_finished: 9, died: 3 }))).toBe('Not counted here: 20 could not tell, 9 not finished, 3 died while they were watched.')
    expect(leftOut(counts({ water_carried_it: 5 }))).toBeNull()
  })

  it('say sinking on its own, since it is in neither level way', () => {
    expect(heightWords(-972.16)).toBe('It sank {rose} mm.')
    expect(heightWords(3)).toBe('It rose {rose} mm.')
    expect(heightWords(0.9)).toBeNull()
    expect(pathWords((answered.answer as unknown as Answered).measured!)).toBe('Its path: 0 mm by its own force. The water: 79 mm. It sank 972 mm.')
  })

  it('explain only what can be seen in the drawings', () => {
    const key = (body: Flat[], water: Flat[]) => pathKey([{ body, water }]).map(([, words]) => words)
    const drop = 'a drop of water from the same place'
    expect(key([[0, 0], [0.5, 0], [0, 0]], [[0, 0], [0.8, 0]])).toEqual(['start', 'its path', drop])
    expect(key([[0, 0], [0.03, 0]], [[0, 0], [0.8, 0]])).toEqual(['start; its whole path is under this mark', drop])
    expect(key([[0, 0], [0, 0]], [[0, 0], [0.03, 0]])).toEqual(['start; the body and the water moved less than this mark is wide'])
    // Hidden from above, but not from the side: it sank.
    expect(pathKey([{ body: [[0, 0], [0, -5]], water: [[0, 0], [9, 0]] }, { body: [[0, 0], [0, 0]], water: [[0, 0], [9, 0]] }])).toHaveLength(3)
  })

  it('say how the draw can be repeated', () => {
    expect(drawWords(opened.answer.draw)).toBe('It was body 5,915 of the 8,192 that were awake, counted by number. The draw follows from entry 464, tick 40,960 and a secret of the day. Entry 1 has the hash of the secret. The secret itself is put into the log when the day is over, and then anybody can check the draw.')
    // A server without such a secret draws from public numbers alone.
    expect(drawWords({ ...opened.answer.draw, secret_seq: null, secret_hash: null })).toMatch(/The draw follows from entry 464 and tick 40,960, so anybody can repeat it\.$/)
    expect(drawWords({ ...opened.answer.draw, cell: 7 })).toContain('that were awake in that place,')
  })
})

describe('the two ways', () => {
  const m = (answered.answer as unknown as Answered).measured!
  it('keep east and north from above', () => {
    expect(fromAbove(m).body[1]).toEqual([m.body_path_mm[1][0], m.body_path_mm[1][1]])
  })
  it('keep every height and level distance from the side, with the water going to the right', () => {
    const s = fromTheSide(m)
    const last = m.body_path_mm.length - 1
    expect(s.body[last][1]).toBe(m.body_path_mm[last][2])
    expect(s.water[last][0]).toBeGreaterThan(0)
    expect(s.water[last][0]).toBeCloseTo(Math.hypot(m.water_path_mm[last][0], m.water_path_mm[last][1]), 1)
  })
  it('start at the first tick that is measured or later, not at the draw', () => {
    const o = opened.answer as unknown as Opened
    expect(firstTick({ ...o, begin_from_tick: o.draw.tick + 12 })).toBe(o.draw.tick + 12)
    // Nobody was awake there any more, so there is nothing to watch.
    expect(firstTick({ ...o, begin_from_tick: null })).toBeNull()
    // A server from before says neither.
    expect(firstTick({ ...o, begin_from_tick: null, draw: { ...o.draw, secret_seq: null, secret_hash: null } })).toBe(o.draw.tick)
  })
  it('start at the tick the person sees', () => {
    expect(beginTick(100, 90.5)).toBe(100)
    expect(beginTick(100, 110.2)).toBe(111)
    expect([passed(100, 90, 256), passed(100, 228, 256), passed(100, 999, 256)]).toEqual([0, 0.5, 1])
  })
})

describe('quiet looks', () => {
  const near: Nearby = { cell: 7, distance_m: 2, near_ms: 3000, by_person: true }
  it('are near, long enough, and made by a person', () => {
    expect(isLook(near)).toBe(true)
    expect(isLook({ ...near, distance_m: 3.01 })).toBe(false)
    expect(isLook({ ...near, near_ms: 2999 })).toBe(false)
    expect(isLook({ ...near, by_person: false })).toBe(false)
    expect(isLook(null)).toBe(false)
  })

  const world = (mayStore: boolean, key: string | null): { host: Host; see(n: Nearby | null): Promise<void> } => {
    let tell: (n: Nearby | null) => void = () => {}
    const host = { mayStore, world: { value: { id: 0, key } }, near: { follow: (f: (n: Nearby | null) => void) => { tell = f; return () => {} } } } as unknown as Host
    return { host, see: async (n) => { tell(n); await new Promise((r) => setTimeout(r, 5)) } }
  }
  const log = (answer: () => Response): { people: People; bodies: unknown[] } => {
    const bodies: unknown[] = []
    const all = new Map<string, string>()
    const store = { getItem: (k: string) => all.get(k) ?? null, setItem: (k: string, v: string) => void all.set(k, v), removeItem: (k: string) => void all.delete(k) }
    return { bodies, people: new People({ store, base: 'http://here/', fetch: async (_, o) => { bodies.push(JSON.parse(String(o.body))); return answer() } }) }
  }

  it('are stored once for each place and visit', async () => {
    const l = log(() => new Response(JSON.stringify(look.answer)))
    const w = world(true, '211fa1650a6f6237')
    countLooks(w.host, l.people)
    await w.see(near)
    await w.see({ ...near, near_ms: 4000 })
    await w.see({ ...near, cell: 8 })
    await w.see(near)
    expect(l.bodies).toEqual([
      { world: 0, world_key: '211fa1650a6f6237', visit: l.people.visit, cell: 7 }, { world: 0, world_key: '211fa1650a6f6237', visit: l.people.visit, cell: 8 },
    ])
  })

  it('are never stored by a program, nor before the key of the world is known', async () => {
    for (const w of [world(false, '211fa1650a6f6237'), world(true, null)]) {
      const l = log(() => new Response(JSON.stringify(look.answer)))
      countLooks(w.host, l.people)
      await w.see(near)
      expect(l.bodies).toHaveLength(0)
    }
  })

  it('rest for a minute after a server that does not answer', async () => {
    let clock = 0
    const l = log(() => new Response('{}', { status: 404 }))
    const w = world(true, '211fa1650a6f6237')
    countLooks(w.host, l.people, () => clock)
    await w.see(near)
    await w.see({ ...near, cell: 9 })
    expect(l.bodies).toHaveLength(1)
    clock = 61_000
    await w.see({ ...near, cell: 9 })
    expect(l.bodies).toHaveLength(2)
  })
})
