import { describe, expect, it } from 'vitest'
import { describeLink, type LinkReading } from '../src/hud/link'
import { WorldClock } from '../src/net/clock'

const live: LinkReading = { state: 'live', fault: null, missing: false, met: true, age: 0.4, ticksPerSecond: 1, behind: 1.3 }

describe('link line', () => {
  it('calls a picture live only while it is close to the world', () => {
    expect(describeLink(live)).toEqual({ lamp: 'live', text: 'Live, 1.0 ticks/s' })
    expect(describeLink({ ...live, behind: 138 })).toEqual({ lamp: 'waiting', text: 'Behind by 138 ticks' })
    // At full speed one burst of frames is a fraction of a second.
    expect(describeLink({ ...live, ticksPerSecond: 512, behind: 190 }).lamp).toBe('live')
    expect(describeLink({ ...live, ticksPerSecond: 512, behind: 5000 }).text).toBe('Behind by 5,000 ticks')
    expect(describeLink({ ...live, ticksPerSecond: null }).text).toBe('Live')
  })

  it('names a paused world, a silent stream and a missing world', () => {
    expect(describeLink({ ...live, ticksPerSecond: 0, age: 400, behind: 0 }).text).toBe('Connected, world is paused')
    expect(describeLink({ ...live, age: 42, behind: 1 }).text).toBe('Connected, last frame 42 s ago')
    expect(describeLink({ ...live, ticksPerSecond: 0.1, age: 12 }).lamp).toBe('live')
    expect(describeLink({ ...live, state: 'lost', missing: true }).text).toBe('The server has no such world')
    expect(describeLink({ ...live, state: 'lost', met: false }).text).toBe('Cannot connect, retrying')
    expect(describeLink({ ...live, state: 'lost' }).text).toBe('Connection lost, retrying')
    expect(describeLink({ ...live, state: 'refused', fault: 'cell limit' }).text).toBe('Stream refused: cell limit')
  })
})

describe('world clock', () => {
  it('measures speed over a long window and says nothing before that', () => {
    const c = new WorldClock(0)
    expect(c.tickAt(0)).toBeNull()
    c.record(100, 0)
    c.record(103, 3000)
    expect(c.ticksPerSecond).toBeNull()
    expect(c.tickAt(9000)).toBe(103)
    for (let s = 5; s <= 300; s += 5) c.record(100 + s, 1000 * s)
    expect(c.ticksPerSecond).toBeCloseTo(1, 9)
    expect(c.tickAt(304_000)).toBeCloseTo(404, 9)
    // A server that stopped answering is not run ahead for ever.
    expect(c.tickAt(10_000_000)).toBeCloseTo(415, 9)
  })

  it('starts over after a rewind', () => {
    const c = new WorldClock(0)
    c.record(5000, 0)
    c.record(5100, 10_000)
    c.record(40, 15_000)
    expect(c.ticksPerSecond).toBeNull()
    expect(c.tickAt(15_000)).toBe(40)
  })

  it('knows a world the server does not have', () => {
    const c = new WorldClock(7)
    expect(c.missing).toBe(false)
    c.heads = [{ id: 0, name: 'canonical', tick: 5 }]
    expect(c.missing).toBe(true)
    expect(c.name).toBe('')
  })
})
