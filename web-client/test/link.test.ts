import { describe, expect, it } from 'vitest'
import { describeLink, type LinkReading } from '../src/hud/link'
import { WorldClock } from '../src/net/clock'

const live: LinkReading = { state: 'live', fault: null, missing: false, met: true, stopped: null, ticksPerSecond: 13, tick: 46_484, behind: 1.3, silentS: 0 }

describe('link line', () => {
  it('calls a picture live only while it is close to the world', () => {
    expect(describeLink(live)).toEqual({ lamp: 'live', text: 'Live, 13 ticks/s' })
    expect(describeLink({ ...live, ticksPerSecond: 1 }).text).toBe('Live, 1.0 ticks/s')
    // Being late is not a fault, so it has a name of its own.
    expect(describeLink({ ...live, behind: 138 })).toEqual({ lamp: 'late', text: 'Picture is 138 ticks old' })
    // At full speed one burst of frames is a fraction of a second.
    expect(describeLink({ ...live, ticksPerSecond: 512, behind: 190 }).lamp).toBe('live')
    expect(describeLink({ ...live, ticksPerSecond: 512, behind: 5000 }).text).toBe('Picture is 5,000 ticks old')
    expect(describeLink({ ...live, ticksPerSecond: null }).text).toBe('Live')
  })

  it('does not call a picture live, or a world paused, when the server has gone silent', () => {
    expect(describeLink({ ...live, silentS: 15 }).lamp).toBe('live')
    const silent = { lamp: 'fault', text: 'No answer from the server for 21 s. The picture is from tick 46,484' }
    expect(describeLink({ ...live, silentS: 21.7 })).toEqual(silent)
    expect(describeLink({ ...live, silentS: 21.7, ticksPerSecond: 0, behind: 0 })).toEqual(silent)
  })

  it('has a sentence for every other state', () => {
    expect(describeLink({ ...live, ticksPerSecond: 0, behind: 0 })).toEqual({ lamp: 'quiet', text: 'The world is paused at tick 46,484' })
    expect(describeLink({ ...live, ticksPerSecond: 0, behind: 0, stopped: 'not a number' }).text).toBe('The world stopped at tick 46,484')
    expect(describeLink({ ...live, state: 'lost', missing: true })).toEqual({ lamp: 'fault', text: 'This server has no such world' })
    expect(describeLink({ ...live, state: 'connecting', met: false })).toEqual({ lamp: 'quiet', text: 'Connecting' })
    expect(describeLink({ ...live, state: 'lost', met: false }).text).toBe('Connecting')
    expect(describeLink({ ...live, state: 'lost' })).toEqual({ lamp: 'fault', text: 'Connection lost, trying again. The picture is from tick 46,484' })
    expect(describeLink({ ...live, state: 'refused', fault: 'cell limit' })).toEqual({ lamp: 'fault', text: 'The stream could not be read: cell limit' })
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

  it('has proof that the world goes on only after a higher tick', () => {
    const c = new WorldClock(0)
    c.record(5000, 0)
    c.record(5000, 5000)
    expect(c.went).toBe(false)
    c.record(5001, 10_000)
    expect(c.went).toBe(true)
  })

  it('has no speed while the world is held', () => {
    const c = new WorldClock(0)
    c.record(5000, 0)
    c.record(5100, 10_000)
    c.heads = [{ id: 0, name: 'x', tick: 5100, stopped: null, prepared: true, paused: true }]
    expect(c.ticksPerSecond).toBe(0)
  })

  it('knows a world the server does not have', () => {
    const c = new WorldClock(7)
    expect(c.missing).toBe(false)
    c.heads = [{ id: 0, name: 'canonical', tick: 5, stopped: null, prepared: false, paused: false }]
    expect(c.missing).toBe(true)
    expect(c.name).toBe('')
  })
})
