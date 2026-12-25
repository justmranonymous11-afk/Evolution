import { describe, expect, it } from 'vitest'
import { MOST_STEP_MS, Stay, Steps } from '../src/app/near'
import { NewestTick } from '../src/app/newest'

describe('time near bodies', () => {
  it('does not count the pause of a hidden page', () => {
    const s = new Steps()
    expect(s.passed(1000)).toBe(0)
    expect(s.passed(1250)).toBe(250)
    expect(s.passed(61_250)).toBe(MOST_STEP_MS)
    expect(s.passed(61_500)).toBe(250)
    // A clock that is set back gives nothing.
    expect(s.passed(60_000)).toBe(0)
  })

  it('begins anew at another place, away from bodies, and when a person takes over', () => {
    const s = new Stay()
    expect(s.step(7, true, 500)).toBe(0)
    expect(s.step(7, true, 500)).toBe(500)
    expect(s.step(7, true, 500)).toBe(1000)
    expect(s.step(8, true, 500)).toBe(0)
    expect(s.step(8, true, 500)).toBe(500)
    expect(s.step(null, true, 500)).toBe(0)
    expect(s.step(8, true, 500)).toBe(0)
    // Time that the page itself spent there is not time in which a person looked.
    const page = new Stay()
    page.step(7, false, 500)
    expect(page.step(7, false, 2900)).toBe(2900)
    expect(page.step(7, true, 500)).toBe(0)
    expect(page.step(7, true, 500)).toBe(500)
    expect(page.step(7, false, 500)).toBe(1000)
  })
})

describe('the newest tick', () => {
  it('is one that the server gave, and never goes back in the same world', () => {
    const t = new NewestTick()
    expect(t.take('status', 100, 'a')).toBe(false)
    expect(t.take('stream', 108.9)).toBe(false)
    expect(t.value).toBe(108)
    // The status is asked less often than frames come.
    expect(t.take('status', 104, 'a')).toBe(false)
    expect(t.value).toBe(108)
  })

  it('starts again with another world', () => {
    const t = new NewestTick()
    t.take('status', 50_000, 'a')
    expect(t.take('status', 30, 'b')).toBe(true)
    expect(t.value).toBe(30)
    // Without a key the same source going back says the same.
    t.take('stream', 40)
    expect(t.take('stream', 2)).toBe(true)
    expect(t.value).toBe(2)
  })
})
