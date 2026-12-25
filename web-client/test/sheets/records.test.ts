import { describe, expect, it, vi } from 'vitest'
import { type Fetch, FOR_GOOD, Gone, Records } from '../../src/net/records'
import about from '../fixtures/observatory/about.server.json'
import offline from '../fixtures/observatory/line.refused_offline.json'
import unknown from '../fixtures/observatory/unknown_address.json'

const reply = (answer: unknown, status = 200): Response => new Response(JSON.stringify(answer), { status })

/** A server that answers when told to. */
function server(answer: () => Response): { fetch: Fetch; asked: string[]; signals: AbortSignal[]; release(): void } {
  let go: () => void = () => {}
  const gate = new Promise<void>((resolve) => { go = resolve })
  const asked: string[] = []
  const signals: AbortSignal[] = []
  return {
    asked, signals, release: () => go(),
    async fetch(url, { signal }) {
      asked.push(url)
      signals.push(signal)
      await gate
      return answer()
    },
  }
}

describe('records', () => {
  it('asks once for two callers, and keeps the answer for its time', async () => {
    let clock = 0
    const s = server(() => reply(about.answer))
    s.release()
    const r = new Records({ fetch: s.fetch, now: () => clock, base: 'http://here/sub/' })
    const [a, b] = await Promise.all([r.get('GET /api/about'), r.get('GET /api/about')])
    expect(a).toEqual(b)
    expect(a.state).toBe('answered')
    // Relative to the page, which may lie in a folder.
    expect(s.asked).toEqual(['http://here/sub/api/about'])
    clock = 59_000
    await r.get('GET /api/about')
    expect(s.asked).toHaveLength(1)
    clock = 61_000
    await r.get('GET /api/about', { keep_ms: FOR_GOOD })
    expect(s.asked).toHaveLength(1)
    await r.get('GET /api/about')
    expect(s.asked).toHaveLength(2)
    r.forget()
    await r.get('GET /api/about')
    expect(s.asked).toHaveLength(3)
  })

  it('breaks the request off only when nobody waits for it any more', async () => {
    const s = server(() => reply(about.answer))
    const r = new Records({ fetch: s.fetch, base: 'http://here/' })
    const first = new AbortController()
    const second = new AbortController()
    const a = r.get('GET /api/about', { signal: first.signal })
    const b = r.get('GET /api/about', { signal: second.signal })
    first.abort()
    await expect(a).rejects.toBeInstanceOf(Gone)
    expect(s.signals[0].aborted).toBe(false)
    second.abort()
    await expect(b).rejects.toBeInstanceOf(Gone)
    expect(s.signals[0].aborted).toBe(true)
    s.release()
    // Whoever asks now gets an answer of its own.
    expect((await r.get('GET /api/about')).state).toBe('answered')
    expect(s.asked).toHaveLength(2)
  })

  it('tells a refusal, a missing address, silence and nonsense apart, and keeps none of them', async () => {
    const line = { words: { world: 0, id: 1 }, query: { follow: 'first', from_step: 0, limit: 128, world_key: null } } as const
    const ask = async (answer: () => Response): Promise<unknown> => {
      const s = server(answer)
      s.release()
      const r = new Records({ fetch: s.fetch, base: 'http://here/' })
      const got = await r.get('GET /api/line/{world}/{id}', line)
      await r.get('GET /api/line/{world}/{id}', line)
      expect(s.asked).toHaveLength(2)
      expect(s.asked[0]).toBe('http://here/api/line/0/1?follow=first&from_step=0&limit=128')
      return got
    }
    const quiet = vi.spyOn(console, 'warn').mockImplementation(() => {})
    expect(await ask(() => reply(offline.answer, offline._fixture.status))).toMatchObject({ state: 'refused', refusal: { text_key: 'record_offline' } })
    expect(await ask(() => reply(unknown.answer, 404))).toEqual({ state: 'absent' })
    expect(await ask(() => new Response('Not Found', { status: 404 }))).toEqual({ state: 'absent' })
    // An old server gives the page itself for what it does not know.
    expect(await ask(() => new Response('<!doctype html>'))).toEqual({ state: 'absent' })
    expect(await ask(() => { throw new TypeError('no connection') })).toEqual({ state: 'offline' })
    expect(await ask(() => new Response('bad gateway', { status: 502 }))).toEqual({ state: 'offline' })
    expect(await ask(() => reply({ steps: 'many' }))).toMatchObject({ state: 'unreadable' })
    quiet.mockRestore()
  })
})
