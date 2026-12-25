import { readFileSync } from 'node:fs'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ask, health, NotFound, organism } from '../src/net/api'

const answer = (name: string): unknown =>
  (JSON.parse(readFileSync(new URL(`./fixtures/observatory/${name}.json`, import.meta.url), 'utf8')) as { answer: unknown }).answer

let asked: { url: string; init: RequestInit | undefined }[] = []
const serve = (status: number, body: unknown): void => {
  vi.stubGlobal('fetch', (url: URL, init?: RequestInit) => {
    asked.push({ url: url.href, init })
    return Promise.resolve(new Response(typeof body === 'string' ? body : JSON.stringify(body), { status }))
  })
}
beforeEach(() => {
  asked = []
  vi.stubGlobal('location', { href: 'http://here:1/?world=0' })
})
afterEach(() => { vi.unstubAllGlobals() })

describe('requests', () => {
  it('gives a checked answer', async () => {
    serve(200, answer('status.running'))
    const r = await ask('GET /api/status/{world}', { world: 0 })
    expect(r.ok && r.value.founders).toBe(16)
    expect(asked[0].url).toBe('http://here:1/api/status/0')
  })

  it('knows a server that has no such address from one that refuses', async () => {
    serve(404, 'not found')
    expect(await ask('GET /api/status/{world}', { world: 0 })).toMatchObject({ ok: false, why: 'absent', refusal: null })
    serve(404, answer('organism.refused_dead'))
    expect(await ask('GET /api/organism/{world}/{id}', { world: 0, id: 5300 })).toMatchObject({ ok: false, why: 'refused' })
  })

  it('does not pass on what it cannot read', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    serve(200, '<!doctype html>')
    expect(await ask('GET /api/status/{world}', { world: 0 })).toMatchObject({ ok: false, why: 'unreadable' })
    serve(200, { world: 0 })
    expect(await ask('GET /api/status/{world}', { world: 0 })).toMatchObject({ ok: false, why: 'unreadable' })
    expect(warn).toHaveBeenCalledTimes(1)
  })

  it('says when nobody answered', async () => {
    vi.stubGlobal('fetch', () => Promise.reject(new TypeError('failed to fetch')))
    expect(await ask('GET /api/status/{world}', { world: 0 })).toMatchObject({ ok: false, why: 'lost', text: 'failed to fetch' })
  })

  it('reads a body from a server with and without its new keys', async () => {
    serve(200, answer('organism.carried'))
    expect((await organism(0, 7n)).birth_tick).toBeTypeOf('number')
    const { birth_tick: _, ...old } = answer('organism.carried') as Record<string, unknown>
    serve(200, old)
    expect((await organism(0, 7n)).birth_tick).toBeUndefined()
  })

  it('takes a body that is dead, dormant or unknown as not awake', async () => {
    for (const name of ['organism.refused_dead', 'organism.refused_dormant', 'organism.refused_unknown']) {
      const { _fixture } = JSON.parse(readFileSync(new URL(`./fixtures/observatory/${name}.json`, import.meta.url), 'utf8')) as { _fixture: { status: number } }
      serve(_fixture.status, answer(name))
      await expect(organism(0, 7n), name).rejects.toBeInstanceOf(NotFound)
    }
  })

  it('lists the prepared world among the worlds', async () => {
    serve(200, answer('health.prepared'))
    const { heads } = await health()
    expect(heads.filter((h) => h.prepared)).toHaveLength(1)
    expect(heads.find((h) => !h.prepared)?.paused).toBe(false)
  })
})
