import { describe, expect, it } from 'vitest'
import { keyOf, Marks, MOST_MARKED, newRequest, People, SAME_VISIT_MS, type Store, storeOf, tidy, Visits } from '../../src/net/people'
import type { Fetch } from '../../src/net/records'
import { type Entry, REFUSALS } from '../../src/net/contract'
import { UNSURE, whyNotStored } from '../../src/sheets/states'
import offline from '../fixtures/observatory/watch.refused_log_offline.json'
import mine from '../fixtures/observatory/mine.export.json'
import waiting from '../fixtures/observatory/note.waiting.json'
import refused from '../fixtures/observatory/note.refused_limit.json'

const memory = (): Store & { all: Map<string, string> } => {
  const all = new Map<string, string>()
  return { all, getItem: (k) => all.get(k) ?? null, setItem: (k, v) => void all.set(k, v), removeItem: (k) => void all.delete(k) }
}
const HERE = '211fa1650a6f6237'
const THERE = '934ad6cd6a719704'

describe('the key of this browser', () => {
  it('is 32 random bytes, made once', () => {
    const store = memory()
    const key = keyOf(store)
    expect(key).toMatch(/^[0-9a-f]{64}$/)
    expect(keyOf(store)).toBe(key)
    expect(keyOf(memory())).not.toBe(key)
    store.setItem('genesis.key', 'broken')
    expect(keyOf(store)).toMatch(/^[0-9a-f]{64}$/)
  })

  it('lives as long as the page where a browser refuses to store', () => {
    const none = storeOf(() => { throw new Error('refused') })
    expect(keyOf(none)).toBe(keyOf(none))
    const full = storeOf(() => ({ getItem: () => null, setItem: () => { throw new Error('full') }, removeItem: () => {} }))
    expect(keyOf(full)).toBe(keyOf(full))
  })
})

describe('what is sent', () => {
  const note = { world: 0, world_key: HERE, tick: 40960, cell: null, organism: null, about_seq: null, text: 'I counted eleven.', signed: '' }
  const server = (answer: unknown, status = 200): { fetch: Fetch; asked: { url: string; options: RequestInit }[] } => {
    const asked: { url: string; options: RequestInit }[] = []
    return { asked, fetch: async (url, options) => { asked.push({ url, options }); return new Response(JSON.stringify(answer), { status }) } }
  }

  it('carries the key and the body, and what was read before is asked again', async () => {
    const s = server(waiting.answer)
    const store = memory()
    const p = new People({ store, fetch: s.fetch, base: 'http://here/' })
    const got = await p.send('POST /api/notes', note)
    expect(got.state).toBe('answered')
    const headers = new Headers(s.asked[0].options.headers)
    expect(headers.get('X-Genesis-Key')).toBe(store.all.get('genesis.key'))
    expect(JSON.parse(String(s.asked[0].options.body))).toEqual({ ...note, request_id: expect.stringMatching(/^[0-9a-f]{32}$/) })
    const m = server(mine.answer)
    const q = new People({ store, fetch: m.fetch, base: 'http://here/' })
    await q.records.get('GET /api/mine')
    await q.records.get('GET /api/mine')
    expect(m.asked).toHaveLength(1)
    expect(new Headers(m.asked[0].options.headers).get('X-Genesis-Key')).toBe(store.all.get('genesis.key'))
    q.records.forget()
    await q.records.get('GET /api/mine')
    expect(m.asked).toHaveLength(2)
  })

  it('has an id of its own for each entry, and the same one when it is sent again', async () => {
    const s = server(waiting.answer)
    const p = new People({ store: memory(), fetch: s.fetch, base: 'http://here/' })
    const id = newRequest()
    await p.send('POST /api/notes', { ...note, request_id: id })
    await p.send('POST /api/notes', { ...note, request_id: id })
    await p.send('POST /api/notes', note)
    await p.send('POST /api/notes', note)
    await p.send('POST /api/looks', { world: 0, world_key: HERE, visit: '0123456789abcdef', cell: 1 }).catch(() => null)
    const ids = s.asked.map((a) => (JSON.parse(String(a.options.body)) as { request_id?: string }).request_id)
    expect(ids.slice(0, 2)).toEqual([id, id])
    expect(new Set(ids.slice(0, 4)).size).toBe(3)
    // Nothing ties a look to a person.
    expect(ids).toHaveLength(5)
    expect(ids[4]).toBeUndefined()
  })

  it('gives the words of a refusal', async () => {
    const s = server(refused.answer, 429)
    const got = await new People({ store: memory(), fetch: s.fetch, base: 'http://here/' }).send('POST /api/notes', note)
    expect(got.state === 'refused' && got.refusal.text).toBe(refused.answer.error.text)
  })

  it('never sends what the contract does not allow', async () => {
    const s = server(waiting.answer)
    await expect(new People({ store: memory(), fetch: s.fetch, base: 'http://here/' }).send('POST /api/notes', { ...note, tick: -1 })).rejects.toThrow('POST /api/notes')
    expect(s.asked).toHaveLength(0)
  })

  it('makes one line of a person\'s words and cuts by characters, not by halves of one', () => {
    expect(tidy('  a\nb\t c  ', 280)).toBe('a b  c')
    expect(tidy('\u{1F40C}\u{1F40C}\u{1F40C}', 2)).toBe('\u{1F40C}\u{1F40C}')
    expect(tidy('abc  def', 4)).toBe('abc')
  })
})

describe('an answer that was lost', () => {
  const entry = mine.answer.entries.find((e) => e.kind === 'watch') as Entry
  const from = (fetch: Fetch): People => new People({ store: memory(), fetch, base: 'http://here/' })

  it('is looked for among one\'s own entries before anything is sent again', async () => {
    const p = from(async () => new Response(JSON.stringify(mine.answer)))
    expect((await p.stored((e) => e.kind === 'watch' && e.seq === entry.seq))?.seq).toBe(entry.seq)
    expect(await p.stored((e) => e.seq === 1_000_000)).toBeNull()
  })

  it('stays unknown while the log does not say', async () => {
    expect(await from(async () => { throw new TypeError('no network') }).stored(() => true)).toBeUndefined()
    expect(await from(async () => new Response(JSON.stringify(offline.answer), { status: 503 })).stored(() => true)).toBeUndefined()
  })

  it('is not called "not stored"', async () => {
    const note = { world: 0, world_key: HERE, tick: 1, cell: null, organism: null, about_seq: null, text: 'x', signed: '' }
    const words = async (fetch: Fetch): Promise<string> => {
      const got = await from(fetch).send('POST /api/notes', note)
      return got.state === 'answered' ? '' : whyNotStored(got)
    }
    expect(await words(async () => { throw new TypeError('no network') })).toBe(UNSURE)
    // A page of a proxy in place of the answer.
    expect(await words(async () => new Response('<html>Bad gateway</html>', { status: 200, headers: { 'Content-Type': 'text/html' } }))).toBe(UNSURE)
    expect(await words(async () => new Response(JSON.stringify(offline.answer), { status: 503 }))).toBe(REFUSALS.log_offline.text)
    expect(await words(async () => new Response('', { status: 404 }))).toBe(REFUSALS.log_offline.text)
  })
})

describe('visits', () => {
  const start = Date.parse('2026-12-25T10:00:00Z')
  it('has nothing to compare with on the first visit', () => {
    const v = new Visits(memory(), () => start)
    v.seen(HERE, 100)
    v.seen(HERE, 200)
    expect(v.before).toBeNull()
  })

  it('compares with the last tick of the visit before, also when the page is loaded again soon', () => {
    const store = memory()
    let now = start
    const first = new Visits(store, () => now)
    first.seen(HERE, 100)
    now += 5 * 60_000
    first.seen(HERE, 500)
    now += 3 * 3_600_000
    const second = new Visits(store, () => now)
    second.seen(HERE, 9000)
    expect(second.before).toEqual({ world_key: HERE, tick: 500, utc: '2026-12-25T10:05:00.000Z' })
    now += SAME_VISIT_MS - 1
    const again = new Visits(store, () => now)
    again.seen(HERE, 9900)
    expect(again.before?.tick).toBe(500)
  })

  it('counts another world as a new visit', () => {
    const store = memory()
    const v = new Visits(store, () => start)
    v.seen(HERE, 700)
    v.seen(THERE, 5)
    expect(v.before).toMatchObject({ world_key: HERE, tick: 700 })
  })

  it('takes a broken memory as none', () => {
    const store = memory()
    store.setItem('genesis.visit', '{"last":{"world_key":1}}')
    const v = new Visits(store, () => start)
    v.seen(HERE, 1)
    expect(v.before).toBeNull()
  })
})

describe('marks', () => {
  it('remembers whom a person kept before whom a person followed, for each world', () => {
    const m = new Marks(memory())
    m.add(HERE, 1, 'followed')
    m.add(HERE, 2, 'kept')
    m.add(THERE, 3, 'followed')
    m.add(HERE, 4, 'followed')
    expect(m.of(HERE)).toEqual([2, 4, 1])
    expect(m.of(THERE)).toEqual([3])
    expect(m.keptAny).toBe(true)
    // Following a kept body does not make it less kept, and keeping a followed one counts.
    m.add(HERE, 2, 'followed')
    m.add(HERE, 1, 'kept')
    expect(m.of(HERE)).toEqual([1, 2, 4])
    for (let id = 10; id < 40; id++) m.add(HERE, id, 'kept')
    expect(m.of(HERE)).toHaveLength(MOST_MARKED)
  })
})
