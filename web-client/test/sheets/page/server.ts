/** Answers for the test page, from the example answers and from whole lines of real history files. */
import type { Step } from '../../../src/sheets/line_model'

export type Reply = { status: number; answer: unknown } | 'offline' | 'never'
export interface Asked {
  method: string
  path: string
  query: URLSearchParams
  body: Record<string, unknown> | null
  /** The browser's key, when it was sent. */
  key: string | null
  keepalive: boolean
}
/** Gives the answer of an address, or null when it is not its business. */
export type Route = (path: string, query: URLSearchParams, asked: Asked) => Reply | null
/** Every request that was made, for the script. */
export const asked: Asked[] = []

const examples = import.meta.glob<{ answer: unknown; _fixture: { status: number } }>('../../fixtures/observatory/*.json', { eager: true, import: 'default' })
interface Lines {
  lines: Record<string, Record<string, unknown> & { steps: Step[]; world_key: string; tick: number; id: number; end: unknown }>
  portraits: Record<string, unknown>
}
const histories = import.meta.glob<Lines>('../data/*.json', { eager: true, import: 'default' })
const historyOf = (name: string): Lines => histories[`../data/${name}.json`]

export function example(name: string): Reply {
  const f = examples[`../../fixtures/observatory/${name}.json`]
  if (!f) throw new Error(`no example ${name}`)
  return { status: f._fixture.status, answer: f.answer }
}

/** An example with something changed, which the case must say. */
export function changed(name: string, change: (answer: Record<string, never>) => object): Reply {
  const e = example(name)
  return typeof e === 'string' ? e : { status: e.status, answer: { ...e.answer as object, ...change(e.answer as Record<string, never>) } }
}

/** All bodies of the exported lines, as if a person had kept them: MADE UP as a collection, real as bodies. */
export function manySpecimens(): Reply {
  const two = (example('collection.two') as { answer: { items: Record<string, unknown>[] } }).answer.items
  const bodies = Object.values(histories).flatMap((h) => Object.values(h.portraits)) as { body: { parts: unknown[] } | null; id: number; tick: number; pigment_nm: number; cell: number; generation: number; genome_hash: string }[]
  const items = bodies.filter((b) => b.body).map((b, i) => ({
    ...two[0], number: 100 - i, seq: 900 - i, organism: b.id, tick: b.tick, cell: b.cell, generation: b.generation, genome_hash: b.genome_hash,
    pigment_nm: b.pigment_nm, body: b.body, digest: `${i.toString(16).padStart(4, '0')}${'0'.repeat(60)}`, world_runs: i % 5 !== 4,
    status: i % 4 === 1 ? { state: 'dead', living: 0, dormant: 0, at_tick: 98304, line_ended: true } : { state: 'dead', living: 3 * i + 1, dormant: 7, at_tick: 98304, line_ended: false },
    words: i % 3 === 0 ? { state: 'shown', name: ['Long one', 'The comb', 'Bent twice'][(i / 3) % 3], text: i % 2 === 0 ? 'It held on to the same stone the whole time.' : null, signed: i % 2 === 0 ? 'Mira' : null } : two[0].words,
  }))
  return { status: 200, answer: { total: items.length + two.length, items: [...items, ...two].slice(0, 24), next_before: null } }
}

export const NOT_HERE: Reply = { status: 404, answer: { error: { code: 'not_found', text_key: 'unknown_address', text: 'There is nothing at this address.', values: {} } } }

/** Steps from `from_step` on, in pages as the server gives them. */
function paged(line: Lines['lines'][string], query: URLSearchParams, page: number): Reply {
  const from = Number(query.get('from_step') ?? 0)
  const many = Math.min(page, Number(query.get('limit') ?? 128))
  const more = from + many < line.steps.length
  return { status: 200, answer: { ...line, steps: line.steps.slice(from, from + many), next_step: more ? from + many : null, end: more ? null : line.end } }
}
const portraitOf = (path: string, all: (key: string) => unknown): Reply | null => {
  const m = /^api\/portrait\/\d+\/(\d+)\/(\d+)$/.exec(path)
  if (!m) return null
  const found = all(`${m[1]}/${m[2]}`)
  return found ? { status: 200, answer: found } : example('portrait.refused_no_copy')
}

export interface Broken {
  /** The most steps on one page. */
  page?: number
  /** From this step on the server is away. */
  after?: number
}

export function history(name: string, { page = Infinity, after = Infinity }: Broken = {}): Route {
  const h = historyOf(name)
  return (path, query) => {
    if (!path.startsWith('api/line/')) return portraitOf(path, (k) => h.portraits[k])
    return Number(query.get('from_step') ?? 0) >= after ? 'offline' : paged(h.lines[query.get('follow') ?? 'first'], query, page)
  }
}

export const headOf = (name: string): { key: string; tick: number; id: number } => {
  const l = historyOf(name).lines.first
  return { key: l.world_key, tick: l.tick, id: l.id }
}

/**
 * MADE UP, only to see a long thread: the steps of a real line repeated over more copies, with its
 * real bodies in turn. Never part of the product.
 */
export function long(name: string, copies: number): Route {
  const h = historyOf(name)
  const base = h.lines.first
  const awake = (Object.values(h.portraits) as { body: unknown; nodes: number | null }[]).filter((b) => b.body)
  const head = copies * 8192 + 3000
  const steps: Step[] = []
  const shown = new Map<string, unknown>()
  let born = head - 700
  let id = base.id
  for (let i = 0; ; i++) {
    const s = base.steps[i % base.steps.length]
    const parent = id - 40 - ((i * 104729) % 90)
    const until = steps.length === 0 ? head : steps[steps.length - 1].birth_tick
    const own: Step['copies'] = []
    for (let t = Math.floor((until - 1) / 8192) * 8192; t >= born; t -= 8192) {
      const b = awake[Math.floor(t / 8192) % awake.length]
      const dormant = (t / 8192) % 7 === 3
      own.push({ tick: t, state: dormant ? 'dormant' : 'awake', cell: 951, nodes: dormant ? null : b.nodes, portrait: true })
      shown.set(`${t}/${id}`, { ...b, tick: t, id, ...(dormant ? { state: 'dormant', nodes: null, body: null } : {}) })
    }
    steps.push({ ...s, step: i, id, birth_tick: born, generation: 900 - i, parent, second_parent: s.second_parent === null ? null : parent - 7, copies: own })
    const gap = 260 + ((i * 7919) % 11) * 60
    if (born <= 3000 + gap) break
    born -= gap
    id = parent
  }
  const last = steps[steps.length - 1]
  const line = {
    ...base, tick: head, steps, steps_back: steps.length - 1, generation: 900, record_from_tick: 3000,
    end: { kind: 'record_cut', id: last.id, tick: last.birth_tick, generation: last.generation, founders: null, missing_id: last.parent },
  }
  return (path, query) => path.startsWith('api/line/')
    ? paged({ ...line, follow: query.get('follow') ?? 'first' }, query, 128)
    : portraitOf(path, (k) => shown.get(k))
}

/** Puts the routes in place of the network, each answer after `wait` milliseconds. */
export function serve(routes: Route[], wait: number): void {
  globalThis.fetch = async (input, options) => {
    const url = new URL(input instanceof Request ? input.url : String(input), location.href)
    const path = url.pathname.slice(url.pathname.indexOf('/api/') + 1)
    const one: Asked = {
      method: options?.method ?? 'GET', path, query: url.searchParams, body: typeof options?.body === 'string' ? JSON.parse(options.body) : null,
      key: new Headers(options?.headers).get('X-Genesis-Key'), keepalive: options?.keepalive === true,
    }
    asked.push(one)
    await new Promise((resolve) => setTimeout(resolve, wait))
    const reply = routes.map((r) => r(path, url.searchParams, one)).find((r) => r !== null) ?? NOT_HERE
    if (reply === 'offline') throw new TypeError('no connection')
    if (reply === 'never') {
      return new Promise((_, reject) => options?.signal?.addEventListener('abort', () => reject(new DOMException('ended', 'AbortError'))))
    }
    return new Response(JSON.stringify(reply.answer), { status: reply.status, headers: { 'Content-Type': 'application/json' } })
  }
}
