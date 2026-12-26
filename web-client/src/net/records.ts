/**
 * What the sheets ask the server for. Every answer goes through the checks of contract.ts, is kept
 * for a while, and is shared: two sheets that ask for the same thing cause one request, and the
 * request is broken off when nobody waits for it any more.
 */
import {
  type Address, type Answer, parse, pathOf, readRefusal, type Refusal,
} from './contract'

/**
 * `answered`; `refused`: the server says why not; `absent`: this server does not have the address;
 * `offline`: no answer within the time; `unreadable`: an answer of another shape than agreed.
 */
export type Got<T> =
  | { state: 'answered'; value: T; path: string }
  | { state: 'refused'; refusal: Refusal }
  | { state: 'absent' }
  | { state: 'offline' }
  | { state: 'unreadable'; reason: string }

/** Only a refusal, or a server without the address, says that nothing was stored of what was sent. */
export const maybeStored = (got: Got<unknown>): boolean => got.state === 'offline' || got.state === 'unreadable'

type Get = Address extends infer A ? A extends `GET ${string}` ? A : never : never
type Words = Record<string, string | number>
type Query = Record<string, string | number | null>

export interface Asked {
  words?: Words
  query?: Query
  /** Ends the wait of this caller only. */
  signal?: AbortSignal
  /** Milliseconds for which a kept answer is good enough; left out: `KEEP_MS`. */
  keep_ms?: number
}

/** No reply within this time counts as no answer. */
export const PATIENCE_MS = 30_000
export const KEEP_MS = 60_000
/** For answers that cannot change: a stored body, the descriptions of one running server. */
export const FOR_GOOD = Infinity
/** The oldest answers go first when there are more. */
const MOST_KEPT = 600

export class Gone extends Error {}

interface Kept {
  at: number
  answer: Promise<Got<unknown>>
  settled: boolean
  waiting: number
  stop: AbortController
}

export type Fetch = (url: string, options: RequestInit & { signal: AbortSignal }) => Promise<Response>
export type Headers = Record<string, string>

/** Asks once. Never rejects: whatever happens comes back as a `Got`. */
export async function ask(send: Fetch, url: string, address: Address, path: string, options: RequestInit & { signal: AbortSignal }): Promise<Got<unknown>> {
  const patience = new AbortController()
  const timer = setTimeout(() => patience.abort(), PATIENCE_MS)
  try {
    const r = await send(url, { ...options, signal: AbortSignal.any([options.signal, patience.signal]) })
    const body = await r.text()
    if (r.ok) return readAnswer(address, path, body)
    const refusal = readRefusal(body)
    if (refusal && refusal.text_key !== 'unknown_address') return { state: 'refused', refusal }
    return r.status === 404 || r.status === 405 ? { state: 'absent' } : { state: 'offline' }
  } catch {
    return { state: 'offline' }
  } finally {
    clearTimeout(timer)
  }
}

export class Records {
  private readonly kept = new Map<string, Kept>()
  private readonly fetch: Fetch
  private readonly now: () => number
  private readonly base: string
  private readonly headers: (() => Headers) | undefined

  /** `headers` go with every request, for addresses whose answer depends on who asks. */
  constructor(options: { fetch?: Fetch; now?: () => number; base?: string; headers?: () => Headers } = {}) {
    this.fetch = options.fetch ?? ((url, o) => fetch(url, o))
    this.now = options.now ?? (() => performance.now())
    this.headers = options.headers
    this.base = options.base ?? (typeof location === 'undefined' ? 'http://localhost/' : location.href)
  }

  /** Rejects with `Gone` only when the caller's own signal ends the wait. Everything else is a `Got`. */
  get<A extends Get>(address: A, asked: Asked = {}): Promise<Got<Answer<A>>> {
    const path = pathOf(address, asked.words, asked.query)
    const signal = asked.signal
    if (signal?.aborted) return Promise.reject(new Gone())
    let kept = this.kept.get(path)
    if (kept?.settled && this.now() - kept.at > (asked.keep_ms ?? KEEP_MS)) kept = undefined
    if (!kept) {
      kept = this.start(address, path)
      this.kept.delete(path)
      this.kept.set(path, kept)
      this.trim()
    }
    const mine = kept
    mine.waiting++
    return new Promise((resolve, reject) => {
      const leave = (): void => {
        signal?.removeEventListener('abort', aborted)
        mine.waiting--
        if (mine.waiting === 0 && !mine.settled) {
          // Forget it first, so a new caller starts a new request instead of joining a broken one.
          if (this.kept.get(path) === mine) this.kept.delete(path)
          mine.stop.abort()
        }
      }
      const aborted = (): void => {
        leave()
        reject(new Gone())
      }
      signal?.addEventListener('abort', aborted, { once: true })
      void mine.answer.then((got) => {
        if (signal?.aborted) return
        leave()
        resolve(got as Got<Answer<A>>)
      })
    })
  }

  /** Forgets what was kept, for a new try or another world. */
  forget(address?: Get, words: Words = {}, query: Query = {}): void {
    if (address === undefined) {
      for (const [path, k] of this.kept) if (k.settled) this.kept.delete(path)
    } else {
      const path = pathOf(address, words, query)
      if (this.kept.get(path)?.settled) this.kept.delete(path)
    }
  }

  private start(address: Address, path: string): Kept {
    const stop = new AbortController()
    const kept: Kept = { at: this.now(), settled: false, waiting: 0, stop, answer: Promise.resolve({ state: 'offline' }) }
    kept.answer = ask(this.fetch, new URL(path, this.base).href, address, path, { signal: stop.signal, ...(this.headers ? { headers: this.headers() } : {}) }).then((got) => {
      kept.settled = true
      kept.at = this.now()
      // A failure is not kept: the next one who asks tries again.
      if (got.state !== 'answered' && this.kept.get(path) === kept) this.kept.delete(path)
      return got
    })
    return kept
  }

  private trim(): void {
    for (const [path, k] of this.kept) {
      if (this.kept.size <= MOST_KEPT) return
      if (k.settled) this.kept.delete(path)
    }
  }
}

function readAnswer(address: Address, path: string, body: string): Got<unknown> {
  let json: unknown
  try {
    json = JSON.parse(body)
  } catch {
    // A server without the address may answer a question with the page itself. What was sent may have arrived.
    return address.startsWith('POST') ? { state: 'unreadable', reason: 'not JSON' } : { state: 'absent' }
  }
  const parsed = parse(address, json)
  if (parsed.ok) return { state: 'answered', value: parsed.value, path }
  console.warn(`${address}: ${parsed.reason}`)
  return { state: 'unreadable', reason: parsed.reason }
}

/** The one store of the page. */
export const records = new Records()
