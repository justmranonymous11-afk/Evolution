/**
 * The people log, seen from one browser: the random key that stands for it, what it sends, and what it
 * remembers between two visits. No name and no account exist; what is remembered never leaves here
 * except as the questions a sheet asks.
 */
import { type Address, type Answer, type Check, pathOf, REQUESTS, type Request, run, STORED_ONCE } from './contract'
import { ask, type Fetch, type Got, type Headers, maybeStored, Records } from './records'

export interface Store {
  getItem(name: string): string | null
  setItem(name: string, value: string): void
  removeItem(name: string): void
}

/** The browser's storage, or this page's memory where a browser refuses it. */
export function storeOf(find: () => Store = () => localStorage): Store {
  const here = new Map<string, string>()
  let real: Store | null = null
  try {
    real = find()
    real.getItem('genesis.key')
  } catch {
    real = null
  }
  return {
    getItem: (name) => here.get(name) ?? real?.getItem(name) ?? null,
    setItem(name, value) {
      try {
        if (!real) throw new Error('no storage')
        real.setItem(name, value)
        here.delete(name)
      } catch {
        here.set(name, value)
      }
    },
    removeItem(name) {
      here.delete(name)
      real?.removeItem(name)
    },
  }
}

const hexOf = (bytes: number): string =>
  [...crypto.getRandomValues(new Uint8Array(bytes))].map((b) => b.toString(16).padStart(2, '0')).join('')

const KEY = 'genesis.key'

/** 32 random bytes, made once. The server keeps only their hash. */
export function keyOf(store: Store): string {
  const kept = store.getItem(KEY)
  if (kept !== null && /^[0-9a-f]{64}$/.test(kept)) return kept
  const made = hexOf(32)
  store.setItem(KEY, made)
  return made
}

type Post = Extract<Address, `POST ${string}`>
type Whole<A extends Post> = A extends keyof typeof REQUESTS ? Request<A> : null
/** Without a `request_id` one is made for this one time. What a person may send again goes through `Once`. */
type Body<A extends Post> = Whole<A> extends { request_id: string } ? Omit<Whole<A>, 'request_id'> & { request_id?: string } : Whole<A>

/** For one entry that a person makes. Sent again with the same one it is stored once, and the first answer comes again. */
export const newRequest = (): string => hexOf(16)

export interface Sent {
  words?: Record<string, string | number>
  /** The request may outlive the page: for a watch that is left. */
  keepalive?: boolean
}

export class People {
  readonly store: Store
  /** Answers that depend on the key: `mine`, and words that only their writer sees. */
  readonly records: Records
  /** 16 digits for one page load, so that one visit counts once for each place. */
  readonly visit = hexOf(8)
  private readonly fetch: Fetch
  private readonly base: string

  constructor(options: { store?: Store; fetch?: Fetch; base?: string } = {}) {
    this.store = options.store ?? storeOf()
    this.fetch = options.fetch ?? ((url, o) => fetch(url, o))
    this.base = options.base ?? (typeof location === 'undefined' ? 'http://localhost/' : location.href)
    this.records = new Records({ fetch: this.fetch, base: this.base, headers: () => this.headers() })
  }

  headers(): Headers {
    return { 'X-Genesis-Key': keyOf(this.store) }
  }

  /** What was read before is asked for again after every entry that this browser adds. */
  async send<A extends Post>(address: A, asked: Body<A>, { words, keepalive = false }: Sent = {}): Promise<Got<Answer<A>>> {
    const body = STORED_ONCE.some((a) => a === address) ? { request_id: newRequest(), ...asked } : asked
    if (address in REQUESTS) {
      const checked = run(REQUESTS[address as keyof typeof REQUESTS] as Check<unknown>, body)
      if (!checked.ok) throw new Error(`${address}: ${checked.reason}`)
    }
    const path = pathOf(address, words)
    const got = await ask(this.fetch, new URL(path, this.base).href, address, path, {
      method: 'POST', keepalive, signal: new AbortController().signal,
      headers: { ...this.headers(), ...(body === null ? {} : { 'Content-Type': 'application/json' }) },
      ...(body === null ? {} : { body: JSON.stringify(body) }),
    })
    this.records.forget()
    return got as Got<Answer<A>>
  }
}

type Stored = Extract<typeof STORED_ONCE[number], Post>

/**
 * One entry that a person makes. While its answer is lost it may be in the log already. From then on
 * the same request goes out again, id and words, whatever is asked: the log stores it once and gives
 * its first answer.
 */
export class Once<A extends Stored> {
  private readonly people: People
  private readonly address: A
  private lost: Body<A> | null = null

  constructor(people: People, address: A) {
    this.people = people
    this.address = address
  }

  /** It may be stored, and nobody has said so. */
  get unsure(): boolean {
    return this.lost !== null
  }

  async send(asked: Body<A>, sent: Sent = {}): Promise<Got<Answer<A>>> {
    const whole = this.lost ?? { request_id: newRequest(), ...asked }
    const got = await this.people.send(this.address, whole, sent)
    // A log that is away cannot say whether it has what was sent before. Any other refusal comes after it has looked.
    const still = this.lost !== null && got.state === 'refused' && got.refusal.code === 'offline'
    this.lost = still || maybeStored(got) ? whole : null
    return got
  }
}

/** The words a person typed, as the log takes them: one line, at most `most` characters. */
export const tidy = (text: string, most: number): string =>
  [...text.replace(/[\p{Cc}\u2028\u2029]+/gu, ' ').trim()].slice(0, most).join('').trimEnd()

// ---------------------------------------------------------------- what the browser remembers

/** Where and when this browser last saw a world. */
export interface Seen {
  world_key: string
  tick: number
  utc: string
}
interface Visit {
  last: Seen
  /** The visit before this one; null on the first. */
  from: Seen | null
}

const VISIT = 'genesis.visit'
/** A page that is loaded again within this time is still the same visit. */
export const SAME_VISIT_MS = 30 * 60_000

const isSeen = (v: unknown): v is Seen => {
  const s = v as Seen | null
  return typeof s === 'object' && s !== null && typeof s.world_key === 'string' && Number.isSafeInteger(s.tick) && !Number.isNaN(Date.parse(s.utc))
}

/** The last tick lives only in this browser; "Since you were last here" is asked from it. */
export class Visits {
  private readonly store: Store
  private readonly now: () => number
  private visit: Visit | null = null

  constructor(store: Store, now: () => number = Date.now) {
    this.store = store
    this.now = now
  }

  /** The visit before this one, or null on the first. */
  get before(): Seen | null {
    return this.visit?.from ?? null
  }

  /** The page is showing this tick of this world. The first call decides where the visit began. */
  seen(worldKey: string, tick: number): void {
    const last: Seen = { world_key: worldKey, tick, utc: new Date(this.now()).toISOString() }
    if (this.visit === null) {
      const stored = this.read()
      const same = stored !== null && this.now() - Date.parse(stored.last.utc) < SAME_VISIT_MS && stored.last.world_key === worldKey
      this.visit = { last, from: stored === null ? null : same ? stored.from : stored.last }
    } else {
      // The world ended while it was being looked at: the next one is a new visit.
      const { from, last: old } = this.visit
      this.visit = { last, from: old.world_key === worldKey ? from : old }
    }
    this.store.setItem(VISIT, JSON.stringify(this.visit))
  }

  private read(): Visit | null {
    try {
      const v = JSON.parse(this.store.getItem(VISIT) ?? 'null') as Visit | null
      return v && isSeen(v.last) ? { last: v.last, from: isSeen(v.from) ? v.from : null } : null
    } catch {
      return null
    }
  }
}

const MARKED = 'genesis.marked'
/** `/api/since` takes this many ids. */
export const MOST_MARKED = 16
export type Mark = 'kept' | 'followed'
type Marked = { world_key: string; id: number; mark: Mark }[]

/** The bodies this browser kept, met on the way down, watched, or followed back: what the log says something about on the next visit. */
export class Marks {
  private readonly store: Store

  constructor(store: Store) {
    this.store = store
  }

  add(worldKey: string, id: number, mark: Mark): void {
    const others = this.all().filter((m) => m.world_key !== worldKey || m.id !== id || (m.mark === 'kept' && mark === 'followed'))
    if (others.some((m) => m.world_key === worldKey && m.id === id)) return
    this.store.setItem(MARKED, JSON.stringify([{ world_key: worldKey, id, mark }, ...others].slice(0, 200)))
  }

  /** Newest first, those that were kept before those that were only followed. */
  of(worldKey: string): number[] {
    const here = this.all().filter((m) => m.world_key === worldKey)
    return [...here.filter((m) => m.mark === 'kept'), ...here.filter((m) => m.mark === 'followed')].slice(0, MOST_MARKED).map((m) => m.id)
  }

  /** Whether this browser ever kept a body, in any world. */
  get keptAny(): boolean {
    return this.all().some((m) => m.mark === 'kept')
  }

  private all(): Marked {
    try {
      const v = JSON.parse(this.store.getItem(MARKED) ?? '[]') as Marked
      return Array.isArray(v) ? v.filter((m) => typeof m?.world_key === 'string' && Number.isSafeInteger(m.id) && (m.mark === 'kept' || m.mark === 'followed')) : []
    } catch {
      return []
    }
  }
}

/** The one log, the one memory of the page. */
export const people = new People()
export const visits = new Visits(people.store)
export const marks = new Marks(people.store)
