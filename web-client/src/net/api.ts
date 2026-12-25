/** Requests to the world server: one checked way in for every address of the contract. */
import { type Address, type Answer, parse, pathOf, readRefusal, type Refusal } from './contract'

/** Why there is no answer: the server has no such address, it refused, it was not reached, or the answer cannot be read. */
export type Failure = { ok: false; why: 'absent' | 'refused' | 'lost' | 'unreadable'; refusal: Refusal | null; text: string }
export type Reply<T> = { ok: true; value: T } | Failure

const TIMEOUT_MS = 30_000

export async function ask<A extends Address>(
  address: A, words: Record<string, string | number> = {}, query: Record<string, string | number | null> = {},
  options: { body?: unknown; timeoutMs?: number } = {},
): Promise<Reply<Answer<A>>> {
  let r: Response
  let body: string
  try {
    r = await fetch(new URL(pathOf(address, words, query), location.href), {
      method: address.slice(0, address.indexOf(' ')),
      signal: AbortSignal.timeout(options.timeoutMs ?? TIMEOUT_MS),
      ...(options.body === undefined ? {} : { headers: { 'content-type': 'application/json' }, body: JSON.stringify(options.body) }),
    })
    body = await r.text()
  } catch (e) {
    return { ok: false, why: 'lost', refusal: null, text: e instanceof Error ? e.message : String(e) }
  }
  if (!r.ok) {
    const refusal = readRefusal(body)
    return { ok: false, why: refusal === null && r.status === 404 ? 'absent' : 'refused', refusal, text: refusal?.text ?? body }
  }
  try {
    const parsed = parse(address, JSON.parse(body))
    if (parsed.ok) return { ok: true, value: parsed.value }
    console.warn(`${address}: ${parsed.reason}`)
    return { ok: false, why: 'unreadable', refusal: null, text: parsed.reason }
  } catch {
    return { ok: false, why: 'unreadable', refusal: null, text: 'not JSON' }
  }
}

export type Status = Answer<'GET /api/status/{world}'>
export type Fate = Answer<'GET /api/fate/{world}/{id}'>

/** The record of a body that is awake. The keys after `patho` are missing on a server without S2. */
export interface OrganismDetail {
  tick: number
  id: number
  parent: number | null
  second_parent: number | null
  generation: number
  cell: number
  biomass: number
  atp_uj: number
  nodes: number
  position: [number, number, number]
  heading_rad: number
  pigment_nm: number
  plan_horizon: number
  /** Nodes, mirror symmetry, rotational symmetry, branching, elongation, trophic index. */
  phenotype: number[]
  tissue_simplex: number[]
  brain_mse: number
  patho: { infections: (unknown | null)[]; memory: number[] } | null
  birth_tick?: number
  genome_hash?: string
  own_speed_mm_s?: number
  drift_speed_mm_s?: number
  holds_bed?: boolean
}

export class NotFound extends Error {
  /** What became of a body that is not awake, when the server says it: `dormant`, `dead` or `unknown`. */
  get state(): string | null {
    const state = readRefusal(this.message)?.values.state
    return typeof state === 'string' ? state : null
  }
}

async function get(path: string, timeoutMs: number): Promise<unknown> {
  const r = await fetch(new URL(path, location.href), { signal: AbortSignal.timeout(timeoutMs) })
  if (r.status === 404) throw new NotFound(await r.text())
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`)
  return r.json()
}

export interface WorldHead {
  id: number
  name: string
  tick: number
  /** Why it stopped for good; null while it runs. */
  stopped: string | null
  /** The open prepared world. */
  prepared: boolean
  paused: boolean
}

/** The worlds a server has, and when it said so in milliseconds of `performance.now()`. */
export async function health(): Promise<{ heads: WorldHead[]; at: number }> {
  const asked = performance.now()
  const h = await get('api/health', 30_000) as {
    worlds: [number, string, number, string | null][]
    qa?: { world: number; name: string; tick: number; paused?: boolean } | null
  }
  const heads: WorldHead[] = h.worlds.map(([id, name, tick, stopped]) => ({ id, name, tick, stopped, prepared: false, paused: false }))
  if (h.qa) heads.push({ id: h.qa.world, name: h.qa.name, tick: h.qa.tick, stopped: null, prepared: true, paused: h.qa.paused ?? false })
  const timing = performance.getEntriesByName(new URL('api/health', location.href).href, 'resource')
    .findLast((e) => e.startTime >= asked) as PerformanceResourceTiming | undefined
  performance.clearResourceTimings()
  const at = timing && timing.responseStart > 0 ? (timing.requestStart + timing.responseStart) / 2 : performance.now()
  return { heads, at }
}

/**
 * The server answers only between simulation steps, so this can take several seconds. Read without the
 * contract's check, because a server without S2 leaves its last six keys out.
 */
export async function organism(world: number, id: bigint): Promise<OrganismDetail> {
  return await get(`api/organism/${world}/${id}`, 60_000) as OrganismDetail
}
