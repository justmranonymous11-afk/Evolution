/** Typed access to the REST endpoints the client uses. */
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
}

export class NotFound extends Error {}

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
}

/** The worlds a server has, and when it said so in milliseconds of `performance.now()`. */
export async function health(): Promise<{ heads: WorldHead[]; at: number }> {
  const asked = performance.now()
  const h = await get('api/health', 30_000) as {
    worlds: [number, string, number, string | null][]
    qa?: { world: number; name: string; tick: number } | null
  }
  const heads = h.worlds.map(([id, name, tick]) => ({ id, name, tick }))
  if (h.qa) heads.push({ id: h.qa.world, name: h.qa.name, tick: h.qa.tick })
  const timing = performance.getEntriesByName(new URL('api/health', location.href).href, 'resource')
    .findLast((e) => e.startTime >= asked) as PerformanceResourceTiming | undefined
  performance.clearResourceTimings()
  const at = timing && timing.responseStart > 0 ? (timing.requestStart + timing.responseStart) / 2 : performance.now()
  return { heads, at }
}

/** The server answers only between simulation steps, so this can take several seconds. */
export async function organism(world: number, id: bigint): Promise<OrganismDetail> {
  return await get(`api/organism/${world}/${id}`, 60_000) as OrganismDetail
}
