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

/** World ids known to the server, with their names. */
export async function worlds(): Promise<{ id: number; name: string }[]> {
  const h = await get('api/health', 30_000) as { worlds: [number, string, number, string | null][] }
  return h.worlds.map(([id, name]) => ({ id, name }))
}

/** The server answers only between simulation steps, so this can take several seconds. */
export async function organism(world: number, id: bigint): Promise<OrganismDetail> {
  return await get(`api/organism/${world}/${id}`, 60_000) as OrganismDetail
}
