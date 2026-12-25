/**
 * Free looking counts too, quietly (plan, section 4.3): nearer than 3 m for 3 s after a person moved the
 * camera stores one look for each place and visit. Nothing on the page says so while it happens.
 */
import { type People, people } from '../net/people'
import type { Host, Nearby, Stop } from './host'

export const LOOK_WITHIN_M = 3
export const LOOK_AFTER_MS = 3000
/** After a server that did not answer, the next try waits this long. */
const QUIET_MS = 60_000

export const isLook = (near: Nearby | null): near is Nearby =>
  near !== null && near.by_person && near.distance_m <= LOOK_WITHIN_M && near.near_ms >= LOOK_AFTER_MS

export function countLooks(host: Host, log: People = people, now: () => number = () => performance.now()): Stop {
  /** World key and place of every look of this visit. */
  const sent = new Set<string>()
  let rest = 0
  const look = async (near: Nearby | null): Promise<void> => {
    const world = host.world.value
    if (!host.mayStore || !world?.key || !isLook(near) || now() < rest) return
    const place = `${world.key}/${near.cell}`
    if (sent.has(place)) return
    sent.add(place)
    const got = await log.send('POST /api/looks', { world: world.id, world_key: world.key, visit: log.visit, cell: near.cell })
    if (got.state === 'answered') return
    // Tried again on a later look, unless the server will never take it.
    rest = now() + QUIET_MS
    if (got.state !== 'refused' || got.refusal.code === 'offline' || got.refusal.code === 'limit_reached') sent.delete(place)
  }
  return host.near.follow((near) => void look(near))
}
