/** What the link line says. "Live" is a claim about the picture, not about the socket. */
import type { LinkState } from '../net/stream'

export interface LinkReading {
  state: LinkState
  /** Why a stream was refused. */
  fault: string | null
  /** The server answers but has no such world. */
  missing: boolean
  /** Whether any frame has arrived since the page opened. */
  met: boolean
  /** Seconds since the newest frame. */
  age: number
  /** Speed of the world as the server reports it; null while unknown. */
  ticksPerSecond: number | null
  /** Ticks from the picture to where the world is now. */
  behind: number
}

export type Lamp = 'live' | 'waiting' | 'connecting' | 'lost' | 'refused'

/** A picture older than this is not called live. */
const LATE_S = 5

export function describeLink(r: LinkReading): { lamp: Lamp; text: string } {
  if (r.missing) return { lamp: 'refused', text: 'The server has no such world' }
  if (r.state === 'refused') return { lamp: 'refused', text: `Stream refused: ${r.fault}` }
  if (r.state === 'lost') return { lamp: 'lost', text: r.met ? 'Connection lost, retrying' : 'Cannot connect, retrying' }
  if (r.state === 'connecting') return { lamp: 'connecting', text: 'Connecting' }
  const speed = r.ticksPerSecond ?? 0
  const behind = Math.round(r.behind)
  if (behind >= 3 && (speed > 0 ? behind / speed > LATE_S : r.age > LATE_S)) {
    return { lamp: 'waiting', text: `Behind by ${behind.toLocaleString('en')} ticks` }
  }
  if (r.ticksPerSecond === 0) return { lamp: 'waiting', text: 'Connected, world is paused' }
  if (r.age > Math.max(LATE_S, speed > 0 ? 3 / speed : 0)) {
    return { lamp: 'waiting', text: `Connected, last frame ${Math.round(r.age)} s ago` }
  }
  return { lamp: 'live', text: speed > 0 ? `Live, ${speed < 10 ? speed.toFixed(1) : Math.round(speed).toLocaleString('en')} ticks/s` : 'Live' }
}
