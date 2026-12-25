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
  /** Why the world has stopped for good, or null. */
  stopped: string | null
  /** Speed of the world as the server reports it; null while unknown, 0 while it is held. */
  ticksPerSecond: number | null
  /** Tick of the picture on screen. */
  tick: number
  /** Ticks from the picture to where the world is now. */
  behind: number
  /** Seconds since the server last sent anything at all. */
  silentS: number
}

/** `late`: connected, with an old picture. It looks like `quiet`; being late is not a fault. */
export type Lamp = 'live' | 'late' | 'quiet' | 'fault'

/** A picture older than this is not called live. */
const LATE_S = 5
/** The server answers every 5 s at least. After this long nobody knows where the world is. */
const SILENT_S = 15

const n = (v: number): string => Math.round(v).toLocaleString('en')

export function describeLink(r: LinkReading): { lamp: Lamp; text: string } {
  if (r.missing) return { lamp: 'fault', text: 'This server has no such world' }
  if (r.state === 'refused') return { lamp: 'fault', text: `The stream could not be read: ${r.fault}` }
  if (r.state === 'lost' && r.met) {
    return { lamp: 'fault', text: `Connection lost, trying again. The picture is from tick ${n(r.tick)}` }
  }
  if (r.state !== 'live' || !r.met) return { lamp: 'quiet', text: 'Connecting' }
  if (r.silentS > SILENT_S) {
    return { lamp: 'fault', text: `No answer from the server for ${n(Math.floor(r.silentS))} s. The picture is from tick ${n(r.tick)}` }
  }
  const behind = Math.round(r.behind)
  const speed = r.ticksPerSecond
  // Without speed the lateness has no measure in seconds; a burst of frames is a few ticks.
  if (behind >= 3 && (speed ? behind / speed > LATE_S : speed === 0 || behind > 32)) {
    return { lamp: 'late', text: `Picture is ${n(behind)} ticks old` }
  }
  if (r.stopped !== null) return { lamp: 'quiet', text: `The world stopped at tick ${n(r.tick)}` }
  if (speed === 0) return { lamp: 'quiet', text: `The world is paused at tick ${n(r.tick)}` }
  return { lamp: 'live', text: speed === null ? 'Live' : `Live, ${speed < 10 ? speed.toFixed(1) : n(speed)} ticks/s` }
}
