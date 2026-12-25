/** What is in the picture, in words made only from streamed and counted values, for the key D. */
import { formatLength } from '../camera/scale'
import { cellGrid, nearestCell } from '../geo/icosphere'
import { count } from '../hud/dom'
import type { PlanetState } from '../model/types'
import type { Moved } from './recorder'
import { dot, type V3 } from '../geo/vec'

export interface InWords {
  planet: PlanetState
  subsolar: V3
  radiusM: number
  /** The middle of the picture. */
  dir: V3
  /** Eye to focus, metres. */
  distanceM: number
  /** Whether one place fills the picture. */
  close: boolean
  tick: number
  /** Bodies awake in the place at the last count, or on the planet; null before the first count. */
  bodies: number | null
  /** Bodies in the picture with their number of parts. */
  inView: { id: number; parts: number; away: number }[]
  lamp: boolean
  /** How much longer the picture is exposed than one of level ground at noon under a clear sky. */
  longer: number
  /** Bodies in the picture that moved more than a tenth of their length in the last second of the world, and of how many it is known. */
  moved: Moved | null
}

const celsius = (k: number): string => `${(k - 273.15).toFixed(1)} \u00b0C`

export function lightWords(height: number, lamp: boolean): string {
  const deg = Math.round((Math.asin(Math.min(1, Math.max(-1, height))) * 180) / Math.PI)
  const star = deg > 0 ? `The star stands ${deg}\u00b0 above the horizon.` : `It is night; the star is ${-deg}\u00b0 below the horizon.`
  return lamp ? `${star} The lamp is on. It belongs to the camera and does not touch the world.` : star
}

/** Every place is exposed for its own light, so a dark one does not look dark: the words say it. */
export function exposureWords(longer: number): string | null {
  if (longer >= 1.5) return `The picture is exposed ${longer < 9.5 ? longer.toFixed(longer < 2.95 ? 1 : 0) : count(Number(longer.toPrecision(2)))} times longer than land at noon would need.`
  return longer <= 1 / 1.5 ? `The picture is exposed ${(1 / longer).toFixed(1)} times shorter than land at noon would need.` : null
}

export function movedWords({ moved, of }: Moved, inView: number): string {
  const who = of === inView ? '' : ` This is known of ${count(of)} of the ${count(inView)}.`
  const all = of === inView ? 'them' : 'those'
  if (moved === 0) return `None of ${all} moved by a tenth of its length in the last second of this world.${who}`
  const one = moved === 1
  return `${count(moved)} of ${all} moved by more than a tenth of ${one ? 'its' : 'their'} length in the last second of this world, with the water or by ${one ? 'itself' : 'themselves'}.${who}`
}

export function describe(v: InWords): string[] {
  const f = v.planet.fields
  const out = [`Tick ${count(v.tick)}.`]
  if (!v.close) {
    out.push(`The whole planet from ${formatLength(v.distanceM)} away, ${count(2 * v.radiusM)} metres across.`)
    out.push(`Mean temperature ${celsius(f.temperatureK.reduce((a, b) => a + b, 0) / f.temperatureK.length)}.`)
    if (v.bodies !== null) out.push(`${count(v.bodies)} bodies are awake.`)
    return out
  }
  const cell = nearestCell(v.dir)
  const depth = v.planet.seaLevelM - f.elevationM[cell]
  const pair = (a: Float32Array): number => Math.hypot(a[2 * cell], a[2 * cell + 1])
  out.push(depth > 0 ? `Place ${count(cell)}, sea bed under ${formatLength(depth)} of water.` : `Place ${count(cell)}, land ${formatLength(-depth)} above the sea.`)
  out.push(`${celsius(f.temperatureK[cell])}. ${depth > 0 ? `Current ${(100 * pair(f.currentMs)).toFixed(0)} cm/s` : `Wind ${pair(f.windMs).toFixed(1)} m/s`}.`)
  out.push(lightWords(dot(cellGrid().body[cell].up, v.subsolar), v.lamp))
  const exposed = exposureWords(v.longer)
  if (exposed) out.push(exposed)
  if (v.bodies !== null) out.push(v.bodies === 0 ? 'Nobody is awake in this place.' : `${count(v.bodies)} ${v.bodies === 1 ? 'body is' : 'bodies are'} awake in this place.`)
  if (v.inView.length > 0) {
    const near = v.inView.reduce((a, b) => a.away < b.away ? a : b)
    out.push(`${count(v.inView.length)} in the picture. The nearest is organism ${count(near.id)}, ${near.parts} ${near.parts === 1 ? 'part' : 'parts'}, ${formatLength(near.away)} away.`)
    if (v.moved !== null && v.moved.of > 0) out.push(movedWords(v.moved, v.inView.length))
  }
  return out
}
