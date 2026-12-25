/** "Why this one?" and the choice behind it: the body the opening goes down to. */
import type { Observatory } from './observatory'
import { bestPatch } from './framing'
import { make } from '../hud/dom'
import { count } from '../hud/dom'
import type { Census, CellCensus } from '../net/census'
import type { Creature } from '../model/types'
import { cellGrid } from '../geo/icosphere'
import { dot, type V3 } from '../geo/vec'

/** Cosine of the star's height from which it is day enough to see without a lamp. */
const DAY = 0.15

export interface Choice {
  id: number
  cell: number
  parts: number
  day: boolean
  /** False when no body on the planet has six parts, so the fullest place was taken. */
  rich: boolean
}

/** Places in the order of the rule: rich ones by day, rich ones by night, then the fullest. */
export function placesInOrder(scenes: CellCensus[], census: Census, subsolar: V3): { place: CellCensus; day: boolean; rich: boolean }[] {
  const { body } = cellGrid()
  const day = (c: CellCensus): boolean => dot(body[c.cell].up, subsolar) > DAY
  const rich = scenes.length > 0
  const list = rich ? scenes : [...census.cells.values()].sort((a, b) => b.creatures.length - a.creatures.length || a.cell - b.cell)
  return [...list.filter(day).map((place) => ({ place, day: true, rich })), ...list.filter((c) => !day(c)).map((place) => ({ place, day: false, rich }))]
}

/**
 * The body with the most parts. Among equals the last one born, which is the highest number: the choice can be repeated,
 * and the body is the least likely to die of age while a person is with it.
 */
export function mostParts(bodies: Iterable<Creature>): Creature | null {
  let best: Creature | null = null
  for (const c of bodies) {
    if (!best || c.parents.length > best.parents.length || (c.parents.length === best.parents.length && c.id > best.id)) best = c
  }
  return best
}

/** The next body by the rule, leaving out those known to be gone. Null when nobody is left. */
export function chooseBody(app: Observatory, without: ReadonlySet<number>, stayIn: number | null = null): Choice | null {
  const { census } = app
  const { surface } = app.world
  if (!census || !surface) return null
  const beds = app.bedScenes
  const order = placesInOrder(beds.length > 0 ? beds : app.scenes, census, app.subsolar())
  const first = stayIn === null ? [] : order.filter((o) => o.place.cell === stayIn)
  for (const { place, day, rich } of [...first, ...order]) {
    const known = (app.window.waiting ? null : app.liveCell(place.cell)) ?? place
    const creatures = known.creatures.filter((c) => !without.has(Number(c.id)))
    const patch = creatures.length === 0 ? null : bestPatch(surface, { ...known, creatures }, app.sky.seaLevelM)
    const who = patch && mostParts(patch.bodies)
    if (who) return { id: Number(who.id), cell: place.cell, parts: who.parents.length, day, rich }
  }
  return null
}

/** The middle one of all counted bodies by number of parts: half have as many or fewer. */
export function medianParts(census: Census): number | null {
  const parts = [...census.cells.values()].flatMap((c) => c.creatures.map((k) => k.parents.length)).sort((a, b) => a - b)
  return parts.length === 0 ? null : parts[(parts.length - 1) >> 1]
}

export function whyWords(choice: Choice | null, median: number | null): string[] {
  const rule = choice === null || choice.rich
    ? 'The page chose the patch of sea bed with the most large bodies of different builds close together, in shallow, sunlit, level water, and there the body with the most parts.'
    : 'No living body has six parts or more. The page chose the place with the most bodies, and there the body with the most parts.'
  const night = choice !== null && !choice.day ? ['No populated place was in daylight, so it is the best one at night.'] : []
  const typical = median === null ? [] : [`It is not typical: half of all living bodies have ${count(median)} ${median === 1 ? 'part' : 'parts'} or fewer.`]
  return [rule, ...night, ...typical]
}

export const whySheet = (root: HTMLElement, choice: Choice | null, median: number | null): void =>
  root.append(...whyWords(choice, median).map((w) => make('p', {}, w)))
