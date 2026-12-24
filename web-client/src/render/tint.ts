/** Colour of the living carbon of each cell, from the pigments of the organisms counted in it. */
import { CELLS } from '../geo/icosphere'
import type { V3 } from '../geo/vec'
import type { Creature } from '../model/types'

export interface LifeTint {
  /** Reflectance per cell, linear sRGB. */
  rgb: Float32Array
  /** 1 where at least one organism was counted. */
  known: Uint8Array
}

/** Node volume, up to a constant: larger bodies hold more of the carbon. */
function volume(c: Creature): number {
  let v = 0
  for (let i = 3; i < c.nodes.length; i += 4) v += c.nodes[i] ** 3
  return v
}

export function lifeTint(
  cells: Iterable<{ cell: number; creatures: Creature[] }>, reflectance: (pigmentNm: number) => V3,
): LifeTint {
  const rgb = new Float32Array(3 * CELLS)
  const known = new Uint8Array(CELLS)
  for (const { cell, creatures } of cells) {
    if (cell >= CELLS) continue
    let sum = 0
    const mix = [0, 0, 0]
    for (const c of creatures) {
      const v = volume(c)
      const color = reflectance(c.pigmentNm)
      sum += v
      for (let d = 0; d < 3; d++) mix[d] += v * color[d]
    }
    if (sum <= 0) continue
    known[cell] = 1
    for (let d = 0; d < 3; d++) rgb[3 * cell + d] = mix[d] / sum
  }
  return { rgb, known }
}
