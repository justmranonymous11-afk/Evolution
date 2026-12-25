import { describe, expect, it } from 'vitest'
import { daySide, frameBody } from '../src/app/framing'
import { poseOf, toScreen } from '../src/camera/view'
import { CELLS, cellGrid, nearestCell } from '../src/geo/icosphere'
import { Surface } from '../src/geo/surface'
import { dot, sub, unit, type V3 } from '../src/geo/vec'
import { TISSUE_COUNT, type Creature, type PlanetState } from '../src/model/types'
import { placeBody } from '../src/model/world'

const CELL = 1423
const sun = unit([0.8, -0.5, 0.33])

const body = (points: V3[]): Creature => {
  const n = points.length
  return {
    id: 1n, genome: 1n, cell: CELL, pigmentNm: 660, skinRgb: [0, 0, 0], biolumRgb: [0, 0, 0], gutFill: 0, energy: 1,
    nodes: Float32Array.from(points.flatMap(([x, y, z]) => [x, y, -6 + z, 0.004])),
    parents: Uint8Array.from({ length: n }, () => 0), webs: new Uint8Array(0),
    tissue: new Float32Array(n * TISSUE_COUNT), voltage: new Float32Array(n), mineral: new Float32Array(n),
  }
}

describe('close-up of a body', () => {
  const surface = new Surface(80)
  surface.update(new Float64Array(CELLS).fill(-6))
  const sky = { subsolar: cellGrid().body[CELL].up, seaLevelM: 0 }
  const ring = Array.from({ length: 12 }, (_, i): V3 => [0.03 * Math.cos(i / 1.91), 0.03 * Math.sin(i / 1.91), 0.004])

  it('looks down more on a flat body than on one that stands up', () => {
    const upright = ring.map(([x, y, z]): V3 => [x, z, 0.035 + y])
    const flat = frameBody(surface, body(ring), [], sky)
    const tall = frameBody(surface, body(upright), [], sky)
    expect(tall.tilt).toBe(1.3)
    expect(flat.tilt).toBeLessThan(1.15)
  })

  it('stays low beside a bushy body and has the middle of its extent in the middle', () => {
    const bush = Array.from({ length: 30 }, (_, i): V3 => {
      const z = 1 - (2 * i + 1) / 30
      const a = 2.4 * i
      return [0.03 * Math.sqrt(1 - z * z) * Math.cos(a), 0.03 * Math.sqrt(1 - z * z) * Math.sin(a), 0.034 + 0.03 * z]
    })
    expect(frameBody(surface, body(bush), [], sky).tilt).toBe(1.3)
    // Twenty nodes crowded at one end do not pull the centre there.
    const club = [[0, 0, 0.004], [0.06, 0, 0.004], ...Array.from({ length: 20 }, () => [0.06, 0, 0.004])] as V3[]
    const c = placeBody(surface, CELL, body(club).nodes, 0)
    const middle = sub(c.centre, c.root)
    expect(dot(middle, cellGrid().body[CELL].east)).toBeCloseTo(0.03, 6)
    expect(c.radius).toBeCloseTo(0.034, 6)
  })

  it('stays low beside a body that is only a line', () => {
    const line = Array.from({ length: 6 }, (_, i): V3 => [0.012 * i, 0, 0.004])
    expect(frameBody(surface, body(line), [], sky).tilt).toBe(1.3)
  })
})

describe('a body in a scene', () => {
  const surface = new Surface(80)
  surface.update(new Float64Array(CELLS).fill(-6))
  const sky = { subsolar: cellGrid().body[CELL].up, seaLevelM: 0 }
  const ring = (x: number, y: number): V3[] =>
    Array.from({ length: 12 }, (_, i): V3 => [x + 0.03 * Math.cos(i / 1.91), y + 0.03 * Math.sin(i / 1.91), 0.004])

  it('is seen from low down, with its neighbour behind it and not cut off in front', () => {
    const who = body(ring(0, 0))
    const other = { ...body(ring(0.12, 0)), id: 2n }
    const view = frameBody(surface, who, [who, other], sky, { share: 0.36, shift: [-1 / 3, 0.08], aspect: 16 / 9 })
    expect(view.tilt).toBeGreaterThan(1.1)
    const at = toScreen(poseOf(view, 80), [-1 / 3, 0.08], placeBody(surface, CELL, other.nodes, 0).centre, 1600, 900)
    expect(at.x).toBeGreaterThan(100)
    expect(at.x).toBeLessThan(1500)
    expect(at.y).toBeGreaterThan(50)
    expect(at.y).toBeLessThan(650)
  })
})

describe('view of the day side', () => {
  const planet = (elevationM: Float64Array): PlanetState => ({
    seaLevelM: 0, fields: { elevationM, biomass: new Float32Array(CELLS), cloudTau: new Float32Array(CELLS).fill(0.3) },
  }) as PlanetState

  it('turns away from peaks that would stand out past the limb', () => {
    const e = new Float64Array(CELLS).fill(-6)
    const plain = daySide(planet(e), sun, 80)
    // A peak where the limb of that view is.
    const side = unit([-plain.dir[1], plain.dir[0], 0])
    const at = nearestCell(side)
    e[at] = 18
    const turned = daySide(planet(e), sun, 80)
    const facing = (v: V3): number => dot(cellGrid().body[at].up, v)
    const out = (f: number): number => 98 * Math.sqrt(1 - f * f) - 80
    expect(out(facing(plain.dir))).toBeGreaterThan(16)
    expect(out(facing(turned.dir))).toBeLessThan(10)
    expect(dot(turned.dir, sun)).toBeGreaterThan(0.7)
  })
})
