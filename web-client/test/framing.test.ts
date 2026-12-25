import { describe, expect, it } from 'vitest'
import { afloat, bestPatch, daySide, fitted, frameBody, frameScene, hasNeighbour } from '../src/app/framing'
import { inFrame } from '../src/camera/pick'
import type { CellCensus } from '../src/net/census'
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

  it('knows whether another body lies beside one, so that the page has to say which it means', () => {
    const beside = (x: number): Creature => ({ ...body(ring.map(([a, b, z]): V3 => [a + x, b, z])), id: 2n })
    expect(hasNeighbour(surface, body(ring), [body(ring)], 0)).toBe(false)
    expect(hasNeighbour(surface, body(ring), [beside(0.07)], 0)).toBe(true)
    expect(hasNeighbour(surface, body(ring), [beside(0.4)], 0)).toBe(false)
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

describe('a body in a narrow window', () => {
  it('is whole and in the middle, as on a telephone', () => {
    const { share, shift } = fitted(0.52, [-1 / 3, 0.08], 390 / 844)
    expect(shift).toEqual([0, 0.08])
    // The radius in pixels against half the width.
    expect(share * 844 / 2).toBeLessThan(390 / 2)
    expect(fitted(0.2, [0, 0], 390 / 844).share).toBe(0.2)
    expect(fitted(0.52, [-1 / 3, 0.08], 16 / 9)).toEqual({ share: 0.52, shift: [-1 / 3, 0.08] })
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

describe('a place with bodies at two heights', () => {
  const surface = new Surface(80)
  surface.update(new Float64Array(CELLS).fill(-6))
  const sky = { subsolar: cellGrid().body[CELL].up, seaLevelM: 0 }
  const chain = (id: number, x: number, z: number, n: number): Creature =>
    ({ ...body(Array.from({ length: n }, (_, i): V3 => [x + 0.01 * i, 0, z])), id: BigInt(id) })
  const cell = (...creatures: Creature[]): CellCensus => ({ cell: CELL, offset: 0, creatures })
  const seen = (c: CellCensus): bigint[] => {
    const frame = { view: frameScene(surface, c, sky), radiusM: 80, width: 1600, height: 900 }
    return c.creatures.filter((b) => inFrame(frame, placeBody(surface, CELL, b.nodes, 0).centre)).map((b) => b.id)
  }

  it('is not shown as the empty water between them', () => {
    const up = cell(chain(1, 0, 0.01, 8), chain(2, 0.05, 0.01, 7), chain(3, 0, 0.17, 8), chain(4, 0.05, 0.17, 8))
    expect(bestPatch(surface, up, 0)?.bodies).toHaveLength(2)
    expect(seen(up).length).toBeGreaterThanOrEqual(2)
    // Close to each other they are one patch.
    expect(bestPatch(surface, cell(chain(1, 0, 0.01, 8), chain(2, 0.05, 0.05, 7)), 0)?.bodies).toHaveLength(2)
  })

  it('has somebody in the picture wherever the bodies are', () => {
    for (const z of [0.01, 0.3, 2, 5]) expect(seen(cell(chain(1, 0, z, 8)))).toEqual([1n])
  })

  it('knows a body that is on its way through the water', () => {
    expect(afloat(surface, cell(chain(1, 0, 0.01, 8)), 0)).toBeNull()
    expect(afloat(surface, cell(chain(1, 0, 0.6, 8), chain(2, 0.05, 0.6, 5)), 0)?.id).toBe(1n)
    expect(afloat(surface, cell(), 0)).toBeNull()
  })
})
