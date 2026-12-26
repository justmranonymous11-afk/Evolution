import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { Recorder } from '../src/app/recorder'
import { awakeInTheDark, findSite, type Known } from '../src/app/sites'
import { storedCreature, withBody, withGlobe, withLife } from '../src/app/stand_in'
import type { Observatory } from '../src/app/observatory'
import { chooseBody, medianParts, mostParts, placesInOrder, whyWords } from '../src/app/why'
import { keyRows } from '../src/app/help'
import { LifeWindow, nearestLife } from '../src/app/life_window'
import { CELLS, cellGrid } from '../src/geo/icosphere'
import { Surface } from '../src/geo/surface'
import { TISSUE_COUNT, type Creature, type GeologyState, type LifeState, type PlanetState } from '../src/model/types'
import { WorldModel } from '../src/model/world'
import type { CellCensus, Census } from '../src/net/census'
import type { PacketStream, StreamRequest } from '../src/net/stream'
import { type GlobeFrame, naturalSpeedOffer, recordingLabel, type StoredBody } from '../src/sheets/host'

const BED = -6
const body = (id: number, cell: number, parts: number, x = 0): Creature => ({
  id: BigInt(id), genome: 1n, cell, pigmentNm: 660, skinRgb: [0, 0, 0], biolumRgb: [0, 0, 0], gutFill: 0, energy: 1,
  nodes: Float32Array.from({ length: 4 * parts }, (_, i) => [x + 0.01 * (i >> 2), 0, BED + 0.01, 0.004][i % 4]),
  parents: Uint8Array.from({ length: parts }, (_, i) => Math.max(0, i - 1)), webs: new Uint8Array(0),
  tissue: new Float32Array(parts * TISSUE_COUNT), voltage: new Float32Array(parts), mineral: new Float32Array(parts),
})
const life = (tick: number, ...creatures: Creature[]): LifeState => ({ tick, flora: [], creatures: new Map(creatures.map((c) => [c.id, c])) })
const census = (...creatures: Creature[]): Census => {
  const cells = new Map<number, CellCensus>()
  creatures.forEach((c, i) => {
    const entry = cells.get(c.cell) ?? { cell: c.cell, offset: i, creatures: [] }
    entry.creatures.push(c)
    cells.set(c.cell, entry)
  })
  return { tick: 100, population: creatures.length, cells, flora: new Map() }
}
const facing = (dir: [number, number, number]): number =>
  cellGrid().body.reduce((best, f, i, all) => f.up[0] * dir[0] + f.up[1] * dir[1] + f.up[2] * dir[2]
    > all[best].up[0] * dir[0] + all[best].up[1] * dir[1] + all[best].up[2] * dir[2] ? i : best, 0)
const NOON = facing([1, 0, 0])
const MIDNIGHT = facing([-1, 0, 0])

describe('recording of the place in view', () => {
  const filled = (from: number, to: number, step: number): Recorder => {
    const r = new Recorder()
    for (let t = from; t <= to; t += step) r.push(life(t, body(1, 7, 3, t / 1000), body(2, 900, 3)), [7, 8])
    return r
  }

  it('holds the last 512 ticks of that place only', () => {
    const r = filled(1000, 2000, 4)
    expect(r.held.value).toEqual({ from_tick: 1488, to_tick: 2000 })
    expect(naturalSpeedOffer(r.held.value, 13)).toEqual({ seconds: 16 })
    r.push(life(2004, body(1, 7, 3)), [9])
    expect(r.held.value).toBeNull()
  })

  it('plays 256 ticks in 8 seconds and then ends', async () => {
    const r = filled(1000, 2000, 4)
    const span = { from_tick: 1744, to_tick: 2000 }
    const play = r.cut(span)
    if (!play) throw new Error('nothing held')
    let ended = 0
    play.ended = () => { ended++ }
    play.advance(5000)
    expect(play.at_tick.value).toBe(1744)
    play.advance(9000)
    expect(play.at_tick.value).toBe(1744 + 4 * 32)
    const { from, to, t } = play.sample()
    // Between two frames that were streamed, never beyond them.
    expect(from.tick + t * (to.tick - from.tick)).toBeCloseTo(1872, 9)
    expect(from.creatures.has(2n)).toBe(false)
    play.advance(12_990)
    expect(ended).toBe(0)
    play.advance(13_000)
    expect(ended).toBe(1)
    await expect(play.done).resolves.toBe(true)
    expect(recordingLabel(span)).toBe('Recording, ticks 1,744 to 2,000, natural speed')
  })

  it('refuses a span it does not hold, and can be stopped', async () => {
    const r = filled(1000, 1400, 4)
    expect(r.cut({ from_tick: 900, to_tick: 1300 })).toBeNull()
    const play = r.cut({ from_tick: 1000, to_tick: 1300 })
    play?.stop()
    await expect(play?.done).resolves.toBe(false)
  })

  it('counts what moved', () => {
    const r = new Recorder()
    for (let t = 0; t <= 64; t += 8) r.push(life(t, body(1, 7, 3, t / 1000), body(2, 7, 3)), [7])
    expect(r.moved([1n, 2n], 32)).toEqual({ moved: 1, of: 2 })
    expect(r.moved([1n, 2n], 500)).toBeNull()
  })

  it('counts a body that changed its place, and leaves out one that has just come', () => {
    const r = new Recorder()
    for (let t = 0; t <= 64; t += 8) {
      const here = t < 60 ? 7 : 8
      r.push(life(t, body(1, here, 3), body(2, 7, 3), ...(t < 50 ? [] : [body(3, 7, 3)])), [7, 8])
    }
    expect(r.moved([1n, 2n, 3n], 32)).toEqual({ moved: 1, of: 2 })
  })
})

describe('places of the list', () => {
  const planet = (land: number[] = []): PlanetState => {
    const elevationM = new Float64Array(CELLS).fill(BED)
    for (const c of land) elevationM[c] = 2
    return { tick: 100, seaLevelM: 0, fields: { elevationM } } as PlanetState
  }
  const geology = (vents: number[] = []): GeologyState => {
    const vent = new Uint8Array(CELLS)
    for (const v of vents) vent[v] = 1
    return { vent, river: new Float32Array(CELLS) } as GeologyState
  }
  const lively = census(body(1, NOON, 8), body(2, NOON, 7), body(3, MIDNIGHT, 9))
  const known = (k: Partial<Known> = {}): Known => ({
    planet: planet(), geology: geology(), subsolar: [1, 0, 0], census: lively, scenes: [...lively.cells.values()], visits: null, ...k,
  })

  it('takes sunlit water with life, by day', () => {
    expect(findSite('sunlit_water', known())).toEqual({ cell: NOON, bodies: 2, depthM: 6 })
    // Nobody lives in the light: the place is there all the same, and the row says that nobody is.
    const dark = census(body(3, MIDNIGHT, 9))
    expect(findSite('sunlit_water', known({ census: dark, scenes: [...dark.cells.values()] }))?.bodies).toBe(0)
  })

  it('has no shore without land and no vents without vents', () => {
    expect(findSite('shore', known())).toBeNull()
    expect(findSite('vents', known())).toBeNull()
    expect(findSite('shore', known({ planet: planet([NOON]) }))).toEqual({ cell: NOON, bodies: 2, depthM: -2 })
    expect(findSite('vents', known({ geology: geology([1000, 1001]) }))?.bodies).toBe(0)
  })

  it('knows an unseen place only from the log', () => {
    expect(findSite('unseen', known())).toBeNull()
    const visits = new Array<number>(CELLS).fill(0)
    visits[NOON] = 3
    expect(findSite('unseen', known({ visits }))?.cell).toBe(MIDNIGHT)
    expect(findSite('unseen', known({ visits: visits.fill(1) }))).toBeNull()
  })

  it('counts who is in the dark', () => {
    expect(awakeInTheDark(lively, [1, 0, 0])).toBe(1)
    expect(nearestLife(lively, NOON, 12)?.cell).toBe(NOON)
  })
})

describe('the choice of the opening', () => {
  it('goes by day before night, and to the fullest place when no body is large', () => {
    const c = census(body(1, MIDNIGHT, 9), body(2, NOON, 8))
    expect(placesInOrder([...c.cells.values()], c, [1, 0, 0]).map((o) => [o.place.cell, o.day, o.rich]))
      .toEqual([[NOON, true, true], [MIDNIGHT, false, true]])
    const small = census(body(1, NOON, 2), body(2, 40, 1), body(3, 40, 1))
    expect(placesInOrder([], small, cellGrid().body[40].up)[0]).toMatchObject({ day: true, rich: false, place: { cell: 40 } })
  })

  it('can be repeated: the most parts, then the last one born', () => {
    expect(mostParts([body(9, 7, 5), body(3, 7, 8), body(4, 7, 8), body(2, 7, 8)])?.id).toBe(4n)
    expect(mostParts([])).toBeNull()
    expect(medianParts(census(body(1, 7, 1), body(2, 7, 4), body(3, 7, 4), body(4, 7, 20)))).toBe(4)
  })

  it('says in its sheet by which rule', () => {
    const choice = { id: 1, cell: 7, parts: 13, day: true, rich: true }
    expect(whyWords(choice, 4)).toEqual([
      'The page chose the patch of sea bed with the most large bodies of different builds close together, in shallow, sunlit, level water, and there the body with the most parts.',
      'The chosen body is not typical: half of all living bodies have 4 parts or fewer.',
    ])
    expect(whyWords({ ...choice, rich: false }, null)[0]).toContain('No living body has six parts or more.')
    const night = whyWords({ ...choice, day: false }, null)
    expect(night).toHaveLength(2)
    expect(night[0]).not.toContain('sunlit')
    expect(night[1]).toBe('No place with large bodies was in daylight.')
    expect(whyWords({ ...choice, day: false, rich: false }, null)[1]).toBe('No populated place was in daylight.')
    expect(whyWords({ ...choice, weak: 1 }, null)[1]).toBe('1 body with more parts was passed over, with less than a quarter of its energy left: it may soon be gone.')
  })

  it('passes over a body that is nearly starved, unless all are', () => {
    const surface = new Surface(80)
    surface.update(new Float64Array(CELLS).fill(BED))
    const app = (...creatures: Creature[]): Observatory => {
      const c = census(...creatures)
      const scenes = [...c.cells.values()]
      return { census: c, world: { surface }, bedScenes: scenes, scenes, window: { waiting: true }, liveCell: () => null, subsolar: () => [1, 0, 0], sky: { seaLevelM: 0 } } as unknown as Observatory
    }
    const weak = { ...body(5, NOON, 13), energy: 0.04 }
    expect(chooseBody(app(weak, body(2, NOON, 9)), new Set())).toMatchObject({ id: 2, parts: 9, weak: 1 })
    expect(chooseBody(app(weak), new Set())).toMatchObject({ id: 5, weak: 0 })
    expect(chooseBody(app(weak, body(2, NOON, 9)), new Set([2]))).toMatchObject({ id: 5 })
  })

  it('lists only keys that do something', () => {
    const keys = (s: Parameters<typeof keyRows>[0]): string[] => keyRows(s).map(([k]) => k)
    expect(keys({})).not.toContain('T')
    expect(keys({})).toContain('G')
    expect(keys({ time: { title: 'Time', size: 'band', place: 'time', mount: () => () => {} } })).toContain('T')
  })
})

describe('window of bodies', () => {
  const setup = (): { w: LifeWindow; asked: StreamRequest[] } => {
    const asked: StreamRequest[] = []
    const stream = { state: 'live', retarget: (q: StreamRequest) => { asked.push(q) } } as unknown as PacketStream
    return { w: new LifeWindow(0, (q) => { asked.push(q); return stream }), asked }
  }

  it('moves only when the place in view is outside of it', () => {
    const { w, asked } = setup()
    const c = census(body(1, 10, 3), body(2, 500, 3), body(3, 2000, 3))
    w.aim(10, c, null)
    expect(asked).toMatchObject([{ aoiCell: 10 }])
    const near = life(1, body(1, 10, 3), body(4, 300, 3), body(2, 500, 3))
    w.aim(300, c, near)
    expect(asked).toHaveLength(1)
    w.aim(2000, c, near)
    expect(asked).toHaveLength(2)
    expect(w.waiting).toBe(true)
    expect(w.take(life(2, body(3, 2000, 3)), c)).toBe('cut')
    expect(w.waiting).toBe(false)
  })

  it('asks by position on a server that ignores the place', () => {
    const { w, asked } = setup()
    const c = census(body(1, 10, 3), body(3, 2000, 3))
    w.aim(2000, c, null)
    expect(w.take(life(1, body(1, 10, 3)), c)).toBe('skip')
    expect(asked[1]).toMatchObject({ start: 0 })
    expect(asked[1].aoiCell).toBeUndefined()
  })
})

describe('worlds made of something stored', () => {
  const world = new WorldModel(0)
  const flat = (v: number): Float32Array => new Float32Array(CELLS).fill(v)
  world.accept({
    kind: 'planet', world: 0, scale: { radiusM: 80, adultM: 0.05, oceanDepthM: 10, reliefM: 10, gravityMs2: 9.8 },
    state: {
      tick: 5000, seaLevelM: 0, starK: 5778, luminosity: 1, subsolar: [1, 0, 0], tauDust: 0, tauSulfate: 0, ch4Co2: 0,
      fields: {
        elevationM: new Float64Array(CELLS).fill(BED), temperatureK: flat(290), iceM: flat(0), biomass: flat(0), cloudTau: flat(0),
        albedo: flat(0.1), precipMmH: flat(0), currentMs: new Float32Array(2 * CELLS), windMs: new Float32Array(2 * CELLS),
      },
    },
  }, 0)
  const answer = <T>(name: string): T =>
    (JSON.parse(readFileSync(new URL(`./fixtures/observatory/${name}.json`, import.meta.url), 'utf8')) as { answer: T }).answer

  it('shows a stored planet and leaves the living one alone', () => {
    const f = answer<GlobeFrame>('timeline.frame')
    const old = withGlobe(world, f)
    expect(old?.planet.newest?.tick).toBe(f.tick)
    expect(old?.planet.newest?.fields.elevationM[5]).toBeCloseTo(f.elevation_mm[5] / 1000, 9)
    expect(old?.planet.newest?.fields.temperatureK[5]).toBeCloseTo(f.temperature_centikelvin[5] / 100, 3)
    expect(old?.surface).toBeInstanceOf(Surface)
    expect(old?.life.newest).toBeNull()
    expect(old?.radiusM).toBe(80)
    expect(world.planet.newest?.tick).toBe(5000)
    expect(world.surface?.cellElevation(5)).toBe(BED)
  })

  it('puts a stored body where the living one stands, at its own size', () => {
    const p = answer<{ tick: number; id: number; cell: number; pigment_nm: number; body: StoredBody['body'] }>('portrait.awake')
    const c = storedCreature({ ...p, label: '' }, 7, [0.1, 0.2, BED])
    if (!c || !p.body) throw new Error('no body')
    expect(c.parents).toHaveLength(p.body.parts.length)
    expect(c.nodes[0]).toBeCloseTo(0.1 + p.body.parts[0].at_mm[0] / 1000, 6)
    expect(c.nodes[3]).toBeCloseTo(p.body.parts[0].radius_mm / 1000, 6)
    expect(withBody(world, p.tick, c).life.newest?.creatures.size).toBe(1)
    // Dormant: the place without a body.
    expect(storedCreature({ ...p, body: null, label: '' }, 7, [0, 0, 0])).toBeNull()
    expect(withBody(world, p.tick, null).life.newest?.creatures.size).toBe(0)
  })

  it('keeps the present planet under a recording', () => {
    const shown = withLife(world, world.life)
    expect(shown.planet).toBe(world.planet)
    expect(shown.ready).toBe(world.ready)
  })
})
