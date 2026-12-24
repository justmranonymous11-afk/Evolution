import { describe, expect, it } from 'vitest'
import { CELLS } from '../src/geo/icosphere'
import { adaptV2, creature } from '../src/model/adapter_v2'
import { Timeline } from '../src/model/timeline'
import { Channel, type MacroOrganism, type OrbitalCell } from '../src/wire/gns3'

const node = (parent: number): MacroOrganism['nodes'][number] => ({
  pos: [0, 0, -5], radius_m: 0.004, parent, v_mem_q: -89, mineral_q: 51, tissue: [255, 0, 0, 0, 0, 0, 0, 0],
})

describe('adapter v2', () => {
  it('guards juvenile web and parent indices', () => {
    const juvenile: MacroOrganism = {
      id: 9n, genome_hash: 1n, cell: 3, pigment_nm: 660, chromo_rgba: [0, 51, 255, 220], biolum_rgb: [0, 0, 0],
      gut_fill_q: 0, atp_norm_q: 255,
      nodes: [node(255), node(0), node(7)],
      webs: [[0, 1, 2], [0, 2, 3], [5, 1, 0]],
    }
    const c = creature(juvenile)
    expect([...c.parents]).toEqual([0, 0, 2])
    expect([...c.webs]).toEqual([0, 1, 2])
    expect(c.skinRgb).toEqual([0, 0.2, 1])
    expect(c.voltage[0]).toBeCloseTo(-0.7, 2)
  })

  it('refuses a globe frame with missing cells', () => {
    const cell = (i: number): OrbitalCell => ({
      cell: i, temp_ck: 29015, elev_mm: -4200, ice_mm: 0, biomass_q: 3, albedo_q: 255, cloud_q: 51,
      precip_q: 1, flow_uv: [1, 2], wind_uv: [10, -20],
    })
    const packet = (n: number) => ({
      world: 0, tick: 5n,
      body: {
        channel: Channel.Orbital, sea_level_m: 0, t_star_k: 5778, luminosity: 1, subsolar: [1, 0, 0] as [number, number, number],
        tau_dust: 0, tau_so2: 0, ch4_co2_ratio: 0, flags: 0, frame: null, clocks: null,
        cells: Array.from({ length: n }, (_, i) => cell(i)),
      },
    })
    expect(() => adaptV2(packet(CELLS - 1))).toThrow(/2561 of 2562/)
    const u = adaptV2(packet(CELLS))
    if (u?.kind !== 'planet') throw new Error('expected a planet update')
    expect(u.state.fields.elevationM[17]).toBe(-4.2)
    expect(u.state.fields.temperatureK[17]).toBeCloseTo(290.15, 3)
    expect(u.state.fields.cloudTau[17]).toBeCloseTo(2, 5)
    expect(u.state.fields.windMs[35]).toBe(-2)
  })
})

describe('timeline', () => {
  const state = (tick: number) => ({ tick })

  it('never extrapolates past the newest streamed state', () => {
    const t = new Timeline<{ tick: number }>()
    t.push(state(100), 0)
    expect(t.advance(5_000)).toBe(100)
    t.push(state(164), 10_000)
    expect(t.advance(60_000)).toBe(164)
    expect(t.sample()).toMatchObject({ from: { tick: 164 }, to: { tick: 164 }, t: 0 })
  })

  it('interpolates between the two states around the playhead', () => {
    const t = new Timeline<{ tick: number }>()
    t.push(state(0), 0)
    t.push(state(64), 1000)
    expect(t.advance(1500)).toBeCloseTo(32)
    expect(t.sample()).toMatchObject({ from: { tick: 0 }, to: { tick: 64 }, t: 0.5 })
    expect(t.ticksPerSecond).toBeCloseTo(64)
  })

  it('advances steadily through regular bursts and restarts on a rewind', () => {
    const t = new Timeline<{ tick: number }>()
    let previous = 0
    for (let ms = 0; ms <= 8000; ms += 50) {
      if (ms % 1000 === 0) t.push(state((ms / 1000) * 64), ms)
      const at = t.advance(ms)
      expect(at).toBeGreaterThanOrEqual(previous)
      expect(at - previous).toBeLessThan(6.5)
      previous = at
    }
    expect(t.push(state(8), 9000)).toBe(true)
    expect(t.advance(9000)).toBe(8)
  })
})
