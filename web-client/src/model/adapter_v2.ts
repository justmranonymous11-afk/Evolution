/** `GNS3` v2 packets to render model. A later wire version gets its own adapter beside this one. */
import { CELLS } from '../geo/icosphere'
import type { V3 } from '../geo/vec'
import {
  Channel,
  type GeologyBody,
  type MacroBody,
  type MacroOrganism,
  type OrbitalBody,
  type Packet,
  type WeatherBody,
} from '../wire/gns3'
import {
  type Creature,
  type GeologyState,
  type LifeState,
  type ModelUpdate,
  type PlanetState,
  TISSUE_COUNT,
  type WeatherState,
  type WorldScale,
} from './types'

const floats = (n = CELLS): Float32Array => new Float32Array(n)

/** A globe frame is only usable whole: every cell exactly once. */
function requireAllCells(cells: { cell: number }[], what: string): void {
  const seen = new Uint8Array(CELLS)
  for (const c of cells) if (c.cell < CELLS) seen[c.cell] = 1
  const missing = seen.reduce((n, s) => n + 1 - s, 0)
  if (missing > 0 || cells.length !== CELLS) {
    throw new Error(`${what} frame covers ${CELLS - missing} of ${CELLS} cells`)
  }
}

function planet(tick: number, b: OrbitalBody): PlanetState {
  requireAllCells(b.cells, 'orbital')
  const f = {
    elevationM: new Float64Array(CELLS),
    temperatureK: floats(),
    iceM: floats(),
    biomass: floats(),
    cloudTau: floats(),
    albedo: floats(),
    precipMmH: floats(),
    currentMs: floats(2 * CELLS),
    windMs: floats(2 * CELLS),
  }
  for (const c of b.cells) {
    const i = c.cell
    f.elevationM[i] = c.elev_mm / 1000
    f.temperatureK[i] = c.temp_ck / 100
    f.iceM[i] = c.ice_mm / 1000
    f.biomass[i] = c.biomass_q
    f.cloudTau[i] = c.cloud_q / 25.5
    f.albedo[i] = c.albedo_q / 255
    f.precipMmH[i] = c.precip_q / 100
    f.currentMs[2 * i] = c.flow_uv[0] / 100
    f.currentMs[2 * i + 1] = c.flow_uv[1] / 100
    f.windMs[2 * i] = c.wind_uv[0] / 10
    f.windMs[2 * i + 1] = c.wind_uv[1] / 10
  }
  return {
    tick,
    seaLevelM: b.sea_level_m,
    starK: b.t_star_k,
    luminosity: b.luminosity,
    subsolar: b.subsolar,
    tauDust: b.tau_dust,
    tauSulfate: b.tau_so2,
    ch4Co2: b.ch4_co2_ratio,
    fields: f,
  }
}

function geology(tick: number, b: GeologyBody): GeologyState {
  requireAllCells(b.cells, 'geology')
  const s: GeologyState = {
    tick,
    plate: new Uint8Array(CELLS),
    continental: new Uint8Array(CELLS),
    convergent: new Uint8Array(CELLS),
    spreading: new Uint8Array(CELLS),
    vent: new Uint8Array(CELLS),
    crustAgeMyr: floats(),
    orogenyM: floats(),
    river: floats(),
    lavaFlux: floats(),
    lavaK: floats(),
    ashM: floats(),
  }
  for (const c of b.cells) {
    const i = c.cell
    s.plate[i] = c.plate_id
    s.continental[i] = c.flags & 1
    s.convergent[i] = (c.flags >> 1) & 1
    s.spreading[i] = (c.flags >> 2) & 1
    s.vent[i] = (c.flags >> 3) & 1
    s.crustAgeMyr[i] = c.age_kyr / 1000
    s.orogenyM[i] = c.orogeny_q / 100
    s.river[i] = c.river_q
    s.lavaFlux[i] = c.lava_flux
    s.lavaK[i] = c.lava_temp_k
    s.ashM[i] = c.ash_q / 1000
  }
  return s
}

function weather(tick: number, b: WeatherBody): WeatherState {
  requireAllCells(b.cells, 'weather')
  const s: WeatherState = { tick, snowFraction: floats(), humidity: floats(), waveHeightM: floats() }
  for (const c of b.cells) {
    s.snowFraction[c.cell] = c.snow_frac_q / 255
    s.humidity[c.cell] = c.rh_q / 255
    s.waveHeightM[c.cell] = c.wave_h_m
  }
  return s
}

const rgb = (q: number[]): V3 => [q[0] / 255, q[1] / 255, q[2] / 255]

/**
 * Juveniles stream only their developed nodes while `webs` and `parent` can still name adult ones
 * (`docs/PHASE_B_ARCHITECTURE.md` section 2.1): such webs are dropped and such parents become roots.
 */
export function creature(o: MacroOrganism): Creature {
  const n = o.nodes.length
  const c: Creature = {
    id: o.id,
    genome: o.genome_hash,
    cell: o.cell,
    pigmentNm: o.pigment_nm,
    skinRgb: rgb(o.chromo_rgba),
    biolumRgb: rgb(o.biolum_rgb),
    gutFill: o.gut_fill_q / 255,
    energy: o.atp_norm_q / 255,
    nodes: new Float32Array(4 * n),
    parents: Uint8Array.from(o.nodes, (node, i) => (node.parent < n ? node.parent : i)),
    webs: Uint8Array.from(o.webs.filter((w) => w[0] < n && w[1] < n && w[2] < n).flat()),
    tissue: new Float32Array(TISSUE_COUNT * n),
    voltage: Float32Array.from(o.nodes, (node) => node.v_mem_q / 127),
    mineral: Float32Array.from(o.nodes, (node) => node.mineral_q / 255),
  }
  o.nodes.forEach((node, i) => {
    c.nodes.set([node.pos[0], node.pos[1], node.pos[2], node.radius_m], 4 * i)
    c.tissue.set(node.tissue.map((q) => q / 255), TISSUE_COUNT * i)
  })
  return c
}

function life(tick: number, b: MacroBody): LifeState {
  const drawable = b.organisms.filter((o) => o.nodes.length > 0 && o.cell < CELLS)
  return {
    tick,
    creatures: new Map(drawable.map((o) => [o.id, creature(o)])),
    flora: b.flora.map((f) => ({ id: f.id, cell: f.cell, pos: f.pos })),
  }
}

function worldScale(b: OrbitalBody): WorldScale | null {
  const f = b.frame
  return f && {
    radiusM: f.radius_m,
    adultM: f.adult_m,
    oceanDepthM: f.ocean_depth_m,
    reliefM: f.relief_m,
    gravityMs2: f.gravity_ms2,
  }
}

/** Returns null for the per-organism channels, which no view uses yet. */
export function adaptV2(p: Packet): ModelUpdate | null {
  const tick = Number(p.tick)
  const { world, body } = p
  switch (body.channel) {
    case Channel.Orbital:
      return { kind: 'planet', world, state: planet(tick, body), scale: worldScale(body) }
    case Channel.Macro:
      return { kind: 'life', world, state: life(tick, body) }
    case Channel.Geology:
      return { kind: 'geology', world, state: geology(tick, body) }
    case Channel.Weather:
      return { kind: 'weather', world, state: weather(tick, body) }
    default:
      return null
  }
}
