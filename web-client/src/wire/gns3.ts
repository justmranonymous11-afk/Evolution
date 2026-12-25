/**
 * Strict `GNS3` decoder: v2, and v3 of the macro channel. Field order and names follow
 * `protocol/src/wire.rs`; the accepted byte strings are the same as
 * `protocol/golden_vectors/verify.ts`.
 */
import { Reader, WireError } from './reader'

export const GNS3_VERSION = 2
export const GNS3_MACRO_VERSION = 3
export const HEADER_BYTES = 24
const MAGIC = 0x33534e47 // "GNS3" little-endian

export const Channel = {
  Orbital: 1,
  Macro: 2,
  Geology: 3,
  Weather: 4,
  Microscopy: 5,
  Acoustic: 6,
  Predictive: 7,
} as const
export type Channel = (typeof Channel)[keyof typeof Channel]

export type Vec3 = [number, number, number]

export interface SimilarityFrame {
  radius_m: number
  adult_m: number
  ocean_depth_m: number
  relief_m: number
  coriolis_s: number
  horizontal_m: number
  ocean_speed_ms: number
  air_speed_ms: number
  gravity_ms2: number
}

export interface TimeScales {
  division_ticks: bigint
  generation_ticks: bigint
  glacial_ticks: bigint
  wilson_ticks: bigint
  dx_m: number
  advective_ms: number
  plate_m_per_tick: number
  ice_diffusion_number: number
  geo_accel: number
  cryo_accel: number
  orbital_accel: number
  carbon_accel: number
  nutrient_accel: number
}

export interface OrbitalCell {
  cell: number
  temp_ck: number
  elev_mm: number
  ice_mm: number
  biomass_q: number
  albedo_q: number
  cloud_q: number
  precip_q: number
  flow_uv: [number, number]
  wind_uv: [number, number]
}

export interface OrbitalBody {
  channel: typeof Channel.Orbital
  sea_level_m: number
  t_star_k: number
  luminosity: number
  subsolar: Vec3
  tau_dust: number
  tau_so2: number
  ch4_co2_ratio: number
  /** Raw flag byte: bit 0 = `frame` present, bit 1 = `clocks` present. */
  flags: number
  frame: SimilarityFrame | null
  clocks: TimeScales | null
  cells: OrbitalCell[]
}

export interface MacroNode {
  pos: Vec3
  radius_m: number
  parent: number
  v_mem_q: number
  mineral_q: number
  /** Photo, chemo, gut, muscle, neural, structure, hydro + vascular, lipid + adhesive + cuticle. */
  tissue: number[]
}

export interface MacroOrganism {
  id: bigint
  genome_hash: bigint
  cell: number
  pigment_nm: number
  chromo_rgba: number[]
  biolum_rgb: number[]
  gut_fill_q: number
  atp_norm_q: number
  nodes: MacroNode[]
  webs: Vec3[]
}

/** Body node of a plant that is not an organism. */
export interface FloraNode {
  /** Swayed position, in the same axes as `MacroNode.pos`. */
  pos: Vec3
  radius_m: number
  /** Index into the same list; 255 if the node hangs on the anchor. */
  parent: number
}

/**
 * One sway solver: either the sway of an anchored organism, which the organism list draws, or a
 * plant of its own (`organism_id === 0n`), which only exists here.
 */
export interface Flora {
  /** Number of the sway solver, not of the organism. */
  id: number
  cell: number
  /** Anchor on the bed. */
  pos: Vec3
  /** Amplitudes of the four lowest eigenmodes (m * sqrt(kg)); the mode shapes are not streamed. */
  modes: number[]
  /** Water velocity that drives the sway (m/s). */
  local_flow: Vec3
  /** The organism that sways, or 0. Always 0 in v2 packets, which do not say. */
  organism_id: bigint
  /** Largest component of any node displacement (m); 127 in `sway_q` stands for this much. */
  sway_max_m: number
  /** Nodes of a plant of its own. Empty for an organism, and if the simulation keeps no geometry. */
  nodes: FloraNode[]
  /**
   * Displacement from the rest pose: entry `k` belongs to node `k + 1` of the organism (the root
   * does not move) or to `nodes[k]`. Streamed positions already contain it, except for an organism
   * with muscle, whose nodes come from the body solver.
   */
  sway_q: Vec3[]
}

export interface Prop {
  id: number
  kind: number
  pos: Vec3
  vel: Vec3
  radius_m: number
  holder_id: bigint
}

export interface MacroBody {
  channel: typeof Channel.Macro
  organisms: MacroOrganism[]
  flora: Flora[]
  props: Prop[]
}

export interface GeologyCell {
  cell: number
  elev_mm: number
  plate_id: number
  /** Bit 0 continental, 1 convergent, 2 spreading, 3 vent, 4 submerged. */
  flags: number
  age_kyr: number
  orogeny_q: number
  river_q: number
  lava_flux: number
  lava_temp_k: number
  ash_q: number
}

export interface GeologyBody {
  channel: typeof Channel.Geology
  impact_stage: number
  crater_cell: number
  crater_diam_m: number
  shockwave_r_m: number
  tsunami_amp_m: number
  cells: GeologyCell[]
}

export interface WeatherCell {
  cell: number
  precip_mm_h: number
  snow_frac_q: number
  rh_q: number
  wind_uv: [number, number]
  cloud_tau: number
  wave_h_m: number
}

export interface WeatherBody {
  channel: typeof Channel.Weather
  cells: WeatherCell[]
}

export interface StrainLoad {
  strain: number
  epitope: bigint
  load: number
}

export interface MicroVoxel {
  pos_local: Vec3
  radius_m: number
  dapi_tissue: number
  cy5_immune: number
  loads: StrainLoad[]
}

export interface MicroscopyBody {
  channel: typeof Channel.Microscopy
  host_id: bigint
  probe_a: bigint
  probe_b: bigint
  self_tag: bigint
  memory_slots: bigint[]
  voxels: MicroVoxel[]
}

export interface EmitterRing {
  pos: Vec3
  radius_m: number
  bands: number[]
}

export interface AcousticBody {
  channel: typeof Channel.Acoustic
  organism_id: bigint
  sound_lr: [number[], number[]]
  bearing_rad: number
  ild: number
  itd: number
  electro: Vec3
  magnetic: Vec3
  emitters: EmitterRing[]
}

export interface PredictiveBody {
  channel: typeof Channel.Predictive
  organism_id: bigint
  efference_err: number
  exafference_err: number
  mod_da: number
  mod_ne: number
  weight_delta_norm: number
  eye_hexels: number[]
  s_t: number[]
  s_hat_t: number[]
  e_t: number[]
}

export type PacketBody =
  | OrbitalBody
  | MacroBody
  | GeologyBody
  | WeatherBody
  | MicroscopyBody
  | AcousticBody
  | PredictiveBody

export interface Packet<B extends PacketBody = PacketBody> {
  world: number
  tick: bigint
  body: B
  /** Version byte of the packet this was decoded from. */
  version?: number
}

/** Limits of `protocol/src/wire.rs`. */
const MAX_CELLS = 4096
const MAX_MACRO_ORGS = 512
const MAX_FLORA = 1024
const MAX_PROPS = 512
const MAX_BODY_NODES = 32

const cellCount = (r: Reader): number => {
  const n = r.u32()
  if (n > MAX_CELLS) throw new WireError('cell limit')
  return n
}

const vec3 = (r: Reader): Vec3 => [r.f32(), r.f32(), r.f32()]
const floats = (r: Reader, n: number): number[] => r.many(n, () => r.f32())
const bytes = (r: Reader, n: number): number[] => r.many(n, () => r.u8())

function orbital(r: Reader): OrbitalBody {
  const sea_level_m = r.f32()
  const t_star_k = r.f32()
  const luminosity = r.f32()
  const subsolar = vec3(r)
  const tau_dust = r.f32()
  const tau_so2 = r.f32()
  const ch4_co2_ratio = r.f32()
  const flags = r.u8()
  const frame = flags & 1
    ? {
        radius_m: r.f64(),
        adult_m: r.f64(),
        ocean_depth_m: r.f64(),
        relief_m: r.f64(),
        coriolis_s: r.f64(),
        horizontal_m: r.f64(),
        ocean_speed_ms: r.f64(),
        air_speed_ms: r.f64(),
        gravity_ms2: r.f64(),
      }
    : null
  const clocks = flags & 2
    ? {
        division_ticks: r.u64(),
        generation_ticks: r.u64(),
        glacial_ticks: r.u64(),
        wilson_ticks: r.u64(),
        dx_m: r.f64(),
        advective_ms: r.f64(),
        plate_m_per_tick: r.f64(),
        ice_diffusion_number: r.f64(),
        geo_accel: r.u32(),
        cryo_accel: r.u32(),
        orbital_accel: r.u32(),
        carbon_accel: r.u32(),
        nutrient_accel: r.u32(),
      }
    : null
  const cells = r.many(cellCount(r), (): OrbitalCell => ({
    cell: r.u16(),
    temp_ck: r.i16(),
    elev_mm: r.i32(),
    ice_mm: r.u16(),
    biomass_q: r.u16(),
    albedo_q: r.u8(),
    cloud_q: r.u8(),
    precip_q: r.u16(),
    flow_uv: [r.i8(), r.i8()],
    wind_uv: [r.i8(), r.i8()],
  }))
  return {
    channel: Channel.Orbital,
    sea_level_m,
    t_star_k,
    luminosity,
    subsolar,
    tau_dust,
    tau_so2,
    ch4_co2_ratio,
    flags,
    frame,
    clocks,
    cells,
  }
}

function organism(r: Reader): MacroOrganism {
  const id = r.u64()
  const genome_hash = r.u64()
  const cell = r.u16()
  const pigment_nm = r.u16()
  const chromo_rgba = bytes(r, 4)
  const biolum_rgb = bytes(r, 3)
  const gut_fill_q = r.u8()
  const atp_norm_q = r.u8()
  const nNodes = r.u8()
  const nWebs = r.u8()
  const nodes = r.many(nNodes, (): MacroNode => ({
    pos: vec3(r),
    radius_m: r.f32(),
    parent: r.u8(),
    v_mem_q: r.i8(),
    mineral_q: r.u8(),
    tissue: bytes(r, 8),
  }))
  const webs = r.many(nWebs, (): Vec3 => [r.u8(), r.u8(), r.u8()])
  return {
    id, genome_hash, cell, pigment_nm, chromo_rgba, biolum_rgb, gut_fill_q, atp_norm_q, nodes, webs,
  }
}

function flora(r: Reader, version: number): Flora {
  const f: Flora = {
    id: r.u32(),
    cell: r.u16(),
    pos: vec3(r),
    modes: floats(r, 4),
    local_flow: vec3(r),
    organism_id: 0n,
    sway_max_m: 0,
    nodes: [],
    sway_q: [],
  }
  if (version < GNS3_MACRO_VERSION) return f
  f.organism_id = r.u64()
  f.sway_max_m = r.f32()
  const nNodes = r.u8()
  const nSway = r.u8()
  if (nNodes > MAX_BODY_NODES || nSway > MAX_BODY_NODES) throw new WireError('flora node limit')
  f.nodes = r.many(nNodes, (): FloraNode => ({ pos: vec3(r), radius_m: r.f32(), parent: r.u8() }))
  f.sway_q = r.many(nSway, (): Vec3 => [r.i8(), r.i8(), r.i8()])
  return f
}

function macro(r: Reader, version: number): MacroBody {
  const nOrganisms = r.u16()
  const nFlora = r.u16()
  const nProps = r.u16()
  if (nOrganisms > MAX_MACRO_ORGS || nFlora > MAX_FLORA || nProps > MAX_PROPS) throw new WireError('macro limit')
  return {
    channel: Channel.Macro,
    organisms: r.many(nOrganisms, () => organism(r)),
    flora: r.many(nFlora, () => flora(r, version)),
    props: r.many(nProps, (): Prop => ({
      id: r.u32(),
      kind: r.u8(),
      pos: vec3(r),
      vel: vec3(r),
      radius_m: r.f32(),
      holder_id: r.u64(),
    })),
  }
}

function geology(r: Reader): GeologyBody {
  return {
    channel: Channel.Geology,
    impact_stage: r.u8(),
    crater_cell: r.u16(),
    crater_diam_m: r.f32(),
    shockwave_r_m: r.f32(),
    tsunami_amp_m: r.f32(),
    cells: r.many(cellCount(r), (): GeologyCell => ({
      cell: r.u16(),
      elev_mm: r.i32(),
      plate_id: r.u8(),
      flags: r.u8(),
      age_kyr: r.u32(),
      orogeny_q: r.u16(),
      river_q: r.f32(),
      lava_flux: r.f32(),
      lava_temp_k: r.f32(),
      ash_q: r.u16(),
    })),
  }
}

function weather(r: Reader): WeatherBody {
  return {
    channel: Channel.Weather,
    cells: r.many(cellCount(r), (): WeatherCell => ({
      cell: r.u16(),
      precip_mm_h: r.f32(),
      snow_frac_q: r.u8(),
      rh_q: r.u8(),
      wind_uv: [r.f32(), r.f32()],
      cloud_tau: r.f32(),
      wave_h_m: r.f32(),
    })),
  }
}

function microscopy(r: Reader): MicroscopyBody {
  return {
    channel: Channel.Microscopy,
    host_id: r.u64(),
    probe_a: r.u64(),
    probe_b: r.u64(),
    self_tag: r.u64(),
    memory_slots: r.many(8, () => r.u64()),
    voxels: r.many(r.u16(), (): MicroVoxel => ({
      pos_local: vec3(r),
      radius_m: r.f32(),
      dapi_tissue: r.f32(),
      cy5_immune: r.f32(),
      loads: r.many(r.u8(), (): StrainLoad => ({
        strain: r.u32(),
        epitope: r.u64(),
        load: r.f32(),
      })),
    })),
  }
}

function acoustic(r: Reader): AcousticBody {
  return {
    channel: Channel.Acoustic,
    organism_id: r.u64(),
    sound_lr: [floats(r, 8), floats(r, 8)],
    bearing_rad: r.f32(),
    ild: r.f32(),
    itd: r.f32(),
    electro: vec3(r),
    magnetic: vec3(r),
    emitters: r.many(r.u16(), (): EmitterRing => ({
      pos: vec3(r),
      radius_m: r.f32(),
      bands: floats(r, 8),
    })),
  }
}

function predictive(r: Reader): PredictiveBody {
  const organism_id = r.u64()
  const [efference_err, exafference_err, mod_da, mod_ne, weight_delta_norm] = floats(r, 5)
  const eye_hexels = floats(r, 16)
  const n = r.u8()
  return {
    channel: Channel.Predictive,
    organism_id,
    efference_err,
    exafference_err,
    mod_da,
    mod_ne,
    weight_delta_norm,
    eye_hexels,
    s_t: floats(r, n),
    s_hat_t: floats(r, n),
    e_t: floats(r, n),
  }
}

const BODIES: Record<number, (r: Reader, version: number) => PacketBody> = {
  [Channel.Orbital]: orbital,
  [Channel.Macro]: macro,
  [Channel.Geology]: geology,
  [Channel.Weather]: weather,
  [Channel.Microscopy]: microscopy,
  [Channel.Acoustic]: acoustic,
  [Channel.Predictive]: predictive,
}

/** Decode one complete `GNS3` packet, or throw `WireError`. */
export function decodePacket(data: ArrayBuffer | Uint8Array): Packet {
  const view = data instanceof Uint8Array
    ? new DataView(data.buffer, data.byteOffset, data.byteLength)
    : new DataView(data)
  if (
    view.byteLength < HEADER_BYTES ||
    view.getUint32(0, true) !== MAGIC ||
    view.getUint16(6, true) !== 0
  ) {
    throw new WireError('gns3 header')
  }
  const version = view.getUint8(4)
  const macroV3 = version === GNS3_MACRO_VERSION && view.getUint8(5) === Channel.Macro
  if (version !== GNS3_VERSION && !macroV3) throw new WireError('gns3 header')
  if (view.byteLength !== HEADER_BYTES + view.getUint32(20, true)) {
    throw new WireError('gns3 payload length')
  }
  const read = BODIES[view.getUint8(5)]
  if (!read) throw new WireError('unknown channel')
  const r = new Reader(view, HEADER_BYTES)
  const body = read(r, version)
  r.finish()
  return { world: view.getUint32(8, true), tick: view.getBigUint64(12, true), body, version }
}
