/** Test-only `GNS3` encoder, so golden vectors can be checked field by field and byte by byte. */
import { Channel, GNS3_MACRO_VERSION, GNS3_VERSION, type Packet } from '../src/wire/gns3'

class Writer {
  private readonly out: number[] = []
  private readonly tmp = new DataView(new ArrayBuffer(8))

  private push(n: number): void {
    for (let i = 0; i < n; i++) this.out.push(this.tmp.getUint8(i))
  }

  u8 = (v: number): void => { this.tmp.setUint8(0, v); this.push(1) }
  i8 = (v: number): void => { this.tmp.setInt8(0, v); this.push(1) }
  u16 = (v: number): void => { this.tmp.setUint16(0, v, true); this.push(2) }
  i16 = (v: number): void => { this.tmp.setInt16(0, v, true); this.push(2) }
  u32 = (v: number): void => { this.tmp.setUint32(0, v, true); this.push(4) }
  i32 = (v: number): void => { this.tmp.setInt32(0, v, true); this.push(4) }
  u64 = (v: bigint): void => { this.tmp.setBigUint64(0, v, true); this.push(8) }
  f32 = (v: number): void => { this.tmp.setFloat32(0, v, true); this.push(4) }
  f64 = (v: number): void => { this.tmp.setFloat64(0, v, true); this.push(8) }
  bytes(): Uint8Array { return Uint8Array.from(this.out) }
}

export function encodePacket(p: Packet): Uint8Array {
  const w = new Writer()
  const b = p.body
  const version = p.version ?? GNS3_VERSION
  switch (b.channel) {
    case Channel.Orbital: {
      for (const v of [b.sea_level_m, b.t_star_k, b.luminosity, ...b.subsolar, b.tau_dust, b.tau_so2, b.ch4_co2_ratio]) w.f32(v)
      w.u8(b.flags)
      if (b.frame) {
        const f = b.frame
        for (const v of [f.radius_m, f.adult_m, f.ocean_depth_m, f.relief_m, f.coriolis_s, f.horizontal_m, f.ocean_speed_ms, f.air_speed_ms, f.gravity_ms2]) w.f64(v)
      }
      if (b.clocks) {
        const c = b.clocks
        for (const v of [c.division_ticks, c.generation_ticks, c.glacial_ticks, c.wilson_ticks]) w.u64(v)
        for (const v of [c.dx_m, c.advective_ms, c.plate_m_per_tick, c.ice_diffusion_number]) w.f64(v)
        for (const v of [c.geo_accel, c.cryo_accel, c.orbital_accel, c.carbon_accel, c.nutrient_accel]) w.u32(v)
      }
      w.u32(b.cells.length)
      for (const c of b.cells) {
        w.u16(c.cell); w.i16(c.temp_ck); w.i32(c.elev_mm); w.u16(c.ice_mm); w.u16(c.biomass_q)
        w.u8(c.albedo_q); w.u8(c.cloud_q); w.u16(c.precip_q)
        c.flow_uv.forEach(w.i8); c.wind_uv.forEach(w.i8)
      }
      break
    }
    case Channel.Macro:
      w.u16(b.organisms.length); w.u16(b.flora.length); w.u16(b.props.length)
      for (const o of b.organisms) {
        w.u64(o.id); w.u64(o.genome_hash); w.u16(o.cell); w.u16(o.pigment_nm)
        for (const v of [...o.chromo_rgba, ...o.biolum_rgb, o.gut_fill_q, o.atp_norm_q, o.nodes.length, o.webs.length]) w.u8(v)
        for (const n of o.nodes) {
          n.pos.forEach(w.f32); w.f32(n.radius_m); w.u8(n.parent); w.i8(n.v_mem_q); w.u8(n.mineral_q)
          n.tissue.forEach(w.u8)
        }
        for (const t of o.webs) t.forEach(w.u8)
      }
      for (const f of b.flora) {
        w.u32(f.id); w.u16(f.cell)
        for (const v of [...f.pos, ...f.modes, ...f.local_flow]) w.f32(v)
        if (version < GNS3_MACRO_VERSION) continue
        w.u64(f.organism_id); w.f32(f.sway_max_m); w.u8(f.nodes.length); w.u8(f.sway_q.length)
        for (const n of f.nodes) { n.pos.forEach(w.f32); w.f32(n.radius_m); w.u8(n.parent) }
        for (const q of f.sway_q) q.forEach(w.i8)
      }
      for (const q of b.props) {
        w.u32(q.id); w.u8(q.kind)
        for (const v of [...q.pos, ...q.vel, q.radius_m]) w.f32(v)
        w.u64(q.holder_id)
      }
      break
    case Channel.Geology:
      w.u8(b.impact_stage); w.u16(b.crater_cell)
      w.f32(b.crater_diam_m); w.f32(b.shockwave_r_m); w.f32(b.tsunami_amp_m)
      w.u32(b.cells.length)
      for (const c of b.cells) {
        w.u16(c.cell); w.i32(c.elev_mm); w.u8(c.plate_id); w.u8(c.flags); w.u32(c.age_kyr); w.u16(c.orogeny_q)
        w.f32(c.river_q); w.f32(c.lava_flux); w.f32(c.lava_temp_k); w.u16(c.ash_q)
      }
      break
    case Channel.Weather:
      w.u32(b.cells.length)
      for (const c of b.cells) {
        w.u16(c.cell); w.f32(c.precip_mm_h); w.u8(c.snow_frac_q); w.u8(c.rh_q)
        c.wind_uv.forEach(w.f32); w.f32(c.cloud_tau); w.f32(c.wave_h_m)
      }
      break
    case Channel.Microscopy:
      for (const v of [b.host_id, b.probe_a, b.probe_b, b.self_tag, ...b.memory_slots]) w.u64(v)
      w.u16(b.voxels.length)
      for (const v of b.voxels) {
        for (const x of [...v.pos_local, v.radius_m, v.dapi_tissue, v.cy5_immune]) w.f32(x)
        w.u8(v.loads.length)
        for (const l of v.loads) { w.u32(l.strain); w.u64(l.epitope); w.f32(l.load) }
      }
      break
    case Channel.Acoustic:
      w.u64(b.organism_id)
      for (const v of [...b.sound_lr[0], ...b.sound_lr[1], b.bearing_rad, b.ild, b.itd, ...b.electro, ...b.magnetic]) w.f32(v)
      w.u16(b.emitters.length)
      for (const e of b.emitters) for (const v of [...e.pos, e.radius_m, ...e.bands]) w.f32(v)
      break
    case Channel.Predictive:
      w.u64(b.organism_id)
      for (const v of [b.efference_err, b.exafference_err, b.mod_da, b.mod_ne, b.weight_delta_norm, ...b.eye_hexels]) w.f32(v)
      w.u8(b.s_t.length)
      for (const v of [...b.s_t, ...b.s_hat_t, ...b.e_t]) w.f32(v)
      break
  }
  const payload = w.bytes()
  const out = new Uint8Array(24 + payload.length)
  const h = new DataView(out.buffer)
  out.set([0x47, 0x4e, 0x53, 0x33, version, b.channel, 0, 0])
  h.setUint32(8, p.world, true)
  h.setBigUint64(12, p.tick, true)
  h.setUint32(20, payload.length, true)
  out.set(payload, 24)
  return out
}
