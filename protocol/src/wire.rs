//! Versioned little-endian binary wire protocol.
//! - `GNS2` (v1): Fixed-width scalar sample frames (preserved for backward compatibility).
//! - `GNS3` (v2): Structured Phase-B-ready multi-channel telemetry packets covering
//!   orbital climate/biomes, 3D articulated organisms/flora/props, geology/cataclysms,
//!   weather, confocal antibody-probe microscopy, 8-band acoustics, and predictive Umwelt.
use crate::{SimilarityFrame, TimeScales};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[repr(u8)]
pub enum Channel {
    Orbital = 1,
    Macro,
    Geology,
    Weather,
    Microscopy,
    Acoustic,
    Predictive,
}
impl TryFrom<u8> for Channel {
    type Error = &'static str;
    fn try_from(x: u8) -> Result<Self, Self::Error> {
        use Channel::*;
        [
            Orbital, Macro, Geology, Weather, Microscopy, Acoustic, Predictive,
        ]
        .get(x.wrapping_sub(1) as usize)
        .copied()
        .ok_or("unknown channel")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub id: u32,
    pub value: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub channel: Channel,
    pub world: u32,
    pub tick: u64,
    pub samples: Vec<Sample>,
}
pub const MAX_SAMPLES: usize = 4096;
impl Frame {
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        if self.samples.len() > MAX_SAMPLES {
            return Err("sample limit");
        }
        let mut b = Vec::with_capacity(24 + self.samples.len() * 12);
        b.extend_from_slice(b"GNS2");
        b.extend([1, self.channel as u8, 0, 0]);
        b.extend(self.world.to_le_bytes());
        b.extend(self.tick.to_le_bytes());
        b.extend((self.samples.len() as u32).to_le_bytes());
        for s in &self.samples {
            if !s.value.is_finite() {
                return Err("nonfinite sample");
            }
            b.extend(s.id.to_le_bytes());
            b.extend(s.value.to_le_bytes())
        }
        Ok(b)
    }
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() < 24 || &b[..4] != b"GNS2" || b[4] != 1 || b[6..8] != [0, 0] {
            return Err("invalid header");
        }
        let channel = b[5].try_into()?;
        let world = u32::from_le_bytes(b[8..12].try_into().unwrap());
        let tick = u64::from_le_bytes(b[12..20].try_into().unwrap());
        let count = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
        if count > MAX_SAMPLES || b.len() != 24 + 12 * count {
            return Err("invalid length");
        }
        let mut samples = Vec::with_capacity(count);
        for x in b[24..].chunks_exact(12) {
            let value = f64::from_le_bytes(x[4..].try_into().unwrap());
            if !value.is_finite() {
                return Err("nonfinite sample");
            }
            samples.push(Sample {
                id: u32::from_le_bytes(x[..4].try_into().unwrap()),
                value,
            })
        }
        Ok(Self {
            channel,
            world,
            tick,
            samples,
        })
    }
}

// ---------- GNS3 v2 Phase-B Structured Telemetry Packets ----------

pub const GNS3_VERSION: u8 = 2;
pub const MAX_CELLS: usize = 4096;
pub const MAX_MACRO_ORGS: usize = 512;
pub const MAX_FLORA: usize = 1024;
pub const MAX_PROPS: usize = 512;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrbitalCellWire {
    pub cell: u16,
    pub temp_ck: i16,
    pub elev_mm: i32,
    pub ice_mm: u16,
    pub biomass_q: u16,
    pub albedo_q: u8,
    pub cloud_q: u8,
    pub precip_q: u16,
    pub flow_uv: [i8; 2],
    pub wind_uv: [i8; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrbitalPacket {
    pub sea_level_m: f32,
    pub t_star_k: f32,
    pub luminosity: f32,
    pub subsolar: [f32; 3],
    pub tau_dust: f32,
    pub tau_so2: f32,
    pub ch4_co2_ratio: f32,
    pub frame: Option<SimilarityFrame>,
    pub clocks: Option<TimeScales>,
    pub cells: Vec<OrbitalCellWire>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeWire {
    pub pos: [f32; 3],
    pub radius_m: f32,
    pub parent: u8,
    pub v_mem_q: i8,
    pub mineral_q: u8,
    pub tissue: [u8; 8],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrganismWire {
    pub id: u64,
    pub genome_hash: u64,
    pub cell: u16,
    pub pigment_nm: u16,
    pub chromo_rgba: [u8; 4],
    pub biolum_rgb: [u8; 3],
    pub gut_fill_q: u8,
    pub atp_norm_q: u8,
    pub nodes: Vec<NodeWire>,
    pub webs: Vec<[u8; 3]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloraWire {
    pub id: u32,
    pub cell: u16,
    pub pos: [f32; 3],
    pub modes: [f32; 4],
    pub local_flow: [f32; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PropWire {
    pub id: u32,
    pub kind: u8,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub radius_m: f32,
    pub holder_id: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MacroPacket {
    pub organisms: Vec<OrganismWire>,
    pub flora: Vec<FloraWire>,
    pub props: Vec<PropWire>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeologyCellWire {
    pub cell: u16,
    pub elev_mm: i32,
    pub plate_id: u8,
    pub flags: u8,
    pub age_kyr: u32,
    pub orogeny_q: u16,
    pub river_q: f32,
    pub lava_flux: f32,
    pub lava_temp_k: f32,
    pub ash_q: u16,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeologyPacket {
    pub impact_stage: u8,
    pub crater_cell: u16,
    pub crater_diam_m: f32,
    pub shockwave_r_m: f32,
    pub tsunami_amp_m: f32,
    pub cells: Vec<GeologyCellWire>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeatherCellWire {
    pub cell: u16,
    pub precip_mm_h: f32,
    pub snow_frac_q: u8,
    pub rh_q: u8,
    pub wind_uv: [f32; 2],
    pub cloud_tau: f32,
    pub wave_h_m: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeatherPacket {
    pub cells: Vec<WeatherCellWire>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroVoxelWire {
    pub pos_local: [f32; 3],
    pub radius_m: f32,
    pub dapi_tissue: f32,
    pub cy5_immune: f32,
    pub loads: Vec<(u32, u64, f32)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroscopyPacket {
    pub host_id: u64,
    pub probe_a: u64,
    pub probe_b: u64,
    pub self_tag: u64,
    pub memory_slots: [u64; 8],
    pub voxels: Vec<MicroVoxelWire>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmitterRingWire {
    pub pos: [f32; 3],
    pub radius_m: f32,
    pub bands: [f32; 8],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticPacket {
    pub organism_id: u64,
    pub sound_lr: [[f32; 8]; 2],
    pub bearing_rad: f32,
    pub ild: f32,
    pub itd: f32,
    pub electro: [f32; 3],
    pub magnetic: [f32; 3],
    pub emitters: Vec<EmitterRingWire>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictivePacket {
    pub organism_id: u64,
    pub efference_err: f32,
    pub exafference_err: f32,
    pub mod_da: f32,
    pub mod_ne: f32,
    pub weight_delta_norm: f32,
    pub eye_hexels: [f32; 16],
    pub s_t: Vec<f32>,
    pub s_hat_t: Vec<f32>,
    pub e_t: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PacketBody {
    Orbital(OrbitalPacket),
    Macro(MacroPacket),
    Geology(GeologyPacket),
    Weather(WeatherPacket),
    Microscopy(MicroscopyPacket),
    Acoustic(AcousticPacket),
    Predictive(PredictivePacket),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Packet {
    pub world: u32,
    pub tick: u64,
    pub body: PacketBody,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.p.checked_add(n).ok_or("overflow")?;
        if end > self.b.len() {
            return Err("truncated");
        }
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, &'static str> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, &'static str> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, &'static str> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, &'static str> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, &'static str> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, &'static str> {
        let v = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
        if !v.is_finite() {
            return Err("nonfinite f32");
        }
        Ok(v)
    }
    fn f64(&mut self) -> Result<f64, &'static str> {
        let v = f64::from_le_bytes(self.take(8)?.try_into().unwrap());
        if !v.is_finite() {
            return Err("nonfinite f64");
        }
        Ok(v)
    }
    fn finish(&self) -> Result<(), &'static str> {
        if self.p != self.b.len() {
            return Err("trailing bytes");
        }
        Ok(())
    }
}

fn push_f32(out: &mut Vec<u8>, v: f32) -> Result<(), &'static str> {
    if !v.is_finite() {
        return Err("nonfinite f32");
    }
    out.extend_from_slice(&v.to_le_bytes());
    Ok(())
}
fn push_f64(out: &mut Vec<u8>, v: f64) -> Result<(), &'static str> {
    if !v.is_finite() {
        return Err("nonfinite f64");
    }
    out.extend_from_slice(&v.to_le_bytes());
    Ok(())
}

impl Packet {
    pub fn channel(&self) -> Channel {
        match &self.body {
            PacketBody::Orbital(_) => Channel::Orbital,
            PacketBody::Macro(_) => Channel::Macro,
            PacketBody::Geology(_) => Channel::Geology,
            PacketBody::Weather(_) => Channel::Weather,
            PacketBody::Microscopy(_) => Channel::Microscopy,
            PacketBody::Acoustic(_) => Channel::Acoustic,
            PacketBody::Predictive(_) => Channel::Predictive,
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut payload = Vec::new();
        match &self.body {
            PacketBody::Orbital(o) => {
                if o.cells.len() > MAX_CELLS {
                    return Err("cell limit");
                }
                push_f32(&mut payload, o.sea_level_m)?;
                push_f32(&mut payload, o.t_star_k)?;
                push_f32(&mut payload, o.luminosity)?;
                for v in o.subsolar {
                    push_f32(&mut payload, v)?;
                }
                push_f32(&mut payload, o.tau_dust)?;
                push_f32(&mut payload, o.tau_so2)?;
                push_f32(&mut payload, o.ch4_co2_ratio)?;
                let meta_flags =
                    u8::from(o.frame.is_some()) | (u8::from(o.clocks.is_some()) << 1);
                payload.push(meta_flags);
                if let Some(f) = o.frame {
                    for v in [
                        f.radius_m,
                        f.adult_m,
                        f.ocean_depth_m,
                        f.relief_m,
                        f.coriolis_s,
                        f.horizontal_m,
                        f.ocean_speed_ms,
                        f.air_speed_ms,
                        f.gravity_ms2,
                    ] {
                        push_f64(&mut payload, v)?;
                    }
                }
                if let Some(c) = o.clocks {
                    for v in [
                        c.division_ticks,
                        c.generation_ticks,
                        c.glacial_ticks,
                        c.wilson_ticks,
                    ] {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                    for v in [
                        c.dx_m,
                        c.advective_ms,
                        c.plate_m_per_tick,
                        c.ice_diffusion_number,
                    ] {
                        push_f64(&mut payload, v)?;
                    }
                    for v in [
                        c.geo_accel,
                        c.cryo_accel,
                        c.orbital_accel,
                        c.carbon_accel,
                        c.nutrient_accel,
                    ] {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                }
                payload.extend_from_slice(&(o.cells.len() as u32).to_le_bytes());
                for c in &o.cells {
                    payload.extend_from_slice(&c.cell.to_le_bytes());
                    payload.extend_from_slice(&c.temp_ck.to_le_bytes());
                    payload.extend_from_slice(&c.elev_mm.to_le_bytes());
                    payload.extend_from_slice(&c.ice_mm.to_le_bytes());
                    payload.extend_from_slice(&c.biomass_q.to_le_bytes());
                    payload.push(c.albedo_q);
                    payload.push(c.cloud_q);
                    payload.extend_from_slice(&c.precip_q.to_le_bytes());
                    payload.push(c.flow_uv[0] as u8);
                    payload.push(c.flow_uv[1] as u8);
                    payload.push(c.wind_uv[0] as u8);
                    payload.push(c.wind_uv[1] as u8);
                }
            }
            PacketBody::Macro(m) => {
                if m.organisms.len() > MAX_MACRO_ORGS
                    || m.flora.len() > MAX_FLORA
                    || m.props.len() > MAX_PROPS
                {
                    return Err("macro limit");
                }
                payload.extend_from_slice(&(m.organisms.len() as u16).to_le_bytes());
                payload.extend_from_slice(&(m.flora.len() as u16).to_le_bytes());
                payload.extend_from_slice(&(m.props.len() as u16).to_le_bytes());
                for o in &m.organisms {
                    payload.extend_from_slice(&o.id.to_le_bytes());
                    payload.extend_from_slice(&o.genome_hash.to_le_bytes());
                    payload.extend_from_slice(&o.cell.to_le_bytes());
                    payload.extend_from_slice(&o.pigment_nm.to_le_bytes());
                    payload.extend_from_slice(&o.chromo_rgba);
                    payload.extend_from_slice(&o.biolum_rgb);
                    payload.push(o.gut_fill_q);
                    payload.push(o.atp_norm_q);
                    payload.push(o.nodes.len().min(32) as u8);
                    payload.push(o.webs.len().min(48) as u8);
                    for n in o.nodes.iter().take(32) {
                        for v in n.pos {
                            push_f32(&mut payload, v)?;
                        }
                        push_f32(&mut payload, n.radius_m)?;
                        payload.push(n.parent);
                        payload.push(n.v_mem_q as u8);
                        payload.push(n.mineral_q);
                        payload.extend_from_slice(&n.tissue);
                    }
                    for w in o.webs.iter().take(48) {
                        payload.extend_from_slice(w);
                    }
                }
                for f in &m.flora {
                    payload.extend_from_slice(&f.id.to_le_bytes());
                    payload.extend_from_slice(&f.cell.to_le_bytes());
                    for v in f.pos {
                        push_f32(&mut payload, v)?;
                    }
                    for v in f.modes {
                        push_f32(&mut payload, v)?;
                    }
                    for v in f.local_flow {
                        push_f32(&mut payload, v)?;
                    }
                }
                for p in &m.props {
                    payload.extend_from_slice(&p.id.to_le_bytes());
                    payload.push(p.kind);
                    for v in p.pos {
                        push_f32(&mut payload, v)?;
                    }
                    for v in p.vel {
                        push_f32(&mut payload, v)?;
                    }
                    push_f32(&mut payload, p.radius_m)?;
                    payload.extend_from_slice(&p.holder_id.to_le_bytes());
                }
            }
            PacketBody::Geology(g) => {
                if g.cells.len() > MAX_CELLS {
                    return Err("cell limit");
                }
                payload.push(g.impact_stage);
                payload.extend_from_slice(&g.crater_cell.to_le_bytes());
                push_f32(&mut payload, g.crater_diam_m)?;
                push_f32(&mut payload, g.shockwave_r_m)?;
                push_f32(&mut payload, g.tsunami_amp_m)?;
                payload.extend_from_slice(&(g.cells.len() as u32).to_le_bytes());
                for c in &g.cells {
                    payload.extend_from_slice(&c.cell.to_le_bytes());
                    payload.extend_from_slice(&c.elev_mm.to_le_bytes());
                    payload.push(c.plate_id);
                    payload.push(c.flags);
                    payload.extend_from_slice(&c.age_kyr.to_le_bytes());
                    payload.extend_from_slice(&c.orogeny_q.to_le_bytes());
                    push_f32(&mut payload, c.river_q)?;
                    push_f32(&mut payload, c.lava_flux)?;
                    push_f32(&mut payload, c.lava_temp_k)?;
                    payload.extend_from_slice(&c.ash_q.to_le_bytes());
                }
            }
            PacketBody::Weather(w) => {
                if w.cells.len() > MAX_CELLS {
                    return Err("cell limit");
                }
                payload.extend_from_slice(&(w.cells.len() as u32).to_le_bytes());
                for c in &w.cells {
                    payload.extend_from_slice(&c.cell.to_le_bytes());
                    push_f32(&mut payload, c.precip_mm_h)?;
                    payload.push(c.snow_frac_q);
                    payload.push(c.rh_q);
                    push_f32(&mut payload, c.wind_uv[0])?;
                    push_f32(&mut payload, c.wind_uv[1])?;
                    push_f32(&mut payload, c.cloud_tau)?;
                    push_f32(&mut payload, c.wave_h_m)?;
                }
            }
            PacketBody::Microscopy(m) => {
                payload.extend_from_slice(&m.host_id.to_le_bytes());
                payload.extend_from_slice(&m.probe_a.to_le_bytes());
                payload.extend_from_slice(&m.probe_b.to_le_bytes());
                payload.extend_from_slice(&m.self_tag.to_le_bytes());
                for s in m.memory_slots {
                    payload.extend_from_slice(&s.to_le_bytes());
                }
                payload.extend_from_slice(&(m.voxels.len().min(64) as u16).to_le_bytes());
                for v in m.voxels.iter().take(64) {
                    for x in v.pos_local {
                        push_f32(&mut payload, x)?;
                    }
                    push_f32(&mut payload, v.radius_m)?;
                    push_f32(&mut payload, v.dapi_tissue)?;
                    push_f32(&mut payload, v.cy5_immune)?;
                    payload.push(v.loads.len().min(8) as u8);
                    for &(sid, ep, load) in v.loads.iter().take(8) {
                        payload.extend_from_slice(&sid.to_le_bytes());
                        payload.extend_from_slice(&ep.to_le_bytes());
                        push_f32(&mut payload, load)?;
                    }
                }
            }
            PacketBody::Acoustic(a) => {
                payload.extend_from_slice(&a.organism_id.to_le_bytes());
                for ear in a.sound_lr {
                    for v in ear {
                        push_f32(&mut payload, v)?;
                    }
                }
                push_f32(&mut payload, a.bearing_rad)?;
                push_f32(&mut payload, a.ild)?;
                push_f32(&mut payload, a.itd)?;
                for v in a.electro {
                    push_f32(&mut payload, v)?;
                }
                for v in a.magnetic {
                    push_f32(&mut payload, v)?;
                }
                payload.extend_from_slice(&(a.emitters.len().min(64) as u16).to_le_bytes());
                for e in a.emitters.iter().take(64) {
                    for v in e.pos {
                        push_f32(&mut payload, v)?;
                    }
                    push_f32(&mut payload, e.radius_m)?;
                    for v in e.bands {
                        push_f32(&mut payload, v)?;
                    }
                }
            }
            PacketBody::Predictive(p) => {
                if p.s_t.len() != p.s_hat_t.len() || p.s_t.len() != p.e_t.len() || p.s_t.len() > 64
                {
                    return Err("invalid predictive vector length");
                }
                payload.extend_from_slice(&p.organism_id.to_le_bytes());
                push_f32(&mut payload, p.efference_err)?;
                push_f32(&mut payload, p.exafference_err)?;
                push_f32(&mut payload, p.mod_da)?;
                push_f32(&mut payload, p.mod_ne)?;
                push_f32(&mut payload, p.weight_delta_norm)?;
                for v in p.eye_hexels {
                    push_f32(&mut payload, v)?;
                }
                payload.push(p.s_t.len() as u8);
                for &v in &p.s_t {
                    push_f32(&mut payload, v)?;
                }
                for &v in &p.s_hat_t {
                    push_f32(&mut payload, v)?;
                }
                for &v in &p.e_t {
                    push_f32(&mut payload, v)?;
                }
            }
        }
        let mut out = Vec::with_capacity(24 + payload.len());
        out.extend_from_slice(b"GNS3");
        out.extend_from_slice(&[GNS3_VERSION, self.channel() as u8, 0, 0]);
        out.extend_from_slice(&self.world.to_le_bytes());
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() < 24 || &b[..4] != b"GNS3" || b[4] != GNS3_VERSION || b[6..8] != [0, 0] {
            return Err("invalid gns3 header");
        }
        let channel: Channel = b[5].try_into()?;
        let world = u32::from_le_bytes(b[8..12].try_into().unwrap());
        let tick = u64::from_le_bytes(b[12..20].try_into().unwrap());
        let payload_len = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
        if b.len() != 24 + payload_len {
            return Err("invalid gns3 payload length");
        }
        let mut r = Reader::new(&b[24..]);
        let body = match channel {
            Channel::Orbital => {
                let sea_level_m = r.f32()?;
                let t_star_k = r.f32()?;
                let luminosity = r.f32()?;
                let subsolar = [r.f32()?, r.f32()?, r.f32()?];
                let tau_dust = r.f32()?;
                let tau_so2 = r.f32()?;
                let ch4_co2_ratio = r.f32()?;
                let flags = r.u8()?;
                let frame = if flags & 1 != 0 {
                    Some(SimilarityFrame {
                        radius_m: r.f64()?,
                        adult_m: r.f64()?,
                        ocean_depth_m: r.f64()?,
                        relief_m: r.f64()?,
                        coriolis_s: r.f64()?,
                        horizontal_m: r.f64()?,
                        ocean_speed_ms: r.f64()?,
                        air_speed_ms: r.f64()?,
                        gravity_ms2: r.f64()?,
                    })
                } else {
                    None
                };
                let clocks = if flags & 2 != 0 {
                    Some(TimeScales {
                        division_ticks: r.u64()?,
                        generation_ticks: r.u64()?,
                        glacial_ticks: r.u64()?,
                        wilson_ticks: r.u64()?,
                        dx_m: r.f64()?,
                        advective_ms: r.f64()?,
                        plate_m_per_tick: r.f64()?,
                        ice_diffusion_number: r.f64()?,
                        geo_accel: r.u32()?,
                        cryo_accel: r.u32()?,
                        orbital_accel: r.u32()?,
                        carbon_accel: r.u32()?,
                        nutrient_accel: r.u32()?,
                    })
                } else {
                    None
                };
                let n = r.u32()? as usize;
                if n > MAX_CELLS {
                    return Err("cell limit");
                }
                let mut cells = Vec::with_capacity(n);
                for _ in 0..n {
                    cells.push(OrbitalCellWire {
                        cell: r.u16()?,
                        temp_ck: r.i16()?,
                        elev_mm: r.i32()?,
                        ice_mm: r.u16()?,
                        biomass_q: r.u16()?,
                        albedo_q: r.u8()?,
                        cloud_q: r.u8()?,
                        precip_q: r.u16()?,
                        flow_uv: [r.i8()?, r.i8()?],
                        wind_uv: [r.i8()?, r.i8()?],
                    });
                }
                PacketBody::Orbital(OrbitalPacket {
                    sea_level_m,
                    t_star_k,
                    luminosity,
                    subsolar,
                    tau_dust,
                    tau_so2,
                    ch4_co2_ratio,
                    frame,
                    clocks,
                    cells,
                })
            }
            Channel::Macro => {
                let n_org = r.u16()? as usize;
                let n_flora = r.u16()? as usize;
                let n_props = r.u16()? as usize;
                if n_org > MAX_MACRO_ORGS || n_flora > MAX_FLORA || n_props > MAX_PROPS {
                    return Err("macro limit");
                }
                let mut organisms = Vec::with_capacity(n_org);
                for _ in 0..n_org {
                    let id = r.u64()?;
                    let genome_hash = r.u64()?;
                    let cell = r.u16()?;
                    let pigment_nm = r.u16()?;
                    let chromo_rgba = [r.u8()?, r.u8()?, r.u8()?, r.u8()?];
                    let biolum_rgb = [r.u8()?, r.u8()?, r.u8()?];
                    let gut_fill_q = r.u8()?;
                    let atp_norm_q = r.u8()?;
                    let n_nodes = r.u8()? as usize;
                    let n_webs = r.u8()? as usize;
                    let mut nodes = Vec::with_capacity(n_nodes);
                    for _ in 0..n_nodes {
                        let pos = [r.f32()?, r.f32()?, r.f32()?];
                        let radius_m = r.f32()?;
                        let parent = r.u8()?;
                        let v_mem_q = r.i8()?;
                        let mineral_q = r.u8()?;
                        let tissue = r.take(8)?.try_into().unwrap();
                        nodes.push(NodeWire {
                            pos,
                            radius_m,
                            parent,
                            v_mem_q,
                            mineral_q,
                            tissue,
                        });
                    }
                    let mut webs = Vec::with_capacity(n_webs);
                    for _ in 0..n_webs {
                        webs.push([r.u8()?, r.u8()?, r.u8()?]);
                    }
                    organisms.push(OrganismWire {
                        id,
                        genome_hash,
                        cell,
                        pigment_nm,
                        chromo_rgba,
                        biolum_rgb,
                        gut_fill_q,
                        atp_norm_q,
                        nodes,
                        webs,
                    });
                }
                let mut flora = Vec::with_capacity(n_flora);
                for _ in 0..n_flora {
                    flora.push(FloraWire {
                        id: r.u32()?,
                        cell: r.u16()?,
                        pos: [r.f32()?, r.f32()?, r.f32()?],
                        modes: [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
                        local_flow: [r.f32()?, r.f32()?, r.f32()?],
                    });
                }
                let mut props = Vec::with_capacity(n_props);
                for _ in 0..n_props {
                    props.push(PropWire {
                        id: r.u32()?,
                        kind: r.u8()?,
                        pos: [r.f32()?, r.f32()?, r.f32()?],
                        vel: [r.f32()?, r.f32()?, r.f32()?],
                        radius_m: r.f32()?,
                        holder_id: r.u64()?,
                    });
                }
                PacketBody::Macro(MacroPacket {
                    organisms,
                    flora,
                    props,
                })
            }
            Channel::Geology => {
                let impact_stage = r.u8()?;
                let crater_cell = r.u16()?;
                let crater_diam_m = r.f32()?;
                let shockwave_r_m = r.f32()?;
                let tsunami_amp_m = r.f32()?;
                let n = r.u32()? as usize;
                if n > MAX_CELLS {
                    return Err("cell limit");
                }
                let mut cells = Vec::with_capacity(n);
                for _ in 0..n {
                    cells.push(GeologyCellWire {
                        cell: r.u16()?,
                        elev_mm: r.i32()?,
                        plate_id: r.u8()?,
                        flags: r.u8()?,
                        age_kyr: r.u32()?,
                        orogeny_q: r.u16()?,
                        river_q: r.f32()?,
                        lava_flux: r.f32()?,
                        lava_temp_k: r.f32()?,
                        ash_q: r.u16()?,
                    });
                }
                PacketBody::Geology(GeologyPacket {
                    impact_stage,
                    crater_cell,
                    crater_diam_m,
                    shockwave_r_m,
                    tsunami_amp_m,
                    cells,
                })
            }
            Channel::Weather => {
                let n = r.u32()? as usize;
                if n > MAX_CELLS {
                    return Err("cell limit");
                }
                let mut cells = Vec::with_capacity(n);
                for _ in 0..n {
                    cells.push(WeatherCellWire {
                        cell: r.u16()?,
                        precip_mm_h: r.f32()?,
                        snow_frac_q: r.u8()?,
                        rh_q: r.u8()?,
                        wind_uv: [r.f32()?, r.f32()?],
                        cloud_tau: r.f32()?,
                        wave_h_m: r.f32()?,
                    });
                }
                PacketBody::Weather(WeatherPacket { cells })
            }
            Channel::Microscopy => {
                let host_id = r.u64()?;
                let probe_a = r.u64()?;
                let probe_b = r.u64()?;
                let self_tag = r.u64()?;
                let mut memory_slots = [0u64; 8];
                for s in &mut memory_slots {
                    *s = r.u64()?;
                }
                let nv = r.u16()? as usize;
                let mut voxels = Vec::with_capacity(nv);
                for _ in 0..nv {
                    let pos_local = [r.f32()?, r.f32()?, r.f32()?];
                    let radius_m = r.f32()?;
                    let dapi_tissue = r.f32()?;
                    let cy5_immune = r.f32()?;
                    let nl = r.u8()? as usize;
                    let mut loads = Vec::with_capacity(nl);
                    for _ in 0..nl {
                        loads.push((r.u32()?, r.u64()?, r.f32()?));
                    }
                    voxels.push(MicroVoxelWire {
                        pos_local,
                        radius_m,
                        dapi_tissue,
                        cy5_immune,
                        loads,
                    });
                }
                PacketBody::Microscopy(MicroscopyPacket {
                    host_id,
                    probe_a,
                    probe_b,
                    self_tag,
                    memory_slots,
                    voxels,
                })
            }
            Channel::Acoustic => {
                let organism_id = r.u64()?;
                let mut sound_lr = [[0.0f32; 8]; 2];
                for ear in &mut sound_lr {
                    for v in ear {
                        *v = r.f32()?;
                    }
                }
                let bearing_rad = r.f32()?;
                let ild = r.f32()?;
                let itd = r.f32()?;
                let electro = [r.f32()?, r.f32()?, r.f32()?];
                let magnetic = [r.f32()?, r.f32()?, r.f32()?];
                let ne = r.u16()? as usize;
                let mut emitters = Vec::with_capacity(ne);
                for _ in 0..ne {
                    let pos = [r.f32()?, r.f32()?, r.f32()?];
                    let radius_m = r.f32()?;
                    let mut bands = [0.0f32; 8];
                    for v in &mut bands {
                        *v = r.f32()?;
                    }
                    emitters.push(EmitterRingWire {
                        pos,
                        radius_m,
                        bands,
                    });
                }
                PacketBody::Acoustic(AcousticPacket {
                    organism_id,
                    sound_lr,
                    bearing_rad,
                    ild,
                    itd,
                    electro,
                    magnetic,
                    emitters,
                })
            }
            Channel::Predictive => {
                let organism_id = r.u64()?;
                let efference_err = r.f32()?;
                let exafference_err = r.f32()?;
                let mod_da = r.f32()?;
                let mod_ne = r.f32()?;
                let weight_delta_norm = r.f32()?;
                let mut eye_hexels = [0.0f32; 16];
                for v in &mut eye_hexels {
                    *v = r.f32()?;
                }
                let n = r.u8()? as usize;
                let mut s_t = Vec::with_capacity(n);
                let mut s_hat_t = Vec::with_capacity(n);
                let mut e_t = Vec::with_capacity(n);
                for _ in 0..n {
                    s_t.push(r.f32()?);
                }
                for _ in 0..n {
                    s_hat_t.push(r.f32()?);
                }
                for _ in 0..n {
                    e_t.push(r.f32()?);
                }
                PacketBody::Predictive(PredictivePacket {
                    organism_id,
                    efference_err,
                    exafference_err,
                    mod_da,
                    mod_ne,
                    weight_delta_norm,
                    eye_hexels,
                    s_t,
                    s_hat_t,
                    e_t,
                })
            }
        };
        r.finish()?;
        Ok(Self { world, tick, body })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vectors() {
        for b in [
            include_bytes!("../golden_vectors/orbital.bin").as_slice(),
            include_bytes!("../golden_vectors/empty.bin").as_slice(),
        ] {
            let f = Frame::decode(b).unwrap();
            assert_eq!(f.encode().unwrap(), b);
            for n in 0..b.len() {
                assert!(Frame::decode(&b[..n]).is_err())
            }
        }
        let f = Frame::decode(include_bytes!("../golden_vectors/orbital.bin")).unwrap();
        assert_eq!(
            (f.channel, f.tick, f.world, f.samples[1].value),
            (Channel::Orbital, (1u64 << 54) + 3, 7, -1.25)
        )
    }

    #[test]
    fn gns3_all_seven_channels_roundtrip() {
        let packets = [
            Packet {
                world: 0,
                tick: (1u64 << 54) + 7,
                body: PacketBody::Orbital(OrbitalPacket {
                    sea_level_m: -0.25,
                    t_star_k: 5778.0,
                    luminosity: 0.91,
                    subsolar: [1.0, 0.0, 0.0],
                    tau_dust: 0.05,
                    tau_so2: 0.01,
                    ch4_co2_ratio: 0.08,
                    frame: Some(SimilarityFrame::default()),
                    clocks: Some(TimeScales::default()),
                    cells: vec![OrbitalCellWire {
                        cell: 17,
                        temp_ck: 28550,
                        elev_mm: -4200,
                        ice_mm: 0,
                        biomass_q: 1200,
                        albedo_q: 24,
                        cloud_q: 88,
                        precip_q: 450,
                        flow_uv: [12, -5],
                        wind_uv: [-18, 4],
                    }],
                }),
            },
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Macro(MacroPacket {
                    organisms: vec![OrganismWire {
                        id: 42,
                        genome_hash: 0xdead_beef_cafe_babe,
                        cell: 17,
                        pigment_nm: 665,
                        chromo_rgba: [40, 190, 95, 220],
                        biolum_rgb: [10, 220, 255],
                        gut_fill_q: 140,
                        atp_norm_q: 200,
                        nodes: vec![NodeWire {
                            pos: [0.0, 0.01, -2.5],
                            radius_m: 0.012,
                            parent: 255,
                            v_mem_q: -70,
                            mineral_q: 45,
                            tissue: [80, 10, 30, 40, 25, 35, 20, 15],
                        }],
                        webs: vec![[0, 1, 2]],
                    }],
                    flora: vec![FloraWire {
                        id: 7,
                        cell: 17,
                        pos: [0.2, -0.1, -3.0],
                        modes: [0.05, -0.02, 0.01, 0.0],
                        local_flow: [0.1, 0.0, 0.0],
                    }],
                    props: vec![PropWire {
                        id: 99,
                        kind: 1,
                        pos: [0.3, 0.0, -4.0],
                        vel: [0.0, 0.0, 0.0],
                        radius_m: 0.015,
                        holder_id: 42,
                    }],
                }),
            },
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Geology(GeologyPacket {
                    impact_stage: 3,
                    crater_cell: 512,
                    crater_diam_m: 4.5,
                    shockwave_r_m: 12.0,
                    tsunami_amp_m: 1.25,
                    cells: vec![GeologyCellWire {
                        cell: 512,
                        elev_mm: 12_400,
                        plate_id: 2,
                        flags: 0b011,
                        age_kyr: 45_000,
                        orogeny_q: 1800,
                        river_q: 0.45,
                        lava_flux: 0.12,
                        lava_temp_k: 1250.0,
                        ash_q: 320,
                    }],
                }),
            },
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Weather(WeatherPacket {
                    cells: vec![WeatherCellWire {
                        cell: 17,
                        precip_mm_h: 2.5,
                        snow_frac_q: 0,
                        rh_q: 210,
                        wind_uv: [1.5, -0.5],
                        cloud_tau: 3.2,
                        wave_h_m: 0.35,
                    }],
                }),
            },
            Packet {
                world: 2,
                tick: 210_000,
                body: PacketBody::Microscopy(MicroscopyPacket {
                    host_id: 42,
                    probe_a: 0x1122_3344_5566_7788,
                    probe_b: 0x8877_6655_4433_2211,
                    self_tag: 0xa54f_f53a_5f1d_36f1,
                    memory_slots: [1, 2, 3, 4, 5, 6, 7, 8],
                    voxels: vec![MicroVoxelWire {
                        pos_local: [0.0, 0.0, 0.0],
                        radius_m: 0.01,
                        dapi_tissue: 0.85,
                        cy5_immune: 0.4,
                        loads: vec![(3, 0x0f0f_f0f0_1234_5678, 12.5)],
                    }],
                }),
            },
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Acoustic(AcousticPacket {
                    organism_id: 42,
                    sound_lr: [[0.1; 8], [0.2; 8]],
                    bearing_rad: -0.35,
                    ild: -1.5,
                    itd: 0.00012,
                    electro: [0.01, -0.02, 0.0],
                    magnetic: [0.2, 0.0, -0.4],
                    emitters: vec![EmitterRingWire {
                        pos: [1.0, 0.0, -2.0],
                        radius_m: 2.5,
                        bands: [0.5; 8],
                    }],
                }),
            },
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Predictive(PredictivePacket {
                    organism_id: 42,
                    efference_err: 0.04,
                    exafference_err: 0.31,
                    mod_da: 0.25,
                    mod_ne: 0.18,
                    weight_delta_norm: 0.012,
                    eye_hexels: [0.25; 16],
                    s_t: vec![0.5, -0.25, 0.1, 0.0],
                    s_hat_t: vec![0.45, -0.2, 0.12, 0.02],
                    e_t: vec![0.05, -0.05, -0.02, -0.02],
                }),
            },
        ];
        for p in &packets {
            let enc = p.encode().unwrap();
            let dec = Packet::decode(&enc).unwrap();
            assert_eq!(&dec, p);
            for trunc in 0..enc.len() {
                assert!(Packet::decode(&enc[..trunc]).is_err());
            }
            let mut trailing = enc.clone();
            trailing.push(0);
            assert!(Packet::decode(&trailing).is_err());
        }
    }
}
