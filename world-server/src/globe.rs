//! Compact, observer-only Tier-1 quantized globe snapshots for instant time-lapse scrubbing.
//! Positions follow the shared protocol's deterministic level-4 icosphere dual cell order (2,562 cells).
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sim_world::World;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Globe {
    pub tick: u64,
    pub elevation_mm: Vec<i32>,
    pub temperature_centikelvin: Vec<i32>,
    pub ice_mm: Vec<i32>,
    pub precipitation_umol_day: Vec<i64>,
    #[serde(default)]
    pub biomass_umol: Vec<i64>,
    #[serde(default)]
    pub albedo_q: Vec<u8>,
    #[serde(default)]
    pub cloud_q: Vec<u8>,
    #[serde(default)]
    pub sea_level_m: f64,
    #[serde(default)]
    pub dust_tau: f64,
    #[serde(default)]
    pub sulfate_tau: f64,
}

impl Globe {
    pub fn capture(w: &World) -> Self {
        let n = w.geo.cell_count();
        let mut s = Self {
            tick: w.tick,
            elevation_mm: Vec::with_capacity(n),
            temperature_centikelvin: Vec::with_capacity(n),
            ice_mm: Vec::with_capacity(n),
            precipitation_umol_day: Vec::with_capacity(n),
            biomass_umol: vec![0; n],
            albedo_q: Vec::with_capacity(n),
            cloud_q: Vec::with_capacity(n),
            sea_level_m: w.geo.sea_level_m(w.tick),
            dust_tau: w.geo.dust_tau(w.tick),
            sulfate_tau: w.geo.events.sulfate(w.tick),
        };
        for o in &w.life.organisms {
            s.biomass_umol[o.cell % n] += o.biomass;
        }
        for f in &w.life.sessile_flora {
            s.biomass_umol[usize::from(f.cell) % n] += f.biomass;
        }
        for i in 0..n {
            let p = w.geo.site(i, w.tick).expect("cell inside spherical mesh");
            s.elevation_mm.push((p.elevation_m * 1000.0).round() as i32);
            s.temperature_centikelvin
                .push((p.temperature_k * 100.0).round() as i32);
            s.ice_mm.push((p.ice_m * 1000.0).round() as i32);
            s.precipitation_umol_day.push(p.precipitation_umol_day);
            let snow = (p.ice_m / 0.04).clamp(0.0, 1.0);
            let alb = (0.27 + 0.25 * snow).clamp(0.0, 1.0);
            s.albedo_q.push((alb * 255.0).round() as u8);
            let c_tau = w.geo.cloud_tau(i, s.biomass_umol[i] as f64);
            s.cloud_q.push(((c_tau / 10.0).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        s
    }

    pub fn read(tick: u64, raw: &[u8]) -> Result<Self> {
        let f: Self = bincode::deserialize(&zstd::bulk::decompress(raw, 2 << 20)?)?;
        let n = sim_geo::mesh::CELLS;
        ensure!(
            f.tick == tick
                && [
                    f.elevation_mm.len(),
                    f.ice_mm.len(),
                    f.temperature_centikelvin.len(),
                    f.precipitation_umol_day.len()
                ] == [n; 4],
            "invalid globe frame"
        );
        Ok(f)
    }
}
