//! Compact, observer-only samples for scrubbing the spherical mesh.
//! positions are the shared protocol's deterministic level-4 cell order.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sim_world::World;
#[derive(Serialize, Deserialize)]
pub struct Globe {
    pub tick: u64,
    pub elevation_mm: Vec<i32>,
    pub temperature_centikelvin: Vec<i32>,
    pub ice_mm: Vec<i32>,
    pub precipitation_umol_day: Vec<i64>,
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
        };
        for i in 0..w.geo.cell_count() {
            let p = w.geo.site(i, w.tick).expect("cell inside spherical mesh");
            s.elevation_mm.push((p.elevation_m * 1000.).round() as i32);
            s.temperature_centikelvin
                .push((p.temperature_k * 100.).round() as i32);
            s.ice_mm.push((p.ice_m * 1000.).round() as i32);
            s.precipitation_umol_day.push(p.precipitation_umol_day);
        }
        s
    }
    pub fn read(tick: u64, raw: &[u8]) -> Result<Self> {
        let f: Self = bincode::deserialize(&zstd::bulk::decompress(raw, 1 << 20)?)?;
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
