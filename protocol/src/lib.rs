//! Versioned, architecture-independent contracts for simulation and observers.
use serde::{Deserialize, Serialize};
pub mod chemistry;
pub mod wire;
pub const DAY: u64 = 16_384;
pub const YEAR: u64 = 32 * DAY;
pub const FREE_CAP: usize = 8192;
pub const NODE_CAP: usize = 262144;
pub const SESSILE_CAP: usize = 32768;
pub const SPORE_CAP: usize = 65536;
pub const NEURON_CAP: usize = 1_000_000;
pub const SYNAPSE_CAP: usize = 8_000_000;
pub const PROP_CAP: usize = 16384;
pub const EMITTER_CAP: usize = 8192;
pub const STRAIN_CAP: usize = 4096;
pub const CRUST_CAP: usize = 40960;
pub const STRATA_CAP: usize = 64;
pub const RING_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct SimilarityFrame {
    pub radius_m: f64,
    pub adult_m: f64,
    pub ocean_depth_m: f64,
    pub relief_m: f64,
    pub coriolis_s: f64,
    pub horizontal_m: f64,
    pub ocean_speed_ms: f64,
    pub air_speed_ms: f64,
    pub gravity_ms2: f64,
}
impl Default for SimilarityFrame {
    fn default() -> Self {
        Self {
            radius_m: 80.,
            adult_m: 0.1,
            ocean_depth_m: 10.,
            relief_m: 20.,
            coriolis_s: 0.02,
            horizontal_m: 50.,
            ocean_speed_ms: 0.1,
            air_speed_ms: 0.25,
            gravity_ms2: 9.81,
        }
    }
}
impl SimilarityFrame {
    pub fn validate(&self) -> Result<(), &'static str> {
        let s = self;
        if ![
            s.radius_m,
            s.adult_m,
            s.ocean_depth_m,
            s.relief_m,
            s.coriolis_s,
            s.horizontal_m,
            s.ocean_speed_ms,
            s.air_speed_ms,
            s.gravity_ms2,
        ]
        .iter()
        .all(|v| v.is_finite() && *v > 0.)
        {
            return Err("frame requires finite positive scales");
        }
        let f = s.coriolis_s * s.horizontal_m;
        if !(5.0..=20.0).contains(&s.ocean_depth_m)
            || s.relief_m > 20.
            || !(350.0..=1000.0).contains(&(s.radius_m / s.adult_m))
            || !(50.0..=200.0).contains(&(s.ocean_depth_m / s.adult_m))
            || !(0.01..=0.2).contains(&(s.ocean_speed_ms / f))
            || !(0.05..=0.5).contains(&(s.air_speed_ms / f))
        {
            return Err("similarity ratio out of bounds");
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct TimeScales {
    pub division_ticks: u64,
    pub generation_ticks: u64,
    pub glacial_ticks: u64,
    pub wilson_ticks: u64,
    pub dx_m: f64,
    pub advective_ms: f64,
    pub plate_m_per_tick: f64,
    pub ice_diffusion_number: f64,
    pub geo_accel: u32,
    pub cryo_accel: u32,
    pub orbital_accel: u32,
    pub carbon_accel: u32,
    pub nutrient_accel: u32,
}
impl Default for TimeScales {
    fn default() -> Self {
        Self {
            division_ticks: 400,
            generation_ticks: 2000,
            glacial_ticks: YEAR * 100,
            wilson_ticks: YEAR * 20_000,
            dx_m: 5.,
            advective_ms: 0.3,
            plate_m_per_tick: 1e-8,
            ice_diffusion_number: 1.5,
            geo_accel: 20000,
            cryo_accel: 1000,
            orbital_accel: 1000,
            carbon_accel: 1,
            nutrient_accel: 1,
        }
    }
}
impl TimeScales {
    pub fn validate(&self) -> Result<(), &'static str> {
        let s = self;
        for p in [s.division_ticks, DAY, YEAR, s.glacial_ticks, s.wilson_ticks].windows(2) {
            if p[0] == 0 || p[1] / p[0] < 10 {
                return Err("clock ordering");
            }
        }
        if s.generation_ticks == 0 || s.generation_ticks > YEAR / 10 {
            return Err("generation time");
        }
        if ![
            s.dx_m,
            s.advective_ms,
            s.plate_m_per_tick,
            s.ice_diffusion_number,
        ]
        .iter()
        .all(|x| x.is_finite() && *x >= 0.)
            || s.dx_m <= 0.
        {
            return Err("invalid physical coefficient");
        }
        if s.advective_ms * (8. / 32.) / s.dx_m > 0.5 {
            return Err("advective CFL");
        }
        if libm::ceil(s.ice_diffusion_number / 0.5) > 64. {
            return Err("ice substeps");
        }
        if s.plate_m_per_tick * s.generation_ticks as f64 * 1000. > s.dx_m {
            return Err("plate tracking");
        }
        if !(1..=200000).contains(&s.geo_accel)
            || s.cryo_accel != s.orbital_accel
            || s.cryo_accel == 0
            || !(1..=100).contains(&s.carbon_accel)
            || s.nutrient_accel != 1
        {
            return Err("acceleration law");
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct LocalSensoryInput {
    pub photons: [f64; 5],
    pub sound_lr: [[f64; 8]; 2],
    pub electro: [f64; 3],
    pub magnetic: [f64; 3],
    pub chemicals: [f64; 4],
    pub strain: f64,
    pub temperature_k: f64,
    pub reserves: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GeneLocus {
    pub innovation: u32,
    pub weights: [i16; 8],
}
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Genome {
    pub loci: Vec<GeneLocus>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DeathCause {
    AtpStarvation,
    Thermal,
    Hypoxia,
    Desiccation,
    Mechanical,
    Predation,
    ViralLysis,
    Senescence,
    Toxin,
    Radiation,
    Autoimmune,
}
/// Counter PRNG. Distinct tuple positions pass through separate mixing stages.
pub fn draw(seed: u64, tick: u64, id: u64, sub: u64) -> u64 {
    fn mix(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    mix(mix(mix(mix(seed.wrapping_add(0x9e3779b97f4a7c15)) ^ tick) ^ id) ^ sub)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clocks() {
        let t = TimeScales::default();
        t.validate().unwrap();
        SimilarityFrame::default().validate().unwrap();
        for bad in [
            TimeScales {
                division_ticks: DAY,
                ..t
            },
            TimeScales { dx_m: 0.001, ..t },
            TimeScales {
                ice_diffusion_number: 32.01,
                ..t
            },
            TimeScales {
                advective_ms: f64::NAN,
                ..t
            },
            TimeScales {
                nutrient_accel: 2,
                ..t
            },
            TimeScales {
                plate_m_per_tick: 0.01,
                ..t
            },
        ] {
            assert!(bad.validate().is_err())
        }
    }
}
