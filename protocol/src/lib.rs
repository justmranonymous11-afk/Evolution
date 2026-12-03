//! Versioned, architecture-independent contracts for simulation and observers.
use serde::{Deserialize, Serialize};
pub mod chemistry;
pub mod wire;

pub const DAY: u64 = 16_384;
pub const YEAR: u64 = 32 * DAY;
pub const FREE_CAP: usize = 8192;
pub const NODE_CAP: usize = 262_144;
pub const SESSILE_CAP: usize = 32_768;
pub const SPORE_CAP: usize = 65_536;
pub const NEURON_CAP: usize = 1_000_000;
pub const SYNAPSE_CAP: usize = 8_000_000;
pub const PROP_CAP: usize = 16_384;
pub const EMITTER_CAP: usize = 8192;
pub const STRAIN_CAP: usize = 4096;
pub const CRUST_CAP: usize = 40_960;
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
            geo_accel: 20_000,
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
        if !(1..=200_000).contains(&s.geo_accel)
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

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct CustomPhysics {
    /// Host star effective blackbody temperature in Kelvin (`[2600, 9000]`, Sol = `5778.0`).
    #[serde(default = "default_t_star_k")]
    pub t_star_k: f64,
    /// Ocean water dynamic viscosity in Pa*s (`[2e-4, 2e-2]`, seawater = `1e-3`).
    #[serde(default = "default_water_viscosity_pas")]
    pub water_viscosity_pas: f64,
    /// Hydrothermal rift/hotspot heat-flux multiplier (`[0.2, 4.0]`, canonical = `1.0`).
    #[serde(default = "default_unit_scale")]
    pub vent_flux_scale: f64,
    /// Cosmic/UV radiation flux multiplier (`[0.1, 5.0]`, canonical = `1.0`).
    #[serde(default = "default_unit_scale")]
    pub radiation_scale: f64,
}
fn default_t_star_k() -> f64 {
    5778.0
}
fn default_water_viscosity_pas() -> f64 {
    1.0e-3
}
fn default_unit_scale() -> f64 {
    1.0
}
impl Default for CustomPhysics {
    fn default() -> Self {
        Self {
            t_star_k: 5778.0,
            water_viscosity_pas: 1.0e-3,
            vent_flux_scale: 1.0,
            radiation_scale: 1.0,
        }
    }
}
impl CustomPhysics {
    pub fn validate(&self) -> Result<(), &'static str> {
        if ![
            self.t_star_k,
            self.water_viscosity_pas,
            self.vent_flux_scale,
            self.radiation_scale,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err("custom physics requires finite values");
        }
        if !(2600.0..=9000.0).contains(&self.t_star_k)
            || !(2.0e-4..=2.0e-2).contains(&self.water_viscosity_pas)
            || !(0.2..=4.0).contains(&self.vent_flux_scale)
            || !(0.1..=5.0).contains(&self.radiation_scale)
        {
            return Err("custom physics parameter out of physical bounds");
        }
        Ok(())
    }
}

/// Strictly local physical receptor signals (zero global coordinates, entity IDs, or labels).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct LocalSensoryInput {
    /// 5 spectral bands: UV, Blue, Green, Red, Near-IR.
    pub photons: [f64; 5],
    /// Compound-eye angular photoreceptor hexels along body-local optical axes.
    pub eye_hexels: [f32; 16],
    /// 8-band left/right binaural acoustic pressure amplitudes.
    pub sound_lr: [[f64; 8]; 2],
    /// Interaural time/phase difference cue in seconds.
    pub sound_itd: f64,
    /// Local 1/r^3 bioelectric dipole field vector in body coordinates.
    pub electro: [f64; 3],
    /// Local geomagnetic dipole vector in body coordinates.
    pub magnetic: [f64; 3],
    /// Local chemical intensities & lateral gradient: [H2S/NP, NP/detritus, right-minus-left detritus contrast, injury/hypoxia].
    pub chemicals: [f64; 4],
    /// Proprioceptive joint/body strain.
    pub strain: f64,
    /// Local ambient fluid/air temperature (K).
    pub temperature_k: f64,
    /// Interoceptive ATP reserve ratio in [0, 1].
    pub reserves: f64,
    /// Interoceptive tissue damage/stress ratio in [0, 1].
    pub damage: f64,
    /// Local mechanosensory contact force magnitude (N).
    pub contact_force: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GeneLocus {
    pub innovation: u32,
    pub weights: [i16; 8],
    #[serde(default)]
    pub neural_cis: [[i16; 8]; 2],
    #[serde(default)]
    pub neural_flip_mask: u16,
}

impl GeneLocus {
    #[inline]
    pub fn som_for_slot(&self, slot: usize, lane: usize) -> i16 {
        if slot == 0 {
            self.weights[lane]
        } else {
            self.weights[(lane + 4) & 7]
        }
    }

    #[inline]
    pub fn effective_neural_weight(&self, slot: usize, lane: usize) -> i32 {
        let som = self.som_for_slot(slot, lane);
        let flip = ((self.neural_flip_mask >> (slot * 8 + lane)) & 1) != 0;
        let base = if flip { -i32::from(som) } else { i32::from(som) };
        base + i32::from(self.neural_cis[slot][lane])
    }
}

pub const DEFAULT_SURFACE_TAGS: [u64; 3] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
];
pub const DEFAULT_SELF_TAG: u64 = 0xa54f_f53a_5f1d_36f1;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Genome {
    pub loci: Vec<GeneLocus>,
    /// Essential 64-bit structural surface motifs: [NutrientPermease, AdhesionCadherin, GameteBindin].
    #[serde(default = "default_surface_tags")]
    pub surface_tags: [u64; 3],
    /// 64-bit self-identity tag (self-MHC analog for autoimmunity tolerance).
    #[serde(default = "default_self_tag")]
    pub self_tag: u64,
    /// Peak pigment light absorption wavelength in nanometers [380, 950].
    #[serde(default = "default_pigment_nm")]
    pub pigment_nm: u16,
    /// Predictive forebrain open-loop mental rollout horizon [0..=3].
    #[serde(default)]
    pub plan_horizon: u8,
}

fn default_surface_tags() -> [u64; 3] {
    DEFAULT_SURFACE_TAGS
}
fn default_self_tag() -> u64 {
    DEFAULT_SELF_TAG
}
fn default_pigment_nm() -> u16 {
    660
}

impl Default for Genome {
    fn default() -> Self {
        Self {
            loci: Vec::new(),
            surface_tags: DEFAULT_SURFACE_TAGS,
            self_tag: DEFAULT_SELF_TAG,
            pigment_nm: 660,
            plan_horizon: 0,
        }
    }
}

/// Sort up to 16 locus indices by `innovation` on the stack with zero heap allocation.
#[inline]
fn sort_locus_indices_stack(loci: &[GeneLocus]) -> ([usize; 16], usize) {
    let n = loci.len().min(16);
    let mut idx = [0usize; 16];
    let mut k = 0;
    while k < n {
        idx[k] = k;
        k += 1;
    }
    // Insertion sort on <= 16 elements is cache-hot and strictly deterministic.
    let mut i = 1;
    while i < n {
        let key = idx[i];
        let key_inn = loci[key].innovation;
        let mut j = i;
        while j > 0 && loci[idx[j - 1]].innovation > key_inn {
            idx[j] = idx[j - 1];
            j -= 1;
        }
        idx[j] = key;
        i += 1;
    }
    (idx, n)
}

impl Genome {
    /// NEAT-style homologous genetic distance combining locus alignment,
    /// matched regulatory weight divergence, and GameteBindin tag distance.
    pub fn distance(&self, other: &Self) -> f64 {
        let mut disjoint = 0usize;
        let mut matched = 0usize;
        let mut weight_sum = 0.0f64;
        let denom;
        if self.loci.len() <= 16 && other.loci.len() <= 16 {
            let (ia, na) = sort_locus_indices_stack(&self.loci);
            let (ib, nb) = sort_locus_indices_stack(&other.loci);
            let (mut i, mut j) = (0usize, 0usize);
            while i < na && j < nb {
                let la = &self.loci[ia[i]];
                let lb = &other.loci[ib[j]];
                if la.innovation == lb.innovation {
                    matched += 1;
                    let mut diff = 0.0f64;
                    for d in 0..8 {
                        diff += (i32::from(la.weights[d]) - i32::from(lb.weights[d])).abs() as f64
                            / 16384.0;
                    }
                    let mut cis_diff = 0.0f64;
                    for slot in 0..2 {
                        for d in 0..8 {
                            let ca = la.effective_neural_weight(slot, d)
                                - i32::from(la.som_for_slot(slot, d));
                            let cb = lb.effective_neural_weight(slot, d)
                                - i32::from(lb.som_for_slot(slot, d));
                            cis_diff += (ca - cb).abs() as f64 / 16384.0;
                        }
                    }
                    weight_sum += diff / 8.0 + 0.5 * cis_diff / 16.0;
                    i += 1;
                    j += 1;
                } else if la.innovation < lb.innovation {
                    disjoint += 1;
                    i += 1;
                } else {
                    disjoint += 1;
                    j += 1;
                }
            }
            disjoint += (na - i) + (nb - j);
            denom = na.max(nb).max(1) as f64;
        } else {
            let mut a: Vec<&GeneLocus> = self.loci.iter().collect();
            let mut b: Vec<&GeneLocus> = other.loci.iter().collect();
            a.sort_by_key(|l| l.innovation);
            b.sort_by_key(|l| l.innovation);
            let (mut i, mut j) = (0usize, 0usize);
            while i < a.len() && j < b.len() {
                if a[i].innovation == b[j].innovation {
                    matched += 1;
                    let diff: f64 = a[i]
                        .weights
                        .iter()
                        .zip(&b[j].weights)
                        .map(|(&x, &y)| (i32::from(x) - i32::from(y)).abs() as f64 / 16384.0)
                        .sum();
                    let mut cis_diff = 0.0f64;
                    for slot in 0..2 {
                        for d in 0..8 {
                            let ca = a[i].effective_neural_weight(slot, d)
                                - i32::from(a[i].som_for_slot(slot, d));
                            let cb = b[j].effective_neural_weight(slot, d)
                                - i32::from(b[j].som_for_slot(slot, d));
                            cis_diff += (ca - cb).abs() as f64 / 16384.0;
                        }
                    }
                    weight_sum += diff / 8.0 + 0.5 * cis_diff / 16.0;
                    i += 1;
                    j += 1;
                } else if a[i].innovation < b[j].innovation {
                    disjoint += 1;
                    i += 1;
                } else {
                    disjoint += 1;
                    j += 1;
                }
            }
            disjoint += (a.len() - i) + (b.len() - j);
            denom = a.len().max(b.len()).max(1) as f64;
        }
        let avg_w = if matched > 0 {
            weight_sum / matched as f64
        } else {
            1.0
        };
        let gamete_hd = (self.surface_tags[2] ^ other.surface_tags[2]).count_ones() as f64 / 64.0;
        let pigment_d =
            (i32::from(self.pigment_nm) - i32::from(other.pigment_nm)).abs() as f64 / 600.0;
        0.75 * (disjoint as f64 / denom) + 1.25 * avg_w + 1.5 * gamete_hd + 0.35 * pigment_d
    }

    /// Deterministic homologous chromosomal crossover aligned by innovation ID.
    pub fn crossover(&self, other: &Self, seed: u64, tick: u64, child: u64) -> Self {
        let mut loci = Vec::with_capacity(self.loci.len().max(other.loci.len()).min(16));
        let mut sub = 100u64;
        if self.loci.len() <= 16 && other.loci.len() <= 16 {
            let (ia, na) = sort_locus_indices_stack(&self.loci);
            let (ib, nb) = sort_locus_indices_stack(&other.loci);
            let (mut i, mut j) = (0usize, 0usize);
            while i < na && j < nb {
                let r = draw(seed, tick, child, sub);
                sub += 1;
                let la = &self.loci[ia[i]];
                let lb = &other.loci[ib[j]];
                if la.innovation == lb.innovation {
                    if r & 1 == 0 {
                        loci.push(la.clone());
                    } else {
                        loci.push(lb.clone());
                    }
                    i += 1;
                    j += 1;
                } else if la.innovation < lb.innovation {
                    if loci.len() < 16 && (la.innovation <= 1 || (r & 1 == 0)) {
                        loci.push(la.clone());
                    }
                    i += 1;
                } else {
                    if loci.len() < 16 && (lb.innovation <= 1 || (r & 1 == 1)) {
                        loci.push(lb.clone());
                    }
                    j += 1;
                }
            }
            while i < na && loci.len() < 16 {
                let r = draw(seed, tick, child, sub);
                sub += 1;
                let la = &self.loci[ia[i]];
                if la.innovation <= 1 || (r & 1 == 0) {
                    loci.push(la.clone());
                }
                i += 1;
            }
            while j < nb && loci.len() < 16 {
                let r = draw(seed, tick, child, sub);
                sub += 1;
                let lb = &other.loci[ib[j]];
                if lb.innovation <= 1 || (r & 1 == 1) {
                    loci.push(lb.clone());
                }
                j += 1;
            }
        } else {
            let mut a: Vec<&GeneLocus> = self.loci.iter().collect();
            let mut b: Vec<&GeneLocus> = other.loci.iter().collect();
            a.sort_by_key(|l| l.innovation);
            b.sort_by_key(|l| l.innovation);
            let (mut i, mut j) = (0usize, 0usize);
            while i < a.len() && j < b.len() {
                let r = draw(seed, tick, child, sub);
                sub += 1;
                if a[i].innovation == b[j].innovation {
                    if r & 1 == 0 {
                        loci.push(a[i].clone());
                    } else {
                        loci.push(b[j].clone());
                    }
                    i += 1;
                    j += 1;
                } else if a[i].innovation < b[j].innovation {
                    if loci.len() < 16 && (a[i].innovation <= 1 || (r & 1 == 0)) {
                        loci.push(a[i].clone());
                    }
                    i += 1;
                } else {
                    if loci.len() < 16 && (b[j].innovation <= 1 || (r & 1 == 1)) {
                        loci.push(b[j].clone());
                    }
                    j += 1;
                }
            }
            while i < a.len() && loci.len() < 16 {
                let r = draw(seed, tick, child, sub);
                sub += 1;
                if a[i].innovation <= 1 || (r & 1 == 0) {
                    loci.push(a[i].clone());
                }
                i += 1;
            }
            while j < b.len() && loci.len() < 16 {
                let r = draw(seed, tick, child, sub);
                sub += 1;
                if b[j].innovation <= 1 || (r & 1 == 1) {
                    loci.push(b[j].clone());
                }
                j += 1;
            }
        }
        let r_meta = draw(seed, tick, child, 200);
        let surface_tags = std::array::from_fn(|k| {
            let mask = draw(seed, tick, child, 201 + k as u64);
            if k == 2 {
                // GameteBindin (`surface_tags[2]`) segregates as a tightly linked recognition exon
                // rather than 64-way per-bit shuffling, preventing artificial hybrid bridging.
                if (mask & 1) == 0 {
                    self.surface_tags[2]
                } else {
                    other.surface_tags[2]
                }
            } else {
                // Homologous bit-block recombination along surface motif
                (self.surface_tags[k] & mask) | (other.surface_tags[k] & !mask)
            }
        });
        let self_tag = if r_meta & 1 == 0 {
            self.self_tag
        } else {
            other.self_tag
        };
        let pigment_nm = if r_meta & 2 == 0 {
            self.pigment_nm
        } else {
            other.pigment_nm
        };
        let plan_horizon = if r_meta & 4 == 0 {
            self.plan_horizon
        } else {
            other.plan_horizon
        };
        Self {
            loci,
            surface_tags,
            self_tag,
            pigment_nm: pigment_nm.clamp(380, 950),
            plan_horizon: plan_horizon.min(3),
        }
    }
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

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[repr(u8)]
pub enum Lithology {
    Basalt = 0,
    Carbonate = 1,
    PelagicOoze = 2,
    Sandstone = 3,
    VolcanicAsh = 4,
    Diamictite = 5,
    ImpactEjecta = 6,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FossilSummary {
    pub tick: u64,
    pub genome_hash: [u8; 8],
    pub nodes: u8,
    pub mineral_q: u8,
    pub symmetry: u8,
    pub soft_body_preserved: bool,
    pub phenotype: [f32; 6],
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StratumLayer {
    pub age_kyr: u32,
    pub deposited_tick: u64,
    pub thickness_mm: u16,
    pub lithology: Lithology,
    pub delta13c_x10: i16,
    pub ir_umol: i32,
    pub flags: u8,
    pub fossil: Option<FossilSummary>,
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
            TimeScales {
                carbon_accel: 101,
                ..t
            },
            TimeScales {
                cryo_accel: 500,
                ..t
            },
        ] {
            assert!(bad.validate().is_err())
        }
        assert!(SimilarityFrame {
            ocean_depth_m: 1.0,
            ..SimilarityFrame::default()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn genome_distance_and_crossover() {
        let a = Genome {
            loci: vec![GeneLocus {
                innovation: 0,
                weights: [16000, 0, 0, 0, 0, 0, 0, 0],
                neural_cis: [[0; 8]; 2],
                neural_flip_mask: 0,
            }],
            ..Genome::default()
        };
        let mut b = a.clone();
        assert_eq!(a.distance(&b), 0.0);
        b.loci.push(GeneLocus {
            innovation: 5,
            weights: [0, 12000, 0, 0, 0, 0, 0, 0],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        b.surface_tags[2] ^= 0x00ff_ffff_0000_0000;
        assert!(a.distance(&b) > 0.5);
        let c1 = a.crossover(&b, 42, 100, 7);
        let c2 = a.crossover(&b, 42, 100, 7);
        assert_eq!(c1, c2);
        assert!(!c1.loci.is_empty());
    }
}
