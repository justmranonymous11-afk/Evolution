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

#[inline]
pub fn recombine_matched_locus(
    la: &GeneLocus,
    lb: &GeneLocus,
    r_loc: u64,
    r_recomb: u64,
    intralocus_ancestral: bool,
) -> GeneLocus {
    if !intralocus_ancestral || la.innovation >= 2 {
        return if r_loc & 1 == 0 {
            la.clone()
        } else {
            lb.clone()
        };
    }
    let weights = std::array::from_fn(|d| {
        if ((r_recomb >> d) & 1) == 0 {
            la.weights[d]
        } else {
            lb.weights[d]
        }
    });
    let row0_from_a = ((r_recomb >> 8) & 1) == 0;
    let row1_from_a = ((r_recomb >> 9) & 1) == 0;
    let neural_cis = [
        if row0_from_a {
            la.neural_cis[0]
        } else {
            lb.neural_cis[0]
        },
        if row1_from_a {
            la.neural_cis[1]
        } else {
            lb.neural_cis[1]
        },
    ];
    let mask0 = if row0_from_a {
        la.neural_flip_mask & 0x00FF
    } else {
        lb.neural_flip_mask & 0x00FF
    };
    let mask1 = if row1_from_a {
        la.neural_flip_mask & 0xFF00
    } else {
        lb.neural_flip_mask & 0xFF00
    };
    GeneLocus {
        innovation: la.innovation,
        weights,
        neural_cis,
        neural_flip_mask: mask0 | mask1,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn merge_recombined_loci<'a, F, G>(
    na: usize,
    nb: usize,
    get_a: F,
    get_b: G,
    seed: u64,
    tick: u64,
    child: u64,
    intralocus_ancestral: bool,
) -> Vec<GeneLocus>
where
    F: Fn(usize) -> &'a GeneLocus,
    G: Fn(usize) -> &'a GeneLocus,
{
    let mut loci = Vec::with_capacity(na.max(nb).min(16));
    let mut sub = 100u64;
    let (mut i, mut j) = (0usize, 0usize);
    while i < na && j < nb {
        let sub_cur = sub;
        let r = draw(seed, tick, child, sub_cur);
        sub += 1;
        let la = get_a(i);
        let lb = get_b(j);
        if la.innovation == lb.innovation {
            if loci.len() < 16 {
                let r_recomb = if intralocus_ancestral && la.innovation < 2 {
                    draw(seed, tick, child, 0x4000_0000u64.wrapping_add(sub_cur))
                } else {
                    0
                };
                loci.push(recombine_matched_locus(
                    la,
                    lb,
                    r,
                    r_recomb,
                    intralocus_ancestral,
                ));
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
        let la = get_a(i);
        if la.innovation <= 1 || (r & 1 == 0) {
            loci.push(la.clone());
        }
        i += 1;
    }
    while j < nb && loci.len() < 16 {
        let r = draw(seed, tick, child, sub);
        sub += 1;
        let lb = get_b(j);
        if lb.innovation <= 1 || (r & 1 == 1) {
            loci.push(lb.clone());
        }
        j += 1;
    }
    loci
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

    /// Deterministic homologous chromosomal crossover aligned by innovation ID, with optional
    /// fair intralocus assortment across matched ancestral (`innovation < 2`) somatic lanes and
    /// neural cis rows (+ matching 8-bit flip masks).
    pub fn crossover_with_options(
        &self,
        other: &Self,
        seed: u64,
        tick: u64,
        child: u64,
        intralocus_ancestral: bool,
    ) -> Self {
        let loci = if self.loci.len() <= 16 && other.loci.len() <= 16 {
            let (ia, na) = sort_locus_indices_stack(&self.loci);
            let (ib, nb) = sort_locus_indices_stack(&other.loci);
            merge_recombined_loci(
                na,
                nb,
                |idx| &self.loci[ia[idx]],
                |idx| &other.loci[ib[idx]],
                seed,
                tick,
                child,
                intralocus_ancestral,
            )
        } else {
            let mut a: Vec<&GeneLocus> = self.loci.iter().collect();
            let mut b: Vec<&GeneLocus> = other.loci.iter().collect();
            a.sort_by_key(|l| l.innovation);
            b.sort_by_key(|l| l.innovation);
            merge_recombined_loci(
                a.len(),
                b.len(),
                |idx| a[idx],
                |idx| b[idx],
                seed,
                tick,
                child,
                intralocus_ancestral,
            )
        };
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

    /// Deterministic homologous chromosomal crossover aligned by innovation ID with whole-locus
    /// inheritance enabled by default (`intralocus_ancestral = false`).
    pub fn crossover(&self, other: &Self, seed: u64, tick: u64, child: u64) -> Self {
        self.crossover_with_options(other, seed, tick, child, false)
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

    #[test]
    fn intralocus_recombination_exhaustive_mask_fairness_and_involution() {
        for inn in [0u32, 1u32] {
            let la = GeneLocus {
                innovation: inn,
                weights: [101, 102, 103, 104, 105, 106, 107, 108],
                neural_cis: [
                    [11, 12, 13, 14, 15, 16, 17, 18],
                    [21, 22, 23, 24, 25, 26, 27, 28],
                ],
                neural_flip_mask: 0x1234,
            };
            let lb = GeneLocus {
                innovation: inn,
                weights: [201, 202, 203, 204, 205, 206, 207, 208],
                neural_cis: [
                    [31, 32, 33, 34, 35, 36, 37, 38],
                    [41, 42, 43, 44, 45, 46, 47, 48],
                ],
                neural_flip_mask: 0xABCD,
            };
            let mut lane_from_a = [0usize; 8];
            let mut row_from_a = [0usize; 2];
            let mut pair_quads = [0usize; 4];
            for m in 0u64..1024 {
                let c = recombine_matched_locus(&la, &lb, 0, m, true);
                assert_eq!(c.innovation, inn);
                for d in 0..8 {
                    if c.weights[d] == la.weights[d] {
                        lane_from_a[d] += 1;
                    } else {
                        assert_eq!(c.weights[d], lb.weights[d]);
                    }
                }
                let r0_a = c.neural_cis[0] == la.neural_cis[0];
                let r1_a = c.neural_cis[1] == la.neural_cis[1];
                if r0_a {
                    row_from_a[0] += 1;
                    assert_eq!(c.neural_flip_mask & 0x00FF, la.neural_flip_mask & 0x00FF);
                } else {
                    assert_eq!(c.neural_cis[0], lb.neural_cis[0]);
                    assert_eq!(c.neural_flip_mask & 0x00FF, lb.neural_flip_mask & 0x00FF);
                }
                if r1_a {
                    row_from_a[1] += 1;
                    assert_eq!(c.neural_flip_mask & 0xFF00, la.neural_flip_mask & 0xFF00);
                } else {
                    assert_eq!(c.neural_cis[1], lb.neural_cis[1]);
                    assert_eq!(c.neural_flip_mask & 0xFF00, lb.neural_flip_mask & 0xFF00);
                }
                let q = usize::from(!r0_a) * 2 + usize::from(!r1_a);
                pair_quads[q] += 1;

                // Involution under parental swap + complemented mask
                let c_swap = recombine_matched_locus(&lb, &la, 1, !m, true);
                assert_eq!(c, c_swap, "involution failed at inn={inn} m={m}");

                // Idempotency
                assert_eq!(recombine_matched_locus(&la, &la, 0, m, true), la);

                // Legacy disabled mode inherits whole locus from r_loc & 1
                assert_eq!(recombine_matched_locus(&la, &lb, 0, m, false), la);
                assert_eq!(recombine_matched_locus(&la, &lb, 1, m, false), lb);
            }
            assert_eq!(lane_from_a, [512; 8], "inn={inn} somatic lane fairness");
            assert_eq!(row_from_a, [512; 2], "inn={inn} cis row fairness");
            assert_eq!(pair_quads, [256; 4], "inn={inn} row pairing quad fairness");
        }

        // Duplicated loci (inn >= 2) always inherit whole locus even when intralocus_ancestral=true.
        let da = GeneLocus {
            innovation: 16,
            weights: [1; 8],
            neural_cis: [[2; 8]; 2],
            neural_flip_mask: 0x0F0F,
        };
        let db = GeneLocus {
            innovation: 16,
            weights: [9; 8],
            neural_cis: [[8; 8]; 2],
            neural_flip_mask: 0xF0F0,
        };
        for m in [0u64, 0x3FF, 0x155, 0x2AA] {
            assert_eq!(recombine_matched_locus(&da, &db, 0, m, true), da);
            assert_eq!(recombine_matched_locus(&da, &db, 1, m, true), db);
        }
    }

    #[test]
    fn crossover_complementary_assembly_and_fixed_vectors() {
        let mut pa = Genome {
            loci: vec![
                GeneLocus {
                    innovation: 0,
                    weights: [21500, 1400, -900, 4200, -1200, 8600, 3000, -4000],
                    neural_cis: [[4096, 0, 0, 0, 0, 0, 0, 0], [0; 8]],
                    neural_flip_mask: 0,
                },
                GeneLocus {
                    innovation: 1,
                    weights: [0, 0, 0, -3600, -12000, -3000, -4000, -2000],
                    neural_cis: [[0; 8]; 2],
                    neural_flip_mask: 0,
                },
            ],
            ..Genome::default()
        };
        let mut pb = Genome {
            loci: vec![
                GeneLocus {
                    innovation: 0,
                    weights: [21500, 1400, -900, -1200, 2300, 8600, 3000, -4000],
                    neural_cis: [[0; 8], [0, 0, 4096, 0, 0, 0, 0, 0]],
                    neural_flip_mask: 0,
                },
                GeneLocus {
                    innovation: 1,
                    weights: [0, 0, 0, -3600, -12000, -3000, -4000, -2000],
                    neural_cis: [[0; 8]; 2],
                    neural_flip_mask: 0,
                },
            ],
            ..Genome::default()
        };
        assert!(pa.distance(&pb) < 0.30);

        let mut recomb_quad_hits = [0usize; 4];
        let mut off_hits = 0usize;
        for cid in 1u64..=4096 {
            let co_off = pa.crossover_with_options(&pb, 20261126, 5000, cid, false);
            assert_eq!(pa.crossover(&pb, 20261126, 5000, cid), co_off);
            let l0_off = &co_off.loci[0];
            if l0_off.weights[3] == 4200
                && l0_off.weights[4] == 2300
                && l0_off.neural_cis[0][0] == 4096
                && l0_off.neural_cis[1][2] == 4096
            {
                off_hits += 1;
            }
            let co_on = pa.crossover_with_options(&pb, 20261126, 5000, cid, true);
            let l0 = &co_on.loci[0];
            if l0.weights[3] == 4200
                && l0.weights[4] == 2300
                && l0.neural_cis[0][0] == 4096
                && l0.neural_cis[1][2] == 4096
            {
                recomb_quad_hits[0] += 1;
            }
        }
        assert_eq!(off_hits, 0, "whole-locus crossover cannot assemble 4-way complementary alleles");
        assert!(
            (200..=320).contains(&recomb_quad_hits[0]),
            "expected ~256/4096 (~1/16) complementary assemblies, got {}",
            recomb_quad_hits[0]
        );

        // Check sign-flipped parents achieve identical assembly rate across all 4 sign quadrants.
        let sign_cases = [
            (4096i16, 4096i16, 0usize),
            (4096, -4096, 1),
            (-4096, 4096, 2),
            (-4096, -4096, 3),
        ];
        for (sd, st, qi) in sign_cases {
            pa.loci[0].neural_cis[0][0] = sd;
            pb.loci[0].neural_cis[1][2] = st;
            let mut cnt = 0usize;
            for cid in 1u64..=4096 {
                let co = pa.crossover_with_options(&pb, 20261126, 5000, cid, true);
                let l0 = &co.loci[0];
                if l0.weights[3] == 4200
                    && l0.weights[4] == 2300
                    && l0.neural_cis[0][0] == sd
                    && l0.neural_cis[1][2] == st
                {
                    cnt += 1;
                }
            }
            recomb_quad_hits[qi] = cnt;
            assert_eq!(cnt, recomb_quad_hits[0], "quadrant {qi} asymmetry detected");
        }

        // Deterministic fixed-parent vector regression lock
        let v1 = pa.crossover_with_options(&pb, 20261126, 5000, 17, true);
        let v2 = pa.crossover_with_options(&pb, 20261126, 5000, 17, true);
        assert_eq!(v1, v2);
        let expected_w0: [i16; 8] = {
            let r = draw(20261126, 5000, 17, 0x4000_0000 + 100);
            std::array::from_fn(|d| {
                if ((r >> d) & 1) == 0 {
                    pa.loci[0].weights[d]
                } else {
                    pb.loci[0].weights[d]
                }
            })
        };
        assert_eq!(v1.loci[0].weights, expected_w0);
    }

    #[test]
    fn crossover_stack_vs_heap_parity_and_cap_16() {
        let make_locus = |inn: u32, w: i16, c0: i16, c1: i16| GeneLocus {
            innovation: inn,
            weights: [w; 8],
            neural_cis: [[c0; 8], [c1; 8]],
            neural_flip_mask: 0x00FF,
        };
        let a_loci = vec![
            make_locus(1, 10, 1, 2),
            make_locus(0, 20, 3, 4),
            make_locus(25, 30, 5, 6),
        ];
        let b_loci = vec![
            make_locus(30, -30, -5, -6),
            make_locus(0, -20, -3, -4),
            make_locus(1, -10, -1, -2),
        ];
        let mut a_refs: Vec<&GeneLocus> = a_loci.iter().collect();
        let mut b_refs: Vec<&GeneLocus> = b_loci.iter().collect();
        a_refs.sort_by_key(|l| l.innovation);
        b_refs.sort_by_key(|l| l.innovation);
        let (ia, na) = sort_locus_indices_stack(&a_loci);
        let (ib, nb) = sort_locus_indices_stack(&b_loci);
        let stack_out = merge_recombined_loci(
            na,
            nb,
            |idx| &a_loci[ia[idx]],
            |idx| &b_loci[ib[idx]],
            777,
            42,
            99,
            true,
        );
        let heap_out = merge_recombined_loci(
            a_refs.len(),
            b_refs.len(),
            |idx| a_refs[idx],
            |idx| b_refs[idx],
            777,
            42,
            99,
            true,
        );
        assert_eq!(stack_out, heap_out);

        // Parents with >16 loci including 16 disjoint prefixes + trailing matched late innovations
        let mut ga_big = Genome {
            loci: (0u32..16).map(|k| make_locus(100 + k * 2, 100, 1, 1)).collect(),
            ..Genome::default()
        };
        ga_big.loci.push(make_locus(500, 200, 2, 2));
        ga_big.loci.push(make_locus(501, 300, 3, 3));
        let mut gb_big = Genome {
            loci: (0u32..16).map(|k| make_locus(101 + k * 2, -100, -1, -1)).collect(),
            ..Genome::default()
        };
        gb_big.loci.push(make_locus(500, -200, -2, -2));
        gb_big.loci.push(make_locus(501, -300, -3, -3));
        for cid in 1u64..=64 {
            let co = ga_big.crossover(&gb_big, 123, 456, cid);
            assert!(
                co.loci.len() <= 16,
                "crossover exceeded 16-locus cap: {}",
                co.loci.len()
            );
        }
    }
}
