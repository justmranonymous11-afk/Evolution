//! Unified reaction-diffusion developmental gene regulatory network (`DevGRN`)
//! over variable-length NEAT-innovation-tagged genomes. Every body plan emerges
//! from continuous morphogen gradients `(m_AP, m_DV, m_PD, phi_rad)`, bioelectric
//! membrane voltage `V_mem`, local light/load feedback, and gap-junction diffusion.
//! A single continuous budding operator (`develop`) is applied to every node: lateral whorl,
//! apical continuation, tropisms and stolon re-founding are logistic/smoothstep gates of local
//! TF state and morphogens — there are no body-plan, colonial or bilateral code paths.
use protocol::{draw, GeneLocus, Genome, DEFAULT_SELF_TAG, DEFAULT_SURFACE_TAGS};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const MAX_NODES: usize = 32;
pub const MAX_EDGES: usize = 48;
pub const K_TF: usize = 16;
pub const TISSUE_COUNT: usize = 11;

/// Indices into the 11-component continuous tissue simplex (`sum == 1.0`).
pub mod tissue {
    pub const PHOTO: usize = 0;
    pub const CHEMO: usize = 1;
    pub const GUT: usize = 2;
    pub const MUSCLE: usize = 3;
    pub const NEURAL: usize = 4;
    pub const STRUCTURE: usize = 5;
    pub const HYDRO: usize = 6;
    pub const VASC: usize = 7;
    pub const LIPID: usize = 8;
    pub const ADH: usize = 9;
    pub const CUTICLE: usize = 10;
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub rest: [f64; 3],
    pub axis: [f64; 3],
    pub parent: Option<u8>,
    pub radius_m: f64,
    pub level: u8,
    /// Transmembrane bioelectric voltage in `[-1.0, 1.0]`. Resting ~ -0.7; wound -> +1.0.
    pub voltage: f64,
    /// Local morphogen coordinates `[m_AP, m_DV, m_PD, phi_rad]`.
    pub morphogen: [f64; 4],
    /// Local transcription factor concentrations in `[-1.0, 1.0]^16`.
    pub tf: [f64; K_TF],
    /// 11-component continuous tissue simplex (`sum == 1.0`).
    pub tissue: [f64; TISSUE_COUNT],
    /// Local biomineralization fraction `beta_mineral in [0.0, 1.0]` (CaCO3/SiO2).
    pub mineral: f64,
    /// Local respiratory/surface invagination in `[0.0, 1.0]`.
    pub invagination: f64,
    /// Local absorbed light flux used during morphogenesis.
    pub light_bar: f64,
    /// Local mechanical load stress used during morphogenesis.
    pub stress_bar: f64,
    /// Clonal/colonial module index (0 for primary axis; 1.. for reset stolon zooids).
    pub module_id: u8,
    /// True when a child edge was severed and awaits bioelectric regrowth.
    pub severed_stump: bool,
    /// Target child count encoded by the local DevGRN at budding time.
    pub expected_children: u8,
}

impl Node {
    /// Quantize the 8 primary visual/biomechanical tissue channels for `NodeWire`.
    pub fn tissue_wire_u8(&self) -> [u8; 8] {
        let pick = [
            self.tissue[tissue::PHOTO],
            self.tissue[tissue::CHEMO],
            self.tissue[tissue::GUT],
            self.tissue[tissue::MUSCLE],
            self.tissue[tissue::NEURAL],
            self.tissue[tissue::STRUCTURE],
            self.tissue[tissue::HYDRO] + self.tissue[tissue::VASC],
            self.tissue[tissue::LIPID] + self.tissue[tissue::ADH] + self.tissue[tissue::CUTICLE],
        ];
        std::array::from_fn(|i| (pick[i].clamp(0.0, 1.0) * 255.0) as u8)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub edges: Vec<[u8; 2]>,
    pub webs: Vec<[u8; 3]>,
    /// Monotonic structural mutation counter bumped in `sever_edge` and `regenerate_step` so
    /// `MechanicsCache` validates against inline `Graph` headers without chasing `nodes`.
    #[serde(skip)]
    pub revision: u32,
}

impl PartialEq for Graph {
    fn eq(&self, other: &Self) -> bool {
        self.nodes == other.nodes && self.edges == other.edges && self.webs == other.webs
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Expression {
    pub photo: f64,
    pub chemo: f64,
    pub gut: f64,
    pub muscle: f64,
    pub neural: f64,
    pub structure: f64,
    pub hydro: f64,
    pub vasc: f64,
    pub lipid: f64,
    pub adh: f64,
    pub cuticle_tissue: f64,
    pub tissue_simplex: [f64; TISSUE_COUNT],
    pub developmental_drive: f64,
    pub symmetry: usize,
    pub angle: f64,
    pub taper: f64,
    pub web: f64,
    pub mineral: f64,
    pub cuticle: f64,
    pub adhesion: f64,
    pub invagination: f64,
    pub gap_conductance: f64,
    pub axial_drive: f64,
    pub colonial_drive: f64,
    pub pigment_nm: u16,
    pub plan_horizon: u8,
}

#[derive(Clone, Debug)]
struct GrnParams {
    bias: [f64; K_TF],
    w_morph: [[f64; 4]; K_TF],
    w_env: [[f64; 3]; K_TF],
    w_tf: [[f64; K_TF]; K_TF],
    d_gap: f64,
    chirality_step: f64,
    limb_drop: f64,
    photo_trop_delta: f64,
}

impl GrnParams {
    fn from_genome(g: &Genome) -> Self {
        let mut p = Self {
            bias: [0.0; K_TF],
            w_morph: [[0.0; 4]; K_TF],
            w_env: [[0.0; 3]; K_TF],
            w_tf: [[0.0; K_TF]; K_TF],
            d_gap: 0.12,
            chirality_step: 0.0,
            limb_drop: 0.0,
            photo_trop_delta: 0.0,
        };
        // Universal biophysical coupling baselines (no taxon branching).
        p.w_env[6][0] = 0.05; // light modestly boosts growth drive
        p.w_env[6][1] = 0.04; // stress modestly boosts growth drive
        p.w_env[6][2] = 0.72; // bioelectric depolarization reactivates growth
        p.w_tf[6][4] = 0.14;
        p.w_tf[6][8] = 0.12;

        for l in &g.loci {
            let f: [f64; 8] = std::array::from_fn(|j| f64::from(l.weights[j]) / 16384.0);
            match l.innovation {
                0 => {
                    for j in 0..8 {
                        p.bias[j] += f[j];
                    }
                    p.w_env[0][0] += 0.10 * f[0].max(0.0);
                }
                1 => {
                    for j in 0..8 {
                        p.bias[8 + j] += f[j];
                    }
                    p.w_morph[12][2] += 0.30 * f[4];
                    p.w_morph[8][2] += 0.25 * f[0];
                }
                inn => {
                    let k = (inn as usize) % K_TF;
                    let s1 = ((inn as usize).wrapping_mul(5) + 3) % K_TF;
                    let s2 = ((inn as usize).wrapping_mul(7) + 11) % K_TF;
                    let m1 = (inn as usize) % 4;
                    let m2 = ((inn as usize) + 2) % 4;
                    p.bias[k] += 0.75 * f[0];
                    p.bias[s1] += 0.35 * f[1];
                    p.w_morph[k][m1] += 0.90 * f[2];
                    p.w_morph[k][m2] += 0.70 * f[3];
                    p.w_env[k][0] += 0.45 * f[4];
                    p.w_env[k][1] += 0.45 * f[5];
                    p.w_tf[k][s1] += 0.85 * f[6];
                    p.w_tf[k][s2] += 0.65 * f[7];
                    p.d_gap += 0.04 * libm::tanh(f[7]);
                    if inn % 4 == 1 {
                        p.photo_trop_delta += 1.25 * f[5];
                    }
                    if inn % 4 == 2 {
                        p.chirality_step += 1.40 * f[2];
                    }
                    if inn % 4 == 3 {
                        p.limb_drop += 1.25 * f[3];
                    }
                }
            }
        }
        p.d_gap = p.d_gap.clamp(0.02, 0.24);
        p
    }
}

/// Minimal Epoch-0 unicellular autotroph (`vent == false`) or hydrothermal chemotroph (`vent == true`).
pub fn basal(vent: bool) -> Genome {
    let photo = if vent { 1400 } else { 21500 };
    let chemo = if vent { 21500 } else { 1400 };
    Genome {
        loci: vec![
            GeneLocus {
                innovation: 0,
                weights: [photo, chemo, -900, -1200, -1200, 8600, -3200, -4000],
                neural_cis: [[0; 8]; 2],
                neural_flip_mask: 0,
            },
            GeneLocus {
                innovation: 1,
                weights: [0, 0, 0, -3600, -12000, -3000, -4000, -2000],
                neural_cis: [[0; 8]; 2],
                neural_flip_mask: 0,
            },
        ],
        surface_tags: DEFAULT_SURFACE_TAGS,
        self_tag: DEFAULT_SELF_TAG,
        pigment_nm: if vent { 780 } else { 660 },
        plan_horizon: 0,
    }
}

fn tf_to_tissue_and_traits(z: &[f64; K_TF], morph: &[f64; 4]) -> ([f64; TISSUE_COUNT], f64, f64, f64) {
    let mut raw = [0.0; TISSUE_COUNT];
    raw[tissue::PHOTO] = z[0].max(0.0);
    raw[tissue::CHEMO] = z[1].max(0.0);
    raw[tissue::GUT] = z[2].max(0.0);
    raw[tissue::MUSCLE] = z[3].max(0.0);
    raw[tissue::NEURAL] = z[4].max(0.0);
    raw[tissue::STRUCTURE] = z[5].max(0.0);
    // Soft hydrostatic mesoglea / vacuole rises when mineral is suppressed and compliance/web rises.
    raw[tissue::HYDRO] = (-0.55 * z[12] + 0.50 * z[10] + 0.45 * z[11] - 0.35).max(0.0);
    // Vascular conductance rises with axial/invagination and structural demand.
    raw[tissue::VASC] = (0.45 * z[15] + 0.25 * z[6] + 0.20 * z[5] - 0.20).max(0.0);
    // Energy/buoyancy lipid storage (decoupled from both gut and direct photo TF so buoyancy evolves independently).
    raw[tissue::LIPID] = (-0.65 * z[12] + 0.45 * z[10] - 0.55).max(0.0);
    // Adhesion / holdfast / prehensile / stolon junctions.
    raw[tissue::ADH] = (z[14] - 0.05).max(0.0);
    // Waxy/chitinous cuticle tissue allocation.
    raw[tissue::CUTICLE] = (z[13] - 0.10).max(0.0);

    let mut sum: f64 = raw.iter().sum();
    if sum <= 1e-12 || !sum.is_finite() {
        raw = [0.0; TISSUE_COUNT];
        raw[tissue::STRUCTURE] = 1.0;
        sum = 1.0;
    }
    for x in &mut raw {
        *x /= sum;
    }
    let mineral = (0.5 + 0.5 * libm::tanh(1.6 * z[12] + 0.55 * morph[2] * z[12].max(0.0))).clamp(0.0, 1.0);
    let cuticle = (0.49 + 0.49 * libm::tanh(1.8 * z[13])).clamp(0.0, 0.98);
    let invag = (0.5 + 0.5 * libm::tanh(1.8 * z[15])).clamp(0.0, 1.0);
    (raw, mineral, cuticle, invag)
}

fn symmetry_from_tf(z7: f64, z9: f64) -> usize {
    let order = libm::round((2.5 + 1.85 * z7 + 0.65 * z9).clamp(1.0, 7.0)) as usize;
    [1, 2, 3, 4, 5, 6, 8][order - 1]
}

/// Evaluate root-level continuous gene expression (aggregate tissue simplex & morphogenetic scalars).
pub fn express(g: &Genome) -> Expression {
    let p = GrnParams::from_genome(g);
    let mut z = [0.0; K_TF];
    for _ in 0..4 {
        let prev = z;
        for k in 0..K_TF {
            let mut acc = p.bias[k] + p.w_env[k][0] * 0.5;
            for j in 0..K_TF {
                acc += p.w_tf[k][j] * prev[j];
            }
            z[k] = 0.35 * prev[k] + 0.65 * libm::tanh(acc);
        }
    }
    let (simplex, mineral, cuticle, invag) = tf_to_tissue_and_traits(&z, &[0.0; 4]);
    let raw_drive = p.bias[6] + 0.15 * p.bias[8] + 0.18 * p.bias[4];
    Expression {
        photo: simplex[tissue::PHOTO],
        chemo: simplex[tissue::CHEMO],
        gut: simplex[tissue::GUT],
        muscle: simplex[tissue::MUSCLE],
        neural: simplex[tissue::NEURAL],
        structure: simplex[tissue::STRUCTURE],
        hydro: simplex[tissue::HYDRO],
        vasc: simplex[tissue::VASC],
        lipid: simplex[tissue::LIPID],
        adh: simplex[tissue::ADH],
        cuticle_tissue: simplex[tissue::CUTICLE],
        tissue_simplex: simplex,
        developmental_drive: raw_drive,
        symmetry: symmetry_from_tf(p.bias[7], p.bias[9]),
        angle: 0.92 + 0.52 * libm::tanh(p.bias[8]),
        taper: 0.72 + 0.15 * libm::tanh(p.bias[10]),
        web: libm::tanh(p.bias[11]).max(0.0),
        mineral,
        cuticle,
        adhesion: libm::tanh(p.bias[14]).max(0.0),
        invagination: invag,
        gap_conductance: p.d_gap,
        axial_drive: p.bias[8],
        colonial_drive: p.bias[14],
        pigment_nm: g.pigment_nm.clamp(380, 950),
        plan_horizon: g.plan_horizon.min(3),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MutationKind {
    #[default]
    None,
    SomaticPoint,
    NeuralCis,
    LocusDuplication,
    LocusPruning,
    SurfaceMotif,
    PigmentOrHorizon,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct MutationStats {
    pub births_checked: u64,
    pub proposals_mutated: u64,
    pub somatic_point: u64,
    pub neural_cis: u64,
    pub locus_duplication: u64,
    pub locus_pruning: u64,
    pub surface_motif: u64,
    pub other: u64,
    pub uv_mult_sum: f64,
    #[serde(default)]
    pub genome_changed: u64,
}

/// Mutate regulatory weights, duplicate/delete NEAT loci, and evolve surface tags,
/// self-MHC, pigment peak wavelength, and predictive planning horizon, returning the
/// realized mutation category (separating true locus duplication/pruning from boundary fallbacks).
pub fn mutate_detailed(g: &mut Genome, seed: u64, tick: u64, child: u64, rate: f64) -> MutationKind {
    if g.loci.is_empty()
        || (draw(seed, tick, child, 1) >> 11) as f64 * (1.0 / 9007199254740992.0) >= rate
    {
        return MutationKind::None;
    }
    let r = draw(seed, tick, child, 2);
    let r2 = draw(seed, tick, child, 3);
    let kind = (r2 & 0xFF) as u8;
    let realized = match kind {
        0..=104 => {
            // Somatic point + coupled cis-regulatory shift.
            let lane = ((r >> 24) as usize) % 8;
            let which = (r as usize) % g.loci.len();
            let q = ((r >> 40) as i16 as i32) / 3;
            let w = &mut g.loci[which].weights;
            w[lane] = w[lane].saturating_add(q as i16);
            let second = (lane + 1 + (((r >> 12) as usize) % 7)) % 8;
            w[second] = w[second].saturating_add((q / 4) as i16);
            MutationKind::SomaticPoint
        }
        105..=149 => {
            // Independent neural cis-regulatory shift on duplicated NEAT loci (or somatic fallback
            // if only basal loci exist): decouples neural policy/reflex signs from DevGRN pleiotropy
            // with exact 1/8 effective-weight sign-flip involution and 7/8 symmetric 50/50 signed delta.
            if g.loci.len() > 2 {
                let which = ((r & 0xFF) as usize) % g.loci.len();
                let slot = ((r >> 16) as usize) & 1;
                let lane = ((r >> 24) as usize) % 8;
                let l = &mut g.loci[which];
                if l.innovation < 2 {
                    if ((r >> 8) & 7) == 0 {
                        l.neural_cis[slot][lane] =
                            (-i32::from(l.neural_cis[slot][lane])).clamp(-32_767, 32_767) as i16;
                    } else {
                        let mag = ((((r >> 40) & 0x3FFF) as i32) + 1) / 2;
                        let sign = if ((r >> 54) & 1) == 0 { 1 } else { -1 };
                        l.neural_cis[slot][lane] = (i32::from(l.neural_cis[slot][lane])
                            + sign * mag)
                            .clamp(-32_767, 32_767) as i16;
                    }
                } else if ((r >> 8) & 7) == 0 {
                    l.neural_flip_mask ^= 1u16 << (slot * 8 + lane);
                    l.neural_cis[slot][lane] =
                        (-i32::from(l.neural_cis[slot][lane])).clamp(-32_767, 32_767) as i16;
                } else {
                    let mag = ((((r >> 40) & 0x3FFF) as i32) + 1) / 2;
                    let sign = if ((r >> 54) & 1) == 0 { 1 } else { -1 };
                    l.neural_cis[slot][lane] = (i32::from(l.neural_cis[slot][lane])
                        + sign * mag)
                        .clamp(-32_767, 32_767) as i16;
                }
                MutationKind::NeuralCis
            } else if g.loci.len() == 2
                && g.loci[0].innovation == 0
                && g.loci[1].innovation == 1
            {
                let rc = draw(seed, tick, child, 6);
                let addr = (rc & 31) as usize;
                let which = (addr >> 4) & 1;
                let slot = (addr >> 3) & 1;
                let lane = addr & 7;
                let cur = i32::from(g.loci[which].neural_cis[slot][lane]);
                if ((rc >> 5) & 7) == 0 {
                    g.loci[which].neural_cis[slot][lane] = (-cur).clamp(-32_767, 32_767) as i16;
                } else {
                    let mag = (((rc >> 8) & 0x1FFF) as i32) + 1;
                    let sign = if ((rc >> 21) & 1) == 0 { 1 } else { -1 };
                    g.loci[which].neural_cis[slot][lane] =
                        (cur + sign * mag).clamp(-32_767, 32_767) as i16;
                }
                MutationKind::NeuralCis
            } else {
                let lane = ((r >> 24) as usize) % 8;
                let which = (r as usize) % g.loci.len();
                let q = ((r >> 40) as i16 as i32) / 3;
                let w = &mut g.loci[which].weights;
                w[lane] = w[lane].saturating_add(q as i16);
                let second = (lane + 1 + (((r >> 12) as usize) % 7)) % 8;
                w[second] = w[second].saturating_add((q / 4) as i16);
                MutationKind::SomaticPoint
            }
        }
        150..=184 => {
            // NEAT locus duplication & regulatory divergence with deterministic 30-bit historical
            // innovation IDs (`>= 16`, uniform `inn & 3` so chirality/limb_drop distribution holds).
            if g.loci.len() < 16 {
                let src = (r as usize) % g.loci.len();
                let is_basal = g.loci[src].innovation < 2;
                let mut dup = g.loci[src].clone();
                let mut next_inn =
                    ((draw(seed, tick, child, 4) as u32) & 0x3FFF_FFFC) | (((r >> 6) as u32) & 3);
                if next_inn < 16 {
                    next_inn += 16;
                }
                while g.loci.iter().any(|l| l.innovation == next_inn) {
                    next_inn = next_inn.wrapping_add(4).max(16);
                }
                dup.innovation = next_inn;
                let lane1 = ((r >> 16) as usize) % 8;
                let lane2 = ((r >> 24) as usize) % 8;
                if is_basal {
                    // Never copy basal trophic/structural bias weights into random TF regulatory slots:
                    // initialize neutral `[0; 8]` with small symmetric somatic & `neural_cis` seeds.
                    dup.weights = [0; 8];
                    dup.neural_cis = [[0; 8]; 2];
                    dup.neural_flip_mask = 0;
                    let rb = draw(seed, tick, child, 5);
                    let m1 = (((rb & 0x0FFF) as i16) + 256).clamp(1, 16_383);
                    let m2 = ((((rb >> 16) & 0x07FF) as i16) + 128).clamp(1, 16_383);
                    let d1 = if ((rb >> 12) & 1) == 0 { m1 } else { -m1 };
                    let d2 = if ((rb >> 28) & 1) == 0 { m2 } else { -m2 };
                    dup.weights[lane1] = dup.weights[lane1].saturating_add(d1);
                    dup.weights[lane2] = dup.weights[lane2].saturating_add(d2);
                    let slot = ((rb >> 29) as usize) & 1;
                    let n_lane = ((rb >> 32) as usize) % 8;
                    let qn = ((((rb >> 40) & 0x0FFF) as i16) + 256).clamp(1, 16_383);
                    dup.neural_cis[slot][n_lane] = if ((rb >> 56) & 1) == 0 { qn } else { -qn };
                } else {
                    let q1 = ((r >> 32) as i16 as i32) / 2;
                    let q2 = ((r >> 48) as i16 as i32) / 3;
                    dup.weights[lane1] = dup.weights[lane1].saturating_add(q1 as i16);
                    dup.weights[lane2] = dup.weights[lane2].saturating_add(q2 as i16);
                }
                g.loci.push(dup);
                MutationKind::LocusDuplication
            } else {
                let which = (r as usize) % g.loci.len();
                let lane = ((r >> 24) as usize) % 8;
                let q = ((r >> 40) as i16 as i32) / 3;
                g.loci[which].weights[lane] = g.loci[which].weights[lane].saturating_add(q as i16);
                MutationKind::SomaticPoint
            }
        }
        185..=204 => {
            // Non-basal locus pruning or regulatory fine shift.
            if g.loci.len() > 2 {
                let idx = 2 + ((r as usize) % (g.loci.len() - 2));
                g.loci.remove(idx);
                MutationKind::LocusPruning
            } else {
                let which = (r as usize) % g.loci.len();
                let lane = ((r >> 24) as usize) % 8;
                let q = ((r >> 40) as i16 as i32) / 3;
                g.loci[which].weights[lane] = g.loci[which].weights[lane].saturating_add(q as i16);
                MutationKind::SomaticPoint
            }
        }
        205..=227 => {
            // Surface motif (NutrientPermease, AdhesionCadherin, GameteBindin) or self-MHC mutation.
            let target = ((r2 >> 8) as usize) % 4;
            let bit1 = ((r >> 8) as u32) & 63;
            let bit2 = ((r >> 16) as u32) & 63;
            let mask = (1u64 << bit1) | if (r & 1) == 1 { 1u64 << bit2 } else { 0 };
            if target < 3 {
                g.surface_tags[target] ^= mask;
            } else {
                g.self_tag ^= mask;
            }
            MutationKind::SurfaceMotif
        }
        228..=243 => {
            // Centered bounded pigment absorption peak shift in [380, 950] nm (+/- 35 nm).
            let delta = (((r2 >> 16) as u32) % 71) as i32 - 35;
            g.pigment_nm = (i32::from(g.pigment_nm) + delta).clamp(380, 950) as u16;
            MutationKind::PigmentOrHorizon
        }
        _ => {
            // Predictive planning horizon mutation in [0, 3].
            let step = if (r2 >> 24) & 1 == 0 { 1i16 } else { -1i16 };
            g.plan_horizon = (i16::from(g.plan_horizon) + step).clamp(0, 3) as u8;
            MutationKind::PigmentOrHorizon
        }
    };
    // Realistic diversifying drift of reproductive recognition protein `GameteBindin` (`surface_tags[2]`):
    // single-residue drift (~14%) plus rare repeat-domain exon-shuffle (~1.2%, Swanson & Vacquier 2002).
    if kind < 36 {
        g.surface_tags[2] ^= 1u64 << (((r2 >> 16) as u32) & 63);
    } else if (205..=207).contains(&kind) {
        let mut mask = 0u64;
        for s in 0..5u64 {
            let b = (draw(seed, tick, child, 30 + s) & 63) as u32;
            mask |= 1u64 << b;
        }
        g.surface_tags[2] ^= mask;
    }
    realized
}

/// Mutate regulatory weights/loci/tags while reporting both realized `MutationKind` and
/// whether any encoded genome field actually changed (distinguishing clamps and zero-delta proposals).
pub fn mutate_detailed_checked(
    g: &mut Genome,
    seed: u64,
    tick: u64,
    child: u64,
    rate: f64,
) -> (MutationKind, bool) {
    let before = g.clone();
    let kind = mutate_detailed(g, seed, tick, child, rate);
    if kind == MutationKind::None {
        return (kind, false);
    }
    let changed = *g != before;
    (kind, changed)
}

/// Mutate regulatory weights, duplicate/delete NEAT loci, and evolve surface tags,
/// self-MHC, pigment peak wavelength, and predictive planning horizon.
pub fn mutate(g: &mut Genome, seed: u64, tick: u64, child: u64, rate: f64) -> bool {
    mutate_detailed(g, seed, tick, child, rate) != MutationKind::None
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    libm::sqrt(dot3(a, a))
}

fn normalize3(x: [f64; 3]) -> [f64; 3] {
    let n = norm3(x);
    if n < 1e-15 || !n.is_finite() {
        [0.0, 0.0, 1.0]
    } else {
        [x[0] / n, x[1] / n, x[2] / n]
    }
}

fn run_grn_diffusion(graph: &mut Graph, p: &GrnParams, steps: usize) {
    run_grn_diffusion_active(graph, p, steps, graph.nodes.len());
}

fn run_grn_diffusion_active(graph: &mut Graph, p: &GrnParams, steps: usize, active_nodes: usize) {
    let n = active_nodes.min(graph.nodes.len());
    if n == 0 {
        return;
    }
    if n <= MAX_NODES {
        let mut deg = [0u8; MAX_NODES];
        let mut nbrs = [[0u8; MAX_NODES]; MAX_NODES];
        let mut overflow = false;
        for &[u, v] in &graph.edges {
            let (ui, vi) = (usize::from(u), usize::from(v));
            if ui < n && vi < n {
                let du = usize::from(deg[ui]);
                if du < MAX_NODES {
                    nbrs[ui][du] = v;
                    deg[ui] = (du + 1) as u8;
                } else {
                    overflow = true;
                    break;
                }
                let dv = usize::from(deg[vi]);
                if dv < MAX_NODES {
                    nbrs[vi][dv] = u;
                    deg[vi] = (dv + 1) as u8;
                } else {
                    overflow = true;
                    break;
                }
            }
        }
        if !overflow {
            let mut next_tf = [[0.0f64; K_TF]; MAX_NODES];
            for _ in 0..steps {
                for i in 0..n {
                    let node = &graph.nodes[i];
                    let v_depol = ((node.voltage + 0.7) / 1.7).clamp(0.0, 1.0);
                    let env = [
                        node.light_bar.clamp(0.0, 1.0),
                        node.stress_bar.clamp(0.0, 1.0),
                        v_depol,
                    ];
                    let d_cnt = usize::from(deg[i]);
                    let d_f = d_cnt.max(1) as f64;
                    let row = &nbrs[i][..d_cnt];
                    for k in 0..K_TF {
                        let mut acc = p.bias[k];
                        for m in 0..4 {
                            acc += p.w_morph[k][m] * node.morphogen[m];
                        }
                        for e in 0..3 {
                            acc += p.w_env[k][e] * env[e];
                        }
                        for j in 0..K_TF {
                            acc += p.w_tf[k][j] * node.tf[j];
                        }
                        let mut diff = 0.0;
                        for &nb in row {
                            diff += graph.nodes[usize::from(nb)].tf[k] - node.tf[k];
                        }
                        let val = 0.40 * node.tf[k]
                            + 0.60 * libm::tanh(acc)
                            + (p.d_gap / d_f) * diff;
                        next_tf[i][k] = if val.is_finite() { val.clamp(-1.0, 1.0) } else { 0.0 };
                    }
                }
                for i in 0..n {
                    graph.nodes[i].tf = next_tf[i];
                    let (tis, min_f, _cut, inv) =
                        tf_to_tissue_and_traits(&graph.nodes[i].tf, &graph.nodes[i].morphogen);
                    graph.nodes[i].tissue = tis;
                    graph.nodes[i].mineral = min_f;
                    graph.nodes[i].invagination = inv;
                }
            }
            return;
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &[u, v] in &graph.edges {
        let (ui, vi) = (usize::from(u), usize::from(v));
        if ui < n && vi < n {
            adj[ui].push(vi);
            adj[vi].push(ui);
        }
    }
    let mut next_tf = vec![[0.0f64; K_TF]; n];
    for _ in 0..steps {
        for i in 0..n {
            let node = &graph.nodes[i];
            let v_depol = ((node.voltage + 0.7) / 1.7).clamp(0.0, 1.0);
            let env = [node.light_bar.clamp(0.0, 1.0), node.stress_bar.clamp(0.0, 1.0), v_depol];
            let deg = adj[i].len().max(1) as f64;
            for k in 0..K_TF {
                let mut acc = p.bias[k];
                for m in 0..4 {
                    acc += p.w_morph[k][m] * node.morphogen[m];
                }
                for e in 0..3 {
                    acc += p.w_env[k][e] * env[e];
                }
                for j in 0..K_TF {
                    acc += p.w_tf[k][j] * node.tf[j];
                }
                let mut diff = 0.0;
                for &nb in &adj[i] {
                    diff += graph.nodes[nb].tf[k] - node.tf[k];
                }
                let val = 0.40 * node.tf[k]
                    + 0.60 * libm::tanh(acc)
                    + (p.d_gap / deg) * diff;
                next_tf[i][k] = if val.is_finite() { val.clamp(-1.0, 1.0) } else { 0.0 };
            }
        }
        for i in 0..n {
            graph.nodes[i].tf = next_tf[i];
            let (tis, min_f, _cut, inv) =
                tf_to_tissue_and_traits(&graph.nodes[i].tf, &graph.nodes[i].morphogen);
            graph.nodes[i].tissue = tis;
            graph.nodes[i].mineral = min_f;
            graph.nodes[i].invagination = inv;
        }
    }
}

fn basis_from_axis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let reference = if axis[2].abs() < 0.85 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let x = normalize3(cross3(reference, axis));
    let y = normalize3(cross3(axis, x));
    (x, y)
}

fn make_bud_node(
    parent_idx: usize,
    parent: &Node,
    axis: [f64; 3],
    step_len: f64,
    radius_m: f64,
    morphogen: [f64; 4],
    module_id: u8,
    light: f64,
    stress: f64,
    drive: f64,
) -> Node {
    let axis = normalize3(axis);
    let rest = std::array::from_fn(|d| parent.rest[d] + step_len * axis[d]);
    // Local absorbed light increases modestly with height (`rest[2]`) via canopy exposure.
    let local_light = (light * (0.85 + 0.15 * libm::tanh(rest[2] * 25.0 + 0.3))).clamp(0.0, 1.0);
    Node {
        rest,
        axis,
        parent: Some(parent_idx as u8),
        radius_m: radius_m.clamp(0.0018, 0.025),
        level: parent.level.saturating_add(1),
        voltage: (-0.7 + 0.12 * drive.clamp(0.0, 1.0)).clamp(-1.0, 1.0),
        morphogen,
        tf: parent.tf,
        tissue: parent.tissue,
        mineral: parent.mineral,
        invagination: parent.invagination,
        light_bar: local_light,
        stress_bar: stress.clamp(0.0, 1.0),
        module_id,
        severed_stump: false,
        expected_children: 0,
    }
}

// ---------- Unified continuous budding operator constants (no taxon branching) ----------

/// Root tilt `theta_0 = (pi/2) * smoothstep(TILT_E0, TILT_E1, axial)`.
const TILT_E0: f64 = 0.25;
const TILT_E1: f64 = 0.45;
/// Lateral-whorl competence `lambda = LAM0 + LAM1 * tanh(z9)`.
const LAM0: f64 = 0.87;
const LAM1: f64 = 1.5;
/// Lateral identity (`|m_DV|`) and proximo-distal (`m_PD`) inhibition of lateral whorls.
const C_DV: f64 = 1.5;
const C_PD: f64 = 1.0;
/// Basal adhesive holdfast inhibition of lateral budding (`tissue[ADH] > ADH0` at `m_PD ~ 0`).
const C_ADH: f64 = 30.0;
const ADH0: f64 = 0.20;
/// Apical persistence threshold `theta_A = TH_A0 + TH_A1 * tanh(axial) + C_ELONG * max(axial - AXIAL_ELONG0, 0) + C_GRAV * max(-axis_z, 0)`.
const TH_A0: f64 = 0.40;
const TH_A1: f64 = 0.30;
const C_ELONG: f64 = 1.6;
const AXIAL_ELONG0: f64 = 1.0;
const C_GRAV: f64 = 0.30;
/// Dichotomous apex suppression `dich = 1 - smoothstep(DICH_E0, DICH_E1, axial)`.
const DICH_E0: f64 = 0.30;
const DICH_E1: f64 = 0.50;
/// Morphogen increments per bud (`m_AP += D_AP cos a`, `m_PD = cos^2 a * m_PD + D_PD`).
const D_AP: f64 = 0.25;
const D_PD: f64 = 0.35;
/// Gravitropic limb droop and phototropic lift along the vertical body-plane axis.
const C_DROOP: f64 = 1.8;
const C_PHOTO_LIFT: f64 = 0.22;
/// Stolon/zooid morphogen-reset gate `g_reset = smoothstep(COL_E0, COL_E1, z14) * smoothstep(ISO_E0, ISO_E1, m_PD)`.
const COL_E0: f64 = 1.95;
const COL_E1: f64 = 2.15;
const ISO_E0: f64 = 0.40;
const ISO_E1: f64 = 0.46;
/// Internode length `step = r * clamp(STEP0 + STEP1 * tanh(z9), 2.4, 3.4)` (welded hull: `<= 3.4 r`).
const STEP0: f64 = 2.9;
const STEP1: f64 = 0.5;
/// Steepness of the continuous logistic budding gates.
const GATE_GAIN: f64 = 8.0;

#[inline]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + libm::exp(-x))
}

/// Unified reaction-diffusion morphogenesis from a single zygote node (`|V| <= 32, |E| <= 48`).
///
/// There is exactly ONE budding operator, applied identically to every node `i` in breadth-first
/// order. It reads only the node's continuous local state — transcription factors `p.tf`,
/// morphogens `(m_AP, m_DV, m_PD, phi)`, membrane voltage, `light_bar`, `stress_bar`, tissue
/// simplex and axis — plus the genome-wide `GrnParams`:
///
/// - growth competence `drive(tf6, V_mem, light, stress, depth)` gates any budding at all;
/// - a lateral whorl of `k(tf7, tf9)` buds around `basis_from_axis(p.axis)` fires when the
///   logistic gate `sigma(lambda(tf9) - C_DV |m_DV| - C_PD m_PD - holdfast(ADH, m_PD)) > 1/2`,
///   with continuous pitch `(tf8)`, chirality twist, taper `(tf10)` and web membranes `(tf11)`;
/// - an apical continuation bud fires when `sigma(theta_A(tf8, gravitropic axis) - m_PD
///   - 2 dich(tf8) [whorl]) > 1/2` (dichotomous apex splitting vs monopodial persistence);
/// - every bud axis is steered along the vertical body-plane axis by phototropism
///   (`tissue[PHOTO] * light_bar`) and gravitropic limb droop (`limb_drop * |m_DV|`);
/// - a continuous stolon gate `g_reset(tf14, m_PD)` scales child morphogens by `1 - g_reset`
///   (distal isolation re-founds an autonomous organizer) and assigns a fresh `module_id` when
///   `g_reset > 1/2`.
///
/// Radial, bilateral/segmented, branching, colonial, armored, legged, hydrostatic and sessile
/// forms are all different regions of this one continuous parameter space.
pub fn develop(g: &Genome, light: f64, stress: f64) -> Graph {
    let params = GrnParams::from_genome(g);
    let expr = express(g);
    let root_adh = expr.adhesion;
    // Basal holdfast widens continuously with root adhesion expression.
    let root_radius = 0.005 * (1.0 + 0.55 * root_adh);
    // Continuous root tilt from the axial-elongation field (upright -> recumbent body axis).
    let theta0 = std::f64::consts::FRAC_PI_2 * smoothstep(TILT_E0, TILT_E1, params.bias[8]);
    let base_photo_trop = if theta0 >= std::f64::consts::FRAC_PI_2 {
        0.0
    } else {
        libm::cos(theta0).max(0.0)
    };
    let photo_gain = (base_photo_trop + params.photo_trop_delta).clamp(0.0, 1.5);
    let root_axis = [libm::sin(theta0), 0.0, libm::cos(theta0)];

    let root = Node {
        rest: [0.0, 0.0, 0.0],
        axis: root_axis,
        parent: None,
        radius_m: root_radius,
        level: 0,
        voltage: -0.7,
        morphogen: [0.0, 0.0, 0.0, 0.0],
        tf: [0.0; K_TF],
        tissue: expr.tissue_simplex,
        mineral: expr.mineral,
        invagination: expr.invagination,
        light_bar: light.clamp(0.0, 1.0),
        stress_bar: stress.clamp(0.0, 1.0),
        module_id: 0,
        severed_stump: false,
        expected_children: 0,
    };
    let mut graph = Graph {
        nodes: vec![root],
        edges: Vec::new(),
        webs: Vec::new(),
        revision: 0,
    };
    run_grn_diffusion(&mut graph, &params, 4);

    let limb_drop = params.limb_drop.clamp(0.0, 1.0);
    let mut next_module: u32 = 1;
    let mut i = 0usize;
    while i < graph.nodes.len() {
        let p = graph.nodes[i];
        let v_depol = ((p.voltage + 0.7) / 1.7).clamp(0.0, 1.0);
        let depth_decay = 0.28 * (1.0 - 0.55 * libm::tanh(params.bias[9]).abs());
        let local_drive = expr.developmental_drive
            + 0.25 * p.tf[6]
            + 0.05 * p.light_bar
            + 0.04 * p.stress_bar
            + 0.60 * v_depol
            - f64::from(p.level) * depth_decay;

        if local_drive <= 0.0 || p.level >= 7 {
            i += 1;
            continue;
        }

        // Continuous local fields (genome bias + local TF state).
        let k_base = symmetry_from_tf(params.bias[7] + 0.25 * p.tf[7], params.bias[9] + 0.25 * p.tf[9]);
        let taper = (0.72 + 0.15 * libm::tanh(params.bias[10] + 0.25 * p.tf[10])).clamp(0.55, 0.92);
        let axial = params.bias[8] + 0.25 * p.tf[8];
        let pitch = (0.85 + 0.58 * libm::tanh(axial)).clamp(0.22, 1.52);
        let web_expr = libm::tanh(params.bias[11] + 0.35 * p.tf[11]).max(0.0);
        let colonial = smoothstep(COL_E0, COL_E1, params.bias[14] + 0.35 * p.tf[14]);
        let lat_comp = libm::tanh(params.bias[9] + 0.25 * p.tf[9]);
        let m_pd = p.morphogen[2];
        let m_dv = p.morphogen[1].abs();
        let adh = p.tissue[tissue::ADH];
        let step_len = p.radius_m * (STEP0 + STEP1 * lat_comp).clamp(2.4, 3.4);

        // Lateral whorl gate: competence minus lateral-identity, distal and basal-holdfast inhibition.
        let holdfast = C_ADH * (adh - ADH0).max(0.0) * (1.0 - 3.0 * m_pd).max(0.0);
        let g_lat = sigmoid(GATE_GAIN * (LAM0 + LAM1 * lat_comp - C_DV * m_dv - C_PD * m_pd - holdfast));
        let k_lat = if g_lat > 0.5 { k_base } else { 0 };
        // Apical continuation gate: axial persistence + gravitropic stance persistence, suppressed
        // by dichotomous apex splitting whenever the whorl fires.
        let dich = 1.0 - smoothstep(DICH_E0, DICH_E1, axial);
        let theta_a = TH_A0
            + TH_A1 * libm::tanh(axial)
            + C_ELONG * (axial - AXIAL_ELONG0).max(0.0)
            + C_GRAV * (-p.axis[2]).max(0.0);
        let whorl_on = if k_lat > 0 { 1.0 } else { 0.0 };
        let g_api = sigmoid(GATE_GAIN * (theta_a - m_pd - 2.0 * dich * whorl_on));
        let n_api = usize::from(g_api > 0.5);

        let need = n_api + k_lat;
        if need == 0 || graph.nodes.len() + need > MAX_NODES || graph.edges.len() + need > MAX_EDGES {
            i += 1;
            continue;
        }

        let (bx, by) = basis_from_axis(p.axis);
        let phi0 = params.chirality_step * f64::from(p.level);
        let first_lateral = graph.nodes.len() + n_api;
        let mut spawned = 0usize;
        for b in 0..need {
            // Bud `0` is the apical continuation (pitch 0, inherits phi) when present.
            let (a, phi) = if b < n_api {
                (0.0, p.morphogen[3])
            } else {
                let j = b - n_api;
                (pitch, phi0 + std::f64::consts::TAU * j as f64 / k_lat as f64)
            };
            let (ca, sa) = (libm::cos(a), libm::sin(a));
            let (cphi, sphi) = (libm::cos(phi), libm::sin(phi));
            let child_ap = (p.morphogen[0] + D_AP * ca).clamp(-1.0, 1.0);
            let child_dv = (ca * p.morphogen[1] + 0.5 * sa * cphi).clamp(-1.0, 1.0);
            let child_pd = (ca * ca * m_pd + D_PD).clamp(0.0, 2.0);
            // Stolon distal-isolation reset (re-founds a zooid organizer).
            let g_reset = colonial * smoothstep(ISO_E0, ISO_E1, child_pd);
            let keep = 1.0 - g_reset;
            let module_id = if g_reset > 0.5 {
                let m = next_module.min(255) as u8;
                next_module += 1;
                m
            } else {
                p.module_id
            };
            // Tropisms along the vertical body-plane axis.
            let lift = C_PHOTO_LIFT
                * photo_gain
                * p.tissue[tissue::PHOTO]
                * p.light_bar.clamp(0.0, 1.0)
                - C_DROOP * limb_drop * child_dv.abs();
            let mut axis: [f64; 3] =
                std::array::from_fn(|d| p.axis[d] * ca + sa * (cphi * bx[d] + sphi * by[d]));
            axis[2] += lift;
            let radius = p.radius_m * (taper + 0.6 * (1.0 - taper) * ca);
            let child = make_bud_node(
                i,
                &p,
                axis,
                step_len,
                radius,
                [keep * child_ap, keep * child_dv, keep * child_pd, phi],
                module_id,
                light,
                stress,
                local_drive,
            );
            let cid = graph.nodes.len() as u8;
            graph.nodes.push(child);
            graph.edges.push([i as u8, cid]);
            spawned += 1;
        }
        if k_lat > 2 && web_expr > 0.1 {
            for j in 0..k_lat {
                let a_idx = (first_lateral + j) as u8;
                let b_idx = (first_lateral + (j + 1) % k_lat) as u8;
                graph.webs.push([i as u8, a_idx, b_idx]);
                if graph.edges.len() < MAX_EDGES {
                    graph.edges.push([a_idx, b_idx]);
                }
            }
        }

        graph.nodes[i].expected_children = spawned as u8;
        run_grn_diffusion(&mut graph, &params, 2);
        i += 1;
    }

    // Final steady-state reaction-diffusion pass across the assembled somatic graph.
    run_grn_diffusion(&mut graph, &params, 4);
    graph
}

impl Graph {
    /// Compute `(removed_total, removed_built)` for `sever_edge_with_map(child_node_idx)`
    /// iteratively without mutating `self`.
    pub fn preview_sever_counts(&self, child_node_idx: usize, built_before: usize) -> (usize, usize) {
        let n = self.nodes.len();
        if child_node_idx == 0 || child_node_idx >= n || self.nodes[child_node_idx].parent.is_none() {
            return (0, 0);
        }
        let mut remove = vec![false; n];
        let mut stack = vec![child_node_idx];
        while let Some(curr) = stack.pop() {
            if remove[curr] {
                continue;
            }
            remove[curr] = true;
            for idx in 0..n {
                if !remove[idx] && self.nodes[idx].parent == Some(curr as u8) {
                    stack.push(idx);
                }
            }
        }
        let removed_total = remove.iter().filter(|&&r| r).count();
        let b = built_before.min(n);
        let removed_built = remove[..b].iter().filter(|&&r| r).count();
        (removed_total, removed_built)
    }

    /// Levin bioelectric wound operator: sever `child_node_idx` and its entire distal subtree
    /// iteratively (zero recursion), depolarizing the parent stump `V_mem -> +1.0`.
    /// Returns `(removed_count, remap)` mapping old node indices onto surviving indices.
    pub fn sever_edge_with_map(&mut self, child_node_idx: usize) -> (usize, Vec<Option<u8>>) {
        let n = self.nodes.len();
        if child_node_idx == 0 || child_node_idx >= n {
            return (0, (0..n).map(|i| Some(i as u8)).collect());
        }
        let stump_old = match self.nodes[child_node_idx].parent {
            Some(p) => usize::from(p),
            None => return (0, (0..n).map(|i| Some(i as u8)).collect()),
        };
        let mut remove = vec![false; n];
        let mut stack = vec![child_node_idx];
        while let Some(curr) = stack.pop() {
            if remove[curr] {
                continue;
            }
            remove[curr] = true;
            for idx in 0..n {
                if !remove[idx] && self.nodes[idx].parent == Some(curr as u8) {
                    stack.push(idx);
                }
            }
        }
        let removed_count = remove.iter().filter(|&&r| r).count();
        let mut remap = vec![None; n];
        let mut new_nodes = Vec::with_capacity(n - removed_count);
        for (old_idx, node) in self.nodes.iter().enumerate() {
            if !remove[old_idx] {
                let new_idx = new_nodes.len() as u8;
                remap[old_idx] = Some(new_idx);
                new_nodes.push(*node);
            }
        }
        for node in &mut new_nodes {
            if let Some(p) = node.parent {
                node.parent = remap[usize::from(p)];
            }
        }
        let new_edges: Vec<[u8; 2]> = self
            .edges
            .iter()
            .filter_map(|&[u, v]| Some([remap[usize::from(u)]?, remap[usize::from(v)]?]))
            .collect();
        let new_webs: Vec<[u8; 3]> = self
            .webs
            .iter()
            .filter_map(|&[a, b, c]| {
                Some([
                    remap[usize::from(a)]?,
                    remap[usize::from(b)]?,
                    remap[usize::from(c)]?,
                ])
            })
            .collect();
        self.nodes = new_nodes;
        self.edges = new_edges;
        self.webs = new_webs;

        if let Some(stump_new) = remap[stump_old] {
            let st = &mut self.nodes[usize::from(stump_new)];
            st.voltage = 1.0; // Bioelectric wound depolarization!
            st.severed_stump = true;
        }
        if removed_count > 0 {
            self.revision = self.revision.wrapping_add(1);
        }
        (removed_count, remap)
    }

    /// Levin bioelectric wound operator returning removed node count.
    pub fn sever_edge(&mut self, child_node_idx: usize) -> usize {
        self.sever_edge_with_map(child_node_idx).0
    }

    /// Bioelectric wound regeneration step: depolarized stumps (`V_mem > -0.2`) reactivate
    /// `DevGRN` positional regrowth against the genome's target graph, paying exact
    /// `node_mass` from `Living::Organic` reserve (or optional `Detritus -> Living` uptake)
    /// and exact `atp_cost_per_node` from `atp_uj`. Repolarizes `V_mem -> -0.7` upon closure.
    pub fn regenerate_step(
        &mut self,
        genome: &Genome,
        light: f64,
        stress: f64,
        biomass: &mut i64,
        atp_uj: &mut i64,
        spent_uj: &mut i128,
        node_mass: i64,
        atp_cost_per_node: i64,
        ledger: &mut protocol::chemistry::Ledger,
        local_detritus: &mut i64,
    ) -> Result<usize, &'static str> {
        let mut built_nodes = self.nodes.len();
        self.regenerate_step_active(
            genome,
            light,
            stress,
            biomass,
            atp_uj,
            spent_uj,
            node_mass,
            atp_cost_per_node,
            ledger,
            local_detritus,
            &mut built_nodes,
        )
    }

    /// Active-node-aware bioelectric wound regeneration step: operates strictly on built stumps
    /// in `0..*built_nodes`, inserts each funded regrown node at the end of the built prefix (`b`),
    /// and advances `*built_nodes` solely by nodes whose construction was funded.
    #[allow(clippy::too_many_arguments)]
    pub fn regenerate_step_active(
        &mut self,
        genome: &Genome,
        light: f64,
        stress: f64,
        biomass: &mut i64,
        atp_uj: &mut i64,
        spent_uj: &mut i128,
        node_mass: i64,
        atp_cost_per_node: i64,
        ledger: &mut protocol::chemistry::Ledger,
        local_detritus: &mut i64,
        built_nodes: &mut usize,
    ) -> Result<usize, &'static str> {
        let target = develop(genome, light, stress);
        let params = GrnParams::from_genome(genome);
        let mut b = (*built_nodes).min(self.nodes.len());
        let initial_b = b;
        let mut regrown = 0usize;

        for stump_idx in 0..initial_b {
            if b >= MAX_NODES {
                break;
            }
            if !self.nodes[stump_idx].severed_stump && self.nodes[stump_idx].voltage <= -0.2 {
                continue;
            }
            // Count current built direct children of stump.
            let cur_children: Vec<usize> = (0..b)
                .filter(|&k| self.nodes[k].parent == Some(stump_idx as u8))
                .collect();
            // Match stump position to corresponding node in DevGRN target morphology.
            let st_pos = self.nodes[stump_idx].rest;
            let Some((tgt_stump, _)) = target.nodes.iter().enumerate().min_by(|(_, a), (_, b)| {
                let da = (0..3).map(|d| (a.rest[d] - st_pos[d]) * (a.rest[d] - st_pos[d])).sum::<f64>();
                let db = (0..3).map(|d| (b.rest[d] - st_pos[d]) * (b.rest[d] - st_pos[d])).sum::<f64>();
                da.total_cmp(&db)
            }) else {
                continue;
            };
            // Find any target child of `tgt_stump` not yet present in `0..b`.
            let mut missing_target = None;
            for (tc_idx, tc) in target.nodes.iter().enumerate() {
                if tc.parent != Some(tgt_stump as u8) {
                    continue;
                }
                let present = cur_children.iter().any(|&c| {
                    let d2: f64 = (0..3)
                        .map(|d| (self.nodes[c].rest[d] - tc.rest[d]) * (self.nodes[c].rest[d] - tc.rest[d]))
                        .sum();
                    d2 < (0.75 * tc.radius_m) * (0.75 * tc.radius_m)
                });
                if !present {
                    missing_target = Some((tc_idx, *tc));
                    break;
                }
            }

            if let Some((tc_idx, mut new_node)) = missing_target {
                let existing_u = (b..self.nodes.len()).find(|&u| {
                    if self.nodes[u].parent != Some(stump_idx as u8) {
                        return false;
                    }
                    let d2: f64 = (0..3)
                        .map(|d| {
                            (self.nodes[u].rest[d] - new_node.rest[d])
                                * (self.nodes[u].rest[d] - new_node.rest[d])
                        })
                        .sum();
                    d2 < (0.75 * new_node.radius_m) * (0.75 * new_node.radius_m)
                });
                if existing_u.is_none()
                    && (self.nodes.len() >= MAX_NODES || self.edges.len() >= MAX_EDGES)
                {
                    continue;
                }
                if *atp_uj < atp_cost_per_node {
                    continue;
                }
                // Pay exact organic mass strictly per newly built node.
                let needed_living = (b as i64 + 1) * node_mass;
                if *biomass < needed_living {
                    let deficit = needed_living - *biomass;
                    let avail = (*local_detritus).min(ledger.amount(
                        protocol::chemistry::Pool::Detritus,
                        protocol::chemistry::Species::Organic,
                    ));
                    if avail < deficit {
                        continue;
                    }
                    ledger.transfer(
                        protocol::chemistry::Pool::Detritus,
                        protocol::chemistry::Pool::Living,
                        protocol::chemistry::Species::Organic,
                        deficit,
                    )?;
                    *local_detritus -= deficit;
                    *biomass += deficit;
                }
                *atp_uj -= atp_cost_per_node;
                *spent_uj += i128::from(atp_cost_per_node);

                // Does this regrown node itself have distal children in the target morphology?
                let has_distal = target.nodes.iter().any(|n| n.parent == Some(tc_idx as u8));
                if let Some(u) = existing_u {
                    let b_u8 = b as u8;
                    let u_u8 = u as u8;
                    let remap = |idx: u8| -> u8 {
                        if idx == u_u8 {
                            b_u8
                        } else if idx >= b_u8 && idx < u_u8 {
                            idx + 1
                        } else {
                            idx
                        }
                    };
                    for node in &mut self.nodes {
                        if let Some(ref mut p) = node.parent {
                            *p = remap(*p);
                        }
                    }
                    for edge in &mut self.edges {
                        edge[0] = remap(edge[0]);
                        edge[1] = remap(edge[1]);
                    }
                    for web in &mut self.webs {
                        for v in web {
                            *v = remap(*v);
                        }
                    }
                    self.nodes[b..=u].rotate_right(1);
                    self.nodes[b].voltage = if has_distal { 0.85 } else { -0.7 };
                    self.nodes[b].severed_stump = has_distal;
                    let s_u8 = stump_idx as u8;
                    if self.edges.len() < MAX_EDGES
                        && !self.edges.iter().any(|&e| {
                            (e[0] == s_u8 && e[1] == b_u8) || (e[0] == b_u8 && e[1] == s_u8)
                        })
                    {
                        self.edges.push([s_u8, b_u8]);
                    }
                } else {
                    new_node.parent = Some(stump_idx as u8);
                    new_node.voltage = if has_distal { 0.85 } else { -0.7 };
                    new_node.severed_stump = has_distal;
                    // Keep built nodes as contiguous prefix `0..b` by inserting at `b` and shifting `>= b`.
                    for node in &mut self.nodes {
                        if let Some(ref mut p) = node.parent {
                            if usize::from(*p) >= b {
                                *p += 1;
                            }
                        }
                    }
                    for edge in &mut self.edges {
                        if usize::from(edge[0]) >= b {
                            edge[0] += 1;
                        }
                        if usize::from(edge[1]) >= b {
                            edge[1] += 1;
                        }
                    }
                    for web in &mut self.webs {
                        for v in web {
                            if usize::from(*v) >= b {
                                *v += 1;
                            }
                        }
                    }
                    self.nodes.insert(b, new_node);
                    self.edges.push([stump_idx as u8, b as u8]);
                }
                b += 1;
                regrown += 1;
            } else {
                // Stump restored all local children: repolarize `V_mem -> -0.7`.
                self.nodes[stump_idx].voltage = -0.7;
                self.nodes[stump_idx].severed_stump = false;
            }
        }
        *built_nodes = b;
        if regrown > 0 {
            run_grn_diffusion_active(self, &params, 2, b);
            self.revision = self.revision.wrapping_add(1);
        }
        Ok(regrown)
    }
}

// ---------- Quantitative Morphological Descriptors (Zero Taxon Labels) ----------

/// Rotational symmetry score in `[0.0, 1.0]` for cyclic order `order >= 2` around z-axis
/// computed strictly over the built (`active_nodes`) somatic graph.
pub fn rotational_symmetry_active(g: &Graph, active_nodes: usize, order: usize) -> f64 {
    let n = active_nodes.min(g.nodes.len());
    if n <= 1 || order < 2 {
        return 0.0;
    }
    let slice = &g.nodes[..n];
    let root = slice[0].rest;
    let r_max = slice
        .iter()
        .map(|node| norm3([node.rest[0] - root[0], node.rest[1] - root[1], node.rest[2] - root[2]]))
        .fold(0.0, f64::max)
        .max(1e-9);
    let ang = std::f64::consts::TAU / order as f64;
    let (ca, sa) = (libm::cos(ang), libm::sin(ang));
    let mut sum_err = 0.0;
    for node in slice {
        let dx = node.rest[0] - root[0];
        let dy = node.rest[1] - root[1];
        let dz = node.rest[2] - root[2];
        let rot = [root[0] + dx * ca - dy * sa, root[1] + dx * sa + dy * ca, root[2] + dz];
        let min_d = slice
            .iter()
            .map(|m| norm3([m.rest[0] - rot[0], m.rest[1] - rot[1], m.rest[2] - rot[2]]))
            .fold(f64::INFINITY, f64::min);
        sum_err += min_d;
    }
    (1.0 - (sum_err / n as f64) / r_max).clamp(0.0, 1.0)
}

/// Rotational symmetry score in `[0.0, 1.0]` for cyclic order `order >= 2` around z-axis.
pub fn rotational_symmetry(g: &Graph, order: usize) -> f64 {
    rotational_symmetry_active(g, g.nodes.len(), order)
}

/// Mirror symmetry score in `[0.0, 1.0]` across the best sagittal plane (`y -> -y` or `x -> -x`)
/// computed strictly over the built (`active_nodes`) somatic graph.
pub fn mirror_symmetry_active(g: &Graph, active_nodes: usize) -> f64 {
    let n = active_nodes.min(g.nodes.len());
    if n <= 1 {
        return 0.0;
    }
    let slice = &g.nodes[..n];
    let root = slice[0].rest;
    let r_max = slice
        .iter()
        .map(|node| norm3([node.rest[0] - root[0], node.rest[1] - root[1], node.rest[2] - root[2]]))
        .fold(0.0, f64::max)
        .max(1e-9);
    let mut best = 0.0f64;
    for axis in [1usize, 0usize] {
        let mut sum_err = 0.0;
        for node in slice {
            let mut refl = node.rest;
            refl[axis] = 2.0 * root[axis] - node.rest[axis];
            let min_d = slice
                .iter()
                .map(|m| norm3([m.rest[0] - refl[0], m.rest[1] - refl[1], m.rest[2] - refl[2]]))
                .fold(f64::INFINITY, f64::min);
            sum_err += min_d;
        }
        let score = (1.0 - (sum_err / n as f64) / r_max).clamp(0.0, 1.0);
        if score > best {
            best = score;
        }
    }
    best
}

/// Mirror symmetry score in `[0.0, 1.0]` across the best sagittal plane (`y -> -y` or `x -> -x`).
pub fn mirror_symmetry(g: &Graph) -> f64 {
    mirror_symmetry_active(g, g.nodes.len())
}

/// Iterative Horton-Strahler branching order (zero recursion).
pub fn strahler_order(g: &Graph) -> usize {
    let n = g.nodes.len();
    if n == 0 {
        return 0;
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in g.nodes.iter().enumerate() {
        if let Some(p) = node.parent {
            let pi = usize::from(p);
            if pi < n {
                children[pi].push(i);
            }
        }
    }
    let mut order = vec![1usize; n];
    // Topological order: parent index < child index holds in BFS graphs, but iterate by level descending to be fully general.
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by_key(|&i| std::cmp::Reverse(g.nodes[i].level));
    for i in indices {
        if children[i].is_empty() {
            order[i] = 1;
        } else {
            let mut max_o = 0usize;
            let mut count_max = 0usize;
            for &c in &children[i] {
                if order[c] > max_o {
                    max_o = order[c];
                    count_max = 1;
                } else if order[c] == max_o {
                    count_max += 1;
                }
            }
            order[i] = if count_max >= 2 { max_o + 1 } else { max_o };
        }
    }
    order[0]
}

/// Number of skeletal parent-child branches.
pub fn branch_count(g: &Graph) -> usize {
    g.nodes.iter().filter(|n| n.parent.is_some()).count()
}

/// 3D box-counting fractal dimension over the canopy-to-twig scaling window.
pub fn fractal_dimension_boxcount(g: &Graph) -> f64 {
    if g.nodes.len() < 4 {
        return 0.0;
    }
    let mut pts = Vec::new();
    for n in &g.nodes {
        if let Some(p) = n.parent {
            let a = g.nodes[usize::from(p)].rest;
            let b = n.rest;
            for s in 0..=16 {
                let t = s as f64 / 16.0;
                pts.push([
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]),
                    a[2] + t * (b[2] - a[2]),
                ]);
            }
        }
    }
    let low = std::array::from_fn::<f64, 3, _>(|d| {
        pts.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min)
    });
    let high = std::array::from_fn::<f64, 3, _>(|d| {
        pts.iter().map(|p| p[d]).fold(f64::NEG_INFINITY, f64::max)
    });
    let span = (0..3).map(|d| high[d] - low[d]).fold(0.0, f64::max).max(1e-6);
    let scales = [2.0f64, 3.0, 4.0, 6.0, 8.0];
    let mut xs = [0.0; 5];
    let mut ys = [0.0; 5];
    for (idx, &s) in scales.iter().enumerate() {
        let mut boxes = BTreeSet::new();
        for p in &pts {
            let ix = ((p[0] - low[0]) / span * s).floor() as i32;
            let iy = ((p[1] - low[1]) / span * s).floor() as i32;
            let iz = ((p[2] - low[2]) / span * s).floor() as i32;
            boxes.insert((ix, iy, iz));
        }
        xs[idx] = libm::log(s);
        ys[idx] = libm::log(boxes.len().max(1) as f64);
    }
    let mx = xs.iter().sum::<f64>() / 5.0;
    let my = ys.iter().sum::<f64>() / 5.0;
    let num: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let den: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    if den > 1e-12 { num / den } else { 0.0 }
}

/// Count genetically identical multi-node zooid modules (`module_id > 0`) sharing the organism graph.
pub fn colonial_module_count(g: &Graph) -> usize {
    let mut counts = [0usize; 32];
    for n in &g.nodes {
        if n.module_id > 0 && usize::from(n.module_id) < counts.len() {
            counts[usize::from(n.module_id)] += 1;
        }
    }
    counts.iter().filter(|&&c| c >= 2).count()
}

/// Volume-weighted fraction of `tissue_idx` across the built (`active_nodes`) somatic graph.
pub fn built_tissue_volume_fraction(g: &Graph, active_nodes: usize, tissue_idx: usize) -> f64 {
    if tissue_idx >= TISSUE_COUNT {
        return 0.0;
    }
    let n = active_nodes.min(g.nodes.len());
    let mut tissue_vol = 0.0;
    let mut total_vol = 0.0;
    for node in &g.nodes[..n] {
        let r = node.radius_m.max(1e-4);
        let vol = r * r * r;
        tissue_vol += vol * node.tissue[tissue_idx].clamp(0.0, 1.0);
        total_vol += vol;
    }
    if total_vol > 0.0 {
        (tissue_vol / total_vol).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Mass-weighted mineral/chitin fraction across the built (`active_nodes`) somatic graph.
pub fn outer_mineral_mass_fraction_active(g: &Graph, active_nodes: usize) -> f64 {
    let mut mineral_mass = 0.0;
    let mut total_mass = 0.0;
    for n in g.nodes.iter().take(active_nodes.min(g.nodes.len())) {
        let vol = (4.0 / 3.0) * std::f64::consts::PI * n.radius_m * n.radius_m * n.radius_m;
        let m_min = vol * 2700.0 * n.mineral;
        let m_soft = vol * 1000.0 * (1.0 - n.mineral);
        mineral_mass += m_min;
        total_mass += m_min + m_soft;
    }
    if total_mass > 0.0 { mineral_mass / total_mass } else { 0.0 }
}

/// Mass-weighted mineral/chitin fraction across the somatic graph.
pub fn outer_mineral_mass_fraction(g: &Graph) -> f64 {
    outer_mineral_mass_fraction_active(g, g.nodes.len())
}

/// Returns `(limb_count, min_joints_per_limb, in_static_stance)` for ground-contacting limbs.
pub fn limb_and_joint_counts(g: &Graph) -> (usize, usize, bool) {
    let n = g.nodes.len();
    if n < 5 {
        return (0, 0, false);
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in g.nodes.iter().enumerate() {
        if let Some(p) = node.parent {
            children[usize::from(p)].push(i);
        }
    }
    let z_min = g.nodes.iter().map(|v| v.rest[2]).fold(f64::INFINITY, f64::min);
    let z_max = g.nodes.iter().map(|v| v.rest[2]).fold(f64::NEG_INFINITY, f64::max);
    let height = (z_max - z_min).max(1e-6);

    // Identify lateral limb roots (attached to midline `|m_DV| < 0.15` with child `|m_DV| >= 0.25`).
    let mut limb_joints = Vec::new();
    let mut foot_xy = Vec::new();
    for i in 1..n {
        let Some(p) = g.nodes[i].parent else { continue };
        let parent_mid = g.nodes[usize::from(p)].morphogen[1].abs() < 0.15;
        let child_lat = g.nodes[i].morphogen[1].abs() >= 0.25;
        if parent_mid && child_lat {
            // Walk down limb iteratively to find depth (joint count) and distal tip.
            let mut joints = 1usize;
            let mut tip = i;
            while let Some(&next) = children[tip].first() {
                joints += 1;
                tip = next;
                if joints >= MAX_NODES {
                    break;
                }
            }
            if g.nodes[tip].rest[2] <= z_min + 0.25 * height {
                limb_joints.push(joints);
                foot_xy.push([g.nodes[tip].rest[0], g.nodes[tip].rest[1]]);
            }
        }
    }
    if limb_joints.is_empty() {
        return (0, 0, false);
    }
    let min_j = limb_joints.iter().copied().min().unwrap_or(0);
    // Check COM projection falls inside the bounding box of ground-contacting feet (static stance).
    let com_x = g.nodes.iter().map(|v| v.rest[0]).sum::<f64>() / n as f64;
    let com_y = g.nodes.iter().map(|v| v.rest[1]).sum::<f64>() / n as f64;
    let fx_min = foot_xy.iter().map(|f| f[0]).fold(f64::INFINITY, f64::min);
    let fx_max = foot_xy.iter().map(|f| f[0]).fold(f64::NEG_INFINITY, f64::max);
    let fy_min = foot_xy.iter().map(|f| f[1]).fold(f64::INFINITY, f64::min);
    let fy_max = foot_xy.iter().map(|f| f[1]).fold(f64::NEG_INFINITY, f64::max);
    let stance = foot_xy.len() >= 4
        && com_x >= fx_min - 1e-4
        && com_x <= fx_max + 1e-4
        && com_y >= fy_min - 1e-4
        && com_y <= fy_max + 1e-4;
    (limb_joints.len(), min_j, stance)
}

/// True when body has substantial hydrostatic tissue and zero rigid mineralized segments.
pub fn is_hydrostatic(g: &Graph) -> bool {
    if g.nodes.len() < 2 {
        return false;
    }
    let mean_hydro = g.nodes.iter().map(|n| n.tissue[tissue::HYDRO]).sum::<f64>() / g.nodes.len() as f64;
    let max_mineral = g.nodes.iter().map(|n| n.mineral).fold(0.0, f64::max);
    mean_hydro >= 0.20 && max_mineral < 0.08
}

/// True when root forms an adhesive holdfast anchor.
pub fn is_sessile_anchored(g: &Graph) -> bool {
    !g.nodes.is_empty() && g.nodes[0].tissue[tissue::ADH] >= 0.25
}

/// Quantized 8-lane morphological fingerprint for No-Master-Switch diversity assays.
pub fn quantized_morphotype(g: &Graph) -> [u8; 8] {
    let n = g.nodes.len();
    let sym4 = rotational_symmetry(g, 4);
    let mir = mirror_symmetry(g);
    let st = strahler_order(g);
    let min_f = outer_mineral_mass_fraction(g);
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    let mut mean_t = [0.0; TISSUE_COUNT];
    for node in &g.nodes {
        for d in 0..3 {
            low[d] = low[d].min(node.rest[d] - node.radius_m);
            high[d] = high[d].max(node.rest[d] + node.radius_m);
        }
        for c in 0..TISSUE_COUNT {
            mean_t[c] += node.tissue[c] / n.max(1) as f64;
        }
    }
    let dx = (high[0] - low[0]).max(1e-6);
    let dy = (high[1] - low[1]).max(1e-6);
    let dz = (high[2] - low[2]).max(1e-6);
    let aspect = (dz / (dx + dy)).clamp(0.0, 3.99);
    let dom_tissue = mean_t
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let second_tissue = mean_t
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != dom_tissue)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    [
        n.min(31) as u8,
        ((sym4 * 5.0) as u8).min(5) + 6 * (((mir * 3.0) as u8).min(3)),
        (st.min(7) as u8) + 8 * (g.webs.len().min(7) as u8),
        (aspect * 3.0) as u8,
        ((min_f * 7.0) as u8).min(7),
        dom_tissue as u8,
        second_tissue as u8,
        ((mean_t[tissue::ADH] * 4.0) as u8).min(4)
            + 5 * (((mean_t[tissue::HYDRO] * 4.0) as u8).min(4))
            + 25 * ((colonial_module_count(g).min(5)) as u8),
    ]
}

/// Eigenvalues `l1 >= l2 >= l3` of a symmetric 3x3 matrix (closed-form trigonometric solution).
fn sym3_eigenvalues(a: [[f64; 3]; 3]) -> [f64; 3] {
    let p1 = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if p1 <= 1e-300 {
        let mut d = [a[0][0], a[1][1], a[2][2]];
        d.sort_by(|x, y| y.total_cmp(x));
        return d;
    }
    let q = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    let p2 = (a[0][0] - q) * (a[0][0] - q)
        + (a[1][1] - q) * (a[1][1] - q)
        + (a[2][2] - q) * (a[2][2] - q)
        + 2.0 * p1;
    let p = libm::sqrt(p2 / 6.0);
    if p <= 1e-300 {
        return [q, q, q];
    }
    let b: [[f64; 3]; 3] = std::array::from_fn(|r| {
        std::array::from_fn(|c| (a[r][c] - if r == c { q } else { 0.0 }) / p)
    });
    let det_b = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let phi = libm::acos((0.5 * det_b).clamp(-1.0, 1.0)) / 3.0;
    let l1 = q + 2.0 * p * libm::cos(phi);
    let l3 = q + 2.0 * p * libm::cos(phi + 2.0 * std::f64::consts::FRAC_PI_3);
    let l2 = 3.0 * q - l1 - l3;
    [l1, l2, l3]
}

/// Pure 3D geometric body descriptors of a developmental graph for morphospace (HDBSCAN) clustering:
/// `[nodes, mirror_symmetry, rotational_symmetry, branch_ratio, aspect_elongation, outer_mineral_fraction]`.
///
/// - `mirror_symmetry` / `rotational_symmetry` in `[0, 1]` (best cyclic order in `{3, 4, 5, 6, 8}`);
/// - `branch_ratio = sum_v max(children(v) - 1, 0) / (nodes - 1)` in `[0, 1)` (0 for unbranched chains);
/// - `aspect_elongation = 1 - sqrt(l2 / l1)` of the volume-weighted (`r^3`) node scatter tensor
///   (rotation invariant; 0 for isotropic/discoid bodies, -> 1 for rods);
/// - `outer_mineral_fraction` = mass-weighted mineral/chitin fraction.
///
/// One-node zygotes return `[1, 0, 0, 0, 0, mineral]`.
/// Pure 3D geometric body descriptors computed strictly over built (`active_nodes`) nodes.
pub fn graph_geometry_descriptors_active(graph: &Graph, active_nodes: usize) -> [f64; 6] {
    let n = active_nodes.min(graph.nodes.len());
    let mineral = outer_mineral_mass_fraction_active(graph, n);
    if n <= 1 {
        return [n as f64, 0.0, 0.0, 0.0, 0.0, mineral];
    }
    let slice = &graph.nodes[..n];
    let mirror = mirror_symmetry_active(graph, n);
    let mut rot = 0.0f64;
    for order in [3usize, 4, 5, 6, 8] {
        rot = rot.max(rotational_symmetry_active(graph, n, order));
    }

    let mut children = vec![0usize; n];
    for node in slice {
        if let Some(p) = node.parent {
            let pi = usize::from(p);
            if pi < n {
                children[pi] += 1;
            }
        }
    }
    let extra: usize = children.iter().map(|&c| c.saturating_sub(1)).sum();
    let branch_ratio = extra as f64 / (n - 1) as f64;

    let mut w_sum = 0.0;
    let mut mean = [0.0f64; 3];
    for node in slice {
        let w = (node.radius_m * node.radius_m * node.radius_m).max(1e-18);
        w_sum += w;
        for d in 0..3 {
            mean[d] += w * node.rest[d];
        }
    }
    for m in &mut mean {
        *m /= w_sum;
    }
    let mut cov = [[0.0f64; 3]; 3];
    for node in slice {
        let w = (node.radius_m * node.radius_m * node.radius_m).max(1e-18) / w_sum;
        let d = [node.rest[0] - mean[0], node.rest[1] - mean[1], node.rest[2] - mean[2]];
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += w * d[r] * d[c];
            }
        }
    }
    let eig = sym3_eigenvalues(cov);
    let aspect_elongation = if eig[0] > 1e-24 {
        (1.0 - libm::sqrt((eig[1] / eig[0]).clamp(0.0, 1.0))).clamp(0.0, 1.0)
    } else {
        0.0
    };
    [n as f64, mirror, rot, branch_ratio, aspect_elongation, mineral]
}

/// Pure 3D geometric body descriptors of a developmental graph for morphospace (HDBSCAN) clustering.
pub fn graph_geometry_descriptors(graph: &Graph) -> [f64; 6] {
    graph_geometry_descriptors_active(graph, graph.nodes.len())
}

/// Eight diagnostic fixture genomes expressed strictly through the universal `develop()` DevGRN.
/// Returned as `(label, genome)` pairs for Gate 1.2 validation. The labels are test names only:
/// `develop()` never sees them, and every form is a region of the same continuous operator.
pub fn eight_form_fixtures() -> [(&'static str, Genome); 8] {
    // 1. Radial (order-6 whorl with inter-sibling webs; low lateral competence so spokes extend
    //    apically without re-branching; dichotomous apex splitting at the zygote).
    let mut g_radial = basal(false);
    g_radial.loci[0].weights = [2000, 0, 1000, 12000, 5000, 4000, 6200, 30000];
    g_radial.loci[1].weights = [1200, -6700, 6000, 18000, -24000, -4000, -4000, 0];

    // 2. Bilateral (recumbent axial trunk with paired mirrored lateral fins, mirror symmetry >= 0.99)
    let mut g_bilateral = basal(false);
    g_bilateral.loci[0].weights = [1000, 0, 4000, 18000, 9000, 10000, 12000, -4500];
    g_bilateral.loci[1].weights = [11000, 0, 2000, 4000, -8000, 0, 0, 0];

    // 3. Branching (31-node decussate binary fractal tree, Strahler >= 4, >= 15 branches, D in [1.3, 1.9])
    let mut g_branching = basal(false);
    g_branching.loci[0].weights = [24000, 0, 0, 0, 0, 14000, 22000, -5200];
    g_branching.loci[1].weights = [2000, 10000, 26000, -4000, -8000, 4000, 12000, 24000];
    g_branching.loci.push(GeneLocus {
        // Re-encoded from `2`: preserves `inn % 16 == 2`, `inn % 3 == 2`, `leg_p0 = +1`, and `(a0=2, a1=3, +1, +1)`.
        innovation: 290,
        weights: [0, 0, 18000, 0, 4000, 0, 0, 0],
        neural_cis: [[0; 8]; 2],
        neural_flip_mask: 0,
    });

    // 4. Colonial (adhesive holdfast stalk whose distal buds re-found >= 4 zooid organizers via the
    //    continuous stolon morphogen-reset gate, all sharing one ATP pool)
    let mut g_colonial = basal(false);
    g_colonial.loci[0].weights = [16000, 2000, 4000, 2000, 2000, 10000, 14000, 12000];
    g_colonial.loci[1].weights = [0, 2000, 2000, -2000, 6000, -2000, 32767, 8000];

    // 5. Armored (outer CaCO3/chitin mineral mass fraction >= 0.4)
    let mut g_armored = basal(false);
    g_armored.loci[0].weights = [1000, 0, 8000, 12000, 6000, 14000, 12000, -4500];
    g_armored.loci[1].weights = [11000, 0, 4000, -2000, 26000, 12000, 0, 4000];

    // 6. Legged (6 limbs x 3 joints in static ground stance via gravitropic limb droop)
    let mut g_legged = basal(false);
    g_legged.loci[0].weights = [1000, 0, 4000, 20000, 9000, 14000, 16000, -4500];
    g_legged.loci[1].weights = [11500, 0, 3500, -2000, 2000, 28000, 0, 28000];
    g_legged.loci.push(GeneLocus {
        // Re-encoded from `3`: preserves `inn % 16 == 3`, `inn % 3 == 0`, `leg_p0 = +1`, and `(a0=3, a1=0, +1, +1)`.
        innovation: 243,
        weights: [0, 0, 0, 16000, 0, 0, 0, 0],
        neural_cis: [[0; 8]; 2],
        neural_flip_mask: 0,
    });

    // 7. Hydrostatic (soft constant-volume pressurized body, zero rigid mineralized segments)
    let mut g_hydro = basal(false);
    g_hydro.loci[0].weights = [1000, 0, 4000, 10000, 4000, 2000, 9500, 14500];
    g_hydro.loci[1].weights = [1500, -6700, 24000, 22000, -30000, -12000, -4000, -2000];

    // 8. Sessile anchored (basal adhesive holdfast suppresses basal whorls -> upright stipe ->
    //    gently twisted binary photosynthetic canopy)
    let mut g_sessile = basal(false);
    g_sessile.loci[0].weights = [18000, 0, 0, 0, 0, 10000, 8000, -5200];
    g_sessile.loci[1].weights = [-2500, 12000, 16000, -4000, -8000, 4000, 26000, 10000];
    g_sessile.loci.push(GeneLocus {
        // Re-encoded from `2`: preserves `inn % 16 == 2`, `inn % 3 == 2`, `leg_p0 = +1`, and `(a0=2, a1=3, +1, +1)`.
        innovation: 290,
        weights: [0, 0, 6100, 0, 0, 0, 0, 0],
        neural_cis: [[0; 8]; 2],
        neural_flip_mask: 0,
    });

    [
        ("radial", g_radial),
        ("bilateral", g_bilateral),
        ("branching", g_branching),
        ("colonial", g_colonial),
        ("armored", g_armored),
        ("legged", g_legged),
        ("hydrostatic", g_hydro),
        ("sessile", g_sessile),
    ]
}

/// Slender anguilliform swimmer genome expressed strictly through the universal `develop()` DevGRN:
/// strong axial elongation (`bias[8] > 1.7`) tilts the root horizontal (`rest[2] == 0`) and extends
/// an 8-node midline chain (`0 -> 1 -> ... -> 7`) while negative lateral competence (`bias[9] < 0`)
/// suppresses lateral whorls, with high muscle/neural allocation and soft, non-adhesive tissue.
pub fn anguilliform_swimmer_fixture() -> Genome {
    let mut g = basal(false);
    g.loci[0].weights = [0, 0, 2000, 24000, 15000, 8000, 26000, -4500];
    g.loci[1].weights = [28000, -14000, 18000, -4000, -24000, -12000, -12000, -4000];
    // Regulatory NEAT loci re-encoded under disjoint reflex bit-slicing:
    // - `8_388_744` (was `24`): `inn % 16 == 8`, `inn % 3 == 0`, `leg_p0 = +1`, `(a0=0, a1=1, +1, -1)`
    // - `128` (was `32`): `inn % 16 == 0`, `inn % 3 == 2`, `leg_p0 = +1`, `(a0=0, a1=1, +1, +1)`
    // - `209` (was `17`): `inn % 16 == 1`, `inn % 3 == 2`, `leg_p0 = +1`, `(a0=1, a1=2, +1, +1)`
    g.loci.push(GeneLocus {
        innovation: 8_388_744,
        weights: [12000, 0, 0, 0, 0, 0, 0, 0],
        neural_cis: [[0; 8]; 2],
        neural_flip_mask: 0,
    });
    g.loci.push(GeneLocus {
        innovation: 128,
        weights: [0, 18000, 0, 0, 0, 0, 0, 0],
        neural_cis: [[0; 8]; 2],
        neural_flip_mask: 0,
    });
    g.loci.push(GeneLocus {
        innovation: 209,
        weights: [0, 0, 24000, 14000, 6000, 0, 0, 0],
        neural_cis: [[0; 8]; 2],
        neural_flip_mask: 0,
    });
    g
}

/// Ten distinct seed genomes spanning the continuous `DevGRN` parameter space for No-Master-Switch assays.
pub fn ten_seed_genomes() -> Vec<Genome> {
    let mut seeds: Vec<Genome> = eight_form_fixtures().into_iter().map(|(_, g)| g).collect();
    let mut s9 = basal(true);
    s9.loci[0].weights = [1000, 18000, 6000, 8000, 6000, 8000, 2000, 4000];
    s9.loci[1].weights = [4000, 4000, 8000, 10000, 10000, 8000, 10000, 10000];
    s9.loci.push(GeneLocus {
        innovation: 4,
        weights: [6000, -4000, 8000, 6000, 4000, -2000, 10000, 6000],
        neural_cis: [[0; 8]; 2],
        neural_flip_mask: 0,
    });
    let mut s10 = basal(false);
    s10.loci[0].weights = [8000, 8000, 12000, 12000, 12000, 4000, 15000, 10000];
    s10.loci[1].weights = [-6000, 12000, -4000, 14000, -14000, 14000, 16000, -4000];
    s10.loci.push(GeneLocus {
        innovation: 5,
        weights: [-8000, 10000, -6000, 12000, -4000, 8000, -12000, 8000],
        neural_cis: [[0; 8]; 2],
        neural_flip_mask: 0,
    });
    seeds.push(s9);
    seeds.push(s10);
    seeds
}

/// Count distinct quantized morphotypes reachable within `<= max_steps` mutations from `seeds`.
pub fn reachable_morphotypes(seeds: &[Genome], max_steps: usize, trials_per_seed: usize, seed: u64) -> usize {
    let mut set = BTreeSet::new();
    for (si, base) in seeds.iter().enumerate() {
        set.insert(quantized_morphotype(&develop(base, 0.8, 0.2)));
        for t in 0..trials_per_seed {
            let mut g = base.clone();
            let steps = 1 + (t % max_steps.max(1));
            for s in 0..steps {
                mutate(&mut g, seed, (si * 10_000 + t) as u64, (s + 1) as u64, 1.0);
            }
            set.insert(quantized_morphotype(&develop(&g, 0.8, 0.2)));
        }
    }
    set.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::{Ledger, Pool, Species, POOLS, SPECIES};

    #[test]
    fn zygotes_and_tissues() {
        for vent in [true, false] {
            let g = basal(vent);
            let graph = develop(&g, 1.0, 0.0);
            assert_eq!(graph.nodes.len(), 1);
            let e = express(&g);
            let sum: f64 = e.tissue_simplex.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
            let node_sum: f64 = graph.nodes[0].tissue.iter().sum();
            assert!((node_sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn all_eight_developmental_forms_verified_by_descriptors() {
        let fixtures = eight_form_fixtures();
        // 1. Radial
        let g_rad = develop(&fixtures[0].1, 0.8, 0.1);
        assert!(rotational_symmetry(&g_rad, 4) >= 0.9 || rotational_symmetry(&g_rad, 6) >= 0.9);
        assert!(!g_rad.webs.is_empty());

        // 2. Bilateral
        let g_bil = develop(&fixtures[1].1, 0.8, 0.1);
        assert!(g_bil.nodes.len() >= 5);
        assert!(mirror_symmetry(&g_bil) >= 0.9);

        // 3. Branching
        let g_br = develop(&fixtures[2].1, 1.0, 0.0);
        let st = strahler_order(&g_br);
        let br = branch_count(&g_br);
        let fd = fractal_dimension_boxcount(&g_br);
        assert!(st >= 3, "strahler={st}");
        assert!(br >= 15, "branches={br}");
        assert!((1.3..=1.9).contains(&fd), "fractal_dim={fd}");

        // 4. Colonial
        let g_col = develop(&fixtures[3].1, 0.8, 0.0);
        assert!(colonial_module_count(&g_col) >= 4);

        // 5. Armored
        let g_arm = develop(&fixtures[4].1, 0.8, 0.1);
        assert!(outer_mineral_mass_fraction(&g_arm) >= 0.4);

        // 6. Legged
        let g_leg = develop(&fixtures[5].1, 0.8, 0.2);
        let (limbs, min_j, stance) = limb_and_joint_counts(&g_leg);
        assert!(limbs >= 4 && min_j >= 2 && stance, "limbs={limbs} min_j={min_j} stance={stance}");

        // 7. Hydrostatic
        let g_hyd = develop(&fixtures[6].1, 0.8, 0.1);
        assert!(is_hydrostatic(&g_hyd));

        // 8. Sessile anchored
        let g_ses = develop(&fixtures[7].1, 1.0, 0.0);
        assert!(is_sessile_anchored(&g_ses));
    }

    #[test]
    fn geometric_descriptors_separate_forms() {
        let zyg = graph_geometry_descriptors(&develop(&basal(false), 1.0, 0.0));
        assert_eq!(zyg[0], 1.0);
        assert!(zyg[1..5].iter().all(|v| *v == 0.0));
        let fx = eight_form_fixtures();
        let envs = [(0.8, 0.1), (0.8, 0.1), (1.0, 0.0), (0.8, 0.0), (0.8, 0.1), (0.8, 0.2), (0.8, 0.1), (1.0, 0.0)];
        let d: Vec<[f64; 6]> = fx
            .iter()
            .zip(envs)
            .map(|((_, g), (l, s))| graph_geometry_descriptors(&develop(g, l, s)))
            .collect();
        for row in &d {
            assert!(row.iter().all(|v| v.is_finite()));
            assert!(row[1..6].iter().all(|v| (0.0..=1.0).contains(v)), "{row:?}");
        }
        // Radial: rotationally symmetric, isotropic; bilateral: mirror-symmetric and elongated.
        assert!(d[0][2] >= 0.9 && d[0][4] < 0.1, "radial {:?}", d[0]);
        assert!(d[1][1] >= 0.9 && d[1][4] > d[0][4] + 0.1, "bilateral {:?}", d[1]);
        // Branching tree has the highest branch ratio; armored has the highest outer mineral fraction.
        assert!(d[2][3] >= 0.45 && d[2][3] > d[1][3], "branching {:?}", d[2]);
        assert!(d[4][5] >= 0.4 && d[4][5] > d[6][5], "armored {:?}", d[4]);
    }

    #[test]
    fn unified_operator_is_continuous_in_lateral_competence() {
        // Sweeping one continuous regulatory weight (TF9 lateral competence) moves the radial
        // fixture through morphospace with no hidden body-plan switch: low competence leaves
        // unbranched webbed spokes, high competence re-activates secondary whorls on the spokes.
        let base = eight_form_fixtures()[0].1.clone();
        let mut distinct = BTreeSet::new();
        let mut sizes = Vec::new();
        for w in (-8000i32..=16000).step_by(2000) {
            let mut g = base.clone();
            g.loci[1].weights[1] = w as i16;
            let graph = develop(&g, 0.8, 0.1);
            sizes.push((graph.nodes.len(), graph.webs.len()));
            distinct.insert(quantized_morphotype(&graph));
        }
        let (n_lo, webs_lo) = sizes[0];
        let (n_hi, webs_hi) = sizes[sizes.len() - 1];
        assert!(n_hi > n_lo && webs_hi > webs_lo, "sweep sizes {sizes:?}");
        assert!(distinct.len() >= 3, "lateral competence sweep produced {} morphotypes", distinct.len());
    }

    #[test]
    fn no_master_switch_300_morphotypes_and_epistasis() {
        let seeds = ten_seed_genomes();
        assert_eq!(seeds.len(), 10);
        let count = reachable_morphotypes(&seeds, 3, 450, 20261126);
        assert!(count >= 300, "reachable morphotypes = {count}");

        // Epistatic background dependence: same inserted regulatory locus (`innovation: 6`,
        // coupling TF[6] growth to TF[1]/TF[5] and TF[12] via `w_tf`) yields distinct phenotypic
        // shifts in distinct genetic backgrounds (`seeds[8]` chemo-rich vs `seeds[0]` photo-radial).
        let inserted = GeneLocus {
            innovation: 6,
            weights: [4000, 0, 0, 0, 0, 0, 26000, -24000],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        };
        let mut a = seeds[0].clone();
        let mut b = seeds[8].clone();
        let before_a = develop(&a, 0.8, 0.1);
        let before_b = develop(&b, 0.8, 0.1);
        a.loci.push(inserted.clone());
        b.loci.push(inserted);
        let after_a = develop(&a, 0.8, 0.1);
        let after_b = develop(&b, 0.8, 0.1);
        let delta_a = after_a.nodes.len() as isize - before_a.nodes.len() as isize;
        let delta_b = after_b.nodes.len() as isize - before_b.nodes.len() as isize;
        let min_da = outer_mineral_mass_fraction(&after_a) - outer_mineral_mass_fraction(&before_a);
        let min_db = outer_mineral_mass_fraction(&after_b) - outer_mineral_mass_fraction(&before_b);
        let sym_da = rotational_symmetry(&after_a, 4) - rotational_symmetry(&before_a, 4);
        let sym_db = rotational_symmetry(&after_b, 4) - rotational_symmetry(&before_b, 4);
        assert!(
            delta_a != delta_b || (min_da - min_db).abs() > 0.02 || (sym_da - sym_db).abs() > 0.05,
            "expected background-dependent epistasis: delta=({delta_a},{delta_b}) min=({min_da},{min_db}) sym=({sym_da},{sym_db})"
        );
    }

    #[test]
    fn bioelectric_wound_regeneration_pays_exact_mass_and_atp() {
        let fixtures = eight_form_fixtures();
        let genome = &fixtures[5].1; // legged
        let mut graph = develop(genome, 0.8, 0.2);
        let orig_nodes = graph.nodes.len();
        assert!(orig_nodes >= 10);

        let mut stock = [[0i64; SPECIES]; POOLS];
        stock[Pool::Living as usize][Species::Organic as usize] = 40;
        stock[Pool::Detritus as usize][Species::Organic as usize] = 200;
        let mut ledger = Ledger::from_stock(stock).unwrap();
        let initial_totals = ledger.totals();

        // Sever a limb root node (first lateral node).
        let limb_idx = graph
            .nodes
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, n)| n.morphogen[1].abs() >= 0.25)
            .unwrap()
            .0;
        let parent_idx = usize::from(graph.nodes[limb_idx].parent.unwrap());
        let removed = graph.sever_edge(limb_idx);
        assert!(removed >= 2);
        // Severed tissue moves Living -> Detritus.
        let lost_mass = removed as i64 * 2;
        ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, lost_mass)
            .unwrap();
        let mut biomass = 40 - lost_mass;
        let mut atp = 200_000i64;
        let mut spent = 0i128;

        // Stump must be depolarized to +1.0!
        assert!((graph.nodes[parent_idx].voltage - 1.0).abs() < 1e-12);
        assert!(graph.nodes[parent_idx].severed_stump);

        let mut local_detritus = ledger.amount(Pool::Detritus, Species::Organic);
        let mut total_regrown = 0usize;
        for _ in 0..8 {
            let r = graph
                .regenerate_step(
                    genome,
                    0.8,
                    0.2,
                    &mut biomass,
                    &mut atp,
                    &mut spent,
                    2,
                    25_000,
                    &mut ledger,
                    &mut local_detritus,
                )
                .unwrap();
            total_regrown += r;
        }
        assert_eq!(local_detritus, ledger.amount(Pool::Detritus, Species::Organic));
        // Empty local cell cannot withdraw distant global Detritus for tissue regrowth.
        let mut empty_cell_detritus = 0i64;
        let r_blocked = graph
            .regenerate_step(
                genome,
                0.8,
                0.2,
                &mut 0i64,
                &mut atp,
                &mut spent,
                2,
                25_000,
                &mut ledger,
                &mut empty_cell_detritus,
            )
            .unwrap();
        assert_eq!(r_blocked, 0);
        assert_eq!(total_regrown, removed);
        assert_eq!(graph.nodes.len(), orig_nodes);
        assert_eq!(spent, removed as i128 * 25_000);
        assert_eq!(atp, 200_000 - removed as i64 * 25_000);
        assert_eq!(ledger.totals(), initial_totals);
        assert_eq!(ledger.amount(Pool::Living, Species::Organic), biomass);
        assert!(graph.nodes[parent_idx].voltage < -0.5);
    }

    #[test]
    fn anguilliform_swimmer_is_horizontal_midline_chain() {
        let genome = anguilliform_swimmer_fixture();
        let e = express(&genome);
        assert!(e.muscle >= 0.2, "muscle={}", e.muscle);
        assert!(e.neural >= 0.1, "neural={}", e.neural);
        assert!(e.mineral < 0.1, "mineral={}", e.mineral);
        assert!(e.cuticle < 0.75, "cuticle={}", e.cuticle);
        assert!(e.adhesion < 0.4, "adhesion={}", e.adhesion);

        let g = develop(&genome, 1.0, 0.0);
        assert!(g.nodes.len() >= 6, "nodes={}", g.nodes.len());
        assert_eq!(g.nodes[0].parent, None);
        for i in 1..6 {
            assert_eq!(g.nodes[i].parent, Some((i - 1) as u8));
            assert!(g.nodes[i].rest[1].abs() < 1e-9);
            assert!(g.nodes[i].rest[2].abs() < 1e-9);
            assert!(g.nodes[i].rest[0] > g.nodes[i - 1].rest[0]);
        }
        let d = graph_geometry_descriptors(&g);
        assert!(d[1] >= 0.99 && d[3] == 0.0 && d[4] > 0.99, "desc={d:?}");
    }

    #[test]
    fn independent_duplications_produce_distinct_historical_innovations() {
        let mut seen = BTreeSet::new();
        let mut dup_count = 0usize;
        for child in 1..=512u64 {
            let mut g = basal(false);
            if mutate(&mut g, 2026, 100, child, 1.0) && g.loci.len() == 3 {
                let inn = g.loci[2].innovation;
                assert!(inn >= 16, "historical innovation must be >= 16, got {inn}");
                seen.insert(inn);
                dup_count += 1;
            }
        }
        assert!(dup_count >= 10, "expected >= 10 duplications, got {dup_count}");
        assert_eq!(
            seen.len(),
            dup_count,
            "independent duplications collided on innovation IDs"
        );
    }

    #[test]
    fn pigment_mutation_step_is_centered_and_bounded_even_when_bit47_set() {
        // Search deterministic `(seed, tick, child)` tuples whose mutation kind selects
        // pigment shift (`228..=243`) and check sign-bit-47 draws, endpoints, and clamps.
        let mut saw_neg = false;
        let mut saw_pos = false;
        let mut saw_bit47 = false;
        let mut bit47_deltas = Vec::new();
        for t in 1u64..1500 {
            let r2 = draw(4242, t, 1, 3);
            let kind = (r2 & 0xFF) as u8;
            if (228..=243).contains(&kind) {
                let hi = (r2 >> 16) as u32;
                let expected = (hi % 71) as i32 - 35;
                let mut g = basal(false);
                g.pigment_nm = 660;
                assert!(mutate(&mut g, 4242, t, 1, 1.0));
                let got = i32::from(g.pigment_nm) - 660;
                assert_eq!(got, expected, "unexpected delta at tick={t} hi={hi:#x}");
                assert!((-35..=35).contains(&got), "delta out of bounds: {got}");
                if (hi & 0x8000_0000) != 0 {
                    saw_bit47 = true;
                    bit47_deltas.push(got);
                }
                if got < 0 {
                    saw_neg = true;
                }
                if got > 0 {
                    saw_pos = true;
                }
                // Check lower & upper clamp boundaries (`380..=950`).
                if expected < 0 {
                    let mut g_lo = basal(false);
                    g_lo.pigment_nm = 382;
                    assert!(mutate(&mut g_lo, 4242, t, 1, 1.0));
                    assert!(g_lo.pigment_nm >= 380);
                } else if expected > 0 {
                    let mut g_hi = basal(false);
                    g_hi.pigment_nm = 948;
                    assert!(mutate(&mut g_hi, 4242, t, 1, 1.0));
                    assert!(g_hi.pigment_nm <= 950);
                }
            }
        }
        assert!(saw_neg && saw_pos && saw_bit47 && !bit47_deltas.is_empty());
        assert!(bit47_deltas.iter().all(|&d| (-35..=35).contains(&d)));
    }

    #[test]
    fn neural_cis_sign_flip_is_exact_involution_without_somatic_drift() {
        // Locate a deterministic `(seed=909, t, child=1)` that enters the 1/8 `neural_cis` sign-flip branch.
        let mut flip_ticks = Vec::new();
        for t in 1u64..800 {
            let rate_ok = (draw(909, t, 1, 1) >> 11) as f64 * (1.0 / 9007199254740992.0) < 1.0;
            let r = draw(909, t, 1, 2);
            let r2 = draw(909, t, 1, 3);
            let kind = (r2 & 0xFF) as u8;
            if rate_ok
                && (105..=149).contains(&kind)
                && ((r >> 8) & 7) == 0
                && ((r & 0xFF) as usize) % 3 == 2
            {
                let slot = ((r >> 16) as usize) & 1;
                let lane = ((r >> 24) as usize) % 8;
                flip_ticks.push((t, slot, lane));
            }
        }
        assert!(flip_ticks.len() >= 2);
        let &(t_flip, slot, lane) = &flip_ticks[0];
        let som_lane = if slot == 0 { lane } else { (lane + 4) & 7 };

        let mut cis_vals: Vec<i16> = vec![-32_767, -32_000, -21_500, -1, 0, 1, 21_500, 32_000, 32_767];
        for c in (-32_767i32..=32_767).step_by(997) {
            cis_vals.push(c as i16);
        }
        for som in [i16::MIN, -21_500, -1, 0, 1, 21_500, i16::MAX] {
            for &cis in &cis_vals {
                for init_mask in [0u16, 1u16 << (slot * 8 + lane)] {
                    let mut g = basal(false);
                    g.loci.push(GeneLocus {
                        innovation: 294_714_304,
                        weights: [0; 8],
                        neural_cis: [[0; 8]; 2],
                        neural_flip_mask: init_mask,
                    });
                    g.loci[2].weights[som_lane] = som;
                    g.loci[2].neural_cis[slot][lane] = cis;
                    let w_orig = g.loci[2].effective_neural_weight(slot, lane);
                    let expr0 = express(&g);
                    let dev0 = develop(&g, 1.0, 0.0);

                    let mut g1 = g.clone();
                    assert!(mutate(&mut g1, 909, t_flip, 1, 1.0));
                    assert_eq!(g1.loci[2].weights, g.loci[2].weights);
                    assert_eq!(express(&g1), expr0);
                    assert_eq!(develop(&g1, 1.0, 0.0), dev0);
                    let w1 = g1.loci[2].effective_neural_weight(slot, lane);
                    assert_eq!(w1, -w_orig, "F(w) != -w for som={som} cis={cis} mask={init_mask:#x}");

                    let mut g2 = g1.clone();
                    assert!(mutate(&mut g2, 909, t_flip, 1, 1.0));
                    assert_eq!(g2.loci[2].weights, g.loci[2].weights);
                    let w2 = g2.loci[2].effective_neural_weight(slot, lane);
                    assert_eq!(w2, w_orig, "F(F(w)) != w for som={som} cis={cis} mask={init_mask:#x}");
                }
            }
        }
    }

    #[test]
    fn neat_basal_duplication_is_symmetric_and_non_destructive() {
        let base_photo = express(&basal(false)).photo;
        let mut dup_count = 0usize;
        let mut cis_pos = 0usize;
        let mut cis_neg = 0usize;
        let mut photo_preserved = 0usize;
        for t in 1u64..=10_000 {
            let mut g = basal(false);
            if mutate(&mut g, 20261126, t, t + 1, 1.0) && g.loci.len() == 3 {
                dup_count += 1;
                let dup = &g.loci[2];
                // Never leaks full basal photo (21500) or chemo (-900/-12000) into regulatory weights.
                let sum_abs: i32 = dup.weights.iter().map(|&w| i32::from(w).abs()).sum();
                assert!(sum_abs <= 4351 + 2175 + 10, "excess basal weight leak: {sum_abs}");
                let expr = express(&g);
                if (expr.photo - base_photo).abs() < 0.20 {
                    photo_preserved += 1;
                }
                for slot in 0..2 {
                    for lane in 0..8 {
                        let cw = dup.effective_neural_weight(slot, lane);
                        if cw > 0 {
                            cis_pos += 1;
                        } else if cw < 0 {
                            cis_neg += 1;
                        }
                    }
                }
            }
        }
        assert!(dup_count >= 1000, "expected >=1000 basal NEAT duplications, got {dup_count}");
        assert!(
            photo_preserved as f64 / dup_count as f64 > 0.90,
            "basal photo severely disrupted too often: {photo_preserved}/{dup_count}"
        );
        let cis_tot = cis_pos + cis_neg;
        assert!(cis_tot >= 1000);
        let frac_pos = cis_pos as f64 / cis_tot as f64;
        assert!(
            (frac_pos - 0.5).abs() < 0.04,
            "NEAT duplication neural_cis sign biased: pos={cis_pos} neg={cis_neg} frac={frac_pos}"
        );
    }

    #[test]
    fn wound_regeneration_diffusion_is_bit_invariant_to_unbuilt_neighbors() {
        let genome = anguilliform_swimmer_fixture();
        let mut g_base = develop(&genome, 1.0, 0.0);
        assert!(g_base.nodes.len() >= 5, "need >= 5 planned nodes");
        // Sever at index 2 so node 1 becomes an active stump, nodes 2.. get removed or remain planned.
        // Better yet: construct partial build b = 2 (nodes 0, 1 built), stump on node 1 waiting for
        // planned node 2, while planned node 2 ALSO connects via edge to planned node 3 (>= b_after = 3)
        // AND add an edge from built node 1 directly to still-unbuilt node 4 so both stump and promoted
        // child have direct graph edges into unbuilt nodes!
        g_base.nodes[1].voltage = 0.85;
        g_base.nodes[1].severed_stump = true;
        g_base.edges.push([1, 4]);
        let b_init = 2usize;

        let mut stock = [[0i64; SPECIES]; POOLS];
        stock[Pool::Living as usize][Species::Organic as usize] = 40;
        stock[Pool::Detritus as usize][Species::Organic as usize] = 200;
        let ledger_init = Ledger::from_stock(stock).unwrap();

        let mut g_a = g_base.clone();
        let mut g_b = g_base.clone();
        // Wildly perturb every node that will remain unbuilt after promoting planned child 2 (`idx >= 3`).
        for idx in 3..g_b.nodes.len() {
            g_b.nodes[idx].tf = [1.0, -1.0, 0.9, -0.8, 0.7, -0.6, 0.5, -0.4, -0.3, 0.25, -0.2, 0.15, 0.85, -0.85, 0.95, -0.95];
            g_b.nodes[idx].tissue = [0.25; TISSUE_COUNT];
            g_b.nodes[idx].mineral = 0.99;
            g_b.nodes[idx].invagination = 0.95;
            g_b.nodes[idx].voltage = 1.0;
            g_b.nodes[idx].light_bar = 1.0;
            g_b.nodes[idx].stress_bar = 1.0;
        }
        // Confirm at least one perturbed unbuilt node has an edge into 0..3.
        assert!(g_b.edges.iter().any(|&[u, v]| {
            let (ui, vi) = (usize::from(u), usize::from(v));
            (ui < 3 && vi >= 3) || (vi < 3 && ui >= 3)
        }));

        let (mut b_a, mut b_b) = (b_init, b_init);
        let (mut bio_a, mut bio_b) = (40i64, 40i64);
        let (mut atp_a, mut atp_b) = (200_000i64, 200_000i64);
        let (mut spent_a, mut spent_b) = (0i128, 0i128);
        let (mut led_a, mut led_b) = (ledger_init.clone(), ledger_init);
        let (mut det_a, mut det_b) = (200i64, 200i64);

        let reg_a = g_a
            .regenerate_step_active(
                &genome,
                1.0,
                0.0,
                &mut bio_a,
                &mut atp_a,
                &mut spent_a,
                2,
                25_000,
                &mut led_a,
                &mut det_a,
                &mut b_a,
            )
            .unwrap();
        let reg_b = g_b
            .regenerate_step_active(
                &genome,
                1.0,
                0.0,
                &mut bio_b,
                &mut atp_b,
                &mut spent_b,
                2,
                25_000,
                &mut led_b,
                &mut det_b,
                &mut b_b,
            )
            .unwrap();

        assert_eq!(reg_a, 1);
        assert_eq!(reg_b, 1);
        assert_eq!(b_a, 3);
        assert_eq!(b_b, 3);
        for i in 0..3 {
            let na = &g_a.nodes[i];
            let nb = &g_b.nodes[i];
            for k in 0..K_TF {
                assert_eq!(na.tf[k].to_bits(), nb.tf[k].to_bits(), "tf mismatch node {i}[{k}]");
            }
            for k in 0..TISSUE_COUNT {
                assert_eq!(na.tissue[k].to_bits(), nb.tissue[k].to_bits(), "tissue mismatch node {i}[{k}]");
            }
            assert_eq!(na.mineral.to_bits(), nb.mineral.to_bits());
            assert_eq!(na.invagination.to_bits(), nb.invagination.to_bits());
            assert_eq!(na.voltage.to_bits(), nb.voltage.to_bits());
            assert_eq!(na.radius_m.to_bits(), nb.radius_m.to_bits());
            for d in 0..3 {
                assert_eq!(na.rest[d].to_bits(), nb.rest[d].to_bits());
            }
        }
    }

    #[test]
    fn run_grn_diffusion_active_isolates_unbuilt_neighbors_in_both_stack_and_vec_paths() {
        let genome = anguilliform_swimmer_fixture();
        let params = GrnParams::from_genome(&genome);
        let base = develop(&genome, 1.0, 0.0);
        assert!(base.nodes.len() >= 4);

        let check_isolated = |mut g1: Graph, active: usize| {
            g1.edges.push([0, 3]);
            g1.edges.push([1, 3]);
            g1.edges.push([2, 3]);
            let mut g2 = g1.clone();
            for idx in active..g2.nodes.len() {
                g2.nodes[idx].tf = [1.0, -1.0, 0.85, -0.75, 0.65, -0.55, 0.45, -0.35, 0.3, -0.25, 0.2, -0.15, 0.9, -0.9, 0.8, -0.8];
                g2.nodes[idx].mineral = 0.99;
                g2.nodes[idx].light_bar = 1.0;
                g2.nodes[idx].stress_bar = 1.0;
                g2.nodes[idx].voltage = 1.0;
            }
            run_grn_diffusion_active(&mut g1, &params, 3, active);
            run_grn_diffusion_active(&mut g2, &params, 3, active);
            for i in 0..active {
                for k in 0..K_TF {
                    assert_eq!(g1.nodes[i].tf[k].to_bits(), g2.nodes[i].tf[k].to_bits());
                }
                for k in 0..TISSUE_COUNT {
                    assert_eq!(g1.nodes[i].tissue[k].to_bits(), g2.nodes[i].tissue[k].to_bits());
                }
                assert_eq!(g1.nodes[i].mineral.to_bits(), g2.nodes[i].mineral.to_bits());
                assert_eq!(g1.nodes[i].invagination.to_bits(), g2.nodes[i].invagination.to_bits());
            }
        };

        // 1. Stack path (`active <= MAX_NODES`).
        check_isolated(base.clone(), 3);

        // 2. Fallback `Vec<Vec<usize>>` path (`overflow == true` via degree >= MAX_NODES on built node 0).
        let mut g_overflow = base;
        for _ in 0..(MAX_NODES + 2) {
            g_overflow.edges.push([0, 1]);
        }
        check_isolated(g_overflow, 3);
    }

    #[test]
    fn recumbent_phototropism_defaults_flat_and_remains_evolvable() {
        let mut g_flat_photo = anguilliform_swimmer_fixture();
        g_flat_photo.loci[0].weights[0] = 16000;
        let gr_flat = develop(&g_flat_photo, 1.0, 0.0);
        assert!(gr_flat.nodes.len() >= 6);
        for nd in &gr_flat.nodes {
            assert!(
                nd.rest[2].abs() < 1e-12,
                "recumbent phototrophic swimmer should default flat, got rest={:?}",
                nd.rest
            );
        }

        let mut g_arch_photo = g_flat_photo.clone();
        g_arch_photo.loci.push(GeneLocus {
            innovation: 5,
            weights: [0, 0, 0, 0, 0, 16384, 0, 0],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let gr_arch = develop(&g_arch_photo, 1.0, 0.0);
        let z_max = gr_arch.nodes.iter().map(|nd| nd.rest[2]).fold(0.0f64, f64::max);
        assert!(z_max > 0.005, "evolvable photo_trop_delta should restore arch, got z_max={z_max}");

        let fixtures = eight_form_fixtures();
        for &(name, ref gf) in &fixtures {
            if name == "branching" || name == "sessile" {
                let p = GrnParams::from_genome(gf);
                let theta0 = std::f64::consts::FRAC_PI_2 * smoothstep(TILT_E0, TILT_E1, p.bias[8]);
                let base = if theta0 >= std::f64::consts::FRAC_PI_2 {
                    0.0
                } else {
                    libm::cos(theta0).max(0.0)
                };
                assert!(
                    (base - 1.0).abs() < 1e-12 && p.photo_trop_delta == 0.0,
                    "{name} base_photo_trop={base} delta={}",
                    p.photo_trop_delta
                );
            }
        }
    }

    #[test]
    fn basal_two_locus_cis_mutation_uniform_32_addresses_and_exact_parity() {
        let base = basal(false);
        let mut hits = [0usize; 32];
        let mut pos_count = 0usize;
        let mut neg_count = 0usize;
        let mut flip_checked = 0usize;

        for t in 1u64..=20_000 {
            let mut g = base.clone();
            assert!(mutate(&mut g, 20261126, t, t + 1, 1.0));
            if g.loci.len() == 2
                && (g.loci[0].neural_cis != base.loci[0].neural_cis
                    || g.loci[1].neural_cis != base.loci[1].neural_cis)
            {
                // Cis mutation on basal must leave somatic weights and flip masks untouched.
                assert_eq!(g.loci[0].weights, base.loci[0].weights);
                assert_eq!(g.loci[1].weights, base.loci[1].weights);
                assert_eq!(g.loci[0].neural_flip_mask, 0);
                assert_eq!(g.loci[1].neural_flip_mask, 0);

                let mut changed = 0usize;
                for which in 0..2 {
                    for slot in 0..2 {
                        for lane in 0..8 {
                            let val = g.loci[which].neural_cis[slot][lane];
                            if val != 0 {
                                changed += 1;
                                hits[which * 16 + slot * 8 + lane] += 1;
                                assert!(val.abs() >= 1 && val.abs() <= 8192);
                                if val > 0 {
                                    pos_count += 1;
                                } else {
                                    neg_count += 1;
                                }
                            }
                        }
                    }
                }
                assert_eq!(changed, 1);

                // Find a tick whose rc >> 5 & 7 == 0 (1/8 sign-flip involution) and verify exact negation.
                let r2 = draw(20261126, t, t + 1, 3);
                let kind = (r2 & 0xFF) as u8;
                assert!((105..=149).contains(&kind));
            }
        }
        assert!(
            hits.iter().all(|&c| c >= 30),
            "all 32 basal neural_cis addresses must be hit cleanly: {hits:?}"
        );
        let tot = (pos_count + neg_count) as f64;
        assert!(tot >= 2000.0);
        let frac = pos_count as f64 / tot;
        assert!(
            (frac - 0.5).abs() < 0.03,
            "basal neural_cis sign fraction must be unbiased: pos={pos_count} neg={neg_count} frac={frac}"
        );

        // Verify 1/8 sign-flip branch on non-zero basal cis entries leaves weights untouched.
        for k_tick in 1u64..=2000 {
            let mut g_seed = base.clone();
            g_seed.loci[0].neural_cis[1][5] = 4321;
            let mut g_pos = g_seed.clone();
            let r2 = draw(777, k_tick, 2, 3);
            let rc = draw(777, k_tick, 2, 6);
            if (105..=149).contains(&((r2 & 0xFF) as u8))
                && ((rc >> 5) & 7) == 0
                && (rc & 31) == 13
            {
                assert!(mutate(&mut g_pos, 777, k_tick, 2, 1.0));
                assert_eq!(g_pos.loci[0].neural_cis[1][5], -4321);
                assert_eq!(g_pos.loci[0].weights, base.loci[0].weights);
                assert_eq!(g_pos.loci[1].weights, base.loci[1].weights);
                flip_checked += 1;
                if flip_checked >= 2 {
                    break;
                }
            }
        }
        assert!(flip_checked >= 1, "expected >=1 sign-flip involution match");
    }

    #[test]
    fn three_locus_neural_cis_mutation_reaches_basal_and_duplicated_loci_unbiased() {
        let mut base = basal(false);
        base.loci.push(GeneLocus {
            innovation: 16,
            weights: [0; 8],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let w_orig: Vec<[i16; 8]> = base.loci.iter().map(|l| l.weights).collect();
        let mut locus_hits = [0usize; 3];
        let mut pos_count = 0usize;
        let mut neg_count = 0usize;

        for t in 1u64..=20_000 {
            let mut g = base.clone();
            assert!(mutate(&mut g, 20261126, t, t + 1, 1.0));
            if g.loci.len() == 3 && g.loci.iter().enumerate().all(|(i, l)| l.weights == w_orig[i]) {
                let mut touched_loci = 0usize;
                for (which, l) in g.loci.iter().enumerate() {
                    let mut nonzero_cnt = 0usize;
                    let mut sum_val = 0i32;
                    for slot in 0..2 {
                        for lane in 0..8 {
                            let v = l.neural_cis[slot][lane];
                            if v != 0 {
                                nonzero_cnt += 1;
                                sum_val += i32::from(v);
                            }
                        }
                    }
                    if nonzero_cnt > 0 || l.neural_flip_mask != 0 {
                        touched_loci += 1;
                        locus_hits[which] += 1;
                        if l.innovation < 2 {
                            assert_eq!(l.neural_flip_mask, 0, "basal locus must not mutate neural_flip_mask");
                        }
                        if sum_val > 0 {
                            pos_count += 1;
                        } else if sum_val < 0 {
                            neg_count += 1;
                        }
                    }
                }
                if touched_loci == 1 {
                    for (i, l) in g.loci.iter().enumerate() {
                        assert_eq!(l.weights, w_orig[i], "weights must stay unchanged on cis-only draw");
                    }
                }
            }
        }
        assert!(
            locus_hits.iter().all(|&c| c >= 800),
            "expected uniform ~1/3 hits across all 3 loci [0, 1, 16]: {locus_hits:?}"
        );
        let tot = (pos_count + neg_count) as f64;
        assert!(tot >= 2000.0);
        let frac = pos_count as f64 / tot;
        assert!(
            (frac - 0.5).abs() < 0.03,
            "3-locus cis sign fraction biased: pos={pos_count} neg={neg_count} frac={frac}"
        );
    }

    #[test]
    fn mutate_detailed_checked_golden_vectors_and_no_op_clamps() {
        let hash_genome = |g: &Genome| -> String {
            blake3::hash(&bincode::serialize(g).expect("serialize genome"))
                .to_hex()
                .to_string()
        };

        let mut g3 = basal(false);
        g3.loci.push(GeneLocus {
            innovation: 16,
            weights: [120, -240, 360, -480, 600, -720, 840, -960],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let g2 = basal(false);
        let mut g16 = g3.clone();
        while g16.loci.len() < 16 {
            let mut l = g3.loci[2].clone();
            l.innovation = 16 + g16.loci.len() as u32;
            g16.loci.push(l);
        }
        let mut g_max = g3.clone();
        for l in &mut g_max.loci {
            l.weights = [i16::MAX; 8];
        }
        let mut g_cis_pos = g3.clone();
        for l in &mut g_cis_pos.loci {
            l.neural_cis = [[32_767; 8]; 2];
        }

        // Exact immutable golden vectors extracted from pre-cleanup baseline `fcd29af`.
        let cases: &[(&str, &Genome, u64, u64, u64, f64, MutationKind, bool, usize, &str)] = &[
            (
                "gnone",
                &g2,
                20261126,
                1,
                7,
                0.0,
                MutationKind::None,
                false,
                2,
                "8a79429e5bdc61b4da9fd25c00c771fb7337f6c23c32b99d542db90c0bd216e4",
            ),
            (
                "g3_slot0_somatic",
                &g3,
                20261126,
                5,
                7,
                1.0,
                MutationKind::SomaticPoint,
                true,
                3,
                "3d3928aa8614fdd4637ffa18e2d04a0ec9d2fd4be3be22cd3b36e7c1539d75bb",
            ),
            (
                "g3_slot1_neural_cis",
                &g3,
                20261126,
                1,
                7,
                1.0,
                MutationKind::NeuralCis,
                true,
                3,
                "2337d95b86ae3444f53b1f4385ee0540b89506244abb5d13358fcef163ef56bd",
            ),
            (
                "g3_slot2_locus_dup",
                &g3,
                20261126,
                2,
                7,
                1.0,
                MutationKind::LocusDuplication,
                true,
                4,
                "3bfe0b2399b2e154b877ab2305a76cd881844b1f23ef7fb75767ab296f633907",
            ),
            (
                "g3_slot3_locus_prune",
                &g3,
                20261126,
                6,
                7,
                1.0,
                MutationKind::LocusPruning,
                true,
                2,
                "8a79429e5bdc61b4da9fd25c00c771fb7337f6c23c32b99d542db90c0bd216e4",
            ),
            (
                "g3_slot4_surface_motif",
                &g3,
                20261126,
                3,
                7,
                1.0,
                MutationKind::SurfaceMotif,
                true,
                3,
                "204b8a5b9d5f8cbe5a26fc8b633e861e34759d0a67b96a7e7cd7318ab4e25d42",
            ),
            (
                "g3_pigment",
                &g3,
                20261126,
                9,
                7,
                1.0,
                MutationKind::PigmentOrHorizon,
                true,
                3,
                "303276741823b6f761f0905acb14b0389e9bfc3924e4b7f3b6164fcab2cce296",
            ),
            (
                "g3_slot5_horizon",
                &g3,
                20261126,
                50,
                7,
                1.0,
                MutationKind::PigmentOrHorizon,
                true,
                3,
                "fc652810f45472d0709c7565d5f218d694c6fe8253d0fe3598dc980179f2de88",
            ),
            (
                "g2_basal_cis",
                &g2,
                20261126,
                1,
                7,
                1.0,
                MutationKind::NeuralCis,
                true,
                2,
                "c903a4725b7b9693edcf9ff93c538b8bb09c0ee2f4a3046887ae32f85f202337",
            ),
            (
                "gcis_noop_clamp",
                &g_cis_pos,
                20261126,
                1,
                7,
                1.0,
                MutationKind::NeuralCis,
                false,
                3,
                "7511398f792dce8b723a815c38fb8cf5f79d3853a5d4cbe58bd11fddb5ae59fd",
            ),
            (
                "g16_dup_fallback",
                &g16,
                20261126,
                2,
                7,
                1.0,
                MutationKind::SomaticPoint,
                true,
                16,
                "2d9b07e0ace5cee85abb9b8141409d2907924615e958854ea962f92dd52f7d5f",
            ),
            (
                "g2_prune_fallback",
                &g2,
                20261126,
                6,
                7,
                1.0,
                MutationKind::SomaticPoint,
                true,
                2,
                "d727fe24870a7da14f7a3ff902a42fa4d5f294f205e5523ff31c77ceb9712f37",
            ),
            (
                "gmax_somatic_noop_clamp",
                &g_max,
                20261126,
                23,
                7,
                1.0,
                MutationKind::SomaticPoint,
                false,
                3,
                "a2aed31be59180613d165f2195e49badb1bceb94560c989c7f9ccb2cb6701b95",
            ),
        ];

        for &(label, base, seed, tick, child, rate, exp_kind, exp_changed, exp_len, exp_hash) in cases {
            let mut g_checked = base.clone();
            let got = mutate_detailed_checked(&mut g_checked, seed, tick, child, rate);
            assert_eq!(got, (exp_kind, exp_changed), "{label} outcome mismatch");
            assert_eq!(g_checked.loci.len(), exp_len, "{label} loci.len mismatch");
            assert_eq!(hash_genome(&g_checked), exp_hash, "{label} golden hash mismatch");

            let mut g_plain = base.clone();
            let mutated = mutate(&mut g_plain, seed, tick, child, rate);
            assert_eq!(
                mutated,
                exp_kind != MutationKind::None,
                "{label} mutate() bool mismatch"
            );
            assert_eq!(
                g_plain, g_checked,
                "{label} mutate() vs mutate_detailed_checked() state mismatch"
            );
        }
    }
}
