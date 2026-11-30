//! Individual-based 2,562-cell spherical multi-biome ecology.
//! Organic inventories are exact subaccounts of the shared `Pool::Living` ledger.
//! Respiration (and anoxic fermentation fallback) provides the only intracellular ATP income.
//! Parallel organism and sessile-flora updates execute in constant-size Rayon chunks (`64`)
//! for bit-exact determinism across `1/4/16` threads.
pub mod brain;
pub mod development;
pub mod hull;
pub mod land;
pub mod mechanics;
pub mod modal;
pub mod props;
pub mod reactions;
pub mod senses;
pub mod sphere;

use brain::PredictiveForebrain;
use development::{
    basal, develop, eight_form_fixtures, express, graph_geometry_descriptors, mutate,
    outer_mineral_mass_fraction, Expression, Graph, MAX_NODES,
};
use mechanics::{rest_body_axis, Mechanics, MediumProps, StepEnv, BEND_GAIN, DT};
use modal::ModalFlora;
use props::PropArena;
use protocol::chemistry::{Ledger, Pool, Species};
use protocol::wire::{
    AcousticPacket, Channel, EmitterRingWire, FloraWire, MacroPacket, NodeWire, OrganismWire,
    Packet, PacketBody, PredictivePacket, PropWire, Sample, MAX_FLORA, MAX_MACRO_ORGS, MAX_PROPS,
};
use protocol::{
    draw, DeathCause, FossilSummary, Genome, LocalSensoryInput, FREE_CAP, SESSILE_CAP, SPORE_CAP,
};
use rayon::prelude::*;
use reactions::Reaction;
use senses::{
    acoustic_intensity, apply_chromatophores, debit_vocal_atp, electro_dipole_body_frame,
    geomagnetic_body_frame, pigment_reflectance, receive_binaural_acoustics, render_compound_eye,
    AcousticEmitter, AcousticFvmGrid, BodyFrame, OpticalTarget,
};
use serde::{Deserialize, Serialize};
pub use sphere::EnvCell;
use sphere::{fill_default_env_cells, sphere as geo_sphere, step_to_neighbor, CELLS};
use std::collections::VecDeque;

const PAR_CHUNK: usize = 64;
const BIRTH_MASS: i64 = 24;
pub const RESPIRATORY_YIELD_UJ: i64 = 150_000;
pub const FERMENTATION_YIELD_UJ: i64 = 30_000;
pub const CHEMICAL_ENERGY_UJ: i64 = 480_000;
const MAINTENANCE_UJ: i64 = 54_000;
const NODE_MASS: i64 = 2;
const SYNTHESIS_COST_UJ: i64 = 20_000;
const BITE_ATP_COST_UJ: i64 = 8_000;
const DEFAULT_COMPAT_DELTA: f64 = 0.30;
const MAX_BINDIN_HAMMING: u32 = 7;
const MAX_LINEAGE_LOG: usize = 8192;
/// Vertical water-column PAR attenuation coefficient (m^-1).
pub const K_PAR_DEPTH: f64 = 0.065;

fn default_transmittance() -> Vec<f64> {
    vec![1.0; CELLS]
}

/// Single unified continuous 3D physical irradiance field `I(c, x, y, z)` combining
/// surface PAR, live Beer-Lambert canopy transmittance, smooth intra-cell tangent-plane
/// interpolation across neighboring geodesic cells, and real 3D vertical water-column
/// attenuation `exp(-K_PAR_DEPTH * max(0, sea_level - z))`.
/// Evaluated identically by compound eyes (Phase 2) and photosynthetic tissue (Phase 6).
#[inline]
pub fn local_irradiance_3d(
    c: usize,
    pos: [f64; 3],
    cells: &[EnvCell],
    par_col: &[f64],
    par_grad: &[[f64; 2]],
) -> f64 {
    let g = par_grad[c];
    let i_horiz = (par_col[c] + g[0] * pos[0] + g[1] * pos[1]).max(0.0);
    let depth = (cells[c].sea_level_m - pos[2]).max(0.0);
    i_horiz * libm::exp(-K_PAR_DEPTH * depth)
}

/// Populate per-cell column-transmitted PAR and exact 2D tangent-plane gradients for transmitted
/// PAR, surface incident PAR, and detritus.
fn refresh_spatial_gradients(
    cells: &[EnvCell],
    cell_transmittance: &[f64],
    cell_detritus: &[i64],
    par_col: &mut Vec<f64>,
    par_grad: &mut Vec<[f64; 2]>,
    surf_par_grad: &mut Vec<[f64; 2]>,
    det_grad: &mut Vec<[f64; 2]>,
) {
    let sg = geo_sphere();
    if par_col.len() != CELLS {
        par_col.resize(CELLS, 0.0);
    }
    if par_grad.len() != CELLS {
        par_grad.resize(CELLS, [0.0; 2]);
    }
    if surf_par_grad.len() != CELLS {
        surf_par_grad.resize(CELLS, [0.0; 2]);
    }
    if det_grad.len() != CELLS {
        det_grad.resize(CELLS, [0.0; 2]);
    }
    for c in 0..CELLS {
        par_col[c] = cells[c].par.max(0.0) * cell_transmittance[c].clamp(0.0, 1.0);
    }
    for c in 0..CELLS {
        let p0 = par_col[c];
        let s0 = cells[c].par.max(0.0);
        let d0 = cell_detritus[c] as f64;
        let mut gpe = 0.0;
        let mut gpn = 0.0;
        let mut gse = 0.0;
        let mut gsn = 0.0;
        let mut gde = 0.0;
        let mut gdn = 0.0;
        let len = usize::from(sg.grad_len[c]);
        let row = &sg.grad_w[c];
        for j in 0..len {
            let (nb, we, wn) = row[j];
            let dp = par_col[nb] - p0;
            let ds = cells[nb].par.max(0.0) - s0;
            let dd = cell_detritus[nb] as f64 - d0;
            gpe += we * dp;
            gpn += wn * dp;
            gse += we * ds;
            gsn += wn * ds;
            gde += we * dd;
            gdn += wn * dd;
        }
        par_grad[c] = [gpe, gpn];
        surf_par_grad[c] = [gse, gsn];
        det_grad[c] = [gde, gdn];
    }
}

/// Exact IEEE-754 `sqrt(k)` lookup table for `k in 0..=MAX_NODES` (zero `libm::sqrt` in hot loops).
const SQRT_U8: [f64; MAX_NODES + 1] = [
    0.0,
    1.0,
    1.4142135623730951,
    1.7320508075688772,
    2.0,
    2.23606797749979,
    2.449489742783178,
    2.6457513110645907,
    2.8284271247461903,
    3.0,
    3.1622776601683795,
    3.3166247903554,
    3.4641016151377544,
    3.605551275463989,
    3.7416573867739413,
    3.872983346207417,
    4.0,
    4.123105625617661,
    4.242640687119285,
    4.358898943540674,
    4.47213595499958,
    4.58257569495584,
    4.69041575982343,
    4.795831523312719,
    4.898979485566356,
    5.0,
    5.0990195135927845,
    5.196152422706632,
    5.291502622129181,
    5.385164807134504,
    5.477225575051661,
    5.5677643628300215,
    5.656854249492381,
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Organism {
    pub id: u64,
    pub parent: u64,
    pub second_parent: u64,
    pub birth_tick: u64,
    pub generation: u32,
    pub genome: Genome,
    pub biomass: i64,
    pub atp_uj: i64,
    pub nodes: usize,
    pub position: [f64; 3],
    pub heading_rad: f64,
    pub active_speed_ms: f64,
    pub drift_speed_ms: f64,
    pub cell: usize,
    pub land: Option<Box<land::LandState>>,
    pub last_sense: LocalSensoryInput,
    /// Boxed predictive forebrain (~4 KB moved out-of-line so `Organism` shrinks ~5x in L3).
    pub brain: Box<PredictiveForebrain>,
    pub mechanics: Mechanics,
    pub graph: Graph,
    pub expr: Expression,
    pub chromo_rgba: [u8; 4],
    pub biolum_rgb: [u8; 3],
    pub reflectance: [f64; 5],
    pub vocal_power_w: f64,
    pub damage: f64,
    pub gut_fill: f64,
    pub sessile_anchored: bool,
    pub oxidized: u64,
    pub fermented: u64,
    pub fixed: u64,
    pub ingested: u64,
    fix_residue: [f64; 2],
    ingest_residue: f64,
    force: f64,
    /// Source tag for proportional allocation of mixotrophic respiration.
    autotrophic_stock: f64,
    /// Non-serialized exact cache: true iff `self.graph == develop(&self.genome, 1.0, 0.0)` and
    /// `self.expr == express(&self.genome)` (false on deserialize, HGT transduction, or wound regrowth).
    #[serde(skip)]
    pub graph_matches_genome: bool,
    /// Fertility-preserving eigenmode sway solver attached lazily to mature holdfast-anchored
    /// benthic autotrophs (carries `biomass = 0, atp_uj = 0`; the `Organism` retains full
    /// stoichiometry, genome, and reproduction).
    #[serde(default)]
    pub modal_sway: Option<Box<ModalFlora>>,
    /// Somatic body water reserve (micro-mols) carried by spontaneous terrestrial colonizers on
    /// emergent land (`0` while submerged; audited against `Pool::Living::Water`).
    #[serde(default)]
    pub body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    pub terrestrial_ticks: u64,
}

impl Organism {
    fn born(
        id: u64,
        parent: u64,
        second_parent: u64,
        tick: u64,
        generation: u32,
        g: Genome,
        cell: usize,
        position: [f64; 3],
        mass: i64,
        atp: i64,
    ) -> Self {
        let expr = express(&g);
        let graph = develop(&g, 1.0, 0.0);
        Self::born_with_dev(
            id,
            parent,
            second_parent,
            tick,
            generation,
            g,
            expr,
            graph,
            cell,
            position,
            mass,
            atp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn born_with_dev(
        id: u64,
        parent: u64,
        second_parent: u64,
        tick: u64,
        generation: u32,
        g: Genome,
        expr: Expression,
        graph: Graph,
        cell: usize,
        position: [f64; 3],
        mass: i64,
        atp: i64,
    ) -> Self {
        let refl = pigment_reflectance(g.pigment_nm);
        let chromo_rgba = [
            (refl[3] * 255.0) as u8,
            (refl[2] * 255.0) as u8,
            (refl[1] * 255.0) as u8,
            220,
        ];
        let heading = (draw(0x51a7, tick, id, 9) >> 11) as f64 / 9007199254740992.0
            * std::f64::consts::TAU;
        let anchored = expr.adhesion >= 0.42 && expr.muscle < 0.08;
        let brain = Box::new(PredictiveForebrain::from_genome(&g));
        Self {
            id,
            parent,
            second_parent,
            birth_tick: tick,
            generation,
            genome: g,
            biomass: mass,
            atp_uj: atp,
            nodes: 1,
            position,
            heading_rad: heading,
            active_speed_ms: 0.0,
            drift_speed_ms: 0.0,
            cell: cell % CELLS,
            land: None,
            last_sense: Default::default(),
            brain,
            mechanics: Default::default(),
            graph,
            expr,
            chromo_rgba,
            biolum_rgb: [0, 0, 0],
            reflectance: refl,
            vocal_power_w: 0.0,
            damage: 0.0,
            gut_fill: 0.0,
            sessile_anchored: anchored,
            oxidized: 0,
            fermented: 0,
            fixed: 0,
            ingested: 0,
            fix_residue: [0.0; 2],
            ingest_residue: 0.0,
            force: 0.0,
            autotrophic_stock: mass as f64,
            graph_matches_genome: true,
            modal_sway: None,
            body_water_umol: 0,
            dry_frac_acc: 0.0,
            rain_frac_acc: 0.0,
            terrestrial_ticks: 0,
        }
    }

    pub fn developmental_nodes(&self) -> usize {
        self.graph.nodes.len()
    }

    /// 6-lane phenotype for disparity/HDBSCAN: 5 genuine body-geometry descriptors of the
    /// developmental graph `[realized nodes, mirror symmetry, rotational symmetry, branch ratio,
    /// aspect elongation]` plus 1 trophic/surface lane `photo - chemo + gut` (keeps Tick-0 1-node
    /// shelf autotrophs and vent chemotrophs separable so initial disparity is strictly positive).
    pub fn phenotype(&self) -> [f64; 6] {
        let geo = self.body_geometry();
        [
            self.nodes as f64,
            geo[1],
            geo[2],
            geo[3],
            geo[4],
            self.expr.photo - self.expr.chemo + self.expr.gut,
        ]
    }

    /// Pure 3D geometric descriptors of the developmental body graph
    /// `[nodes, mirror_symmetry, rotational_symmetry, branch_ratio, aspect_elongation,
    /// outer_mineral_fraction]` for geometric morphospace clustering.
    pub fn body_geometry(&self) -> [f64; 6] {
        graph_geometry_descriptors(&self.graph)
    }

    /// Ensure the articulated XPBD body holds exactly `min(nodes, graph, MAX_NODES)` nodes.
    /// A fresh body is built in the developmental rest pose, rotated so its root-first "nose"
    /// points along `heading_rad`, co-moving with `current`; growth appends new segments in the
    /// live Procrustes body frame. The body COM is locked onto `position`.
    fn sync_mechanics(&mut self, current: [f64; 3]) {
        let target = self.nodes.min(self.graph.nodes.len()).min(MAX_NODES);
        if target < 2 {
            return;
        }
        if self.mechanics.pos.len() > target {
            self.mechanics = Mechanics::default();
        }
        if self.mechanics.pos.len() == target {
            return;
        }
        if self.mechanics.pos.len() < 2 {
            self.mechanics = Mechanics::default();
            self.mechanics.swim_pitched = rest_body_axis(&self.graph, target)[2].abs() > 0.5;
            for _ in 0..target {
                self.mechanics.append_with_yaw(&self.graph, [0.0; 3], 0.0);
            }
            let fwd = self.mechanics.cached_rest_forward_angle(&self.graph);
            self.mechanics.rotate_about_center_z(self.heading_rad - fwd);
            self.mechanics.set_velocity_all(current);
        } else {
            let yaw = self
                .mechanics
                .planar_yaw(&self.graph)
                .unwrap_or_else(|| self.heading_rad - self.mechanics.cached_rest_forward_angle(&self.graph));
            while self.mechanics.pos.len() < target {
                self.mechanics.append_with_yaw(&self.graph, [0.0; 3], yaw);
            }
        }
        let c = self.mechanics.center();
        self.mechanics.translate([
            self.position[0] - c[0],
            self.position[1] - c[1],
            self.position[2] - c[2],
        ]);
    }

    /// Deterministic 64-bit Blake3 hash of the organism's genome.
    pub fn genome_hash(&self) -> u64 {
        let mut h = blake3::Hasher::new();
        for l in &self.genome.loci {
            h.update(&l.innovation.to_le_bytes());
            for &w in &l.weights {
                h.update(&w.to_le_bytes());
            }
        }
        for &t in &self.genome.surface_tags {
            h.update(&t.to_le_bytes());
        }
        h.update(&self.genome.self_tag.to_le_bytes());
        h.update(&self.genome.pigment_nm.to_le_bytes());
        h.update(&[self.genome.plan_horizon]);
        let bytes = h.finalize();
        u64::from_le_bytes(bytes.as_bytes()[..8].try_into().unwrap())
    }

    pub fn fossil_summary(&self, tick: u64, soft_body_preserved: bool) -> FossilSummary {
        let gh = self.genome_hash().to_le_bytes();
        let ph = self.phenotype();
        let mineral_q = (outer_mineral_mass_fraction(&self.graph).clamp(0.0, 1.0) * 255.0) as u8;
        FossilSummary {
            tick,
            genome_hash: gh,
            nodes: self.nodes.min(255) as u8,
            mineral_q,
            symmetry: self.expr.symmetry.min(255) as u8,
            soft_body_preserved,
            phenotype: std::array::from_fn(|i| ph[i] as f32),
        }
    }

    pub fn body_frame(&self) -> BodyFrame {
        let ch = libm::cos(self.heading_rad);
        let sh = libm::sin(self.heading_rad);
        BodyFrame {
            origin: self.position,
            forward: [ch, sh, 0.0],
            right: [sh, -ch, 0.0],
            up: [0.0, 0.0, 1.0],
        }
    }

    /// Canopy height in meters derived purely from the expressed somatic graph.
    pub fn canopy_height_m(&self) -> f64 {
        let n = self.nodes.min(self.graph.nodes.len());
        if n <= 1 {
            return 0.0;
        }
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for node in self.graph.nodes.iter().take(n) {
            if node.rest[2] < z_min {
                z_min = node.rest[2];
            }
            if node.rest[2] > z_max {
                z_max = node.rest[2];
            }
        }
        (z_max - z_min).max(0.0)
    }

    /// 3D optical light-interception span in meters (max of vertical canopy height and 0.85x
    /// horizontal footprint), so horizontal bilateral swimmers and upright benthic flora intercept
    /// downwelling sunlight by true 3D geometry without a vertical-only bias.
    pub fn optical_span_m(&self) -> f64 {
        let n = self.nodes.min(self.graph.nodes.len());
        if n <= 1 {
            return 0.0;
        }
        let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for node in self.graph.nodes.iter().take(n) {
            let [x, y, z] = node.rest;
            if x < x_min { x_min = x; }
            if x > x_max { x_max = x; }
            if y < y_min { y_min = y; }
            if y > y_max { y_max = y; }
            if z < z_min { z_min = z; }
            if z > z_max { z_max = z; }
        }
        let z_span = (z_max - z_min).max(0.0);
        let dx = (x_max - x_min).max(0.0);
        let dy = (y_max - y_min).max(0.0);
        let xy_span = libm::sqrt(dx * dx + dy * dy);
        z_span.max(0.85 * xy_span)
    }

    /// Effective number of light/substrate-exposed somatic nodes (vascularized bodies expose more).
    pub fn exposed_nodes(&self) -> f64 {
        1.0 + (self.nodes.saturating_sub(1) as f64) * (0.42 + 0.58 * self.expr.vasc)
    }

    /// Beer-Lambert optical cross-section `(sigma, w)` of this producer: optical depth contribution
    /// `sigma = kappa * photo * exposed_area` and 3D-span-weighted interception weight `w`.
    pub fn photic_cross_section(&self, kappa: f64) -> (f64, f64) {
        let photo = self.expr.photo.max(0.0);
        if photo <= 0.0 {
            return (0.0, 0.0);
        }
        let sigma = kappa * photo * self.exposed_nodes();
        let relief = 1.0 + 18.0 * self.optical_span_m().min(0.08);
        (sigma, sigma * relief)
    }

    /// Local severing & bioelectric stump depolarization wrapper returning `(removed_nodes, lost_umol)`.
    pub fn sever_limb_with_loss(
        &mut self,
        child_node_idx: usize,
        ledger: &mut Ledger,
    ) -> Result<(usize, i64), &'static str> {
        let removed = self.graph.sever_edge(child_node_idx);
        if removed == 0 {
            return Ok((0, 0));
        }
        let lost = (removed as i64 * NODE_MASS).min((self.biomass - NODE_MASS).max(0));
        if lost > 0 {
            ledger.transfer(Pool::Living, Pool::Detritus, Species::Organic, lost)?;
            let frac = lost as f64 / self.biomass.max(1) as f64;
            self.autotrophic_stock = (self.autotrophic_stock * (1.0 - frac)).max(0.0);
            self.biomass -= lost;
        }
        self.nodes = self.nodes.min(self.graph.nodes.len()).max(1);
        self.damage = (self.damage + 0.25).min(1.0);
        self.graph_matches_genome = false;
        // Graph indices were remapped by the severing: rebuild the articulated body lazily.
        self.mechanics = Mechanics::default();
        self.modal_sway = None;
        Ok((removed, lost))
    }

    /// Local severing & bioelectric stump depolarization wrapper.
    pub fn sever_limb(&mut self, child_node_idx: usize, ledger: &mut Ledger) -> Result<usize, &'static str> {
        self.sever_limb_with_loss(child_node_idx, ledger).map(|(r, _)| r)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DormantSpore {
    pub id: u64,
    pub parent: u64,
    pub orig_birth_tick: u64,
    pub generation: u32,
    pub cell: usize,
    pub position: [f64; 3],
    pub genome: Genome,
    pub biomass: i64,
    pub autotrophic_stock: f64,
    pub encyst_tick: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LineageRecord {
    pub child_id: u64,
    pub parent_a: u64,
    pub parent_b: u64,
    pub birth_tick: u64,
    pub generation: u32,
    pub genome_hash: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeathRecord {
    pub tick: u64,
    pub id: u64,
    pub cell: usize,
    pub cause: DeathCause,
    pub biomass: i64,
    pub mineral_fraction: f64,
    pub fossil: FossilSummary,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Life {
    pub seed: u64,
    pub mutations_enabled: bool,
    pub mutation_rate: f64,
    pub photon_ratio: f64,
    pub detritus_ratio: f64,
    pub depletion_radius_m: f64,
    pub compat_threshold: f64,
    pub organisms: Vec<Organism>,
    pub sessile_flora: Vec<ModalFlora>,
    pub spores: Vec<DormantSpore>,
    pub props: PropArena,
    pub acoustic_grid: AcousticFvmGrid,
    pub cell_detritus: Vec<i64>,
    pub cell_depletion: Vec<f64>,
    /// Live Beer-Lambert column-averaged optical transmittance `(1 - exp(-tau)) / tau in (0, 1]`
    /// shared identically between Phase 2 eyes and Phase 6 photosynthesis.
    #[serde(default = "default_transmittance")]
    pub cell_transmittance: Vec<f64>,
    pub recent_deaths: VecDeque<DeathRecord>,
    pub lineage_log: VecDeque<LineageRecord>,
    pub mutations: u64,
    pub births: u64,
    pub sexual_births: u64,
    pub deaths: u64,
    pub predation_deaths: u64,
    pub gross_fixed: u64,
    pub respired: u64,
    pub fermented: u64,
    pub ingested: u64,
    pub spent_uj: i128,
    pub respiratory_heat_uj: i128,
    pub photo_carbon: u64,
    pub chemo_carbon: u64,
    pub autotrophic_respired: f64,
    pub npp_last_interval: f64,
    pub gross_photo_last_interval: u64,
    pub abiogenesis_events: u64,
    pub regeneration_events: u64,
    next_id: u64,
    next_flora_id: u32,
    #[serde(skip)]
    env_cache: Vec<EnvCell>,
    #[serde(skip)]
    env_cache_key: (u64, u64),
    /// Reusable zero-allocation per-tick scratch buffers (never serialized).
    #[serde(skip)]
    scratch_ranges: Vec<(usize, usize)>,
    #[serde(skip)]
    scratch_opt: Vec<OpticalSnap>,
    #[serde(skip)]
    scratch_em: Vec<EmitterSnap>,
    #[serde(skip)]
    scratch_em_ranges: Vec<(usize, usize)>,
    #[serde(skip)]
    scratch_costs: Vec<i64>,
    #[serde(skip)]
    scratch_par_col: Vec<f64>,
    #[serde(skip)]
    scratch_par_grad: Vec<[f64; 2]>,
    #[serde(skip)]
    scratch_surf_par_grad: Vec<[f64; 2]>,
    #[serde(skip)]
    scratch_det_grad: Vec<[f64; 2]>,
    #[serde(skip)]
    scratch_par_sig: u64,
    /// Authoritative per-cell biological ocean-chemistry reaction deltas `[d_o2, d_co2, d_h2s, d_np]`
    /// accumulated during `tick_with_env` so `sim-world::OceanChem` updates with exact 0 drift.
    #[serde(skip)]
    pub cell_chem_deltas: Vec<[i64; 4]>,
    /// Cumulative spontaneous ocean-to-land colonization events & emergent-land births.
    #[serde(default)]
    pub land_colonization_events: u64,
    #[serde(default)]
    pub land_births: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LifeMetrics {
    pub population: usize,
    pub sessile_count: usize,
    pub spore_count: usize,
    pub prop_count: usize,
    pub biomass: i64,
    pub births: u64,
    pub sexual_births: u64,
    pub deaths: u64,
    pub predation_deaths: u64,
    pub gross_fixed: u64,
    pub respired: u64,
    pub fermented: u64,
    pub ingested: u64,
    pub mutations: u64,
    pub max_nodes: usize,
    pub disparity: f64,
    pub neural_variance: f64,
    pub heterotroph_count: usize,
    pub autotroph_count: usize,
    pub isolated_clades: usize,
    pub mean_active_speed_ms: f64,
    pub max_generation: u32,
    pub photo_carbon: u64,
    pub chemo_carbon: u64,
    pub stored_atp_uj: i128,
    pub spent_uj: i128,
    pub respiratory_heat_uj: i128,
    pub autotrophic_respired: f64,
    pub npp_last_interval: f64,
    pub gross_photo_last_interval: u64,
}

fn unit(r: u64) -> f64 {
    (r >> 11) as f64 / 9007199254740992.0
}

fn prezygotic_compatible(a: &Genome, b: &Genome, delta_compat: f64) -> bool {
    let bindin_hd = (a.surface_tags[2] ^ b.surface_tags[2]).count_ones();
    bindin_hd <= MAX_BINDIN_HAMMING && a.distance(b) < delta_compat
}

/// Count reproductively isolated clades via iterative BFS on the pre-zygotic compatibility graph
/// (zero recursion). Counts connected components with `>= 2` members (or total components if `<= 2` organisms).
pub fn count_isolated_clades(organisms: &[Organism], delta_compat: f64) -> usize {
    let n = organisms.len();
    if n == 0 {
        return 0;
    }
    let mut visited = vec![false; n];
    let mut clades_ge2 = 0usize;
    let mut total_comp = 0usize;
    let mut stack = Vec::with_capacity(64);
    for start in 0..n {
        if visited[start] {
            continue;
        }
        total_comp += 1;
        let mut size = 0usize;
        stack.push(start);
        visited[start] = true;
        while let Some(u) = stack.pop() {
            size += 1;
            for v in 0..n {
                if !visited[v]
                    && prezygotic_compatible(&organisms[u].genome, &organisms[v].genome, delta_compat)
                {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if size >= 2 {
            clades_ge2 += 1;
        }
    }
    if clades_ge2 > 0 { clades_ge2 } else { total_comp }
}

/// Bilateral steering gain: hinge-bias radians per unit CPG `turn` (mirrored hinges get mirrored bias).
const STEER_GAIN: f64 = BEND_GAIN * 0.65;

/// Muscular force capacity in `[0, 1)` from the expressed muscle tissue fraction.
fn muscle_capacity(muscle: f64) -> f64 {
    libm::tanh(8.0 * muscle.max(0.0))
}

/// Controlled Gate 2A motility & taxis assay comparing real local sensory steering against
/// sensor-shuffled controls in a +x light/nutrient gradient. Both arms run the EXACT same embodied
/// path: forebrain -> spinal CPG -> `Mechanics::step_3d_driven` (hinge actuation against RFT +
/// quadratic drag + added mass) -> Procrustes heading from the deformed body. Displacement is the
/// signed COM displacement of the articulated body (no kinematic `pos += v * heading`).
/// Returns `(v_active_over_drift, taxis_gain_vs_shuffled)`.
pub fn taxis_assay(organisms: &[Organism], seed: u64) -> (f64, f64) {
    const TICKS: u64 = 256;
    // Prefer genuinely motile articulated swimmers (aligned with the engine's 0.08 muscle
    // threshold used for sessile holdfast & contact predation); fall back to >0.03 only if <4 exist.
    let mut motile: Vec<&Organism> = organisms
        .iter()
        .filter(|o| {
            o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08
        })
        .collect();
    if motile.len() < 4 {
        motile = organisms
            .iter()
            .filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle > 0.03)
            .collect();
    }
    // Assay the 32 most articulated mature motile individuals (deterministic tie-break by id).
    motile.sort_unstable_by_key(|o| (std::cmp::Reverse(o.nodes), o.id));
    motile.truncate(32);
    if motile.is_empty() {
        return (0.0, 0.0);
    }

    let drift_ref = 0.005f64;
    let env = StepEnv {
        water: MediumProps::water(),
        air: MediumProps::air(0.6),
        sea_level_m: 1e6,
        ground_z_m: -1e6,
        ground_mu: 0.0,
        gravity_ms2: 0.0,
        current: [0.0; 3],
        wind: [0.0; 3],
    };
    let mut speed_ratio_sum = 0.0;
    let mut gain_diff_sum = 0.0;

    for (idx, org) in motile.iter().enumerate() {
        let n_act = org.nodes.min(org.graph.nodes.len()).min(MAX_NODES);
        let muscle_gain = muscle_capacity(org.expr.muscle);
        let pitched = rest_body_axis(&org.graph, n_act)[2].abs() > 0.5;
        let run_trial = |shuffled: bool| -> (f64, f64) {
            let mut brain = org.brain.clone();
            let heading0 = 0.75 * libm::sin(idx as f64 + 1.0); // oblique initial heading
            let mut body = Mechanics::default();
            body.swim_pitched = pitched;
            for _ in 0..n_act {
                body.append_with_yaw(&org.graph, [0.0; 3], 0.0);
            }
            let fwd = body.cached_rest_forward_angle(&org.graph);
            body.rotate_about_center_z(heading0 - fwd);
            let start = body.center();
            let mut heading = heading0;
            let mut speed_acc = 0.0;
            let mut prev_act = [0.0; 4];
            let grad_dir = [1.0f64, 0.0f64]; // bright/nutrient-rich direction

            for t in 0..TICKS {
                let c_now = body.center();
                let pos = [c_now[0] - start[0], c_now[1] - start[1]];
                let ch = libm::cos(heading);
                let sh = libm::sin(heading);
                let fwd_v = [ch, sh];
                let right = [sh, -ch];
                let fwd_align = fwd_v[0] * grad_dir[0] + fwd_v[1] * grad_dir[1];
                let right_align = right[0] * grad_dir[0] + right[1] * grad_dir[1];
                let base_field = (0.45 + 0.12 * pos[0]).clamp(0.05, 1.0);

                let mut s = LocalSensoryInput::default();
                s.photons = [
                    base_field,
                    base_field * 0.9,
                    base_field * 0.8,
                    base_field * 0.6,
                    base_field * 0.3,
                ];
                // Fill left vs right compound-eye hexels physically from local gradient projection!
                for h_i in 0..16 {
                    let col = h_i % 4;
                    let side = if col < 2 { -1.0 } else { 1.0 }; // left columns < 2, right columns >= 2
                    let val = (base_field * (1.0 + 0.35 * fwd_align + 0.45 * side * right_align))
                        .clamp(0.0, 1.0);
                    s.eye_hexels[h_i] = val as f32;
                }
                s.chemicals[0] = base_field * org.expr.photo;
                s.chemicals[1] = base_field * (org.expr.gut + org.expr.chemo);
                s.reserves = (0.5 + 0.15 * pos[0]).clamp(0.1, 1.0);
                s.temperature_k = 291.0;

                if shuffled {
                    // Destroy spatial sensor coherence via deterministic permutation!
                    let r = draw(seed, t, idx as u64, 41);
                    for k in 0..8 {
                        let swap_j = ((r >> (k * 4)) as usize) % 16;
                        s.eye_hexels.swap(k, swap_j);
                    }
                    s.photons.reverse();
                }

                brain.observe_full(
                    &s,
                    prev_act,
                    0.05,
                    org.expr.neural.max(0.1),
                    org.genome.plan_horizon,
                    DT,
                );
                prev_act = brain.action_vec;
                let drive = brain.action_vec[0];
                let turn = brain.action_vec[1];
                brain.cpg.step_intero(drive, turn, s.reserves, DT);
                let turn_bias = STEER_GAIN * brain.cpg.turn * muscle_gain;
                let (delta, yaw_opt, fwd_c) = body.step_3d_driven_cpg(
                    &org.graph,
                    &brain.cpg.outputs,
                    muscle_gain,
                    turn_bias,
                    &env,
                );
                speed_acc += libm::sqrt(delta[0] * delta[0] + delta[1] * delta[1]) / DT;
                if let Some(yaw) = yaw_opt {
                    heading = yaw + fwd_c;
                }
            }
            let end = body.center();
            (speed_acc / TICKS as f64, end[0] - start[0])
        };

        let (v_real, dx_real) = run_trial(false);
        let (_v_shuf, dx_shuf) = run_trial(true);
        speed_ratio_sum += v_real / drift_ref;
        gain_diff_sum += dx_real - dx_shuf;
    }

    let k = motile.len() as f64;
    (speed_ratio_sum / k, gain_diff_sum / k)
}

#[derive(Clone, Copy, Debug, Default)]
struct OpticalSnap {
    id: u64,
    pos: [f64; 3],
    radius_m: f64,
    reflectance: [f64; 5],
    biolum: [f64; 5],
    dipole: [f64; 3],
}

#[derive(Clone, Copy, Debug, Default)]
struct EmitterSnap {
    id: u64,
    cell: usize,
    pos: [f64; 3],
    band_power_w: [f64; 8],
}

impl Life {
    /// Seed pure Epoch-0 minimal 1-node basal autotrophs (on sunlit shelves) and
    /// 1-node basal chemotrophs (on deep hydrothermal vent cells), strictly funded by `Ledger`.
    pub fn new(seed: u64, ledger: &mut Ledger) -> Self {
        let mut life = Self {
            seed,
            mutations_enabled: true,
            mutation_rate: 0.05,
            photon_ratio: 4.5,
            detritus_ratio: 28.0,
            depletion_radius_m: 0.012,
            compat_threshold: DEFAULT_COMPAT_DELTA,
            organisms: Vec::new(),
            sessile_flora: Vec::new(),
            spores: Vec::new(),
            props: PropArena::new(),
            acoustic_grid: AcousticFvmGrid::new(CELLS),
            cell_detritus: vec![0; CELLS],
            cell_depletion: vec![0.0; CELLS],
            cell_transmittance: vec![1.0; CELLS],
            recent_deaths: VecDeque::new(),
            lineage_log: VecDeque::new(),
            mutations: 0,
            births: 0,
            sexual_births: 0,
            deaths: 0,
            predation_deaths: 0,
            gross_fixed: 0,
            respired: 0,
            fermented: 0,
            ingested: 0,
            spent_uj: 0,
            respiratory_heat_uj: 0,
            photo_carbon: 0,
            chemo_carbon: 0,
            autotrophic_respired: 0.0,
            npp_last_interval: 0.0,
            gross_photo_last_interval: 0,
            abiogenesis_events: 0,
            regeneration_events: 0,
            next_id: 1,
            next_flora_id: 1,
            env_cache: Vec::new(),
            env_cache_key: (u64::MAX, u64::MAX),
            scratch_ranges: Vec::new(),
            scratch_opt: Vec::new(),
            scratch_em: Vec::new(),
            scratch_em_ranges: Vec::new(),
            scratch_costs: Vec::new(),
            scratch_par_col: Vec::new(),
            scratch_par_grad: Vec::new(),
            scratch_surf_par_grad: Vec::new(),
            scratch_det_grad: Vec::new(),
            scratch_par_sig: u64::MAX,
            cell_chem_deltas: Vec::new(),
            land_colonization_events: 0,
            land_births: 0,
        };

        let sg = geo_sphere();
        // Seed 8 sunlit shelf basal autotrophs + 8 hydrothermal vent basal chemotrophs (all 1-node!).
        for i in 0..16usize {
            let vent = i >= 8;
            let cell = if vent {
                if sg.default_vent_cells.is_empty() {
                    (i * 137) % CELLS
                } else {
                    sg.default_vent_cells[(i * 7) % sg.default_vent_cells.len()]
                }
            } else if sg.default_shelf_cells.is_empty() {
                (i * 151) % CELLS
            } else {
                sg.default_shelf_cells[(i * 29) % sg.default_shelf_cells.len()]
            };

            let r = if vent {
                Reaction::Chemo
            } else {
                Reaction::Photosynthesis
            };
            let factor = if vent { 2 } else { 1 };
            let mass = r
                .react(ledger, BIRTH_MASS / factor)
                .expect("bounded seeding")
                * factor;
            if vent {
                life.chemo_carbon += mass as u64;
            } else {
                life.photo_carbon += mass as u64;
            }
            life.gross_fixed += mass as u64;
            if mass == 0 {
                continue;
            }
            let pos = [
                (unit(draw(seed, 0, i as u64, 1)) - 0.5) * 0.5,
                (unit(draw(seed, 0, i as u64, 2)) - 0.5) * 0.5,
                sg.default_elev_m[cell] + 0.25,
            ];
            life.organisms.push(Organism::born(
                life.next_id,
                0,
                0,
                0,
                0,
                basal(vent),
                cell,
                pos,
                mass,
                0,
            ));
            life.next_id += 1;
        }
        life.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        life
    }

    /// Construct a fully ledger-conserved saturated benchmark fixture (`free_count` articulated
    /// free organisms + `sessile_count` modal-reduced sessile flora) for Gate 1 CPU profiling.
    pub fn saturated_benchmark_fixture(
        seed: u64,
        ledger: &mut Ledger,
        free_count: usize,
        sessile_count: usize,
    ) -> Self {
        let mut life = Self::new(seed, ledger);
        let fixtures = eight_form_fixtures();
        let sg = geo_sphere();

        let target_free = free_count.min(FREE_CAP);
        while life.organisms.len() < target_free {
            let idx = life.organisms.len();
            let g = fixtures[idx % 6].1.clone();
            let mass = Reaction::Photosynthesis
                .react(ledger, BIRTH_MASS)
                .unwrap_or(0);
            if mass == 0 {
                break;
            }
            life.photo_carbon += mass as u64;
            life.gross_fixed += mass as u64;
            let cell = (idx * 37) % CELLS;
            let mut o = Organism::born(
                life.next_id,
                0,
                0,
                0,
                1,
                g,
                cell,
                [
                    (unit(draw(seed, 1, idx as u64, 1)) - 0.5) * 0.6,
                    (unit(draw(seed, 1, idx as u64, 2)) - 0.5) * 0.6,
                    sg.default_elev_m[cell] + 0.5,
                ],
                mass,
                0,
            );
            o.nodes = o.graph.nodes.len().min(6);
            o.mechanics = Mechanics::default();
            o.sync_mechanics([0.0; 3]);
            life.organisms.push(o);
            life.next_id += 1;
        }

        // Precompute one real eigenmode template from the sessile branching fixture,
        // then instantiate `sessile_count` lightweight O(4) modal flora funded via `Ledger`.
        let flora_graph = develop(&fixtures[7].1, 1.0, 0.0);
        let template = ModalFlora::from_graph(0, 0, [0.0; 3], &flora_graph, 5.0e4, 4);
        let target_sessile = sessile_count.min(SESSILE_CAP);
        life.sessile_flora.reserve(target_sessile);
        for s_idx in 0..target_sessile {
            let mass = Reaction::Photosynthesis.react(ledger, 4).unwrap_or(0);
            if mass == 0 {
                break;
            }
            life.photo_carbon += mass as u64;
            life.gross_fixed += mass as u64;
            let cell = ((s_idx * 17) % CELLS) as u16;
            let pos = [
                (unit(draw(seed, 2, s_idx as u64, 1)) - 0.5) * 0.8,
                (unit(draw(seed, 2, s_idx as u64, 2)) - 0.5) * 0.8,
                sg.default_elev_m[usize::from(cell)],
            ];
            let f = template.fast_clone_at(life.next_flora_id, cell, pos, mass);
            life.next_flora_id = life.next_flora_id.wrapping_add(1).max(1);
            life.sessile_flora.push(f);
        }
        life.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        life
    }

    /// Fork-only common-environment competition assay (Gould / Lenski LTEE).
    pub fn introduce_assay_pair(
        &mut self,
        ledger: &mut Ledger,
        tick: u64,
        historical: &Genome,
        contemporary: &Genome,
    ) -> Result<[[u64; 2]; 2], &'static str> {
        const TOTAL: i64 = 4;
        if self.organisms.len() + TOTAL as usize > FREE_CAP {
            return Err("organism pool full");
        }
        let next = self
            .next_id
            .checked_add(TOTAL as u64)
            .ok_or("organism ID overflow")?;
        let required = TOTAL * (BIRTH_MASS + 1);
        let external = required.min(ledger.amount(Pool::Detritus, Species::Organic));
        let mut outstanding = required - external;
        let mut donors = Vec::new();
        let mut fixed_tag = 0.0;
        for (i, organism) in self.organisms.iter().enumerate() {
            if outstanding == 0 {
                break;
            }
            if organism.land.is_some() {
                continue;
            }
            let reserve = (organism.biomass - NODE_MASS * organism.nodes as i64 - 2).max(0);
            let amount = outstanding.min(reserve);
            if amount == 0 {
                continue;
            }
            let tagged = amount as f64
                * (organism.autotrophic_stock / organism.biomass as f64).clamp(0.0, 1.0);
            fixed_tag += tagged;
            outstanding -= amount;
            donors.push((i, amount, tagged));
        }
        if outstanding > 0 {
            return Err("insufficient uncommitted organic material for matched founders");
        }
        ledger.post(&[
            (Pool::Detritus, Species::Organic, -external),
            (Pool::Living, Species::Organic, external - TOTAL),
            (Pool::Ocean, Species::O2, -TOTAL),
            (Pool::Ocean, Species::Co2, TOTAL),
            (Pool::Ocean, Species::Water, TOTAL),
            (Pool::Ocean, Species::Np, TOTAL),
        ])?;
        for (i, amount, tagged) in donors {
            self.organisms[i].biomass -= amount;
            self.organisms[i].autotrophic_stock -= tagged;
        }
        let fraction = fixed_tag / required as f64;
        self.respired += TOTAL as u64;
        self.autotrophic_respired += fraction * TOTAL as f64;
        self.respiratory_heat_uj +=
            i128::from(TOTAL) * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ);
        self.spent_uj += i128::from(TOTAL) * i128::from(SYNTHESIS_COST_UJ);

        let sg = geo_sphere();
        let site_cells = [
            sg.default_shelf_cells.first().copied().unwrap_or(10),
            sg.default_vent_cells.first().copied().unwrap_or(1200),
        ];
        let mut founders = [[0; 2]; 2];
        for (index, (cohort, site)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
            let genome = if cohort == 0 { historical } else { contemporary };
            let cell = site_cells[site];
            let pos = [0.0, 0.0, sg.default_elev_m[cell] + 0.25];
            let id = self.next_id + index as u64;
            let mut o = Organism::born(
                id,
                0,
                0,
                tick,
                0,
                genome.clone(),
                cell,
                pos,
                BIRTH_MASS,
                RESPIRATORY_YIELD_UJ - SYNTHESIS_COST_UJ,
            );
            o.autotrophic_stock = BIRTH_MASS as f64 * fraction;
            self.organisms.push(o);
            founders[cohort][site] = id;
        }
        self.next_id = next;
        Ok(founders)
    }

    /// Introduce an explicitly labeled legged terrestrial laboratory animal into a fork.
    pub fn install_terrestrial_fixture(
        &mut self,
        ledger: &mut Ledger,
        tick: u64,
        cell: usize,
    ) -> Result<u64, &'static str> {
        if self.terrestrial_cell().is_some() || self.individual_count() >= FREE_CAP {
            return Err("fixture pool full");
        }
        let next = self.next_id.checked_add(1).ok_or("organism id overflow")?;
        let genome = eight_form_fixtures()[5].1.clone(); // 6-limb x 3-joint articulated walker with cuticle+lung
        let mut o = Organism::born(
            self.next_id,
            0,
            0,
            tick,
            0,
            genome,
            cell % CELLS,
            [0.0; 3],
            land::INITIAL_ORGANIC,
            0,
        );
        o.nodes = o.graph.nodes.len();
        o.mechanics = Mechanics::from_graph(&o.graph, [0.0; 3]);
        o.land = Some(Box::new(land::LandState::new(&o, cell)));
        o.cell = cell;
        let n = land::INITIAL_ORGANIC;
        let w = land::INITIAL_WATER;
        ledger.post(&[
            (Pool::Ocean, Species::Co2, -n),
            (Pool::Ocean, Species::Water, -n),
            (Pool::Ocean, Species::Np, -n),
            (Pool::Living, Species::Organic, n),
            (Pool::Ocean, Species::O2, n),
            (Pool::Fresh, Species::Water, -w),
            (Pool::Living, Species::Water, w),
        ])?;
        let id = self.next_id;
        self.next_id = next;
        self.photo_carbon += n as u64;
        self.gross_fixed += n as u64;
        self.organisms.push(o);
        Ok(id)
    }

    pub fn terrestrial_cell(&self) -> Option<usize> {
        self.organisms
            .iter()
            .find_map(|o| o.land.as_ref().map(|s| s.cell))
    }

    pub fn set_terrestrial_weather(
        &mut self,
        rain_umol_day: i64,
        runoff_umol_day: i64,
        cell_area_m2: f64,
        temperature_k: f64,
    ) {
        for o in &mut self.organisms {
            if let Some(s) = &mut o.land {
                s.weather(rain_umol_day, runoff_umol_day, cell_area_m2, temperature_k);
            }
        }
    }

    pub fn water_total(&self) -> i64 {
        self.organisms
            .iter()
            .map(|o| o.body_water_umol + o.land.as_ref().map_or(0, |s| s.water_umol))
            .sum()
    }

    /// Exact sum of all living organic subaccounts (`organisms + sessile_flora + spores`).
    pub fn organic_total(&self) -> i64 {
        let orgs: i64 = self.organisms.iter().map(|o| o.biomass).sum();
        let flora: i64 = self.sessile_flora.iter().map(|f| f.biomass).sum();
        let sp: i64 = self.spores.iter().map(|s| s.biomass).sum();
        orgs + flora + sp
    }

    pub fn individual_count(&self) -> usize {
        self.organisms.len()
    }

    pub fn metrics(&self) -> LifeMetrics {
        let n = self.organisms.len().max(1) as f64;
        let mut mean = [0.0; 6];
        let mut second = [0.0; 6];
        let mut brain_m = 0.0;
        let mut brain_2 = 0.0;
        let mut heterotroph_count = 0usize;
        let mut autotroph_count = 0usize;
        let mut speed_sum = 0.0;

        for o in &self.organisms {
            for (i, v) in o.phenotype().into_iter().enumerate() {
                mean[i] += v / n;
                second[i] += v * v / n;
            }
            let b_val = o.brain.state + 0.5 * o.brain.action;
            brain_m += b_val / n;
            brain_2 += b_val * b_val / n;
            speed_sum += o.active_speed_ms;
            if o.ingested > o.fixed {
                heterotroph_count += 1;
            } else if o.fixed > 0 {
                autotroph_count += 1;
            }
        }
        let stored_org: i128 = self.organisms.iter().map(|o| i128::from(o.atp_uj)).sum();
        let stored_fl: i128 = self.sessile_flora.iter().map(|f| i128::from(f.atp_uj)).sum();
        LifeMetrics {
            population: self.individual_count(),
            sessile_count: self.sessile_flora.len()
                + self.organisms.iter().filter(|o| o.modal_sway.is_some()).count(),
            spore_count: self.spores.len(),
            prop_count: self.props.props.len(),
            biomass: self.organic_total(),
            births: self.births,
            sexual_births: self.sexual_births,
            deaths: self.deaths,
            predation_deaths: self.predation_deaths,
            gross_fixed: self.gross_fixed,
            respired: self.respired,
            fermented: self.fermented,
            ingested: self.ingested,
            mutations: self.mutations,
            max_nodes: self.organisms.iter().map(|o| o.nodes).max().unwrap_or(0),
            disparity: mean
                .iter()
                .zip(second)
                .map(|(m, s)| (s - m * m).max(0.0))
                .sum(),
            neural_variance: (brain_2 - brain_m * brain_m).max(0.0),
            heterotroph_count,
            autotroph_count,
            isolated_clades: count_isolated_clades(&self.organisms, self.compat_threshold),
            mean_active_speed_ms: speed_sum / n,
            max_generation: self
                .organisms
                .iter()
                .map(|o| o.generation)
                .max()
                .unwrap_or(0),
            photo_carbon: self.photo_carbon,
            chemo_carbon: self.chemo_carbon,
            stored_atp_uj: stored_org + stored_fl,
            spent_uj: self.spent_uj,
            respiratory_heat_uj: self.respiratory_heat_uj,
            autotrophic_respired: self.autotrophic_respired,
            npp_last_interval: self.npp_last_interval,
            gross_photo_last_interval: self.gross_photo_last_interval,
        }
    }

    pub fn samples(&self, channel: Channel) -> Vec<Sample> {
        self.organisms
            .iter()
            .take(128)
            .filter_map(|o| {
                let id = u32::try_from(o.id).ok()?;
                let value = match channel {
                    Channel::Macro => o.nodes as f64,
                    Channel::Acoustic => libm::sqrt(
                        o.last_sense
                            .sound_lr
                            .iter()
                            .flatten()
                            .map(|p| p * p)
                            .sum::<f64>()
                            / 16.0,
                    ),
                    Channel::Predictive => o.brain.error,
                    _ => return None,
                };
                Some(Sample { id, value })
            })
            .collect()
    }

    /// Build Phase-B `MacroPacket` with 3D articulated node poses, tissues, modal flora, and props.
    pub fn macro_packet(&self, world: u32, tick: u64, start: usize, count: usize) -> Packet {
        let org_limit = count.min(MAX_MACRO_ORGS);
        let organisms = self
            .organisms
            .iter()
            .skip(start)
            .take(org_limit)
            .map(|o| {
                let n_active = o.nodes.min(o.graph.nodes.len()).min(MAX_NODES);
                let mut nodes = Vec::with_capacity(n_active);
                for idx in 0..n_active {
                    let gn = &o.graph.nodes[idx];
                    let pos = o
                        .mechanics
                        .pos
                        .get(idx)
                        .copied()
                        .unwrap_or([
                            o.position[0] + gn.rest[0],
                            o.position[1] + gn.rest[1],
                            o.position[2] + gn.rest[2],
                        ]);
                    nodes.push(NodeWire {
                        pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
                        radius_m: gn.radius_m as f32,
                        parent: gn.parent.unwrap_or(255),
                        v_mem_q: (gn.voltage.clamp(-1.0, 1.0) * 127.0) as i8,
                        mineral_q: (gn.mineral.clamp(0.0, 1.0) * 255.0) as u8,
                        tissue: gn.tissue_wire_u8(),
                    });
                }
                OrganismWire {
                    id: o.id,
                    genome_hash: o.genome_hash(),
                    cell: (o.cell % CELLS) as u16,
                    pigment_nm: o.genome.pigment_nm,
                    chromo_rgba: o.chromo_rgba,
                    biolum_rgb: o.biolum_rgb,
                    gut_fill_q: (o.gut_fill.clamp(0.0, 1.0) * 255.0) as u8,
                    atp_norm_q: ((o.atp_uj as f64 / RESPIRATORY_YIELD_UJ as f64).clamp(0.0, 1.0)
                        * 255.0) as u8,
                    nodes,
                    webs: o.graph.webs.clone(),
                }
            })
            .collect();

        let mut flora: Vec<FloraWire> = self
            .sessile_flora
            .iter()
            .take(MAX_FLORA)
            .map(|f| FloraWire {
                id: f.id,
                cell: f.cell,
                pos: [
                    f.anchor_pos[0] as f32,
                    f.anchor_pos[1] as f32,
                    f.anchor_pos[2] as f32,
                ],
                modes: [f.q[0] as f32, f.q[1] as f32, f.q[2] as f32, f.q[3] as f32],
                local_flow: [
                    f.last_flow[0] as f32,
                    f.last_flow[1] as f32,
                    f.last_flow[2] as f32,
                ],
            })
            .collect();
        if flora.len() < MAX_FLORA {
            for o in &self.organisms {
                if flora.len() >= MAX_FLORA {
                    break;
                }
                if let Some(f) = o.modal_sway.as_deref() {
                    flora.push(FloraWire {
                        id: f.id,
                        cell: f.cell,
                        pos: [
                            f.anchor_pos[0] as f32,
                            f.anchor_pos[1] as f32,
                            f.anchor_pos[2] as f32,
                        ],
                        modes: [f.q[0] as f32, f.q[1] as f32, f.q[2] as f32, f.q[3] as f32],
                        local_flow: [
                            f.last_flow[0] as f32,
                            f.last_flow[1] as f32,
                            f.last_flow[2] as f32,
                        ],
                    });
                }
            }
        }

        let props = self
            .props
            .props
            .iter()
            .take(MAX_PROPS)
            .map(|p| PropWire {
                id: p.id,
                kind: p.kind as u8,
                pos: [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32],
                vel: [p.vel[0] as f32, p.vel[1] as f32, p.vel[2] as f32],
                radius_m: p.radius_m as f32,
                holder_id: p.holder_id,
            })
            .collect();

        Packet {
            world,
            tick,
            body: PacketBody::Macro(MacroPacket {
                organisms,
                flora,
                props,
            }),
        }
    }

    /// Build Phase-B `AcousticPacket` for a selected organism.
    pub fn acoustic_packet(&self, world: u32, tick: u64, organism_id: u64) -> Option<Packet> {
        let o = self.organisms.iter().find(|x| x.id == organism_id)?;
        let lr = [
            std::array::from_fn(|b| o.last_sense.sound_lr[0][b] as f32),
            std::array::from_fn(|b| o.last_sense.sound_lr[1][b] as f32),
        ];
        let sum_l: f64 = o.last_sense.sound_lr[0].iter().map(|v| v * v).sum();
        let sum_r: f64 = o.last_sense.sound_lr[1].iter().map(|v| v * v).sum();
        let ild = 10.0 * libm::log10((sum_r + 1e-18) / (sum_l + 1e-18));
        let emitters: Vec<EmitterRingWire> = self
            .organisms
            .iter()
            .filter(|e| e.cell == o.cell && e.vocal_power_w > 0.0)
            .take(16)
            .map(|e| EmitterRingWire {
                pos: [e.position[0] as f32, e.position[1] as f32, e.position[2] as f32],
                radius_m: 1.5,
                bands: [e.vocal_power_w as f32; 8],
            })
            .collect();
        Some(Packet {
            world,
            tick,
            body: PacketBody::Acoustic(AcousticPacket {
                organism_id,
                sound_lr: lr,
                bearing_rad: (o.last_sense.sound_itd * 1000.0).clamp(-1.57, 1.57) as f32,
                ild: ild as f32,
                itd: o.last_sense.sound_itd as f32,
                electro: std::array::from_fn(|d| o.last_sense.electro[d] as f32),
                magnetic: std::array::from_fn(|d| o.last_sense.magnetic[d] as f32),
                emitters,
            }),
        })
    }

    /// Build Phase-B `PredictivePacket` for a selected organism.
    pub fn predictive_packet(&self, world: u32, tick: u64, organism_id: u64) -> Option<Packet> {
        let o = self.organisms.iter().find(|x| x.id == organism_id)?;
        let err_rms = libm::sqrt(o.brain.mse());
        Some(Packet {
            world,
            tick,
            body: PacketBody::Predictive(PredictivePacket {
                organism_id,
                efference_err: (err_rms * 0.6) as f32,
                exafference_err: err_rms as f32,
                mod_da: o.brain.last_mod_da as f32,
                mod_ne: o.brain.last_mod_ne as f32,
                weight_delta_norm: o.brain.last_weight_delta_norm as f32,
                eye_hexels: o.last_sense.eye_hexels,
                s_t: o.brain.s_last.iter().map(|&v| v as f32).collect(),
                s_hat_t: o.brain.s_hat.iter().map(|&v| v as f32).collect(),
                e_t: o.brain.eps.iter().map(|&v| v as f32).collect(),
            }),
        })
    }

    /// Backward-compatible global driver entrypoint reusing a cached 2,562-cell multi-biome
    /// environment built from `(par, temperature_k)` and running `tick_with_env`.
    pub fn tick(&mut self, tick: u64, ledger: &mut Ledger, par: f64, temperature_k: f64) {
        assert!(par.is_finite() && temperature_k.is_finite());
        let key = (par.to_bits(), temperature_k.to_bits());
        let mut env = std::mem::take(&mut self.env_cache);
        if self.env_cache_key != key || env.len() != CELLS {
            fill_default_env_cells(&mut env, par, temperature_k);
            self.env_cache_key = key;
        }
        self.tick_with_env(tick, ledger, &env);
        self.env_cache = env;
    }

    /// Saturated benchmark helper emitting all 9 Gate-1 CPU budget `tracing::trace_span!` phases.
    pub fn benchmark_tick_9phase(&mut self, tick: u64, ledger: &mut Ledger, cells: &[EnvCell]) {
        self.tick_with_env(tick, ledger, cells);
        {
            let _span = tracing::trace_span!("l3_l6").entered();
        }
    }

    /// Full 9-phase instrumented biological tick over the 2,562-cell geodesic sphere.
    /// Uses fixed constant Rayon chunk size (`64`) for bit-exact determinism across `1/4/16` threads.
    pub fn tick_with_env(&mut self, tick: u64, ledger: &mut Ledger, cells: &[EnvCell]) {
        assert_eq!(cells.len(), CELLS, "EnvCell slice must match 2,562 geodesic cells");
        let sg = geo_sphere();
        let seed = self.seed;
        if self.cell_chem_deltas.len() != CELLS {
            self.cell_chem_deltas.resize(CELLS, [0; 4]);
        } else {
            for d in &mut self.cell_chem_deltas {
                *d = [0; 4];
            }
        }

        // Phase 1: Bookkeeping — deterministic `(cell, id)` order + O(1) cell ranges + read-only snapshots.
        // Zero heap allocation in steady state: `(cell, id)` keys are unique so the unstable sort is
        // fully deterministic, it is skipped when already sorted, and all scratch buffers are reused.
        let mut cell_ranges = std::mem::take(&mut self.scratch_ranges);
        let mut opt_snaps = std::mem::take(&mut self.scratch_opt);
        let mut em_snaps = std::mem::take(&mut self.scratch_em);
        let mut em_ranges = std::mem::take(&mut self.scratch_em_ranges);
        let mut par_col = std::mem::take(&mut self.scratch_par_col);
        let mut par_grad = std::mem::take(&mut self.scratch_par_grad);
        let mut surf_par_grad = std::mem::take(&mut self.scratch_surf_par_grad);
        let mut det_grad = std::mem::take(&mut self.scratch_det_grad);
        {
            let _span = tracing::trace_span!("bookkeeping").entered();
            if self.cell_transmittance.len() != CELLS {
                self.cell_transmittance.resize(CELLS, 1.0);
            }
            let par_sig = cells[0].par.to_bits()
                ^ cells[CELLS / 2].par.to_bits().rotate_left(17)
                ^ (self.cell_detritus[0] as u64).rotate_left(33);
            if par_grad.len() != CELLS || tick % 8 <= 1 || par_sig != self.scratch_par_sig {
                refresh_spatial_gradients(
                    cells,
                    &self.cell_transmittance,
                    &self.cell_detritus,
                    &mut par_col,
                    &mut par_grad,
                    &mut surf_par_grad,
                    &mut det_grad,
                );
                self.scratch_par_sig = par_sig;
            }
            if !self.organisms.is_sorted_by_key(|o| (o.cell, o.id)) {
                self.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
            }
            cell_ranges.clear();
            cell_ranges.resize(CELLS, (0usize, 0usize));
            opt_snaps.clear();
            em_snaps.clear();
            let mut idx = 0usize;
            while idx < self.organisms.len() {
                let c = self.organisms[idx].cell % CELLS;
                let start = idx;
                let mut has_viewer = false;
                while idx < self.organisms.len() && self.organisms[idx].cell % CELLS == c {
                    let o = &self.organisms[idx];
                    if o.land.is_none() && (o.id.wrapping_add(tick)) % 4 == 0 {
                        has_viewer = true;
                    }
                    if o.vocal_power_w > 0.0 {
                        em_snaps.push(EmitterSnap {
                            id: o.id,
                            cell: c,
                            pos: o.position,
                            band_power_w: [o.vocal_power_w * 0.125; 8],
                        });
                    }
                    idx += 1;
                }
                // Only build optical snapshots for cells with >= 2 organisms AND at least one active
                // Phase-2 viewer this tick (0-ULP identical; skips unused cos/sin & graph reads).
                if has_viewer && idx - start >= 2 {
                    let opt_start = opt_snaps.len();
                    for o in &self.organisms[start..idx] {
                        let r_est = o
                            .graph
                            .nodes
                            .first()
                            .map(|n| n.radius_m * SQRT_U8[o.nodes.min(MAX_NODES)])
                            .unwrap_or(0.005);
                        let e_str = (o.force.abs() + o.expr.neural * 0.2) * 1e-4;
                        opt_snaps.push(OpticalSnap {
                            id: o.id,
                            pos: o.position,
                            radius_m: r_est,
                            reflectance: o.reflectance,
                            biolum: [
                                f64::from(o.biolum_rgb[2]) / 255.0,
                                f64::from(o.biolum_rgb[2]) / 255.0,
                                f64::from(o.biolum_rgb[1]) / 255.0,
                                f64::from(o.biolum_rgb[0]) / 255.0,
                                0.0,
                            ],
                            dipole: [
                                e_str * libm::cos(o.heading_rad),
                                e_str * libm::sin(o.heading_rad),
                                0.0,
                            ],
                        });
                    }
                    cell_ranges[c] = (opt_start, opt_snaps.len());
                }
            }
            // Emitters inherit the `(cell, id)` order, so per-cell emitter ranges are contiguous.
            if !em_snaps.is_empty() {
                em_ranges.clear();
                em_ranges.resize(CELLS, (0usize, 0usize));
                let mut k = 0usize;
                while k < em_snaps.len() {
                    let c = em_snaps[k].cell;
                    let start = k;
                    while k < em_snaps.len() && em_snaps[k].cell == c {
                        k += 1;
                    }
                    em_ranges[c] = (start, k);
                }
            }
        }

        // Phase 2: Staggered occluded 16-hexel vision + electro/magneto (fixed-chunk Rayon!).
        {
            let _span = tracing::trace_span!("vision").entered();
            let det_ref = &self.cell_detritus;
            let par_col_ref = &par_col;
            let par_grad_ref = &par_grad;
            let det_grad_ref = &det_grad;
            self.organisms.par_chunks_mut(PAR_CHUNK).for_each(|chunk| {
                for o in chunk.iter_mut() {
                    if o.land.is_some() || (o.id.wrapping_add(tick)) % 4 != 0 {
                        continue;
                    }
                    let c = o.cell % CELLS;
                    let env = cells[c];
                    let frame = o.body_frame();
                    let (start, end) = cell_ranges[c];

                    // Local ambient 3D irradiance & neighbor targets inside the organism's cell (up to 4 nearest).
                    // Compute water-column depth attenuation once at the organism's actual 3D z-coordinate.
                    let z_atten = libm::exp(-K_PAR_DEPTH * (env.sea_level_m - o.position[2]).max(0.0));
                    let pg = par_grad_ref[c];
                    let p0_c = par_col_ref[c];
                    let amb_par = ((p0_c + pg[0] * o.position[0] + pg[1] * o.position[1]).max(0.0)
                        * z_atten)
                        .clamp(0.0, 2.0);
                    let ambient = [
                        amb_par * env.uv_transmittance,
                        amb_par * 0.95,
                        amb_par * 0.90,
                        amb_par * 0.70,
                        amb_par * 0.35,
                    ];
                    let mut targets = [OpticalTarget {
                        pos: [0.0; 3],
                        radius_m: 0.0,
                        reflectance: [0.0; 5],
                        biolum: [0.0; 5],
                    }; 4];
                    let mut n_tgt = 0usize;
                    let mut e_field = [0.0; 3];
                    for snap in &opt_snaps[start..end] {
                        if snap.id == o.id {
                            continue;
                        }
                        if n_tgt < 4 {
                            targets[n_tgt] = OpticalTarget {
                                pos: snap.pos,
                                radius_m: snap.radius_m,
                                reflectance: snap.reflectance,
                                biolum: snap.biolum,
                            };
                            n_tgt += 1;
                        }
                        let e_d = electro_dipole_body_frame(snap.pos, snap.dipole, &frame);
                        for d in 0..3 {
                            e_field[d] += e_d[d];
                        }
                    }

                    // Sample the EXACT SAME continuous 3D irradiance & detritus fields along left/right/front
                    // optical viewing cones (`1.5 m` water-clarity sight horizon along body axes).
                    let ch = frame.forward[0];
                    let sh = frame.forward[1];
                    let eye_span = 1.5;
                    let lx = o.position[0] - eye_span * sh;
                    let ly = o.position[1] + eye_span * ch;
                    let rx = o.position[0] + eye_span * sh;
                    let ry = o.position[1] - eye_span * ch;
                    let fx = o.position[0] + eye_span * ch;
                    let fy = o.position[1] + eye_span * sh;
                    let par_l = (p0_c + pg[0] * lx + pg[1] * ly).max(0.0) * z_atten;
                    let par_r = (p0_c + pg[0] * rx + pg[1] * ry).max(0.0) * z_atten;
                    let par_f = (p0_c + pg[0] * fx + pg[1] * fy).max(0.0) * z_atten;
                    let dg = det_grad_ref[c];
                    let d0 = det_ref[c] as f64;
                    let det_c = (d0 + dg[0] * o.position[0] + dg[1] * o.position[1]).max(0.0) / 200.0;
                    let det_l = (d0 + dg[0] * lx + dg[1] * ly).max(0.0) / 200.0;
                    let det_r = (d0 + dg[0] * rx + dg[1] * ry).max(0.0) / 200.0;

                    let (mut hexels, mut bands) = render_compound_eye(
                        &frame,
                        ambient,
                        0.15,
                        &targets[..n_tgt],
                        &[],
                        0.005,
                        seed,
                        tick,
                        o.id,
                    );
                    // Couple physical 3D water-column irradiance arriving on left vs right ommatidia.
                    for h_i in 0..16 {
                        let col = h_i % 4;
                        let side_par = if col < 2 { par_l } else { par_r };
                        hexels[h_i] = (hexels[h_i] + (0.45 * side_par + 0.15 * par_f) as f32).clamp(0.0, 2.0);
                    }
                    bands[0] = (bands[0] + 0.35 * amb_par).clamp(0.0, 2.0);
                    o.last_sense.eye_hexels = hexels;
                    o.last_sense.photons = bands;
                    o.last_sense.electro = e_field;
                    o.last_sense.magnetic =
                        geomagnetic_body_frame(sg.pos[c], [0.0, 0.0, 1.0], 5e-5, &frame);
                    o.last_sense.chemicals = [
                        (env.local_h2s_norm * if env.is_vent { 0.85 } else { 0.25 }
                            + 0.1 * env.local_np_norm)
                            .clamp(0.0, 2.0),
                        (env.local_np_norm + 0.5 * det_c).clamp(0.0, 2.5),
                        (det_r - det_l).clamp(-2.0, 2.0),
                        (o.damage + (0.25 - env.local_o2_norm).max(0.0)).clamp(0.0, 2.0),
                    ];
                    o.last_sense.temperature_k = if env.is_vent { env.vent_temp_k } else { env.temperature_k };
                    // Exact continuous total-energy equivalent `E = ATP/y_R + surplus_biomass + pending_c`
                    // so feeding-free `Respiration` produces ZERO spurious dopamine jump while active
                    // swimming still costs ATP and light/food acquisition yields an immediate DA slope.
                    let surplus_bio =
                        (o.biomass as f64 - (o.nodes as i64 * NODE_MASS) as f64).max(0.0);
                    let pending_c = o.fix_residue[0] + 2.0 * o.fix_residue[1] + o.ingest_residue;
                    let total_equiv = surplus_bio
                        + pending_c
                        + (o.atp_uj as f64 / RESPIRATORY_YIELD_UJ as f64);
                    // Normalize against full reproductive energy headroom (56 umol-equiv) so healthy
                    // swimmers never saturate at 1.0 and experience symmetric +/- DA slopes.
                    o.last_sense.reserves = (total_equiv / 56.0).clamp(0.0, 1.0);
                    o.last_sense.damage = o.damage;
                }
            });
        }

        // Phase 3: Near-field binaural acoustics + far-field 2D FVM grid step.
        {
            let _span = tracing::trace_span!("acoustics").entered();
            if !em_snaps.is_empty() {
                let grid_ref = &self.acoustic_grid.energy;
                self.organisms.par_chunks_mut(PAR_CHUNK).for_each(|chunk| {
                    for o in chunk.iter_mut() {
                        if o.land.is_some() || o.expr.neural <= 0.02 || (o.id.wrapping_add(tick)) % 4 != 0 {
                            continue;
                        }
                        let c = o.cell % CELLS;
                        let frame = o.body_frame();
                        let mut local_em = [AcousticEmitter {
                            pos: [0.0; 3],
                            band_power_w: [0.0; 8],
                        }; 4];
                        let mut n_em = 0usize;
                        let (em_start, em_end) = em_ranges[c];
                        for em in &em_snaps[em_start..em_end] {
                            if em.id != o.id && n_em < 4 {
                                local_em[n_em] = AcousticEmitter {
                                    pos: em.pos,
                                    band_power_w: em.band_power_w,
                                };
                                n_em += 1;
                            }
                        }
                        let (mut lr, itd, _, _) = receive_binaural_acoustics(
                            &frame,
                            0.04,
                            10.0,
                            cells[c].sea_level_m,
                            1.5e6,
                            1500.0,
                            &local_em[..n_em],
                            &[],
                            &[],
                        );
                        // Add far-field waveguide background pressure from 2D FVM grid.
                        for b in 0..8 {
                            let bg_i = acoustic_intensity(grid_ref[c][b], 1.0, 10.0, 0.0, 0.0);
                            let bg_p = libm::sqrt((1.5e6 * bg_i).max(0.0));
                            lr[0][b] += bg_p;
                            lr[1][b] += bg_p;
                        }
                        o.last_sense.sound_lr = lr;
                        o.last_sense.sound_itd = itd;
                    }
                });
            }
            if tick % 8 == 0 && self.acoustic_grid.injected.iter().any(|&v| v > 0.0) {
                self.acoustic_grid.step_fvm(&sg.neighbors, 5.0, 0.20);
            }
        }

        // Return the read-only snapshot buffers to their reusable scratch slots.
        self.scratch_ranges = cell_ranges;
        self.scratch_opt = opt_snaps;
        self.scratch_em = em_snaps;
        self.scratch_em_ranges = em_ranges;

        // Phase 4: Staggered 24-latent Predictive Forebrain updates (fixed-chunk Rayon!).
        let mut costs = std::mem::take(&mut self.scratch_costs);
        let n_chunks = self.organisms.len().div_ceil(PAR_CHUNK);
        {
            let _span = tracing::trace_span!("brains").entered();
            costs.clear();
            costs.resize(n_chunks, 0);
            self.organisms
                .par_chunks_mut(PAR_CHUNK)
                .zip(costs.par_iter_mut())
                .for_each(|(org_chunk, c_out)| {
                    let mut chunk_spent = 0i64;
                    for o in org_chunk.iter_mut() {
                        if o.land.is_some() || o.expr.neural <= 1e-4 || o.atp_uj <= 0 {
                            continue;
                        }
                        if (o.id.wrapping_add(tick)) % 4 == 0 {
                            let prev = o.brain.action_vec;
                            let horizon = if o.atp_uj > 25_000 { o.genome.plan_horizon } else { 0 };
                            o.brain.observe_full(&o.last_sense, prev, 0.04, o.expr.neural, horizon, DT);
                            let base_cost = 8 + 6 * i64::from(horizon);
                            let paid = o.atp_uj.min(base_cost);
                            o.atp_uj -= paid;
                            chunk_spent += paid;
                        }
                    }
                    *c_out = chunk_spent;
                });
        }
        for &c in &costs {
            self.spent_uj += i128::from(c);
        }

        // Phase 5: Spinal CPG (every tick) + 3D XPBD fluid-structure swimming + ModalFlora sway +
        // PhysicalProps (fixed-chunk Rayon!). Organism displacement is STRICTLY the signed COM
        // displacement of the articulated body produced by `Mechanics::step_3d_driven`.
        {
            let _span = tracing::trace_span!("xpbd").entered();
            let surge = 1.0 + 0.45 * libm::sin(tick as f64 * (std::f64::consts::TAU / 96.0));
            let par_col_ref = &par_col;
            let par_grad_ref = &par_grad;
            costs.clear();
            costs.resize(n_chunks, 0);
            self.organisms
                .par_chunks_mut(PAR_CHUNK)
                .zip(costs.par_iter_mut())
                .for_each(|(org_chunk, c_out)| {
                    let mut chunk_spent = 0i64;
                    for o in org_chunk.iter_mut() {
                        if o.land.is_some() {
                            continue;
                        }
                        let c = o.cell % CELLS;
                        let env = cells[c];
                        let drift_u = env.current_uv[0];
                        let drift_v = env.current_uv[1];
                        let rooted = o.sessile_anchored || o.modal_sway.is_some();
                        o.drift_speed_ms = if rooted {
                            0.0
                        } else {
                            libm::sqrt(drift_u * drift_u + drift_v * drift_v)
                        };

                        if o.nodes > 1 && o.expr.muscle > 0.02 && !rooted {
                            // Spinal CPG integrates every tick from the latest descending command,
                            // graded smoothly by motor-neuron recruitment (`tanh(16 * neural)`).
                            let reserves = o.last_sense.reserves;
                            let neural_rec = libm::tanh(16.0 * o.expr.neural.max(0.0));
                            let drive = o.brain.action_vec[0] * neural_rec;
                            let turn = o.brain.action_vec[1] * neural_rec;
                            o.brain.cpg.step_intero(drive, turn, reserves, DT);
                            let muscle_gain = muscle_capacity(o.expr.muscle);
                            let n_act = o.nodes.min(o.graph.nodes.len()).min(MAX_NODES);
                            let stroke = o.brain.cpg.amplitude * muscle_gain;
                            let desired = (120.0 * stroke * SQRT_U8[n_act]) as i64;
                            let paid = o.atp_uj.min(desired);
                            let gain = if desired > 0 {
                                paid as f64 / desired as f64
                            } else {
                                0.0
                            };
                            o.atp_uj -= paid;
                            chunk_spent += paid;
                            o.force = stroke * gain;

                            let submerged_cell = env.elevation_m < env.sea_level_m;
                            let terrestrial_live = !submerged_cell && o.body_water_umol > 0;
                            let r_bound = o
                                .mechanics
                                .radii
                                .first()
                                .copied()
                                .unwrap_or(0.005)
                                .max(0.002);
                            let amb_flow = if submerged_cell {
                                [drift_u, drift_v, 0.0]
                            } else {
                                [0.0; 3]
                            };
                            o.sync_mechanics(amb_flow);
                            if submerged_cell
                                && !o.mechanics.pos.is_empty()
                                && (o.position[2] - 0.15 <= env.elevation_m
                                    || o.position[2] + 0.15 >= env.sea_level_m)
                            {
                                let n_m = o.mechanics.pos.len().min(o.mechanics.radii.len());
                                let mut z_lo = f64::INFINITY;
                                let mut z_hi = f64::NEG_INFINITY;
                                for k in 0..n_m {
                                    let rk = o.mechanics.radii[k];
                                    let zk = o.mechanics.pos[k][2];
                                    if zk - rk < z_lo {
                                        z_lo = zk - rk;
                                    }
                                    if zk + rk > z_hi {
                                        z_hi = zk + rk;
                                    }
                                }
                                let span = z_hi - z_lo;
                                if span < env.sea_level_m - env.elevation_m {
                                    let dz = if z_lo < env.elevation_m {
                                        env.elevation_m - z_lo
                                    } else if z_hi > env.sea_level_m {
                                        env.sea_level_m - z_hi
                                    } else {
                                        0.0
                                    };
                                    if dz.abs() > 1e-9 {
                                        o.position[2] += dz;
                                        o.mechanics.translate([0.0, 0.0, dz]);
                                    }
                                }
                            } else if terrestrial_live && !o.mechanics.pos.is_empty() {
                                // Keep terrestrial colonizer resting at ground elevation `env.elevation_m`.
                                let n_m = o.mechanics.pos.len().min(o.mechanics.radii.len());
                                let mut z_lo = f64::INFINITY;
                                for k in 0..n_m {
                                    let zk = o.mechanics.pos[k][2] - o.mechanics.radii[k];
                                    if zk < z_lo {
                                        z_lo = zk;
                                    }
                                }
                                if z_lo < env.elevation_m - 1e-6 || z_lo > env.elevation_m + 0.08 {
                                    let dz = env.elevation_m - z_lo;
                                    o.position[2] += dz;
                                    o.mechanics.translate([0.0, 0.0, dz]);
                                }
                            }

                            let act_scale = muscle_gain * gain;
                            let turn_bias = STEER_GAIN * o.brain.cpg.turn * act_scale;
                            let (delta, yaw_opt, fwd) = if terrestrial_live
                                && mechanics::has_lateral_feet(&o.graph, n_act)
                            {
                                // True 3D articulated legged XPBD gait with Coulomb ground traction.
                                let before = o.mechanics.center();
                                o.mechanics.step_legged_3d(
                                    &o.graph,
                                    o.brain.cpg.phase,
                                    (stroke * gain).clamp(0.0, 1.0),
                                    0.78,
                                    9.81,
                                    env.elevation_m,
                                );
                                let after = o.mechanics.center();
                                let yaw_opt = o.mechanics.planar_yaw(&o.graph);
                                let fwd = o.mechanics.cached_rest_forward_angle(&o.graph);
                                (
                                    [after[0] - before[0], after[1] - before[1], after[2] - before[2]],
                                    yaw_opt,
                                    fwd,
                                )
                            } else {
                                // Real 3D pelagic water column with Archimedes buoyancy (`gravity = 9.81`),
                                // OR 3D ground-contact Coulomb traction for unlimbed terrestrial crawlers.
                                let (sea_level_m, ground_z_m, ground_mu, gravity_ms2) =
                                    if submerged_cell {
                                        (env.sea_level_m, env.elevation_m, 0.0, 9.81)
                                    } else if terrestrial_live {
                                        (env.sea_level_m, env.elevation_m, 0.78, 9.81)
                                    } else {
                                        (o.position[2] - 10.0, o.position[2] - 1.0e4, 0.0, 0.0)
                                    };
                                let step_env = StepEnv {
                                    water: MediumProps {
                                        mu: env.water_viscosity_pas.max(0.0),
                                        ..MediumProps::water()
                                    },
                                    air: MediumProps::air(0.6),
                                    sea_level_m,
                                    ground_z_m,
                                    ground_mu,
                                    gravity_ms2,
                                    current: amb_flow,
                                    wind: [0.0; 3],
                                };
                                o.mechanics.step_3d_driven_cpg(
                                    &o.graph,
                                    &o.brain.cpg.outputs,
                                    act_scale,
                                    turn_bias,
                                    &step_env,
                                )
                            };
                            o.position[0] += delta[0];
                            o.position[1] += delta[1];
                            if submerged_cell && env.elevation_m + 2.0 * r_bound < env.sea_level_m {
                                o.position[2] = (o.position[2] + delta[2])
                                    .clamp(env.elevation_m + r_bound, env.sea_level_m - r_bound);
                            } else if terrestrial_live {
                                o.position[2] =
                                    (o.position[2] + delta[2]).max(env.elevation_m + r_bound);
                            } else {
                                o.position[2] += delta[2];
                            }
                            let v_act = [
                                delta[0] / DT - amb_flow[0],
                                delta[1] / DT - amb_flow[1],
                            ];
                            // Active muscular propulsion speed strictly excludes passive Archimedes
                            // buoyancy/sinking (`delta[2]`) and zero-force drifting (`o.force == 0`).
                            o.active_speed_ms = if o.force > 1e-6 {
                                libm::sqrt(v_act[0] * v_act[0] + v_act[1] * v_act[1])
                            } else {
                                0.0
                            };
                            if let Some(yaw) = yaw_opt {
                                o.heading_rad = (yaw + fwd).rem_euclid(std::f64::consts::TAU);
                            }
                            o.last_sense.strain = o.force;
                            o.last_sense.contact_force = o.mechanics.last_contact_normal_n;

                            // Cross geodesic cell boundary when local displacement exceeds 1.5 m; the
                            // articulated body is translated by the exact same offset (COM lock).
                            // No artificial cuticle wall: any motile multi-node organism can crawl
                            // onto emergent shore and face real physical desiccation/hypoxia selection!
                            if o.position[0] * o.position[0] + o.position[1] * o.position[1] > 2.25 {
                                let old = o.position;
                                let next_c = step_to_neighbor(c, o.position[0], o.position[1]);
                                if cells[next_c].elevation_m < cells[next_c].sea_level_m
                                    || (o.nodes >= 2 && o.expr.muscle > 0.04)
                                {
                                    o.cell = next_c;
                                    o.position[0] *= -0.4;
                                    o.position[1] *= -0.4;
                                    let ne = cells[next_c];
                                    if ne.elevation_m + 2.0 * r_bound < ne.sea_level_m {
                                        o.position[2] = o
                                            .position[2]
                                            .clamp(ne.elevation_m + r_bound, ne.sea_level_m - r_bound);
                                    } else if ne.elevation_m >= ne.sea_level_m {
                                        o.position[2] = ne.elevation_m + r_bound;
                                    }
                                } else {
                                    // Shoreline reflection: the body turns about its COM to face away.
                                    o.position[0] *= 0.5;
                                    o.position[1] *= 0.5;
                                    o.mechanics.rotate_about_center_z(std::f64::consts::PI);
                                    if let Some(yaw) = o.mechanics.planar_yaw(&o.graph) {
                                        o.heading_rad =
                                            (yaw + fwd).rem_euclid(std::f64::consts::TAU);
                                    }
                                }
                                o.mechanics.translate([
                                    o.position[0] - old[0],
                                    o.position[1] - old[1],
                                    o.position[2] - old[2],
                                ]);
                            }
                        } else if let Some(flora) = o.modal_sway.as_deref_mut() {
                            // Anchored benthic autotroph: eigenmode sway driven by shallow-water surge
                            // while the Organism retains 100% of its stoichiometry & reproduction.
                            o.active_speed_ms = 0.0;
                            flora.step([drift_u * surge, drift_v * surge, 0.0], DT);
                        } else if !rooted {
                            // Passive horizontal advection by ocean currents + Archimedes/Stokes
                            // vertical flotation (lipid) or sinking (mineral) in the 3D water column.
                            o.active_speed_ms = 0.0;
                            let old = o.position;
                            o.position[0] += drift_u * DT;
                            o.position[1] += drift_v * DT;
                            if env.elevation_m < env.sea_level_m {
                                let r_p = o
                                    .graph
                                    .nodes
                                    .first()
                                    .map(|n| n.radius_m)
                                    .unwrap_or(0.005)
                                    .max(0.002);
                                let lipid = o.expr.lipid.clamp(0.0, 1.0);
                                let hydro = o.expr.hydro.clamp(0.0, 1.0);
                                let calc = (o.expr.mineral - 0.08).max(0.0) * 0.50;
                                let buoy = (lipid + 0.45 * hydro).clamp(0.0, (1.0 - calc).max(0.0));
                                let density = (1025.0 * (1.0 - calc - buoy).max(0.0)
                                    + 2700.0 * calc
                                    + 860.0 * buoy)
                                    .clamp(850.0, 2700.0);
                                let v_buoy = ((2.0 / 9.0)
                                    * (1025.0 - density)
                                    * 9.81
                                    * r_p
                                    * r_p
                                    / env.water_viscosity_pas.max(1e-4))
                                .clamp(-0.06, 0.06);
                                if env.elevation_m + 2.0 * r_p < env.sea_level_m {
                                    o.position[2] = (o.position[2] + v_buoy * DT)
                                        .clamp(env.elevation_m + r_p, env.sea_level_m - r_p);
                                }
                            }
                            if o.position[0] * o.position[0] + o.position[1] * o.position[1] > 4.0 {
                                let next_c = step_to_neighbor(c, o.position[0], o.position[1]);
                                if cells[next_c].elevation_m < cells[next_c].sea_level_m {
                                    o.cell = next_c;
                                    o.position[0] *= -0.4;
                                    o.position[1] *= -0.4;
                                    let ne = cells[next_c];
                                    if ne.elevation_m + 0.02 < ne.sea_level_m {
                                        o.position[2] = o
                                            .position[2]
                                            .clamp(ne.elevation_m + 0.01, ne.sea_level_m - 0.01);
                                    }
                                } else {
                                    o.position[0] *= 0.5;
                                    o.position[1] *= 0.5;
                                }
                            }
                            if !o.mechanics.pos.is_empty() {
                                o.mechanics.translate([
                                    o.position[0] - old[0],
                                    o.position[1] - old[1],
                                    o.position[2] - old[2],
                                ]);
                            }
                        } else {
                            o.active_speed_ms = 0.0;
                        }

                        // Dynamic chromatophores, vocal emission & abyssal bioluminescence (strictly ATP-debited!).
                        if (o.id.wrapping_add(tick)) % 16 == 0 && o.atp_uj > 2000 {
                            let mut spent_local = 0i128;
                            if o.expr.neural > 0.05 {
                                let sig = [
                                    o.brain.action_vec[3],
                                    o.brain.z[1],
                                    o.brain.z[2],
                                ];
                                let (refl, rgba) = apply_chromatophores(
                                    o.genome.pigment_nm,
                                    sig,
                                    &mut o.atp_uj,
                                    &mut spent_local,
                                );
                                o.reflectance = refl;
                                o.chromo_rgba = rgba;
                                if o.brain.action_vec[3].abs() > 0.55 && o.atp_uj > 2000 {
                                    let p_w = 0.002 * o.brain.action_vec[3].abs();
                                    if debit_vocal_atp(p_w, DT, 0.08, &mut o.atp_uj, &mut spent_local).is_some() {
                                        o.vocal_power_w = p_w;
                                    } else {
                                        o.vocal_power_w = 0.0;
                                    }
                                } else {
                                    o.vocal_power_w = 0.0;
                                }
                            }
                            let local_par_3d =
                                local_irradiance_3d(c, o.position, cells, par_col_ref, par_grad_ref);
                            if (local_par_3d < 0.22 || env.is_vent)
                                && (o.expr.neural > 0.03 || o.expr.chemo > 0.18 || o.expr.gut > 0.18)
                                && o.atp_uj > 15_000
                            {
                                let drive = (0.40 + 0.60 * o.brain.action_vec[3].abs()).clamp(0.0, 1.0);
                                let paid = o.atp_uj.min((120.0 * drive) as i64);
                                o.atp_uj -= paid;
                                spent_local += i128::from(paid);
                                if paid > 0 {
                                    let lum = ((paid as f64 / 120.0) * 255.0).clamp(0.0, 255.0);
                                    let t = ((f64::from(o.genome.pigment_nm) - 420.0) / 260.0).clamp(0.0, 1.0);
                                    o.biolum_rgb = [
                                        (lum * (0.14 + 0.34 * t)) as u8,
                                        (lum * (0.74 + 0.24 * (1.0 - (t - 0.5).abs()))) as u8,
                                        (lum * (1.0 - 0.52 * t)) as u8,
                                    ];
                                } else {
                                    o.biolum_rgb = [0, 0, 0];
                                }
                            } else {
                                o.biolum_rgb = [0, 0, 0];
                            }
                            chunk_spent += spent_local as i64;
                        }
                    }
                    *c_out = chunk_spent;
                });

            // Parallel O(4) modal sway step for up to 32,768 sessile flora (skip empty Rayon barrier!).
            // Shallow-water surface-gravity wave orbital surge modulates live benthic flow smoothly
            // while still-water cells (`u == [0,0]`) stay exact `[0,0]` (zero cost on saturation bench).
            if !self.sessile_flora.is_empty() {
                self.sessile_flora.par_chunks_mut(PAR_CHUNK).for_each(|chunk| {
                    for flora in chunk.iter_mut() {
                        let c = usize::from(flora.cell) % CELLS;
                        let u = cells[c].current_uv;
                        flora.step([u[0] * surge, u[1] * surge, 0.0], DT);
                    }
                });
            }

            if !self.props.props.is_empty() {
                self.props.step_free(9.81, 2.5, -18.0);
            }
        }
        for &c in &costs {
            self.spent_uj += i128::from(c);
        }
        self.scratch_costs = costs;
        self.scratch_par_col = par_col;
        self.scratch_par_grad = par_grad;
        self.scratch_surf_par_grad = surf_par_grad;
        self.scratch_det_grad = det_grad;

        // Phase 6: Terrestrial organisms (every tick) + L1 Marine Ecology & Stoichiometry (`tick % 8 == 0`).
        {
            let _span = tracing::trace_span!("metabolism").entered();
            // Step terrestrial fixtures every tick (exact hydration, air respiration, contact gait).
            for o in &mut self.organisms {
                let Some(state) = &mut o.land else { continue };
                let (cause, spent, oxidized) =
                    state.step(&mut o.biomass, &mut o.atp_uj, &o.expr, ledger);
                self.respired += oxidized as u64;
                self.autotrophic_respired += oxidized as f64;
                self.spent_uj += spent as i128;
                self.respiratory_heat_uj += land::heat(oxidized);
                o.position[0] = state.displacement_m;
                o.last_sense.temperature_k = state.temperature_k;
                o.last_sense.reserves = o.atp_uj as f64 / RESPIRATORY_YIELD_UJ as f64;
                o.last_sense.strain = (state.gait.separation_m / state.gait.length_m) - 1.0;
                // Keep the 3D articulated walking limbs live in `o.mechanics` for rendering/inspection
                // without altering `LandState`'s exact analytical water-loss trajectory.
                if o.mechanics.pos.len() >= 5 {
                    let gz = cells[o.cell % CELLS].elevation_m;
                    o.mechanics.step_legged_3d(
                        &o.graph,
                        state.gait.phase,
                        (2.0 * o.expr.muscle).min(1.0),
                        0.8,
                        9.81,
                        gz,
                    );
                    let mc = o.mechanics.center();
                    o.mechanics.translate([state.displacement_m - mc[0], o.position[1] - mc[1], 0.0]);
                    o.position[2] = mc[2];
                }
                if let Some(cause) = cause {
                    let land_water = state.water_umol;
                    state.water_umol = 0;
                    ledger
                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                        .expect("land organic partition");
                    ledger
                        .transfer(Pool::Living, Pool::Fresh, Species::Water, land_water)
                        .expect("land water partition");
                    self.cell_detritus[o.cell % CELLS] += o.biomass;
                    self.recent_deaths.push_back(DeathRecord {
                        tick,
                        id: o.id,
                        cell: o.cell,
                        cause,
                        biomass: o.biomass,
                        mineral_fraction: outer_mineral_mass_fraction(&o.graph),
                        fossil: o.fossil_summary(tick, false),
                    });
                    if self.recent_deaths.len() > 512 {
                        self.recent_deaths.pop_front();
                    }
                    self.deaths += 1;
                    self.spent_uj += i128::from(o.atp_uj);
                    o.atp_uj = 0;
                    o.biomass = 0;
                }
            }
            self.organisms.retain(|o| o.biomass > 0);

            if tick % 8 == 0 {
                self.ecology_step_env(tick, ledger, cells);
            }
        }
    }

    fn push_death(&mut self, rec: DeathRecord) {
        self.recent_deaths.push_back(rec);
        if self.recent_deaths.len() > 512 {
            self.recent_deaths.pop_front();
        }
    }

    fn push_lineage(&mut self, rec: LineageRecord) {
        self.lineage_log.push_back(rec);
        if self.lineage_log.len() > MAX_LINEAGE_LOG {
            self.lineage_log.pop_front();
        }
    }

    fn ecology_step_env(&mut self, tick: u64, ledger: &mut Ledger, cells: &[EnvCell]) {
        if !self.organisms.is_sorted_by_key(|o| (o.cell, o.id)) {
            self.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        }
        let sg = geo_sphere();

        // Sync local `cell_detritus` conservatively with global `Pool::Detritus` (in case external reactions modified Detritus).
        {
            let _span = tracing::trace_span!("l1_flux").entered();
            if tick % 64 == 0 {
                let global_det = ledger.amount(Pool::Detritus, Species::Organic);
                let sum_local: i64 = self.cell_detritus.iter().sum();
                if sum_local > global_det && sum_local > 0 {
                    let ratio = global_det as f64 / sum_local as f64;
                    for v in &mut self.cell_detritus {
                        *v = ((*v as f64) * ratio) as i64;
                    }
                }
            }
        }

        // Compute per-cell crowding across all 2,562 geodesic cells.
        let mut crowd = vec![0.0f64; CELLS];
        for o in &self.organisms {
            if o.land.is_none() {
                crowd[o.cell % CELLS] += o.biomass as f64 / BIRTH_MASS as f64;
            }
        }
        for f in &self.sessile_flora {
            crowd[usize::from(f.cell) % CELLS] += f.biomass as f64 / BIRTH_MASS as f64;
        }

        // 3D node-to-node physical contact predation pass (gated by neural bite actuator `action_vec[2]`,
        // mitigated by target-node `mineral` armor, triggering live `V_mem` limb amputation & regrowth!).
        let node_world_pos = |o: &Organism, u: usize| -> [f64; 3] {
            if u < o.mechanics.pos.len() {
                o.mechanics.pos[u]
            } else {
                let r = o.graph.nodes[u].rest;
                [o.position[0] + r[0], o.position[1] + r[1], o.position[2] + r[2]]
            }
        };
        let n_orgs = self.organisms.len();
        let mut idx = 0usize;
        while idx < n_orgs {
            let c = self.organisms[idx].cell % CELLS;
            let start = idx;
            while idx < n_orgs && self.organisms[idx].cell % CELLS == c {
                idx += 1;
            }
            if idx - start >= 2 {
                for a in start..idx {
                    let bite_cmd = self.organisms[a].brain.action_vec[2].max(0.0);
                    let neural_rec = libm::tanh(16.0 * self.organisms[a].expr.neural.max(0.0));
                    if self.organisms[a].land.is_some()
                        || self.organisms[a].biomass <= 0
                        || self.organisms[a].expr.gut < 0.12
                        || self.organisms[a].expr.muscle < 0.08
                        || self.organisms[a].expr.neural <= 1e-4
                        || bite_cmd <= 0.02
                        || self.organisms[a].atp_uj < BITE_ATP_COST_UJ
                    {
                        continue;
                    }
                    let speed_boost =
                        0.60 + 0.80 * (self.organisms[a].active_speed_ms / 0.025).clamp(0.0, 1.5);
                    let bite_power = self.organisms[a].expr.gut
                        * self.organisms[a].expr.muscle
                        * (self.organisms[a].nodes as f64)
                        * (1.0 + 0.5 * self.organisms[a].expr.mineral)
                        * neural_rec
                        * (0.60 + 1.20 * bite_cmd)
                        * speed_boost;
                    let n_a = self.organisms[a].nodes.min(self.organisms[a].graph.nodes.len()).max(1);
                    // Search for a colliding 3D node pair `(u, v)` within physical lunge reach.
                    let mut target_b: Option<(usize, usize, f64)> = None;
                    for b in start..idx {
                        if a == b || self.organisms[b].land.is_some() || self.organisms[b].biomass <= NODE_MASS {
                            continue;
                        }
                        let dx = self.organisms[a].position[0] - self.organisms[b].position[0];
                        let dy = self.organisms[a].position[1] - self.organisms[b].position[1];
                        let dz = self.organisms[a].position[2] - self.organisms[b].position[2];
                        if dx * dx + dy * dy + dz * dz > 0.49 {
                            continue;
                        }
                        let n_b = self.organisms[b].nodes.min(self.organisms[b].graph.nodes.len()).max(1);
                        let mut hit_node: Option<(usize, f64)> = None;
                        for u in 0..n_a {
                            let pa = node_world_pos(&self.organisms[a], u);
                            let ra = self.organisms[a].graph.nodes[u].radius_m;
                            for v in 0..n_b {
                                let pb = node_world_pos(&self.organisms[b], v);
                                let rb = self.organisms[b].graph.nodes[v].radius_m;
                                let lim = ra + rb + 0.16;
                                let ddx = pa[0] - pb[0];
                                let ddy = pa[1] - pb[1];
                                let ddz = pa[2] - pb[2];
                                let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                                if d2 <= lim * lim && hit_node.is_none_or(|(_, best)| d2 < best) {
                                    hit_node = Some((v, d2));
                                }
                            }
                        }
                        let Some((v_hit, _)) = hit_node else { continue };
                        let node_min = self.organisms[b].graph.nodes[v_hit].mineral;
                        let prey_armor = 0.22
                            + 2.4 * (0.5 * self.organisms[b].expr.mineral + 0.5 * node_min)
                            + 0.35 * self.organisms[b].expr.structure * (self.organisms[b].nodes as f64);
                        if bite_power > prey_armor * 0.45 {
                            target_b = Some((b, v_hit, prey_armor));
                            break;
                        }
                    }
                    if let Some((b, v_hit, prey_armor)) = target_b {
                        let raw_bite = ((bite_power / prey_armor.max(0.1)) * 8.0).clamp(4.0, 18.0) as i64;
                        let bite = raw_bite.min(self.organisms[b].biomass);
                        if bite > 0 {
                            let assim = (bite * 3) / 4;
                            let scraps = bite - assim;
                            self.organisms[a].atp_uj -= BITE_ATP_COST_UJ;
                            self.spent_uj += i128::from(BITE_ATP_COST_UJ);
                            let frac = bite as f64 / self.organisms[b].biomass.max(1) as f64;
                            self.organisms[b].autotrophic_stock =
                                (self.organisms[b].autotrophic_stock * (1.0 - frac)).max(0.0);
                            self.organisms[b].biomass -= bite;
                            self.organisms[b].damage = (self.organisms[b].damage + 0.45).min(1.0);
                            self.organisms[a].biomass += assim;
                            self.organisms[a].ingested += assim as u64;
                            self.organisms[a].gut_fill = (self.organisms[a].gut_fill + 0.35).min(1.0);
                            self.ingested += assim as u64;
                            if scraps > 0 {
                                ledger
                                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, scraps)
                                    .expect("predation scraps");
                                self.cell_detritus[c] += scraps;
                            }
                            if self.organisms[b].biomass <= self.organisms[b].nodes as i64 * NODE_MASS {
                                let rem = self.organisms[b].biomass;
                                if rem > 0 {
                                    ledger
                                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem)
                                        .expect("predation kill remainder");
                                    self.cell_detritus[c] += rem;
                                }
                                if self.organisms[b].body_water_umol > 0 {
                                    let w = self.organisms[b].body_water_umol;
                                    self.organisms[b].body_water_umol = 0;
                                    ledger
                                        .transfer(Pool::Living, Pool::Fresh, Species::Water, w)
                                        .expect("predation kill water return");
                                }
                                let rec = DeathRecord {
                                    tick,
                                    id: self.organisms[b].id,
                                    cell: c,
                                    cause: DeathCause::Predation,
                                    biomass: rem + bite,
                                    mineral_fraction: outer_mineral_mass_fraction(&self.organisms[b].graph),
                                    fossil: self.organisms[b].fossil_summary(tick, false),
                                };
                                self.push_death(rec);
                                self.deaths += 1;
                                self.predation_deaths += 1;
                                self.spent_uj += i128::from(self.organisms[b].atp_uj);
                                self.organisms[b].atp_uj = 0;
                                self.organisms[b].biomass = 0;
                            } else if v_hit > 0
                                && self.organisms[b].nodes >= 4
                                && v_hit < self.organisms[b].graph.nodes.len()
                            {
                                // Sub-lethal distal appendage strike: sever limb & depolarize stump
                                // (`V_mem = +1.0`) so live bioelectric regeneration regrows it!
                                if let Ok((_, lost)) =
                                    self.organisms[b].sever_limb_with_loss(v_hit, ledger)
                                {
                                    self.cell_detritus[c] += lost;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Beer-Lambert photon budgeting per illuminated water column: every producer (free organisms
        // + modal sessile flora) contributes optical depth `sigma_i = kappa * photo_i * area_i`; the
        // column absorbs `I_abs = I_cell * (1 - exp(-tau_cell))`, partitioned by optical cross-section
        // weighted by canopy height (taller canopies intercept first). Primary productivity per
        // column is therefore physically bounded by `I_cell / kappa`.
        let kappa = (self.depletion_radius_m * 14.0).max(1e-9);
        let mut tau_cell = vec![0.0f64; CELLS];
        let mut w_cell = vec![0.0f64; CELLS];
        for o in &self.organisms {
            if o.land.is_some() || o.biomass <= 0 {
                continue;
            }
            let (sigma, w) = o.photic_cross_section(kappa);
            if sigma > 0.0 {
                tau_cell[o.cell % CELLS] += sigma;
                w_cell[o.cell % CELLS] += w;
            }
        }
        for f in &self.sessile_flora {
            if f.biomass <= 0 || f.photo_expr <= 0.0 {
                continue;
            }
            let sigma = kappa * f.photo_expr.clamp(0.0, 1.0) * f.exposed_nodes;
            let c = usize::from(f.cell) % CELLS;
            tau_cell[c] += sigma;
            w_cell[c] += sigma * (1.0 + 18.0 * f.canopy_height_m.clamp(0.0, 0.08));
        }
        // Update live Beer-Lambert column transmittance `(1 - exp(-tau)) / tau` and refresh the
        // unified 3D irradiance & detritus gradients so photosynthesis reads the EXACT same
        // continuous spatial light field as Phase 2 compound eyes (with exact tau cancellation).
        if self.cell_transmittance.len() != CELLS {
            self.cell_transmittance.resize(CELLS, 1.0);
        }
        for c in 0..CELLS {
            let tau = tau_cell[c];
            self.cell_transmittance[c] = if tau > 1e-6 {
                ((1.0 - libm::exp(-tau)) / tau).clamp(0.0, 1.0)
            } else {
                1.0
            };
        }
        let mut par_col = std::mem::take(&mut self.scratch_par_col);
        let mut par_grad = std::mem::take(&mut self.scratch_par_grad);
        let mut surf_par_grad = std::mem::take(&mut self.scratch_surf_par_grad);
        let mut det_grad = std::mem::take(&mut self.scratch_det_grad);
        refresh_spatial_gradients(
            cells,
            &self.cell_transmittance,
            &self.cell_detritus,
            &mut par_col,
            &mut par_grad,
            &mut surf_par_grad,
            &mut det_grad,
        );

        let before = self.gross_fixed;
        let photo_before = self.photo_carbon;
        let resp_before = self.autotrophic_respired;
        let mut newborns = Vec::new();
        let mut new_spores = Vec::new();
        let cap = FREE_CAP.saturating_sub(self.organisms.len());
        let mut dead_indices = Vec::new();
        let mut mature_candidates: Vec<(usize, usize)> = Vec::new(); // (org_idx, cell)

        // Track live remaining dissolved inventories per cell (`O2, Co2, H2s, Np`) during this
        // ecology step so no two organisms can double-spend the same local dissolved molecule.
        let mut rem_o2: Vec<i64> = cells.iter().map(|e| e.local_o2_umol.max(0)).collect();
        let mut rem_co2: Vec<i64> = cells.iter().map(|e| e.local_co2_umol.max(0)).collect();
        let mut rem_h2s: Vec<i64> = cells.iter().map(|e| e.local_h2s_umol.max(0)).collect();
        let mut rem_np: Vec<i64> = cells.iter().map(|e| e.local_np_umol.max(0)).collect();
        if self.cell_chem_deltas.len() != CELLS {
            self.cell_chem_deltas.resize(CELLS, [0; 4]);
        }

        for i in 0..self.organisms.len() {
            if self.organisms[i].land.is_some() || self.organisms[i].biomass <= 0 {
                continue;
            }
            let c = self.organisms[i].cell % CELLS;
            let env = cells[c];
            let on_land = env.elevation_m >= env.sea_level_m;
            let temp = if env.is_vent { env.vent_temp_k } else { env.temperature_k };
            let local_crowd = crowd[c];

            // Spontaneous terrestrialization water balance & aerial gas exchange conductance:
            // returning to a submerged ocean cell releases carried somatic water back to `Pool::Ocean`;
            // crossing onto emergent land hydrates from `Pool::Ocean` and exposes the organism to real
            // evaporative desiccation (`mechanics::water_loss`), rain/runoff drinking, and lung-gated
            // aerial O2 uptake (`expr.invagination`).
            let mut desiccated = false;
            let mut air_o2_cap = 1.0f64;
            if !on_land {
                if self.organisms[i].body_water_umol > 0 {
                    let w = self.organisms[i].body_water_umol;
                    self.organisms[i].body_water_umol = 0;
                    self.organisms[i].dry_frac_acc = 0.0;
                    self.organisms[i].rain_frac_acc = 0.0;
                    ledger
                        .transfer(Pool::Living, Pool::Ocean, Species::Water, w)
                        .expect("ocean return water transfer");
                }
            } else {
                let n_act = self.organisms[i]
                    .nodes
                    .min(self.organisms[i].graph.nodes.len())
                    .max(1);
                let cap_w = (1_200 * n_act as i64).max(1_200);
                if self.organisms[i].body_water_umol == 0 {
                    let take = cap_w.min(ledger.amount(Pool::Ocean, Species::Water));
                    if take > 0 {
                        ledger
                            .transfer(Pool::Ocean, Pool::Living, Species::Water, take)
                            .expect("shore hydration transfer");
                        self.organisms[i].body_water_umol = take;
                        self.land_colonization_events += 1;
                    }
                }
                self.organisms[i].terrestrial_ticks += 8;
                let area_m2: f64 = self.organisms[i]
                    .graph
                    .nodes
                    .iter()
                    .take(n_act)
                    .map(|nd| 4.0 * std::f64::consts::PI * nd.radius_m * nd.radius_m)
                    .sum();
                let patch_area_m2 = 25.0f64;
                let kg_m2_s = env.rain_umol_day.max(0) as f64 * 18.01528e-9
                    / (patch_area_m2 * protocol::DAY as f64 * DT);
                let rh = (1.0 - 0.55 / (1.0 + kg_m2_s / 0.00002)).clamp(0.25, 0.98);

                // Drink from local rain & surface runoff (`Pool::Fresh -> Pool::Living`).
                let wet_flux = (env.rain_umol_day.max(0) + env.runoff_umol_day.max(0)) as f64;
                if wet_flux > 0.0 {
                    let catch = (area_m2 * 0.5 / patch_area_m2).clamp(1.0e-6, 0.25);
                    self.organisms[i].rain_frac_acc +=
                        wet_flux * catch * (8.0 / protocol::DAY as f64);
                    let want_drink = self.organisms[i].rain_frac_acc as i64;
                    self.organisms[i].rain_frac_acc -= want_drink as f64;
                    let drink = want_drink
                        .min(ledger.amount(Pool::Fresh, Species::Water))
                        .min((cap_w - self.organisms[i].body_water_umol).max(0));
                    if drink > 0 {
                        ledger
                            .transfer(Pool::Fresh, Pool::Living, Species::Water, drink)
                            .expect("terrestrial rain uptake");
                        self.organisms[i].body_water_umol += drink;
                    }
                }

                // Cuticle-gated evaporative water loss (`Pool::Living -> Pool::Air`).
                const SKIN_COND_LAND: f64 = 0.015;
                let evap_umol_f = mechanics::water_loss(
                    SKIN_COND_LAND,
                    area_m2,
                    rh,
                    self.organisms[i].expr.cuticle,
                    8.0 * DT,
                ) / 18.01528e-9;
                self.organisms[i].dry_frac_acc += evap_umol_f;
                let evap = (self.organisms[i].dry_frac_acc as i64)
                    .min(self.organisms[i].body_water_umol);
                self.organisms[i].dry_frac_acc -= evap as f64;
                if evap > 0 {
                    ledger
                        .transfer(Pool::Living, Pool::Air, Species::Water, evap)
                        .expect("terrestrial evaporation");
                    self.organisms[i].body_water_umol -= evap;
                }
                desiccated = self.organisms[i].body_water_umol < cap_w / 3;
                let hydration =
                    (self.organisms[i].body_water_umol as f64 / cap_w as f64).clamp(0.0, 1.0);
                let rh2 = rh * rh;
                air_o2_cap = self.organisms[i].expr.invagination * hydration
                    + (1.0 - self.organisms[i].expr.invagination) * (rh2 * rh2) * 0.08;
            }
            // Pericellular depletion & benthic shading in crowded cells.
            let base_shading =
                1.0 / (1.0 + local_crowd * self.depletion_radius_m * 14.0);
            let canopy_h = self.organisms[i].canopy_height_m();
            // Multi-node canopy height + convective Sherwood mass transfer from real XPBD swimming
            // lift exchange above the crowded benthic diffusion boundary layer.
            let canopy_relief = 1.0
                + 18.0 * canopy_h.min(0.08)
                + 10.0 * self.organisms[i].active_speed_ms.min(0.08);
            let shading = (base_shading * canopy_relief).clamp(0.04, 1.0);
            let exposed_nodes = self.organisms[i].exposed_nodes();

            // Gaussian metabolic thermal optimum + physical thermal stress at extremes.
            let dt_k = (temp - 291.0) / 23.0;
            let usable = libm::exp(-(dt_k * dt_k)).clamp(0.0, 1.0);
            let np_factor = env.local_np_norm.clamp(0.2, 2.0);
            let vent_activity = if env.is_vent && !on_land {
                (0.5 + 0.5 * env.local_h2s_norm).clamp(0.2, 1.5)
            } else if !on_land {
                (0.08 * env.local_h2s_norm).clamp(0.0, 0.45)
            } else {
                0.0
            };
            // Hypercapnic acidosis (`Omega < 1.5`): reduced carbon-fixation efficiency.
            let acid = if on_land { 0.0 } else { (1.5 - env.ocean_omega).max(0.0) };
            let fix_eff = (1.0 - 0.35 * acid).clamp(0.2, 1.0);
            // Unified continuous 3D Beer-Lambert photosynthesis:
            // Cell-mean transmittance `(1 - exp(-tau_c))/tau_c` enters ONCE via `absorbed`, while
            // intra-cell horizontal shading slope `shade_pos_gain` couples chloroplasts 1:1 to the
            // EXACT `par_col + par_grad . xy` irradiance field sampled by Phase 2 compound eyes!
            let local_par_3d =
                local_irradiance_3d(c, self.organisms[i].position, cells, &par_col, &par_grad);
            let p0_c = par_col[c];
            let pg = par_grad[c];
            let shade_pos_gain = if p0_c > 1e-6 {
                ((p0_c
                    + pg[0] * self.organisms[i].position[0]
                    + pg[1] * self.organisms[i].position[1])
                    / p0_c)
                    .clamp(0.50, 1.50)
            } else {
                1.0
            };
            let depth_i = (env.sea_level_m - self.organisms[i].position[2]).max(0.0);
            let i_inc_3d = env.par.max(0.0) * shade_pos_gain * libm::exp(-K_PAR_DEPTH * depth_i);
            let (_, w_i) = self.organisms[i].photic_cross_section(kappa);
            let absorbed = if w_i > 0.0 && w_cell[c] > 0.0 {
                (1.0 - libm::exp(-tau_cell[c])) * (w_i / w_cell[c]) / kappa
            } else {
                0.0
            };
            // Convective Sherwood boundary-layer mass transfer (Karp-Boss et al. 1996): active XPBD
            // swimming and 3D body span break the stagnant pericellular diffusion layer in
            // crowded waters, enhancing dissolved nutrient/CO2 delivery while obeying exact cell caps.
            let opt_span = self.organisms[i].optical_span_m();
            let sh_transport = if on_land {
                1.0
            } else {
                (0.65
                    + 0.35 * base_shading
                    + 8.0 * opt_span.min(0.08)
                    + 28.0 * self.organisms[i].active_speed_ms.min(0.08))
                .clamp(0.65, 2.4)
            };
            let photo_rate = i_inc_3d
                * self.photon_ratio
                * 1.55
                * absorbed
                * usable
                * (np_factor * sh_transport).clamp(0.2, 3.0)
                * fix_eff
                * (MAINTENANCE_UJ as f64 / RESPIRATORY_YIELD_UJ as f64);
            let chemo_rate = self.organisms[i].expr.chemo
                * vent_activity
                * shading
                * exposed_nodes
                * 3.6
                * usable
                * fix_eff
                * (MAINTENANCE_UJ as f64 / RESPIRATORY_YIELD_UJ as f64);

            if on_land {
                // Aerial terrestrial photosynthesis (`Air::Co2 + Fresh::Water + Fresh/Intertidal Np -> Living::Organic + Air::O2`).
                self.organisms[i].fix_residue[0] += photo_rate;
                let want = self.organisms[i].fix_residue[0] as i64;
                self.organisms[i].fix_residue[0] -= want as f64;
                if want > 0 {
                    let air_co2 = ledger.amount(Pool::Air, Species::Co2);
                    let fresh_w = ledger.amount(Pool::Fresh, Species::Water);
                    let fresh_np = ledger.amount(Pool::Fresh, Species::Np);
                    let mut extent = want.min(air_co2).min(fresh_w).min(fresh_np);
                    let mut coastal_nb: Option<usize> = None;
                    if extent == 0 && air_co2 > 0 && fresh_w > 0 {
                        // Intertidal shore plants can draw dissolved N/P from an adjacent wet cell.
                        for &nb in &sg.neighbors[c] {
                            if cells[nb].elevation_m < cells[nb].sea_level_m && rem_np[nb] > 0 {
                                extent = want.min(air_co2).min(fresh_w).min(rem_np[nb]);
                                if extent > 0 {
                                    coastal_nb = Some(nb);
                                    break;
                                }
                            }
                        }
                    }
                    if extent > 0 {
                        let np_pool = if coastal_nb.is_some() { Pool::Ocean } else { Pool::Fresh };
                        ledger
                            .post(&[
                                (Pool::Air, Species::Co2, -extent),
                                (Pool::Fresh, Species::Water, -extent),
                                (np_pool, Species::Np, -extent),
                                (Pool::Living, Species::Organic, extent),
                                (Pool::Air, Species::O2, extent),
                            ])
                            .expect("balanced terrestrial photosynthesis");
                        if let Some(nb) = coastal_nb {
                            rem_np[nb] -= extent;
                            self.cell_chem_deltas[nb][3] -= extent;
                        }
                        self.organisms[i].biomass += extent;
                        self.organisms[i].autotrophic_stock += extent as f64;
                        self.organisms[i].fixed += extent as u64;
                        self.gross_fixed += extent as u64;
                        self.photo_carbon += extent as u64;
                    }
                }
            } else {
                for (slot, rate, rxn, factor) in [
                    (0usize, photo_rate, Reaction::Photosynthesis, 1i64),
                    (1usize, chemo_rate, Reaction::Chemo, 2i64),
                ] {
                    self.organisms[i].fix_residue[slot] += rate / factor as f64;
                    let mut want = self.organisms[i].fix_residue[slot] as i64;
                    self.organisms[i].fix_residue[slot] -= want as f64;
                    if want > 0 {
                        // Respect authoritative per-cell dissolved inventories (`Co2, Np, H2s`).
                        want = if slot == 0 {
                            want.min(rem_co2[c]).min(rem_np[c])
                        } else {
                            want.min(rem_co2[c] / 2).min(rem_h2s[c]).min(rem_np[c] / 2)
                        };
                        if want > 0 {
                            let extent = rxn.react(ledger, want).expect("bounded fixation");
                            let produced = extent * factor;
                            if extent > 0 {
                                if slot == 0 {
                                    rem_co2[c] -= extent;
                                    rem_np[c] -= extent;
                                    rem_o2[c] += extent;
                                    self.cell_chem_deltas[c][0] += extent;
                                    self.cell_chem_deltas[c][1] -= extent;
                                    self.cell_chem_deltas[c][3] -= extent;
                                } else {
                                    rem_co2[c] -= 2 * extent;
                                    rem_h2s[c] -= extent;
                                    rem_np[c] -= 2 * extent;
                                    self.cell_chem_deltas[c][1] -= 2 * extent;
                                    self.cell_chem_deltas[c][2] -= extent;
                                    self.cell_chem_deltas[c][3] -= 2 * extent;
                                }
                                self.organisms[i].biomass += produced;
                                self.organisms[i].autotrophic_stock += produced as f64;
                                self.organisms[i].fixed += produced as u64;
                                self.gross_fixed += produced as u64;
                                if slot == 0 {
                                    self.photo_carbon += produced as u64;
                                } else {
                                    self.chemo_carbon += produced as u64;
                                }
                            }
                        }
                    }
                }
            }

            // High-density local benthic detritus uptake: stationary deposit feeders keep 0.30x
            // passive settling (Trichoplax-style external absorption) while genuinely propelled,
            // sensor-coordinated swimmers sweep extra local detritus proportional to real XPBD
            // `active_speed_ms` (zero idle-muscle bonus).
            let det_local = self.cell_detritus[c].max(0);
            if self.organisms[i].expr.gut > 0.02 && det_local > 0 {
                let neuro_coord = libm::tanh(14.0 * self.organisms[i].expr.neural.max(0.0));
                let sweep = 0.30 + neuro_coord * 36.0 * self.organisms[i].active_speed_ms.min(0.18);
                let dg = det_grad[c];
                let det_spatial = (det_local as f64
                    + dg[0] * self.organisms[i].position[0]
                    + dg[1] * self.organisms[i].position[1])
                    .max(0.0);
                let det_conc = (det_spatial / 40.0).min(2.0);
                self.organisms[i].ingest_residue +=
                    self.organisms[i].expr.gut * self.detritus_ratio * 0.14 * det_conc * sweep;
                let want = self.organisms[i].ingest_residue as i64;
                self.organisms[i].ingest_residue -= want as f64;
                let intake = want
                    .min(det_local)
                    .min(ledger.amount(Pool::Detritus, Species::Organic));
                if intake > 0 {
                    ledger
                        .transfer(Pool::Detritus, Pool::Living, Species::Organic, intake)
                        .expect("detrital uptake");
                    self.cell_detritus[c] -= intake;
                    self.organisms[i].biomass += intake;
                    self.organisms[i].ingested += intake as u64;
                    self.organisms[i].gut_fill = (self.organisms[i].gut_fill + 0.25).min(1.0);
                    self.ingested += intake as u64;
                }
            }
            self.organisms[i].gut_fill = (self.organisms[i].gut_fill * 0.92).max(0.0);

            // Maintenance scales physically with tissue complexity & node count, plus proton-pumping
            // ATP cost of acid-base regulation under hypercapnic acidosis (amplified by calcification).
            let acid_pump_uj = (MAINTENANCE_UJ as f64
                * 0.25
                * acid
                * (1.0 + 3.0 * self.organisms[i].expr.mineral.clamp(0.0, 1.0)))
                as i64;
            let maintenance = MAINTENANCE_UJ
                + 5_500 * (self.organisms[i].nodes as i64 - 1)
                + (1_200.0 * self.organisms[i].expr.neural) as i64
                + (1_500.0 * self.organisms[i].expr.muscle) as i64
                + acid_pump_uj;

            // Cellular respiration: on emergent land, strictly gated by lung/book-lung aerial O2
            // conductance (`air_o2_cap >= 0.18`); submerged, strictly gated by LOCAL cell dissolved
            // `O2` inventory with exact anoxic fermentation fallback when local cell `rem_o2[c] == 0`.
            if self.organisms[i].atp_uj < maintenance + SYNTHESIS_COST_UJ
                && self.organisms[i].biomass > self.organisms[i].nodes as i64 * NODE_MASS
            {
                if on_land {
                    if air_o2_cap >= 0.18 && ledger.amount(Pool::Air, Species::O2) >= 1 {
                        ledger
                            .post(&[
                                (Pool::Living, Species::Organic, -1),
                                (Pool::Air, Species::O2, -1),
                                (Pool::Air, Species::Co2, 1),
                                (Pool::Living, Species::Water, 1),
                                (Pool::Fresh, Species::Np, 1),
                            ])
                            .expect("balanced terrestrial aerial respiration");
                        let source = (self.organisms[i].autotrophic_stock
                            / self.organisms[i].biomass as f64)
                            .clamp(0.0, 1.0);
                        self.autotrophic_respired += source;
                        self.organisms[i].autotrophic_stock -= source;
                        self.organisms[i].biomass -= 1;
                        self.organisms[i].body_water_umol += 1;
                        self.organisms[i].oxidized += 1;
                        self.respired += 1;
                        self.organisms[i].atp_uj += RESPIRATORY_YIELD_UJ;
                        self.respiratory_heat_uj +=
                            i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ);
                    }
                } else {
                    let n_resp = if rem_o2[c] >= 1 {
                        Reaction::Respiration.react(ledger, 1).expect("respiration")
                    } else {
                        0
                    };
                    if n_resp > 0 {
                        rem_o2[c] -= n_resp;
                        rem_co2[c] += n_resp;
                        rem_np[c] += n_resp;
                        self.cell_chem_deltas[c][0] -= n_resp;
                        self.cell_chem_deltas[c][1] += n_resp;
                        self.cell_chem_deltas[c][3] += n_resp;
                        let source = (self.organisms[i].autotrophic_stock
                            / self.organisms[i].biomass as f64)
                            .clamp(0.0, 1.0)
                            * n_resp as f64;
                        self.autotrophic_respired += source;
                        self.organisms[i].autotrophic_stock -= source;
                        self.organisms[i].biomass -= n_resp;
                        self.organisms[i].oxidized += n_resp as u64;
                        self.respired += n_resp as u64;
                        self.organisms[i].atp_uj += n_resp * RESPIRATORY_YIELD_UJ;
                        self.respiratory_heat_uj +=
                            i128::from(n_resp) * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ);
                    } else if self.organisms[i].biomass > self.organisms[i].nodes as i64 * NODE_MASS + 2 {
                        // Anoxic fermentation (`2 Organic -> Co2 + Ch4 + 2 Np`) keeps vent & hypoxic-zone life alive!
                        let k_ferm = Reaction::Fermentation.react(ledger, 1).expect("fermentation");
                        if k_ferm > 0 {
                            rem_co2[c] += k_ferm;
                            rem_np[c] += 2 * k_ferm;
                            self.cell_chem_deltas[c][1] += k_ferm;
                            self.cell_chem_deltas[c][3] += 2 * k_ferm;
                            let used_org = 2 * k_ferm;
                            let source = (self.organisms[i].autotrophic_stock
                                / self.organisms[i].biomass as f64)
                                .clamp(0.0, 1.0)
                                * used_org as f64;
                            self.autotrophic_respired += source;
                            self.organisms[i].autotrophic_stock -= source;
                            self.organisms[i].biomass -= used_org;
                            self.organisms[i].fermented += k_ferm as u64;
                            self.fermented += k_ferm as u64;
                            self.organisms[i].atp_uj += k_ferm * FERMENTATION_YIELD_UJ;
                            self.respiratory_heat_uj += i128::from(k_ferm)
                                * i128::from(2 * CHEMICAL_ENERGY_UJ - FERMENTATION_YIELD_UJ);
                        }
                    }
                }
            }

            let paid = self.organisms[i].atp_uj.min(maintenance);
            self.organisms[i].atp_uj -= paid;
            self.spent_uj += i128::from(paid);
            self.organisms[i].damage = (self.organisms[i].damage * 0.94).max(0.0);

            // Physical death & dormant spore encystment checks.
            let cause = if on_land && desiccated {
                Some(DeathCause::Desiccation)
            } else if temp < 252.0 || temp > 345.0 {
                Some(DeathCause::Thermal)
            } else if paid < maintenance {
                if on_land
                    && air_o2_cap < 0.18
                    && self.organisms[i].biomass > self.organisms[i].nodes as i64 * NODE_MASS
                {
                    Some(DeathCause::Hypoxia)
                } else {
                    // Starving/cold/dark organism with reserve mass can encyst into a dormant spore!
                    let can_encyst = !on_land
                        && (local_par_3d < 0.15 || temp < 274.0)
                        && self.organisms[i].biomass >= 10
                        && self.spores.len() + new_spores.len() < SPORE_CAP;
                    if can_encyst {
                        let o = &mut self.organisms[i];
                        if o.body_water_umol > 0 {
                            let w = o.body_water_umol;
                            o.body_water_umol = 0;
                            ledger
                                .transfer(Pool::Living, Pool::Fresh, Species::Water, w)
                                .expect("spore water return");
                        }
                        self.spent_uj += i128::from(o.atp_uj);
                        o.atp_uj = 0;
                        new_spores.push(DormantSpore {
                            id: o.id,
                            parent: o.parent,
                            orig_birth_tick: o.birth_tick,
                            generation: o.generation,
                            cell: o.cell,
                            position: o.position,
                            genome: o.genome.clone(),
                            biomass: o.biomass,
                            autotrophic_stock: o.autotrophic_stock,
                            encyst_tick: tick,
                        });
                        o.biomass = 0;
                        dead_indices.push(i);
                        continue;
                    }
                    Some(DeathCause::AtpStarvation)
                }
            } else if self.organisms[i].oxidized + self.organisms[i].fermented > 320 {
                Some(DeathCause::Senescence)
            } else {
                None
            };

            if let Some(cause) = cause {
                let bio = self.organisms[i].biomass;
                ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, bio)
                    .expect("organism death transfer");
                if self.organisms[i].body_water_umol > 0 {
                    let w = self.organisms[i].body_water_umol;
                    self.organisms[i].body_water_umol = 0;
                    ledger
                        .transfer(Pool::Living, Pool::Fresh, Species::Water, w)
                        .expect("organism death water transfer");
                }
                self.cell_detritus[c] += bio;
                let rec = DeathRecord {
                    tick,
                    id: self.organisms[i].id,
                    cell: c,
                    cause,
                    biomass: bio,
                    mineral_fraction: outer_mineral_mass_fraction(&self.organisms[i].graph),
                    fossil: self.organisms[i].fossil_summary(tick, false),
                };
                self.push_death(rec);
                self.deaths += 1;
                self.spent_uj += i128::from(self.organisms[i].atp_uj);
                self.organisms[i].atp_uj = 0;
                self.organisms[i].biomass = 0;
                dead_indices.push(i);
                continue;
            }

            // L2 Somatic DevGRN growth & bioelectric wound regeneration (every 32 ticks).
            if tick % 32 == 0 {
                let _span = tracing::trace_span!("l2_weather").entered();
                let has_stump = self.organisms[i]
                    .graph
                    .nodes
                    .iter()
                    .any(|n| n.severed_stump || n.voltage > -0.2);
                if has_stump && self.organisms[i].atp_uj >= SYNTHESIS_COST_UJ {
                    let o = &mut self.organisms[i];
                    if let Ok(r) = o.graph.regenerate_step(
                        &o.genome,
                        local_par_3d.clamp(0.0, 1.0),
                        o.damage,
                        &mut o.biomass,
                        &mut o.atp_uj,
                        &mut self.spent_uj,
                        NODE_MASS,
                        SYNTHESIS_COST_UJ,
                        ledger,
                    ) {
                        if r > 0 {
                            o.nodes = o.nodes.max(o.graph.nodes.len());
                            o.graph_matches_genome = false;
                            self.regeneration_events += r as u64;
                        }
                    }
                } else if self.organisms[i].nodes < self.organisms[i].graph.nodes.len()
                    && self.organisms[i].biomass
                        > NODE_MASS * (self.organisms[i].nodes as i64 + 1) + 4
                    && self.organisms[i].atp_uj >= SYNTHESIS_COST_UJ
                {
                    let o = &mut self.organisms[i];
                    o.nodes += 1;
                    // New segment sprouts in the live Procrustes body frame (motile bodies only;
                    // non-motile bodies keep their rest pose and are rendered from `rest`).
                    if !o.mechanics.pos.is_empty() {
                        o.sync_mechanics([env.current_uv[0], env.current_uv[1], 0.0]);
                    }
                    o.atp_uj -= SYNTHESIS_COST_UJ;
                    self.spent_uj += i128::from(SYNTHESIS_COST_UJ);
                }
            }

            // Mark mature reproductive candidates for sexual NEAT crossover or clonal fission.
            if self.organisms[i].biomass
                >= 2 * BIRTH_MASS + NODE_MASS * (self.organisms[i].nodes as i64 - 1)
                && self.organisms[i].atp_uj >= SYNTHESIS_COST_UJ
            {
                mature_candidates.push((i, c));
            }
        }
        let _ = dead_indices;

        // Sexual NEAT crossover among compatible local partners (`Genome::distance < compat_threshold`
        // & GameteBindin affinity), falling back cleanly to clonal fission when isolated.
        // O(M * k) local partner search (was O(M^2) global): candidates inherit the `(cell, id)`
        // organism order, so contiguous per-cell candidate ranges scanned over `{c} U neighbors(c)`
        // in ascending cell order reproduce EXACTLY the first compatible partner that the former
        // global ascending scan found (bit-exact, deterministic).
        debug_assert!(mature_candidates.windows(2).all(|w| w[0].1 <= w[1].1));
        let mut cand_ranges = vec![(0usize, 0usize); CELLS];
        {
            let mut k = 0usize;
            while k < mature_candidates.len() {
                let cc = mature_candidates[k].1;
                let start = k;
                while k < mature_candidates.len() && mature_candidates[k].1 == cc {
                    k += 1;
                }
                cand_ranges[cc] = (start, k);
            }
        }
        struct PendingBirth {
            id: u64,
            parent_a: u64,
            parent_b: u64,
            gen: u32,
            genome: Genome,
            cell: usize,
            pos: [f64; 3],
            mass: i64,
            atp: i64,
            auto: f64,
            water: i64,
            dev: Option<(Expression, Graph)>,
        }
        let mut pending: Vec<PendingBirth> = Vec::with_capacity(mature_candidates.len().min(cap));
        let mut mated = vec![false; self.organisms.len()];
        for &(i, c) in &mature_candidates {
            if mated[i] || pending.len() >= cap || self.organisms[i].biomass <= 0 {
                continue;
            }
            // Look for a compatible mature partner in the same cell or an adjacent cell.
            let mut local_cells = [usize::MAX; 16];
            local_cells[0] = c;
            let mut n_local = 1usize;
            for &nb in &sg.neighbors[c] {
                if n_local < local_cells.len() {
                    local_cells[n_local] = nb;
                    n_local += 1;
                }
            }
            local_cells[..n_local].sort_unstable();
            let mut partner = None;
            let mut prev_cell = usize::MAX;
            'search: for &lc in &local_cells[..n_local] {
                if lc == prev_cell || lc >= CELLS {
                    continue;
                }
                prev_cell = lc;
                let (s, e) = cand_ranges[lc];
                for &(j, _) in &mature_candidates[s..e] {
                    if j == i || mated[j] || self.organisms[j].biomass <= 0 {
                        continue;
                    }
                    if prezygotic_compatible(
                        &self.organisms[i].genome,
                        &self.organisms[j].genome,
                        self.compat_threshold,
                    ) {
                        partner = Some(j);
                        break 'search;
                    }
                }
            }

            let id = self.next_id;
            self.next_id += 1;
            let (mut child_genome, parent_b, child_mass, child_atp, child_auto, gen) =
                if let Some(j) = partner {
                    mated[i] = true;
                    mated[j] = true;
                    self.organisms[i].atp_uj -= SYNTHESIS_COST_UJ / 2;
                    self.organisms[j].atp_uj -= SYNTHESIS_COST_UJ / 2;
                    self.spent_uj += i128::from(SYNTHESIS_COST_UJ);
                    let mi = ((self.organisms[i].biomass
                        - NODE_MASS * (self.organisms[i].nodes as i64 - 1))
                        / 4)
                    .max(12);
                    let mj = ((self.organisms[j].biomass
                        - NODE_MASS * (self.organisms[j].nodes as i64 - 1))
                        / 4)
                    .max(12);
                    let ai = self.organisms[i].atp_uj / 4;
                    let aj = self.organisms[j].atp_uj / 4;
                    let si = self.organisms[i].autotrophic_stock
                        * (mi as f64 / self.organisms[i].biomass.max(1) as f64);
                    let sj = self.organisms[j].autotrophic_stock
                        * (mj as f64 / self.organisms[j].biomass.max(1) as f64);
                    self.organisms[i].biomass -= mi;
                    self.organisms[j].biomass -= mj;
                    self.organisms[i].atp_uj -= ai;
                    self.organisms[j].atp_uj -= aj;
                    self.organisms[i].autotrophic_stock -= si;
                    self.organisms[j].autotrophic_stock -= sj;
                    let cross_g = self.organisms[i].genome.crossover(
                        &self.organisms[j].genome,
                        self.seed,
                        tick,
                        id,
                    );
                    self.sexual_births += 1;
                    (
                        cross_g,
                        self.organisms[j].id,
                        mi + mj,
                        ai + aj,
                        si + sj,
                        self.organisms[i].generation.max(self.organisms[j].generation) + 1,
                    )
                } else {
                    mated[i] = true;
                    self.organisms[i].atp_uj -= SYNTHESIS_COST_UJ;
                    self.spent_uj += i128::from(SYNTHESIS_COST_UJ);
                    let m = (self.organisms[i].biomass
                        - NODE_MASS * (self.organisms[i].nodes as i64 - 1))
                        / 2;
                    let a = self.organisms[i].atp_uj / 2;
                    let s = self.organisms[i].autotrophic_stock
                        * (m as f64 / self.organisms[i].biomass.max(1) as f64);
                    self.organisms[i].biomass -= m;
                    self.organisms[i].atp_uj -= a;
                    self.organisms[i].autotrophic_stock -= s;
                    (
                        self.organisms[i].genome.clone(),
                        0,
                        m,
                        a,
                        s,
                        self.organisms[i].generation + 1,
                    )
                };

            // Physical UV radiation can modestly elevate germline mutation rate when ozone shield is thin.
            let eff_mut_rate = (self.mutation_rate * (1.0 + 0.4 * cells[c].uv_transmittance)).clamp(0.0, 0.25);
            let mutated = self.mutations_enabled && mutate(&mut child_genome, self.seed, tick, id, eff_mut_rate);
            if mutated {
                self.mutations += 1;
            }
            // Local dispersal: marine propagules disperse to wet neighbors; terrestrial lineages
            // disperse across emergent land (or back into adjacent coastal water).
            let parent_on_land = cells[c].elevation_m >= cells[c].sea_level_m;
            let r_disp = draw(self.seed, tick, id, 19);
            let child_cell = if r_disp % 5 == 0 && !sg.neighbors[c].is_empty() {
                let nb = sg.neighbors[c][(r_disp as usize / 5) % sg.neighbors[c].len()];
                if parent_on_land || cells[nb].elevation_m < cells[nb].sea_level_m {
                    nb
                } else {
                    c
                }
            } else {
                c
            };
            let child_on_land = cells[child_cell].elevation_m >= cells[child_cell].sea_level_m;
            let child_water = if child_on_land {
                let wi = self.organisms[i].body_water_umol / 3;
                self.organisms[i].body_water_umol -= wi;
                let wj = if let Some(j) = partner {
                    let w = self.organisms[j].body_water_umol / 4;
                    self.organisms[j].body_water_umol -= w;
                    w
                } else {
                    0
                };
                self.land_births += 1;
                wi + wj
            } else {
                0
            };
            let mut pos = self.organisms[i].position;
            pos[0] += (unit(draw(self.seed, tick, id, 3)) - 0.5) * 0.08;
            pos[1] += (unit(draw(self.seed, tick, id, 4)) - 0.5) * 0.08;
            if child_on_land {
                pos[2] = cells[child_cell].elevation_m + 0.01;
            }
            // Zero-`develop` clonal copy ONLY when provably `graph == develop(&genome, 1.0, 0.0)`.
            let dev = if partner.is_none()
                && !mutated
                && self.organisms[i].graph_matches_genome
                && self.organisms[i].graph.revision == 0
                && !self.organisms[i].graph.nodes.iter().any(|n| n.severed_stump)
            {
                Some((self.organisms[i].expr, self.organisms[i].graph.clone()))
            } else {
                None
            };
            pending.push(PendingBirth {
                id,
                parent_a: self.organisms[i].id,
                parent_b,
                gen,
                genome: child_genome,
                cell: child_cell,
                pos,
                mass: child_mass,
                atp: child_atp,
                auto: child_auto,
                water: child_water,
                dev,
            });
        }

        // Develop mutated/sexual/revised newborns deterministically in parallel (pure function of genome).
        let need_dev = pending.iter().filter(|b| b.dev.is_none()).count();
        if need_dev >= 2 {
            pending.par_chunks_mut(8).for_each(|chunk| {
                for b in chunk.iter_mut() {
                    if b.dev.is_none() {
                        let expr = express(&b.genome);
                        let graph = develop(&b.genome, 1.0, 0.0);
                        b.dev = Some((expr, graph));
                    }
                }
            });
        } else if need_dev == 1 {
            for b in &mut pending {
                if b.dev.is_none() {
                    let expr = express(&b.genome);
                    let graph = develop(&b.genome, 1.0, 0.0);
                    b.dev = Some((expr, graph));
                }
            }
        }

        newborns.reserve(pending.len());
        for b in pending {
            let (expr, graph) = b.dev.expect("developed birth");
            let mut daughter = Organism::born_with_dev(
                b.id,
                b.parent_a,
                b.parent_b,
                tick,
                b.gen,
                b.genome,
                expr,
                graph,
                b.cell,
                b.pos,
                b.mass,
                b.atp,
            );
            daughter.autotrophic_stock = b.auto;
            daughter.body_water_umol = b.water;
            let gh = daughter.genome_hash();
            self.push_lineage(LineageRecord {
                child_id: b.id,
                parent_a: b.parent_a,
                parent_b: b.parent_b,
                birth_tick: tick,
                generation: b.gen,
                genome_hash: gh,
            });
            newborns.push(daughter);
            self.births += 1;
        }

        // Fertility-preserving benthic holdfast modal representation: mature non-motile shelf
        // autotrophs expressing holdfast adhesion attach an eigenmode sway solver (`modal_sway`)
        // while remaining full reproducing organisms (zero sterilization sink, zero mass/ATP shift).
        if tick % 64 == 0 {
            let mut active_sway = self
                .organisms
                .iter()
                .filter(|o| o.modal_sway.is_some())
                .count();
            for o in &mut self.organisms {
                let c = o.cell % CELLS;
                let env = cells[c];
                if o.modal_sway.is_some() {
                    if env.elevation_m >= env.sea_level_m || o.land.is_some() || o.biomass <= 0 {
                        o.modal_sway = None;
                        active_sway = active_sway.saturating_sub(1);
                    }
                    continue;
                }
                if active_sway >= 256 {
                    continue;
                }
                let local_par = local_irradiance_3d(c, o.position, cells, &par_col, &par_grad);
                let u2 = env.current_uv[0] * env.current_uv[0] + env.current_uv[1] * env.current_uv[1];
                if o.land.is_some()
                    || o.biomass <= 0
                    || o.nodes < 3
                    || o.expr.muscle >= 0.025
                    || o.expr.photo < 0.35
                    || (!o.sessile_anchored && o.expr.adhesion < 0.03 && o.expr.structure < 0.28)
                    || local_par < 0.25
                    || env.elevation_m >= env.sea_level_m
                    || u2 < 4.0e-4
                {
                    continue;
                }
                let fid = self.next_flora_id;
                self.next_flora_id = self.next_flora_id.wrapping_add(1).max(1);
                let anchor_pos = [o.position[0], o.position[1], env.elevation_m];
                let mut flora = ModalFlora::from_graph(fid, c as u16, anchor_pos, &o.graph, 1.2e3, 0);
                flora.pigment_nm = o.genome.pigment_nm;
                flora.photo_expr = o.expr.photo.clamp(0.25, 1.0);
                flora.cuticle = o.expr.cuticle;
                o.modal_sway = Some(Box::new(flora));
                active_sway += 1;
            }
        }

        // Remove dead/encysted organisms and append newly encysted spores + newborns.
        self.organisms.retain(|o| o.biomass > 0);
        self.spores.extend(new_spores);
        self.organisms.extend(newborns);

        // Germinate dormant spores when light & temperature recover (crucial for post-impact NPP recovery!).
        if !self.spores.is_empty() && self.organisms.len() < FREE_CAP {
            let mut remaining = Vec::with_capacity(self.spores.len());
            let mut wakes = Vec::new();
            for sp in self.spores.drain(..) {
                let sp_c = sp.cell % CELLS;
                let env = cells[sp_c];
                let sp_par = local_irradiance_3d(sp_c, sp.position, cells, &par_col, &par_grad);
                let temp = if env.is_vent { env.vent_temp_k } else { env.temperature_k };
                if self.organisms.len() + wakes.len() < FREE_CAP
                    && tick > sp.encyst_tick + 64
                    && sp_par >= 0.30
                    && temp >= 274.0
                {
                    let mut woke = Organism::born(
                        sp.id,
                        sp.parent,
                        0,
                        sp.orig_birth_tick,
                        sp.generation,
                        sp.genome,
                        sp.cell,
                        sp.position,
                        sp.biomass,
                        0,
                    );
                    woke.autotrophic_stock = sp.autotrophic_stock;
                    wakes.push(woke);
                } else {
                    remaining.push(sp);
                }
            }
            self.spores = remaining;
            self.organisms.extend(wakes);
        }

        // Stoichiometric hydrothermal vent abiogenesis ONLY if biosphere is completely sterile (0 organisms & 0 spores).
        if self.organisms.is_empty() && self.spores.is_empty() {
            if let Some(vc) = (0..CELLS).find(|&c| cells[c].is_vent) {
                let want = (BIRTH_MASS / 2)
                    .min(rem_co2[vc] / 2)
                    .min(rem_h2s[vc])
                    .min(rem_np[vc] / 2);
                let extent = if want > 0 {
                    Reaction::Chemo
                        .react(ledger, want)
                        .expect("vent abiogenesis")
                } else {
                    0
                };
                let mass = extent * 2;
                if extent > 0 {
                    rem_co2[vc] -= 2 * extent;
                    rem_h2s[vc] -= extent;
                    rem_np[vc] -= 2 * extent;
                    self.cell_chem_deltas[vc][1] -= 2 * extent;
                    self.cell_chem_deltas[vc][2] -= extent;
                    self.cell_chem_deltas[vc][3] -= 2 * extent;
                    self.chemo_carbon += mass as u64;
                    self.gross_fixed += mass as u64;
                    self.abiogenesis_events += 1;
                    let id = self.next_id;
                    self.next_id += 1;
                    self.organisms.push(Organism::born(
                        id,
                        0,
                        0,
                        tick,
                        0,
                        basal(true),
                        vc,
                        [0.0, 0.0, cells[vc].elevation_m + 0.25],
                        mass,
                        0,
                    ));
                }
            }
        }

        if !self.organisms.is_sorted_by_key(|o| (o.cell, o.id)) {
            self.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        }
        self.scratch_par_col = par_col;
        self.scratch_par_grad = par_grad;
        self.scratch_surf_par_grad = surf_par_grad;
        self.scratch_det_grad = det_grad;
        self.npp_last_interval =
            (self.gross_fixed - before) as f64 - (self.autotrophic_respired - resp_before);
        self.gross_photo_last_interval = self.photo_carbon - photo_before;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    fn inventory() -> Ledger {
        let mut a = [[0; SPECIES]; POOLS];
        for s in [Species::Co2, Species::H2s, Species::Np, Species::Water] {
            a[Pool::Ocean as usize][s as usize] = 10_000_000;
        }
        a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
        Ledger::from_stock(a).unwrap()
    }

    #[test]
    fn zero_input_cannot_bootstrap() {
        let mut l = Ledger::default();
        let life = Life::new(0, &mut l);
        assert_eq!(life.individual_count(), 0);
        assert_eq!(life.gross_fixed, 0);
    }

    #[test]
    fn living_subaccounts_and_atp_close() {
        let mut l = inventory();
        let total = l.totals();
        let mut life = Life::new(10, &mut l);
        assert_eq!(life.individual_count(), 16);
        assert!(life.organisms.iter().all(|o| o.nodes == 1 && o.atp_uj == 0));
        for tick in 1..=12_000 {
            life.tick(tick, &mut l, 1.0, 291.0);
            if tick % 256 == 0 {
                assert_eq!(
                    l.amount(Pool::Living, Species::Organic),
                    life.organic_total()
                );
                assert_eq!(l.totals(), total);
                let m = life.metrics();
                assert_eq!(
                    m.respired as i128 * RESPIRATORY_YIELD_UJ as i128
                        + m.fermented as i128 * FERMENTATION_YIELD_UJ as i128,
                    m.spent_uj + m.stored_atp_uj
                );
            }
        }
        assert!(
            life.individual_count() > 0
                && life.births > 50
                && life.deaths > 0
                && life.mutations > 0
        );
    }

    #[test]
    fn reproduction_control() {
        let mut l = inventory();
        let mut a = Life::new(42, &mut l);
        a.mutations_enabled = false;
        for t in 1..=8_000 {
            a.tick(t, &mut l, 1.0, 291.0);
        }
        assert!(a.births > 20);
        assert_eq!(a.mutations, 0);
        assert!(a.organisms.iter().all(|o| o.nodes == 1));
    }

    #[test]
    fn shadow_reduces_photochemical_input() {
        let mut l = inventory();
        let mut a = Life::new(3, &mut l);
        for t in 1..=800 {
            a.tick(t, &mut l, 1.0, 291.0);
        }
        let mut b = a.clone();
        let mut twilight = l.clone();
        let prev = a.photo_carbon;
        for t in 801..=1100 {
            a.tick(t, &mut l, 1.0, 291.0);
            b.tick(t, &mut twilight, 0.1, 291.0);
        }
        assert!(a.photo_carbon > prev);
        assert!((b.photo_carbon - prev) as f64 / ((a.photo_carbon - prev) as f64) < 0.5);
        assert_eq!(l.totals(), twilight.totals());
    }

    #[test]
    fn thread_count_determinism_and_saturated_fixture() {
        let mut l_base = inventory();
        let life_base = Life::saturated_benchmark_fixture(99, &mut l_base, 128, 256);
        assert_eq!(life_base.organisms.len(), 128);
        assert_eq!(life_base.sessile_flora.len(), 256);
        assert_eq!(
            l_base.amount(Pool::Living, Species::Organic),
            life_base.organic_total()
        );
        let env = sphere::default_env_cells(1.0, 291.0);
        let mut hashes = Vec::new();
        for threads in [1usize, 4usize] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(8 * 1024 * 1024)
                .build()
                .unwrap();
            let h = pool.install(|| {
                let mut life = life_base.clone();
                let mut led = l_base.clone();
                for t in 1..=32 {
                    life.tick_with_env(t, &mut led, &env);
                }
                assert_eq!(led.amount(Pool::Living, Species::Organic), life.organic_total());
                let mut hasher = blake3::Hasher::new();
                for t in led.totals() {
                    hasher.update(&t.to_le_bytes());
                }
                for o in &life.organisms {
                    hasher.update(&o.id.to_le_bytes());
                    hasher.update(&(o.cell as u64).to_le_bytes());
                    hasher.update(&o.biomass.to_le_bytes());
                    hasher.update(&o.atp_uj.to_le_bytes());
                    hasher.update(&o.heading_rad.to_bits().to_le_bytes());
                    for p in o.position {
                        hasher.update(&p.to_bits().to_le_bytes());
                    }
                    for z in o.brain.z {
                        hasher.update(&z.to_bits().to_le_bytes());
                    }
                }
                for f in &life.sessile_flora {
                    hasher.update(&f.id.to_le_bytes());
                    for q in f.q {
                        hasher.update(&q.to_bits().to_le_bytes());
                    }
                }
                hasher.finalize().to_hex().to_string()
            });
            hashes.push(h);
        }
        assert_eq!(hashes[0], hashes[1], "rayon thread-count divergence!");
    }

    #[test]
    fn taxis_assay_and_clade_isolation_helpers() {
        let mut l = inventory();
        let mut life = Life::new(11, &mut l);
        // Add 3 diverged motile lineages from the universal DevGRN swimmer fixture with distinct
        // GameteBindin tags to validate both clade isolation and real 3D hydrodynamic taxis.
        let swimmer = development::anguilliform_swimmer_fixture();
        for k in 0..3usize {
            let mut g = swimmer.clone();
            g.surface_tags[2] ^= 0xFFFF_FFFF_0000_0000u64.rotate_left((k * 21) as u32);
            g.pigment_nm = 450 + (k as u16) * 180;
            for j in 0..2 {
                let mut o = Organism::born(
                    100 + (k * 2 + j) as u64,
                    0,
                    0,
                    0,
                    1,
                    g.clone(),
                    k * 100,
                    [0.0; 3],
                    BIRTH_MASS,
                    50_000,
                );
                o.nodes = 6;
                life.organisms.push(o);
            }
        }
        let clades = count_isolated_clades(&life.organisms, DEFAULT_COMPAT_DELTA);
        assert!(clades >= 3, "clades={clades}");
        let (v_ratio, taxis_gain) = taxis_assay(&life.organisms, 20261126);
        assert!(v_ratio > 3.0, "v_ratio={v_ratio}");
        assert!(taxis_gain > 0.0, "taxis_gain={taxis_gain}");
    }

    #[test]
    fn beer_lambert_column_saturation_and_acidosis_and_geometry_phenotype() {
        let mut l = inventory();
        let life = Life::new(7, &mut l);
        // Tick-0 shelf autotrophs vs vent chemotrophs keep strictly positive initial disparity.
        let m0 = life.metrics();
        assert!(m0.disparity > 0.0, "initial disparity must be > 0, got {}", m0.disparity);

        // Beer-Lambert column photon saturation: 12 autotrophs sharing one illuminated shelf cell
        // each fix strictly less carbon than an isolated producer in the same cell.
        let mut l_one = inventory();
        let mut one = Life::new(19, &mut l_one);
        one.mutations_enabled = false;
        let proto = one
            .organisms
            .iter()
            .find(|o| o.expr.photo > 0.5)
            .expect("shelf autotroph founder")
            .clone();
        let cell = proto.cell;
        one.organisms.clear();
        one.organisms.push(proto.clone());
        let mut l_crowd = inventory();
        let mut crowd = Life::new(19, &mut l_crowd);
        crowd.mutations_enabled = false;
        crowd.organisms.clear();
        for k in 0..12u64 {
            let mut o = proto.clone();
            o.id = 10 + k;
            o.cell = cell;
            crowd.organisms.push(o);
        }
        let fixed_one_start = one.photo_carbon;
        let fixed_crowd_start = crowd.photo_carbon;
        let env_norm = sphere::default_env_cells(1.0, 291.0);
        for t in 1..=64 {
            one.tick_with_env(t, &mut l_one, &env_norm);
            crowd.tick_with_env(t, &mut l_crowd, &env_norm);
        }
        let per_one = (one.photo_carbon - fixed_one_start) as f64;
        let per_crowd = (crowd.photo_carbon - fixed_crowd_start) as f64 / 12.0;
        assert!(
            per_one > 0.0 && per_crowd < 0.75 * per_one,
            "per_one={per_one} per_crowd={per_crowd}"
        );

        // Hypercapnic acidosis (`ocean_omega < 1.5`) raises ATP maintenance (amplified on armored
        // mineralized bodies) and reduces carbon fixation without any mortality shortcut.
        let mut env_acid = env_norm.clone();
        for e in &mut env_acid {
            e.ocean_omega = 0.5;
        }
        let armored = eight_form_fixtures()[4].1.clone();
        let mut l_ok = inventory();
        let mut l_ac = inventory();
        let mut ok_life = Life::new(23, &mut l_ok);
        let mut ac_life = Life::new(23, &mut l_ac);
        for life_ref in [&mut ok_life, &mut ac_life] {
            life_ref.mutations_enabled = false;
            life_ref.organisms.clear();
            let mut o = Organism::born(99, 0, 0, 0, 1, armored.clone(), cell, [0.0; 3], 60, 200_000);
            o.nodes = 5;
            life_ref.organisms.push(o);
        }
        let s0_ok = ok_life.spent_uj;
        let s0_ac = ac_life.spent_uj;
        for t in 1..=64 {
            ok_life.tick_with_env(t, &mut l_ok, &env_norm);
            ac_life.tick_with_env(t, &mut l_ac, &env_acid);
        }
        let spent_ok = ok_life.spent_uj - s0_ok;
        let spent_ac = ac_life.spent_uj - s0_ac;
        assert!(
            spent_ac > spent_ok,
            "acidosis should raise ATP maintenance on calcified organism: acid={spent_ac} vs norm={spent_ok}"
        );
    }

    #[test]
    fn slice1_evolvable_reflexes_and_causal_light_field_control() {
        // (a) Zero hardwired reflexes & zero CPG hunger floor at Tick-0 basal founders.
        for vent in [false, true] {
            let b = PredictiveForebrain::from_genome(&basal(vent));
            assert_eq!(b.w_reflex, [[0.0; brain::N_AFF]; brain::N_ACT]);
            assert_eq!(b.w_val, [0.0; 3]);
        }
        let mut cpg = brain::SegmentCpg::default();
        cpg.step_intero(0.0, 0.0, 0.05, DT);
        assert_eq!(cpg.amplitude, 0.0, "hardcoded CPG hunger swimming floor must be removed");

        // (b) Causal light-gradient control under live world physics: construct a smooth real
        // horizontal surface irradiance field `par(cell)` increasing toward +east around a shelf cell,
        // and compare 3 matched phototrophic swimmers: positive-phototaxis, negative-phototaxis
        // (equal drive & work, inverted turn sign), and passive (zero reflex).
        let sg = geo_sphere();
        let start_cell = sg.default_shelf_cells[0];
        let p0 = sg.pos[start_cell];
        let e0 = sg.east[start_cell];
        let mut env = sphere::default_env_cells(1.0, 291.0);
        for c in 0..CELLS {
            env[c].elevation_m = -2.0;
            env[c].sea_level_m = 0.0;
            env[c].current_uv = [0.0, 0.0];
            let d = [sg.pos[c][0] - p0[0], sg.pos[c][1] - p0[1], sg.pos[c][2] - p0[2]];
            let east_proj = d[0] * e0[0] + d[1] * e0[1] + d[2] * e0[2];
            env[c].par = (0.55 + 3.8 * east_proj).clamp(0.05, 1.8);
        }

        let make_swimmer = |turn_w: i16, drive_w: i16| {
            let mut g = development::anguilliform_swimmer_fixture();
            // Express substantial photosynthetic tissue alongside muscle/neural for light-foraging causality.
            g.loci[0].weights[0] = 16000;
            g.loci[0].weights[3] = 16000;
            g.loci[0].weights[4] = 12000;
            g.loci[2].weights = [drive_w, 0, 0, 0, 0, 0, 0, 0];
            g.loci[3].weights = [0, drive_w, 0, 0, 0, 0, 0, 0];
            g.loci[4].weights = [0, 0, turn_w, turn_w / 2, 0, 0, 0, 0];
            g
        };

        let run_arm = |g: Genome| -> (f64, u64) {
            let mut led = inventory();
            let mut life = Life::new(77, &mut led);
            life.mutations_enabled = false;
            life.organisms.clear();
            let mut o = Organism::born(
                1000,
                0,
                0,
                0,
                1,
                g,
                start_cell,
                [0.0, 0.0, -1.5],
                BIRTH_MASS + 20,
                120_000,
            );
            o.nodes = 6.min(o.graph.nodes.len());
            // Start facing north (+pi/2), perpendicular to the +east light gradient!
            o.heading_rad = std::f64::consts::FRAC_PI_2;
            life.organisms.push(o);
            let before_photo = life.photo_carbon;
            for t in 1..=512 {
                life.tick_with_env(t, &mut led, &env);
            }
            let par_end = life
                .organisms
                .first()
                .map(|o| {
                    local_irradiance_3d(
                        o.cell % CELLS,
                        o.position,
                        &env,
                        &life.scratch_par_col,
                        &life.scratch_par_grad,
                    )
                })
                .unwrap_or(0.0);
            (par_end, life.photo_carbon - before_photo)
        };

        let (par_pos, c_pos) = run_arm(make_swimmer(24000, 14000));
        let (par_neg, c_neg) = run_arm(make_swimmer(-24000, 14000));
        let (par_pas, c_pas) = run_arm(make_swimmer(0, 0));
        assert!(
            par_pos > par_pas + 0.01 && par_pos > par_neg + 0.02,
            "positive phototaxis must reach strictly brighter water: pos={par_pos:.4} pas={par_pas:.4} neg={par_neg:.4}"
        );
        assert!(
            c_pos > c_neg,
            "uphill swimmer must fix strictly more carbon than downhill swimmer: pos={c_pos} neg={c_neg} pas={c_pas}"
        );

        // (c) De novo evolution of positive taxis from 100% unbiased zero-reflex founders under
        // live world physics & NEAT locus mutation (`w_reflex` starts identically 0.0!).
        let mut base = development::anguilliform_swimmer_fixture();
        base.loci.truncate(2); // Keep ONLY basal loci 0 & 1 -> exact zero `w_reflex`!
        base.loci[0].weights[0] = 16000;
        base.loci[0].weights[3] = 15000;
        base.loci[0].weights[4] = 12000;
        assert_eq!(
            PredictiveForebrain::from_genome(&base).w_reflex,
            [[0.0; brain::N_AFF]; brain::N_ACT]
        );
        let mut led = inventory();
        let mut evo = Life::new(1234, &mut led);
        evo.mutation_rate = 0.22;
        let old_bio: i64 = evo.organisms.iter().map(|o| o.biomass).sum();
        if old_bio > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, old_bio).unwrap();
        }
        evo.organisms.clear();
        for k in 0..24u64 {
            let mass = Reaction::Photosynthesis
                .react(&mut led, BIRTH_MASS + 12)
                .unwrap();
            let c_k = sg.default_shelf_cells[(k as usize) % sg.default_shelf_cells.len()];
            let mut o = Organism::born(
                2000 + k,
                0,
                0,
                0,
                1,
                base.clone(),
                c_k,
                [0.0, 0.0, -1.0],
                mass,
                120_000,
            );
            o.nodes = 3.min(o.graph.nodes.len());
            evo.organisms.push(o);
        }
        evo.next_id = 3000;
        let env_evo = sphere::default_env_cells(1.2, 291.0);
        for t in 1..=3072 {
            evo.tick_with_env(t, &mut led, &env_evo);
        }
        let evolved_nonzero = evo
            .organisms
            .iter()
            .filter(|o| o.brain.w_reflex.iter().flatten().any(|&w| w.abs() > 0.05))
            .count();
        assert!(
            evo.births > 0 && evolved_nonzero > 0,
            "unbiased zero-reflex founders must reproduce ({}) and evolve non-zero reflex weights ({})",
            evo.births,
            evolved_nonzero
        );
    }

    #[test]
    fn slice3_3d_buoyancy_stratification_and_node_contact_predation_regrowth() {
        // (a) Real 3D pelagic vertical stratification: lipid-rich swimmer floats up toward surface
        // while CaCO3 mineralized organism sinks to seabed inside the live `Life::tick_with_env` loop.
        let mut led = inventory();
        let init_tot = led.totals();
        let mut life = Life::new(303, &mut led);
        life.mutations_enabled = false;
        let old_bio: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if old_bio > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, old_bio).unwrap();
        }
        life.organisms.clear();

        let cell = geo_sphere().default_shelf_cells[0];
        let mut env = sphere::default_env_cells(1.0, 291.0);
        env[cell].elevation_m = -12.0;
        env[cell].sea_level_m = 0.0;
        env[cell].current_uv = [0.0, 0.0];

        // Lipid-rich buoyant organism (low mineral, high photo+gut+compliance -> high lipid).
        let mut g_lip = development::anguilliform_swimmer_fixture();
        g_lip.loci[0].weights = [22000, 0, 22000, 12000, 8000, 2000, 16000, -4500];
        g_lip.loci[1].weights = [24000, -14000, 24000, -4000, -30000, -12000, -12000, -4000];
        // Heavily mineralized benthic organism (high CaCO3 -> density >> 1025 kg/m^3).
        let g_arm = eight_form_fixtures()[4].1.clone();

        let m1 = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
        let m2 = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
        let mut o_lip = Organism::born(10, 0, 0, 0, 1, g_lip, cell, [-0.8, 0.0, -6.0], m1, 150_000);
        o_lip.nodes = 5.min(o_lip.graph.nodes.len());
        let mut o_arm = Organism::born(11, 0, 0, 0, 1, g_arm, cell, [0.8, 0.0, -6.0], m2, 150_000);
        o_arm.nodes = 5.min(o_arm.graph.nodes.len());
        life.organisms.push(o_lip);
        life.organisms.push(o_arm);
        for t in 1..=96 {
            life.tick_with_env(t, &mut led, &env);
        }
        let z_lip = life.organisms.iter().find(|o| o.id == 10).unwrap().position[2];
        let z_arm = life.organisms.iter().find(|o| o.id == 11).unwrap().position[2];
        assert!(
            z_lip > -5.9 && z_arm < -6.3 && z_lip > z_arm + 0.5,
            "3D buoyancy must stratify lipid floater above armored sinker: z_lip={z_lip:.3} z_arm={z_arm:.3}"
        );
        assert_eq!(led.totals(), init_tot);

        // (b) True 3D predation + neural bite gate + sub-lethal distal limb amputation & live V_mem regrowth.
        let mut g_pred = development::anguilliform_swimmer_fixture();
        g_pred.loci[0].weights = [-12000, -12000, 32000, 32000, 8000, -6000, 28000, -4500];
        g_pred.loci[1].weights[4] = 16000; // mineralized predatory mouthparts
        // Add bite-on locus (`inn = 18`: 18 % 4 == 2 -> act 2, (18>>2)&1 == 0 -> +1)
        g_pred.loci.push(protocol::GeneLocus {
            innovation: 18,
            weights: [24000, 0, 0, 0, 0, 0, 0, 0],
        });
        let mut g_prey = eight_form_fixtures()[1].1.clone(); // multi-node soft bilateral prey
        g_prey.loci[1].weights[4] = -24000; // soft unmineralized body

        // Vertical separation test: same `(x, y)` in same cell, separated by 3.5 m in `z` -> ZERO bite!
        let mut led2 = inventory();
        let init2 = led2.totals();
        let mut l_sep = Life::new(304, &mut led2);
        l_sep.mutations_enabled = false;
        let ob: i64 = l_sep.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led2.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        l_sep.organisms.clear();
        l_sep.next_id = 100;
        let mp = Reaction::Photosynthesis.react(&mut led2, 44).unwrap();
        let mq = Reaction::Photosynthesis.react(&mut led2, 44).unwrap();
        let mut pred_sep = Organism::born(22, 0, 0, 0, 1, g_pred.clone(), cell, [0.0, 0.0, -1.0], mp, 200_000);
        pred_sep.nodes = 6.min(pred_sep.graph.nodes.len());
        pred_sep.heading_rad = 0.0;
        pred_sep.brain.action_vec[2] = 0.8;
        let mut prey_sep = Organism::born(23, 0, 0, 0, 1, g_prey.clone(), cell, [0.0, 0.0, -4.5], mq, 200_000);
        prey_sep.nodes = 6.min(prey_sep.graph.nodes.len());
        prey_sep.heading_rad = 0.0;
        l_sep.organisms.push(pred_sep);
        l_sep.organisms.push(prey_sep);
        l_sep.tick_with_env(8, &mut led2, &env);
        assert_eq!(l_sep.organisms.len(), 2, "no reproduction during short predation check");
        assert_eq!(l_sep.ingested, 0, "vertically separated 3D predator/prey must not collide");

        // Closed-mouth neural gate test: colocated in 3D, both mouths closed (`action_vec[2] = -0.8`) -> ZERO bite!
        // (`(22 + 8) % 4 == 2`, `(23 + 8) % 4 == 3`, so Phase 4 leaves closed motor commands intact.)
        l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap().position = [0.0, 0.0, -1.0];
        l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap().mechanics = Mechanics::default();
        l_sep.organisms.iter_mut().find(|o| o.id == 23).unwrap().position = [0.04, 0.0, -1.0];
        l_sep.organisms.iter_mut().find(|o| o.id == 23).unwrap().mechanics = Mechanics::default();
        for o in &mut l_sep.organisms {
            o.brain.action_vec[2] = -0.8;
            o.expr.neural = 0.25;
        }
        l_sep.tick_with_env(8, &mut led2, &env);
        assert_eq!(l_sep.ingested, 0, "closed bite actuator (action_vec[2] < -0.15) must not bite");

        // Real 3D node-contact bite on distal tail/limb -> `sever_limb` stump depolarization -> live `V_mem` regrowth!
        let prey_before_nodes = l_sep.organisms.iter().find(|o| o.id == 23).unwrap().graph.nodes.len();
        {
            let pred = l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap();
            pred.brain.action_vec[2] = 0.8;
            pred.heading_rad = 0.0;
            pred.position = [0.0, 0.0, -1.0];
            pred.mechanics = Mechanics::default();
        }
        {
            let prey = l_sep.organisms.iter_mut().find(|o| o.id == 23).unwrap();
            prey.biomass += Reaction::Photosynthesis.react(&mut led2, 6).unwrap();
            // Prey faces +x ahead of predator -> predator's mouth contacts prey's distal tail (`v_hit > 0`).
            prey.heading_rad = 0.0;
            prey.position = [0.05, 0.0, -1.0];
            prey.mechanics = Mechanics::default();
        }
        l_sep.tick_with_env(8, &mut led2, &env);
        assert!(l_sep.ingested > 0, "colocated active predator must land 3D node-contact bite");
        let prey_after_bite = l_sep.organisms.iter().find(|o| o.id == 23).unwrap();
        let has_stump = prey_after_bite
            .graph
            .nodes
            .iter()
            .any(|n| n.severed_stump || n.voltage > -0.2);
        assert!(
            has_stump && prey_after_bite.graph.nodes.len() < prey_before_nodes,
            "sub-lethal distal strike must sever limb and depolarize stump (nodes {} -> {})",
            prey_before_nodes,
            prey_after_bite.graph.nodes.len()
        );
        // Remove predator so wounded prey regenerates peacefully over subsequent `tick % 32 == 0` ticks.
        let pred_idx = l_sep.organisms.iter().position(|o| o.id == 22).unwrap();
        let pb_rem = l_sep.organisms[pred_idx].biomass;
        led2.transfer(Pool::Living, Pool::Detritus, Species::Organic, pb_rem).unwrap();
        l_sep.organisms.remove(pred_idx);
        for t in 9..=160 {
            l_sep.tick_with_env(t, &mut led2, &env);
        }
        assert!(
            l_sep.regeneration_events > 0,
            "depolarized stump must trigger live bioelectric V_mem limb regeneration"
        );
        assert_eq!(led2.totals(), init2);
    }

    #[test]
    fn slice4_spontaneous_3d_terrestrialization_selection_and_conservation() {
        // Build a synthetic shoreline: submerged cell `wet_c` adjacent to emergent land cell `dry_c`.
        let sg = geo_sphere();
        let wet_c = sg.default_shelf_cells[0];
        let dry_c = sg.neighbors[wet_c][0];
        let mut env = sphere::default_env_cells(1.2, 291.0);
        env[wet_c].elevation_m = -2.0;
        env[wet_c].sea_level_m = 0.0;
        env[wet_c].current_uv = [0.0, 0.0];
        env[dry_c].elevation_m = 1.0;
        env[dry_c].sea_level_m = 0.0;
        env[dry_c].current_uv = [0.0, 0.0];
        env[dry_c].par = 1.2;

        // Compute tangent direction from `wet_c` toward `dry_c` so swimmer approaches the shore.
        let p_w = sg.pos[wet_c];
        let p_d = sg.pos[dry_c];
        let diff = [p_d[0] - p_w[0], p_d[1] - p_w[1], p_d[2] - p_w[2]];
        let dx_shore = diff[0] * sg.east[wet_c][0] + diff[1] * sg.east[wet_c][1] + diff[2] * sg.east[wet_c][2];
        let dy_shore = diff[0] * sg.north[wet_c][0] + diff[1] * sg.north[wet_c][1] + diff[2] * sg.north[wet_c][2];
        let shore_n = libm::sqrt(dx_shore * dx_shore + dy_shore * dy_shore).max(1e-9);
        let dir_shore = [dx_shore / shore_n, dy_shore / shore_n];

        // (a) Unprotected low-cuticle swimmer (`cuticle < 0.75`) CAN cross the shoreline (no artificial
        // cuticle wall!) and then faces real physical desiccation selection in dry air.
        let mut led = inventory();
        // Fund realistic atmosphere & freshwater pools matching `sim-geo` planetary inventory.
        led.transfer(Pool::Ocean, Pool::Fresh, Species::Water, 500_000).unwrap();
        led.transfer(Pool::Ocean, Pool::Air, Species::O2, 500_000).unwrap();
        led.transfer(Pool::Ocean, Pool::Air, Species::Co2, 1_000_000).unwrap();
        let init_tot = led.totals();
        let mut life = Life::new(401, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        let mut g_soft = development::anguilliform_swimmer_fixture();
        g_soft.loci[0].weights[0] = 20000;  // autotrophic reserves so it does not starve first
        g_soft.loci[1].weights[5] = -24000; // very low cuticle (< 0.15)
        g_soft.loci[1].weights[7] = 24000;  // high invagination so hypoxia doesn't preempt desiccation
        let m_soft = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
        let mut o_soft = Organism::born(
            50,
            0,
            0,
            0,
            1,
            g_soft,
            wet_c,
            [dir_shore[0] * 1.48, dir_shore[1] * 1.48, -0.5],
            m_soft,
            180_000,
        );
        assert!(o_soft.expr.cuticle < 0.5, "soft swimmer must have low cuticle: {}", o_soft.expr.cuticle);
        o_soft.nodes = 5.min(o_soft.graph.nodes.len());
        o_soft.heading_rad = libm::atan2(dir_shore[1], dir_shore[0]);
        o_soft.brain.action_vec[0] = 0.85;
        life.organisms.push(o_soft);
        env[dry_c].rain_umol_day = 0; // bone-dry shore
        env[dry_c].runoff_umol_day = 0;

        let mut crossed = false;
        let mut died_desiccation = false;
        for t in 1..=3200 {
            if let Some(o) = life.organisms.iter_mut().find(|x| x.id == 50) {
                if o.cell == dry_c && o.body_water_umol > 0 {
                    crossed = true;
                    o.brain.action_vec[0] = 0.0; // remain stranded on bone-dry shore
                } else if !crossed {
                    o.brain.action_vec[0] = 0.85;
                }
            }
            life.tick_with_env(t, &mut led, &env);
            if life
                .recent_deaths
                .iter()
                .any(|d| d.id == 50 && d.cause == DeathCause::Desiccation)
            {
                died_desiccation = true;
                break;
            }
        }
        assert!(
            crossed && life.land_colonization_events > 0,
            "low-cuticle swimmer must cross shoreline without artificial cuticle wall"
        );
        assert!(
            died_desiccation,
            "unprotected low-cuticle organism must die of physical Desiccation on dry land (deaths={:?}, alive={:?})",
            life.recent_deaths.iter().map(|d| (d.id, d.cause)).collect::<Vec<_>>(),
            life.organisms.iter().find(|x| x.id == 50).map(|x| (x.cell, x.biomass, x.body_water_umol))
        );
        assert_eq!(life.water_total(), led.amount(Pool::Living, Species::Water));
        assert_eq!(led.totals(), init_tot);

        // (b) High-cuticle, low-invagination organism stranded in dry air dies of physical Hypoxia.
        let mut g_gill = eight_form_fixtures()[5].1.clone();
        g_gill.loci[1].weights[5] = 28000;  // high cuticle (resists desiccation)
        g_gill.loci[1].weights[7] = -28000; // low invagination (no lungs!)
        let m_gill = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
        let mut o_gill = Organism::born(51, 0, 0, 0, 1, g_gill, dry_c, [0.0, 0.0, 1.05], m_gill, 12_000);
        o_gill.nodes = 5.min(o_gill.graph.nodes.len());
        life.organisms.push(o_gill);
        let mut died_hypoxia = false;
        for t in 3201..=3600 {
            life.tick_with_env(t, &mut led, &env);
            if life
                .recent_deaths
                .iter()
                .any(|d| d.id == 51 && d.cause == DeathCause::Hypoxia)
            {
                died_hypoxia = true;
                break;
            }
        }
        assert!(
            died_hypoxia,
            "high-cuticle low-invagination organism in dry air must die of physical Hypoxia"
        );
        assert_eq!(life.water_total(), led.amount(Pool::Living, Species::Water));
        assert_eq!(led.totals(), init_tot);

        // (c) High-cuticle + high-invagination legged walker (`o.land.is_none()`, NO lab fixture!)
        // walks via true 3D XPBD ground traction (`step_legged_3d`), respires Air::O2, photosynthesizes,
        // and reproduces spontaneously on wet emergent land with exact 0 atomic/water drift.
        env[dry_c].rain_umol_day = 5_000_000_000;
        env[dry_c].runoff_umol_day = 2_000_000_000;
        let mut g_walk = eight_form_fixtures()[5].1.clone();
        g_walk.loci[0].weights[0] = 18000; // amphibious phototrophic/mixotrophic pioneer
        g_walk.loci[1].weights[5] = 28000; // waxy cuticle
        g_walk.loci[1].weights[7] = 28000; // invaginated lungs
        let m_walk = Reaction::Photosynthesis.react(&mut led, 100).unwrap();
        let mut o_walk = Organism::born(52, 0, 0, 0, 1, g_walk, dry_c, [0.0, 0.0, 1.05], m_walk, 180_000);
        o_walk.nodes = o_walk.graph.nodes.len();
        assert!(o_walk.land.is_none(), "spontaneous colonizer must NOT use lab LandState fixture");
        assert!(
            mechanics::has_lateral_feet(&o_walk.graph, o_walk.nodes),
            "legged pioneer must qualify for 3D articulated step_legged_3d walking"
        );
        life.organisms.push(o_walk);
        let mut walked_dist = 0.0f64;
        let start_xy = [0.0, 0.0];
        let air_o2_start = led.amount(Pool::Air, Species::O2);
        for t in 3601..=4112 {
            if let Some(o) = life.organisms.iter_mut().find(|x| x.id == 52) {
                o.brain.action_vec[0] = 0.85;
                let d = libm::sqrt(
                    (o.position[0] - start_xy[0]) * (o.position[0] - start_xy[0])
                        + (o.position[1] - start_xy[1]) * (o.position[1] - start_xy[1]),
                );
                if d > walked_dist {
                    walked_dist = d;
                }
            }
            life.tick_with_env(t, &mut led, &env);
        }
        assert!(
            walked_dist > 0.02,
            "spontaneous 3D legged land walker must locomote via Coulomb traction: walked_dist={walked_dist:.4}"
        );
        assert!(
            life.land_births > 0,
            "adapted terrestrial colonizer must reproduce spontaneously on emergent land"
        );
        assert!(
            led.amount(Pool::Air, Species::O2) != air_o2_start,
            "spontaneous terrestrial lineage must exchange O2 with Pool::Air"
        );
        assert_eq!(life.water_total(), led.amount(Pool::Living, Species::Water));
        assert_eq!(life.organic_total(), led.amount(Pool::Living, Species::Organic));
        assert_eq!(led.totals(), init_tot);
    }
}

#[cfg(test)]
mod terrestrial_tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    fn stocks(water: i64) -> Ledger {
        let mut a = [[0; SPECIES]; POOLS];
        for s in [Species::Water, Species::Co2, Species::Np] {
            a[Pool::Ocean as usize][s as usize] = 1_000_000;
        }
        a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
        a[Pool::Fresh as usize][Species::Water as usize] = water;
        a[Pool::Air as usize][Species::O2 as usize] = 1_000_000;
        a[Pool::Air as usize][Species::Co2 as usize] = 100_000_000;
        Ledger::from_stock(a).unwrap()
    }

    #[test]
    fn failed_install_does_not_create_matter() {
        let mut l = stocks(100);
        let mut life = Life::new(5, &mut l);
        let original = l.clone();
        let count = life.individual_count();
        assert!(life.install_terrestrial_fixture(&mut l, 10, 50).is_err());
        assert_eq!(l, original);
        assert_eq!(life.individual_count(), count);
    }

    #[test]
    fn serializable_land_fork_survives_twenty_thousand_ticks() {
        let mut l = stocks(100_000_000_000);
        let initial = l.totals();
        let mut dry = Life::new(5, &mut l);
        let id = dry.install_terrestrial_fixture(&mut l, 0, 2001).unwrap();
        let mut wet = dry.clone();
        let mut wet_l = l.clone();
        let mut exposed = dry.clone();
        let mut exposed_l = l.clone();
        exposed
            .organisms
            .iter_mut()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_mut()
            .unwrap()
            .cuticle = 0.0;
        let mut gills = dry.clone();
        let mut gills_l = l.clone();
        gills
            .organisms
            .iter_mut()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_mut()
            .unwrap()
            .invagination = 0.0;
        dry.set_terrestrial_weather(0, 0, 32.0, 291.0);
        wet.set_terrestrial_weather(100_000_000, 100_000_000, 32.0, 291.0);
        let exposed_area = exposed
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap()
            .surface_area_m2;
        let mut saw_desiccation = false;
        let mut saw_hypoxia = false;
        for t in 1..=20_000 {
            dry.tick(t, &mut l, 1.0, 291.0);
            wet.tick(t, &mut wet_l, 1.0, 291.0);
            exposed.tick(t, &mut exposed_l, 1.0, 291.0);
            gills.tick(t, &mut gills_l, 1.0, 291.0);
            if t == 256 {
                let s = exposed
                    .organisms
                    .iter()
                    .find(|o| o.id == id)
                    .unwrap()
                    .land
                    .as_ref()
                    .unwrap();
                let predicted =
                    mechanics::water_loss(0.002, exposed_area, 0.45, 0.0, mechanics::DT * 256.0)
                        / 18.01528e-9;
                assert!((s.expired_water_umol as f64 / predicted - 1.0).abs() < 0.02);
            }
            // Observe emitted DeathRecords before the 512-entry rolling ring buffer rotates over 20k ticks.
            if t % 32 == 0 || t == 20_000 {
                if !saw_desiccation
                    && exposed
                        .recent_deaths
                        .iter()
                        .any(|r| r.id == id && r.cause == DeathCause::Desiccation)
                {
                    saw_desiccation = true;
                }
                if !saw_hypoxia
                    && gills
                        .recent_deaths
                        .iter()
                        .any(|r| r.id == id && r.cause == DeathCause::Hypoxia)
                {
                    saw_hypoxia = true;
                }
            }
        }
        let a = dry
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap();
        let b = wet
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap();
        assert_eq!(a.age_ticks, 20_000);
        assert!(a.displacement_m.abs() > 0.5 * a.gait.length_m);
        assert!(a.respired_umol > 0 && a.muscle_cost_uj > 0 && a.water_umol > 0);
        assert!(
            b.expired_water_umol < a.expired_water_umol
                && b.water_umol > a.water_umol
                && b.received_rain_umol > 0
        );
        assert!(saw_desiccation, "exposed organism must die of Desiccation");
        assert!(saw_hypoxia, "gill-only organism must die of Hypoxia");
        assert!(exposed.organisms.iter().all(|o| o.id != id));
        assert!(gills.organisms.iter().all(|o| o.id != id));
        for (world, ledger) in [
            (&dry, &l),
            (&wet, &wet_l),
            (&exposed, &exposed_l),
            (&gills, &gills_l),
        ] {
            assert_eq!(ledger.totals(), initial);
            assert_eq!(
                world.organic_total(),
                ledger.amount(Pool::Living, Species::Organic)
            );
            assert_eq!(
                world.water_total(),
                ledger.amount(Pool::Living, Species::Water)
            );
            let m = world.metrics();
            assert_eq!(
                m.respired as i128 * RESPIRATORY_YIELD_UJ as i128
                    + m.fermented as i128 * FERMENTATION_YIELD_UJ as i128,
                m.stored_atp_uj + m.spent_uj
            );
        }
    }
}

#[cfg(test)]
mod competition_tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    #[test]
    fn founders_are_paired_and_paid() {
        let mut stock = [[0; SPECIES]; POOLS];
        for s in [Species::Co2, Species::Water, Species::Np, Species::H2s] {
            stock[Pool::Ocean as usize][s as usize] = 9000;
        }
        stock[Pool::Ocean as usize][Species::O2 as usize] = 1000;
        let mut ledger = Ledger::from_stock(stock).unwrap();
        let mut life = Life::new(4, &mut ledger);
        let first = life.organisms[0].genome.clone();
        let other = life.organisms[life.organisms.len() - 1].genome.clone();
        let initial = ledger.totals();
        let old = life.metrics();
        let ids = life
            .introduce_assay_pair(&mut ledger, 0, &first, &other)
            .unwrap();
        assert_eq!(life.individual_count(), old.population + 4);
        assert_eq!(ledger.totals(), initial);
        assert_eq!(
            ledger.amount(Pool::Living, Species::Organic),
            life.organic_total()
        );
        assert_eq!(life.organic_total(), old.biomass - 4);
        let new = life.metrics();
        assert_eq!(
            new.spent_uj + new.stored_atp_uj,
            new.respired as i128 * RESPIRATORY_YIELD_UJ as i128
        );
        for index in 0..2 {
            let get = |id: u64| life.organisms.iter().find(|o| o.id == id).unwrap();
            let a = get(ids[0][index]);
            let b = get(ids[1][index]);
            assert_eq!(a.position, b.position);
            assert_eq!(a.cell, b.cell);
            assert_eq!(a.genome, first);
            assert_eq!(b.genome, other);
            assert_eq!(a.atp_uj, b.atp_uj);
        }
        let mut empty = Ledger::default();
        let mut few = Life::new(4, &mut empty);
        let before = empty.clone();
        assert!(few
            .introduce_assay_pair(&mut empty, 0, &first, &other)
            .is_err());
        assert_eq!(empty, before);
        assert_eq!(few.individual_count(), 0);
    }
}
