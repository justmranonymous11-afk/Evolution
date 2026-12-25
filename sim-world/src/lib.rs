//! Authoritative serializable planetary-biosphere state.
//! Strictly couples `sim-geo` (Lagrangian tectonics, climate, hydrology, cataclysms, stratigraphy),
//! `sim-life` (2,562-cell individual-based DevGRN evolution, 3D XPBD/modal mechanics, senses,
//! predictive forebrains, props, spores), and `sim-patho` (64-bit POPCNT molecular replicators,
//! adaptive pattern memory, HGT transduction, commensal microbiomes, confocal microscopy).
//! Observer subscriptions and UI state live strictly outside `World`.
pub mod flux;
pub mod ocean_chem;
pub mod reactions;

use protocol::{
    chemistry::{Ledger, Pool, Species},
    wire::{
        Channel, Frame, MicroscopyPacket, OrbitalPacket, Packet, PacketBody, Sample,
        MAX_CELLS,
    },
    CustomPhysics, DeathCause, Genome, SimilarityFrame, TimeScales,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sim_geo::{mesh::{mesh, CELLS}, Geo};
use sim_life::{
    development::{outer_mineral_mass_fraction_active, Expression},
    DeathRecord, EnvCell, LifecycleStageEvent, Life, PhysicsProfile, PATCH_CAP,
    PRODUCTION_PROFILE, PROFILE_PHOTON_RATIO,
};
use sim_patho::{
    CellParticleEnv, CellParticleSlot, HostContext, HostFastClass, HostNodeSample, HostPathoState,
    PathoWorld, StrainArena, StrainArenaPolicy, EXCISE_MASS_UMOL, MAX_CELL_STRAINS,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

pub const CANONICAL_SEED: u64 = 20261126;
pub const PATHO_HOST_CADENCE_TICKS: u64 = 32;
pub const PATHO_FIELD_CADENCE_TICKS: u64 = 16;
pub const PATHO_FIELD_DIFFUSIVITY: f64 = 0.06;
pub const PATHO_FIELD_RATE_MODE: &str = "per_call_16t_baseline";
pub const PATHO_HIJACK_FLOOR_MODE: &str = "structural_plus_2";

struct AdvectEdgeGeom {
    frame: Vec<([f64; 3], [f64; 3])>,
    edges: Vec<Vec<(usize, [f64; 3], f64)>>,
}

fn advect_edge_geom() -> &'static AdvectEdgeGeom {
    static G: OnceLock<AdvectEdgeGeom> = OnceLock::new();
    G.get_or_init(|| {
        let m = mesh();
        let mut frame = Vec::with_capacity(CELLS);
        let mut edges = Vec::with_capacity(CELLS);
        for from in 0..CELLS {
            let p = m.pos[from];
            let east = [-p[1], p[0], 0.0];
            let e_norm = libm::sqrt(east[0] * east[0] + east[1] * east[1]).max(1e-6);
            let eu = [east[0] / e_norm, east[1] / e_norm, 0.0];
            let nu = [
                p[1] * eu[2] - p[2] * eu[1],
                p[2] * eu[0] - p[0] * eu[2],
                p[0] * eu[1] - p[1] * eu[0],
            ];
            frame.push((eu, nu));
            let mut row = Vec::with_capacity(m.neighbors[from].len());
            for &to in &m.neighbors[from] {
                let q = m.pos[to];
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let len = libm::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-9);
                row.push((to, d, len));
            }
            edges.push(row);
        }
        AdvectEdgeGeom { frame, edges }
    })
}

/// Purely local physical perturbation kinds for user Field Probe interventions.
/// Organisms perceive only the resulting local physical field gradients; no cue flag exists.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum PhysicalProbeKind {
    /// Local benthic nutrient/detritus upwelling pulse (conserved within `Pool::Detritus`).
    NutrientPulse,
    /// Local acoustic pressure impulse injected into the spherical acoustic FVM grid.
    AcousticPulse,
    /// Local thermal plume pulse applied to a single geodesic cell's temperature offset.
    ThermalPulse,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct HostPathoCladeStats {
    pub excised_umol: i64,
    pub hijacked_umol: i64,
    pub cleared_umol: i64,
    pub salvaged_umol: i64,
    pub autoimmune_loss_umol: i64,
    pub rupture_loss_umol: i64,
    pub replication_atp_uj: i64,
    pub immune_atp_uj: i64,
    pub atp_uj: i64,
    pub lysis_damage: f64,
    pub autoimmune_damage: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViralPrevalenceSnapshot {
    pub live_infected: usize,
    pub dormant_infected: usize,
    pub live_population: usize,
    pub live_prevalence: f64,
}

#[cfg(test)]
#[inline]
fn hash_f64_slice_b3(vals: &[f64]) -> [u8; 32] {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f64` has no padding bytes and `u8` has alignment 1;
        // on little-endian targets this yields exact little-endian IEEE-754 bytes.
        let bytes = unsafe {
            core::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), core::mem::size_of_val(vals))
        };
        *blake3::hash(bytes).as_bytes()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut h = blake3::Hasher::new();
        for &v in vals {
            h.update(&v.to_bits().to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

#[inline]
fn hash_i64_slice_b3(vals: &[i64]) -> [u8; 32] {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `i64` has no padding bytes and `u8` has alignment 1;
        // on little-endian targets this yields exact little-endian two's-complement bytes.
        let bytes = unsafe {
            core::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), core::mem::size_of_val(vals))
        };
        *blake3::hash(bytes).as_bytes()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut h = blake3::Hasher::new();
        for &v in vals {
            h.update(&v.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

#[derive(Clone, Default)]
struct EnvSnapCache {
    temps_bits: Vec<u64>,
    ice_snap: Vec<i64>,
    field_surface: Vec<i64>,
    geo_valid: bool,
    field_valid: bool,
}

#[inline]
fn temps_match_bits(temps: &[f64], snap: &[u64]) -> bool {
    temps.len() == snap.len()
        && temps
            .iter()
            .zip(snap.iter())
            .all(|(a, &b)| a.to_bits() == b)
}

#[inline]
fn snapshot_temps_bits(temps: &[f64], dst: &mut Vec<u64>) {
    dst.clear();
    dst.reserve(temps.len());
    for &v in temps {
        dst.push(v.to_bits());
    }
}

#[inline]
fn surface_slice(amounts: &[i64]) -> &[i64] {
    &amounts[..amounts.len().min(CELLS)]
}

#[inline]
fn ledger_env_snapshot(ledger: &Ledger) -> [i64; 6] {
    [
        ledger.amount(Pool::Air, Species::O2),
        ledger.amount(Pool::Ocean, Species::Water),
        ledger.amount(Pool::Ocean, Species::Co2),
        ledger.amount(Pool::Ocean, Species::Cao),
        ledger.amount(Pool::Ocean, Species::Acid),
        ledger.amount(Pool::Soil, Species::Np),
    ]
}

#[inline]
fn field_amounts_hash(amounts: &[i64]) -> [u8; 32] {
    // `env_buf` and `patho_env_buf` read strictly surface stratum `0..CELLS`.
    let surface = &amounts[..amounts.len().min(CELLS)];
    hash_i64_slice_b3(surface)
}

#[inline]
fn geo_land_weather_params(
    geo: &Geo,
    local_thermal_offset_k: &[f64],
    t: u64,
    cell: usize,
) -> Option<(i64, i64, f64, f64)> {
    geo.site(cell, t).map(|site| {
        let area = mesh().weight[cell] as f64 / 55_508.0;
        let t_off = local_thermal_offset_k.get(cell).copied().unwrap_or(0.0);
        let temp_k = (site.temperature_k + t_off).clamp(245.0, 360.0);
        (
            site.precipitation_umol_day,
            site.runoff_umol_day,
            area,
            temp_k,
        )
    })
}

#[derive(Clone, Serialize, Deserialize)]
pub struct World {
    pub tick: u64,
    pub seed: u64,
    pub frame: SimilarityFrame,
    pub clocks: TimeScales,
    #[serde(default)]
    pub custom_physics: CustomPhysics,
    pub ledger: Ledger,
    pub initial: [i128; 8],
    pub field: flux::Field,
    /// Authoritative conserved 2,562-cell spatial dissolved ocean chemistry (`O2, Co2, H2s, Np`).
    #[serde(default)]
    pub ocean_chem: ocean_chem::OceanChem,
    pub geo: Geo,
    pub life: Life,
    pub patho: PathoWorld,
    /// Exact death counter already forwarded to `patho.on_host_death` & `geo.record_fossil`.
    pub processed_deaths: u64,
    /// Highest organism ID already registered in `patho` (for offspring registration & de novo excision).
    pub last_registered_host_id: u64,
    /// Ephemeral cell-level local thermal perturbation (K) decaying back to 0 K naturally.
    #[serde(default)]
    local_thermal_offset_k: Vec<f64>,
    #[serde(skip)]
    env_buf: Vec<EnvCell>,
    #[serde(skip)]
    env_full_tick: Option<u64>,
    #[serde(skip)]
    env_full_chem_rev: Option<u64>,
    #[serde(skip)]
    env_full_ledger_env: Option<[i64; 6]>,
    #[serde(skip)]
    env_full_field_hash: Option<[u8; 32]>,
    #[serde(skip)]
    env_patho_air_o2: Option<i64>,
    #[serde(skip)]
    env_full_elev_rev: u64,
    #[serde(skip)]
    env_full_env_rev: u64,
    #[serde(skip)]
    env_full_t_star_bits: u64,
    #[serde(skip)]
    env_full_solar_factor_bits: u64,
    #[serde(skip)]
    env_full_rad_scale_bits: u64,
    #[serde(skip)]
    env_full_seed: u64,
    #[serde(skip)]
    env_full_geo_accel: u32,
    #[serde(skip)]
    env_snap_cache: EnvSnapCache,
    #[serde(skip)]
    env_full_l2_key: Option<(u64, u64)>,
    #[serde(skip)]
    env_full_sea_bits: u64,
    #[serde(skip)]
    env_full_par_bits: u64,
    #[serde(skip)]
    env_full_mu_bits: u64,
    #[serde(skip)]
    env_full_weather_enabled: bool,
    #[serde(skip)]
    env_full_vent_scale_bits: u64,
    #[serde(skip)]
    env_chem_only_hits: u64,
    #[serde(skip)]
    env_full_hits: u64,
    #[serde(skip)]
    patho_env_buf: Vec<CellParticleEnv>,
    #[serde(skip)]
    patho_env_valid: bool,
    #[serde(skip)]
    life_env_dirty: bool,
    #[serde(skip)]
    par_depth_cache: Vec<f64>,
    /// Latched on mid-tick invariant violation so a failed step cannot be retried to double-commit work.
    #[serde(default)]
    pub faulted: bool,
    /// Optional diagnostic logger for clade-level viral excision, diversion, salvage, damage & ATP.
    #[serde(skip)]
    pub patho_clade_log: Option<BTreeMap<u64, HostPathoCladeStats>>,
    /// Complete lossless list of all ecological and viral-lethal deaths processed in the latest `World::step()`.
    #[serde(skip)]
    pub last_step_deaths: Vec<sim_life::DeathRecord>,
    #[serde(skip)]
    pub patho_missing_death_origins: u64,
    #[serde(skip)]
    pub patho_host_updates_run: u64,
    #[serde(skip)]
    pub patho_field_updates_run: u64,
    #[serde(skip)]
    pub world_stage_diag: Option<Box<WorldStageDiag>>,
    #[serde(skip)]
    patho_geom_cache_key: Option<(u64, u64, u64, bool, Option<(u64, u64)>)>,
    #[serde(skip)]
    patho_geom_cache: Vec<(f64, f64)>,
    #[serde(skip)]
    scratch_patho_host_chunks: Vec<(
        i128,
        Vec<(usize, i64, u64, u16)>,
        Vec<usize>,
        Vec<(usize, bool, bool)>,
        Vec<(u64, i64)>,
        bool,
    )>,
    #[serde(skip)]
    scratch_patho_term_sen: Vec<usize>,
    #[serde(skip)]
    scratch_patho_slow: Vec<(usize, bool, bool)>,
    #[serde(skip)]
    scratch_patho_uv_indices: Vec<usize>,
    #[serde(skip)]
    scratch_patho_clean_log: Vec<(u64, i64)>,
}

/// Opt-in zero-overhead (when `None`) micro-timing breakdown of `World::step`.
#[derive(Clone, Debug, Default)]
pub struct WorldStageDiag {
    pub ticks: u64,
    pub pre_life_geo_ns: u64,
    pub pre_life_hashes_ns: u64,
    pub pre_life_refresh_env_ns: u64,
    pub pre_life_other_ns: u64,
    pub life_tick_ns: u64,
    pub post_ocean_bio_ns: u64,
    pub post_deaths_ns: u64,
    pub post_patho_excise_ns: u64,
    pub post_l1_field_ns: u64,
    pub post_l1_ocean_fvm_ns: u64,
    pub post_patho_hosts_ns: u64,
    pub post_patho_field_ns: u64,
    pub post_weathering_ns: u64,
    pub total_step_ns: u64,
}

struct PreparedLethalDeath {
    idx: usize,
    c: usize,
    bio: i64,
    water: i64,
    atp: i64,
    org_pos: [f64; 3],
    org_rho: f64,
    fossil: protocol::FossilSummary,
    stage_ev: Option<LifecycleStageEvent>,
    rec: DeathRecord,
    host_det: i64,
    ov_det: i64,
}

impl World {
    /// World under [`PRODUCTION_PROFILE`].
    pub fn new(seed: u64) -> Result<Self, &'static str> {
        Self::new_with_profile(seed, PRODUCTION_PROFILE)
    }

    pub fn new_with_profile(seed: u64, profile: PhysicsProfile) -> Result<Self, &'static str> {
        Self::new_custom_with_profile(
            seed,
            SimilarityFrame::default(),
            TimeScales::default(),
            CustomPhysics::default(),
            None,
            profile,
        )
    }

    /// Applies every switch of `profile`, its strain arena limits and the default photon ratio.
    /// This is the only place a profile is applied.
    pub fn apply_physics_profile(&mut self, profile: PhysicsProfile) -> Result<(), &'static str> {
        let (cap, phase2_threshold) = profile.strain_arena_overrides();
        let policy = StrainArenaPolicy {
            diagnostic_cap_override: cap,
            diagnostic_phase2_threshold_override: phase2_threshold,
        };
        if self.patho.arena.policy_snapshot() != policy {
            self.patho.arena.restore_policy(policy)?;
        }
        let mut switches = profile.switches();
        switches.mutation_rate = self.radiation_scaled_mutation_rate(switches.mutation_rate);
        self.life.set_physics_switches(&switches);
        self.life.photon_ratio = PROFILE_PHOTON_RATIO;
        Ok(())
    }

    /// Profile whose switches and strain arena limits this world currently has, if any.
    /// The photon ratio is an energy level, not a switch, and is not compared.
    pub fn matching_physics_profile(&self) -> Option<PhysicsProfile> {
        let policy = self.patho.arena.policy_snapshot();
        let now = self.life.physics_switches();
        PhysicsProfile::ALL.into_iter().find(|p| {
            let mut want = p.switches();
            want.mutation_rate = self.radiation_scaled_mutation_rate(want.mutation_rate);
            now == want
                && p.strain_arena_overrides()
                    == (
                        policy.diagnostic_cap_override,
                        policy.diagnostic_phase2_threshold_override,
                    )
        })
    }

    /// Physical radiation flux scales germline mutation rate cleanly within bounds.
    fn radiation_scaled_mutation_rate(&self, rate: f64) -> f64 {
        (rate * self.custom_physics.radiation_scale).clamp(0.005, 0.25)
    }

    /// Construct a world with validated custom physical scaling (`SimilarityFrame`),
    /// custom `TimeScales`, and an optional custom basal founder genome (validated & stoichiometrically funded).
    pub fn new_custom(
        seed: u64,
        frame: SimilarityFrame,
        clocks: TimeScales,
        custom_founder: Option<Genome>,
    ) -> Result<Self, &'static str> {
        Self::new_custom_with_physics(
            seed,
            frame,
            clocks,
            CustomPhysics::default(),
            custom_founder,
        )
    }

    /// Construct a world with full validated custom physical controls (`SimilarityFrame`,
    /// `TimeScales`, `CustomPhysics`: star spectrum `T_star`, water viscosity, vent flux, radiation)
    /// and an optional custom basal founder genome, under [`PRODUCTION_PROFILE`].
    pub fn new_custom_with_physics(
        seed: u64,
        frame: SimilarityFrame,
        clocks: TimeScales,
        physics: CustomPhysics,
        custom_founder: Option<Genome>,
    ) -> Result<Self, &'static str> {
        Self::new_custom_with_profile(
            seed,
            frame,
            clocks,
            physics,
            custom_founder,
            PRODUCTION_PROFILE,
        )
    }

    /// [`Self::new_custom_with_physics`] under an explicit physics profile.
    pub fn new_custom_with_profile(
        seed: u64,
        frame: SimilarityFrame,
        clocks: TimeScales,
        physics: CustomPhysics,
        custom_founder: Option<Genome>,
        profile: PhysicsProfile,
    ) -> Result<Self, &'static str> {
        frame.validate()?;
        clocks.validate()?;
        physics.validate()?;
        let mut geo = Geo::new(seed);
        geo.geo_accel = clocks.geo_accel;
        geo.set_custom_physics(
            physics.t_star_k,
            physics.vent_flux_scale,
            physics.radiation_scale,
        );
        let stock = sim_geo::recommended_initial_stocks(&geo);
        let mut ledger = Ledger::from_stock(stock)?;
        let initial = ledger.totals();
        let mut life = Life::new(seed, &mut ledger);

        // Relocate Tick-0 basal founders onto REAL `geo` sunlit continental shelves and hydrothermal vents
        // so `sim-life` and `sim-geo` are strictly coupled from tick 0.
        let (shelf_cells, vent_cells) = Self::find_habitat_cells(&geo, 0);
        for (idx, org) in life.organisms.iter_mut().enumerate() {
            let is_chemo = org.expr.chemo >= org.expr.photo;
            let cell = if is_chemo {
                vent_cells[idx % vent_cells.len()]
            } else {
                shelf_cells[idx % shelf_cells.len()]
            };
            org.cell = cell;
            org.position[2] = geo.elevation_m(cell, 0) + 0.25;
            if let Some(ref g) = custom_founder {
                if !is_chemo && !g.loci.is_empty() && g.loci.len() <= 16 {
                    *org.genome = g.clone();
                    org.expr = sim_life::development::express(&org.genome);
                    org.graph = sim_life::development::develop(&org.genome, 1.0, 0.0);
                }
            }
        }
        life.organisms.sort_by_key(|o| (o.cell, o.id));

        // Tick-0 PathoWorld starts strictly with ZERO strains and ZERO particles.
        let mut patho = PathoWorld::new(CELLS);
        let mut max_id = 0u64;
        for org in &life.organisms {
            patho.ensure_host(org.id);
            if org.id > max_id {
                max_id = org.id;
            }
        }

        let field = flux::Field::pulse(0, ledger.amount(Pool::Soil, Species::Np));
        let ocean_chem = ocean_chem::OceanChem::new(&geo, &ledger);
        let mut world = Self {
            tick: 0,
            seed,
            frame,
            clocks,
            custom_physics: physics,
            ledger,
            initial,
            field,
            ocean_chem,
            geo,
            life,
            patho,
            processed_deaths: 0,
            last_registered_host_id: max_id,
            local_thermal_offset_k: vec![0.0; CELLS],
            env_buf: Vec::new(),
            env_full_tick: None,
            env_full_chem_rev: None,
            env_full_ledger_env: None,
            env_full_field_hash: None,
            env_patho_air_o2: None,
            env_full_elev_rev: 0,
            env_full_env_rev: 0,
            env_full_t_star_bits: 0,
            env_full_solar_factor_bits: 0,
            env_full_rad_scale_bits: 0,
            env_full_seed: 0,
            env_full_geo_accel: 0,
            env_snap_cache: EnvSnapCache::default(),
            env_full_l2_key: None,
            env_full_sea_bits: 0,
            env_full_par_bits: 0,
            env_full_mu_bits: 0,
            env_full_weather_enabled: false,
            env_full_vent_scale_bits: 0,
            env_chem_only_hits: 0,
            env_full_hits: 0,
            patho_env_buf: Vec::new(),
            patho_env_valid: false,
            life_env_dirty: false,
            par_depth_cache: Vec::new(),
            faulted: false,
            patho_clade_log: None,
            last_step_deaths: Vec::new(),
            patho_missing_death_origins: 0,
            patho_host_updates_run: 0,
            patho_field_updates_run: 0,
            world_stage_diag: None,
            patho_geom_cache_key: None,
            patho_geom_cache: Vec::new(),
            scratch_patho_host_chunks: Vec::new(),
            scratch_patho_term_sen: Vec::new(),
            scratch_patho_slow: Vec::new(),
            scratch_patho_uv_indices: Vec::new(),
            scratch_patho_clean_log: Vec::new(),
        };
        world.refresh_env(0);
        world.apply_physics_profile(profile)?;
        world.audit()?;
        Ok(world)
    }

    /// Construct a legacy-v9 baseline saturated benchmark world directly inside `Life` + `Geo` + `PathoWorld`
    /// (preserves historical `step0-check` pinned v9 baseline alongside the Candidate v2.1 benchmark).
    pub fn new_saturated_benchmark_legacy(
        seed: u64,
        free_count: usize,
        sessile_count: usize,
    ) -> Result<Self, &'static str> {
        let mut world = Self::new_saturated_benchmark_with_profile(
            seed,
            free_count,
            sessile_count,
            PhysicsProfile::V21Base,
        )?;
        world.life.apply_legacy_v9_defaults();
        for o in &mut world.life.organisms {
            o.unactivated_settling = false;
        }
        world.env_full_tick = None;
        world.refresh_env(0);
        world.audit()?;
        Ok(world)
    }

    /// Saturated benchmark world under [`PRODUCTION_PROFILE`].
    pub fn new_saturated_benchmark(
        seed: u64,
        free_count: usize,
        sessile_count: usize,
    ) -> Result<Self, &'static str> {
        Self::new_saturated_benchmark_with_profile(
            seed,
            free_count,
            sessile_count,
            PRODUCTION_PROFILE,
        )
    }

    /// Reconstruct a saturated benchmark world directly inside `Life` + `Geo` + `PathoWorld`
    /// without constructing and overwriting redundant initial organisms in the `Ledger`.
    pub fn new_saturated_benchmark_with_profile(
        seed: u64,
        free_count: usize,
        sessile_count: usize,
        profile: PhysicsProfile,
    ) -> Result<Self, &'static str> {
        let physics = CustomPhysics::default();
        physics.validate()?;
        let mut geo = Geo::new(seed);
        geo.set_custom_physics(
            physics.t_star_k,
            physics.vent_flux_scale,
            physics.radiation_scale,
        );
        let stock = sim_geo::recommended_initial_stocks(&geo);
        let mut ledger = Ledger::from_stock(stock)?;
        let initial = ledger.totals();
        let life = Life::saturated_benchmark_fixture(seed, &mut ledger, free_count, sessile_count);

        let mut patho = PathoWorld::new(CELLS);
        let mut max_id = 0u64;
        for org in &life.organisms {
            patho.ensure_host(org.id);
            if org.id > max_id {
                max_id = org.id;
            }
        }

        let field = flux::Field::pulse(0, ledger.amount(Pool::Soil, Species::Np));
        let ocean_chem = ocean_chem::OceanChem::new(&geo, &ledger);
        let mut world = Self {
            tick: 0,
            seed,
            frame: SimilarityFrame::default(),
            clocks: TimeScales::default(),
            custom_physics: physics,
            ledger,
            initial,
            field,
            ocean_chem,
            geo,
            life,
            patho,
            processed_deaths: 0,
            last_registered_host_id: max_id,
            local_thermal_offset_k: vec![0.0; CELLS],
            env_buf: Vec::new(),
            env_full_tick: None,
            env_full_chem_rev: None,
            env_full_ledger_env: None,
            env_full_field_hash: None,
            env_patho_air_o2: None,
            env_full_elev_rev: 0,
            env_full_env_rev: 0,
            env_full_t_star_bits: 0,
            env_full_solar_factor_bits: 0,
            env_full_rad_scale_bits: 0,
            env_full_seed: 0,
            env_full_geo_accel: 0,
            env_snap_cache: EnvSnapCache::default(),
            env_full_l2_key: None,
            env_full_sea_bits: 0,
            env_full_par_bits: 0,
            env_full_mu_bits: 0,
            env_full_weather_enabled: false,
            env_full_vent_scale_bits: 0,
            env_chem_only_hits: 0,
            env_full_hits: 0,
            patho_env_buf: Vec::new(),
            patho_env_valid: false,
            life_env_dirty: false,
            par_depth_cache: Vec::new(),
            faulted: false,
            patho_clade_log: None,
            last_step_deaths: Vec::new(),
            patho_missing_death_origins: 0,
            patho_host_updates_run: 0,
            patho_field_updates_run: 0,
            world_stage_diag: None,
            patho_geom_cache_key: None,
            patho_geom_cache: Vec::new(),
            scratch_patho_host_chunks: Vec::new(),
            scratch_patho_term_sen: Vec::new(),
            scratch_patho_slow: Vec::new(),
            scratch_patho_uv_indices: Vec::new(),
            scratch_patho_clean_log: Vec::new(),
        };
        world.refresh_env(0);
        world.life.align_benchmark_habitat_from_env(&world.env_buf);
        world.apply_physics_profile(profile)?;
        world.audit()?;
        Ok(world)
    }

    fn find_habitat_cells(geo: &Geo, tick: u64) -> (Vec<usize>, Vec<usize>) {
        let m = mesh();
        let sea = geo.sea_level_m(tick);
        let mut shelves = Vec::new();
        let mut vents = Vec::new();
        for i in 0..CELLS {
            let z = geo.elevation_m(i, tick);
            let s = geo.site(i, tick).expect("valid geodesic cell");
            if s.vent {
                vents.push(i);
            }
            let lat_abs = m.pos[i][2].abs();
            if z < sea - 0.3 && z > sea - 8.5 && lat_abs < 0.72 {
                shelves.push(i);
            }
        }
        if shelves.is_empty() {
            let mut sub: Vec<(usize, f64)> = (0..CELLS)
                .filter_map(|i| {
                    let z = geo.elevation_m(i, tick);
                    (z < sea).then_some((i, z))
                })
                .collect();
            sub.sort_by(|a, b| b.1.total_cmp(&a.1));
            shelves.extend(sub.into_iter().take(64).map(|(i, _)| i));
        }
        if shelves.is_empty() {
            shelves.push(0);
        }
        if vents.is_empty() {
            for (i, &sp) in geo.spreading().iter().enumerate() {
                if sp {
                    vents.push(i);
                }
            }
        }
        if vents.is_empty() {
            vents.push(CELLS / 2);
        }
        (shelves, vents)
    }

    #[inline]
    fn current_field_amounts_hash(&self) -> [u8; 32] {
        field_amounts_hash(&self.field.amounts)
    }

    fn refresh_env(&mut self, t: u64) {
        self.refresh_env_with_hash(t, None);
    }

    fn refresh_env_with_hash(&mut self, t: u64, pre_field_hash: Option<[u8; 32]>) {
        self.env_full_hits += 1;
        self.life_env_dirty = true;
        let m = mesh();
        if self.env_buf.len() != CELLS {
            self.env_buf.resize(CELLS, EnvCell::default());
        }
        if self.patho_env_buf.len() != CELLS {
            self.patho_env_buf.resize(CELLS, CellParticleEnv::default());
        }
        if self.local_thermal_offset_k.len() != CELLS {
            self.local_thermal_offset_k.resize(CELLS, 0.0);
        }
        let sea = self.geo.sea_level_m(t);
        let par_global = self.geo.par(t).max(0.0);
        let cur_air_o2 = self.ledger.amount(Pool::Air, Species::O2);
        let uv_global = self.geo.uv_transmittance(&self.ledger);
        let uv_ozone_stellar = self.geo.uv_ozone_stellar_factor(&self.ledger);
        let omega_global = self.geo.ocean_omega(&self.ledger);
        let water_mu = self.custom_physics.water_viscosity_pas.clamp(2.0e-4, 2.0e-2);
        let soil_np_total = self.ledger.amount(Pool::Soil, Species::Np).max(1) as f64;
        if !self.ocean_chem.is_initialized() {
            self.ocean_chem = ocean_chem::OceanChem::new(&self.geo, &self.ledger);
        }
        let (global_vol, mean_o2_conc, mean_h2s_conc, mean_np_conc) =
            self.ocean_chem.global_conc_refs(&self.geo, t);
        let global_co2 = self.ledger.amount(Pool::Ocean, Species::Co2).max(1) as f64;
        let mean_co2_conc = if global_vol > 1e-9 {
            global_co2 / global_vol
        } else {
            1.0
        };

        // Cache surface latitudinal PAR factor `(0.30 + 0.70 * lat_cos)` once per world.
        // Column UV attenuation `exp(-0.15 * depth)` for free particles is computed directly per
        // cell from `site.elevation_m` so any local bathymetry/sea-level shift updates immediately.
        if self.par_depth_cache.len() != CELLS {
            self.par_depth_cache.resize(CELLS, 1.0);
            for i in 0..CELLS {
                let p = m.pos[i];
                let lat_cos = libm::sqrt((1.0 - p[2] * p[2]).max(0.0));
                self.par_depth_cache[i] = 0.30 + 0.70 * lat_cos;
            }
        }

        let geo = &self.geo;
        let par_depth_cache = &self.par_depth_cache;
        let local_thermal_offset_k = &self.local_thermal_offset_k;
        let field_amounts = &self.field.amounts;
        let ocean_chem = &self.ocean_chem;
        let build_env = |i: usize| -> (EnvCell, f64, [f64; 2]) {
            let site = geo.site(i, t).expect("cell inside mesh");
            let par_local = par_global * par_depth_cache[i];
            let t_off = local_thermal_offset_k[i];
            let temp_k = (site.temperature_k + t_off).clamp(245.0, 360.0);
            let vent_temp_k = if site.vent {
                (geo.vent_temperature_k(i) + t_off).max(292.0).min(360.0)
            } else {
                temp_k
            };
            let cur = geo.ocean_current_uv(i);
            let field_bonus = (field_amounts[i] as f64 / soil_np_total) * 16.0;
            let (local_o2_norm, local_h2s_norm, chem_np_norm, local_omega) = ocean_chem
                .cell_metrics_precomputed_elev(
                    i,
                    site.elevation_m,
                    sea,
                    omega_global,
                    mean_co2_conc,
                    mean_o2_conc,
                    mean_h2s_conc,
                    mean_np_conc,
                );
            let local_np_norm = (chem_np_norm + field_bonus).clamp(0.2, 2.5);
            let cell = EnvCell {
                elevation_m: site.elevation_m,
                sea_level_m: sea,
                temperature_k: temp_k,
                vent_temp_k,
                par: par_local,
                uv_transmittance: uv_ozone_stellar,
                current_uv: cur,
                rain_umol_day: site.precipitation_umol_day,
                runoff_umol_day: site.runoff_umol_day,
                is_vent: site.vent,
                local_np_norm,
                ocean_omega: local_omega,
                water_viscosity_pas: water_mu,
                local_o2_umol: ocean_chem.o2()[i],
                local_co2_umol: ocean_chem.co2()[i],
                local_h2s_umol: ocean_chem.h2s()[i],
                local_np_umol: ocean_chem.np()[i],
                local_o2_norm,
                local_h2s_norm,
            };
            (cell, temp_k, cur)
        };
        let pg_key = (
            geo.elev_rev(),
            sea.to_bits(),
            geo.env_rev(),
            geo.weather_enabled,
            if geo.weather_enabled {
                geo.l2_content_key()
            } else {
                None
            },
        );
        let need_patho_env = t % PATHO_FIELD_CADENCE_TICKS == 0
            || !self.patho_env_valid
            || self.patho_env_buf.len() != CELLS
            || self.env_patho_air_o2 != Some(cur_air_o2);
        if need_patho_env {
            let pg_hit = self.patho_geom_cache_key == Some(pg_key)
                && self.patho_geom_cache.len() == CELLS;
            if pg_hit {
                let pg_ref = &self.patho_geom_cache;
                self.env_buf
                    .par_chunks_mut(64)
                    .zip(self.patho_env_buf.par_chunks_mut(64))
                    .zip(pg_ref.par_chunks(64))
                    .enumerate()
                    .for_each(|(ci, ((env_chunk, patho_chunk), pg_chunk))| {
                        let base = ci * 64;
                        for off in 0..env_chunk.len() {
                            let i = base + off;
                            let (cell, temp_k, _) = build_env(i);
                            let (uv_atten, flow_speed_ms) = pg_chunk[off];
                            env_chunk[off] = cell;
                            patho_chunk[off] = CellParticleEnv {
                                uv_transmittance: uv_global * uv_atten,
                                temperature_k: temp_k,
                                flow_speed_ms,
                            };
                        }
                    });
            } else {
                if self.patho_geom_cache.len() != CELLS {
                    self.patho_geom_cache.resize(CELLS, (0.0, 0.0));
                }
                self.env_buf
                    .par_chunks_mut(64)
                    .zip(self.patho_env_buf.par_chunks_mut(64))
                    .zip(self.patho_geom_cache.par_chunks_mut(64))
                    .enumerate()
                    .for_each(|(ci, ((env_chunk, patho_chunk), pg_chunk))| {
                        let base = ci * 64;
                        for off in 0..env_chunk.len() {
                            let i = base + off;
                            let (cell, temp_k, cur) = build_env(i);
                            let uv_depth = (sea - cell.elevation_m).max(0.0);
                            let uv_atten = libm::exp(-0.15 * uv_depth);
                            let flow_speed_ms = libm::sqrt(cur[0] * cur[0] + cur[1] * cur[1]);
                            env_chunk[off] = cell;
                            patho_chunk[off] = CellParticleEnv {
                                uv_transmittance: uv_global * uv_atten,
                                temperature_k: temp_k,
                                flow_speed_ms,
                            };
                            pg_chunk[off] = (uv_atten, flow_speed_ms);
                        }
                    });
                self.patho_geom_cache_key = Some(pg_key);
            }
            self.patho_env_valid = true;
            self.env_patho_air_o2 = Some(cur_air_o2);
        } else {
            if self.patho_geom_cache_key != Some(pg_key) {
                self.patho_geom_cache_key = None;
            }
            self.env_buf
                .par_chunks_mut(64)
                .enumerate()
                .for_each(|(ci, env_chunk)| {
                    let base = ci * 64;
                    for off in 0..env_chunk.len() {
                        env_chunk[off] = build_env(base + off).0;
                    }
                });
        }
        snapshot_temps_bits(&self.geo.temps, &mut self.env_snap_cache.temps_bits);
        self.env_snap_cache.ice_snap.clear();
        self.env_snap_cache
            .ice_snap
            .extend_from_slice(&self.geo.ice);
        self.env_snap_cache.geo_valid = true;
        self.env_full_tick = Some(t);
        self.env_full_elev_rev = self.geo.elev_rev();
        self.env_full_env_rev = self.geo.env_rev();
        self.env_full_t_star_bits = self.geo.t_star_k.to_bits();
        self.env_full_solar_factor_bits = self.geo.solar_factor.to_bits();
        self.env_full_rad_scale_bits = self.geo.radiation_scale.to_bits();
        self.env_full_seed = self.geo.seed;
        self.env_full_geo_accel = self.geo.geo_accel;
        self.env_full_l2_key = self.geo.l2_content_key();
        self.env_full_sea_bits = sea.to_bits();
        self.env_full_par_bits = par_global.to_bits();
        self.env_full_mu_bits = water_mu.to_bits();
        self.env_full_weather_enabled = self.geo.weather_enabled;
        self.env_full_vent_scale_bits = self.geo.vent_flux_scale.to_bits();
        let chem_rev = self.ocean_chem.ensure_rev();
        self.ocean_chem.clear_external_mut();
        self.env_full_chem_rev = Some(chem_rev);
        self.env_full_ledger_env = Some(ledger_env_snapshot(&self.ledger));
        let surface = surface_slice(&self.field.amounts);
        if !self.env_snap_cache.field_valid
            || self.env_snap_cache.field_surface.as_slice() != surface
            || self.env_full_field_hash.is_none()
        {
            self.env_snap_cache.field_surface.clear();
            self.env_snap_cache
                .field_surface
                .extend_from_slice(surface);
            self.env_snap_cache.field_valid = true;
            self.env_full_field_hash = Some(
                pre_field_hash.unwrap_or_else(|| self.current_field_amounts_hash()),
            );
        } else if let Some(fh) = pre_field_hash {
            self.env_full_field_hash = Some(fh);
        }
    }

    #[allow(dead_code)]
    fn refresh_env_chem_only(&mut self, t: u64, count_hit: bool) {
        self.refresh_env_chem_only_with_hash(t, count_hit, None);
    }

    fn refresh_env_chem_only_with_hash(
        &mut self,
        t: u64,
        count_hit: bool,
        pre_field_hash: Option<[u8; 32]>,
    ) {
        if count_hit {
            self.env_chem_only_hits += 1;
        }
        let cur_air_o2 = self.ledger.amount(Pool::Air, Species::O2);
        let uv_ozone_stellar = self.geo.uv_ozone_stellar_factor(&self.ledger);
        let omega_global = self.geo.ocean_omega(&self.ledger);
        let soil_np_total = self.ledger.amount(Pool::Soil, Species::Np).max(1) as f64;
        let (global_vol, mean_o2_conc, mean_h2s_conc, mean_np_conc) =
            self.ocean_chem.global_conc_refs(&self.geo, t);
        let global_co2 = self.ledger.amount(Pool::Ocean, Species::Co2).max(1) as f64;
        let mean_co2_conc = if global_vol > 1e-9 {
            global_co2 / global_vol
        } else {
            1.0
        };
        let need_patho_env = t % PATHO_FIELD_CADENCE_TICKS == 0
            || !self.patho_env_valid
            || self.patho_env_buf.len() != CELLS
            || self.env_patho_air_o2 != Some(cur_air_o2);
        let field_amounts = &self.field.amounts;
        let ocean_chem = &self.ocean_chem;
        if need_patho_env {
            let uv_global = self.geo.uv_transmittance(&self.ledger);
            if self.patho_env_buf.len() != CELLS {
                self.patho_env_buf.resize(CELLS, CellParticleEnv::default());
            }
            let pg_key = (
                self.geo.elev_rev(),
                self.geo.sea_level_m(t).to_bits(),
                self.geo.env_rev(),
                self.geo.weather_enabled,
                if self.geo.weather_enabled {
                    self.geo.l2_content_key()
                } else {
                    None
                },
            );
            let pg_hit = self.patho_geom_cache_key == Some(pg_key)
                && self.patho_geom_cache.len() == CELLS;
            if pg_hit {
                let pg_ref = &self.patho_geom_cache;
                self.env_buf
                    .par_chunks_mut(64)
                    .zip(self.patho_env_buf.par_chunks_mut(64))
                    .zip(pg_ref.par_chunks(64))
                    .enumerate()
                    .for_each(|(ci, ((env_chunk, patho_chunk), pg_chunk))| {
                        let base = ci * 64;
                        for off in 0..env_chunk.len() {
                            let i = base + off;
                            let cell = &mut env_chunk[off];
                            let field_bonus = (field_amounts[i] as f64 / soil_np_total) * 16.0;
                            let (local_o2_norm, local_h2s_norm, chem_np_norm, local_omega) =
                                ocean_chem.cell_metrics_precomputed_elev(
                                    i,
                                    cell.elevation_m,
                                    cell.sea_level_m,
                                    omega_global,
                                    mean_co2_conc,
                                    mean_o2_conc,
                                    mean_h2s_conc,
                                    mean_np_conc,
                                );
                            cell.uv_transmittance = uv_ozone_stellar;
                            cell.local_np_norm = (chem_np_norm + field_bonus).clamp(0.2, 2.5);
                            cell.ocean_omega = local_omega;
                            cell.local_o2_umol = ocean_chem.o2()[i];
                            cell.local_co2_umol = ocean_chem.co2()[i];
                            cell.local_h2s_umol = ocean_chem.h2s()[i];
                            cell.local_np_umol = ocean_chem.np()[i];
                            cell.local_o2_norm = local_o2_norm;
                            cell.local_h2s_norm = local_h2s_norm;

                            let (uv_atten, flow_speed_ms) = pg_chunk[off];
                            patho_chunk[off] = CellParticleEnv {
                                uv_transmittance: uv_global * uv_atten,
                                temperature_k: cell.temperature_k,
                                flow_speed_ms,
                            };
                        }
                    });
            } else {
                if self.patho_geom_cache.len() != CELLS {
                    self.patho_geom_cache.resize(CELLS, (0.0, 0.0));
                }
                self.env_buf
                    .par_chunks_mut(64)
                    .zip(self.patho_env_buf.par_chunks_mut(64))
                    .zip(self.patho_geom_cache.par_chunks_mut(64))
                    .enumerate()
                    .for_each(|(ci, ((env_chunk, patho_chunk), pg_chunk))| {
                        let base = ci * 64;
                        for off in 0..env_chunk.len() {
                            let i = base + off;
                            let cell = &mut env_chunk[off];
                            let field_bonus = (field_amounts[i] as f64 / soil_np_total) * 16.0;
                            let (local_o2_norm, local_h2s_norm, chem_np_norm, local_omega) =
                                ocean_chem.cell_metrics_precomputed_elev(
                                    i,
                                    cell.elevation_m,
                                    cell.sea_level_m,
                                    omega_global,
                                    mean_co2_conc,
                                    mean_o2_conc,
                                    mean_h2s_conc,
                                    mean_np_conc,
                                );
                            cell.uv_transmittance = uv_ozone_stellar;
                            cell.local_np_norm = (chem_np_norm + field_bonus).clamp(0.2, 2.5);
                            cell.ocean_omega = local_omega;
                            cell.local_o2_umol = ocean_chem.o2()[i];
                            cell.local_co2_umol = ocean_chem.co2()[i];
                            cell.local_h2s_umol = ocean_chem.h2s()[i];
                            cell.local_np_umol = ocean_chem.np()[i];
                            cell.local_o2_norm = local_o2_norm;
                            cell.local_h2s_norm = local_h2s_norm;

                            let uv_depth = (cell.sea_level_m - cell.elevation_m).max(0.0);
                            let uv_atten = libm::exp(-0.15 * uv_depth);
                            let cur = cell.current_uv;
                            let flow_speed_ms = libm::sqrt(cur[0] * cur[0] + cur[1] * cur[1]);
                            patho_chunk[off] = CellParticleEnv {
                                uv_transmittance: uv_global * uv_atten,
                                temperature_k: cell.temperature_k,
                                flow_speed_ms,
                            };
                            pg_chunk[off] = (uv_atten, flow_speed_ms);
                        }
                    });
                self.patho_geom_cache_key = Some(pg_key);
            }
            self.patho_env_valid = true;
            self.env_patho_air_o2 = Some(cur_air_o2);
        } else {
            self.env_buf
                .par_chunks_mut(64)
                .enumerate()
                .for_each(|(ci, env_chunk)| {
                    let base = ci * 64;
                    for (off, cell) in env_chunk.iter_mut().enumerate() {
                        let i = base + off;
                        let field_bonus = (field_amounts[i] as f64 / soil_np_total) * 16.0;
                        let (local_o2_norm, local_h2s_norm, chem_np_norm, local_omega) = ocean_chem
                            .cell_metrics_precomputed_elev(
                                i,
                                cell.elevation_m,
                                cell.sea_level_m,
                                omega_global,
                                mean_co2_conc,
                                mean_o2_conc,
                                mean_h2s_conc,
                                mean_np_conc,
                            );
                        cell.uv_transmittance = uv_ozone_stellar;
                        cell.local_np_norm = (chem_np_norm + field_bonus).clamp(0.2, 2.5);
                        cell.ocean_omega = local_omega;
                        cell.local_o2_umol = ocean_chem.o2()[i];
                        cell.local_co2_umol = ocean_chem.co2()[i];
                        cell.local_h2s_umol = ocean_chem.h2s()[i];
                        cell.local_np_umol = ocean_chem.np()[i];
                        cell.local_o2_norm = local_o2_norm;
                        cell.local_h2s_norm = local_h2s_norm;
                    }
                });
        }
        let chem_rev = self.ocean_chem.ensure_rev();
        self.env_full_chem_rev = Some(chem_rev);
        self.env_full_ledger_env = Some(ledger_env_snapshot(&self.ledger));
        let surface = surface_slice(&self.field.amounts);
        if !self.env_snap_cache.field_valid
            || self.env_snap_cache.field_surface.as_slice() != surface
            || self.env_full_field_hash.is_none()
        {
            self.env_snap_cache.field_surface.clear();
            self.env_snap_cache
                .field_surface
                .extend_from_slice(surface);
            self.env_snap_cache.field_valid = true;
            self.env_full_field_hash = Some(
                pre_field_hash.unwrap_or_else(|| self.current_field_amounts_hash()),
            );
        } else if let Some(fh) = pre_field_hash {
            self.env_full_field_hash = Some(fh);
        }
    }

    fn process_new_deaths(&mut self) -> Result<(), &'static str> {
        let Some(expected_new) = self.life.deaths.checked_sub(self.processed_deaths) else {
            return Err("pending death queue mismatch");
        };
        if usize::try_from(expected_new).ok() != Some(self.life.pending_deaths.len()) {
            return Err("pending death queue mismatch");
        }
        if self.life.pending_deaths.is_empty() {
            return Ok(());
        }
        let new_records = self.life.drain_pending_deaths_with_origins();

        // Phase 1: Execute all fallible pathology splits and missing-origin checks before
        // committing any `life` detritus, `geo` fossils, `last_step_deaths`, or `processed_deaths`.
        let orig_ledger = self.ledger.clone();
        let orig_lysis = self.patho.total_deaths_lysis;
        let orig_auto = self.patho.total_deaths_autoimmune;
        let orig_missing = self.patho_missing_death_origins;
        let orig_field_scalars = (
            self.patho.field.total_mass,
            self.patho.field.total_overflow_detritus,
            self.patho.field.total_decayed_detritus,
            self.patho.field.total_transported,
        );
        let mut host_undo: Vec<(u64, HostPathoState)> = Vec::new();
        let mut field_cell_undo: Vec<(usize, [CellParticleSlot; MAX_CELL_STRAINS])> = Vec::new();
        let mut arena_backup: Option<StrainArena> = None;
        let mut split_results: Vec<(i64, i64)> = Vec::with_capacity(new_records.len());
        let mut running_missing = orig_missing;
        let mut phase1_err: Option<&'static str> = None;

        for (rec, origin_opt) in &new_records {
            if let Some(h) = self.patho.hosts.get(&rec.id) {
                if h.is_infected() {
                    if arena_backup.is_none() {
                        arena_backup = Some(self.patho.arena.clone());
                    }
                    if rec.cell < self.patho.field.num_cells() {
                        field_cell_undo.push((rec.cell, self.patho.field.cells[rec.cell]));
                    }
                }
                host_undo.push((rec.id, h.clone()));
            }
            match self
                .patho
                .on_host_death_split(rec.id, rec.cell, rec.cause, &mut self.ledger)
            {
                Ok((host_det, ov_det)) => {
                    if host_det > 0 && origin_opt.is_none() {
                        match running_missing.checked_add(1) {
                            Some(v) => running_missing = v,
                            None => {
                                phase1_err = Some("missing death origin counter overflow");
                                break;
                            }
                        }
                    }
                    split_results.push((host_det, ov_det));
                }
                Err(e) => {
                    phase1_err = Some(e);
                    break;
                }
            }
        }

        if let Some(e) = phase1_err {
            for (c, slots) in field_cell_undo.into_iter().rev() {
                self.patho.field.cells[c] = slots;
            }
            self.patho.field.total_mass = orig_field_scalars.0;
            self.patho.field.total_overflow_detritus = orig_field_scalars.1;
            self.patho.field.total_decayed_detritus = orig_field_scalars.2;
            self.patho.field.total_transported = orig_field_scalars.3;
            if let Some(a) = arena_backup {
                self.patho.arena = a;
            }
            for (hid, prev_h) in host_undo.into_iter().rev() {
                self.patho.hosts.insert(hid, prev_h);
            }
            self.patho.total_deaths_lysis = orig_lysis;
            self.patho.total_deaths_autoimmune = orig_auto;
            self.ledger = orig_ledger;
            self.patho_missing_death_origins = orig_missing;
            self.life.restore_pending_deaths_with_origins(new_records);
            return Err(e);
        }

        // Phase 2: Infallible commit across `life`, `geo`, and counters.
        self.patho_missing_death_origins = running_missing;
        let o2_norm =
            (self.ledger.amount(Pool::Ocean, Species::O2).max(0) as f64 / 500_000.0).clamp(0.0, 1.0);
        for ((rec, origin_opt), (host_det, ov_det)) in
            new_records.into_iter().zip(split_results.into_iter())
        {
            let death_c = rec.cell % CELLS;
            if host_det > 0 {
                if let Some((pos, rho)) = origin_opt {
                    let env = self.env_buf.get(death_c).copied().unwrap_or_default();
                    self.life
                        .deposit_detritus_at(death_c, pos, host_det, rho, &env);
                } else {
                    self.life.deposit_bed_detritus(death_c, host_det);
                }
            }
            if ov_det > 0 {
                self.life.deposit_bed_detritus(death_c, ov_det);
            }
            let burial_rate = if let Some(env) = self.env_buf.get(rec.cell) {
                if env.is_vent {
                    1.6
                } else if env.elevation_m > env.sea_level_m - 8.0 && env.elevation_m < env.sea_level_m {
                    1.2
                } else if env.runoff_umol_day > 0 {
                    1.4
                } else {
                    0.45
                }
            } else {
                0.5
            };
            let local_o2 = self
                .env_buf
                .get(rec.cell)
                .map_or(o2_norm, |e| e.local_o2_norm.clamp(0.0, 1.0));
            self.geo
                .record_fossil(rec.cell, rec.fossil.clone(), burial_rate, local_o2);
            self.last_step_deaths.push(rec);
            self.processed_deaths += 1;
        }
        Ok(())
    }

    fn register_newborns_and_excise(&mut self, t: u64) -> Result<(), &'static str> {
        let mut newborn_indices: Vec<usize> = Vec::new();
        for (idx, org) in self.life.organisms.iter().enumerate() {
            if org.id > self.last_registered_host_id {
                newborn_indices.push(idx);
            }
        }
        if newborn_indices.is_empty() {
            return Ok(());
        }
        let mut max_seen = self.last_registered_host_id;
        let p_escape = 1.5e-4;

        let orig_total_excisions = self.patho.total_excisions;
        let orig_field_scalars = (
            self.patho.field.total_mass,
            self.patho.field.total_overflow_detritus,
            self.patho.field.total_decayed_detritus,
            self.patho.field.total_transported,
        );
        let mut host_undo: Vec<(u64, Option<HostPathoState>)> =
            Vec::with_capacity(newborn_indices.len());
        let mut org_undo: Vec<(usize, i64, f64, i64, bool)> = Vec::new();
        let mut field_cell_undo: Vec<(usize, [CellParticleSlot; MAX_CELL_STRAINS])> = Vec::new();
        let mut arena_backup: Option<StrainArena> = None;
        let mut ledger_backup: Option<Ledger> = None;
        let mut det_deposits: Vec<(usize, i64)> = Vec::new();
        let mut clade_excised: Vec<(u64, i64)> = Vec::new();
        let mut loop_err: Option<&'static str> = None;

        for &idx in &newborn_indices {
            let org_id = self.life.organisms[idx].id;
            if org_id > max_seen {
                max_seen = org_id;
            }
            let parent = (self.life.organisms[idx].parent > 0)
                .then_some(self.life.organisms[idx].parent);
            host_undo.push((org_id, self.patho.hosts.get(&org_id).cloned()));
            if let Some(pid) = parent {
                if let Some(ps) = self.patho.hosts.get(&pid) {
                    host_undo.push((pid, Some(ps.clone())));
                }
            }
            self.patho.register_offspring(org_id, parent, self.seed, t);

            let structural = self.life.organisms[idx].structural_biomass();
            let excise_floor = structural.saturating_add(2).max(sim_patho::MIN_HOST_BIOMASS);
            let bio_now = self.life.organisms[idx].biomass;
            if self.patho.excision_enabled
                && self.life.organisms[idx].land.is_none()
                && bio_now > 20
                && bio_now.saturating_sub(EXCISE_MASS_UMOL) >= excise_floor
                && PathoWorld::would_excise(self.seed, t, org_id, p_escape)
            {
                let c = self.life.organisms[idx].cell % CELLS;
                if arena_backup.is_none() {
                    arena_backup = Some(self.patho.arena.clone());
                }
                if ledger_backup.is_none() {
                    ledger_backup = Some(self.ledger.clone());
                }
                if c < self.patho.field.cells.len() {
                    field_cell_undo.push((c, self.patho.field.cells[c]));
                }
                let auto_now = self.life.organisms[idx].autotrophic_stock();
                let l_now = self.life.organisms[idx].dismantled_struct_c;
                let unact_now = self.life.organisms[idx].unactivated_settling;
                let use_eg = self.life.use_energetic_germination;
                org_undo.push((idx, bio_now, auto_now, l_now, unact_now));
                let org = &mut self.life.organisms[idx];
                match self.patho.excise_from_host_spatial_with_floor(
                    self.seed,
                    t,
                    org.id,
                    c,
                    &org.genome,
                    &mut org.biomass,
                    p_escape,
                    structural,
                    &mut self.ledger,
                ) {
                    Ok((_, ov)) => {
                        let excised = bio_now - org.biomass;
                        if excised > 0 {
                            org.debit_autotrophic_on_external_loss(bio_now, excised);
                            org.debit_dismantled_struct_on_loss(excised);
                            if use_eg {
                                org.unactivated_settling = false;
                            }
                            clade_excised.push((org_id, excised));
                        }
                        if ov > 0 {
                            det_deposits.push((c, ov));
                        }
                    }
                    Err(e) => {
                        loop_err = Some(e);
                        break;
                    }
                }
            }
        }

        let mut staged_excised: BTreeMap<u64, HostPathoCladeStats> = BTreeMap::new();
        if loop_err.is_none() && !clade_excised.is_empty() {
            if let Some(ref log) = self.patho_clade_log {
                for &(hid, exc) in &clade_excised {
                    let entry = staged_excised
                        .entry(hid)
                        .or_insert_with(|| log.get(&hid).copied().unwrap_or_default());
                    match entry.excised_umol.checked_add(exc) {
                        Some(v) => entry.excised_umol = v,
                        None => {
                            loop_err = Some("patho clade excision counter overflow");
                            break;
                        }
                    }
                }
            }
        }

        if let Some(e) = loop_err {
            for (idx, bio, auto, l_prev, unact_prev) in org_undo.into_iter().rev() {
                let org = &mut self.life.organisms[idx];
                org.biomass = bio;
                *org.autotrophic_stock_mut() = auto;
                org.dismantled_struct_c = l_prev;
                org.unactivated_settling = unact_prev;
            }
            for (c, slots) in field_cell_undo.into_iter().rev() {
                self.patho.field.cells[c] = slots;
            }
            self.patho.field.total_mass = orig_field_scalars.0;
            self.patho.field.total_overflow_detritus = orig_field_scalars.1;
            self.patho.field.total_decayed_detritus = orig_field_scalars.2;
            self.patho.field.total_transported = orig_field_scalars.3;
            if let Some(a) = arena_backup {
                self.patho.arena = a;
            }
            self.patho.total_excisions = orig_total_excisions;
            for (hid, prev_h) in host_undo.into_iter().rev() {
                match prev_h {
                    Some(h) => {
                        self.patho.hosts.insert(hid, h);
                    }
                    None => {
                        self.patho.hosts.remove(&hid);
                    }
                }
            }
            if let Some(l) = ledger_backup {
                self.ledger = l;
            }
            return Err(e);
        }

        for (c, ov) in det_deposits {
            self.life.deposit_bed_detritus(c, ov);
        }
        if let Some(ref mut log) = self.patho_clade_log {
            for (hid, entry) in staged_excised {
                log.insert(hid, entry);
            }
        }
        self.last_registered_host_id = max_seen;
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn stage_patho_clade_log_updates(
        log_opt: &Option<BTreeMap<u64, HostPathoCladeStats>>,
        clean_log: &[(u64, i64)],
        slow_log: &[(u64, i64, i64, i64, i64, i64, i64, i64, i64, f64, f64)],
    ) -> Result<BTreeMap<u64, HostPathoCladeStats>, &'static str> {
        let Some(ref log) = log_opt else {
            return Ok(BTreeMap::new());
        };
        let mut staged: BTreeMap<u64, HostPathoCladeStats> = BTreeMap::new();
        for &(hid, debit_uj) in clean_log {
            let entry = staged
                .entry(hid)
                .or_insert_with(|| log.get(&hid).copied().unwrap_or_default());
            entry.immune_atp_uj = entry
                .immune_atp_uj
                .checked_add(debit_uj)
                .ok_or("patho clade log counter overflow")?;
            entry.atp_uj = entry
                .atp_uj
                .checked_add(debit_uj)
                .ok_or("patho clade log counter overflow")?;
        }
        for &(
            host_id,
            hijacked_umol,
            cleared_umol,
            salvaged_umol,
            autoimmune_loss_umol,
            rupture_loss_umol,
            rep_uj,
            imm_uj,
            debit_uj,
            lysis_damage,
            autoimmune_damage,
        ) in slow_log
        {
            let entry = staged
                .entry(host_id)
                .or_insert_with(|| log.get(&host_id).copied().unwrap_or_default());
            entry.hijacked_umol = entry
                .hijacked_umol
                .checked_add(hijacked_umol)
                .ok_or("patho clade log counter overflow")?;
            entry.cleared_umol = entry
                .cleared_umol
                .checked_add(cleared_umol)
                .ok_or("patho clade log counter overflow")?;
            entry.salvaged_umol = entry
                .salvaged_umol
                .checked_add(salvaged_umol)
                .ok_or("patho clade log counter overflow")?;
            entry.autoimmune_loss_umol = entry
                .autoimmune_loss_umol
                .checked_add(autoimmune_loss_umol)
                .ok_or("patho clade log counter overflow")?;
            entry.rupture_loss_umol = entry
                .rupture_loss_umol
                .checked_add(rupture_loss_umol)
                .ok_or("patho clade log counter overflow")?;
            entry.replication_atp_uj = entry
                .replication_atp_uj
                .checked_add(rep_uj)
                .ok_or("patho clade log counter overflow")?;
            entry.immune_atp_uj = entry
                .immune_atp_uj
                .checked_add(imm_uj)
                .ok_or("patho clade log counter overflow")?;
            entry.atp_uj = entry
                .atp_uj
                .checked_add(debit_uj)
                .ok_or("patho clade log counter overflow")?;
            entry.lysis_damage += lysis_damage;
            entry.autoimmune_damage += autoimmune_damage;
        }
        Ok(staged)
    }

    fn step_patho_hosts(&mut self, t: u64) -> Result<(), &'static str> {
        let mut chunk_res = std::mem::take(&mut self.scratch_patho_host_chunks);
        let mut chunk_term_sen = std::mem::take(&mut self.scratch_patho_term_sen);
        let mut slow_hosts = std::mem::take(&mut self.scratch_patho_slow);
        let mut uv_indices = std::mem::take(&mut self.scratch_patho_uv_indices);
        let mut merged_clean_log = std::mem::take(&mut self.scratch_patho_clean_log);
        let res = self.step_patho_hosts_with_scratch(
            t,
            &mut chunk_res,
            &mut chunk_term_sen,
            &mut slow_hosts,
            &mut uv_indices,
            &mut merged_clean_log,
        );
        self.scratch_patho_host_chunks = chunk_res;
        self.scratch_patho_term_sen = chunk_term_sen;
        self.scratch_patho_slow = slow_hosts;
        self.scratch_patho_uv_indices = uv_indices;
        self.scratch_patho_clean_log = merged_clean_log;
        res
    }

    #[allow(clippy::type_complexity)]
    fn step_patho_hosts_with_scratch(
        &mut self,
        t: u64,
        chunk_res: &mut Vec<(
            i128,
            Vec<(usize, i64, u64, u16)>,
            Vec<usize>,
            Vec<(usize, bool, bool)>,
            Vec<(u64, i64)>,
            bool,
        )>,
        chunk_term_sen: &mut Vec<usize>,
        slow_hosts: &mut Vec<(usize, bool, bool)>,
        uv_indices: &mut Vec<usize>,
        merged_clean_log: &mut Vec<(u64, i64)>,
    ) -> Result<(), &'static str> {
        if self.patho.field.num_cells() != CELLS {
            return Err("particle field length mismatch");
        }
        let need_uv = self.patho.has_any_viral_mass();
        let record_clade_log = self.patho_clade_log.is_some();
        const HOST_PAR_CHUNK: usize = 256;

        let (n_chunks, pending_spent_uj, uv_values) = {
            let patho_ref = &self.patho;
            let use_sen = self.life.use_age_expenditure_senescence;
            let orgs = &mut self.life.organisms;
            let n_chunks = orgs.len().div_ceil(HOST_PAR_CHUNK);
            if chunk_res.len() < n_chunks {
                chunk_res.resize_with(n_chunks, || {
                    (0i128, Vec::new(), Vec::new(), Vec::new(), Vec::new(), false)
                });
            }
            orgs.par_chunks_mut(HOST_PAR_CHUNK)
                .zip(chunk_res[..n_chunks].par_iter_mut())
                .enumerate()
                .for_each(|(ci, (chunk, (local_spent_uj, clean_deb, local_term_sen, slow_vec, clean_log, local_invalid_stock)))| {
                    *local_spent_uj = 0;
                    clean_deb.clear();
                    local_term_sen.clear();
                    slow_vec.clear();
                    clean_log.clear();
                    *local_invalid_stock = false;
                    let base = ci * HOST_PAR_CHUNK;
                    let chunk_len = chunk.len();
                    for (off, org) in chunk.iter_mut().enumerate() {
                        if org.land.is_some() || org.biomass <= 0 {
                            continue;
                        }
                        if org.atp_uj < 0 {
                            *local_invalid_stock = true;
                            continue;
                        }
                        match patho_ref.fast_classify_host(org.id, org.cell % CELLS) {
                            HostFastClass::CleanIdle { base_atp } => {
                                let mut logged_uj = 0i64;
                                if base_atp.is_finite() && base_atp > 0.0 {
                                    let debit_uj =
                                        (libm::round(base_atp * 1000.0) as i64).clamp(0, org.atp_uj);
                                    if debit_uj > 0 {
                                        org.atp_uj -= debit_uj;
                                        *local_spent_uj += i128::from(debit_uj);
                                        logged_uj = debit_uj;
                                        if clean_deb.is_empty() {
                                            clean_deb.reserve(chunk_len - off);
                                        }
                                        let idx = base + off;
                                        let (prev_ppm, prev_rem) = if use_sen {
                                            let prev = org.senescence_state();
                                            org.charge_senescence_expenditure(debit_uj);
                                            if org.is_senescent() {
                                                local_term_sen.push(idx);
                                            }
                                            prev
                                        } else {
                                            (0, 0)
                                        };
                                        clean_deb.push((idx, debit_uj, prev_ppm, prev_rem));
                                    }
                                }
                                if record_clade_log {
                                    clean_log.push((org.id, logged_uj));
                                }
                            }
                            HostFastClass::Slow { needs_uv } => {
                                let cell_had_particles = patho_ref.field.cell_has_particles(org.cell % CELLS);
                                slow_vec.push((base + off, needs_uv, cell_had_particles));
                            }
                        }
                    }
                });

            let mut total_spent_uj = 0i128;
            let mut spent_overflow = false;
            let mut invalid_stock = false;
            chunk_term_sen.clear();
            slow_hosts.clear();
            uv_indices.clear();
            merged_clean_log.clear();
            for (c_spent, _, c_term_sen, c_slow, c_clean, c_invalid) in &chunk_res[..n_chunks] {
                if *c_invalid {
                    invalid_stock = true;
                }
                if spent_overflow || invalid_stock {
                    continue;
                }
                let Some(next_total) = total_spent_uj.checked_add(*c_spent) else {
                    spent_overflow = true;
                    continue;
                };
                total_spent_uj = next_total;
                if !c_term_sen.is_empty() {
                    chunk_term_sen.extend_from_slice(c_term_sen);
                }
                for &(idx, needs_uv, allow_exposure) in c_slow {
                    slow_hosts.push((idx, needs_uv, allow_exposure));
                    if need_uv && needs_uv {
                        uv_indices.push(idx);
                    }
                }
                if record_clade_log && !c_clean.is_empty() {
                    merged_clean_log.extend_from_slice(c_clean);
                }
            }
            if invalid_stock {
                for slot in &chunk_res[..n_chunks] {
                    for &(idx, d, prev_ppm, prev_rem) in &slot.1 {
                        let org = &mut self.life.organisms[idx];
                        org.atp_uj += d;
                        if use_sen {
                            org.restore_senescence_state(prev_ppm, prev_rem);
                        }
                    }
                }
                return Err("organism negative atp");
            }
            let pending = if spent_overflow {
                None
            } else {
                self.life.spent_uj.checked_add(total_spent_uj)
            };
            let Some(pending_spent_uj) = pending else {
                for slot in &chunk_res[..n_chunks] {
                    for &(idx, d, prev_ppm, prev_rem) in &slot.1 {
                        let org = &mut self.life.organisms[idx];
                        org.atp_uj += d;
                        if use_sen {
                            org.restore_senescence_state(prev_ppm, prev_rem);
                        }
                    }
                }
                return Err("energy counter overflow");
            };
            let any_chunk_terminal_senescent = use_sen && !chunk_term_sen.is_empty();
            if slow_hosts.is_empty() && !any_chunk_terminal_senescent {
                let staged_log = Self::stage_patho_clade_log_updates(
                    &self.patho_clade_log,
                    merged_clean_log,
                    &[],
                );
                let next_runs = self
                    .patho_host_updates_run
                    .checked_add(1)
                    .ok_or("patho host update counter overflow");
                match (staged_log, next_runs) {
                    (Ok(staged), Ok(nr)) => {
                        self.life.spent_uj = pending_spent_uj;
                        if let Some(ref mut log) = self.patho_clade_log {
                            for (hid, entry) in staged {
                                log.insert(hid, entry);
                            }
                        }
                        self.patho_host_updates_run = nr;
                        return Ok(());
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        for slot in &chunk_res[..n_chunks] {
                            for &(idx, d, prev_ppm, prev_rem) in &slot.1 {
                                let org = &mut self.life.organisms[idx];
                                org.atp_uj += d;
                                if use_sen {
                                    org.restore_senescence_state(prev_ppm, prev_rem);
                                }
                            }
                        }
                        return Err(e);
                    }
                }
            }
            let uvs = if !uv_indices.is_empty() {
                self.life
                    .compute_host_uv_exposures_indices(&self.env_buf, uv_indices)
            } else {
                Vec::new()
            };
            (n_chunks, pending_spent_uj, uvs)
        };
        let mut pending_spent_uj = pending_spent_uj;

        // O(slow_hosts) reverse undo log: avoids whole-world `Life`/`Patho`/`Geo` cloning while
        // keeping `step_patho_hosts` strictly all-or-nothing across host steps and lethal exits.
        let ledger_backup = self.ledger.clone();
        let field_scalars_backup = (
            self.patho.field.total_mass,
            self.patho.field.total_overflow_detritus,
            self.patho.field.total_decayed_detritus,
            self.patho.field.total_transported,
        );
        let patho_counters_backup = (
            self.patho.total_transductions,
            self.patho.total_clearances,
            self.patho.total_bursts,
            self.patho.total_deaths_lysis,
            self.patho.total_deaths_autoimmune,
        );
        let mut arena_backup: Option<StrainArena> = None;
        let mut field_cell_undo: Vec<(usize, [CellParticleSlot; MAX_CELL_STRAINS])> =
            Vec::with_capacity(slow_hosts.len());
        let mut host_state_undo: Vec<(u64, Option<HostPathoState>)> =
            Vec::with_capacity(slow_hosts.len());
        let mut org_undo: Vec<(usize, i64, f64, i64, i64, f64, Option<Genome>)> =
            Vec::with_capacity(slow_hosts.len());
        let mut expr_undo: Vec<(usize, Expression, bool)> = Vec::new();
        let mut overflow_deposits: Vec<(usize, i64)> = Vec::new();
        let mut slow_log_entries: Vec<(u64, i64, i64, i64, i64, i64, i64, i64, i64, f64, f64)> =
            Vec::new();
        let mut slow_atp_debits: Vec<(usize, i64)> = Vec::new();
        let mut slow_activated: Vec<usize> = Vec::new();
        let mut lethal_deaths: Vec<(usize, DeathCause)> = Vec::new();
        let mut host_deposits: Vec<(usize, [f64; 3], i64, f64)> = Vec::new();
        let mut uv_cursor = 0usize;
        let mut loop_err: Option<&'static str> = None;
        {
            let orgs = &mut self.life.organisms;
            let mut batch = self.patho.begin_host_batch();
            for &(idx, has_uv, allow_exposure) in slow_hosts.iter() {
                let uv_trans = if has_uv && need_uv {
                    let v = uv_values.get(uv_cursor).copied().unwrap_or(0.0);
                    uv_cursor += 1;
                    v as f32
                } else {
                    0.0
                };
                let org = &mut orgs[idx];
                if org.atp_uj < 0 {
                    loop_err = Some("organism negative atp");
                    break;
                }
                let c = org.cell % CELLS;
                let env = self.env_buf[c];
                let temp = if env.is_vent {
                    env.vent_temp_k
                } else {
                    env.temperature_k
                };
                let thermal_stress = ((temp - 291.0).abs() / 30.0).clamp(0.0, 1.0);
                let reserve_stress = (1.0 - (org.biomass as f64 / 24.0)).clamp(0.0, 1.0);
                let stress = (0.5 * thermal_stress + 0.5 * reserve_stress + 0.3 * org.damage)
                    .clamp(0.0, 1.0) as f32;

                let host_id = org.id;
                let structural_biomass = org.structural_biomass();
                let atp_before = org.atp_uj as f64 * 1e-3;
                let mut atp_f = atp_before;

                let prev_host = batch.host_get(host_id).cloned();
                let prev_host_infected = prev_host.as_ref().is_some_and(|h| h.is_infected());
                let cell_has_particles = batch.cell_has_particles(c);
                if arena_backup.is_none() && (cell_has_particles || prev_host_infected) {
                    arena_backup = Some(batch.clone_arena_raw());
                }
                let prev_genome = (batch.payload_enabled()
                    && (cell_has_particles || prev_host_infected))
                    .then(|| (*org.genome).clone());

                field_cell_undo.push((c, batch.field_cell_copy(c)));
                host_state_undo.push((host_id, prev_host));
                org_undo.push((
                    idx,
                    org.biomass,
                    org.autotrophic_stock(),
                    org.dismantled_struct_c,
                    org.atp_uj,
                    org.damage,
                    prev_genome,
                ));

                let bio_before = org.biomass;
                let atp_uj_snap = org.atp_uj;
                let (org_biomass, org_auto, org_genome) = org.patho_split_mut();
                let mut ctx = HostContext {
                    host_id,
                    cell: c,
                    genome: org_genome,
                    biomass: org_biomass,
                    min_structural_biomass: structural_biomass,
                    atp: &mut atp_f,
                    stress,
                    uv_transmittance: uv_trans,
                };
                let outcome = match batch.step_host_exact_uj_with_exposure(
                    self.seed,
                    t,
                    &mut ctx,
                    Some(org_auto),
                    false,
                    atp_uj_snap,
                    allow_exposure,
                    &mut self.ledger,
                ) {
                    Ok(o) => o,
                    Err(e) => {
                        loop_err = Some(e);
                        break;
                    }
                };
                let patho_loss = outcome
                    .hijacked_umol
                    .saturating_add(outcome.autoimmune_loss_umol)
                    .saturating_add(outcome.rupture_loss_umol)
                    .max(bio_before - org.biomass)
                    .max(0);
                if patho_loss > 0 {
                    org.debit_dismantled_struct_on_loss(patho_loss);
                }
                if outcome.detritus_delta > 0 {
                    debug_assert_eq!(
                        outcome
                            .host_detritus_umol
                            .checked_add(outcome.field_overflow_umol),
                        Some(outcome.detritus_delta)
                    );
                    if outcome.host_detritus_umol > 0 {
                        host_deposits.push((
                            c,
                            org.position,
                            outcome.host_detritus_umol,
                            org.carcass_density_kg_m3(),
                        ));
                    }
                    if outcome.field_overflow_umol > 0 {
                        overflow_deposits.push((c, outcome.field_overflow_umol));
                    }
                }

                // Conserve exact integer ATP accounting between `sim-patho` and `sim-life`.
                let debit_uj = outcome.atp_cost_uj.clamp(0, org.atp_uj);
                if debit_uj > 0 {
                    let Some(next_spent_uj) = pending_spent_uj.checked_add(i128::from(debit_uj))
                    else {
                        loop_err = Some("energy counter overflow");
                        break;
                    };
                    org.atp_uj -= debit_uj;
                    pending_spent_uj = next_spent_uj;
                    slow_atp_debits.push((idx, debit_uj));
                }
                let rep_uj = outcome.replication_atp_cost_uj.clamp(0, debit_uj);
                let imm_uj = debit_uj - rep_uj;
                if record_clade_log {
                    slow_log_entries.push((
                        host_id,
                        outcome.hijacked_umol,
                        outcome.cleared_umol,
                        outcome.salvaged_umol,
                        outcome.autoimmune_loss_umol,
                        outcome.rupture_loss_umol,
                        rep_uj,
                        imm_uj,
                        debit_uj,
                        outcome.lysis_damage,
                        outcome.autoimmune_damage,
                    ));
                }
                if outcome.lysis_damage > 0.0 || outcome.autoimmune_damage > 0.0 {
                    org.damage = (org.damage
                        + 0.08 * (outcome.lysis_damage + outcome.autoimmune_damage))
                        .clamp(0.0, 1.0);
                }
                if outcome.transductions > 0 {
                    expr_undo.push((idx, org.expr.clone(), org.graph_matches_genome));
                    // Re-express somatic traits if horizontal gene cargo spliced into `genome.loci`.
                    org.expr = sim_life::development::express(&org.genome);
                    org.graph_matches_genome = false;
                    org.refresh_biomech_cache();
                }
                if debit_uj > 0
                    || patho_loss > 0
                    || outcome.salvaged_umol > 0
                    || outcome.lysis_damage > 0.0
                    || outcome.autoimmune_damage > 0.0
                    || outcome.transductions > 0
                {
                    slow_activated.push(idx);
                }
                if let Some(cause) = outcome.lethal_cause {
                    lethal_deaths.push((idx, cause));
                }
            }
            if loop_err.is_some() {
                batch.abort();
            } else {
                batch.finish();
            }
        }

        if loop_err.is_none()
            && self.life.use_age_expenditure_senescence
            && (!chunk_term_sen.is_empty() || !slow_atp_debits.is_empty())
        {
            let already_lethal: std::collections::BTreeSet<usize> =
                lethal_deaths.iter().map(|&(idx, _)| idx).collect();
            for &idx in chunk_term_sen.iter() {
                if !already_lethal.contains(&idx) && self.life.organisms[idx].biomass > 0 {
                    lethal_deaths.push((idx, DeathCause::Senescence));
                }
            }
            if !slow_atp_debits.is_empty() {
                let mut slow_deb_by_idx: BTreeMap<usize, i64> = BTreeMap::new();
                for &(idx, d) in &slow_atp_debits {
                    if d > 0 {
                        let entry = slow_deb_by_idx.entry(idx).or_insert(0);
                        *entry = entry.saturating_add(d);
                    }
                }
                for (idx, tot_d) in slow_deb_by_idx {
                    if !already_lethal.contains(&idx) && self.life.organisms[idx].biomass > 0 {
                        let projected = self.life.organisms[idx]
                            .senescence_s()
                            .saturating_add(1_000_000u128.saturating_mul(tot_d as u128));
                        if projected >= sim_life::SENESCENCE_S_MAX {
                            lethal_deaths.push((idx, DeathCause::Senescence));
                        }
                    }
                }
            }
            if !lethal_deaths.is_empty() {
                lethal_deaths.sort_unstable_by_key(|&(idx, _)| idx);
            }
        }

        let prep_res = if loop_err.is_none() && !lethal_deaths.is_empty() {
            Some(self.prepare_lethal_patho_deaths(
                t,
                lethal_deaths,
                pending_spent_uj,
                &mut arena_backup,
                &mut field_cell_undo,
                &mut host_state_undo,
            ))
        } else {
            None
        };
        let mut fatal_err = match (&loop_err, &prep_res) {
            (Some(e), _) => Some(*e),
            (None, Some(Err(e))) => Some(*e),
            _ => None,
        };
        let mut staged_log_res: Option<BTreeMap<u64, HostPathoCladeStats>> = None;
        let mut next_runs_val: Option<u64> = None;
        if fatal_err.is_none() {
            match (
                Self::stage_patho_clade_log_updates(
                    &self.patho_clade_log,
                    &merged_clean_log,
                    &slow_log_entries,
                ),
                self.patho_host_updates_run
                    .checked_add(1)
                    .ok_or("patho host update counter overflow"),
            ) {
                (Ok(staged), Ok(nr)) => {
                    staged_log_res = Some(staged);
                    next_runs_val = Some(nr);
                }
                (Err(e), _) | (_, Err(e)) => {
                    fatal_err = Some(e);
                }
            }
        }
        if let Some(e) = fatal_err {
            let rollback_sen = self.life.use_age_expenditure_senescence;
            for slot in &chunk_res[..n_chunks] {
                for &(idx, d, prev_ppm, prev_rem) in &slot.1 {
                    let org = &mut self.life.organisms[idx];
                    org.atp_uj += d;
                    if rollback_sen {
                        org.restore_senescence_state(prev_ppm, prev_rem);
                    }
                }
            }
            for (idx, bio, auto, l_prev, atp, dmg, prev_genome) in org_undo.into_iter().rev() {
                let org = &mut self.life.organisms[idx];
                org.biomass = bio;
                *org.autotrophic_stock_mut() = auto;
                org.dismantled_struct_c = l_prev;
                org.atp_uj = atp;
                org.damage = dmg;
                if let Some(g) = prev_genome {
                    *org.genome = g;
                }
            }
            for (idx, prev_expr, prev_gm) in expr_undo.into_iter().rev() {
                let org = &mut self.life.organisms[idx];
                org.expr = prev_expr;
                org.graph_matches_genome = prev_gm;
                org.refresh_biomech_cache();
            }
            for (hid, prev_host) in host_state_undo.into_iter().rev() {
                match prev_host {
                    Some(h) => {
                        self.patho.hosts.insert(hid, h);
                    }
                    None => {
                        self.patho.hosts.remove(&hid);
                    }
                }
            }
            for (c, slots) in field_cell_undo.into_iter().rev() {
                self.patho.field.cells[c] = slots;
            }
            self.patho.field.total_mass = field_scalars_backup.0;
            self.patho.field.total_overflow_detritus = field_scalars_backup.1;
            self.patho.field.total_decayed_detritus = field_scalars_backup.2;
            self.patho.field.total_transported = field_scalars_backup.3;
            if let Some(a) = arena_backup {
                self.patho.arena = a;
            }
            self.patho.total_transductions = patho_counters_backup.0;
            self.patho.total_clearances = patho_counters_backup.1;
            self.patho.total_bursts = patho_counters_backup.2;
            self.patho.total_deaths_lysis = patho_counters_backup.3;
            self.patho.total_deaths_autoimmune = patho_counters_backup.4;
            self.ledger = ledger_backup;
            return Err(e);
        }

        // Infallible commit phase.
        let use_sen = self.life.use_age_expenditure_senescence;
        let use_germ = self.life.use_energetic_germination;
        if use_germ {
            self.life
                .organisms
                .par_chunks_mut(HOST_PAR_CHUNK)
                .zip(chunk_res[..n_chunks].par_iter())
                .enumerate()
                .for_each(|(ci, (chunk, slot))| {
                    let base = ci * HOST_PAR_CHUNK;
                    for &(idx, d, _, _) in &slot.1 {
                        if d > 0 {
                            chunk[idx - base].unactivated_settling = false;
                        }
                    }
                });
            for &idx in &slow_activated {
                self.life.organisms[idx].unactivated_settling = false;
            }
        }
        if use_sen {
            for &(idx, d) in &slow_atp_debits {
                self.life.organisms[idx].charge_senescence_expenditure(d);
            }
        }
        if !overflow_deposits.is_empty() {
            let (_, mut det, _) = self.life.split_organisms_detritus_and_spent_mut();
            for (c, ov) in overflow_deposits {
                det.add_bed_detritus(c, ov);
            }
        }
        for (c, org_pos, h_umol, org_rho) in host_deposits {
            let env = self.env_buf.get(c).copied().unwrap_or_default();
            self.life
                .deposit_detritus_at(c, org_pos, h_umol, org_rho, &env);
        }
        let mut final_spent_uj = pending_spent_uj;
        if let Some(Ok((prepared_lethals, o2_norm, final_deaths, final_proc, lethal_spent_uj))) =
            prep_res
        {
            final_spent_uj = lethal_spent_uj;
            let mut finalized_indices: Vec<usize> = Vec::with_capacity(prepared_lethals.len());
            for item in prepared_lethals {
                let idx = item.idx;
                self.commit_prepared_lethal_death(item, o2_norm);
                finalized_indices.push(idx);
            }
            self.life.deaths = final_deaths;
            self.processed_deaths = final_proc;
            self.retain_finalized_lethal_indices(&mut finalized_indices);
        }
        self.life.spent_uj = final_spent_uj;
        if let (Some(ref mut log), Some(staged)) = (&mut self.patho_clade_log, staged_log_res) {
            for (hid, entry) in staged {
                log.insert(hid, entry);
            }
        }
        self.patho_host_updates_run = next_runs_val.expect("validated before commit");
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn snapshot_lethal_death_candidate(
        &self,
        t: u64,
        idx: usize,
        cause: DeathCause,
        cur_deaths: u64,
        cur_proc: u64,
        cur_spent_uj: i128,
    ) -> Result<
        (
            u64,
            PreparedLethalDeath,
            [(Pool, Species, i64); 4],
            usize,
            u64,
            u64,
            i128,
        ),
        &'static str,
    > {
        let track_stage = self.life.track_ecology_ledger;
        let org = &self.life.organisms[idx];
        let stage_ev = track_stage.then(|| sim_life::capture_lifecycle_stage_event(org));
        let c = org.cell % CELLS;
        let id = org.id;
        let bio = org.biomass;
        let water = org.body_water_umol;
        let atp = org.atp_uj;
        let org_pos = org.position;
        let org_rho = org.carcass_density_kg_m3();
        let fossil = org.fossil_summary(t, false);
        let min_f = outer_mineral_mass_fraction_active(&org.graph, org.nodes);
        let fixed = org.fixed;
        let ingested = org.ingested;
        let oxidized = org.oxidized;
        let fermented = org.fermented;
        if bio < 0 || water < 0 || atp < 0 {
            return Err("invalid organism stock");
        }
        let next_deaths = cur_deaths.checked_add(1).ok_or("death counter overflow")?;
        let next_proc = cur_proc
            .checked_add(1)
            .ok_or("processed death counter overflow")?;
        let next_spent = if atp > 0 {
            cur_spent_uj
                .checked_add(i128::from(atp))
                .ok_or("energy counter overflow")?
        } else {
            cur_spent_uj
        };
        let mut changes = [(Pool::Living, Species::Organic, 0i64); 4];
        let mut n_changes = 0usize;
        if bio > 0 {
            changes[n_changes] = (Pool::Living, Species::Organic, -bio);
            changes[n_changes + 1] = (Pool::Detritus, Species::Organic, bio);
            n_changes += 2;
        }
        if water > 0 {
            changes[n_changes] = (Pool::Living, Species::Water, -water);
            changes[n_changes + 1] = (Pool::Fresh, Species::Water, water);
            n_changes += 2;
        }
        let rec = DeathRecord {
            tick: t,
            id,
            cell: c,
            cause,
            biomass: bio,
            mineral_fraction: min_f,
            fossil: fossil.clone(),
            fixed,
            ingested,
            oxidized,
            fermented,
        };
        let item = PreparedLethalDeath {
            idx,
            c,
            bio,
            water,
            atp,
            org_pos,
            org_rho,
            fossil,
            stage_ev,
            rec,
            host_det: 0,
            ov_det: 0,
        };
        Ok((id, item, changes, n_changes, next_deaths, next_proc, next_spent))
    }

    #[cold]
    #[inline(never)]
    fn commit_prepared_lethal_death(&mut self, item: PreparedLethalDeath, o2_norm: f64) {
        if item.bio > 0 {
            self.life.organisms[item.idx].biomass = 0;
            self.life.organisms[item.idx].dismantled_struct_c = 0;
            let env = self.env_buf.get(item.c).copied().unwrap_or_default();
            self.life.deposit_detritus_at(
                item.c,
                item.org_pos,
                item.bio,
                item.org_rho,
                &env,
            );
        }
        if item.water > 0 {
            self.life.organisms[item.idx].body_water_umol = 0;
        }
        if item.atp > 0 {
            self.life.organisms[item.idx].atp_uj = 0;
        }
        if let Some(ev) = item.stage_ev {
            self.life.last_step_patho_death_stages.push(ev);
        }
        self.last_step_deaths.push(item.rec.clone());
        self.life.record_display_death(item.rec);
        if item.host_det > 0 {
            let env = self.env_buf.get(item.c).copied().unwrap_or_default();
            self.life.deposit_detritus_at(
                item.c,
                item.org_pos,
                item.host_det,
                item.org_rho,
                &env,
            );
        }
        if item.ov_det > 0 {
            self.life.deposit_bed_detritus(item.c, item.ov_det);
        }
        self.geo.record_fossil(item.c, item.fossil, 0.9, o2_norm);
    }

    #[cold]
    #[inline(never)]
    fn retain_finalized_lethal_indices(&mut self, finalized_indices: &mut Vec<usize>) {
        finalized_indices.sort_unstable();
        let mut org_idx = 0usize;
        self.life.organisms.retain(|_| {
            let cur = org_idx;
            org_idx += 1;
            finalized_indices.binary_search(&cur).is_err()
        });
    }

    #[cold]
    #[inline(never)]
    fn prepare_lethal_patho_deaths(
        &mut self,
        t: u64,
        lethal_deaths: Vec<(usize, DeathCause)>,
        mut pending_spent_uj: i128,
        arena_backup: &mut Option<StrainArena>,
        field_cell_undo: &mut Vec<(usize, [CellParticleSlot; MAX_CELL_STRAINS])>,
        host_state_undo: &mut Vec<(u64, Option<HostPathoState>)>,
    ) -> Result<(Vec<PreparedLethalDeath>, f64, u64, u64, i128), &'static str> {
        let o2_norm = (self.ledger.amount(Pool::Ocean, Species::O2).max(0) as f64 / 500_000.0)
            .clamp(0.0, 1.0);
        let mut cur_deaths = self.life.deaths;
        let mut cur_proc = self.processed_deaths;
        let mut finalized_indices: Vec<usize> = Vec::new();
        let mut prepared: Vec<PreparedLethalDeath> = Vec::with_capacity(lethal_deaths.len());
        for (idx, cause) in lethal_deaths {
            if finalized_indices.contains(&idx) {
                continue;
            }
            let (id, mut item, changes, n_changes, next_deaths, next_proc, next_spent) = self
                .snapshot_lethal_death_candidate(
                    t,
                    idx,
                    cause,
                    cur_deaths,
                    cur_proc,
                    pending_spent_uj,
                )?;
            cur_deaths = next_deaths;
            cur_proc = next_proc;
            pending_spent_uj = next_spent;
            if n_changes > 0 {
                self.ledger.post(&changes[..n_changes])?;
            }
            arena_backup.get_or_insert_with(|| self.patho.arena.clone());
            field_cell_undo.push((item.c, self.patho.field.cells[item.c]));
            host_state_undo.push((id, self.patho.hosts.get(&id).cloned()));
            let (host_det, ov_det) =
                self.patho
                    .on_host_death_split(id, item.c, cause, &mut self.ledger)?;
            item.host_det = host_det;
            item.ov_det = ov_det;
            finalized_indices.push(idx);
            prepared.push(item);
        }
        Ok((prepared, o2_norm, cur_deaths, cur_proc, pending_spent_uj))
    }

    /// Test helper preserving per-record rollback + continue-on-error semantics for direct unit tests;
    /// production `step_patho_hosts` commits lethal deaths all-or-nothing via `prepare_lethal_patho_deaths`.
    #[cfg(test)]
    #[cold]
    #[inline(never)]
    fn finalize_lethal_patho_deaths(
        &mut self,
        t: u64,
        lethal_deaths: Vec<(usize, DeathCause)>,
    ) -> Option<&'static str> {
        let mut lethal_err: Option<&'static str> = None;
        let o2_norm = (self.ledger.amount(Pool::Ocean, Species::O2).max(0) as f64 / 500_000.0)
            .clamp(0.0, 1.0);
        let mut finalized_indices: Vec<usize> = Vec::new();
        for (idx, cause) in lethal_deaths {
            if finalized_indices.contains(&idx) {
                continue;
            }
            let (id, mut item, changes, n_changes, next_deaths, next_proc, next_spent) =
                match self.snapshot_lethal_death_candidate(
                    t,
                    idx,
                    cause,
                    self.life.deaths,
                    self.processed_deaths,
                    self.life.spent_uj,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        lethal_err.get_or_insert(e);
                        continue;
                    }
                };
            let ledger_backup = self.ledger.clone();
            if n_changes > 0 {
                if let Err(e) = self.ledger.post(&changes[..n_changes]) {
                    self.ledger = ledger_backup;
                    lethal_err.get_or_insert(e);
                    continue;
                }
            }
            let (host_det, ov_det) =
                match self
                    .patho
                    .on_host_death_split(id, item.c, cause, &mut self.ledger)
                {
                    Ok(v) => v,
                    Err(e) => {
                        self.ledger = ledger_backup;
                        lethal_err.get_or_insert(e);
                        continue;
                    }
                };
            item.host_det = host_det;
            item.ov_det = ov_det;
            self.life.spent_uj = next_spent;
            self.life.deaths = next_deaths;
            self.processed_deaths = next_proc;
            self.commit_prepared_lethal_death(item, o2_norm);
            finalized_indices.push(idx);
        }
        self.retain_finalized_lethal_indices(&mut finalized_indices);
        lethal_err
    }

    fn step_patho_field(&mut self, t: u64, diffusivity: f64) -> Result<(), &'static str> {
        if self.patho.field.num_cells() != CELLS {
            return Err("particle field length mismatch");
        }
        let next_updates = self
            .patho_field_updates_run
            .checked_add(1)
            .ok_or("patho field update counter overflow")?;
        if self.patho.field.total_mass() > 0
            || self.patho.arena.active_count() >= (self.patho.arena.effective_cap() * 7) / 8
        {
            let m = mesh();
            let geo_ref = &self.geo;
            let adv_geom = advect_edge_geom();
            self.patho.step_field_advected_spatial_symmetric(
                self.seed,
                t,
                &m.neighbors,
                &self.patho_env_buf,
                diffusivity,
                |from, to| {
                    let (eu, nu) = adv_geom.frame[from];
                    let cur = geo_ref.ocean_current_uv(from);
                    let vel = [
                        cur[0] * eu[0] + cur[1] * nu[0],
                        cur[0] * eu[1] + cur[1] * nu[1],
                        cur[0] * eu[2] + cur[1] * nu[2],
                    ];
                    for &(nbr, d, len) in &adv_geom.edges[from] {
                        if nbr == to {
                            return ((vel[0] * d[0] + vel[1] * d[1] + vel[2] * d[2]) / len)
                                .clamp(-0.5, 0.5);
                        }
                    }
                    let p = m.pos[from];
                    let q = m.pos[to];
                    let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                    let len = libm::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-9);
                    ((vel[0] * d[0] + vel[1] * d[1] + vel[2] * d[2]) / len).clamp(-0.5, 0.5)
                },
                &mut self.ledger,
                self.life.cell_detritus_mut(),
            )?;
        }
        self.patho_field_updates_run = next_updates;
        Ok(())
    }

    /// Deterministically excise `count` (1..=3) molecular replicator strains directly from
    /// living hosts in the most densely populated marine cells (used by Gate 2C when natural
    /// prevalence < 5% and by live viral forks). Each excised strain starts with an active
    /// intracellular infection + shed cell packet strictly conserved `Living -> Particles`.
    pub fn seed_viral_strains(&mut self, count: usize) -> Result<Vec<u32>, &'static str> {
        let mut created = Vec::new();
        let sea = self.geo.sea_level_m(self.tick);
        let geo_ref = &self.geo;
        let t_now = self.tick;
        let patho_ref = &self.patho;
        let can_seed_host = |o: &sim_life::Organism| -> bool {
            let floor = o
                .structural_biomass()
                .saturating_add(2)
                .max(sim_patho::MIN_HOST_BIOMASS);
            if !(o.land.is_none()
                && geo_ref.elevation_m(o.cell % CELLS, t_now) < sea
                && o.biomass >= 20
                && o.biomass.saturating_sub(EXCISE_MASS_UMOL * 2) >= floor)
            {
                return false;
            }
            let c = o.cell % CELLS;
            let cell_accepts = patho_ref
                .field
                .cell_slots(c)
                .iter()
                .any(|s| s.strain_id == 0 || s.mass_umol < EXCISE_MASS_UMOL * 2);
            let host_has_free_slot = match patho_ref.hosts.get(&o.id) {
                None => true,
                Some(h) => h.infections.iter().any(|s| s.is_none()),
            };
            let host_accepts_inoc = host_has_free_slot
                && o.biomass.saturating_sub(EXCISE_MASS_UMOL * 2) >= 12
                && o.biomass.saturating_sub(EXCISE_MASS_UMOL * 2 + 4) >= floor;
            cell_accepts || host_accepts_inoc
        };
        let mut cell_counts = vec![0usize; CELLS];
        for o in &self.life.organisms {
            if can_seed_host(o) {
                cell_counts[o.cell % CELLS] += 1;
            }
        }
        let mut candidates: Vec<(usize, usize)> = self
            .life
            .organisms
            .iter()
            .enumerate()
            .filter(|(_, o)| can_seed_host(o))
            .map(|(i, o)| (i, cell_counts[o.cell % CELLS]))
            .collect();
        if candidates.is_empty() {
            return Ok(created);
        }
        // Prefer hosts in densest cells (deterministic tie-break by index).
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let n_seed = count.clamp(1, 3).min(candidates.len());
        let mut chosen_cells = Vec::new();
        let mut chosen_indices = Vec::new();
        for &(idx, _) in &candidates {
            let c = self.life.organisms[idx].cell % CELLS;
            if chosen_indices.len() < n_seed && !chosen_cells.contains(&c) {
                chosen_cells.push(c);
                chosen_indices.push(idx);
            }
        }
        for &(idx, _) in &candidates {
            if chosen_indices.len() >= n_seed {
                break;
            }
            if !chosen_indices.contains(&idx) {
                chosen_indices.push(idx);
            }
        }
        let patho_backup = self.patho.clone();
        let ledger_backup = self.ledger.clone();
        let org_backups: Vec<(usize, i64, f64, i64, bool)> = chosen_indices
            .iter()
            .map(|&idx| {
                (
                    idx,
                    self.life.organisms[idx].biomass,
                    self.life.organisms[idx].autotrophic_stock(),
                    self.life.organisms[idx].dismantled_struct_c,
                    self.life.organisms[idx].unactivated_settling,
                )
            })
            .collect();
        let mut det_deposits: Vec<(usize, i64)> = Vec::new();
        let mut clade_excised: Vec<(u64, i64)> = Vec::new();
        let mut loop_err: Option<&'static str> = None;

        for (k, idx) in chosen_indices.into_iter().enumerate() {
            let (host_id, c, structural, bio_before, inoc_floor) = {
                let org = &self.life.organisms[idx];
                let structural = org.structural_biomass();
                (
                    org.id,
                    org.cell % CELLS,
                    structural,
                    org.biomass,
                    structural.saturating_add(2).max(sim_patho::MIN_HOST_BIOMASS),
                )
            };
            let cell_accepts = self
                .patho
                .field
                .cell_slots(c)
                .iter()
                .any(|s| s.strain_id == 0 || s.mass_umol < EXCISE_MASS_UMOL * 2);
            let host_has_free_slot = match self.patho.hosts.get(&host_id) {
                None => true,
                Some(h) => h.infections.iter().any(|o| o.is_none()),
            };
            let host_accepts_inoc = host_has_free_slot
                && bio_before.saturating_sub(EXCISE_MASS_UMOL * 2) >= 12
                && bio_before.saturating_sub(EXCISE_MASS_UMOL * 2 + 4) >= inoc_floor;
            if !cell_accepts && !host_accepts_inoc {
                continue;
            }
            let use_eg = self.life.use_energetic_germination;
            let org = &mut self.life.organisms[idx];
            match self.patho.seed_excision_from_host_spatial_with_floor(
                self.seed,
                self.tick.wrapping_add(k as u64 + 1),
                host_id,
                c,
                &org.genome,
                &mut org.biomass,
                EXCISE_MASS_UMOL * 2,
                structural,
                &mut self.ledger,
            ) {
                Ok((maybe_sid, ov)) => {
                    let mut total_lost = (bio_before - org.biomass).max(0);
                    if total_lost > 0 {
                        org.debit_autotrophic_on_external_loss(bio_before, total_lost);
                        org.debit_dismantled_struct_on_loss(total_lost);
                    }
                    if ov > 0 {
                        det_deposits.push((c, ov));
                    }
                    if let Some(sid) = maybe_sid {
                        // Excision occurs intracellularly: also establish an active 4-umol infection
                        // in the host when a free infection slot exists and biomass is affordable.
                        let mut inoculated = false;
                        if host_has_free_slot
                            && org.biomass >= 12
                            && org.biomass.saturating_sub(4) >= inoc_floor
                        {
                            let bio_pre_inoc = org.biomass;
                            match self.patho.inoculate_host(
                                host_id,
                                sid,
                                4,
                                false,
                                Pool::Living,
                                &mut self.ledger,
                            ) {
                                Ok(()) => {
                                    org.biomass -= 4;
                                    org.debit_autotrophic_on_external_loss(bio_pre_inoc, 4);
                                    org.debit_dismantled_struct_on_loss(4);
                                    total_lost += 4;
                                    inoculated = true;
                                }
                                Err(e) => {
                                    loop_err = Some(e);
                                    break;
                                }
                            }
                        }
                        let in_field = self
                            .patho
                            .field
                            .cell_slots(c)
                            .iter()
                            .any(|s| s.strain_id == sid && s.mass_umol > 0);
                        if inoculated || in_field {
                            created.push(sid);
                        }
                    }
                    if total_lost > 0 {
                        if use_eg {
                            org.unactivated_settling = false;
                        }
                        clade_excised.push((host_id, total_lost));
                    }
                }
                Err(e) => {
                    loop_err = Some(e);
                    break;
                }
            }
        }

        let mut staged_excised: BTreeMap<u64, HostPathoCladeStats> = BTreeMap::new();
        if loop_err.is_none() && !clade_excised.is_empty() {
            if let Some(ref log) = self.patho_clade_log {
                for &(hid, exc) in &clade_excised {
                    let entry = staged_excised
                        .entry(hid)
                        .or_insert_with(|| log.get(&hid).copied().unwrap_or_default());
                    match entry.excised_umol.checked_add(exc) {
                        Some(v) => entry.excised_umol = v,
                        None => {
                            loop_err = Some("patho clade excision counter overflow");
                            break;
                        }
                    }
                }
            }
        }

        if let Some(e) = loop_err {
            self.patho = patho_backup;
            self.ledger = ledger_backup;
            for (idx, bio, auto, l_prev, unact_prev) in org_backups {
                let org = &mut self.life.organisms[idx];
                org.biomass = bio;
                *org.autotrophic_stock_mut() = auto;
                org.dismantled_struct_c = l_prev;
                org.unactivated_settling = unact_prev;
            }
            return Err(e);
        }

        for (c, ov) in det_deposits {
            self.life.deposit_bed_detritus(c, ov);
        }
        if let Some(ref mut log) = self.patho_clade_log {
            for (hid, entry) in staged_excised {
                log.insert(hid, entry);
            }
        }
        Ok(created)
    }

    /// Introduce matched historical vs contemporary founders onto REAL `geo` shelf + vent cells
    /// for private common-environment ancestry competition assays.
    pub fn introduce_assay_pair(
        &mut self,
        historical: &Genome,
        contemporary: &Genome,
    ) -> Result<[[u64; 2]; 2], &'static str> {
        let founders = self
            .life
            .introduce_assay_pair(&mut self.ledger, self.tick, historical, contemporary)?;
        let (shelves, vents) = Self::find_habitat_cells(&self.geo, self.tick);
        let site_cells = [shelves[0], vents[0]];
        for (cohort, pair) in founders.iter().enumerate() {
            let _ = cohort;
            for (site_idx, &fid) in pair.iter().enumerate() {
                if let Some(org) = self.life.organisms.iter_mut().find(|o| o.id == fid) {
                    let c = site_cells[site_idx];
                    org.cell = c;
                    org.position[2] = self.geo.elevation_m(c, self.tick) + 0.25;
                }
                self.patho.ensure_host(fid);
                if fid > self.last_registered_host_id {
                    self.last_registered_host_id = fid;
                }
            }
        }
        self.life.invalidate_bk_layout();
        self.ocean_chem
            .reconcile_with_ledger(&self.geo, self.tick, &self.ledger);
        Ok(founders)
    }

    /// Pure-physics user Field Probe intervention at `cell`.
    /// Strictly conserves all 8 ledger element totals and introduces zero cue/probe flags.
    pub fn apply_physical_probe(
        &mut self,
        cell: usize,
        kind: PhysicalProbeKind,
        magnitude: f64,
    ) -> Result<(), &'static str> {
        if cell >= CELLS || !magnitude.is_finite() || magnitude <= 0.0 {
            return Err("invalid probe parameters");
        }
        let mag = magnitude.clamp(0.01, 5.0);
        match kind {
            PhysicalProbeKind::NutrientPulse => {
                // Local resuspension of existing benthic bed detritus (conserved inside `Pool::Detritus`).
                let want = (mag * 32.0) as i64;
                let mut gathered = 0i64;
                for &nbr in &mesh().neighbors[cell] {
                    if gathered >= want {
                        break;
                    }
                    let take = (self.life.bed_detritus(nbr) / 2).min(want - gathered);
                    if take > 0 {
                        self.life.debit_bed_detritus(nbr, take);
                        self.life.deposit_bed_detritus(cell, take);
                        gathered += take;
                    }
                }
            }
            PhysicalProbeKind::AcousticPulse => {
                self.life
                    .acoustic_grid
                    .inject_3d_to_2d_handoff([0.05 * mag; 8], 1.0, &[cell]);
            }
            PhysicalProbeKind::ThermalPulse => {
                if self.local_thermal_offset_k.len() != CELLS {
                    self.local_thermal_offset_k.resize(CELLS, 0.0);
                }
                let cur = self.local_thermal_offset_k[cell];
                let base = if cur.is_finite() { cur } else { 0.0 };
                self.local_thermal_offset_k[cell] = (base + 2.5 * mag).clamp(-10.0, 12.0);
                self.patho_env_valid = false;
                self.refresh_env(self.tick);
                self.refresh_land_weather(self.tick);
            }
        }
        Ok(())
    }

    #[inline]
    pub fn local_thermal_offset_k(&self) -> &[f64] {
        &self.local_thermal_offset_k
    }

    pub fn set_local_thermal_offset_k(&mut self, cell: usize, val: f64) {
        if !val.is_finite() {
            return;
        }
        if self.local_thermal_offset_k.len() != CELLS {
            self.local_thermal_offset_k.resize(CELLS, 0.0);
        }
        if cell < CELLS {
            self.local_thermal_offset_k[cell] = val;
        }
        self.env_full_tick = None;
        self.patho_env_valid = false;
    }

    #[inline]
    pub fn effective_patho_host_cadence(&self) -> u64 {
        PATHO_HOST_CADENCE_TICKS
    }

    pub fn step(&mut self) -> Result<(), &'static str> {
        if self.faulted {
            return Err("world halted after prior failed step");
        }
        let mut ws_diag = self.world_stage_diag.take();
        let t_step0 = if ws_diag.is_some() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let t = self.tick.checked_add(1).ok_or_else(|| {
            self.world_stage_diag = ws_diag.take();
            "tick overflow"
        })?;
        self.last_step_deaths.clear();
        let geo_pending_commit = self.geo.has_pending_commit(t);
        let geo_live_before = self.geo.events.has_live_work(t);
        {
            let t_geo0 = if ws_diag.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let _span = tracing::trace_span!("planet").entered();
            if let Err(e) = self.geo.tick_split_l2(t, &mut self.ledger, |g| {
                let _l2 = tracing::trace_span!("l2_weather").entered();
                g.refresh_l2_now(t);
            }) {
                self.faulted = true;
                self.world_stage_diag = ws_diag;
                return Err(e);
            }
            self.ocean_chem.reconcile_with_ledger(&self.geo, t, &self.ledger);
            if let (Some(ref mut d), Some(tg)) = (&mut ws_diag, t_geo0) {
                d.pre_life_geo_ns += tg.elapsed().as_nanos() as u64;
            }
        }
        let t_after_geo = if ws_diag.is_some() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut ws_hashes_ns = 0u64;
        let mut ws_refresh_ns = 0u64;
        // Exponentially relax any user thermal probe offset back to ambient climate.
        let (env_geom_changed, need_land_weather) = {
            let _span = tracing::trace_span!("bookkeeping").entered();
            let mut thermal_changed = false;
            if t % 8 == 0 && self.local_thermal_offset_k.len() == CELLS {
                for v in &mut self.local_thermal_offset_k {
                    if *v != 0.0 {
                        thermal_changed = true;
                        *v *= 0.96;
                        if v.abs() < 1e-4 {
                            *v = 0.0;
                        }
                    }
                }
            }
            let geo_live_event = geo_live_before || self.geo.events.has_live_work(t);
            let l2_or_day_tick = (self.geo.weather_enabled && t % 64 == 0) || t % protocol::DAY == 0;
            if thermal_changed || geo_pending_commit || geo_live_event || l2_or_day_tick {
                self.env_full_tick = None;
            }
            let par_bits = self.geo.par(t).max(0.0).to_bits();
            let mu_bits = self
                .custom_physics
                .water_viscosity_pas
                .clamp(2.0e-4, 2.0e-2)
                .to_bits();
            let sea_bits = self.geo.sea_level_m(t).to_bits();
            let weather_enabled = self.geo.weather_enabled;
            let vent_scale_bits = self.geo.vent_flux_scale.to_bits();
            let t_star_bits = self.geo.t_star_k.to_bits();
            let solar_factor_bits = self.geo.solar_factor.to_bits();
            let t_hash0 = if ws_diag.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let rad_scale_bits = self.geo.radiation_scale.to_bits();
            let temps_match = self.env_snap_cache.geo_valid
                && temps_match_bits(&self.geo.temps, &self.env_snap_cache.temps_bits);
            let ice_match = self.env_snap_cache.geo_valid
                && self.env_snap_cache.ice_snap.as_slice() == self.geo.ice.as_slice();
            let cur_l2_key = self.geo.l2_content_key();
            let geom_ramping =
                !self.geo.is_geom_settled(t) || !self.geo.is_geom_settled(t.saturating_sub(1));
            let geo_diverged = self.geo.elev_rev() != self.env_full_elev_rev
                || self.geo.env_rev() != self.env_full_env_rev
                || (weather_enabled && cur_l2_key != self.env_full_l2_key)
                || weather_enabled != self.env_full_weather_enabled
                || vent_scale_bits != self.env_full_vent_scale_bits
                || t_star_bits != self.env_full_t_star_bits
                || solar_factor_bits != self.env_full_solar_factor_bits
                || rad_scale_bits != self.env_full_rad_scale_bits
                || (!geo_live_event && par_bits != self.env_full_par_bits)
                || (!geo_live_event
                    && !geo_pending_commit
                    && !geom_ramping
                    && sea_bits != self.env_full_sea_bits)
                || mu_bits != self.env_full_mu_bits
                || self.geo.seed != self.env_full_seed
                || self.geo.geo_accel != self.env_full_geo_accel
                || !temps_match
                || !ice_match;
            let cur_chem_rev = self.ocean_chem.rev();
            let chem_diverged =
                cur_chem_rev == 0 || self.env_full_chem_rev != Some(cur_chem_rev);
            let chem_ext = self.ocean_chem.has_external_mut();
            let cur_ledger_env = ledger_env_snapshot(&self.ledger);
            let field_changed = !self.env_snap_cache.field_valid
                || self.env_snap_cache.field_surface.as_slice()
                    != surface_slice(&self.field.amounts);
            if let Some(th) = t_hash0 {
                ws_hashes_ns = th.elapsed().as_nanos() as u64;
            }
            let prev_patho_env_valid = self.patho_env_valid;
            let patho_air_o2_changed = self.env_patho_air_o2 != Some(cur_ledger_env[0]);
            if patho_air_o2_changed {
                self.patho_env_valid = false;
            }
            let ledger_env_changed = self.env_full_ledger_env != Some(cur_ledger_env);
            let settled_common = self.env_buf.len() == CELLS
                && prev_patho_env_valid
                && self.patho_env_buf.len() == CELLS
                && self.ocean_chem.is_initialized()
                && !chem_ext
                && !geo_live_event
                && !geo_pending_commit
                && !geom_ramping
                && self.geo.elev_rev() == self.env_full_elev_rev
                && self.geo.env_rev() == self.env_full_env_rev
                && (!weather_enabled || (cur_l2_key.is_some() && cur_l2_key == self.env_full_l2_key))
                && sea_bits == self.env_full_sea_bits
                && par_bits == self.env_full_par_bits
                && mu_bits == self.env_full_mu_bits
                && weather_enabled == self.env_full_weather_enabled
                && vent_scale_bits == self.env_full_vent_scale_bits
                && t_star_bits == self.env_full_t_star_bits
                && solar_factor_bits == self.env_full_solar_factor_bits
                && rad_scale_bits == self.env_full_rad_scale_bits
                && self.geo.seed == self.env_full_seed
                && self.geo.geo_accel == self.env_full_geo_accel
                && temps_match
                && ice_match;
            let chem_only_ok = settled_common
                && t > 0
                && t % 8 == 1
                && t % 64 != 0
                && t % protocol::DAY != 0
                && self.geo.is_geom_settled(t - 1)
                && self.env_full_tick == Some(t - 1);
            let chem_only_t8_ok = settled_common
                && !thermal_changed
                && !chem_diverged
                && !ledger_env_changed
                && !field_changed
                && t > 0
                && t % 8 == 0
                && t % 64 != 0
                && t % protocol::DAY != 0
                && self.env_full_tick.is_some_and(|prev_full| {
                    t / 64 == prev_full / 64
                        && t / protocol::DAY == prev_full / protocol::DAY
                        && self.geo.is_geom_settled(prev_full)
                })
                && self.geo.is_geom_settled(t - 1);
            if chem_only_ok {
                let _bk_ref = tracing::trace_span!("bk_refresh_env").entered();
                let t_ref0 = if ws_diag.is_some() {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                self.refresh_env_chem_only_with_hash(t, true, None);
                if let Some(tr) = t_ref0 {
                    ws_refresh_ns = tr.elapsed().as_nanos() as u64;
                }
                (false, false)
            } else if chem_only_t8_ok {
                let _bk_ref = tracing::trace_span!("bk_refresh_env").entered();
                let t_ref0 = if ws_diag.is_some() {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                self.refresh_env_chem_only_with_hash(t, false, None);
                if let Some(tr) = t_ref0 {
                    ws_refresh_ns = tr.elapsed().as_nanos() as u64;
                }
                self.env_full_tick = Some(t);
                (false, true)
            } else {
                let patho_invalidated = !self.patho_env_valid || self.patho_env_buf.len() != CELLS;
                let refreshed = self.env_buf.len() != CELLS
                    || patho_invalidated
                    || t % 8 == 1
                    || t % 8 == 0
                    || geo_live_event
                    || geo_diverged
                    || geom_ramping
                    || chem_diverged
                    || chem_ext
                    || ledger_env_changed
                    || field_changed;
                if refreshed {
                    if geo_diverged
                        || thermal_changed
                        || geom_ramping
                        || chem_ext
                        || geo_live_event
                        || patho_air_o2_changed
                    {
                        self.patho_env_valid = false;
                    }
                    let _bk_ref = tracing::trace_span!("bk_refresh_env").entered();
                    let t_ref0 = if ws_diag.is_some() {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    self.refresh_env_with_hash(t, None);
                    if let Some(tr) = t_ref0 {
                        ws_refresh_ns = tr.elapsed().as_nanos() as u64;
                    }
                }
                (
                    refreshed,
                    t % 8 == 0
                        || geo_diverged
                        || thermal_changed
                        || patho_invalidated
                        || geom_ramping
                        || chem_diverged
                        || chem_ext,
                )
            }
        };
        {
            let _span = tracing::trace_span!("organisms").entered();
            if need_land_weather {
                let _bk = tracing::trace_span!("bookkeeping").entered();
            }
            let life_env_unchanged = !env_geom_changed && !self.life_env_dirty;
            if let (Some(ref mut d), Some(ta)) = (&mut ws_diag, t_after_geo) {
                let pre_tot = ta.elapsed().as_nanos() as u64;
                d.pre_life_hashes_ns += ws_hashes_ns;
                d.pre_life_refresh_env_ns += ws_refresh_ns;
                d.pre_life_other_ns += pre_tot.saturating_sub(ws_hashes_ns + ws_refresh_ns);
            }
            let t_life0 = if ws_diag.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let geo_ref = &self.geo;
            let thermal_off_ref = &self.local_thermal_offset_k;
            self.life.tick_with_env_hint_and_land_weather(
                t,
                &mut self.ledger,
                &self.env_buf,
                life_env_unchanged,
                |cell| geo_land_weather_params(geo_ref, thermal_off_ref, t, cell),
            );
            if let (Some(ref mut d), Some(tl)) = (&mut ws_diag, t_life0) {
                d.life_tick_ns += tl.elapsed().as_nanos() as u64;
            }
            self.life_env_dirty = false;
            if t % 8 == 0 {
                let _l1 = tracing::trace_span!("l1_flux").entered();
                let t_bio0 = if ws_diag.is_some() {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if let Err(e) = self.ocean_chem.try_apply_bio_deltas(&self.life.cell_chem_deltas) {
                    self.faulted = true;
                    self.world_stage_diag = ws_diag;
                    return Err(e);
                }
                if let (Some(ref mut d), Some(tb)) = (&mut ws_diag, t_bio0) {
                    d.post_ocean_bio_ns += tb.elapsed().as_nanos() as u64;
                }
            }
            {
                let _bk = tracing::trace_span!("bookkeeping").entered();
                let t_dth0 = if ws_diag.is_some() {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if let Err(e) = self.process_new_deaths() {
                    self.faulted = true;
                    self.world_stage_diag = ws_diag;
                    return Err(e);
                }
                if let (Some(ref mut d), Some(td)) = (&mut ws_diag, t_dth0) {
                    d.post_deaths_ns += td.elapsed().as_nanos() as u64;
                }
            }
            if t % 8 == 0 {
                let _exc = tracing::trace_span!("patho_excise").entered();
                let t_exc0 = if ws_diag.is_some() {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if let Err(e) = self.register_newborns_and_excise(t) {
                    self.faulted = true;
                    self.world_stage_diag = ws_diag;
                    return Err(e);
                }
                if let (Some(ref mut d), Some(te)) = (&mut ws_diag, t_exc0) {
                    d.post_patho_excise_ns += te.elapsed().as_nanos() as u64;
                }
            }
        }
        if t % 8 == 0 {
            let _span = tracing::trace_span!("l1_flux").entered();
            let t_fld0 = if ws_diag.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            self.field.step();
            if let (Some(ref mut d), Some(tf)) = (&mut ws_diag, t_fld0) {
                d.post_l1_field_ns += tf.elapsed().as_nanos() as u64;
            }
            {
                let _fvm = tracing::trace_span!("l1_ocean_fvm").entered();
                let t_fvm0 = if ws_diag.is_some() {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                self.ocean_chem.step_fvm(&self.geo, t);
                if let (Some(ref mut d), Some(tv)) = (&mut ws_diag, t_fvm0) {
                    d.post_l1_ocean_fvm_ns += tv.elapsed().as_nanos() as u64;
                }
            }
        }
        if t % self.effective_patho_host_cadence() == 0 {
            let _span = tracing::trace_span!("patho_hosts").entered();
            let t_ph0 = if ws_diag.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if let Err(e) = self.step_patho_hosts(t) {
                self.faulted = true;
                self.world_stage_diag = ws_diag;
                return Err(e);
            }
            if let (Some(ref mut d), Some(tp)) = (&mut ws_diag, t_ph0) {
                d.post_patho_hosts_ns += tp.elapsed().as_nanos() as u64;
            }
        }
        if t % PATHO_FIELD_CADENCE_TICKS == 0 {
            let _span = tracing::trace_span!("patho_field").entered();
            let t_pf0 = if ws_diag.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if let Err(e) = self.step_patho_field(t, PATHO_FIELD_DIFFUSIVITY) {
                self.faulted = true;
                self.world_stage_diag = ws_diag;
                return Err(e);
            }
            if let (Some(ref mut d), Some(tpf)) = (&mut ws_diag, t_pf0) {
                d.post_patho_field_ns += tpf.elapsed().as_nanos() as u64;
            }
        }
        if t % 1024 == 0 {
            let t_wth0 = if ws_diag.is_some() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            self.update_biotic_weathering_root_index();
            if let (Some(ref mut d), Some(tw)) = (&mut ws_diag, t_wth0) {
                d.post_weathering_ns += tw.elapsed().as_nanos() as u64;
            }
        }
        if let (Some(ref mut d), Some(ts)) = (&mut ws_diag, t_step0) {
            d.ticks += 1;
            d.total_step_ns += ts.elapsed().as_nanos() as u64;
        }
        self.world_stage_diag = ws_diag;
        self.tick = t;
        Ok(())
    }

    /// Biotic weathering feedback: terrestrial & sessile anchored biomass drives root weathering index.
    /// Invoked every 1,024 ticks (`t % 1024 == 0`) in `World::step()` under `"planet_weathering"`.
    pub fn update_biotic_weathering_root_index(&mut self) -> f64 {
        let _span = tracing::trace_span!("planet_weathering").entered();
        let flora_bio: i64 = self.life.sessile_flora.iter().map(|f| f.biomass).sum();
        let land_bio: i64 = self
            .life
            .organisms
            .iter()
            .filter(|o| o.land.is_some() || o.body_water_umol > 0)
            .map(|o| o.biomass)
            .sum();
        let root_idx = ((flora_bio + land_bio) as f64 / 50_000.0).clamp(0.0, 2.0);
        self.geo.set_vegetation_root_index(root_idx);
        root_idx
    }

    pub fn refresh_land_weather(&mut self, t: u64) {
        if let Some(cell) = self.life.terrestrial_cell() {
            self.refresh_land_weather_at(t, cell);
        }
    }

    fn refresh_land_weather_at(&mut self, t: u64, cell: usize) {
        if let Some((rain, runoff, area, temp_k)) =
            geo_land_weather_params(&self.geo, &self.local_thermal_offset_k, t, cell)
        {
            self.life
                .set_terrestrial_weather(rain, runoff, area, temp_k);
        }
    }

    /// Live-only viral infection prevalence (joins `patho.hosts` against live `life.organisms`
    /// and reports dormant `DormantSpore` carriage separately without inflating the live denominator).
    pub fn live_viral_prevalence(&self) -> ViralPrevalenceSnapshot {
        let live_population = self.life.organisms.len();
        let live_infected = self
            .patho
            .count_infected_among(self.life.organisms.iter().map(|o| o.id));
        let dormant_infected = self
            .patho
            .count_infected_among(self.life.spores.iter().map(|sp| sp.id));
        let live_prevalence = if live_population == 0 {
            0.0
        } else {
            (live_infected as f64 / live_population as f64).clamp(0.0, 1.0)
        };
        ViralPrevalenceSnapshot {
            live_infected,
            dormant_infected,
            live_population,
            live_prevalence,
        }
    }

    pub fn advance(&mut self, end: u64) -> Result<(), &'static str> {
        if end < self.tick {
            return Err("cannot rewind in place");
        }
        while self.tick < end {
            self.step()?
        }
        self.audit()
    }

    pub fn audit(&self) -> Result<(), &'static str> {
        if self.faulted {
            return Err("world halted after prior failed step");
        }
        self.frame.validate()?;
        self.clocks.validate()?;
        self.custom_physics.validate()?;
        if self.local_thermal_offset_k.iter().any(|v| !v.is_finite()) {
            return Err("non-finite local thermal offset");
        }
        if self.ledger.totals() != self.initial {
            return Err("atomic drift");
        }
        let ice_ledger = i128::from(self.ledger.amount(Pool::Ice, Species::Water));
        if self.geo.ice.iter().any(|&v| v < 0)
            || self.geo.ice.iter().map(|&v| i128::from(v)).sum::<i128>() != ice_ledger
        {
            return Err("band ice partition");
        }
        let cell_ice = self.geo.cell_ice();
        if cell_ice.len() != CELLS || self.geo.ice.len() != sim_geo::mesh::BANDS {
            return Err("cell ice partition");
        }
        let m_grid = mesh();
        let mut band_cell_sums = [0i128; sim_geo::mesh::BANDS];
        let mut cell_ice_sum = 0i128;
        for c in 0..CELLS {
            let v = cell_ice[c];
            let b = m_grid.band[c];
            if v < 0 || b >= sim_geo::mesh::BANDS {
                return Err("cell ice partition");
            }
            let vi = i128::from(v);
            band_cell_sums[b] += vi;
            cell_ice_sum += vi;
        }
        if cell_ice_sum != ice_ledger
            || (0..sim_geo::mesh::BANDS).any(|b| band_cell_sums[b] != i128::from(self.geo.ice[b]))
        {
            return Err("cell ice partition");
        }
        for pool in [
            Pool::Air,
            Pool::Ocean,
            Pool::Fresh,
            Pool::Ice,
            Pool::Soil,
            Pool::Sediment,
            Pool::Crust,
            Pool::Mantle,
            Pool::Living,
            Pool::Detritus,
            Pool::Props,
            Pool::Particles,
            Pool::Space,
        ] {
            for sp in protocol::chemistry::ALL {
                if self.ledger.amount(pool, sp) < 0 {
                    return Err("negative ledger stock");
                }
            }
        }
        if self.field.amounts.len() != CELLS * flux::STRATA
            || self.field.amounts.iter().any(|&v| v < 0)
            || self.field.mass() != i128::from(self.ledger.amount(Pool::Soil, Species::Np))
        {
            return Err("spatial nutrient partition");
        }
        self.ocean_chem.audit(&self.ledger)?;
        for sp in protocol::chemistry::ALL {
            match sp {
                Species::Organic => {
                    if self.life.organic_total_i128()
                        != i128::from(self.ledger.amount(Pool::Living, sp))
                    {
                        return Err("living organic partition");
                    }
                }
                Species::Water => {
                    if self.life.water_total_i128()
                        != i128::from(self.ledger.amount(Pool::Living, sp))
                    {
                        return Err("living water partition");
                    }
                }
                _ => {
                    if self.ledger.amount(Pool::Living, sp) != 0 {
                        return Err("living unexpected species");
                    }
                }
            }
        }
        self.life.audit_carbon_provenance()?;
        if !self.life.pending_deaths.is_empty() || self.processed_deaths != self.life.deaths {
            return Err("unprocessed pending deaths");
        }
        for sp in protocol::chemistry::ALL {
            if sp != Species::Organic && self.ledger.amount(Pool::Detritus, sp) != 0 {
                return Err("detritus unexpected species");
            }
        }
        if self.life.cell_detritus().len() != CELLS
            || self.life.cell_pom().len() != CELLS
            || self.life.cell_labile().len() != CELLS
            || self.life.cell_labile_patches().len() != CELLS
            || self.life.cell_detritus().iter().any(|&v| v < 0)
            || self.life.cell_pom().iter().any(|&v| v < 0)
            || self.life.cell_labile().iter().any(|&v| v < 0)
            || (0..CELLS).any(|c| {
                self.life.cell_labile_patches()[c]
                    .iter()
                    .any(|&v| v < 0 || v > PATCH_CAP)
                    || self.life.cell_labile_patches()[c].iter().sum::<i64>()
                        != self.life.cell_labile()[c]
            })
            || (0..CELLS).any(|c| self.life.cell_pom()[c] > self.life.cell_detritus()[c])
            || (0..CELLS).any(|c| {
                self.life.cell_labile()[c] > self.life.cell_detritus()[c] - self.life.cell_pom()[c]
            })
            || self
                .life
                .cell_detritus()
                .iter()
                .map(|&v| i128::from(v))
                .sum::<i128>()
                != i128::from(self.ledger.amount(Pool::Detritus, Species::Organic))
        {
            return Err("spatial detritus partition");
        }
        let mut agg_pom = vec![0i128; CELLS];
        let mut agg_ids = Vec::with_capacity(self.life.aggregates.len());
        for agg in &self.life.aggregates {
            if agg.cell >= CELLS || agg.mass_umol <= 0 {
                return Err("spatial pom aggregate invariant");
            }
            if agg.id != 0 {
                agg_ids.push(agg.id);
            }
            agg_pom[agg.cell] += i128::from(agg.mass_umol);
        }
        agg_ids.sort_unstable();
        if agg_ids.windows(2).any(|w| w[0] == w[1]) {
            return Err("duplicate pom aggregate id");
        }
        if (0..CELLS).any(|c| agg_pom[c] != i128::from(self.life.cell_pom()[c])) {
            return Err("spatial pom partition");
        }
        let mut props_org = 0i128;
        let mut props_cal = 0i128;
        let mut props_cao = 0i128;
        for p in &self.life.props.props {
            if p.amount_umol < 0 {
                return Err("prop negative amount");
            }
            match p.species {
                Species::Organic => props_org += i128::from(p.amount_umol),
                Species::Calcite => props_cal += i128::from(p.amount_umol),
                Species::Cao => props_cao += i128::from(p.amount_umol),
                _ => return Err("prop invalid species"),
            }
        }
        for sp in protocol::chemistry::ALL {
            let expected = match sp {
                Species::Organic => props_org,
                Species::Calcite => props_cal,
                Species::Cao => props_cao,
                _ => 0,
            };
            if expected != i128::from(self.ledger.amount(Pool::Props, sp)) {
                return Err("props partition mismatch");
            }
        }
        for sp in protocol::chemistry::ALL {
            if sp != Species::Organic && self.ledger.amount(Pool::Particles, sp) != 0 {
                return Err("particles unexpected species");
            }
        }
        if self.patho.field.num_cells() != CELLS {
            return Err("particle field length mismatch");
        }
        self.patho.audit(&self.ledger)?;
        for o in &self.life.organisms {
            if !o.sessile_anchored && o.modal_sway.is_some() {
                return Err("unanchored organism carries modal_sway");
            }
            if u64::from(o.senescence_rem()) >= sim_life::SENESCENCE_ATP_NORM_UJ {
                return Err("organism senescence remainder out of range");
            }
            if o.senescence_load_ppm() > sim_life::SENESCENCE_D_MAX {
                return Err("organism senescence load exceeds D_MAX");
            }
            if o.last_senescence_tick() > self.tick {
                return Err("organism last_senescence_tick exceeds world tick");
            }
        }
        for sp in &self.life.spores {
            if u64::from(sp.senescence_rem) >= sim_life::SENESCENCE_ATP_NORM_UJ {
                return Err("spore senescence remainder out of range");
            }
            if sp.senescence_load_ppm > sim_life::SENESCENCE_D_MAX {
                return Err("spore senescence load exceeds D_MAX");
            }
            if sp.last_senescence_tick > self.tick {
                return Err("spore last_senescence_tick exceeds world tick");
            }
        }
        let (dup_owners, orphan_hosts) = self.host_ownership_anomalies();
        if dup_owners > 0 {
            return Err("duplicate live or dormant host owner id");
        }
        if orphan_hosts > 0 {
            return Err("orphan infected or particle-bearing patho host");
        }
        let check_rem_slice = |v: &[u32]| -> bool {
            (v.is_empty() || v.len() == CELLS) && v.iter().all(|&x| x < 10_000)
        };
        if !check_rem_slice(&self.life.cell_mobilize_rem) {
            return Err("cell mobilize rem invalid");
        }
        if !check_rem_slice(&self.life.cell_remin_surf_rem) {
            return Err("cell remin surf rem invalid");
        }
        if !check_rem_slice(&self.life.cell_remin_buried_rem) {
            return Err("cell remin buried rem invalid");
        }
        if !self.life.use_swept_contact_predation {
            if !self.life.pending_pred_contacts.is_empty() {
                return Err("pending pred contacts present while swept predation disabled");
            }
        } else if self.tick % 8 == 0 {
            if !self.life.pending_pred_contacts.is_empty() {
                return Err("pending pred contacts non-empty at ecology boundary");
            }
        } else {
            let win_start = sim_life::Life::swept_window_start_tick(self.tick);
            let mut prev_attacker: Option<u64> = None;
            for pc in &self.life.pending_pred_contacts {
                if prev_attacker.is_some_and(|p| p >= pc.attacker_id) {
                    return Err("pending pred contacts unsorted or duplicate attacker");
                }
                prev_attacker = Some(pc.attacker_id);
                if usize::from(pc.attacker_node) >= sim_life::development::MAX_NODES
                    || usize::from(pc.prey_node) >= sim_life::development::MAX_NODES
                {
                    return Err("pending pred contact invalid node index");
                }
                if pc.contact_tick < win_start || pc.contact_tick > self.tick {
                    return Err("pending pred contact outside current window");
                }
                if !pc.s_tick.is_finite() || !(0.0..=1.0).contains(&pc.s_tick) {
                    return Err("pending pred contact invalid s_tick");
                }
                if pc.attacker_id == 0 || pc.prey_id == 0 || pc.attacker_id == pc.prey_id {
                    return Err("pending pred contact invalid participant id");
                }
                if usize::try_from(pc.contact_cell).ok().is_none_or(|c| c >= CELLS) {
                    return Err("pending pred contact invalid cell");
                }
                if !pc.ra.is_finite() || pc.ra <= 0.0 || !pc.rb.is_finite() || pc.rb <= 0.0 {
                    return Err("pending pred contact invalid radii");
                }
                if !pc.pa0.iter().chain(&pc.pa1).chain(&pc.pb0).chain(&pc.pb1).all(|v| v.is_finite()) {
                    return Err("pending pred contact non-finite coordinates");
                }
                if !pc.ta0.is_finite()
                    || !pc.ta1.is_finite()
                    || pc.ta0 < 0.0
                    || pc.ta0 > pc.ta1
                    || pc.ta1 > 1.0
                    || !pc.tb0.is_finite()
                    || !pc.tb1.is_finite()
                    || pc.tb0 < 0.0
                    || pc.tb0 > pc.tb1
                    || pc.tb1 > 1.0
                {
                    return Err("pending pred contact invalid time sub-interval");
                }
                let t_lo = pc.ta0.max(pc.tb0);
                let t_hi = pc.ta1.min(pc.tb1);
                if t_lo > t_hi {
                    return Err("pending pred contact disjoint time intervals");
                }
                if pc.s_tick < t_lo || pc.s_tick > t_hi {
                    return Err("pending pred contact s_tick outside overlap");
                }
                if (pc.ta0 == pc.ta1 && pc.pa0 != pc.pa1)
                    || (pc.tb0 == pc.tb1 && pc.pb0 != pc.pb1)
                {
                    return Err("pending pred contact zero-duration leg displacement");
                }
                if !pc.v_close_ms.is_finite()
                    || pc.v_close_ms < 0.0
                    || !pc.min_sep_at_contact_m.is_finite()
                    || !pc.norm_sep_at_contact.is_finite()
                {
                    return Err("pending pred contact non-finite kinematics");
                }
                let Some((exp_s, exp_vc, exp_sep)) =
                    sim_life::Life::recompute_pending_pred_contact(pc)
                else {
                    return Err("pending pred contact non-touching geometry");
                };
                if !exp_s.is_finite()
                    || !exp_vc.is_finite()
                    || !exp_sep.is_finite()
                    || exp_sep > 1e-9
                {
                    return Err("pending pred contact non-touching geometry");
                }
                if (pc.s_tick - exp_s).abs() > 1e-9 {
                    return Err("pending pred contact s_tick mismatch");
                }
                if (pc.v_close_ms - exp_vc).abs() > 1e-6 * (1.0 + exp_vc.abs()) {
                    return Err("pending pred contact v_close_ms mismatch");
                }
                if pc.min_sep_at_contact_m > 1e-9
                    || (pc.min_sep_at_contact_m - exp_sep).abs() > 1e-9
                {
                    return Err("pending pred contact sep mismatch");
                }
                let exp_norm = exp_sep / (pc.ra + pc.rb).max(1e-12);
                if !exp_norm.is_finite()
                    || (pc.norm_sep_at_contact - exp_norm).abs()
                        > 1e-6 * (1.0 + exp_norm.abs())
                {
                    return Err("pending pred contact norm_sep mismatch");
                }
                if !pc.bite_cmd.is_finite() || pc.bite_cmd <= 0.02 {
                    return Err("pending pred contact invalid bite_cmd");
                }
            }
        }
        if !self.life.renewal_means().iter().all(sim_life::RenewalMean::is_valid) {
            return Err("lasting velocity of the water renewal law invalid");
        }
        if !self.life.enable_f2_same_layer_par {
            if !self.life.scratch_canopy_f2_dtau.is_empty() {
                return Err("f2 canopy dtau present while f2 disabled");
            }
        } else {
            let mut prev_cb: Option<(u16, u8)> = None;
            for &(c, b, dtau, q_dtau) in &self.life.scratch_canopy_f2_dtau {
                if usize::from(c) >= CELLS || usize::from(b) >= sim_life::N_LIGHT_BINS {
                    return Err("f2 canopy dtau index out of bounds");
                }
                if prev_cb.is_some_and(|p| p >= (c, b)) {
                    return Err("f2 canopy dtau unsorted or duplicate entry");
                }
                prev_cb = Some((c, b));
                if !dtau.is_finite()
                    || dtau < 0.0
                    || q_dtau.iter().any(|&v| !v.is_finite() || v < 0.0)
                {
                    return Err("f2 canopy dtau invalid value");
                }
            }
        }
        Ok(())
    }

    pub fn hash(&self) -> Result<String, &'static str> {
        let b = bincode::serialize(self).map_err(|_| "state serialization")?;
        Ok(blake3::hash(&b).to_hex().to_string())
    }

    /// Computes exact `(duplicate_host_owners, orphan_infected_hosts)` without mutating state.
    pub fn host_ownership_anomalies(&self) -> (usize, usize) {
        let mut live_ids = BTreeSet::new();
        let mut dup_owners = 0usize;
        for o in &self.life.organisms {
            if !live_ids.insert(o.id) {
                dup_owners += 1;
            }
        }
        let mut spore_ids = BTreeSet::new();
        for sp in &self.life.spores {
            if live_ids.contains(&sp.id) || !spore_ids.insert(sp.id) {
                dup_owners += 1;
            }
        }
        let mut orphan_hosts = 0usize;
        for (&hid, hs) in &self.patho.hosts {
            let has_active_or_mass = hs.infections.iter().any(|s| s.is_some())
                || hs.intracellular_mass_i128() > 0
                || hs.microbiome_mass_i128() > 0;
            if has_active_or_mass && !live_ids.contains(&hid) && !spore_ids.contains(&hid) {
                orphan_hosts += 1;
            }
        }
        (dup_owners, orphan_hosts)
    }

    /// Explicit full partition + host-ownership + `World::audit()` snapshot for verification reports.
    pub fn conservation_audit(&self) -> WorldConservationAudit {
        let (duplicate_host_owners, orphan_infected_hosts) = self.host_ownership_anomalies();
        let living_organic_delta_umol =
            self.life.organic_total_i128() - i128::from(self.ledger.amount(Pool::Living, Species::Organic));
        let living_water_delta_umol =
            self.life.water_total_i128() - i128::from(self.ledger.amount(Pool::Living, Species::Water));
        let particle_partition_delta_umol = self.patho.particle_total_i128()
            - i128::from(self.ledger.amount(Pool::Particles, Species::Organic));
        let (world_audit_ok, world_audit_err) = match self.audit() {
            Ok(()) => (true, None),
            Err(e) => (false, Some(e.to_string())),
        };
        WorldConservationAudit {
            world_audit_ok,
            world_audit_err,
            living_water_delta_umol,
            living_organic_delta_umol,
            particle_partition_delta_umol,
            orphan_infected_hosts,
            duplicate_host_owners,
        }
    }

    /// Read-only view of the active 2,562-cell environmental buffer populated by `step()`.
    #[inline]
    pub fn env_buf(&self) -> &[EnvCell] {
        &self.env_buf
    }

    /// Disjoint 7-category resident-strain carrier breakdown across live hosts, dormant spores, and field particles.
    pub fn viral_carrier_breakdown(&self) -> ViralCarrierBreakdown {
        let mut live_ids: BTreeSet<u64> = BTreeSet::new();
        let mut duplicate_host_owners = 0usize;
        for o in &self.life.organisms {
            if !live_ids.insert(o.id) {
                duplicate_host_owners += 1;
            }
        }
        let mut spore_ids: BTreeSet<u64> = BTreeSet::new();
        for sp in &self.life.spores {
            if live_ids.contains(&sp.id) || !spore_ids.insert(sp.id) {
                duplicate_host_owners += 1;
            }
        }
        let mut live_strain_carriers: BTreeMap<u32, usize> = BTreeMap::new();
        let mut dormant_strain_carriers: BTreeMap<u32, usize> = BTreeMap::new();
        let mut dormant_strain_mass: BTreeMap<u32, i64> = BTreeMap::new();
        let mut live_hosts_infected = 0usize;
        let mut infected_dormant_spores = 0usize;
        let mut dormant_infection_slots = 0usize;
        let mut orphan_infected_hosts = 0usize;

        for (&hid, hs) in &self.patho.hosts {
            let is_live = live_ids.contains(&hid);
            let is_dormant = !is_live && spore_ids.contains(&hid);
            if !is_live && !is_dormant {
                if hs.infections.iter().any(|s| s.is_some())
                    || hs.intracellular_mass_i128() > 0
                    || hs.microbiome_mass_i128() > 0
                {
                    orphan_infected_hosts += 1;
                }
                continue;
            }
            let mut host_slots = 0usize;
            let mut seen_strains = [0u32; sim_patho::MAX_HOST_INFECTIONS];
            let mut seen_len = 0usize;
            for inf in hs.infections.iter().flatten() {
                if inf.strain_id == 0 {
                    continue;
                }
                host_slots += 1;
                if is_dormant {
                    let e = dormant_strain_mass.entry(inf.strain_id).or_insert(0);
                    *e = e.saturating_add(inf.load_umol.max(0));
                }
                if !seen_strains[..seen_len].contains(&inf.strain_id) {
                    if seen_len < seen_strains.len() {
                        seen_strains[seen_len] = inf.strain_id;
                        seen_len += 1;
                    }
                    if is_live {
                        *live_strain_carriers.entry(inf.strain_id).or_insert(0) += 1;
                    } else {
                        *dormant_strain_carriers.entry(inf.strain_id).or_insert(0) += 1;
                    }
                }
            }
            if host_slots > 0 {
                if is_live {
                    live_hosts_infected += 1;
                } else {
                    infected_dormant_spores += 1;
                    dormant_infection_slots += host_slots;
                }
            }
        }

        let mut out = ViralCarrierBreakdown {
            live_hosts_infected,
            infected_dormant_spores,
            dormant_infection_slots,
            orphan_infected_hosts,
            duplicate_host_owners,
            ..ViralCarrierBreakdown::default()
        };
        for (&sid, s) in self.patho.arena.strains() {
            let live_cnt = live_strain_carriers.get(&sid).copied().unwrap_or(0);
            let dorm_cnt = dormant_strain_carriers.get(&sid).copied().unwrap_or(0);
            let has_live = live_cnt > 0;
            let has_dormant = dorm_cnt > 0;
            let has_field = s.field_mass > 0;
            match (has_live, has_dormant, has_field) {
                (true, false, false) => out.live_host_only += 1,
                (false, true, false) => {
                    out.dormant_spore_only += 1;
                    if dorm_cnt == 1 {
                        out.dormant_only_single_carrier_strains += 1;
                    }
                    out.dormant_only_particle_mass_umol = out
                        .dormant_only_particle_mass_umol
                        .saturating_add(dormant_strain_mass.get(&sid).copied().unwrap_or(0));
                }
                (false, false, true) => out.field_only += 1,
                (true, true, false) => out.live_and_dormant += 1,
                (true, false, true) => out.live_and_field += 1,
                (false, true, true) => out.dormant_and_field += 1,
                (true, true, true) => out.all_three += 1,
                (false, false, false) => continue,
            }
            out.extant_strains += 1;
        }
        out
    }

    /// Backward-compatible GNS2 v1 scalar telemetry frame samples.
    pub fn samples(&self, ch: Channel, start: usize, count: usize) -> Vec<Sample> {
        let limit = count.min(256);
        match ch {
            Channel::Orbital | Channel::Geology | Channel::Weather => (start
                ..start.saturating_add(limit).min(self.geo.cell_count()))
                .filter_map(|i| {
                    self.geo.site(i, self.tick).map(|s| Sample {
                        id: i as u32,
                        value: match ch {
                            Channel::Orbital => s.temperature_k,
                            Channel::Geology => s.elevation_m,
                            _ => s.precipitation_umol_day as f64,
                        },
                    })
                })
                .collect(),
            Channel::Macro | Channel::Acoustic | Channel::Predictive => self
                .life
                .samples(ch)
                .into_iter()
                .skip(start)
                .take(limit)
                .collect(),
            Channel::Microscopy => self
                .life
                .organisms
                .iter()
                .skip(start)
                .take(limit)
                .filter_map(|o| {
                    let load = self
                        .patho
                        .hosts
                        .get(&o.id)
                        .map_or(0, |h| h.intracellular_mass());
                    u32::try_from(o.id).ok().map(|id| Sample {
                        id,
                        value: if load > 0 {
                            load as f64
                        } else {
                            o.biomass as f64
                        },
                    })
                })
                .collect(),
        }
    }

    /// Encode a backward-compatible `GNS2` scalar frame.
    pub fn gns2_frame(&self, ch: Channel, world_id: u32, start: usize, count: usize) -> Frame {
        Frame {
            channel: ch,
            world: world_id,
            tick: self.tick,
            samples: self.samples(ch, start, count),
        }
    }

    /// Build a Phase-B-ready `GNS3` v2 structured binary packet for any of the 7 channels.
    #[allow(clippy::too_many_arguments)]
    pub fn packet(
        &self,
        ch: Channel,
        world_id: u32,
        start: usize,
        count: usize,
        organism_id: Option<u64>,
        probe_a: u64,
        probe_b: u64,
        include_meta: bool,
    ) -> Packet {
        let tick = self.tick;
        match ch {
            Channel::Orbital => {
                let mut bio_cell = vec![0.0f64; CELLS];
                for o in &self.life.organisms {
                    bio_cell[o.cell % CELLS] += o.biomass as f64;
                }
                for f in &self.life.sessile_flora {
                    bio_cell[usize::from(f.cell) % CELLS] += f.biomass as f64;
                }
                let cells = self.geo.orbital_cells(
                    start,
                    count.min(MAX_CELLS),
                    &bio_cell,
                );
                let day_phase = ((tick % protocol::DAY) as f64 / protocol::DAY as f64)
                    * std::f64::consts::TAU;
                let obliq = self.geo.orbital_obliquity_rad();
                let year_phase = ((tick % protocol::YEAR) as f64 / protocol::YEAR as f64)
                    * std::f64::consts::TAU;
                let decl = obliq * libm::sin(year_phase);
                let cd = libm::cos(decl);
                let subsolar = [
                    (cd * libm::cos(day_phase)) as f32,
                    (cd * libm::sin(day_phase)) as f32,
                    libm::sin(decl) as f32,
                ];
                let co2 = self.ledger.amount(Pool::Air, Species::Co2).max(1) as f64;
                let ch4 = self.ledger.amount(Pool::Air, Species::Ch4).max(0) as f64;
                Packet {
                    world: world_id,
                    tick,
                    body: PacketBody::Orbital(OrbitalPacket {
                        sea_level_m: self.geo.sea_level_m(tick) as f32,
                        t_star_k: self.geo.t_star_k as f32,
                        luminosity: self.geo.solar_factor as f32,
                        subsolar,
                        tau_dust: self.geo.dust_tau(tick) as f32,
                        tau_so2: self.geo.events.sulfate(tick) as f32,
                        ch4_co2_ratio: (ch4 / co2) as f32,
                        frame: include_meta.then_some(self.frame),
                        clocks: include_meta.then_some(self.clocks),
                        cells,
                    }),
                }
            }
            Channel::Macro => self.life.macro_packet(world_id, tick, start, count),
            Channel::Geology => Packet {
                world: world_id,
                tick,
                body: PacketBody::Geology(self.geo.geology_packet(
                    world_id,
                    tick,
                    start,
                    count.min(MAX_CELLS),
                )),
            },
            Channel::Weather => Packet {
                world: world_id,
                tick,
                body: PacketBody::Weather(self.geo.weather_packet(
                    world_id,
                    tick,
                    start,
                    count.min(MAX_CELLS),
                )),
            },
            Channel::Microscopy => {
                let target = organism_id
                    .and_then(|id| self.life.organisms.iter().find(|o| o.id == id))
                    .or_else(|| {
                        // Prefer an actively infected host when no explicit host_id is specified.
                        self.life
                            .organisms
                            .iter()
                            .find(|o| self.patho.hosts.get(&o.id).is_some_and(|h| h.is_infected()))
                    })
                    .or_else(|| self.life.organisms.first());

                let body = if let Some(org) = target {
                    let n_nodes = org.nodes.min(org.graph.nodes.len()).max(1);
                    let samples: Vec<HostNodeSample> = org
                        .graph
                        .nodes
                        .iter()
                        .take(n_nodes)
                        .map(|gn| HostNodeSample {
                            pos_local: [gn.rest[0] as f32, gn.rest[1] as f32, gn.rest[2] as f32],
                            radius_m: gn.radius_m as f32,
                            tissue_density: (0.5 + 0.5 * (org.biomass as f64 / 48.0).clamp(0.1, 2.0))
                                as f32,
                        })
                        .collect();
                    self.patho.build_microscopy_packet(
                        org.id,
                        org.genome.self_tag,
                        &samples,
                        probe_a,
                        probe_b,
                    )
                } else {
                    MicroscopyPacket {
                        host_id: 0,
                        probe_a,
                        probe_b,
                        self_tag: 0,
                        memory_slots: [0; 8],
                        voxels: Vec::new(),
                    }
                };
                Packet {
                    world: world_id,
                    tick,
                    body: PacketBody::Microscopy(body),
                }
            }
            Channel::Acoustic => {
                let id = organism_id
                    .or_else(|| self.life.organisms.first().map(|o| o.id))
                    .unwrap_or(0);
                self.life.acoustic_packet(world_id, tick, id).unwrap_or(Packet {
                    world: world_id,
                    tick,
                    body: PacketBody::Acoustic(protocol::wire::AcousticPacket {
                        organism_id: id,
                        sound_lr: [[0.0; 8]; 2],
                        bearing_rad: 0.0,
                        ild: 0.0,
                        itd: 0.0,
                        electro: [0.0; 3],
                        magnetic: [0.0; 3],
                        emitters: Vec::new(),
                    }),
                })
            }
            Channel::Predictive => {
                let id = organism_id
                    .or_else(|| self.life.organisms.first().map(|o| o.id))
                    .unwrap_or(0);
                self.life.predictive_packet(world_id, tick, id).unwrap_or(Packet {
                    world: world_id,
                    tick,
                    body: PacketBody::Predictive(protocol::wire::PredictivePacket {
                        organism_id: id,
                        efference_err: 0.0,
                        exafference_err: 0.0,
                        mod_da: 0.0,
                        mod_ne: 0.0,
                        weight_delta_norm: 0.0,
                        eye_hexels: [0.0; 16],
                        s_t: Vec::new(),
                        s_hat_t: Vec::new(),
                        e_t: Vec::new(),
                    }),
                })
            }
        }
    }
}

/// Backfills `holdfast_bond_area_m2` / `holdfast_legacy_retention` for wet `sessile_anchored`
/// organisms loaded from pre-v8 checkpoints without mutating cached world buffers or counters.
pub fn backfill_legacy_holdfasts(w: &mut World) -> (usize, usize) {
    let mut backfilled_area = 0usize;
    let mut retained_legacy = 0usize;
    let sea = w.geo.sea_level_m(w.tick);
    for o in &mut w.life.organisms {
        if o.sessile_anchored && o.holdfast_bond_area_m2 <= 0.0 && o.land.is_none() {
            let c = o.cell % CELLS;
            let elev = w.geo.elevation_m(c, w.tick);
            if elev.is_finite() && sea.is_finite() && elev < sea {
                let mut env_c = sim_life::EnvCell::default();
                env_c.elevation_m = elev;
                env_c.sea_level_m = sea;
                env_c.current_uv = w.geo.ocean_current_uv(c);
                if let Some(a_b) = sim_life::holdfast_hertz_formation_area_m2(o, &env_c) {
                    o.holdfast_bond_area_m2 = a_b;
                    o.holdfast_legacy_retention = false;
                    backfilled_area += 1;
                } else {
                    o.holdfast_legacy_retention = true;
                    retained_legacy += 1;
                }
            }
        }
    }
    (backfilled_area, retained_legacy)
}

/// Binary-compatible bincode layout for format v3 checkpoints prior to Step 1r-D4.
pub mod legacy_v3 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV3 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v3::LifeV3,
        pub patho: sim_patho::legacy_v4::PathoWorldV4,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
    }

    impl WorldV3 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v3::LifeV3::from_life(&w.life),
                patho: sim_patho::legacy_v4::PathoWorldV4::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, p_notes) = self.patho.into_patho_with_provenance();
            notes.extend(p_notes);
            let mut world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: false,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            let (bf, ret) = crate::backfill_legacy_holdfasts(&mut world);
            if bf > 0 || ret > 0 {
                notes.push(format!(
                    "upgraded GNSC v3 checkpoint: backfilled {bf} wet holdfast plaque(s), retained {ret} legacy anchor(s)"
                ));
            }
            world.life.align_legacy_senescence_tick(self.tick);
            (world, notes)
        }
    }
}

/// Binary-compatible bincode layout for format v4 checkpoints prior to Step 1r-D5
/// (`HostPathoState.clearance_salvage_rem` and `PathoWorld.excision_enabled`),
/// without any v3 `autotrophic_stock` clamping.
pub mod legacy_v4 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV4 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v5::LifeV5,
        pub patho: sim_patho::legacy_v4::PathoWorldV4,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
    }

    impl WorldV4 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v5::LifeV5::from_life(&w.life),
                patho: sim_patho::legacy_v4::PathoWorldV4::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, p_notes) = self.patho.into_patho_with_provenance();
            notes.extend(p_notes);
            let mut world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: false,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            let (bf, ret) = crate::backfill_legacy_holdfasts(&mut world);
            if bf > 0 || ret > 0 {
                notes.push(format!(
                    "upgraded GNSC v4 checkpoint: backfilled {bf} wet holdfast plaque(s), retained {ret} legacy anchor(s)"
                ));
            }
            world.life.align_legacy_senescence_tick(self.tick);
            (world, notes)
        }
    }
}

/// Binary-compatible bincode layout for format v5 checkpoints prior to M3C-2a
/// (`Mechanics` without selective `cosserat` state).
pub mod legacy_v5 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV5 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        #[serde(default)]
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        #[serde(default)]
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v5::LifeV5,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        #[serde(default)]
        pub local_thermal_offset_k: Vec<f64>,
    }

    impl WorldV5 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v5::LifeV5::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, patho_notes) = self.patho.into_patho_with_provenance();
            notes.extend(patho_notes);
            let mut world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: false,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            let (bf, ret) = crate::backfill_legacy_holdfasts(&mut world);
            if bf > 0 || ret > 0 {
                notes.push(format!(
                    "upgraded GNSC v5 checkpoint: backfilled {bf} wet holdfast plaque(s), retained {ret} legacy anchor(s)"
                ));
            }
            world.life.align_legacy_senescence_tick(self.tick);
            (world, notes)
        }
    }
}

/// Binary-compatible bincode layout for format v6 checkpoints prior to M3C-2c
/// (`World` without the serialized `faulted` latch field and prior to v8 `Organism` holdfast fields).
pub mod legacy_v6 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV6 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v7::LifeV7,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
    }

    impl WorldV6 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v7::LifeV7::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, l_notes) = self.life.into_life_with_provenance();
            let (patho, p_notes) = self.patho.into_patho_with_provenance();
            let mut world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: false,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            let mut notes = vec![
                "upgraded GNSC v6 checkpoint: initialized faulted latch to false".to_string(),
            ];
            notes.extend(l_notes);
            notes.extend(p_notes);
            let (bf, ret) = crate::backfill_legacy_holdfasts(&mut world);
            if bf > 0 || ret > 0 {
                notes.push(format!(
                    "upgraded GNSC v6 checkpoint: backfilled {bf} wet holdfast plaque(s), retained {ret} legacy anchor(s)"
                ));
            }
            world.life.align_legacy_senescence_tick(self.tick);
            (world, notes)
        }
    }
}

/// Binary-compatible bincode layout for format v7 checkpoints prior to Step 1p3-C2
/// (`Organism` without `holdfast_bond_area_m2` and `holdfast_legacy_retention`).
pub mod legacy_v7 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV7 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v7::LifeV7,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
        pub faulted: bool,
    }

    impl WorldV7 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v7::LifeV7::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
                faulted: w.faulted,
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, patho_notes) = self.patho.into_patho_with_provenance();
            notes.extend(patho_notes);
            let mut world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: self.faulted,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            let (bf, ret) = crate::backfill_legacy_holdfasts(&mut world);
            notes.push(format!(
                "upgraded GNSC v7 checkpoint: backfilled {bf} wet holdfast plaque(s), retained {ret} legacy anchor(s)"
            ));
            world.life.align_legacy_senescence_tick(self.tick);
            (world, notes)
        }
    }
}

/// Binary-compatible bincode layout for format v8 checkpoints prior to P2 4-quadrant canopy bins.
pub mod legacy_v8 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV8 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v8::LifeV8,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
        pub faulted: bool,
    }

    impl WorldV8 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v8::LifeV8::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
                faulted: w.faulted,
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, patho_notes) = self.patho.into_patho_with_provenance();
            notes.extend(patho_notes);
            let mut world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: self.faulted,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            world.life.align_legacy_senescence_tick(self.tick);
            notes.push(
                "upgraded GNSC v8 snapshot to v9: initialized 4-quadrant canopy optical bins from column bins".to_string(),
            );
            (world, notes)
        }
    }
}

/// Binary-compatible bincode layout for format v9 checkpoints prior to GNSC v10 persisted optical/physics flags.
pub mod legacy_v9 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV9 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v9::LifeV9,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
        pub faulted: bool,
    }

    impl WorldV9 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v9::LifeV9::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
                faulted: w.faulted,
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, patho_notes) = self.patho.into_patho_with_provenance();
            notes.extend(patho_notes);
            let mut world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: self.faulted,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            world.life.align_legacy_senescence_tick(self.tick);
            notes.push(
                "upgraded GNSC v9 snapshot to v10: initialized persisted optical/predation/birth mode flags to false".to_string(),
            );
            (world, notes)
        }
    }
}

pub mod legacy_v11 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV11 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v11::LifeV11,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
        pub faulted: bool,
    }

    impl WorldV11 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v11::LifeV11::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
                faulted: w.faulted,
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, patho_notes) = self.patho.into_patho_with_provenance();
            notes.extend(patho_notes);
            let world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: self.faulted,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            notes.push(
                "upgraded GNSC v11 snapshot to v12: initialized unified feeding kernel and energetic germination flags to false".to_string(),
            );
            (world, notes)
        }
    }
}

pub mod legacy_v12 {
    use super::*;

#[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV12 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v12::LifeV12,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
        pub faulted: bool,
    }

    impl WorldV12 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v12::LifeV12::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
                faulted: w.faulted,
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, patho_notes) = self.patho.into_patho_with_provenance();
            notes.extend(patho_notes);
            let world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: self.faulted,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
                world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            notes.push(
                "upgraded GNSC v12 snapshot to v13: initialized prepaid stroke escrow flag and balances to false/0.0".to_string(),
            );
            (world, notes)
        }
    }
}

pub mod legacy_v13 {
    use super::*;

    #[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV13 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v13::LifeV13,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
        pub faulted: bool,
    }

    impl WorldV13 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v13::LifeV13::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
                faulted: w.faulted,
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, patho_notes) = self.patho.into_patho_with_provenance();
            notes.extend(patho_notes);
            let world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: self.faulted,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
                world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            notes.push(
                "upgraded GNSC v13 snapshot to v14: initialized R2 pure-physics/reporting flags to false".to_string(),
            );
            (world, notes)
        }
    }
}

pub mod legacy_v14 {
    use super::*;

    #[derive(Clone, Serialize, Deserialize)]
    pub struct WorldV14 {
        pub tick: u64,
        pub seed: u64,
        pub frame: SimilarityFrame,
        pub clocks: TimeScales,
        pub custom_physics: CustomPhysics,
        pub ledger: Ledger,
        pub initial: [i128; 8],
        pub field: flux::Field,
        pub ocean_chem: ocean_chem::OceanChem,
        pub geo: Geo,
        pub life: sim_life::legacy_v14::LifeV14,
        pub patho: sim_patho::legacy_v14::PathoWorldV14,
        pub processed_deaths: u64,
        pub last_registered_host_id: u64,
        pub local_thermal_offset_k: Vec<f64>,
        pub faulted: bool,
    }

    impl WorldV14 {
        pub fn from_world(w: &World) -> Self {
            Self {
                tick: w.tick,
                seed: w.seed,
                frame: w.frame,
                clocks: w.clocks,
                custom_physics: w.custom_physics,
                ledger: w.ledger.clone(),
                initial: w.initial,
                field: w.field.clone(),
                ocean_chem: w.ocean_chem.clone(),
                geo: w.geo.clone(),
                life: sim_life::legacy_v14::LifeV14::from_life(&w.life),
                patho: sim_patho::legacy_v14::PathoWorldV14::from_patho(&w.patho),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
                faulted: w.faulted,
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, mut notes) = self.life.into_life_with_provenance();
            let (patho, patho_notes) = self.patho.into_patho_with_provenance();
            notes.extend(patho_notes);
            let world = World {
                tick: self.tick,
                seed: self.seed,
                frame: self.frame,
                clocks: self.clocks,
                custom_physics: self.custom_physics,
                ledger: self.ledger,
                initial: self.initial,
                field: self.field,
                ocean_chem: self.ocean_chem,
                geo: self.geo,
                life,
                patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                env_full_tick: None,
                env_full_chem_rev: None,
                env_full_ledger_env: None,
                env_full_field_hash: None,
                env_patho_air_o2: None,
                env_full_elev_rev: 0,
                env_full_env_rev: 0,
                env_full_t_star_bits: 0,
                env_full_solar_factor_bits: 0,
                env_full_rad_scale_bits: 0,
                env_full_seed: 0,
                env_full_geo_accel: 0,
                env_snap_cache: EnvSnapCache::default(),
                env_full_l2_key: None,
                env_full_sea_bits: 0,
                env_full_par_bits: 0,
                env_full_mu_bits: 0,
                env_full_weather_enabled: false,
                env_full_vent_scale_bits: 0,
                env_chem_only_hits: 0,
                env_full_hits: 0,
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                life_env_dirty: false,
                par_depth_cache: Vec::new(),
                faulted: self.faulted,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
                world_stage_diag: None,
                patho_geom_cache_key: None,
                patho_geom_cache: Vec::new(),
                scratch_patho_host_chunks: Vec::new(),
                scratch_patho_term_sen: Vec::new(),
                scratch_patho_slow: Vec::new(),
                scratch_patho_uv_indices: Vec::new(),
                scratch_patho_clean_log: Vec::new(),
            };
            (world, notes)
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorldConservationAudit {
    pub world_audit_ok: bool,
    pub world_audit_err: Option<String>,
    pub living_water_delta_umol: i128,
    pub living_organic_delta_umol: i128,
    pub particle_partition_delta_umol: i128,
    pub orphan_infected_hosts: usize,
    pub duplicate_host_owners: usize,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ViralCarrierBreakdown {
    pub extant_strains: usize,
    pub live_host_only: usize,
    pub dormant_spore_only: usize,
    pub field_only: usize,
    pub live_and_dormant: usize,
    pub live_and_field: usize,
    pub dormant_and_field: usize,
    pub all_three: usize,
    pub live_hosts_infected: usize,
    pub infected_dormant_spores: usize,
    pub dormant_infection_slots: usize,
    pub dormant_only_single_carrier_strains: usize,
    pub dormant_only_particle_mass_umol: i64,
    pub orphan_infected_hosts: usize,
    pub duplicate_host_owners: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_life::{FERMENTATION_YIELD_UJ, RESPIRATORY_YIELD_UJ};

    fn run_in_isolated_tracing_process(exact_test_name: &str, body: impl FnOnce()) {
        const ENV_KEY: &str = "GENESIS_SIM_WORLD_ISOLATED_TRACING_TEST";
        if std::env::var_os(ENV_KEY).as_deref() == Some(std::ffi::OsStr::new(exact_test_name)) {
            body();
            return;
        }
        let exe = std::env::current_exe().expect("locate sim-world test binary");
        let output = std::process::Command::new(exe)
            .arg("--exact")
            .arg(exact_test_name)
            .arg("--test-threads=1")
            .arg("--nocapture")
            .env(ENV_KEY, exact_test_name)
            .output()
            .expect("spawn isolated tracing test subprocess");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "isolated tracing test `{exact_test_name}` failed ({:?}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
            output.status
        );
        assert!(
            stdout.contains("1 passed; 0 failed"),
            "isolated tracing test `{exact_test_name}` did not run exactly 1 test:\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
        );
    }

    #[test]
    fn world_conservation_and_patho_integration() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        assert_eq!(w.patho.particle_total(), 0);
        assert_eq!(w.patho.arena.active_count(), 0);
        assert!(w.geo.ocean_omega(&w.ledger) > 2.0);

        w.advance(2_000).unwrap();
        assert!(w.life.births > 0);
        w.audit().unwrap();

        let seeded = w.seed_viral_strains(2).unwrap();
        assert!(!seeded.is_empty());
        assert!(w.patho.particle_total() > 0);
        w.audit().unwrap();

        w.advance(4_000).unwrap();
        w.audit().unwrap();
        let m = w.life.metrics();
        assert_eq!(
            m.respired as i128 * RESPIRATORY_YIELD_UJ as i128
                + m.fermented as i128 * FERMENTATION_YIELD_UJ as i128,
            m.spent_uj + m.stored_atp_uj,
            "ATP energy conservation broke across coupled patho/life step"
        );
    }

    #[test]
    fn gns3_all_seven_channels_roundtrip() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.advance(256).unwrap();
        let seeded = w.seed_viral_strains(1).unwrap();
        assert_eq!(seeded.len(), 1);
        let key = w.patho.arena.get(seeded[0]).unwrap().key;
        for ch in [
            Channel::Orbital,
            Channel::Macro,
            Channel::Geology,
            Channel::Weather,
            Channel::Microscopy,
            Channel::Acoustic,
            Channel::Predictive,
        ] {
            let pkt = w.packet(ch, 0, 0, 32, None, key, !key, true);
            let enc = pkt.encode().unwrap();
            let dec = Packet::decode(&enc).unwrap();
            assert_eq!(dec, pkt, "GNS3 roundtrip failed for {ch:?}");
        }
    }

    #[test]
    fn physical_probe_conserves_atoms_and_custom_laws_validate() {
        let mut w = World::new(42).unwrap();
        w.advance(64).unwrap();
        let init = w.ledger.totals();
        w.apply_physical_probe(10, PhysicalProbeKind::NutrientPulse, 1.0)
            .unwrap();
        w.apply_physical_probe(10, PhysicalProbeKind::AcousticPulse, 1.0)
            .unwrap();
        w.apply_physical_probe(10, PhysicalProbeKind::ThermalPulse, 1.5)
            .unwrap();
        assert_eq!(w.ledger.totals(), init);
        w.audit().unwrap();

        // Invalid custom clocks must be rejected.
        let mut bad_clocks = TimeScales::default();
        bad_clocks.nutrient_accel = 2;
        assert!(World::new_custom(7, SimilarityFrame::default(), bad_clocks, None).is_err());
    }

    #[test]
    fn checkpoint_save_restore_resume_is_bit_exact() {
        let mut live = World::new(CANONICAL_SEED).unwrap();
        live.advance(1024).unwrap();
        let bytes = bincode::serialize(&live).unwrap();
        let mut restored: World = bincode::deserialize(&bytes).unwrap();
        live.advance(1280).unwrap();
        restored.advance(1280).unwrap();
        assert_eq!(
            live.hash().unwrap(),
            restored.hash().unwrap(),
            "bincode save/restore diverged after resume (unserialized mechanics/brain cache leak!)"
        );

        let sw = sim_life::development::anguilliform_swimmer_fixture();
        let mut g_c = sim_life::development::develop(&sw, 1.0, 0.0);
        let n_c = 6.min(g_c.nodes.len());
        g_c.nodes.truncate(n_c);
        g_c.edges.retain(|&[u, v]| usize::from(u) < n_c && usize::from(v) < n_c);
        g_c.webs.retain(|&[a, b, c]| usize::from(a) < n_c && usize::from(b) < n_c && usize::from(c) < n_c);
        let mut m_c = sim_life::mechanics::Mechanics::from_graph(&g_c, [0.0; 3]);
        m_c.translate([0.0, 0.0, 0.01]);
        let _ = m_c.eval_hinge0_conservative_force_with_spin(&g_c, 0.3);
        m_c.set_cosserat_edge_roll(&g_c, 0, 0.42);
        assert!(m_c.cosserat.is_some());
        let mb = bincode::serialize(&m_c).unwrap();
        let m_dec: sim_life::mechanics::Mechanics = bincode::deserialize(&mb).unwrap();
        assert_eq!(m_dec.cosserat, m_c.cosserat);
    }

    #[test]
    fn checkpoint_restore_with_nonzero_canopy_tau_is_bit_exact_mid_cycle() {
        let mut live = World::new(CANONICAL_SEED).unwrap();
        // Advance to an evolved mid-cycle tick (`tick % 8 == 1`, nonzero canopy tau) before checkpointing.
        live.advance(4001).unwrap();
        assert!(live.life.organisms.len() >= 100);
        let bytes = bincode::serialize(&live).unwrap();
        let mut restored: World = bincode::deserialize(&bytes).unwrap();
        // Verify exact bit equality BOTH on the immediate next tick (`4002`) and past the next ecology tick (`4016`).
        live.advance(4002).unwrap();
        restored.advance(4002).unwrap();
        assert_eq!(
            live.hash().unwrap(),
            restored.hash().unwrap(),
            "mid-cycle save/restore diverged on immediate next tick (unpersisted canopy tau leak!)"
        );
        live.advance(4016).unwrap();
        restored.advance(4016).unwrap();
        assert_eq!(live.hash().unwrap(), restored.hash().unwrap());

        // Astra v18 #1 & #7: Format-5 tick-boundary bincode save/restore preserves aggregate ID determinism
        // without changing serialized layout, AND expanded-hydro `total_buoyancy_n` is invariant across bincode roundtrip.
        let mut w_seg = World::new(CANONICAL_SEED).unwrap();
        let c_wet = sim_life::sphere::sphere().default_shelf_cells[0];
        let mut env_seg = sim_life::sphere::default_env_cells(0.0, 291.0);
        env_seg[c_wet].elevation_m = 0.0;
        env_seg[c_wet].sea_level_m = 2.0;
        env_seg[c_wet].is_vent = false;
        env_seg[c_wet].current_uv = [0.0, 0.0];
        let org_bio: i64 = w_seg.life.organisms.iter().map(|o| o.biomass).sum();
        if org_bio > 0 {
            w_seg
                .ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, org_bio)
                .unwrap();
        }
        w_seg.life.organisms.clear();
        w_seg.life.spores.clear();
        w_seg.life.aggregates.clear();
        w_seg.life.pending_pelagic_claims.clear();
        w_seg.life.cell_pom_mut().fill(0);
        w_seg.life.cell_pom_mut()[c_wet] = 1536;
        let cur_det = w_seg.life.cell_detritus()[c_wet];
        w_seg.life.cell_detritus_mut()[c_wet] = cur_det.max(1536);
        w_seg.life.aggregates.push(sim_life::SinkingAggregate {
            id: 50,
            cell: c_wet,
            pos: [0.0, 0.0, 0.0245],
            mass_umol: 1536,
            radius_m: 0.024,
            density_kg_m3: 1050.0,
        });
        w_seg.life.next_agg_id = 51;
        w_seg.life.tick_with_env(1, &mut w_seg.ledger, &env_seg);
        assert!(w_seg.life.aggregates.is_empty());
        w_seg.life.pending_pelagic_claims.push(sim_life::PelagicClaim {
            org_id: 1,
            agg_id: 51,
            cell: c_wet,
            settled: true,
            settled_patch: 0,
            max_mass: 24,
            enc_supply: 1.0,
        });
        w_seg.life.next_agg_id = 51;
        let seg_bytes = bincode::serialize(&w_seg).unwrap();
        let mut seg_restored: World = bincode::deserialize(&seg_bytes).unwrap();
        w_seg.life.deposit_detritus_at(c_wet, [0.0, 0.0, 1.0], 24, 1050.0, &env_seg[c_wet]);
        seg_restored.life.deposit_detritus_at(c_wet, [0.0, 0.0, 1.0], 24, 1050.0, &env_seg[c_wet]);
        assert_eq!(w_seg.life.aggregates[0].id, 52);
        assert_eq!(seg_restored.life.aggregates[0].id, 52);

        // Astra v18 #7: Expanded hydro `total_buoyancy_n` matches bit-for-bit across Mechanics bincode roundtrip.
        let mut g_hk =
            sim_life::development::develop(&sim_life::development::basal(false), 1.0, 0.0);
        g_hk.nodes.truncate(1);
        g_hk.nodes[0].radius_m = 0.005;
        g_hk.nodes[0].rest = [0.0, 0.0, 0.0];
        g_hk.nodes[0].axis = [1.0, 0.0, 0.0];
        g_hk.nodes[0].level = 0;
        let mut n1 = g_hk.nodes[0].clone();
        n1.parent = Some(0);
        n1.rest = [0.015, 0.0, 0.0];
        n1.axis = [1.0, 0.0, 0.0];
        n1.level = 1;
        n1.radius_m = 0.005;
        n1.mineral = 0.0;
        n1.tissue = [0.0; sim_life::development::TISSUE_COUNT];
        n1.tissue[sim_life::development::tissue::HYDRO] = 1.0;
        g_hk.nodes.push(n1);
        g_hk.edges = vec![[0, 1]];
        g_hk.webs.clear();
        let mut m_hk = sim_life::mechanics::Mechanics::from_graph(&g_hk, [0.0, 0.0, 0.0]);
        m_hk.pos = vec![[0.0, 0.0, 0.0], [0.0132, 0.0, 0.0]];
        m_hk.radii = vec![0.005, 0.005];
        let env_hk = sim_life::mechanics::StepEnv {
            water: sim_life::mechanics::MediumProps::water(),
            air: sim_life::mechanics::MediumProps::air(0.6),
            sea_level_m: 1.0,
            ground_z_m: -1.0,
            ground_mu: 0.0,
            gravity_ms2: 9.81,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let _ = m_hk.step_3d_driven_cpg_bounds(&g_hk, &[0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0, 0.0, &env_hk);
        assert!(m_hk.radii[1] > 0.00533);
        let b_warm = m_hk.total_buoyancy_n(1025.0, 1.2, 1.0, 9.81);
        let hk_bytes = bincode::serialize(&m_hk).unwrap();
        let m_hk_restored: sim_life::mechanics::Mechanics = bincode::deserialize(&hk_bytes).unwrap();
        let b_restored = m_hk_restored.total_buoyancy_n(1025.0, 1.2, 1.0, 9.81);
        assert_eq!(b_warm.to_bits(), b_restored.to_bits());
    }

    #[test]
    fn modal_flora_bincode_roundtrip_is_bit_exact() {
        let fixtures = sim_life::development::eight_form_fixtures();
        let g = sim_life::development::develop(&fixtures[7].1, 1.0, 0.0);
        let full = sim_life::modal::ModalFlora::from_graph(10, 3, [0.1, -0.2, -1.5], &g, 5.0e4, 24);
        let clone = full.fast_clone_at(11, 3, [0.1, -0.2, -1.5], 24);
        let mut live_vec = vec![full, clone];
        let bytes = bincode::serialize(&live_vec).unwrap();
        let mut restored_vec: Vec<sim_life::modal::ModalFlora> = bincode::deserialize(&bytes).unwrap();
        assert_eq!(live_vec.len(), restored_vec.len());
        for _ in 0..8 {
            for f in &mut live_vec {
                f.step([0.05, -0.04, 0.0], sim_life::mechanics::DT);
            }
            for f in &mut restored_vec {
                f.step([0.05, -0.04, 0.0], sim_life::mechanics::DT);
            }
        }
        assert!(live_vec[0].q[0].abs() > 0.0);
        for (a, b) in live_vec.iter().zip(restored_vec.iter()) {
            for m in 0..sim_life::modal::MODES {
                assert_eq!(a.q[m].to_bits(), b.q[m].to_bits());
                assert_eq!(a.q_dot[m].to_bits(), b.q_dot[m].to_bits());
            }
        }
    }

    #[test]
    fn spatial_detritus_partition_matches_global_ledger_under_patho_and_regrowth() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.advance(200).unwrap();
        // Seed viral excision & extra host infection so field decay + clearance debris exercise `Detritus`.
        let seeded = w.seed_viral_strains(3).unwrap();
        assert!(!seeded.is_empty());
        let g0 = w.life.organisms[0].genome.clone();
        let g1 = w.life.organisms[w.life.organisms.len() - 1].genome.clone();
        let mut tested_assay = false;
        // Check exact `sum(cell_detritus) == Pool::Detritus` and full `World::audit()` across tick 64 sync and assay transfer.
        for _ in 0..72 {
            w.step().unwrap();
            let sum_local: i64 = w.life.cell_detritus().iter().sum();
            let global_det = w.ledger.amount(Pool::Detritus, Species::Organic);
            assert_eq!(
                sum_local, global_det,
                "tick {} detritus spatial partition diverged: local={} global={}",
                w.tick, sum_local, global_det
            );
            w.audit().unwrap();
            let sum_pom: i64 = w.life.cell_pom().iter().sum();
            let agg_sum: i64 = w.life.aggregates.iter().map(|a| a.mass_umol).sum();
            assert_eq!(sum_pom, agg_sum);
            assert!((0..CELLS).all(|c| w.life.cell_pom()[c] <= w.life.cell_detritus()[c]));
            assert!((0..CELLS).all(|c| {
                0 <= w.life.cell_labile()[c]
                    && w.life.cell_labile()[c] <= w.life.cell_detritus()[c] - w.life.cell_pom()[c]
            }));
            if w.tick == 220 && w.life.organisms.len() >= 1 {
                let target_cell = w.life.organisms[0].cell % CELLS;
                let bed_before_pulse: i64 = (0..CELLS).map(|c| w.life.bed_detritus(c)).sum();
                let env_c = w.env_buf.get(target_cell).copied().unwrap_or_default();
                if env_c.elevation_m + 1.0 < env_c.sea_level_m {
                    // Suspend living mass into pelagic `SinkingAggregate`: NutrientPulse must preserve exact POM vs bed partition.
                    let m = w.life.organisms.iter_mut().find(|o| o.land.is_none() && o.biomass >= 16).map(|o| {
                        let old_bio = o.biomass;
                        let d = 8.min(o.biomass - 8);
                        o.biomass -= d;
                        o.debit_autotrophic_on_external_loss(old_bio, d);
                        d
                    }).unwrap_or(0);
                    if m > 0 {
                        w.ledger.transfer(Pool::Living, Pool::Detritus, Species::Organic, m).unwrap();
                        w.life.deposit_detritus_at(target_cell, [0.1, 0.1, env_c.elevation_m + 0.8], m, 1045.0, &env_c);
                        w.apply_physical_probe(target_cell, PhysicalProbeKind::NutrientPulse, 1.0).unwrap();
                        w.audit().unwrap();
                        let bed_after_pulse: i64 = (0..CELLS).map(|c| w.life.bed_detritus(c)).sum();
                        assert_eq!(bed_before_pulse, bed_after_pulse);
                        // Mid-descent bincode save/reload bit-identical trajectory check (`aggregates` + `cell_pom`).
                        let bytes = bincode::serialize(&w).unwrap();
                        let mut w_reload: World = bincode::deserialize(&bytes).unwrap();
                        w_reload.audit().unwrap();
                        let mut w_ref = w.clone();
                        for _ in 0..24 {
                            w_ref.step().unwrap();
                            w_reload.step().unwrap();
                        }
                        assert_eq!(w_ref.hash().unwrap(), w_reload.hash().unwrap());
                        assert_eq!(w_ref.life.aggregates, w_reload.life.aggregates);
                        assert_eq!(w_ref.life.cell_pom(), w_reload.life.cell_pom());
                    }
                }
            }
            if !tested_assay && global_det > 0 {
                w.introduce_assay_pair(&g0, &g1).unwrap();
                w.audit().unwrap();
                tested_assay = true;
            }
        }
        assert!(tested_assay, "expected positive Pool::Detritus during patho replay");
        w.audit().unwrap();

        // Deterministic Step 1l migration compatibility: zeroed `cell_labile` audits cleanly and
        // re-exposes buried organic stock across subsequent steps with 0 conservation drift.
        let mut migrated = w.clone();
        migrated.life.zero_cell_labile();
        migrated.audit().unwrap();
        for _ in 0..24 {
            migrated.step().unwrap();
            migrated.audit().unwrap();
        }

        // Fail-closed step semantics: if ocean_chem bio delta validation fails inside `World::step`,
        // `World` latches `faulted` so retries cannot double-apply tick mutations.
        let mut bad_w = World::new(78).unwrap();
        bad_w.advance(7).unwrap();
        let mut probe = bad_w.clone();
        probe.step().unwrap();
        let src_c = (0..CELLS)
            .find(|&c| probe.life.cell_chem_deltas[c] != [0; 4])
            .expect("active bio delta on tick 8");
        let alt_c = (0..CELLS).find(|&c| c != src_c).unwrap();
        let o2_before = bad_w.ocean_chem.o2()[src_c];
        bad_w.ocean_chem.o2_mut()[alt_c] += o2_before + 1_000_000_000;
        bad_w.ocean_chem.o2_mut()[src_c] = -1_000_000_000;
        assert!(bad_w.step().is_err());
        assert!(bad_w.faulted);
        assert!(bad_w.step().is_err());
        assert_eq!(bad_w.tick, 7);
    }

    #[test]
    fn checkpoint_restore_with_warm_cached_rot_matches_across_threads() {
        let mut live = World::new(CANONICAL_SEED).unwrap();
        live.advance(1024).unwrap();
        let founders = live
            .introduce_assay_pair(
                &sim_life::development::anguilliform_swimmer_fixture(),
                &sim_life::development::eight_form_fixtures()[0].1,
            )
            .unwrap();
        let founder_ids: Vec<u64> = founders.into_iter().flatten().collect();
        for o in &mut live.life.organisms {
            if founder_ids.contains(&o.id) {
                o.nodes = o.graph.nodes.len().min(6);
                o.expr.muscle = o.expr.muscle.max(0.35);
                o.sessile_anchored = false;
                o.action_vec[0] = 0.75;
            }
        }
        live.advance(1041).unwrap();
        let warm_swimmers = live
            .life
            .organisms
            .iter()
            .filter(|o| {
                o.land.is_none()
                    && !o.sessile_anchored
                    && o.nodes >= 2
                    && o.expr.muscle > 0.02
                    && o.mechanics.cached_rot.is_some()
            })
            .count();
        assert!(
            warm_swimmers >= 4,
            "expected >=4 motile swimmers at tick 1041 with warm cached_rot, got {warm_swimmers}"
        );
        let bytes = bincode::serialize(&live).unwrap();
        let mut restored_1t: World = bincode::deserialize(&bytes).unwrap();
        let mut restored_4t: World = bincode::deserialize(&bytes).unwrap();
        let mut restored_16t: World = bincode::deserialize(&bytes).unwrap();
        live.advance(1073).unwrap();
        let h_live = live.hash().unwrap();

        for (nt, w) in [
            (1usize, &mut restored_1t),
            (4usize, &mut restored_4t),
            (16usize, &mut restored_16t),
        ] {
            let pool = sim_life::rayon::ThreadPoolBuilder::new()
                .num_threads(nt)
                .stack_size(8 * 1024 * 1024)
                .build()
                .unwrap();
            pool.install(|| w.advance(1073).unwrap());
            assert_eq!(h_live, w.hash().unwrap(), "thread count {nt} diverged after restore");
        }
    }

    #[test]
    fn checkpoint_restore_and_24edge_patch_audit_exact_across_threads() {
        let mut live = World::new(CANONICAL_SEED).unwrap();
        live.advance(120).unwrap();
        assert!(live.audit().is_ok());

        let sea = live.geo.sea_level_m(live.tick);
        let c_shelf = (0..CELLS)
            .filter(|&c| live.geo.site(c, live.tick).unwrap().elevation_m < sea - 0.5)
            .max_by_key(|&c| live.life.bed_detritus(c))
            .expect("wet shelf cell");
        let cur_bd = live.life.bed_detritus(c_shelf);
        if cur_bd < PATCH_CAP {
            let mut rem = PATCH_CAP - cur_bd;
            let mut moved = 0i64;
            for o in &mut live.life.organisms {
                if rem <= 0 {
                    break;
                }
                let avail = (o.biomass - (o.nodes as i64 * 2 + 4)).max(0);
                let take = avail.min(rem);
                if take > 0 {
                    let old_bio = o.biomass;
                    o.biomass -= take;
                    o.debit_autotrophic_on_external_loss(old_bio, take);
                    rem -= take;
                    moved += take;
                }
            }
            if moved > 0 {
                live.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, moved)
                    .unwrap();
                live.life.deposit_bed_detritus(c_shelf, moved);
            }
        }
        assert!(live.life.bed_detritus(c_shelf) >= PATCH_CAP);
        live.life.zero_cell_labile_at(c_shelf);
        live.life.set_patch_labile_at(c_shelf, 0, PATCH_CAP);
        assert!(live.audit().is_ok());

        // Verify World::audit rejects per-patch ceiling violations cleanly.
        let mut bad = live.clone();
        bad.life.cell_labile_patches_mut()[c_shelf][0] = PATCH_CAP + 1;
        bad.life.cell_labile_mut()[c_shelf] = PATCH_CAP + 1;
        assert!(bad.audit().is_err());

        let bytes = bincode::serialize(&live).unwrap();
        let mut r1: World = bincode::deserialize(&bytes).unwrap();
        let mut r4: World = bincode::deserialize(&bytes).unwrap();
        let mut r16: World = bincode::deserialize(&bytes).unwrap();
        live.advance(136).unwrap(); // crosses tick = 128 24-edge lateral diffusion event
        assert!(live.audit().is_ok());
        assert!(live.life.cell_labile_patches()[c_shelf][1] >= 1);
        assert!(live.life.cell_labile_patches()[c_shelf][4] >= 1);
        let h_live = live.hash().unwrap();
        for (nt, w) in [(1usize, &mut r1), (4usize, &mut r4), (16usize, &mut r16)] {
            let pool = sim_life::rayon::ThreadPoolBuilder::new()
                .num_threads(nt)
                .stack_size(8 * 1024 * 1024)
                .build()
                .unwrap();
            pool.install(|| w.advance(136).unwrap());
            assert_eq!(h_live, w.hash().unwrap(), "thread count {nt} diverged across tick 128");
        }
    }

    #[test]
    fn multicellular_5node_host_respects_structural_biomass_floor_under_viral_load() {
        let mut live = World::new(CANONICAL_SEED).unwrap();
        live.advance(16).unwrap();
        let sea = live.geo.sea_level_m(live.tick);
        let c_shelf = (0..CELLS)
            .filter(|&c| live.geo.site(c, live.tick).unwrap().elevation_m < sea - 0.5)
            .max_by_key(|&c| live.life.bed_detritus(c))
            .expect("wet shelf cell");
        if live.life.bed_detritus(c_shelf) < 48 {
            let need = 48 - live.life.bed_detritus(c_shelf);
            let mut moved = 0i64;
            for o in &mut live.life.organisms {
                let avail = (o.biomass - 16).max(0);
                let take = avail.min(need - moved);
                if take > 0 {
                    let old_bio = o.biomass;
                    o.biomass -= take;
                    o.debit_autotrophic_on_external_loss(old_bio, take);
                    moved += take;
                }
                if moved >= need {
                    break;
                }
            }
            live.ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, moved)
                .unwrap();
            live.life.deposit_bed_detritus(c_shelf, moved);
        }

        let mut g5 = sim_life::development::anguilliform_swimmer_fixture();
        g5.loci.retain(|l| l.innovation < 2);
        g5.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 1800, -4500];
        g5.loci[1].weights[4] = -6000;
        let elev = live.geo.elevation_m(c_shelf, live.tick);

        // Phase 1: non-rupture viral hijacking stops cleanly at S + 2 == 12 without false AtpStarvation.
        let mut w_hijack = live.clone();
        let fid1 = w_hijack
            .life
            .inject_detrital_founder(
                &mut w_hijack.ledger,
                w_hijack.tick,
                c_shelf,
                [0.0, 0.0, elev + 0.02],
                g5.clone(),
                5,
                20,
            )
            .unwrap();
        w_hijack.last_registered_host_id = fid1;
        if let Some(o) = w_hijack.life.organisms.iter_mut().find(|o| o.id == fid1) {
            o.atp_uj = 2_000_000;
            o.brain.w_reflex = [[0.0; sim_life::brain::N_AFF]; sim_life::brain::N_ACT];
            o.brain.w_act = [[0.0; sim_life::brain::N_LAT]; sim_life::brain::N_ACT];
        }
        if let Some(o) = w_hijack.life.organisms.iter_mut().find(|o| o.id == fid1) {
            let excess = o.biomass - 16;
            if excess > 0 {
                let old_bio = o.biomass;
                o.biomass -= excess;
                o.debit_autotrophic_on_external_loss(old_bio, excess);
                w_hijack
                    .ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, excess)
                    .unwrap();
                w_hijack.life.deposit_bed_detritus(c_shelf, excess);
            }
        }
        w_hijack.patho.set_immune_enabled(false);
        let mut s_nonburst =
            sim_patho::MobileStrain::new_excised(0, 0, !g5.surface_tags[0], 0, [None, None]);
        s_nonburst.hijack_rate = 0.90;
        s_nonburst.burst_threshold = 400;
        s_nonburst.latency_prob = 0.0;
        let sid1 = w_hijack.patho.arena.insert_custom(s_nonburst).unwrap();
        w_hijack
            .patho
            .inoculate_host(fid1, sid1, 16, false, Pool::Detritus, &mut w_hijack.ledger)
            .unwrap();
        assert!(w_hijack.life.bed_detritus(c_shelf) >= 16);
        w_hijack.life.debit_bed_detritus(c_shelf, 16);
        w_hijack.life.set_cell_labile_at(c_shelf, 0);
        assert_eq!(w_hijack.audit(), Ok(()));
        // Advance up to 320 ticks across `step_patho_hosts` cadences so hijacking drains down to
        // `S + 2 == 12`, then advance one more full host cadence at the floor confirming no drop below 12.
        let mut min_bio1 = i64::MAX;
        let mut floor_hit_step: Option<usize> = None;
        for step_idx in 0..320usize {
            if let Some(o) = w_hijack.life.organisms.iter_mut().find(|o| o.id == fid1) {
                o.atp_uj = o.atp_uj.max(2_000_000);
            }
            w_hijack.step().unwrap();
            let host = w_hijack
                .life
                .organisms
                .iter()
                .find(|o| o.id == fid1)
                .expect("5-node host should stay alive above S+2=12 floor");
            assert_eq!(host.structural_biomass(), 10);
            assert!(
                host.biomass >= 12,
                "non-rupture hijacking dropped 5-node host below S+2=12: {}",
                host.biomass
            );
            min_bio1 = min_bio1.min(host.biomass);
            if host.biomass == 12 && floor_hit_step.is_none() {
                floor_hit_step = Some(step_idx);
            }
            if let Some(hit) = floor_hit_step {
                if step_idx >= hit + (PATHO_HOST_CADENCE_TICKS as usize) {
                    break;
                }
            }
        }
        assert_eq!(min_bio1, 12, "expected hijacking to reach S+2=12 floor and stop");
        assert!(w_hijack.patho.total_bursts == 0);
        assert_eq!(w_hijack.audit(), Ok(()));

        // Phase 2: viral burst rupture dropping 12 -> 7 (<= 10) yields DeathCause::ViralLysis (never AtpStarvation).
        let mut w_burst = live;
        let fid2 = w_burst
            .life
            .inject_detrital_founder(
                &mut w_burst.ledger,
                w_burst.tick,
                c_shelf,
                [0.0, 0.0, elev + 0.02],
                g5.clone(),
                5,
                20,
            )
            .unwrap();
        w_burst.last_registered_host_id = fid2;
        let excess = if let Some(o) = w_burst.life.organisms.iter_mut().find(|o| o.id == fid2) {
            let excess = o.biomass - 12;
            let old_bio = o.biomass;
            o.biomass -= excess;
            o.debit_autotrophic_on_external_loss(old_bio, excess);
            o.atp_uj = 2_000_000;
            o.brain.w_reflex = [[0.0; sim_life::brain::N_AFF]; sim_life::brain::N_ACT];
            o.brain.w_act = [[0.0; sim_life::brain::N_LAT]; sim_life::brain::N_ACT];
            excess
        } else {
            0
        };
        if excess > 0 {
            w_burst
                .ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, excess)
                .unwrap();
            w_burst.life.deposit_bed_detritus(c_shelf, excess);
        }
        let mut s_burst =
            sim_patho::MobileStrain::new_excised(0, 0, !g5.surface_tags[0], 0, [None, None]);
        s_burst.hijack_rate = 0.20;
        s_burst.burst_threshold = 20;
        s_burst.latency_prob = 0.0;
        let sid2 = w_burst.patho.arena.insert_custom(s_burst).unwrap();
        w_burst
            .patho
            .inoculate_host(fid2, sid2, 20, false, Pool::Detritus, &mut w_burst.ledger)
            .unwrap();
        assert!(w_burst.life.bed_detritus(c_shelf) >= 20);
        w_burst.life.debit_bed_detritus(c_shelf, 20);
        w_burst.life.set_cell_labile_at(c_shelf, 0);
        assert_eq!(w_burst.audit(), Ok(()));
        for _ in 0..PATHO_HOST_CADENCE_TICKS {
            if let Some(o) = w_burst.life.organisms.iter_mut().find(|o| o.id == fid2) {
                o.atp_uj = o.atp_uj.max(2_000_000);
            }
            w_burst.step().unwrap();
            if w_burst.life.recent_deaths.iter().any(|d| d.id == fid2) {
                break;
            }
        }
        let rec = w_burst
            .life
            .recent_deaths
            .iter()
            .find(|d| d.id == fid2)
            .expect("burst rupture on 12-umol 5-node host must record death");
        assert_eq!(rec.cause, DeathCause::ViralLysis);
        assert_eq!(w_burst.audit(), Ok(()));
    }

    #[test]
    fn pelagic_viral_rupture_credits_3d_deposit_and_preserves_cell_overflow() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.life.mutations_enabled = false;
        let sea = w.geo.sea_level_m(w.tick);
        let deep_cell = (0..CELLS)
            .find(|&c| w.geo.elevation_m(c, w.tick) < sea - 3.0)
            .unwrap();
        let elev = w.geo.elevation_m(deep_cell, w.tick);
        let mut g5 = sim_life::development::anguilliform_swimmer_fixture();
        g5.loci.retain(|l| l.innovation < 2);
        g5.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 1800, -4500];
        g5.loci[1].weights[4] = -6000;

        let drained: Vec<_> = w.life.organisms.drain(..).collect();
        for o in drained {
            if o.biomass > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                    .unwrap();
                w.life.deposit_bed_detritus(deep_cell, o.biomass);
            }
        }
        assert!(w.life.aggregates.is_empty() && w.life.cell_pom()[deep_cell] == 0);

        let z_mid = elev + 1.5;
        assert!(z_mid + 0.25 < sea && z_mid - elev > 0.5);
        let fid = w
            .life
            .inject_detrital_founder(
                &mut w.ledger,
                w.tick,
                deep_cell,
                [0.0, 0.0, z_mid],
                g5,
                5,
                24,
            )
            .unwrap();
        w.last_registered_host_id = fid;

        let mut s_nonlethal = sim_patho::MobileStrain::new_excised(0, 0, 0, 0, [None, None]);
        s_nonlethal.hijack_rate = 0.05;
        s_nonlethal.burst_threshold = 20;
        s_nonlethal.latency_prob = 0.0;
        let sid = w.patho.arena.insert_custom(s_nonlethal).unwrap();
        assert!(w.life.bed_detritus(deep_cell) >= 20);
        w.life.debit_bed_detritus(deep_cell, 20);
        w.life.set_cell_labile_at(deep_cell, 0);
        w.patho
            .inoculate_host(fid, sid, 20, false, Pool::Detritus, &mut w.ledger)
            .unwrap();
        w.patho_clade_log = Some(BTreeMap::new());
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.life.cell_pom()[deep_cell], 0);

        let mut bursted = false;
        for _ in 0..PATHO_HOST_CADENCE_TICKS {
            if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == fid) {
                o.atp_uj = o.atp_uj.max(2_000_000);
                o.position[2] = z_mid;
                o.mechanics.translate([0.0, 0.0, z_mid - o.mechanics.center()[2]]);
            }
            w.step().unwrap();
            if w.patho.total_bursts > 0 {
                bursted = true;
                break;
            }
        }
        assert!(
            bursted,
            "expected pelagic non-lethal burst within {PATHO_HOST_CADENCE_TICKS} ticks"
        );
        let stats = w.patho_clade_log.as_ref().unwrap().get(&fid).unwrap();
        assert!(stats.rupture_loss_umol > 0);
        assert!(
            w.life.organisms.iter().any(|o| o.id == fid && o.biomass > 10),
            "host should survive non-lethal burst so only rupture_loss_umol enters aggregates"
        );
        assert!(
            w.life.cell_pom()[deep_cell] >= stats.rupture_loss_umol,
            "pelagic burst must route rupture_loss_umol via 3D deposit_detritus_at (pom={}, rupture={})",
            w.life.cell_pom()[deep_cell],
            stats.rupture_loss_umol
        );
        assert!(
            w.life.aggregates.iter().any(|a| a.cell == deep_cell && a.mass_umol >= stats.rupture_loss_umol),
            "expected SinkingAggregate created from pelagic viral rupture"
        );
        assert_eq!(w.audit(), Ok(()));
    }

    fn test_prep_deep_world(w: &mut World) -> (usize, f64) {
        w.life.mutations_enabled = false;
        let sea = w.geo.sea_level_m(w.tick);
        let deep_cell = (0..CELLS)
            .min_by(|&a, &b| {
                w.geo
                    .elevation_m(a, w.tick)
                    .total_cmp(&w.geo.elevation_m(b, w.tick))
            })
            .unwrap();
        let elev = w.geo.elevation_m(deep_cell, w.tick);
        let z_mid = elev + (0.5 * (sea - elev)).max(2.0);
        let drained: Vec<_> = w.life.organisms.drain(..).collect();
        for o in drained {
            if o.biomass > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                    .unwrap();
                w.life.deposit_bed_detritus(deep_cell, o.biomass);
            }
        }
        for c in 0..CELLS {
            if c != deep_cell {
                let b = w.life.bed_detritus(c);
                if b > 0 {
                    w.life.debit_bed_detritus(c, b);
                    w.life.deposit_bed_detritus(deep_cell, b);
                }
            }
        }
        assert!(w.life.bed_detritus(deep_cell) >= 200);
        (deep_cell, z_mid)
    }

    #[test]
    fn host_clearance_and_queued_death_route_3d_while_ninth_strain_eviction_stays_cell_level() {
        let prep_deep_world = test_prep_deep_world;
        let mut g5 = sim_life::development::anguilliform_swimmer_fixture();
        g5.loci.retain(|l| l.innovation < 2);

        // Case A: Saturate all K_v = 8 slots of deep_cell with 15 umol each, then burst a pelagic host
        // carrying a 9th strain (`12 < 15`): host rupture routes to 3D `cell_pom`/`aggregates` while
        // evicted burst overflow stays at cell resolution (`bed_detritus`).
        let mut w_a = World::new(CANONICAL_SEED).unwrap();
        let (deep_a, z_a) = prep_deep_world(&mut w_a);
        for k in 0..sim_patho::field::MAX_CELL_STRAINS {
            let mut s = sim_patho::MobileStrain::new_excised(
                0,
                0,
                (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                0,
                [None, None],
            );
            s.latency_prob = 0.0;
            let sid = w_a.patho.arena.insert_custom(s).unwrap();
            w_a.life.debit_bed_detritus(deep_a, 15);
            w_a.ledger
                .transfer(Pool::Detritus, Pool::Particles, Species::Organic, 15)
                .unwrap();
            let ov = w_a
                .patho
                .field
                .deposit_particles(deep_a, sid, 15, &mut w_a.ledger, Some(&mut w_a.patho.arena))
                .unwrap();
            assert_eq!(ov, 0);
        }
        let fid_burst = w_a
            .life
            .inject_detrital_founder(
                &mut w_a.ledger,
                w_a.tick,
                deep_a,
                [0.0, 0.0, z_a],
                g5.clone(),
                5,
                24,
            )
            .unwrap();
        let mut s9 = sim_patho::MobileStrain::new_excised(0, 0, 0xCAFE_BABE_1234_5678, 0, [None, None]);
        s9.hijack_rate = 0.0;
        s9.burst_threshold = 12;
        s9.latency_prob = 0.0;
        let sid9 = w_a.patho.arena.insert_custom(s9).unwrap();
        w_a.life.debit_bed_detritus(deep_a, 12);
        w_a.patho
            .inoculate_host(fid_burst, sid9, 12, false, Pool::Detritus, &mut w_a.ledger)
            .unwrap();
        w_a.patho.set_immune_enabled(false);
        w_a.patho_clade_log = Some(BTreeMap::new());
        w_a.last_registered_host_id = fid_burst;
        let bed_before = w_a.life.bed_detritus(deep_a);
        assert_eq!(w_a.life.cell_pom()[deep_a], 0);
        let mut bursted = false;
        for _ in 0..PATHO_HOST_CADENCE_TICKS {
            if let Some(o) = w_a.life.organisms.iter_mut().find(|o| o.id == fid_burst) {
                o.atp_uj = o.atp_uj.max(2_000_000);
                o.position[2] = z_a;
                o.mechanics.translate([0.0, 0.0, z_a - o.mechanics.center()[2]]);
            }
            w_a.step().unwrap();
            if w_a.patho.total_bursts > 0 {
                bursted = true;
                break;
            }
        }
        assert!(
            bursted,
            "expected 9th-strain burst within {PATHO_HOST_CADENCE_TICKS} ticks"
        );
        let rupt = w_a.patho_clade_log.as_ref().unwrap().get(&fid_burst).unwrap().rupture_loss_umol;
        assert!(rupt > 0 && rupt < 12);
        assert_eq!(w_a.life.cell_pom()[deep_a], rupt);
        assert!(w_a.life.bed_detritus(deep_a) >= bed_before + 12);
        assert_eq!(w_a.audit(), Ok(()));

        // Case B: Pelagic immune clearance debris (`cleared - salvaged > 0`) routes to 3D `cell_pom`,
        // leaving `bed_detritus` unchanged (`field` starts empty so zero particle decay occurs).
        let mut w_b = World::new(CANONICAL_SEED).unwrap();
        let (deep_b, z_b) = prep_deep_world(&mut w_b);
        w_b.patho.set_immune_enabled(true);
        let fid_clr = w_b
            .life
            .inject_detrital_founder(
                &mut w_b.ledger,
                w_b.tick,
                deep_b,
                [0.2, 0.2, z_b],
                g5.clone(),
                5,
                24,
            )
            .unwrap();
        let mut s_clr = sim_patho::MobileStrain::new_excised(0, 0, 0x0102_0304_0506_0708, 0, [None, None]);
        s_clr.hijack_rate = 0.0;
        s_clr.burst_threshold = 200;
        s_clr.latency_prob = 0.0;
        let sid_clr = w_b.patho.arena.insert_custom(s_clr).unwrap();
        w_b.life.debit_bed_detritus(deep_b, 2);
        w_b.patho
            .inoculate_host(fid_clr, sid_clr, 2, false, Pool::Detritus, &mut w_b.ledger)
            .unwrap();
        w_b.patho_clade_log = Some(BTreeMap::new());
        w_b.last_registered_host_id = fid_clr;
        let bed_before_clr = w_b.life.bed_detritus(deep_b);
        let remin_before_clr = w_b.life.bed_remineralized;
        let mut cleared_deb = 0i64;
        let max_ticks = 32 * PATHO_HOST_CADENCE_TICKS;
        for _ in 0..max_ticks {
            if let Some(o) = w_b.life.organisms.iter_mut().find(|o| o.id == fid_clr) {
                o.atp_uj = o.atp_uj.max(2_000_000);
                o.position[2] = z_b;
                o.mechanics.translate([0.0, 0.0, z_b - o.mechanics.center()[2]]);
            }
            w_b.step().unwrap();
            let st_c = w_b.patho_clade_log.as_ref().unwrap().get(&fid_clr).copied().unwrap_or_default();
            if st_c.cleared_umol - st_c.salvaged_umol > 0 {
                cleared_deb = st_c.cleared_umol - st_c.salvaged_umol;
                break;
            }
        }
        assert!(
            cleared_deb > 0,
            "expected clearance debris > 0 within {max_ticks} ticks"
        );
        assert_eq!(w_b.life.cell_pom()[deep_b], cleared_deb);
        let remin_delta_clr = (w_b.life.bed_remineralized - remin_before_clr) as i64;
        assert_eq!(w_b.life.bed_detritus(deep_b) + remin_delta_clr, bed_before_clr);
        assert_eq!(w_b.audit(), Ok(()));

        // Case C: Queued non-viral starvation death with latent viral load routes BOTH carcass biomass
        // and latent viral load to 3D `cell_pom`/`aggregates`, NOT `bed_detritus`.
        let mut w_c = World::new(CANONICAL_SEED).unwrap();
        let (deep_c, z_c) = prep_deep_world(&mut w_c);
        let fid_lat = w_c
            .life
            .inject_detrital_founder(
                &mut w_c.ledger,
                w_c.tick,
                deep_c,
                [0.1, 0.1, z_c],
                g5,
                5,
                24,
            )
            .unwrap();
        let mut s_lat = sim_patho::MobileStrain::new_excised(0, 0, 0xDEAD_BEEF_9988_7766, 0, [None, None]);
        s_lat.hijack_rate = 0.0;
        s_lat.burst_threshold = 200;
        s_lat.latency_prob = 1.0;
        s_lat.stress_excision_threshold = 2.0;
        let sid_lat = w_c.patho.arena.insert_custom(s_lat).unwrap();
        w_c.life.debit_bed_detritus(deep_c, 10);
        w_c.patho
            .inoculate_host(fid_lat, sid_lat, 10, true, Pool::Detritus, &mut w_c.ledger)
            .unwrap();
        w_c.last_registered_host_id = fid_lat;

        let bed_before_die = w_c.life.bed_detritus(deep_c);
        let remin_before_die = w_c.life.bed_remineralized;
        let mut last_bio = 24i64;
        let mut died = false;
        for _ in 0..32 {
            if let Some(o) = w_c.life.organisms.iter_mut().find(|o| o.id == fid_lat) {
                o.oxidized = o.oxidized.max(400);
                o.set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX);
                last_bio = o.biomass;
                o.atp_uj = o.atp_uj.max(2_000_000);
                o.position[2] = z_c;
                o.mechanics.translate([0.0, 0.0, z_c - o.mechanics.center()[2]]);
            }
            w_c.step().unwrap();
            if !w_c.life.organisms.iter().any(|o| o.id == fid_lat) {
                died = true;
                break;
            }
        }
        assert!(died, "expected pelagic queued senescence death within 32 ticks");
        assert_eq!(w_c.life.cell_pom()[deep_c], last_bio + 10);
        let remin_delta_die = (w_c.life.bed_remineralized - remin_before_die) as i64;
        assert_eq!(w_c.life.bed_detritus(deep_c) + remin_delta_die, bed_before_die);
        assert_eq!(w_c.audit(), Ok(()));
    }

    #[test]
    fn normal_step_deaths_always_carry_origins_and_field_decay_defers_labile() {
        // 1. Ecological starvation death with latent load during normal stepping + post-tick
        //    checkpoint roundtrip must record ZERO missing origins.
        let mut w = World::new(CANONICAL_SEED).unwrap();
        let (deep_c, z_c) = test_prep_deep_world(&mut w);
        let g5 = sim_life::development::anguilliform_swimmer_fixture();
        let fid = w
            .life
            .inject_detrital_founder(&mut w.ledger, w.tick, deep_c, [0.1, 0.1, z_c], g5, 5, 24)
            .unwrap();
        let mut st = sim_patho::MobileStrain::new_excised(0, 0, 0xCAFE_BABE_1122_3344, 0, [None, None]);
        st.hijack_rate = 0.0;
        st.burst_threshold = 200;
        st.latency_prob = 1.0;
        st.stress_excision_threshold = 2.0;
        let sid = w.patho.arena.insert_custom(st).unwrap();
        w.life.debit_bed_detritus(deep_c, 10);
        w.patho
            .inoculate_host(fid, sid, 10, true, Pool::Detritus, &mut w.ledger)
            .unwrap();
        w.last_registered_host_id = fid;

        let mut died = false;
        for _ in 0..32 {
            if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == fid) {
                o.oxidized = o.oxidized.max(400);
                o.set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX);
                o.atp_uj = o.atp_uj.max(2_000_000);
                o.position[2] = z_c;
                o.mechanics.translate([0.0, 0.0, z_c - o.mechanics.center()[2]]);
            }
            w.step().unwrap();
            if !w.life.organisms.iter().any(|o| o.id == fid) {
                died = true;
                break;
            }
        }
        assert!(died, "expected ecological senescence death within 32 ticks");
        assert_eq!(w.patho_missing_death_origins, 0);
        assert_eq!(w.audit(), Ok(()));

        // Checkpoint serialize -> deserialize at end-of-tick boundary preserves 0 missing origins.
        let bytes = bincode::serialize(&w).unwrap();
        let mut restored: World = bincode::deserialize(&bytes).unwrap();
        restored.step().unwrap();
        assert_eq!(restored.patho_missing_death_origins, 0);
        assert_eq!(restored.audit(), Ok(()));

        // 2. Extracellular field decay/overflow credits `cell_detritus` with ZERO immediate `cell_labile` credit.
        let mut wf = World::new(CANONICAL_SEED).unwrap();
        let (cell_f, _) = test_prep_deep_world(&mut wf);
        let mut s_f = sim_patho::MobileStrain::new_excised(0, 0, 0x1122_3344_5566_7788, 0, [None, None]);
        s_f.hijack_rate = 0.0;
        let sid_f = wf.patho.arena.insert_custom(s_f).unwrap();
        let m_dep = wf.life.bed_detritus(cell_f).min(200);
        assert!(m_dep >= 200);
        wf.life.debit_bed_detritus(cell_f, m_dep);
        let ov = wf
            .patho
            .field
            .deposit_from_pool(
                Pool::Detritus,
                cell_f,
                sid_f,
                m_dep,
                &mut wf.ledger,
                Some(&mut wf.patho.arena),
            )
            .unwrap();
        assert_eq!(ov, 0);
        wf.patho_env_buf[cell_f].uv_transmittance = 1.0;
        wf.life.zero_cell_labile_at(cell_f);
        let det_before: i64 = wf.life.cell_detritus().iter().sum();
        let lab_before: i64 = wf.life.cell_labile().iter().sum();
        let p_before = wf.patho.field.total_mass();
        wf.step_patho_field(16, 0.06).unwrap();
        let p_after = wf.patho.field.total_mass();
        let det_after: i64 = wf.life.cell_detritus().iter().sum();
        let lab_after: i64 = wf.life.cell_labile().iter().sum();
        let decayed = p_before - p_after;
        assert!(decayed > 0, "expected field decay > 0 from {m_dep} umol");
        assert_eq!(det_after - det_before, decayed);
        assert_eq!(lab_after, lab_before);
        assert_eq!(wf.audit(), Ok(()));
    }

    #[test]
    fn host_uv_excision_attenuates_by_depth_darkness_and_built_nodes_only() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.life.mutations_enabled = false;
        let sea = w.geo.sea_level_m(w.tick);
        let deep_cell = (0..CELLS)
            .find(|&c| {
                let elev = w.geo.elevation_m(c, w.tick);
                elev < sea - 8.0 && w.geo.par(w.tick) > 0.0
            })
            .unwrap();
        let shallow_cell = (0..CELLS)
            .find(|&c| {
                let elev = w.geo.elevation_m(c, w.tick);
                elev < sea - 0.5 && elev > sea - 2.0
            })
            .unwrap();

        let mut g5 = sim_life::development::anguilliform_swimmer_fixture();
        g5.loci.retain(|l| l.innovation < 2);
        g5.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 1800, -4500];
        g5.loci[1].weights[4] = -6000;

        let mut total_drained = 0i64;
        let drained_orgs: Vec<_> = w.life.organisms.drain(..).collect();
        for o in drained_orgs {
            if o.biomass > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                    .unwrap();
                total_drained += o.biomass;
            }
        }
        assert!(
            total_drained >= 156,
            "expected >= 156 umol initial living stock, got {total_drained}"
        );
        w.life.deposit_bed_detritus(deep_cell, 52);
        w.life.deposit_bed_detritus(shallow_cell, 104);
        if total_drained > 156 {
            w.life.deposit_bed_detritus(deep_cell, total_drained - 156);
        }
        w.life.spores.clear();
        w.patho = PathoWorld::new(CELLS);
        w.refresh_env(16);
        let mut s_lat = sim_patho::MobileStrain::new_excised(0, 0, 0, 0, [None, None]);
        s_lat.latency_prob = 1.0;
        s_lat.stress_excision_threshold = 0.35;
        let sid = w.patho.arena.insert_custom(s_lat).unwrap();

        let mut add_org = |cell: usize, z_m: f64, extra_unbuilt_min: bool| -> u64 {
            let id = w
                .life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    cell,
                    [0.0, 0.0, z_m],
                    g5.clone(),
                    1,
                    48,
                )
                .unwrap();
            if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == id) {
                o.atp_uj = 200_000;
                o.expr.cuticle_tissue = 0.0;
                for nd in &mut o.graph.nodes {
                    nd.mineral = 0.0;
                }
                if extra_unbuilt_min {
                    let mut ex = o.graph.nodes[0].clone();
                    ex.parent = Some(0);
                    ex.mineral = 1.0;
                    ex.radius_m = 0.04;
                    o.graph.nodes.push(ex);
                }
            }
            w.patho.ensure_host(id);
            w.patho
                .inoculate_host(id, sid, 4, true, Pool::Detritus, &mut w.ledger)
                .unwrap();
            w.life.debit_bed_detritus(cell, 4);
            id
        };

        let id_deep = add_org(deep_cell, sea - 6.0, false);
        let id_surf = add_org(shallow_cell, sea - 0.01, false);
        let id_extra = add_org(shallow_cell, sea - 0.01, true);
        // Set explicit surface PAR/UV envelope (with ambient 291K non-vent temperature) so
        // non-UV thermal stress is zero and surface host crosses threshold while 6m deep stays latent.
        for e in &mut w.env_buf {
            e.par = 1.0;
            e.uv_transmittance = 0.65;
            e.temperature_k = 291.0;
            e.vent_temp_k = 291.0;
            e.is_vent = false;
        }
        let idx_deep = w.life.organisms.iter().position(|o| o.id == id_deep).unwrap();
        let idx_surf = w.life.organisms.iter().position(|o| o.id == id_surf).unwrap();
        let idx_extra = w.life.organisms.iter().position(|o| o.id == id_extra).unwrap();
        let uvs = w.life.compute_host_uv_exposures(&w.env_buf);
        assert!(uvs[idx_deep] < 0.10, "deep 6m host UV should be strongly attenuated: {}", uvs[idx_deep]);
        assert!(uvs[idx_surf] > 0.55, "surface host UV should be high: {}", uvs[idx_surf]);
        assert_eq!(uvs[idx_surf].to_bits(), uvs[idx_extra].to_bits(), "unbuilt mineralized nodes leaked into World host UV");
        w.step_patho_hosts(16).unwrap();
        w.step_patho_field(16, 0.06).unwrap();
        assert!(w.patho.hosts[&id_deep].infections[0].unwrap().latent, "deep 6m host must remain latent (zero surface UV leakage)");
        assert!(!w.patho.hosts[&id_surf].infections[0].unwrap().latent, "surface host should excise under high UV");
        assert_eq!(w.audit(), Ok(()));
    }

    #[test]
    fn particle_uv_reflects_unsampled_interior_cell_elevation_shift_and_checkpoint_roundtrip() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.refresh_env(0);
        let sea = w.geo.sea_level_m(0);
        let c = (1..CELLS)
            .find(|&i| i != CELLS / 2 && w.geo.elevation_m(i, 0) < sea - 2.0)
            .expect("deep interior cell");
        let uv_before = w.patho_env_buf[c].uv_transmittance;
        assert!(uv_before > 0.0);
        let elev_0_before = w.geo.elevation_m(0, 0);
        let elev_mid_before = w.geo.elevation_m(CELLS / 2, 0);

        // Deepen unsampled interior cell by 1.0 m while leaving cells 0, CELLS/2, and sea untouched.
        w.geo.shift_cell_elevation_um_for_test(c, -1_000_000);
        w.refresh_env(0);
        let uv_after = w.patho_env_buf[c].uv_transmittance;
        assert_eq!(w.geo.elevation_m(0, 0).to_bits(), elev_0_before.to_bits());
        assert_eq!(w.geo.elevation_m(CELLS / 2, 0).to_bits(), elev_mid_before.to_bits());
        assert_eq!(w.geo.sea_level_m(0).to_bits(), sea.to_bits());
        assert!(
            (uv_after / uv_before - libm::exp(-0.15)).abs() < 1e-12,
            "particle UV ratio mismatch on 1m interior bed shift: before={uv_before} after={uv_after}"
        );

        let bytes = bincode::serialize(&w).unwrap();
        let mut w2: World = bincode::deserialize(&bytes).unwrap();
        w2.refresh_env(0);
        assert_eq!(
            w2.patho_env_buf[c].uv_transmittance.to_bits(),
            uv_after.to_bits()
        );
    }

    #[test]
    fn host_excision_hijack_burst_salvage_preserves_autotrophic_stock_bounds_and_audit() {
        let assert_bounds = |world: &World| {
            assert_eq!(world.audit(), Ok(()));
            for o in &world.life.organisms {
                let s = o.autotrophic_stock();
                assert!(
                    s >= 0.0 && s <= o.biomass as f64 + 1e-9,
                    "org {} autotrophic_stock out of bounds: {s} vs biomass {}",
                    o.id,
                    o.biomass
                );
            }
        };

        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.patho_clade_log = Some(BTreeMap::new());
        w.advance(128).unwrap();
        assert_bounds(&w);
        let seeded = w.seed_viral_strains(2).unwrap();
        assert!(!seeded.is_empty());
        assert_bounds(&w);
        assert!(
            w.patho_clade_log
                .as_ref()
                .unwrap()
                .values()
                .any(|st| st.excised_umol > 0),
            "expected excised_umol logged by seed_viral_strains"
        );

        // Exercise controlled 100%-autotrophic host through latent excision, hijacking, salvage, and burst.
        let mut live = World::new(CANONICAL_SEED).unwrap();
        live.advance(16).unwrap();
        let sea = live.geo.sea_level_m(live.tick);
        let c_shelf = (0..CELLS)
            .filter(|&c| live.geo.site(c, live.tick).unwrap().elevation_m < sea - 0.5)
            .max_by_key(|&c| live.life.bed_detritus(c))
            .expect("wet shelf cell");
        if live.life.bed_detritus(c_shelf) < 48 {
            let need = 48 - live.life.bed_detritus(c_shelf);
            let mut moved = 0i64;
            for o in &mut live.life.organisms {
                let avail = (o.biomass - 16).max(0);
                let take = avail.min(need - moved);
                if take > 0 {
                    let old_bio = o.biomass;
                    o.biomass -= take;
                    o.debit_autotrophic_on_external_loss(old_bio, take);
                    moved += take;
                }
                if moved >= need {
                    break;
                }
            }
            live.ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, moved)
                .unwrap();
            live.life.deposit_bed_detritus(c_shelf, moved);
        }

        let mut g5 = sim_life::development::anguilliform_swimmer_fixture();
        g5.loci.retain(|l| l.innovation < 2);
        g5.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 1800, -4500];
        g5.loci[1].weights[4] = -6000;
        let elev = live.geo.elevation_m(c_shelf, live.tick);

        // Salvage & hijacking trajectory with immune enabled.
        let mut w_sal = live.clone();
        w_sal.patho_clade_log = Some(BTreeMap::new());
        w_sal.patho.set_immune_enabled(true);
        let fid1 = w_sal
            .life
            .inject_detrital_founder(
                &mut w_sal.ledger,
                w_sal.tick,
                c_shelf,
                [0.0, 0.0, elev + 0.02],
                g5.clone(),
                5,
                28,
            )
            .unwrap();
        w_sal.last_registered_host_id = fid1;
        if let Some(o) = w_sal.life.organisms.iter_mut().find(|o| o.id == fid1) {
            *o.autotrophic_stock_mut() = o.biomass as f64;
            o.atp_uj = 2_000_000;
            o.brain.w_reflex = [[0.0; sim_life::brain::N_AFF]; sim_life::brain::N_ACT];
            o.brain.w_act = [[0.0; sim_life::brain::N_LAT]; sim_life::brain::N_ACT];
        }
        let mut s_sal =
            sim_patho::MobileStrain::new_excised(0, 0, !g5.surface_tags[0], 0, [None, None]);
        s_sal.hijack_rate = 0.20;
        s_sal.burst_threshold = 200;
        s_sal.latency_prob = 1.0;
        s_sal.stress_excision_threshold = 0.05;
        let sid_sal = w_sal.patho.arena.insert_custom(s_sal).unwrap();
        w_sal
            .patho
            .inoculate_host(fid1, sid_sal, 8, true, Pool::Detritus, &mut w_sal.ledger)
            .unwrap();
        w_sal.life.debit_bed_detritus(c_shelf, 8);
        w_sal.life.set_cell_labile_at(c_shelf, 0);
        assert_bounds(&w_sal);
        for _ in 0..80 {
            if let Some(o) = w_sal.life.organisms.iter_mut().find(|o| o.id == fid1) {
                o.atp_uj = o.atp_uj.max(2_000_000);
            }
            w_sal.step().unwrap();
            assert_bounds(&w_sal);
        }
        let log1 = w_sal.patho_clade_log.as_ref().unwrap().get(&fid1).copied().unwrap_or_default();
        assert!(
            log1.hijacked_umol > 0 || log1.salvaged_umol > 0,
            "expected hijack/salvage on fid1, got {log1:?}"
        );

        // Lethal lysis burst trajectory.
        let mut w_bur = live;
        w_bur.patho_clade_log = Some(BTreeMap::new());
        let fid2 = w_bur
            .life
            .inject_detrital_founder(
                &mut w_bur.ledger,
                w_bur.tick,
                c_shelf,
                [0.0, 0.0, elev + 0.02],
                g5.clone(),
                5,
                20,
            )
            .unwrap();
        w_bur.last_registered_host_id = fid2;
        let excess = if let Some(o) = w_bur.life.organisms.iter_mut().find(|o| o.id == fid2) {
            let old_bio = o.biomass;
            let ex = old_bio - 12;
            o.biomass -= ex;
            o.debit_autotrophic_on_external_loss(old_bio, ex);
            *o.autotrophic_stock_mut() = o.biomass as f64;
            o.atp_uj = 2_000_000;
            o.brain.w_reflex = [[0.0; sim_life::brain::N_AFF]; sim_life::brain::N_ACT];
            o.brain.w_act = [[0.0; sim_life::brain::N_LAT]; sim_life::brain::N_ACT];
            ex
        } else {
            0
        };
        if excess > 0 {
            w_bur
                .ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, excess)
                .unwrap();
            w_bur.life.deposit_bed_detritus(c_shelf, excess);
        }
        let mut s_bur =
            sim_patho::MobileStrain::new_excised(0, 0, !g5.surface_tags[0], 0, [None, None]);
        s_bur.hijack_rate = 0.20;
        s_bur.burst_threshold = 20;
        s_bur.latency_prob = 0.0;
        let sid_bur = w_bur.patho.arena.insert_custom(s_bur).unwrap();
        w_bur
            .patho
            .inoculate_host(fid2, sid_bur, 20, false, Pool::Detritus, &mut w_bur.ledger)
            .unwrap();
        w_bur.life.debit_bed_detritus(c_shelf, 20);
        w_bur.life.set_cell_labile_at(c_shelf, 0);
        assert_bounds(&w_bur);
        for _ in 0..16 {
            if let Some(o) = w_bur.life.organisms.iter_mut().find(|o| o.id == fid2) {
                o.atp_uj = o.atp_uj.max(2_000_000);
            }
            w_bur.step().unwrap();
            assert_bounds(&w_bur);
            if w_bur.life.recent_deaths.iter().any(|d| d.id == fid2) {
                break;
            }
        }
        let log2 = w_bur.patho_clade_log.as_ref().unwrap().get(&fid2).copied().unwrap_or_default();
        assert!(log2.rupture_loss_umol > 0, "expected burst rupture_loss_umol > 0, got {log2:?}");
        assert!(
            w_bur
                .life
                .recent_deaths
                .iter()
                .any(|d| d.id == fid2 && d.cause == DeathCause::ViralLysis)
        );
    }

    #[test]
    fn audit_rejects_negative_organism_and_spore_biomass_with_balanced_offset() {
        let base = World::new(CANONICAL_SEED).unwrap();
        assert!(base.life.organisms.len() >= 2);
        assert_eq!(base.audit(), Ok(()));

        // 1. Balanced `(-1, 0)` organism counterexample (offset on organism 1 preserves aggregate `Pool::Living`).
        let mut w_org = base.clone();
        let old0 = w_org.life.organisms[0].biomass;
        w_org.life.organisms[0].biomass = -1;
        *w_org.life.organisms[0].autotrophic_stock_mut() = 0.0;
        w_org.life.organisms[1].biomass += old0 + 1;
        assert_eq!(
            w_org.life.organic_total(),
            w_org.ledger.amount(Pool::Living, Species::Organic)
        );
        assert_eq!(w_org.audit(), Err("organism negative biomass"));

        // 2. Balanced `(-1, 0)` dormant spore counterexample.
        let mut w_sp = base.clone();
        let template = w_sp.life.organisms[0].clone();
        w_sp.life.spores.push(sim_life::DormantSpore {
            id: 9_999_001,
            parent: template.id,
            orig_birth_tick: 0,
            generation: 1,
            cell: template.cell,
            position: template.position,
            genome: (*template.genome).clone(),
            biomass: -1,
            autotrophic_stock: 0.0,
            encyst_tick: 0,
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
            second_parent: 0,
            damage: 0.0,
            senescence_load_ppm: 0,
            senescence_rem: 0,
            last_senescence_tick: 0,
            dismantled_struct_c: 0,
        });
        w_sp.life.organisms[0].biomass += 1;
        assert_eq!(
            w_sp.life.organic_total(),
            w_sp.ledger.amount(Pool::Living, Species::Organic)
        );
        assert_eq!(w_sp.audit(), Err("spore negative biomass"));

        // 3. Balanced `-1` sessile flora counterexample.
        let mut w_fl = base.clone();
        let flora = sim_life::modal::ModalFlora::from_graph(
            999,
            0,
            [0.0; 3],
            &w_fl.life.organisms[0].graph,
            1.0e6,
            -1,
        );
        w_fl.life.sessile_flora.push(flora);
        w_fl.life.organisms[0].biomass += 1;
        assert_eq!(
            w_fl.life.organic_total(),
            w_fl.ledger.amount(Pool::Living, Species::Organic)
        );
        assert_eq!(w_fl.audit(), Err("sessile flora negative biomass"));

        // 4. Duplicate nonzero POM aggregate ID counterexample.
        let mut w_dup = base.clone();
        let mut rem = 48i64;
        for o in &mut w_dup.life.organisms {
            let take = (o.biomass - 1).clamp(0, rem);
            o.biomass -= take;
            let cur_auto = *o.autotrophic_stock_mut();
            if cur_auto > o.biomass as f64 {
                *o.autotrophic_stock_mut() = o.biomass as f64;
            }
            rem -= take;
            if rem == 0 {
                break;
            }
        }
        assert_eq!(rem, 0);
        w_dup
            .ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, 48)
            .unwrap();
        w_dup.life.cell_detritus_mut()[0] += 24;
        w_dup.life.cell_pom_mut()[0] += 24;
        w_dup.life.cell_detritus_mut()[1] += 24;
        w_dup.life.cell_pom_mut()[1] += 24;
        w_dup.life.aggregates.push(sim_life::SinkingAggregate {
            id: 777,
            cell: 0,
            pos: [0.0, 0.0, 0.5],
            mass_umol: 24,
            radius_m: 0.006,
            density_kg_m3: 1050.0,
        });
        w_dup.life.aggregates.push(sim_life::SinkingAggregate {
            id: 777,
            cell: 1,
            pos: [0.0, 0.0, 0.5],
            mass_umol: 24,
            radius_m: 0.006,
            density_kg_m3: 1050.0,
        });
        assert_eq!(w_dup.audit(), Err("duplicate pom aggregate id"));

        // 5. Astra v16 #8: 3 spores summing cleanly past 2^64 must not wrap to 0 in audit.
        let mut w_ovf = base.clone();
        let sp_tpl = w_ovf.life.organisms[0].clone();
        for bio in [i64::MAX, i64::MAX, 2] {
            w_ovf.life.spores.push(sim_life::DormantSpore {
                id: 9_999_010 + if bio == 2 { 2 } else { w_ovf.life.spores.len() as u64 },
                parent: sp_tpl.id,
                orig_birth_tick: 0,
                generation: 1,
                cell: sp_tpl.cell,
                position: sp_tpl.position,
                genome: (*sp_tpl.genome).clone(),
                biomass: bio,
                autotrophic_stock: 0.0,
                encyst_tick: 0,
                fixed: 0,
                ingested: 0,
                oxidized: 0,
                fermented: 0,
                second_parent: 0,
                damage: 0.0,
                senescence_load_ppm: 0,
                senescence_rem: 0,
                last_senescence_tick: 0,
                dismantled_struct_c: 0,
            });
        }
        assert_eq!(w_ovf.audit(), Err("living organic partition"));

        // 6. Astra v17 #9a: Negative `body_water_umol` balanced by `+delta` on another organism still fails audit.
        let mut w_water = base.clone();
        assert!(w_water.life.organisms.len() >= 2);
        let delta_w = w_water.life.organisms[0].body_water_umol + 1;
        w_water.life.organisms[0].body_water_umol -= delta_w;
        w_water.life.organisms[1].body_water_umol += delta_w;
        assert_eq!(w_water.audit(), Err("organism negative body water"));

        // 7. Astra v17 #9b: Props `i128` partition catches `2^64` wrap and negative prop amounts.
        let org_cell = (base.life.organisms[0].cell % CELLS) as u16;
        let mut w_prop_ovf = base.clone();
        for amt in [i64::MAX, i64::MAX, 2] {
            w_prop_ovf.life.props.props.push(sim_life::props::PhysicalProp {
                id: 9_000_000 + w_prop_ovf.life.props.props.len() as u32,
                kind: sim_life::props::PropKind::Stem,
                species: Species::Organic,
                source_pool: Pool::Detritus,
                amount_umol: amt,
                mass_kg: 0.001,
                radius_m: 0.005,
                pos: [0.0; 3],
                vel: [0.0; 3],
                cell: org_cell,
                holder_id: 0,
                holder_node: 0,
                sleep_ticks: 0,
                contact_count: 0,
            });
        }
        assert_eq!(w_prop_ovf.audit(), Err("props partition mismatch"));

        let mut w_prop_neg = base.clone();
        w_prop_neg.life.props.props.push(sim_life::props::PhysicalProp {
            id: 9_000_010,
            kind: sim_life::props::PropKind::Stem,
            species: Species::Organic,
            source_pool: Pool::Detritus,
            amount_umol: -1,
            mass_kg: 0.001,
            radius_m: 0.005,
            pos: [0.0; 3],
            vel: [0.0; 3],
            cell: org_cell,
            holder_id: 0,
            holder_node: 0,
            sleep_ticks: 0,
            contact_count: 0,
        });
        assert_eq!(w_prop_neg.audit(), Err("prop negative amount"));

        // 8. Astra v18 #10a: Balanced `(-1, +1)` field nutrient amounts still fail audit.
        let mut w_field = base.clone();
        w_field.field.amounts[1] = -1;
        w_field.field.amounts[2] += 1;
        assert_eq!(w_field.audit(), Err("spatial nutrient partition"));

        // 9. Astra v18 #10b: Unexpected species in Props, Detritus, Living, and Particles fail audit.
        let mut w_props_water = base.clone();
        w_props_water
            .ledger
            .transfer(Pool::Ocean, Pool::Props, Species::Water, 1)
            .unwrap();
        assert_eq!(w_props_water.audit(), Err("props partition mismatch"));

        let mut w_det_water = base.clone();
        w_det_water
            .ledger
            .transfer(Pool::Ocean, Pool::Detritus, Species::Water, 1)
            .unwrap();
        assert_eq!(w_det_water.audit(), Err("detritus unexpected species"));

        let mut w_liv_co2 = base.clone();
        w_liv_co2
            .ledger
            .transfer(Pool::Air, Pool::Living, Species::Co2, 1)
            .unwrap();
        assert_eq!(w_liv_co2.audit(), Err("living unexpected species"));

        let mut w_part_water = base.clone();
        w_part_water
            .ledger
            .transfer(Pool::Ocean, Pool::Particles, Species::Water, 1)
            .unwrap();
        assert_eq!(w_part_water.audit(), Err("particles unexpected species"));

        // 10. Stage-C out-of-range senescence & fractional sediment carries fail audit.
        let mut w_org_rem = base.clone();
        w_org_rem.life.organisms[0].set_senescence_rem(sim_life::SENESCENCE_ATP_NORM_UJ as u16);
        assert_eq!(
            w_org_rem.audit(),
            Err("organism senescence remainder out of range")
        );

        let mut w_org_load = base.clone();
        w_org_load.life.organisms[0].set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX + 1);
        assert_eq!(
            w_org_load.audit(),
            Err("organism senescence load exceeds D_MAX")
        );

        let mut w_sp_rem = base.clone();
        let sp0 = sim_life::DormantSpore {
            id: 999_001,
            parent: 0,
            orig_birth_tick: 0,
            generation: 1,
            cell: org_cell as usize,
            position: [0.0, 0.0, -2.0],
            genome: w_sp_rem.life.organisms[0].genome.as_ref().clone(),
            biomass: 0,
            autotrophic_stock: 0.0,
            encyst_tick: 0,
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
            second_parent: 0,
            damage: 0.0,
            senescence_load_ppm: 0,
            senescence_rem: sim_life::SENESCENCE_ATP_NORM_UJ as u16,
            last_senescence_tick: 0,
            dismantled_struct_c: 0,
        };
        w_sp_rem.life.spores.push(sp0);
        assert_eq!(
            w_sp_rem.audit(),
            Err("spore senescence remainder out of range")
        );

        let mut w_sp_load = base.clone();
        let mut sp1 = sim_life::DormantSpore {
            id: 999_002,
            parent: 0,
            orig_birth_tick: 0,
            generation: 1,
            cell: org_cell as usize,
            position: [0.0, 0.0, -2.0],
            genome: w_sp_load.life.organisms[0].genome.as_ref().clone(),
            biomass: 0,
            autotrophic_stock: 0.0,
            encyst_tick: 0,
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
            second_parent: 0,
            damage: 0.0,
            senescence_load_ppm: sim_life::SENESCENCE_D_MAX + 1,
            senescence_rem: 0,
            last_senescence_tick: 0,
            dismantled_struct_c: 0,
        };
        w_sp_load.life.spores.push(sp1.clone());
        assert_eq!(
            w_sp_load.audit(),
            Err("spore senescence load exceeds D_MAX")
        );
        sp1.senescence_load_ppm = sim_life::SENESCENCE_D_MAX;

        let mut w_mob_val = base.clone();
        w_mob_val.life.cell_mobilize_rem[0] = 10_000;
        assert_eq!(w_mob_val.audit(), Err("cell mobilize rem invalid"));

        let mut w_mob_len = base.clone();
        w_mob_len.life.cell_mobilize_rem.push(0);
        assert_eq!(w_mob_len.audit(), Err("cell mobilize rem invalid"));

        let mut w_surf_val = base.clone();
        w_surf_val.life.cell_remin_surf_rem[0] = 10_000;
        assert_eq!(w_surf_val.audit(), Err("cell remin surf rem invalid"));

        let mut w_buried_val = base.clone();
        w_buried_val.life.cell_remin_buried_rem[0] = 10_000;
        assert_eq!(w_buried_val.audit(), Err("cell remin buried rem invalid"));

        // 11. Wave-1.5 modal ownership, future last_senescence_tick, pending_pred_contacts, and F2 dtau invariants.
        let mut w_modal = base.clone();
        w_modal.life.organisms[0].sessile_anchored = false;
        w_modal.life.organisms[0].modal_sway = Some(Box::new(sim_life::modal::ModalFlora::from_graph(
            1,
            w_modal.life.organisms[0].cell as u16,
            w_modal.life.organisms[0].position,
            &w_modal.life.organisms[0].graph,
            1.0e3,
            0,
        )));
        assert_eq!(w_modal.audit(), Err("unanchored organism carries modal_sway"));

        let mut w_fut_org = base.clone();
        let next_t = w_fut_org.tick + 1;
        w_fut_org.life.organisms[0].set_last_senescence_tick(next_t);
        assert_eq!(
            w_fut_org.audit(),
            Err("organism last_senescence_tick exceeds world tick")
        );

        let mut w_fut_sp = base.clone();
        let mut sp_fut = sp1.clone();
        sp_fut.last_senescence_tick = w_fut_sp.tick + 1;
        w_fut_sp.life.spores.push(sp_fut);
        assert_eq!(
            w_fut_sp.audit(),
            Err("spore last_senescence_tick exceeds world tick")
        );

        let mk_pc = |contact_tick: u64, attacker_id: u64| sim_life::PendingPredContact {
            contact_tick,
            s_tick: 0.0,
            attacker_id,
            prey_id: attacker_id + 1000,
            attacker_node: 0,
            prey_node: 0,
            ra: 0.005,
            rb: 0.005,
            pa0: [0.0, 0.0, -2.0],
            pa1: [0.0, 0.0, -2.0],
            ta0: 0.0,
            ta1: 1.0,
            pb0: [0.0, 0.0, -2.0],
            pb1: [0.0, 0.0, -2.0],
            tb0: 0.0,
            tb1: 1.0,
            v_close_ms: 0.0,
            min_sep_at_contact_m: -0.01,
            norm_sep_at_contact: -1.0,
            bite_cmd: 0.9,
            contact_cell: 0,
        };
        let mut w_pc_off = base.clone();
        w_pc_off.tick = 11;
        w_pc_off.life.organisms.iter_mut().for_each(|o| o.set_last_senescence_tick(11));
        w_pc_off.life.use_swept_contact_predation = false;
        w_pc_off.life.pending_pred_contacts.push(mk_pc(10, 1));
        assert_eq!(
            w_pc_off.audit(),
            Err("pending pred contacts present while swept predation disabled")
        );

        let mut w_pc_bdry = base.clone();
        w_pc_bdry.tick = 8;
        w_pc_bdry.life.use_swept_contact_predation = true;
        w_pc_bdry.life.pending_pred_contacts.push(mk_pc(7, 1));
        assert_eq!(
            w_pc_bdry.audit(),
            Err("pending pred contacts non-empty at ecology boundary")
        );

        let mut w_pc_stale = base.clone();
        w_pc_stale.tick = 11;
        w_pc_stale.life.use_swept_contact_predation = true;
        w_pc_stale.life.pending_pred_contacts.push(mk_pc(7, 1));
        assert_eq!(
            w_pc_stale.audit(),
            Err("pending pred contact outside current window")
        );

        let mut w_pc_dup = base.clone();
        w_pc_dup.tick = 11;
        w_pc_dup.life.use_swept_contact_predation = true;
        w_pc_dup.life.pending_pred_contacts.push(mk_pc(10, 5));
        w_pc_dup.life.pending_pred_contacts.push(mk_pc(10, 5));
        assert_eq!(
            w_pc_dup.audit(),
            Err("pending pred contacts unsorted or duplicate attacker")
        );

        let mut w_pc_node = base.clone();
        w_pc_node.tick = 11;
        w_pc_node.life.use_swept_contact_predation = true;
        let mut pc_node = mk_pc(10, 5);
        pc_node.attacker_node = 32;
        w_pc_node.life.pending_pred_contacts.push(pc_node);
        assert_eq!(w_pc_node.audit(), Err("pending pred contact invalid node index"));

        let mut w_pc_disjoint = base.clone();
        w_pc_disjoint.tick = 11;
        w_pc_disjoint.life.use_swept_contact_predation = true;
        let mut pc_disj = mk_pc(10, 5);
        pc_disj.ta0 = 0.0;
        pc_disj.ta1 = 0.25;
        pc_disj.tb0 = 0.75;
        pc_disj.tb1 = 1.0;
        pc_disj.s_tick = 0.5;
        w_pc_disjoint.life.pending_pred_contacts.push(pc_disj);
        assert_eq!(
            w_pc_disjoint.audit(),
            Err("pending pred contact disjoint time intervals")
        );

        let mut w_pc_oob_s = base.clone();
        w_pc_oob_s.tick = 11;
        w_pc_oob_s.life.use_swept_contact_predation = true;
        let mut pc_oob = mk_pc(10, 5);
        pc_oob.ta0 = 0.5;
        pc_oob.ta1 = 1.0;
        pc_oob.tb0 = 0.5;
        pc_oob.tb1 = 1.0;
        pc_oob.s_tick = 0.1;
        w_pc_oob_s.life.pending_pred_contacts.push(pc_oob);
        assert_eq!(w_pc_oob_s.audit(), Err("pending pred contact s_tick outside overlap"));

        let mut w_pc_sep = base.clone();
        w_pc_sep.tick = 11;
        w_pc_sep.life.use_swept_contact_predation = true;
        let mut pc_sep = mk_pc(10, 5);
        pc_sep.pb0 = [0.5, 0.0, -2.0];
        pc_sep.pb1 = [0.5, 0.0, -2.0];
        w_pc_sep.life.pending_pred_contacts.push(pc_sep);
        assert_eq!(
            w_pc_sep.audit(),
            Err("pending pred contact non-touching geometry")
        );

        // 1. Astra short-crossing leg counterexample: physical sep +2.490 mm at s_tick=4.99e-7.
        let mut w_pc_short = base.clone();
        w_pc_short.tick = 11;
        w_pc_short.life.use_swept_contact_predation = true;
        let mut pc_short = mk_pc(10, 5);
        pc_short.ta0 = 0.0;
        pc_short.ta1 = 5e-7;
        pc_short.pa0 = [0.0, 0.0, -2.0];
        pc_short.pa1 = [0.005, 0.0, -2.0];
        pc_short.tb0 = 4.99e-7;
        pc_short.tb1 = 1.0;
        pc_short.pb0 = [-0.0075, 0.0, -2.0];
        pc_short.pb1 = [-0.0075, 0.0, -2.0];
        pc_short.s_tick = 4.99e-7;
        w_pc_short.life.pending_pred_contacts.push(pc_short);
        assert_eq!(
            w_pc_short.audit(),
            Err("pending pred contact non-touching geometry")
        );

        // 2. Sol overflow midpoint counterexamples (`7.5e307` and opposite-sign `1e308`).
        let mut w_pc_ovf1 = base.clone();
        w_pc_ovf1.tick = 11;
        w_pc_ovf1.life.use_swept_contact_predation = true;
        let mut pc_ovf1 = mk_pc(10, 5);
        pc_ovf1.pa0 = [7.5e307, 0.0, 0.0];
        pc_ovf1.pa1 = [7.5e307, 0.0, 0.0];
        pc_ovf1.pb0 = [-7.5e307, 0.0, 0.0];
        pc_ovf1.pb1 = [-7.5e307, 0.0, 0.0];
        w_pc_ovf1.life.pending_pred_contacts.push(pc_ovf1);
        assert_eq!(
            w_pc_ovf1.audit(),
            Err("pending pred contact non-touching geometry")
        );

        let mut w_pc_ovf2 = base.clone();
        w_pc_ovf2.tick = 11;
        w_pc_ovf2.life.use_swept_contact_predation = true;
        let mut pc_ovf2 = mk_pc(10, 5);
        pc_ovf2.pa0 = [-1.0e308, 0.0, 0.0];
        pc_ovf2.pa1 = [1.0e308, 0.0, 0.0];
        pc_ovf2.pb0 = [0.0, 0.0, 0.0];
        pc_ovf2.pb1 = [0.0, 0.0, 0.0];
        pc_ovf2.s_tick = 0.5;
        w_pc_ovf2.life.pending_pred_contacts.push(pc_ovf2);
        assert_eq!(
            w_pc_ovf2.audit(),
            Err("pending pred contact non-touching geometry")
        );

        // 3. Sol tiny disjoint interval gap (`0.5` vs `0.5000000000005`).
        let mut w_pc_gap = base.clone();
        w_pc_gap.tick = 11;
        w_pc_gap.life.use_swept_contact_predation = true;
        let mut pc_gap = mk_pc(10, 5);
        pc_gap.ta0 = 0.0;
        pc_gap.ta1 = 0.5;
        pc_gap.tb0 = 0.500_000_000_000_5;
        pc_gap.tb1 = 1.0;
        pc_gap.s_tick = 0.5;
        w_pc_gap.life.pending_pred_contacts.push(pc_gap);
        assert_eq!(
            w_pc_gap.audit(),
            Err("pending pred contact disjoint time intervals")
        );

        // 4. Astra fabricated closing velocity on stationary coincident spheres.
        let mut w_pc_vc = base.clone();
        w_pc_vc.tick = 11;
        w_pc_vc.life.use_swept_contact_predation = true;
        let mut pc_vc = mk_pc(10, 5);
        pc_vc.v_close_ms = 0.02;
        w_pc_vc.life.pending_pred_contacts.push(pc_vc);
        assert_eq!(
            w_pc_vc.audit(),
            Err("pending pred contact v_close_ms mismatch")
        );

        // 5. Fabricated `s_tick` on already-touching stationary spheres.
        let mut w_pc_st = base.clone();
        w_pc_st.tick = 11;
        w_pc_st.life.use_swept_contact_predation = true;
        let mut pc_st = mk_pc(10, 5);
        pc_st.s_tick = 0.5;
        w_pc_st.life.pending_pred_contacts.push(pc_st);
        assert_eq!(
            w_pc_st.audit(),
            Err("pending pred contact s_tick mismatch")
        );

        // 6. Zero-duration leg with non-zero displacement.
        let mut w_pc_zd = base.clone();
        w_pc_zd.tick = 11;
        w_pc_zd.life.use_swept_contact_predation = true;
        let mut pc_zd = mk_pc(10, 5);
        pc_zd.ta0 = 0.5;
        pc_zd.ta1 = 0.5;
        pc_zd.pa0 = [0.0, 0.0, -2.0];
        pc_zd.pa1 = [0.01, 0.0, -2.0];
        pc_zd.s_tick = 0.5;
        w_pc_zd.life.pending_pred_contacts.push(pc_zd);
        assert_eq!(
            w_pc_zd.audit(),
            Err("pending pred contact zero-duration leg displacement")
        );

        // 7. Genuine moving swept contact passes audit identically to producer geometry.
        let mut w_pc_ok = base.clone();
        w_pc_ok.tick = 11;
        w_pc_ok.life.use_swept_contact_predation = true;
        let mut pc_ok = mk_pc(10, 5);
        pc_ok.pa0 = [0.0, 0.0, -2.0];
        pc_ok.pa1 = [0.02, 0.0, -2.0];
        pc_ok.pb0 = [0.015, 0.0, -2.0];
        pc_ok.pb1 = [0.015, 0.0, -2.0];
        let (exp_s, exp_vc, exp_sep) =
            sim_life::Life::recompute_pending_pred_contact(&pc_ok).unwrap();
        pc_ok.s_tick = exp_s;
        pc_ok.v_close_ms = exp_vc;
        pc_ok.min_sep_at_contact_m = exp_sep;
        pc_ok.norm_sep_at_contact = exp_sep / (pc_ok.ra + pc_ok.rb);
        w_pc_ok.life.pending_pred_contacts.push(pc_ok);
        assert_eq!(w_pc_ok.audit(), Ok(()));

        let mut w_f2_off = base;
        w_f2_off.life.enable_f2_same_layer_par = false;
        w_f2_off.life.scratch_canopy_f2_dtau.push((0, 0, 0.1, [0.1; 4]));
        assert_eq!(w_f2_off.audit(), Err("f2 canopy dtau present while f2 disabled"));
    }

    #[test]
    fn simultaneous_513_infected_deaths_deliver_losslessly_with_bounded_display_ring() {
        use std::collections::BTreeSet;
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.life.mutations_enabled = false;
        let sea = w.geo.sea_level_m(w.tick);
        let c_shelf = (0..CELLS)
            .find(|&c| w.geo.elevation_m(c, w.tick) < sea - 1.5)
            .expect("wet shelf cell");
        let elev = w.geo.elevation_m(c_shelf, w.tick);

        // Allocate conserved organic budget cleanly for 513 infected hosts + their inocula.
        let added = crate::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 3_000)
            .expect("photosynthesis stock");
        assert!(added >= 2_600);
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        w.ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, added)
            .expect("living to detritus");
        w.life.deposit_bed_detritus(c_shelf, added);

        let g_starve = sim_life::development::basal(false);
        let mut s_lat = sim_patho::MobileStrain::new_excised(0, 0, 0, 0, [None, None]);
        s_lat.latency_prob = 1.0;
        s_lat.burst_threshold = 200;
        s_lat.hijack_rate = 0.01;
        let sid = w.patho.arena.insert_custom(s_lat).unwrap();

        let mut target_ids = BTreeSet::new();
        let mut max_id = w.last_registered_host_id;
        for _ in 0..513usize {
            let id = w
                .life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c_shelf,
                    [0.0, 0.0, elev + 0.02],
                    g_starve.clone(),
                    1,
                    4,
                )
                .expect("inject detrital founder");
            if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == id) {
                o.biomass = 2;
                o.debit_autotrophic_on_external_loss(4, 2);
                o.atp_uj = 0;
                o.expr.photo = 0.0;
                o.expr.chemo = 0.0;
                o.expr.gut = 0.0;
                o.brain.w_reflex = [[0.0; sim_life::brain::N_AFF]; sim_life::brain::N_ACT];
                o.brain.w_act = [[0.0; sim_life::brain::N_LAT]; sim_life::brain::N_ACT];
            }
            w.ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, 2)
                .unwrap();
            w.life.deposit_bed_detritus(c_shelf, 2);
            w.patho
                .inoculate_host(id, sid, 1, true, Pool::Detritus, &mut w.ledger)
                .unwrap();
            w.life.debit_bed_detritus(c_shelf, 1);
            target_ids.insert(id);
            max_id = max_id.max(id);
        }
        w.last_registered_host_id = max_id;
        w.life.set_cell_labile_at(c_shelf, 0);
        assert_eq!(w.audit(), Ok(()));

        // Ecology runs on tick 8, killing all 513 starving hosts simultaneously in one step.
        for _ in 0..8 {
            w.step().unwrap();
        }
        assert!(
            w.last_step_deaths.len() >= 513,
            "expected >= 513 lossless step deaths, got {}",
            w.last_step_deaths.len()
        );
        let mut seen = BTreeSet::new();
        for rec in &w.last_step_deaths {
            if target_ids.contains(&rec.id) {
                assert!(seen.insert(rec.id), "duplicate death delivery for {}", rec.id);
            }
        }
        assert_eq!(
            seen.len(),
            513,
            "expected all 513 infected deaths delivered, got {}",
            seen.len()
        );
        assert_eq!(w.life.recent_deaths.len(), 512);
        assert!(w.life.pending_deaths.is_empty());
        assert_eq!(w.processed_deaths, w.life.deaths);
        for &id in &target_ids {
            assert!(
                !w.patho.hosts.contains_key(&id),
                "orphaned infection remained for dead host {id}"
            );
        }
        assert_eq!(w.audit(), Ok(()));
    }

    #[test]
    fn matched_virus_free_control_stays_virus_free_and_keeps_immune_upkeep() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.advance(160).unwrap();
        while (0..CELLS).map(|c| w.life.bed_detritus(c)).max().unwrap_or(0) == 0 && w.tick < 2_000
        {
            w.advance(w.tick + 200).unwrap();
        }
        let seeded = w.seed_viral_strains(2).unwrap();
        assert!(!seeded.is_empty());
        assert!(w.patho.arena.active_count() > 0);
        // Add commensal microbiome to host[0] using benthic detritus from any populated detritus cell.
        let hid0 = w.life.organisms[0].id;
        let c0 = (0..CELLS)
            .max_by_key(|&c| w.life.bed_detritus(c))
            .unwrap();
        let moved = w.life.bed_detritus(c0).min(5);
        assert!(moved > 0, "expected benthic detritus by tick {} to seed commensal", w.tick);
        w.life.debit_bed_detritus(c0, moved);
        w.ledger
            .transfer(Pool::Detritus, Pool::Particles, Species::Organic, moved)
            .unwrap();
        w.patho
            .ensure_host(hid0)
            .add_microbiome_mass(1, moved)
            .unwrap();
        let comm_before = w.patho.microbiome_total();
        w.patho.sequester_viruses_only(&mut w.ledger).unwrap();
        w.patho_clade_log = Some(BTreeMap::new());
        w.advance(w.tick + 64).unwrap();

        assert_eq!(w.patho.arena.active_count(), 0);
        assert_eq!(w.patho.intracellular_total(), 0);
        assert_eq!(w.patho.field.total_mass(), 0);
        assert_eq!(w.patho.microbiome_total(), comm_before);
        let log = w.patho_clade_log.as_ref().unwrap();
        let total_exc: i64 = log.values().map(|s| s.excised_umol).sum();
        let total_hij: i64 = log.values().map(|s| s.hijacked_umol).sum();
        let total_rep_atp: i64 = log.values().map(|s| s.replication_atp_uj).sum();
        let total_imm_atp: i64 = log.values().map(|s| s.immune_atp_uj).sum();
        assert_eq!(total_exc, 0);
        assert_eq!(total_hij, 0);
        assert_eq!(total_rep_atp, 0);
        assert!(
            total_imm_atp > 0,
            "matched virus-free control skipped basal immune upkeep!"
        );
        assert_eq!(w.audit(), Ok(()));
    }

    #[test]
    fn patho_atp_split_closes_exactly_to_integer_uj() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.advance(160).unwrap();
        w.seed_viral_strains(2).unwrap();
        w.patho_clade_log = Some(BTreeMap::new());
        w.advance(w.tick + 128).unwrap();
        let log = w.patho_clade_log.as_ref().unwrap();
        assert!(!log.is_empty());
        let mut any_nonzero = false;
        for st in log.values() {
            assert_eq!(st.replication_atp_uj + st.immune_atp_uj, st.atp_uj);
            assert!(st.cleared_umol >= st.salvaged_umol);
            if st.atp_uj > 0 {
                any_nonzero = true;
            }
        }
        assert!(any_nonzero);
        assert_eq!(w.audit(), Ok(()));
    }

    #[test]
    fn virus_empty_worlds_match_immune_upkeep_and_memory_decay_regardless_of_excision_flag() {
        let mut w_on = World::new(821).unwrap();
        w_on.advance(160).unwrap();
        if w_on.patho.viral_mass_total() > 0 || w_on.patho.arena.active_count() > 0 {
            w_on.patho.sequester_viruses_only(&mut w_on.ledger).unwrap();
            w_on.patho.arena.clear_extant();
        }
        assert_eq!(w_on.patho.viral_mass_total(), 0);
        let hid = w_on
            .life
            .organisms
            .iter()
            .filter(|o| o.land.is_none() && o.biomass > 10 && o.atp_uj > 0)
            .max_by_key(|o| o.atp_uj)
            .expect("live marine host with ATP")
            .id;
        w_on.patho.ensure_host(hid).memory_strength[0] = 0.8;
        let exc0 = w_on.patho.total_excisions;

        let mut w_off = w_on.clone();
        w_on.patho.excision_enabled = true;
        w_off.patho.excision_enabled = false;
        w_on.patho_clade_log = Some(BTreeMap::new());
        w_off.patho_clade_log = Some(BTreeMap::new());

        let target_t = w_on.tick + 32;
        w_on.advance(target_t).unwrap();
        w_off.advance(target_t).unwrap();

        assert_eq!(w_on.patho.total_excisions, exc0);
        assert_eq!(w_off.patho.total_excisions, exc0);
        assert_eq!(w_on.patho.viral_mass_total(), 0);
        assert_eq!(w_off.patho.viral_mass_total(), 0);

        let mem_on = w_on.patho.hosts[&hid].memory_strength[0];
        let mem_off = w_off.patho.hosts[&hid].memory_strength[0];
        assert!(mem_on < 0.8 && mem_on > 0.0, "expected adaptive memory decay, got {mem_on}");
        assert_eq!(mem_on.to_bits(), mem_off.to_bits());

        let imm_on: i64 = w_on
            .patho_clade_log
            .as_ref()
            .unwrap()
            .values()
            .map(|s| s.immune_atp_uj)
            .sum();
        let imm_off: i64 = w_off
            .patho_clade_log
            .as_ref()
            .unwrap()
            .values()
            .map(|s| s.immune_atp_uj)
            .sum();
        assert!(imm_on > 0, "expected nonzero immune upkeep in virus-empty world");
        assert_eq!(imm_on, imm_off);
        assert_eq!(
            w_on.life.organisms.iter().find(|o| o.id == hid).unwrap().atp_uj,
            w_off.life.organisms.iter().find(|o| o.id == hid).unwrap().atp_uj
        );
        assert_eq!(w_on.life.spent_uj, w_off.life.spent_uj);
        w_on.patho.excision_enabled = false;
        assert_eq!(w_on.hash().unwrap(), w_off.hash().unwrap());
    }

    #[test]
    fn live_viral_prevalence_excludes_dormant_infected_spores_from_live_trigger() {
        let mut w = World::new(827).unwrap();
        w.life.mutations_enabled = false;
        w.patho.excision_enabled = false;
        let sea = w.geo.sea_level_m(w.tick);
        let c_shelf = (0..CELLS)
            .find(|&c| w.geo.elevation_m(c, w.tick) < sea - 1.5 && w.ocean_chem.o2()[c] >= 50)
            .expect("oxygenated shelf cell");
        let elev = w.geo.elevation_m(c_shelf, w.tick);
        let added = crate::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 2_000)
            .unwrap();
        assert!(added >= 1_500);
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        w.ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, added)
            .unwrap();
        w.life.deposit_bed_detritus(c_shelf, added);

        let g_basal = sim_life::development::basal(false);
        for _ in 0..90usize {
            w.life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c_shelf,
                    [0.0, 0.0, elev + 0.02],
                    g_basal.clone(),
                    1,
                    12,
                )
                .unwrap();
        }
        assert!(w.life.organisms.len() >= 100);
        let sid = w
            .patho
            .arena
            .insert_custom(sim_patho::MobileStrain::new_excised(0, 0, 0, 0, [None, None]))
            .unwrap();

        let candidates: Vec<u64> = w
            .life
            .organisms
            .iter()
            .filter(|o| o.land.is_none() && o.biomass >= 12)
            .take(8)
            .map(|o| o.id)
            .collect();
        assert_eq!(candidates.len(), 8);
        for &hid in &candidates {
            let o = w.life.organisms.iter_mut().find(|o| o.id == hid).unwrap();
            let old = o.biomass;
            o.biomass -= 1;
            o.debit_autotrophic_on_external_loss(old, 1);
            w.patho
                .inoculate_host(hid, sid, 1, false, Pool::Living, &mut w.ledger)
                .unwrap();
        }
        // Encyst 6 of the 8 infected organisms into DormantSpore cleanly preserving all ledger pools.
        for &hid in &candidates[2..] {
            let idx = w.life.organisms.iter().position(|o| o.id == hid).unwrap();
            let mut o = w.life.organisms.remove(idx);
            if o.body_water_umol > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Fresh, Species::Water, o.body_water_umol)
                    .unwrap();
                o.body_water_umol = 0;
            }
            w.life.spent_uj += i128::from(o.atp_uj);
            o.atp_uj = 0;
            w.life.spores.push(sim_life::DormantSpore {
                id: o.id,
                parent: o.parent,
                orig_birth_tick: o.birth_tick,
                generation: o.generation,
                cell: o.cell,
                position: o.position,
                genome: (*o.genome).clone(),
                biomass: o.biomass,
                autotrophic_stock: o.autotrophic_stock().clamp(0.0, o.biomass.max(0) as f64),
                encyst_tick: w.tick,
                fixed: o.fixed,
                ingested: o.ingested,
                oxidized: o.oxidized,
                fermented: o.fermented,
                second_parent: o.second_parent,
                damage: o.damage,
                senescence_load_ppm: o.senescence_load_ppm(),
                senescence_rem: o.senescence_rem(),
                last_senescence_tick: w.tick,
                dismantled_struct_c: 0,
            });
        }
        w.last_registered_host_id = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
        assert_eq!(w.audit(), Ok(()));

        // Legacy prevalence divides all 8 infected registered IDs by ~100 live organisms (>= 5%),
        // whereas canonical live prevalence stays < 5% (2 live infected + 6 dormant spores).
        let naive_prev = w.patho.prevalence(w.life.individual_count());
        assert!(
            naive_prev >= 0.05,
            "expected naive prevalence >= 0.05, got {naive_prev}"
        );
        let snap = w.live_viral_prevalence();
        assert_eq!(snap.live_infected, 2);
        assert_eq!(snap.dormant_infected, 6);
        assert!(
            snap.live_prevalence < 0.05,
            "expected live_prevalence < 0.05, got {}",
            snap.live_prevalence
        );
    }

    #[test]
    fn stroke_and_ecology_telemetry_on_off_bit_exact_across_1_4_16_threads() {
        let mut w0 = World::new(823).unwrap();
        w0.advance(32).unwrap();
        let sea = w0.geo.sea_level_m(w0.tick);
        let shelf_cells: Vec<usize> = (0..CELLS)
            .filter(|&c| w0.geo.elevation_m(c, w0.tick) < sea - 1.5 && w0.ocean_chem.o2()[c] >= 50)
            .collect();
        assert!(shelf_cells.len() >= 3, "expected >=3 oxygenated shelf cells");
        let c_low = shelf_cells[0];
        let c_mid = shelf_cells[shelf_cells.len() / 2];
        let c_high = shelf_cells[shelf_cells.len() - 1];
        assert!(c_low < c_mid && c_mid < c_high);

        let dep = crate::reactions::Reaction::Photosynthesis
            .react(&mut w0.ledger, 1_200)
            .unwrap();
        assert!(dep >= 900);
        w0.ocean_chem.reconcile_with_ledger(&w0.geo, w0.tick, &w0.ledger);
        w0.ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, dep)
            .unwrap();
        w0.life.deposit_bed_detritus(c_low, 250);
        w0.life.deposit_bed_detritus(c_mid, 450);
        w0.life.deposit_bed_detritus(c_high, dep - 700);

        let mut g_swim = sim_life::development::anguilliform_swimmer_fixture();
        g_swim.loci.retain(|l| l.innovation < 2);
        g_swim.loci[0].weights[0] = -24000;
        g_swim.loci[0].weights[1] = -24000;
        g_swim.loci[0].weights[2] = 28000;
        g_swim.loci[0].weights[3] = 20000;
        g_swim.loci[0].weights[4] = 12000;
        g_swim.loci[1].weights[4] = -6000;
        let mut cis_drv = [[0i16; 8]; 2];
        cis_drv[0][0] = 24000;
        g_swim.loci.push(protocol::GeneLocus {
            innovation: 2,
            weights: [0; 8],
            neural_cis: cis_drv,
            neural_flip_mask: 0,
        });

        for &cell in &[c_low, c_high] {
            let elev = w0.geo.elevation_m(cell, w0.tick);
            for k in 0..4usize {
                let x = (k as f64 - 1.5) * 0.15;
                w0.life
                    .inject_detrital_founder(
                        &mut w0.ledger,
                        w0.tick,
                        cell,
                        [x, 0.0, elev + 0.02],
                        g_swim.clone(),
                        5,
                        32,
                    )
                    .unwrap();
            }
        }
        // Place 70 static 1-node organisms in `c_mid` so swimmers span >=2 Rayon chunks (`PAR_CHUNK=64`).
        let g_basal = sim_life::development::basal(false);
        let elev_mid = w0.geo.elevation_m(c_mid, w0.tick);
        for _ in 0..70usize {
            w0.life
                .inject_detrital_founder(
                    &mut w0.ledger,
                    w0.tick,
                    c_mid,
                    [0.0, 0.0, elev_mid + 0.02],
                    g_basal.clone(),
                    1,
                    5,
                )
                .unwrap();
        }
        assert!(w0.life.organisms.len() >= 80);
        assert_eq!(w0.audit(), Ok(()));

        type TelLog = Vec<(
            u64,
            Vec<sim_life::PaidStrokeEvent>,
            Vec<(u64, i64)>,
            Vec<sim_life::BirthLedgerEvent>,
            Vec<u64>,
        )>;
        let mut baseline_hash: Option<String> = None;
        let mut ref_tel: Option<TelLog> = None;
        let mut ref_paid_uj_total: Option<i64> = None;

        for telemetry_on in [false, true] {
            for nt in [1usize, 4, 16] {
                let mut w = w0.clone();
                w.life.track_stroke_telemetry = telemetry_on;
                w.life.track_ecology_ledger = telemetry_on;
                let pool = sim_life::rayon::ThreadPoolBuilder::new()
                    .num_threads(nt)
                    .stack_size(8 * 1024 * 1024)
                    .build()
                    .unwrap();
                let mut log: TelLog = Vec::new();
                let mut paid_uj_total = 0i64;
                let mut chunks_seen = std::collections::BTreeSet::new();
                let mut checked_motor_debits = 0usize;
                pool.install(|| {
                    for _ in 0..64 {
                        let next_tick = w.tick + 1;
                        let pure_motor_step = next_tick % 8 != 0 && next_tick % 16 != 0;
                        let pre_atp: BTreeMap<u64, i64> = if telemetry_on && pure_motor_step {
                            w.life.organisms.iter().map(|o| (o.id, o.atp_uj)).collect()
                        } else {
                            BTreeMap::new()
                        };
                        w.step().unwrap();
                        if telemetry_on {
                            let pos_map: BTreeMap<u64, usize> = w
                                .life
                                .organisms
                                .iter()
                                .enumerate()
                                .map(|(idx, o)| (o.id, idx))
                                .collect();
                            let mut step_paid_by_id: BTreeMap<u64, i64> = BTreeMap::new();
                            for ev in &w.life.last_step_paid_strokes {
                                paid_uj_total += ev.paid_uj;
                                *step_paid_by_id.entry(ev.org_id).or_default() += ev.paid_uj;
                                if let Some(&idx) = pos_map.get(&ev.org_id) {
                                    chunks_seen.insert(idx / 64);
                                }
                            }
                            if pure_motor_step {
                                for o in &w.life.organisms {
                                    if o.land.is_none()
                                        && (o.id.wrapping_add(next_tick)) % 4 != 0
                                        && o.vocal_power_w == 0.0
                                        && o.biolum_rgb == [0, 0, 0]
                                    {
                                        if let Some(&before_atp) = pre_atp.get(&o.id) {
                                            let recorded =
                                                step_paid_by_id.get(&o.id).copied().unwrap_or(0);
                                            assert_eq!(
                                                before_atp - o.atp_uj,
                                                recorded,
                                                "independent ATP debit mismatch on org {} tick {}",
                                                o.id,
                                                next_tick
                                            );
                                            if recorded > 0 {
                                                checked_motor_debits += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            log.push((
                                w.tick,
                                w.life.last_step_paid_strokes.clone(),
                                w.life.last_step_external_losses.clone(),
                                w.life.last_step_births.clone(),
                                w.life.last_step_cap_denied.clone(),
                            ));
                        }
                    }
                });
                assert_eq!(w.audit(), Ok(()));
                let h = w.hash().unwrap();
                if let Some(ref b) = baseline_hash {
                    assert_eq!(&h, b, "hash diverged for telemetry={telemetry_on} nt={nt}");
                } else {
                    baseline_hash = Some(h);
                }
                if telemetry_on {
                    assert!(paid_uj_total > 0, "expected real paid > 0 strokes on swimmers");
                    assert!(
                        chunks_seen.len() >= 2,
                        "expected paid strokes across >=2 64-org chunks, got {:?}",
                        chunks_seen
                    );
                    assert!(
                        checked_motor_debits > 0,
                        "expected >=1 independent non-Phase-4 motor ATP debit match"
                    );
                    if let Some(ref rl) = ref_tel {
                        assert_eq!(&log, rl, "telemetry diverged across threads (nt={nt})");
                    } else {
                        ref_tel = Some(log);
                    }
                    if let Some(rp) = ref_paid_uj_total {
                        assert_eq!(paid_uj_total, rp);
                    } else {
                        ref_paid_uj_total = Some(paid_uj_total);
                    }
                }
            }
        }
    }

    #[test]
    fn whole_world_0ulp_parity_scalar_sse2_avx2() {
        use sim_life::SimdMode;

        let mut w = World::new_saturated_benchmark(CANONICAL_SEED, 192, 512).unwrap();
        w.seed_viral_strains(2).unwrap();
        w.refresh_env(0);

        // Ensure co-located groups of wet webbed swimmers, unwebbed pelagic swimmers, dry-land webbed
        // aerial gliders, dry-land legged walkers, and 1-node buoyant/sinking cells so full 4-lane AVX2
        // quads, 2-lane SSE2 pairs, Scalar paths, and 512 modal flora are all exercised together.
        let wet_cell = (0..CELLS)
            .find(|&c| {
                let e = &w.env_buf[c];
                !e.is_vent
                    && e.elevation_m < e.sea_level_m - 1.5
                    && e.temperature_k >= 278.0
                    && e.temperature_k <= 315.0
                    && e.local_o2_umol > 0
            })
            .expect("temperate deep wet cell");
        let dry_cell = (0..CELLS)
            .find(|&c| {
                let e = &w.env_buf[c];
                !e.is_vent
                    && e.elevation_m >= e.sea_level_m
                    && e.temperature_k >= 274.0
                    && e.temperature_k <= 325.0
            })
            .expect("temperate dry cell");

        let mut dry_web = 0usize;
        let mut wet_web = 0usize;
        let mut dry_leg = 0usize;
        let mut wet_pel = 0usize;
        let mut one_node = 0usize;
        let wet_z = w.env_buf[wet_cell].elevation_m + 0.5;
        let dry_air_z = w.env_buf[dry_cell].elevation_m + 0.5;
        let dry_leg_z = w.env_buf[dry_cell].elevation_m + 0.02;

        for (k_i, o) in w.life.organisms.iter_mut().enumerate() {
            o.atp_uj = o.atp_uj.max(500_000);
            let n_act = o.nodes.min(o.graph.nodes.len());
            let has_webs = !o.graph.webs.is_empty();
            let is_legged = o.mechanics.legged_dispatch_info(&o.graph, n_act).is_some();
            if has_webs && dry_web < 4 {
                let pos = [0.04 * (dry_web as f64), -0.03 * (dry_web as f64), dry_air_z];
                o.cell = dry_cell;
                o.mechanics.translate([
                    pos[0] - o.position[0],
                    pos[1] - o.position[1],
                    pos[2] - o.position[2],
                ]);
                o.position = pos;
                o.sessile_anchored = false;
                o.expr.muscle = o.expr.muscle.max(0.35);
                o.action_vec = [0.65, 0.08 * if k_i % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0];
                o.refresh_biomech_cache();
                dry_web += 1;
            } else if has_webs && wet_web < 4 {
                let pos = [0.05 * (wet_web as f64), 0.03 * (wet_web as f64), wet_z];
                o.cell = wet_cell;
                o.mechanics.translate([
                    pos[0] - o.position[0],
                    pos[1] - o.position[1],
                    pos[2] - o.position[2],
                ]);
                o.position = pos;
                o.sessile_anchored = false;
                o.expr.muscle = o.expr.muscle.max(0.35);
                o.action_vec = [0.65, 0.08 * if k_i % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0];
                o.refresh_biomech_cache();
                wet_web += 1;
            } else if is_legged && dry_leg < 4 {
                let pos = [0.06 * (dry_leg as f64), -0.04 * (dry_leg as f64), dry_leg_z];
                o.cell = dry_cell;
                o.mechanics.translate([
                    pos[0] - o.position[0],
                    pos[1] - o.position[1],
                    pos[2] - o.position[2],
                ]);
                o.position = pos;
                o.sessile_anchored = false;
                o.mechanics.align_legged_upright(&o.graph, 0.2 * (dry_leg as f64));
                o.expr.muscle = o.expr.muscle.max(0.35);
                o.action_vec = [0.75, 0.05 * if k_i % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0];
                o.refresh_biomech_cache();
                dry_leg += 1;
            } else if !has_webs && !is_legged && n_act >= 4 && wet_pel < 4 {
                let pos = [-0.05 * (wet_pel as f64), 0.04 * (wet_pel as f64), wet_z];
                o.cell = wet_cell;
                o.mechanics.translate([
                    pos[0] - o.position[0],
                    pos[1] - o.position[1],
                    pos[2] - o.position[2],
                ]);
                o.position = pos;
                o.sessile_anchored = false;
                o.expr.muscle = o.expr.muscle.max(0.35);
                o.action_vec = [0.65, -0.06 * if k_i % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0];
                o.refresh_biomech_cache();
                wet_pel += 1;
            } else if !has_webs && !is_legged && one_node < 4 {
                o.cell = wet_cell;
                o.position = [-0.02 * (one_node as f64), -0.02 * (one_node as f64), wet_z];
                o.nodes = 1;
                o.mechanics = sim_life::mechanics::Mechanics::default();
                o.sessile_anchored = false;
                o.refresh_biomech_cache();
                one_node += 1;
            }
        }
        assert!(
            dry_web == 4 && wet_web == 4 && dry_leg == 4 && wet_pel == 4 && one_node == 4,
            "expected all 5 solver cohort quads: dry_web={dry_web} wet_web={wet_web} dry_leg={dry_leg} wet_pel={wet_pel} one_node={one_node}"
        );
        w.life.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        assert_eq!(w.audit(), Ok(()));

        let bytes = bincode::serialize(&w).unwrap();
        let restored: World = bincode::deserialize(&bytes).unwrap();

        let mut w_scalar = restored.clone();
        w_scalar.life.simd_mode = SimdMode::Scalar;
        let mut w_sse2 = restored.clone();
        w_sse2.life.simd_mode = SimdMode::Sse2;
        let mut w_avx2_1t = restored.clone();
        w_avx2_1t.life.simd_mode = SimdMode::Avx2;
        let mut w_avx2_4t = restored.clone();
        w_avx2_4t.life.simd_mode = SimdMode::Avx2;
        let mut w_avx2_8t = restored.clone();
        w_avx2_8t.life.simd_mode = SimdMode::Avx2;
        let mut w_avx2_16t = restored;
        w_avx2_16t.life.simd_mode = SimdMode::Avx2;

        let pool_1 = sim_life::rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .stack_size(8 * 1024 * 1024)
            .build()
            .unwrap();
        let pool_4 = sim_life::rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .stack_size(8 * 1024 * 1024)
            .build()
            .unwrap();
        let pool_8 = sim_life::rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .stack_size(8 * 1024 * 1024)
            .build()
            .unwrap();
        let pool_16 = sim_life::rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .stack_size(8 * 1024 * 1024)
            .build()
            .unwrap();

        for t_step in 1..=64u64 {
            pool_1.install(|| {
                w_scalar.step().unwrap();
                w_sse2.step().unwrap();
                w_avx2_1t.step().unwrap();
            });
            pool_4.install(|| {
                w_avx2_4t.step().unwrap();
            });
            pool_8.install(|| {
                w_avx2_8t.step().unwrap();
            });
            pool_16.install(|| {
                w_avx2_16t.step().unwrap();
            });
            let h_sc = w_scalar.hash().unwrap();
            let h_s2 = w_sse2.hash().unwrap();
            let h_a1 = w_avx2_1t.hash().unwrap();
            let h_a4 = w_avx2_4t.hash().unwrap();
            let h_a8 = w_avx2_8t.hash().unwrap();
            let h_a16 = w_avx2_16t.hash().unwrap();
            assert_eq!(h_s2, h_sc, "SSE2 vs Scalar World::hash diverged at tick {}", w_scalar.tick);
            assert_eq!(h_a1, h_sc, "AVX2-1T vs Scalar World::hash diverged at tick {}", w_scalar.tick);
            assert_eq!(h_a4, h_sc, "AVX2-4T vs Scalar World::hash diverged at tick {}", w_scalar.tick);
            assert_eq!(h_a8, h_sc, "AVX2-8T vs Scalar World::hash diverged at tick {}", w_scalar.tick);
            assert_eq!(h_a16, h_sc, "AVX2-16T vs Scalar World::hash diverged at tick {}", w_scalar.tick);
            if t_step % 8 == 0 {
                assert_eq!(w_avx2_4t.audit(), Ok(()));
                assert_eq!(w_avx2_8t.audit(), Ok(()));
            }
            if t_step == 32 {
                let re_rt = |src: &World, mode: SimdMode| -> World {
                    let b = bincode::serialize(src).unwrap();
                    let mut out: World = bincode::deserialize(&b).unwrap();
                    out.life.simd_mode = mode;
                    out
                };
                w_scalar = re_rt(&w_scalar, SimdMode::Scalar);
                w_sse2 = re_rt(&w_sse2, SimdMode::Sse2);
                w_avx2_1t = re_rt(&w_avx2_1t, SimdMode::Avx2);
                w_avx2_4t = re_rt(&w_avx2_4t, SimdMode::Avx2);
                w_avx2_8t = re_rt(&w_avx2_8t, SimdMode::Avx2);
                w_avx2_16t = re_rt(&w_avx2_16t, SimdMode::Avx2);
            }
        }
    }

    #[test]
    fn saturated_benchmark_retains_full_population_across_72_ticks() {
        let mut w =
            World::new_saturated_benchmark(CANONICAL_SEED, protocol::FREE_CAP, protocol::SESSILE_CAP)
                .unwrap();
        let seeded = w.seed_viral_strains(2).unwrap();
        assert_eq!(seeded.len(), 2);
        assert_ne!(seeded[0], seeded[1], "expected two distinct seeded strains");
        let check_strains_active = |world: &World, stage: &str| {
            let sea = world.geo.sea_level_m(world.tick);
            for &sid in &seeded {
                let active_single_host = world.patho.hosts.values().any(|h| {
                    h.infections
                        .iter()
                        .flatten()
                        .any(|inf| inf.strain_id == sid && !inf.latent && inf.load_umol >= 4)
                });
                assert!(
                    active_single_host,
                    "{stage}: seeded viral strain {sid} lacked non-latent single-host >=4 umol intracellular infection"
                );
                let mut marine_field_mass = 0i64;
                for c in 0..CELLS {
                    let sm = world.patho.field.strain_mass_in_cell(c, sid);
                    if sm > 0 {
                        assert!(
                            world.geo.elevation_m(c, world.tick) < sea,
                            "{stage}: strain {sid} shed particles into non-marine cell {c} (elev={} >= sea={sea})",
                            world.geo.elevation_m(c, world.tick)
                        );
                        marine_field_mass += sm;
                    }
                }
                assert!(
                    marine_field_mass > 0,
                    "{stage}: seeded viral strain {sid} had zero marine extracellular particle mass"
                );
            }
            for c in 0..CELLS {
                if world.patho.field.cell_mass(c) > 0 {
                    assert!(
                        world.geo.elevation_m(c, world.tick) < sea,
                        "{stage}: viral particles found in non-marine cell {c} (elev={} >= sea={sea})",
                        world.geo.elevation_m(c, world.tick)
                    );
                }
            }
        };
        check_strains_active(&w, "tick 0");

        let mut min_free = w.life.organisms.len();
        let mut min_sessile = w.life.sessile_flora.len();
        let mut all_deaths = Vec::new();
        for t in 1..=72u64 {
            w.step().unwrap();
            if t == 8 {
                check_strains_active(&w, "post-warmup tick 8");
            }
            min_free = min_free.min(w.life.organisms.len());
            min_sessile = min_sessile.min(w.life.sessile_flora.len());
            for rec in &w.last_step_deaths {
                let env = w.env_buf[rec.cell % CELLS];
                all_deaths.push((
                    rec.tick,
                    rec.id,
                    rec.cell,
                    rec.cause,
                    rec.biomass,
                    env.is_vent,
                    env.elevation_m,
                    env.sea_level_m,
                    env.temperature_k,
                ));
            }
        }
        check_strains_active(&w, "post-sample tick 72");

        let details = format!(
            "min_free={} final_free={} min_sessile={} final_sessile={} spores={} predation_deaths={} lysis_deaths={} deaths={:?}",
            min_free,
            w.life.organisms.len(),
            min_sessile,
            w.life.sessile_flora.len(),
            w.life.spores.len(),
            w.life.predation_deaths,
            w.patho.total_deaths_lysis,
            all_deaths,
        );
        assert!(min_free >= protocol::FREE_CAP, "free dip: {details}");
        assert!(
            w.life.organisms.len() >= protocol::FREE_CAP,
            "final free dip: {details}"
        );
        assert_eq!(min_sessile, protocol::SESSILE_CAP, "sessile dip: {details}");
        assert_eq!(
            w.life.sessile_flora.len(),
            protocol::SESSILE_CAP,
            "final sessile dip: {details}"
        );
        assert_eq!(w.audit(), Ok(()));
    }

    #[test]
    fn fuse_vab_xpbd_stays_active_after_scoped_tracing_guard() {
        run_in_isolated_tracing_process(
            "tests::fuse_vab_xpbd_stays_active_after_scoped_tracing_guard",
            || {
                struct EnableAllTracing;
                impl tracing::Subscriber for EnableAllTracing {
                    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                        true
                    }
                    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
                        Some(tracing::level_filters::LevelFilter::TRACE)
                    }
                    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                        tracing::span::Id::from_u64(1)
                    }
                    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
                    fn record_follows_from(
                        &self,
                        _span: &tracing::span::Id,
                        _follows: &tracing::span::Id,
                    ) {
                    }
                    fn event(&self, _event: &tracing::Event<'_>) {}
                    fn enter(&self, _span: &tracing::span::Id) {}
                    fn exit(&self, _span: &tracing::span::Id) {}
                }

                let mut w = World::new_saturated_benchmark(CANONICAL_SEED, 64, 256).unwrap();
                w.life.profile_p1_diag_enabled = true;

                let traced_fuse_before = w.life.profile_p1_diag.fuse_vab_xpbd_ticks;
                let traced_ticks_before = w.life.profile_p1_diag.ticks;
                tracing::subscriber::with_default(EnableAllTracing, || {
                    for _ in 0..2 {
                        w.step().unwrap();
                    }
                });
                assert_eq!(
                    w.life.profile_p1_diag.ticks - traced_ticks_before,
                    2,
                    "expected 2 diag ticks recorded under scoped tracing subscriber"
                );
                assert_eq!(
                    w.life.profile_p1_diag.fuse_vab_xpbd_ticks - traced_fuse_before,
                    0,
                    "fused XPBD path must stay disabled while tracing spans are enabled"
                );

                let fuse_before = w.life.profile_p1_diag.fuse_vab_xpbd_ticks;
                let ticks_before = w.life.profile_p1_diag.ticks;
                for _ in 0..8 {
                    w.step().unwrap();
                }
                assert_eq!(w.life.profile_p1_diag.ticks - ticks_before, 8);
                assert_eq!(
                    w.life.profile_p1_diag.fuse_vab_xpbd_ticks - fuse_before,
                    8,
                    "fused XPBD path failed to resume after scoped tracing subscriber dropped"
                );
            },
        );
    }

    #[test]
    fn patho_env_refreshes_on_field_cadence_and_emits_single_field_span() {
        run_in_isolated_tracing_process(
            "tests::patho_env_refreshes_on_field_cadence_and_emits_single_field_span",
            || {
                use std::sync::atomic::{AtomicU64, Ordering};
                use tracing::span::{Attributes, Id, Record};
                use tracing::{Event, Metadata, Subscriber};

                let mut w = World::new(CANONICAL_SEED).unwrap();
                assert!(w.patho_env_valid);
                w.patho_env_buf[0].uv_transmittance = -1.0;
                w.refresh_env(1);
                assert_eq!(
                    w.patho_env_buf[0].uv_transmittance, -1.0,
                    "patho_env_buf refreshed prematurely off field cadence"
                );
                w.refresh_env(PATHO_FIELD_CADENCE_TICKS);
                assert!(
                    (0.0..=1.0).contains(&w.patho_env_buf[0].uv_transmittance),
                    "patho_env_buf did not refresh on field cadence {}: got {}",
                    PATHO_FIELD_CADENCE_TICKS,
                    w.patho_env_buf[0].uv_transmittance
                );

                let mut wf = World::new(CANONICAL_SEED).unwrap();
                let (cell_f, _) = test_prep_deep_world(&mut wf);
                let mut s_f =
                    sim_patho::MobileStrain::new_excised(0, 0, 0x1122_3344_5566_7788, 0, [None, None]);
                s_f.hijack_rate = 0.0;
                let sid_f = wf.patho.arena.insert_custom(s_f).unwrap();
                let m_dep = wf.life.bed_detritus(cell_f).min(200);
                assert!(m_dep >= 200);
                wf.life.debit_bed_detritus(cell_f, m_dep);
                let ov = wf
                    .patho
                    .field
                    .deposit_from_pool(
                        Pool::Detritus,
                        cell_f,
                        sid_f,
                        m_dep,
                        &mut wf.ledger,
                        Some(&mut wf.patho.arena),
                    )
                    .unwrap();
                assert_eq!(ov, 0);
                assert!(wf.patho.field.total_mass() > 0);
                wf.tick = 0;

                struct CadenceSpanCounter {
                    next_id: AtomicU64,
                    hosts_spans: AtomicU64,
                    field_spans: AtomicU64,
                }
                impl Subscriber for CadenceSpanCounter {
                    fn enabled(&self, _: &Metadata<'_>) -> bool {
                        true
                    }
                    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
                        Some(tracing::level_filters::LevelFilter::TRACE)
                    }
                    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
                        match attrs.metadata().name() {
                            "patho_hosts" => {
                                self.hosts_spans.fetch_add(1, Ordering::Relaxed);
                            }
                            "patho_field" => {
                                self.field_spans.fetch_add(1, Ordering::Relaxed);
                            }
                            _ => {}
                        }
                        Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
                    }
                    fn record(&self, _: &Id, _: &Record<'_>) {}
                    fn record_follows_from(&self, _: &Id, _: &Id) {}
                    fn event(&self, _: &Event<'_>) {}
                    fn enter(&self, _: &Id) {}
                    fn exit(&self, _: &Id) {}
                }

                let sub = std::sync::Arc::new(CadenceSpanCounter {
                    next_id: AtomicU64::new(1),
                    hosts_spans: AtomicU64::new(0),
                    field_spans: AtomicU64::new(0),
                });
                let n_ticks = 2 * PATHO_FIELD_CADENCE_TICKS.max(PATHO_HOST_CADENCE_TICKS);
                wf.patho_env_buf[0].uv_transmittance = -1.0;
                tracing::subscriber::with_default(sub.clone(), || {
                    for k in 1..=n_ticks {
                        wf.step().unwrap();
                        if k == PATHO_FIELD_CADENCE_TICKS {
                            assert!(
                                (0.0..=1.0).contains(&wf.patho_env_buf[0].uv_transmittance),
                                "live step did not refresh patho_env_buf on field tick {k}"
                            );
                        }
                    }
                });
                assert_eq!(
                    sub.hosts_spans.load(Ordering::Relaxed),
                    n_ticks / PATHO_HOST_CADENCE_TICKS
                );
                assert_eq!(
                    sub.field_spans.load(Ordering::Relaxed),
                    n_ticks / PATHO_FIELD_CADENCE_TICKS,
                    "duplicate patho_field span detected"
                );
                assert_eq!(wf.patho_host_updates_run, n_ticks / PATHO_HOST_CADENCE_TICKS);
                assert_eq!(wf.patho_field_updates_run, n_ticks / PATHO_FIELD_CADENCE_TICKS);
                assert_eq!(wf.audit(), Ok(()));
            },
        );
    }

    #[test]
    fn refresh_env_chem_only_is_bit_identical_to_full_refresh_env() {
        let mut w_fast = World::new_saturated_benchmark(CANONICAL_SEED, 256, 256).unwrap();
        let mut w_full = w_fast.clone();
        w_full.env_full_tick = None;
        for _ in 0..16 {
            w_fast.step().unwrap();
            let next_t = w_full.tick + 1;
            w_full.env_full_tick = None;
            w_full.step().unwrap();
            assert_eq!(w_fast.tick, next_t);
            assert_eq!(w_fast.env_buf.len(), CELLS);
            assert_eq!(w_full.env_buf.len(), CELLS);
            for c in 0..CELLS {
                let a = &w_fast.env_buf[c];
                let b = &w_full.env_buf[c];
                assert_eq!(a.elevation_m.to_bits(), b.elevation_m.to_bits(), "cell {c} elev");
                assert_eq!(a.sea_level_m.to_bits(), b.sea_level_m.to_bits(), "cell {c} sea");
                assert_eq!(a.temperature_k.to_bits(), b.temperature_k.to_bits(), "cell {c} temp");
                assert_eq!(a.vent_temp_k.to_bits(), b.vent_temp_k.to_bits(), "cell {c} vtemp");
                assert_eq!(a.par.to_bits(), b.par.to_bits(), "cell {c} par");
                assert_eq!(a.uv_transmittance.to_bits(), b.uv_transmittance.to_bits(), "cell {c} uv");
                assert_eq!(a.current_uv[0].to_bits(), b.current_uv[0].to_bits(), "cell {c} cu0");
                assert_eq!(a.current_uv[1].to_bits(), b.current_uv[1].to_bits(), "cell {c} cu1");
                assert_eq!(a.rain_umol_day, b.rain_umol_day, "cell {c} rain");
                assert_eq!(a.runoff_umol_day, b.runoff_umol_day, "cell {c} runoff");
                assert_eq!(a.is_vent, b.is_vent, "cell {c} vent");
                assert_eq!(a.local_np_norm.to_bits(), b.local_np_norm.to_bits(), "cell {c} npn");
                assert_eq!(a.ocean_omega.to_bits(), b.ocean_omega.to_bits(), "cell {c} omega");
                assert_eq!(a.water_viscosity_pas.to_bits(), b.water_viscosity_pas.to_bits(), "cell {c} mu");
                assert_eq!(a.local_o2_umol, b.local_o2_umol, "cell {c} o2u");
                assert_eq!(a.local_co2_umol, b.local_co2_umol, "cell {c} co2u");
                assert_eq!(a.local_h2s_umol, b.local_h2s_umol, "cell {c} h2su");
                assert_eq!(a.local_np_umol, b.local_np_umol, "cell {c} npu");
                assert_eq!(a.local_o2_norm.to_bits(), b.local_o2_norm.to_bits(), "cell {c} o2n");
                assert_eq!(a.local_h2s_norm.to_bits(), b.local_h2s_norm.to_bits(), "cell {c} h2sn");
                let pa = &w_fast.patho_env_buf[c];
                let pb = &w_full.patho_env_buf[c];
                assert_eq!(
                    pa.uv_transmittance.to_bits(),
                    pb.uv_transmittance.to_bits(),
                    "cell {c} patho uv"
                );
                assert_eq!(
                    pa.temperature_k.to_bits(),
                    pb.temperature_k.to_bits(),
                    "cell {c} patho temp"
                );
                assert_eq!(
                    pa.flow_speed_ms.to_bits(),
                    pb.flow_speed_ms.to_bits(),
                    "cell {c} patho flow"
                );
            }
            assert_eq!(w_fast.hash().unwrap(), w_full.hash().unwrap());
        }
        assert_eq!(w_fast.env_chem_only_hits, 2);
    }

    #[test]
    fn refresh_env_chem_only_tracks_thermal_weather_routing_commit_and_cryo_ramp() {
        let assert_world_env_parity = |wa: &World, wb: &World, label: &str| {
            assert_eq!(wa.env_buf.len(), CELLS);
            assert_eq!(wb.env_buf.len(), CELLS);
            for c in 0..CELLS {
                let a = &wa.env_buf[c];
                let b = &wb.env_buf[c];
                assert_eq!(a.sea_level_m.to_bits(), b.sea_level_m.to_bits(), "{label} cell {c} sea");
                assert_eq!(a.temperature_k.to_bits(), b.temperature_k.to_bits(), "{label} cell {c} temp");
                assert_eq!(a.vent_temp_k.to_bits(), b.vent_temp_k.to_bits(), "{label} cell {c} vtemp");
                assert_eq!(a.rain_umol_day, b.rain_umol_day, "{label} cell {c} rain");
                assert_eq!(a.runoff_umol_day, b.runoff_umol_day, "{label} cell {c} runoff");
                assert_eq!(
                    wa.patho_env_buf[c].uv_transmittance.to_bits(),
                    wb.patho_env_buf[c].uv_transmittance.to_bits(),
                    "{label} cell {c} patho uv"
                );
            }
            assert_eq!(wa.hash().unwrap(), wb.hash().unwrap(), "{label} hash mismatch");
        };

        // 1. Settle through tick 9, then mutate thermal offset and weather_enabled via settled path.
        let mut w_fast = World::new(CANONICAL_SEED).unwrap();
        w_fast.life.mutations_enabled = false;
        w_fast.advance(8).unwrap();
        w_fast.set_local_thermal_offset_k(CELLS / 2, 3.0);
        let mut w_full = w_fast.clone();
        for k in 9..=18 {
            w_fast.step().unwrap();
            w_full.env_full_tick = None;
            w_full.step().unwrap();
            assert_world_env_parity(&w_fast, &w_full, &format!("thermal tick {k}"));
        }

        // Call refresh_l2_now on a settled non-64 tick while weather_enabled == true.
        assert!(w_fast.geo.weather_enabled);
        w_fast.geo.refresh_l2_now(999_999);
        w_full.geo.refresh_l2_now(999_999);
        for k in 19..=26 {
            w_fast.step().unwrap();
            w_full.env_full_tick = None;
            w_full.step().unwrap();
            assert_world_env_parity(&w_fast, &w_full, &format!("refresh_l2_now tick {k}"));
        }

        // Toggle weather_enabled on a non-64 settled tick and step across ticks 27..=34.
        w_fast.geo.weather_enabled = !w_fast.geo.weather_enabled;
        w_full.geo.weather_enabled = w_fast.geo.weather_enabled;
        for k in 27..=34 {
            w_fast.step().unwrap();
            w_full.env_full_tick = None;
            w_full.step().unwrap();
            assert_world_env_parity(&w_fast, &w_full, &format!("weather toggle tick {k}"));
        }

        // 2. Step an empty-organism world across real Geo L3 routing (STRIDE + ROUTE_DELAY) and Cryo
        // commit (STRIDE + ICE_DELAY) with weather_enabled = false so has_pending_commit capture is tested live.
        let mut wc_fast = World::new(77).unwrap();
        let drained: Vec<_> = wc_fast.life.organisms.drain(..).collect();
        for o in drained {
            if o.biomass > 0 {
                wc_fast
                    .ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                    .unwrap();
                wc_fast.life.deposit_bed_detritus(o.cell % CELLS, o.biomass);
            }
        }
        wc_fast.geo.weather_enabled = false;
        let base_t = 8 * protocol::DAY;
        wc_fast.tick = base_t - 2;
        wc_fast.geo.last_tick = wc_fast.tick;
        wc_fast.env_full_tick = None;
        let mut wc_full = wc_fast.clone();

        // Cross STRIDE (launches Routing commit +2048, Cryo commit +8192), step through both commits + 32 ticks.
        for step_i in 0..(8192 + 32) {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
            if wc_fast.tick % 8 <= 1 {
                assert_world_env_parity(&wc_fast, &wc_full, &format!("routing+cryo step {step_i}"));
            }
        }

        // Now cell_precip is populated after DAY L3 climate: enable weather and advance until geometry is
        // genuinely settled and chem-only hits are firing at t % 64 == 16.
        wc_fast.geo.weather_enabled = true;
        wc_full.geo.weather_enabled = true;
        let hits0 = wc_fast.env_chem_only_hits;
        let mut reached_settled = false;
        for step_i in 0..8400 {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
            if wc_fast.tick % 8 <= 1 {
                assert_world_env_parity(&wc_fast, &wc_full, &format!("pre_l2_settle {step_i}"));
            }
            if wc_fast.tick % 64 == 16
                && (wc_fast.tick + 1) % protocol::DAY != 0
                && wc_fast.env_full_tick == Some(wc_fast.tick)
                && wc_fast.geo.is_geom_settled(wc_fast.tick)
                && wc_fast.env_chem_only_hits > hits0
            {
                reached_settled = true;
                break;
            }
        }
        assert!(reached_settled, "world never reached settled chem-only cadence after Cryo commit");

        // 3a. Direct refresh_l2_now on a settled non-64 tick must bypass chem-only shortcut and update rain.
        let rain_before_l2: Vec<i64> = wc_fast.env_buf.iter().map(|e| e.rain_umol_day).collect();
        let hits_pre = wc_fast.env_chem_only_hits;
        wc_fast.geo.refresh_l2_now(999_999);
        wc_full.geo.refresh_l2_now(999_999);
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        assert_eq!(wc_fast.tick % 64, 17);
        assert_eq!(
            wc_fast.env_chem_only_hits, hits_pre,
            "refresh_l2_now must force full refresh rather than chem-only hit"
        );
        assert_world_env_parity(&wc_fast, &wc_full, "post_day_settled_refresh_l2_now");
        assert!(
            wc_fast
                .env_buf
                .iter()
                .zip(rain_before_l2.iter())
                .any(|(e, &r0)| e.rain_umol_day != r0),
            "refresh_l2_now must measurably update rain_umol_day across settled refresh"
        );

        // 3b. Swapping Geo clones refreshed ONCE with DIFFERENT phases must never collide on L2 cache key.
        let mut geo_a = wc_fast.geo.clone();
        let mut geo_b = wc_fast.geo.clone();
        geo_a.refresh_l2_now(777_777);
        geo_b.refresh_l2_now(888_888);
        wc_fast.geo = geo_a.clone();
        wc_full.geo = geo_a;
        for _ in 0..7 {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
            assert_world_env_parity(&wc_fast, &wc_full, "pre_swap_l2_a");
        }
        assert_eq!(wc_fast.tick % 64, 24);
        assert_eq!(wc_fast.env_full_tick, Some(wc_fast.tick));
        assert!(wc_fast.geo.is_geom_settled(wc_fast.tick));
        geo_b.last_tick = wc_fast.geo.last_tick;
        let rain_before_swap: Vec<i64> = wc_fast.env_buf.iter().map(|e| e.rain_umol_day).collect();
        let hits_before_swap = wc_fast.env_chem_only_hits;
        wc_fast.geo = geo_b.clone();
        wc_full.geo = geo_b;
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        assert_eq!(wc_fast.tick % 64, 25);
        assert_eq!(
            wc_fast.env_chem_only_hits, hits_before_swap,
            "swapped same-count different-phase Geo clone must force full refresh"
        );
        assert_world_env_parity(&wc_fast, &wc_full, "post_swap_different_phase_l2");
        assert!(
            wc_fast
                .env_buf
                .iter()
                .zip(rain_before_swap.iter())
                .any(|(e, &r0)| e.rain_umol_day != r0),
            "swapped different-phase Geo clone must measurably update rain_umol_day"
        );

        // 3c. Swapping two cloned Geo instances with identical edit counts (`elev_rev` bumped once each)
        //     but distinct cell elevations must still invalidate `World::env_buf`.
        let elev_cell = 0usize;
        let mut geo_e1 = wc_fast.geo.clone();
        let mut geo_e2 = wc_fast.geo.clone();
        geo_e1.shift_cell_elevation_um_for_test(elev_cell, 500_000);
        geo_e2.shift_cell_elevation_um_for_test(elev_cell, -500_000);
        assert_ne!(geo_e1.elev_rev(), geo_e2.elev_rev());
        wc_fast.geo = geo_e1.clone();
        wc_full.geo = geo_e1;
        while !wc_fast.geo.is_geom_settled(wc_fast.tick)
            || wc_fast.env_full_tick != Some(wc_fast.tick)
            || (wc_fast.tick + 1) % 8 != 1
            || (wc_fast.tick + 1) % 64 == 0
            || (wc_fast.tick + 1) % protocol::DAY == 0
        {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        assert_world_env_parity(&wc_fast, &wc_full, "pre_swap_same_count_elev");
        let elev_e1 = wc_fast.geo.elevation_m(elev_cell, wc_fast.tick + 1);
        geo_e2.last_tick = wc_fast.geo.last_tick;
        let elev_e2 = geo_e2.elevation_m(elev_cell, wc_fast.tick + 1);
        assert!((elev_e1 - elev_e2).abs() > 0.5);
        let hits_before_elev_swap = wc_fast.env_chem_only_hits;
        wc_fast.geo = geo_e2.clone();
        wc_full.geo = geo_e2;
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        assert_eq!(wc_fast.tick % 8, 1);
        assert_eq!(
            wc_fast.env_chem_only_hits, hits_before_elev_swap,
            "swapped same-count different-elevation Geo clone must force full refresh"
        );
        assert_world_env_parity(&wc_fast, &wc_full, "post_swap_same_count_diff_elev");
        assert!(
            (wc_fast.env_buf[elev_cell].elevation_m - elev_e2).abs() < 1e-6,
            "env_buf must reflect second clone's elevation ({elev_e2}) rather than first ({elev_e1})"
        );

        // 3d. Swapping two cloned Geo instances that diverge across an ordinary DAY boundary
        //     (different atmospheric CO2 updating `cell_temp`, with identical `elev_rev`,
        //     `l2_content_key`, `sea_level_m`, and `par`) must invalidate `World::env_buf` &
        //     `patho_env_buf` on DAY + 1, and direct `pub temps` edits must also invalidate.
        while wc_fast.tick % protocol::DAY != protocol::DAY - 1 {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        assert_world_env_parity(&wc_fast, &wc_full, "pre_3d_day_boundary");
        let mut w_co2_warm = wc_fast.clone();
        w_co2_warm.env_full_tick = None;
        let mantle_co2 = w_co2_warm.ledger.amount(Pool::Mantle, Species::Co2);
        let boost = (mantle_co2 / 2).max(1_000_000_000_000).min(mantle_co2);
        w_co2_warm
            .ledger
            .transfer(Pool::Mantle, Pool::Air, Species::Co2, boost)
            .unwrap();
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        w_co2_warm.step().unwrap();
        assert_eq!(wc_fast.tick % protocol::DAY, 0);
        assert_eq!(wc_fast.tick, w_co2_warm.tick);
        let day_t = wc_fast.tick;
        assert!(wc_fast.geo.is_geom_settled(day_t));
        assert!(w_co2_warm.geo.is_geom_settled(day_t));
        assert_eq!(wc_fast.geo.elev_rev(), w_co2_warm.geo.elev_rev());
        assert_ne!(wc_fast.geo.env_rev(), w_co2_warm.geo.env_rev());
        assert_eq!(wc_fast.geo.l2_content_key(), w_co2_warm.geo.l2_content_key());
        assert_eq!(
            wc_fast.geo.sea_level_m(day_t + 1).to_bits(),
            w_co2_warm.geo.sea_level_m(day_t + 1).to_bits()
        );
        assert_eq!(
            wc_fast.geo.par(day_t + 1).to_bits(),
            w_co2_warm.geo.par(day_t + 1).to_bits()
        );
        let t1 = wc_fast.geo.cell_temperature_k(0);
        let t2 = w_co2_warm.geo.cell_temperature_k(0);
        assert!(
            (t2 - t1).abs() > 1.0e-4,
            "divergent atmospheric CO2 across DAY must measurably diverge cell_temp ({t1} vs {t2})"
        );
        let geo_c1 = wc_fast.geo.clone();
        let geo_c2 = w_co2_warm.geo.clone();
        let hits_before_3d = wc_fast.env_chem_only_hits;
        wc_fast.geo = geo_c2.clone();
        wc_full.geo = geo_c2.clone();
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        assert_eq!(wc_fast.tick % 8, 1);
        assert_eq!(
            wc_fast.env_chem_only_hits, hits_before_3d,
            "swapped CO2-diverged Geo clone across DAY boundary must force full refresh"
        );
        assert_world_env_parity(&wc_fast, &wc_full, "post_3d_co2_climate_swap");
        assert!(
            (wc_fast.env_buf[0].temperature_k - t2).abs() < 1e-6,
            "env_buf[0].temperature_k ({}) must match swapped clone ({t2})",
            wc_fast.env_buf[0].temperature_k
        );

        // Advance to DAY + PATHO_FIELD_CADENCE_TICKS (next patho field cadence tick `t % 16 == 0`)
        // and confirm `patho_env_buf` also reflects the swapped climate temperature cleanly.
        while wc_fast.tick < day_t + PATHO_FIELD_CADENCE_TICKS {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        assert_eq!(wc_fast.tick % PATHO_FIELD_CADENCE_TICKS, 0);
        assert_world_env_parity(&wc_fast, &wc_full, "post_3d_day_plus_patho_cadence");
        assert!(
            (wc_fast.patho_env_buf[0].temperature_k - t2).abs() < 1e-6,
            "patho_env_buf[0].temperature_k ({}) must match swapped clone ({t2}) at DAY + {}",
            wc_fast.patho_env_buf[0].temperature_k,
            PATHO_FIELD_CADENCE_TICKS
        );

        // Also test off-cadence Geo clone swaps across DAY + 2..=7 (where env_buf is populated
        // and no live event is active): the very first swapped tick must refresh both env_buf
        // and patho_env_buf immediately instead of serving stale cached temperatures.
        while wc_fast.tick % 8 != 1 {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        assert!(!wc_fast.geo.events.has_live_work(wc_fast.tick + 1));
        assert_eq!(wc_fast.env_buf.len(), CELLS);
        wc_fast.geo = geo_c1.clone();
        wc_full.geo = geo_c1.clone();
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        assert_eq!(wc_fast.tick % 8, 2);
        assert!(
            (wc_fast.env_buf[0].temperature_k - t1).abs() < 1e-6,
            "off-cadence t%8==2 env_buf[0].temperature_k ({}) must match swapped clone c1 ({t1})",
            wc_fast.env_buf[0].temperature_k
        );
        assert!(
            (wc_fast.patho_env_buf[0].temperature_k - t1).abs() < 1e-6,
            "off-cadence t%8==2 patho_env_buf[0].temperature_k ({}) must match swapped clone c1 ({t1})",
            wc_fast.patho_env_buf[0].temperature_k
        );
        assert_world_env_parity(&wc_fast, &wc_full, "post_3d_offcadence_t2_swap_to_c1");

        while wc_fast.tick % 8 != 4 {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        assert!(!wc_fast.geo.events.has_live_work(wc_fast.tick + 1));
        wc_fast.geo = geo_c2.clone();
        wc_full.geo = geo_c2.clone();
        for expected_mod in 5..=7 {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
            assert_eq!(wc_fast.tick % 8, expected_mod);
            assert!(
                (wc_fast.env_buf[0].temperature_k - t2).abs() < 1e-6,
                "off-cadence t%8=={expected_mod} env_buf[0] ({}) must match swapped clone c2 ({t2})",
                wc_fast.env_buf[0].temperature_k
            );
            assert!(
                (wc_fast.patho_env_buf[0].temperature_k - t2).abs() < 1e-6,
                "off-cadence t%8=={expected_mod} patho_env_buf[0] ({}) must match swapped clone c2 ({t2})",
                wc_fast.patho_env_buf[0].temperature_k
            );
            assert_world_env_parity(&wc_fast, &wc_full, "post_3d_offcadence_t5_7_swap_to_c2");
        }

        // Low-luminosity fork regression (`world-server` multiplies `geo.solar_factor` directly):
        // an off-cadence `t % 8 == 2` step after cloning and scaling `solar_factor *= 0.75` must
        // refresh `env_buf.par` immediately instead of holding stale parent PAR through tick 7.
        while wc_fast.tick % 8 != 1 {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        assert!(!wc_fast.geo.events.has_live_work(wc_fast.tick + 1));
        assert!(wc_fast.geo.is_geom_settled(wc_fast.tick + 1));
        let pre_par = wc_fast.env_buf[0].par;
        let mut geo_low_lum = wc_fast.geo.clone();
        geo_low_lum.solar_factor *= 0.75;
        wc_fast.geo = geo_low_lum.clone();
        wc_full.geo = geo_low_lum;
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        assert_eq!(wc_fast.tick % 8, 2);
        assert!(
            (wc_fast.env_buf[0].par - pre_par * 0.75).abs() < 1e-6,
            "off-cadence t%8==2 env_buf[0].par ({}) must match 0.75x solar_factor ({})",
            wc_fast.env_buf[0].par,
            pre_par * 0.75
        );
        assert!(wc_fast.env_buf[0].par < pre_par * 0.8);
        assert_world_env_parity(&wc_fast, &wc_full, "post_3d_offcadence_t2_solar_factor_fork");

        // 3d(a). Off-cadence `t % 8 == 2` `set_local_thermal_offset_k` warm-vs-deserialized
        // parity + immediate `ThermalPulse` invalidation of `patho_env_buf`.
        while wc_fast.tick % 8 != 1
            || wc_fast.geo.events.has_live_work(wc_fast.tick + 1)
            || !wc_fast.geo.is_geom_settled(wc_fast.tick + 1)
            || (wc_fast.tick + 1) % 64 == 0
            || (wc_fast.tick + 1) % protocol::DAY == 0
        {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        {
            let probe_cell = (0..CELLS)
                .find(|&c| wc_fast.env_buf[c].temperature_k > 250.0 && wc_fast.env_buf[c].temperature_k < 340.0)
                .unwrap_or(0);
            let mut wc_warm = wc_fast.clone();
            let pre_temp = wc_warm.env_buf[probe_cell].temperature_k;
            let base_off = wc_warm.local_thermal_offset_k()[probe_cell];
            let new_off = (base_off + 2.0).clamp(-10.0, 12.0);
            let applied_delta = new_off - base_off;
            assert!(applied_delta.abs() > 0.5);
            wc_warm.set_local_thermal_offset_k(probe_cell, new_off);
            assert!(
                !wc_warm.patho_env_valid && wc_warm.env_full_tick.is_none(),
                "set_local_thermal_offset_k must invalidate both env_full_tick and patho_env_valid"
            );
            let warm_bytes = bincode::serialize(&wc_warm).unwrap();
            let mut wc_deser: World = bincode::deserialize(&warm_bytes).unwrap();
            wc_warm.step().unwrap();
            wc_deser.step().unwrap();
            assert_eq!(wc_warm.tick % 8, 2);
            let expected_temp = (pre_temp + applied_delta).clamp(245.0, 360.0);
            assert!(
                (wc_warm.env_buf[probe_cell].temperature_k - expected_temp).abs() < 1e-6,
                "warm off-cadence t%8==2 env_buf temp {} vs expected {expected_temp}",
                wc_warm.env_buf[probe_cell].temperature_k
            );
            assert!(
                (wc_warm.patho_env_buf[probe_cell].temperature_k - expected_temp).abs() < 1e-6,
                "warm off-cadence t%8==2 patho_env_buf temp {} vs expected {expected_temp}",
                wc_warm.patho_env_buf[probe_cell].temperature_k
            );
            for c in 0..CELLS {
                assert_eq!(
                    wc_warm.patho_env_buf[c].temperature_k.to_bits(),
                    wc_deser.patho_env_buf[c].temperature_k.to_bits(),
                    "off-cadence t%8==2 patho_env_buf mismatch at cell {c}"
                );
            }
            assert_world_env_parity(&wc_warm, &wc_deser, "post_3d_offcadence_t2_thermal_offset_deser");
            assert_eq!(wc_warm.hash().unwrap(), wc_deser.hash().unwrap());

            assert_ne!(wc_warm.tick % PATHO_FIELD_CADENCE_TICKS, 0);
            let tp_pre = wc_warm.patho_env_buf[probe_cell].temperature_k;
            wc_warm
                .apply_physical_probe(probe_cell, PhysicalProbeKind::ThermalPulse, 0.4)
                .unwrap();
            assert!(wc_warm.patho_env_valid);
            let tp_expected = (tp_pre + 1.0).clamp(245.0, 360.0);
            assert!(
                (wc_warm.patho_env_buf[probe_cell].temperature_k - tp_expected).abs() < 1e-6,
                "ThermalPulse off-cadence must immediately update patho_env_buf ({} vs {tp_expected})",
                wc_warm.patho_env_buf[probe_cell].temperature_k
            );
            assert!(
                (wc_warm.env_buf[probe_cell].temperature_k - tp_expected).abs() < 1e-6,
                "ThermalPulse off-cadence must immediately update env_buf ({} vs {tp_expected})",
                wc_warm.env_buf[probe_cell].temperature_k
            );
        }

        // 3d(b). Non-drained live terrestrial organism `t % 8 == 2` `geo_diverged` parity.
        {
            let mut w_terr_fast = wc_fast.clone();
            let mut g_c1_sync = geo_c1.clone();
            g_c1_sync.last_tick = w_terr_fast.tick;
            w_terr_fast.geo = g_c1_sync;
            let land_cell = (0..CELLS)
                .max_by(|&a, &b| {
                    w_terr_fast
                        .geo
                        .elevation_m(a, w_terr_fast.tick)
                        .total_cmp(&w_terr_fast.geo.elevation_m(b, w_terr_fast.tick))
                })
                .unwrap_or(0);
            if w_terr_fast.life.terrestrial_cell().is_none() {
                if w_terr_fast.life.individual_count() >= protocol::FREE_CAP {
                    w_terr_fast.life.organisms.truncate(64);
                }
                let terr_t = w_terr_fast.tick;
                w_terr_fast
                    .life
                    .install_terrestrial_fixture(&mut w_terr_fast.ledger, terr_t, land_cell)
                    .unwrap();
            }
            w_terr_fast.step().unwrap();
            while w_terr_fast.tick % 8 != 1
                || w_terr_fast.env_full_tick.is_none()
                || w_terr_fast.geo.events.has_live_work(w_terr_fast.tick + 1)
                || !w_terr_fast.geo.is_geom_settled(w_terr_fast.tick + 1)
                || (w_terr_fast.tick + 1) % 64 == 0
                || (w_terr_fast.tick + 1) % protocol::DAY == 0
            {
                w_terr_fast.step().unwrap();
            }
            assert!(w_terr_fast.life.terrestrial_cell().is_some());
            assert!(!w_terr_fast.life.organisms.is_empty());
            let t_prev_cell0 = w_terr_fast.env_buf[0].temperature_k;
            assert!((t_prev_cell0 - t1).abs() < 1e-6);
            let mut w_terr_full = w_terr_fast.clone();
            let mut g_c2_sync = geo_c2.clone();
            g_c2_sync.last_tick = w_terr_fast.tick;
            w_terr_fast.geo = g_c2_sync.clone();
            w_terr_full.geo = g_c2_sync;
            w_terr_full.env_full_tick = None;
            w_terr_fast.step().unwrap();
            w_terr_full.step().unwrap();
            assert_eq!(w_terr_fast.tick % 8, 2);
            assert!(w_terr_fast.life.terrestrial_cell().is_some());
            assert!(!w_terr_fast.life.organisms.is_empty());
            let t_swapped_cell0 = w_terr_fast.geo.cell_temperature_k(0);
            assert!((t_swapped_cell0 - t_prev_cell0).abs() > 1.0e-4);
            assert!(
                (w_terr_fast.env_buf[0].temperature_k - t_swapped_cell0).abs() < 1e-6,
                "terrestrial t%8==2 env_buf[0] {} vs {t_swapped_cell0}",
                w_terr_fast.env_buf[0].temperature_k
            );
            assert!(
                (w_terr_fast.patho_env_buf[0].temperature_k - t_swapped_cell0).abs() < 1e-6,
                "terrestrial t%8==2 patho_env_buf[0] {} vs {t_swapped_cell0}",
                w_terr_fast.patho_env_buf[0].temperature_k
            );
            assert_world_env_parity(&w_terr_fast, &w_terr_full, "post_3d_terr_t2_geo_diverged");
            assert_eq!(w_terr_fast.hash().unwrap(), w_terr_full.hash().unwrap());
        }

        // 3d(c). Settled `t % 8 == 0` `env_full_hits` invariance when unchanged,
        // followed by `geo.temps[0]` edit incrementing `env_full_hits` by 1 and shifting temp by +0.25 K.
        while (wc_fast.tick + 1) % 8 != 0
            || (wc_fast.tick + 1) % 64 == 0
            || (wc_fast.tick + 1) % protocol::DAY == 0
            || !wc_fast.geo.is_geom_settled(wc_fast.tick + 1)
            || !wc_fast.env_full_tick.is_some_and(|p| {
                (wc_fast.tick + 1) / 64 == p / 64
                    && (wc_fast.tick + 1) / protocol::DAY == p / protocol::DAY
                    && wc_fast.geo.is_geom_settled(p)
            })
        {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        let full_before_settled = wc_fast.env_full_hits;
        let chem_before_settled = wc_fast.env_chem_only_hits;
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        assert_eq!(wc_fast.tick % 8, 0);
        assert_eq!(
            wc_fast.env_full_hits, full_before_settled,
            "settled t%8==0 must not trigger refresh_env"
        );
        assert_eq!(
            wc_fast.env_chem_only_hits, chem_before_settled,
            "settled t%8==0 uses count_hit=false"
        );
        assert_world_env_parity(&wc_fast, &wc_full, "post_3d_settled_t8_unchanged");

        while (wc_fast.tick + 1) % 8 != 0
            || (wc_fast.tick + 1) % 64 == 0
            || (wc_fast.tick + 1) % protocol::DAY == 0
            || !wc_fast.geo.is_geom_settled(wc_fast.tick + 1)
            || !wc_fast.env_full_tick.is_some_and(|p| {
                (wc_fast.tick + 1) / 64 == p / 64
                    && (wc_fast.tick + 1) / protocol::DAY == p / protocol::DAY
                    && wc_fast.geo.is_geom_settled(p)
            })
        {
            wc_fast.step().unwrap();
            wc_full.env_full_tick = None;
            wc_full.step().unwrap();
        }
        let band_mean_before = wc_fast.geo.temperature_k();
        let temp_before_pub = wc_fast.env_buf[0].temperature_k;
        let full_before_pub = wc_fast.env_full_hits;
        let hits_before_pub_t = wc_fast.env_chem_only_hits;
        wc_fast.geo.temps[0] += 0.25;
        wc_full.geo.temps[0] += 0.25;
        wc_fast.step().unwrap();
        wc_full.env_full_tick = None;
        wc_full.step().unwrap();
        assert_eq!(wc_fast.tick % 8, 0);
        assert_eq!(
            wc_fast.env_chem_only_hits, hits_before_pub_t,
            "direct pub Geo::temps mutation must bypass chem_only_t8_ok"
        );
        assert_eq!(
            wc_fast.env_full_hits,
            full_before_pub + 1,
            "direct pub Geo::temps mutation must increment env_full_hits by 1"
        );
        assert!(wc_fast.geo.temperature_k() > band_mean_before);
        // `Geo::cell_temp` is private and only projected from band `Geo::temps` on L3 `DAY` ticks;
        // `geo_array_hashes` still invalidates the cache mid-day (`env_full_hits == full_before_pub + 1`).
        assert_eq!(wc_fast.env_buf[0].temperature_k.to_bits(), temp_before_pub.to_bits());
        assert_world_env_parity(&wc_fast, &wc_full, "post_3d_pub_temps_edit");
    }

    #[test]
    fn finalize_lethal_patho_deaths_is_atomic_on_water_failure_and_continues() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        assert!(w.life.organisms.len() >= 4);
        w.life.organisms.truncate(4);
        let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
        let specs = [(120i64, 500i64, 1_000i64), (80, 50, 500), (0, 400, 700), (90, 60, 300)];
        for (o, (bio, wat, atp)) in w.life.organisms.iter_mut().zip(specs) {
            o.biomass = bio;
            o.body_water_umol = wat;
            o.atp_uj = atp;
            *o.autotrophic_stock_mut() = 0.0;
        }
        let target_org = 120 + 80 + 0 + 90;
        let cur_liv_org = w.ledger.amount(Pool::Living, Species::Organic);
        assert!(cur_liv_org >= target_org);
        if cur_liv_org > target_org {
            w.ledger
                .transfer(
                    Pool::Living,
                    Pool::Detritus,
                    Species::Organic,
                    cur_liv_org - target_org,
                )
                .unwrap();
        }
        let cur_liv_wat = w.ledger.amount(Pool::Living, Species::Water);
        if cur_liv_wat > 50 {
            w.ledger
                .transfer(Pool::Living, Pool::Fresh, Species::Water, cur_liv_wat - 50)
                .unwrap();
        } else if cur_liv_wat < 50 {
            w.ledger
                .transfer(Pool::Ocean, Pool::Living, Species::Water, 50 - cur_liv_wat)
                .unwrap();
        }

        let totals_before = w.ledger.totals();
        let sum_bio_before: i128 = w.life.organisms.iter().map(|o| i128::from(o.biomass)).sum();
        let sum_wat_before: i128 = w
            .life
            .organisms
            .iter()
            .map(|o| i128::from(o.body_water_umol))
            .sum();
        let sum_atp_before: i128 = w.life.organisms.iter().map(|o| i128::from(o.atp_uj)).sum();
        let bio_gap_before = sum_bio_before - i128::from(w.ledger.amount(Pool::Living, Species::Organic));
        let water_gap_before = sum_wat_before - i128::from(w.ledger.amount(Pool::Living, Species::Water));
        let energy_before = sum_atp_before + w.life.spent_uj;
        let det_before = w.ledger.amount(Pool::Detritus, Species::Organic);
        let fresh_before = w.ledger.amount(Pool::Fresh, Species::Water);
        let spent_before = w.life.spent_uj;
        let deaths_before = w.life.deaths;
        let cell_id1 = w.life.organisms[1].cell % CELLS;
        let cell_det_before = w.life.cell_detritus().to_vec();
        let cell_det_sum_before: i128 = cell_det_before.iter().map(|&v| i128::from(v)).sum();

        let err = w.finalize_lethal_patho_deaths(
            w.tick,
            vec![
                (0, DeathCause::ViralLysis),
                (1, DeathCause::Autoimmune),
                (2, DeathCause::ViralLysis),
            ],
        );
        assert_eq!(err, Some("stock out of range"));

        assert_eq!(w.ledger.totals(), totals_before);
        let find_org = |id: u64| {
            w.life
                .organisms
                .iter()
                .find(|o| o.id == id)
                .map(|o| (o.biomass, o.body_water_umol, o.atp_uj))
        };
        assert_eq!(find_org(ids[0]), Some((120, 500, 1_000)));
        assert_eq!(find_org(ids[1]), None);
        assert_eq!(find_org(ids[2]), Some((0, 400, 700)));
        assert_eq!(find_org(ids[3]), Some((90, 60, 300)));

        assert_eq!(w.life.deaths, deaths_before + 1);
        assert_eq!(w.last_step_deaths.len(), 1);
        assert_eq!(w.last_step_deaths[0].id, ids[1]);
        assert_eq!(w.ledger.amount(Pool::Detritus, Species::Organic) - det_before, 80);
        assert_eq!(w.ledger.amount(Pool::Fresh, Species::Water) - fresh_before, 50);
        assert_eq!(w.life.spent_uj - spent_before, 500);
        assert_eq!(
            w.life
                .cell_detritus()
                .iter()
                .map(|&v| i128::from(v))
                .sum::<i128>()
                - cell_det_sum_before,
            80
        );
        assert_eq!(
            w.life.cell_detritus()[cell_id1] - cell_det_before[cell_id1],
            80
        );
        for c in 0..CELLS {
            if c != cell_id1 {
                assert_eq!(w.life.cell_detritus()[c], cell_det_before[c]);
            }
        }

        let sum_bio_after: i128 = w.life.organisms.iter().map(|o| i128::from(o.biomass)).sum();
        let sum_wat_after: i128 = w
            .life
            .organisms
            .iter()
            .map(|o| i128::from(o.body_water_umol))
            .sum();
        let sum_atp_after: i128 = w.life.organisms.iter().map(|o| i128::from(o.atp_uj)).sum();
        assert_eq!(
            sum_bio_after - i128::from(w.ledger.amount(Pool::Living, Species::Organic)),
            bio_gap_before
        );
        assert_eq!(
            sum_wat_after - i128::from(w.ledger.amount(Pool::Living, Species::Water)),
            water_gap_before
        );
        assert_eq!(sum_atp_after + w.life.spent_uj, energy_before);

        // Wave 26 Astra #2: `on_host_death_split` failure rolls back that failing host's death
        // atomically while continuing to finalize later valid deaths.
        let mut w2 = World::new(CANONICAL_SEED).unwrap();
        w2.life.organisms.truncate(2);
        let id_a = w2.life.organisms[0].id;
        let id_b = w2.life.organisms[1].id;
        w2.life.organisms[0].biomass = 100;
        *w2.life.organisms[0].autotrophic_stock_mut() = 0.0;
        w2.life.organisms[0].atp_uj = 250;
        w2.life.organisms[1].biomass = 60;
        *w2.life.organisms[1].autotrophic_stock_mut() = 0.0;
        w2.life.organisms[1].atp_uj = 150;
        let cur2 = w2.ledger.amount(Pool::Living, Species::Organic);
        if cur2 > 160 {
            w2.ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, cur2 - 160)
                .unwrap();
        }
        let sids = w2.seed_viral_strains(1).unwrap();
        assert_eq!(sids.len(), 1);
        let part_all = w2.ledger.amount(Pool::Particles, Species::Organic);
        assert!(part_all > 0);
        w2.ledger
            .transfer(Pool::Particles, Pool::Detritus, Species::Organic, part_all)
            .unwrap();
        let has_mass = |id| {
            w2.patho.hosts.get(&id).is_some_and(|h| {
                h.infections.iter().any(|s| s.is_some()) || h.microbiome_mass_i128() > 0
            })
        };
        let a_has = has_mass(id_a);
        let b_has = has_mass(id_b);
        assert_ne!(
            a_has, b_has,
            "expected exactly one host with viral/microbiome mass"
        );
        let (inf_idx, clean_idx, infected_id, clean_id) = if a_has {
            (0usize, 1usize, id_a, id_b)
        } else {
            (1usize, 0usize, id_b, id_a)
        };
        let inf_org = &w2.life.organisms[inf_idx];
        let inf_snap = (inf_org.biomass, inf_org.body_water_umol, inf_org.atp_uj);
        let clean_org = &w2.life.organisms[clean_idx];
        let clean_snap = (
            clean_org.biomass,
            clean_org.body_water_umol,
            clean_org.atp_uj,
        );
        let clean_cell = clean_org.cell % CELLS;
        let hosts2_snap = w2.patho.hosts.clone();
        let field2_snap = w2.patho.field.clone();
        let live2_before = w2.ledger.amount(Pool::Living, Species::Organic);
        let det2_before = w2.ledger.amount(Pool::Detritus, Species::Organic);
        let part2_before = w2.ledger.amount(Pool::Particles, Species::Organic);
        let cell_det2_before = w2.life.cell_detritus().to_vec();
        let spent2_before = w2.life.spent_uj;
        let deaths2_before = (w2.life.deaths, w2.processed_deaths, w2.last_step_deaths.len());
        let order = vec![
            (inf_idx, DeathCause::Autoimmune),
            (clean_idx, DeathCause::Autoimmune),
        ];
        let err2 = w2.finalize_lethal_patho_deaths(w2.tick, order);
        assert_eq!(err2, Some("invalid transfer"));
        assert_eq!(w2.life.organisms.len(), 1);
        let rem = &w2.life.organisms[0];
        assert_eq!(rem.id, infected_id);
        assert_eq!((rem.biomass, rem.body_water_umol, rem.atp_uj), inf_snap);
        let mut expected_hosts2 = hosts2_snap;
        expected_hosts2.remove(&clean_id);
        assert_eq!(w2.patho.hosts, expected_hosts2);
        assert_eq!(w2.patho.field, field2_snap);
        assert_eq!(
            live2_before - w2.ledger.amount(Pool::Living, Species::Organic),
            clean_snap.0
        );
        assert_eq!(
            w2.ledger.amount(Pool::Detritus, Species::Organic) - det2_before,
            clean_snap.0
        );
        assert_eq!(
            w2.ledger.amount(Pool::Particles, Species::Organic),
            part2_before
        );
        for c in 0..CELLS {
            let expected = cell_det2_before[c] + if c == clean_cell { clean_snap.0 } else { 0 };
            assert_eq!(w2.life.cell_detritus()[c], expected);
        }
        assert_eq!(w2.last_step_deaths.len(), deaths2_before.2 + 1);
        assert_eq!(w2.last_step_deaths.last().unwrap().id, clean_id);
        assert_eq!(w2.life.deaths, deaths2_before.0 + 1);
        assert_eq!(w2.processed_deaths, deaths2_before.1 + 1);
        assert_eq!(w2.life.spent_uj - spent2_before, i128::from(clean_snap.2));
    }

    #[test]
    fn on_host_death_split_is_atomic_on_partial_failure() {
        // Case 1: first `Particles -> Detritus` debit (`decay = 30`) fits inside `Pool::Particles = 45`,
        // second debit (`microbiome = 20`) fails with `invalid transfer` -> full rollback & zero orphan credit.
        let mut w = World::new(CANONICAL_SEED).unwrap();
        assert!(!w.life.organisms.is_empty());
        w.life.organisms.truncate(1);
        let host_id = w.life.organisms[0].id;
        let cell = 0usize;
        w.life.organisms[0].cell = cell;
        w.life.organisms[0].biomass = 100;
        *w.life.organisms[0].autotrophic_stock_mut() = 0.0;
        w.life.organisms[0].body_water_umol = 0;
        w.life.organisms[0].atp_uj = 250;
        let cur_live = w.ledger.amount(Pool::Living, Species::Organic);
        if cur_live > 100 {
            w.ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, cur_live - 100)
                .unwrap();
        }
        let sid = w
            .patho
            .arena
            .insert_excised(w.tick, 0xAAAA_BBBB_CCCC_DDDD, 0x1111_2222_3333_4444, [None, None])
            .unwrap();
        let mut hstate = sim_patho::HostPathoState::default();
        hstate.infections[0] = Some(sim_patho::ActiveInfection {
            strain_id: sid,
            load_umol: 40,
            latent: false,
            age_ticks: 1,
        });
        hstate.microbiome[0] = (1, 20);
        w.patho.hosts.insert(host_id, hstate);
        w.patho.arena.inc_active_hosts(sid);

        // Fill arena to STRAIN_CAP with active strains and run coalescent pruning so
        // `has_unpruned_extinct` becomes `Some(false)`, verifying rollback does not
        // prematurely flip it back to `Some(true)`.
        let mut fill_idx = 0u64;
        while let Some(dummy_sid) = w.patho.arena.insert_excised(
            w.tick,
            0xBEEF_0000_0000_0000u64.wrapping_add(fill_idx),
            0xCAFE_0000_0000_0000u64.wrapping_add(fill_idx),
            [None, None],
        ) {
            w.patho.arena.inc_active_hosts(dummy_sid);
            fill_idx += 1;
        }
        w.patho.arena.prune_coalescent(w.tick);
        assert_eq!(w.patho.arena.active_count(), protocol::STRAIN_CAP);
        assert_eq!(w.patho.arena.has_unpruned_extinct_cached(), Some(false));

        // Deliberately fund Pool::Particles at 45 against 60 (40 + 20) host stock to exercise
        // mid-cleanup debit failure in `on_host_death_split`.
        let p_cur = w.ledger.amount(Pool::Particles, Species::Organic);
        if p_cur < 45 {
            w.ledger
                .transfer(Pool::Detritus, Pool::Particles, Species::Organic, 45 - p_cur)
                .unwrap();
        } else if p_cur > 45 {
            w.ledger
                .transfer(Pool::Particles, Pool::Detritus, Species::Organic, p_cur - 45)
                .unwrap();
        }

        let ledger_snap = w.ledger.clone();
        let hosts_snap = w.patho.hosts.clone();
        let field_snap = w.patho.field.clone();
        let arena_snap = w.patho.arena.clone();
        let arena_unpruned_snap = w.patho.arena.has_unpruned_extinct_cached();
        assert_eq!(arena_unpruned_snap, Some(false));
        let lysis_snap = w.patho.total_deaths_lysis;
        let auto_snap = w.patho.total_deaths_autoimmune;

        let direct_err =
            w.patho
                .on_host_death_split(host_id, cell, DeathCause::Autoimmune, &mut w.ledger);
        assert_eq!(direct_err, Err("invalid transfer"));
        assert_eq!(w.ledger, ledger_snap);
        assert_eq!(w.patho.hosts, hosts_snap);
        assert_eq!(w.patho.field, field_snap);
        assert_eq!(w.patho.arena, arena_snap);
        assert_eq!(
            w.patho.arena.has_unpruned_extinct_cached(),
            arena_unpruned_snap
        );
        assert_eq!(w.patho.total_deaths_lysis, lysis_snap);
        assert_eq!(w.patho.total_deaths_autoimmune, auto_snap);

        let cell_det_before: Vec<i64> = (0..CELLS)
            .map(|c| w.life.cell_detritus().get(c).copied().unwrap_or(0))
            .collect();
        let deaths_before = (
            w.life.deaths,
            w.processed_deaths,
            w.last_step_deaths.len(),
            w.life.spent_uj,
        );
        let fin_err = w.finalize_lethal_patho_deaths(w.tick, vec![(0, DeathCause::Autoimmune)]);
        assert_eq!(fin_err, Some("invalid transfer"));
        assert_eq!(
            w.ledger, ledger_snap,
            "failed on_host_death_split must roll back Living, Detritus, and Particles atomically"
        );
        for c in 0..CELLS {
            assert_eq!(
                w.life.cell_detritus().get(c).copied().unwrap_or(0),
                cell_det_before[c],
                "cell {c} detritus changed on atomic rollback"
            );
        }
        assert_eq!(w.life.organisms.len(), 1);
        assert_eq!(w.life.organisms[0].id, host_id);
        assert_eq!(
            (
                w.life.organisms[0].biomass,
                w.life.organisms[0].body_water_umol,
                w.life.organisms[0].atp_uj,
            ),
            (100, 0, 250)
        );
        assert_eq!(
            (
                w.life.deaths,
                w.processed_deaths,
                w.last_step_deaths.len(),
                w.life.spent_uj,
            ),
            deaths_before
        );
        assert_eq!(w.patho.hosts, hosts_snap);
        assert_eq!(w.patho.field, field_snap);
        assert_eq!(w.patho.arena, arena_snap);
        assert_eq!(
            w.patho.arena.has_unpruned_extinct_cached(),
            arena_unpruned_snap
        );
        assert_eq!(w.patho.total_deaths_lysis, lysis_snap);
        assert_eq!(w.patho.total_deaths_autoimmune, auto_snap);

        // Case 2: Case-C eviction debit (`10` umol) fits in `Pool::Particles = 15`,
        // followed by failing `decay` debit (`60` umol) -> complete rollback of cell slots & arena.
        let mut w3 = World::new(CANONICAL_SEED).unwrap();
        let live3 = w3.ledger.amount(Pool::Living, Species::Organic);
        assert!(live3 >= 200);
        w3.ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, 200)
            .unwrap();
        let mut sids = Vec::with_capacity(sim_patho::MAX_CELL_STRAINS + 1);
        for k in 0..=sim_patho::MAX_CELL_STRAINS {
            let s = w3
                .patho
                .arena
                .insert_excised(
                    w3.tick,
                    0x1000_u64.wrapping_add(k as u64),
                    0x2000_u64.wrapping_add(k as u64),
                    [None, None],
                )
                .unwrap();
            sids.push(s);
        }
        for &s in &sids[..sim_patho::MAX_CELL_STRAINS] {
            w3.patho
                .field
                .deposit_from_pool(
                    Pool::Detritus,
                    0,
                    s,
                    10,
                    &mut w3.ledger,
                    Some(&mut w3.patho.arena),
                )
                .unwrap();
        }
        let s_host = sids[sim_patho::MAX_CELL_STRAINS];
        let mut h3 = sim_patho::HostPathoState::default();
        h3.infections[0] = Some(sim_patho::ActiveInfection {
            strain_id: s_host,
            load_umol: 80,
            latent: false,
            age_ticks: 1,
        });
        w3.patho.hosts.insert(999_001, h3);
        w3.patho.arena.inc_active_hosts(s_host);
        let p3 = w3.ledger.amount(Pool::Particles, Species::Organic);
        assert!(p3 >= 15);
        if p3 > 15 {
            w3.ledger
                .transfer(Pool::Particles, Pool::Detritus, Species::Organic, p3 - 15)
                .unwrap();
        }

        let led3_snap = w3.ledger.clone();
        let hosts3_snap = w3.patho.hosts.clone();
        let field3_snap = w3.patho.field.clone();
        let arena3_snap = w3.patho.arena.clone();
        let arena3_unpruned_snap = w3.patho.arena.has_unpruned_extinct_cached();
        let res3 = w3
            .patho
            .on_host_death_split(999_001, 0, DeathCause::Autoimmune, &mut w3.ledger);
        assert_eq!(res3, Err("invalid transfer"));
        assert_eq!(w3.ledger, led3_snap);
        assert_eq!(w3.patho.hosts, hosts3_snap);
        assert_eq!(w3.patho.field, field3_snap);
        assert_eq!(w3.patho.arena, arena3_snap);
        assert_eq!(
            w3.patho.arena.has_unpruned_extinct_cached(),
            arena3_unpruned_snap
        );
        assert_eq!(w3.patho.total_deaths_lysis, 0);
        assert_eq!(w3.patho.total_deaths_autoimmune, 0);

        // Cases 3-6: malformed host data (dangling strain_id, non-positive load, overflowing or
        // negative microbiome) and u64::MAX death-counter overflow must reject before mutating state.
        let setup_single_host_case = |particles_target: i64| {
            let mut wc = World::new(CANONICAL_SEED).unwrap();
            let cur_p = wc.ledger.amount(Pool::Particles, Species::Organic);
            if cur_p < particles_target {
                let live_avail = wc.ledger.amount(Pool::Living, Species::Organic);
                let move_live = (particles_target - cur_p).min(live_avail);
                if move_live > 0 {
                    wc.ledger
                        .transfer(Pool::Living, Pool::Particles, Species::Organic, move_live)
                        .unwrap();
                }
                let rem = particles_target - wc.ledger.amount(Pool::Particles, Species::Organic);
                if rem > 0 {
                    wc.ledger
                        .transfer(Pool::Detritus, Pool::Particles, Species::Organic, rem)
                        .unwrap();
                }
            } else if cur_p > particles_target {
                wc.ledger
                    .transfer(
                        Pool::Particles,
                        Pool::Detritus,
                        Species::Organic,
                        cur_p - particles_target,
                    )
                    .unwrap();
            }
            let sid = wc
                .patho
                .arena
                .insert_excised(
                    wc.tick,
                    0xAAAA_5555_0001_0002,
                    0x1111_2222_3333_4444,
                    [None, None],
                )
                .unwrap();
            (wc, sid)
        };

        // Case 3: dangling nonzero strain_id absent from arena.
        {
            let (mut wc, _sid) = setup_single_host_case(25);
            let mut h = sim_patho::HostPathoState::default();
            h.infections[0] = Some(sim_patho::ActiveInfection {
                strain_id: 987_654,
                load_umol: 25,
                latent: false,
                age_ticks: 1,
            });
            wc.patho.hosts.insert(888_003, h);
            let led_s = wc.ledger.clone();
            let h_s = wc.patho.hosts.clone();
            let f_s = wc.patho.field.clone();
            let a_s = wc.patho.arena.clone();
            let u_s = wc.patho.arena.has_unpruned_extinct_cached();
            assert_eq!(
                wc.patho
                    .on_host_death_split(888_003, 0, DeathCause::ViralLysis, &mut wc.ledger),
                Err("dangling host strain_id not in arena")
            );
            assert_eq!(wc.ledger, led_s);
            assert_eq!(wc.patho.hosts, h_s);
            assert_eq!(wc.patho.field, f_s);
            assert_eq!(wc.patho.arena, a_s);
            assert_eq!(wc.patho.arena.has_unpruned_extinct_cached(), u_s);
            assert_eq!(wc.patho.total_deaths_lysis, 0);
            assert_eq!(
                wc.patho.audit(&wc.ledger),
                Err("dangling host strain_id not in arena")
            );
            wc.patho.hosts.remove(&888_003);
            wc.ledger
                .transfer(Pool::Particles, Pool::Detritus, Species::Organic, 25)
                .unwrap();
            assert_eq!(wc.patho.audit(&wc.ledger), Ok(()));
        }

        // Case 4: negative/non-positive infection load (100 and -10 with 90 particles).
        {
            let (mut wc, sid) = setup_single_host_case(90);
            let mut h = sim_patho::HostPathoState::default();
            h.infections[0] = Some(sim_patho::ActiveInfection {
                strain_id: sid,
                load_umol: 100,
                latent: false,
                age_ticks: 1,
            });
            h.infections[1] = Some(sim_patho::ActiveInfection {
                strain_id: sid,
                load_umol: -10,
                latent: false,
                age_ticks: 1,
            });
            wc.patho.hosts.insert(888_004, h);
            wc.patho.arena.inc_active_hosts(sid);
            wc.patho.arena.inc_active_hosts(sid);
            let led_s = wc.ledger.clone();
            let h_s = wc.patho.hosts.clone();
            let f_s = wc.patho.field.clone();
            let a_s = wc.patho.arena.clone();
            let u_s = wc.patho.arena.has_unpruned_extinct_cached();
            assert_eq!(
                wc.patho
                    .on_host_death_split(888_004, 0, DeathCause::Autoimmune, &mut wc.ledger),
                Err("non-positive active infection load")
            );
            assert_eq!(wc.ledger, led_s);
            assert_eq!(wc.patho.hosts, h_s);
            assert_eq!(wc.patho.field, f_s);
            assert_eq!(wc.patho.arena, a_s);
            assert_eq!(wc.patho.arena.has_unpruned_extinct_cached(), u_s);
            assert_eq!(wc.patho.total_deaths_autoimmune, 0);
        }

        // Case 5: overflowing microbiome `[i64::MAX, 1, 0, 0]` and negative slot `[10, -1, 0, 0]`.
        {
            let (mut wc, _sid) = setup_single_host_case(50);
            let mut h = sim_patho::HostPathoState::default();
            h.microbiome = [(1, i64::MAX), (2, 1), (0, 0), (0, 0)];
            wc.patho.hosts.insert(888_005, h);
            let led_s = wc.ledger.clone();
            let h_s = wc.patho.hosts.clone();
            let f_s = wc.patho.field.clone();
            let a_s = wc.patho.arena.clone();
            let u_s = wc.patho.arena.has_unpruned_extinct_cached();
            assert_eq!(
                wc.patho
                    .on_host_death_split(888_005, 0, DeathCause::Autoimmune, &mut wc.ledger),
                Err("microbiome mass overflow")
            );
            assert_eq!(wc.ledger, led_s);
            assert_eq!(wc.patho.hosts, h_s);
            assert_eq!(wc.patho.field, f_s);
            assert_eq!(wc.patho.arena, a_s);
            assert_eq!(wc.patho.arena.has_unpruned_extinct_cached(), u_s);

            let mut h_neg = sim_patho::HostPathoState::default();
            h_neg.microbiome = [(1, 10), (2, -1), (0, 0), (0, 0)];
            wc.patho.hosts.insert(888_006, h_neg);
            let h_s2 = wc.patho.hosts.clone();
            assert_eq!(
                wc.patho
                    .on_host_death_split(888_006, 0, DeathCause::Autoimmune, &mut wc.ledger),
                Err("negative host microbiome mass")
            );
            assert_eq!(wc.ledger, led_s);
            assert_eq!(wc.patho.hosts, h_s2);
            assert_eq!(wc.patho.field, f_s);
            assert_eq!(wc.patho.arena, a_s);
            assert_eq!(wc.patho.arena.has_unpruned_extinct_cached(), u_s);
        }

        // Case 6: `u64::MAX` death-counter overflow on present & absent host paths.
        {
            let (mut wc, sid) = setup_single_host_case(100);
            wc.patho.total_deaths_autoimmune = u64::MAX;
            wc.patho.total_deaths_lysis = u64::MAX;
            let mut h = sim_patho::HostPathoState::default();
            h.infections[0] = Some(sim_patho::ActiveInfection {
                strain_id: sid,
                load_umol: 20,
                latent: false,
                age_ticks: 1,
            });
            wc.patho.hosts.insert(888_007, h);
            wc.patho.arena.inc_active_hosts(sid);
            let led_s = wc.ledger.clone();
            let h_s = wc.patho.hosts.clone();
            let f_s = wc.patho.field.clone();
            let a_s = wc.patho.arena.clone();
            let u_s = wc.patho.arena.has_unpruned_extinct_cached();
            assert_eq!(
                wc.patho
                    .on_host_death_split(888_007, 0, DeathCause::Autoimmune, &mut wc.ledger),
                Err("autoimmune death counter overflow")
            );
            assert_eq!(
                wc.patho
                    .on_host_death_split(999_999, 0, DeathCause::ViralLysis, &mut wc.ledger),
                Err("lysis death counter overflow")
            );
            assert_eq!(wc.ledger, led_s);
            assert_eq!(wc.patho.hosts, h_s);
            assert_eq!(wc.patho.field, f_s);
            assert_eq!(wc.patho.arena, a_s);
            assert_eq!(wc.patho.arena.has_unpruned_extinct_cached(), u_s);
            assert_eq!(wc.patho.total_deaths_autoimmune, u64::MAX);
            assert_eq!(wc.patho.total_deaths_lysis, u64::MAX);
        }
    }

    #[test]
    fn wave21_off_cadence_ramp_thermal_audit_and_due_job_safety() {
        let assert_full_env_cells_and_hash = |wa: &World, wb: &World, check_patho: bool, label: &str| {
            assert_eq!(wa.env_buf.len(), CELLS, "{label} wa env len");
            assert_eq!(wb.env_buf.len(), CELLS, "{label} wb env len");
            for c in 0..CELLS {
                let a = &wa.env_buf[c];
                let b = &wb.env_buf[c];
                assert_eq!(a.elevation_m.to_bits(), b.elevation_m.to_bits(), "{label} cell {c} elev");
                assert_eq!(a.sea_level_m.to_bits(), b.sea_level_m.to_bits(), "{label} cell {c} sea");
                assert_eq!(a.temperature_k.to_bits(), b.temperature_k.to_bits(), "{label} cell {c} temp");
                assert_eq!(a.vent_temp_k.to_bits(), b.vent_temp_k.to_bits(), "{label} cell {c} vtemp");
                assert_eq!(a.par.to_bits(), b.par.to_bits(), "{label} cell {c} par");
                assert_eq!(a.uv_transmittance.to_bits(), b.uv_transmittance.to_bits(), "{label} cell {c} uv");
                assert_eq!(a.current_uv[0].to_bits(), b.current_uv[0].to_bits(), "{label} cell {c} cu0");
                assert_eq!(a.current_uv[1].to_bits(), b.current_uv[1].to_bits(), "{label} cell {c} cu1");
                assert_eq!(a.rain_umol_day, b.rain_umol_day, "{label} cell {c} rain");
                assert_eq!(a.runoff_umol_day, b.runoff_umol_day, "{label} cell {c} runoff");
                assert_eq!(a.is_vent, b.is_vent, "{label} cell {c} vent");
                assert_eq!(a.local_np_norm.to_bits(), b.local_np_norm.to_bits(), "{label} cell {c} npn");
                assert_eq!(a.ocean_omega.to_bits(), b.ocean_omega.to_bits(), "{label} cell {c} omega");
                assert_eq!(a.water_viscosity_pas.to_bits(), b.water_viscosity_pas.to_bits(), "{label} cell {c} mu");
                assert_eq!(a.local_o2_umol, b.local_o2_umol, "{label} cell {c} o2u");
                assert_eq!(a.local_co2_umol, b.local_co2_umol, "{label} cell {c} co2u");
                assert_eq!(a.local_h2s_umol, b.local_h2s_umol, "{label} cell {c} h2su");
                assert_eq!(a.local_np_umol, b.local_np_umol, "{label} cell {c} npu");
                assert_eq!(a.local_o2_norm.to_bits(), b.local_o2_norm.to_bits(), "{label} cell {c} o2n");
                assert_eq!(a.local_h2s_norm.to_bits(), b.local_h2s_norm.to_bits(), "{label} cell {c} h2sn");
                if check_patho {
                    let pa = &wa.patho_env_buf[c];
                    let pb = &wb.patho_env_buf[c];
                    assert_eq!(
                        pa.uv_transmittance.to_bits(),
                        pb.uv_transmittance.to_bits(),
                        "{label} cell {c} patho uv"
                    );
                    assert_eq!(
                        pa.temperature_k.to_bits(),
                        pb.temperature_k.to_bits(),
                        "{label} cell {c} patho temp"
                    );
                    assert_eq!(
                        pa.flow_speed_ms.to_bits(),
                        pb.flow_speed_ms.to_bits(),
                        "{label} cell {c} patho flow"
                    );
                }
            }
            assert_eq!(wa.hash().unwrap(), wb.hash().unwrap(), "{label} world hash");
        };

        // 1. Mid-Cryo-ramp off-cadence `t % 8 == 2` warm vs deserialized parity.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.tick = sim_geo::STRIDE - 1;
            w.geo.last_tick = w.tick;
            w.env_full_tick = None;
            w.step().unwrap(); // launches Routing + Cryo at t = STRIDE
            let cryo_commit = w
                .geo
                .pending_commits()
                .into_iter()
                .map(|(_, c)| c)
                .max()
                .expect("Cryo commit scheduled");
            w.tick = cryo_commit - 1;
            w.geo.last_tick = w.tick;
            w.step().unwrap(); // commits Cryo (`sea_commit = cryo_commit`), t % 8 == 0
            assert_eq!(w.tick % 8, 0);
            w.step().unwrap(); // t % 8 == 1 during Cryo ramp
            let warm_bytes = bincode::serialize(&w).unwrap();
            let mut w_deser: World = bincode::deserialize(&warm_bytes).unwrap();
            w.step().unwrap(); // t % 8 == 2 while Cryo ramp active
            w_deser.step().unwrap();
            assert_eq!(w.tick % 8, 2);
            assert!(!w.geo.is_geom_settled(w.tick));
            assert_full_env_cells_and_hash(&w, &w_deser, true, "mid_cryo_ramp_t2_warm_vs_deser");
        }

        // 2. Settled off-cadence `t % 8 == 2` warm vs genuine `bincode::deserialize` parity.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.advance(8).unwrap(); // t = 8, settled
            w.step().unwrap(); // t = 9 (`t % 8 == 1`)
            assert!(w.geo.is_geom_settled(w.tick));
            let warm_bytes = bincode::serialize(&w).unwrap();
            let mut w_deser: World = bincode::deserialize(&warm_bytes).unwrap();
            w.step().unwrap(); // t = 10 (`t % 8 == 2`)
            w_deser.step().unwrap();
            assert_eq!(w.tick % 8, 2);
            assert_full_env_cells_and_hash(&w, &w_deser, false, "settled_t10_warm_vs_deser");
        }

        // 3. `set_local_thermal_offset_k` rejects NaN/inf + propagates offset into terrestrial weather
        //    + composed `solar_factor` + `ThermalPulse` updates `Life`'s gradient before `t % 8 == 2`.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let land_c = (0..CELLS)
                .find(|&c| w.geo.elevation_m(c, 0) > w.geo.sea_level_m(0) + 0.5)
                .unwrap_or(0);
            w.ledger
                .transfer(Pool::Ocean, Pool::Fresh, Species::Water, 1_000_000)
                .unwrap();
            w.life.install_terrestrial_fixture(&mut w.ledger, w.tick, land_c).unwrap();
            w.advance(9).unwrap(); // t = 9, warm & settled (`t % 8 == 1`)
            w.set_local_thermal_offset_k(0, f64::NAN);
            w.set_local_thermal_offset_k(1, f64::INFINITY);
            assert_eq!(w.audit(), Ok(()));
            assert_eq!(w.local_thermal_offset_k()[0], 0.0);
            assert_eq!(w.local_thermal_offset_k()[1], 0.0);

            // Composed edit on warm settled world: mutate `solar_factor`, then apply `ThermalPulse`
            // on terrestrial cell before quiet `t % 8 == 2`.
            let par_grad_before = w.life.debug_par_grad_hash();
            w.geo.solar_factor = 0.55;
            w.apply_physical_probe(land_c, PhysicalProbeKind::ThermalPulse, 2.0)
                .unwrap();
            let snap = bincode::serialize(&w).unwrap();
            let mut w_deser: World = bincode::deserialize(&snap).unwrap();
            w.step().unwrap(); // t = 10 (`t % 8 == 2`)
            w_deser.step().unwrap();
            let par_grad_after = w.life.debug_par_grad_hash();
            assert_ne!(
                par_grad_after, par_grad_before,
                "composed solar_factor + ThermalPulse must genuinely recompute Life par_grad on next step"
            );
            assert_eq!(
                par_grad_after,
                w_deser.life.debug_par_grad_hash(),
                "composed solar_factor + ThermalPulse must refresh Life par_grad identically to cold restore"
            );
            let warm_land_t = w.life.debug_land_temp_k().expect("terrestrial organism brain temp");
            let deser_land_t = w_deser.life.debug_land_temp_k().expect("deser terrestrial temp");
            assert_eq!(
                warm_land_t.to_bits(),
                deser_land_t.to_bits(),
                "terrestrial brain temperature must match cold deserialized env"
            );
            assert_eq!(
                warm_land_t.to_bits(),
                w.env_buf[land_c].temperature_k.to_bits(),
                "terrestrial brain temperature must match ThermalPulse env_buf exactly"
            );
        }

        // 4. `World::audit()` rejects inconsistent `geo.ice` or `geo.cell_ice`.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.geo.ice[0] += 1;
            assert_eq!(w.audit(), Err("band ice partition"));
        }

        // 5. Due failing `Geo` job preserves pending job, latches `faulted`, and survives `bincode` round-trip.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let pools = [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ];
            let mut st = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in pools {
                for sp in protocol::chemistry::ALL {
                    st[p as usize][sp as usize] = w.ledger.amount(p, sp);
                }
            }
            let per_band: i64 = 500_000_000_000_000_000;
            let total_ice_add: i64 = per_band * 6;
            st[Pool::Ice as usize][Species::Water as usize] += total_ice_add;
            w.ledger = Ledger::from_stock(st).unwrap();
            w.initial = w.ledger.totals();
            for b in (0..sim_geo::mesh::BANDS).step_by(2) {
                let b_cells: Vec<usize> = (0..CELLS).filter(|&c| mesh().band[c] == b).collect();
                let last_c = *b_cells.last().unwrap();
                let b_w: i128 = b_cells.iter().map(|&c| i128::from(mesh().weight[c])).sum();
                let mut rem = per_band;
                for &c in &b_cells {
                    let share = if c == last_c {
                        rem
                    } else {
                        ((i128::from(per_band) * i128::from(mesh().weight[c])) / b_w) as i64
                    };
                    w.geo.add_ice_for_test(b, c, share);
                    rem -= share;
                }
            }
            assert_eq!(w.audit(), Ok(()));

            w.tick = sim_geo::STRIDE - 1;
            w.geo.last_tick = w.tick;
            w.step().unwrap(); // launches Cryo job at t = STRIDE
            let cryo_commit = w
                .geo
                .pending_commits()
                .into_iter()
                .map(|(_, c)| c)
                .max()
                .expect("Cryo commit scheduled");
            assert!(w.geo.pending_commits().iter().any(|&(_l, c)| c == cryo_commit));

            // First check direct Geo does NOT drop the failing due job.
            let mut g_only = w.geo.clone();
            let mut l_only = w.ledger.clone();
            assert_eq!(
                g_only.tick_split_l2(cryo_commit, &mut l_only, |_| {}),
                Err("ice CFL requires over 64 substeps")
            );
            assert!(
                g_only.pending_commits().iter().any(|&(_l, c)| c == cryo_commit),
                "failing due job must remain queued inside Geo on error"
            );

            // Now step World to due commit tick: returns error, preserves tick & pending job, latches `faulted`,
            // and persists `faulted == true` across `bincode` serialization.
            w.tick = cryo_commit - 1;
            w.geo.last_tick = w.tick;
            assert_eq!(w.step(), Err("ice CFL requires over 64 substeps"));
            assert_eq!(w.tick, cryo_commit - 1);
            assert!(w.faulted);
            assert!(w.geo.pending_commits().iter().any(|&(_l, c)| c == cryo_commit));
            assert_eq!(w.step(), Err("world halted after prior failed step"));
            assert_eq!(w.audit(), Err("world halted after prior failed step"));

            let encoded = bincode::serialize(&w).unwrap();
            let mut decoded: World = bincode::deserialize(&encoded).unwrap();
            assert!(decoded.faulted);
            assert_eq!(decoded.step(), Err("world halted after prior failed step"));
            assert_eq!(decoded.audit(), Err("world halted after prior failed step"));
        }
    }

    #[test]
    fn wave23_due_job_atomicity_interband_ice_audit_and_ocean_chem_rev_parity() {
        // 1. Direct `Geo::tick_split_l2` and `Geo::tick` leave clock, events, weather, jobs, and ledger
        //    bit-identical when a due job fails alongside coincident live event work and `t % 64 == 0`.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let pools = [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ];
            let mut st = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in pools {
                for sp in protocol::chemistry::ALL {
                    st[p as usize][sp as usize] = w.ledger.amount(p, sp);
                }
            }
            let per_band: i64 = 500_000_000_000_000_000;
            st[Pool::Ice as usize][Species::Water as usize] += per_band * 6;
            w.ledger = Ledger::from_stock(st).unwrap();
            w.initial = w.ledger.totals();
            for b in (0..sim_geo::mesh::BANDS).step_by(2) {
                let b_cells: Vec<usize> = (0..CELLS).filter(|&c| mesh().band[c] == b).collect();
                let last_c = *b_cells.last().unwrap();
                let b_w: i128 = b_cells.iter().map(|&c| i128::from(mesh().weight[c])).sum();
                let mut rem = per_band;
                for &c in &b_cells {
                    let share = if c == last_c {
                        rem
                    } else {
                        ((i128::from(per_band) * i128::from(mesh().weight[c])) / b_w) as i64
                    };
                    w.geo.add_ice_for_test(b, c, share);
                    rem -= share;
                }
            }
            assert_eq!(w.audit(), Ok(()));

            w.tick = sim_geo::STRIDE - 1;
            w.geo.last_tick = w.tick;
            w.step().unwrap();
            let cryo_commit = w
                .geo
                .pending_commits()
                .into_iter()
                .map(|(_, c)| c)
                .max()
                .expect("Cryo commit scheduled");
            assert_eq!(cryo_commit % 64, 0);

            // Inject active event spanning `cryo_commit` + ensure weather enabled.
            w.geo.events.add_lip(cryo_commit - 128, 12);
            w.geo.weather_enabled = true;
            assert!(w.geo.events.has_live_work(cryo_commit));

            let mut g_only = w.geo.clone();
            let mut l_only = w.ledger.clone();
            let geo_before = bincode::serialize(&g_only).unwrap();
            let led_before = bincode::serialize(&l_only).unwrap();
            let last_tick_before = g_only.last_tick;
            let elev_rev_before = g_only.elev_rev();
            let env_rev_before = g_only.env_rev();
            let l2_key_before = g_only.l2_content_key();
            let jobs_len_before = g_only.pending_jobs_len();

            let mut l2_called = false;
            assert_eq!(
                g_only.tick_split_l2(cryo_commit, &mut l_only, |_| {
                    l2_called = true;
                }),
                Err("ice CFL requires over 64 substeps")
            );
            assert!(!l2_called, "on_l2 must not fire before due-job preflight");
            assert_eq!(g_only.last_tick, last_tick_before);
            assert_eq!(g_only.elev_rev(), elev_rev_before);
            assert_eq!(g_only.env_rev(), env_rev_before);
            assert_eq!(g_only.l2_content_key(), l2_key_before);
            assert_eq!(g_only.pending_jobs_len(), jobs_len_before);
            assert_eq!(bincode::serialize(&g_only).unwrap(), geo_before);
            assert_eq!(bincode::serialize(&l_only).unwrap(), led_before);

            assert_eq!(
                g_only.tick(cryo_commit, &mut l_only),
                Err("ice CFL requires over 64 substeps")
            );
            assert_eq!(bincode::serialize(&g_only).unwrap(), geo_before);
            assert_eq!(bincode::serialize(&l_only).unwrap(), led_before);
        }

        // 2. Per-band cell ice audit catches zero-sum cross-band transfer while globals match.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let pools = [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ];
            let mut st = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in pools {
                for sp in protocol::chemistry::ALL {
                    st[p as usize][sp as usize] = w.ledger.amount(p, sp);
                }
            }
            st[Pool::Ice as usize][Species::Water as usize] += 1_000;
            w.ledger = Ledger::from_stock(st).unwrap();
            w.initial = w.ledger.totals();
            let c0 = (0..CELLS).find(|&c| mesh().band[c] == 0).unwrap();
            w.geo.add_ice_for_test(0, c0, 1_000);
            assert_eq!(w.audit(), Ok(()));

            // Zero-sum inter-band move leaving global `geo.ice` and `cell_ice` sums valid.
            w.geo.ice[0] -= 1;
            w.geo.ice[1] += 1;
            let ice_ledger = i128::from(w.ledger.amount(Pool::Ice, Species::Water));
            assert_eq!(
                w.geo.ice.iter().map(|&v| i128::from(v)).sum::<i128>(),
                ice_ledger
            );
            assert_eq!(
                w.geo.cell_ice().iter().map(|&v| i128::from(v)).sum::<i128>(),
                ice_ledger
            );
            assert_eq!(w.audit(), Err("cell ice partition"));
        }

        // 3. Conserved `ocean_chem` `*_mut()` edit on warm settled `World` keeps warm vs restored
        //    `env_buf` and world hash bit-identical across off-cadence `t % 8 == 2`, `1`, and `0`.
        for (species_idx, settle_ticks, extra_steps) in [
            (0usize, 9u64, 1u64),  // o2_mut at t=9 -> step to t=10 (`t % 8 == 2`)
            (1usize, 9u64, 1u64),  // co2_mut at t=9 -> step to t=10
            (2usize, 9u64, 1u64),  // h2s_mut at t=9 -> step to t=10
            (3usize, 9u64, 1u64),  // np_mut at t=9 -> step to t=10
            (0usize, 8u64, 2u64),  // o2_mut at t=8 -> step through t=9 (`t % 8 == 1`) & t=10
            (0usize, 15u64, 3u64), // o2_mut at t=15 -> step through t=16 (`t % 8 == 0`), 17, 18
        ] {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.advance(settle_ticks).unwrap();
            let sea = w.geo.sea_level_m(w.tick);
            let wet: Vec<usize> = (0..CELLS)
                .filter(|&c| {
                    w.geo.elevation_m(c, w.tick) < sea - 1.0 && match species_idx {
                        0 => w.ocean_chem.o2()[c] > 100,
                        1 => w.ocean_chem.co2()[c] > 100,
                        2 => w.ocean_chem.h2s()[c] > 10,
                        _ => w.ocean_chem.np()[c] > 100,
                    }
                })
                .collect();
            let c0 = wet[0];
            let c1 = wet[wet.len() - 1];
            assert_ne!(c0, c1);
            let delta = match species_idx {
                0 => (w.ocean_chem.o2()[c0] / 2).max(1),
                1 => (w.ocean_chem.co2()[c0] / 2).max(1),
                2 => (w.ocean_chem.h2s()[c0] / 2).max(1),
                _ => (w.ocean_chem.np()[c0] / 2).max(1),
            };
            match species_idx {
                0 => {
                    let s = w.ocean_chem.o2_mut();
                    s[c0] -= delta;
                    s[c1] += delta;
                }
                1 => {
                    let s = w.ocean_chem.co2_mut();
                    s[c0] -= delta;
                    s[c1] += delta;
                }
                2 => {
                    let s = w.ocean_chem.h2s_mut();
                    s[c0] -= delta;
                    s[c1] += delta;
                }
                _ => {
                    let s = w.ocean_chem.np_mut();
                    s[c0] -= delta;
                    s[c1] += delta;
                }
            }
            assert_eq!(w.audit(), Ok(()));

            let snap = bincode::serialize(&w).unwrap();
            let mut w_deser: World = bincode::deserialize(&snap).unwrap();
            for _ in 0..extra_steps {
                w.step().unwrap();
                w_deser.step().unwrap();
                for c in [c0, c1] {
                    let a = &w.env_buf[c];
                    let b = &w_deser.env_buf[c];
                    assert_eq!(a.local_o2_umol, b.local_o2_umol);
                    assert_eq!(a.local_co2_umol, b.local_co2_umol);
                    assert_eq!(a.local_h2s_umol, b.local_h2s_umol);
                    assert_eq!(a.local_np_umol, b.local_np_umol);
                    assert_eq!(a.local_o2_norm.to_bits(), b.local_o2_norm.to_bits());
                    assert_eq!(a.local_h2s_norm.to_bits(), b.local_h2s_norm.to_bits());
                    assert_eq!(a.local_np_norm.to_bits(), b.local_np_norm.to_bits());
                    assert_eq!(a.ocean_omega.to_bits(), b.ocean_omega.to_bits());
                }
                assert_eq!(w.hash().unwrap(), w_deser.hash().unwrap());
            }
        }
    }

    #[test]
    fn wave24_ledger_field_env_parity_and_l2_callback_last_tick() {
        // 1. Exhaustive Ledger::transfer + field.amounts warm-vs-deserialized parity
        //    including atmospheric O2 UV transmittance across ticks 9->10, 8->9, 15->16.
        for &(warm_ticks, extra_steps, case_kind) in &[
            (9u64, 1usize, 0u8), // Air O2 -> Mantle (Astra #1 exact counterexample at t%8==2)
            (8, 1, 0),           // Air O2 -> Mantle at t%8==1
            (15, 1, 0),          // Air O2 -> Mantle at t%8==0
            (9, 1, 1),           // Ocean Cao -> Mantle (carbonate ocean_omega)
            (9, 1, 2),           // Soil Np -> Ocean (soil_np_total scaling)
            (9, 1, 3),           // Conserved swap across field.amounts[0..CELLS]
        ] {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            for _ in 0..warm_ticks {
                w.step().unwrap();
            }
            let mut baseline = w.clone();
            baseline.step().unwrap();
            let base_uv = baseline.env_buf[0].uv_transmittance;
            let base_patho_uv = baseline.patho_env_buf[0].uv_transmittance;
            let base_omega = baseline.env_buf[0].ocean_omega;
            let mut check_cell = 0usize;
            let pre_full_hits = w.env_full_hits;
            let pre_chem_hits = w.env_chem_only_hits;

            match case_kind {
                0 => {
                    let air_o2 = w.ledger.amount(Pool::Air, Species::O2);
                    assert!(air_o2 > 0);
                    w.ledger
                        .transfer(Pool::Air, Pool::Mantle, Species::O2, air_o2)
                        .unwrap();
                }
                1 => {
                    let cao = w.ledger.amount(Pool::Ocean, Species::Cao) / 2;
                    assert!(cao > 0);
                    w.ledger
                        .transfer(Pool::Ocean, Pool::Mantle, Species::Cao, cao)
                        .unwrap();
                }
                2 => {
                    let soil_np = (w.ledger.amount(Pool::Soil, Species::Np) / 2).max(1);
                    w.ledger
                        .transfer(Pool::Soil, Pool::Mantle, Species::Np, soil_np)
                        .unwrap();
                    let mut rem = soil_np;
                    for v in &mut w.field.amounts {
                        if rem == 0 {
                            break;
                        }
                        let take = (*v).min(rem);
                        *v -= take;
                        rem -= take;
                    }
                    assert_eq!(rem, 0);
                    let src = (0..CELLS).max_by_key(|&c| w.field.amounts[c]).unwrap();
                    let dst = (0..CELLS)
                        .find(|&c| c != src && baseline.env_buf[c].local_np_norm < 2.0)
                        .unwrap();
                    let take = (w.field.amounts[src] / 40).max(1);
                    assert!(w.field.amounts[src] >= take && take > 0);
                    w.field.amounts[src] -= take;
                    w.field.amounts[dst] += take;
                    check_cell = dst;
                }
                _ => {
                    let src = (0..CELLS).max_by_key(|&c| w.field.amounts[c]).unwrap();
                    let dst = (0..CELLS)
                        .find(|&c| c != src && baseline.env_buf[c].local_np_norm < 2.0)
                        .unwrap();
                    let take = (w.field.amounts[src] / 40).max(1);
                    assert!(w.field.amounts[src] >= take && take > 0);
                    w.field.amounts[src] -= take;
                    w.field.amounts[dst] += take;
                    check_cell = dst;
                }
            }
            assert_eq!(w.audit(), Ok(()));

            let snap = bincode::serialize(&w).unwrap();
            let mut w_deser: World = bincode::deserialize(&snap).unwrap();
            for _ in 0..extra_steps {
                w.step().unwrap();
                w_deser.step().unwrap();
                if warm_ticks == 8 && case_kind == 0 {
                    assert!(w.env_chem_only_hits > pre_chem_hits);
                } else {
                    assert!(w.env_full_hits > pre_full_hits);
                }
                match case_kind {
                    0 => {
                        assert_ne!(
                            w.env_buf[0].uv_transmittance.to_bits(),
                            base_uv.to_bits(),
                            "Air::O2 transfer must update warm env_buf UV transmittance"
                        );
                        assert_ne!(
                            w.patho_env_buf[0].uv_transmittance.to_bits(),
                            base_patho_uv.to_bits(),
                            "Air::O2 transfer must update warm patho_env_buf UV transmittance"
                        );
                    }
                    1 => {
                        assert_ne!(w.env_buf[0].ocean_omega.to_bits(), base_omega.to_bits());
                    }
                    2 | 3 => {
                        assert_ne!(
                            w.env_buf[check_cell].local_np_norm.to_bits(),
                            baseline.env_buf[check_cell].local_np_norm.to_bits()
                        );
                    }
                    _ => {}
                }
                for c in 0..CELLS {
                    let a = &w.env_buf[c];
                    let b = &w_deser.env_buf[c];
                    assert_eq!(a.uv_transmittance.to_bits(), b.uv_transmittance.to_bits());
                    assert_eq!(a.ocean_omega.to_bits(), b.ocean_omega.to_bits());
                    assert_eq!(a.local_np_norm.to_bits(), b.local_np_norm.to_bits());
                    assert_eq!(
                        w.patho_env_buf[c].uv_transmittance.to_bits(),
                        w_deser.patho_env_buf[c].uv_transmittance.to_bits()
                    );
                }
                assert_eq!(w.hash().unwrap(), w_deser.hash().unwrap());
            }
        }

        // 2. Geo::tick_split_l2 successful weather callback sees self.last_tick == t (64),
        //    preserving both failure atomicity (Wave 23) and successful callback semantics (Wave 24).
        let mut g = Geo::new(CANONICAL_SEED);
        let stock = sim_geo::recommended_initial_stocks(&g);
        let mut l = Ledger::from_stock(stock).unwrap();
        g.weather_enabled = true;
        for t in 1..64u64 {
            g.tick(t, &mut l).unwrap();
        }
        let mut g_ref = g.clone();
        let mut l_ref = l.clone();
        g_ref.tick(64, &mut l_ref).unwrap();

        let mut observed_tick = 0u64;
        let mut observed_orbital = Vec::new();
        let mut l2_phase_inside = 0u64;
        g.tick_split_l2(64, &mut l, |geo_cb| {
            observed_tick = geo_cb.last_tick;
            geo_cb.refresh_l2_now(geo_cb.last_tick);
            observed_orbital = geo_cb.orbital_cells(0, CELLS, &[0.0; CELLS]);
            l2_phase_inside = geo_cb.l2_phase();
        })
        .unwrap();
        assert_eq!(observed_tick, 64);
        assert_eq!(l2_phase_inside, 64);
        assert_eq!(g.last_tick, 64);
        assert_eq!(g.l2_phase(), 64);
        let post_orbital = g_ref.orbital_cells(0, CELLS, &[0.0; CELLS]);
        assert_eq!(observed_orbital.len(), CELLS);
        assert_eq!(observed_orbital, post_orbital);
    }

    #[test]
    fn wave25_patho_i128_audit_patho_uv_and_geo_rollback() {
        // 1. Astra #1 + siblings: i128 PathoWorld conservation audit rejects 2^64 wrapping sums.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            assert_eq!(w.audit(), Ok(()));
            let sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0xAAAA_5555_0001_0002, 0x1111_2222_3333_4444, [None, None])
                .unwrap();

            // 1a. Microbiome slots summing to 2^64 (wraps to 0 in i64)
            let mut h_micro = sim_patho::HostPathoState::default();
            h_micro.microbiome = [(1, i64::MAX), (2, i64::MAX), (3, 2), (0, 0)];
            w.patho.hosts.insert(999_001, h_micro);
            assert_eq!(
                w.patho.audit(&w.ledger),
                Err("patho Pool::Particles partition mismatch")
            );
            assert_eq!(w.audit(), Err("patho Pool::Particles partition mismatch"));
            w.patho.hosts.remove(&999_001);
            assert_eq!(w.audit(), Ok(()));

            // 1b. Intracellular infection loads summing to 2^64
            let mut h_intra = sim_patho::HostPathoState::default();
            h_intra.infections[0] = Some(sim_patho::ActiveInfection {
                strain_id: sid,
                load_umol: i64::MAX,
                latent: false,
                age_ticks: 0,
            });
            h_intra.infections[1] = Some(sim_patho::ActiveInfection {
                strain_id: sid,
                load_umol: i64::MAX,
                latent: false,
                age_ticks: 0,
            });
            h_intra.infections[2] = Some(sim_patho::ActiveInfection {
                strain_id: sid,
                load_umol: 2,
                latent: false,
                age_ticks: 0,
            });
            w.patho.hosts.insert(999_002, h_intra);
            assert_eq!(
                w.patho.audit(&w.ledger),
                Err("patho Pool::Particles partition mismatch")
            );
            assert_eq!(w.audit(), Err("patho Pool::Particles partition mismatch"));
            w.patho.hosts.remove(&999_002);
            assert_eq!(w.audit(), Ok(()));

            // 1c. Extracellular field slots across 3 cells summing to 2^64 with total_mass = 0
            w.patho.field.cells[0][0].strain_id = sid;
            w.patho.field.cells[0][0].mass_umol = i64::MAX;
            w.patho.field.cells[1][0].strain_id = sid;
            w.patho.field.cells[1][0].mass_umol = i64::MAX;
            w.patho.field.cells[2][0].strain_id = sid;
            w.patho.field.cells[2][0].mass_umol = 2;
            assert_eq!(
                w.patho.field.audit_standalone(&w.ledger),
                Err("particle field cached mass mismatch")
            );
            assert_eq!(
                w.patho.audit(&w.ledger),
                Err("particle field cached mass mismatch")
            );
            for c in 0..3 {
                w.patho.field.cells[c][0] = Default::default();
            }
            assert_eq!(w.audit(), Ok(()));
        }

        // 2. Sol #1: off-cadence active LIP consumes Air::O2 inside Geo::tick_split_l2;
        //    warm patho_env_buf must match deserialized+stepped and freshly refreshed copies.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            for _ in 0..9 {
                w.step().unwrap();
            }
            w.geo.trigger_lip(9);
            let air_o2_pre = w.ledger.amount(Pool::Air, Species::O2);
            let snap_pre10 = bincode::serialize(&w).unwrap();
            let mut w_deser: World = bincode::deserialize(&snap_pre10).unwrap();

            w.step().unwrap(); // t = 10 (10 % 16 != 0)
            w_deser.step().unwrap();
            let air_o2_post = w.ledger.amount(Pool::Air, Species::O2);
            assert!(air_o2_post < air_o2_pre, "LIP must consume Air::O2 at tick 10");

            let snap_post = bincode::serialize(&w).unwrap();
            let mut w_fresh: World = bincode::deserialize(&snap_post).unwrap();
            w_fresh.refresh_env(w.tick);

            for c in 0..CELLS {
                let a = &w.patho_env_buf[c];
                let b = &w_deser.patho_env_buf[c];
                let f = &w_fresh.patho_env_buf[c];
                assert_eq!(a.uv_transmittance.to_bits(), b.uv_transmittance.to_bits());
                assert_eq!(a.temperature_k.to_bits(), b.temperature_k.to_bits());
                assert_eq!(a.flow_speed_ms.to_bits(), b.flow_speed_ms.to_bits());
                assert_eq!(a.uv_transmittance.to_bits(), f.uv_transmittance.to_bits());
            }
            assert_eq!(w.hash().unwrap(), w_deser.hash().unwrap());
        }

        // 3. Astra #2: Air::O2 -> Mantle -> ThermalPulse -> Mantle -> Air::O2 off-cadence parity.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            for _ in 0..9 {
                w.step().unwrap();
            }
            let orig_o2 = w.ledger.amount(Pool::Air, Species::O2);
            assert!(orig_o2 > 100);
            w.ledger
                .transfer(Pool::Air, Pool::Mantle, Species::O2, orig_o2)
                .unwrap();
            w.apply_physical_probe(0, PhysicalProbeKind::ThermalPulse, 1.0)
                .unwrap();
            let depth0 = (w.env_buf[0].sea_level_m - w.env_buf[0].elevation_m).max(0.0);
            let exp_no_o2_uv = w.geo.uv_transmittance(&w.ledger) * libm::exp(-0.15 * depth0);
            assert!(
                (w.patho_env_buf[0].uv_transmittance - exp_no_o2_uv).abs() < 1e-12,
                "expected no-O2 UV {} got {}",
                exp_no_o2_uv,
                w.patho_env_buf[0].uv_transmittance
            );
            w.ledger
                .transfer(Pool::Mantle, Pool::Air, Species::O2, orig_o2)
                .unwrap();
            assert_eq!(w.audit(), Ok(()));

            let snap = bincode::serialize(&w).unwrap();
            let mut w_deser: World = bincode::deserialize(&snap).unwrap();
            w.step().unwrap(); // t = 10 (off-cadence)
            w_deser.step().unwrap();
            let exp_restored_uv = w.geo.uv_transmittance(&w.ledger) * libm::exp(-0.15 * depth0);
            assert!(
                (w.patho_env_buf[0].uv_transmittance - exp_restored_uv).abs() < 1e-12,
                "warm patho_env_buf UV {} != expected restored UV {}",
                w.patho_env_buf[0].uv_transmittance,
                exp_restored_uv
            );
            assert!(
                w.patho_env_buf[0].uv_transmittance < exp_no_o2_uv * 0.9,
                "warm patho_env_buf kept depleted-O2 UV after restoring O2: {} vs {}",
                w.patho_env_buf[0].uv_transmittance,
                exp_no_o2_uv
            );
            let mut w_fresh: World = bincode::deserialize(&bincode::serialize(&w).unwrap()).unwrap();
            w_fresh.refresh_env(w.tick);
            for c in 0..CELLS {
                let a = &w.patho_env_buf[c];
                let b = &w_deser.patho_env_buf[c];
                let f = &w_fresh.patho_env_buf[c];
                assert_eq!(a.uv_transmittance.to_bits(), b.uv_transmittance.to_bits());
                assert_eq!(a.temperature_k.to_bits(), b.temperature_k.to_bits());
                assert_eq!(a.flow_speed_ms.to_bits(), b.flow_speed_ms.to_bits());
                assert_eq!(a.uv_transmittance.to_bits(), f.uv_transmittance.to_bits());
            }
            assert_eq!(w.hash().unwrap(), w_deser.hash().unwrap());
        }

        // 4. Sol #2: Geo::tick_split_l2(YEAR, ...) rolls back L2/jobs/last_tick on step overflow.
        {
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Air as usize][Species::Co2 as usize] = i64::MAX;
            stock[Pool::Mantle as usize][Species::Co2 as usize] = 12;
            let mut l = Ledger::from_stock(stock).unwrap();
            let mut g = Geo::new(CANONICAL_SEED);
            g.weather_enabled = true;
            let g_bytes_pre = bincode::serialize(&g).unwrap();
            let l_bytes_pre = bincode::serialize(&l).unwrap();
            let tick_pre = g.last_tick;
            let phase_pre = g.l2_phase();
            let jobs_pre = g.pending_jobs_len();

            let err = g
                .tick_split_l2(protocol::YEAR, &mut l, |geo_cb| {
                    geo_cb.refresh_l2_now(geo_cb.last_tick);
                })
                .unwrap_err();
            assert_eq!(err, "overflow");
            assert_eq!(g.last_tick, tick_pre);
            assert_eq!(g.l2_phase(), phase_pre);
            assert_eq!(g.pending_jobs_len(), jobs_pre);
            assert_eq!(bincode::serialize(&g).unwrap(), g_bytes_pre);
            assert_eq!(bincode::serialize(&l).unwrap(), l_bytes_pre);
        }

        // 5. Astra #3: LIP volcanic CO2 succeeds before Air::So2 = i64::MAX overflow;
        //    tick_split_l2 rolls back both Geo (events + L2) and Ledger bit-for-bit.
        {
            let mut g = Geo::new(CANONICAL_SEED);
            let mut stock = sim_geo::recommended_initial_stocks(&g);
            stock[Pool::Air as usize][Species::So2 as usize] = i64::MAX;
            let mut l = Ledger::from_stock(stock).unwrap();
            g.weather_enabled = true;
            g.trigger_lip(8);
            let g_bytes_pre = bincode::serialize(&g).unwrap();
            let l_bytes_pre = bincode::serialize(&l).unwrap();

            let err = g
                .tick_split_l2(64, &mut l, |geo_cb| {
                    geo_cb.refresh_l2_now(geo_cb.last_tick);
                })
                .unwrap_err();
            assert_eq!(err, "overflow");
            assert_eq!(bincode::serialize(&g).unwrap(), g_bytes_pre);
            assert_eq!(bincode::serialize(&l).unwrap(), l_bytes_pre);
        }
    }

    #[test]
    fn wave26_astra_w25_remediations() {
        // 1. Astra #1: Installing a terrestrial fixture after settled tick 8 must advance identically
        //    on warm t%8==1 chem-only steps and checkpoint-restored cold copies.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.mutations_enabled = false;
            w.advance(8).unwrap();
            assert_eq!(w.env_full_tick, Some(8));
            let land_cell = (0..CELLS)
                .max_by(|&a, &b| {
                    w.geo
                        .elevation_m(a, w.tick)
                        .total_cmp(&w.geo.elevation_m(b, w.tick))
                })
                .unwrap_or(0);
            if w.life.individual_count() >= protocol::FREE_CAP {
                w.life.organisms.truncate(64);
            }
            let cur_t = w.tick;
            w.ledger
                .transfer(Pool::Ocean, Pool::Fresh, Species::Water, 1_000_000)
                .unwrap();
            w.life
                .install_terrestrial_fixture(&mut w.ledger, cur_t, land_cell)
                .unwrap();
            w.ocean_chem
                .reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
            assert!(w.life.terrestrial_cell().is_some());
            assert_eq!(w.audit(), Ok(()));

            let mut w_cold: World = bincode::deserialize(&bincode::serialize(&w).unwrap()).unwrap();
            w.step().unwrap();
            w_cold.step().unwrap();
            assert!(w.env_chem_only_hits > 0);
            assert_eq!(w.env_buf.len(), CELLS);
            for c in 0..CELLS {
                let a = &w.env_buf[c];
                let b = &w_cold.env_buf[c];
                assert_eq!(a.temperature_k.to_bits(), b.temperature_k.to_bits());
                assert_eq!(a.rain_umol_day, b.rain_umol_day);
                assert_eq!(a.runoff_umol_day, b.runoff_umol_day);
                assert_eq!(
                    w.patho_env_buf[c].uv_transmittance.to_bits(),
                    w_cold.patho_env_buf[c].uv_transmittance.to_bits()
                );
            }
            let lw = w
                .life
                .organisms
                .iter()
                .rev()
                .find_map(|o| o.land.as_ref())
                .unwrap();
            let lc = w_cold
                .life
                .organisms
                .iter()
                .rev()
                .find_map(|o| o.land.as_ref())
                .unwrap();
            assert_eq!(lw.cell_area_m2.to_bits(), lc.cell_area_m2.to_bits());
            assert_eq!(lw.temperature_k.to_bits(), lc.temperature_k.to_bits());
            assert_eq!(lw.relative_humidity.to_bits(), lc.relative_humidity.to_bits());
            assert_eq!(bincode::serialize(&w).unwrap(), bincode::serialize(&w_cold).unwrap());
            assert_eq!(w.hash().unwrap(), w_cold.hash().unwrap());
        }

        // 2. Astra #2: Failed on_host_death_split inside finalize_lethal_patho_deaths AND live
        //    World::step()/step_patho_hosts leaves organism intact, stocks untouched, and patho host retained.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.mutations_enabled = false;
            w.advance(16).unwrap();
            let sea = w.geo.sea_level_m(w.tick);
            let c_shelf = (0..CELLS)
                .filter(|&c| w.geo.site(c, w.tick).unwrap().elevation_m < sea - 0.5)
                .max_by_key(|&c| w.life.bed_detritus(c))
                .expect("wet shelf cell");
            if w.life.bed_detritus(c_shelf) < 48 {
                let need = 48 - w.life.bed_detritus(c_shelf);
                let mut moved = 0i64;
                for o in &mut w.life.organisms {
                    let avail = (o.biomass - 16).max(0);
                    let take = avail.min(need - moved);
                    if take > 0 {
                        let old_bio = o.biomass;
                        o.biomass -= take;
                        o.debit_autotrophic_on_external_loss(old_bio, take);
                        moved += take;
                    }
                    if moved >= need {
                        break;
                    }
                }
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, moved)
                    .unwrap();
                w.life.deposit_bed_detritus(c_shelf, moved);
            }
            let elev = w.geo.elevation_m(c_shelf, w.tick);
            let mut g5 = sim_life::development::anguilliform_swimmer_fixture();
            g5.loci.retain(|l| l.innovation < 2);
            g5.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 1800, -4500];
            g5.loci[1].weights[4] = -6000;
            let fid = w
                .life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c_shelf,
                    [0.0, 0.0, elev + 0.02],
                    g5.clone(),
                    5,
                    20,
                )
                .unwrap();
            w.last_registered_host_id = fid;
            let excess = if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == fid) {
                let excess = o.biomass - 12;
                let old_bio = o.biomass;
                o.biomass -= excess;
                o.debit_autotrophic_on_external_loss(old_bio, excess);
                o.atp_uj = 2_000_000;
                o.brain.w_reflex = [[0.0; sim_life::brain::N_AFF]; sim_life::brain::N_ACT];
                o.brain.w_act = [[0.0; sim_life::brain::N_LAT]; sim_life::brain::N_ACT];
                excess
            } else {
                0
            };
            if excess > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, excess)
                    .unwrap();
                w.life.deposit_bed_detritus(c_shelf, excess);
            }
            let mut s_burst =
                sim_patho::MobileStrain::new_excised(0, 0, !g5.surface_tags[0], 0, [None, None]);
            s_burst.hijack_rate = 0.20;
            s_burst.burst_threshold = 20;
            s_burst.latency_prob = 0.0;
            let sid = w.patho.arena.insert_custom(s_burst).unwrap();
            w.patho
                .inoculate_host(fid, sid, 20, false, Pool::Detritus, &mut w.ledger)
                .unwrap();
            w.life.debit_bed_detritus(c_shelf, 20);
            w.life.set_cell_labile_at(c_shelf, 0);
            w.patho.total_deaths_lysis = u64::MAX;

            // 2a. Direct finalize_lethal_patho_deaths rollback check.
            let idx = w.life.organisms.iter().position(|o| o.id == fid).unwrap();
            let pre_direct_org = (
                w.life.organisms[idx].biomass,
                w.life.organisms[idx].body_water_umol,
                w.life.organisms[idx].atp_uj,
            );
            let pre_direct_ledger = bincode::serialize(&w.ledger).unwrap();
            let pre_direct_deaths = (w.life.deaths, w.processed_deaths, w.last_step_deaths.len());
            let err_direct = w.finalize_lethal_patho_deaths(w.tick, vec![(idx, DeathCause::ViralLysis)]);
            assert_eq!(err_direct, Some("lysis death counter overflow"));
            let idx_after = w.life.organisms.iter().position(|o| o.id == fid).unwrap();
            assert_eq!(
                (
                    w.life.organisms[idx_after].biomass,
                    w.life.organisms[idx_after].body_water_umol,
                    w.life.organisms[idx_after].atp_uj,
                ),
                pre_direct_org
            );
            assert_eq!(bincode::serialize(&w.ledger).unwrap(), pre_direct_ledger);
            assert_eq!(
                (w.life.deaths, w.processed_deaths, w.last_step_deaths.len()),
                pre_direct_deaths
            );
            assert!(w.patho.hosts.contains_key(&fid));
            assert_eq!(w.audit(), Ok(()));

            // 2b. Full step_patho_hosts path triggering real ViralLysis hit against u64::MAX.
            let mut hit_err = None;
            let mut pre_host_snap = (0i64, 0i64, 0i64);
            let mut pre_death_snap = (0u64, 0u64, 0usize);
            for _ in 0..16 {
                if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == fid) {
                    o.atp_uj = o.atp_uj.max(2_000_000);
                    pre_host_snap = (o.biomass, o.body_water_umol, o.atp_uj);
                }
                pre_death_snap = (w.life.deaths, w.processed_deaths, w.last_step_deaths.len());
                if let Err(e) = w.step() {
                    hit_err = Some(e);
                    break;
                }
            }
            assert_eq!(hit_err, Some("lysis death counter overflow"));
            assert!(w.faulted);
            let survived = w.life.organisms.iter().find(|o| o.id == fid).unwrap();
            assert!(survived.biomass > 0 && survived.biomass <= pre_host_snap.0);
            assert_eq!(survived.body_water_umol, pre_host_snap.1);
            assert!(survived.atp_uj > 0);
            assert!(pre_host_snap.2 > 0);
            assert!(!w.last_step_deaths.iter().any(|d| d.id == fid));
            assert_eq!(
                (w.life.deaths, w.processed_deaths, w.last_step_deaths.len()),
                pre_death_snap
            );
            assert!(w.patho.hosts.get(&fid).is_some_and(|h| h.is_infected()));
            // `life.tick_with_env_hint(t)` already ran at `t = w.tick + 1` before `step_patho_hosts(t)`
            // rolled back and halted the world; align `w.tick` to `t` when manually un-faulting to audit.
            w.faulted = false;
            w.tick += 1;
            assert_eq!(w.audit(), Ok(()));
        }

        // 3. Astra #3: Geo::planet_only rolls back on event-free YEAR - 1 -> YEAR step overflow.
        {
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Air as usize][Species::Co2 as usize] = i64::MAX;
            stock[Pool::Mantle as usize][Species::Co2 as usize] = 12;
            let mut l = Ledger::from_stock(stock).unwrap();
            let mut g = Geo::new(CANONICAL_SEED);
            g.weather_enabled = true;
            for step_t in 1..protocol::YEAR {
                if step_t == protocol::YEAR - 1 {
                    g.planet_only(&mut l, 0, step_t).unwrap();
                    break;
                }
            }
            let g_bytes_pre = bincode::serialize(&g).unwrap();
            let l_bytes_pre = bincode::serialize(&l).unwrap();
            let err = g
                .planet_only(&mut l, protocol::YEAR - 1, protocol::YEAR)
                .unwrap_err();
            assert_eq!(err, "overflow");
            assert_eq!(bincode::serialize(&g).unwrap(), g_bytes_pre);
            assert_eq!(bincode::serialize(&l).unwrap(), l_bytes_pre);
        }

        // 4. Astra #4: ParticleField::decay_spatial & deposit_from_pool commit atomically on error.
        {
            let mut pw = PathoWorld::new(8);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX - 500;
            let mut ledger = Ledger::from_stock(stock).unwrap();
            let mut strain =
                sim_patho::MobileStrain::new_excised(0, 0, !0xAA55u64, 0, [None, None]);
            strain.field_mass = 0;
            let sid = pw.arena.insert_custom(strain).unwrap();
            pw.field
                .deposit_from_pool(
                    Pool::Detritus,
                    0,
                    sid,
                    5_000,
                    &mut ledger,
                    Some(&mut pw.arena),
                )
                .unwrap();
            let mut stock_max = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock_max[Pool::Particles as usize][Species::Organic as usize] = 5_000;
            stock_max[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX;
            let mut ledger_max = Ledger::from_stock(stock_max).unwrap();
            let mut deltas = vec![0i64; 8];
            let env = vec![sim_patho::CellParticleEnv {
                uv_transmittance: 1.0,
                temperature_k: 340.0,
                flow_speed_ms: 0.0,
            }; 8];
            let pre_slot = pw.field.cells[0][0];
            let pre_arena_mass = pw.arena.get(sid).unwrap().field_mass;
            let pre_total = pw.field.total_mass();
            let err = pw
                .field
                .decay_spatial(
                    CANONICAL_SEED,
                    16,
                    &env,
                    &mut ledger_max,
                    Some(&mut pw.arena),
                    Some(&mut deltas),
                )
                .unwrap_err();
            assert_eq!(err, "overflow");
            assert_eq!(pw.field.cells[0][0], pre_slot);
            assert_eq!(pw.arena.get(sid).unwrap().field_mass, pre_arena_mass);
            assert_eq!(pw.field.total_mass(), pre_total);
            assert_eq!(deltas, vec![0i64; 8]);
            assert_eq!(ledger_max.amount(Pool::Particles, Species::Organic), 5_000);
            assert_eq!(ledger_max.amount(Pool::Detritus, Species::Organic), i64::MAX);
            assert_eq!(pw.audit(&ledger_max), Ok(()));

            // Sibling check: deposit_from_pool rolls back ledger & leaves slots untouched on Case A & Case B overflow.
            let mut ov_stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            ov_stock[Pool::Particles as usize][Species::Organic as usize] = 200;
            ov_stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut ov_ledger = Ledger::from_stock(ov_stock).unwrap();
            let mut ov_field = sim_patho::ParticleField::new(4);
            ov_field.cells[0][0] = sim_patho::CellParticleSlot {
                strain_id: 1,
                mass_umol: i64::MAX - 10,
            };
            ov_field.total_mass = i64::MAX - 10;
            let pre_ov_ledger = bincode::serialize(&ov_ledger).unwrap();
            let err_case_a = ov_field
                .deposit_from_pool(Pool::Detritus, 0, 1, 20, &mut ov_ledger, None)
                .unwrap_err();
            assert_eq!(err_case_a, "particle slot overflow");
            assert_eq!(ov_field.cells[0][0].mass_umol, i64::MAX - 10);
            assert_eq!(bincode::serialize(&ov_ledger).unwrap(), pre_ov_ledger);

            let err_case_b = ov_field
                .deposit_from_pool(Pool::Detritus, 1, 2, 20, &mut ov_ledger, None)
                .unwrap_err();
            assert_eq!(err_case_b, "particle field mass overflow");
            assert_eq!(ov_field.cells[1][0].strain_id, 0);
            assert_eq!(ov_field.total_mass, i64::MAX - 10);
            assert_eq!(bincode::serialize(&ov_ledger).unwrap(), pre_ov_ledger);
        }

        // 5. Astra #5: Re-registering an existing child_id must not debit parent microbiome.
        {
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut ledger = Ledger::from_stock(stock).unwrap();
            pw.register_offspring(10, None, CANONICAL_SEED, 0);
            pw.colonize_microbiome(10, 1, 8, Pool::Detritus, &mut ledger)
                .unwrap();
            pw.register_offspring(20, Some(10), CANONICAL_SEED, 1);
            assert_eq!(pw.hosts.get(&10).unwrap().microbiome_mass_i128(), 6);
            assert_eq!(pw.hosts.get(&20).unwrap().microbiome_mass_i128(), 2);
            // Re-register existing child 20 with parent 10: must be a no-op with zero loss.
            pw.register_offspring(20, Some(10), CANONICAL_SEED, 2);
            assert_eq!(pw.hosts.get(&10).unwrap().microbiome_mass_i128(), 6);
            assert_eq!(pw.hosts.get(&20).unwrap().microbiome_mass_i128(), 2);
            assert_eq!(pw.audit(&ledger), Ok(()));
        }

        // 6. Astra #6: Sparse [0, funded, 0, ...] and unsorted slots rejected by audit_slots/audit.
        {
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Particles as usize][Species::Organic as usize] = 100;
            let ledger = Ledger::from_stock(stock).unwrap();
            pw.field.cells[0][1] = sim_patho::CellParticleSlot {
                strain_id: 1,
                mass_umol: 100,
            };
            pw.field.total_mass = 100;
            assert_eq!(pw.field.audit_slots(), Err("unsorted particle cell slots"));
            assert_eq!(pw.audit(&ledger), Err("unsorted particle cell slots"));

            pw.field.cells[0][0] = sim_patho::CellParticleSlot {
                strain_id: 2,
                mass_umol: 40,
            };
            pw.field.cells[0][1] = sim_patho::CellParticleSlot {
                strain_id: 1,
                mass_umol: 60,
            };
            assert_eq!(pw.field.audit_slots(), Err("unsorted particle cell slots"));
        }
    }

    #[test]
    fn wave29_triple_precheck_remediations() {
        // 1. Astra #1: `patho_clade_log` (`#[serde(skip)]`) must never diverge warm vs restored
        //    worlds when host 1 bursts into a cell sharing a CleanIdle neighbor.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.mutations_enabled = false;
            w.advance(16).unwrap();
            let sea = w.geo.sea_level_m(w.tick);
            let c_shelf = (0..CELLS)
                .filter(|&c| w.geo.site(c, w.tick).unwrap().elevation_m < sea - 0.5)
                .max_by_key(|&c| w.life.bed_detritus(c))
                .expect("wet shelf cell");
            if w.life.bed_detritus(c_shelf) < 80 {
                let need = 80 - w.life.bed_detritus(c_shelf);
                let mut moved = 0i64;
                for o in &mut w.life.organisms {
                    let avail = (o.biomass - 16).max(0);
                    let take = avail.min(need - moved);
                    if take > 0 {
                        let old_bio = o.biomass;
                        o.biomass -= take;
                        o.debit_autotrophic_on_external_loss(old_bio, take);
                        moved += take;
                    }
                    if moved >= need {
                        break;
                    }
                }
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, moved)
                    .unwrap();
                w.life.deposit_bed_detritus(c_shelf, moved);
            }
            let elev = w.geo.elevation_m(c_shelf, w.tick);
            let g_fit = sim_life::development::anguilliform_swimmer_fixture();
            let id_burst = w
                .life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c_shelf,
                    [0.0, 0.0, elev + 0.02],
                    g_fit.clone(),
                    5,
                    20,
                )
                .unwrap();
            let id_clean = w
                .life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c_shelf,
                    [0.0, 0.0, elev + 0.02],
                    g_fit.clone(),
                    5,
                    20,
                )
                .unwrap();
            w.last_registered_host_id = id_clean;
            let mut s_burst =
                sim_patho::MobileStrain::new_excised(0, 0, !g_fit.surface_tags[0], 0, [None, None]);
            s_burst.hijack_rate = 0.25;
            s_burst.burst_threshold = 20;
            s_burst.latency_prob = 0.0;
            let sid = w.patho.arena.insert_custom(s_burst).unwrap();
            w.patho
                .inoculate_host(id_burst, sid, 20, false, Pool::Detritus, &mut w.ledger)
                .unwrap();
            w.life.debit_bed_detritus(c_shelf, 20);
            w.patho.register_offspring(id_clean, None, CANONICAL_SEED, w.tick);
            for o in &mut w.life.organisms {
                if o.id == id_burst || o.id == id_clean {
                    o.atp_uj = o.atp_uj.max(2_000_000);
                }
            }

            let mut w_log: World = bincode::deserialize(&bincode::serialize(&w).unwrap()).unwrap();
            w_log.patho_clade_log = Some(BTreeMap::new());
            for _ in 0..32 {
                w.step().unwrap();
                w_log.step().unwrap();
                assert_eq!(w.hash().unwrap(), w_log.hash().unwrap());
                if w_log.patho.total_bursts > 0 {
                    break;
                }
            }
            assert!(w_log.patho.total_bursts > 0);
            assert_eq!(w.hash().unwrap(), w_log.hash().unwrap());
        }

        // 2. Astra #2: Direct `step_patho_hosts` failure on live ViralLysis restores ALL mutated
        //    world slices byte-for-bit and preserves `w.audit() == Ok(())`.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.mutations_enabled = false;
            w.advance(16).unwrap();
            let sea = w.geo.sea_level_m(w.tick);
            let c_shelf = (0..CELLS)
                .filter(|&c| w.geo.site(c, w.tick).unwrap().elevation_m < sea - 0.5)
                .max_by_key(|&c| w.life.bed_detritus(c))
                .expect("wet shelf cell");
            if w.life.bed_detritus(c_shelf) < 40 {
                let need = 40 - w.life.bed_detritus(c_shelf);
                let mut moved = 0i64;
                for o in &mut w.life.organisms {
                    let avail = (o.biomass - 16).max(0);
                    let take = avail.min(need - moved);
                    if take > 0 {
                        let old_bio = o.biomass;
                        o.biomass -= take;
                        o.debit_autotrophic_on_external_loss(old_bio, take);
                        moved += take;
                    }
                    if moved >= need {
                        break;
                    }
                }
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, moved)
                    .unwrap();
                w.life.deposit_bed_detritus(c_shelf, moved);
            }
            let elev = w.geo.elevation_m(c_shelf, w.tick);
            let g_fit = sim_life::development::anguilliform_swimmer_fixture();
            let fid = w
                .life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c_shelf,
                    [0.0, 0.0, elev + 0.02],
                    g_fit.clone(),
                    5,
                    20,
                )
                .unwrap();
            w.last_registered_host_id = fid;
            if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == fid) {
                let excess = (o.biomass - 14).max(0);
                if excess > 0 {
                    let old_bio = o.biomass;
                    o.biomass -= excess;
                    o.debit_autotrophic_on_external_loss(old_bio, excess);
                    w.ledger
                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, excess)
                        .unwrap();
                    w.life.deposit_bed_detritus(c_shelf, excess);
                }
            }
            let mut s_burst =
                sim_patho::MobileStrain::new_excised(0, 0, !g_fit.surface_tags[0], 0, [None, None]);
            s_burst.hijack_rate = 0.25;
            s_burst.burst_threshold = 20;
            s_burst.latency_prob = 0.0;
            let sid = w.patho.arena.insert_custom(s_burst).unwrap();
            w.patho
                .inoculate_host(fid, sid, 20, false, Pool::Detritus, &mut w.ledger)
                .unwrap();
            w.life.debit_bed_detritus(c_shelf, 20);
            if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == fid) {
                o.atp_uj = o.atp_uj.max(2_000_000);
                o.damage = 0.8;
            }
            w.patho.total_deaths_lysis = u64::MAX;
            let snap_life = bincode::serialize(&w.life).unwrap();
            let snap_patho = bincode::serialize(&w.patho).unwrap();
            let snap_ledger = bincode::serialize(&w.ledger).unwrap();
            let snap_geo = bincode::serialize(&w.geo).unwrap();
            let snap_proc = w.processed_deaths;
            let snap_last = bincode::serialize(&w.last_step_deaths).unwrap();
            let snap_runs = w.patho_host_updates_run;

            let err = w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS).unwrap_err();
            assert_eq!(err, "lysis death counter overflow");
            assert_eq!(bincode::serialize(&w.life).unwrap(), snap_life);
            assert_eq!(bincode::serialize(&w.patho).unwrap(), snap_patho);
            assert_eq!(bincode::serialize(&w.ledger).unwrap(), snap_ledger);
            assert_eq!(bincode::serialize(&w.geo).unwrap(), snap_geo);
            assert_eq!(w.processed_deaths, snap_proc);
            assert_eq!(bincode::serialize(&w.last_step_deaths).unwrap(), snap_last);
            assert_eq!(w.patho_host_updates_run, snap_runs);
            assert_eq!(w.audit(), Ok(()));
        }

        // 3 & 4. Astra #3 & #4: `finalize_lethal_patho_deaths` preserves terrestrial bystander with
        //        `land.water_umol > 0` even when its other stocks are 0, and rejects `spent_uj`
        //        overflow prior to mutating ledger/patho/organism stocks.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.mutations_enabled = false;
            let cur_t = w.tick;
            let land_cell = (0..CELLS)
                .max_by(|&a, &b| {
                    w.geo
                        .elevation_m(a, cur_t)
                        .total_cmp(&w.geo.elevation_m(b, cur_t))
                })
                .unwrap_or(0);
            w.ledger
                .transfer(Pool::Ocean, Pool::Fresh, Species::Water, 1_000_000)
                .unwrap();
            let tid = w
                .life
                .install_terrestrial_fixture(&mut w.ledger, cur_t, land_cell)
                .unwrap();
            let tid_idx = w.life.organisms.iter().position(|o| o.id == tid).unwrap();
            let (t_bio, t_wat) = {
                let o = &mut w.life.organisms[tid_idx];
                let b = o.biomass;
                let bw = o.body_water_umol;
                o.biomass = 0;
                *o.autotrophic_stock_mut() = 0.0;
                o.body_water_umol = 0;
                o.atp_uj = 0;
                (b, bw)
            };
            if t_bio > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, t_bio)
                    .unwrap();
                w.life.deposit_bed_detritus(land_cell, t_bio);
            }
            if t_wat > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Fresh, Species::Water, t_wat)
                    .unwrap();
            }
            w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
            assert!(
                w.life.organisms[tid_idx]
                    .land
                    .as_ref()
                    .is_some_and(|l| l.water_umol > 0)
            );
            assert_eq!(w.audit(), Ok(()));

            let target_idx = w.life.organisms.iter().position(|o| o.id != tid).unwrap();
            let target_id = w.life.organisms[target_idx].id;

            // Check spent_uj overflow rollback first (Astra #4).
            let orig_spent = w.life.spent_uj;
            w.life.spent_uj = i128::MAX;
            w.life.organisms[target_idx].atp_uj = w.life.organisms[target_idx].atp_uj.max(1);
            let pre_l = bincode::serialize(&w.ledger).unwrap();
            let err_atp = w.finalize_lethal_patho_deaths(
                w.tick,
                vec![(target_idx, DeathCause::ViralLysis)],
            );
            assert_eq!(err_atp, Some("energy counter overflow"));
            assert_eq!(w.life.spent_uj, i128::MAX);
            assert_eq!(bincode::serialize(&w.ledger).unwrap(), pre_l);
            assert!(w.life.organisms.iter().any(|o| o.id == tid));
            assert!(w.life.organisms.iter().any(|o| o.id == target_id));
            w.life.spent_uj = orig_spent;
            assert_eq!(w.audit(), Ok(()));

            // Succeeding finalization on `target` must still preserve terrestrial bystander `tid` (Astra #3).
            let target_idx2 = w.life.organisms.iter().position(|o| o.id == target_id).unwrap();
            assert_eq!(
                w.finalize_lethal_patho_deaths(
                    w.tick,
                    vec![(target_idx2, DeathCause::Autoimmune)],
                ),
                None
            );
            assert!(w.life.organisms.iter().any(|o| o.id == tid));
            assert!(!w.life.organisms.iter().any(|o| o.id == target_id));
            assert_eq!(w.audit(), Ok(()));
        }

        // 5. Astra #5 / Sol #4: `process_new_deaths` restores queued un-processed deaths in order on error.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let fossil = w.life.organisms[0].fossil_summary(w.tick, false);
            let sids = w.seed_viral_strains(1).unwrap();
            assert!(!sids.is_empty());
            let mut host_ids: Vec<u64> = w.patho.hosts.keys().copied().collect();
            host_ids.sort_unstable();
            let fail_id = *host_ids.first().unwrap();
            let second_id = fail_id + 10_000;
            let mk_rec = |id: u64, tick: u64| sim_life::DeathRecord {
                tick,
                id,
                cell: 0,
                cause: DeathCause::Predation,
                biomass: 0,
                mineral_fraction: 0.0,
                fossil: fossil.clone(),
                fixed: 0,
                ingested: 0,
                oxidized: 0,
                fermented: 0,
            };

            // 5a. Failure on first death preserves both in order without bumping `processed_deaths`.
            let part_all = w.ledger.amount(Pool::Particles, Species::Organic);
            w.ledger
                .transfer(Pool::Particles, Pool::Detritus, Species::Organic, part_all)
                .unwrap();
            w.life.pending_deaths = vec![mk_rec(fail_id, w.tick), mk_rec(second_id, w.tick)];
            w.life.deaths = w.processed_deaths + 2;
            let pre_proc = w.processed_deaths;
            let err_first = w.process_new_deaths().unwrap_err();
            assert_eq!(err_first, "invalid transfer");
            assert_eq!(w.processed_deaths, pre_proc);
            assert_eq!(w.life.pending_deaths.len(), 2);
            assert_eq!(w.life.pending_deaths[0].id, fail_id);
            assert_eq!(w.life.pending_deaths[1].id, second_id);

            // 5b. Strengthened in Wave 33 (Sol W32 #1): clean first death followed by failing
            // second death rolls back the entire batch atomically and retains both [second_id, fail_id] in order.
            w.life.pending_deaths = vec![mk_rec(second_id, w.tick), mk_rec(fail_id, w.tick)];
            let pre_patho = w.patho.clone();
            let pre_ledger = w.ledger.clone();
            let pre_last_deaths = w.last_step_deaths.len();
            let pre_det = w.life.cell_detritus()[0];
            let pre_core = w.geo.drill_core(0);
            let err_second = w.process_new_deaths().unwrap_err();
            assert_eq!(err_second, "invalid transfer");
            assert_eq!(w.processed_deaths, pre_proc);
            assert_eq!(w.life.pending_deaths.len(), 2);
            assert_eq!(w.life.pending_deaths[0].id, second_id);
            assert_eq!(w.life.pending_deaths[1].id, fail_id);
            assert_eq!(w.patho, pre_patho);
            assert_eq!(w.ledger, pre_ledger);
            assert_eq!(w.last_step_deaths.len(), pre_last_deaths);
            assert_eq!(w.life.cell_detritus()[0], pre_det);
            assert_eq!(w.geo.drill_core(0), pre_core);
        }

        // 6. Astra #6 / Sol #1 / Carbon #3: `ParticleField::transport_spatial` rolls back on eviction overflow.
        {
            let mut arena = sim_patho::StrainArena::new();
            let mut field = sim_patho::ParticleField::new(2);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Particles as usize][Species::Organic as usize] = 18;
            stock[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX;
            let mut ledger = Ledger::from_stock(stock).unwrap();
            for s in 1..=8u32 {
                let mut ms = sim_patho::MobileStrain::new_excised(0, 0, s as u64, 0, [None, None]);
                ms.field_mass = 0;
                let sid = arena.insert_custom(ms).unwrap();
                assert_eq!(sid, s);
                field.deposit_particles(1, sid, 1, &mut ledger, Some(&mut arena)).unwrap();
            }
            let mut ms9 = sim_patho::MobileStrain::new_excised(0, 0, 99, 0, [None, None]);
            ms9.field_mass = 0;
            let sid9 = arena.insert_custom(ms9).unwrap();
            field.deposit_particles(0, sid9, 10, &mut ledger, Some(&mut arena)).unwrap();

            let neighbors = vec![vec![1], vec![0]];
            let mut deltas = vec![0i64; 2];
            let pre_cells = field.cells.clone();
            let pre_total = field.total_mass;
            let pre_ov = field.total_overflow_detritus;
            let pre_arena = arena.clone();
            let pre_ledger = ledger.clone();
            let err = field
                .transport_spatial(
                    &neighbors,
                    0.35,
                    |_, _| 0.0,
                    &mut ledger,
                    Some(&mut arena),
                    Some(&mut deltas),
                )
                .unwrap_err();
            assert_eq!(err, "overflow");
            assert_eq!(field.cells, pre_cells);
            assert_eq!(field.total_mass, pre_total);
            assert_eq!(field.total_overflow_detritus, pre_ov);
            assert_eq!(arena, pre_arena);
            assert_eq!(ledger, pre_ledger);
            assert_eq!(deltas, vec![0i64; 2]);
            assert_eq!(field.audit_standalone(&ledger), Ok(()));
        }

        // 7 & 8. Astra #7/#8, Sol #2/#3, Carbon #1/#2: reject `Pool::Particles` self-transfers, guard
        //        `colonize_microbiome` overflow & absent host insertion, and roll back failed excision.
        {
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Particles as usize][Species::Organic as usize] = 10;
            stock[Pool::Living as usize][Species::Organic as usize] = 100;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut ledger = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(0, 0x1234_5678, 0, [None, None])
                .unwrap();
            pw.field
                .deposit_particles(0, sid, 10, &mut ledger, Some(&mut pw.arena))
                .unwrap();

            assert_eq!(
                pw.field.deposit_from_pool(
                    Pool::Particles,
                    1,
                    sid,
                    1,
                    &mut ledger,
                    Some(&mut pw.arena),
                ),
                Err("cannot fund particle deposit from Pool::Particles")
            );
            assert_eq!(
                pw.colonize_microbiome(700, 1, 1, Pool::Particles, &mut ledger),
                Err("cannot fund microbiome from Pool::Particles")
            );
            assert_eq!(
                pw.inoculate_host(700, sid, 1, false, Pool::Particles, &mut ledger),
                Err("cannot fund inoculation from Pool::Particles")
            );
            assert!(!pw.hosts.contains_key(&700));

            // Microbiome overflow on existing host before transfer.
            pw.colonize_microbiome(701, 1, 5, Pool::Detritus, &mut ledger).unwrap();
            pw.hosts.get_mut(&701).unwrap().microbiome[0] = (1, i64::MAX - 5);
            let pre_l_det = ledger.amount(Pool::Detritus, Species::Organic);
            assert_eq!(
                pw.colonize_microbiome(701, 1, 10, Pool::Detritus, &mut ledger),
                Err("microbiome overflow")
            );
            assert_eq!(ledger.amount(Pool::Detritus, Species::Organic), pre_l_det);
            assert_eq!(pw.hosts.get(&701).unwrap().microbiome[0], (1, i64::MAX - 5));

            // Unfunded colonization/inoculation must not register absent hosts.
            ledger
                .transfer(Pool::Detritus, Pool::Crust, Species::Organic, ledger.amount(Pool::Detritus, Species::Organic))
                .unwrap();
            assert_eq!(
                pw.colonize_microbiome(702, 1, 5, Pool::Detritus, &mut ledger),
                Err("invalid transfer")
            );
            assert_eq!(
                pw.inoculate_host(703, sid, 5, false, Pool::Detritus, &mut ledger),
                Err("invalid transfer")
            );
            assert!(!pw.hosts.contains_key(&702));
            assert!(!pw.hosts.contains_key(&703));

            // Failed excision rolls back `arena`, `ledger`, and `host_biomass` (unfunded AND Case C).
            let g_fit = sim_life::development::anguilliform_swimmer_fixture();
            let mut host_bio = 50i64;
            let empty_living = ledger.amount(Pool::Living, Species::Organic);
            ledger
                .transfer(Pool::Living, Pool::Crust, Species::Organic, empty_living)
                .unwrap();
            let snap_arena = pw.arena.clone();
            let snap_led = ledger.clone();
            assert_eq!(
                pw.seed_excision_from_host_spatial(
                    CANONICAL_SEED,
                    1,
                    800,
                    0,
                    &g_fit,
                    &mut host_bio,
                    EXCISE_MASS_UMOL,
                    &mut ledger,
                ),
                Err("invalid transfer")
            );
            assert_eq!(pw.arena, snap_arena);
            assert_eq!(ledger, snap_led);
            assert_eq!(host_bio, 50);

            let mut pw_full = PathoWorld::new(2);
            let mut full_stock =
                [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            full_stock[Pool::Living as usize][Species::Organic as usize] = 50;
            full_stock[Pool::Particles as usize][Species::Organic as usize] = 8;
            full_stock[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX;
            let mut full_led = Ledger::from_stock(full_stock).unwrap();
            for s in 1..=8u64 {
                let id_s = pw_full.arena.insert_excised(0, s, 0, [None, None]).unwrap();
                pw_full
                    .field
                    .deposit_particles(0, id_s, 1, &mut full_led, Some(&mut pw_full.arena))
                    .unwrap();
            }
            let snap_a2 = pw_full.arena.clone();
            let snap_f2 = pw_full.field.clone();
            let snap_l2 = full_led.clone();
            assert_eq!(
                pw_full.seed_excision_from_host_spatial(
                    CANONICAL_SEED,
                    1,
                    801,
                    0,
                    &g_fit,
                    &mut host_bio,
                    4,
                    &mut full_led,
                ),
                Err("overflow")
            );
            assert_eq!(pw_full.arena, snap_a2);
            assert_eq!(pw_full.field, snap_f2);
            assert_eq!(full_led, snap_l2);
            assert_eq!(host_bio, 50);
            assert_eq!(pw_full.audit(&full_led), Ok(()));
        }

        // 9. Carbon #4: `step_host_with_source_options` rolls back burst rupture & clearance debris overflow.
        {
            let g_fit = sim_life::development::anguilliform_swimmer_fixture();
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 30;
            stock[Pool::Particles as usize][Species::Organic as usize] = 20;
            stock[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX;
            let mut ledger = Ledger::from_stock(stock).unwrap();
            let mut pw = PathoWorld::new(4);
            let mut strain =
                sim_patho::MobileStrain::new_excised(0, 0, !g_fit.surface_tags[0], 0, [None, None]);
            strain.burst_threshold = 20;
            strain.hijack_rate = 0.0;
            strain.latency_prob = 0.0;
            let sid = pw.arena.insert_custom(strain).unwrap();
            let mut hs = sim_patho::HostPathoState::default();
            hs.infections[0] = Some(sim_patho::ActiveInfection {
                strain_id: sid,
                load_umol: 20,
                latent: false,
                age_ticks: 10,
            });
            pw.hosts.insert(901, hs);
            pw.arena.inc_active_hosts(sid);

            let snap_pw = pw.clone();
            let snap_led = ledger.clone();
            let mut genome = g_fit.clone();
            let mut bio = 30i64;
            let mut atp = 100.0f64;
            let mut ctx = HostContext {
                host_id: 901,
                cell: 0,
                genome: &mut genome,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.2,
                uv_transmittance: 0.1,
            };
            let err_burst = pw
                .step_host_with_source_options(CANONICAL_SEED, 1, &mut ctx, None, false, &mut ledger)
                .unwrap_err();
            assert_eq!(err_burst, "overflow");
            assert_eq!(pw, snap_pw);
            assert_eq!(ledger, snap_led);
            assert_eq!(bio, 30);
            assert_eq!(atp.to_bits(), 100.0f64.to_bits());
            assert_eq!(pw.audit(&ledger), Ok(()));

            // Clearance debris transfer failure rolls back `Particles -> Living` recycle & `host_state`.
            let mut pw_c = PathoWorld::new(4);
            let mut sc = sim_patho::MobileStrain::new_excised(0, 0, !g_fit.surface_tags[0], 0, [None, None]);
            sc.burst_threshold = 100;
            sc.hijack_rate = 0.0;
            sc.latency_prob = 0.0;
            let sid_c = pw_c.arena.insert_custom(sc).unwrap();
            let mut hs_c = sim_patho::HostPathoState::default();
            hs_c.infections[0] = Some(sim_patho::ActiveInfection {
                strain_id: sid_c,
                load_umol: 10,
                latent: false,
                age_ticks: 28,
            });
            pw_c.hosts.insert(902, hs_c);
            pw_c.arena.inc_active_hosts(sid_c);
            let mut stock_c = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock_c[Pool::Living as usize][Species::Organic as usize] = 30;
            stock_c[Pool::Particles as usize][Species::Organic as usize] = 10;
            stock_c[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX;
            let mut led_c = Ledger::from_stock(stock_c).unwrap();
            let snap_pw_c = pw_c.clone();
            let snap_led_c = led_c.clone();
            let mut ctx_c = HostContext {
                host_id: 902,
                cell: 0,
                genome: &mut genome,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.2,
                uv_transmittance: 0.1,
            };
            let err_clr = pw_c
                .step_host_with_source_options(
                    CANONICAL_SEED,
                    1,
                    &mut ctx_c,
                    None,
                    false,
                    &mut led_c,
                )
                .unwrap_err();
            assert_eq!(err_clr, "overflow");
            assert_eq!(pw_c, snap_pw_c);
            assert_eq!(led_c, snap_led_c);
            assert_eq!(bio, 30);
            assert_eq!(atp.to_bits(), 100.0f64.to_bits());
            assert_eq!(pw_c.audit(&led_c), Ok(()));
        }

        // 10. Astra #9 & #10: grid length check in `World::audit`, microbiome sentinel/dup check in
        //     `PathoWorld::audit`, and short `cell_detritus_deltas` rejection in `transport_spatial`/`decay_spatial`.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.patho.field.cells.push([sim_patho::CellParticleSlot::default(); 8]);
            assert_eq!(w.audit(), Err("particle field length mismatch"));
            assert_eq!(
                w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS),
                Err("particle field length mismatch")
            );
            assert_eq!(
                w.step_patho_field(w.tick + PATHO_FIELD_CADENCE_TICKS, PATHO_FIELD_DIFFUSIVITY),
                Err("particle field length mismatch")
            );
            w.patho.field.cells.pop();
            assert_eq!(w.audit(), Ok(()));

            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Particles as usize][Species::Organic as usize] = 1;
            let ledger1 = Ledger::from_stock(stock).unwrap();
            let mut hs0 = sim_patho::HostPathoState::default();
            hs0.microbiome[0] = (0, 1);
            pw.hosts.insert(1, hs0);
            assert_eq!(pw.audit(&ledger1), Err("host microbiome slot sentinel mismatch"));

            pw.hosts.get_mut(&1).unwrap().microbiome[0] = (2, 0);
            let ledger0 = Ledger::default();
            assert_eq!(pw.audit(&ledger0), Err("host microbiome slot sentinel mismatch"));

            pw.hosts.get_mut(&1).unwrap().microbiome = [(2, 2), (2, 3), (0, 0), (0, 0)];
            let mut stock5 = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock5[Pool::Particles as usize][Species::Organic as usize] = 5;
            let mut ledger5 = Ledger::from_stock(stock5).unwrap();
            assert_eq!(pw.audit(&ledger5), Err("duplicate host microbiome guild"));

            let mut empty_deltas: Vec<i64> = Vec::new();
            let neighbors = vec![vec![1], vec![0], vec![], vec![]];
            let env = vec![sim_patho::CellParticleEnv::default(); 4];
            assert_eq!(
                pw.field.transport_spatial(
                    &neighbors,
                    0.1,
                    |_, _| 0.0,
                    &mut ledger5,
                    None,
                    Some(&mut empty_deltas),
                ),
                Err("cell detritus slice smaller than particle field")
            );
            assert_eq!(
                pw.field.decay_spatial(
                    CANONICAL_SEED,
                    1,
                    &env,
                    &mut ledger5,
                    None,
                    Some(&mut empty_deltas),
                ),
                Err("cell detritus slice smaller than particle field")
            );
        }

        // 11 & 12. Astra #11 & #12 / Sol #5: `Events::material`, `Geo::planet_only` multi-day +
        //          `u64::MAX` bounds, and `Geo::tick_split_l2` post-step `on_l2` ordering.
        {
            let mut g = Geo::new(CANONICAL_SEED);
            let mut stock = sim_geo::recommended_initial_stocks(&g);
            stock[Pool::Air as usize][Species::So2 as usize] = i64::MAX;
            let mut l = Ledger::from_stock(stock).unwrap();
            g.trigger_lip(8);
            let ev_pre = bincode::serialize(&g.events).unwrap();
            let l_pre = bincode::serialize(&l).unwrap();
            assert_eq!(g.events.material(64, &mut l), Err("overflow"));
            assert_eq!(bincode::serialize(&g.events).unwrap(), ev_pre);
            assert_eq!(bincode::serialize(&l).unwrap(), l_pre);

            // Multi-day planet_only rollback (`YEAR - DAY - 1 -> YEAR` fails at `YEAR`).
            let mut g_multi = Geo::new(CANONICAL_SEED);
            g_multi.weather_enabled = true;
            let mut stock_m = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock_m[Pool::Air as usize][Species::Co2 as usize] = i64::MAX;
            stock_m[Pool::Mantle as usize][Species::Co2 as usize] = 12;
            let mut l_m = Ledger::from_stock(stock_m).unwrap();
            let start_t = protocol::YEAR - protocol::DAY - 1;
            g_multi.planet_only(&mut l_m, 0, start_t).unwrap();
            let gm_pre = bincode::serialize(&g_multi).unwrap();
            let lm_pre = bincode::serialize(&l_m).unwrap();
            assert_eq!(
                g_multi.planet_only(&mut l_m, start_t, protocol::YEAR),
                Err("overflow")
            );
            assert_eq!(bincode::serialize(&g_multi).unwrap(), gm_pre);
            assert_eq!(bincode::serialize(&l_m).unwrap(), lm_pre);

            // Event-free `(u64::MAX - 2, u64::MAX]` succeeds without wrapping `next_day`.
            let mut g_max = Geo::new(CANONICAL_SEED);
            let mut l_max = Ledger::from_stock(sim_geo::recommended_initial_stocks(&g_max)).unwrap();
            assert_eq!(g_max.planet_only(&mut l_max, u64::MAX - 2, u64::MAX), Ok(()));
            assert_eq!(g_max.last_tick, u64::MAX);

            // `tick_split_l2` must NOT invoke `on_l2` when `step(YEAR, ...)` fails.
            let mut g_cb = Geo::new(CANONICAL_SEED);
            g_cb.weather_enabled = true;
            let mut stock_cb = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock_cb[Pool::Air as usize][Species::Co2 as usize] = i64::MAX;
            stock_cb[Pool::Mantle as usize][Species::Co2 as usize] = 12;
            let mut l_cb = Ledger::from_stock(stock_cb).unwrap();
            let mut cb_called = false;
            assert_eq!(
                g_cb.tick_split_l2(protocol::YEAR, &mut l_cb, |_| {
                    cb_called = true;
                }),
                Err("overflow")
            );
            assert!(!cb_called);
        }

        // 13. Sol #7: Direct public attachment `organisms[0].land = Some(...)` after marine tick 8
        //     must refresh identically on warm and cold deserialized worlds.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.mutations_enabled = false;
            w.advance(8).unwrap();
            assert!(w.life.terrestrial_cell().is_none());
            let land_cell = (0..CELLS)
                .max_by(|&a, &b| {
                    w.geo
                        .elevation_m(a, w.tick)
                        .total_cmp(&w.geo.elevation_m(b, w.tick))
                })
                .unwrap_or(0);

            let mut donor = World::new(CANONICAL_SEED).unwrap();
            donor
                .ledger
                .transfer(Pool::Ocean, Pool::Fresh, Species::Water, 1_000_000)
                .unwrap();
            let d_id = donor
                .life
                .install_terrestrial_fixture(&mut donor.ledger, donor.tick, land_cell)
                .unwrap();
            let d_org = donor.life.organisms.into_iter().find(|o| o.id == d_id).unwrap();
            let land_box = d_org.land.unwrap();
            let water_need = land_box.water_umol;
            w.ledger
                .transfer(Pool::Ocean, Pool::Living, Species::Water, water_need)
                .unwrap();
            w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
            w.life.organisms[0].cell = land_cell;
            w.life.organisms[0].land = Some(land_box);
            assert_eq!(w.life.terrestrial_cell(), Some(land_cell));
            assert_eq!(w.audit(), Ok(()));

            let mut w_cold: World = bincode::deserialize(&bincode::serialize(&w).unwrap()).unwrap();
            w.step().unwrap();
            w_cold.step().unwrap();
            assert_eq!(w.hash().unwrap(), w_cold.hash().unwrap());
        }

        // 14. Sol #8: Valid-baseline (`Particles = 60`, `Detritus = i64::MAX - 45`)
        //     `on_host_death_split` failure rolls back completely with `w.audit() == Ok(())` before/after.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.organisms.truncate(1);
            let host_id = w.life.organisms[0].id;
            w.life.organisms[0].biomass = 100;
            *w.life.organisms[0].autotrophic_stock_mut() = 0.0;
            w.life.organisms[0].body_water_umol = 0;
            w.life.organisms[0].atp_uj = 250;
            let cur_live = w.ledger.amount(Pool::Living, Species::Organic);
            if cur_live > 100 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, cur_live - 100)
                    .unwrap();
            }
            let sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0x1111_AAAA_2222_BBBB, 0, [None, None])
                .unwrap();
            let mut hs = sim_patho::HostPathoState::default();
            hs.infections[0] = Some(sim_patho::ActiveInfection {
                strain_id: sid,
                load_umol: 40,
                latent: false,
                age_ticks: 1,
            });
            hs.microbiome[0] = (1, 20);
            w.patho.hosts.insert(host_id, hs);
            w.patho.arena.inc_active_hosts(sid);

            let mut stock_exact =
                [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock_exact[Pool::Living as usize][Species::Organic as usize] = 100;
            stock_exact[Pool::Particles as usize][Species::Organic as usize] = 60;
            stock_exact[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX - 45;
            let mut exact_led = Ledger::from_stock(stock_exact).unwrap();
            let snap_h = w.patho.hosts.clone();
            let snap_f = w.patho.field.clone();
            let snap_a = w.patho.arena.clone();
            let snap_l = exact_led.clone();
            assert_eq!(w.patho.audit(&exact_led), Ok(()));
            assert_eq!(
                w.patho.on_host_death_split(host_id, 0, DeathCause::Autoimmune, &mut exact_led),
                Err("overflow")
            );
            assert_eq!(exact_led, snap_l);
            assert_eq!(w.patho.hosts, snap_h);
            assert_eq!(w.patho.field, snap_f);
            assert_eq!(w.patho.arena, snap_a);
            assert_eq!(w.patho.audit(&exact_led), Ok(()));
        }
    }

    #[test]
    fn wave30_patho_undo_rollback_and_land_weather_span() {
        // 1. Multi-host `step_patho_hosts` Phase A + Phase B rollback on 2nd slow host `spent_uj` overflow
        //    (clean debit + first slow host step + clade log + arena/genome/field/ledger restore).
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.organisms.truncate(3);
            let id0 = w.life.organisms[0].id;
            let id1 = w.life.organisms[1].id;
            let id2 = w.life.organisms[2].id;
            for (ci, org) in w.life.organisms.iter_mut().enumerate() {
                org.cell = ci;
                org.body_water_umol = 0;
                org.damage = 0.0;
            }
            w.life.organisms[0].atp_uj = 10_000;
            w.life.organisms[1].atp_uj = 100;
            w.life.organisms[2].atp_uj = 10_000;
            w.patho.set_payload_enabled(true);

            // Seed free particles in cell 1 and active + cargo-bearing infection on id1 from truncated
            // excess `Pool::Living` mass, then move remaining excess to `Pool::Detritus` (`w.audit()` clean).
            let sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0xAAAA_BBBB_CCCC_DDDD, 0, [None, None])
                .unwrap();
            let mut cargo = w.life.organisms[1].genome.loci[0].clone();
            cargo.innovation = 9_001;
            w.patho.arena.strains_mut_invalidate().get_mut(&sid).unwrap().cargo = [Some(cargo), None];
            w.patho
                .inoculate_host(id1, sid, 8, false, Pool::Living, &mut w.ledger)
                .unwrap();
            w.patho
                .field
                .deposit_from_pool(
                    Pool::Living,
                    1,
                    sid,
                    4,
                    &mut w.ledger,
                    Some(&mut w.patho.arena),
                )
                .unwrap();
            let rem_live = w.ledger.amount(Pool::Living, Species::Organic)
                - (w.life.organic_total_i128() as i64);
            assert!(rem_live >= 0);
            if rem_live > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem_live)
                    .unwrap();
                w.life.deposit_bed_detritus(0, rem_live);
            }
            assert!(matches!(
                w.patho.fast_classify_host(id0, 0),
                HostFastClass::CleanIdle { base_atp } if base_atp > 0.0
            ));

            // Give id2 4 autoimmune memory slots matching !self_tag (`~730 uJ > 200 uJ` headroom left)
            // so `id0` (`10 uJ`) and `id1` (`<= 100 uJ`) both commit cleanly in Phase A/B and `id2` overflows.
            {
                let h2 = w.patho.ensure_host(id2);
                let anti = w.life.organisms[2].genome.self_tag ^ 0xFFFF_FFFF_FFFF_FFFF;
                h2.memory = [anti, anti, anti, anti, 0, 0, 0, 0];
                h2.memory_strength = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
            }
            w.patho_clade_log = Some(BTreeMap::new());
            w.life.spent_uj = i128::MAX - 200;

            assert_eq!(w.audit(), Ok(()));
            let snap_orgs: Vec<_> = w
                .life
                .organisms
                .iter()
                .map(|o| {
                    (
                        o.id,
                        o.biomass,
                        o.autotrophic_stock().to_bits(),
                        o.atp_uj,
                        o.damage.to_bits(),
                        (*o.genome).clone(),
                        o.expr.clone(),
                        o.graph_matches_genome,
                    )
                })
                .collect();
            let snap_spent = w.life.spent_uj;
            let snap_deaths = w.life.deaths;
            let snap_det = w.life.cell_detritus()[0..4].to_vec();
            let snap_patho = w.patho.clone();
            let snap_ledger = w.ledger.clone();
            let snap_proc = w.processed_deaths;
            let snap_last = bincode::serialize(&w.last_step_deaths).unwrap();
            let snap_log = w.patho_clade_log.clone();
            let snap_runs = w.patho_host_updates_run;

            assert_eq!(
                w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS),
                Err("energy counter overflow")
            );
            assert!(snap_orgs[0].3 == 10_000 && w.patho.hosts.contains_key(&id0));
            let post_orgs: Vec<_> = w
                .life
                .organisms
                .iter()
                .map(|o| {
                    (
                        o.id,
                        o.biomass,
                        o.autotrophic_stock().to_bits(),
                        o.atp_uj,
                        o.damage.to_bits(),
                        (*o.genome).clone(),
                        o.expr.clone(),
                        o.graph_matches_genome,
                    )
                })
                .collect();
            assert_eq!(post_orgs, snap_orgs);
            assert_eq!(w.life.spent_uj, snap_spent);
            assert_eq!(w.life.deaths, snap_deaths);
            assert_eq!(w.life.cell_detritus()[0..4], snap_det[..]);
            assert_eq!(w.patho, snap_patho);
            assert_eq!(w.ledger, snap_ledger);
            assert_eq!(w.processed_deaths, snap_proc);
            assert_eq!(bincode::serialize(&w.last_step_deaths).unwrap(), snap_last);
            assert_eq!(w.patho_clade_log, snap_log);
            assert_eq!(w.patho_host_updates_run, snap_runs);
            assert_eq!(w.audit(), Ok(()));
        }

        // 2. Stage-1 lethal-death failure on 2nd lethal host AFTER 1st lethal host ran
        //    `ledger.post` + `on_host_death_split`: full reverse undo + `w.audit() == Ok(())`.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.organisms.truncate(3);
            let id1 = w.life.organisms[1].id;
            let id2 = w.life.organisms[2].id;
            w.life.organisms[0].cell = 0;
            w.life.organisms[0].atp_uj = 5_000;
            w.life.organisms[0].body_water_umol = 0;
            w.life.organisms[1].cell = 1;
            w.life.organisms[1].biomass = 4;
            let a1 = w.life.organisms[1].autotrophic_stock().min(4.0);
            *w.life.organisms[1].autotrophic_stock_mut() = a1;
            w.life.organisms[1].body_water_umol = 0;
            w.life.organisms[1].atp_uj = 0;
            w.life.organisms[2].cell = 2;
            w.life.organisms[2].biomass = 4;
            let a2 = w.life.organisms[2].autotrophic_stock().min(4.0);
            *w.life.organisms[2].autotrophic_stock_mut() = a2;
            w.life.organisms[2].body_water_umol = 0;
            w.life.organisms[2].atp_uj = 500;

            let sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0x1234_5678_9ABC_DEF0, 0, [None, None])
                .unwrap();
            {
                let st = w.patho.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.burst_threshold = 4;
                st.hijack_rate = 0.0;
            }
            w.patho
                .inoculate_host(id1, sid, 4, false, Pool::Living, &mut w.ledger)
                .unwrap();
            w.patho
                .inoculate_host(id2, sid, 4, false, Pool::Living, &mut w.ledger)
                .unwrap();
            let rem_live = w.ledger.amount(Pool::Living, Species::Organic)
                - (w.life.organic_total_i128() as i64);
            assert!(rem_live >= 0);
            if rem_live > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem_live)
                    .unwrap();
                w.life.deposit_bed_detritus(0, rem_live);
            }
            w.life.spent_uj = i128::MAX - 250;

            assert_eq!(w.audit(), Ok(()));
            let snap_orgs: Vec<_> = w
                .life
                .organisms
                .iter()
                .map(|o| (o.id, o.biomass, o.atp_uj, o.damage.to_bits()))
                .collect();
            let snap_spent = w.life.spent_uj;
            let snap_deaths = w.life.deaths;
            let snap_det = w.life.cell_detritus()[0..4].to_vec();
            let snap_patho = w.patho.clone();
            let snap_ledger = w.ledger.clone();
            let snap_proc = w.processed_deaths;
            let snap_last = bincode::serialize(&w.last_step_deaths).unwrap();
            let snap_runs = w.patho_host_updates_run;

            assert_eq!(
                w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS),
                Err("energy counter overflow")
            );
            let post_orgs: Vec<_> = w
                .life
                .organisms
                .iter()
                .map(|o| (o.id, o.biomass, o.atp_uj, o.damage.to_bits()))
                .collect();
            assert_eq!(post_orgs, snap_orgs);
            assert_eq!(w.life.spent_uj, snap_spent);
            assert_eq!(w.life.deaths, snap_deaths);
            assert_eq!(w.life.cell_detritus()[0..4], snap_det[..]);
            assert_eq!(w.patho, snap_patho);
            assert_eq!(w.ledger, snap_ledger);
            assert_eq!(w.processed_deaths, snap_proc);
            assert_eq!(bincode::serialize(&w.last_step_deaths).unwrap(), snap_last);
            assert_eq!(w.patho_host_updates_run, snap_runs);
            assert_eq!(w.audit(), Ok(()));
        }

        // 3. Non-mutating burst (`else` branch in `sim-patho/src/host.rs`) with `mut_rate = 0.0`
        //    rolls back `arena` (`dec_active_hosts` / `inc_field_mass`) completely on rupture overflow.
        {
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 40;
            stock[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0x0F0F_0F0F_0F0F_0F0F, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.0;
                st.burst_threshold = 4;
            }
            pw.inoculate_host(10, sid, 8, false, Pool::Living, &mut led)
                .unwrap();
            let snap_pw = pw.clone();
            let snap_led = led.clone();
            let mut genome = Genome::default();
            let mut bio = 32;
            let mut atp = 50.0;
            let mut ctx = HostContext {
                host_id: 10,
                cell: 1,
                genome: &mut genome,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            assert_eq!(
                pw.step_host_with_source_options(CANONICAL_SEED, 8, &mut ctx, None, false, &mut led),
                Err("overflow")
            );
            assert_eq!(pw, snap_pw);
            assert_eq!(led, snap_led);
            assert_eq!(bio, 32);
            assert_eq!(atp.to_bits(), 50.0f64.to_bits());
            assert_eq!(pw.audit(&led), Ok(()));
        }
    }

    #[test]
    fn wave31_astra_w30_remediations() {
        // 1. Disabled immune memory classifies identically to zero-memory host and never alters same-tick exposure.
        {
            let build = |with_mem: bool| -> World {
                let mut w = World::new(CANONICAL_SEED).unwrap();
                w.life.organisms.truncate(2);
                w.life.organisms[0].cell = 0;
                w.life.organisms[0].biomass = 40;
                *w.life.organisms[0].autotrophic_stock_mut() =
                    w.life.organisms[0].autotrophic_stock().min(40.0);
                w.life.organisms[0].atp_uj = 50_000;
                w.life.organisms[1].cell = 0;
                w.life.organisms[1].biomass = 40;
                *w.life.organisms[1].autotrophic_stock_mut() =
                    w.life.organisms[1].autotrophic_stock().min(40.0);
                w.life.organisms[1].atp_uj = 50_000;
                let id0 = w.life.organisms[0].id;
                let id1 = w.life.organisms[1].id;
                w.last_registered_host_id = id0.max(id1);

                let sid = w
                    .patho
                    .arena
                    .insert_excised(w.tick, 0xAAAA_BBBB_CCCC_DDDD, 0, [None, None])
                    .unwrap();
                {
                    let st = w.patho.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                    st.burst_threshold = 4;
                    st.hijack_rate = 0.0;
                    st.latency_prob = 0.0;
                }
                w.patho
                    .inoculate_host(id0, sid, 4, false, Pool::Living, &mut w.ledger)
                    .unwrap();
                let rem_live = w.ledger.amount(Pool::Living, Species::Organic)
                    - (w.life.organic_total_i128() as i64);
                if rem_live > 0 {
                    w.ledger
                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem_live)
                        .unwrap();
                    w.life.deposit_bed_detritus(0, rem_live);
                }

                w.patho.set_immune_enabled(false);
                {
                    let h1 = w.patho.ensure_host(id1);
                    h1.immune_enabled = true;
                    if with_mem {
                        h1.memory[0] = !w.life.organisms[1].genome.self_tag;
                        h1.memory_strength[0] = 0.9;
                    }
                }
                w
            };

            let mut w_zero = build(false);
            let mut w_mem = build(true);
            let id1 = w_mem.life.organisms[1].id;
            assert!(matches!(
                w_mem.patho.fast_classify_host(id1, 1),
                HostFastClass::CleanIdle { base_atp } if base_atp == 0.0
            ));
            assert!(matches!(
                w_zero.patho.fast_classify_host(id1, 0),
                HostFastClass::CleanIdle { base_atp } if base_atp == 0.0
            ));
            assert!(matches!(
                w_mem.patho.fast_classify_host(id1, 0),
                HostFastClass::CleanIdle { base_atp } if base_atp == 0.0
            ));
            w_zero
                .step_patho_hosts(w_zero.tick + PATHO_HOST_CADENCE_TICKS)
                .unwrap();
            w_mem
                .step_patho_hosts(w_mem.tick + PATHO_HOST_CADENCE_TICKS)
                .unwrap();
            assert!(!w_zero.patho.hosts[&id1].is_infected());
            assert!(!w_mem.patho.hosts[&id1].is_infected());
            assert_eq!(
                w_zero.patho.hosts[&id1].infections,
                w_mem.patho.hosts[&id1].infections
            );
            // Also verify per-host `immune_enabled = false` with global immunity on.
            w_mem.patho.set_immune_enabled(true);
            w_mem.patho.ensure_host(id1).immune_enabled = false;
            assert!(matches!(
                w_mem.patho.fast_classify_host(id1, 1),
                HostFastClass::CleanIdle { base_atp } if base_atp == 0.0
            ));
        }

        // 2. Negative ATP fails audit; Phase A checks all eligible marine hosts and rolls back cleanly (Phase B also holds a defensive guard).
        {
            for make_slow in [false, true] {
                let mut w = World::new(CANONICAL_SEED).unwrap();
                let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
                for id in ids {
                    w.patho.ensure_host(id);
                }
                assert!(w.life.organisms.len() >= 2);
                assert!(w.life.organisms[0].land.is_none() && w.life.organisms[0].biomass > 0);
                assert!(w.life.organisms[1].land.is_none() && w.life.organisms[1].biomass > 0);
                w.life.organisms[0].cell = 0;
                w.life.organisms[0].atp_uj = 10_000;
                w.life.organisms[1].cell = 1;
                let id1 = w.life.organisms[1].id;
                if make_slow {
                    let sid = w
                        .patho
                        .arena
                        .insert_excised(w.tick, 0x1111_2222_3333_4444, 0, [None, None])
                        .unwrap();
                    let donor_idx = (2..w.life.organisms.len())
                        .find(|&i| w.life.organisms[i].biomass >= w.life.organisms[i].structural_biomass() + 4)
                        .expect("expected donor organism with >= 4 surplus biomass");
                    w.life.organisms[donor_idx].biomass -= 4;
                    let max_a = w.life.organisms[donor_idx].biomass as f64;
                    let cur_a = w.life.organisms[donor_idx].autotrophic_stock();
                    *w.life.organisms[donor_idx].autotrophic_stock_mut() = cur_a.min(max_a);
                    w.patho
                        .inoculate_host(id1, sid, 4, false, Pool::Living, &mut w.ledger)
                        .unwrap();
                }
                w.life.organisms[1].atp_uj = -1;
                assert_eq!(w.audit(), Err("organism negative atp"));
                let snap_atp0 = w.life.organisms[0].atp_uj;
                let snap_spent = w.life.spent_uj;
                let snap_runs = w.patho_host_updates_run;
                assert_eq!(
                    w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS),
                    Err("organism negative atp")
                );
                assert_eq!(w.life.organisms[0].atp_uj, snap_atp0);
                assert_eq!(w.life.organisms[1].atp_uj, -1);
                assert_eq!(w.life.spent_uj, snap_spent);
                assert_eq!(w.patho_host_updates_run, snap_runs);
            }
        }

        // 3. step_field_advected_spatial forces real slot-8 transport eviction mutating cell_detritus_deltas and rolls everything back if decay_spatial fails.
        {
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Detritus as usize][Species::Organic as usize] = 1_000_000;
            stock[Pool::Particles as usize][Species::Organic as usize] = 10_800;
            let mut led = Ledger::from_stock(stock).unwrap();
            let fill_count = sim_patho::MAX_CELL_STRAINS;
            for k in 0..fill_count {
                let sid = pw
                    .arena
                    .insert_excised(1, 0xDEAD_BEEF_1234_5678 + k as u64, 0, [None, None])
                    .unwrap();
                pw.field
                    .deposit_particles(1, sid, 100, &mut led, Some(&mut pw.arena))
                    .unwrap();
            }
            let sid_adv = pw
                .arena
                .insert_excised(1, 0xCAFE_BABE_1234_5678, 0, [None, None])
                .unwrap();
            pw.field
                .deposit_particles(0, sid_adv, 10_000, &mut led, Some(&mut pw.arena))
                .unwrap();
            let neighbors = vec![vec![1], vec![0], vec![], vec![]];
            let env = vec![
                sim_patho::CellParticleEnv {
                    uv_transmittance: 1.0,
                    temperature_k: 340.0,
                    flow_speed_ms: 0.1,
                };
                4
            ];

            // Probe exact transport eviction delta first so transport succeeds and fills Detritus to i64::MAX before decay overflows.
            let mut shadow_pw = pw.clone();
            let mut shadow_led = led.clone();
            let mut shadow_deltas = vec![5i64; 4];
            let (_tr, evict_ov) = shadow_pw
                .field
                .transport_spatial(
                    &neighbors,
                    0.1,
                    |_, _| 0.0,
                    &mut shadow_led,
                    Some(&mut shadow_pw.arena),
                    Some(&mut shadow_deltas),
                )
                .unwrap();
            assert!(evict_ov > 0 && shadow_deltas != vec![5i64; 4]);

            let mut max_stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            let all_pools = [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ];
            for p in all_pools {
                for s in protocol::chemistry::ALL {
                    max_stock[p as usize][s as usize] = led.amount(p, s);
                }
            }
            max_stock[Pool::Detritus as usize][Species::Organic as usize] = i64::MAX - evict_ov;
            let mut led = Ledger::from_stock(max_stock).unwrap();
            let snap_pw = pw.clone();
            let snap_led = led.clone();
            let mut deltas = vec![5i64; 4];
            let res = pw.step_field_advected_spatial(
                CANONICAL_SEED,
                16,
                &neighbors,
                &env,
                0.1,
                |_, _| 0.0,
                &mut led,
                &mut deltas,
            );
            assert_eq!(res, Err("overflow"));
            assert_eq!(pw, snap_pw);
            assert_eq!(led, snap_led);
            assert_eq!(deltas, vec![5i64; 4]);
            assert_eq!(pw.audit(&led), Ok(()));
        }

        // 4. StrainArena invalidates & bypasses stale prune cache across get_mut and direct strains mutation.
        {
            let mut arena = sim_patho::StrainArena::new();
            let s1 = sim_patho::MobileStrain::new_excised(1, 0, 0x101, 0, [None, None]);
            arena.insert_custom(s1).unwrap();
            let mut s2 = sim_patho::MobileStrain::new_excised(2, 0, 0x102, 0, [None, None]);
            s2.parent_id = 1;
            arena.insert_custom(s2).unwrap();
            arena.inc_active_hosts(2);
            let mut s3 = sim_patho::MobileStrain::new_excised(3, 0, 0x103, 0, [None, None]);
            s3.parent_id = 1;
            arena.insert_custom(s3).unwrap();
            arena.inc_active_hosts(3);
            for k in 4..=(protocol::STRAIN_CAP as u32) {
                let s = sim_patho::MobileStrain::new_excised(k, 0, u64::from(k) * 0x9E37, 0, [None, None]);
                arena.insert_custom(s).unwrap();
                arena.inc_active_hosts(k);
            }
            assert_eq!(arena.prune_coalescent(10), 0);
            assert_eq!(arena.has_unpruned_extinct_cached(), Some(false));

            let mut warm_getmut = arena.clone();
            let mut warm_direct = arena.clone();
            let mut warm_ses = arena.clone();
            let mut restored: sim_patho::StrainArena =
                bincode::deserialize(&bincode::serialize(&arena).unwrap()).unwrap();

            warm_getmut.get_mut(3).unwrap().parent_id = 0;
            assert_eq!(warm_getmut.has_unpruned_extinct_cached(), None);
            assert_eq!(warm_getmut.prune_coalescent(20), 1);

            warm_direct.strains_mut_invalidate().get_mut(&3).unwrap().parent_id = 0;
            warm_ses.get_mut(3).unwrap().parent_id = 0;
            restored.strains_mut_invalidate().get_mut(&3).unwrap().parent_id = 0;
            assert_eq!(warm_direct.has_unpruned_extinct_cached(), None);

            // Immediately call try_insert_excised (without explicit pre-prune) across warm direct,
            // deserialized restored arena, and PruneSession: ALL THREE must prune 1 and admit identically!
            let ins_warm = warm_direct
                .try_insert_excised(20, 0xCAFE_01, 0xCAFE_02, [None, None])
                .unwrap();
            let ins_restored = restored
                .try_insert_excised(20, 0xCAFE_01, 0xCAFE_02, [None, None])
                .unwrap();
            let ins_ses = {
                let mut sess = sim_patho::PruneSession::new(&mut warm_ses);
                let out = sess
                    .try_insert_excised(20, 0xCAFE_01, 0xCAFE_02, [None, None])
                    .unwrap();
                sess.finish();
                out
            };
            assert!(ins_warm.is_some());
            assert_eq!(ins_warm, ins_restored);
            assert_eq!(ins_warm, ins_ses);
            assert_eq!(warm_direct, restored);
            assert_eq!(warm_direct, warm_ses);
        }

        // 5. Patho log/counter overflows preflight or roll back completely.
        {
            for test_slow in [false, true] {
                let mut w = World::new(CANONICAL_SEED).unwrap();
                let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
                for id in ids {
                    w.patho.ensure_host(id);
                }
                w.life.organisms[0].cell = 0;
                w.life.organisms[0].atp_uj = 10_000;
                let id0 = w.life.organisms[0].id;
                if test_slow {
                    let sid = w
                        .patho
                        .arena
                        .insert_excised(w.tick, 0x5555_6666_7777_8888, 0, [None, None])
                        .unwrap();
                    let donor_idx = (1..w.life.organisms.len())
                        .find(|&i| w.life.organisms[i].biomass >= w.life.organisms[i].structural_biomass() + 4)
                        .expect("expected donor organism");
                    w.life.organisms[donor_idx].biomass -= 4;
                    let max_a = w.life.organisms[donor_idx].biomass as f64;
                    let cur_a = w.life.organisms[donor_idx].autotrophic_stock();
                    *w.life.organisms[donor_idx].autotrophic_stock_mut() = cur_a.min(max_a);
                    w.patho
                        .inoculate_host(id0, sid, 4, false, Pool::Living, &mut w.ledger)
                        .unwrap();
                }
                let mut log_map = BTreeMap::new();
                log_map.insert(
                    id0,
                    HostPathoCladeStats {
                        immune_atp_uj: i64::MAX,
                        atp_uj: i64::MAX,
                        ..Default::default()
                    },
                );
                w.patho_clade_log = Some(log_map);
                let snap_atp = w.life.organisms[0].atp_uj;
                let snap_spent = w.life.spent_uj;
                let snap_patho = w.patho.clone();
                let snap_ledger = w.ledger.clone();
                let snap_log = w.patho_clade_log.clone();
                let snap_runs = w.patho_host_updates_run;
                assert_eq!(
                    w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS),
                    Err("patho clade log counter overflow")
                );
                assert_eq!(w.life.organisms[0].atp_uj, snap_atp);
                assert_eq!(w.life.spent_uj, snap_spent);
                assert_eq!(w.patho, snap_patho);
                assert_eq!(w.ledger, snap_ledger);
                assert_eq!(w.patho_clade_log, snap_log);
                assert_eq!(w.patho_host_updates_run, snap_runs);
            }

            // total_bursts & total_excisions overflow rollback
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 100;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xABCD_1234_5678_90EF, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.burst_threshold = 4;
                st.hijack_rate = 0.0;
            }
            pw.inoculate_host(77, sid, 8, false, Pool::Living, &mut led)
                .unwrap();
            pw.total_bursts = u64::MAX;
            let snap_pw = pw.clone();
            let snap_led = led.clone();
            let mut gen = Genome::default();
            let mut bio = 50;
            let mut atp = 50.0;
            let mut ctx = HostContext {
                host_id: 77,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            assert_eq!(
                pw.step_host_with_source_options(CANONICAL_SEED, 2, &mut ctx, None, false, &mut led),
                Err("patho stats counter overflow")
            );
            assert_eq!(pw, snap_pw);
            assert_eq!(led, snap_led);
            assert_eq!(*ctx.biomass, 50);
            assert_eq!(ctx.atp.to_bits(), 50.0f64.to_bits());

            let mut ext_state = pw.hosts[&77].clone();
            assert_eq!(
                pw.step_host_external(CANONICAL_SEED, 2, &mut ext_state, &mut ctx, &mut led),
                Err("patho stats counter overflow")
            );
            assert_eq!(pw, snap_pw);
            assert_eq!(led, snap_led);
            assert_eq!(ext_state, pw.hosts[&77]);
            assert_eq!(bio, 50);
            assert_eq!(atp.to_bits(), 50.0f64.to_bits());

            pw.total_bursts = 0;
            pw.total_excisions = u64::MAX;
            let snap_pw2 = pw.clone();
            assert_eq!(
                pw.seed_excision_from_host_spatial(
                    CANONICAL_SEED,
                    3,
                    77,
                    0,
                    &gen,
                    &mut bio,
                    4,
                    &mut led,
                ),
                Err("excision counter overflow")
            );
            assert_eq!(pw, snap_pw2);
            assert_eq!(led, snap_led);
            assert_eq!(bio, 50);
        }

        // 6. Unknown strain deposit, overflow_detritus checked_add, and duplicate custom strain at cap.
        {
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Detritus as usize][Species::Organic as usize] = 1_000;
            let mut led = Ledger::from_stock(stock).unwrap();
            let snap_led = led.clone();
            let snap_pw = pw.clone();
            assert_eq!(
                pw.field.deposit_from_pool(
                    Pool::Detritus,
                    0,
                    999_999,
                    10,
                    &mut led,
                    Some(&mut pw.arena),
                ),
                Err("unknown strain id")
            );
            assert_eq!(led, snap_led);
            assert_eq!(pw, snap_pw);

            for k in 1..=(sim_patho::MAX_CELL_STRAINS + 1) {
                let sid = pw
                    .arena
                    .insert_excised(1, (k as u64) * 0x1010_2020_3030_4040, 0, [None, None])
                    .unwrap();
                if k <= sim_patho::MAX_CELL_STRAINS {
                    pw.field
                        .deposit_from_pool(
                            Pool::Detritus,
                            0,
                            sid,
                            (k as i64) * 10,
                            &mut led,
                            Some(&mut pw.arena),
                        )
                        .unwrap();
                } else {
                    pw.field.total_overflow_detritus = i64::MAX;
                    let s_led = led.clone();
                    let s_pw = pw.clone();
                    // Both > min (20) and <= min (5) branches reject before ledger transfer.
                    assert_eq!(
                        pw.field.deposit_from_pool(
                            Pool::Detritus,
                            0,
                            sid,
                            20,
                            &mut led,
                            Some(&mut pw.arena),
                        ),
                        Err("overflow detritus counter overflow")
                    );
                    assert_eq!(
                        pw.field.deposit_from_pool(
                            Pool::Detritus,
                            0,
                            sid,
                            5,
                            &mut led,
                            Some(&mut pw.arena),
                        ),
                        Err("overflow detritus counter overflow")
                    );
                    assert_eq!(led, s_led);
                    assert_eq!(pw, s_pw);
                }
            }

            let mut cap_arena = sim_patho::StrainArena::new();
            let live1 = sim_patho::MobileStrain::new_excised(1, 0, 0x777, 0, [None, None]);
            cap_arena.insert_custom(live1).unwrap();
            cap_arena.inc_active_hosts(1);
            let leaf2 = sim_patho::MobileStrain::new_excised(2, 0, 0x888, 0, [None, None]);
            cap_arena.insert_custom(leaf2).unwrap(); // extinct prunable leaf
            for k in 3..=(protocol::STRAIN_CAP as u32) {
                let s = sim_patho::MobileStrain::new_excised(k, 0, u64::from(k) * 0x11, 0, [None, None]);
                cap_arena.insert_custom(s).unwrap();
                cap_arena.inc_active_hosts(k);
            }
            let dup = sim_patho::MobileStrain::new_excised(1, 10, 0x999, 0, [None, None]);
            assert_eq!(cap_arena.insert_custom(dup), Err("duplicate strain id"));
            assert_eq!(cap_arena.total_pruned, 0);
            assert!(cap_arena.get(2).is_some());
        }

        // 7. Large stock arithmetic: 2^62 burst split and 2^60 ATP clean/slow maintenance debit.
        {
            let mut pw = PathoWorld::new(4);
            let burst_val = 1i64 << 62;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Detritus as usize][Species::Organic as usize] = burst_val;
            stock[Pool::Living as usize][Species::Organic as usize] = burst_val / 2;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0x1234_ABCD_0000_0001, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 1.20;
                st.hijack_rate = 0.0;
                st.burst_threshold = 4;
            }
            pw.inoculate_host(11, sid, burst_val, false, Pool::Detritus, &mut led)
                .unwrap();
            let mut gen = Genome::default();
            let mut bio = burst_val / 2;
            let mut atp = 100.0;
            let mut ctx = HostContext {
                host_id: 11,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options(CANONICAL_SEED, 42, &mut ctx, None, false, &mut led)
                .unwrap();
            assert_eq!(out.bursts, 1);
            assert_eq!(pw.audit(&led), Ok(()));
            let daughter = pw
                .arena
                .extant_strains()
                .find(|s| s.id != sid)
                .unwrap();
            assert_eq!(daughter.field_mass, 1_383_505_805_528_216_371);

            // Clean & Slow host maintenance debit at atp_uj = 2^60 (base_atp = 0.01 -> 10 uJ).
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
            for id in ids {
                w.patho.ensure_host(id);
            }
            let huge_atp = 1i64 << 60;
            w.life.organisms[0].cell = 0;
            w.life.organisms[0].atp_uj = huge_atp;
            w.life.organisms[1].cell = 1;
            w.life.organisms[1].atp_uj = huge_atp;
            let id1 = w.life.organisms[1].id;
            let sid_lat = w
                .patho
                .arena
                .insert_excised(w.tick, 0xAAAA_0000_1111_2222, 0, [None, None])
                .unwrap();
            {
                let st = w.patho.arena.strains_mut_invalidate().get_mut(&sid_lat).unwrap();
                st.stress_excision_threshold = 2.0;
            }
            let donor_idx = (2..w.life.organisms.len())
                .find(|&i| w.life.organisms[i].biomass >= w.life.organisms[i].structural_biomass() + 4)
                .expect("expected donor organism");
            w.life.organisms[donor_idx].biomass -= 4;
            let max_a = w.life.organisms[donor_idx].biomass as f64;
            let cur_a = w.life.organisms[donor_idx].autotrophic_stock();
            *w.life.organisms[donor_idx].autotrophic_stock_mut() = cur_a.min(max_a);
            w.patho
                .inoculate_host(id1, sid_lat, 4, true, Pool::Living, &mut w.ledger)
                .unwrap();
            w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS)
                .unwrap();
            assert_eq!(w.life.organisms[0].atp_uj, huge_atp - 10);
            assert_eq!(w.life.organisms[1].atp_uj, huge_atp - 10);
        }

        // 8. process_new_deaths mismatch preserves pending_death_origins without losing removed origin.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let (deep_c, z_c) = test_prep_deep_world(&mut w);
            let g5 = sim_life::development::anguilliform_swimmer_fixture();
            let mut st = sim_patho::MobileStrain::new_excised(0, 0, 0xCAFE_0000_5555_6666, 0, [None, None]);
            st.hijack_rate = 0.0;
            st.burst_threshold = 200;
            st.latency_prob = 1.0;
            st.stress_excision_threshold = 2.0;
            let sid = w.patho.arena.insert_custom(st).unwrap();
            let fid = w
                .life
                .inject_detrital_founder(&mut w.ledger, w.tick, deep_c, [0.1, 0.1, z_c], g5, 5, 24)
                .unwrap();
            w.life.debit_bed_detritus(deep_c, 10);
            w.patho
                .inoculate_host(fid, sid, 10, true, Pool::Detritus, &mut w.ledger)
                .unwrap();
            w.last_registered_host_id = fid;

            w.refresh_env(1);
            let mut popped = None;
            for step_i in 1u64..=32 {
                if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == fid) {
                    o.oxidized = o.oxidized.max(400);
                    o.set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX);
                    o.atp_uj = o.atp_uj.max(2_000_000);
                    o.position[2] = z_c;
                    o.mechanics.translate([0.0, 0.0, z_c - o.mechanics.center()[2]]);
                }
                w.tick = step_i;
                w.life.tick_with_env_hint(step_i, &mut w.ledger, &w.env_buf, false);
                w.ocean_chem.try_apply_bio_deltas(&w.life.cell_chem_deltas).unwrap();
                if let Some(idx) = w.life.pending_deaths.iter().position(|r| r.id == fid) {
                    popped = Some(w.life.pending_deaths.remove(idx));
                    break;
                }
                w.process_new_deaths().unwrap();
            }
            let removed_rec = popped.expect("expected fid death in pending_deaths");
            assert_eq!(w.process_new_deaths(), Err("pending death queue mismatch"));
            let pom_before = w.life.cell_pom()[deep_c];
            w.life.pending_deaths.push(removed_rec);
            w.process_new_deaths().unwrap();
            assert_eq!(w.patho_missing_death_origins, 0);
            assert_eq!(w.life.cell_pom()[deep_c], pom_before + 10);
            assert!(
                w.life
                    .aggregates
                    .iter()
                    .any(|a| a.cell == deep_c && (a.pos[2] - z_c).abs() < 0.25 && a.mass_umol >= 10),
                "expected pelagic POM aggregate at mid-water death depth"
            );
            assert_eq!(w.audit(), Ok(()));
        }

        // 9. Active LIP near u64::MAX day boundary deposits volcanic ash and activates spatial fields without overflow.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let last_day = u64::MAX - (u64::MAX % protocol::DAY);
            w.geo.events.add_lip(last_day - 1, 0);
            let mut led = w.ledger.clone();
            w.geo.tick(last_day, &mut led).unwrap();
            let has_ash = sim_geo::mesh::mesh().neighbors[0].iter().any(|&nbr| {
                w.geo
                    .drill_core(nbr)
                    .iter()
                    .any(|lay| lay.lithology == protocol::Lithology::VolcanicAsh && lay.deposited_tick == last_day)
            });
            assert!(has_ash, "expected volcanic ash deposition at last representable day");

            w.geo.events.add_lip(u64::MAX, 0);
            let temps = w.geo.cell_temp().to_vec();
            let bed_um = vec![0i32; CELLS];
            w.geo.events.update_spatial_fields(0, &bed_um, 0.0, &temps);
            assert_eq!(w.geo.events.lava_flux[0], 0.0);
            w.geo.events.update_spatial_fields(u64::MAX, &bed_um, 0.0, &temps);
            assert!(w.geo.events.lava_flux[0] >= 4.0);
        }
    }

    #[test]
    fn wave32_astra_w31_remediations() {
        // 1. Atomic prune counter overflow guard & field-step rollback when capacity pruning overflows.
        {
            let mut arena = sim_patho::StrainArena::new();
            let leaf = sim_patho::MobileStrain::new_excised(1, 0, 0x101, 0, [None, None]);
            arena.insert_custom(leaf).unwrap();
            for k in 2..=(protocol::STRAIN_CAP as u32) {
                let s = sim_patho::MobileStrain::new_excised(k, 0, u64::from(k) * 0x101, 0, [None, None]);
                arena.insert_custom(s).unwrap();
                arena.inc_active_hosts(k);
            }
            arena.total_pruned = u64::MAX;
            let snap = arena.clone();
            assert_eq!(arena.try_prune_coalescent(10), Err("strain prune counter overflow"));
            assert_eq!(arena, snap);
            assert_eq!(arena.prune_coalescent(10), 0);
            assert_eq!(arena, snap);

            // With 0 prunable strains at total_pruned == u64::MAX, Ok(0) succeeds cleanly.
            arena.inc_active_hosts(1);
            assert_eq!(arena.try_prune_coalescent(10), Ok(0));

            // Nonzero field mass step rolls back field, arena, ledger, and deltas when try_prune_coalescent overflows.
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Detritus as usize][Species::Organic as usize] = 50_000;
            stock[Pool::Particles as usize][Species::Organic as usize] = 10_000;
            let mut led = Ledger::from_stock(stock).unwrap();
            let leaf_sid = pw.arena.insert_excised(1, 0x5555_0001, 0, [None, None]).unwrap();
            let ext_sid = pw.arena.insert_excised(1, 0x5555_0002, 0, [None, None]).unwrap();
            pw.field
                .deposit_particles(0, ext_sid, 10_000, &mut led, Some(&mut pw.arena))
                .unwrap();
            let target_count = (protocol::STRAIN_CAP * 7) / 8 + 1;
            let mut k = 3u64;
            while pw.arena.active_count() < target_count {
                let sid = pw.arena.insert_excised(1, 0x9900_0000 + k, 0, [None, None]).unwrap();
                pw.arena.inc_active_hosts(sid);
                k += 1;
            }
            assert!(pw.arena.get(leaf_sid).is_some());
            pw.arena.total_pruned = u64::MAX;
            let snap_pw = pw.clone();
            let snap_led = led.clone();
            let neighbors = vec![vec![1], vec![0], vec![], vec![]];
            let env = vec![sim_patho::CellParticleEnv::default(); 4];
            let mut deltas = vec![7i64; 4];
            assert_eq!(
                pw.step_field_advected_spatial(
                    CANONICAL_SEED,
                    20,
                    &neighbors,
                    &env,
                    0.1,
                    |_, _| 0.0,
                    &mut led,
                    &mut deltas,
                ),
                Err("strain prune counter overflow")
            );
            assert_eq!(pw, snap_pw);
            assert_eq!(led, snap_led);
            assert_eq!(deltas, vec![7i64; 4]);
        }

        // 2. Host updates counter, missing death origin counter, newborn/seeded excision logs, and step_patho_field counter atomicity.
        {
            // (a) patho_host_updates_run == u64::MAX rolls back host step completely.
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
            for id in ids {
                w.patho.ensure_host(id);
            }
            w.life.organisms[0].atp_uj = 10_000;
            let id1 = w.life.organisms[1].id;
            let sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0x3333_4444_5555_6666, 0, [None, None])
                .unwrap();
            let donor = (2..w.life.organisms.len())
                .find(|&i| w.life.organisms[i].biomass >= w.life.organisms[i].structural_biomass() + 4)
                .expect("donor");
            w.life.organisms[donor].biomass -= 4;
            let max_a = w.life.organisms[donor].biomass as f64;
            *w.life.organisms[donor].autotrophic_stock_mut() =
                w.life.organisms[donor].autotrophic_stock().min(max_a);
            w.patho
                .inoculate_host(id1, sid, 4, false, Pool::Living, &mut w.ledger)
                .unwrap();
            w.patho_host_updates_run = u64::MAX;
            let snap_patho = w.patho.clone();
            let snap_led = w.ledger.clone();
            let snap_spent = w.life.spent_uj;
            let snap_atp0 = w.life.organisms[0].atp_uj;
            assert_eq!(
                w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS),
                Err("patho host update counter overflow")
            );
            assert_eq!(w.patho, snap_patho);
            assert_eq!(w.ledger, snap_led);
            assert_eq!(w.life.spent_uj, snap_spent);
            assert_eq!(w.life.organisms[0].atp_uj, snap_atp0);
            assert_eq!(w.patho_host_updates_run, u64::MAX);

            // (b) patho_missing_death_origins == u64::MAX restores pathology, ledger, pending_deaths, and origins.
            let mut wd = World::new(CANONICAL_SEED).unwrap();
            let (deep_c, z_c) = test_prep_deep_world(&mut wd);
            let g5 = sim_life::development::anguilliform_swimmer_fixture();
            let mut st = sim_patho::MobileStrain::new_excised(0, 0, 0x7777_8888_9999_0000, 0, [None, None]);
            st.hijack_rate = 0.0;
            st.burst_threshold = 200;
            st.latency_prob = 1.0;
            st.stress_excision_threshold = 2.0;
            let sid_d = wd.patho.arena.insert_custom(st).unwrap();
            let fid = wd
                .life
                .inject_detrital_founder(&mut wd.ledger, wd.tick, deep_c, [0.1, 0.1, z_c], g5, 5, 24)
                .unwrap();
            wd.life.debit_bed_detritus(deep_c, 10);
            wd.patho
                .inoculate_host(fid, sid_d, 10, true, Pool::Detritus, &mut wd.ledger)
                .unwrap();
            wd.last_registered_host_id = fid;
            wd.refresh_env(1);
            for step_i in 1u64..=32 {
                if let Some(o) = wd.life.organisms.iter_mut().find(|o| o.id == fid) {
                    o.oxidized = o.oxidized.max(400);
                    o.set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX);
                    o.atp_uj = o.atp_uj.max(2_000_000);
                    o.position[2] = z_c;
                    o.mechanics.translate([0.0, 0.0, z_c - o.mechanics.center()[2]]);
                }
                wd.tick = step_i;
                wd.life.tick_with_env_hint(step_i, &mut wd.ledger, &wd.env_buf, false);
                wd.ocean_chem.try_apply_bio_deltas(&wd.life.cell_chem_deltas).unwrap();
                if wd.life.pending_deaths.iter().any(|r| r.id == fid) {
                    break;
                }
                wd.process_new_deaths().unwrap();
            }
            let drained_wd = wd.life.drain_pending_deaths_with_origins();
            assert!(drained_wd.iter().any(|(r, orig)| r.id == fid && orig.is_some()));
            wd.life.restore_pending_deaths_with_origins(
                drained_wd
                    .into_iter()
                    .map(|(r, orig)| {
                        let keep = r.id != fid;
                        (r, if keep { orig } else { None })
                    })
                    .collect(),
            );
            wd.patho_missing_death_origins = u64::MAX;
            let snap_wd_patho = wd.patho.clone();
            let snap_wd_led = wd.ledger.clone();
            let snap_wd_pd_ids: Vec<(u64, usize, u64, i64)> = wd
                .life
                .pending_deaths
                .iter()
                .map(|r| (r.id, r.cell, r.tick, r.biomass))
                .collect();
            let snap_wd_proc = wd.processed_deaths;
            assert_eq!(
                wd.process_new_deaths(),
                Err("missing death origin counter overflow")
            );
            assert_eq!(wd.patho, snap_wd_patho);
            assert_eq!(wd.ledger, snap_wd_led);
            let after_wd_pd_ids: Vec<(u64, usize, u64, i64)> = wd
                .life
                .pending_deaths
                .iter()
                .map(|r| (r.id, r.cell, r.tick, r.biomass))
                .collect();
            assert_eq!(after_wd_pd_ids, snap_wd_pd_ids);
            assert_eq!(wd.processed_deaths, snap_wd_proc);
            assert_eq!(wd.patho_missing_death_origins, u64::MAX);
            wd.patho_missing_death_origins = 0;
            wd.process_new_deaths().unwrap();
            assert_eq!(wd.patho_missing_death_origins, 1);
            assert_eq!(wd.audit(), Ok(()));

            // (c) register_newborns_and_excise & seed_viral_strains reject excised_umol overflow upfront without mutating state.
            let mut wr = World::new(CANONICAL_SEED).unwrap();
            wr.patho.excision_enabled = true;
            let nb_idx = wr
                .life
                .organisms
                .iter()
                .position(|o| {
                    o.land.is_none()
                        && o.biomass > 20
                        && o.biomass.saturating_sub(sim_patho::EXCISE_MASS_UMOL)
                            >= o.structural_biomass().saturating_add(2).max(sim_patho::MIN_HOST_BIOMASS)
                })
                .expect("eligible organism");
            let nb_id = wr.life.organisms[nb_idx].id;
            wr.last_registered_host_id = nb_id.saturating_sub(1);
            wr.patho_clade_log = Some(BTreeMap::from([(
                nb_id,
                HostPathoCladeStats {
                    excised_umol: i64::MAX,
                    ..Default::default()
                },
            )]));
            let snap_r_led = wr.ledger.clone();
            let snap_r_bio = wr.life.organisms[nb_idx].biomass;
            let snap_r_patho = wr.patho.clone();
            let snap_r_last = wr.last_registered_host_id;
            let t_exc = (wr.tick + 1..wr.tick + 200_000)
                .find(|&t| sim_patho::PathoWorld::would_excise(wr.seed, t, nb_id, 1.5e-4))
                .expect("excision tick for newborn");
            assert_eq!(
                wr.register_newborns_and_excise(t_exc),
                Err("patho clade excision counter overflow")
            );
            assert_eq!(wr.ledger, snap_r_led);
            assert_eq!(wr.life.organisms[nb_idx].biomass, snap_r_bio);
            assert_eq!(wr.patho, snap_r_patho);
            assert_eq!(wr.last_registered_host_id, snap_r_last);

            wr.last_registered_host_id = wr.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
            let sea = wr.geo.sea_level_m(wr.tick);
            let can_seed = |o: &sim_life::Organism| -> bool {
                let floor = o
                    .structural_biomass()
                    .saturating_add(2)
                    .max(sim_patho::MIN_HOST_BIOMASS);
                o.land.is_none()
                    && wr.geo.elevation_m(o.cell % CELLS, wr.tick) < sea
                    && o.biomass >= 20
                    && o.biomass.saturating_sub(sim_patho::EXCISE_MASS_UMOL * 2) >= floor
            };
            let mut seed_counts = vec![0usize; CELLS];
            for o in &wr.life.organisms {
                if can_seed(o) {
                    seed_counts[o.cell % CELLS] += 1;
                }
            }
            let top_idx = (0..wr.life.organisms.len())
                .filter(|&i| can_seed(&wr.life.organisms[i]))
                .max_by_key(|&i| (seed_counts[wr.life.organisms[i].cell % CELLS], std::cmp::Reverse(i)))
                .expect("top candidate");
            let top_id = wr.life.organisms[top_idx].id;
            wr.patho_clade_log = Some(BTreeMap::from([(
                top_id,
                HostPathoCladeStats {
                    excised_umol: i64::MAX,
                    ..Default::default()
                },
            )]));
            let snap_s_led = wr.ledger.clone();
            let snap_s_bio = wr.life.organisms[top_idx].biomass;
            let snap_s_patho = wr.patho.clone();
            assert_eq!(
                wr.seed_viral_strains(1),
                Err("patho clade excision counter overflow")
            );
            assert_eq!(wr.ledger, snap_s_led);
            assert_eq!(wr.life.organisms[top_idx].biomass, snap_s_bio);
            assert_eq!(wr.patho, snap_s_patho);

            // (d) step_patho_field with patho_field_updates_run == u64::MAX rejects cleanly without modifying field/ledger.
            let mut wf = World::new(CANONICAL_SEED).unwrap();
            let f_sid = wf
                .patho
                .arena
                .insert_excised(1, 0xAAAA_BBBB_CCCC_DDDD, 0, [None, None])
                .unwrap();
            wf.ledger
                .transfer(Pool::Ocean, Pool::Detritus, Species::Organic, 0)
                .unwrap();
            let donor_f = (0..wf.life.organisms.len())
                .find(|&i| wf.life.organisms[i].biomass >= wf.life.organisms[i].structural_biomass() + 10)
                .unwrap();
            wf.life.organisms[donor_f].biomass -= 10;
            let max_af = wf.life.organisms[donor_f].biomass as f64;
            *wf.life.organisms[donor_f].autotrophic_stock_mut() =
                wf.life.organisms[donor_f].autotrophic_stock().min(max_af);
            wf.patho
                .field
                .deposit_from_pool(
                    Pool::Living,
                    0,
                    f_sid,
                    10,
                    &mut wf.ledger,
                    Some(&mut wf.patho.arena),
                )
                .unwrap();
            wf.patho_field_updates_run = u64::MAX;
            let snap_wf_patho = wf.patho.clone();
            let snap_wf_led = wf.ledger.clone();
            assert_eq!(
                wf.step_patho_field(wf.tick + PATHO_FIELD_CADENCE_TICKS, 0.1),
                Err("patho field update counter overflow")
            );
            assert_eq!(wf.patho, snap_wf_patho);
            assert_eq!(wf.ledger, snap_wf_led);
            assert_eq!(wf.patho_field_updates_run, u64::MAX);
        }

        // 3. Combined maintenance (10 uJ) + large replication (> 250 * 2^49 uJ) exact accounting without f64 ULP cancellation.
        {
            let rep_bio = 1i64 << 50;
            let avail_bio = 4 * rep_bio;
            let load_umol = 4 * rep_bio;
            let bio_floor = 4i64;
            let atp_uj_start = 1i64 << 60;
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = avail_bio + bio_floor + load_umol;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 1_000_000_000_000;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xDEAD_C0DE_1111_2222, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(5, sid, load_umol, false, Pool::Living, &mut led)
                .unwrap();
            let mut gen = Genome::default();
            let mut bio = avail_bio + bio_floor;
            let mut atp = (atp_uj_start as f64) * 1e-3;
            let mut ctx = HostContext {
                host_id: 5,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    10,
                    &mut ctx,
                    None,
                    false,
                    atp_uj_start,
                    &mut led,
                )
                .unwrap();
            assert!(out.hijacked_umol > (1i64 << 49), "hijacked={}", out.hijacked_umol);
            let exp_rep = out.hijacked_umol * 250;
            let exp_imm = 10 + (load_umol + out.hijacked_umol + 4) / 8;
            assert_eq!(out.replication_atp_cost_uj, exp_rep);
            assert_eq!(out.immune_atp_cost_uj, exp_imm);
            assert_eq!(out.atp_cost_uj, exp_rep + exp_imm);

            // Matching bursting fixture (burst_threshold = load_umol + 1 skips Section 3d primary induction):
            // verifies exact 2-term sum (10 + 250 * hijacked_umol uJ) without f64 ULP cancellation.
            let mut pw_b = PathoWorld::new(4);
            let mut stock_b = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock_b[Pool::Living as usize][Species::Organic as usize] = avail_bio + bio_floor + load_umol;
            stock_b[Pool::Detritus as usize][Species::Organic as usize] = 1_000_000_000_000;
            let mut led_b = Ledger::from_stock(stock_b).unwrap();
            let sid_b = pw_b
                .arena
                .insert_excised(1, 0xDEAD_C0DE_1111_3333, 0, [None, None])
                .unwrap();
            {
                let st = pw_b.arena.strains_mut_invalidate().get_mut(&sid_b).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = load_umol + 1;
                st.latency_prob = 0.0;
            }
            pw_b.inoculate_host(6, sid_b, load_umol, false, Pool::Living, &mut led_b)
                .unwrap();
            let mut gen_b = Genome::default();
            let mut bio_b = avail_bio + bio_floor;
            let mut atp_b = (atp_uj_start as f64) * 1e-3;
            let mut ctx_b = HostContext {
                host_id: 6,
                cell: 0,
                genome: &mut gen_b,
                biomass: &mut bio_b,
                min_structural_biomass: 2,
                atp: &mut atp_b,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out_b = pw_b
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    10,
                    &mut ctx_b,
                    None,
                    false,
                    atp_uj_start,
                    &mut led_b,
                )
                .unwrap();
            assert!(out_b.hijacked_umol > (1i64 << 49), "hijacked_b={}", out_b.hijacked_umol);
            assert_eq!(out_b.bursts, 1);
            let exp_rep_b = out_b.hijacked_umol * 250;
            assert_eq!(out_b.replication_atp_cost_uj, exp_rep_b);
            assert_eq!(out_b.immune_atp_cost_uj, 10);
            assert_eq!(out_b.atp_cost_uj, exp_rep_b + 10);

            // End-to-end inside World::step_patho_hosts with clade logging enabled.
            let mut w = World::new(CANONICAL_SEED).unwrap();
            // Synthetic >1e17 uJ single-step ATP-precision test: disable expenditure senescence
            // so the host survives to verify exact integer `atp_uj` subtraction.
            w.life.use_age_expenditure_senescence = false;
            let all_ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
            for id in all_ids {
                w.patho.ensure_host(id);
            }
            let h_id = w.life.organisms[0].id;
            w.life.organisms[0].cell = 0;
            let h_floor = w.life.organisms[0]
                .structural_biomass()
                .saturating_add(2)
                .max(sim_patho::MIN_HOST_BIOMASS);
            let need_bio = (h_floor + avail_bio) - w.life.organisms[0].biomass;
            let mut w_stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            let all_pools = [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ];
            for p in all_pools {
                for s in protocol::chemistry::ALL {
                    w_stock[p as usize][s as usize] = w.ledger.amount(p, s);
                }
            }
            w_stock[Pool::Living as usize][Species::Organic as usize] += need_bio + load_umol;
            w.ledger = Ledger::from_stock(w_stock).unwrap();
            w.life.organisms[0].biomass = h_floor + avail_bio;
            w.life.organisms[0].atp_uj = atp_uj_start;
            let w_sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0xDEAD_C0DE_3333_4444, 0, [None, None])
                .unwrap();
            {
                let st = w.patho.arena.strains_mut_invalidate().get_mut(&w_sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            w.patho
                .inoculate_host(h_id, w_sid, load_umol, false, Pool::Living, &mut w.ledger)
                .unwrap();
            w.patho_clade_log = Some(BTreeMap::new());
            w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS)
                .unwrap();
            let cl_st = &w.patho_clade_log.as_ref().unwrap()[&h_id];
            assert!(cl_st.hijacked_umol > (1i64 << 49), "w hijacked={}", cl_st.hijacked_umol);
            let exp_rep_w = cl_st.hijacked_umol * 250;
            let exp_imm_w = 10 + (load_umol + cl_st.hijacked_umol + 4) / 8;
            assert_eq!(cl_st.replication_atp_uj, exp_rep_w);
            assert_eq!(cl_st.immune_atp_uj, exp_imm_w);
            assert_eq!(cl_st.atp_uj, exp_rep_w + exp_imm_w);
            assert_eq!(w.life.organisms[0].atp_uj, atp_uj_start - (exp_rep_w + exp_imm_w));
        }

        // 4. stoch_round handles rep_f > 2^63 before biomass/ATP affordability caps without wrap or panic.
        {
            let big_avail = 4_611_686_018_427_387_000i64;
            let big_load = 4_611_686_018_427_387_000i64;
            let bio_floor = 4i64;
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = big_avail + bio_floor;
            stock[Pool::Detritus as usize][Species::Organic as usize] = big_load;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xFACE_0001_0002_0003, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(12, sid, big_load, false, Pool::Detritus, &mut led)
                .unwrap();
            let mut gen = Genome::default();
            let mut bio = big_avail + bio_floor;
            let mut atp = (i64::MAX / 2) as f64;
            let mut ctx = HostContext {
                host_id: 12,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options(CANONICAL_SEED, 7, &mut ctx, None, false, &mut led)
                .unwrap();
            assert!(
                out.hijacked_umol > big_avail / 8 && out.hijacked_umol <= big_avail,
                "unexpected huge-stock hijack: {}",
                out.hijacked_umol
            );
            assert!(out.atp_cost_uj > 0);
            assert_eq!(pw.audit(&led), Ok(()));

            // Also verify ATP affordability cap when rep_f > 2^63 and exact ATP cap < avail_biomass.
            let mut pw2 = PathoWorld::new(4);
            let mut stock2 = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock2[Pool::Living as usize][Species::Organic as usize] = big_avail + bio_floor;
            stock2[Pool::Detritus as usize][Species::Organic as usize] = big_load;
            let mut led2 = Ledger::from_stock(stock2).unwrap();
            let sid2 = pw2
                .arena
                .insert_excised(1, 0xFACE_0004_0005_0006, 0, [None, None])
                .unwrap();
            {
                let st = pw2.arena.strains_mut_invalidate().get_mut(&sid2).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw2.inoculate_host(13, sid2, big_load, false, Pool::Detritus, &mut led2)
                .unwrap();
            let mut gen2 = Genome::default();
            let mut bio2 = big_avail + bio_floor;
            let atp_uj_cap = 250_000_010i64;
            let mut atp2 = (atp_uj_cap as f64) * 1e-3;
            let mut ctx2 = HostContext {
                host_id: 13,
                cell: 0,
                genome: &mut gen2,
                biomass: &mut bio2,
                min_structural_biomass: 2,
                atp: &mut atp2,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out2 = pw2
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    7,
                    &mut ctx2,
                    None,
                    false,
                    atp_uj_cap,
                    &mut led2,
                )
                .unwrap();
            assert_eq!(out2.hijacked_umol, 1_000_000);
            assert_eq!(out2.immune_atp_cost_uj, 10);
            assert_eq!(out2.replication_atp_cost_uj, 250_000_000);
            assert_eq!(out2.atp_cost_uj, 250_000_010);
            assert_eq!(pw2.audit(&led2), Ok(()));
        }
    }

    #[test]
    fn wave33_astra_sol_w32_remediations() {
        // 1. Multi-item batch atomicity in process_new_deaths, register_newborns_and_excise, and seed_viral_strains.
        {
            // (a) process_new_deaths 2-record rollback on record 1 failure (`missing death origin counter overflow` and `lysis death counter overflow`).
            let build_two_dying = || -> (World, u64, u64, usize) {
                let mut wd = World::new(CANONICAL_SEED).unwrap();
                let (deep_c, z_c) = test_prep_deep_world(&mut wd);
                let g5 = sim_life::development::anguilliform_swimmer_fixture();
                let mut st = sim_patho::MobileStrain::new_excised(
                    0,
                    0,
                    0x7777_8888_9999_0001,
                    0,
                    [None, None],
                );
                st.hijack_rate = 0.0;
                st.burst_threshold = 200;
                st.latency_prob = 1.0;
                st.stress_excision_threshold = 2.0;
                let sid_d = wd.patho.arena.insert_custom(st).unwrap();
                let fid0 = wd
                    .life
                    .inject_detrital_founder(&mut wd.ledger, wd.tick, deep_c, [0.1, 0.1, z_c], g5.clone(), 5, 24)
                    .unwrap();
                let fid1 = wd
                    .life
                    .inject_detrital_founder(&mut wd.ledger, wd.tick, deep_c, [0.2, 0.2, z_c], g5, 5, 24)
                    .unwrap();
                wd.life.debit_bed_detritus(deep_c, 20);
                wd.patho
                    .inoculate_host(fid0, sid_d, 10, true, Pool::Detritus, &mut wd.ledger)
                    .unwrap();
                wd.patho
                    .inoculate_host(fid1, sid_d, 10, true, Pool::Detritus, &mut wd.ledger)
                    .unwrap();
                wd.last_registered_host_id = fid0.max(fid1);
                wd.refresh_env(1);
                for step_i in 1u64..=64 {
                    for fid in [fid0, fid1] {
                        if let Some(o) = wd.life.organisms.iter_mut().find(|o| o.id == fid) {
                            o.oxidized = o.oxidized.max(400);
                            o.set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX);
                            o.atp_uj = o.atp_uj.max(2_000_000);
                            o.position[2] = z_c;
                            o.mechanics.translate([0.0, 0.0, z_c - o.mechanics.center()[2]]);
                        }
                    }
                    wd.tick = step_i;
                    wd.life.tick_with_env_hint(step_i, &mut wd.ledger, &wd.env_buf, false);
                    wd.ocean_chem.try_apply_bio_deltas(&wd.life.cell_chem_deltas).unwrap();
                    let has0 = wd.life.pending_deaths.iter().any(|r| r.id == fid0);
                    let has1 = wd.life.pending_deaths.iter().any(|r| r.id == fid1);
                    if has0 && has1 {
                        break;
                    }
                    if !has0 && !has1 {
                        wd.process_new_deaths().unwrap();
                    }
                }
                let drained = wd.life.drain_pending_deaths_with_origins();
                assert!(drained.iter().any(|(r, o)| r.id == fid0 && o.is_some()));
                assert!(drained.iter().any(|(r, o)| r.id == fid1 && o.is_some()));
                wd.life.restore_pending_deaths_with_origins(drained);
                (wd, fid0, fid1, deep_c)
            };

            let (mut wd_m, _fid0_b, _fid1_b, deep_c) = {
                let (mut w2, f0, f1, dc) = build_two_dying();
                let d2 = w2.life.drain_pending_deaths_with_origins();
                let mut f0_first: Vec<_> = d2
                    .into_iter()
                    .map(|(r, o)| {
                        let o2 = if r.id == f1 { None } else { o };
                        (r, o2)
                    })
                    .collect();
                f0_first.sort_by_key(|(r, _)| if r.id == f0 { 0u8 } else { 1u8 });
                w2.life.restore_pending_deaths_with_origins(f0_first);
                (w2, f0, f1, dc)
            };
            wd_m.patho_missing_death_origins = u64::MAX;
            let snap_m_patho = wd_m.patho.clone();
            let snap_m_led = wd_m.ledger.clone();
            let snap_m_det = wd_m.life.cell_detritus()[deep_c];
            let snap_m_pom = wd_m.life.cell_pom()[deep_c];
            let snap_m_core = wd_m.geo.drill_core(deep_c);
            let snap_m_last = wd_m.last_step_deaths.len();
            let snap_m_proc = wd_m.processed_deaths;
            assert_eq!(
                wd_m.process_new_deaths(),
                Err("missing death origin counter overflow")
            );
            assert_eq!(wd_m.patho, snap_m_patho);
            assert_eq!(wd_m.ledger, snap_m_led);
            assert_eq!(wd_m.life.cell_detritus()[deep_c], snap_m_det);
            assert_eq!(wd_m.life.cell_pom()[deep_c], snap_m_pom);
            assert_eq!(wd_m.geo.drill_core(deep_c), snap_m_core);
            assert_eq!(wd_m.last_step_deaths.len(), snap_m_last);
            assert_eq!(wd_m.processed_deaths, snap_m_proc);
            assert_eq!(wd_m.patho_missing_death_origins, u64::MAX);
            assert_eq!(wd_m.life.pending_deaths.len(), 2);
            wd_m.patho_missing_death_origins = 0;
            wd_m.process_new_deaths().unwrap();
            assert_eq!(wd_m.patho_missing_death_origins, 1);
            assert_eq!(wd_m.audit(), Ok(()));

            let (mut wd_l, fl0, fl1, deep_cl) = build_two_dying();
            let d_l = wd_l.life.drain_pending_deaths_with_origins();
            let mut l_recs: Vec<_> = d_l
                .into_iter()
                .map(|(mut r, orig)| {
                    if r.id == fl1 {
                        r.cause = DeathCause::ViralLysis;
                    }
                    (r, orig)
                })
                .collect();
            l_recs.sort_by_key(|(r, _)| if r.id == fl0 { 0u8 } else { 1u8 });
            wd_l.life.restore_pending_deaths_with_origins(l_recs);
            wd_l.patho.total_deaths_lysis = u64::MAX;
            let snap_l_patho = wd_l.patho.clone();
            let snap_l_led = wd_l.ledger.clone();
            let snap_l_det = wd_l.life.cell_detritus()[deep_cl];
            let snap_l_pom = wd_l.life.cell_pom()[deep_cl];
            let snap_l_core = wd_l.geo.drill_core(deep_cl);
            let snap_l_last = wd_l.last_step_deaths.len();
            let snap_l_proc = wd_l.processed_deaths;
            assert_eq!(
                wd_l.process_new_deaths(),
                Err("lysis death counter overflow")
            );
            assert_eq!(wd_l.patho, snap_l_patho);
            assert_eq!(wd_l.ledger, snap_l_led);
            assert_eq!(wd_l.life.cell_detritus()[deep_cl], snap_l_det);
            assert_eq!(wd_l.life.cell_pom()[deep_cl], snap_l_pom);
            assert_eq!(wd_l.geo.drill_core(deep_cl), snap_l_core);
            assert_eq!(wd_l.last_step_deaths.len(), snap_l_last);
            assert_eq!(wd_l.processed_deaths, snap_l_proc);
            assert_eq!(wd_l.life.pending_deaths.len(), 2);
            wd_l.patho.total_deaths_lysis = 0;
            wd_l.process_new_deaths().unwrap();
            assert_eq!(wd_l.patho.total_deaths_lysis, 1);
            assert_eq!(wd_l.audit(), Ok(()));

            // (b) register_newborns_and_excise 2-newborn batch where child 0 inherits microbiome + excises (u64::MAX - 1 -> u64::MAX)
            // and child 1 hits `excision counter overflow`, forcing full batch rollback.
            let mut wr = World::new(CANONICAL_SEED).unwrap();
            wr.patho.excision_enabled = true;
            let parent_idx = 0usize;
            let parent_id = wr.life.organisms[parent_idx].id;
            let max_existing = wr.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
            wr.last_registered_host_id = max_existing;
            let t_probe = (1u64..100_000)
                .find(|&cand_t| {
                    sim_patho::PathoWorld::would_excise(
                        wr.seed,
                        cand_t,
                        max_existing + 1,
                        1.5e-4,
                    )
                })
                .expect("deterministic would_excise tick for child 0");
            let id_child0 = max_existing + 1;
            let id_child1 = ((id_child0 + 1)..(id_child0 + 100_000))
                .find(|&cand_id| {
                    sim_patho::PathoWorld::would_excise(wr.seed, t_probe, cand_id, 1.5e-4)
                })
                .expect("deterministic would_excise id for child 1");
            let mut child0 = wr.life.organisms[parent_idx].clone();
            child0.id = id_child0;
            child0.parent = parent_id;
            child0.land = None;
            child0.biomass = 40;
            *child0.autotrophic_stock_mut() = 20.0;
            let mut child1 = child0.clone();
            child1.id = id_child1;
            let need_live = child0.biomass + child1.biomass;
            let mut wr_stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ] {
                for s in protocol::chemistry::ALL {
                    wr_stock[p as usize][s as usize] = wr.ledger.amount(p, s);
                }
            }
            wr_stock[Pool::Living as usize][Species::Organic as usize] += need_live;
            wr_stock[Pool::Detritus as usize][Species::Organic as usize] += 16;
            wr.ledger = Ledger::from_stock(wr_stock).unwrap();
            wr.patho
                .colonize_microbiome(parent_id, 7, 16, Pool::Detritus, &mut wr.ledger)
                .unwrap();
            let snap_parent_micro = wr.patho.hosts[&parent_id].microbiome;
            wr.life.organisms.push(child0);
            wr.life.organisms.push(child1);
            wr.patho.total_excisions = u64::MAX - 1;
            let idx_c0 = wr.life.organisms.len() - 2;
            let idx_c1 = wr.life.organisms.len() - 1;

            let snap_r_patho = wr.patho.clone();
            let snap_r_led = wr.ledger.clone();
            let snap_r_det = wr.life.cell_detritus().to_vec();
            let snap_r_last = wr.last_registered_host_id;
            let snap_c0_bio = wr.life.organisms[idx_c0].biomass;
            let snap_c0_auto = wr.life.organisms[idx_c0].autotrophic_stock();
            let snap_c1_bio = wr.life.organisms[idx_c1].biomass;
            let snap_c1_auto = wr.life.organisms[idx_c1].autotrophic_stock();
            assert_eq!(
                wr.register_newborns_and_excise(t_probe),
                Err("excision counter overflow")
            );
            assert_eq!(wr.patho, snap_r_patho);
            assert_eq!(wr.patho.hosts[&parent_id].microbiome, snap_parent_micro);
            assert_eq!(wr.ledger, snap_r_led);
            assert_eq!(wr.life.cell_detritus(), snap_r_det.as_slice());
            assert_eq!(wr.last_registered_host_id, snap_r_last);
            assert_eq!(wr.life.organisms[idx_c0].biomass, snap_c0_bio);
            assert_eq!(wr.life.organisms[idx_c0].autotrophic_stock(), snap_c0_auto);
            assert_eq!(wr.life.organisms[idx_c1].biomass, snap_c1_bio);
            assert_eq!(wr.life.organisms[idx_c1].autotrophic_stock(), snap_c1_auto);
            assert!(!wr.patho.hosts.contains_key(&id_child0));
            assert!(!wr.patho.hosts.contains_key(&id_child1));

            // (c) seed_viral_strains(2) with 2 funded candidates and total_excisions == u64::MAX - 1
            // must roll back candidate 0 completely when candidate 1 hits `excision counter overflow`.
            let mut ws = World::new(CANONICAL_SEED).unwrap();
            ws.last_registered_host_id = ws.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
            ws.patho.total_excisions = u64::MAX - 1;
            ws.patho_clade_log = Some(BTreeMap::new());
            let snap_s_patho = ws.patho.clone();
            let snap_s_led = ws.ledger.clone();
            let snap_s_bios: Vec<(u64, i64, f64)> = ws
                .life
                .organisms
                .iter()
                .map(|o| (o.id, o.biomass, o.autotrophic_stock()))
                .collect();
            let snap_s_det = ws.life.cell_detritus().to_vec();
            let snap_s_log = ws.patho_clade_log.clone();
            assert_eq!(ws.seed_viral_strains(2), Err("excision counter overflow"));
            assert_eq!(ws.patho, snap_s_patho);
            assert_eq!(ws.ledger, snap_s_led);
            assert_eq!(
                ws.life
                    .organisms
                    .iter()
                    .map(|o| (o.id, o.biomass, o.autotrophic_stock()))
                    .collect::<Vec<_>>(),
                snap_s_bios
            );
            assert_eq!(ws.life.cell_detritus(), snap_s_det.as_slice());
            assert_eq!(ws.patho_clade_log, snap_s_log);
            assert_eq!(ws.audit(), Ok(()));
        }

        // 2. Prune counter overflow error propagation across try_insert_excised, seed_excision, try_mutate_daughter, and host burst/shed.
        {
            let make_full_with_one_prunable = || -> (PathoWorld, Ledger, u32, u32) {
                let mut pw = PathoWorld::new(4);
                let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
                stock[Pool::Living as usize][Species::Organic as usize] = 1_000;
                stock[Pool::Detritus as usize][Species::Organic as usize] = 1_000;
                let led = Ledger::from_stock(stock).unwrap();
                let leaf_sid = pw
                    .arena
                    .insert_excised(1, 0xAAAA_0000_0000_0001, 0, [None, None])
                    .unwrap();
                let mut mut_st = sim_patho::MobileStrain::new_excised(
                    0,
                    1,
                    0xAAAA_0000_0000_0002,
                    0,
                    [None, None],
                );
                mut_st.mut_rate = 1.20;
                mut_st.hijack_rate = 0.0;
                mut_st.burst_threshold = 4;
                mut_st.latency_prob = 0.0;
                let parent_sid = pw.arena.insert_custom(mut_st).unwrap();
                pw.arena.inc_active_hosts(parent_sid);
                for k in 3..=(protocol::STRAIN_CAP as u32) {
                    let s = sim_patho::MobileStrain::new_excised(
                        k,
                        1,
                        u64::from(k) * 0x10101,
                        0,
                        [None, None],
                    );
                    let id = pw.arena.insert_custom(s).unwrap();
                    pw.arena.inc_active_hosts(id);
                }
                assert_eq!(pw.arena.active_count(), protocol::STRAIN_CAP);
                (pw, led, leaf_sid, parent_sid)
            };

            let (mut pw, mut led, leaf_sid, parent_sid) = make_full_with_one_prunable();
            pw.arena.total_pruned = u64::MAX;
            let gen = Genome::default();

            let snap_arena = pw.arena.clone();
            assert_eq!(
                pw.arena.try_insert_excised(20, 0xBBBB_CCCC_DDDD_EEEE, 0, [None, None]),
                Err("strain prune counter overflow")
            );
            assert_eq!(pw.arena, snap_arena);

            let mut bio = 50i64;
            let snap_pw = pw.clone();
            let snap_led = led.clone();
            assert_eq!(
                pw.seed_excision_from_host_spatial_with_floor(
                    CANONICAL_SEED,
                    20,
                    7,
                    0,
                    &gen,
                    &mut bio,
                    4,
                    2,
                    &mut led,
                ),
                Err("strain prune counter overflow")
            );
            assert_eq!(pw, snap_pw);
            assert_eq!(led, snap_led);
            assert_eq!(bio, 50);

            let mut_tick = (1u64..128)
                .find(|&tk| {
                    let mut a_chk = pw.arena.clone();
                    a_chk.total_pruned = 0;
                    a_chk
                        .try_mutate_daughter(
                            CANONICAL_SEED,
                            tk,
                            7,
                            parent_sid,
                            &gen,
                            false,
                            0.0,
                            0x3000,
                        )
                        .unwrap()
                        != parent_sid
                })
                .expect("mutating tick for full arena check");
            assert_eq!(
                pw.arena.try_mutate_daughter(
                    CANONICAL_SEED,
                    mut_tick,
                    7,
                    parent_sid,
                    &gen,
                    false,
                    0.0,
                    0x3000,
                ),
                Err("strain prune counter overflow")
            );
            assert_eq!(pw.arena, snap_arena);

            // Burst inside host step returns `Err("strain prune counter overflow")` with full rollback.
            let (mut pw_burst, mut led_burst, _leaf_b, parent_b) = make_full_with_one_prunable();
            pw_burst
                .inoculate_host(7, parent_b, 8, false, Pool::Living, &mut led_burst)
                .unwrap();
            pw_burst.arena.total_pruned = u64::MAX;
            let snap_pw_b = pw_burst.clone();
            let snap_led_b = led_burst.clone();
            let mut bio_b = 50i64;
            let mut atp_b = 50.0f64;
            let mut ctx_b = HostContext {
                host_id: 7,
                cell: 0,
                genome: &mut gen.clone(),
                biomass: &mut bio_b,
                min_structural_biomass: 2,
                atp: &mut atp_b,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            assert_eq!(
                pw_burst.step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    mut_tick,
                    &mut ctx_b,
                    None,
                    false,
                    50_000,
                    &mut led_burst,
                ),
                Err("strain prune counter overflow")
            );
            assert_eq!(pw_burst, snap_pw_b);
            assert_eq!(led_burst, snap_led_b);
            assert_eq!(bio_b, 50);
            assert_eq!(atp_b.to_bits(), 50.0f64.to_bits());

            // Shed inside host step propagates `Err("strain prune counter overflow")` with full rollback.
            let (mut pw_shed, mut led_shed, _leaf_s, parent_s) = make_full_with_one_prunable();
            pw_shed.arena.strains_mut_invalidate().get_mut(&parent_s).unwrap().burst_threshold = 400;
            pw_shed
                .inoculate_host(9, parent_s, 20, false, Pool::Living, &mut led_shed)
                .unwrap();
            let shed_mut_tick = (1u64..1024)
                .find(|&tk| {
                    let mut p_probe = pw_shed.clone();
                    let mut l_probe = led_shed.clone();
                    let mut b_p = 50i64;
                    let mut a_p = 50.0f64;
                    let mut g_p = gen.clone();
                    let mut c_p = HostContext {
                        host_id: 9,
                        cell: 0,
                        genome: &mut g_p,
                        biomass: &mut b_p,
                        min_structural_biomass: 2,
                        atp: &mut a_p,
                        stress: 0.0,
                        uv_transmittance: 0.0,
                    };
                    p_probe
                        .step_host_with_source_options_exact_uj(
                            CANONICAL_SEED,
                            tk,
                            &mut c_p,
                            None,
                            false,
                            50_000,
                            &mut l_probe,
                        )
                        .unwrap();
                    p_probe.arena.total_pruned > 0
                })
                .expect("tick where host shed invokes mutation");
            pw_shed.arena.total_pruned = u64::MAX;
            let snap_pw_s = pw_shed.clone();
            let snap_led_s = led_shed.clone();
            let mut bio_s = 50i64;
            let mut atp_s = 50.0f64;
            let mut ctx_s = HostContext {
                host_id: 9,
                cell: 0,
                genome: &mut gen.clone(),
                biomass: &mut bio_s,
                min_structural_biomass: 2,
                atp: &mut atp_s,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            assert_eq!(
                pw_shed.step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    shed_mut_tick,
                    &mut ctx_s,
                    None,
                    false,
                    50_000,
                    &mut led_shed,
                ),
                Err("strain prune counter overflow")
            );
            assert_eq!(pw_shed, snap_pw_s);
            assert_eq!(led_shed, snap_led_s);
            assert_eq!(bio_s, 50);
            assert_eq!(atp_s.to_bits(), 50.0f64.to_bits());

            // All-extant saturated arena at total_pruned == u64::MAX still returns Ok(None)/Ok(parent_id).
            pw.arena.inc_active_hosts(leaf_sid);
            assert_eq!(
                pw.arena.try_insert_excised(20, 0xBBBB_CCCC_DDDD_EEEE, 0, [None, None]),
                Ok(None)
            );
            assert_eq!(
                pw.seed_excision_from_host_spatial_with_floor(
                    CANONICAL_SEED,
                    20,
                    7,
                    0,
                    &gen,
                    &mut bio,
                    4,
                    2,
                    &mut led,
                ),
                Ok((None, 0))
            );
            assert_eq!(
                pw.arena.try_mutate_daughter(
                    CANONICAL_SEED,
                    mut_tick,
                    7,
                    parent_sid,
                    &gen,
                    false,
                    0.0,
                    0x3000,
                ),
                Ok(parent_sid)
            );
        }

        // 3. Exact-uJ residual 1 uJ spending in Section 3d & public float-stock floor (< 0.25 ATP funds 0 hijack).
        {
            let rep_bio = 1i64 << 50;
            let avail_bio = 8 * rep_bio;
            let load_umol = 4 * rep_bio;
            let bio_floor = 4i64;
            let atp_uj_start = 281_474_976_710_656_011i64; // 10 (maint) + 250 * 2^50 (rep) + 1 uJ residual
            let mut pw = PathoWorld::new(4);
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = avail_bio + bio_floor + load_umol;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 1_000_000_000_000;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xDEAD_C0DE_7777_8888, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(5, sid, load_umol, false, Pool::Living, &mut led)
                .unwrap();
            let mut gen = Genome::default();
            let mut bio = avail_bio + bio_floor;
            let mut atp = (atp_uj_start as f64) * 1e-3;
            let mut ctx = HostContext {
                host_id: 5,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    10,
                    &mut ctx,
                    None,
                    false,
                    atp_uj_start,
                    &mut led,
                )
                .unwrap();
            assert_eq!(out.hijacked_umol, rep_bio);
            assert_eq!(out.replication_atp_cost_uj, 281_474_976_710_656_000);
            assert_eq!(out.immune_atp_cost_uj, 11);
            assert_eq!(out.atp_cost_uj, atp_uj_start);
            assert_eq!(atp, 0.0);

            // End-to-end World::step_patho_hosts drains the remaining 1 uJ cleanly (`org.atp_uj == 0`).
            let mut w = World::new(CANONICAL_SEED).unwrap();
            let all_ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
            for id in all_ids {
                w.patho.ensure_host(id);
            }
            let h_id = w.life.organisms[0].id;
            w.life.organisms[0].cell = 0;
            let h_floor = w.life.organisms[0]
                .structural_biomass()
                .saturating_add(2)
                .max(sim_patho::MIN_HOST_BIOMASS);
            let need_bio = (h_floor + avail_bio) - w.life.organisms[0].biomass;
            let mut w_stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ] {
                for s in protocol::chemistry::ALL {
                    w_stock[p as usize][s as usize] = w.ledger.amount(p, s);
                }
            }
            w_stock[Pool::Living as usize][Species::Organic as usize] += need_bio + load_umol;
            w.ledger = Ledger::from_stock(w_stock).unwrap();
            w.life.organisms[0].biomass = h_floor + avail_bio;
            w.life.organisms[0].atp_uj = atp_uj_start;
            let w_sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0xDEAD_C0DE_9999_0000, 0, [None, None])
                .unwrap();
            {
                let st = w.patho.arena.strains_mut_invalidate().get_mut(&w_sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            w.patho
                .inoculate_host(h_id, w_sid, load_umol, false, Pool::Living, &mut w.ledger)
                .unwrap();
            w.patho_clade_log = Some(BTreeMap::new());
            w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS)
                .unwrap();
            assert_eq!(w.life.organisms[0].atp_uj, 0);
            let cl_st = &w.patho_clade_log.as_ref().unwrap()[&h_id];
            assert_eq!(cl_st.replication_atp_uj, 281_474_976_710_656_000);
            assert_eq!(cl_st.immune_atp_uj, 11);
            assert_eq!(cl_st.atp_uj, atp_uj_start);

            // Public float-stock path: 0.249755859375 ATP (< 0.25) funds 0 hijack units; 0.25 funds 1 unit.
            let mut pw_f = PathoWorld::new(4);
            pw_f.set_immune_enabled(false);
            let mut stock_f = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock_f[Pool::Living as usize][Species::Organic as usize] = 100;
            stock_f[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut led_f = Ledger::from_stock(stock_f).unwrap();
            let sid_f = pw_f
                .arena
                .insert_excised(1, 0xFACE_AAAA_0000_0001, 0, [None, None])
                .unwrap();
            {
                let st = pw_f.arena.strains_mut_invalidate().get_mut(&sid_f).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw_f.inoculate_host(42, sid_f, 100, false, Pool::Detritus, &mut led_f)
                .unwrap();
            let mut gen_f = Genome::default();
            let mut bio_f = 100i64;
            let mut atp_low = 0.249755859375f64;
            let mut ctx_low = HostContext {
                host_id: 42,
                cell: 0,
                genome: &mut gen_f,
                biomass: &mut bio_f,
                min_structural_biomass: 2,
                atp: &mut atp_low,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out_low = pw_f
                .step_host_with_source(CANONICAL_SEED, 1, &mut ctx_low, None, &mut led_f)
                .unwrap();
            assert_eq!(out_low.hijacked_umol, 0);
            assert_eq!(out_low.replication_atp_cost, 0.0);
            assert_eq!(out_low.replication_atp_cost_uj, 0);
            assert_eq!(atp_low.to_bits(), 0.249755859375f64.to_bits());

            let mut atp_ok = 0.25f64;
            let mut ctx_ok = HostContext {
                host_id: 42,
                cell: 0,
                genome: &mut gen_f,
                biomass: &mut bio_f,
                min_structural_biomass: 2,
                atp: &mut atp_ok,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out_ok = pw_f
                .step_host_with_source(CANONICAL_SEED, 2, &mut ctx_ok, None, &mut led_f)
                .unwrap();
            assert_eq!(out_ok.hijacked_umol, 1);
            assert_eq!(out_ok.replication_atp_cost, 0.25);
            assert_eq!(out_ok.replication_atp_cost_uj, 250);
            assert_eq!(atp_ok, 0.0);
        }
    }

    #[test]
    fn wave34_astra_sol_w33_remediations() {
        // W34-1a: seed_viral_strains(2) with Pool::Particles::Organic at i64::MAX - 20 rolls back
        // candidate 0 completely when candidate 1 overflows in `inoculate_host`.
        {
            let mut ws = World::new(CANONICAL_SEED).unwrap();
            ws.last_registered_host_id = ws.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
            ws.patho_clade_log = Some(BTreeMap::new());
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ] {
                for s in protocol::chemistry::ALL {
                    stock[p as usize][s as usize] = ws.ledger.amount(p, s);
                }
            }
            let cur_part = stock[Pool::Particles as usize][Species::Organic as usize];
            let target_part = i64::MAX - 20;
            let delta = target_part - cur_part;
            assert!(delta > 0);
            stock[Pool::Space as usize][Species::Organic as usize] += delta;
            ws.ledger = Ledger::from_stock(stock).unwrap();
            ws.initial = ws.ledger.totals();
            let occupied_cells: Vec<usize> = ws
                .life
                .organisms
                .iter()
                .map(|o| o.cell % CELLS)
                .collect();
            let c_bg = (0..CELLS)
                .find(|c| !occupied_cells.contains(c))
                .expect("empty background cell");
            let sid_bg = ws
                .patho
                .arena
                .insert_excised(ws.tick, 0xAAAA_BBBB_0000_0001, 0, [None, None])
                .unwrap();
            ws.patho
                .field
                .deposit_from_pool(
                    Pool::Space,
                    c_bg,
                    sid_bg,
                    delta,
                    &mut ws.ledger,
                    Some(&mut ws.patho.arena),
                )
                .unwrap();
            assert_eq!(ws.ledger.amount(Pool::Particles, Species::Organic), target_part);

            let snap_patho = ws.patho.clone();
            let snap_led = ws.ledger.clone();
            let snap_bios: Vec<(u64, i64, f64)> = ws
                .life
                .organisms
                .iter()
                .map(|o| (o.id, o.biomass, o.autotrophic_stock()))
                .collect();
            let snap_det = ws.life.cell_detritus().to_vec();
            let snap_log = ws.patho_clade_log.clone();

            assert_eq!(ws.seed_viral_strains(2), Err("overflow"));
            assert_eq!(ws.patho, snap_patho);
            assert_eq!(ws.ledger, snap_led);
            assert_eq!(
                ws.life
                    .organisms
                    .iter()
                    .map(|o| (o.id, o.biomass, o.autotrophic_stock()))
                    .collect::<Vec<_>>(),
                snap_bios
            );
            assert_eq!(ws.life.cell_detritus(), snap_det.as_slice());
            assert_eq!(ws.patho_clade_log, snap_log);
            assert_eq!(ws.audit(), Ok(()));
        }

        // W34-1b: When the chosen candidate host has all MAX_HOST_INFECTIONS (4) infection slots occupied,
        // seed_viral_strains(1) skips optional intracellular 4-umol inoculation cleanly and charges EXCISE_MASS_UMOL * 2 = 8.
        {
            let mut wf = World::new(CANONICAL_SEED).unwrap();
            wf.last_registered_host_id = wf.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
            let sea = wf.geo.sea_level_m(wf.tick);
            let can_seed = |o: &sim_life::Organism| -> bool {
                let floor = o
                    .structural_biomass()
                    .saturating_add(2)
                    .max(sim_patho::MIN_HOST_BIOMASS);
                o.land.is_none()
                    && wf.geo.elevation_m(o.cell % CELLS, wf.tick) < sea
                    && o.biomass >= 20
                    && o.biomass.saturating_sub(sim_patho::EXCISE_MASS_UMOL * 2) >= floor
            };
            let mut counts = vec![0usize; CELLS];
            for o in &wf.life.organisms {
                if can_seed(o) {
                    counts[o.cell % CELLS] += 1;
                }
            }
            let top_idx = (0..wf.life.organisms.len())
                .filter(|&i| can_seed(&wf.life.organisms[i]))
                .max_by_key(|&i| (counts[wf.life.organisms[i].cell % CELLS], std::cmp::Reverse(i)))
                .expect("top candidate");
            let top_id = wf.life.organisms[top_idx].id;
            let full_sids: Vec<u32> = (0..sim_patho::MAX_HOST_INFECTIONS)
                .map(|slot| {
                    wf.patho
                        .arena
                        .insert_excised(wf.tick, 0x1111_0001u64 + slot as u64, 0, [None, None])
                        .unwrap()
                })
                .collect();
            let mut st_full = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ] {
                for s in protocol::chemistry::ALL {
                    st_full[p as usize][s as usize] = wf.ledger.amount(p, s);
                }
            }
            st_full[Pool::Space as usize][Species::Organic as usize] +=
                4 * (sim_patho::MAX_HOST_INFECTIONS as i64);
            wf.ledger = Ledger::from_stock(st_full).unwrap();
            wf.initial = wf.ledger.totals();
            for sid in full_sids {
                wf.patho
                    .inoculate_host(top_id, sid, 4, true, Pool::Space, &mut wf.ledger)
                    .unwrap();
            }
            wf.patho_clade_log = Some(BTreeMap::from([(
                top_id,
                HostPathoCladeStats {
                    excised_umol: i64::MAX - (sim_patho::EXCISE_MASS_UMOL * 2),
                    ..Default::default()
                },
            )]));
            let bio_before = wf.life.organisms[top_idx].biomass;
            let seeded = wf.seed_viral_strains(1).unwrap();
            assert_eq!(seeded.len(), 1);
            assert_eq!(bio_before - wf.life.organisms[top_idx].biomass, sim_patho::EXCISE_MASS_UMOL * 2);
            assert_eq!(wf.patho_clade_log.as_ref().unwrap()[&top_id].excised_umol, i64::MAX);
            assert_eq!(wf.audit(), Ok(()));
        }

        // W34-2: register_newborns_and_excise succeeds cleanly on a non-excising tick even when excised_umol == i64::MAX.
        {
            let mut wr = World::new(CANONICAL_SEED).unwrap();
            wr.patho.excision_enabled = true;
            let nb_idx = wr
                .life
                .organisms
                .iter()
                .position(|o| {
                    o.land.is_none()
                        && o.biomass > 20
                        && o.biomass.saturating_sub(sim_patho::EXCISE_MASS_UMOL)
                            >= o.structural_biomass().saturating_add(2).max(sim_patho::MIN_HOST_BIOMASS)
                })
                .expect("eligible organism");
            let nb_id = wr.life.organisms[nb_idx].id;
            wr.last_registered_host_id = nb_id.saturating_sub(1);
            wr.patho_clade_log = Some(BTreeMap::from([(
                nb_id,
                HostPathoCladeStats {
                    excised_umol: i64::MAX,
                    ..Default::default()
                },
            )]));
            let t_skip = (wr.tick + 1..wr.tick + 20_000)
                .find(|&t| !sim_patho::PathoWorld::would_excise(wr.seed, t, nb_id, 1.5e-4))
                .expect("non-excising tick");
            assert_eq!(wr.register_newborns_and_excise(t_skip), Ok(()));
            assert!(wr.last_registered_host_id >= nb_id);
            assert_eq!(wr.patho_clade_log.as_ref().unwrap()[&nb_id].excised_umol, i64::MAX);
            assert_eq!(wr.audit(), Ok(()));
        }

        // W34-3: Geo::record_fossil & World::process_new_deaths commit fossils cleanly across u64 draw space.
        {
            let mut wp = World::new(CANONICAL_SEED).unwrap();
            let mut sample_fossil = wp.life.organisms[0].fossil_summary(wp.tick, true);
            sample_fossil.mineral_q = 255;
            let _ = wp.geo.record_fossil(0, sample_fossil.clone(), 100.0, 0.0);

            let dead_rec = sim_life::DeathRecord {
                tick: wp.tick,
                id: 99_999_999,
                cell: 0,
                cause: DeathCause::Senescence,
                biomass: 0,
                mineral_fraction: 1.0,
                fossil: sample_fossil,
                fixed: 0,
                ingested: 0,
                oxidized: 0,
                fermented: 0,
            };
            wp.life.deaths += 1;
            wp.life.restore_pending_deaths_with_origins(vec![(dead_rec, None)]);
            assert_eq!(wp.process_new_deaths(), Ok(()));
            assert_eq!(wp.audit(), Ok(()));
        }

        // W34-4a: Public float-stock fractional maintenance (0.2529296875 ATP, inv=0.125 -> 0.2504296875)
        // funds 1 hijack unit (`250 uJ`) instead of losing 1 uJ to initial floor truncation.
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            pw.ensure_host(77).immune_investment = 0.125;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 100;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xFACE_BBBB_0000_0002, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(77, sid, 100, false, Pool::Detritus, &mut led)
                .unwrap();
            let mut gen = Genome::default();
            let mut bio = 100i64;
            let mut atp = 0.2529296875f64;
            let mut ctx = HostContext {
                host_id: 77,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source(CANONICAL_SEED, 3, &mut ctx, None, &mut led)
                .unwrap();
            assert_eq!(out.hijacked_umol, 1);
            assert_eq!(out.replication_atp_cost, 0.25);
            assert_eq!(out.replication_atp_cost_uj, 250);
            assert_eq!(out.atp_cost_uj, 252);
            let pre_3d = 0.2529296875f64 - 0.02 * 0.125 - 0.25;
            let prim_req = 0.25 * (0.03 * (1.0 / 30.0) * 0.125 * (pre_3d / 5.0)) * 101.0;
            assert!((atp - (pre_3d - prim_req)).abs() < 1e-15, "atp={atp:?}");
        }

        // W34-4b: exact_rem_atp at rem_int == 2^52 uJ with 0.5 uJ fractional maintenance debit
        // produces 4_503_599_627_370.495 ATP instead of rounding up to .496.
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            pw.ensure_host(88).immune_investment = 0.125;
            let stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            let mut led = Ledger::from_stock(stock).unwrap();
            let mut gen = Genome::default();
            let mut bio = 100i64;
            let atp_uj_start: i64 = (1i64 << 52) + 2;
            let mut atp = (atp_uj_start as f64) / 1000.0;
            let mut ctx = HostContext {
                host_id: 88,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    1,
                    &mut ctx,
                    None,
                    false,
                    atp_uj_start,
                    &mut led,
                )
                .unwrap();
            assert_eq!(
                atp.to_bits(),
                4_503_599_627_370.495f64.to_bits(),
                "got atp={atp:?}"
            );
            assert_ne!(atp.to_bits(), 4_503_599_627_370.496f64.to_bits());
            assert_eq!(out.immune_atp_cost_uj, 3);
            assert_eq!(out.atp_cost_uj, 3);
        }
    }

    #[test]
    fn wave35_astra63_remediations() {
        // W35-1a: Astra Case A — float-stock atp=0.2628125, inv=0.640625 leaves exact 0.25 ATP
        // after maintenance (20.0 * 0.640625 = 12.8125 uJ), funding 1 hijack unit (250 uJ).
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            pw.ensure_host(701).immune_investment = 0.640625;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 100;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xFACE_CCCC_0000_0001, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(701, sid, 100, false, Pool::Detritus, &mut led)
                .unwrap();
            let mut gen = Genome::default();
            let mut bio = 100i64;
            let mut atp = 0.2628125f64;
            let mut ctx = HostContext {
                host_id: 701,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source(CANONICAL_SEED, 3, &mut ctx, None, &mut led)
                .unwrap();
            assert_eq!(out.hijacked_umol, 1, "expected 1 hijack unit for Case A");
            assert_eq!(out.replication_atp_cost_uj, 250);
            assert_eq!(out.replication_atp_cost, 0.25);
        }

        // W35-1b: Astra Case B — exact_atp_uj=555, inv=0.625, two self-reactive memory slots
        // [0.5625, 0.9375] (12.5 + 109.6875 + 182.8125 = 305.0 uJ -> exact 250 uJ left -> 1 hijack).
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let h = pw.ensure_host(702);
            h.immune_investment = 0.625;
            let mut gen = Genome::default();
            h.memory[0] = !gen.self_tag;
            h.memory_strength[0] = 0.5625;
            h.memory[1] = !gen.self_tag;
            h.memory_strength[1] = 0.9375;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 100;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xFACE_CCCC_0000_0002, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(702, sid, 100, false, Pool::Detritus, &mut led)
                .unwrap();
            let mut bio = 100i64;
            let mut atp = 0.555f64;
            let mut ctx = HostContext {
                host_id: 702,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    555,
                    &mut led,
                )
                .unwrap();
            assert_eq!(out.hijacked_umol, 1, "expected 1 hijack unit for Case B");
            assert_eq!(out.replication_atp_cost_uj, 250);
            assert_eq!(out.immune_atp_cost_uj, 305);
            assert_eq!(out.atp_cost_uj, 555);
        }

        // W35-1c: 24-bit f32 complement strengths (1 - 2^-24, 2^-24) at inv=0.5, exact_atp_uj=440
        // sum to 10 + 180 = 190.0 uJ via two_sum without catastrophic cancellation -> 250 uJ left.
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let h = pw.ensure_host(703);
            h.immune_investment = 0.5;
            let mut gen = Genome::default();
            let eps = f32::from_bits(0x3380_0000); // 2^-24
            h.memory[0] = !gen.self_tag;
            h.memory_strength[0] = 1.0f32 - eps;
            h.memory[1] = !gen.self_tag;
            h.memory_strength[1] = eps;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 100;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xFACE_CCCC_0000_0003, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(703, sid, 100, false, Pool::Detritus, &mut led)
                .unwrap();
            let mut bio = 100i64;
            let mut atp = 0.440f64;
            let mut ctx = HostContext {
                host_id: 703,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    440,
                    &mut led,
                )
                .unwrap();
            assert_eq!(out.hijacked_umol, 1, "expected 1 hijack unit for W35-1c");
            assert_eq!(out.replication_atp_cost_uj, 250);
            assert_eq!(out.immune_atp_cost_uj, 190);
            assert_eq!(out.atp_cost_uj, 440);
        }

        // W35-2a: When every candidate marine host has all MAX_HOST_INFECTIONS (4) slots occupied
        // AND its cell already holds 8 strains each >= 8 umol, seed_viral_strains must NOT excise
        // an immediately extinct strain or return an extinct strain ID.
        {
            let mut ws = World::new(CANONICAL_SEED).unwrap();
            ws.last_registered_host_id = ws.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
            let sea = ws.geo.sea_level_m(ws.tick);
            let c_marine = (0..CELLS)
                .find(|&c| ws.geo.elevation_m(c, ws.tick) < sea)
                .expect("marine cell");
            for o in &mut ws.life.organisms {
                o.cell = c_marine;
                o.land = None;
                o.position[2] = ws.geo.elevation_m(c_marine, ws.tick) + 0.5;
            }
            let host_ids: Vec<u64> = ws.life.organisms.iter().map(|o| o.id).collect();
            let max_c = sim_patho::field::MAX_CELL_STRAINS;
            let mut sids_pool = Vec::new();
            for s_idx in 0..(sim_patho::MAX_HOST_INFECTIONS + max_c) {
                sids_pool.push(
                    ws.patho
                        .arena
                        .insert_excised(ws.tick, 0x7700_0001u64 + s_idx as u64, 0, [None, None])
                        .unwrap(),
                );
            }
            let extra_space =
                (host_ids.len() as i64) * 4 * (sim_patho::MAX_HOST_INFECTIONS as i64)
                    + (max_c as i64) * 10;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ] {
                for s in protocol::chemistry::ALL {
                    stock[p as usize][s as usize] = ws.ledger.amount(p, s);
                }
            }
            stock[Pool::Space as usize][Species::Organic as usize] += extra_space;
            ws.ledger = Ledger::from_stock(stock).unwrap();
            ws.initial = ws.ledger.totals();
            for &hid in &host_ids {
                for slot in 0..sim_patho::MAX_HOST_INFECTIONS {
                    ws.patho
                        .inoculate_host(hid, sids_pool[slot], 4, true, Pool::Space, &mut ws.ledger)
                        .unwrap();
                }
            }
            for k in 0..max_c {
                ws.patho
                    .field
                    .deposit_from_pool(
                        Pool::Space,
                        c_marine,
                        sids_pool[sim_patho::MAX_HOST_INFECTIONS + k],
                        10,
                        &mut ws.ledger,
                        Some(&mut ws.patho.arena),
                    )
                    .unwrap();
            }
            let exc_before = ws.patho.total_excisions;
            let bios_before: Vec<i64> = ws.life.organisms.iter().map(|o| o.biomass).collect();
            let created = ws.seed_viral_strains(2).unwrap();
            assert!(created.is_empty(), "created={created:?}");
            assert_eq!(ws.patho.total_excisions, exc_before);
            assert_eq!(
                ws.life.organisms.iter().map(|o| o.biomass).collect::<Vec<_>>(),
                bios_before
            );
            assert_eq!(ws.audit(), Ok(()));
        }

        // W35-2b: When the densest cell's hosts are fully saturated (4 host slots + 8 cell slots >= 8 umol)
        // while an unsaturated marine host remains in another cell, seed_viral_strains skips the
        // saturated cell cleanly and returns a genuinely extant strain ID.
        {
            let mut ws = World::new(CANONICAL_SEED).unwrap();
            ws.last_registered_host_id = ws.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
            let sea = ws.geo.sea_level_m(ws.tick);
            let marine_cells: Vec<usize> = (0..CELLS)
                .filter(|&c| ws.geo.elevation_m(c, ws.tick) < sea)
                .take(2)
                .collect();
            assert_eq!(marine_cells.len(), 2);
            let c_sat = marine_cells[0];
            let c_free = marine_cells[1];
            for o in &mut ws.life.organisms {
                o.cell = c_sat;
                o.land = None;
                o.position[2] = ws.geo.elevation_m(c_sat, ws.tick) + 0.5;
            }
            let last_idx = ws.life.organisms.len() - 1;
            ws.life.organisms[last_idx].cell = c_free;
            ws.life.organisms[last_idx].position[2] = ws.geo.elevation_m(c_free, ws.tick) + 0.5;

            let max_c = sim_patho::field::MAX_CELL_STRAINS;
            let sat_ids: Vec<u64> = ws.life.organisms[..last_idx].iter().map(|o| o.id).collect();
            let mut sids_pool = Vec::new();
            for s_idx in 0..(sim_patho::MAX_HOST_INFECTIONS + max_c) {
                sids_pool.push(
                    ws.patho
                        .arena
                        .insert_excised(ws.tick, 0x8800_0001u64 + s_idx as u64, 0, [None, None])
                        .unwrap(),
                );
            }
            let extra_space =
                (sat_ids.len() as i64) * 4 * (sim_patho::MAX_HOST_INFECTIONS as i64)
                    + (max_c as i64) * 10;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            for p in [
                Pool::Air,
                Pool::Ocean,
                Pool::Fresh,
                Pool::Ice,
                Pool::Soil,
                Pool::Sediment,
                Pool::Crust,
                Pool::Mantle,
                Pool::Living,
                Pool::Detritus,
                Pool::Props,
                Pool::Particles,
                Pool::Space,
            ] {
                for s in protocol::chemistry::ALL {
                    stock[p as usize][s as usize] = ws.ledger.amount(p, s);
                }
            }
            stock[Pool::Space as usize][Species::Organic as usize] += extra_space;
            ws.ledger = Ledger::from_stock(stock).unwrap();
            ws.initial = ws.ledger.totals();
            for &hid in &sat_ids {
                for slot in 0..sim_patho::MAX_HOST_INFECTIONS {
                    ws.patho
                        .inoculate_host(hid, sids_pool[slot], 4, true, Pool::Space, &mut ws.ledger)
                        .unwrap();
                }
            }
            for k in 0..max_c {
                ws.patho
                    .field
                    .deposit_from_pool(
                        Pool::Space,
                        c_sat,
                        sids_pool[sim_patho::MAX_HOST_INFECTIONS + k],
                        10,
                        &mut ws.ledger,
                        Some(&mut ws.patho.arena),
                    )
                    .unwrap();
            }

            let created = ws.seed_viral_strains(1).unwrap();
            assert_eq!(created.len(), 1);
            let st = ws.patho.arena.get(created[0]).expect("extant strain");
            assert!(st.is_extant(), "strain must have live field or host mass");
            assert_eq!(ws.audit(), Ok(()));
        }
    }

    #[test]
    fn wave36_astra63_remediations() {
        // W36-1a: Astra float-stock slot-order invariance — atp=0.375, inv=1.0, self-reactive
        // strengths [0.0625, 0.375] and [0.375, 0.0625] both spend 20 + 15 + 90 = 125 uJ and leave
        // exact 250 uJ (0.25 ATP) to fund 1 hijack unit regardless of sequential slot order.
        for (idx, order) in [[0.0625f32, 0.375f32], [0.375f32, 0.0625f32]].iter().enumerate() {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 800 + idx as u64;
            let mut gen = Genome::default();
            {
                let h = pw.ensure_host(hid);
                h.immune_investment = 1.0;
                h.memory[0] = !gen.self_tag;
                h.memory_strength[0] = order[0];
                h.memory[1] = !gen.self_tag;
                h.memory_strength[1] = order[1];
            }
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 100;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, 0xFACE_DDDD_0000_0001 + idx as u64, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(hid, sid, 100, false, Pool::Detritus, &mut led)
                .unwrap();
            let mut bio = 100i64;
            let mut atp = 0.375f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source(CANONICAL_SEED, 3, &mut ctx, None, &mut led)
                .unwrap();
            assert_eq!(out.hijacked_umol, 1, "order={order:?}");
            assert_eq!(out.replication_atp_cost_uj, 250, "order={order:?}");
            assert_eq!(out.immune_atp_cost_uj, 125, "order={order:?}");
            assert_eq!(out.atp_cost_uj, 375, "order={order:?}");
            assert_eq!(atp, 0.0, "order={order:?}");
        }

        // W36-1b: Astra exact & float-stock hijacking + primary immunity exactness —
        // (1) Pass 1 hijacking runs before Pass 2 immunity: atp=265 uJ, maint=15 -> rem=250 uJ,
        // slot 1 hijacks exact 1 (250 uJ), leaving exact 0 (use_exact=true) or exact 15/2^50 uJ
        // (use_exact=false) before Pass 2 applies `(1 - 3/128) * (1 - 303/80_000)`.
        for use_exact in [true, false] {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = if use_exact { 810 } else { 811 };
            pw.ensure_host(hid).immune_investment = 0.75;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 20;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 200;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid0 = pw
                .arena
                .insert_excised(1, 0xFACE_DDDD_0000_0010, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid0).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.0;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            let sid1 = pw
                .arena
                .insert_excised(1, 0xFACE_DDDD_0000_0011, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid1).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.5;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(hid, sid0, 25, false, Pool::Detritus, &mut led)
                .unwrap();
            pw.inoculate_host(hid, sid1, 100, false, Pool::Detritus, &mut led)
                .unwrap();
            pw.hosts
                .get_mut(&hid)
                .unwrap()
                .infections[0]
                .as_mut()
                .unwrap()
                .age_ticks = 24;

            let mut gen = Genome::default();
            let mut bio = 20i64;
            let mut atp = 0.265f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = if use_exact {
                pw.step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    265,
                    &mut led,
                )
                .unwrap()
            } else {
                pw.step_host_with_source(CANONICAL_SEED, 3, &mut ctx, None, &mut led)
                    .unwrap()
            };
            assert_eq!(out.hijacked_umol, 1, "use_exact={use_exact}");
            assert_eq!(out.replication_atp_cost_uj, 250, "use_exact={use_exact}");
            assert_eq!(out.immune_atp_cost_uj, 15, "use_exact={use_exact}");
            assert_eq!(out.atp_cost_uj, 265, "use_exact={use_exact}");
            if use_exact {
                assert_eq!(atp, 0.0, "use_exact={use_exact}");
            } else {
                let expected = (15.0 / ((1u64 << 50) as f64))
                    * (1.0 - 3.0 / 128.0)
                    * (1.0 - 303.0 / 80_000.0)
                    / 1000.0;
                assert!(
                    (atp - expected).abs() < 1e-22,
                    "use_exact={use_exact} atp={atp:?} expected={expected:?}"
                );
            }
        }
        // (2) Exact 271 uJ primary immunity check (`sid0` age=24->25, load=25, inv=0.75, zero hijacking):
        // maint=15 -> rem=256 uJ -> exact primary debit 256 * (0.75 * 25 * 25 / 20_000) = 6 uJ -> 0.25 ATP left.
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 812u64;
            pw.ensure_host(hid).immune_investment = 0.75;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 20;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 200;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid0 = pw
                .arena
                .insert_excised(1, 0xFACE_DDDD_0000_0012, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid0).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.0;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(hid, sid0, 25, false, Pool::Detritus, &mut led)
                .unwrap();
            pw.hosts
                .get_mut(&hid)
                .unwrap()
                .infections[0]
                .as_mut()
                .unwrap()
                .age_ticks = 24;
            let mut gen = Genome::default();
            let mut bio = 20i64;
            let mut atp = 0.271f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    271,
                    &mut led,
                )
                .unwrap();
            assert_eq!(out.hijacked_umol, 0);
            assert_eq!(out.immune_atp_cost_uj, 21);
            assert_eq!(out.atp_cost_uj, 21);
            assert_eq!(atp, 0.25);
        }

        // W36-1c: Exact clonal recall expenditure (5020 uJ, inv=1.0 -> 5000 uJ rem -> atp_avail=1.0;
        // exact match strength=0.5, load=10 -> 450 + 595 = 1045 uJ -> exact 3955 uJ remaining).
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 820;
            let mut gen = Genome::default();
            gen.self_tag = 0;
            let strain_key = 0x5555_AAAA_5555_AAAAu64;
            {
                let h = pw.ensure_host(hid);
                h.immune_investment = 1.0;
                h.memory[0] = !strain_key;
                // Section 1 applies `* 0.99995f32` decay right before Section 3d clonal recall;
                // `0x3F00_01A4` decays cleanly to exact `0.5f32`.
                h.memory_strength[0] = f32::from_bits(0x3F00_01A4);
            }
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 100;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 100;
            let mut led = Ledger::from_stock(stock).unwrap();
            let sid = pw
                .arena
                .insert_excised(1, strain_key, 0, [None, None])
                .unwrap();
            {
                let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                st.mut_rate = 0.0;
                st.hijack_rate = 0.0;
                st.burst_threshold = i64::MAX;
                st.latency_prob = 0.0;
            }
            pw.inoculate_host(hid, sid, 10, false, Pool::Detritus, &mut led)
                .unwrap();
            let mut bio = 100i64;
            let mut atp = 5.020f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    5020,
                    &mut led,
                )
                .unwrap();
            assert_eq!(out.hijacked_umol, 0);
            assert_eq!(out.immune_atp_cost_uj, 1065);
            assert_eq!(out.atp_cost_uj, 1065);
            assert_eq!(atp, 3.955);
        }
    }

    #[test]
    fn wave37_astra63_remediations() {
        // W37-1a: Astra primary immunity slot-order & exact rational invariance —
        // (a) 1300 uJ, inv=1.0, age 24->25, loads [32, 175, 175] vs [175, 175, 32] (hijack off):
        //     exact expenditure is 20 + 530 = 550 uJ -> 0.75 ATP remaining for both slot orders.
        // (b) With slot 3 active (`hijack_rate = 0.5`, load 100) at 1300 uJ, both slot orders
        //     yield bit-identical hijack (5 -> 1250 uJ), immune cost, total cost, and remaining ATP.
        for active_hijack in [false, true] {
            let mut outs = Vec::new();
            let mut rem_atps = Vec::new();
            for (idx, loads) in [[32i64, 175, 175], [175i64, 175, 32]].iter().enumerate() {
                let mut pw = PathoWorld::new(4);
                pw.set_immune_enabled(true);
                let hid = 900 + (if active_hijack { 20 } else { 0 }) + idx as u64;
                pw.ensure_host(hid).immune_investment = 1.0;
                let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
                stock[Pool::Living as usize][Species::Organic as usize] = 100;
                stock[Pool::Detritus as usize][Species::Organic as usize] = 1000;
                let mut led = Ledger::from_stock(stock).unwrap();
                let n_slots = if active_hijack { 4 } else { 3 };
                let mut sids = [0u32; 4];
                for k in 0..n_slots {
                    let sid = pw
                        .arena
                        .insert_excised(
                            1,
                            0xFACE_EEEE_0000_0010u64 + ((idx * 10 + k) as u64),
                            0,
                            [None, None],
                        )
                        .unwrap();
                    {
                        let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                        st.mut_rate = 0.0;
                        st.hijack_rate = if active_hijack && k == 3 { 0.5 } else { 0.0 };
                        st.burst_threshold = i64::MAX;
                        st.latency_prob = 0.0;
                    }
                    sids[k] = sid;
                }
                for k in 0..3 {
                    pw.inoculate_host(hid, sids[k], loads[k], false, Pool::Detritus, &mut led)
                        .unwrap();
                    pw.hosts
                        .get_mut(&hid)
                        .unwrap()
                        .infections[k]
                        .as_mut()
                        .unwrap()
                        .age_ticks = 24;
                }
                if active_hijack {
                    pw.inoculate_host(hid, sids[3], 100, false, Pool::Detritus, &mut led)
                        .unwrap();
                }

                let mut gen = Genome::default();
                let mut bio = 100i64;
                let mut atp = 1.3f64;
                let mut ctx = HostContext {
                    host_id: hid,
                    cell: 0,
                    genome: &mut gen,
                    biomass: &mut bio,
                    min_structural_biomass: 2,
                    atp: &mut atp,
                    stress: 0.0,
                    uv_transmittance: 0.0,
                };
                let out = pw
                    .step_host_with_source_options_exact_uj(
                        CANONICAL_SEED,
                        3,
                        &mut ctx,
                        None,
                        false,
                        1300,
                        &mut led,
                    )
                    .unwrap();
                if !active_hijack {
                    assert_eq!(out.hijacked_umol, 0, "loads={loads:?}");
                    assert_eq!(out.replication_atp_cost_uj, 0, "loads={loads:?}");
                    assert_eq!(out.immune_atp_cost_uj, 550, "loads={loads:?}");
                    assert_eq!(out.atp_cost_uj, 550, "loads={loads:?}");
                    assert_eq!(atp, 0.75, "loads={loads:?}");
                } else {
                    assert_eq!(out.hijacked_umol, 5, "loads={loads:?}");
                    assert_eq!(out.replication_atp_cost_uj, 1250, "loads={loads:?}");
                    assert!(out.immune_atp_cost_uj >= 20, "loads={loads:?}");
                }
                outs.push(out);
                rem_atps.push(atp);
            }
            assert_eq!(outs[0].hijacked_umol, outs[1].hijacked_umol);
            assert_eq!(outs[0].replication_atp_cost_uj, outs[1].replication_atp_cost_uj);
            assert_eq!(outs[0].immune_atp_cost_uj, outs[1].immune_atp_cost_uj);
            assert_eq!(outs[0].atp_cost_uj, outs[1].atp_cost_uj);
            assert_eq!(rem_atps[0].to_bits(), rem_atps[1].to_bits());
        }

        // W37-1b: Astra integer debit invariance — 500 uJ, inv=1.0, age 24->25, loads [8, 50] vs [50, 8].
        // Both orders sum to exact 54 + 1/2 uJ -> identical integer debit 55 uJ (not 54 vs 55).
        for (idx, loads) in [[8i64, 50], [50i64, 8]].iter().enumerate() {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 910 + idx as u64;
            pw.ensure_host(hid).immune_investment = 1.0;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 4;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 200;
            let mut led = Ledger::from_stock(stock).unwrap();
            for (k, &ld) in loads.iter().enumerate() {
                let sid = pw
                    .arena
                    .insert_excised(
                        1,
                        0xFACE_EEEE_0000_0100u64 + ((idx * 10 + k) as u64),
                        0,
                        [None, None],
                    )
                    .unwrap();
                {
                    let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                    st.mut_rate = 0.0;
                    st.hijack_rate = 0.0;
                    st.burst_threshold = i64::MAX;
                    st.latency_prob = 0.0;
                }
                pw.inoculate_host(hid, sid, ld, false, Pool::Detritus, &mut led)
                    .unwrap();
                pw.hosts
                    .get_mut(&hid)
                    .unwrap()
                    .infections[k]
                    .as_mut()
                    .unwrap()
                    .age_ticks = 24;
            }
            let mut gen = Genome::default();
            let mut bio = 4i64;
            let mut atp = 0.5f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    500,
                    &mut led,
                )
                .unwrap();
            assert_eq!(out.immune_atp_cost_uj, 55, "loads={loads:?}");
            assert_eq!(out.atp_cost_uj, 55, "loads={loads:?}");
            assert_eq!(atp, 0.4455, "loads={loads:?}");
        }

        // W37-2: Zero-expenditure huge float ATP conservation — inv=0.0 preserves exact bits of
        // 1_160_000_000_000_005.25f64 (zero ATP creation!), and inv=1.0 never exceeds initial ATP.
        for inv in [0.0f32, 1.0f32] {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = if inv == 0.0 { 920 } else { 921 };
            pw.ensure_host(hid).immune_investment = inv;
            let stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            let mut led = Ledger::from_stock(stock).unwrap();
            let mut gen = Genome::default();
            let mut bio = 50i64;
            let start_atp = 1_160_000_000_000_005.25f64;
            let mut atp = start_atp;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source(CANONICAL_SEED, 3, &mut ctx, None, &mut led)
                .unwrap();
            if inv == 0.0 {
                assert_eq!(out.atp_cost_uj, 0);
                assert_eq!(atp.to_bits(), start_atp.to_bits(), "got atp={atp:?}");
            } else {
                assert!(atp <= start_atp, "atp={atp:?} > start_atp={start_atp:?}");
                assert_eq!(out.immune_atp_cost_uj, 20);
            }
        }

        // W37-3: Gate 2C twin invariance under same-tick burst into an initially empty cell when
        // co-located host 1 holds unrelated memory (`immune_on` vs `immune_off` must match on tick 1
        // and expose identically on tick 2).
        {
            let build = |immune_on: bool| -> World {
                let mut w = World::new(CANONICAL_SEED).unwrap();
                w.life.organisms.truncate(2);
                for o in &mut w.life.organisms {
                    o.cell = 0;
                    o.land = None;
                    o.biomass = 40;
                    *o.autotrophic_stock_mut() = o.autotrophic_stock().min(40.0);
                    o.atp_uj = 50_000;
                }
                {
                    let o1 = &mut w.life.organisms[1];
                    let g1 = &mut *o1.genome;
                    g1.self_tag = 0;
                    g1.surface_tags = [
                        0x5555_AAAA_5555_AAAA,
                        0x3333_CCCC_3333_CCCC,
                        0x00FF_00FF_00FF_00FF,
                    ];
                }
                let id0 = w.life.organisms[0].id;
                let id1 = w.life.organisms[1].id;
                w.last_registered_host_id = id0.max(id1);

                // Perfect binding key against host 1 (`!surface_tags[0]`), burst_threshold=64 so
                // burst occurs on tick 1 into initially empty cell 0.
                let burst_key = !0x5555_AAAA_5555_AAAAu64;
                let mut st =
                    sim_patho::MobileStrain::new_excised(0, 0, burst_key, 0, [None, None]);
                st.hijack_rate = 0.0;
                st.burst_threshold = 64;
                st.latency_prob = 0.0;
                let sid = w.patho.arena.insert_custom(st).unwrap();
                w.patho
                    .inoculate_host(id0, sid, 64, false, Pool::Living, &mut w.ledger)
                    .unwrap();
                let rem_live = w.ledger.amount(Pool::Living, Species::Organic)
                    - (w.life.organic_total_i128() as i64);
                if rem_live > 0 {
                    w.ledger
                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem_live)
                        .unwrap();
                    w.life.deposit_bed_detritus(0, rem_live);
                }

                w.patho.set_immune_enabled(immune_on);
                {
                    let h1 = w.patho.ensure_host(id1);
                    h1.immune_enabled = true;
                    // Unrelated memory pattern (32 bits from !self_tag=u64::MAX, 32 bits from !burst_key).
                    h1.memory[0] = 0x0F0F_0F0F_0F0F_0F0Fu64;
                    h1.memory_strength[0] = 0.9;
                }
                w
            };

            let mut w_on = build(true);
            let mut w_off = build(false);
            let id1 = w_on.life.organisms[1].id;
            let t1 = w_on.tick + PATHO_HOST_CADENCE_TICKS;
            w_on.step_patho_hosts(t1).unwrap();
            w_off.step_patho_hosts(t1).unwrap();

            assert!(!w_on.patho.hosts[&id1].is_infected(), "same-tick burst exposed immune_on");
            assert!(!w_off.patho.hosts[&id1].is_infected(), "same-tick burst exposed immune_off");
            assert_eq!(w_on.patho.hosts[&id1].infections, w_off.patho.hosts[&id1].infections);

            // Advance field+host cadences until both twins experience cell 0 particles cleanly.
            let mut t_cur = t1;
            for _ in 0..64 {
                t_cur += PATHO_HOST_CADENCE_TICKS;
                w_on.step_patho_hosts(t_cur).unwrap();
                w_off.step_patho_hosts(t_cur).unwrap();
                assert_eq!(
                    w_on.patho.hosts[&id1].is_infected(),
                    w_off.patho.hosts[&id1].is_infected(),
                    "t_cur={t_cur}"
                );
                if w_on.patho.hosts[&id1].is_infected() {
                    break;
                }
            }
            assert!(w_on.patho.hosts[&id1].is_infected(), "expected delayed exposure across both twins");
            assert_eq!(w_on.patho.hosts[&id1].infections, w_off.patho.hosts[&id1].infections);
            assert_eq!(w_on.audit(), Ok(()));
            assert_eq!(w_off.audit(), Ok(()));
        }
    }

    #[test]
    fn wave38_astra63_remediations() {
        // W38-1: Arbitrary-precision DecDyadic immune accounting eliminates u128 overflow fallback
        // and slot-order sensitivity even with tiny self-reactive memory strength 2^-125 / 2^-149.
        for strength in [f32::from_bits(0x0100_0000), f32::from_bits(1)] {
            let mut results_2slot = Vec::new();
            for (idx, loads) in [[8i64, 50], [50i64, 8]].iter().enumerate() {
                let mut pw = PathoWorld::new(4);
                pw.set_immune_enabled(true);
                let hid = 950 + idx as u64 + if strength.to_bits() == 1 { 10 } else { 0 };
                let mut gen = Genome::default();
                {
                    let h = pw.ensure_host(hid);
                    h.immune_investment = 1.0;
                    h.memory[0] = !gen.self_tag;
                    h.memory_strength[0] = strength;
                }
                let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
                stock[Pool::Living as usize][Species::Organic as usize] = 100;
                stock[Pool::Detritus as usize][Species::Organic as usize] = 400;
                let mut led = Ledger::from_stock(stock).unwrap();
                for (k, &ld) in loads.iter().enumerate() {
                    let sid = pw
                        .arena
                        .insert_excised(
                            1,
                            0xFACE_AAAA_0000_0001u64 + ((idx * 10 + k) as u64),
                            0,
                            [None, None],
                        )
                        .unwrap();
                    {
                        let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                        st.mut_rate = 0.0;
                        st.hijack_rate = 0.0;
                        st.burst_threshold = i64::MAX;
                        st.latency_prob = 0.0;
                    }
                    pw.inoculate_host(hid, sid, ld, false, Pool::Detritus, &mut led)
                        .unwrap();
                    pw.hosts
                        .get_mut(&hid)
                        .unwrap()
                        .infections[k]
                        .as_mut()
                        .unwrap()
                        .age_ticks = 24;
                }
                let mut bio = 100i64;
                let mut atp = 0.5f64;
                let mut ctx = HostContext {
                    host_id: hid,
                    cell: 0,
                    genome: &mut gen,
                    biomass: &mut bio,
                    min_structural_biomass: 2,
                    atp: &mut atp,
                    stress: 0.0,
                    uv_transmittance: 0.0,
                };
                let out = pw
                    .step_host_with_source(CANONICAL_SEED, 3, &mut ctx, None, &mut led)
                    .unwrap();
                assert_eq!(out.immune_atp_cost_uj, 55, "strength={strength:?} loads={loads:?}");
                assert_eq!(out.atp_cost_uj, 55, "strength={strength:?} loads={loads:?}");
                assert_eq!(atp, 0.4455, "strength={strength:?} loads={loads:?}");
                results_2slot.push((out.atp_cost.to_bits(), out.immune_atp_cost.to_bits()));
            }
            assert_eq!(results_2slot[0], results_2slot[1], "strength={strength:?}");
        }

        // W38-2: Zero arithmetic overflow across chained primary immunity debits ([6, 7, 50] & 4-slot
        // [6, 7, 50, 99], inv=0.7f32, initial age_ticks=0 -> 1, 500 uJ) + bit-identical slot symmetry.
        let mut results_3slot = Vec::new();
        for (idx, loads) in [[6i64, 7, 50], [50i64, 7, 6]].iter().enumerate() {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 980 + idx as u64;
            pw.ensure_host(hid).immune_investment = 0.7f32;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 4;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 400;
            let mut led = Ledger::from_stock(stock).unwrap();
            for (k, &ld) in loads.iter().enumerate() {
                let sid = pw
                    .arena
                    .insert_excised(
                        1,
                        0xFACE_BBBB_0000_0001u64 + ((idx * 10 + k) as u64),
                        0,
                        [None, None],
                    )
                    .unwrap();
                {
                    let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                    st.mut_rate = 0.0;
                    st.hijack_rate = 0.0;
                    st.burst_threshold = i64::MAX;
                    st.latency_prob = 0.0;
                }
                pw.inoculate_host(hid, sid, ld, false, Pool::Detritus, &mut led)
                    .unwrap();
            }
            let mut gen = Genome::default();
            let mut bio = 4i64;
            let mut atp = 0.5f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    500,
                    &mut led,
                )
                .unwrap();
            results_3slot.push((
                out.atp_cost_uj,
                out.immune_atp_cost_uj,
                out.replication_atp_cost_uj,
                atp.to_bits(),
                out.atp_cost.to_bits(),
                out.immune_atp_cost.to_bits(),
                out.replication_atp_cost.to_bits(),
            ));
        }
        assert_eq!(results_3slot[0], results_3slot[1]);
        assert_eq!(results_3slot[0].4, 0x3f8e_dda8_9cae_83cc);
        assert_eq!(results_3slot[0].5, 0x3f8e_dda8_9cae_83cc);

        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 985;
            pw.ensure_host(hid).immune_investment = 0.7f32;
            let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            stock[Pool::Living as usize][Species::Organic as usize] = 4;
            stock[Pool::Detritus as usize][Species::Organic as usize] = 500;
            let mut led = Ledger::from_stock(stock).unwrap();
            for (k, &ld) in [6i64, 7, 50, 99].iter().enumerate() {
                let sid = pw
                    .arena
                    .insert_excised(1, 0xFACE_CCCC_0000_0001u64 + (k as u64), 0, [None, None])
                    .unwrap();
                {
                    let st = pw.arena.strains_mut_invalidate().get_mut(&sid).unwrap();
                    st.mut_rate = 0.0;
                    st.hijack_rate = 0.0;
                    st.burst_threshold = i64::MAX;
                    st.latency_prob = 0.0;
                }
                pw.inoculate_host(hid, sid, ld, false, Pool::Detritus, &mut led)
                    .unwrap();
            }
            let mut gen = Genome::default();
            let mut bio = 4i64;
            let mut atp = 0.5f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    500,
                    &mut led,
                )
                .unwrap();
            assert!(out.atp_cost_uj >= 14);
        }

        // W38-3: Single exact IEEE-754 RNE conversion eliminates double-rounding ATP loss at > 2^53.
        for (idx, (start_atp, inv, expected_uj, expected_atp)) in [
            (9_007_199_254_740_994.0f64, 1.0f32, 20i64, 9_007_199_254_740_994.0f64),
            (1_160_000_000_000_005.25f64, f32::from_bits(1), 0i64, 1_160_000_000_000_005.25f64),
            (f64::MAX, 1.0f32, 20i64, f64::MAX),
        ]
        .iter()
        .enumerate()
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 990 + idx as u64;
            pw.ensure_host(hid).immune_investment = *inv;
            let stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            let mut led = Ledger::from_stock(stock).unwrap();
            let mut gen = Genome::default();
            let mut bio = 50i64;
            let mut atp = *start_atp;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source(CANONICAL_SEED, 3, &mut ctx, None, &mut led)
                .unwrap();
            assert_eq!(out.atp_cost_uj, *expected_uj, "idx={idx}");
            assert_eq!(atp.to_bits(), expected_atp.to_bits(), "idx={idx} got={atp:?}");
        }

        // W39-1: Zero-balance `-0.0` bit preservation on zero-paid immune debit (`exact_atp_uj` Some(0) and None).
        for (idx, exact_arg) in [Some(0i64), None].iter().enumerate() {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 995 + idx as u64;
            pw.ensure_host(hid).immune_investment = 1.0f32;
            let stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            let mut led = Ledger::from_stock(stock).unwrap();
            let mut gen = Genome::default();
            let mut bio = 50i64;
            let mut atp = -0.0f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = match exact_arg {
                Some(u) => pw
                    .step_host_with_source_options_exact_uj(
                        CANONICAL_SEED,
                        3,
                        &mut ctx,
                        None,
                        false,
                        *u,
                        &mut led,
                    )
                    .unwrap(),
                None => pw
                    .step_host_with_source(CANONICAL_SEED, 3, &mut ctx, None, &mut led)
                    .unwrap(),
            };
            assert_eq!(out.atp_cost_uj, 0, "exact_arg={exact_arg:?}");
            assert_eq!(out.atp_cost, 0.0, "exact_arg={exact_arg:?}");
            assert_eq!(atp.to_bits(), (-0.0f64).to_bits(), "exact_arg={exact_arg:?}");
        }

        // W40-1: CleanIdle fast-path base_atp is bit-identical to slow step_host single-step RNE.
        for (idx, inv) in [0.7f32, 0.0f32, 1.0f32, 0.125f32, f32::NAN, f32::INFINITY]
            .iter()
            .enumerate()
        {
            let mut pw = PathoWorld::new(4);
            pw.set_immune_enabled(true);
            let hid = 1010 + idx as u64;
            {
                let h = pw.ensure_host(hid);
                h.immune_enabled = true;
                h.immune_investment = *inv;
            }
            let sim_patho::HostFastClass::CleanIdle { base_atp } = pw.fast_classify_host(hid, 0)
            else {
                panic!("expected CleanIdle for inv={inv:?}");
            };
            let stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
            let mut led = Ledger::from_stock(stock).unwrap();
            let mut gen = Genome::default();
            let mut bio = 50i64;
            let mut atp = 10.0f64;
            let mut ctx = HostContext {
                host_id: hid,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw
                .step_host_with_source_options_exact_uj(
                    CANONICAL_SEED,
                    3,
                    &mut ctx,
                    None,
                    false,
                    10_000,
                    &mut led,
                )
                .unwrap();
            assert_eq!(
                base_atp.to_bits(),
                out.atp_cost.to_bits(),
                "inv={inv:?} fast={:#x} slow={:#x}",
                base_atp.to_bits(),
                out.atp_cost.to_bits()
            );
            assert_eq!(
                base_atp.to_bits(),
                out.immune_atp_cost.to_bits(),
                "inv={inv:?}"
            );
            if *inv == 0.7f32 {
                assert_eq!(base_atp.to_bits(), 0x3f8c_ac08_28f5_c28f);
                assert_eq!(out.atp_cost_uj, 14);
            }
        }
    }

    #[test]
    fn stage_c_patho_senescence_commit_vs_rollback_and_spore_cleanup() {
        // 1. Rollback in `step_patho_hosts` must NOT accrue `senescence_load_ppm` / `senescence_rem`.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.use_age_expenditure_senescence = true;
            w.life.organisms.truncate(3);
            let id0 = w.life.organisms[0].id;
            let id1 = w.life.organisms[1].id;
            let id2 = w.life.organisms[2].id;
            for (ci, org) in w.life.organisms.iter_mut().enumerate() {
                org.cell = ci;
                org.body_water_umol = 0;
                org.damage = 0.0;
                org.set_senescence_load_ppm(100);
                org.set_senescence_rem(7);
            }
            w.life.organisms[0].atp_uj = 10_000;
            w.life.organisms[1].atp_uj = 100;
            w.life.organisms[2].atp_uj = 10_000;
            w.patho.set_payload_enabled(true);
            let sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0xAAAA_BBBB_CCCC_DDDD, 0, [None, None])
                .unwrap();
            w.patho
                .inoculate_host(id1, sid, 8, false, Pool::Living, &mut w.ledger)
                .unwrap();
            let rem_live = w.ledger.amount(Pool::Living, Species::Organic)
                - (w.life.organic_total_i128() as i64);
            if rem_live > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem_live)
                    .unwrap();
                w.life.deposit_bed_detritus(0, rem_live);
            }
            {
                let h2 = w.patho.ensure_host(id2);
                let anti = w.life.organisms[2].genome.self_tag ^ 0xFFFF_FFFF_FFFF_FFFF;
                h2.memory = [anti, anti, anti, anti, 0, 0, 0, 0];
                h2.memory_strength = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
            }
            let _ = id0;
            w.life.spent_uj = i128::MAX - 200;
            assert_eq!(
                w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS),
                Err("energy counter overflow")
            );
            for org in &w.life.organisms {
                assert_eq!(org.senescence_load_ppm(), 100, "rollback leaked senescence_load_ppm");
                assert_eq!(org.senescence_rem(), 7, "rollback leaked senescence_rem");
            }
            assert_eq!(w.audit(), Ok(()));
        }

        // 2. Both fast-path (`slow.is_empty()`) and slow-path commits charge exact `1_000_000 * spent_uj`.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.use_age_expenditure_senescence = true;
            w.life.organisms.truncate(1);
            let id0 = w.life.organisms[0].id;
            w.life.organisms[0].atp_uj = 10_000;
            w.life.organisms[0].set_senescence_load_ppm(0);
            w.life.organisms[0].set_senescence_rem(0);
            w.patho.set_immune_enabled(true);
            w.patho.ensure_host(id0).immune_investment = 0.7f32;
            let rem_live = w.ledger.amount(Pool::Living, Species::Organic)
                - (w.life.organic_total_i128() as i64);
            if rem_live > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem_live)
                    .unwrap();
                w.life.deposit_bed_detritus(0, rem_live);
            }
            assert!(matches!(
                w.patho.fast_classify_host(id0, 0),
                sim_patho::HostFastClass::CleanIdle { .. }
            ));
            let spent0 = w.life.spent_uj;
            w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS).unwrap();
            let fast_spent = (w.life.spent_uj - spent0) as u128;
            assert!(fast_spent > 0);
            assert_eq!(
                w.life.organisms[0].senescence_s(),
                1_000_000u128 * fast_spent,
                "fast-path pathogen ATP must accrue exact senescence"
            );

            // Slow path commit
            let sid = w
                .patho
                .arena
                .insert_excised(w.tick, 0xFACE_0000_0000_0001, 0, [None, None])
                .unwrap();
            w.patho
                .inoculate_host(id0, sid, 8, false, Pool::Detritus, &mut w.ledger)
                .unwrap();
            w.life.debit_bed_detritus(0, 8);
            let sen_before_slow = w.life.organisms[0].senescence_s();
            let spent_before_slow = w.life.spent_uj;
            w.step_patho_hosts(w.tick + 2 * PATHO_HOST_CADENCE_TICKS).unwrap();
            let slow_spent = (w.life.spent_uj - spent_before_slow) as u128;
            assert!(slow_spent > 0);
            assert_eq!(
                w.life.organisms[0].senescence_s() - sen_before_slow,
                1_000_000u128 * slow_spent,
                "slow-path pathogen ATP must accrue exact senescence"
            );
            assert_eq!(w.audit(), Ok(()));
        }

        // 3. Dormant spore senescence expiry inside `World::step()` cleans `patho.hosts` & audits clean.
        {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.use_age_expenditure_senescence = true;
            w.life.organisms.truncate(1);
            let spore_id = 9_999_001u64;
            let sp_bio = 20i64;
            let sp = sim_life::DormantSpore {
                id: spore_id,
                parent: 0,
                orig_birth_tick: 0,
                generation: 1,
                cell: 0,
                position: [0.0, 0.0, -2.0],
                genome: w.life.organisms[0].genome.as_ref().clone(),
                biomass: sp_bio,
                autotrophic_stock: sp_bio as f64,
                encyst_tick: 0,
                fixed: 0,
                ingested: 0,
                oxidized: 0,
                fermented: 0,
                second_parent: 0,
                damage: 0.0,
                senescence_load_ppm: sim_life::SENESCENCE_D_MAX - 1,
                senescence_rem: (sim_life::SENESCENCE_ATP_NORM_UJ as u16) - 1,
                last_senescence_tick: 0,
                dismantled_struct_c: 0,
            };
            w.life.spores.push(sp);
            let live_target = w.life.organic_total_i128() as i64;
            let rem_live = w.ledger.amount(Pool::Living, Species::Organic) - live_target;
            assert!(rem_live >= 0);
            if rem_live > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem_live)
                    .unwrap();
                w.life.deposit_bed_detritus(0, rem_live);
            }
            let sid = w
                .patho
                .arena
                .insert_excised(0, 0x1111_2222_3333_4444, 0, [None, None])
                .unwrap();
            w.patho
                .inoculate_host(spore_id, sid, 4, false, Pool::Detritus, &mut w.ledger)
                .unwrap();
            w.life.debit_bed_detritus(0, 4);
            assert!(w.patho.hosts.contains_key(&spore_id));
            w.advance(8).unwrap();
            assert!(
                !w.patho.hosts.contains_key(&spore_id),
                "expired spore must be pruned from patho.hosts"
            );
            assert!(w
                .last_step_deaths
                .iter()
                .any(|d| d.id == spore_id && d.cause == protocol::DeathCause::Senescence));
            assert_eq!(w.audit(), Ok(()));
        }

        // 4. Terminal senescence lethal death via BOTH fast path (`slow.is_empty()`) and slow path.
        for use_slow_path in [false, true] {
            let mut w = World::new(CANONICAL_SEED).unwrap();
            w.life.use_age_expenditure_senescence = true;
            w.life.organisms.truncate(1);
            let id0 = w.life.organisms[0].id;
            w.life.organisms[0].atp_uj = 10_000;
            w.life.organisms[0].set_senescence_load_ppm(0);
            w.life.organisms[0].set_senescence_rem(0);
            // Put organism 0 within 5 uJ of SENESCENCE_S_MAX (`CleanIdle` 0.7 inv charges 14 uJ > 5 uJ).
            w.life.organisms[0]
                .add_senescence_s(sim_life::SENESCENCE_S_MAX - 5_000_000);
            assert!(!w.life.organisms[0].is_senescent());
            w.patho.set_immune_enabled(true);
            w.patho.ensure_host(id0).immune_investment = 0.7f32;
            let rem_live = w.ledger.amount(Pool::Living, Species::Organic)
                - (w.life.organic_total_i128() as i64);
            if rem_live > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem_live)
                    .unwrap();
                w.life.deposit_bed_detritus(0, rem_live);
            }
            if use_slow_path {
                w.patho.set_payload_enabled(true);
                let sid = w
                    .patho
                    .arena
                    .insert_excised(w.tick, 0x2222_3333_4444_5555, 0, [None, None])
                    .unwrap();
                w.patho
                    .inoculate_host(id0, sid, 8, false, Pool::Detritus, &mut w.ledger)
                    .unwrap();
                w.life.debit_bed_detritus(0, 8);
            }
            let init0 = w.ledger.totals();
            w.step_patho_hosts(w.tick + PATHO_HOST_CADENCE_TICKS)
                .expect("terminal patho senescence commit must succeed");
            assert!(
                w.life.organisms.iter().all(|o| o.id != id0),
                "organism {id0} must be killed on terminal senescence (use_slow_path={use_slow_path})"
            );
            assert!(
                !w.patho.hosts.contains_key(&id0),
                "killed host {id0} must be removed from patho.hosts"
            );
            assert!(
                w.last_step_deaths
                    .iter()
                    .any(|d| d.id == id0 && d.cause == DeathCause::Senescence),
                "expected DeathCause::Senescence death record for host {id0}"
            );
            assert_eq!(w.ledger.totals(), init0);
            assert_eq!(w.audit(), Ok(()));
        }
    }

    #[test]
    #[ignore = "8T matched flag-cost comparison benchmark for Wave-1 release validation"]
    fn wave1_flag_cost_8t_bench() {
        use std::time::Instant;
        // Advance canonical World(830) to a multi-thousand-organism warmed state, then benchmark
        // 64 ticks at 8 Rayon threads across baseline / swept-only / all-four-Stage-C modes.
        let mut base = World::new(830).unwrap();
        base.advance(8_192).unwrap();
        assert_eq!(base.audit(), Ok(()));
        let org_cnt = base.life.organisms.len();

        let run_case = |label: &str,
                        swept: bool,
                        non_int_birth: bool,
                        sen: bool,
                        sed: bool|
         -> (f64, String) {
            let mut w = base.clone();
            w.life.set_predation_birth_modes(swept, non_int_birth);
            w.life.set_stage_c_modes(sen, sed);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .expect("build 8T pool");
            let mut warm_end = w.tick + 16;
            pool.install(|| w.advance(warm_end).unwrap());
            let mut best_ms_per_tick = f64::INFINITY;
            let mut h_end = String::new();
            for _rep in 0..3 {
                let mut wr = w.clone();
                let target = wr.tick + 64;
                let t0 = Instant::now();
                pool.install(|| wr.advance(target).unwrap());
                let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / 64.0;
                if dt_ms < best_ms_per_tick {
                    best_ms_per_tick = dt_ms;
                }
                assert_eq!(wr.audit(), Ok(()));
                assert_eq!(wr.ledger.totals(), wr.initial);
                h_end = wr.hash().unwrap();
                warm_end = target;
            }
            let _ = warm_end;
            println!(
                "WAVE1_FLAG_BENCH|label={label}|orgs={org_cnt}|best_ms_per_tick={best_ms_per_tick:.4}|hash={h_end}"
            );
            (best_ms_per_tick, h_end)
        };

        let (base_ms, _) = run_case("all_off", false, false, false, false);
        let (swept_ms, _) = run_case("swept_only", true, false, false, false);
        let (all4_ms, _) = run_case("stage_c_all4", true, true, true, true);
        let swept_delta = swept_ms - base_ms;
        let all4_delta = all4_ms - base_ms;
        println!(
            "WAVE1_FLAG_BENCH_SUMMARY|orgs={org_cnt}|all_off={base_ms:.4}|swept_only={swept_ms:.4}|stage_c_all4={all4_ms:.4}|swept_delta={swept_delta:.4}|all4_delta={all4_delta:.4}"
        );
        assert!(
            swept_delta <= 0.15,
            "swept_contact_predation 8T overhead exceeded 0.15 ms/tick: {swept_delta:.4} ms/tick"
        );
    }

    #[test]
    fn blake3_slice_hash_sensitivity_and_mass_preserving_collision_resistance() {
        let mut f_vals: Vec<f64> = (0..137usize).map(|i| (i as f64) * 0.375 + 1.25).collect();
        let f_base = hash_f64_slice_b3(&f_vals);
        for &idx in &[0usize, 15, 63, 136] {
            for bit in [0u32, 31, 52, 63] {
                let saved = f_vals[idx];
                f_vals[idx] = f64::from_bits(saved.to_bits() ^ (1u64 << bit));
                assert_ne!(
                    hash_f64_slice_b3(&f_vals),
                    f_base,
                    "f64 1-bit flip collision at idx={idx}, bit={bit}"
                );
                f_vals[idx] = saved;
            }
        }

        let mut i_vals: Vec<i64> = (0..137i64).map(|i| i.wrapping_mul(1_000_003) - 55).collect();
        let i_base = hash_i64_slice_b3(&i_vals);
        for &idx in &[0usize, 15, 63, 136] {
            for bit in [0u32, 31, 32, 63] {
                i_vals[idx] ^= 1i64 << bit;
                assert_ne!(
                    hash_i64_slice_b3(&i_vals),
                    i_base,
                    "i64 1-bit flip collision at idx={idx}, bit={bit}"
                );
                i_vals[idx] ^= 1i64 << bit;
            }
        }

        let mut w = World::new(831).unwrap();
        w.advance(8).unwrap();
        let hits0 = w.env_full_hits;
        let last_band = w.geo.temps.len() - 1;
        w.geo.temps[last_band] = f64::from_bits(w.geo.temps[last_band].to_bits() ^ 1);
        w.step().unwrap();
        assert_eq!(
            w.env_full_hits,
            hits0 + 1,
            "geo.temps 1-bit flip must invalidate env_buf"
        );

        w.advance(16).unwrap();
        let hits1 = w.env_full_hits;
        w.geo.ice[last_band] ^= 1i64 << 62;
        w.step().unwrap();
        assert_eq!(
            w.env_full_hits,
            hits1 + 1,
            "geo.ice 1-bit flip must invalidate env_buf"
        );

        let mid_idx = CELLS / 2;
        let f_before = w.env_full_field_hash.unwrap();
        w.field.amounts[mid_idx] ^= 1i64 << 33;
        assert_ne!(
            w.current_field_amounts_hash(),
            f_before,
            "surface field.amounts 1-bit flip must alter 256-bit BLAKE3 digest"
        );

        // Sol 6.2 algebraic mass-preserving collision probe: previously collided on custom 128-bit AVX2 hash.
        let mut w_col = World::new(831).unwrap();
        w_col.advance(8).unwrap();
        w_col.field.amounts.fill(0);
        for (i, a) in [(0, 10i64), (12, 874_169_335_133_996_805), (16, 1000), (28, 32_720_329_104)] {
            w_col.field.amounts[i] = a;
        }
        let pool_names = [
            Pool::Air,
            Pool::Ocean,
            Pool::Fresh,
            Pool::Ice,
            Pool::Soil,
            Pool::Sediment,
            Pool::Crust,
            Pool::Mantle,
            Pool::Living,
            Pool::Detritus,
            Pool::Props,
            Pool::Particles,
            Pool::Space,
        ];
        let mut stock = [[0i64; protocol::chemistry::SPECIES]; protocol::chemistry::POOLS];
        for p in pool_names {
            for s in protocol::chemistry::ALL {
                stock[p as usize][s as usize] = w_col.ledger.amount(p, s);
            }
        }
        stock[Pool::Soil as usize][Species::Np as usize] = 874_169_367_854_326_919;
        w_col.ledger = Ledger::from_stock(stock).unwrap();
        w_col.step().unwrap();
        let hash_a = w_col.current_field_amounts_hash();

        let mut colliding = w_col.clone();
        for (i, b) in [(0, 11i64), (12, 874_169_335_133_996_804), (16, 32_720_329_104), (28, 1000)] {
            colliding.field.amounts[i] = b;
        }
        let hash_b = colliding.current_field_amounts_hash();
        assert_ne!(
            hash_a, hash_b,
            "mass-preserving surface field permutation must not collide under BLAKE3"
        );

        let mut refetched = colliding.clone();
        refetched.geo.temps[0] = f64::from_bits(refetched.geo.temps[0].to_bits() ^ 1);
        colliding.step().unwrap();
        refetched.step().unwrap();
        assert_eq!(colliding.env_full_hits, refetched.env_full_hits);
        assert_eq!(colliding.env_buf()[16].local_np_norm, refetched.env_buf()[16].local_np_norm);
        assert_eq!(colliding.env_buf()[28].local_np_norm, refetched.env_buf()[28].local_np_norm);
        assert_eq!(colliding.field.mass(), refetched.field.mass());

        // Opt-18d snapshot invalidation edge cases: signed zero, shortened slice, deep-only isolation.
        let mut w_neg0 = World::new(831).unwrap();
        w_neg0.advance(8).unwrap();
        w_neg0.geo.temps[0] = 0.0;
        w_neg0.step().unwrap();
        let full_before_neg0 = w_neg0.env_full_hits;
        w_neg0.geo.temps[0] = -0.0;
        w_neg0.step().unwrap();
        assert_eq!(
            w_neg0.env_full_hits,
            full_before_neg0 + 1,
            "signed-zero flip in geo.temps must invalidate env_buf"
        );

        let mut w_deep = World::new(831).unwrap();
        w_deep.advance(9).unwrap();
        assert_eq!(w_deep.tick, 9);
        assert!(w_deep.field.amounts.len() > CELLS);
        let full_before_deep = w_deep.env_full_hits;
        w_deep.field.amounts[CELLS] ^= 1i64 << 20;
        w_deep.step().unwrap();
        assert_eq!(
            w_deep.env_full_hits,
            full_before_deep,
            "deep-only field.amounts edit must not spuriously invalidate surface cache"
        );

        let mut w_trunc = World::new(831).unwrap();
        w_trunc.advance(9).unwrap();
        w_trunc.field.amounts.truncate(CELLS - 1);
        assert_ne!(
            w_trunc.env_snap_cache.field_surface.as_slice(),
            surface_slice(&w_trunc.field.amounts),
            "shortened surface field.amounts slice must mismatch snapshot"
        );
    }

    #[test]
    fn world_viral_carrier_7cat_dormant_lifecycle_and_zero_drift() {
        let mut w = World::new(CANONICAL_SEED).unwrap();
        w.life.mutations_enabled = false;
        w.life.use_age_expenditure_senescence = false;
        w.life.use_energetic_germination = false;
        let init0 = w.ledger.totals();

        let sea = w.geo.sea_level_m(w.tick);
        let c_shelf = sim_life::sphere::sphere()
            .default_shelf_cells
            .iter()
            .copied()
            .find(|&c| {
                w.geo.elevation_m(c, w.tick) < sea - 1.0
                    && w.geo.temps[c] >= 278.0
                    && sim_life::sphere::sphere().pos[c][2].abs() < 0.7
            })
            .unwrap_or(sim_life::sphere::sphere().default_shelf_cells[0]);
        let elev = w.geo.elevation_m(c_shelf, w.tick);
        let c_shelf2 = sim_life::sphere::sphere().default_shelf_cells[1];

        let added = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 320)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        w.ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, added)
            .unwrap();
        w.life.deposit_bed_detritus(c_shelf, added);

        let g_basal = sim_life::development::basal(false);
        let mut seeded_ids = Vec::new();
        for _ in 0..5usize {
            let id = w
                .life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c_shelf,
                    [0.0, 0.0, (elev + 0.05).min(sea - 0.5)],
                    g_basal.clone(),
                    1,
                    48,
                )
                .unwrap();
            seeded_ids.push(id);
        }
        let (id_l1, id_l2, id_l3, id_d1, id_d2) = (
            seeded_ids[0],
            seeded_ids[1],
            seeded_ids[2],
            seeded_ids[3],
            seeded_ids[4],
        );
        for &id in &seeded_ids {
            w.patho.ensure_host(id);
        }
        w.last_registered_host_id = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);

        let mut sids = [0u32; 8];
        for (i, slot) in sids.iter_mut().enumerate() {
            *slot = w
                .patho
                .arena
                .insert_custom(sim_patho::MobileStrain::new_excised(
                    0,
                    w.tick,
                    0xFEDC_BA98_7654_3210u64 ^ ((i as u64 + 1) << 16),
                    i as u64 + 1,
                    [None, None],
                ))
                .unwrap();
        }
        let [s_live, s_dorm_1, s_dorm_2, s_field, s_live_dorm, s_live_field, s_dorm_field, s_all] =
            sids;

        let take_from_org = |orgs: &mut [sim_life::Organism], oid: u64, amount: i64| {
            let o = orgs.iter_mut().find(|o| o.id == oid).unwrap();
            let old = o.biomass;
            o.biomass -= amount;
            o.debit_autotrophic_on_external_loss(old, amount);
        };

        // 1. Live only (`s_live`) on id_l1 (3 umol)
        take_from_org(&mut w.life.organisms, id_l1, 3);
        w.patho
            .inoculate_host(id_l1, s_live, 3, false, Pool::Living, &mut w.ledger)
            .unwrap();

        // 2. Dormant single-carrier (`s_dorm_1`, 7 umol on id_d1) & multi-carrier (`s_dorm_2`, 4+5 umol on id_d1, id_d2)
        take_from_org(&mut w.life.organisms, id_d1, 7);
        w.patho
            .inoculate_host(id_d1, s_dorm_1, 7, false, Pool::Living, &mut w.ledger)
            .unwrap();
        take_from_org(&mut w.life.organisms, id_d1, 4);
        w.patho
            .inoculate_host(id_d1, s_dorm_2, 4, false, Pool::Living, &mut w.ledger)
            .unwrap();
        take_from_org(&mut w.life.organisms, id_d2, 5);
        w.patho
            .inoculate_host(id_d2, s_dorm_2, 5, false, Pool::Living, &mut w.ledger)
            .unwrap();

        // 3. Field only (`s_field`, 6 umol in c_shelf)
        take_from_org(&mut w.life.organisms, id_l2, 6);
        w.ledger
            .transfer(Pool::Living, Pool::Particles, Species::Organic, 6)
            .unwrap();
        w.patho
            .field
            .deposit_particles(c_shelf, s_field, 6, &mut w.ledger, Some(&mut w.patho.arena))
            .unwrap();

        // 4. Live + dormant (`s_live_dorm`: 2 umol in id_l2, 2 umol in id_d1)
        take_from_org(&mut w.life.organisms, id_l2, 2);
        w.patho
            .inoculate_host(id_l2, s_live_dorm, 2, false, Pool::Living, &mut w.ledger)
            .unwrap();
        take_from_org(&mut w.life.organisms, id_d1, 2);
        w.patho
            .inoculate_host(id_d1, s_live_dorm, 2, false, Pool::Living, &mut w.ledger)
            .unwrap();

        // 5. Live + field (`s_live_field`: 2 umol in id_l3, 4 umol in c_shelf2)
        take_from_org(&mut w.life.organisms, id_l3, 6);
        w.patho
            .inoculate_host(id_l3, s_live_field, 2, false, Pool::Living, &mut w.ledger)
            .unwrap();
        w.ledger
            .transfer(Pool::Living, Pool::Particles, Species::Organic, 4)
            .unwrap();
        w.patho
            .field
            .deposit_particles(c_shelf2, s_live_field, 4, &mut w.ledger, Some(&mut w.patho.arena))
            .unwrap();

        // 6. Dormant + field (`s_dorm_field`: 3 umol in id_d2, 4 umol in c_shelf2)
        take_from_org(&mut w.life.organisms, id_d2, 7);
        w.patho
            .inoculate_host(id_d2, s_dorm_field, 3, false, Pool::Living, &mut w.ledger)
            .unwrap();
        w.ledger
            .transfer(Pool::Living, Pool::Particles, Species::Organic, 4)
            .unwrap();
        w.patho
            .field
            .deposit_particles(c_shelf2, s_dorm_field, 4, &mut w.ledger, Some(&mut w.patho.arena))
            .unwrap();

        // 7. All three (`s_all`: 2 umol in id_l1, 3 umol in id_d2, 5 umol in c_shelf2)
        take_from_org(&mut w.life.organisms, id_l1, 2);
        w.patho
            .inoculate_host(id_l1, s_all, 2, false, Pool::Living, &mut w.ledger)
            .unwrap();
        take_from_org(&mut w.life.organisms, id_d2, 8);
        w.patho
            .inoculate_host(id_d2, s_all, 3, false, Pool::Living, &mut w.ledger)
            .unwrap();
        w.ledger
            .transfer(Pool::Living, Pool::Particles, Species::Organic, 5)
            .unwrap();
        w.patho
            .field
            .deposit_particles(c_shelf2, s_all, 5, &mut w.ledger, Some(&mut w.patho.arena))
            .unwrap();

        // Encyst `id_d1` and `id_d2` cleanly preserving Water/ATP/Organic ledgers.
        for hid in [id_d1, id_d2] {
            let idx = w.life.organisms.iter().position(|o| o.id == hid).unwrap();
            let mut o = w.life.organisms.remove(idx);
            if o.body_water_umol > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Fresh, Species::Water, o.body_water_umol)
                    .unwrap();
                o.body_water_umol = 0;
            }
            w.life.spent_uj += i128::from(o.atp_uj);
            o.atp_uj = 0;
            w.life.spores.push(sim_life::DormantSpore {
                id: o.id,
                parent: o.parent,
                orig_birth_tick: o.birth_tick,
                generation: o.generation,
                cell: o.cell,
                position: o.position,
                genome: (*o.genome).clone(),
                biomass: o.biomass,
                autotrophic_stock: o.autotrophic_stock().clamp(0.0, o.biomass.max(0) as f64),
                encyst_tick: w.tick,
                fixed: o.fixed,
                ingested: o.ingested,
                oxidized: o.oxidized,
                fermented: o.fermented,
                second_parent: o.second_parent,
                damage: o.damage,
                senescence_load_ppm: 0,
                senescence_rem: 0,
                last_senescence_tick: w.tick,
                dismantled_struct_c: 0,
            });
        }
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.ledger.totals(), init0);

        let cb0 = w.viral_carrier_breakdown();
        assert_eq!(cb0.live_host_only, 1);
        assert_eq!(cb0.dormant_spore_only, 2);
        assert_eq!(cb0.field_only, 1);
        assert_eq!(cb0.live_and_dormant, 1);
        assert_eq!(cb0.live_and_field, 1);
        assert_eq!(cb0.dormant_and_field, 1);
        assert_eq!(cb0.all_three, 1);
        assert_eq!(
            cb0.live_host_only
                + cb0.dormant_spore_only
                + cb0.field_only
                + cb0.live_and_dormant
                + cb0.live_and_field
                + cb0.dormant_and_field
                + cb0.all_three,
            cb0.extant_strains
        );
        assert_eq!(cb0.extant_strains, w.patho.arena.extant_count());
        assert_eq!(cb0.dormant_only_single_carrier_strains, 1);
        assert_eq!(cb0.dormant_only_particle_mass_umol, 16);
        assert_eq!(cb0.live_hosts_infected, 3);
        assert_eq!(cb0.infected_dormant_spores, 2);
        assert_eq!(cb0.dormant_infection_slots, 6);

        // Advance 8 ticks while dormant spores stay encysted (`tick <= encyst_tick + 64`),
        // then mark `id_d1` terminal senescent while letting `id_d2` germinate on warm sunlit shelf.
        w.advance(8).unwrap();
        assert_eq!(w.life.spores.len(), 2);
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.ledger.totals(), init0);

        w.life.use_age_expenditure_senescence = true;
        if let Some(sp1) = w.life.spores.iter_mut().find(|sp| sp.id == id_d1) {
            sp1.senescence_load_ppm = sim_life::SENESCENCE_D_MAX;
        }
        // Step through `encyst_tick + 72` (`tick == 72 > 64`, divisible by 8) for terminal spore expiry & wake.
        w.advance(72).unwrap();
        assert!(
            w.life.spores.iter().all(|sp| sp.id != id_d1),
            "terminal senescent spore id_d1 must die"
        );
        assert!(
            w.life.spores.iter().all(|sp| sp.id != id_d2),
            "viable dormant spore id_d2 must wake by tick 72"
        );
        assert!(
            w.life.organisms.iter().any(|o| o.id == id_d2),
            "woken spore id_d2 must transition back to live organism"
        );
        let cb1 = w.viral_carrier_breakdown();
        assert_eq!(cb1.infected_dormant_spores, 0);
        assert_eq!(cb1.dormant_spore_only, 0);
        assert_eq!(
            cb1.live_host_only
                + cb1.dormant_spore_only
                + cb1.field_only
                + cb1.live_and_dormant
                + cb1.live_and_field
                + cb1.dormant_and_field
                + cb1.all_three,
            cb1.extant_strains
        );
        assert_eq!(cb1.extant_strains, w.patho.arena.extant_count());
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.ledger.totals(), init0);
    }

    #[test]
    fn p0_viral_saturated_dormant_encyst_germinate_death_reconciliation() {
        let mut w = World::new(719).unwrap();
        w.life.mutations_enabled = false;
        w.life.use_age_expenditure_senescence = false;
        w.life.use_energetic_germination = false;
        let init0 = w.ledger.totals();
        let sea = w.geo.sea_level_m(w.tick);
        let c_shelf = sim_life::sphere::sphere()
            .default_shelf_cells
            .iter()
            .copied()
            .find(|&c| {
                w.geo.elevation_m(c, w.tick) < sea - 1.0
                    && w.geo.temps[c] >= 278.0
                    && sim_life::sphere::sphere().pos[c][2].abs() < 0.7
            })
            .unwrap_or(sim_life::sphere::sphere().default_shelf_cells[0]);
        let elev = w.geo.elevation_m(c_shelf, w.tick);
        let existing_bio: i64 = w.life.organisms.iter().map(|o| o.biomass).sum();
        if existing_bio > 0 {
            w.ledger
                .transfer(Pool::Living, Pool::Detritus, Species::Organic, existing_bio)
                .unwrap();
            w.life.deposit_bed_detritus(c_shelf, existing_bio);
        }
        w.life.organisms.clear();
        w.life.spores.clear();
        w.patho.hosts.clear();
        w.patho.arena.clear_extant();
        w.patho.arena.reset_refusal_telemetry_at(w.tick);
        let marine_cells: Vec<usize> = (0..CELLS)
            .filter(|&c| w.geo.elevation_m(c, w.tick) < sea)
            .collect();
        assert!(
            marine_cells.len() * sim_patho::MAX_CELL_STRAINS > protocol::STRAIN_CAP,
            "world must have enough marine field slots to saturate STRAIN_CAP"
        );

        let remaining_field = protocol::STRAIN_CAP - 3;
        let added = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 5_000)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        let bed_seed = added - (remaining_field as i64);
        w.ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, bed_seed)
            .unwrap();
        w.life.deposit_bed_detritus(c_shelf, bed_seed);
        w.ledger
            .transfer(
                Pool::Living,
                Pool::Particles,
                Species::Organic,
                remaining_field as i64,
            )
            .unwrap();

        let g_basal = sim_life::development::basal(false);
        let mut hids = Vec::new();
        for _ in 0..3usize {
            let id = w
                .life
                .inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c_shelf,
                    [0.0, 0.0, (elev + 0.05).min(sea - 0.5)],
                    g_basal.clone(),
                    1,
                    64,
                )
                .unwrap();
            w.patho.ensure_host(id);
            hids.push(id);
        }
        w.last_registered_host_id = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
        let (id_live, id_d1, id_d2) = (hids[0], hids[1], hids[2]);

        let take_from_org = |orgs: &mut [sim_life::Organism], oid: u64, amount: i64| {
            let o = orgs.iter_mut().find(|o| o.id == oid).unwrap();
            let old = o.biomass;
            o.biomass -= amount;
            o.debit_autotrophic_on_external_loss(old, amount);
        };

        // Allocate 3 host/dormant strains plus field strains up to exact STRAIN_CAP (4096 extant).
        let s_live_dorm1 = w
            .patho
            .arena
            .try_insert_excised(w.tick, 0x1111_2222_3333_4444, 1, [None, None])
            .unwrap()
            .unwrap();
        let s_dorm1_only = w
            .patho
            .arena
            .try_insert_excised(w.tick, 0x2222_3333_4444_5555, 2, [None, None])
            .unwrap()
            .unwrap();
        let s_dorm2_wake = w
            .patho
            .arena
            .try_insert_excised(w.tick, 0x3333_4444_5555_6666, 3, [None, None])
            .unwrap()
            .unwrap();

        take_from_org(&mut w.life.organisms, id_live, 4);
        w.patho
            .inoculate_host(id_live, s_live_dorm1, 4, false, Pool::Living, &mut w.ledger)
            .unwrap();
        take_from_org(&mut w.life.organisms, id_d1, 8);
        w.patho
            .inoculate_host(id_d1, s_dorm1_only, 5, false, Pool::Living, &mut w.ledger)
            .unwrap();
        w.patho
            .inoculate_host(id_d1, s_live_dorm1, 3, false, Pool::Living, &mut w.ledger)
            .unwrap();
        take_from_org(&mut w.life.organisms, id_d2, 5);
        w.patho
            .inoculate_host(id_d2, s_dorm2_wake, 5, false, Pool::Living, &mut w.ledger)
            .unwrap();

        for k in 0..remaining_field {
            let sid = w
                .patho
                .arena
                .try_insert_excised(
                    w.tick,
                    0x4000_0000_0000_0000u64 ^ ((k as u64 + 1) * 0x9E37_79B9_7F4A_7C15),
                    k as u64 + 10,
                    [None, None],
                )
                .unwrap()
                .unwrap();
            let c = marine_cells[k % marine_cells.len()];
            w.patho
                .field
                .deposit_particles(c, sid, 1, &mut w.ledger, Some(&mut w.patho.arena))
                .unwrap_or_else(|e| panic!("deposit_particles failed at k={k} cell={c}: {e}"));
        }
        assert_eq!(w.patho.arena.active_count(), protocol::STRAIN_CAP);
        assert_eq!(w.patho.arena.extant_count(), protocol::STRAIN_CAP);

        // (a) Infected encystment under full arena capacity.
        for hid in [id_d1, id_d2] {
            let idx = w.life.organisms.iter().position(|o| o.id == hid).unwrap();
            let mut o = w.life.organisms.remove(idx);
            if o.body_water_umol > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Fresh, Species::Water, o.body_water_umol)
                    .unwrap();
                o.body_water_umol = 0;
            }
            w.life.spent_uj += i128::from(o.atp_uj);
            o.atp_uj = 0;
            w.life.spores.push(sim_life::DormantSpore {
                id: o.id,
                parent: o.parent,
                orig_birth_tick: o.birth_tick,
                generation: o.generation,
                cell: o.cell,
                position: o.position,
                genome: (*o.genome).clone(),
                biomass: o.biomass,
                autotrophic_stock: o.autotrophic_stock().clamp(0.0, o.biomass.max(0) as f64),
                encyst_tick: w.tick,
                fixed: o.fixed,
                ingested: o.ingested,
                oxidized: o.oxidized,
                fermented: o.fermented,
                second_parent: o.second_parent,
                damage: o.damage,
                senescence_load_ppm: 0,
                senescence_rem: 0,
                last_senescence_tick: w.tick,
                dismantled_struct_c: 0,
            });
        }
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.ledger.totals(), init0);
        let cb_enc = w.viral_carrier_breakdown();
        assert_eq!(cb_enc.extant_strains, protocol::STRAIN_CAP);
        assert_eq!(cb_enc.dormant_spore_only, 2);
        assert_eq!(cb_enc.infected_dormant_spores, 2);
        assert_eq!(cb_enc.dormant_infection_slots, 3);

        // (b) Dormant persistence + saturation mutation refusal reconciliation.
        w.advance(8).unwrap();
        assert_eq!(w.life.spores.len(), 2);
        {
            let mut sess = sim_patho::PruneSession::new(&mut w.patho.arena);
            let refused_sid = sess
                .try_mutate_daughter(99, w.tick, id_live, s_live_dorm1, &g_basal, false, 0.0, 1)
                .unwrap();
            assert_eq!(refused_sid, s_live_dorm1);
            sess.finish();
            assert!(
                w.patho.arena.last_refusal_resident == protocol::STRAIN_CAP
                    || refused_sid == s_live_dorm1
            );
        }
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.ledger.totals(), init0);

        // Force a deterministic mutation refusal with non-zero mut_rate via high-mut strain.
        let high_mut_id = w.patho.arena.get_mut(s_live_dorm1).unwrap();
        high_mut_id.mut_rate = 1.20;
        let mut forced_refused = 0u64;
        for draw_salt in 0..32u64 {
            let mut sess = sim_patho::PruneSession::new(&mut w.patho.arena);
            let ret = sess
                .try_mutate_daughter(
                    777,
                    w.tick + draw_salt,
                    id_live,
                    s_live_dorm1,
                    &g_basal,
                    false,
                    0.0,
                    draw_salt * 100,
                )
                .unwrap();
            assert_eq!(ret, s_live_dorm1);
            sess.finish();
            if w.patho.arena.mutation_capacity_refusals > 0 {
                forced_refused = w.patho.arena.mutation_capacity_refusals;
                break;
            }
        }
        assert!(forced_refused >= 1, "expected deterministic mutation refusal at cap");
        assert_eq!(w.patho.arena.last_refusal_resident, protocol::STRAIN_CAP);
        assert_eq!(w.patho.arena.last_refusal_extant, protocol::STRAIN_CAP);
        assert_eq!(w.patho.arena.last_refusal_removable_extinct, 0);
        assert_eq!(w.audit(), Ok(()));

        // (c) + (d) Terminal dormant death (`id_d1`) & germination back to live host (`id_d2`).
        w.life.use_age_expenditure_senescence = true;
        if let Some(sp1) = w.life.spores.iter_mut().find(|sp| sp.id == id_d1) {
            sp1.senescence_load_ppm = sim_life::SENESCENCE_D_MAX;
        }
        w.advance(72).unwrap();
        assert!(w.life.spores.iter().all(|sp| sp.id != id_d1));
        assert!(w.life.spores.iter().all(|sp| sp.id != id_d2));
        assert!(w.patho.hosts.get(&id_d1).is_none());
        let woken_d2 = w.life.organisms.iter().any(|o| o.id == id_d2);
        assert!(woken_d2, "viable dormant spore id_d2 must wake cleanly");
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.ledger.totals(), init0);
        let cb_end = w.viral_carrier_breakdown();
        assert_eq!(cb_end.infected_dormant_spores, 0);
        assert_eq!(cb_end.extant_strains, w.patho.arena.extant_count());
        assert_eq!(
            cb_end.live_host_only
                + cb_end.dormant_spore_only
                + cb_end.field_only
                + cb_end.live_and_dormant
                + cb_end.live_and_field
                + cb_end.dormant_and_field
                + cb_end.all_three,
            cb_end.extant_strains
        );
    }

    /// State hashes of `World::new` and the saturated fixture taken from the engine before named
    /// profiles existed. `v21-base` must reproduce them exactly.
    #[test]
    fn v21_base_profile_is_bit_identical_to_the_pre_profile_engine() {
        for (seed, tick0, tick64) in [
            (
                CANONICAL_SEED,
                "08cb827c47428448b9060134eac7aa9bd055198c583024ecb5bf1c55a9a22791",
                "875b3785261c3938c1f2f7ed77c15a3426c6f013629c6571c033d7f2c18cb146",
            ),
            (
                811,
                "23d986280e24141e64dbf566f6e187b36a637841a4c1464a98e8e691c3551025",
                "79f5a5b923712155459bcfd10086f48985030fd952d5f8f6d77edff85e8f29e9",
            ),
            (
                20_261_224,
                "f3a54b8de2bc4bfdc20a67ee92ebdd4a16ddaaf6f6d3d05dfa02a06d18144f2b",
                "3926cecab0c8f0acea1208552af8d05a9335216005d9d63e0555469757c468b7",
            ),
        ] {
            let mut w = World::new_with_profile(seed, PhysicsProfile::V21Base).unwrap();
            assert_eq!(w.hash().unwrap(), tick0, "seed {seed} tick 0");
            w.advance(64).unwrap();
            assert_eq!(w.hash().unwrap(), tick64, "seed {seed} tick 64");
        }
        let mut sat = World::new_saturated_benchmark_with_profile(
            CANONICAL_SEED,
            256,
            256,
            PhysicsProfile::V21Base,
        )
        .unwrap();
        assert_eq!(
            sat.hash().unwrap(),
            "98ab5eea9a252c0fdfff48131fb0b3f95d5bcd9c5e7aa0e70a7d781487d2f865"
        );
        sat.advance(16).unwrap();
        assert_eq!(
            sat.hash().unwrap(),
            "c7e1dc035abd11bac9a220e99b5e75219fd11f76371d7ff36112becb6659d158"
        );
    }

    #[test]
    fn every_constructor_follows_the_production_profile() {
        let worlds = [
            World::new(7).unwrap(),
            World::new_custom(7, SimilarityFrame::default(), TimeScales::default(), None).unwrap(),
            World::new_custom_with_physics(
                7,
                SimilarityFrame::default(),
                TimeScales::default(),
                CustomPhysics::default(),
                None,
            )
            .unwrap(),
            World::new_saturated_benchmark(7, 64, 64).unwrap(),
        ];
        for w in &worlds {
            assert_eq!(w.matching_physics_profile(), Some(PRODUCTION_PROFILE));
            assert_eq!(w.life.photon_ratio, PROFILE_PHOTON_RATIO);
        }
    }

    #[test]
    fn profiles_set_switches_and_strain_limits_together() {
        for p in PhysicsProfile::ALL {
            let w = World::new_with_profile(811, p).unwrap();
            assert_eq!(w.life.physics_switches(), p.switches(), "{p}");
            assert_eq!(w.matching_physics_profile(), Some(p));
            let want = if p == PhysicsProfile::V21Base { 4_096 } else { 16_384 };
            assert_eq!(w.patho.arena.effective_cap(), want, "{p}");
            assert_eq!(w.patho.arena.effective_phase2_threshold(), 2_048, "{p}");
        }
        let mut w = World::new_with_profile(811, PhysicsProfile::V21R2).unwrap();
        w.life.use_funded_target_slew = false;
        assert_eq!(w.matching_physics_profile(), None);
        w.apply_physics_profile(PhysicsProfile::V21Base).unwrap();
        // Changing the optical switches marks the saved canopy cache stale, so the state hash
        // differs from a fresh world until the cache is rebuilt. Switches and limits do not.
        let mut fresh = World::new_with_profile(811, PhysicsProfile::V21Base).unwrap();
        assert_eq!(w.life.physics_switches(), fresh.life.physics_switches());
        assert_eq!(
            w.patho.arena.policy_snapshot(),
            fresh.patho.arena.policy_snapshot()
        );
        assert_eq!(w.life.photon_ratio, fresh.life.photon_ratio);
        assert_eq!(w.matching_physics_profile(), Some(PhysicsProfile::V21Base));
        w.advance(64).unwrap();
        fresh.advance(64).unwrap();
        assert_eq!(
            w.hash().unwrap(),
            fresh.hash().unwrap(),
            "a profile must replace every switch of the one before"
        );
    }

    /// Radiation scaling still acts on the mutation rate, as it did before profiles.
    #[test]
    fn profile_keeps_radiation_scaled_mutation_rate() {
        let physics = CustomPhysics {
            radiation_scale: 2.0,
            ..CustomPhysics::default()
        };
        let w = World::new_custom_with_profile(
            811,
            SimilarityFrame::default(),
            TimeScales::default(),
            physics,
            None,
            PhysicsProfile::V21R2,
        )
        .unwrap();
        assert_eq!(w.life.mutation_rate, 0.1);
        assert_eq!(w.matching_physics_profile(), Some(PhysicsProfile::V21R2));
    }

    /// `v21-r2` equals the pilot that set the same switches one by one on a finished world.
    #[test]
    fn v21_r2_profile_equals_the_pilot_setters() {
        let mut pilot = World::new_with_profile(20_261_224, PhysicsProfile::V21Base).unwrap();
        pilot.life.set_optical_modes(true, true, false);
        pilot.life.set_r2_modes(true, true, true, true, true);
        pilot.patho.arena.try_set_diagnostic_cap_overrides(16_384, 2_048).unwrap();
        let mut w = World::new_with_profile(20_261_224, PhysicsProfile::V21R2).unwrap();
        for tick in [0, 128] {
            w.advance(tick).unwrap();
            pilot.advance(tick).unwrap();
            assert_eq!(w.hash().unwrap(), pilot.hash().unwrap(), "tick {tick}");
        }
    }
}
