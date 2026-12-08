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
use sim_life::{development::outer_mineral_mass_fraction_active, EnvCell, Life, PATCH_CAP};
use sim_patho::{
    CellParticleEnv, HostContext, HostFastClass, HostNodeSample, PathoWorld, EXCISE_MASS_UMOL,
};
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const CANONICAL_SEED: u64 = 20261126;
pub const PATHO_HOST_CADENCE_TICKS: u64 = 16;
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
    pub local_thermal_offset_k: Vec<f64>,
    #[serde(skip)]
    env_buf: Vec<EnvCell>,
    #[serde(skip)]
    patho_env_buf: Vec<CellParticleEnv>,
    #[serde(skip)]
    patho_env_valid: bool,
    #[serde(skip)]
    par_depth_cache: Vec<f64>,
    /// Latched on mid-tick invariant violation so a failed step cannot be retried to double-commit work.
    #[serde(skip)]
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
}

impl World {
    pub fn new(seed: u64) -> Result<Self, &'static str> {
        Self::new_custom_with_physics(
            seed,
            SimilarityFrame::default(),
            TimeScales::default(),
            CustomPhysics::default(),
            None,
        )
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
    /// and an optional custom basal founder genome.
    pub fn new_custom_with_physics(
        seed: u64,
        frame: SimilarityFrame,
        clocks: TimeScales,
        physics: CustomPhysics,
        custom_founder: Option<Genome>,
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
        // Physical radiation flux scales germline mutation rate cleanly within bounds.
        life.mutation_rate = (life.mutation_rate * physics.radiation_scale).clamp(0.005, 0.25);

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
            patho_env_buf: Vec::new(),
            patho_env_valid: false,
            par_depth_cache: Vec::new(),
            faulted: false,
            patho_clade_log: None,
            last_step_deaths: Vec::new(),
            patho_missing_death_origins: 0,
            patho_host_updates_run: 0,
            patho_field_updates_run: 0,
        };
        world.refresh_env(0);
        world.audit()?;
        Ok(world)
    }

    /// Construct a saturated benchmark world directly inside `Life` + `Geo` + `PathoWorld`
    /// without constructing and overwriting redundant initial organisms in the `Ledger`.
    pub fn new_saturated_benchmark(
        seed: u64,
        free_count: usize,
        sessile_count: usize,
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
        let mut life =
            Life::saturated_benchmark_fixture(seed, &mut ledger, free_count, sessile_count);
        life.mutation_rate = (life.mutation_rate * physics.radiation_scale).clamp(0.005, 0.25);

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
            patho_env_buf: Vec::new(),
            patho_env_valid: false,
            par_depth_cache: Vec::new(),
            faulted: false,
            patho_clade_log: None,
            last_step_deaths: Vec::new(),
            patho_missing_death_origins: 0,
            patho_host_updates_run: 0,
            patho_field_updates_run: 0,
        };
        world.refresh_env(0);
        world.life.align_benchmark_habitat_from_env(&world.env_buf);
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

    fn refresh_env(&mut self, t: u64) {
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
                local_o2_umol: ocean_chem.o2[i],
                local_co2_umol: ocean_chem.co2[i],
                local_h2s_umol: ocean_chem.h2s[i],
                local_np_umol: ocean_chem.np[i],
                local_o2_norm,
                local_h2s_norm,
            };
            (cell, temp_k, cur)
        };
        let need_patho_env = t % PATHO_FIELD_CADENCE_TICKS == 0
            || !self.patho_env_valid
            || self.patho_env_buf.len() != CELLS;
        if need_patho_env {
            self.env_buf
                .par_chunks_mut(64)
                .zip(self.patho_env_buf.par_chunks_mut(64))
                .enumerate()
                .for_each(|(ci, (env_chunk, patho_chunk))| {
                    let base = ci * 64;
                    for off in 0..env_chunk.len() {
                        let i = base + off;
                        let (cell, temp_k, cur) = build_env(i);
                        let uv_depth = (sea - cell.elevation_m).max(0.0);
                        let uv_atten = libm::exp(-0.15 * uv_depth);
                        env_chunk[off] = cell;
                        patho_chunk[off] = CellParticleEnv {
                            uv_transmittance: uv_global * uv_atten,
                            temperature_k: temp_k,
                            flow_speed_ms: libm::sqrt(cur[0] * cur[0] + cur[1] * cur[1]),
                        };
                    }
                });
            self.patho_env_valid = true;
        } else {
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
    }

    fn process_new_deaths(&mut self) -> Result<(), &'static str> {
        let new_records = self.life.drain_pending_deaths_with_origins();
        if self.life.deaths < self.processed_deaths
            || (self.life.deaths - self.processed_deaths) as usize != new_records.len()
        {
            return Err("pending death queue mismatch");
        }
        self.processed_deaths = self.life.deaths;
        if new_records.is_empty() {
            return Ok(());
        }

        let o2_norm =
            (self.ledger.amount(Pool::Ocean, Species::O2).max(0) as f64 / 500_000.0).clamp(0.0, 1.0);
        for (rec, origin_opt) in new_records {
            let death_c = rec.cell % CELLS;
            let (host_det, ov_det) = self.patho.on_host_death_split(
                rec.id,
                rec.cell,
                rec.cause,
                &mut self.ledger,
            )?;
            if host_det > 0 {
                if let Some((pos, rho)) = origin_opt {
                    let env = self.env_buf.get(death_c).copied().unwrap_or_default();
                    self.life
                        .deposit_detritus_at(death_c, pos, host_det, rho, &env);
                } else {
                    self.patho_missing_death_origins += 1;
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
        }
        Ok(())
    }

    fn register_newborns_and_excise(&mut self, t: u64) -> Result<(), &'static str> {
        let mut max_seen = self.last_registered_host_id;
        let p_escape = 1.5e-4;
        for org in &mut self.life.organisms {
            if org.id <= self.last_registered_host_id {
                continue;
            }
            if org.id > max_seen {
                max_seen = org.id;
            }
            let parent = (org.parent > 0).then_some(org.parent);
            self.patho.register_offspring(org.id, parent, self.seed, t);
            let structural = org.structural_biomass();
            let excise_floor = structural.saturating_add(2).max(sim_patho::MIN_HOST_BIOMASS);
            if self.patho.excision_enabled
                && org.land.is_none()
                && org.biomass > 20
                && org.biomass.saturating_sub(EXCISE_MASS_UMOL) >= excise_floor
            {
                let c = org.cell % CELLS;
                let bio_before = org.biomass;
                let (_, ov) = self.patho.excise_from_host_spatial_with_floor(
                    self.seed,
                    t,
                    org.id,
                    c,
                    &org.genome,
                    &mut org.biomass,
                    p_escape,
                    structural,
                    &mut self.ledger,
                )?;
                let excised = bio_before - org.biomass;
                if excised > 0 {
                    org.debit_autotrophic_on_external_loss(bio_before, excised);
                    if let Some(ref mut log) = self.patho_clade_log {
                        log.entry(org.id).or_default().excised_umol += excised;
                    }
                }
                if ov > 0 {
                    sim_life::Life::add_bed_detritus_in_place(
                        &mut self.life.cell_detritus,
                        &self.life.cell_pom,
                        &mut self.life.cell_labile,
                        &mut self.life.cell_labile_patches,
                        c,
                        ov,
                    );
                }
            }
        }
        self.last_registered_host_id = max_seen;
        Ok(())
    }

    fn step_patho_hosts(&mut self, t: u64) -> Result<(), &'static str> {
        self.patho_host_updates_run += 1;
        let need_uv = self.patho.has_any_viral_mass();
        let (slow_hosts, uv_values): (Vec<(usize, bool)>, Vec<f64>) =
            if self.patho_clade_log.is_none() {
                let patho_ref = &self.patho;
                let orgs = &mut self.life.organisms;
                const HOST_PAR_CHUNK: usize = 256;
                let n_chunks = orgs.len().div_ceil(HOST_PAR_CHUNK);
                let mut chunk_res: Vec<(i128, Vec<(usize, bool)>)> =
                    (0..n_chunks).map(|_| (0i128, Vec::new())).collect();
                orgs.par_chunks_mut(HOST_PAR_CHUNK)
                    .zip(chunk_res.par_iter_mut())
                    .enumerate()
                    .for_each(|(ci, (chunk, (local_spent_uj, slow_vec)))| {
                        let base = ci * HOST_PAR_CHUNK;
                        for (off, org) in chunk.iter_mut().enumerate() {
                            if org.land.is_some() || org.biomass <= 0 {
                                continue;
                            }
                            match patho_ref.fast_classify_host(org.id, org.cell % CELLS) {
                                HostFastClass::CleanIdle { base_atp } => {
                                    if base_atp > 0.0 {
                                        let atp_before = org.atp_uj as f64 * 1e-3;
                                        let spent = base_atp.min(atp_before.max(0.0));
                                        let atp_f = (atp_before - spent).max(0.0);
                                        let spent_f = (atp_before - atp_f).max(0.0);
                                        let debit_uj = (libm::round(spent_f * 1000.0) as i64)
                                            .min(org.atp_uj);
                                        if debit_uj > 0 {
                                            org.atp_uj -= debit_uj;
                                            *local_spent_uj += i128::from(debit_uj);
                                        }
                                    }
                                }
                                HostFastClass::Slow { needs_uv } => {
                                    slow_vec.push((base + off, needs_uv));
                                }
                            }
                        }
                    });
                let mut total_spent_uj = 0i128;
                let mut slow = Vec::new();
                let mut uv_indices = Vec::new();
                for (c_spent, c_slow) in chunk_res {
                    total_spent_uj += c_spent;
                    for (idx, needs_uv) in c_slow {
                        slow.push((idx, needs_uv));
                        if need_uv && needs_uv {
                            uv_indices.push(idx);
                        }
                    }
                }
                self.life.spent_uj += total_spent_uj;
                let uvs = if !uv_indices.is_empty() {
                    self.life
                        .compute_host_uv_exposures_indices(&self.env_buf, &uv_indices)
                } else {
                    Vec::new()
                };
                (slow, uvs)
            } else {
                let mut slow = Vec::with_capacity(self.life.organisms.len());
                let mut uv_indices = Vec::new();
                for (idx, org) in self.life.organisms.iter().enumerate() {
                    if org.land.is_some() || org.biomass <= 0 {
                        continue;
                    }
                    let needs_uv = need_uv && self.patho.host_needs_uv(org.id, org.cell % CELLS);
                    slow.push((idx, needs_uv));
                    if needs_uv {
                        uv_indices.push(idx);
                    }
                }
                let uvs = if !uv_indices.is_empty() {
                    self.life
                        .compute_host_uv_exposures_indices(&self.env_buf, &uv_indices)
                } else {
                    Vec::new()
                };
                (slow, uvs)
            };
        let mut lethal_deaths: Vec<(usize, DeathCause)> = Vec::new();
        let mut host_deposits: Vec<(usize, [f64; 3], i64, f64)> = Vec::new();
        let mut uv_cursor = 0usize;
        for (idx, has_uv) in slow_hosts {
            let uv_trans = if has_uv && need_uv {
                let v = uv_values.get(uv_cursor).copied().unwrap_or(0.0);
                uv_cursor += 1;
                v as f32
            } else {
                0.0
            };
            let org = &mut self.life.organisms[idx];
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
            let outcome = self.patho.step_host_with_source_options(
                self.seed,
                t,
                &mut ctx,
                Some(org_auto),
                false,
                &mut self.ledger,
            )?;
            if outcome.detritus_delta > 0 {
                debug_assert_eq!(
                    outcome.host_detritus_umol + outcome.field_overflow_umol,
                    outcome.detritus_delta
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
                    sim_life::Life::add_bed_detritus_in_place(
                        &mut self.life.cell_detritus,
                        &self.life.cell_pom,
                        &mut self.life.cell_labile,
                        &mut self.life.cell_labile_patches,
                        c,
                        outcome.field_overflow_umol,
                    );
                }
            }

            // Conserve exact integer ATP accounting between `sim-patho` and `sim-life`.
            let spent_f = (atp_before - atp_f).max(0.0);
            let debit_uj = (libm::round(spent_f * 1000.0) as i64).min(org.atp_uj);
            if debit_uj > 0 {
                org.atp_uj -= debit_uj;
                self.life.spent_uj += i128::from(debit_uj);
            }
            let rep_uj = (libm::round(outcome.replication_atp_cost * 1000.0) as i64).clamp(0, debit_uj);
            let imm_uj = debit_uj - rep_uj;
            if let Some(ref mut log) = self.patho_clade_log {
                let entry = log.entry(host_id).or_default();
                entry.hijacked_umol += outcome.hijacked_umol;
                entry.cleared_umol += outcome.cleared_umol;
                entry.salvaged_umol += outcome.salvaged_umol;
                entry.autoimmune_loss_umol += outcome.autoimmune_loss_umol;
                entry.rupture_loss_umol += outcome.rupture_loss_umol;
                entry.replication_atp_uj += rep_uj;
                entry.immune_atp_uj += imm_uj;
                entry.atp_uj += debit_uj;
                entry.lysis_damage += outcome.lysis_damage;
                entry.autoimmune_damage += outcome.autoimmune_damage;
            }
            if outcome.lysis_damage > 0.0 || outcome.autoimmune_damage > 0.0 {
                org.damage = (org.damage + 0.08 * (outcome.lysis_damage + outcome.autoimmune_damage))
                    .clamp(0.0, 1.0);
            }
            if outcome.transductions > 0 {
                // Re-express somatic traits if horizontal gene cargo spliced into `genome.loci`.
                org.expr = sim_life::development::express(&org.genome);
                org.graph_matches_genome = false;
                org.refresh_biomech_cache();
            }
            if let Some(cause) = outcome.lethal_cause {
                lethal_deaths.push((idx, cause));
            }
        }

        for (c, org_pos, h_umol, org_rho) in host_deposits {
            let env = self.env_buf.get(c).copied().unwrap_or_default();
            self.life
                .deposit_detritus_at(c, org_pos, h_umol, org_rho, &env);
        }

        if !lethal_deaths.is_empty() {
            let track_stage = self.life.track_ecology_ledger;
            let o2_norm = (self.ledger.amount(Pool::Ocean, Species::O2).max(0) as f64 / 500_000.0)
                .clamp(0.0, 1.0);
            for (idx, cause) in lethal_deaths {
                let (c, id, bio, water, atp, org_pos, org_rho, fossil, min_f, fixed, ingested, oxidized, fermented, stage_ev) = {
                    let org = &mut self.life.organisms[idx];
                    let stage_ev = track_stage.then(|| sim_life::capture_lifecycle_stage_event(org));
                    let c = org.cell % CELLS;
                    let id = org.id;
                    let bio = org.biomass;
                    let water = org.body_water_umol;
                    let atp = org.atp_uj;
                    let pos = org.position;
                    let rho = org.carcass_density_kg_m3();
                    let fossil = org.fossil_summary(t, false);
                    let min_f = outer_mineral_mass_fraction_active(&org.graph, org.nodes);
                    let fixed = org.fixed;
                    let ingested = org.ingested;
                    let oxidized = org.oxidized;
                    let fermented = org.fermented;
                    org.body_water_umol = 0;
                    org.atp_uj = 0;
                    org.biomass = 0;
                    (c, id, bio, water, atp, pos, rho, fossil, min_f, fixed, ingested, oxidized, fermented, stage_ev)
                };
                if let Some(ev) = stage_ev {
                    self.life.last_step_patho_death_stages.push(ev);
                }
                if bio > 0 {
                    self.ledger
                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, bio)?;
                    let env = self.env_buf.get(c).copied().unwrap_or_default();
                    self.life
                        .deposit_detritus_at(c, org_pos, bio, org_rho, &env);
                }
                if water > 0 {
                    self.ledger
                        .transfer(Pool::Living, Pool::Fresh, Species::Water, water)?;
                }
                self.life.spent_uj += i128::from(atp);
                let rec = sim_life::DeathRecord {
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
                self.last_step_deaths.push(rec.clone());
                self.life.record_display_death(rec);
                self.life.deaths += 1;
                self.processed_deaths += 1;
                let (host_det, ov_det) =
                    self.patho
                        .on_host_death_split(id, c, cause, &mut self.ledger)?;
                if host_det > 0 {
                    let env = self.env_buf.get(c).copied().unwrap_or_default();
                    self.life
                        .deposit_detritus_at(c, org_pos, host_det, org_rho, &env);
                }
                if ov_det > 0 {
                    self.life.deposit_bed_detritus(c, ov_det);
                }
                self.geo.record_fossil(c, fossil, 0.9, o2_norm);
            }
            self.life.organisms.retain(|o| o.biomass > 0);
        }
        Ok(())
    }

    fn step_patho_field(&mut self, t: u64, diffusivity: f64) -> Result<(), &'static str> {
        self.patho_field_updates_run += 1;
        if self.patho.field.total_mass() > 0
            || self.patho.arena.active_count() >= (protocol::STRAIN_CAP * 7) / 8
        {
            let m = mesh();
            let geo_ref = &self.geo;
            let adv_geom = advect_edge_geom();
            self.patho.step_field_advected_spatial(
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
                &mut self.life.cell_detritus,
            )?;
        }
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
        let can_seed_host = |o: &sim_life::Organism| -> bool {
            let floor = o
                .structural_biomass()
                .saturating_add(2)
                .max(sim_patho::MIN_HOST_BIOMASS);
            o.land.is_none()
                && geo_ref.elevation_m(o.cell % CELLS, t_now) < sea
                && o.biomass >= 20
                && o.biomass.saturating_sub(EXCISE_MASS_UMOL * 2) >= floor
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
        for (k, idx) in chosen_indices.into_iter().enumerate() {
            let (host_id, excised_total) = {
                let org = &mut self.life.organisms[idx];
                let c = org.cell % CELLS;
                let structural = org.structural_biomass();
                let bio_before = org.biomass;
                let (maybe_sid, ov) = self.patho.seed_excision_from_host_spatial_with_floor(
                    self.seed,
                    self.tick.wrapping_add(k as u64 + 1),
                    org.id,
                    c,
                    &org.genome,
                    &mut org.biomass,
                    EXCISE_MASS_UMOL * 2,
                    structural,
                    &mut self.ledger,
                )?;
                let mut total_lost = (bio_before - org.biomass).max(0);
                if total_lost > 0 {
                    org.debit_autotrophic_on_external_loss(bio_before, total_lost);
                }
                if ov > 0 {
                    sim_life::Life::add_bed_detritus_in_place(
                        &mut self.life.cell_detritus,
                        &self.life.cell_pom,
                        &mut self.life.cell_labile,
                        &mut self.life.cell_labile_patches,
                        c,
                        ov,
                    );
                }
                if let Some(sid) = maybe_sid {
                    // Excision occurs intracellularly: also establish an active 4-umol infection in the host if affordable.
                    let inoc_floor = structural.saturating_add(2).max(sim_patho::MIN_HOST_BIOMASS);
                    if org.biomass >= 12 && org.biomass.saturating_sub(4) >= inoc_floor {
                        let bio_pre_inoc = org.biomass;
                        if self
                            .patho
                            .inoculate_host(org.id, sid, 4, false, Pool::Living, &mut self.ledger)
                            .is_ok()
                        {
                            org.biomass -= 4;
                            org.debit_autotrophic_on_external_loss(bio_pre_inoc, 4);
                            total_lost += 4;
                        }
                    }
                    created.push(sid);
                }
                (org.id, total_lost)
            };
            if excised_total > 0 {
                if let Some(ref mut log) = self.patho_clade_log {
                    log.entry(host_id).or_default().excised_umol += excised_total;
                }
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
                self.local_thermal_offset_k[cell] =
                    (self.local_thermal_offset_k[cell] + 2.5 * mag).clamp(-10.0, 12.0);
                self.refresh_env(self.tick);
            }
        }
        Ok(())
    }

    pub fn step(&mut self) -> Result<(), &'static str> {
        if self.faulted {
            return Err("world halted after prior failed step");
        }
        let t = self.tick.checked_add(1).ok_or("tick overflow")?;
        self.last_step_deaths.clear();
        {
            let _span = tracing::trace_span!("planet").entered();
            self.geo.tick_split_l2(t, &mut self.ledger, |g| {
                let _l2 = tracing::trace_span!("l2_weather").entered();
                g.refresh_l2_now(t);
            })?;
            self.ocean_chem.reconcile_with_ledger(&self.geo, t, &self.ledger);
        }
        // Exponentially relax any user thermal probe offset back to ambient climate.
        let env_refreshed = {
            let _span = tracing::trace_span!("bookkeeping").entered();
            if t % 8 == 0 && self.local_thermal_offset_k.len() == CELLS {
                for v in &mut self.local_thermal_offset_k {
                    if *v != 0.0 {
                        *v *= 0.96;
                        if v.abs() < 1e-4 {
                            *v = 0.0;
                        }
                    }
                }
            }
            let refreshed = self.env_buf.len() != CELLS
                || t % 8 == 1
                || t % 8 == 0
                || self.geo.events.has_live_work(t);
            if refreshed {
                let _bk_ref = tracing::trace_span!("bk_refresh_env").entered();
                self.refresh_env(t);
            }
            refreshed
        };
        {
            let _span = tracing::trace_span!("organisms").entered();
            if t % 8 == 0 {
                let _bk = tracing::trace_span!("bookkeeping").entered();
                self.refresh_land_weather(t);
            }
            self.life.tick_with_env_hint(t, &mut self.ledger, &self.env_buf, !env_refreshed);
            if t % 8 == 0 {
                let _l1 = tracing::trace_span!("l1_flux").entered();
                if let Err(e) = self.ocean_chem.try_apply_bio_deltas(&self.life.cell_chem_deltas) {
                    self.faulted = true;
                    return Err(e);
                }
            }
            {
                let _bk = tracing::trace_span!("bookkeeping").entered();
                if let Err(e) = self.process_new_deaths() {
                    self.faulted = true;
                    return Err(e);
                }
            }
            if t % 8 == 0 {
                let _exc = tracing::trace_span!("patho_excise").entered();
                if let Err(e) = self.register_newborns_and_excise(t) {
                    self.faulted = true;
                    return Err(e);
                }
            }
        }
        if t % 8 == 0 {
            let _span = tracing::trace_span!("l1_flux").entered();
            self.field.step();
            {
                let _fvm = tracing::trace_span!("l1_ocean_fvm").entered();
                self.ocean_chem.step_fvm(&self.geo, t);
            }
        }
        if t % PATHO_HOST_CADENCE_TICKS == 0 {
            let _span = tracing::trace_span!("patho_hosts").entered();
            if let Err(e) = self.step_patho_hosts(t) {
                self.faulted = true;
                return Err(e);
            }
        }
        if t % PATHO_FIELD_CADENCE_TICKS == 0 {
            let _span = tracing::trace_span!("patho_field").entered();
            if let Err(e) = self.step_patho_field(t, PATHO_FIELD_DIFFUSIVITY) {
                self.faulted = true;
                return Err(e);
            }
        }
        if t % 1024 == 0 {
            self.update_biotic_weathering_root_index();
        }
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
            if let Some(site) = self.geo.site(cell, t) {
                let area = mesh().weight[cell] as f64 / 55_508.0;
                self.life.set_terrestrial_weather(
                    site.precipitation_umol_day,
                    site.runoff_umol_day,
                    area,
                    site.temperature_k,
                );
            }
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
        self.frame.validate()?;
        self.clocks.validate()?;
        self.custom_physics.validate()?;
        if self.ledger.totals() != self.initial {
            return Err("atomic drift");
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
        if self.life.cell_detritus.len() != CELLS
            || self.life.cell_pom.len() != CELLS
            || self.life.cell_labile.len() != CELLS
            || self.life.cell_labile_patches.len() != CELLS
            || self.life.cell_detritus.iter().any(|&v| v < 0)
            || self.life.cell_pom.iter().any(|&v| v < 0)
            || self.life.cell_labile.iter().any(|&v| v < 0)
            || (0..CELLS).any(|c| {
                self.life.cell_labile_patches[c]
                    .iter()
                    .any(|&v| v < 0 || v > PATCH_CAP)
                    || self.life.cell_labile_patches[c].iter().sum::<i64>()
                        != self.life.cell_labile[c]
            })
            || (0..CELLS).any(|c| self.life.cell_pom[c] > self.life.cell_detritus[c])
            || (0..CELLS).any(|c| {
                self.life.cell_labile[c] > self.life.cell_detritus[c] - self.life.cell_pom[c]
            })
            || self
                .life
                .cell_detritus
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
        if (0..CELLS).any(|c| agg_pom[c] != i128::from(self.life.cell_pom[c])) {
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
        self.patho.audit(&self.ledger)?;
        Ok(())
    }

    pub fn hash(&self) -> Result<String, &'static str> {
        let b = bincode::serialize(self).map_err(|_| "state serialization")?;
        Ok(blake3::hash(&b).to_hex().to_string())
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
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                par_depth_cache: Vec::new(),
                faulted: false,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            };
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
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                par_depth_cache: Vec::new(),
                faulted: false,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            };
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
        pub patho: PathoWorld,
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
                patho: w.patho.clone(),
                processed_deaths: w.processed_deaths,
                last_registered_host_id: w.last_registered_host_id,
                local_thermal_offset_k: w.local_thermal_offset_k.clone(),
            }
        }

        pub fn into_world_with_provenance(self) -> (World, Vec<String>) {
            let (life, notes) = self.life.into_life_with_provenance();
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
                patho: self.patho,
                processed_deaths: self.processed_deaths,
                last_registered_host_id: self.last_registered_host_id,
                local_thermal_offset_k: self.local_thermal_offset_k,
                env_buf: Vec::new(),
                patho_env_buf: Vec::new(),
                patho_env_valid: false,
                par_depth_cache: Vec::new(),
                faulted: false,
                patho_clade_log: None,
                last_step_deaths: Vec::new(),
                patho_missing_death_origins: 0,
                patho_host_updates_run: 0,
                patho_field_updates_run: 0,
            };
            (world, notes)
        }
    }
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
        w_seg.life.cell_pom.fill(0);
        w_seg.life.cell_pom[c_wet] = 1536;
        w_seg.life.cell_detritus[c_wet] = w_seg.life.cell_detritus[c_wet].max(1536);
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
            let sum_local: i64 = w.life.cell_detritus.iter().sum();
            let global_det = w.ledger.amount(Pool::Detritus, Species::Organic);
            assert_eq!(
                sum_local, global_det,
                "tick {} detritus spatial partition diverged: local={} global={}",
                w.tick, sum_local, global_det
            );
            w.audit().unwrap();
            let sum_pom: i64 = w.life.cell_pom.iter().sum();
            let agg_sum: i64 = w.life.aggregates.iter().map(|a| a.mass_umol).sum();
            assert_eq!(sum_pom, agg_sum);
            assert!((0..CELLS).all(|c| w.life.cell_pom[c] <= w.life.cell_detritus[c]));
            assert!((0..CELLS).all(|c| {
                0 <= w.life.cell_labile[c]
                    && w.life.cell_labile[c] <= w.life.cell_detritus[c] - w.life.cell_pom[c]
            }));
            if w.tick == 220 && w.life.organisms.len() >= 1 {
                let target_cell = w.life.organisms[0].cell % CELLS;
                let bed_before_pulse: i64 = w.life.cell_detritus.iter().enumerate().map(|(c, _)| w.life.bed_detritus(c)).sum();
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
                        assert_eq!(w_ref.life.cell_pom, w_reload.life.cell_pom);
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
        let o2_before = bad_w.ocean_chem.o2[src_c];
        bad_w.ocean_chem.o2[alt_c] += o2_before + 1_000_000_000;
        bad_w.ocean_chem.o2[src_c] = -1_000_000_000;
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
        bad.life.cell_labile_patches[c_shelf][0] = PATCH_CAP + 1;
        bad.life.cell_labile[c_shelf] = PATCH_CAP + 1;
        assert!(bad.audit().is_err());

        let bytes = bincode::serialize(&live).unwrap();
        let mut r1: World = bincode::deserialize(&bytes).unwrap();
        let mut r4: World = bincode::deserialize(&bytes).unwrap();
        let mut r16: World = bincode::deserialize(&bytes).unwrap();
        live.advance(136).unwrap(); // crosses tick = 128 24-edge lateral diffusion event
        assert!(live.audit().is_ok());
        assert!(live.life.cell_labile_patches[c_shelf][1] >= 1);
        assert!(live.life.cell_labile_patches[c_shelf][4] >= 1);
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
        s_nonburst.hijack_rate = 0.25;
        s_nonburst.burst_threshold = 200;
        s_nonburst.latency_prob = 0.0;
        let sid1 = w_hijack.patho.arena.insert_custom(s_nonburst).unwrap();
        w_hijack
            .patho
            .inoculate_host(fid1, sid1, 10, false, Pool::Detritus, &mut w_hijack.ledger)
            .unwrap();
        assert!(w_hijack.life.bed_detritus(c_shelf) >= 10);
        w_hijack.life.debit_bed_detritus(c_shelf, 10);
        w_hijack.life.set_cell_labile_at(c_shelf, 0);
        assert_eq!(w_hijack.audit(), Ok(()));
        // Advance 64 ticks (`t = 17..=80`) across 4 `step_patho_hosts` events (`32, 48, 64, 80`).
        for _ in 0..64 {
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
        }
        let end_bio1 = w_hijack
            .life
            .organisms
            .iter()
            .find(|o| o.id == fid1)
            .unwrap()
            .biomass;
        assert_eq!(end_bio1, 12, "expected hijacking to drain down to S+2=12 and stop");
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
        for _ in 0..16 {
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
        assert!(w.life.aggregates.is_empty() && w.life.cell_pom[deep_cell] == 0);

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
        assert_eq!(w.life.cell_pom[deep_cell], 0);

        let mut bursted = false;
        for _ in 0..16 {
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
        assert!(bursted, "expected pelagic non-lethal burst within 16 ticks");
        let stats = w.patho_clade_log.as_ref().unwrap().get(&fid).unwrap();
        assert!(stats.rupture_loss_umol > 0);
        assert!(
            w.life.organisms.iter().any(|o| o.id == fid && o.biomass > 10),
            "host should survive non-lethal burst so only rupture_loss_umol enters aggregates"
        );
        assert!(
            w.life.cell_pom[deep_cell] >= stats.rupture_loss_umol,
            "pelagic burst must route rupture_loss_umol via 3D deposit_detritus_at (pom={}, rupture={})",
            w.life.cell_pom[deep_cell],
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
        assert_eq!(w_a.life.cell_pom[deep_a], 0);
        let mut bursted = false;
        for _ in 0..16 {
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
        assert!(bursted, "expected 9th-strain burst within 16 ticks");
        let rupt = w_a.patho_clade_log.as_ref().unwrap().get(&fid_burst).unwrap().rupture_loss_umol;
        assert!(rupt > 0 && rupt < 12);
        assert_eq!(w_a.life.cell_pom[deep_a], rupt);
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
        for _ in 0..256 {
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
        assert!(cleared_deb > 0, "expected clearance debris > 0 within 256 ticks");
        assert_eq!(w_b.life.cell_pom[deep_b], cleared_deb);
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
        assert_eq!(w_c.life.cell_pom[deep_c], last_bio + 10);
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
        let det_before: i64 = wf.life.cell_detritus.iter().sum();
        let lab_before: i64 = wf.life.cell_labile.iter().sum();
        let p_before = wf.patho.field.total_mass();
        wf.step_patho_field(16, 0.06).unwrap();
        let p_after = wf.patho.field.total_mass();
        let det_after: i64 = wf.life.cell_detritus.iter().sum();
        let lab_after: i64 = wf.life.cell_labile.iter().sum();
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
        w_dup.life.cell_detritus[0] += 24;
        w_dup.life.cell_pom[0] += 24;
        w_dup.life.cell_detritus[1] += 24;
        w_dup.life.cell_pom[1] += 24;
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

        let mut w_part_water = base;
        w_part_water
            .ledger
            .transfer(Pool::Ocean, Pool::Particles, Species::Water, 1)
            .unwrap();
        assert_eq!(w_part_water.audit(), Err("particles unexpected species"));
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
            .find(|&c| w.geo.elevation_m(c, w.tick) < sea - 1.5 && w.ocean_chem.o2[c] >= 50)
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
            .filter(|&c| w0.geo.elevation_m(c, w0.tick) < sea - 1.5 && w0.ocean_chem.o2[c] >= 50)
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
}
