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
use serde::{Deserialize, Serialize};
use sim_geo::{mesh::{mesh, CELLS}, Geo};
use sim_life::{development::outer_mineral_mass_fraction, EnvCell, Life};
use sim_patho::{CellParticleEnv, HostContext, HostNodeSample, PathoWorld, EXCISE_MASS_UMOL};
use std::sync::OnceLock;

pub const CANONICAL_SEED: u64 = 20261126;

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
    par_depth_cache: Vec<f64>,
    #[serde(skip)]
    uv_depth_cache: Vec<f64>,
    #[serde(skip)]
    depth_cache_key: (u64, u64),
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
                    org.genome = g.clone();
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
            par_depth_cache: Vec::new(),
            uv_depth_cache: Vec::new(),
            depth_cache_key: (u64::MAX, u64::MAX),
        };
        world.refresh_env(0);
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
        let omega_global = self.geo.ocean_omega(&self.ledger);
        let water_mu = self.custom_physics.water_viscosity_pas.clamp(2.0e-4, 2.0e-2);
        let soil_np_total = self.ledger.amount(Pool::Soil, Species::Np).max(1) as f64;
        if !self.ocean_chem.is_initialized() {
            self.ocean_chem = ocean_chem::OceanChem::new(&self.geo, &self.ledger);
        }
        let (global_vol, mean_o2_conc, mean_h2s_conc, mean_np_conc) =
            self.ocean_chem.global_conc_refs(&self.geo, t);
        let global_co2 = self.ledger.amount(Pool::Ocean, Species::Co2).max(1) as f64;

        // Cache surface latitudinal PAR factor `(0.30 + 0.70 * lat_cos)` and column UV attenuation
        // whenever sea level or topography changes. Vertical water-column PAR attenuation
        // `exp(-0.065 * depth)` is evaluated at each organism's actual 3D z-coordinate in `sim-life`
        // so eyes (Phase 2) and photosynthesis (Phase 6) read one unified continuous 3D light field.
        let sea_bits = sea.to_bits();
        let topo_key = (sea_bits, self.geo.elevation_m(0, t).to_bits() ^ self.geo.elevation_m(CELLS / 2, t).to_bits());
        if self.par_depth_cache.len() != CELLS || self.uv_depth_cache.len() != CELLS || self.depth_cache_key != topo_key {
            self.par_depth_cache.resize(CELLS, 1.0);
            self.uv_depth_cache.resize(CELLS, 1.0);
            for i in 0..CELLS {
                let p = m.pos[i];
                let lat_cos = libm::sqrt((1.0 - p[2] * p[2]).max(0.0));
                let elev = self.geo.elevation_m(i, t);
                let depth = (sea - elev).max(0.0);
                self.par_depth_cache[i] = 0.30 + 0.70 * lat_cos;
                self.uv_depth_cache[i] = libm::exp(-0.15 * depth);
            }
            self.depth_cache_key = topo_key;
        }

        for i in 0..CELLS {
            let site = self.geo.site(i, t).expect("cell inside mesh");
            let par_local = par_global * self.par_depth_cache[i];
            let t_off = self.local_thermal_offset_k[i];
            let temp_k = (site.temperature_k + t_off).clamp(245.0, 360.0);
            let vent_temp_k = if site.vent {
                (self.geo.vent_temperature_k(i) + t_off).max(292.0).min(360.0)
            } else {
                temp_k
            };
            let cur = self.geo.ocean_current_uv(i);
            let field_bonus = (self.field.amounts[i] as f64 / soil_np_total) * 16.0;
            let (local_o2_norm, local_h2s_norm, chem_np_norm, local_omega) = self
                .ocean_chem
                .cell_metrics(
                    i,
                    &self.geo,
                    t,
                    omega_global,
                    global_co2,
                    global_vol,
                    mean_o2_conc,
                    mean_h2s_conc,
                    mean_np_conc,
                );
            let local_np_norm = (chem_np_norm + field_bonus).clamp(0.2, 2.5);

            self.env_buf[i] = EnvCell {
                elevation_m: site.elevation_m,
                sea_level_m: sea,
                temperature_k: temp_k,
                vent_temp_k,
                par: par_local,
                uv_transmittance: uv_global,
                current_uv: cur,
                rain_umol_day: site.precipitation_umol_day,
                runoff_umol_day: site.runoff_umol_day,
                is_vent: site.vent,
                local_np_norm,
                ocean_omega: local_omega,
                water_viscosity_pas: water_mu,
                local_o2_umol: self.ocean_chem.o2[i],
                local_co2_umol: self.ocean_chem.co2[i],
                local_h2s_umol: self.ocean_chem.h2s[i],
                local_np_umol: self.ocean_chem.np[i],
                local_o2_norm,
                local_h2s_norm,
            };
            self.patho_env_buf[i] = CellParticleEnv {
                uv_transmittance: uv_global * self.uv_depth_cache[i],
                temperature_k: temp_k,
                flow_speed_ms: libm::sqrt(cur[0] * cur[0] + cur[1] * cur[1]),
            };
        }
    }

    fn process_new_deaths(&mut self) -> Result<(), &'static str> {
        if self.life.deaths <= self.processed_deaths {
            return Ok(());
        }
        let delta = (self.life.deaths - self.processed_deaths) as usize;
        let n_rec = self.life.recent_deaths.len();
        let start = n_rec.saturating_sub(delta);
        let new_records: Vec<_> = self.life.recent_deaths.range(start..n_rec).cloned().collect();
        self.processed_deaths = self.life.deaths;

        let o2_norm =
            (self.ledger.amount(Pool::Ocean, Species::O2).max(0) as f64 / 500_000.0).clamp(0.0, 1.0);
        for rec in new_records {
            self.patho
                .on_host_death(rec.id, rec.cell, rec.cause, &mut self.ledger)?;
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
                .record_fossil(rec.cell, rec.fossil, burial_rate, local_o2);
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
            if org.land.is_none() && org.biomass > 20 {
                let _ = self.patho.excise_from_host(
                    self.seed,
                    t,
                    org.id,
                    org.cell % CELLS,
                    &org.genome,
                    &mut org.biomass,
                    p_escape,
                    &mut self.ledger,
                )?;
            }
        }
        self.last_registered_host_id = max_seen;
        Ok(())
    }

    fn step_patho_coupled(&mut self, t: u64) -> Result<(), &'static str> {
        if self.patho.arena.active_count() == 0 && self.patho.particle_total() == 0 {
            return Ok(());
        }
        let mut lethal_deaths: Vec<(usize, DeathCause)> = Vec::new();
        for (idx, org) in self.life.organisms.iter_mut().enumerate() {
            if org.land.is_some() || org.biomass <= 0 {
                continue;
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

            let atp_before = org.atp_uj as f64 * 1e-3;
            let mut atp_f = atp_before;
            let mut ctx = HostContext {
                host_id: org.id,
                cell: c,
                genome: &mut org.genome,
                biomass: &mut org.biomass,
                atp: &mut atp_f,
                stress,
                uv_transmittance: env.uv_transmittance as f32,
            };
            let outcome = self
                .patho
                .step_host(self.seed, t, &mut ctx, &mut self.ledger)?;

            // Conserve exact integer ATP accounting between `sim-patho` and `sim-life`.
            let spent_f = (atp_before - atp_f).max(0.0);
            let debit_uj = (libm::round(spent_f * 1000.0) as i64).min(org.atp_uj);
            if debit_uj > 0 {
                org.atp_uj -= debit_uj;
                self.life.spent_uj += i128::from(debit_uj);
            }
            if outcome.lysis_damage > 0.0 || outcome.autoimmune_damage > 0.0 {
                org.damage = (org.damage + 0.08 * (outcome.lysis_damage + outcome.autoimmune_damage))
                    .clamp(0.0, 1.0);
            }
            if outcome.transductions > 0 {
                // Re-express somatic traits if horizontal gene cargo spliced into `genome.loci`.
                org.expr = sim_life::development::express(&org.genome);
                org.graph_matches_genome = false;
            }
            if let Some(cause) = outcome.lethal_cause {
                lethal_deaths.push((idx, cause));
            }
        }

        if !lethal_deaths.is_empty() {
            let o2_norm = (self.ledger.amount(Pool::Ocean, Species::O2).max(0) as f64 / 500_000.0)
                .clamp(0.0, 1.0);
            for (idx, cause) in lethal_deaths {
                let org = &mut self.life.organisms[idx];
                let c = org.cell % CELLS;
                let id = org.id;
                let bio = org.biomass;
                if bio > 0 {
                    self.ledger
                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, bio)?;
                    self.life.cell_detritus[c] += bio;
                }
                if org.body_water_umol > 0 {
                    let w = org.body_water_umol;
                    org.body_water_umol = 0;
                    self.ledger
                        .transfer(Pool::Living, Pool::Fresh, Species::Water, w)?;
                }
                self.life.spent_uj += i128::from(org.atp_uj);
                org.atp_uj = 0;
                org.biomass = 0;
                let fossil = org.fossil_summary(t, false);
                let min_f = outer_mineral_mass_fraction(&org.graph);
                self.life.recent_deaths.push_back(sim_life::DeathRecord {
                    tick: t,
                    id,
                    cell: c,
                    cause,
                    biomass: bio,
                    mineral_fraction: min_f,
                    fossil: fossil.clone(),
                });
                if self.life.recent_deaths.len() > 512 {
                    self.life.recent_deaths.pop_front();
                }
                self.life.deaths += 1;
                self.processed_deaths += 1;
                self.patho.on_host_death(id, c, cause, &mut self.ledger)?;
                self.geo.record_fossil(c, fossil, 0.9, o2_norm);
            }
            self.life.organisms.retain(|o| o.biomass > 0);
        }

        let m = mesh();
        let geo_ref = &self.geo;
        let adv_geom = advect_edge_geom();
        self.patho.step_field_advected(
            self.seed,
            t,
            &m.neighbors,
            &self.patho_env_buf,
            0.06,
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
        )?;
        Ok(())
    }

    /// Deterministically excise `count` (1..=3) molecular replicator strains directly from
    /// living hosts in the most densely populated marine cells (used by Gate 2C when natural
    /// prevalence < 5% and by live viral forks). Each excised strain starts with an active
    /// intracellular infection + shed cell packet strictly conserved `Living -> Particles`.
    pub fn seed_viral_strains(&mut self, count: usize) -> Result<Vec<u32>, &'static str> {
        let mut created = Vec::new();
        let mut cell_counts = vec![0usize; CELLS];
        for o in &self.life.organisms {
            if o.land.is_none() && o.biomass >= 20 {
                cell_counts[o.cell % CELLS] += 1;
            }
        }
        let mut candidates: Vec<(usize, usize)> = self
            .life
            .organisms
            .iter()
            .enumerate()
            .filter(|(_, o)| o.land.is_none() && o.biomass >= 20)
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
            let org = &mut self.life.organisms[idx];
            let c = org.cell % CELLS;
            if let Some(sid) = self.patho.seed_excision_from_host(
                self.seed,
                self.tick.wrapping_add(k as u64 + 1),
                org.id,
                c,
                &org.genome,
                &mut org.biomass,
                EXCISE_MASS_UMOL * 2,
                &mut self.ledger,
            )? {
                // Excision occurs intracellularly: also establish an active 4-umol infection in the host if affordable.
                if org.biomass >= 12 {
                    if self
                        .patho
                        .inoculate_host(org.id, sid, 4, false, Pool::Living, &mut self.ledger)
                        .is_ok()
                    {
                        org.biomass -= 4;
                    }
                }
                created.push(sid);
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
                // Local resuspension of existing benthic detritus (conserved inside `Pool::Detritus`).
                let want = (mag * 32.0) as i64;
                let mut gathered = 0i64;
                for &nbr in &mesh().neighbors[cell] {
                    if gathered >= want {
                        break;
                    }
                    let take = (self.life.cell_detritus[nbr] / 2).min(want - gathered);
                    if take > 0 {
                        self.life.cell_detritus[nbr] -= take;
                        self.life.cell_detritus[cell] += take;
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
        let t = self.tick.checked_add(1).ok_or("tick overflow")?;
        {
            let _span = tracing::trace_span!("planet").entered();
            self.geo.tick(t, &mut self.ledger)?;
            self.ocean_chem.reconcile_with_ledger(&self.geo, t, &self.ledger);
        }
        // Exponentially relax any user thermal probe offset back to ambient climate.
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
        if self.env_buf.len() != CELLS || t % 8 == 1 || t % 8 == 0 || self.geo.events.has_live_work(t) {
            self.refresh_env(t);
        }
        {
            let _span = tracing::trace_span!("organisms").entered();
            if t % 8 == 0 {
                self.refresh_land_weather(t);
            }
            self.life.tick_with_env(t, &mut self.ledger, &self.env_buf);
            if t % 8 == 0 {
                self.ocean_chem.apply_bio_deltas(&self.life.cell_chem_deltas);
            }
            self.process_new_deaths()?;
            if t % 8 == 0 {
                self.register_newborns_and_excise(t)?;
            }
        }
        if t % 8 == 0 {
            let _span = tracing::trace_span!("l1_flux").entered();
            self.field.step();
            self.ocean_chem.step_fvm(&self.geo, t);
        }
        if t % 16 == 0 {
            self.step_patho_coupled(t)?;
        }
        if t % 1024 == 0 {
            // Biotic weathering feedback: terrestrial & sessile anchored biomass drives root weathering index.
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
        }
        self.tick = t;
        Ok(())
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
        if self.field.amounts.len() != CELLS * flux::STRATA
            || self.field.mass() != self.ledger.amount(Pool::Soil, Species::Np) as i128
        {
            return Err("spatial nutrient partition");
        }
        self.ocean_chem.audit(&self.ledger)?;
        if self.life.organic_total() != self.ledger.amount(Pool::Living, Species::Organic) {
            return Err("living organic partition");
        }
        if self.life.water_total() != self.ledger.amount(Pool::Living, Species::Water) {
            return Err("living water partition");
        }
        for sp in [Species::Organic, Species::Calcite] {
            if self.life.props.tracked_umol(sp) != self.ledger.amount(Pool::Props, sp) {
                return Err("props partition mismatch");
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

#[cfg(test)]
mod tests {
    use super::*;
    use sim_life::{FERMENTATION_YIELD_UJ, RESPIRATORY_YIELD_UJ};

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
    }
}
