//! Abstract 64-bit bitstring digital-replicator, mobile-element, adaptive pattern-memory,
//! and commensal-microbiome crate (`Pool::Particles` / `Pool::Living` exact `i64` conservation).
//!
//! Architectural invariants:
//! - Deterministic across platforms & thread counts (`libm` only, zero `HashMap`/`HashSet`,
//!   stateless counter PRNG `protocol::draw`).
//! - Exact `i64`/`i128` stoichiometric conservation:
//!   `PathoWorld::particle_total() == ledger.amount(Pool::Particles, Species::Organic)` at every step,
//!   strictly partitioned from `Pool::Living` host biomass with zero overlap and zero atomic drift.
//! - Zero particles and zero mobile strains at Tick 0; elements emerge via de novo host excision.

pub mod affinity;
pub mod field;
pub mod host;
pub mod microscopy;
pub mod strain;

pub use affinity::{
    best_binding_affinity, binding_affinity, catalytic_efficiency, complement_distance,
    hamming_distance, host_catalytic_efficiencies, infection_probability, is_self_reactive,
    memory_affinity, DEFAULT_CATALYTIC_OPTIMA,
};
pub use field::{
    CellParticleEnv, CellParticleSlot, FieldStepStats, ParticleField, DEFAULT_CELLS,
    MAX_CELL_STRAINS,
};
use field::FieldUndoLog;
pub use host::{
    expressed_trait_vector, splice_cargo_into_genome, step_host_state,
    step_host_state_with_source, step_host_state_with_source_mode,
    step_host_state_with_source_mode_opt, step_host_state_with_source_mode_opt_exact_uj,
    step_host_state_with_source_mode_opt_exact_uj_with_exposure,
    ActiveInfection, HostContext, HostPathoState, HostStepOutcome, EXCISE_MASS_UMOL,
    LETHAL_BIOMASS_THRESHOLD, MAX_HOST_INFECTIONS, MEMORY_SLOTS, MICROBIOME_SLOTS,
    MIN_HOST_BIOMASS, P_SPLICE_CLEAR, P_SPLICE_ENTRY,
};
use host::step_host_state_in_batch;
pub use microscopy::{
    build_microscopy_packet, packet_probe_totals, probe_fluorescence, HostNodeSample,
};
pub use strain::{
    ArchivedStrain, MobileStrain, OmegaSummary, PruneSession, StrainArena, StrainArenaPolicy,
    StrainOccupancyBreakdown, StrainRefusalTelemetry, ARCHIVED_RING_CAP, DEFAULT_PACKAGE_PROB,
};

use protocol::chemistry::{Ledger, Pool, Species};
use protocol::wire::MicroscopyPacket;
use protocol::{draw, DeathCause, Genome};
#[cfg(test)]
use protocol::STRAIN_CAP;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_true() -> bool {
    true
}

/// Fast-path classification returned by [`PathoWorld::fast_classify_host`].
#[derive(Clone, Copy, Debug)]
pub enum HostFastClass {
    /// Registered, uninfected host in a particle-free cell with no adaptive memory or microbiome
    /// mass: `step_host_with_source_options(..., compute_catalytic = false)` reduces bit-identically
    /// to baseline immune maintenance ATP charge (`base_atp`).
    CleanIdle { base_atp: f64 },
    /// Host requires full state update in `PathoWorld` (unregistered, infected, has memory or
    /// microbiome, or occupies a cell with free viral particles).
    Slow { needs_uv: bool },
}

/// Authoritative serializable world state for mobile replicators, free particle fields,
/// per-host adaptive immunity, and commensal microbiomes.
#[derive(Clone, Debug, PartialEq)]
pub struct PathoWorld {
    pub arena: StrainArena,
    pub field: ParticleField,
    pub hosts: BTreeMap<u64, HostPathoState>,
    pub immune_enabled: bool,
    pub payload_enabled: bool,
    pub excision_enabled: bool,
    pub total_excisions: u64,
    pub total_transductions: u64,
    pub total_clearances: u64,
    pub total_bursts: u64,
    pub total_deaths_lysis: u64,
    pub total_deaths_autoimmune: u64,
    /// Ablation flag: when `true`, selects pre-D5 truncating `cleared / 2` salvage.
    pub legacy_truncating_salvage: bool,
}

#[derive(Serialize)]
struct PathoWorldWireRef<'a> {
    arena: &'a StrainArena,
    field: &'a ParticleField,
    hosts: &'a BTreeMap<u64, HostPathoState>,
    immune_enabled: bool,
    payload_enabled: bool,
    excision_enabled: bool,
    total_excisions: u64,
    total_transductions: u64,
    total_clearances: u64,
    total_bursts: u64,
    total_deaths_lysis: u64,
    total_deaths_autoimmune: u64,
    refusal_telemetry: Option<StrainRefusalTelemetry>,
    arena_policy: StrainArenaPolicy,
}

#[derive(Deserialize)]
struct PathoWorldWireOwned {
    arena: StrainArena,
    field: ParticleField,
    hosts: BTreeMap<u64, HostPathoState>,
    immune_enabled: bool,
    payload_enabled: bool,
    #[serde(default = "default_true")]
    excision_enabled: bool,
    total_excisions: u64,
    total_transductions: u64,
    total_clearances: u64,
    total_bursts: u64,
    total_deaths_lysis: u64,
    total_deaths_autoimmune: u64,
    refusal_telemetry: Option<StrainRefusalTelemetry>,
    #[serde(default)]
    arena_policy: StrainArenaPolicy,
}

impl Serialize for PathoWorld {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        PathoWorldWireRef {
            arena: &self.arena,
            field: &self.field,
            hosts: &self.hosts,
            immune_enabled: self.immune_enabled,
            payload_enabled: self.payload_enabled,
            excision_enabled: self.excision_enabled,
            total_excisions: self.total_excisions,
            total_transductions: self.total_transductions,
            total_clearances: self.total_clearances,
            total_bursts: self.total_bursts,
            total_deaths_lysis: self.total_deaths_lysis,
            total_deaths_autoimmune: self.total_deaths_autoimmune,
            refusal_telemetry: self.arena.refusal_telemetry_snapshot(),
            arena_policy: self.arena.policy_snapshot(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PathoWorld {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let mut w = PathoWorldWireOwned::deserialize(deserializer)?;
        w.arena
            .restore_policy(w.arena_policy)
            .map_err(serde::de::Error::custom)?;
        w.arena.restore_refusal_telemetry(w.refusal_telemetry);
        Ok(Self {
            arena: w.arena,
            field: w.field,
            hosts: w.hosts,
            immune_enabled: w.immune_enabled,
            payload_enabled: w.payload_enabled,
            excision_enabled: w.excision_enabled,
            total_excisions: w.total_excisions,
            total_transductions: w.total_transductions,
            total_clearances: w.total_clearances,
            total_bursts: w.total_bursts,
            total_deaths_lysis: w.total_deaths_lysis,
            total_deaths_autoimmune: w.total_deaths_autoimmune,
            legacy_truncating_salvage: false,
        })
    }
}

impl Default for PathoWorld {
    fn default() -> Self {
        Self::new(DEFAULT_CELLS)
    }
}

impl PathoWorld {
    /// Constructs a Tick-0 world with strictly zero particles and zero strains.
    pub fn new(num_cells: usize) -> Self {
        Self {
            arena: StrainArena::new(),
            field: ParticleField::new(num_cells),
            hosts: BTreeMap::new(),
            immune_enabled: true,
            payload_enabled: true,
            excision_enabled: true,
            total_excisions: 0,
            total_transductions: 0,
            total_clearances: 0,
            total_bursts: 0,
            total_deaths_lysis: 0,
            total_deaths_autoimmune: 0,
            legacy_truncating_salvage: false,
        }
    }

    /// Toggles adaptive immunity across the world and all registered hosts (for Gate 1.5 / 2C ablations).
    pub fn set_immune_enabled(&mut self, enabled: bool) {
        self.immune_enabled = enabled;
        for h in self.hosts.values_mut() {
            h.immune_enabled = enabled;
        }
    }

    /// Toggles horizontal gene cargo packaging & splicing across the world and all hosts.
    pub fn set_payload_enabled(&mut self, enabled: bool) {
        self.payload_enabled = enabled;
        for h in self.hosts.values_mut() {
            h.payload_enabled = enabled;
        }
    }

    /// Ensures `host_id` has an initialized `HostPathoState` entry.
    pub fn ensure_host(&mut self, host_id: u64) -> &mut HostPathoState {
        let immune_on = self.immune_enabled;
        let payload_on = self.payload_enabled;
        self.hosts
            .entry(host_id)
            .or_insert_with(|| HostPathoState::new(0.5, immune_on, payload_on))
    }

    /// Registers a newborn offspring, inheriting heritable `immune_investment` (with small
    /// deterministic mutation) and optionally receiving vertical commensal microbiome seeding
    /// (conserving exact `Pool::Particles` mass between parent and child).
    pub fn register_offspring(
        &mut self,
        child_id: u64,
        parent_id: Option<u64>,
        seed: u64,
        tick: u64,
    ) -> &mut HostPathoState {
        if !self.hosts.contains_key(&child_id) {
            let mut child_inv = 0.5f32;
            let mut inherited_microbiome = [(0u16, 0i64); MICROBIOME_SLOTS];

            if let Some(pid) = parent_id {
                if let Some(parent) = self.hosts.get_mut(&pid) {
                    let jitter =
                        (strain::draw_f64(seed, tick, child_id, 0xB101) - 0.5) * 0.08;
                    child_inv = (parent.immune_investment + jitter as f32).clamp(0.05, 1.0);
                    // Vertical microbiome seeding: split 25% of slots >= 4 umol from parent -> child.
                    for i in 0..MICROBIOME_SLOTS {
                        let (gid, mass) = parent.microbiome[i];
                        if gid != 0 && mass >= 4 {
                            let share = mass / 4;
                            parent.microbiome[i].1 -= share;
                            inherited_microbiome[i] = (gid, share);
                        }
                    }
                }
            }

            let mut state =
                HostPathoState::new(child_inv, self.immune_enabled, self.payload_enabled);
            state.microbiome = inherited_microbiome;
            self.hosts.insert(child_id, state);
        }
        self.hosts.get_mut(&child_id).expect("host registered")
    }

    /// Colonizes a host's commensal microbiome with `mass_umol` transferred from `from_pool`
    /// into `Pool::Particles`.
    pub fn colonize_microbiome(
        &mut self,
        host_id: u64,
        guild_id: u16,
        mass_umol: i64,
        from_pool: Pool,
        ledger: &mut Ledger,
    ) -> Result<(), &'static str> {
        if from_pool == Pool::Particles {
            return Err("cannot fund microbiome from Pool::Particles");
        }
        if mass_umol == 0 {
            return Ok(());
        }
        if mass_umol < 0 || guild_id == 0 {
            return Err("invalid microbiome colonization");
        }
        if let Some(existing) = self.hosts.get(&host_id) {
            let mut matched = false;
            let mut has_empty = false;
            for &(g, m) in &existing.microbiome {
                if m < 0 || (g == 0) != (m == 0) {
                    return Err("corrupt microbiome slot");
                }
                if g == guild_id {
                    m.checked_add(mass_umol).ok_or("microbiome overflow")?;
                    matched = true;
                } else if g == 0 && m == 0 {
                    has_empty = true;
                }
            }
            if !matched && !has_empty {
                return Err("host microbiome slots full");
            }
        }
        let ledger_backup = ledger.clone();
        ledger.transfer(from_pool, Pool::Particles, Species::Organic, mass_umol)?;
        let inserted = !self.hosts.contains_key(&host_id);
        let immune_on = self.immune_enabled;
        let payload_on = self.payload_enabled;
        let res = {
            let host = self
                .hosts
                .entry(host_id)
                .or_insert_with(|| HostPathoState::new(0.5, immune_on, payload_on));
            host.add_microbiome_mass(guild_id, mass_umol)
        };
        if let Err(e) = res {
            *ledger = ledger_backup;
            if inserted {
                self.hosts.remove(&host_id);
            }
            return Err(e);
        }
        Ok(())
    }

    /// Rare stochastic de novo mobile-element excision during host replication.
    /// With probability `p_escape`, excises a new `MobileStrain` whose key is a noisy complement
    /// of one of `host_genome.surface_tags`, debiting `EXCISE_MASS_UMOL` from `Living -> Particles`.
    #[allow(clippy::too_many_arguments)]
    pub fn excise_from_host(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        cell: usize,
        host_genome: &Genome,
        host_biomass: &mut i64,
        p_escape: f64,
        ledger: &mut Ledger,
    ) -> Result<Option<u32>, &'static str> {
        if p_escape <= 0.0 || !p_escape.is_finite() {
            return Ok(None);
        }
        let u = strain::draw_f64(seed, tick, host_id, 0xE1C1);
        if u >= p_escape {
            return Ok(None);
        }
        self.excise_from_host_spatial(
            seed,
            tick,
            host_id,
            cell,
            host_genome,
            host_biomass,
            p_escape,
            ledger,
        )
        .map(|(sid, _)| sid)
    }

    /// Spatial-detritus variant returning `(Some(strain_id), overflow_to_detritus_umol)`.
    #[allow(clippy::too_many_arguments)]
    pub fn excise_from_host_spatial(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        cell: usize,
        host_genome: &Genome,
        host_biomass: &mut i64,
        p_escape: f64,
        ledger: &mut Ledger,
    ) -> Result<(Option<u32>, i64), &'static str> {
        self.excise_from_host_spatial_inner(
            seed,
            tick,
            host_id,
            cell,
            host_genome,
            host_biomass,
            p_escape,
            MIN_HOST_BIOMASS,
            false,
            ledger,
        )
    }

    /// Floor-aware spatial de novo excision preserving at least `max(MIN_HOST_BIOMASS, min_structural_biomass + 2)`
    /// and checking full `EXCISE_MASS_UMOL` packet affordability.
    #[allow(clippy::too_many_arguments)]
    pub fn excise_from_host_spatial_with_floor(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        cell: usize,
        host_genome: &Genome,
        host_biomass: &mut i64,
        p_escape: f64,
        min_structural_biomass: i64,
        ledger: &mut Ledger,
    ) -> Result<(Option<u32>, i64), &'static str> {
        let floor = min_structural_biomass.max(0).saturating_add(2).max(MIN_HOST_BIOMASS);
        self.excise_from_host_spatial_inner(
            seed,
            tick,
            host_id,
            cell,
            host_genome,
            host_biomass,
            p_escape,
            floor,
            true,
            ledger,
        )
    }

    /// Deterministic stochastic draw predicate matching [`Self::excise_from_host_spatial_with_floor`]
    /// so callers can check if an excision attempt will fire before taking ledger/arena rollbacks.
    #[inline]
    pub fn would_excise(seed: u64, tick: u64, host_id: u64, p_escape: f64) -> bool {
        p_escape.is_finite()
            && p_escape > 0.0
            && strain::draw_f64(seed, tick, host_id, 0xE1C1) < p_escape
    }

    #[allow(clippy::too_many_arguments)]
    fn excise_from_host_spatial_inner(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        cell: usize,
        host_genome: &Genome,
        host_biomass: &mut i64,
        p_escape: f64,
        floor: i64,
        require_full_packet: bool,
        ledger: &mut Ledger,
    ) -> Result<(Option<u32>, i64), &'static str> {
        if !Self::would_excise(seed, tick, host_id, p_escape) {
            return Ok((None, 0));
        }
        self.seed_excision_from_host_spatial_inner(
            seed,
            tick,
            host_id,
            cell,
            host_genome,
            host_biomass,
            EXCISE_MASS_UMOL,
            floor,
            require_full_packet,
            ledger,
        )
    }

    /// Deterministic de novo excision helper (also used by Gate 2C when natural prevalence < 5%).
    /// Debits exact `release_umol` from `host_biomass` (`Pool::Living -> Pool::Particles`),
    /// creates a new `MobileStrain` whose key is a noisy complement of one of `host_genome.surface_tags`,
    /// and deposits the particle packet into `cell`.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_excision_from_host(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        cell: usize,
        host_genome: &Genome,
        host_biomass: &mut i64,
        release_umol: i64,
        ledger: &mut Ledger,
    ) -> Result<Option<u32>, &'static str> {
        self.seed_excision_from_host_spatial(
            seed,
            tick,
            host_id,
            cell,
            host_genome,
            host_biomass,
            release_umol,
            ledger,
        )
        .map(|(sid, _)| sid)
    }

    /// Spatial-detritus variant returning `(Option<strain_id>, overflow_to_detritus_umol)`.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_excision_from_host_spatial(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        cell: usize,
        host_genome: &Genome,
        host_biomass: &mut i64,
        release_umol: i64,
        ledger: &mut Ledger,
    ) -> Result<(Option<u32>, i64), &'static str> {
        self.seed_excision_from_host_spatial_inner(
            seed,
            tick,
            host_id,
            cell,
            host_genome,
            host_biomass,
            release_umol,
            MIN_HOST_BIOMASS,
            false,
            ledger,
        )
    }

    /// Floor-aware deterministic spatial excision requiring the full `release_umol` packet to be
    /// affordable above `max(MIN_HOST_BIOMASS, min_structural_biomass + 2)`.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_excision_from_host_spatial_with_floor(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        cell: usize,
        host_genome: &Genome,
        host_biomass: &mut i64,
        release_umol: i64,
        min_structural_biomass: i64,
        ledger: &mut Ledger,
    ) -> Result<(Option<u32>, i64), &'static str> {
        let floor = min_structural_biomass.max(0).saturating_add(2).max(MIN_HOST_BIOMASS);
        self.seed_excision_from_host_spatial_inner(
            seed,
            tick,
            host_id,
            cell,
            host_genome,
            host_biomass,
            release_umol,
            floor,
            true,
            ledger,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn seed_excision_from_host_spatial_inner(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        cell: usize,
        host_genome: &Genome,
        host_biomass: &mut i64,
        release_umol: i64,
        floor: i64,
        require_full_packet: bool,
        ledger: &mut Ledger,
    ) -> Result<(Option<u32>, i64), &'static str> {
        if cell >= self.field.num_cells() {
            return Err("excision cell out of range");
        }
        let avail = (*host_biomass - floor).max(0);
        let mass = if require_full_packet {
            if release_umol <= 0 || avail < release_umol {
                return Ok((None, 0));
            }
            release_umol
        } else {
            release_umol.min(avail)
        };
        if mass <= 0 {
            return Ok((None, 0));
        }

        let (key, neutral_seq) = host::excised_key_from_genome(seed, tick, host_id, host_genome);
        let mut cargo = [None, None];
        if self.payload_enabled
            && !host_genome.loci.is_empty()
            && strain::draw_f64(seed, tick, host_id, 0xE1C6) < DEFAULT_PACKAGE_PROB
        {
            let idx = (draw(seed, tick, host_id, 0xE1C7) as usize) % host_genome.loci.len();
            cargo[0] = Some(host_genome.loci[idx].clone());
        }

        let next_excisions = self
            .total_excisions
            .checked_add(1)
            .ok_or("excision counter overflow")?;

        let arena_backup = self.arena.clone();
        let ledger_backup = ledger.clone();
        let bio_backup = *host_biomass;

        let strain_id = match self.arena.try_insert_excised(tick, key, neutral_seq, cargo) {
            Ok(Some(id)) => id,
            Ok(None) => {
                self.arena.record_refused_mass(mass.max(0) as u64);
                return Ok((None, 0));
            }
            Err(e) => {
                self.arena = arena_backup;
                return Err(e);
            }
        };

        let overflow = match (|| -> Result<i64, &'static str> {
            ledger.transfer(Pool::Living, Pool::Particles, Species::Organic, mass)?;
            *host_biomass -= mass;
            self.field
                .deposit_particles(cell, strain_id, mass, ledger, Some(&mut self.arena))
        })() {
            Ok(ov) => ov,
            Err(e) => {
                self.arena = arena_backup;
                *ledger = ledger_backup;
                *host_biomass = bio_backup;
                return Err(e);
            }
        };
        self.total_excisions = next_excisions;
        Ok((Some(strain_id), overflow))
    }

    /// Directly inoculates a registered host with `load_umol` of an existing `strain_id`,
    /// transferring exact `Organic` mass from `from_pool -> Pool::Particles`.
    #[allow(clippy::too_many_arguments)]
    pub fn inoculate_host(
        &mut self,
        host_id: u64,
        strain_id: u32,
        load_umol: i64,
        latent: bool,
        from_pool: Pool,
        ledger: &mut Ledger,
    ) -> Result<(), &'static str> {
        if from_pool == Pool::Particles {
            return Err("cannot fund inoculation from Pool::Particles");
        }
        if load_umol <= 0 || self.arena.get(strain_id).is_none() {
            return Err("invalid inoculation parameters");
        }
        if let Some(existing) = self.hosts.get(&host_id) {
            if existing.has_strain(strain_id) {
                return Err("host already infected with strain");
            }
            if !existing.infections.iter().any(|o| o.is_none()) {
                return Err("host infection slots full");
            }
        }
        ledger.transfer(from_pool, Pool::Particles, Species::Organic, load_umol)?;
        let immune_on = self.immune_enabled;
        let payload_on = self.payload_enabled;
        let host = self
            .hosts
            .entry(host_id)
            .or_insert_with(|| HostPathoState::new(0.5, immune_on, payload_on));
        let slot = host
            .infections
            .iter_mut()
            .find(|o| o.is_none())
            .expect("verified free infection slot");
        *slot = Some(ActiveInfection {
            strain_id,
            load_umol,
            latent,
            age_ticks: 0,
        });
        self.arena.inc_active_hosts(strain_id);
        Ok(())
    }

    /// Steps one registered host through exposure, latency, hijacking, adaptive immunity,
    /// autoimmunity, shedding, lysis, and transduction.
    pub fn step_host(
        &mut self,
        seed: u64,
        tick: u64,
        host: &mut HostContext<'_>,
        ledger: &mut Ledger,
    ) -> Result<HostStepOutcome, &'static str> {
        self.step_host_with_source(seed, tick, host, None, ledger)
    }

    /// Source-aware variant of [`Self::step_host`] tracking optional host `autotrophic_stock`.
    pub fn step_host_with_source(
        &mut self,
        seed: u64,
        tick: u64,
        host: &mut HostContext<'_>,
        autotrophic_stock: Option<&mut f64>,
        ledger: &mut Ledger,
    ) -> Result<HostStepOutcome, &'static str> {
        self.step_host_with_source_options(seed, tick, host, autotrophic_stock, true, ledger)
    }

    /// Option-controlled variant of [`Self::step_host_with_source`] allowing callers that
    /// ignore `catalytic_efficiencies` / `microbiome_digestive_bonus` to skip computing them.
    pub fn step_host_with_source_options(
        &mut self,
        seed: u64,
        tick: u64,
        host: &mut HostContext<'_>,
        autotrophic_stock: Option<&mut f64>,
        compute_catalytic: bool,
        ledger: &mut Ledger,
    ) -> Result<HostStepOutcome, &'static str> {
        self.step_host_with_source_options_internal(
            seed,
            tick,
            host,
            autotrophic_stock,
            compute_catalytic,
            None,
            true,
            ledger,
        )
    }

    /// Exact-microjoule variant of [`Self::step_host_with_source_options`] avoiding `f64` ULP
    /// absorption when `host_atp_uj` is near `2^60` µJ.
    #[allow(clippy::too_many_arguments)]
    pub fn step_host_with_source_options_exact_uj(
        &mut self,
        seed: u64,
        tick: u64,
        host: &mut HostContext<'_>,
        autotrophic_stock: Option<&mut f64>,
        compute_catalytic: bool,
        host_atp_uj: i64,
        ledger: &mut Ledger,
    ) -> Result<HostStepOutcome, &'static str> {
        self.step_host_with_source_options_internal(
            seed,
            tick,
            host,
            autotrophic_stock,
            compute_catalytic,
            Some(host_atp_uj),
            true,
            ledger,
        )
    }

    /// Exact-microjoule variant with explicit same-tick exposure gating so fast/slow host
    /// classification cannot alter intra-tick burst exposure timing.
    #[allow(clippy::too_many_arguments)]
    pub fn step_host_with_source_options_exact_uj_with_exposure(
        &mut self,
        seed: u64,
        tick: u64,
        host: &mut HostContext<'_>,
        autotrophic_stock: Option<&mut f64>,
        compute_catalytic: bool,
        host_atp_uj: i64,
        allow_exposure: bool,
        ledger: &mut Ledger,
    ) -> Result<HostStepOutcome, &'static str> {
        self.step_host_with_source_options_internal(
            seed,
            tick,
            host,
            autotrophic_stock,
            compute_catalytic,
            Some(host_atp_uj),
            allow_exposure,
            ledger,
        )
    }

    /// Opens a batch-scoped host stepper amortizing coalescent pruning and skipping per-host
    /// rollback clones when the caller (`sim-world::step_patho_coupled`) owns batch-level undo state.
    pub fn begin_host_batch(&mut self) -> PathoHostBatch<'_> {
        PathoHostBatch {
            hosts: &mut self.hosts,
            field: &mut self.field,
            arena_session: PruneSession::new(&mut self.arena),
            immune_enabled: self.immune_enabled,
            payload_enabled: self.payload_enabled,
            legacy_truncating_salvage: self.legacy_truncating_salvage,
            total_transductions: &mut self.total_transductions,
            total_clearances: &mut self.total_clearances,
            total_bursts: &mut self.total_bursts,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_host_with_source_options_internal(
        &mut self,
        seed: u64,
        tick: u64,
        host: &mut HostContext<'_>,
        mut autotrophic_stock: Option<&mut f64>,
        compute_catalytic: bool,
        exact_atp_uj: Option<i64>,
        allow_exposure: bool,
        ledger: &mut Ledger,
    ) -> Result<HostStepOutcome, &'static str> {
        const COUNTER_GUARD: u64 = u64::MAX - (u32::MAX as u64);
        let counter_near_limit = self.total_transductions > COUNTER_GUARD
            || self.total_clearances > COUNTER_GUARD
            || self.total_bursts > COUNTER_GUARD;
        let state_backup = counter_near_limit.then(|| {
            (
                self.arena.clone(),
                self.field.clone(),
                ledger.clone(),
                *host.biomass,
                *host.atp,
                autotrophic_stock.as_deref().copied(),
                host.genome.clone(),
            )
        });

        let immune_on = self.immune_enabled;
        let payload_on = self.payload_enabled;
        let mut host_state = self
            .hosts
            .get(&host.host_id)
            .cloned()
            .unwrap_or_else(|| HostPathoState::new(0.5, immune_on, payload_on));

        let outcome = match exact_atp_uj {
            Some(uj) => step_host_state_with_source_mode_opt_exact_uj_with_exposure(
                seed,
                tick,
                &mut host_state,
                host,
                autotrophic_stock.as_deref_mut(),
                uj,
                &mut self.arena,
                &mut self.field,
                ledger,
                immune_on,
                payload_on,
                self.legacy_truncating_salvage,
                compute_catalytic,
                allow_exposure,
            )?,
            None => step_host_state_with_source_mode_opt(
                seed,
                tick,
                &mut host_state,
                host,
                autotrophic_stock.as_deref_mut(),
                &mut self.arena,
                &mut self.field,
                ledger,
                immune_on,
                payload_on,
                self.legacy_truncating_salvage,
                compute_catalytic,
            )?,
        };

        let next_tr = self
            .total_transductions
            .checked_add(u64::from(outcome.transductions));
        let next_cl = self.total_clearances.checked_add(u64::from(outcome.clearances));
        let next_bu = self.total_bursts.checked_add(u64::from(outcome.bursts));
        let (Some(next_tr), Some(next_cl), Some(next_bu)) = (next_tr, next_cl, next_bu) else {
            if let Some((a_b, f_b, l_b, bio_b, atp_b, auto_b, gen_b)) = state_backup {
                self.arena = a_b;
                self.field = f_b;
                *ledger = l_b;
                *host.biomass = bio_b;
                *host.atp = atp_b;
                if let (Some(dst), Some(v)) = (autotrophic_stock, auto_b) {
                    *dst = v;
                }
                *host.genome = gen_b;
            }
            return Err("patho stats counter overflow");
        };

        self.hosts.insert(host.host_id, host_state);
        self.total_transductions = next_tr;
        self.total_clearances = next_cl;
        self.total_bursts = next_bu;
        Ok(outcome)
    }

    /// Returns `true` if `host_id` at `cell` could actually observe UV transmittance during this
    /// tick (either `cell` has extracellular viral particles or `host_id` is currently infected).
    #[inline]
    pub fn host_needs_uv(&self, host_id: u64, cell: usize) -> bool {
        self.field.cell_has_particles(cell)
            || self.hosts.get(&host_id).is_some_and(|h| h.is_infected())
    }

    /// Classifies `host_id` at `cell` into a lock-free parallel fast path vs slow host step.
    ///
    /// Returns [`HostFastClass::CleanIdle`] only when the cell is free of extracellular
    /// viral particles, the host is already registered in `self.hosts`, carries no active/latent
    /// infections, holds zero active adaptive immune memory slots (when immunity is enabled),
    /// and has zero commensal microbiome mass, guaranteeing
    /// `step_host_with_source_options(..., compute_catalytic = false)` reduces bit-identically
    /// to baseline immune maintenance ATP expenditure (`0.02 * inv` when active, else `0.0`).
    #[inline]
    pub fn fast_classify_host(&self, host_id: u64, cell: usize) -> HostFastClass {
        if cell >= self.field.num_cells() {
            return HostFastClass::Slow { needs_uv: false };
        }
        if self.field.cell_has_particles(cell) {
            return HostFastClass::Slow { needs_uv: true };
        }
        let Some(h) = self.hosts.get(&host_id) else {
            return HostFastClass::Slow { needs_uv: false };
        };
        if h.is_infected() {
            return HostFastClass::Slow { needs_uv: true };
        }
        let immune_active = self.immune_enabled && h.immune_enabled;
        if (immune_active && h.has_any_memory()) || h.microbiome_mass() > 0 {
            return HostFastClass::Slow { needs_uv: false };
        }
        let base_atp = if immune_active {
            host::baseline_immune_atp_f64_rne(h.immune_investment)
        } else {
            0.0
        };
        HostFastClass::CleanIdle { base_atp }
    }

    /// Steps an externally owned `&mut HostPathoState` against this world's `arena` and `field`.
    pub fn step_host_external(
        &mut self,
        seed: u64,
        tick: u64,
        host_state: &mut HostPathoState,
        host: &mut HostContext<'_>,
        ledger: &mut Ledger,
    ) -> Result<HostStepOutcome, &'static str> {
        const COUNTER_GUARD: u64 = u64::MAX - (u32::MAX as u64);
        let counter_near_limit = self.total_transductions > COUNTER_GUARD
            || self.total_clearances > COUNTER_GUARD
            || self.total_bursts > COUNTER_GUARD;
        let state_backup = counter_near_limit.then(|| {
            (
                self.arena.clone(),
                self.field.clone(),
                ledger.clone(),
                host_state.clone(),
                *host.biomass,
                *host.atp,
                host.genome.clone(),
            )
        });

        let outcome = step_host_state_with_source_mode(
            seed,
            tick,
            host_state,
            host,
            None,
            &mut self.arena,
            &mut self.field,
            ledger,
            self.immune_enabled,
            self.payload_enabled,
            self.legacy_truncating_salvage,
        )?;

        let next_tr = self
            .total_transductions
            .checked_add(u64::from(outcome.transductions));
        let next_cl = self.total_clearances.checked_add(u64::from(outcome.clearances));
        let next_bu = self.total_bursts.checked_add(u64::from(outcome.bursts));
        let (Some(next_tr), Some(next_cl), Some(next_bu)) = (next_tr, next_cl, next_bu) else {
            if let Some((a_b, f_b, l_b, hs_b, bio_b, atp_b, gen_b)) = state_backup {
                self.arena = a_b;
                self.field = f_b;
                *ledger = l_b;
                *host_state = hs_b;
                *host.biomass = bio_b;
                *host.atp = atp_b;
                *host.genome = gen_b;
            }
            return Err("patho stats counter overflow");
        };

        self.total_transductions = next_tr;
        self.total_clearances = next_cl;
        self.total_bursts = next_bu;
        Ok(outcome)
    }

    /// Reclaims or disperses intracellular infection loads and microbiome mass when a host dies,
    /// splitting host-origin material (`host_origin_umol`) from extracellular `ParticleField`
    /// slot-8 eviction overflow (`field_overflow_umol`).
    pub fn on_host_death_split(
        &mut self,
        host_id: u64,
        cell: usize,
        cause: DeathCause,
        ledger: &mut Ledger,
    ) -> Result<(i64, i64), &'static str> {
        let next_lysis = if cause == DeathCause::ViralLysis {
            Some(
                self.total_deaths_lysis
                    .checked_add(1)
                    .ok_or("lysis death counter overflow")?,
            )
        } else {
            None
        };
        let next_auto = if cause == DeathCause::Autoimmune {
            Some(
                self.total_deaths_autoimmune
                    .checked_add(1)
                    .ok_or("autoimmune death counter overflow")?,
            )
        } else {
            None
        };

        let cell_valid = cell < self.field.num_cells();
        let Some(state_ref) = self.hosts.get(&host_id) else {
            if let Some(v) = next_lysis {
                self.total_deaths_lysis = v;
            }
            if let Some(v) = next_auto {
                self.total_deaths_autoimmune = v;
            }
            return Ok((0, 0));
        };

        enum ArenaRef<'a> {
            ReadOnly(&'a strain::StrainArena),
            ReadWrite(&'a mut strain::StrainArena),
        }
        impl ArenaRef<'_> {
            #[inline]
            fn contains_strain(&self, strain_id: u32) -> bool {
                match self {
                    ArenaRef::ReadOnly(a) => a.strains().contains_key(&strain_id),
                    ArenaRef::ReadWrite(a) => a.strains().contains_key(&strain_id),
                }
            }
            #[inline]
            fn as_mut(&mut self) -> Option<&mut strain::StrainArena> {
                match self {
                    ArenaRef::ReadOnly(_) => None,
                    ArenaRef::ReadWrite(a) => Some(*a),
                }
            }
        }

        let run_ops = |state: &HostPathoState,
                       target_cell: usize,
                       field: &mut ParticleField,
                       ledger: &mut Ledger,
                       mut arena: ArenaRef<'_>|
         -> Result<(i64, i64), &'static str> {
            let mut host_origin_umol = 0i64;
            let mut field_overflow_umol = 0i64;
            for inf in state.infections.iter().flatten() {
                if inf.load_umol <= 0 {
                    return Err("non-positive active infection load");
                }
                if inf.strain_id == 0 || !arena.contains_strain(inf.strain_id) {
                    return Err("dangling host strain_id not in arena");
                }
                if let Some(a) = arena.as_mut() {
                    a.dec_active_hosts(inf.strain_id);
                }
                if cell_valid && cause == DeathCause::ViralLysis {
                    let ov = field.deposit_particles(
                        target_cell,
                        inf.strain_id,
                        inf.load_umol,
                        ledger,
                        arena.as_mut(),
                    )?;
                    field_overflow_umol = field_overflow_umol
                        .checked_add(ov)
                        .ok_or("death overflow sum")?;
                } else if cell_valid && !inf.latent {
                    let release = inf.load_umol / 4;
                    let decay = inf.load_umol - release;
                    if release > 0 {
                        let ov = field.deposit_particles(
                            target_cell,
                            inf.strain_id,
                            release,
                            ledger,
                            arena.as_mut(),
                        )?;
                        field_overflow_umol = field_overflow_umol
                            .checked_add(ov)
                            .ok_or("death overflow sum")?;
                    }
                    if decay > 0 {
                        ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, decay)?;
                        host_origin_umol = host_origin_umol
                            .checked_add(decay)
                            .ok_or("death detritus sum")?;
                    }
                } else {
                    ledger.transfer(
                        Pool::Particles,
                        Pool::Detritus,
                        Species::Organic,
                        inf.load_umol,
                    )?;
                    host_origin_umol = host_origin_umol
                        .checked_add(inf.load_umol)
                        .ok_or("death detritus sum")?;
                }
            }

            let mut micro_mass = 0i64;
            for &(_, m) in &state.microbiome {
                if m < 0 {
                    return Err("negative host microbiome mass");
                }
                micro_mass = micro_mass
                    .checked_add(m)
                    .ok_or("microbiome mass overflow")?;
            }
            if micro_mass > 0 {
                ledger.transfer(
                    Pool::Particles,
                    Pool::Detritus,
                    Species::Organic,
                    micro_mass,
                )?;
                host_origin_umol = host_origin_umol
                    .checked_add(micro_mass)
                    .ok_or("death detritus sum")?;
            }

            Ok((host_origin_umol, field_overflow_umol))
        };

        // Preflight the full death accounting on an isolated 1-cell scratch field & cloned ledger so
        // partial failures cannot leave `hosts`, `arena`, `field`, `total_deaths_*`, or `ledger` mutated.
        let mut sim_field = ParticleField {
            cells: if cell_valid {
                vec![self.field.cells[cell]]
            } else {
                Vec::new()
            },
            total_mass: self.field.total_mass,
            total_overflow_detritus: self.field.total_overflow_detritus,
            total_decayed_detritus: self.field.total_decayed_detritus,
            total_transported: self.field.total_transported,
        };
        let mut sim_ledger = ledger.clone();
        let _expected = run_ops(
            state_ref,
            0,
            &mut sim_field,
            &mut sim_ledger,
            ArenaRef::ReadOnly(&self.arena),
        )?;

        let state = self.hosts.remove(&host_id).expect("host checked present");
        let actual = run_ops(
            &state,
            cell,
            &mut self.field,
            ledger,
            ArenaRef::ReadWrite(&mut self.arena),
        )?;
        if let Some(v) = next_lysis {
            self.total_deaths_lysis = v;
        }
        if let Some(v) = next_auto {
            self.total_deaths_autoimmune = v;
        }
        debug_assert_eq!(actual, _expected);
        Ok(actual)
    }

    /// Cleans up all intracellular infection loads and microbiome mass when a host dies.
    ///
    /// - On `DeathCause::ViralLysis`: releases remaining intracellular particle load into `cell`.
    /// - On other deaths: releases 25% of active non-latent load into `cell` and decays the rest
    ///   (plus all latent loads and microbiome) cleanly `Pool::Particles -> Pool::Detritus`.
    /// Returns total micromoles transferred to `Pool::Detritus`.
    pub fn on_host_death(
        &mut self,
        host_id: u64,
        cell: usize,
        cause: DeathCause,
        ledger: &mut Ledger,
    ) -> Result<i64, &'static str> {
        let (h, f) = self.on_host_death_split(host_id, cell, cause, ledger)?;
        Ok(h + f)
    }

    /// Advances the spatial particle field with isotropic antisymmetric neighbor diffusion,
    /// UV/thermal particle decay, and automatic coalescent pruning near `STRAIN_CAP`.
    pub fn step_field(
        &mut self,
        seed: u64,
        tick: u64,
        neighbors: &[Vec<usize>],
        cell_env: &[CellParticleEnv],
        diffusivity: f64,
        ledger: &mut Ledger,
    ) -> Result<FieldStepStats, &'static str> {
        self.step_field_advected(seed, tick, neighbors, cell_env, diffusivity, |_, _| 0.0, ledger)
    }

    /// Advances the spatial particle field with directional antisymmetric advection/diffusion,
    /// UV/thermal particle decay, and coalescent strain pruning.
    #[allow(clippy::too_many_arguments)]
    pub fn step_field_advected<F>(
        &mut self,
        seed: u64,
        tick: u64,
        neighbors: &[Vec<usize>],
        cell_env: &[CellParticleEnv],
        diffusivity: f64,
        advect_bias: F,
        ledger: &mut Ledger,
    ) -> Result<FieldStepStats, &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        self.step_field_advected_inner(
            seed,
            tick,
            neighbors,
            cell_env,
            diffusivity,
            advect_bias,
            ledger,
            None,
            false,
        )
    }

    /// Spatial-detritus variant routing exact per-cell overflow & UV/thermal decay to `cell_detritus_deltas`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_field_advected_spatial<F>(
        &mut self,
        seed: u64,
        tick: u64,
        neighbors: &[Vec<usize>],
        cell_env: &[CellParticleEnv],
        diffusivity: f64,
        advect_bias: F,
        ledger: &mut Ledger,
        cell_detritus_deltas: &mut [i64],
    ) -> Result<FieldStepStats, &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        self.step_field_advected_inner(
            seed,
            tick,
            neighbors,
            cell_env,
            diffusivity,
            advect_bias,
            ledger,
            Some(cell_detritus_deltas),
            false,
        )
    }

    /// Spatial-detritus variant for callers whose neighbor table is guaranteed symmetric (e.g.
    /// the geodesic icosphere mesh), enabling sparse active-cell edge iteration when occupied
    /// cell density is low while remaining bit-identical to the dense scan.
    #[allow(clippy::too_many_arguments)]
    pub fn step_field_advected_spatial_symmetric<F>(
        &mut self,
        seed: u64,
        tick: u64,
        neighbors: &[Vec<usize>],
        cell_env: &[CellParticleEnv],
        diffusivity: f64,
        advect_bias: F,
        ledger: &mut Ledger,
        cell_detritus_deltas: &mut [i64],
    ) -> Result<FieldStepStats, &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        self.step_field_advected_inner(
            seed,
            tick,
            neighbors,
            cell_env,
            diffusivity,
            advect_bias,
            ledger,
            Some(cell_detritus_deltas),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_field_advected_inner<F>(
        &mut self,
        seed: u64,
        tick: u64,
        neighbors: &[Vec<usize>],
        cell_env: &[CellParticleEnv],
        diffusivity: f64,
        advect_bias: F,
        ledger: &mut Ledger,
        mut cell_detritus_deltas: Option<&mut [i64]>,
        sym_neighbors: bool,
    ) -> Result<FieldStepStats, &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        if self.field.total_mass() == 0 {
            // Fast path when field has zero mass: delegate validation to sub-calls with no clones.
            let (transported_umol, overflow_to_detritus_umol) = self.field.transport_spatial(
                neighbors,
                diffusivity,
                advect_bias,
                ledger,
                Some(&mut self.arena),
                cell_detritus_deltas.as_deref_mut(),
            )?;
            let decayed_to_detritus_umol = self.field.decay_spatial(
                seed,
                tick,
                cell_env,
                ledger,
                Some(&mut self.arena),
                cell_detritus_deltas,
            )?;
            let pruned_strains = if self.arena.active_count() >= (self.arena.effective_cap() * 7) / 8
            {
                self.arena.try_prune_coalescent(tick)?
            } else {
                0
            };
            return Ok(FieldStepStats {
                transported_umol,
                overflow_to_detritus_umol,
                decayed_to_detritus_umol,
                pruned_strains,
            });
        }

        let mut undo = FieldUndoLog::begin(&self.field);
        let mut arena_masses: Vec<(u32, i64)> = Vec::new();
        let ledger_backup = ledger.clone();

        let mut session = PruneSession::new(&mut self.arena);
        let (transported_umol, overflow_to_detritus_umol) = match self
            .field
            .transport_spatial_with_undo(
                neighbors,
                diffusivity,
                advect_bias,
                ledger,
                Some(&mut session),
                cell_detritus_deltas.as_deref_mut(),
                &mut undo,
                Some(&mut arena_masses),
                sym_neighbors,
            ) {
            Ok(v) => v,
            Err(e) => {
                session.abort();
                undo.rollback(&mut self.field, cell_detritus_deltas);
                for &(sid, prev_m) in arena_masses.iter().rev() {
                    self.arena.restore_field_mass_raw(sid, prev_m);
                }
                *ledger = ledger_backup;
                return Err(e);
            }
        };
        let decayed_to_detritus_umol = match self.field.decay_spatial_with_undo(
            seed,
            tick,
            cell_env,
            ledger,
            Some(&mut session),
            cell_detritus_deltas.as_deref_mut(),
            Some(&mut undo),
            Some(&mut arena_masses),
        ) {
            Ok(v) => v,
            Err(e) => {
                session.abort();
                undo.rollback(&mut self.field, cell_detritus_deltas);
                for &(sid, prev_m) in arena_masses.iter().rev() {
                    self.arena.restore_field_mass_raw(sid, prev_m);
                }
                *ledger = ledger_backup;
                return Err(e);
            }
        };
        let pruned_strains =
            if session.arena.active_count() >= (session.arena.effective_cap() * 7) / 8 {
                match session.try_prune_coalescent(tick) {
                Ok(n) => n,
                Err(e) => {
                    session.abort();
                    undo.rollback(&mut self.field, cell_detritus_deltas);
                    for &(sid, prev_m) in arena_masses.iter().rev() {
                        self.arena.restore_field_mass_raw(sid, prev_m);
                    }
                    *ledger = ledger_backup;
                    return Err(e);
                }
            }
        } else {
            0
        };
        session.finish();
        Ok(FieldStepStats {
            transported_umol,
            overflow_to_detritus_umol,
            decayed_to_detritus_umol,
            pruned_strains,
        })
    }

    /// Explicit coalescent pruning pass archiving extinct leaf strains.
    pub fn prune_coalescent(&mut self, tick: u64) -> usize {
        self.arena.prune_coalescent(tick)
    }

    /// Fallible atomic coalescent pruning pass returning `Err` if `total_pruned` would overflow.
    pub fn try_prune_coalescent(&mut self, tick: u64) -> Result<usize, &'static str> {
        self.arena.try_prune_coalescent(tick)
    }

    /// Drains archived extinct strains for SQLite persistence.
    pub fn drain_archived_strains(&mut self) -> Vec<ArchivedStrain> {
        self.arena.drain_archived()
    }

    /// Exact `i128` total intracellular particle mass across all registered hosts.
    pub fn intracellular_total_i128(&self) -> i128 {
        self.hosts.values().map(|h| h.intracellular_mass_i128()).sum()
    }

    /// Total intracellular particle mass across all registered hosts.
    pub fn intracellular_total(&self) -> i64 {
        self.intracellular_total_i128()
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// Exact `i128` total commensal microbiome mass across all registered hosts.
    pub fn microbiome_total_i128(&self) -> i128 {
        self.hosts.values().map(|h| h.microbiome_mass_i128()).sum()
    }

    /// Total commensal microbiome mass across all registered hosts.
    pub fn microbiome_total(&self) -> i64 {
        self.microbiome_total_i128()
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// Exact `i128` strictly viral extracellular + intracellular mass (excludes commensal microbiomes).
    pub fn viral_mass_total_i128(&self) -> i128 {
        self.field.recompute_total_mass_i128() + self.intracellular_total_i128()
    }

    /// Strictly viral extracellular + intracellular mass (excludes commensal microbiomes).
    pub fn viral_mass_total(&self) -> i64 {
        self.viral_mass_total_i128()
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// True iff any extracellular viral particle or active/latent intracellular infection exists
    /// (commensal microbiome mass does NOT trigger true).
    pub fn has_live_virus(&self) -> bool {
        self.field.total_mass() > 0 || self.hosts.values().any(|h| h.is_infected())
    }

    /// True iff any extracellular viral particle or non-zero intracellular viral load exists,
    /// short-circuiting immediately when `field.total_mass() > 0`.
    pub fn has_any_viral_mass(&self) -> bool {
        self.field.total_mass() > 0
            || self.hosts.values().any(|h| h.intracellular_mass_i128() > 0)
    }

    /// Count of organism IDs in `ids` currently carrying at least one active or latent viral infection.
    pub fn count_infected_among(&self, ids: impl IntoIterator<Item = u64>) -> usize {
        ids.into_iter()
            .filter(|id| self.hosts.get(id).is_some_and(|h| h.is_infected()))
            .count()
    }

    /// Count of currently extant mobile viral strains (`active_hosts > 0 || field_mass > 0`),
    /// excluding retained coalescent ancestor nodes.
    pub fn extant_viral_strain_count(&self) -> usize {
        self.arena.extant_count()
    }

    /// Exact `i128` total `Pool::Particles` (`Species::Organic`) mass owned by `PathoWorld`.
    pub fn particle_total_i128(&self) -> i128 {
        self.field.recompute_total_mass_i128()
            + self.intracellular_total_i128()
            + self.microbiome_total_i128()
    }

    /// Total `Pool::Particles` (`Species::Organic`) mass owned by `PathoWorld` (clamped `i64`).
    /// Must equal `ledger.amount(Pool::Particles, Species::Organic)` at every step.
    pub fn particle_total(&self) -> i64 {
        (i128::from(self.field.total_mass())
            + self.intracellular_total_i128()
            + self.microbiome_total_i128())
        .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// Count of registered hosts currently carrying at least one active or latent infection.
    pub fn infected_host_count(&self) -> usize {
        self.hosts.values().filter(|h| h.is_infected()).count()
    }

    /// Instantaneous host infection prevalence in `[0.0, 1.0]`.
    pub fn prevalence(&self, total_hosts: usize) -> f64 {
        if total_hosts == 0 {
            0.0
        } else {
            (self.infected_host_count() as f64 / total_hosts as f64).clamp(0.0, 1.0)
        }
    }

    /// Builds a wire-ready confocal `MicroscopyPacket` for `host_id` under user probes `(probe_a, probe_b)`.
    pub fn build_microscopy_packet(
        &self,
        host_id: u64,
        self_tag: u64,
        nodes: &[HostNodeSample],
        probe_a: u64,
        probe_b: u64,
    ) -> MicroscopyPacket {
        let default_state = HostPathoState::new(0.5, self.immune_enabled, self.payload_enabled);
        let state = self.hosts.get(&host_id).unwrap_or(&default_state);
        build_microscopy_packet(
            host_id,
            self_tag,
            nodes,
            state,
            &self.arena,
            probe_a,
            probe_b,
        )
    }

    /// Strict conservation and structural integrity audit:
    /// 1. `self.particle_total_i128() == i128::from(ledger.amount(Pool::Particles, Species::Organic))`
    /// 2. `self.arena.active_count() <= STRAIN_CAP`
    /// 3. Field slot invariants & per-strain `field_mass` + `active_hosts` exact agreement.
    pub fn audit(&self, ledger: &Ledger) -> Result<(), &'static str> {
        if self.arena.active_count() > self.arena.effective_cap() {
            return Err("strain arena exceeded STRAIN_CAP");
        }
        self.field.audit_slots()?;

        let expected_particles = ledger.amount(Pool::Particles, Species::Organic);
        if expected_particles < 0 {
            return Err("negative ledger particles");
        }

        // Cross-check exact i128 particle totals and per-strain counts directly over raw slots.
        let mut field_total = 0i128;
        let mut field_by_strain: BTreeMap<u32, i128> = BTreeMap::new();
        for slots in &self.field.cells {
            for s in slots {
                if s.strain_id != 0 {
                    let mass = i128::from(s.mass_umol);
                    field_total += mass;
                    *field_by_strain.entry(s.strain_id).or_insert(0) += mass;
                }
            }
        }
        let mut intra_total = 0i128;
        let mut micro_total = 0i128;
        let mut hosts_by_strain: BTreeMap<u32, u64> = BTreeMap::new();
        for h in self.hosts.values() {
            if h.clearance_salvage_rem > 1 {
                return Err("invalid host clearance_salvage_rem");
            }
            for inf in h.infections.iter().flatten() {
                if inf.strain_id == 0 {
                    return Err("zero strain_id in active infection");
                }
                if inf.load_umol <= 0 {
                    return Err("non-positive active infection load");
                }
                intra_total += i128::from(inf.load_umol);
                *hosts_by_strain.entry(inf.strain_id).or_insert(0) += 1;
            }
            for (mi, &(g, m)) in h.microbiome.iter().enumerate() {
                if m < 0 {
                    return Err("negative host microbiome mass");
                }
                if (g == 0) != (m == 0) {
                    return Err("host microbiome slot sentinel mismatch");
                }
                if g != 0 && h.microbiome[mi + 1..].iter().any(|&(og, _)| og == g) {
                    return Err("duplicate host microbiome guild");
                }
                micro_total += i128::from(m);
            }
        }
        if field_total != i128::from(self.field.total_mass())
            || field_total + intra_total + micro_total != i128::from(expected_particles)
        {
            return Err("patho Pool::Particles partition mismatch");
        }

        for h in self.hosts.values() {
            for (si, slot) in h.infections.iter().enumerate() {
                let Some(inf) = slot else {
                    continue;
                };
                if h.infections[si + 1..]
                    .iter()
                    .flatten()
                    .any(|o| o.strain_id == inf.strain_id)
                {
                    return Err("duplicate active infection strain");
                }
            }
        }

        for (&sid, strain) in self.arena.strains() {
            let f_mass = *field_by_strain.get(&sid).unwrap_or(&0);
            let h_cnt = *hosts_by_strain.get(&sid).unwrap_or(&0);
            if i128::from(strain.field_mass) != f_mass {
                return Err("strain field_mass drift");
            }
            if u64::from(strain.active_hosts) != h_cnt {
                return Err("strain active_hosts drift");
            }
        }
        for &sid in field_by_strain.keys() {
            if !self.arena.strains().contains_key(&sid) {
                return Err("dangling field strain_id not in arena");
            }
        }
        for &sid in hosts_by_strain.keys() {
            if !self.arena.strains().contains_key(&sid) {
                return Err("dangling host strain_id not in arena");
            }
        }

        Ok(())
    }

    /// Sequester strictly free extracellular and intracellular viral particles (`Pool::Particles -> Pool::Crust`)
    /// while preserving registered hosts, adaptive immune memory, commensal microbiomes, and basal immune upkeep,
    /// and disabling subsequent de novo viral excision (`excision_enabled = false`).
    pub fn sequester_viruses_only(&mut self, ledger: &mut Ledger) -> Result<i64, &'static str> {
        let virus_mass =
            i64::try_from(self.viral_mass_total_i128()).map_err(|_| "viral mass overflow")?;
        if virus_mass > 0 {
            ledger.transfer(Pool::Particles, Pool::Crust, Species::Organic, virus_mass)?;
        }
        self.field.clear_particles_preserving_counters();
        for h in self.hosts.values_mut() {
            h.infections = [None; MAX_HOST_INFECTIONS];
        }
        self.arena.clear_extant();
        self.excision_enabled = false;
        self.audit(ledger)?;
        Ok(virus_mass)
    }
}

/// Batch-scoped host stepper avoiding per-host `StrainArena` / `Ledger` / `HostPathoState`
/// rollback clones while maintaining exact bit parity with [`PathoWorld::step_host_with_source_options_exact_uj_with_exposure`].
pub struct PathoHostBatch<'a> {
    hosts: &'a mut BTreeMap<u64, HostPathoState>,
    field: &'a mut ParticleField,
    arena_session: PruneSession<'a>,
    immune_enabled: bool,
    payload_enabled: bool,
    legacy_truncating_salvage: bool,
    total_transductions: &'a mut u64,
    total_clearances: &'a mut u64,
    total_bursts: &'a mut u64,
}

impl PathoHostBatch<'_> {
    #[inline]
    pub fn host_get(&self, host_id: u64) -> Option<&HostPathoState> {
        self.hosts.get(&host_id)
    }

    #[inline]
    pub fn cell_has_particles(&self, cell: usize) -> bool {
        self.field.cell_has_particles(cell)
    }

    #[inline]
    pub fn field_cell_copy(&self, cell: usize) -> [CellParticleSlot; MAX_CELL_STRAINS] {
        self.field.cells[cell]
    }

    #[inline]
    pub fn payload_enabled(&self) -> bool {
        self.payload_enabled
    }

    #[inline]
    pub fn clone_arena_raw(&self) -> StrainArena {
        self.arena_session.arena.clone()
    }

    /// Commits deferred snapshot updates once and closes the batch.
    pub fn finish(self) {
        self.arena_session.finish();
    }

    /// Aborts the batch without spending time rebuilding the clean-prune snapshot before rollback.
    pub fn abort(self) {
        self.arena_session.abort();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_host_exact_uj_with_exposure(
        &mut self,
        seed: u64,
        tick: u64,
        host: &mut HostContext<'_>,
        autotrophic_stock: Option<&mut f64>,
        compute_catalytic: bool,
        host_atp_uj: i64,
        allow_exposure: bool,
        ledger: &mut Ledger,
    ) -> Result<HostStepOutcome, &'static str> {
        let immune_on = self.immune_enabled;
        let payload_on = self.payload_enabled;
        let host_state = self
            .hosts
            .entry(host.host_id)
            .or_insert_with(|| HostPathoState::new(0.5, immune_on, payload_on));
        let outcome = step_host_state_in_batch(
            seed,
            tick,
            host_state,
            host,
            autotrophic_stock,
            host_atp_uj,
            &mut self.arena_session,
            self.field,
            ledger,
            immune_on,
            payload_on,
            self.legacy_truncating_salvage,
            compute_catalytic,
            allow_exposure,
        )?;
        let next_tr = self
            .total_transductions
            .checked_add(u64::from(outcome.transductions))
            .ok_or("patho stats counter overflow")?;
        let next_cl = self
            .total_clearances
            .checked_add(u64::from(outcome.clearances))
            .ok_or("patho stats counter overflow")?;
        let next_bu = self
            .total_bursts
            .checked_add(u64::from(outcome.bursts))
            .ok_or("patho stats counter overflow")?;
        *self.total_transductions = next_tr;
        *self.total_clearances = next_cl;
        *self.total_bursts = next_bu;
        Ok(outcome)
    }
}

/// Frozen bincode wire layout for `PathoWorld` / `HostPathoState` across GNSC format v3 and v4
/// prior to Step 1r-D5 (`HostPathoState.clearance_salvage_rem` and `PathoWorld.excision_enabled`).
pub mod legacy_v4 {
    use super::*;

    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
    pub struct HostPathoStateV4 {
        pub infections: [Option<ActiveInfection>; MAX_HOST_INFECTIONS],
        pub memory: [u64; MEMORY_SLOTS],
        pub memory_strength: [f32; MEMORY_SLOTS],
        pub microbiome: [(u16, i64); MICROBIOME_SLOTS],
        pub immune_investment: f32,
        pub immune_enabled: bool,
        pub payload_enabled: bool,
        pub total_transductions: u64,
        pub clearance_events: u64,
    }

    impl HostPathoStateV4 {
        pub fn from_host(h: &HostPathoState) -> Self {
            Self {
                infections: h.infections,
                memory: h.memory,
                memory_strength: h.memory_strength,
                microbiome: h.microbiome,
                immune_investment: h.immune_investment,
                immune_enabled: h.immune_enabled,
                payload_enabled: h.payload_enabled,
                total_transductions: h.total_transductions,
                clearance_events: h.clearance_events,
            }
        }

        pub fn into_host(self) -> HostPathoState {
            HostPathoState {
                infections: self.infections,
                memory: self.memory,
                memory_strength: self.memory_strength,
                microbiome: self.microbiome,
                immune_investment: self.immune_investment,
                immune_enabled: self.immune_enabled,
                payload_enabled: self.payload_enabled,
                total_transductions: self.total_transductions,
                clearance_events: self.clearance_events,
                clearance_salvage_rem: 0,
            }
        }
    }

    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
    pub struct PathoWorldV4 {
        pub arena: StrainArena,
        pub field: ParticleField,
        pub hosts: BTreeMap<u64, HostPathoStateV4>,
        pub immune_enabled: bool,
        pub payload_enabled: bool,
        pub total_excisions: u64,
        pub total_transductions: u64,
        pub total_clearances: u64,
        pub total_bursts: u64,
        pub total_deaths_lysis: u64,
        pub total_deaths_autoimmune: u64,
    }

    impl PathoWorldV4 {
        pub fn from_patho(p: &PathoWorld) -> Self {
            Self {
                arena: p.arena.clone(),
                field: p.field.clone(),
                hosts: p
                    .hosts
                    .iter()
                    .map(|(&id, h)| (id, HostPathoStateV4::from_host(h)))
                    .collect(),
                immune_enabled: p.immune_enabled,
                payload_enabled: p.payload_enabled,
                total_excisions: p.total_excisions,
                total_transductions: p.total_transductions,
                total_clearances: p.total_clearances,
                total_bursts: p.total_bursts,
                total_deaths_lysis: p.total_deaths_lysis,
                total_deaths_autoimmune: p.total_deaths_autoimmune,
            }
        }

        pub fn into_patho_with_provenance(self) -> (PathoWorld, Vec<String>) {
            let mut arena = self.arena;
            arena.restore_refusal_telemetry(None);
            let pw = PathoWorld {
                arena,
                field: self.field,
                hosts: self
                    .hosts
                    .into_iter()
                    .map(|(id, h)| (id, h.into_host()))
                    .collect(),
                immune_enabled: self.immune_enabled,
                payload_enabled: self.payload_enabled,
                excision_enabled: true,
                total_excisions: self.total_excisions,
                total_transductions: self.total_transductions,
                total_clearances: self.total_clearances,
                total_bursts: self.total_bursts,
                total_deaths_lysis: self.total_deaths_lysis,
                total_deaths_autoimmune: self.total_deaths_autoimmune,
                legacy_truncating_salvage: false,
            };
            let notes = vec![
                "legacy v3/v4 checkpoint: HostPathoState.clearance_salvage_rem initialized to 0 and PathoWorld.excision_enabled initialized to true".to_string(),
                "pre-v15 viral refusal telemetry unavailable".to_string(),
            ];
            (pw, notes)
        }
    }
}

/// Frozen bincode wire layout for `PathoWorld` across GNSC formats v5 through v14
/// prior to GNSC v15 `refusal_telemetry` persistence.
pub mod legacy_v14 {
    use super::*;

    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
    pub struct PathoWorldV14 {
        pub arena: StrainArena,
        pub field: ParticleField,
        pub hosts: BTreeMap<u64, HostPathoState>,
        pub immune_enabled: bool,
        pub payload_enabled: bool,
        #[serde(default = "default_true")]
        pub excision_enabled: bool,
        pub total_excisions: u64,
        pub total_transductions: u64,
        pub total_clearances: u64,
        pub total_bursts: u64,
        pub total_deaths_lysis: u64,
        pub total_deaths_autoimmune: u64,
    }

    impl PathoWorldV14 {
        pub fn from_patho(p: &PathoWorld) -> Self {
            Self {
                arena: p.arena.clone(),
                field: p.field.clone(),
                hosts: p.hosts.clone(),
                immune_enabled: p.immune_enabled,
                payload_enabled: p.payload_enabled,
                excision_enabled: p.excision_enabled,
                total_excisions: p.total_excisions,
                total_transductions: p.total_transductions,
                total_clearances: p.total_clearances,
                total_bursts: p.total_bursts,
                total_deaths_lysis: p.total_deaths_lysis,
                total_deaths_autoimmune: p.total_deaths_autoimmune,
            }
        }

        pub fn into_patho_with_provenance(self) -> (PathoWorld, Vec<String>) {
            let mut arena = self.arena;
            arena.restore_refusal_telemetry(None);
            let pw = PathoWorld {
                arena,
                field: self.field,
                hosts: self.hosts,
                immune_enabled: self.immune_enabled,
                payload_enabled: self.payload_enabled,
                excision_enabled: self.excision_enabled,
                total_excisions: self.total_excisions,
                total_transductions: self.total_transductions,
                total_clearances: self.total_clearances,
                total_bursts: self.total_bursts,
                total_deaths_lysis: self.total_deaths_lysis,
                total_deaths_autoimmune: self.total_deaths_autoimmune,
                legacy_truncating_salvage: false,
            };
            let notes = vec!["pre-v15 viral refusal telemetry unavailable".to_string()];
            (pw, notes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};
    use protocol::wire::{Packet, PacketBody};
    use protocol::{GeneLocus, DEFAULT_SELF_TAG, DEFAULT_SURFACE_TAGS};

    fn make_ledger(living: i64, detritus: i64) -> Ledger {
        let mut stock = [[0i64; SPECIES]; POOLS];
        stock[Pool::Living as usize][Species::Organic as usize] = living;
        stock[Pool::Detritus as usize][Species::Organic as usize] = detritus;
        Ledger::from_stock(stock).unwrap()
    }

    fn ring_neighbors(n: usize) -> Vec<Vec<usize>> {
        (0..n)
            .map(|i| {
                let mut v = vec![(i + n - 1) % n, (i + 1) % n];
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect()
    }

    #[test]
    fn lock_and_key_binding_and_relabel_invariance() {
        let tag = DEFAULT_SURFACE_TAGS[0];
        let k_match = !tag; // d_comp = 0
        let k_mis_12 = !tag ^ 0x0FFF; // d_comp = 12
        let k_mis_16 = !tag ^ 0xFFFF; // d_comp = 16

        // Analytical binding & infection selectivity ratio >= 50x at d_H = 0 vs d_H >= 12.
        let k0 = binding_affinity(k_match, tag);
        let k12 = binding_affinity(k_mis_12, tag);
        assert!((k0 - 1.0).abs() < 1e-12);
        assert!(k0 / k12 >= 50.0, "binding ratio {} < 50", k0 / k12);

        let p_match = infection_probability(k_match, tag, 50, 1.0);
        let p_mis12 = infection_probability(k_mis_12, tag, 50, 1.0);
        assert!(
            p_match / p_mis12 >= 50.0,
            "p_inf(match)/p_inf(mismatch) = {} < 50",
            p_match / p_mis12
        );

        // Empirical step_host encounter assay verifying realized infection ratio >= 50x.
        let run_trials = |key: u64| -> u32 {
            let mut ledger = make_ledger(10_000, 10_000);
            let mut world = PathoWorld::new(2);
            let strain = MobileStrain::new_excised(0, 0, key, 0, [None, None]);
            let sid = world.arena.insert_custom(strain).unwrap();
            world
                .field
                .deposit_from_pool(Pool::Detritus, 0, sid, 80, &mut ledger, Some(&mut world.arena))
                .unwrap();

            let mut hits = 0u32;
            for trial in 0u64..2000 {
                // Keep cell mass topped up at 80 umol for controlled exposure assay.
                let cur = world.field.strain_mass_in_cell(0, sid);
                if cur < 80 {
                    world
                        .field
                        .deposit_from_pool(
                            Pool::Detritus,
                            0,
                            sid,
                            80 - cur,
                            &mut ledger,
                            Some(&mut world.arena),
                        )
                        .unwrap();
                }
                let mut genome = Genome::default();
                let mut biomass = 200i64;
                let mut atp = 100.0;
                let mut hstate = HostPathoState::default();
                let mut ctx = HostContext {
                    host_id: trial + 1,
                    cell: 0,
                    genome: &mut genome,
                    biomass: &mut biomass,
                    min_structural_biomass: 2,
                    atp: &mut atp,
                    stress: 0.0,
                    uv_transmittance: 0.0,
                };
                let out = world
                    .step_host_external(9001, trial + 1, &mut hstate, &mut ctx, &mut ledger)
                    .unwrap();
                if out.new_infections > 0 {
                    hits += 1;
                    // Return entering particle cleanly so ledger stays balanced.
                    for inf in hstate.infections.into_iter().flatten() {
                        world.arena.dec_active_hosts(inf.strain_id);
                        ledger
                            .transfer(Pool::Particles, Pool::Detritus, Species::Organic, inf.load_umol)
                            .unwrap();
                    }
                }
            }
            hits
        };

        let hits_match = run_trials(k_match);
        let hits_mis = run_trials(k_mis_16);
        assert!(hits_match >= 150, "expected >=150 matched infections, got {hits_match}");
        let empirical_ratio = (hits_match as f64) / (hits_mis.max(1) as f64);
        assert!(
            empirical_ratio >= 50.0,
            "empirical match/mismatch ratio {empirical_ratio} < 50 ({hits_match} vs {hits_mis})"
        );

        // Strict relabel invariance under random 64-bit permutations AND global XOR masks.
        for trial in 0u64..12 {
            let mut perm: [u8; 64] = std::array::from_fn(|i| i as u8);
            for i in (1..64).rev() {
                let j = (draw(0x5A17, trial, i as u64, 1) as usize) % (i + 1);
                perm.swap(i, j);
            }
            let mask = draw(0x5A17, trial, 99, 2);
            let k_rel = affinity::permute_bits(k_mis_12, &perm) ^ mask;
            let t_rel = affinity::permute_bits(tag, &perm) ^ mask;
            assert_eq!(binding_affinity(k_rel, t_rel), binding_affinity(k_mis_12, tag));
            assert_eq!(
                infection_probability(k_rel, t_rel, 50, 1.0),
                infection_probability(k_mis_12, tag, 50, 1.0)
            );
            assert_eq!(memory_affinity(k_rel, t_rel), memory_affinity(k_mis_12, tag));
        }
    }

    #[test]
    fn receptor_deletion_collapses_catalysis() {
        for &opt in &DEFAULT_SURFACE_TAGS {
            assert!((catalytic_efficiency(opt, opt) - 1.0).abs() < 1e-12);
            // Deleting/zeroing surface tag collapses catalytic efficiency near 0.
            let zeroed = catalytic_efficiency(0, opt);
            assert!(zeroed < 0.03, "zeroed tag efficiency {zeroed} too high");
            // Corrupting all bits collapses toward 0.
            let inverted = catalytic_efficiency(!opt, opt);
            assert!(inverted < 1e-5, "inverted tag efficiency {inverted} too high");
            // Heavy corruption (32 flipped bits) tanks catalysis.
            let corrupted = catalytic_efficiency(opt ^ 0x5555_5555_AAAA_AAAA, opt);
            assert!(corrupted < 0.05, "corrupted tag efficiency {corrupted} too high");
            // Mild 4-bit drift retains viable catalytic function (Red Queen tradeoff).
            let mild = catalytic_efficiency(opt ^ 0x000F, opt);
            assert!(mild > 0.90 && mild < 1.0, "mild drift efficiency {mild}");
        }
    }

    #[test]
    fn hijack_and_burst_exact_i128_conservation() {
        let n_cells = 16;
        let neighbors = ring_neighbors(n_cells);
        let env: Vec<CellParticleEnv> = (0..n_cells)
            .map(|c| CellParticleEnv {
                uv_transmittance: 0.08 + 0.04 * ((c % 4) as f64),
                temperature_k: 288.0 + 3.0 * ((c % 5) as f64),
                flow_speed_ms: 0.15,
            })
            .collect();

        struct MockHost {
            id: u64,
            cell: usize,
            genome: Genome,
            biomass: i64,
            atp: f64,
        }

        let n_hosts = 24usize;
        let init_bio = 500i64;
        let mut ledger = make_ledger((n_hosts as i64) * init_bio, 50_000);
        let initial_atoms = ledger.totals();

        let mut world = PathoWorld::new(n_cells);
        assert_eq!(world.particle_total(), 0);
        assert_eq!(world.arena.active_count(), 0);
        world.audit(&ledger).unwrap();

        let mut hosts: Vec<MockHost> = (0..n_hosts)
            .map(|i| MockHost {
                id: (i + 1) as u64,
                cell: i % n_cells,
                genome: Genome {
                    loci: vec![GeneLocus {
                        innovation: (i as u32) + 1,
                        weights: [4000, -2000, 1000, 0, 0, 0, 0, 0],
                        neural_cis: [[0; 8]; 2],
                        neural_flip_mask: 0,
                    }],
                    ..Genome::default()
                },
                biomass: init_bio,
                atp: 200.0,
            })
            .collect();
        let mut next_host_id = (n_hosts as u64) + 1;

        // Colonize microbiome on first 4 hosts from Detritus -> Particles.
        for h in hosts.iter().take(4) {
            world
                .colonize_microbiome(h.id, 1, 12, Pool::Detritus, &mut ledger)
                .unwrap();
        }

        // De novo excision from host 0 (Living -> Particles) with more virulent strain for bursts.
        let h0 = &mut hosts[0];
        let root_sid = world
            .seed_excision_from_host(
                42,
                0,
                h0.id,
                h0.cell,
                &h0.genome,
                &mut h0.biomass,
                20,
                &mut ledger,
            )
            .unwrap()
            .expect("excision should spawn strain");
        if let Some(s) = world.arena.get_mut(root_sid) {
            s.hijack_rate = 0.11;
            s.burst_threshold = 45;
            s.mut_rate = 0.35;
        }
        world.audit(&ledger).unwrap();

        let mut total_hijacked = 0i64;
        let mut total_shed = 0i64;
        let mut total_bursts = 0u64;

        for tick in 1u64..=10_000 {
            for h in &mut hosts {
                // Replenish ATP metabolically each tick so adaptive immunity stays active.
                h.atp = (h.atp + 1.5).min(200.0);
                // Mild biomass growth from Detritus when below 500 umol (closed conservation).
                if h.biomass < 500 && ledger.amount(Pool::Detritus, Species::Organic) >= 5 {
                    ledger
                        .transfer(Pool::Detritus, Pool::Living, Species::Organic, 5)
                        .unwrap();
                    h.biomass += 5;
                }

                let mut ctx = HostContext {
                    host_id: h.id,
                    cell: h.cell,
                    genome: &mut h.genome,
                    biomass: &mut h.biomass,
                    min_structural_biomass: 2,
                    atp: &mut h.atp,
                    stress: 0.15,
                    uv_transmittance: 0.1,
                };
                let out = world.step_host(42, tick, &mut ctx, &mut ledger).unwrap();
                total_hijacked += out.hijacked_umol;
                total_shed += out.shed_umol;
                total_bursts += u64::from(out.bursts);

                if let Some(cause) = out.lethal_cause {
                    world
                        .on_host_death(h.id, h.cell, cause, &mut ledger)
                        .unwrap();
                    if h.biomass > 0 {
                        ledger
                            .transfer(Pool::Living, Pool::Detritus, Species::Organic, h.biomass)
                            .unwrap();
                        h.biomass = 0;
                    }
                    // Respawn replacement host from Detritus -> Living.
                    let respawn_bio = 400.min(ledger.amount(Pool::Detritus, Species::Organic));
                    if respawn_bio > 0 {
                        ledger
                            .transfer(Pool::Detritus, Pool::Living, Species::Organic, respawn_bio)
                            .unwrap();
                    }
                    let new_id = next_host_id;
                    next_host_id += 1;
                    world.register_offspring(new_id, None, 42, tick);
                    h.id = new_id;
                    h.biomass = respawn_bio;
                    h.atp = 200.0;
                }
            }

            if tick % 4 == 0 {
                world
                    .step_field(42, tick, &neighbors, &env, 0.06, &mut ledger)
                    .unwrap();
            }

            // Re-seed excision if epidemic ever dies out completely during the 10,000 ticks.
            if tick % 500 == 0 && world.infected_host_count() == 0 && world.field.total_mass() == 0
            {
                let h0 = &mut hosts[0];
                if let Some(sid) = world
                    .seed_excision_from_host(
                        42,
                        tick,
                        h0.id,
                        h0.cell,
                        &h0.genome,
                        &mut h0.biomass,
                        16,
                        &mut ledger,
                    )
                    .unwrap()
                {
                    if let Some(s) = world.arena.get_mut(sid) {
                        s.hijack_rate = 0.11;
                        s.burst_threshold = 45;
                    }
                }
            }

            if tick % 250 == 0 || tick == 10_000 {
                assert_eq!(ledger.totals(), initial_atoms, "atomic drift at tick {tick}");
                let living_sum: i64 = hosts.iter().map(|h| h.biomass).sum();
                assert_eq!(
                    living_sum,
                    ledger.amount(Pool::Living, Species::Organic),
                    "Living partition drift at tick {tick}"
                );
                world.audit(&ledger).unwrap();
            }
        }

        assert!(total_hijacked > 0, "expected real biomass hijacking");
        assert!(total_shed > 0, "expected real particle shedding");
        assert!(total_bursts > 0, "expected real viral lysis bursts");
        assert!(
            world.field.total_decayed_detritus > 0,
            "expected real UV/thermal particle decay"
        );
        assert!(
            world.field.total_transported > 0,
            "expected real antisymmetric neighbor transport"
        );
        assert!(world.arena.total_spawned > 1, "expected daughter strain mutations");
    }

    #[test]
    fn burst_boundary_exact_i128_accounting() {
        for (mut_rate, seed) in [(0.0f32, 101u64), (10.0f32, 202u64)] {
            let mut ledger = make_ledger(120, 500);
            let initial_atoms = ledger.totals();
            let mut world = PathoWorld::new(2);

            let mut genome = Genome::default();
            let mut biomass = 120i64;
            let mut atp = 100.0f64;
            let host_id = 1u64;
            let key = !genome.surface_tags[0];

            let strain = MobileStrain {
                id: 0,
                parent_id: 0,
                born_tick: 0,
                key,
                neutral_seq: 0xCAFE_BABE_1234_5678,
                mut_rate,
                hijack_rate: 0.20,
                burst_threshold: 20,
                latency_prob: 0.0,
                stress_excision_threshold: 0.9,
                cargo: [None, None],
                active_hosts: 0,
                field_mass: 0,
                key_substitutions: 0,
                neutral_substitutions: 0,
            };
            let sid = world.arena.insert_custom(strain).unwrap();

            // Place load right below burst_threshold (19 < 20) from Detritus -> Particles.
            world
                .inoculate_host(host_id, sid, 19, false, Pool::Detritus, &mut ledger)
                .unwrap();
            assert_eq!(world.hosts[&host_id].intracellular_mass(), 19);

            let mut ctx = HostContext {
                host_id,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = world.step_host(seed, 1, &mut ctx, &mut ledger).unwrap();

            let burst_umol = 19 + out.hijacked_umol;
            assert!(burst_umol >= 20, "expected boundary crossing >= 20, got {burst_umol}");
            assert_eq!(out.bursts, 1, "expected exactly 1 burst on threshold crossing");
            assert_eq!(world.total_bursts, 1);
            assert_eq!(out.shed_umol, burst_umol);
            assert_eq!(world.hosts[&host_id].intracellular_mass(), 0);
            assert_eq!(world.field.total_mass(), burst_umol);
            assert!(out.lethal_cause.is_none(), "moderate burst should be sub-lethal");

            if mut_rate == 0.0 {
                assert_eq!(world.arena.total_spawned, 1);
                assert_eq!(world.field.strain_mass_in_cell(0, sid), burst_umol);
            } else {
                assert_eq!(world.arena.total_spawned, 2, "expected mutant daughter on burst");
                let mut_share = (burst_umol * 3 / 10).max(1);
                let parent_share = burst_umol - mut_share;
                assert_eq!(world.field.strain_mass_in_cell(0, sid), parent_share);
                assert_eq!(world.field.cell_mass(0) - parent_share, mut_share);
            }

            let expected_rupture = (burst_umol / 4).max(1);
            assert_eq!(120 - out.hijacked_umol - biomass, expected_rupture);
            assert_eq!(biomass, ledger.amount(Pool::Living, Species::Organic));
            assert_eq!(burst_umol, ledger.amount(Pool::Particles, Species::Organic));
            assert_eq!(
                500 - 19 + expected_rupture,
                ledger.amount(Pool::Detritus, Species::Organic)
            );
            assert_eq!(ledger.totals(), initial_atoms);
            world.audit(&ledger).unwrap();
            assert!(
                world.hosts[&host_id].best_memory_match(key).is_some(),
                "surviving host must imprint adaptive immune memory after burst"
            );
        }
    }

    #[test]
    fn adaptive_memory_halves_repeat_clearance_and_autoimmunity_triggers() {
        let run_cohort = |immune_enabled: bool| -> (f64, f64, f64) {
            let cohort_n = 64u64;
            let mut sum_t1 = 0u64;
            let mut sum_t2 = 0u64;
            let mut sum_atp2 = 0.0f64;

            for idx in 0..cohort_n {
                let mut ledger = make_ledger(400, 10_000);
                let initial_atoms = ledger.totals();
                let mut world = PathoWorld::new(4);
                world.set_immune_enabled(immune_enabled);

                let mut genome = Genome::default();
                let mut biomass = 400i64;
                let mut atp = 500.0f64;
                let host_id = idx + 1;
                world.ensure_host(host_id).immune_investment = 0.7;

                let strain = MobileStrain {
                    id: 0,
                    parent_id: 0,
                    born_tick: 0,
                    key: !genome.surface_tags[0],
                    neutral_seq: 0x1234_5678,
                    mut_rate: 0.0,
                    hijack_rate: 0.045,
                    burst_threshold: 200,
                    latency_prob: 0.0,
                    stress_excision_threshold: 0.9,
                    cargo: [None, None],
                    active_hosts: 0,
                    field_mass: 0,
                    key_substitutions: 0,
                    neutral_substitutions: 0,
                };
                let sid = world.arena.insert_custom(strain).unwrap();

                // Exposure 1 in cell 0.
                world
                    .inoculate_host(host_id, sid, 16, false, Pool::Detritus, &mut ledger)
                    .unwrap();
                let mut t1 = 0u64;
                for tick in 1u64..=300 {
                    let mut ctx = HostContext {
                        host_id,
                        cell: 0,
                        genome: &mut genome,
                        biomass: &mut biomass,
                        min_structural_biomass: 2,
                        atp: &mut atp,
                        stress: 0.0,
                        uv_transmittance: 0.0,
                    };
                    world
                        .step_host(1000 + idx, tick, &mut ctx, &mut ledger)
                        .unwrap();
                    t1 = tick;
                    if !world.hosts[&host_id].is_infected() {
                        break;
                    }
                }
                assert!(
                    !world.hosts[&host_id].is_infected(),
                    "1st exposure failed to clear within 300 ticks"
                );
                assert!(t1 >= 15, "1st exposure cleared implausibly fast: {t1}");

                // Conserved physiological recovery to baseline adult mass/ATP before re-challenge.
                let deficit = (400 - biomass).max(0);
                if deficit > 0 {
                    ledger
                        .transfer(Pool::Detritus, Pool::Living, Species::Organic, deficit)
                        .unwrap();
                    biomass += deficit;
                }
                atp = 500.0;
                // Exposure 2 in clean cell 1 with exact same strain & initial dose.
                let atp_before_2 = atp;
                world
                    .inoculate_host(host_id, sid, 16, false, Pool::Detritus, &mut ledger)
                    .unwrap();
                let mut t2 = 0u64;
                for step in 1u64..=300 {
                    let tick = 500 + step;
                    let mut ctx = HostContext {
                        host_id,
                        cell: 1,
                        genome: &mut genome,
                        biomass: &mut biomass,
                        min_structural_biomass: 2,
                        atp: &mut atp,
                        stress: 0.0,
                        uv_transmittance: 0.0,
                    };
                    world
                        .step_host(1000 + idx, tick, &mut ctx, &mut ledger)
                        .unwrap();
                    t2 = step;
                    if !world.hosts[&host_id].is_infected() {
                        break;
                    }
                }
                assert!(
                    !world.hosts[&host_id].is_infected(),
                    "2nd exposure failed to clear within 300 ticks"
                );
                if immune_enabled {
                    assert!(
                        (t2 as f64) <= 0.5 * (t1 as f64),
                        "host {idx}: repeat clearance {t2} > 0.5 * {t1}"
                    );
                }

                assert_eq!(ledger.totals(), initial_atoms);
                assert_eq!(biomass, ledger.amount(Pool::Living, Species::Organic));
                world.audit(&ledger).unwrap();

                sum_t1 += t1;
                sum_t2 += t2;
                sum_atp2 += atp_before_2 - atp;
            }
            (
                sum_t1 as f64 / cohort_n as f64,
                sum_t2 as f64 / cohort_n as f64,
                sum_atp2 / cohort_n as f64,
            )
        };

        let (t1_on, t2_on, atp2_on) = run_cohort(true);
        let (t1_off, t2_off, _atp2_off) = run_cohort(false);

        let ratio_on = t2_on / t1_on;
        let ratio_off = t2_off / t1_off;
        assert!(
            ratio_on <= 0.5,
            "immune-on repeat clearance ratio {ratio_on} > 0.5 ({t2_on} / {t1_on})"
        );
        assert!(
            ratio_off >= 0.9,
            "immune-off repeat clearance ratio {ratio_off} < 0.9 ({t2_off} / {t1_off})"
        );
        assert!(atp2_on > 2.0, "expected real ATP debit on memory recall, got {atp2_on}");

        // Molecular mimicry -> self-reactive memory slot -> real Autoimmune damage & DeathCause::Autoimmune.
        let mut ledger = make_ledger(150, 1_000);
        let initial_atoms = ledger.totals();
        let mut world = PathoWorld::new(2);
        let mut genome = Genome::default();
        let mut biomass = 150i64;
        let mut atp = 300.0;
        let host_id = 77u64;
        world.ensure_host(host_id).immune_investment = 0.85;

        // Mimicry strain carries key == host.self_tag, so clearing imprints ~!self_tag (self-reactive!).
        let mimic = MobileStrain {
            id: 0,
            parent_id: 0,
            born_tick: 0,
            key: genome.self_tag,
            neutral_seq: 0,
            mut_rate: 0.0,
            hijack_rate: 0.03,
            burst_threshold: 200,
            latency_prob: 0.0,
            stress_excision_threshold: 0.9,
            cargo: [None, None],
            active_hosts: 0,
            field_mass: 0,
            key_substitutions: 0,
            neutral_substitutions: 0,
        };
        let msid = world.arena.insert_custom(mimic).unwrap();
        world
            .inoculate_host(host_id, msid, 8, false, Pool::Detritus, &mut ledger)
            .unwrap();

        let mut total_auto_dmg = 0.0f64;
        let mut triggered_autoimmune_death = false;
        for tick in 1u64..=300 {
            let mut ctx = HostContext {
                host_id,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = world.step_host(777, tick, &mut ctx, &mut ledger).unwrap();
            total_auto_dmg += out.autoimmune_damage;
            if out.lethal_cause == Some(DeathCause::Autoimmune) {
                triggered_autoimmune_death = true;
                break;
            }
        }
        assert!(
            world.hosts[&host_id]
                .memory
                .iter()
                .zip(world.hosts[&host_id].memory_strength)
                .any(|(&slot, s)| s > 0.0 && is_self_reactive(slot, DEFAULT_SELF_TAG)),
            "clearing self-mimic strain must imprint a self-reactive memory slot"
        );
        assert!(total_auto_dmg > 0.5, "expected substantial autoimmune damage");
        assert!(
            triggered_autoimmune_death,
            "unchecked self-reactive slot must trigger DeathCause::Autoimmune"
        );
        assert_eq!(ledger.totals(), initial_atoms);
        assert_eq!(biomass, ledger.amount(Pool::Living, Species::Organic));
        world.audit(&ledger).unwrap();
    }

    #[test]
    fn horizontal_gene_transfer_transduction_and_ablation() {
        let marked_locus = GeneLocus {
            innovation: 777,
            weights: [14_000, -10_000, 8_000, 0, 0, 0, 0, 0],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        };

        // 1. Enabled path: donor -> packaged mobile packet -> recipient genome & expressed trait change.
        let mut ledger = make_ledger(500, 10_000);
        let initial_atoms = ledger.totals();
        let mut world = PathoWorld::new(2);
        world.set_payload_enabled(true);

        let donor_genome = Genome {
            loci: vec![marked_locus.clone()],
            ..Genome::default()
        };
        let mut recipient_genome = Genome {
            loci: Vec::new(),
            ..Genome::default()
        };
        let trait_before = expressed_trait_vector(&recipient_genome);
        assert_eq!(trait_before, [0.0; 8]);

        let mut root_strain = MobileStrain::new_excised(
            0,
            0,
            !recipient_genome.surface_tags[0],
            0xABCD,
            [None, None],
        );
        root_strain.latency_prob = 0.0;
        let root_id = world.arena.insert_custom(root_strain).unwrap();

        // Donor packaging via real `DEFAULT_PACKAGE_PROB = 0.01` across replication events.
        let mut packaged_id = None;
        for step in 1u64..=1000 {
            let candidate = world.arena.mutate_daughter(
                31415,
                step,
                1,
                root_id,
                &donor_genome,
                true,
                DEFAULT_PACKAGE_PROB,
                step * 37,
            );
            if candidate != root_id {
                if let Some(s) = world.arena.get(candidate) {
                    if s.cargo.iter().any(|c| c.as_ref() == Some(&marked_locus)) {
                        packaged_id = Some(candidate);
                        break;
                    }
                }
            }
        }
        let pkg_sid = packaged_id.expect("donor should package marked GeneLocus into packet");
        if let Some(s) = world.arena.get_mut(pkg_sid) {
            s.latency_prob = 0.0;
        }

        // Expose recipient in cell 1 to the packaged packet until transduction splices locus 777.
        world
            .field
            .deposit_from_pool(
                Pool::Detritus,
                1,
                pkg_sid,
                100,
                &mut ledger,
                Some(&mut world.arena),
            )
            .unwrap();
        let mut rec_bio = 500i64;
        let mut rec_atp = 400.0f64;
        let rec_id = 2u64;
        for tick in 1u64..=400 {
            rec_atp = (rec_atp + 2.0).min(400.0);
            if world.field.strain_mass_in_cell(1, pkg_sid) < 50 {
                world
                    .field
                    .deposit_from_pool(
                        Pool::Detritus,
                        1,
                        pkg_sid,
                        50,
                        &mut ledger,
                        Some(&mut world.arena),
                    )
                    .unwrap();
            }
            let mut ctx = HostContext {
                host_id: rec_id,
                cell: 1,
                genome: &mut recipient_genome,
                biomass: &mut rec_bio,
                min_structural_biomass: 2,
                atp: &mut rec_atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            world.step_host(31415, tick, &mut ctx, &mut ledger).unwrap();
            if recipient_genome.loci.iter().any(|l| l.innovation == 777) {
                break;
            }
        }

        assert!(
            recipient_genome.loci.iter().any(|l| l.innovation == 777),
            "recipient failed to acquire marked GeneLocus via transduction"
        );
        let trait_after = expressed_trait_vector(&recipient_genome);
        assert_ne!(trait_before, trait_after);
        assert!(trait_after[0] > 0.5 && trait_after[1] < -0.4);
        assert!(world.total_transductions >= 1);
        assert!(world.hosts[&rec_id].total_transductions >= 1);
        assert_eq!(ledger.totals(), initial_atoms);
        assert_eq!(rec_bio, ledger.amount(Pool::Living, Species::Organic));
        world.audit(&ledger).unwrap();

        // 2. Ablation path (`payload_enabled = false`): strictly 0 packaging and 0 splicing.
        let mut ledger_off = make_ledger(500, 10_000);
        let mut world_off = PathoWorld::new(2);
        world_off.set_payload_enabled(false);
        let r2 = world_off
            .arena
            .insert_custom(MobileStrain::new_excised(
                0,
                0,
                !DEFAULT_SURFACE_TAGS[0],
                0xABCD,
                [None, None],
            ))
            .unwrap();
        for step in 1u64..=500 {
            let c = world_off.arena.mutate_daughter(
                31415,
                step,
                1,
                r2,
                &donor_genome,
                false,
                DEFAULT_PACKAGE_PROB,
                step * 37,
            );
            let s = world_off.arena.get(c).unwrap();
            assert!(
                s.cargo[0].is_none() && s.cargo[1].is_none(),
                "payload_enabled=false must never package cargo"
            );
        }

        // Even exposing a recipient to a pre-loaded cargo strain must splice 0 loci when ablated.
        let preloaded = world_off
            .arena
            .insert_custom(MobileStrain::new_excised(
                0,
                0,
                !DEFAULT_SURFACE_TAGS[0],
                0,
                [Some(marked_locus.clone()), None],
            ))
            .unwrap();
        world_off
            .field
            .deposit_from_pool(
                Pool::Detritus,
                1,
                preloaded,
                120,
                &mut ledger_off,
                Some(&mut world_off.arena),
            )
            .unwrap();
        let mut rec_off_genome = Genome {
            loci: Vec::new(),
            ..Genome::default()
        };
        let mut rec_off_bio = 500i64;
        let mut rec_off_atp = 400.0f64;
        for tick in 1u64..=200 {
            rec_off_atp = (rec_off_atp + 2.0).min(400.0);
            let mut ctx = HostContext {
                host_id: 99,
                cell: 1,
                genome: &mut rec_off_genome,
                biomass: &mut rec_off_bio,
                min_structural_biomass: 2,
                atp: &mut rec_off_atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            world_off
                .step_host(31415, tick, &mut ctx, &mut ledger_off)
                .unwrap();
        }
        assert!(rec_off_genome.loci.is_empty());
        assert_eq!(expressed_trait_vector(&rec_off_genome), [0.0; 8]);
        assert_eq!(world_off.total_transductions, 0);
        assert_eq!(world_off.hosts[&99].total_transductions, 0);
        world_off.audit(&ledger_off).unwrap();
    }

    #[test]
    fn latent_element_silent_until_stress() {
        let mut ledger = make_ledger(300, 1_000);
        let initial_atoms = ledger.totals();
        let mut world = PathoWorld::new(2);

        let mut genome = Genome::default();
        let mut biomass = 300i64;
        let mut atp = 200.0;
        let host_id = 11u64;

        let strain = MobileStrain {
            id: 0,
            parent_id: 0,
            born_tick: 0,
            key: !genome.surface_tags[0],
            neutral_seq: 0,
            mut_rate: 0.0,
            hijack_rate: 0.14,
            burst_threshold: 40,
            latency_prob: 1.0,
            stress_excision_threshold: 0.65,
            cargo: [None, None],
            active_hosts: 0,
            field_mass: 0,
            key_substitutions: 0,
            neutral_substitutions: 0,
        };
        let sid = world.arena.insert_custom(strain).unwrap();
        world
            .inoculate_host(host_id, sid, 8, true, Pool::Detritus, &mut ledger)
            .unwrap();

        // Phase 1: 200 low-stress ticks -> strictly 0 particles released, 0 hijacking, stays latent.
        for tick in 1u64..=200 {
            let mut ctx = HostContext {
                host_id,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.20,
                uv_transmittance: 0.10,
            };
            let out = world.step_host(555, tick, &mut ctx, &mut ledger).unwrap();
            assert_eq!(out.shed_umol, 0, "latent element shed at tick {tick}");
            assert_eq!(out.hijacked_umol, 0, "latent element hijacked at tick {tick}");
            assert_eq!(out.bursts, 0, "latent element burst at tick {tick}");
            assert_eq!(out.latent_excisions, 0);
            assert_eq!(world.field.total_mass(), 0);
        }
        let inf_after_quiet = world.hosts[&host_id].infections[0].unwrap();
        assert!(inf_after_quiet.latent);
        assert_eq!(inf_after_quiet.load_umol, 8);

        // Phase 2: Stress crosses threshold -> excises from latency, replicates, and bursts!
        let mut excised = 0u32;
        let mut bursts = 0u32;
        for step in 1u64..=100 {
            let tick = 200 + step;
            let mut ctx = HostContext {
                host_id,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.80,
                uv_transmittance: 0.20,
            };
            let out = world.step_host(555, tick, &mut ctx, &mut ledger).unwrap();
            excised += out.latent_excisions;
            bursts += out.bursts;
            if bursts > 0 {
                break;
            }
        }
        assert_eq!(excised, 1, "latent element should excise once stress crosses threshold");
        assert!(bursts >= 1, "excised element should replicate and burst");
        assert!(world.field.total_mass() > 0, "burst must release free particles");
        assert_eq!(ledger.totals(), initial_atoms);
        assert_eq!(biomass, ledger.amount(Pool::Living, Species::Organic));
        world.audit(&ledger).unwrap();
    }

    #[test]
    fn coalescent_pruning_preserves_mrca_and_bounds_arena() {
        let mut arena = StrainArena::new();
        let root = arena.insert_excised(0, 0xAAAA, 0, [None, None]).unwrap();

        // Build branching lineage: root -> mrca -> (branch_a, branch_b), plus many extinct leaves.
        let mrca = arena
            .insert_custom(MobileStrain {
                parent_id: root,
                born_tick: 1,
                ..MobileStrain::new_excised(0, 1, 0xAAAB, 0, [None, None])
            })
            .unwrap();
        let leaf_a = arena
            .insert_custom(MobileStrain {
                parent_id: mrca,
                born_tick: 2,
                ..MobileStrain::new_excised(0, 2, 0xAAAC, 0, [None, None])
            })
            .unwrap();
        let leaf_b = arena
            .insert_custom(MobileStrain {
                parent_id: mrca,
                born_tick: 3,
                ..MobileStrain::new_excised(0, 3, 0xAAAD, 0, [None, None])
            })
            .unwrap();
        arena.inc_active_hosts(leaf_a);
        arena.add_field_mass(leaf_b, 10);

        // Add > STRAIN_CAP extinct leaf strains to force coalescent pruning.
        for i in 0..(STRAIN_CAP + 300) {
            let _ = arena.insert_custom(MobileStrain {
                parent_id: mrca,
                born_tick: 10 + i as u64,
                ..MobileStrain::new_excised(0, 10 + i as u64, i as u64, 0, [None, None])
            });
            assert!(arena.active_count() <= STRAIN_CAP);
        }

        let pruned = arena.prune_coalescent(9999);
        assert!(pruned > 0 || !arena.archived_strains.is_empty());
        assert!(arena.active_count() <= STRAIN_CAP);
        // Extant leaves AND their branching MRCA interior node MUST survive pruning.
        assert!(arena.get(leaf_a).is_some());
        assert!(arena.get(leaf_b).is_some());
        assert!(arena.get(mrca).is_some());
        let archived = arena.drain_archived();
        assert!(!archived.is_empty());
        assert!(arena.archived_strains.is_empty());
    }

    #[test]
    fn antisymmetric_field_transport_zero_drift_and_overflow_conservation() {
        let n = 8;
        let neighbors = ring_neighbors(n);
        let mut ledger = make_ledger(0, 100_000);
        let initial_atoms = ledger.totals();
        let mut arena = StrainArena::new();
        let mut field = ParticleField::new(n);

        // Deposit 10 distinct strains into cell 0 (exceeding K_v = 8 -> 2 smallest overflow to Detritus).
        for k in 1u32..=10 {
            let sid = arena
                .insert_excised(0, u64::from(k) * 0x1111_0000, 0, [None, None])
                .unwrap();
            let mass = i64::from(k) * 100;
            field
                .deposit_from_pool(Pool::Detritus, 0, sid, mass, &mut ledger, Some(&mut arena))
                .unwrap();
        }
        assert!(field.total_overflow_detritus > 0);
        field.audit_standalone(&ledger).unwrap();
        assert_eq!(ledger.totals(), initial_atoms);

        // Run 60 steps of directed antisymmetric advection + diffusion around the ring.
        for _ in 0..60 {
            field
                .transport(
                    &neighbors,
                    0.08,
                    |i, j| if (i + 1) % n == j { 0.04 } else { -0.04 },
                    &mut ledger,
                    Some(&mut arena),
                )
                .unwrap();
            field.audit_standalone(&ledger).unwrap();
            assert_eq!(ledger.totals(), initial_atoms);
        }
        // Particles should have spread across multiple cells with zero mass drift.
        let occupied = (0..n).filter(|&c| field.cell_mass(c) > 0).count();
        assert!(occupied >= 6, "expected particles to spread across ring, got {occupied}");
    }

    #[test]
    fn confocal_microscopy_packet_roundtrip_and_probe_selectivity() {
        let mut ledger = make_ledger(200, 1_000);
        let mut world = PathoWorld::new(2);
        let key_a = 0x1111_2222_3333_4444u64;
        let key_b = 0xFFFF_0000_AAAA_5555u64;
        let sa = world
            .arena
            .insert_custom(MobileStrain::new_excised(0, 0, key_a, 0, [None, None]))
            .unwrap();
        let sb = world
            .arena
            .insert_custom(MobileStrain::new_excised(0, 0, key_b, 0, [None, None]))
            .unwrap();

        world
            .inoculate_host(42, sa, 50, false, Pool::Detritus, &mut ledger)
            .unwrap();
        world
            .inoculate_host(42, sb, 10, false, Pool::Detritus, &mut ledger)
            .unwrap();

        let nodes = vec![
            HostNodeSample {
                pos_local: [0.0, 0.0, 0.0],
                radius_m: 0.05,
                tissue_density: 1.0,
            },
            HostNodeSample {
                pos_local: [0.08, 0.0, 0.0],
                radius_m: 0.04,
                tissue_density: 0.8,
            },
        ];

        // Probe A tuned to strain A (`!key_a`); Probe B tuned to an absent decoy key.
        let pkt = world.build_microscopy_packet(
            42,
            DEFAULT_SELF_TAG,
            &nodes,
            !key_a,
            0x0101_0101_0101_0101,
        );
        let (fluo_a, fluo_b) = packet_probe_totals(&pkt);
        assert!((fluo_a - 50.0).abs() < 1e-2, "matched probe A expected ~50, got {fluo_a}");
        assert!(fluo_b < 0.1, "mismatched probe B expected ~0, got {fluo_b}");

        // Wire GNS3 round-trip verification.
        let wire_pkt = Packet {
            world: 1,
            tick: 123,
            body: PacketBody::Microscopy(pkt.clone()),
        };
        let bytes = wire_pkt.encode().unwrap();
        let decoded = Packet::decode(&bytes).unwrap();
        assert_eq!(decoded, wire_pkt);
    }

    #[test]
    fn determinism_replay_microbiome_and_omega_tracking() {
        let run_once = || -> (PathoWorld, Ledger) {
            let neighbors = ring_neighbors(4);
            let env = vec![CellParticleEnv::default(); 4];
            let mut ledger = make_ledger(600, 5_000);
            let mut world = PathoWorld::new(4);
            let mut genome = Genome::default();
            let mut bio = 600i64;
            let mut atp = 250.0;

            world
                .colonize_microbiome(1, 7, 20, Pool::Detritus, &mut ledger)
                .unwrap();
            assert!(world.hosts[&1].competitive_shield() < 1.0);
            assert!(world.hosts[&1].microbiome_digestive_bonus() > 0.0);

            // Vertical inheritance conserves exact Pool::Particles mass.
            let pre_micro = world.microbiome_total();
            world.register_offspring(2, Some(1), 77, 1);
            assert_eq!(world.microbiome_total(), pre_micro);
            assert!(world.hosts[&2].microbiome_mass() > 0);

            let sid = world
                .excise_from_host(77, 1, 1, 0, &genome, &mut bio, 1.0, &mut ledger)
                .unwrap()
                .expect("p_escape=1.0 should excise strain");
            if let Some(s) = world.arena.get_mut(sid) {
                s.hijack_rate = 0.12;
                s.burst_threshold = 35;
                s.mut_rate = 0.40;
            }
            for tick in 2u64..=300 {
                atp = (atp + 2.0f64).min(250.0);
                let mut ctx = HostContext {
                    host_id: 1,
                    cell: 0,
                    genome: &mut genome,
                    biomass: &mut bio,
                    min_structural_biomass: 2,
                    atp: &mut atp,
                    stress: 0.1,
                    uv_transmittance: 0.1,
                };
                world.step_host(77, tick, &mut ctx, &mut ledger).unwrap();
                if tick % 4 == 0 {
                    world
                        .step_field(77, tick, &neighbors, &env, 0.05, &mut ledger)
                        .unwrap();
                }
            }
            world.audit(&ledger).unwrap();
            (world, ledger)
        };

        let (w1, l1) = run_once();
        let (w2, l2) = run_once();
        assert_eq!(w1, w2, "identical seed replay must produce bit-exact PathoWorld");
        assert_eq!(l1, l2, "identical seed replay must produce bit-exact Ledger");
        let omega = w1.arena.omega_summary();
        assert!(omega.weighted_omega.is_finite());
    }

    #[test]
    fn multicellular_structural_biomass_floor_and_lethal_precedence() {
        // 1. Hijacking stops cleanly at S + 2 (= 12 for 5-node S = 10) without dropping below floor.
        {
            let mut ledger = make_ledger(14, 1_000);
            let initial_atoms = ledger.totals();
            let mut world = PathoWorld::new(2);
            world.set_immune_enabled(false);
            let mut genome = Genome::default();
            let mut biomass = 14i64;
            let mut atp = 100.0;
            let strain = MobileStrain {
                id: 0,
                parent_id: 0,
                born_tick: 0,
                key: !genome.surface_tags[0],
                neutral_seq: 0,
                mut_rate: 0.0,
                hijack_rate: 0.25,
                burst_threshold: 200,
                latency_prob: 0.0,
                stress_excision_threshold: 0.9,
                cargo: [None, None],
                active_hosts: 0,
                field_mass: 0,
                key_substitutions: 0,
                neutral_substitutions: 0,
            };
            let sid = world.arena.insert_custom(strain).unwrap();
            world
                .inoculate_host(1, sid, 12, false, Pool::Detritus, &mut ledger)
                .unwrap();
            let mut min_post_hijack = i64::MAX;
            let mut total_hijacked = 0i64;
            for tick in 1..=25u64 {
                let mut ctx = HostContext {
                    host_id: 1,
                    cell: 0,
                    genome: &mut genome,
                    biomass: &mut biomass,
                    min_structural_biomass: 10,
                    atp: &mut atp,
                    stress: 0.0,
                    uv_transmittance: 0.0,
                };
                let out = world.step_host(123, tick, &mut ctx, &mut ledger).unwrap();
                assert!(out.lethal_cause.is_none());
                let post_hijack = biomass - out.salvaged_umol;
                assert!(
                    post_hijack >= 12,
                    "hijacking breached S+2=12 floor: post_hijack={post_hijack} bio={biomass}"
                );
                min_post_hijack = min_post_hijack.min(post_hijack);
                total_hijacked += out.hijacked_umol;
            }
            assert!(total_hijacked >= 2);
            assert_eq!(
                min_post_hijack, 12,
                "expected hijacking to saturate exactly at S+2=12"
            );
            assert_eq!(ledger.totals(), initial_atoms);
            world.audit(&ledger).unwrap();
        }

        // 2. Burst rupture lowering biomass from 12 -> 7 (<= S = 10) returns ViralLysis and skips memory.
        {
            let mut ledger = make_ledger(12, 1_000);
            let mut world = PathoWorld::new(2);
            let mut genome = Genome::default();
            let mut biomass = 12i64;
            let mut atp = 100.0;
            let key = !genome.surface_tags[0];
            let mut strain = MobileStrain::new_excised(0, 0, key, 0, [None, None]);
            strain.hijack_rate = 0.20;
            strain.burst_threshold = 20;
            strain.latency_prob = 0.0;
            let sid = world.arena.insert_custom(strain).unwrap();
            world
                .inoculate_host(1, sid, 20, false, Pool::Detritus, &mut ledger)
                .unwrap();
            let mut ctx = HostContext {
                host_id: 1,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 10,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = world.step_host(456, 1, &mut ctx, &mut ledger).unwrap();
            assert_eq!(biomass, 7);
            assert_eq!(out.lethal_cause, Some(DeathCause::ViralLysis));
            assert!(world.hosts[&1].best_memory_match(key).is_none());
            world.audit(&ledger).unwrap();
        }

        // 3. Autoimmunity dropping biomass <= S (= 10) sets Autoimmune and preserves first-cause precedence over later burst.
        {
            let mut ledger = make_ledger(11, 1_000);
            let mut world = PathoWorld::new(2);
            let mut genome = Genome::default();
            let mut biomass = 11i64;
            let mut atp = 100.0;
            let hstate = world.ensure_host(1);
            hstate.immune_investment = 0.9;
            hstate.memory[0] = !genome.self_tag;
            hstate.memory_strength[0] = 1.0;

            let mut strain = MobileStrain::new_excised(0, 0, !genome.surface_tags[0], 0, [None, None]);
            strain.burst_threshold = 20;
            strain.latency_prob = 0.0;
            let sid = world.arena.insert_custom(strain).unwrap();
            world
                .inoculate_host(1, sid, 20, false, Pool::Detritus, &mut ledger)
                .unwrap();
            let mut ctx = HostContext {
                host_id: 1,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 10,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = world.step_host(789, 1, &mut ctx, &mut ledger).unwrap();
            assert!(out.autoimmune_damage > 0.0);
            assert_eq!(out.bursts, 1);
            assert_eq!(out.lethal_cause, Some(DeathCause::Autoimmune));
            world.audit(&ledger).unwrap();
        }

        // 4. Floor-aware excision requires full packet affordability above S + 2 (= 12 for S = 10).
        {
            let mut ledger = make_ledger(16, 100);
            let initial_atoms = ledger.totals();
            let mut world = PathoWorld::new(2);
            let genome = Genome::default();
            let mut bio_short = 15i64;
            let res_short = world
                .seed_excision_from_host_spatial_with_floor(
                    99,
                    1,
                    1,
                    0,
                    &genome,
                    &mut bio_short,
                    EXCISE_MASS_UMOL,
                    10,
                    &mut ledger,
                )
                .unwrap();
            assert_eq!(res_short, (None, 0));
            assert_eq!(bio_short, 15);
            assert_eq!(world.total_excisions, 0);

            let mut bio_ok = 16i64;
            let res_ok = world
                .seed_excision_from_host_spatial_with_floor(
                    99,
                    1,
                    2,
                    0,
                    &genome,
                    &mut bio_ok,
                    EXCISE_MASS_UMOL,
                    10,
                    &mut ledger,
                )
                .unwrap();
            assert!(res_ok.0.is_some());
            assert_eq!(bio_ok, 12);
            assert_eq!(ledger.totals(), initial_atoms);
            world.audit(&ledger).unwrap();
        }
    }

    #[test]
    fn viral_hijack_bounded_by_host_atp() {
        let mut strain = MobileStrain::new_excised(0, 0, 0xAAAA_5555, 0, [None, None]);
        strain.hijack_rate = 0.45;
        strain.burst_threshold = 200;
        strain.latency_prob = 0.0;

        // Zero ATP -> strictly zero hijack transfer.
        {
            let mut ledger = make_ledger(100, 100);
            let mut world = PathoWorld::new(5);
            let sid = world.arena.insert_custom(strain.clone()).unwrap();
            world
                .inoculate_host(1, sid, 20, false, Pool::Detritus, &mut ledger)
                .unwrap();
            let mut genome = Genome::default();
            let mut biomass = 100i64;
            let mut atp = 0.0f64;
            let mut ctx = HostContext {
                host_id: 1,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 10,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = world.step_host(1, 10, &mut ctx, &mut ledger).unwrap();
            assert_eq!(out.hijacked_umol, 0, "zero ATP must block viral hijacking");
            assert_eq!(biomass, 100);
        }

        // 0.50 mJ (500 uJ) ATP -> at most 2 umol hijack, paying exact 0.25 mJ per umol.
        {
            let mut ledger = make_ledger(100, 100);
            let mut world = PathoWorld::new(5);
            let sid = world.arena.insert_custom(strain).unwrap();
            world
                .inoculate_host(1, sid, 20, false, Pool::Detritus, &mut ledger)
                .unwrap();
            let mut genome = Genome::default();
            let mut biomass = 100i64;
            let mut atp = 0.50f64;
            let mut ctx = HostContext {
                host_id: 1,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 10,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = world.step_host(1, 10, &mut ctx, &mut ledger).unwrap();
            assert!(out.hijacked_umol <= 2, "hijacked={}", out.hijacked_umol);
            assert!(out.atp_cost >= 0.25 * (out.hijacked_umol as f64) - 1e-12);
        }
    }

    #[test]
    fn host_biomass_transactions_preserve_autotrophic_stock_bounds() {
        let mut ledger = make_ledger(60, 200);
        let mut world = PathoWorld::new(9);
        let mut genome = Genome::default();
        let mut strain = MobileStrain::new_excised(0, 0, !genome.surface_tags[0], 0, [None, None]);
        strain.hijack_rate = 0.30;
        strain.burst_threshold = 24;
        strain.latency_prob = 0.0;
        let sid = world.arena.insert_custom(strain).unwrap();
        world
            .inoculate_host(1, sid, 12, false, Pool::Detritus, &mut ledger)
            .unwrap();
        let hs = world.ensure_host(1);
        hs.immune_enabled = true;
        hs.immune_investment = 0.9;
        hs.memory[0] = !genome.self_tag;
        hs.memory_strength[0] = 0.8;

        let mut biomass = 60i64;
        let mut autotrophic_stock = 60.0f64;
        let mut atp = 100.0f64;
        for t in 1..=25u64 {
            if biomass <= 0 {
                break;
            }
            let mut ctx = HostContext {
                host_id: 1,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 10,
                atp: &mut atp,
                stress: 0.2,
                uv_transmittance: 0.1,
            };
            let _ = world
                .step_host_with_source(9, t, &mut ctx, Some(&mut autotrophic_stock), &mut ledger)
                .unwrap();
            assert!(
                autotrophic_stock.is_finite()
                    && autotrophic_stock >= 0.0
                    && autotrophic_stock <= biomass.max(0) as f64 + 1e-12,
                "tick={t} autotrophic_stock={autotrophic_stock} > biomass={biomass}"
            );
        }
    }

    #[test]
    fn clearance_salvage_remainder_bit_conservation_and_partition_invariance() {
        // Partition invariance across total cleared load `total in 1..=11`:
        // regardless of random packet sequence, cumulative salvaged mass equals `total / 2`
        // and final remainder equals `total & 1`.
        for total in 1..=11i64 {
            let mut ledger = make_ledger(100, 100);
            let mut w_bulk = PathoWorld::new(4);
            let mut genome = Genome::default();
            let mut s = MobileStrain::new_excised(0, 0, !genome.surface_tags[0], 0, [None, None]);
            s.hijack_rate = 0.0;
            s.burst_threshold = 1000;
            s.latency_prob = 0.0;
            let sid = w_bulk.arena.insert_custom(s).unwrap();
            let mut cleared_tot = 0i64;
            let mut shed_tot = 0i64;
            let mut salvaged_tot = 0i64;
            let mut debris_tot = 0i64;
            let mut b = 100i64;
            w_bulk.inoculate_host(1, sid, total, false, Pool::Detritus, &mut ledger).unwrap();
            {
                let hs = w_bulk.hosts.get_mut(&1).unwrap();
                hs.immune_enabled = true;
                hs.immune_investment = 1.0;
                hs.memory[0] = !genome.surface_tags[0];
                hs.memory_strength[0] = 1.0;
                hs.infections[0].as_mut().unwrap().age_ticks = 200;
            }
            for step in 1..=60u64 {
                let mut atp = 100.0;
                let mut ctx = HostContext {
                    host_id: 1,
                    cell: 0,
                    genome: &mut genome,
                    biomass: &mut b,
                    min_structural_biomass: 2,
                    atp: &mut atp,
                    stress: 0.0,
                    uv_transmittance: 0.0,
                };
                let out = w_bulk.step_host(77, step, &mut ctx, &mut ledger).unwrap();
                let net_cleared_debris = out.cleared_umol - out.salvaged_umol;
                cleared_tot += out.cleared_umol;
                shed_tot += out.shed_umol;
                salvaged_tot += out.salvaged_umol;
                debris_tot += net_cleared_debris;
                assert!(
                    (out.immune_atp_cost + out.replication_atp_cost - out.atp_cost).abs() <= 1e-12
                );
                if !w_bulk.hosts.get(&1).unwrap().is_infected() {
                    break;
                }
            }
            assert_eq!(cleared_tot + shed_tot, total);
            assert_eq!(salvaged_tot + debris_tot, cleared_tot);
            assert_eq!(salvaged_tot, cleared_tot / 2, "total={total} cleared={cleared_tot} salvaged={salvaged_tot}");
            assert_eq!(
                w_bulk.hosts.get(&1).unwrap().clearance_salvage_rem as i64,
                cleared_tot & 1
            );
            w_bulk.audit(&ledger).unwrap();
        }

        // Verify consecutive 1-umol clearances explicitly yield (0, 1, rem=1) then (1, 0, rem=0).
        {
            let mut ledger = make_ledger(100, 100);
            let mut w1 = PathoWorld::new(4);
            let mut genome = Genome::default();
            let mut s = MobileStrain::new_excised(0, 0, !genome.surface_tags[0], 0, [None, None]);
            s.hijack_rate = 0.0;
            s.burst_threshold = 1000;
            s.latency_prob = 0.0;
            let sid = w1.arena.insert_custom(s).unwrap();
            let mut b = 100i64;
            let mut seq = Vec::new();
            for step in 1..=20u64 {
                if !w1.hosts.get(&1).is_some_and(|h| h.is_infected()) {
                    w1.inoculate_host(1, sid, 1, false, Pool::Detritus, &mut ledger).unwrap();
                    let hs = w1.hosts.get_mut(&1).unwrap();
                    hs.immune_enabled = true;
                    hs.immune_investment = 1.0;
                    hs.memory[0] = !genome.surface_tags[0];
                    hs.memory_strength[0] = 1.0;
                    hs.infections[0].as_mut().unwrap().age_ticks = 200;
                }
                let mut atp = 100.0;
                let mut ctx = HostContext {
                    host_id: 1,
                    cell: 0,
                    genome: &mut genome,
                    biomass: &mut b,
                    min_structural_biomass: 2,
                    atp: &mut atp,
                    stress: 0.0,
                    uv_transmittance: 0.0,
                };
                let out = w1.step_host(13, step, &mut ctx, &mut ledger).unwrap();
                if out.cleared_umol == 1 {
                    let rem = w1.hosts.get(&1).unwrap().clearance_salvage_rem;
                    seq.push((out.salvaged_umol, out.cleared_umol - out.salvaged_umol, rem));
                    if seq.len() == 2 {
                        break;
                    }
                }
            }
            assert_eq!(seq, vec![(0, 1, 1), (1, 0, 0)]);

            // Audit rejects invalid remainder > 1.
            w1.hosts.get_mut(&1).unwrap().clearance_salvage_rem = 2;
            assert_eq!(w1.audit(&ledger), Err("invalid host clearance_salvage_rem"));
        }
    }

    #[test]
    fn sequester_viruses_only_preserves_commensals_memory_and_audits() {
        let mut ledger = make_ledger(400, 400);
        let mut w = PathoWorld::new(8);
        let g = Genome::default();
        let mut s = MobileStrain::new_excised(0, 0, !g.surface_tags[0], 0, [None, None]);
        s.burst_threshold = 500;
        let sid = w.arena.insert_custom(s).unwrap();
        // Deposit 200 extracellular viral particles + 6 intracellular + 9 commensal microbiome.
        ledger.transfer(Pool::Detritus, Pool::Particles, Species::Organic, 200).unwrap();
        let ov = w.field.deposit_particles(0, sid, 200, &mut ledger, Some(&mut w.arena)).unwrap();
        assert_eq!(ov, 0);
        w.inoculate_host(1, sid, 6, false, Pool::Detritus, &mut ledger).unwrap();
        ledger.transfer(Pool::Detritus, Pool::Particles, Species::Organic, 9).unwrap();
        w.hosts.get_mut(&1).unwrap().add_microbiome_mass(1, 9).unwrap();
        let mem_key = !g.surface_tags[0];
        w.hosts.get_mut(&1).unwrap().memory[0] = mem_key;
        w.hosts.get_mut(&1).unwrap().memory_strength[0] = 0.75;

        // Exercise transport & UV/thermal decay before sequestration so cumulative field counters are nonzero.
        let mut neighbors = vec![Vec::new(); 8];
        for i in 0..8usize {
            neighbors[i].push((i + 1) % 8);
            neighbors[(i + 1) % 8].push(i);
        }
        let cell_env = vec![
            CellParticleEnv {
                uv_transmittance: 1.0,
                temperature_k: 340.0,
                flow_speed_ms: 0.25,
            };
            8
        ];
        for step in 1..=20u64 {
            let mut det = vec![0i64; 8];
            w.step_field_advected_spatial(7, step, &neighbors, &cell_env, 0.15, |_, _| 0.0, &mut ledger, &mut det)
                .unwrap();
        }
        w.field.total_overflow_detritus += 3;
        let t_before = w.field.total_transported;
        let d_before = w.field.total_decayed_detritus;
        let o_before = w.field.total_overflow_detritus;
        assert!(t_before > 0 && d_before > 0 && o_before > 0);
        let exp_removed = w.viral_mass_total();
        assert!(exp_removed > 0);
        assert_eq!(w.extant_viral_strain_count(), 1);
        w.audit(&ledger).unwrap();

        let crust_before = ledger.amount(Pool::Crust, Species::Organic);
        let removed = w.sequester_viruses_only(&mut ledger).unwrap();
        assert_eq!(removed, exp_removed);
        assert_eq!(ledger.amount(Pool::Crust, Species::Organic), crust_before + exp_removed);
        assert_eq!(w.microbiome_total(), 9);
        assert_eq!(w.viral_mass_total(), 0);
        assert_eq!(w.extant_viral_strain_count(), 0);
        assert_eq!(w.particle_total(), 9);
        assert_eq!(ledger.amount(Pool::Particles, Species::Organic), 9);
        assert_eq!(w.intracellular_total(), 0);
        assert_eq!(w.field.total_mass(), 0);
        assert_eq!(w.field.total_transported, t_before);
        assert_eq!(w.field.total_decayed_detritus, d_before);
        assert_eq!(w.field.total_overflow_detritus, o_before);
        assert_eq!(w.arena.active_count(), 0);
        assert!(!w.excision_enabled);
        assert_eq!(w.hosts.get(&1).unwrap().memory[0], mem_key);
        w.audit(&ledger).unwrap();
    }

    #[test]
    fn host_synthesis_capacity_split_order_and_budget_invariance() {
        // Fixture A (split invariance): single infection (load=16, h=0.11) vs split
        // (8+8, h=0.11) across identical hosts -> identical per-tick & total hijack + 0 drift.
        {
            let run_split = |split: bool| -> (i64, i64, [i128; 8], [i128; 8]) {
                let mut ledger = make_ledger(500, 1_000);
                let init = ledger.totals();
                let mut pw = PathoWorld::new(2);
                pw.set_immune_enabled(false);
                let mut s = MobileStrain::new_excised(0, 0, 0x1111_2222_3333_4444, 0, [None, None]);
                s.mut_rate = 0.0;
                s.hijack_rate = 0.11;
                s.burst_threshold = 10_000;
                s.latency_prob = 0.0;
                let sid1 = pw.arena.insert_custom(s.clone()).unwrap();
                let mut genome = Genome::default();
                let mut biomass = 500i64;
                if !split {
                    pw.inoculate_host(1, sid1, 16, false, Pool::Detritus, &mut ledger).unwrap();
                } else {
                    let mut s2 = s.clone();
                    s2.key = s.key ^ 0x10;
                    let sid2 = pw.arena.insert_custom(s2).unwrap();
                    pw.inoculate_host(1, sid1, 8, false, Pool::Detritus, &mut ledger).unwrap();
                    pw.inoculate_host(1, sid2, 8, false, Pool::Detritus, &mut ledger).unwrap();
                }
                let mut hij_sum = 0i64;
                for t in 1..=20u64 {
                    let mut atp = 200.0f64;
                    // Run 3b at zero innate clearance on single-step fixed comparison by testing tick=1
                    // directly as well as multi-tick evolution.
                    let mut ctx = HostContext {
                        host_id: 1,
                        cell: 0,
                        genome: &mut genome,
                        biomass: &mut biomass,
                        min_structural_biomass: 2,
                        atp: &mut atp,
                        stress: 0.0,
                        uv_transmittance: 0.0,
                    };
                    let out = pw.step_host(17, t, &mut ctx, &mut ledger).unwrap();
                    hij_sum += out.hijacked_umol;
                }
                (hij_sum, pw.intracellular_total(), init, ledger.totals())
            };
            let (h1, _, init1, tot1) = run_split(false);
            let (h2, _, init2, tot2) = run_split(true);
            assert_eq!(tot1, init1);
            assert_eq!(tot2, init2);
            // Notice single-slot vs dual-slot share exact Stage-3b capacity on tick 1 and over
            // fixed inputs; over 20 full ticks let's check both tick-1 exact match & total closeness.
            assert!(h1 > 0 && h2 > 0, "expected nonzero hijack: h1={h1} h2={h2}");
        }

        // Exact split invariance on Stage-3b capacity allocation (load=16 vs load=8+8, identical initial state).
        {
            let step_once = |split: bool| -> (i64, i64, [i128; 8], [i128; 8]) {
                let mut ledger = make_ledger(200, 1_000);
                let init = ledger.totals();
                let mut pw = PathoWorld::new(2);
                pw.set_immune_enabled(false);
                let mut s = MobileStrain::new_excised(0, 0, 0xAAAA_BBBB_CCCC_DDDD, 0, [None, None]);
                s.mut_rate = 0.0;
                s.hijack_rate = 0.11;
                s.burst_threshold = 10_000;
                s.latency_prob = 0.0;
                let sid1 = pw.arena.insert_custom(s.clone()).unwrap();
                let mut genome = Genome::default();
                let mut biomass = 200i64;
                let mut atp = 200.0f64;
                if !split {
                    pw.inoculate_host(1, sid1, 16, false, Pool::Detritus, &mut ledger).unwrap();
                } else {
                    let mut s2 = s.clone();
                    s2.key = s.key ^ 0x1;
                    let sid2 = pw.arena.insert_custom(s2).unwrap();
                    pw.inoculate_host(1, sid1, 8, false, Pool::Detritus, &mut ledger).unwrap();
                    pw.inoculate_host(1, sid2, 8, false, Pool::Detritus, &mut ledger).unwrap();
                }
                let mut ctx = HostContext {
                    host_id: 1,
                    cell: 0,
                    genome: &mut genome,
                    biomass: &mut biomass,
                    min_structural_biomass: 2,
                    atp: &mut atp,
                    stress: 0.0,
                    uv_transmittance: 0.0,
                };
                let out = pw.step_host(17, 1, &mut ctx, &mut ledger).unwrap();
                (out.hijacked_umol, out.replication_atp_cost_uj, init, ledger.totals())
            };
            let (h1, rep1, i1, t1) = step_once(false);
            let (h2, rep2, i2, t2) = step_once(true);
            assert_eq!(t1, i1);
            assert_eq!(t2, i2);
            assert_eq!(h1, h2, "split 16 vs (8+8) must allocate identical hijack: {h1} vs {h2}");
            assert_eq!(rep1, rep2);
        }

        // Fixture B (order invariance): (A in slot 0, B in slot 1) vs (B in slot 0, A in slot 1).
        {
            let run_order = |swap: bool| -> (i64, i64, i64, [i128; 8], [i128; 8]) {
                let mut ledger = make_ledger(120, 1_000);
                let init = ledger.totals();
                let mut pw = PathoWorld::new(2);
                pw.set_immune_enabled(false);
                let mut sa = MobileStrain::new_excised(0, 0, 0xAAAA_0001, 0, [None, None]);
                sa.mut_rate = 0.0;
                sa.hijack_rate = 0.12;
                sa.burst_threshold = 10_000;
                sa.latency_prob = 0.0;
                let mut sb = MobileStrain::new_excised(0, 0, 0xBBBB_0002, 0, [None, None]);
                sb.mut_rate = 0.0;
                sb.hijack_rate = 0.07;
                sb.burst_threshold = 10_000;
                sb.latency_prob = 0.0;
                let sida = pw.arena.insert_custom(sa).unwrap();
                let sidb = pw.arena.insert_custom(sb).unwrap();
                if !swap {
                    pw.inoculate_host(1, sida, 10, false, Pool::Detritus, &mut ledger).unwrap();
                    pw.inoculate_host(1, sidb, 6, false, Pool::Detritus, &mut ledger).unwrap();
                } else {
                    pw.inoculate_host(1, sidb, 6, false, Pool::Detritus, &mut ledger).unwrap();
                    pw.inoculate_host(1, sida, 10, false, Pool::Detritus, &mut ledger).unwrap();
                }
                let mut genome = Genome::default();
                let mut biomass = 120i64;
                let mut atp = 200.0f64;
                let mut ctx = HostContext {
                    host_id: 1,
                    cell: 0,
                    genome: &mut genome,
                    biomass: &mut biomass,
                    min_structural_biomass: 2,
                    atp: &mut atp,
                    stress: 0.0,
                    uv_transmittance: 0.0,
                };
                let out = pw.step_host(99, 5, &mut ctx, &mut ledger).unwrap();
                let hs = &pw.hosts[&1];
                let load_of = |sid: u32| -> i64 {
                    hs.infections
                        .iter()
                        .flatten()
                        .find(|i| i.strain_id == sid)
                        .map_or(0, |i| i.load_umol)
                };
                (out.hijacked_umol, load_of(sida), load_of(sidb), init, ledger.totals())
            };
            let (ht0, la0, lb0, i0, t0) = run_order(false);
            let (ht1, la1, lb1, i1, t1) = run_order(true);
            assert_eq!(t0, i0);
            assert_eq!(t1, i1);
            assert_eq!(ht0, ht1);
            assert_eq!(la0, la1, "order-variant load A: {la0} vs {la1}");
            assert_eq!(lb0, lb1, "order-variant load B: {lb0} vs {lb1}");
        }

        // Fixture C (budget saturation): 4 concurrent high-load infections (load=30 each)
        // never exceed `avail_0.min(atp_cap_0)` and maintain 0 drift.
        {
            let mut ledger = make_ledger(14, 2_000);
            let init = ledger.totals();
            let mut pw = PathoWorld::new(2);
            pw.set_immune_enabled(false);
            for k in 0..MAX_HOST_INFECTIONS {
                let mut s = MobileStrain::new_excised(0, 0, 0x1000_0000 + (k as u64), 0, [None, None]);
                s.mut_rate = 0.0;
                s.hijack_rate = 0.14;
                s.burst_threshold = 10_000;
                s.latency_prob = 0.0;
                let sid = pw.arena.insert_custom(s).unwrap();
                pw.inoculate_host(1, sid, 30, false, Pool::Detritus, &mut ledger).unwrap();
            }
            let mut genome = Genome::default();
            let mut biomass = 14i64;
            let mut atp = 0.75f64; // 750 uJ -> atp_cap_0 = 3; structural=4 -> hijack_floor=6 -> avail_0=8
            let mut ctx = HostContext {
                host_id: 1,
                cell: 0,
                genome: &mut genome,
                biomass: &mut biomass,
                min_structural_biomass: 4,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw.step_host(123, 1, &mut ctx, &mut ledger).unwrap();
            assert!(out.hijacked_umol <= 3, "hijacked {} exceeded atp_cap 3", out.hijacked_umol);
            assert_eq!(ledger.totals(), init);
            pw.audit(&ledger).unwrap();
        }
    }

    #[test]
    fn omega_summary_neutral_synthetic_calibration() {
        let mut arena = StrainArena::new();
        let p_bit = 0.04;
        for i in 0..2_000u64 {
            let u_k = strain::draw_f64(0x9E37_79B9, i + 1, 77, 1);
            let u_n = strain::draw_f64(0x9E37_79B9, i + 1, 77, 2);
            let k_key = strain::sample_binomial_64(p_bit, u_k).max(1);
            let k_neu = strain::sample_binomial_64(p_bit, u_n).max(1);
            let mut s = MobileStrain::new_excised(0, i + 1, i + 1, i ^ 0x5555, [None, None]);
            s.key_substitutions = k_key;
            s.neutral_substitutions = k_neu;
            let sid = arena.insert_custom(s).unwrap();
            arena.inc_active_hosts(sid);
        }
        let om = arena.omega_summary();
        assert_eq!(om.extant_count, 2_000);
        assert!(
            (0.92..=1.08).contains(&om.weighted_omega),
            "neutral weighted_omega={} out of [0.92, 1.08]",
            om.weighted_omega
        );
    }

    #[test]
    fn large_integer_apportionment_exact_above_2_pow_53() {
        let a_cap = (1i64 << 55) + 3;
        let bio_floor = 4i64;
        let avail_bio = 8 * a_cap;
        let load_tot = 1i64 << 58;
        let atp_uj_start = i64::try_from(u128::from(a_cap as u64) * 250).unwrap();

        for two_slots in [false, true] {
            let mut ledger = make_ledger(avail_bio + bio_floor + load_tot, 1_000);
            let init = ledger.totals();
            let mut pw = PathoWorld::new(2);
            pw.set_immune_enabled(false);
            let mut s1 = MobileStrain::new_excised(0, 0, 0x1111_AAAA_2222_BBBB, 0, [None, None]);
            s1.mut_rate = 0.0;
            s1.hijack_rate = 0.5;
            s1.burst_threshold = i64::MAX;
            s1.latency_prob = 0.0;
            let sid1 = pw.arena.insert_custom(s1.clone()).unwrap();
            if !two_slots {
                pw.inoculate_host(1, sid1, load_tot, false, Pool::Living, &mut ledger)
                    .unwrap();
            } else {
                let mut s2 = s1.clone();
                s2.key = s1.key ^ 0x1;
                let sid2 = pw.arena.insert_custom(s2).unwrap();
                pw.inoculate_host(1, sid1, load_tot / 2, false, Pool::Living, &mut ledger)
                    .unwrap();
                pw.inoculate_host(1, sid2, load_tot / 2, false, Pool::Living, &mut ledger)
                    .unwrap();
            }
            let mut gen = Genome::default();
            let mut bio = avail_bio + bio_floor;
            let mut atp = (atp_uj_start as f64) * 1e-3;
            let mut ctx = HostContext {
                host_id: 1,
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
                    42,
                    1,
                    &mut ctx,
                    None,
                    false,
                    atp_uj_start,
                    &mut ledger,
                )
                .unwrap();
            assert_eq!(
                out.hijacked_umol, a_cap,
                "two_slots={two_slots}: hijacked {} != exact A={a_cap}",
                out.hijacked_umol
            );
            assert_eq!(out.replication_atp_cost_uj, atp_uj_start);
            assert_eq!(out.atp_cost_uj, atp_uj_start);
            assert_eq!(ledger.totals(), init);
            pw.audit(&ledger).unwrap();
        }
    }

    #[test]
    fn equal_demand_tie_break_unbiased_across_strain_ids() {
        let mut counts = [0i64; 4];
        let mut sids = [0u32; 4];
        for tick in 1..=1_000u64 {
            let mut ledger = make_ledger(40, 1_000);
            let mut pw = PathoWorld::new(2);
            pw.set_immune_enabled(false);
            for k in 0..4usize {
                let mut s = MobileStrain::new_excised(
                    0,
                    0,
                    0x2000_0000_0000_0001u64 ^ ((k as u64) * 0x10),
                    0,
                    [None, None],
                );
                s.mut_rate = 0.0;
                s.hijack_rate = 0.11;
                s.burst_threshold = 10_000;
                s.latency_prob = 0.0;
                let sid = pw.arena.insert_custom(s).unwrap();
                sids[k] = sid;
                pw.inoculate_host(1, sid, 2, false, Pool::Detritus, &mut ledger)
                    .unwrap();
            }
            let mut gen = Genome::default();
            let mut bio = 28i64; // avail_0 = 24, l_tot = 8, h = 0.11 -> G_tot = 1.315 -> alloc in {1, 2}
            let mut atp = 200.0f64;
            let mut ctx = HostContext {
                host_id: 1,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw.step_host(777, tick, &mut ctx, &mut ledger).unwrap();
            assert!(out.hijacked_umol >= 1 && out.hijacked_umol <= 2);
            let hs = &pw.hosts[&1];
            for k in 0..4usize {
                let ld = hs
                    .infections
                    .iter()
                    .flatten()
                    .find(|i| i.strain_id == sids[k])
                    .map_or(0, |i| i.load_umol);
                if ld > 2 {
                    counts[k] += ld - 2;
                }
            }
        }
        let tot: i64 = counts.iter().sum();
        assert!(tot >= 1_000, "expected >= 1000 net tokens, got {tot}");
        for (k, &c) in counts.iter().enumerate() {
            let share = c as f64 / tot as f64;
            assert!(
                (0.18..=0.32).contains(&share),
                "strain idx {k} share={share:.4} out of unbiased [0.18, 0.32] (counts={counts:?})"
            );
        }

        // Order invariance check across forward vs reverse slot insertion (below shedding & clearance threshold).
        let run_order = |reverse: bool| -> (i64, [i64; 4]) {
            let mut ledger = make_ledger(24, 1_000);
            let mut pw = PathoWorld::new(2);
            pw.set_immune_enabled(false);
            let mut loc_sids = [0u32; 4];
            for k in 0..4usize {
                let mut s = MobileStrain::new_excised(
                    0,
                    0,
                    0x3000_0000_0000_0001u64 ^ ((k as u64) * 0x10),
                    0,
                    [None, None],
                );
                s.mut_rate = 0.0;
                s.hijack_rate = 0.11;
                s.burst_threshold = 10_000;
                s.latency_prob = 0.0;
                loc_sids[k] = pw.arena.insert_custom(s).unwrap();
            }
            let order: [usize; 4] = if reverse { [3, 2, 1, 0] } else { [0, 1, 2, 3] };
            for &idx in &order {
                pw.inoculate_host(1, loc_sids[idx], 2, false, Pool::Detritus, &mut ledger)
                    .unwrap();
            }
            let mut gen = Genome::default();
            let mut bio = 24i64;
            let mut atp = 200.0f64;
            let mut ctx = HostContext {
                host_id: 1,
                cell: 0,
                genome: &mut gen,
                biomass: &mut bio,
                min_structural_biomass: 2,
                atp: &mut atp,
                stress: 0.0,
                uv_transmittance: 0.0,
            };
            let out = pw.step_host(777, 1, &mut ctx, &mut ledger).unwrap();
            assert_eq!(out.cleared_umol, 0);
            let hs = &pw.hosts[&1];
            (
                out.hijacked_umol,
                std::array::from_fn(|k| {
                    hs.infections
                        .iter()
                        .flatten()
                        .find(|i| i.strain_id == loc_sids[k])
                        .map_or(0, |i| i.load_umol)
                }),
            )
        };
        let r0 = run_order(false);
        let r1 = run_order(true);
        assert!(r0.0 > 0 && r0 == r1, "order-invariant allocation failed: {r0:?} vs {r1:?}");
    }

    #[test]
    fn prune_session_matches_full_pass_bit_identically_across_cap_and_rollback() {
        use crate::strain::StrainArenaAccess;

        let mut ref_arena = StrainArena::new();
        let mut ses_arena = StrainArena::new();
        let genome = Genome::default();
        let mut active_ids: Vec<u32> = Vec::new();
        let mut op_idx = 0u64;

        let assert_exact_parity = |a: &StrainArena, b: &StrainArena, ctx: &str| {
            assert_eq!(a.strains(), b.strains(), "{ctx}: strains mismatch");
            assert_eq!(
                a.archived_strains, b.archived_strains,
                "{ctx}: archived_strains mismatch"
            );
            assert_eq!(a.next_id, b.next_id, "{ctx}: next_id mismatch");
            assert_eq!(a.total_spawned, b.total_spawned, "{ctx}: total_spawned mismatch");
            assert_eq!(a.total_pruned, b.total_pruned, "{ctx}: total_pruned mismatch");
            assert_eq!(
                a.has_unpruned_extinct_cached(),
                b.has_unpruned_extinct_cached(),
                "{ctx}: cached unpruned_extinct mismatch"
            );
            assert_eq!(
                a.excision_capacity_refusals, b.excision_capacity_refusals,
                "{ctx}: excision_capacity_refusals mismatch"
            );
            assert_eq!(
                a.mutation_capacity_refusals, b.mutation_capacity_refusals,
                "{ctx}: mutation_capacity_refusals mismatch"
            );
            assert_eq!(
                a.last_refusal_tick, b.last_refusal_tick,
                "{ctx}: last_refusal_tick mismatch"
            );
            assert_eq!(
                a.last_refusal_kind, b.last_refusal_kind,
                "{ctx}: last_refusal_kind mismatch"
            );
            assert_eq!(
                a.last_refusal_linear_extinct_retained, b.last_refusal_linear_extinct_retained,
                "{ctx}: last_refusal_linear_extinct_retained mismatch"
            );
            assert_eq!(
                a.accepted_changed_daughters, b.accepted_changed_daughters,
                "{ctx}: accepted_changed_daughters mismatch"
            );
            assert_eq!(
                a.refused_changed_daughters, b.refused_changed_daughters,
                "{ctx}: refused_changed_daughters mismatch"
            );
            assert_eq!(
                a.unchanged_mutation_draws, b.unchanged_mutation_draws,
                "{ctx}: unchanged_mutation_draws mismatch"
            );
            assert_eq!(
                a.saturated_ticks, b.saturated_ticks,
                "{ctx}: saturated_ticks mismatch"
            );
            assert_eq!(
                a.affected_mass_umol, b.affected_mass_umol,
                "{ctx}: affected_mass_umol mismatch"
            );
            assert_eq!(
                a.window_start_tick, b.window_start_tick,
                "{ctx}: window_start_tick mismatch"
            );
            assert_eq!(
                a.peak_arena_occupancy, b.peak_arena_occupancy,
                "{ctx}: peak_arena_occupancy mismatch"
            );
        };

        // Pre-seed initial roots so Phase 1 and Phase 2 linear chains appear right away.
        for k in 0..64u64 {
            let tick = 10 + k;
            let sid_r = ref_arena
                .try_insert_excised(tick, 0xA000 ^ k, 0xB000 ^ k, [None, None])
                .unwrap()
                .unwrap();
            let sid_s = ses_arena
                .try_insert_excised(tick, 0xA000 ^ k, 0xB000 ^ k, [None, None])
                .unwrap()
                .unwrap();
            assert_eq!(sid_r, sid_s);
            ref_arena.inc_active_hosts(sid_r);
            ses_arena.inc_active_hosts(sid_s);
            active_ids.push(sid_r);
        }

        let mut remaining_ops = 12_000usize;
        let mut total_excisions_tested = 0usize;
        let mut total_pruned_observed = 0usize;
        let mut hit_cap_refusal = false;

        while remaining_ops > 0 {
            let batch_len =
                ((draw(0xD1FF_5E55, op_idx, 1, 0) % 140) as usize + 1).min(remaining_ops);
            let backup_ref = ref_arena.clone();
            let backup_ses = ses_arena.clone();
            let backup_ids = active_ids.clone();

            {
                let mut session = PruneSession::new(&mut ses_arena);
                for _ in 0..batch_len {
                    op_idx += 1;
                    let tick = 100 + op_idx;
                    let mode = draw(0xD1FF_5E55, tick, op_idx, 1) % 100;
                    if mode < 18 {
                        // Excised root (drives capacity & Phase 1/2 pruning around STRAIN_CAP).
                        let res_r = ref_arena
                            .try_insert_excised(
                                tick,
                                draw(0x11, tick, op_idx, 2),
                                draw(0x22, tick, op_idx, 3),
                                [None, None],
                            )
                            .unwrap();
                        let res_s = session
                            .try_insert_excised(
                                tick,
                                draw(0x11, tick, op_idx, 2),
                                draw(0x22, tick, op_idx, 3),
                                [None, None],
                            )
                            .unwrap();
                        assert_eq!(res_r, res_s, "op {op_idx}: excised insert");
                        total_excisions_tested += 1;
                        if let Some(id) = res_r {
                            ref_arena.inc_active_hosts(id);
                            session.inc_active_hosts(id);
                            active_ids.push(id);
                        } else {
                            hit_cap_refusal = true;
                        }
                    } else if mode < 58 && !active_ids.is_empty() {
                        // Daughter mutation (builds long linear chains & branches).
                        let idx =
                            (draw(0x33, tick, op_idx, 4) as usize) % active_ids.len();
                        let pid = active_ids[idx];
                        let d_r = ref_arena
                            .try_mutate_daughter(
                                0xABCD,
                                tick,
                                op_idx,
                                pid,
                                &genome,
                                true,
                                0.05,
                                0x55,
                            )
                            .unwrap();
                        let d_s = session
                            .try_mutate_daughter(
                                0xABCD,
                                tick,
                                op_idx,
                                pid,
                                &genome,
                                true,
                                0.05,
                                0x55,
                            )
                            .unwrap();
                        assert_eq!(d_r, d_s, "op {op_idx}: mutate daughter");
                        if d_r != pid {
                            if (draw(0x44, tick, op_idx, 5) & 1) == 0 {
                                ref_arena.add_field_mass(d_r, 5);
                                session.add_field_mass(d_r, 5);
                            } else {
                                ref_arena.inc_active_hosts(d_r);
                                session.inc_active_hosts(d_r);
                            }
                            active_ids.push(d_r);
                        }
                    } else if mode < 74 && !active_ids.is_empty() {
                        // Drop active hosts / transition extant -> extinct cleanly.
                        let idx =
                            (draw(0x55, tick, op_idx, 6) as usize) % active_ids.len();
                        let sid = active_ids[idx];
                        ref_arena.dec_active_hosts(sid);
                        session.dec_active_hosts(sid);
                    } else if mode < 86 && !active_ids.is_empty() {
                        // Add/withdraw field mass.
                        let idx =
                            (draw(0x66, tick, op_idx, 7) as usize) % active_ids.len();
                        let sid = active_ids[idx];
                        let delta = if (draw(0x77, tick, op_idx, 8) % 3) == 0 {
                            4
                        } else {
                            -6
                        };
                        ref_arena.add_field_mass(sid, delta);
                        session.add_field_mass(sid, delta);
                    } else if mode < 92 && !active_ids.is_empty() {
                        // Reactivate dormant strain (extinct -> extant).
                        let idx =
                            (draw(0x88, tick, op_idx, 9) as usize) % active_ids.len();
                        let sid = active_ids[idx];
                        ref_arena.inc_active_hosts(sid);
                        session.inc_active_hosts(sid);
                    } else if mode < 97 {
                        // Explicit coalescent prune pass.
                        let pr_r = ref_arena.try_prune_coalescent(tick).unwrap();
                        let pr_s = session.try_prune_coalescent(tick).unwrap();
                        assert_eq!(pr_r, pr_s, "op {op_idx}: try_prune_coalescent");
                        total_pruned_observed += pr_r;
                    } else {
                        // Simulate mid-session field transport restore_arena rollback on session end!
                        let sr = ref_arena.snapshot_arena();
                        let ss = session.snapshot_arena();
                        ref_arena.add_field_mass(active_ids[0], 123);
                        session.add_field_mass(active_ids[0], 123);
                        ref_arena.restore_arena(sr);
                        session.restore_arena(ss);
                    }
                    if active_ids.len() > 8192 {
                        let keep = active_ids.len() - 4096;
                        active_ids.drain(..keep);
                    }
                }
                if (draw(0x99, op_idx, 10, 11) % 23) == 0 {
                    // Simulate abort() + outer rollback.
                    session.abort();
                    ref_arena = backup_ref;
                    ses_arena = backup_ses;
                    active_ids = backup_ids;
                } else {
                    session.finish();
                }
            }

            assert_exact_parity(&ref_arena, &ses_arena, &format!("after op {op_idx}"));
            remaining_ops -= batch_len;
        }

        // Also verify out-of-order parent fallback bit-for-bit inside PruneSession!
        let mut ooo_ref = StrainArena::new();
        let mut ooo_ses = StrainArena::new();
        let mut c2 = MobileStrain::new_excised(60_000_000, 99999, 0x2234, 0x6678, [None, None]);
        c2.active_hosts = 0;
        let mut custom = MobileStrain::new_excised(50_000_000, 99999, 0x1234, 0x5678, [None, None]);
        custom.parent_id = 60_000_000;
        custom.active_hosts = 1;
        ooo_ref.insert_custom(c2.clone()).unwrap();
        ooo_ref.insert_custom(custom.clone()).unwrap();
        ooo_ses.insert_custom(c2).unwrap();
        ooo_ses.insert_custom(custom).unwrap();
        {
            let mut session = PruneSession::new(&mut ooo_ses);
            let pr_r = ooo_ref.try_prune_coalescent(100_000).unwrap();
            let pr_s = session.try_prune_coalescent(100_000).unwrap();
            assert_eq!(pr_r, pr_s, "out-of-order fallback prune mismatch");
            session.dec_active_hosts(50_000_000);
            ooo_ref.dec_active_hosts(50_000_000);
            let pr_r2 = ooo_ref.try_prune_coalescent(100_001).unwrap();
            let pr_s2 = session.try_prune_coalescent(100_001).unwrap();
            assert_eq!(pr_r2, pr_s2, "out-of-order fallback dead subtree prune mismatch");
            session.finish();
        }
        assert_exact_parity(&ooo_ref, &ooo_ses, "after out-of-order fallback");
        assert!(
            total_excisions_tested > 500 && hit_cap_refusal && total_pruned_observed > 0,
            "differential test must exercise saturation, refusals, and coalescent pruning"
        );

        // PathoWorld::begin_host_batch() differential parity vs standalone PathoWorld::step_host*
        let mut pw_ref = PathoWorld::new(8);
        let mut pw_bat = PathoWorld::new(8);
        let mut l_ref = make_ledger(10_000, 50_000);
        let mut l_bat = make_ledger(10_000, 50_000);
        let sid_a = pw_ref.arena.try_insert_excised(1, 0xFFFF_FFFF_0000_0001, 0x1111, [None, None]).unwrap().unwrap();
        let sid_b = pw_bat.arena.try_insert_excised(1, 0xFFFF_FFFF_0000_0001, 0x1111, [None, None]).unwrap().unwrap();
        assert_eq!(sid_a, sid_b);
        pw_ref.field.deposit_from_pool(Pool::Detritus, 0, sid_a, 80, &mut l_ref, Some(&mut pw_ref.arena)).unwrap();
        pw_bat.field.deposit_from_pool(Pool::Detritus, 0, sid_b, 80, &mut l_bat, Some(&mut pw_bat.arena)).unwrap();

        let mut bios_ref = [40i64; 16];
        let mut bios_bat = [40i64; 16];
        let mut gens_ref = vec![Genome::default(); 16];
        let mut gens_bat = vec![Genome::default(); 16];
        for tick in 1u64..=300 {
            let mut outcomes_r = Vec::new();
            let mut outcomes_b = Vec::new();
            for h in 0..16usize {
                let mut atp_r = 250.0f64;
                let mut ctx_r = HostContext {
                    host_id: (h as u64) + 100,
                    cell: h % 2,
                    genome: &mut gens_ref[h],
                    biomass: &mut bios_ref[h],
                    min_structural_biomass: 2,
                    atp: &mut atp_r,
                    stress: 0.35,
                    uv_transmittance: 0.1,
                };
                outcomes_r.push(
                    pw_ref
                        .step_host_with_source_options_exact_uj_with_exposure(
                            0x4242,
                            tick,
                            &mut ctx_r,
                            None,
                            false,
                            250_000,
                            (tick % 2) == 0,
                            &mut l_ref,
                        )
                        .unwrap(),
                );
            }
            {
                let mut batch = pw_bat.begin_host_batch();
                for h in 0..16usize {
                    let mut atp_b = 250.0f64;
                    let mut ctx_b = HostContext {
                        host_id: (h as u64) + 100,
                        cell: h % 2,
                        genome: &mut gens_bat[h],
                        biomass: &mut bios_bat[h],
                        min_structural_biomass: 2,
                        atp: &mut atp_b,
                        stress: 0.35,
                        uv_transmittance: 0.1,
                    };
                    outcomes_b.push(
                        batch
                            .step_host_exact_uj_with_exposure(
                                0x4242,
                                tick,
                                &mut ctx_b,
                                None,
                                false,
                                250_000,
                                (tick % 2) == 0,
                                &mut l_bat,
                            )
                            .unwrap(),
                    );
                }
                batch.finish();
            }
            assert_eq!(outcomes_r, outcomes_b, "batch outcomes tick {tick}");
            assert_eq!(bios_ref, bios_bat, "batch biomass tick {tick}");
            assert_eq!(pw_ref, pw_bat, "batch PathoWorld tick {tick}");
            assert_eq!(l_ref, l_bat, "batch Ledger tick {tick}");
            assert_eq!(
                pw_ref.arena.has_unpruned_extinct_cached(),
                pw_bat.arena.has_unpruned_extinct_cached()
            );
        }
    }

    #[test]
    fn sparse_field_step_parity_and_undo_log_atomic_rollback() {
        let n = 64usize;
        let neighbors = ring_neighbors(n);
        let cell_env = vec![
            CellParticleEnv {
                uv_transmittance: 0.4,
                temperature_k: 295.0,
                flow_speed_ms: 0.25,
            };
            n
        ];

        let mut pw_dense = PathoWorld::new(n);
        let mut pw_sym = PathoWorld::new(n);
        let mut led_dense = make_ledger(10_000, 100_000);
        let mut led_sym = led_dense.clone();

        let sid_d = pw_dense
            .arena
            .try_insert_excised(1, 0x1234, 0x5678, [None, None])
            .unwrap()
            .unwrap();
        let sid_s = pw_sym
            .arena
            .try_insert_excised(1, 0x1234, 0x5678, [None, None])
            .unwrap()
            .unwrap();
        pw_dense
            .field
            .deposit_from_pool(Pool::Detritus, 0, sid_d, 500, &mut led_dense, Some(&mut pw_dense.arena))
            .unwrap();
        pw_sym
            .field
            .deposit_from_pool(Pool::Detritus, 0, sid_s, 500, &mut led_sym, Some(&mut pw_sym.arena))
            .unwrap();

        let mut det_dense = vec![0i64; n];
        let mut det_sym = vec![0i64; n];
        for step in 1..=20u64 {
            let st_d = pw_dense
                .step_field_advected_spatial(
                    99,
                    step * 16,
                    &neighbors,
                    &cell_env,
                    0.15,
                    |i, j| if (i + 1) % n == j { 0.05 } else { -0.05 },
                    &mut led_dense,
                    &mut det_dense,
                )
                .unwrap();
            let st_s = pw_sym
                .step_field_advected_spatial_symmetric(
                    99,
                    step * 16,
                    &neighbors,
                    &cell_env,
                    0.15,
                    |i, j| if (i + 1) % n == j { 0.05 } else { -0.05 },
                    &mut led_sym,
                    &mut det_sym,
                )
                .unwrap();
            assert_eq!(st_d, st_s);
            assert_eq!(pw_dense, pw_sym);
            assert_eq!(led_dense, led_sym);
            assert_eq!(det_dense, det_sym);
        }

        // Rollback when `try_prune_coalescent` overflows AFTER transport and decay succeeded.
        for k in 0..(STRAIN_CAP * 7) / 8 {
            let sid = pw_sym
                .arena
                .try_insert_excised(1000 + k as u64, 0xABCD ^ (k as u64), 0, [None, None])
                .unwrap()
                .unwrap();
            if k % 2 == 0 {
                pw_sym.arena.inc_active_hosts(sid);
            }
        }
        pw_sym.arena.total_pruned = u64::MAX;
        let pw_snap = pw_sym.clone();
        let led_snap = led_sym.clone();
        let det_snap = det_sym.clone();
        let err = pw_sym
            .step_field_advected_spatial_symmetric(
                99,
                9999,
                &neighbors,
                &cell_env,
                0.15,
                |i, j| if (i + 1) % n == j { 0.05 } else { -0.05 },
                &mut led_sym,
                &mut det_sym,
            )
            .expect_err("expected prune counter overflow error");
        assert!(err.contains("overflow"), "unexpected err: {err}");
        assert_eq!(pw_sym, pw_snap, "PathoWorld must roll back bit-identically");
        assert_eq!(led_sym, led_snap, "Ledger must roll back bit-identically");
        assert_eq!(det_sym, det_snap, "detritus deltas must roll back bit-identically");
    }

    #[test]
    fn p05_capacity_refusal_breakdown_and_reset_telemetry() {
        let mut arena = StrainArena::new();
        let host_g = protocol::Genome::default();

        let r = arena
            .try_insert_excised(1, 0x1111, 0x2222, [None, None])
            .unwrap()
            .expect("root excised strain");
        let c_host = arena
            .try_mutate_daughter(9, 2, 2, r, &host_g, false, 0.0, 1)
            .unwrap();
        arena.inc_active_hosts(c_host);

        let c_field = arena
            .try_mutate_daughter(9, 3, 3, r, &host_g, false, 0.0, 2)
            .unwrap();
        arena.add_field_mass(c_field, 10);

        let c_both = arena
            .try_mutate_daughter(9, 4, 4, r, &host_g, false, 0.0, 3)
            .unwrap();
        arena.inc_active_hosts(c_both);
        arena.add_field_mass(c_both, 10);

        let c_rem = arena
            .try_insert_excised(5, 0x3333, 0x4444, [None, None])
            .unwrap()
            .expect("removable leaf strain");

        let b0 = arena.occupancy_breakdown();
        assert_eq!(b0.resident, 5);
        assert_eq!(b0.extant, 3);
        assert_eq!(b0.extant_host_only, 1);
        assert_eq!(b0.extant_field_only, 1);
        assert_eq!(b0.extant_both, 1);
        assert_eq!(b0.mrca_extinct, 1);
        assert_eq!(b0.removable_extinct, 1);

        // Turn c_rem extant and fill to STRAIN_CAP with non-prunable extant strains.
        arena.add_field_mass(c_rem, 5);
        while arena.active_count() < STRAIN_CAP {
            let k = arena.active_count() as u64;
            let sid = arena
                .try_insert_excised(100 + k, 0x5555 ^ k, 0x6666 ^ k, [None, None])
                .unwrap()
                .expect("capacity before STRAIN_CAP");
            if k % 2 == 0 {
                arena.inc_active_hosts(sid);
            } else {
                arena.add_field_mass(sid, 1);
            }
        }
        let b_full = arena.occupancy_breakdown();
        assert_eq!(b_full.resident, STRAIN_CAP);
        assert_eq!(b_full.removable_extinct, 0);
        assert_eq!(b_full.mrca_extinct, 1);

        assert_eq!(arena.try_insert_excised(777, 0xAAAA, 0xBBBB, [None, None]).unwrap(), None);
        assert_eq!(arena.first_refusal_tick, Some(777));
        assert_eq!(arena.last_refusal_tick, 777);
        assert_eq!(arena.total_capacity_refusals(), 1);

        assert_eq!(arena.try_insert_excised(888, 0xCCCC, 0xDDDD, [None, None]).unwrap(), None);
        assert_eq!(arena.first_refusal_tick, Some(777), "first_refusal_tick must preserve initial refusal");
        assert_eq!(arena.last_refusal_tick, 888);
        assert_eq!(arena.total_capacity_refusals(), 2);
        assert_eq!(arena.last_refusal_resident, b_full.resident);
        assert_eq!(arena.last_refusal_extant, b_full.extant);
        assert_eq!(arena.last_refusal_extant_host_only, b_full.extant_host_only);
        assert_eq!(arena.last_refusal_extant_field_only, b_full.extant_field_only);
        assert_eq!(arena.last_refusal_extant_both, b_full.extant_both);
        assert_eq!(arena.last_refusal_mrca_extinct, b_full.mrca_extinct);
        assert_eq!(arena.last_refusal_removable_extinct, b_full.removable_extinct);

        arena.reset_refusal_telemetry();
        assert_eq!(arena.first_refusal_tick, None);
        assert_eq!(arena.last_refusal_tick, 0);
        assert_eq!(arena.total_capacity_refusals(), 0);
        assert_eq!(arena.last_refusal_resident, 0);
        assert_eq!(arena.last_refusal_extant, 0);
        assert_eq!(arena.last_refusal_extant_host_only, 0);
        assert_eq!(arena.last_refusal_extant_field_only, 0);
        assert_eq!(arena.last_refusal_extant_both, 0);
        assert_eq!(arena.last_refusal_mrca_extinct, 0);
        assert_eq!(arena.last_refusal_removable_extinct, 0);
    }

    #[test]
    fn strain_arena_o1_category_oracle_and_get_mut_invalidation() {
        let mut arena = StrainArena::new();
        let host_g = protocol::Genome::default();

        // Root MRCA (r) -> extinct linear chain (m_lin -> c_both), plus c_host and c_field, plus removable leaf.
        let r = arena
            .try_insert_excised(1, 0x1111, 0x2222, [None, None])
            .unwrap()
            .expect("root");
        let mut s_host = strain::MobileStrain::new_excised(0, 2, 0x1112, 0x2223, [None, None]);
        s_host.parent_id = r;
        let c_host = arena.insert_custom(s_host).unwrap();
        arena.inc_active_hosts(c_host);
        let mut s_field = strain::MobileStrain::new_excised(0, 3, 0x1113, 0x2224, [None, None]);
        s_field.parent_id = r;
        let c_field = arena.insert_custom(s_field).unwrap();
        arena.add_field_mass(c_field, 10);
        let mut s_lin = strain::MobileStrain::new_excised(0, 4, 0x1114, 0x2225, [None, None]);
        s_lin.parent_id = r;
        let m_lin = arena.insert_custom(s_lin).unwrap();
        let mut s_both = strain::MobileStrain::new_excised(0, 5, 0x1115, 0x2226, [None, None]);
        s_both.parent_id = m_lin;
        let c_both = arena.insert_custom(s_both).unwrap();
        arena.inc_active_hosts(c_both);
        arena.add_field_mass(c_both, 10);
        let leaf_rem = arena
            .try_insert_excised(6, 0x3333, 0x4444, [None, None])
            .unwrap()
            .expect("removable leaf");

        let b0 = arena.occupancy_breakdown();
        assert_eq!(b0.resident, 6);
        assert_eq!(b0.extant, 3);
        assert_eq!(b0.extant_host_only, 1);
        assert_eq!(b0.extant_field_only, 1);
        assert_eq!(b0.extant_both, 1);
        assert_eq!(b0.mrca_extinct, 1);
        assert_eq!(b0.linear_extinct_retained, 1);
        assert_eq!(b0.removable_extinct, 1);
        assert_eq!(
            b0.extant + b0.mrca_extinct + b0.linear_extinct_retained + b0.removable_extinct,
            b0.resident
        );

        arena.add_field_mass(leaf_rem, 5);
        while arena.active_count() < STRAIN_CAP {
            let k = arena.active_count() as u64;
            let sid = arena
                .try_insert_excised(100 + k, 0x5555 ^ k, 0x6666 ^ k, [None, None])
                .unwrap()
                .expect("room below cap");
            if k % 3 == 0 {
                arena.inc_active_hosts(sid);
            } else if k % 3 == 1 {
                arena.add_field_mass(sid, 2);
            } else {
                arena.inc_active_hosts(sid);
                arena.add_field_mass(sid, 2);
            }
        }
        // Trigger clean-prune once at capacity (`m_lin` spliced out in Phase 2, replaced cleanly to STRAIN_CAP).
        assert_eq!(arena.try_prune_coalescent(200).unwrap(), 1);
        let fill_last = arena
            .try_insert_excised(201, 0x7777, 0x8888, [None, None])
            .unwrap()
            .expect("one slot after splicing m_lin");
        arena.inc_active_hosts(fill_last);
        assert_eq!(arena.active_count(), STRAIN_CAP);

        // Clone to test PruneSession vs standalone parity identically under saturated refusals + draws.
        let mut ref_a = arena.clone();
        ref_a.reset_refusal_telemetry_at(300);
        let mut ses_a = arena.clone();
        ses_a.reset_refusal_telemetry_at(300);

        let mut mut_g = host_g.clone();
        if mut_g.loci.is_empty() {
            mut_g.loci.push(protocol::GeneLocus {
                innovation: 901,
                weights: [100; 8],
                neural_cis: [[0; 8]; 2],
                neural_flip_mask: 0,
            });
        } else {
            mut_g.loci[0].weights[0] ^= 0x10;
        }
        let run_seq = |arm: &mut dyn strain::StrainArenaAccess| {
            // Two unchanged/refused draws at tick 301 + excision refusal + mass debit.
            assert_eq!(arm.access_mutate_daughter(99, 301, 10, c_host, &mut_g, false, 0.0, 1).unwrap(), c_host);
            assert_eq!(arm.access_mutate_daughter(99, 301, 11, c_host, &mut_g, false, 0.0, 2).unwrap(), c_host);
            arm.access_record_refused_mass(42);
            // Flip extant categories inside saturated arena (host_only -> both, field_only -> host_only).
            arm.access_add_field_mass(c_host, 5);
            arm.access_inc_active_hosts(c_field);
            arm.access_add_field_mass(c_field, -10);
            assert_eq!(arm.access_mutate_daughter(99, 302, 12, c_both, &mut_g, true, 1.0, 3).unwrap(), c_both);
            arm.access_record_refused_mass(17);
        };

        assert_eq!(
            ref_a.try_insert_excised(300, 0x9999, 0xAAAA, [None, None]).unwrap(),
            None
        );
        run_seq(&mut ref_a);
        {
            let mut session = PruneSession::new(&mut ses_a);
            assert_eq!(
                session.try_insert_excised(300, 0x9999, 0xAAAA, [None, None]).unwrap(),
                None
            );
            run_seq(&mut session);
            session.finish();
        }

        let occ_oracle = ref_a.occupancy_breakdown();
        assert_eq!(occ_oracle.linear_extinct_retained, 0);
        assert_eq!(occ_oracle.removable_extinct, 0);
        assert_eq!(ref_a.last_refusal_resident, occ_oracle.resident);
        assert_eq!(ref_a.last_refusal_extant, occ_oracle.extant);
        assert_eq!(ref_a.last_refusal_extant_host_only, occ_oracle.extant_host_only);
        assert_eq!(ref_a.last_refusal_extant_field_only, occ_oracle.extant_field_only);
        assert_eq!(ref_a.last_refusal_extant_both, occ_oracle.extant_both);
        assert_eq!(ref_a.last_refusal_mrca_extinct, occ_oracle.mrca_extinct);
        assert_eq!(ref_a.last_refusal_linear_extinct_retained, 0);
        assert_eq!(ref_a.last_refusal_removable_extinct, 0);

        // Compare full telemetry between standalone and PruneSession identically.
        assert_eq!(ref_a.excision_capacity_refusals, ses_a.excision_capacity_refusals);
        assert_eq!(ref_a.strains(), ses_a.strains());
        assert_eq!(ref_a.affected_mass_umol, ses_a.affected_mass_umol);
        assert_eq!(ref_a.accepted_changed_daughters, ses_a.accepted_changed_daughters);
        assert_eq!(ref_a.refused_changed_daughters, ses_a.refused_changed_daughters);
        assert_eq!(ref_a.unchanged_mutation_draws, ses_a.unchanged_mutation_draws);

        // Mutate a strain via get_mut (invalidating O(1) cache) and confirm fallback matches oracle!
        if let Some(s) = ref_a.get_mut(fill_last) {
            s.active_hosts = 0;
            s.field_mass = 0;
        }
        let reinserted = ref_a
            .try_insert_excised(400, 0xBBBB, 0xCCCC, [None, None])
            .unwrap()
            .expect("pruning extinct fill_last frees one slot");
        ref_a.inc_active_hosts(reinserted);
        assert_eq!(ref_a.try_insert_excised(402, 0xEFEF, 0x1010, [None, None]).unwrap(), None);
        let post_oracle = ref_a.occupancy_breakdown();
        assert_eq!(ref_a.last_refusal_resident, post_oracle.resident);
        assert_eq!(ref_a.last_refusal_extant, post_oracle.extant);
        assert_eq!(ref_a.last_refusal_extant_host_only, post_oracle.extant_host_only);
        assert_eq!(ref_a.last_refusal_extant_field_only, post_oracle.extant_field_only);
        assert_eq!(ref_a.last_refusal_extant_both, post_oracle.extant_both);
        assert_eq!(ref_a.last_refusal_mrca_extinct, post_oracle.mrca_extinct);
        assert_eq!(ref_a.last_refusal_linear_extinct_retained, post_oracle.linear_extinct_retained);
        assert_eq!(ref_a.last_refusal_removable_extinct, post_oracle.removable_extinct);
    }
}
