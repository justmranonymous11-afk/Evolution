//! Host intracellular infection state, 8-slot adaptive pattern memory, autoimmunity,
//! stress-excised latency, horizontal gene transduction, and commensal microbiome.

use crate::affinity::{
    best_binding_affinity, host_catalytic_efficiencies, infection_probability, is_self_reactive,
    memory_affinity, DEFAULT_CATALYTIC_OPTIMA,
};
use crate::field::ParticleField;
use crate::strain::{draw_f64, flip_k_bits, StrainArena, DEFAULT_PACKAGE_PROB};
use protocol::chemistry::{Ledger, Pool, Species};
use protocol::{draw, DeathCause, GeneLocus, Genome};
use serde::{Deserialize, Serialize};

/// Maximum concurrent active/latent infections per host.
pub const MAX_HOST_INFECTIONS: usize = 4;

/// Number of 64-bit adaptive pattern-memory receptor slots per host.
pub const MEMORY_SLOTS: usize = 8;

/// Number of commensal microbiome guild slots per host.
pub const MICROBIOME_SLOTS: usize = 4;

/// Minimum residual host biomass kept intact during non-rupture viral hijacking.
pub const MIN_HOST_BIOMASS: i64 = 4;

/// Host biomass at or below which viral lysis or autoimmunity is flagged lethal.
pub const LETHAL_BIOMASS_THRESHOLD: i64 = 8;

/// Default micromole packet mass excised de novo from host `Living` -> `Particles`.
pub const EXCISE_MASS_UMOL: i64 = 4;

/// Probability that carried cargo splices into host genome on infection entry.
pub const P_SPLICE_ENTRY: f64 = 0.25;

/// Probability that carried cargo splices into host genome upon infection clearance.
pub const P_SPLICE_CLEAR: f64 = 0.25;

/// Deterministic stochastic integer rounding of a non-negative real quantity `x`.
#[inline]
fn stoch_round(x: f64, u: f64) -> i64 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let whole = libm::floor(x) as i64;
    let frac = x - (whole as f64);
    if frac > 0.0 && u < frac {
        whole + 1
    } else {
        whole
    }
}

/// An intracellular mobile-element infection carried by a host organism.
///
/// `load_umol` is strictly accounted inside `Pool::Particles` (`Species::Organic`),
/// keeping host tissue (`Pool::Living`) and replicator particles (`Pool::Particles`)
/// as exact, non-overlapping `i64` ledger partitions.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActiveInfection {
    pub strain_id: u32,
    pub load_umol: i64,
    pub latent: bool,
    pub age_ticks: u32,
}

/// Per-host pathogen, adaptive pattern-memory, and commensal microbiome state.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct HostPathoState {
    pub infections: [Option<ActiveInfection>; MAX_HOST_INFECTIONS],
    pub memory: [u64; MEMORY_SLOTS],
    pub memory_strength: [f32; MEMORY_SLOTS],
    pub microbiome: [(u16, i64); MICROBIOME_SLOTS],
    pub immune_investment: f32,
    pub immune_enabled: bool,
    pub payload_enabled: bool,
    pub total_transductions: u64,
    pub clearance_events: u64,
    /// Exact 1-bit remainder (`0` or `1`) carried across clearances so 50% host salvage
    /// (`cleared / 2`) does not systematically round down chronic 1-umol clearances to 0%.
    #[serde(default)]
    pub clearance_salvage_rem: u8,
}

impl Default for HostPathoState {
    fn default() -> Self {
        Self {
            infections: [None; MAX_HOST_INFECTIONS],
            memory: [0u64; MEMORY_SLOTS],
            memory_strength: [0.0f32; MEMORY_SLOTS],
            microbiome: [(0u16, 0i64); MICROBIOME_SLOTS],
            immune_investment: 0.5,
            immune_enabled: true,
            payload_enabled: true,
            total_transductions: 0,
            clearance_events: 0,
            clearance_salvage_rem: 0,
        }
    }
}

impl HostPathoState {
    /// Creates a new uninfected host state with explicit global ablation flags.
    pub fn new(immune_investment: f32, immune_enabled: bool, payload_enabled: bool) -> Self {
        Self {
            immune_investment: immune_investment.clamp(0.0, 1.0),
            immune_enabled,
            payload_enabled,
            ..Self::default()
        }
    }

    /// Total intracellular replicator load (`Pool::Particles`) across all infection slots.
    #[inline]
    pub fn intracellular_mass(&self) -> i64 {
        self.infections
            .iter()
            .filter_map(|opt| opt.as_ref().map(|inf| inf.load_umol))
            .sum()
    }

    /// Total commensal microbiome mass (`Pool::Particles`) across all 4 guild slots.
    #[inline]
    pub fn microbiome_mass(&self) -> i64 {
        self.microbiome.iter().map(|&(_, m)| m).sum()
    }

    /// Total `Pool::Particles` mass owned by this host (intracellular + microbiome).
    #[inline]
    pub fn total_particle_mass(&self) -> i64 {
        self.intracellular_mass() + self.microbiome_mass()
    }

    /// Number of active/latent infections currently present on this host.
    #[inline]
    pub fn active_infection_count(&self) -> usize {
        self.infections.iter().filter(|o| o.is_some()).count()
    }

    /// Returns `true` if the host carries at least one infection (active or latent).
    #[inline]
    pub fn is_infected(&self) -> bool {
        self.infections.iter().any(|o| o.is_some())
    }

    /// Returns `true` if the host has any non-zero adaptive memory strength.
    #[inline]
    pub fn has_any_memory(&self) -> bool {
        self.memory_strength.iter().any(|&s| s > 0.0)
    }

    /// Returns `true` if the host already harbors `strain_id`.
    #[inline]
    pub fn has_strain(&self, strain_id: u32) -> bool {
        self.infections
            .iter()
            .any(|o| matches!(o, Some(inf) if inf.strain_id == strain_id))
    }

    /// Competitive exclusion multiplier in `(0.0, 1.0]` conferred by commensal microbiome.
    #[inline]
    pub fn competitive_shield(&self) -> f64 {
        let m = self.microbiome_mass().max(0) as f64;
        1.0 / (1.0 + 0.025 * m)
    }

    /// Digestive / nutrient-extraction bonus in `[0.0, 0.35]` conferred by commensal microbiome.
    #[inline]
    pub fn microbiome_digestive_bonus(&self) -> f64 {
        let m = self.microbiome_mass().max(0) as f64;
        if m <= 0.0 {
            0.0
        } else {
            0.35 * (m / (m + 40.0))
        }
    }

    /// Finds the highest-affinity active memory slot with `memory_affinity > 0.5`.
    /// Returns `Some((slot_index, affinity * strength))`.
    pub fn best_memory_match(&self, strain_key: u64) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for s in 0..MEMORY_SLOTS {
            let strength = self.memory_strength[s];
            if strength <= 0.0 {
                continue;
            }
            let aff = memory_affinity(self.memory[s], strain_key);
            if aff > 0.5 {
                let eff = aff * (strength as f64);
                if best.map_or(true, |(_, cur)| eff > cur) {
                    best = Some((s, eff));
                }
            }
        }
        best
    }

    /// Imprints a noisy complement of `strain_key` into one of the 8 adaptive memory slots.
    pub fn imprint_memory(&mut self, seed: u64, tick: u64, host_id: u64, strain_key: u64) {
        // Somatic hypermutation noise: 0 bits (65%) or 1 bit (35%), keeping affinity >= 0.95.
        let base_key = !strain_key;
        let u_noise = draw_f64(seed, tick, host_id, 0x4E01);
        let slot_key = if u_noise < 0.35 {
            flip_k_bits(base_key, 1, seed, tick, host_id, 0x4E02)
        } else {
            base_key
        };

        // 1. Reinforce an already closely-matching slot if present.
        for s in 0..MEMORY_SLOTS {
            if self.memory_strength[s] > 0.0 && memory_affinity(self.memory[s], strain_key) > 0.75 {
                self.memory[s] = slot_key;
                self.memory_strength[s] = 1.0;
                return;
            }
        }
        // 2. Otherwise fill the first unoccupied slot.
        for s in 0..MEMORY_SLOTS {
            if self.memory_strength[s] <= 0.0 {
                self.memory[s] = slot_key;
                self.memory_strength[s] = 1.0;
                return;
            }
        }
        // 3. Otherwise overwrite the weakest memory slot (deterministic lowest-index tie-break).
        let mut min_idx = 0usize;
        for s in 1..MEMORY_SLOTS {
            if self.memory_strength[s] < self.memory_strength[min_idx] {
                min_idx = s;
            }
        }
        self.memory[min_idx] = slot_key;
        self.memory_strength[min_idx] = 1.0;
    }

    /// Adds `mass_umol` of commensal symbiont guild `guild_id` (caller handles ledger transfer).
    pub fn add_microbiome_mass(&mut self, guild_id: u16, mass_umol: i64) -> Result<(), &'static str> {
        if guild_id == 0 || mass_umol < 0 {
            return Err("invalid microbiome guild or mass");
        }
        if mass_umol == 0 {
            return Ok(());
        }
        for slot in &mut self.microbiome {
            if slot.0 == guild_id {
                slot.1 = slot.1.checked_add(mass_umol).ok_or("microbiome overflow")?;
                return Ok(());
            }
        }
        for slot in &mut self.microbiome {
            if slot.0 == 0 || slot.1 == 0 {
                *slot = (guild_id, mass_umol);
                return Ok(());
            }
        }
        Err("host microbiome slots full")
    }
}

/// Mutable view of a host organism passed from `sim-life` / `sim-world` into `sim-patho`.
pub struct HostContext<'a> {
    pub host_id: u64,
    pub cell: usize,
    pub genome: &'a mut Genome,
    /// Host organic tissue mass in micromols (`Pool::Living`, `Species::Organic`).
    pub biomass: &'a mut i64,
    /// Structural host organic biomass floor (`NODE_MASS * max(nodes, 1)`).
    pub min_structural_biomass: i64,
    /// Host ATP energy reserve (debited by viral hijacking, immune expansion, and autoimmunity).
    pub atp: &'a mut f64,
    /// Host physiological stress in `[0.0, 1.0]` (starvation, hypoxia, thermal).
    pub stress: f32,
    /// Local cell UV transmittance in `[0.0, 1.0]`.
    pub uv_transmittance: f32,
}

/// Per-tick biological outcomes returned to `sim-world` / `sim-life` after stepping a host.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostStepOutcome {
    pub hijacked_umol: i64,
    pub shed_umol: i64,
    pub cleared_umol: i64,
    pub autoimmune_loss_umol: i64,
    pub rupture_loss_umol: i64,
    pub salvaged_umol: i64,
    pub detritus_delta: i64,
    /// Host-derived non-overflow detritus (`autoimmune`, `rupture`, `clearance_debris`, `microbiome`, missing-strain cleanup)
    /// routed spatially at the host's 3D position by `sim-world`.
    pub host_detritus_umol: i64,
    /// Extracellular `ParticleField` slot-8 eviction overflow routed at cell resolution.
    pub field_overflow_umol: i64,
    pub atp_cost: f64,
    pub replication_atp_cost: f64,
    pub immune_atp_cost: f64,
    pub lysis_damage: f64,
    pub autoimmune_damage: f64,
    pub new_infections: u32,
    pub latent_excisions: u32,
    pub bursts: u32,
    pub clearances: u32,
    pub transductions: u32,
    pub lethal_cause: Option<DeathCause>,
    pub microbiome_digestive_bonus: f64,
    pub catalytic_efficiencies: [f64; 3],
}

#[inline]
fn debit_host_biomass(
    biomass: &mut i64,
    autotrophic_stock: &mut Option<&mut f64>,
    loss: i64,
) {
    if loss <= 0 {
        return;
    }
    let old = *biomass;
    *biomass = old - loss;
    if let Some(stock) = autotrophic_stock.as_deref_mut() {
        if old > 0 {
            let frac = (loss as f64 / old as f64).clamp(0.0, 1.0);
            *stock = (*stock * (1.0 - frac)).clamp(0.0, (*biomass).max(0) as f64);
        } else {
            *stock = 0.0;
        }
    }
}

/// Splices any carried `GeneLocus` cargo from a mobile element into `genome.loci`.
/// Keeps `genome.loci` bounded to `<= 16` loci and deterministically sorted by `innovation`.
/// Returns the number of newly spliced/modified loci.
pub fn splice_cargo_into_genome(genome: &mut Genome, cargo: &[Option<GeneLocus>; 2]) -> u32 {
    let mut spliced = 0u32;
    for locus in cargo.iter().flatten() {
        if let Some(existing) = genome
            .loci
            .iter_mut()
            .find(|l| l.innovation == locus.innovation)
        {
            if existing.weights != locus.weights {
                existing.weights = locus.weights;
                spliced += 1;
            }
            continue;
        }
        if genome.loci.len() < 16 {
            genome.loci.push(locus.clone());
            spliced += 1;
        } else if let Some((rep_idx, _)) = genome.loci.iter().enumerate().min_by_key(|(_, l)| {
            let energy: i64 = l.weights.iter().map(|&w| i64::from(w).abs()).sum();
            (energy, l.innovation)
        }) {
            genome.loci[rep_idx] = locus.clone();
            spliced += 1;
        }
    }
    if spliced > 0 {
        genome.loci.sort_by_key(|l| l.innovation);
    }
    spliced
}

/// Evaluates a normalized 8-dimensional expressed phenotype vector directly from `genome.loci`.
/// Changes causally whenever horizontal gene transduction splices a new `GeneLocus`.
pub fn expressed_trait_vector(genome: &Genome) -> [f64; 8] {
    let mut acc = [0.0f64; 8];
    for locus in &genome.loci {
        for (dst, &w) in acc.iter_mut().zip(&locus.weights) {
            *dst += f64::from(w) / 16_384.0;
        }
    }
    for v in &mut acc {
        *v = libm::tanh(*v);
    }
    acc
}

/// Steps one host through exposure, latency excision, hijacking, adaptive immune clearance,
/// autoimmunity, chronic shedding, burst/lysis, and horizontal transduction.
///
/// Maintains strict `i64` partition conservation between `Pool::Living` (`host.biomass`)
/// and `Pool::Particles` (`field.total_mass + host_state.total_particle_mass()`).
#[allow(clippy::too_many_arguments)]
pub fn step_host_state(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source(
        seed,
        tick,
        host_state,
        host,
        None,
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
    )
}

/// Source-aware variant of [`step_host_state`] that proportionally scales and bounds
/// optional `autotrophic_stock` across autoimmune, viral hijack, rupture, and salvage debits,
/// and enforces strict ATP affordability on viral hijacking.
#[allow(clippy::too_many_arguments)]
pub fn step_host_state_with_source(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    autotrophic_stock: Option<&mut f64>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source_mode(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock,
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        false,
    )
}

/// Paired-ablation variant of [`step_host_state_with_source`] allowing selection between
/// exact 1-bit remainder salvage (`legacy_truncating_salvage = false`, default) and
/// pre-D5 integer truncating salvage (`cleared / 2`).
#[allow(clippy::too_many_arguments)]
pub fn step_host_state_with_source_mode(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    autotrophic_stock: Option<&mut f64>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source_mode_opt(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock,
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        legacy_truncating_salvage,
        true,
    )
}

/// Option-controlled variant of [`step_host_state_with_source_mode`], allowing callers
/// that ignore `catalytic_efficiencies` to skip computing it on every host.
#[allow(clippy::too_many_arguments)]
pub fn step_host_state_with_source_mode_opt(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    mut autotrophic_stock: Option<&mut f64>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
    compute_catalytic: bool,
) -> Result<HostStepOutcome, &'static str> {
    if host.cell >= field.num_cells() {
        return Err("host cell out of range");
    }

    let immune_on = global_immune_enabled && host_state.immune_enabled;
    let payload_on = global_payload_enabled && host_state.payload_enabled;
    let inv = (host_state.immune_investment as f64).clamp(0.0, 1.0);
    let structural_floor = host.min_structural_biomass.max(0);
    let hijack_floor = structural_floor.saturating_add(2).max(MIN_HOST_BIOMASS);
    let lethal_floor = structural_floor.max(LETHAL_BIOMASS_THRESHOLD);

    let mut outcome = HostStepOutcome {
        microbiome_digestive_bonus: if compute_catalytic {
            host_state.microbiome_digestive_bonus()
        } else {
            0.0
        },
        catalytic_efficiencies: if compute_catalytic {
            host_catalytic_efficiencies(&host.genome.surface_tags, &DEFAULT_CATALYTIC_OPTIMA)
        } else {
            [1.0; 3]
        },
        ..HostStepOutcome::default()
    };

    // 1. Baseline immune maintenance + slow memory decay + autoimmunity check.
    if immune_on {
        let base_atp = 0.02 * inv;
        let spent = base_atp.min(host.atp.max(0.0));
        *host.atp = (*host.atp - spent).max(0.0);
        outcome.atp_cost += spent;
        outcome.immune_atp_cost += spent;

        if host_state.has_any_memory() {
            for s in 0..MEMORY_SLOTS {
                let strength = host_state.memory_strength[s];
                if strength <= 0.0 {
                    continue;
                }
                if is_self_reactive(host_state.memory[s], host.genome.self_tag) {
                    let dmg = 0.06 * (strength as f64) * (0.5 + 0.5 * inv);
                    outcome.autoimmune_damage += dmg;
                    let auto_atp = (4.0 * dmg).min(host.atp.max(0.0));
                    *host.atp = (*host.atp - auto_atp).max(0.0);
                    outcome.atp_cost += auto_atp;
                    outcome.immune_atp_cost += auto_atp;

                    if *host.biomass > 0 {
                        let raw_loss = libm::ceil((*host.biomass as f64) * dmg * 0.25) as i64;
                        let loss = raw_loss.max(1).min(*host.biomass);
                        if loss > 0 {
                            ledger.transfer(Pool::Living, Pool::Detritus, Species::Organic, loss)?;
                            debit_host_biomass(host.biomass, &mut autotrophic_stock, loss);
                            outcome.autoimmune_loss_umol += loss;
                            outcome.host_detritus_umol += loss;
                            outcome.detritus_delta += loss;
                        }
                    }
                    if (*host.biomass <= lethal_floor || outcome.autoimmune_damage >= 1.0)
                        && outcome.lethal_cause.is_none()
                    {
                        outcome.lethal_cause = Some(DeathCause::Autoimmune);
                    }
                }
                // Gentle memory decay (half-life ~13,860 ticks).
                let decayed = strength * 0.99995;
                if decayed < 0.01 {
                    host_state.memory[s] = 0;
                    host_state.memory_strength[s] = 0.0;
                } else {
                    host_state.memory_strength[s] = decayed;
                }
            }
        }
    }

    // 2. Exposure to extracellular free particles in host's local cell.
    if field.cell_has_particles(host.cell)
        && host_state.active_infection_count() < MAX_HOST_INFECTIONS
    {
        let shield = host_state.competitive_shield();
        let local_slots = *field.cell_slots(host.cell);
        for slot in local_slots {
            if slot.strain_id == 0 || slot.mass_umol <= 0 {
                continue;
            }
            if host_state.active_infection_count() >= MAX_HOST_INFECTIONS {
                break;
            }
            if host_state.has_strain(slot.strain_id) {
                continue;
            }
            let Some(strain) = arena.get(slot.strain_id).cloned() else {
                continue;
            };
            let (target_idx, _k_bind) =
                best_binding_affinity(strain.key, &host.genome.surface_tags);
            let p_inf = infection_probability(
                strain.key,
                host.genome.surface_tags[target_idx],
                slot.mass_umol,
                shield,
            );
            let u_exp = draw_f64(
                seed,
                tick,
                host.host_id,
                0x1000u64.wrapping_add(u64::from(slot.strain_id)),
            );
            if u_exp < p_inf {
                let desired_entry = (slot.mass_umol / 8).clamp(1, 3);
                let entry_umol =
                    field.withdraw_particles(host.cell, slot.strain_id, desired_entry, Some(arena));
                if entry_umol > 0 {
                    let u_lat = draw_f64(
                        seed,
                        tick,
                        host.host_id,
                        0x1400u64.wrapping_add(u64::from(slot.strain_id)),
                    );
                    let latent = u_lat < (strain.latency_prob as f64).clamp(0.0, 1.0);
                    if let Some(empty_slot) = host_state.infections.iter_mut().find(|o| o.is_none())
                    {
                        *empty_slot = Some(ActiveInfection {
                            strain_id: slot.strain_id,
                            load_umol: entry_umol,
                            latent,
                            age_ticks: 0,
                        });
                        arena.inc_active_hosts(slot.strain_id);
                        outcome.new_infections += 1;

                        if payload_on
                            && (strain.cargo[0].is_some() || strain.cargo[1].is_some())
                            && draw_f64(
                                seed,
                                tick,
                                host.host_id,
                                0x1800u64.wrapping_add(u64::from(slot.strain_id)),
                            ) < P_SPLICE_ENTRY
                        {
                            let spliced = splice_cargo_into_genome(host.genome, &strain.cargo);
                            outcome.transductions += spliced;
                            host_state.total_transductions += u64::from(spliced);
                        }
                    } else {
                        // Should never happen due to count check, but return safely to field.
                        field.deposit_particles(
                            host.cell,
                            slot.strain_id,
                            entry_umol,
                            ledger,
                            Some(arena),
                        )?;
                    }
                }
            }
        }
    }

    // 3. Step each intracellular infection (latency -> hijacking -> burst -> clearance -> shedding).
    if host_state.is_infected() {
        let eff_stress = host.stress.max(host.uv_transmittance * 0.9);
        for slot_idx in 0..MAX_HOST_INFECTIONS {
            let Some(mut inf) = host_state.infections[slot_idx] else {
                continue;
            };
            let Some(strain) = arena.get(inf.strain_id).cloned() else {
                // Defensive cleanup if strain was somehow missing.
                if inf.load_umol > 0 {
                    ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, inf.load_umol)?;
                    outcome.host_detritus_umol += inf.load_umol;
                    outcome.detritus_delta += inf.load_umol;
                }
                host_state.infections[slot_idx] = None;
                continue;
            };

            // 3a. Latency: strictly silent (0 hijack, 0 shed, 0 burst, hidden from innate ramp)
            // until host stress crosses `stress_excision_threshold`.
            if inf.latent {
                if eff_stress >= strain.stress_excision_threshold {
                    inf.latent = false;
                    inf.age_ticks = 0;
                    outcome.latent_excisions += 1;
                } else {
                    host_state.infections[slot_idx] = Some(inf);
                    continue;
                }
            }

            inf.age_ticks = inf.age_ticks.saturating_add(1);

            // 3b. Active intracellular hijacking (`Pool::Living` -> `Pool::Particles`).
            let avail_biomass = (*host.biomass - hijack_floor).max(0);
            if avail_biomass > 0 && inf.load_umol > 0 {
                let avail_f = avail_biomass as f64;
                let load_f = inf.load_umol as f64;
                let resource_factor = avail_f / (avail_f + 0.25 * load_f);
                let atp_factor = 0.6 + 0.4 * ((*host.atp / 10.0).clamp(0.0, 1.0));
                let h_rate = (strain.hijack_rate as f64).clamp(0.0, 0.5);
                let virulence_mult = 2.2 + 12.0 * (h_rate - 0.055).max(0.0);
                let rep_f = load_f * h_rate * virulence_mult * resource_factor * atp_factor;
                let u_rep = draw_f64(
                    seed,
                    tick,
                    host.host_id,
                    0x2000u64.wrapping_add((slot_idx as u64) * 17),
                );
                let atp_affordable = libm::floor(host.atp.max(0.0) / 0.25) as i64;
                let hijack = stoch_round(rep_f, u_rep)
                    .min(avail_biomass)
                    .min(atp_affordable);
                if hijack > 0 {
                    ledger.transfer(Pool::Living, Pool::Particles, Species::Organic, hijack)?;
                    debit_host_biomass(host.biomass, &mut autotrophic_stock, hijack);
                    inf.load_umol += hijack;
                    outcome.hijacked_umol += hijack;

                    let rep_atp = (0.25 * (hijack as f64)).min(host.atp.max(0.0));
                    *host.atp = (*host.atp - rep_atp).max(0.0);
                    outcome.atp_cost += rep_atp;
                    outcome.replication_atp_cost += rep_atp;
                }
            }

            // 3c. Burst / Tissue Lysis when intracellular load reaches `burst_threshold`.
            if inf.load_umol >= strain.burst_threshold.max(1) {
                let burst_umol = inf.load_umol;
                let daughter_id = arena.mutate_daughter(
                    seed,
                    tick,
                    host.host_id,
                    inf.strain_id,
                    host.genome,
                    payload_on,
                    DEFAULT_PACKAGE_PROB,
                    0x3000u64.wrapping_add((slot_idx as u64) * 512),
                );
                if daughter_id != inf.strain_id && burst_umol >= 4 {
                    let mut_share = (burst_umol * 3 / 10).max(1);
                    let parent_share = burst_umol - mut_share;
                    let ov_p = field.deposit_particles(
                        host.cell,
                        inf.strain_id,
                        parent_share,
                        ledger,
                        Some(arena),
                    )?;
                    let ov_d = field.deposit_particles(
                        host.cell,
                        daughter_id,
                        mut_share,
                        ledger,
                        Some(arena),
                    )?;
                    outcome.field_overflow_umol += ov_p + ov_d;
                    outcome.detritus_delta += ov_p + ov_d;
                } else {
                    let ov = field.deposit_particles(
                        host.cell,
                        inf.strain_id,
                        burst_umol,
                        ledger,
                        Some(arena),
                    )?;
                    outcome.field_overflow_umol += ov;
                    outcome.detritus_delta += ov;
                }
                outcome.shed_umol += burst_umol;
                outcome.bursts += 1;

                let dmg = ((burst_umol as f64)
                    / ((*host.biomass as f64) + (burst_umol as f64)).max(1.0))
                .clamp(0.15, 0.85);
                outcome.lysis_damage += dmg;

                if *host.biomass > 0 {
                    let rupture_loss = (burst_umol / 4).max(1).min(*host.biomass);
                    ledger.transfer(Pool::Living, Pool::Detritus, Species::Organic, rupture_loss)?;
                    debit_host_biomass(host.biomass, &mut autotrophic_stock, rupture_loss);
                    outcome.rupture_loss_umol += rupture_loss;
                    outcome.host_detritus_umol += rupture_loss;
                    outcome.detritus_delta += rupture_loss;
                }
                if *host.biomass <= lethal_floor || outcome.lysis_damage >= 0.75 {
                    if outcome.lethal_cause.is_none() {
                        outcome.lethal_cause = Some(DeathCause::ViralLysis);
                    }
                } else if immune_on && outcome.lethal_cause.is_none() {
                    host_state.imprint_memory(seed, tick, host.host_id, strain.key);
                }

                arena.dec_active_hosts(inf.strain_id);
                host_state.infections[slot_idx] = None;
                continue;
            }

            // 3d. Innate + Adaptive Immune Clearance (`Pool::Particles` -> `Living` salvage + `Detritus`).
            let innate_ramp = ((inf.age_ticks as f64) / 28.0).min(1.0);
            let innate_rate = 0.015 + 0.115 * innate_ramp;
            let innate_floor = 0.12 * innate_ramp;

            let mut adaptive_rate = 0.0f64;
            let mut adaptive_floor = 0.0f64;
            if immune_on && *host.atp > 0.0 {
                let atp_avail = (*host.atp / 5.0).clamp(0.0, 1.0);
                if let Some((mem_idx, mem_eff)) = host_state.best_memory_match(strain.key) {
                    // Immediate anamnestic clonal recall (>= 2.5x faster clearance than naive 1st exposure).
                    let mem_rate = (0.34 * mem_eff * (0.4 + 0.6 * inv)) * atp_avail;
                    adaptive_rate = mem_rate;
                    adaptive_floor = 0.65 * mem_rate;
                    // Clonal expansion reinforces memory strength and debits real ATP.
                    host_state.memory_strength[mem_idx] =
                        (host_state.memory_strength[mem_idx] + 0.08).min(1.0);
                    let clonal_atp =
                        (0.35 * mem_rate * (inf.load_umol as f64).max(1.0) + 0.45 * inv)
                            .min(host.atp.max(0.0));
                    *host.atp = (*host.atp - clonal_atp).max(0.0);
                    outcome.atp_cost += clonal_atp;
                    outcome.immune_atp_cost += clonal_atp;
                } else {
                    // Slow naive primary adaptive induction.
                    let primary_ramp = ((inf.age_ticks as f64) / 30.0).min(1.0);
                    let prim_rate = 0.03 * primary_ramp * inv * atp_avail;
                    adaptive_rate = prim_rate;
                    adaptive_floor = 0.03 * primary_ramp * inv;
                    let prim_atp = (0.25 * prim_rate * (inf.load_umol as f64).max(1.0))
                        .min(host.atp.max(0.0));
                    *host.atp = (*host.atp - prim_atp).max(0.0);
                    outcome.atp_cost += prim_atp;
                    outcome.immune_atp_cost += prim_atp;
                }
            }

            let clear_f = (inf.load_umol as f64) * (innate_rate + adaptive_rate)
                + innate_floor
                + adaptive_floor;
            let u_clr = draw_f64(
                seed,
                tick,
                host.host_id,
                0x2800u64.wrapping_add((slot_idx as u64) * 19),
            );
            let cleared = stoch_round(clear_f, u_clr).min(inf.load_umol);
            if cleared > 0 {
                inf.load_umol -= cleared;
                outcome.cleared_umol += cleared;
                // Salvage 50% back into host biomass (`Living`), release 50% debris to `Detritus`,
                // carrying one parity remainder bit per host so repeated 1-umol clearances yield exact 50%.
                let (recycle, debris) = if legacy_truncating_salvage {
                    let r = cleared / 2;
                    (r, cleared - r)
                } else {
                    let sum = cleared + i64::from(host_state.clearance_salvage_rem & 1);
                    let r = sum / 2;
                    host_state.clearance_salvage_rem = (sum & 1) as u8;
                    (r, cleared - r)
                };
                if recycle > 0 {
                    ledger.transfer(Pool::Particles, Pool::Living, Species::Organic, recycle)?;
                    *host.biomass += recycle;
                    outcome.salvaged_umol += recycle;
                    if let Some(stock) = autotrophic_stock.as_deref_mut() {
                        *stock = stock.clamp(0.0, (*host.biomass).max(0) as f64);
                    }
                }
                if debris > 0 {
                    ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, debris)?;
                    outcome.host_detritus_umol += debris;
                    outcome.detritus_delta += debris;
                }
            }

            if inf.load_umol == 0 {
                if immune_on {
                    host_state.imprint_memory(seed, tick, host.host_id, strain.key);
                }
                if payload_on
                    && (strain.cargo[0].is_some() || strain.cargo[1].is_some())
                    && draw_f64(
                        seed,
                        tick,
                        host.host_id,
                        0x2C00u64.wrapping_add((slot_idx as u64) * 23),
                    ) < P_SPLICE_CLEAR
                {
                    let spliced = splice_cargo_into_genome(host.genome, &strain.cargo);
                    outcome.transductions += spliced;
                    host_state.total_transductions += u64::from(spliced);
                }
                host_state.clearance_events += 1;
                outcome.clearances += 1;
                arena.dec_active_hosts(inf.strain_id);
                host_state.infections[slot_idx] = None;
                continue;
            }

            // 3e. Chronic shedding into local cell `ParticleField` (`Pool::Particles` conserved).
            if inf.load_umol >= 3 {
                let shed_f = 0.06 * (inf.load_umol as f64);
                let u_shed = draw_f64(
                    seed,
                    tick,
                    host.host_id,
                    0x3800u64.wrapping_add((slot_idx as u64) * 29),
                );
                let shed = stoch_round(shed_f, u_shed).min(inf.load_umol - 1);
                if shed > 0 {
                    let u_mut = draw_f64(
                        seed,
                        tick,
                        host.host_id,
                        0x3C00u64.wrapping_add((slot_idx as u64) * 31),
                    );
                    let out_strain_id = if u_mut < 0.25 {
                        arena.mutate_daughter(
                            seed,
                            tick,
                            host.host_id,
                            inf.strain_id,
                            host.genome,
                            payload_on,
                            DEFAULT_PACKAGE_PROB,
                            0x4000u64.wrapping_add((slot_idx as u64) * 512),
                        )
                    } else {
                        inf.strain_id
                    };
                    inf.load_umol -= shed;
                    let ov =
                        field.deposit_particles(host.cell, out_strain_id, shed, ledger, Some(arena))?;
                    outcome.field_overflow_umol += ov;
                    outcome.detritus_delta += ov;
                    outcome.shed_umol += shed;
                }
            }

            host_state.infections[slot_idx] = Some(inf);
        }
    }

    // 4. Gentle stress-driven commensal microbiome turnover (`Particles` -> `Detritus`).
    if host.stress > 0.75 && host_state.microbiome_mass() > 0 {
        for slot_idx in 0..MICROBIOME_SLOTS {
            let (gid, mass) = host_state.microbiome[slot_idx];
            if gid != 0 && mass > 0 {
                let u = draw_f64(
                    seed,
                    tick,
                    host.host_id,
                    0x5000u64.wrapping_add(slot_idx as u64),
                );
                if u < 0.01 * (host.stress as f64) {
                    ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, 1)?;
                    outcome.host_detritus_umol += 1;
                    outcome.detritus_delta += 1;
                    let rem = mass - 1;
                    host_state.microbiome[slot_idx] = if rem == 0 { (0, 0) } else { (gid, rem) };
                }
            }
        }
    }

    debug_assert_eq!(
        outcome.host_detritus_umol + outcome.field_overflow_umol,
        outcome.detritus_delta
    );
    Ok(outcome)
}

/// Helper for computing deterministic noisy-complement initial key during de novo excision.
pub(crate) fn excised_key_from_genome(
    seed: u64,
    tick: u64,
    host_id: u64,
    genome: &Genome,
) -> (u64, u64) {
    let target = (draw(seed, tick, host_id, 0xE1C2) % 3) as usize;
    let flips = 1 + (draw(seed, tick, host_id, 0xE1C3) & 1) as u32; // 1 or 2 bits
    let key = flip_k_bits(
        !genome.surface_tags[target],
        flips,
        seed,
        tick,
        host_id,
        0xE1C4,
    );
    let neutral_seq = draw(seed, tick, host_id, 0xE1C5);
    (key, neutral_seq)
}
