//! Bounded mobile-replicator strain arena (`<= STRAIN_CAP = 4096`) with coalescent
//! phylogenetic pruning, exact key-vs-neutral substitution accounting (`omega_epi`),
//! and host gene-locus cargo packaging.

use protocol::{draw, GeneLocus, Genome, STRAIN_CAP};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Maximum retained archived extinct strains in the in-memory ring buffer before oldest drop.
pub const ARCHIVED_RING_CAP: usize = 16_384;

/// Default probability of packaging a host `GeneLocus` into daughter strain cargo during replication.
pub const DEFAULT_PACKAGE_PROB: f64 = 0.01;

/// Deterministic uniform `f64` in `[0.0, 1.0)` derived from `protocol::draw`.
#[inline]
pub(crate) fn draw_f64(seed: u64, tick: u64, id: u64, sub: u64) -> f64 {
    let bits = draw(seed, tick, id, sub) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Exact inverse-CDF draw from `Binomial(64, p_bit)` using `libm::pow`.
pub(crate) fn sample_binomial_64(p_bit: f64, u: f64) -> u32 {
    let p = p_bit.clamp(0.0, 0.5);
    if p <= 0.0 {
        return 0;
    }
    let q = 1.0 - p;
    let mut prob = libm::pow(q, 64.0);
    let mut cdf = prob;
    let target = u.clamp(0.0, 1.0 - 1e-16);
    for k in 0u32..64 {
        if target < cdf {
            return k;
        }
        prob *= ((64 - k) as f64 / (k + 1) as f64) * (p / q);
        cdf += prob;
    }
    64
}

/// Deterministically flips `k` distinct bit positions in `word`.
pub(crate) fn flip_k_bits(
    word: u64,
    k: u32,
    seed: u64,
    tick: u64,
    id: u64,
    sub_base: u64,
) -> u64 {
    if k == 0 {
        return word;
    }
    if k >= 64 {
        return !word;
    }
    let mut mask = 0u64;
    let mut flipped = 0u32;
    let mut attempt = 0u64;
    while flipped < k && attempt < 512 {
        let bit = (draw(seed, tick, id, sub_base.wrapping_add(attempt)) & 63) as u32;
        attempt += 1;
        let b = 1u64 << bit;
        if mask & b == 0 {
            mask |= b;
            flipped += 1;
        }
    }
    if flipped < k {
        for bit in 0u32..64 {
            let b = 1u64 << bit;
            if mask & b == 0 {
                mask |= b;
                flipped += 1;
                if flipped == k {
                    break;
                }
            }
        }
    }
    word ^ mask
}

/// A lineage node representing an abstract mobile replicator strain.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MobileStrain {
    pub id: u32,
    pub parent_id: u32,
    pub born_tick: u64,
    pub key: u64,
    #[serde(default)]
    pub neutral_seq: u64,
    pub mut_rate: f32,
    pub hijack_rate: f32,
    pub burst_threshold: i64,
    pub latency_prob: f32,
    pub stress_excision_threshold: f32,
    pub cargo: [Option<GeneLocus>; 2],
    pub active_hosts: u32,
    pub field_mass: i64,
    pub key_substitutions: u32,
    pub neutral_substitutions: u32,
}

impl MobileStrain {
    /// Returns `true` if this strain currently exists in any live host or free-particle cell.
    #[inline]
    pub fn is_extant(&self) -> bool {
        self.active_hosts > 0 || self.field_mass > 0
    }

    /// Creates a baseline de-novo excised strain with sensible biophysical defaults.
    pub fn new_excised(
        id: u32,
        born_tick: u64,
        key: u64,
        neutral_seq: u64,
        cargo: [Option<GeneLocus>; 2],
    ) -> Self {
        Self {
            id,
            parent_id: 0,
            born_tick,
            key,
            neutral_seq,
            mut_rate: 0.65,
            hijack_rate: 0.11,
            burst_threshold: 20,
            latency_prob: 0.05,
            stress_excision_threshold: 0.60,
            cargo,
            active_hosts: 0,
            field_mass: 0,
            key_substitutions: 0,
            neutral_substitutions: 0,
        }
    }
}

/// Compact summary of a pruned extinct strain queued for SQLite phylogenetic persistence.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArchivedStrain {
    pub id: u32,
    pub parent_id: u32,
    pub born_tick: u64,
    pub archived_tick: u64,
    pub key: u64,
    pub key_substitutions: u32,
    pub neutral_substitutions: u32,
    pub had_cargo: bool,
}

/// Population-level epitope-vs-neutral substitution ratio (`omega_epi`) statistics.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct OmegaSummary {
    pub extant_count: usize,
    pub total_key_subs: u64,
    pub total_neutral_subs: u64,
    pub weighted_omega: f64,
    pub lineage_omegas: Vec<f64>,
}

/// Live vs coalescent MRCA vs prunable-extinct occupancy snapshot for `StrainArena`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StrainOccupancyBreakdown {
    pub resident: usize,
    pub extant: usize,
    pub extant_host_only: usize,
    pub extant_field_only: usize,
    pub extant_both: usize,
    pub mrca_extinct: usize,
    pub removable_extinct: usize,
}

struct CoalescentTopo {
    ids: Vec<u32>,
    parent_ids: Vec<u32>,
    extant: Vec<bool>,
    p_idx: Vec<usize>,
    has_live: Vec<bool>,
    live_branches: Vec<u32>,
    extant_host_only: usize,
    extant_field_only: usize,
    extant_both: usize,
    phase1_count: usize,
    phase2_count: usize,
}

impl CoalescentTopo {
    fn from_strains(strains: &BTreeMap<u32, MobileStrain>) -> Self {
        let n = strains.len();
        let mut ids = Vec::with_capacity(n);
        let mut parent_ids = Vec::with_capacity(n);
        let mut extant = Vec::with_capacity(n);
        let mut extant_host_only = 0usize;
        let mut extant_field_only = 0usize;
        let mut extant_both = 0usize;
        for (&id, s) in strains {
            ids.push(id);
            parent_ids.push(s.parent_id);
            let has_host = s.active_hosts > 0;
            let has_field = s.field_mass > 0;
            extant.push(has_host || has_field);
            match (has_host, has_field) {
                (true, true) => extant_both += 1,
                (true, false) => extant_host_only += 1,
                (false, true) => extant_field_only += 1,
                (false, false) => {}
            }
        }
        let mut p_idx = vec![usize::MAX; n];
        let mut out_of_order = false;
        for i in 0..n {
            let p = parent_ids[i];
            if p != 0 && p != ids[i] {
                if let Ok(pi) = ids.binary_search(&p) {
                    p_idx[i] = pi;
                    if pi > i {
                        out_of_order = true;
                    }
                }
            }
        }
        let mut has_live = extant.clone();
        let mut live_branches = vec![0u32; n];
        let mut counted = vec![false; n];
        for i in (0..n).rev() {
            if has_live[i] && !counted[i] {
                counted[i] = true;
                let pi = p_idx[i];
                if pi != usize::MAX {
                    live_branches[pi] += 1;
                    has_live[pi] = true;
                }
            }
        }
        if out_of_order {
            loop {
                let mut changed = false;
                for i in 0..n {
                    if has_live[i] && !counted[i] {
                        counted[i] = true;
                        let pi = p_idx[i];
                        if pi != usize::MAX {
                            live_branches[pi] += 1;
                            if !has_live[pi] {
                                has_live[pi] = true;
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        let phase1_count = (0..n).filter(|&i| !extant[i] && !has_live[i]).count();
        let after_phase1 = n - phase1_count;
        let phase2_count = if after_phase1 > STRAIN_CAP / 2 {
            (0..n)
                .filter(|&i| !extant[i] && live_branches[i] == 1)
                .count()
        } else {
            0
        };
        Self {
            ids,
            parent_ids,
            extant,
            p_idx,
            has_live,
            live_branches,
            extant_host_only,
            extant_field_only,
            extant_both,
            phase1_count,
            phase2_count,
        }
    }
}

/// Bounded phylogenetic arena holding active mobile strains and coalescent MRCAs (`<= STRAIN_CAP`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrainArena {
    pub strains: BTreeMap<u32, MobileStrain>,
    pub archived_strains: VecDeque<ArchivedStrain>,
    pub next_id: u32,
    pub total_spawned: u64,
    pub total_pruned: u64,
    /// Non-serialized exact cache: `Some(false)` proves a full `prune_coalescent` ran at capacity
    /// and no strain has since transitioned `extant -> extinct` or been inserted; guarded against
    /// external `get_mut` / `pub strains` structural or extant-state mutations by `clean_prune_snapshot`.
    #[serde(skip)]
    has_unpruned_extinct: Option<bool>,
    #[serde(skip)]
    clean_prune_snapshot: Option<Vec<(u32, u32, bool)>>,
    #[serde(skip)]
    pub excision_capacity_refusals: u64,
    #[serde(skip)]
    pub mutation_capacity_refusals: u64,
    #[serde(skip)]
    pub first_refusal_tick: Option<u64>,
    #[serde(skip)]
    pub last_refusal_tick: u64,
    #[serde(skip)]
    pub last_refusal_kind: u8,
    #[serde(skip)]
    pub last_refusal_resident: usize,
    #[serde(skip)]
    pub last_refusal_extant: usize,
    #[serde(skip)]
    pub last_refusal_extant_host_only: usize,
    #[serde(skip)]
    pub last_refusal_extant_field_only: usize,
    #[serde(skip)]
    pub last_refusal_extant_both: usize,
    #[serde(skip)]
    pub last_refusal_mrca_extinct: usize,
    #[serde(skip)]
    pub last_refusal_removable_extinct: usize,
    #[serde(skip)]
    pub peak_arena_occupancy: usize,
}

impl PartialEq for StrainArena {
    fn eq(&self, other: &Self) -> bool {
        self.strains == other.strains
            && self.archived_strains == other.archived_strains
            && self.next_id == other.next_id
            && self.total_spawned == other.total_spawned
            && self.total_pruned == other.total_pruned
    }
}

impl Default for StrainArena {
    fn default() -> Self {
        Self::new()
    }
}

impl StrainArena {
    #[inline]
    fn matches_clean_prune_snapshot(&self) -> bool {
        let Some(snap) = self.clean_prune_snapshot.as_deref() else {
            return false;
        };
        snap.len() == self.strains.len()
            && self
                .strains
                .iter()
                .zip(snap.iter())
                .all(|((&id, s), &(sid, sp, sext))| {
                    id == sid && s.parent_id == sp && s.is_extant() == sext
                })
    }

    /// Returns `Some(false)` iff `prune_coalescent` ran at capacity and `strains` still matches
    /// the recorded `(id, parent_id, is_extant())` topology snapshot.
    #[doc(hidden)]
    #[inline]
    pub fn has_unpruned_extinct_cached(&self) -> Option<bool> {
        if self.has_unpruned_extinct == Some(false) && !self.matches_clean_prune_snapshot() {
            None
        } else {
            self.has_unpruned_extinct
        }
    }

    /// Creates an empty arena (`strain_id == 0` is reserved as empty-slot sentinel).
    pub fn new() -> Self {
        Self {
            strains: BTreeMap::new(),
            archived_strains: VecDeque::new(),
            next_id: 1,
            total_spawned: 0,
            total_pruned: 0,
            has_unpruned_extinct: Some(true),
            clean_prune_snapshot: None,
            excision_capacity_refusals: 0,
            mutation_capacity_refusals: 0,
            first_refusal_tick: None,
            last_refusal_tick: 0,
            last_refusal_kind: 0,
            last_refusal_resident: 0,
            last_refusal_extant: 0,
            last_refusal_extant_host_only: 0,
            last_refusal_extant_field_only: 0,
            last_refusal_extant_both: 0,
            last_refusal_mrca_extinct: 0,
            last_refusal_removable_extinct: 0,
            peak_arena_occupancy: 0,
        }
    }

    /// Computes live/MRCA/removable occupancy counts across all resident strains.
    pub fn occupancy_breakdown(&self) -> StrainOccupancyBreakdown {
        let n = self.strains.len();
        if n == 0 {
            return StrainOccupancyBreakdown::default();
        }
        let topo = CoalescentTopo::from_strains(&self.strains);
        let extant = topo.extant_host_only + topo.extant_field_only + topo.extant_both;
        let removable_extinct = topo.phase1_count + topo.phase2_count;
        let extinct_tot = n.saturating_sub(extant);
        StrainOccupancyBreakdown {
            resident: n,
            extant,
            extant_host_only: topo.extant_host_only,
            extant_field_only: topo.extant_field_only,
            extant_both: topo.extant_both,
            mrca_extinct: extinct_tot.saturating_sub(removable_extinct),
            removable_extinct,
        }
    }

    /// Total capacity/ID exhaustion refusals across excision and daughter mutation.
    #[inline]
    pub fn total_capacity_refusals(&self) -> u64 {
        self.excision_capacity_refusals
            .saturating_add(self.mutation_capacity_refusals)
    }

    #[inline]
    fn record_capacity_refusal(&mut self, tick: u64, kind: u8) {
        self.peak_arena_occupancy = self.peak_arena_occupancy.max(self.strains.len());
        if self.first_refusal_tick.is_none() {
            self.first_refusal_tick = Some(tick);
        }
        match kind {
            1 => {
                self.excision_capacity_refusals =
                    self.excision_capacity_refusals.saturating_add(1);
            }
            2 => {
                self.mutation_capacity_refusals =
                    self.mutation_capacity_refusals.saturating_add(1);
            }
            _ => {}
        }
        self.last_refusal_tick = tick;
        self.last_refusal_kind = kind;
        let occ = self.occupancy_breakdown();
        self.last_refusal_resident = occ.resident;
        self.last_refusal_extant = occ.extant;
        self.last_refusal_extant_host_only = occ.extant_host_only;
        self.last_refusal_extant_field_only = occ.extant_field_only;
        self.last_refusal_extant_both = occ.extant_both;
        self.last_refusal_mrca_extinct = occ.mrca_extinct;
        self.last_refusal_removable_extinct = occ.removable_extinct;
    }

    /// Resets transient capacity-refusal telemetry counters for a new measurement window.
    pub fn reset_refusal_telemetry(&mut self) {
        self.excision_capacity_refusals = 0;
        self.mutation_capacity_refusals = 0;
        self.first_refusal_tick = None;
        self.last_refusal_tick = 0;
        self.last_refusal_kind = 0;
        self.last_refusal_resident = 0;
        self.last_refusal_extant = 0;
        self.last_refusal_extant_host_only = 0;
        self.last_refusal_extant_field_only = 0;
        self.last_refusal_extant_both = 0;
        self.last_refusal_mrca_extinct = 0;
        self.last_refusal_removable_extinct = 0;
        self.peak_arena_occupancy = self.strains.len();
    }

    #[inline]
    pub fn get(&self, id: u32) -> Option<&MobileStrain> {
        if id == 0 {
            None
        } else {
            self.strains.get(&id)
        }
    }

    #[inline]
    pub fn get_mut(&mut self, id: u32) -> Option<&mut MobileStrain> {
        if id == 0 {
            None
        } else {
            let entry = self.strains.get_mut(&id)?;
            self.has_unpruned_extinct = None;
            self.clean_prune_snapshot = None;
            Some(entry)
        }
    }

    /// Removes all active/extinct strains from the live arena map (used by virus-free controls).
    pub fn clear_extant(&mut self) {
        self.strains.clear();
        self.has_unpruned_extinct = Some(true);
        self.clean_prune_snapshot = None;
    }

    /// Total number of nodes currently stored in the arena (extant + coalescent MRCAs).
    #[inline]
    pub fn active_count(&self) -> usize {
        self.strains.len()
    }

    /// Number of currently extant strains (`active_hosts > 0 || field_mass > 0`).
    pub fn extant_count(&self) -> usize {
        self.strains.values().filter(|s| s.is_extant()).count()
    }

    /// Iterator over extant strains in deterministic `id` order.
    pub fn extant_strains(&self) -> impl Iterator<Item = &MobileStrain> {
        self.strains.values().filter(|s| s.is_extant())
    }

    /// Allocates the next non-zero strain identifier.
    fn alloc_id(&mut self) -> Option<u32> {
        let mut candidate = self.next_id.max(1);
        for _ in 0..=(STRAIN_CAP + 2) {
            if candidate != 0 && !self.strains.contains_key(&candidate) {
                self.next_id = candidate.wrapping_add(1).max(1);
                return Some(candidate);
            }
            candidate = candidate.wrapping_add(1).max(1);
            if candidate == self.next_id {
                break;
            }
        }
        None
    }

    /// Ensures there is room for at least one new strain under `STRAIN_CAP`, pruning if needed.
    fn ensure_capacity(&mut self, tick: u64) -> Result<bool, &'static str> {
        if self.strains.len() < STRAIN_CAP {
            return Ok(true);
        }
        if self.has_unpruned_extinct == Some(false) && self.matches_clean_prune_snapshot() {
            return Ok(false);
        }
        self.try_prune_coalescent(tick)?;
        Ok(self.strains.len() < STRAIN_CAP)
    }

    /// Inserts a newly excised root strain (`parent_id == 0`), enforcing `STRAIN_CAP`.
    ///
    /// Returns:
    /// - `Ok(Some(id))` if inserted;
    /// - `Ok(None)` if the arena is legitimately saturated with unprunable strains/IDs;
    /// - `Err(...)` if `total_spawned` or `total_pruned` would overflow `u64::MAX`.
    pub fn try_insert_excised(
        &mut self,
        tick: u64,
        key: u64,
        neutral_seq: u64,
        cargo: [Option<GeneLocus>; 2],
    ) -> Result<Option<u32>, &'static str> {
        let next_spawned = self
            .total_spawned
            .checked_add(1)
            .ok_or("strain spawn counter overflow")?;
        if !self.ensure_capacity(tick)? {
            self.record_capacity_refusal(tick, 1);
            return Ok(None);
        }
        let Some(id) = self.alloc_id() else {
            self.record_capacity_refusal(tick, 1);
            return Ok(None);
        };
        let strain = MobileStrain::new_excised(id, tick, key, neutral_seq, cargo);
        self.strains.insert(id, strain);
        self.peak_arena_occupancy = self.peak_arena_occupancy.max(self.strains.len());
        self.total_spawned = next_spawned;
        self.has_unpruned_extinct = Some(true);
        self.clean_prune_snapshot = None;
        Ok(Some(id))
    }

    /// Inserts a newly excised root strain (`parent_id == 0`), enforcing `STRAIN_CAP`.
    pub fn insert_excised(
        &mut self,
        tick: u64,
        key: u64,
        neutral_seq: u64,
        cargo: [Option<GeneLocus>; 2],
    ) -> Option<u32> {
        self.try_insert_excised(tick, key, neutral_seq, cargo)
            .ok()
            .flatten()
    }

    /// Inserts a caller-configured `MobileStrain` (assigning a fresh ID if `strain.id == 0`).
    pub fn insert_custom(&mut self, mut strain: MobileStrain) -> Result<u32, &'static str> {
        if strain.id != 0 && self.strains.contains_key(&strain.id) {
            return Err("duplicate strain id");
        }
        let next_spawned = self
            .total_spawned
            .checked_add(1)
            .ok_or("strain spawn counter overflow")?;
        if !self.ensure_capacity(strain.born_tick)? {
            return Err("strain arena at capacity");
        }
        let id = if strain.id == 0 {
            self.alloc_id().ok_or("strain id exhausted")?
        } else {
            if self.strains.contains_key(&strain.id) {
                return Err("duplicate strain id");
            }
            if strain.id >= self.next_id {
                self.next_id = strain.id.wrapping_add(1).max(1);
            }
            strain.id
        };
        strain.id = id;
        strain.burst_threshold = strain.burst_threshold.max(1);
        strain.active_hosts = 0;
        strain.field_mass = 0;
        self.strains.insert(id, strain);
        self.peak_arena_occupancy = self.peak_arena_occupancy.max(self.strains.len());
        self.total_spawned = next_spawned;
        self.has_unpruned_extinct = Some(true);
        self.clean_prune_snapshot = None;
        Ok(id)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_mutation_outcome(
        &self,
        seed: u64,
        tick: u64,
        host_id: u64,
        parent_id: u32,
        host_genome: &Genome,
        payload_enabled: bool,
        package_prob: f64,
        sub_salt: u64,
    ) -> Option<(MobileStrain, u32, u32, [Option<GeneLocus>; 2])> {
        let parent = self.strains.get(&parent_id)?.clone();

        let p_bit = if !parent.mut_rate.is_finite() || parent.mut_rate <= 0.0 {
            0.0
        } else {
            (parent.mut_rate as f64 / 64.0).clamp(1e-5, 0.15)
        };
        let u_key = draw_f64(seed, tick, host_id, sub_salt.wrapping_add(1));
        let u_neu = draw_f64(seed, tick, host_id, sub_salt.wrapping_add(2));
        let k_key = sample_binomial_64(p_bit, u_key);
        let k_neu = sample_binomial_64(p_bit, u_neu);

        // Optional horizontal cargo packaging from host genome (disabled when payload_enabled == false).
        let mut cargo = parent.cargo.clone();
        let mut packaged_new = false;
        if payload_enabled && !host_genome.loci.is_empty() && package_prob > 0.0 {
            let u_pkg = draw_f64(seed, tick, host_id, sub_salt.wrapping_add(3));
            if u_pkg < package_prob.clamp(0.0, 1.0) {
                let idx = (draw(seed, tick, host_id, sub_salt.wrapping_add(4)) as usize)
                    % host_genome.loci.len();
                let locus = host_genome.loci[idx].clone();
                if cargo[0].as_ref() != Some(&locus) && cargo[1].as_ref() != Some(&locus) {
                    if cargo[0].is_none() {
                        cargo[0] = Some(locus);
                    } else if cargo[1].is_none() {
                        cargo[1] = Some(locus);
                    } else {
                        let slot = (draw(seed, tick, host_id, sub_salt.wrapping_add(5)) & 1) as usize;
                        cargo[slot] = Some(locus);
                    }
                    packaged_new = true;
                }
            }
        }

        if k_key == 0 && k_neu == 0 && !packaged_new {
            return None;
        }
        Some((parent, k_key, k_neu, cargo))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_daughter_strain(
        seed: u64,
        tick: u64,
        host_id: u64,
        new_id: u32,
        parent: &MobileStrain,
        k_key: u32,
        k_neu: u32,
        cargo: [Option<GeneLocus>; 2],
        sub_salt: u64,
    ) -> MobileStrain {
        let new_key = flip_k_bits(
            parent.key,
            k_key,
            seed,
            tick,
            host_id,
            sub_salt.wrapping_add(100),
        );
        let new_neu = flip_k_bits(
            parent.neutral_seq,
            k_neu,
            seed,
            tick,
            host_id,
            sub_salt.wrapping_add(300),
        );

        // Small bounded heritable perturbations to life-history parameters.
        let jitter = |s: u64| (draw_f64(seed, tick, host_id, sub_salt.wrapping_add(s)) - 0.5) * 2.0;
        let mut_rate = (parent.mut_rate + (jitter(10) * 0.025) as f32).clamp(0.02, 1.20);
        let hijack_rate = (parent.hijack_rate + (jitter(11) * 0.006) as f32).clamp(0.04, 0.14);
        let burst_delta = libm::round(jitter(12) * 3.0) as i64;
        let burst_threshold = parent.burst_threshold.saturating_add(burst_delta).clamp(12, 400);
        let latency_prob = (parent.latency_prob + (jitter(13) * 0.015) as f32).clamp(0.0, 0.85);
        let stress_excision_threshold =
            (parent.stress_excision_threshold + (jitter(14) * 0.02) as f32).clamp(0.15, 0.95);

        MobileStrain {
            id: new_id,
            parent_id: parent.id,
            born_tick: tick,
            key: new_key,
            neutral_seq: new_neu,
            mut_rate,
            hijack_rate,
            burst_threshold,
            latency_prob,
            stress_excision_threshold,
            cargo,
            active_hosts: 0,
            field_mass: 0,
            key_substitutions: parent.key_substitutions.saturating_add(k_key),
            neutral_substitutions: parent.neutral_substitutions.saturating_add(k_neu),
        }
    }

    /// Fallible variant of [`Self::mutate_daughter`] that propagates counter/prune overflow errors
    /// (`total_spawned` or `total_pruned`) rather than silently falling back to `parent_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_mutate_daughter(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        parent_id: u32,
        host_genome: &Genome,
        payload_enabled: bool,
        package_prob: f64,
        sub_salt: u64,
    ) -> Result<u32, &'static str> {
        let Some((parent, k_key, k_neu, cargo)) = self.prepare_mutation_outcome(
            seed,
            tick,
            host_id,
            parent_id,
            host_genome,
            payload_enabled,
            package_prob,
            sub_salt,
        ) else {
            return Ok(parent_id);
        };

        let next_spawned = self
            .total_spawned
            .checked_add(1)
            .ok_or("strain spawn counter overflow")?;
        if !self.ensure_capacity(tick)? {
            self.record_capacity_refusal(tick, 2);
            return Ok(parent_id);
        }
        let Some(new_id) = self.alloc_id() else {
            self.record_capacity_refusal(tick, 2);
            return Ok(parent_id);
        };

        let daughter = Self::build_daughter_strain(
            seed,
            tick,
            host_id,
            new_id,
            &parent,
            k_key,
            k_neu,
            cargo,
            sub_salt,
        );
        self.strains.insert(new_id, daughter);
        self.peak_arena_occupancy = self.peak_arena_occupancy.max(self.strains.len());
        self.total_spawned = next_spawned;
        self.has_unpruned_extinct = Some(true);
        self.clean_prune_snapshot = None;
        Ok(new_id)
    }

    /// Stochastically mutates a parent strain during replication/shedding/burst.
    ///
    /// Mutates the 64-bit `key` and 64-bit `neutral_seq` with the exact same per-bit
    /// mutation rate (`parent.mut_rate / 64.0`), recording exact cumulative
    /// `key_substitutions` and `neutral_substitutions` along lineage history, and
    /// packages a host `GeneLocus` into `cargo` with probability `package_prob` when
    /// `payload_enabled` is `true`.
    ///
    /// Returns the daughter `strain_id` if a mutant was spawned, or `parent_id` if unchanged
    /// or if the arena is saturated with extant strains.
    #[allow(clippy::too_many_arguments)]
    pub fn mutate_daughter(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        parent_id: u32,
        host_genome: &Genome,
        payload_enabled: bool,
        package_prob: f64,
        sub_salt: u64,
    ) -> u32 {
        self.try_mutate_daughter(
            seed,
            tick,
            host_id,
            parent_id,
            host_genome,
            payload_enabled,
            package_prob,
            sub_salt,
        )
        .unwrap_or(parent_id)
    }

    /// Adjusts the tracked `field_mass` for a strain.
    #[inline]
    pub fn add_field_mass(&mut self, id: u32, delta: i64) {
        if let Some(s) = self.strains.get_mut(&id) {
            let was_extant = s.is_extant();
            s.field_mass = s.field_mass.saturating_add(delta).max(0);
            let now_extant = s.is_extant();
            if was_extant != now_extant {
                self.clean_prune_snapshot = None;
            }
            if was_extant && !now_extant {
                self.has_unpruned_extinct = Some(true);
            }
        }
    }

    #[inline]
    pub(crate) fn restore_field_mass_raw(&mut self, id: u32, old_mass: i64) {
        if let Some(s) = self.strains.get_mut(&id) {
            s.field_mass = old_mass;
        }
    }

    #[inline]
    pub fn inc_active_hosts(&mut self, id: u32) {
        if let Some(s) = self.strains.get_mut(&id) {
            let was_extant = s.is_extant();
            s.active_hosts = s.active_hosts.saturating_add(1);
            if !was_extant && s.is_extant() {
                self.clean_prune_snapshot = None;
            }
        }
    }

    #[inline]
    pub fn dec_active_hosts(&mut self, id: u32) {
        if let Some(s) = self.strains.get_mut(&id) {
            let was_extant = s.is_extant();
            s.active_hosts = s.active_hosts.saturating_sub(1);
            let now_extant = s.is_extant();
            if was_extant != now_extant {
                self.clean_prune_snapshot = None;
            }
            if was_extant && !now_extant {
                self.has_unpruned_extinct = Some(true);
            }
        }
    }

    /// Coalescent phylogenetic pruning (flat-index O(N log N) pass, bit-identical to reference):
    /// - Retains every extant strain (`active_hosts > 0 || field_mass > 0`).
    /// - Retains every branching MRCA interior node (`>= 2` live-descendant child branches).
    /// - Archives and removes extinct leaf strains into `archived_strains`.
    /// - When occupancy remains high (`> STRAIN_CAP / 2`), also splices and archives
    ///   non-branching extinct interior chain nodes (`1` live-descendant branch) so the
    ///   coalescent tree stays strictly bounded (`<= 2 * extant - 1`).
    ///
    /// Fails atomically before mutating `self` if `total_pruned + pruned` would overflow `u64::MAX`.
    pub fn try_prune_coalescent(&mut self, tick: u64) -> Result<usize, &'static str> {
        let n = self.strains.len();
        if n == 0 {
            self.has_unpruned_extinct = Some(true);
            self.clean_prune_snapshot = None;
            return Ok(0);
        }
        if n >= STRAIN_CAP
            && self.has_unpruned_extinct == Some(false)
            && self.matches_clean_prune_snapshot()
        {
            return Ok(0);
        }

        let topo = CoalescentTopo::from_strains(&self.strains);
        let ids = topo.ids;
        let parent_ids = topo.parent_ids;
        let extant = topo.extant;
        let p_idx = topo.p_idx;
        let has_live = topo.has_live;
        let live_branches = topo.live_branches;
        let phase1_count = topo.phase1_count;
        let after_phase1 = n - phase1_count;
        let (is_linear, any_linear, phase2_count) = if after_phase1 > STRAIN_CAP / 2 {
            let mut lin = vec![false; n];
            let mut any_lin = false;
            let mut p2_cnt = 0usize;
            for i in 0..n {
                if !extant[i] && live_branches[i] == 1 {
                    lin[i] = true;
                    any_lin = true;
                    p2_cnt += 1;
                }
            }
            (lin, any_lin, p2_cnt)
        } else {
            (Vec::new(), false, 0)
        };
        let total_to_prune = phase1_count + phase2_count;
        let next_total_pruned = self
            .total_pruned
            .checked_add(total_to_prune as u64)
            .ok_or("strain prune counter overflow")?;

        // Phase 1: Remove all extinct leaf / dead-subtree nodes in ascending ID order.
        let mut pruned = 0usize;
        for i in 0..n {
            if !extant[i] && !has_live[i] {
                if let Some(s) = self.strains.remove(&ids[i]) {
                    self.push_archive(s, tick);
                    pruned += 1;
                }
            }
        }

        // Phase 2: If still above half capacity, splice out non-branching extinct chain nodes
        // (`!is_extant && live_branches == 1`) while keeping all extant + branching MRCAs (`>= 2`).
        if after_phase1 > STRAIN_CAP / 2 && any_linear {
            let resolve = |start_pi: usize| -> u32 {
                let mut ci = start_pi;
                let mut steps = 0usize;
                loop {
                    if !is_linear[ci] {
                        return ids[ci];
                    }
                    let next_id = parent_ids[ci];
                    if next_id == ids[ci] || steps > n {
                        return 0;
                    }
                    let next_pi = p_idx[ci];
                    if next_pi == usize::MAX {
                        return next_id;
                    }
                    ci = next_pi;
                    steps += 1;
                }
            };
            let mut cursor = 0usize;
            for (&id, s) in &mut self.strains {
                while ids[cursor] < id {
                    cursor += 1;
                }
                let pi = p_idx[cursor];
                if pi != usize::MAX && is_linear[pi] {
                    s.parent_id = resolve(pi);
                }
            }
            for i in 0..n {
                if is_linear[i] {
                    if let Some(s) = self.strains.remove(&ids[i]) {
                        self.push_archive(s, tick);
                        pruned += 1;
                    }
                }
            }
        }

        debug_assert_eq!(pruned, total_to_prune);
        self.total_pruned = next_total_pruned;
        if self.strains.len() < STRAIN_CAP {
            self.has_unpruned_extinct = Some(true);
            self.clean_prune_snapshot = None;
        } else {
            self.has_unpruned_extinct = Some(false);
            self.clean_prune_snapshot = Some(
                self.strains
                    .iter()
                    .map(|(&id, s)| (id, s.parent_id, s.is_extant()))
                    .collect(),
            );
        }
        Ok(pruned)
    }

    /// Infallible wrapper over [`Self::try_prune_coalescent`], returning `0` with no state mutation
    /// if `total_pruned` would overflow.
    pub fn prune_coalescent(&mut self, tick: u64) -> usize {
        self.try_prune_coalescent(tick).unwrap_or(0)
    }

    fn push_archive(&mut self, s: MobileStrain, archived_tick: u64) {
        while self.archived_strains.len() >= ARCHIVED_RING_CAP {
            self.archived_strains.pop_front();
        }
        self.archived_strains.push_back(ArchivedStrain {
            id: s.id,
            parent_id: s.parent_id,
            born_tick: s.born_tick,
            archived_tick,
            key: s.key,
            key_substitutions: s.key_substitutions,
            neutral_substitutions: s.neutral_substitutions,
            had_cargo: s.cargo[0].is_some() || s.cargo[1].is_some(),
        });
    }

    /// Drains archived extinct strains for SQLite persistence.
    pub fn drain_archived(&mut self) -> Vec<ArchivedStrain> {
        self.archived_strains.drain(..).collect()
    }

    /// Computes population-level epitope-vs-neutral substitution ratio (`omega_epi`) across
    /// all currently extant strains for Gate 2C coevolution analysis.
    pub fn omega_summary(&self) -> OmegaSummary {
        let mut extant_count = 0usize;
        let mut total_key_subs = 0u64;
        let mut total_neutral_subs = 0u64;
        let mut weighted_key = 0.0f64;
        let mut weighted_neu = 0.0f64;
        let mut lineage_omegas = Vec::new();

        for s in self.extant_strains() {
            extant_count += 1;
            total_key_subs += u64::from(s.key_substitutions);
            total_neutral_subs += u64::from(s.neutral_substitutions);
            let w = (s.active_hosts as f64) + (s.field_mass.max(0) as f64) * 0.05;
            let w = w.max(1.0);
            weighted_key += w * (s.key_substitutions as f64);
            weighted_neu += w * (s.neutral_substitutions as f64);
            if s.neutral_substitutions > 0 {
                lineage_omegas.push(s.key_substitutions as f64 / s.neutral_substitutions as f64);
            } else if s.key_substitutions > 0 {
                lineage_omegas.push(s.key_substitutions as f64);
            }
        }

        let weighted_omega = if weighted_neu > 0.0 {
            weighted_key / weighted_neu
        } else if weighted_key > 0.0 {
            weighted_key
        } else {
            0.0
        };

        OmegaSummary {
            extant_count,
            total_key_subs,
            total_neutral_subs,
            weighted_omega,
            lineage_omegas,
        }
    }
}

/// Unified internal access interface implemented by [`StrainArena`] and [`PruneSession`]
/// so `field.rs` and `host.rs` execute bit-identically on either standalone or session-cached arenas.
pub(crate) trait StrainArenaAccess {
    fn arena(&self) -> &StrainArena;

    #[inline]
    fn get(&self, id: u32) -> Option<&MobileStrain> {
        self.arena().get(id)
    }

    #[allow(clippy::too_many_arguments)]
    fn access_mutate_daughter(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        parent_id: u32,
        host_genome: &Genome,
        payload_enabled: bool,
        package_prob: f64,
        sub_salt: u64,
    ) -> Result<u32, &'static str>;

    fn access_add_field_mass(&mut self, id: u32, delta: i64);
    fn access_inc_active_hosts(&mut self, id: u32);
    fn access_dec_active_hosts(&mut self, id: u32);
    fn snapshot_arena(&self) -> StrainArena;
    fn restore_arena(&mut self, snap: StrainArena);
}

impl StrainArenaAccess for StrainArena {
    #[inline]
    fn arena(&self) -> &StrainArena {
        self
    }

    #[inline]
    fn access_mutate_daughter(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        parent_id: u32,
        host_genome: &Genome,
        payload_enabled: bool,
        package_prob: f64,
        sub_salt: u64,
    ) -> Result<u32, &'static str> {
        StrainArena::try_mutate_daughter(
            self,
            seed,
            tick,
            host_id,
            parent_id,
            host_genome,
            payload_enabled,
            package_prob,
            sub_salt,
        )
    }

    #[inline]
    fn access_add_field_mass(&mut self, id: u32, delta: i64) {
        StrainArena::add_field_mass(self, id, delta);
    }

    #[inline]
    fn access_inc_active_hosts(&mut self, id: u32) {
        StrainArena::inc_active_hosts(self, id);
    }

    #[inline]
    fn access_dec_active_hosts(&mut self, id: u32) {
        StrainArena::dec_active_hosts(self, id);
    }

    #[inline]
    fn snapshot_arena(&self) -> StrainArena {
        self.clone()
    }

    #[inline]
    fn restore_arena(&mut self, snap: StrainArena) {
        *self = snap;
    }
}

#[derive(Clone, Debug)]
struct NodeMeta {
    parent: Option<u32>,
    extant: bool,
    live_branches: u32,
    children: BTreeSet<u32>,
}

/// Incremental deterministic coalescent-tree index (`BTreeMap`/`BTreeSet` only, zero recursion).
#[derive(Clone, Debug)]
struct ForestIndex {
    nodes: BTreeMap<u32, NodeMeta>,
    phase1_candidates: BTreeSet<u32>,
    phase2_linear_candidates: BTreeSet<u32>,
    out_of_order: bool,
}

impl ForestIndex {
    fn build(strains: &BTreeMap<u32, MobileStrain>) -> Self {
        let mut nodes: BTreeMap<u32, NodeMeta> = BTreeMap::new();
        for (&id, s) in strains {
            let p = s.parent_id;
            let parent = if p != 0 && strains.contains_key(&p) {
                if p >= id {
                    return Self {
                        nodes: BTreeMap::new(),
                        phase1_candidates: BTreeSet::new(),
                        phase2_linear_candidates: BTreeSet::new(),
                        out_of_order: true,
                    };
                }
                Some(p)
            } else {
                None
            };
            nodes.insert(
                id,
                NodeMeta {
                    parent,
                    extant: s.is_extant(),
                    live_branches: 0,
                    children: BTreeSet::new(),
                },
            );
            if let Some(pid) = parent {
                if let Some(pnode) = nodes.get_mut(&pid) {
                    pnode.children.insert(id);
                }
            }
        }

        let keys: Vec<u32> = nodes.keys().copied().collect();
        let mut phase1_candidates = BTreeSet::new();
        let mut phase2_linear_candidates = BTreeSet::new();
        for &id in keys.iter().rev() {
            let (extant, live_branches, parent) = {
                let n = &nodes[&id];
                (n.extant, n.live_branches, n.parent)
            };
            if !extant && live_branches == 0 {
                phase1_candidates.insert(id);
            } else if !extant && live_branches == 1 {
                phase2_linear_candidates.insert(id);
            }
            if extant || live_branches > 0 {
                if let Some(pid) = parent {
                    if let Some(pnode) = nodes.get_mut(&pid) {
                        pnode.live_branches += 1;
                    }
                }
            }
        }

        Self {
            nodes,
            phase1_candidates,
            phase2_linear_candidates,
            out_of_order: false,
        }
    }

    #[inline]
    fn update_candidate_sets(&mut self, id: u32) {
        let Some(n) = self.nodes.get(&id) else {
            self.phase1_candidates.remove(&id);
            self.phase2_linear_candidates.remove(&id);
            return;
        };
        if !n.extant && n.live_branches == 0 {
            self.phase1_candidates.insert(id);
            self.phase2_linear_candidates.remove(&id);
        } else if !n.extant && n.live_branches == 1 {
            self.phase1_candidates.remove(&id);
            self.phase2_linear_candidates.insert(id);
        } else {
            self.phase1_candidates.remove(&id);
            self.phase2_linear_candidates.remove(&id);
        }
    }

    fn propagate_ancestor_live_delta(&mut self, start_parent: Option<u32>, became_live: bool) {
        let max_steps = self.nodes.len();
        let mut cur_parent = start_parent;
        let mut cur_became_live = became_live;
        let mut steps = 0usize;
        while let Some(pid) = cur_parent {
            if steps > max_steps {
                self.out_of_order = true;
                return;
            }
            steps += 1;
            let Some(pnode) = self.nodes.get_mut(&pid) else {
                break;
            };
            let old_hl = pnode.extant || pnode.live_branches > 0;
            if cur_became_live {
                pnode.live_branches += 1;
            } else {
                pnode.live_branches = pnode.live_branches.saturating_sub(1);
            }
            let new_hl = pnode.extant || pnode.live_branches > 0;
            cur_parent = pnode.parent;
            self.update_candidate_sets(pid);
            if old_hl == new_hl {
                break;
            }
            cur_became_live = new_hl;
        }
    }

    fn on_extant_changed(&mut self, id: u32, new_extant: bool) {
        if self.out_of_order {
            return;
        }
        let Some(node) = self.nodes.get_mut(&id) else {
            return;
        };
        if node.extant == new_extant {
            return;
        }
        let old_hl = node.extant || node.live_branches > 0;
        node.extant = new_extant;
        let new_hl = node.extant || node.live_branches > 0;
        let parent = node.parent;
        self.update_candidate_sets(id);
        if old_hl != new_hl {
            self.propagate_ancestor_live_delta(parent, new_hl);
        }
    }

    fn on_insert(&mut self, id: u32, raw_parent_id: u32, extant: bool) {
        if self.out_of_order {
            return;
        }
        let parent = if raw_parent_id != 0 && self.nodes.contains_key(&raw_parent_id) {
            if raw_parent_id >= id {
                self.out_of_order = true;
                return;
            }
            Some(raw_parent_id)
        } else {
            None
        };
        self.nodes.insert(
            id,
            NodeMeta {
                parent,
                extant,
                live_branches: 0,
                children: BTreeSet::new(),
            },
        );
        if let Some(pid) = parent {
            if let Some(pnode) = self.nodes.get_mut(&pid) {
                pnode.children.insert(id);
            }
        }
        self.update_candidate_sets(id);
        if extant {
            self.propagate_ancestor_live_delta(parent, true);
        }
    }
}

/// Batch-scoped coalescent session amortizing [`StrainArena`] pruning and snapshot updates
/// across thousands of host/field updates while staying bit-identical to standalone calls.
pub struct PruneSession<'a> {
    pub(crate) arena: &'a mut StrainArena,
    forest: Option<ForestIndex>,
    snapshot_verified: bool,
    clean_at_cap: bool,
    dirty_state: bool,
    unpruned_extinct_possible: Option<bool>,
    aborted: bool,
}

impl<'a> PruneSession<'a> {
    /// Opens an incremental coalescent-pruning session over `arena`.
    pub fn new(arena: &'a mut StrainArena) -> Self {
        let initial_extinct = arena.has_unpruned_extinct_cached();
        Self {
            arena,
            forest: None,
            snapshot_verified: false,
            clean_at_cap: false,
            dirty_state: false,
            unpruned_extinct_possible: initial_extinct,
            aborted: false,
        }
    }

    /// Commits any deferred clean-prune snapshot state once and closes the session.
    pub fn finish(mut self) {
        self.sync_clean_snapshot();
        self.aborted = true;
    }

    /// Ends the session without spending time rebuilding the clean-prune snapshot
    /// (intended immediately before an outer batch rollback restores `arena`).
    pub fn abort(mut self) {
        self.aborted = true;
    }

    #[inline]
    fn check_clean_at_cap(&mut self) -> bool {
        if !self.snapshot_verified {
            self.clean_at_cap = self.arena.has_unpruned_extinct == Some(false)
                && self.arena.matches_clean_prune_snapshot();
            self.snapshot_verified = true;
        }
        self.clean_at_cap
    }

    #[inline]
    fn ensure_capacity(&mut self, tick: u64) -> Result<bool, &'static str> {
        if self.arena.strains.len() < STRAIN_CAP {
            return Ok(true);
        }
        if self.check_clean_at_cap() {
            return Ok(false);
        }
        self.try_prune_coalescent(tick)?;
        Ok(self.arena.strains.len() < STRAIN_CAP)
    }

    #[inline]
    fn mark_extant_transition(&mut self, id: u32, was_extant: bool, now_extant: bool) {
        if was_extant == now_extant {
            return;
        }
        self.dirty_state = true;
        self.clean_at_cap = false;
        self.snapshot_verified = true;
        if was_extant && !now_extant {
            self.unpruned_extinct_possible = Some(true);
        } else if self.unpruned_extinct_possible != Some(true) {
            self.unpruned_extinct_possible = None;
        }
        if let Some(f) = self.forest.as_mut() {
            f.on_extant_changed(id, now_extant);
        }
    }

    #[inline]
    fn mark_insert(&mut self, id: u32, raw_parent_id: u32) {
        self.dirty_state = true;
        self.clean_at_cap = false;
        self.snapshot_verified = true;
        self.unpruned_extinct_possible = Some(true);
        if let Some(f) = self.forest.as_mut() {
            f.on_insert(id, raw_parent_id, false);
        }
    }

    fn sync_clean_snapshot(&mut self) {
        if !self.dirty_state {
            return;
        }
        if self.arena.strains.len() < STRAIN_CAP {
            self.arena.has_unpruned_extinct = Some(true);
            self.arena.clean_prune_snapshot = None;
        } else if self.clean_at_cap {
            self.arena.has_unpruned_extinct = Some(false);
            self.arena.clean_prune_snapshot = Some(
                self.arena
                    .strains
                    .iter()
                    .map(|(&id, s)| (id, s.parent_id, s.is_extant()))
                    .collect(),
            );
        } else {
            self.arena.has_unpruned_extinct = self.unpruned_extinct_possible;
            self.arena.clean_prune_snapshot = None;
        }
        self.dirty_state = false;
    }

    /// Runs bounded incremental coalescent pruning over the active `ForestIndex`.
    pub fn try_prune_coalescent(&mut self, tick: u64) -> Result<usize, &'static str> {
        let n = self.arena.strains.len();
        if n == 0 {
            self.arena.has_unpruned_extinct = Some(true);
            self.arena.clean_prune_snapshot = None;
            self.forest = None;
            self.clean_at_cap = false;
            self.snapshot_verified = true;
            self.dirty_state = false;
            self.unpruned_extinct_possible = Some(true);
            return Ok(0);
        }
        if n >= STRAIN_CAP && self.check_clean_at_cap() {
            return Ok(0);
        }

        if self.forest.is_none() {
            self.forest = Some(ForestIndex::build(&self.arena.strains));
        }
        if self.forest.as_ref().is_some_and(|f| f.out_of_order) {
            let pruned = self.arena.try_prune_coalescent(tick)?;
            self.clean_at_cap = self.arena.strains.len() >= STRAIN_CAP;
            self.snapshot_verified = true;
            self.dirty_state = false;
            self.unpruned_extinct_possible = if self.clean_at_cap {
                Some(false)
            } else {
                Some(true)
            };
            return Ok(pruned);
        }

        let forest = self.forest.as_mut().expect("forest built");
        let phase1_count = forest.phase1_candidates.len();
        let after_phase1 = n - phase1_count;
        let do_phase2 =
            after_phase1 > STRAIN_CAP / 2 && !forest.phase2_linear_candidates.is_empty();
        let phase2_count = if do_phase2 {
            forest.phase2_linear_candidates.len()
        } else {
            0
        };
        let total_to_prune = phase1_count + phase2_count;
        let next_total_pruned = self
            .arena
            .total_pruned
            .checked_add(total_to_prune as u64)
            .ok_or("strain prune counter overflow")?;

        let mut pruned = 0usize;
        if phase1_count > 0 {
            let p1_ids = std::mem::take(&mut forest.phase1_candidates);
            for id in p1_ids {
                if let Some(meta) = forest.nodes.remove(&id) {
                    if let Some(pid) = meta.parent {
                        if let Some(pnode) = forest.nodes.get_mut(&pid) {
                            pnode.children.remove(&id);
                        }
                    }
                }
                if let Some(s) = self.arena.strains.remove(&id) {
                    self.arena.push_archive(s, tick);
                    pruned += 1;
                }
            }
        }

        if do_phase2 {
            let frozen_linear = std::mem::take(&mut forest.phase2_linear_candidates);
            let mut resolved_map: BTreeMap<u32, u32> = BTreeMap::new();
            for &lid in &frozen_linear {
                let orig_parent = self.arena.strains[&lid].parent_id;
                let resolved_anc = resolved_map
                    .get(&orig_parent)
                    .copied()
                    .unwrap_or(orig_parent);
                resolved_map.insert(lid, resolved_anc);
            }
            for &lid in &frozen_linear {
                let new_parent_id = resolved_map[&lid];
                let children = forest.nodes[&lid].children.clone();
                let new_parent_in_arena = new_parent_id != 0
                    && forest.nodes.contains_key(&new_parent_id)
                    && !frozen_linear.contains(&new_parent_id);
                for cid in children {
                    if let Some(cs) = self.arena.strains.get_mut(&cid) {
                        cs.parent_id = new_parent_id;
                    }
                    if !frozen_linear.contains(&cid) {
                        if let Some(cmeta) = forest.nodes.get_mut(&cid) {
                            cmeta.parent = if new_parent_in_arena {
                                Some(new_parent_id)
                            } else {
                                None
                            };
                        }
                        if new_parent_in_arena {
                            if let Some(pmeta) = forest.nodes.get_mut(&new_parent_id) {
                                pmeta.children.insert(cid);
                            }
                        }
                    }
                }
            }
            for lid in frozen_linear {
                if let Some(meta) = forest.nodes.remove(&lid) {
                    if let Some(pid) = meta.parent {
                        if let Some(pnode) = forest.nodes.get_mut(&pid) {
                            pnode.children.remove(&lid);
                        }
                    }
                }
                if let Some(s) = self.arena.strains.remove(&lid) {
                    self.arena.push_archive(s, tick);
                    pruned += 1;
                }
            }
        }

        debug_assert_eq!(pruned, total_to_prune);
        self.arena.total_pruned = next_total_pruned;
        if self.arena.strains.len() < STRAIN_CAP {
            self.clean_at_cap = false;
            self.unpruned_extinct_possible = Some(true);
        } else {
            self.clean_at_cap = true;
            self.unpruned_extinct_possible = Some(false);
        }
        self.snapshot_verified = true;
        self.dirty_state = true;
        Ok(pruned)
    }

    pub fn try_insert_excised(
        &mut self,
        tick: u64,
        key: u64,
        neutral_seq: u64,
        cargo: [Option<GeneLocus>; 2],
    ) -> Result<Option<u32>, &'static str> {
        let next_spawned = self
            .arena
            .total_spawned
            .checked_add(1)
            .ok_or("strain spawn counter overflow")?;
        if !self.ensure_capacity(tick)? {
            self.arena.record_capacity_refusal(tick, 1);
            return Ok(None);
        }
        let Some(id) = self.arena.alloc_id() else {
            self.arena.record_capacity_refusal(tick, 1);
            return Ok(None);
        };
        let strain = MobileStrain::new_excised(id, tick, key, neutral_seq, cargo);
        self.arena.strains.insert(id, strain);
        self.arena.peak_arena_occupancy = self
            .arena
            .peak_arena_occupancy
            .max(self.arena.strains.len());
        self.arena.total_spawned = next_spawned;
        self.mark_insert(id, 0);
        Ok(Some(id))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_mutate_daughter(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        parent_id: u32,
        host_genome: &Genome,
        payload_enabled: bool,
        package_prob: f64,
        sub_salt: u64,
    ) -> Result<u32, &'static str> {
        let Some((parent, k_key, k_neu, cargo)) = self.arena.prepare_mutation_outcome(
            seed,
            tick,
            host_id,
            parent_id,
            host_genome,
            payload_enabled,
            package_prob,
            sub_salt,
        ) else {
            return Ok(parent_id);
        };
        let next_spawned = self
            .arena
            .total_spawned
            .checked_add(1)
            .ok_or("strain spawn counter overflow")?;
        if !self.ensure_capacity(tick)? {
            self.arena.record_capacity_refusal(tick, 2);
            return Ok(parent_id);
        }
        let Some(new_id) = self.arena.alloc_id() else {
            self.arena.record_capacity_refusal(tick, 2);
            return Ok(parent_id);
        };
        let daughter = StrainArena::build_daughter_strain(
            seed,
            tick,
            host_id,
            new_id,
            &parent,
            k_key,
            k_neu,
            cargo,
            sub_salt,
        );
        self.arena.strains.insert(new_id, daughter);
        self.arena.peak_arena_occupancy = self
            .arena
            .peak_arena_occupancy
            .max(self.arena.strains.len());
        self.arena.total_spawned = next_spawned;
        self.mark_insert(new_id, parent.id);
        Ok(new_id)
    }

    #[inline]
    pub fn add_field_mass(&mut self, id: u32, delta: i64) {
        if let Some(s) = self.arena.strains.get_mut(&id) {
            let was_extant = s.is_extant();
            s.field_mass = s.field_mass.saturating_add(delta).max(0);
            let now_extant = s.is_extant();
            self.mark_extant_transition(id, was_extant, now_extant);
        }
    }

    #[inline]
    pub fn inc_active_hosts(&mut self, id: u32) {
        if let Some(s) = self.arena.strains.get_mut(&id) {
            let was_extant = s.is_extant();
            s.active_hosts = s.active_hosts.saturating_add(1);
            let now_extant = s.is_extant();
            self.mark_extant_transition(id, was_extant, now_extant);
        }
    }

    #[inline]
    pub fn dec_active_hosts(&mut self, id: u32) {
        if let Some(s) = self.arena.strains.get_mut(&id) {
            let was_extant = s.is_extant();
            s.active_hosts = s.active_hosts.saturating_sub(1);
            let now_extant = s.is_extant();
            self.mark_extant_transition(id, was_extant, now_extant);
        }
    }
}

impl Drop for PruneSession<'_> {
    fn drop(&mut self) {
        if !self.aborted {
            self.sync_clean_snapshot();
        }
    }
}

impl StrainArenaAccess for PruneSession<'_> {
    #[inline]
    fn arena(&self) -> &StrainArena {
        self.arena
    }

    #[inline]
    fn access_mutate_daughter(
        &mut self,
        seed: u64,
        tick: u64,
        host_id: u64,
        parent_id: u32,
        host_genome: &Genome,
        payload_enabled: bool,
        package_prob: f64,
        sub_salt: u64,
    ) -> Result<u32, &'static str> {
        PruneSession::try_mutate_daughter(
            self,
            seed,
            tick,
            host_id,
            parent_id,
            host_genome,
            payload_enabled,
            package_prob,
            sub_salt,
        )
    }

    #[inline]
    fn access_add_field_mass(&mut self, id: u32, delta: i64) {
        PruneSession::add_field_mass(self, id, delta);
    }

    #[inline]
    fn access_inc_active_hosts(&mut self, id: u32) {
        PruneSession::inc_active_hosts(self, id);
    }

    #[inline]
    fn access_dec_active_hosts(&mut self, id: u32) {
        PruneSession::dec_active_hosts(self, id);
    }

    #[inline]
    fn snapshot_arena(&self) -> StrainArena {
        self.arena.clone()
    }

    #[inline]
    fn restore_arena(&mut self, snap: StrainArena) {
        *self.arena = snap;
        self.forest = None;
        self.snapshot_verified = false;
        self.clean_at_cap = false;
        self.dirty_state = false;
        self.unpruned_extinct_possible = self.arena.has_unpruned_extinct_cached();
    }
}
