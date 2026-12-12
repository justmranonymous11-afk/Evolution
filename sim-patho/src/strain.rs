//! Bounded mobile-replicator strain arena (`<= STRAIN_CAP = 4096`) with coalescent
//! phylogenetic pruning, exact key-vs-neutral substitution accounting (`omega_epi`),
//! and host gene-locus cargo packaging.

use protocol::{draw, GeneLocus, Genome, STRAIN_CAP};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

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
        }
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
            return Ok(None);
        }
        let Some(id) = self.alloc_id() else {
            return Ok(None);
        };
        let strain = MobileStrain::new_excised(id, tick, key, neutral_seq, cargo);
        self.strains.insert(id, strain);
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
        self.total_spawned = next_spawned;
        self.has_unpruned_extinct = Some(true);
        self.clean_prune_snapshot = None;
        Ok(id)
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
        let Some(parent) = self.strains.get(&parent_id).cloned() else {
            return Ok(parent_id);
        };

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
            return Ok(parent_id);
        }

        let next_spawned = self
            .total_spawned
            .checked_add(1)
            .ok_or("strain spawn counter overflow")?;
        if !self.ensure_capacity(tick)? {
            return Ok(parent_id);
        }
        let Some(new_id) = self.alloc_id() else {
            return Ok(parent_id);
        };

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
        let hijack_rate = (parent.hijack_rate + (jitter(11) * 0.006) as f32).clamp(0.01, 0.25);
        let burst_delta = libm::round(jitter(12) * 3.0) as i64;
        let burst_threshold = parent.burst_threshold.saturating_add(burst_delta).clamp(12, 400);
        let latency_prob = (parent.latency_prob + (jitter(13) * 0.015) as f32).clamp(0.0, 0.85);
        let stress_excision_threshold =
            (parent.stress_excision_threshold + (jitter(14) * 0.02) as f32).clamp(0.15, 0.95);

        let daughter = MobileStrain {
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
        };
        self.strains.insert(new_id, daughter);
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

        // Flat ascending-ID vectors (exact BTreeMap iteration order, zero per-node map allocs).
        let mut ids = Vec::with_capacity(n);
        let mut parent_ids = Vec::with_capacity(n);
        let mut extant = Vec::with_capacity(n);
        for (&id, s) in &self.strains {
            ids.push(id);
            parent_ids.push(s.parent_id);
            extant.push(s.is_extant());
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

        // Fast single reverse pass when all parent_id < id (the 99.99% normal case);
        // fall back to flat convergence loop only if custom IDs were inserted out of order.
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

        // Precompute exact Phase 1 + Phase 2 counts and validate `total_pruned` before mutating.
        let phase1_count = (0..n).filter(|&i| !extant[i] && !has_live[i]).count();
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
            let resolve = |start_id: u32| -> u32 {
                let mut cur_id = start_id;
                let mut steps = 0usize;
                while let Ok(ci) = ids.binary_search(&cur_id) {
                    if !is_linear[ci] {
                        break;
                    }
                    let next_id = parent_ids[ci];
                    if next_id == cur_id || steps > n {
                        return 0;
                    }
                    cur_id = next_id;
                    steps += 1;
                }
                cur_id
            };
            for s in self.strains.values_mut() {
                if let Ok(pi) = ids.binary_search(&s.parent_id) {
                    if is_linear[pi] {
                        s.parent_id = resolve(s.parent_id);
                    }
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
