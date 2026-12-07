//! Conserved per-cell top-`K_v = 8` free-particle field (`Pool::Particles`, `Species::Organic`)
//! with antisymmetric `i64` integer neighbor fluxes (`F_ij = -F_ji`) and UV/thermal decay.

use crate::strain::{draw_f64, StrainArena};
use protocol::chemistry::{Ledger, Pool, Species};
use serde::{Deserialize, Serialize};

/// Top-`K_v` distinct mobile strains tracked per geodesic cell.
pub const MAX_CELL_STRAINS: usize = 8;

/// Default level-4 icosphere cell count matching `sim-geo::mesh::CELLS`.
pub const DEFAULT_CELLS: usize = 2562;

/// Single cell-local particle abundance slot (`strain_id == 0` iff `mass_umol == 0`).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CellParticleSlot {
    pub strain_id: u32,
    pub mass_umol: i64,
}

/// Physical local environment affecting extracellular particle inactivation and transport.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct CellParticleEnv {
    /// UV transmittance in `[0.0, 1.0]` (high surface UV accelerates particle inactivation).
    pub uv_transmittance: f64,
    /// Local fluid/air temperature in Kelvin (high temperature accelerates thermal denaturation).
    pub temperature_k: f64,
    /// Optional local flow speed in m/s.
    pub flow_speed_ms: f64,
}

impl Default for CellParticleEnv {
    fn default() -> Self {
        Self {
            uv_transmittance: 0.10,
            temperature_k: 288.0,
            flow_speed_ms: 0.10,
        }
    }
}

/// Diagnostic mass transfers produced by a single field step.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct FieldStepStats {
    pub transported_umol: i64,
    pub overflow_to_detritus_umol: i64,
    pub decayed_to_detritus_umol: i64,
    pub pruned_strains: usize,
}

/// Conserved spatial free-particle field across all geodesic cells.
///
/// Every micromole stored in `cells` is accounted for in `Pool::Particles` (`Species::Organic`).
/// Overflow beyond 8 slots per cell and UV/thermal decay always transfer exact `i64` mass
/// from `Pool::Particles` back to `Pool::Detritus`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParticleField {
    pub cells: Vec<[CellParticleSlot; MAX_CELL_STRAINS]>,
    pub total_mass: i64,
    pub total_overflow_detritus: i64,
    pub total_decayed_detritus: i64,
    pub total_transported: i64,
}

impl Default for ParticleField {
    fn default() -> Self {
        Self::new(DEFAULT_CELLS)
    }
}

impl ParticleField {
    /// Allocates an empty particle field (strictly 0 particles at Tick 0).
    pub fn new(num_cells: usize) -> Self {
        Self {
            cells: vec![[CellParticleSlot::default(); MAX_CELL_STRAINS]; num_cells],
            total_mass: 0,
            total_overflow_detritus: 0,
            total_decayed_detritus: 0,
            total_transported: 0,
        }
    }

    #[inline]
    pub fn num_cells(&self) -> usize {
        self.cells.len()
    }

    #[inline]
    pub fn cell_slots(&self, cell: usize) -> &[CellParticleSlot; MAX_CELL_STRAINS] {
        &self.cells[cell]
    }

    #[inline]
    pub fn cell_mass(&self, cell: usize) -> i64 {
        self.cells[cell].iter().map(|s| s.mass_umol).sum()
    }

    /// Returns `true` iff `cell` contains at least one extracellular particle slot.
    /// Relies on `sort_cell_slots` maintaining descending `(mass_umol, strain_id)` order.
    #[inline]
    pub fn cell_has_particles(&self, cell: usize) -> bool {
        self.cells.get(cell).is_some_and(|row| row[0].mass_umol > 0)
    }

    #[inline]
    pub fn strain_mass_in_cell(&self, cell: usize, strain_id: u32) -> i64 {
        if strain_id == 0 {
            return 0;
        }
        for s in &self.cells[cell] {
            if s.strain_id == strain_id {
                return s.mass_umol;
            }
        }
        0
    }

    /// Cached total mass in the free-particle field (`i64` micromoles).
    #[inline]
    pub fn total_mass(&self) -> i64 {
        self.total_mass
    }

    /// Recomputes exact total mass across every cell slot from scratch.
    pub fn recompute_total_mass(&self) -> i64 {
        self.cells
            .iter()
            .flat_map(|row| row.iter())
            .map(|s| s.mass_umol)
            .sum()
    }

    /// Zeros all active cell particle slots (`total_mass = 0`) while preserving cumulative
    /// historical transport/decay/overflow counters.
    pub fn clear_particles_preserving_counters(&mut self) {
        for row in &mut self.cells {
            *row = [CellParticleSlot::default(); MAX_CELL_STRAINS];
        }
        self.total_mass = 0;
    }

    /// Canonical descending sort of a cell's 8 slots by `(mass_umol, strain_id)`.
    #[inline]
    fn sort_cell_slots(slots: &mut [CellParticleSlot; MAX_CELL_STRAINS]) {
        slots.sort_unstable_by(|a, b| {
            b.mass_umol
                .cmp(&a.mass_umol)
                .then_with(|| b.strain_id.cmp(&a.strain_id))
        });
    }

    /// Deposits `mass_umol` that is ALREADY accounted inside `Pool::Particles` into `cell`.
    ///
    /// If `cell` already holds 8 other distinct strains, the smallest strain's mass is
    /// evicted cleanly `Pool::Particles -> Pool::Detritus` via `ledger`.
    /// Returns the exact micromoles evicted to `Pool::Detritus`.
    pub fn deposit_particles(
        &mut self,
        cell: usize,
        strain_id: u32,
        mass_umol: i64,
        ledger: &mut Ledger,
        mut arena: Option<&mut StrainArena>,
    ) -> Result<i64, &'static str> {
        if mass_umol == 0 {
            return Ok(0);
        }
        if mass_umol < 0 || strain_id == 0 || cell >= self.cells.len() {
            return Err("invalid particle deposit");
        }

        let slots = &mut self.cells[cell];

        // Case A: Strain already occupies a slot in this cell.
        if let Some(slot) = slots.iter_mut().find(|s| s.strain_id == strain_id) {
            slot.mass_umol = slot
                .mass_umol
                .checked_add(mass_umol)
                .ok_or("particle slot overflow")?;
            self.total_mass = self
                .total_mass
                .checked_add(mass_umol)
                .ok_or("particle field mass overflow")?;
            if let Some(a) = arena.as_deref_mut() {
                a.add_field_mass(strain_id, mass_umol);
            }
            Self::sort_cell_slots(slots);
            return Ok(0);
        }

        // Case B: An empty slot is available.
        if let Some(slot) = slots.iter_mut().find(|s| s.strain_id == 0) {
            *slot = CellParticleSlot {
                strain_id,
                mass_umol,
            };
            self.total_mass = self
                .total_mass
                .checked_add(mass_umol)
                .ok_or("particle field mass overflow")?;
            if let Some(a) = arena.as_deref_mut() {
                a.add_field_mass(strain_id, mass_umol);
            }
            Self::sort_cell_slots(slots);
            return Ok(0);
        }

        // Case C: All 8 slots are occupied by other strains -> deterministic top-8 eviction.
        let mut min_idx = 0usize;
        for i in 1..MAX_CELL_STRAINS {
            let a = slots[i];
            let b = slots[min_idx];
            if a.mass_umol < b.mass_umol
                || (a.mass_umol == b.mass_umol && a.strain_id < b.strain_id)
            {
                min_idx = i;
            }
        }

        if mass_umol > slots[min_idx].mass_umol {
            let evicted = slots[min_idx];
            ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, evicted.mass_umol)?;
            self.total_mass = self
                .total_mass
                .checked_sub(evicted.mass_umol)
                .ok_or("particle total underflow")?
                .checked_add(mass_umol)
                .ok_or("particle total overflow")?;
            self.total_overflow_detritus = self
                .total_overflow_detritus
                .saturating_add(evicted.mass_umol);
            if let Some(a) = arena.as_deref_mut() {
                a.add_field_mass(evicted.strain_id, -evicted.mass_umol);
                a.add_field_mass(strain_id, mass_umol);
            }
            slots[min_idx] = CellParticleSlot {
                strain_id,
                mass_umol,
            };
            Self::sort_cell_slots(slots);
            Ok(evicted.mass_umol)
        } else {
            ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, mass_umol)?;
            self.total_overflow_detritus = self.total_overflow_detritus.saturating_add(mass_umol);
            Ok(mass_umol)
        }
    }

    /// Transfers `mass_umol` of `Species::Organic` from `from_pool` into `Pool::Particles`
    /// and deposits it into `cell`.
    pub fn deposit_from_pool(
        &mut self,
        from_pool: Pool,
        cell: usize,
        strain_id: u32,
        mass_umol: i64,
        ledger: &mut Ledger,
        arena: Option<&mut StrainArena>,
    ) -> Result<i64, &'static str> {
        if mass_umol == 0 {
            return Ok(0);
        }
        if mass_umol < 0 || strain_id == 0 || cell >= self.cells.len() {
            return Err("invalid deposit_from_pool");
        }
        ledger.transfer(from_pool, Pool::Particles, Species::Organic, mass_umol)?;
        self.deposit_particles(cell, strain_id, mass_umol, ledger, arena)
    }

    /// Withdraws up to `max_mass` of `strain_id` from `cell` while keeping it inside
    /// `Pool::Particles` (e.g. entering a host infection or departing along an advection edge).
    pub fn withdraw_particles(
        &mut self,
        cell: usize,
        strain_id: u32,
        max_mass: i64,
        mut arena: Option<&mut StrainArena>,
    ) -> i64 {
        if max_mass <= 0 || strain_id == 0 || cell >= self.cells.len() {
            return 0;
        }
        let slots = &mut self.cells[cell];
        let mut taken = 0i64;
        for slot in slots.iter_mut() {
            if slot.strain_id == strain_id {
                taken = max_mass.min(slot.mass_umol);
                slot.mass_umol -= taken;
                if slot.mass_umol == 0 {
                    slot.strain_id = 0;
                }
                break;
            }
        }
        if taken > 0 {
            self.total_mass -= taken;
            if let Some(a) = arena.as_deref_mut() {
                a.add_field_mass(strain_id, -taken);
            }
            Self::sort_cell_slots(slots);
        }
        taken
    }

    /// Advects and diffuses particles across geodesic neighbor edges using strictly
    /// antisymmetric `i64` integer fluxes (`F_ij = -F_ji`).
    ///
    /// Returns `(transported_umol, overflow_to_detritus_umol)`.
    pub fn transport<F>(
        &mut self,
        neighbors: &[Vec<usize>],
        diffusivity: f64,
        advect_bias: F,
        ledger: &mut Ledger,
        arena: Option<&mut StrainArena>,
    ) -> Result<(i64, i64), &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        self.transport_spatial(neighbors, diffusivity, advect_bias, ledger, arena, None)
    }

    /// Advects and diffuses particles while crediting per-cell slot evictions to `cell_detritus_deltas`.
    pub fn transport_spatial<F>(
        &mut self,
        neighbors: &[Vec<usize>],
        diffusivity: f64,
        advect_bias: F,
        ledger: &mut Ledger,
        mut arena: Option<&mut StrainArena>,
        mut cell_detritus_deltas: Option<&mut [i64]>,
    ) -> Result<(i64, i64), &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        let n = self.cells.len();
        if neighbors.len() < n {
            return Err("neighbor table smaller than particle field");
        }
        if self.total_mass == 0 {
            return Ok((0, 0));
        }

        // Phase 0: Compute antisymmetric edge transfers `(from, to, strain_id, flux)` on `i < j`.
        let mut transfers: Vec<(usize, usize, u32, i64)> = Vec::new();
        for i in 0..n {
            let i_empty = self.cells[i][0].mass_umol == 0;
            for &j in &neighbors[i] {
                if j >= n || i >= j {
                    continue;
                }
                if i_empty && self.cells[j][0].mass_umol == 0 {
                    continue;
                }

                // Collect unique active strain IDs present in either endpoint (at most 16).
                let mut union_ids = [0u32; MAX_CELL_STRAINS * 2];
                let mut ulen = 0usize;
                for s in &self.cells[i] {
                    if s.strain_id != 0 {
                        union_ids[ulen] = s.strain_id;
                        ulen += 1;
                    }
                }
                for s in &self.cells[j] {
                    if s.strain_id != 0 && !union_ids[..ulen].contains(&s.strain_id) {
                        union_ids[ulen] = s.strain_id;
                        ulen += 1;
                    }
                }
                union_ids[..ulen].sort_unstable();

                let max_deg = neighbors[i].len().max(neighbors[j].len()).max(1) as f64;
                let rate = if diffusivity.is_finite() {
                    diffusivity.clamp(0.0, 0.35 / max_deg)
                } else {
                    0.0
                };
                let raw_bias = advect_bias(i, j);
                let bias = if raw_bias.is_finite() {
                    raw_bias.clamp(-0.10 / max_deg, 0.10 / max_deg)
                } else {
                    0.0
                };

                for &sid in &union_ids[..ulen] {
                    let m_i = self.strain_mass_in_cell(i, sid);
                    let m_j = self.strain_mass_in_cell(j, sid);
                    let diff_f = rate * (m_i as f64 - m_j as f64);
                    let adv_f = if bias >= 0.0 {
                        bias * (m_i as f64)
                    } else {
                        bias * (m_j as f64)
                    };
                    // `trunc(-x) == -trunc(x)` guarantees exact antisymmetry F_ij = -F_ji.
                    let f_ij = libm::trunc(diff_f + adv_f) as i64;
                    if f_ij > 0 {
                        transfers.push((i, j, sid, f_ij));
                    } else if f_ij < 0 {
                        transfers.push((j, i, sid, -f_ij));
                    }
                }
            }
        }

        if transfers.is_empty() {
            return Ok((0, 0));
        }

        // Phase 1: Withdraw all outflows cleanly; record exact withdrawn amounts as inflows.
        let mut inflows: Vec<(usize, u32, i64)> = Vec::with_capacity(transfers.len());
        let mut transported = 0i64;
        for (from, to, sid, f) in transfers {
            let taken = self.withdraw_particles(from, sid, f, arena.as_deref_mut());
            if taken > 0 {
                inflows.push((to, sid, taken));
                transported += taken;
            }
        }

        // Phase 2: Sort & coalesce inflows by `(cell, strain_id)` for deterministic deposition.
        inflows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut overflow = 0i64;
        let mut idx = 0usize;
        while idx < inflows.len() {
            let (cell, sid, mut sum_mass) = inflows[idx];
            idx += 1;
            while idx < inflows.len() && inflows[idx].0 == cell && inflows[idx].1 == sid {
                sum_mass += inflows[idx].2;
                idx += 1;
            }
            let ov = self.deposit_particles(cell, sid, sum_mass, ledger, arena.as_deref_mut())?;
            if ov > 0 {
                overflow += ov;
                if let Some(cd) = cell_detritus_deltas.as_deref_mut() {
                    if let Some(slot) = cd.get_mut(cell) {
                        *slot += ov;
                    }
                }
            }
        }

        self.total_transported = self.total_transported.saturating_add(transported);
        Ok((transported, overflow))
    }

    /// Applies physical UV inactivation and thermal denaturation across all active cells,
    /// transferring exact decayed `i64` micromoles `Pool::Particles -> Pool::Detritus`.
    pub fn decay(
        &mut self,
        seed: u64,
        tick: u64,
        cell_env: &[CellParticleEnv],
        ledger: &mut Ledger,
        arena: Option<&mut StrainArena>,
    ) -> Result<i64, &'static str> {
        self.decay_spatial(seed, tick, cell_env, ledger, arena, None)
    }

    /// Applies UV/thermal particle decay and credits each decaying cell's `cell_detritus_deltas`.
    pub fn decay_spatial(
        &mut self,
        seed: u64,
        tick: u64,
        cell_env: &[CellParticleEnv],
        ledger: &mut Ledger,
        mut arena: Option<&mut StrainArena>,
        mut cell_detritus_deltas: Option<&mut [i64]>,
    ) -> Result<i64, &'static str> {
        if self.total_mass == 0 {
            return Ok(0);
        }
        let n = self.cells.len();
        let default_env = CellParticleEnv::default();
        let mut total_decayed = 0i64;

        for cell in 0..n {
            if self.cells[cell][0].mass_umol == 0 {
                continue;
            }
            let env = cell_env.get(cell).copied().unwrap_or(default_env);
            let uv = if env.uv_transmittance.is_finite() {
                env.uv_transmittance.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let temp_k = if env.temperature_k.is_finite() {
                env.temperature_k
            } else {
                288.0
            };
            let dt_hot = (temp_k - 295.0).max(0.0).min(80.0);
            let r_base = 0.0008;
            let r_uv = 0.008 * uv;
            let r_temp = 0.0004 * (libm::exp(0.06 * dt_hot) - 1.0);
            let frac = (r_base + r_uv + r_temp).clamp(0.0, 0.50);

            let slots = &mut self.cells[cell];
            let mut modified = false;
            let mut cell_decayed = 0i64;
            for slot in slots.iter_mut() {
                if slot.strain_id == 0 || slot.mass_umol <= 0 {
                    continue;
                }
                let expected = (slot.mass_umol as f64) * frac;
                let whole = libm::floor(expected) as i64;
                let rem = expected - (whole as f64);
                let extra = if rem > 0.0
                    && draw_f64(
                        seed,
                        tick,
                        ((cell as u64) << 32) | u64::from(slot.strain_id),
                        0xDEC4,
                    ) < rem
                {
                    1
                } else {
                    0
                };
                let dec = (whole + extra).min(slot.mass_umol);
                if dec > 0 {
                    let sid = slot.strain_id;
                    slot.mass_umol -= dec;
                    if slot.mass_umol == 0 {
                        slot.strain_id = 0;
                    }
                    total_decayed += dec;
                    cell_decayed += dec;
                    if let Some(a) = arena.as_deref_mut() {
                        a.add_field_mass(sid, -dec);
                    }
                    modified = true;
                }
            }
            if cell_decayed > 0 {
                if let Some(cd) = cell_detritus_deltas.as_deref_mut() {
                    if let Some(slot) = cd.get_mut(cell) {
                        *slot += cell_decayed;
                    }
                }
            }
            if modified {
                Self::sort_cell_slots(slots);
            }
        }

        if total_decayed > 0 {
            ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, total_decayed)?;
            self.total_mass -= total_decayed;
            self.total_decayed_detritus = self.total_decayed_detritus.saturating_add(total_decayed);
        }
        Ok(total_decayed)
    }

    /// Validates internal slot integrity (non-negative mass, sentinel consistency, no duplicates).
    pub fn audit_slots(&self) -> Result<(), &'static str> {
        for slots in &self.cells {
            for i in 0..MAX_CELL_STRAINS {
                let s = slots[i];
                if s.mass_umol < 0 {
                    return Err("negative particle slot mass");
                }
                if (s.strain_id == 0) != (s.mass_umol == 0) {
                    return Err("particle slot sentinel mismatch");
                }
                if s.strain_id != 0 {
                    for other in &slots[(i + 1)..MAX_CELL_STRAINS] {
                        if other.strain_id == s.strain_id {
                            return Err("duplicate strain_id in cell particle slots");
                        }
                    }
                }
            }
        }
        if self.recompute_total_mass() != self.total_mass {
            return Err("particle field cached mass mismatch");
        }
        Ok(())
    }

    /// Standalone audit when no hosts hold intracellular/microbiome particle mass.
    pub fn audit_standalone(&self, ledger: &Ledger) -> Result<(), &'static str> {
        self.audit_slots()?;
        if self.total_mass != ledger.amount(Pool::Particles, Species::Organic) {
            return Err("particle field ledger partition mismatch");
        }
        Ok(())
    }
}
