//! Conserved per-cell top-`K_v = 8` free-particle field (`Pool::Particles`, `Species::Organic`)
//! with antisymmetric `i64` integer neighbor fluxes (`F_ij = -F_ji`) and UV/thermal decay.

use crate::strain::{draw_f64, StrainArena, StrainArenaAccess};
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

#[derive(Clone, Debug, Default)]
pub(crate) struct FieldUndoLog {
    cells: Vec<(usize, [CellParticleSlot; MAX_CELL_STRAINS])>,
    cd: Vec<(usize, i64)>,
    total_mass: i64,
    total_overflow_detritus: i64,
    total_decayed_detritus: i64,
    total_transported: i64,
}

impl FieldUndoLog {
    #[inline]
    pub(crate) fn begin(field: &ParticleField) -> Self {
        Self {
            cells: Vec::new(),
            cd: Vec::new(),
            total_mass: field.total_mass,
            total_overflow_detritus: field.total_overflow_detritus,
            total_decayed_detritus: field.total_decayed_detritus,
            total_transported: field.total_transported,
        }
    }

    pub(crate) fn rollback(&self, field: &mut ParticleField, mut cd_out: Option<&mut [i64]>) {
        for &(cell, slots) in self.cells.iter().rev() {
            field.cells[cell] = slots;
        }
        if let Some(cd) = cd_out.as_deref_mut() {
            for &(cell, prev) in self.cd.iter().rev() {
                cd[cell] = prev;
            }
        }
        field.total_mass = self.total_mass;
        field.total_overflow_detritus = self.total_overflow_detritus;
        field.total_decayed_detritus = self.total_decayed_detritus;
        field.total_transported = self.total_transported;
    }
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
    pub fn cell_mass_i128(&self, cell: usize) -> i128 {
        self.cells[cell].iter().map(|s| i128::from(s.mass_umol)).sum()
    }

    #[inline]
    pub fn cell_mass(&self, cell: usize) -> i64 {
        self.cell_mass_i128(cell)
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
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

    /// Recomputes exact `i128` total mass across every cell slot from scratch.
    pub fn recompute_total_mass_i128(&self) -> i128 {
        self.cells
            .iter()
            .flat_map(|row| row.iter())
            .map(|s| i128::from(s.mass_umol))
            .sum()
    }

    /// Recomputes exact total mass across every cell slot from scratch (clamped to `i64`).
    pub fn recompute_total_mass(&self) -> i64 {
        self.recompute_total_mass_i128()
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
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
        arena: Option<&mut StrainArena>,
    ) -> Result<i64, &'static str> {
        self.deposit_particles_with_access(cell, strain_id, mass_umol, ledger, arena)
    }

    pub(crate) fn deposit_particles_with_access<A: StrainArenaAccess>(
        &mut self,
        cell: usize,
        strain_id: u32,
        mass_umol: i64,
        ledger: &mut Ledger,
        arena: Option<&mut A>,
    ) -> Result<i64, &'static str> {
        self.deposit_particles_with_undo(cell, strain_id, mass_umol, ledger, arena, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn deposit_particles_with_undo<A: StrainArenaAccess>(
        &mut self,
        cell: usize,
        strain_id: u32,
        mass_umol: i64,
        ledger: &mut Ledger,
        mut arena: Option<&mut A>,
        mut undo: Option<&mut FieldUndoLog>,
        mut arena_masses: Option<&mut Vec<(u32, i64)>>,
    ) -> Result<i64, &'static str> {
        if mass_umol == 0 {
            return Ok(0);
        }
        if mass_umol < 0 || strain_id == 0 || cell >= self.cells.len() {
            return Err("invalid particle deposit");
        }
        if let Some(a) = arena.as_deref() {
            if a.get(strain_id).is_none() {
                return Err("unknown strain id");
            }
        }

        let slots = &mut self.cells[cell];

        // Case A: Strain already occupies a slot in this cell.
        if let Some(pos) = slots.iter().position(|s| s.strain_id == strain_id) {
            let next_slot = slots[pos]
                .mass_umol
                .checked_add(mass_umol)
                .ok_or("particle slot overflow")?;
            let next_total = self
                .total_mass
                .checked_add(mass_umol)
                .ok_or("particle field mass overflow")?;
            if let Some(u) = undo.as_deref_mut() {
                u.cells.push((cell, *slots));
            }
            slots[pos].mass_umol = next_slot;
            self.total_mass = next_total;
            if let Some(a) = arena.as_deref_mut() {
                if let (Some(am), Some(s)) = (arena_masses.as_deref_mut(), a.get(strain_id)) {
                    am.push((strain_id, s.field_mass));
                }
                a.access_add_field_mass(strain_id, mass_umol);
            }
            Self::sort_cell_slots(slots);
            return Ok(0);
        }

        // Case B: An empty slot is available.
        if let Some(pos) = slots.iter().position(|s| s.strain_id == 0) {
            let next_total = self
                .total_mass
                .checked_add(mass_umol)
                .ok_or("particle field mass overflow")?;
            if let Some(u) = undo.as_deref_mut() {
                u.cells.push((cell, *slots));
            }
            slots[pos] = CellParticleSlot {
                strain_id,
                mass_umol,
            };
            self.total_mass = next_total;
            if let Some(a) = arena.as_deref_mut() {
                if let (Some(am), Some(s)) = (arena_masses.as_deref_mut(), a.get(strain_id)) {
                    am.push((strain_id, s.field_mass));
                }
                a.access_add_field_mass(strain_id, mass_umol);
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
            let next_total = self
                .total_mass
                .checked_sub(evicted.mass_umol)
                .ok_or("particle total underflow")?
                .checked_add(mass_umol)
                .ok_or("particle total overflow")?;
            let next_ov = self
                .total_overflow_detritus
                .checked_add(evicted.mass_umol)
                .ok_or("overflow detritus counter overflow")?;
            ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, evicted.mass_umol)?;
            if let Some(u) = undo.as_deref_mut() {
                u.cells.push((cell, *slots));
            }
            self.total_mass = next_total;
            self.total_overflow_detritus = next_ov;
            if let Some(a) = arena.as_deref_mut() {
                if let Some(am) = arena_masses.as_deref_mut() {
                    if let Some(s_ev) = a.get(evicted.strain_id) {
                        am.push((evicted.strain_id, s_ev.field_mass));
                    }
                    if let Some(s_in) = a.get(strain_id) {
                        am.push((strain_id, s_in.field_mass));
                    }
                }
                a.access_add_field_mass(evicted.strain_id, -evicted.mass_umol);
                a.access_add_field_mass(strain_id, mass_umol);
            }
            slots[min_idx] = CellParticleSlot {
                strain_id,
                mass_umol,
            };
            Self::sort_cell_slots(slots);
            Ok(evicted.mass_umol)
        } else {
            let next_ov = self
                .total_overflow_detritus
                .checked_add(mass_umol)
                .ok_or("overflow detritus counter overflow")?;
            ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, mass_umol)?;
            self.total_overflow_detritus = next_ov;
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
        if from_pool == Pool::Particles {
            return Err("cannot fund particle deposit from Pool::Particles");
        }
        if mass_umol == 0 {
            return Ok(0);
        }
        if mass_umol < 0 || strain_id == 0 || cell >= self.cells.len() {
            return Err("invalid deposit_from_pool");
        }
        let ledger_backup = ledger.clone();
        ledger.transfer(from_pool, Pool::Particles, Species::Organic, mass_umol)?;
        match self.deposit_particles(cell, strain_id, mass_umol, ledger, arena) {
            Ok(evicted) => Ok(evicted),
            Err(e) => {
                *ledger = ledger_backup;
                Err(e)
            }
        }
    }

    /// Withdraws up to `max_mass` of `strain_id` from `cell` while keeping it inside
    /// `Pool::Particles` (e.g. entering a host infection or departing along an advection edge).
    pub fn withdraw_particles(
        &mut self,
        cell: usize,
        strain_id: u32,
        max_mass: i64,
        arena: Option<&mut StrainArena>,
    ) -> i64 {
        self.withdraw_particles_with_access(cell, strain_id, max_mass, arena)
    }

    pub(crate) fn withdraw_particles_with_access<A: StrainArenaAccess>(
        &mut self,
        cell: usize,
        strain_id: u32,
        max_mass: i64,
        arena: Option<&mut A>,
    ) -> i64 {
        self.withdraw_particles_with_undo(cell, strain_id, max_mass, arena, None, None)
    }

    fn withdraw_particles_with_undo<A: StrainArenaAccess>(
        &mut self,
        cell: usize,
        strain_id: u32,
        max_mass: i64,
        mut arena: Option<&mut A>,
        mut undo: Option<&mut FieldUndoLog>,
        mut arena_masses: Option<&mut Vec<(u32, i64)>>,
    ) -> i64 {
        if max_mass <= 0 || strain_id == 0 || cell >= self.cells.len() {
            return 0;
        }
        let slots = &mut self.cells[cell];
        let mut taken = 0i64;
        if let Some(pos) = slots.iter().position(|s| s.strain_id == strain_id) {
            taken = max_mass.min(slots[pos].mass_umol);
            if taken > 0 {
                if let Some(u) = undo.as_deref_mut() {
                    u.cells.push((cell, *slots));
                }
                slots[pos].mass_umol -= taken;
                if slots[pos].mass_umol == 0 {
                    slots[pos].strain_id = 0;
                }
            }
        }
        if taken > 0 {
            self.total_mass -= taken;
            if let Some(a) = arena.as_deref_mut() {
                if let (Some(am), Some(s)) = (arena_masses.as_deref_mut(), a.get(strain_id)) {
                    am.push((strain_id, s.field_mass));
                }
                a.access_add_field_mass(strain_id, -taken);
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
        arena: Option<&mut StrainArena>,
        cell_detritus_deltas: Option<&mut [i64]>,
    ) -> Result<(i64, i64), &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        self.transport_spatial_with_access(
            neighbors,
            diffusivity,
            advect_bias,
            ledger,
            arena,
            cell_detritus_deltas,
        )
    }

    pub(crate) fn transport_spatial_with_access<F, A: StrainArenaAccess>(
        &mut self,
        neighbors: &[Vec<usize>],
        diffusivity: f64,
        advect_bias: F,
        ledger: &mut Ledger,
        mut arena: Option<&mut A>,
        mut cell_detritus_deltas: Option<&mut [i64]>,
    ) -> Result<(i64, i64), &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        let mut undo = FieldUndoLog::begin(self);
        let ledger_backup = ledger.clone();
        let arena_backup = arena.as_deref().map(|a| a.snapshot_arena());
        match self.transport_spatial_with_undo(
            neighbors,
            diffusivity,
            advect_bias,
            ledger,
            arena.as_deref_mut(),
            cell_detritus_deltas.as_deref_mut(),
            &mut undo,
            None,
            false,
        ) {
            Ok(v) => Ok(v),
            Err(e) => {
                undo.rollback(self, cell_detritus_deltas);
                *ledger = ledger_backup;
                if let (Some(a), Some(ab)) = (arena, arena_backup) {
                    a.restore_arena(ab);
                }
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transport_spatial_with_undo<F, A: StrainArenaAccess>(
        &mut self,
        neighbors: &[Vec<usize>],
        diffusivity: f64,
        advect_bias: F,
        ledger: &mut Ledger,
        mut arena: Option<&mut A>,
        mut cell_detritus_deltas: Option<&mut [i64]>,
        undo: &mut FieldUndoLog,
        mut arena_masses: Option<&mut Vec<(u32, i64)>>,
        sym_neighbors: bool,
    ) -> Result<(i64, i64), &'static str>
    where
        F: Fn(usize, usize) -> f64,
    {
        let n = self.cells.len();
        if neighbors.len() < n {
            return Err("neighbor table smaller than particle field");
        }
        if let Some(cd) = cell_detritus_deltas.as_deref() {
            if cd.len() < n {
                return Err("cell detritus slice smaller than particle field");
            }
        }
        if self.total_mass == 0 {
            return Ok((0, 0));
        }

        // Phase 0: Compute antisymmetric edge transfers `(from, to, strain_id, flux)` on `i < j`.
        let mut transfers: Vec<(usize, usize, u32, i64)> = Vec::new();
        let mut eval_edge = |i: usize, j: usize| {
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
        };

        let mut active_cells: Vec<usize> = Vec::new();
        if sym_neighbors {
            for (c, slots) in self.cells.iter().enumerate() {
                if slots[0].mass_umol != 0 {
                    active_cells.push(c);
                }
            }
        }
        if sym_neighbors && active_cells.len().saturating_mul(16) < n {
            let mut cand_edges: Vec<(u32, u32, u32)> = Vec::new();
            for &c in &active_cells {
                for (k, &nbr) in neighbors[c].iter().enumerate() {
                    if nbr >= n {
                        continue;
                    }
                    if c < nbr {
                        cand_edges.push((c as u32, k as u32, nbr as u32));
                    } else if nbr < c && self.cells[nbr][0].mass_umol == 0 {
                        for (pos, &rn) in neighbors[nbr].iter().enumerate() {
                            if rn == c {
                                cand_edges.push((nbr as u32, pos as u32, c as u32));
                            }
                        }
                    }
                }
            }
            cand_edges.sort_unstable();
            cand_edges.dedup();
            #[cfg(debug_assertions)]
            {
                let mut dense_edges: Vec<(u32, u32, u32)> = Vec::new();
                for i in 0..n {
                    let i_empty = self.cells[i][0].mass_umol == 0;
                    for (k, &j) in neighbors[i].iter().enumerate() {
                        if j >= n || i >= j {
                            continue;
                        }
                        if i_empty && self.cells[j][0].mass_umol == 0 {
                            continue;
                        }
                        dense_edges.push((i as u32, k as u32, j as u32));
                    }
                }
                debug_assert_eq!(cand_edges, dense_edges);
            }
            for &(u, _, v) in &cand_edges {
                eval_edge(u as usize, v as usize);
            }
        } else {
            for i in 0..n {
                let i_empty = self.cells[i][0].mass_umol == 0;
                for &j in &neighbors[i] {
                    if j >= n || i >= j {
                        continue;
                    }
                    if i_empty && self.cells[j][0].mass_umol == 0 {
                        continue;
                    }
                    eval_edge(i, j);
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
            let taken = self.withdraw_particles_with_undo(
                from,
                sid,
                f,
                arena.as_deref_mut(),
                Some(undo),
                arena_masses.as_deref_mut(),
            );
            if taken > 0 {
                inflows.push((to, sid, taken));
                transported = transported
                    .checked_add(taken)
                    .ok_or("particle transport total overflow")?;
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
                sum_mass = sum_mass
                    .checked_add(inflows[idx].2)
                    .ok_or("particle inflow mass overflow")?;
                idx += 1;
            }
            let ov = self.deposit_particles_with_undo(
                cell,
                sid,
                sum_mass,
                ledger,
                arena.as_deref_mut(),
                Some(undo),
                arena_masses.as_deref_mut(),
            )?;
            if ov > 0 {
                overflow = overflow
                    .checked_add(ov)
                    .ok_or("particle transport overflow sum")?;
                if let Some(cd) = cell_detritus_deltas.as_deref_mut() {
                    let next_cd = cd[cell]
                        .checked_add(ov)
                        .ok_or("cell detritus delta overflow")?;
                    undo.cd.push((cell, cd[cell]));
                    cd[cell] = next_cd;
                }
            }
        }
        let next_transported = self
            .total_transported
            .checked_add(transported)
            .ok_or("particle transport counter overflow")?;
        self.total_transported = next_transported;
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
        arena: Option<&mut StrainArena>,
        cell_detritus_deltas: Option<&mut [i64]>,
    ) -> Result<i64, &'static str> {
        self.decay_spatial_with_access(
            seed,
            tick,
            cell_env,
            ledger,
            arena,
            cell_detritus_deltas,
        )
    }

    pub(crate) fn decay_spatial_with_access<A: StrainArenaAccess>(
        &mut self,
        seed: u64,
        tick: u64,
        cell_env: &[CellParticleEnv],
        ledger: &mut Ledger,
        arena: Option<&mut A>,
        cell_detritus_deltas: Option<&mut [i64]>,
    ) -> Result<i64, &'static str> {
        self.decay_spatial_with_undo(seed, tick, cell_env, ledger, arena, cell_detritus_deltas, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decay_spatial_with_undo<A: StrainArenaAccess>(
        &mut self,
        seed: u64,
        tick: u64,
        cell_env: &[CellParticleEnv],
        ledger: &mut Ledger,
        mut arena: Option<&mut A>,
        mut cell_detritus_deltas: Option<&mut [i64]>,
        mut undo: Option<&mut FieldUndoLog>,
        mut arena_masses: Option<&mut Vec<(u32, i64)>>,
    ) -> Result<i64, &'static str> {
        let n = self.cells.len();
        if let Some(cd) = cell_detritus_deltas.as_deref() {
            if cd.len() < n {
                return Err("cell detritus slice smaller than particle field");
            }
        }
        if self.total_mass == 0 {
            return Ok(0);
        }
        let default_env = CellParticleEnv::default();
        let mut total_decayed: i128 = 0;
        let mut pending: Vec<(usize, usize, u32, i64)> = Vec::new();
        let mut cell_totals: Vec<(usize, i64)> = Vec::new();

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

            let slots = &self.cells[cell];
            let mut cell_decayed = 0i64;
            for (slot_idx, slot) in slots.iter().enumerate() {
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
                    pending.push((cell, slot_idx, slot.strain_id, dec));
                    cell_decayed = cell_decayed
                        .checked_add(dec)
                        .ok_or("cell particle decay overflow")?;
                    total_decayed += i128::from(dec);
                }
            }
            if cell_decayed > 0 {
                if let Some(cd) = cell_detritus_deltas.as_deref() {
                    let _ = cd[cell]
                        .checked_add(cell_decayed)
                        .ok_or("cell detritus delta overflow")?;
                }
                cell_totals.push((cell, cell_decayed));
            }
        }

        if total_decayed > 0 {
            let total_i64 =
                i64::try_from(total_decayed).map_err(|_| "particle decay overflow")?;
            let next_total = self
                .total_mass
                .checked_sub(total_i64)
                .ok_or("particle total underflow")?;
            let next_decayed = self
                .total_decayed_detritus
                .checked_add(total_i64)
                .ok_or("decayed detritus counter overflow")?;
            ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, total_i64)?;
            if let Some(u) = undo.as_deref_mut() {
                for &(cell, _) in &cell_totals {
                    u.cells.push((cell, self.cells[cell]));
                }
                if let Some(cd) = cell_detritus_deltas.as_deref() {
                    for &(cell, _) in &cell_totals {
                        u.cd.push((cell, cd[cell]));
                    }
                }
            }
            for (cell, slot_idx, sid, dec) in pending {
                let slot = &mut self.cells[cell][slot_idx];
                slot.mass_umol -= dec;
                if slot.mass_umol == 0 {
                    slot.strain_id = 0;
                }
                if let Some(a) = arena.as_deref_mut() {
                    if let (Some(am), Some(s)) = (arena_masses.as_deref_mut(), a.get(sid)) {
                        am.push((sid, s.field_mass));
                    }
                    a.access_add_field_mass(sid, -dec);
                }
            }
            if let Some(cd) = cell_detritus_deltas.as_deref_mut() {
                for &(cell, cell_decayed) in &cell_totals {
                    cd[cell] += cell_decayed;
                }
            }
            for &(cell, _) in &cell_totals {
                Self::sort_cell_slots(&mut self.cells[cell]);
            }
            self.total_mass = next_total;
            self.total_decayed_detritus = next_decayed;
            return Ok(total_i64);
        }
        Ok(0)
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
                if i > 0
                    && (slots[i - 1].mass_umol, slots[i - 1].strain_id)
                        < (s.mass_umol, s.strain_id)
                {
                    return Err("unsorted particle cell slots");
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
        if self.total_mass < 0 || self.recompute_total_mass_i128() != i128::from(self.total_mass) {
            return Err("particle field cached mass mismatch");
        }
        Ok(())
    }

    /// Standalone audit when no hosts hold intracellular/microbiome particle mass.
    pub fn audit_standalone(&self, ledger: &Ledger) -> Result<(), &'static str> {
        self.audit_slots()?;
        let expected = ledger.amount(Pool::Particles, Species::Organic);
        if expected < 0 || self.recompute_total_mass_i128() != i128::from(expected) {
            return Err("particle field ledger partition mismatch");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    #[test]
    fn decay_spatial_exact_ledger_closure_and_uv_thermal_monotonicity() {
        let mut stock = [[0i64; SPECIES]; POOLS];
        stock[Pool::Detritus as usize][Species::Organic as usize] = 1_000_000;
        let mut led = Ledger::from_stock(stock).unwrap();
        let totals0 = led.totals();
        let mut pf = ParticleField::new(4);
        pf.deposit_from_pool(Pool::Detritus, 0, 1, 20_000, &mut led, None)
            .unwrap();
        pf.deposit_from_pool(Pool::Detritus, 1, 1, 20_000, &mut led, None)
            .unwrap();
        pf.deposit_from_pool(Pool::Detritus, 2, 1, 20_000, &mut led, None)
            .unwrap();
        let env = [
            CellParticleEnv {
                uv_transmittance: 0.0,
                temperature_k: 288.0,
                ..CellParticleEnv::default()
            },
            CellParticleEnv {
                uv_transmittance: 1.0,
                temperature_k: 288.0,
                ..CellParticleEnv::default()
            },
            CellParticleEnv {
                uv_transmittance: 0.0,
                temperature_k: 330.0,
                ..CellParticleEnv::default()
            },
            CellParticleEnv::default(),
        ];
        let p_before = led.amount(Pool::Particles, Species::Organic);
        let d_before = led.amount(Pool::Detritus, Species::Organic);
        let mut deltas = vec![0i64; 4];
        let mut decayed_total = 0i64;
        for step in 1..=8u64 {
            decayed_total += pf
                .decay_spatial(42, step * 16, &env, &mut led, None, Some(&mut deltas))
                .unwrap();
        }
        let p_after = led.amount(Pool::Particles, Species::Organic);
        let d_after = led.amount(Pool::Detritus, Species::Organic);
        assert_eq!(led.totals(), totals0, "8-invariant drift");
        assert_eq!(p_before - p_after, decayed_total);
        assert_eq!(d_after - d_before, decayed_total);
        assert_eq!(deltas.iter().sum::<i64>(), decayed_total);
        assert!(decayed_total > 0);
        // Both UV exposure (cell 1) and high temperature (cell 2) must decay faster than cold dark cell 0.
        assert!(deltas[1] > deltas[0], "UV decay must exceed dark baseline: {deltas:?}");
        assert!(deltas[2] > deltas[0], "Thermal decay must exceed cold baseline: {deltas:?}");
        pf.audit_standalone(&led).unwrap();
    }
}
