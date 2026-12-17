//! Authoritative conserved 2,562-cell 2D spherical ocean chemistry Finite-Volume solver
//! tracking exact integer micro-mols (`i64`) of dissolved `O2`, `Co2`, `H2s`, and `Np`.
//!
//! Strict conservation guarantees:
//! - Every cell inventory is non-negative (`amount[c] >= 0`).
//! - At every tick and checkpoint, `sum_c species[c] == ledger.amount(Pool::Ocean, species)`
//!   with **exact zero (`0`) integer drift** (checked by `World::audit`).
//! - Every inter-cell transport step computes ONE signed integer flux `f_ij` per shared wet
//!   Voronoi face `(i < j)`, debiting `-f_ij` from `i` and crediting `+f_ij` to `j`, clamped
//!   to donor inventory so `sum(delta) == 0` by algebraic identity and continents block flow.
//! - Eddy diffusion flux is proportional to concentration difference `(C_i - C_j)` so a
//!   uniform-concentration ocean has identically zero diffusive drift.
//! - Planetary `sim-geo` source/sink deltas reconcile mechanistically: `H2s` to hydrothermal
//!   vents, `Np` to coastal river mouths, and `O2`/`Co2` through ice-free open-water solubility.
use protocol::chemistry::{Ledger, Pool, Species};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sim_geo::{
    mesh::{mesh, CELLS},
    Geo,
};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    OnceLock,
};

static NEXT_CHEM_REV: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_chem_rev() -> u64 {
    loop {
        let r = NEXT_CHEM_REV.fetch_add(1, Ordering::Relaxed);
        if r != 0 {
            return r;
        }
    }
}

pub const CHEM_SPECIES: usize = 4;
pub const IDX_O2: usize = 0;
pub const IDX_CO2: usize = 1;
pub const IDX_H2S: usize = 2;
pub const IDX_NP: usize = 3;

const SPECIES_LIST: [Species; CHEM_SPECIES] =
    [Species::O2, Species::Co2, Species::H2s, Species::Np];

/// Eddy diffusivity fraction per 8-tick FVM step (6 neighbors * 0.012 = 0.072 << 0.5 CFL).
const DIFF_COEFF: f64 = 0.012;
/// Advection Courant scaling factor per 8-tick FVM step (capped at +/-0.04 per face).
const ADV_SCALE: f64 = 0.25;
const ADV_MAX: f64 = 0.04;

struct OceanFace {
    i: u16,
    j: u16,
    /// Unit vector from `i -> j` projected into cell `i`'s `(east, north)` tangent basis.
    dir_i: [f64; 2],
    /// Unit vector from `i -> j` projected into cell `j`'s `(east, north)` tangent basis.
    dir_j: [f64; 2],
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn ocean_faces() -> &'static Vec<OceanFace> {
    static FACES: OnceLock<Vec<OceanFace>> = OnceLock::new();
    FACES.get_or_init(|| {
        let m = mesh();
        let mut east = Vec::with_capacity(CELLS);
        let mut north = Vec::with_capacity(CELLS);
        for i in 0..CELLS {
            let p = m.pos[i];
            let e_raw = [-p[1], p[0], 0.0];
            let en = libm::sqrt(e_raw[0] * e_raw[0] + e_raw[1] * e_raw[1]).max(1e-6);
            let eu = [e_raw[0] / en, e_raw[1] / en, 0.0];
            let nu = [
                p[1] * eu[2] - p[2] * eu[1],
                p[2] * eu[0] - p[0] * eu[2],
                p[0] * eu[1] - p[1] * eu[0],
            ];
            east.push(eu);
            north.push(nu);
        }
        let mut out = Vec::with_capacity(CELLS * 3);
        for i in 0..CELLS {
            let p = m.pos[i];
            for &j in &m.neighbors[i] {
                if j <= i {
                    continue;
                }
                let q = m.pos[j];
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let len = libm::sqrt(dot3(d, d)).max(1e-9);
                let du = [d[0] / len, d[1] / len, d[2] / len];
                out.push(OceanFace {
                    i: i as u16,
                    j: j as u16,
                    dir_i: [dot3(du, east[i]), dot3(du, north[i])],
                    dir_j: [dot3(du, east[j]), dot3(du, north[j])],
                });
            }
        }
        out
    })
}

#[derive(Clone, Copy)]
struct CellIncidentFaces {
    entries: [(u16, i8); 6],
    len: u8,
}

fn ocean_cell_faces() -> &'static Vec<CellIncidentFaces> {
    static CF: OnceLock<Vec<CellIncidentFaces>> = OnceLock::new();
    CF.get_or_init(|| {
        let faces = ocean_faces();
        let mut out = vec![
            CellIncidentFaces {
                entries: [(0, 0); 6],
                len: 0,
            };
            CELLS
        ];
        for (idx, f) in faces.iter().enumerate() {
            let fi = idx as u16;
            let ci = usize::from(f.i);
            let li = usize::from(out[ci].len);
            assert!(li < 6, "cell {ci} degree exceeds 6");
            out[ci].entries[li] = (fi, -1);
            out[ci].len = (li + 1) as u8;
            let cj = usize::from(f.j);
            let lj = usize::from(out[cj].len);
            assert!(lj < 6, "cell {cj} degree exceeds 6");
            out[cj].entries[lj] = (fi, 1);
            out[cj].len = (lj + 1) as u8;
        }
        out
    })
}

/// Exact integer-conserved distribution of signed `delta` across `arr` according to `weights`.
/// Preserves `arr[i] >= 0` for all `i` and `sum(arr_after) == sum(arr_before) + delta` exactly.
fn distribute_weighted(arr: &mut [i64], delta: i64, weights: &[f64]) {
    if delta == 0 || arr.is_empty() {
        return;
    }
    if delta > 0 {
        let mut w_sum = 0.0f64;
        let mut best_i = 0usize;
        let mut best_w = -1.0f64;
        for (i, &w) in weights.iter().enumerate() {
            let ww = if w.is_finite() && w > 0.0 { w } else { 0.0 };
            w_sum += ww;
            if ww > best_w {
                best_w = ww;
                best_i = i;
            }
        }
        if w_sum <= 1e-18 {
            let n = arr.len() as i64;
            let q = delta / n;
            let rem = (delta % n) as usize;
            for (i, v) in arr.iter_mut().enumerate() {
                *v += q + if i < rem { 1 } else { 0 };
            }
            return;
        }
        let mut placed = 0i64;
        let d_f = delta as f64;
        for (i, v) in arr.iter_mut().enumerate() {
            let ww = if weights[i].is_finite() && weights[i] > 0.0 {
                weights[i]
            } else {
                0.0
            };
            if ww > 0.0 {
                let share = ((d_f * (ww / w_sum)) as i64).min(delta - placed);
                if share > 0 {
                    *v += share;
                    placed += share;
                }
            }
        }
        let rem = delta - placed;
        if rem > 0 {
            arr[best_i] += rem;
        }
    } else {
        let mut need = -delta;
        let mut w_sum = 0.0f64;
        for (i, &v) in arr.iter().enumerate() {
            if v > 0 {
                let ww = if weights[i].is_finite() && weights[i] > 0.0 {
                    weights[i]
                } else {
                    1e-6
                };
                w_sum += ww * (v as f64);
            }
        }
        if w_sum > 1e-18 {
            let need_f = need as f64;
            for (i, v) in arr.iter_mut().enumerate() {
                if *v > 0 && need > 0 {
                    let ww = if weights[i].is_finite() && weights[i] > 0.0 {
                        weights[i]
                    } else {
                        1e-6
                    };
                    let share = ((need_f * (ww * (*v as f64) / w_sum)) as i64)
                        .min(*v)
                        .min(need);
                    if share > 0 {
                        *v -= share;
                        need -= share;
                    }
                }
            }
        }
        // Deterministically clear any tiny integer rounding remainder from the largest-stock cells.
        while need > 0 {
            let mut best_i = 0usize;
            let mut best_v = 0i64;
            for (i, &v) in arr.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            if best_v <= 0 {
                break;
            }
            let take = need.min(best_v);
            arr[best_i] -= take;
            need -= take;
        }
    }
}

fn distribute_weighted_i128(arr: &mut [i64], delta: i128, weights: &[f64]) {
    if delta == 0 || arr.is_empty() {
        return;
    }
    if delta >= i128::from(i64::MIN + 1) && delta <= i128::from(i64::MAX) {
        distribute_weighted(arr, delta as i64, weights);
        return;
    }
    let mut rem = delta;
    while rem != 0 {
        let step = rem.clamp(i128::from(i64::MIN + 1), i128::from(i64::MAX)) as i64;
        let before: i128 = arr.iter().map(|&v| i128::from(v)).sum();
        distribute_weighted(arr, step, weights);
        let after: i128 = arr.iter().map(|&v| i128::from(v)).sum();
        let applied = after - before;
        if applied == 0 {
            break;
        }
        rem -= applied;
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OceanChem {
    o2: Vec<i64>,
    co2: Vec<i64>,
    h2s: Vec<i64>,
    np: Vec<i64>,
    /// Reusable zero-allocation FVM delta workspace (never serialized).
    #[serde(skip)]
    #[allow(dead_code)]
    scratch_delta: Vec<[i64; CHEM_SPECIES]>,
    #[serde(skip)]
    scratch_vol: Vec<f64>,
    #[serde(skip)]
    scratch_inv_vol: Vec<f64>,
    #[serde(skip)]
    scratch_uv: Vec<[f64; 2]>,
    #[serde(skip)]
    scratch_face_flux: Vec<[i64; CHEM_SPECIES]>,
    #[serde(skip)]
    scratch_face_geom: Vec<(f64, f64)>,
    #[serde(skip)]
    topo_flow_cache_key: Option<(u64, u64, u64, u64)>,
    #[serde(skip)]
    cached_vol_sum: f64,
    #[serde(skip)]
    cached_totals: Option<[i128; CHEM_SPECIES]>,
    #[serde(skip)]
    rev: u64,
    #[serde(skip)]
    external_mut: bool,
}

impl OceanChem {
    /// Partition initial `Pool::Ocean` ledger stocks across all submerged geodesic cells.
    /// `O2`, `Co2`, `Np` scale with cell water column volume; `H2s` concentrates 65% around
    /// active hydrothermal vents + 35% background ocean volume.
    pub fn new(geo: &Geo, ledger: &Ledger) -> Self {
        let mut chem = Self {
            o2: vec![0; CELLS],
            co2: vec![0; CELLS],
            h2s: vec![0; CELLS],
            np: vec![0; CELLS],
            scratch_delta: Vec::new(),
            scratch_vol: Vec::new(),
            scratch_inv_vol: Vec::new(),
            scratch_uv: Vec::new(),
            scratch_face_flux: Vec::new(),
            scratch_face_geom: Vec::new(),
            topo_flow_cache_key: None,
            cached_vol_sum: 0.0,
            cached_totals: None,
            rev: next_chem_rev(),
            external_mut: false,
        };
        let m = mesh();
        let sea = geo.sea_level_m(0);
        let mut vol_w = vec![0.0f64; CELLS];
        let mut h2s_w = vec![0.0f64; CELLS];
        let mut vol_sum = 0.0f64;
        let mut vent_sum = 0.0f64;
        for i in 0..CELLS {
            let depth = (sea - geo.elevation_m(i, 0)).max(0.0);
            let v = depth * (m.weight[i] as f64);
            vol_w[i] = v;
            vol_sum += v;
            if let Some(site) = geo.site(i, 0) {
                if site.vent {
                    vent_sum += 1.0;
                }
            }
        }
        let inv_vol = if vol_sum > 1e-12 { 1.0 / vol_sum } else { 0.0 };
        let inv_vent = if vent_sum > 0.0 { 1.0 / vent_sum } else { 0.0 };
        for i in 0..CELLS {
            let is_vent = geo.site(i, 0).is_some_and(|s| s.vent);
            h2s_w[i] = 0.35 * vol_w[i] * inv_vol + if is_vent { 0.65 * inv_vent } else { 0.0 };
        }
        distribute_weighted(&mut chem.o2, ledger.amount(Pool::Ocean, Species::O2), &vol_w);
        distribute_weighted(&mut chem.co2, ledger.amount(Pool::Ocean, Species::Co2), &vol_w);
        distribute_weighted(&mut chem.h2s, ledger.amount(Pool::Ocean, Species::H2s), &h2s_w);
        distribute_weighted(&mut chem.np, ledger.amount(Pool::Ocean, Species::Np), &vol_w);
        chem.cached_totals = Some(chem.totals());
        chem
    }

    pub fn is_initialized(&self) -> bool {
        self.o2.len() == CELLS
            && self.co2.len() == CELLS
            && self.h2s.len() == CELLS
            && self.np.len() == CELLS
    }

    #[inline]
    pub fn o2(&self) -> &[i64] {
        &self.o2
    }

    #[inline]
    pub fn co2(&self) -> &[i64] {
        &self.co2
    }

    #[inline]
    pub fn h2s(&self) -> &[i64] {
        &self.h2s
    }

    #[inline]
    pub fn np(&self) -> &[i64] {
        &self.np
    }

    #[inline]
    pub fn rev(&self) -> u64 {
        self.rev
    }

    #[inline]
    pub fn ensure_rev(&mut self) -> u64 {
        if self.rev == 0 {
            self.rev = next_chem_rev();
        }
        self.rev
    }

    #[inline]
    pub fn has_external_mut(&self) -> bool {
        self.external_mut
    }

    #[inline]
    pub fn clear_external_mut(&mut self) {
        self.external_mut = false;
    }

    #[inline]
    pub fn o2_mut(&mut self) -> &mut [i64] {
        self.cached_totals = None;
        self.rev = next_chem_rev();
        self.external_mut = true;
        &mut self.o2
    }

    #[inline]
    pub fn co2_mut(&mut self) -> &mut [i64] {
        self.cached_totals = None;
        self.rev = next_chem_rev();
        self.external_mut = true;
        &mut self.co2
    }

    #[inline]
    pub fn h2s_mut(&mut self) -> &mut [i64] {
        self.cached_totals = None;
        self.rev = next_chem_rev();
        self.external_mut = true;
        &mut self.h2s
    }

    #[inline]
    pub fn np_mut(&mut self) -> &mut [i64] {
        self.cached_totals = None;
        self.rev = next_chem_rev();
        self.external_mut = true;
        &mut self.np
    }

    #[inline]
    pub fn totals(&self) -> [i128; CHEM_SPECIES] {
        let sum = |v: &[i64]| v.iter().map(|&x| i128::from(x)).sum::<i128>();
        [sum(&self.o2), sum(&self.co2), sum(&self.h2s), sum(&self.np)]
    }

    #[inline]
    fn totals_fast(&self) -> [i128; CHEM_SPECIES] {
        self.cached_totals.unwrap_or_else(|| self.totals())
    }

    /// Strict conservation audit checked by `World::audit`: exact `0` drift vs `Pool::Ocean`
    /// and zero negative cells across all 4 dissolved species.
    pub fn audit(&self, ledger: &Ledger) -> Result<(), &'static str> {
        if !self.is_initialized() {
            return Err("ocean chemistry grid uninitialized");
        }
        let slices = [&self.o2, &self.co2, &self.h2s, &self.np];
        for (k, sl) in slices.iter().enumerate() {
            let mut sum = 0i128;
            for &v in sl.iter() {
                if v < 0 {
                    return Err("negative ocean cell chemistry");
                }
                sum += i128::from(v);
            }
            if sum != i128::from(ledger.amount(Pool::Ocean, SPECIES_LIST[k])) {
                return Err("ocean chemistry partition mismatch");
            }
        }
        Ok(())
    }

    /// Reconcile any planetary `sim-geo` (or fixture) changes to `Pool::Ocean` mechanistically:
    /// - `H2s`: credited to hydrothermal vent cells;
    /// - `Np`: credited to coastal river-mouth cells (runoff-fed shelves);
    /// - `O2`, `Co2`: exchanged across ice-free open submerged cells weighted by Henry solubility.
    pub fn reconcile_with_ledger(&mut self, geo: &Geo, tick: u64, ledger: &Ledger) {
        if !self.is_initialized() {
            *self = Self::new(geo, ledger);
            return;
        }
        let target = [
            i128::from(ledger.amount(Pool::Ocean, Species::O2)),
            i128::from(ledger.amount(Pool::Ocean, Species::Co2)),
            i128::from(ledger.amount(Pool::Ocean, Species::H2s)),
            i128::from(ledger.amount(Pool::Ocean, Species::Np)),
        ];
        if self.cached_totals == Some(target) {
            return;
        }
        let cur = self.totals();
        let deltas = [
            target[IDX_O2] - cur[IDX_O2],
            target[IDX_CO2] - cur[IDX_CO2],
            target[IDX_H2S] - cur[IDX_H2S],
            target[IDX_NP] - cur[IDX_NP],
        ];
        if deltas == [0; CHEM_SPECIES] {
            self.cached_totals = Some(cur);
            return;
        }
        let m = mesh();
        let sea = geo.sea_level_m(tick);

        if deltas[IDX_O2] != 0 || deltas[IDX_CO2] != 0 {
            let mut gas_w = vec![0.0f64; CELLS];
            let cell_ice = geo.cell_ice();
            for i in 0..CELLS {
                if geo.elevation_m(i, tick) < sea {
                    let ice_m = cell_ice[i] as f64 / m.weight[i] as f64 * 1e-6;
                    let open = (1.0 - (ice_m / 0.05).clamp(0.0, 1.0)).max(0.0);
                    let temp = geo.cell_temperature_k(i);
                    let sol = ((315.0 - temp).clamp(5.0, 60.0)) / 30.0;
                    gas_w[i] = open * sol * (m.weight[i] as f64);
                }
            }
            if deltas[IDX_O2] != 0 {
                distribute_weighted_i128(&mut self.o2, deltas[IDX_O2], &gas_w);
            }
            if deltas[IDX_CO2] != 0 {
                distribute_weighted_i128(&mut self.co2, deltas[IDX_CO2], &gas_w);
            }
        }
        if deltas[IDX_H2S] != 0 {
            let mut vent_w = vec![0.0f64; CELLS];
            for i in 0..CELLS {
                if geo.elevation_m(i, tick) < sea {
                    let is_vent = geo.site(i, tick).is_some_and(|s| s.vent);
                    vent_w[i] = if is_vent { 1.0 } else { 0.0005 };
                }
            }
            distribute_weighted_i128(&mut self.h2s, deltas[IDX_H2S], &vent_w);
        }
        if deltas[IDX_NP] != 0 {
            let mut np_w = vec![0.0f64; CELLS];
            let flow = geo.flow();
            for i in 0..CELLS {
                let elev = geo.elevation_m(i, tick);
                if elev < sea {
                    let mut river_in = 0.0f64;
                    for &nb in &m.neighbors[i] {
                        if geo.elevation_m(nb, tick) >= sea {
                            river_in += flow[nb].max(0) as f64;
                        }
                    }
                    let shelf = if sea - elev < 10.0 { 0.15 } else { 0.02 };
                    np_w[i] = shelf + (river_in / 1_000_000.0).min(12.0);
                }
            }
            distribute_weighted_i128(&mut self.np, deltas[IDX_NP], &np_w);
        }
        self.cached_totals = Some(self.totals());
        self.rev = next_chem_rev();
    }

    /// Validate and atomically apply exact cell-level biological reaction deltas
    /// `[d_o2, d_co2, d_h2s, d_np]` produced directly by `sim-life`. Rejects without
    /// modifying any cell on length/initialization mismatch, negative underflow, or `i64` overflow.
    pub fn try_apply_bio_deltas(&mut self, deltas: &[[i64; CHEM_SPECIES]]) -> Result<(), &'static str> {
        if deltas.len() != CELLS || !self.is_initialized() {
            return Err("ocean_chem shape or initialization mismatch");
        }
        for c in 0..CELLS {
            let d = deltas[c];
            if d != [0; CHEM_SPECIES] {
                let o2_ok = self.o2[c].checked_add(d[IDX_O2]).is_some_and(|v| v >= 0);
                let co2_ok = self.co2[c].checked_add(d[IDX_CO2]).is_some_and(|v| v >= 0);
                let h2s_ok = self.h2s[c].checked_add(d[IDX_H2S]).is_some_and(|v| v >= 0);
                let np_ok = self.np[c].checked_add(d[IDX_NP]).is_some_and(|v| v >= 0);
                if !(o2_ok && co2_ok && h2s_ok && np_ok) {
                    return Err("ocean_chem bio delta underflow or overflow");
                }
            }
        }
        let mut d_sums = [0i128; CHEM_SPECIES];
        let mut changed = false;
        for c in 0..CELLS {
            let d = deltas[c];
            if d != [0; CHEM_SPECIES] {
                changed = true;
                self.o2[c] += d[IDX_O2];
                self.co2[c] += d[IDX_CO2];
                self.h2s[c] += d[IDX_H2S];
                self.np[c] += d[IDX_NP];
                d_sums[IDX_O2] += i128::from(d[IDX_O2]);
                d_sums[IDX_CO2] += i128::from(d[IDX_CO2]);
                d_sums[IDX_H2S] += i128::from(d[IDX_H2S]);
                d_sums[IDX_NP] += i128::from(d[IDX_NP]);
            }
        }
        if let Some(ref mut ct) = self.cached_totals {
            for k in 0..CHEM_SPECIES {
                ct[k] += d_sums[k];
            }
        }
        if changed {
            self.rev = next_chem_rev();
        }
        Ok(())
    }

    /// Apply exact cell-level biological reaction deltas `[d_o2, d_co2, d_h2s, d_np]`
    /// produced directly by `sim-life` during the biological tick.
    pub fn apply_bio_deltas(&mut self, deltas: &[[i64; CHEM_SPECIES]]) {
        self.try_apply_bio_deltas(deltas)
            .expect("ocean_chem bio delta underflow");
    }

    /// Single-signed-face conservative 2D FVM transport driven by `geo.ocean_current_uv`
    /// plus concentration-gradient eddy diffusion across wet Voronoi faces.
    pub fn step_fvm(&mut self, geo: &Geo, tick: u64) {
        if !self.is_initialized() {
            return;
        }
        let m = mesh();
        let faces = ocean_faces();
        let sea = geo.sea_level_m(tick);
        let cache_key = geo
            .bed_interp_settled(tick)
            .then(|| (sea.to_bits(), geo.l2_phase(), geo.bed_commit(), geo.elev_rev()));
        let cache_hit = cache_key.is_some()
            && self.topo_flow_cache_key == cache_key
            && self.scratch_vol.len() == CELLS
            && self.scratch_inv_vol.len() == CELLS
            && self.scratch_uv.len() == CELLS
            && self.scratch_face_geom.len() == faces.len();
        if !cache_hit {
            if self.scratch_vol.len() != CELLS {
                self.scratch_vol.resize(CELLS, 0.0);
            }
            if self.scratch_inv_vol.len() != CELLS {
                self.scratch_inv_vol.resize(CELLS, 0.0);
            }
            if self.scratch_uv.len() != CELLS {
                self.scratch_uv.resize(CELLS, [0.0; 2]);
            }
            if self.scratch_face_geom.len() != faces.len() {
                self.scratch_face_geom.resize(faces.len(), (0.0, 0.0));
            }
            self.scratch_vol
                .par_chunks_mut(64)
                .zip(self.scratch_inv_vol.par_chunks_mut(64))
                .zip(self.scratch_uv.par_chunks_mut(64))
                .enumerate()
                .for_each(|(ci, ((vols, inv_vols), uvs))| {
                    let base = ci * 64;
                    for off in 0..vols.len() {
                        let i = base + off;
                        let depth = (sea - geo.elevation_m(i, tick)).max(0.0);
                        let v = depth * (m.weight[i] as f64 * 1e-6);
                        vols[off] = v;
                        if v > 1e-9 {
                            inv_vols[off] = 1.0 / v;
                            uvs[off] = geo.ocean_current_uv(i);
                        } else {
                            inv_vols[off] = 0.0;
                            uvs[off] = [0.0, 0.0];
                        }
                    }
                });
            let mut vol_sum = 0.0f64;
            for &v in &self.scratch_vol {
                vol_sum += v;
            }
            let vol_ref = &self.scratch_vol;
            let uv_ref = &self.scratch_uv;
            self.scratch_face_geom
                .par_chunks_mut(128)
                .enumerate()
                .for_each(|(ci, geom_chunk)| {
                    let base = ci * 128;
                    for off in 0..geom_chunk.len() {
                        let f = &faces[base + off];
                        let i = usize::from(f.i);
                        let j = usize::from(f.j);
                        let vi = vol_ref[i];
                        let vj = vol_ref[j];
                        if vi <= 1e-9 || vj <= 1e-9 {
                            geom_chunk[off] = (0.0, 0.0);
                        } else {
                            let ui = uv_ref[i];
                            let uj = uv_ref[j];
                            let u_face = 0.5
                                * ((ui[0] * f.dir_i[0] + ui[1] * f.dir_i[1])
                                    + (uj[0] * f.dir_j[0] + uj[1] * f.dir_j[1]));
                            let a_ij = (u_face * ADV_SCALE).clamp(-ADV_MAX, ADV_MAX);
                            let v_min = vi.min(vj);
                            geom_chunk[off] = (a_ij, v_min);
                        }
                    }
                });
            self.cached_vol_sum = vol_sum;
            self.topo_flow_cache_key = cache_key;
        }

        if self.scratch_face_flux.len() != faces.len() {
            self.scratch_face_flux.resize(faces.len(), [0; CHEM_SPECIES]);
        }
        let inv_vol = &self.scratch_inv_vol;
        let face_geom = &self.scratch_face_geom;
        let o2 = &self.o2;
        let co2 = &self.co2;
        let h2s = &self.h2s;
        let np = &self.np;
        self.scratch_face_flux
            .par_chunks_mut(128)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let base = ci * 128;
                for off in 0..out_chunk.len() {
                    let (a_ij, v_min) = face_geom[base + off];
                    if v_min <= 0.0 {
                        // Dry/continental boundary: zero ocean flux across land!
                        out_chunk[off] = [0; CHEM_SPECIES];
                        continue;
                    }
                    let f = &faces[base + off];
                    let i = usize::from(f.i);
                    let j = usize::from(f.j);
                    let inv_vi = inv_vol[i];
                    let inv_vj = inv_vol[j];

                    let pairs = [o2[i], co2[i], h2s[i], np[i]];
                    let pairs_j = [o2[j], co2[j], h2s[j], np[j]];
                    let mut out_fl = [0i64; CHEM_SPECIES];
                    for k in 0..CHEM_SPECIES {
                        let ai = pairs[k];
                        let aj = pairs_j[k];
                        let ci_conc = ai as f64 * inv_vi;
                        let cj_conc = aj as f64 * inv_vj;
                        let f_diff = DIFF_COEFF * (ci_conc - cj_conc) * v_min;
                        let f_adv = if a_ij >= 0.0 {
                            a_ij * ci_conc * v_min
                        } else {
                            a_ij * cj_conc * v_min
                        };
                        let raw = (f_diff + f_adv) as i64;
                        // Strictly bound single-face transfer to <= 1/8 of donor cell so sum of <= 6 faces
                        // can never drive any cell negative.
                        out_fl[k] = if raw > 0 {
                            raw.min(ai / 8)
                        } else if raw < 0 {
                            -((-raw).min(aj / 8))
                        } else {
                            0
                        };
                    }
                    out_chunk[off] = out_fl;
                }
            });

        let cell_faces = ocean_cell_faces();
        let face_flux = &self.scratch_face_flux;
        self.o2
            .par_chunks_mut(64)
            .zip(self.co2.par_chunks_mut(64))
            .zip(self.h2s.par_chunks_mut(64))
            .zip(self.np.par_chunks_mut(64))
            .enumerate()
            .for_each(|(ci, (((o2_c, co2_c), h2s_c), np_c))| {
                let base = ci * 64;
                for off in 0..o2_c.len() {
                    let c = base + off;
                    let cf = &cell_faces[c];
                    let mut d0 = 0i64;
                    let mut d1 = 0i64;
                    let mut d2 = 0i64;
                    let mut d3 = 0i64;
                    for &(f_idx, sign) in &cf.entries[..usize::from(cf.len)] {
                        let fl = face_flux[usize::from(f_idx)];
                        let s = i64::from(sign);
                        d0 += s * fl[IDX_O2];
                        d1 += s * fl[IDX_CO2];
                        d2 += s * fl[IDX_H2S];
                        d3 += s * fl[IDX_NP];
                    }
                    if (d0 | d1 | d2 | d3) != 0 {
                        o2_c[off] += d0;
                        co2_c[off] += d1;
                        h2s_c[off] += d2;
                        np_c[off] += d3;
                    }
                }
            });
        self.rev = next_chem_rev();
        debug_assert!(self.cached_totals.is_none_or(|ct| ct == self.totals()));
    }

    /// Compute normalized per-cell `(o2_norm, h2s_norm, np_norm, local_omega)` for `EnvCell`.
    #[inline]
    pub fn cell_metrics(
        &self,
        cell: usize,
        geo: &Geo,
        tick: u64,
        global_omega: f64,
        global_co2: f64,
        global_vol: f64,
        mean_o2_conc: f64,
        mean_h2s_conc: f64,
        mean_np_conc: f64,
    ) -> (f64, f64, f64, f64) {
        let sea = geo.sea_level_m(tick);
        let mean_co2_conc = if global_vol > 1e-9 {
            global_co2 / global_vol
        } else {
            1.0
        };
        self.cell_metrics_precomputed(
            cell,
            geo,
            tick,
            sea,
            global_omega,
            mean_co2_conc,
            mean_o2_conc,
            mean_h2s_conc,
            mean_np_conc,
        )
    }

    /// Fast precomputed-sea/mean-CO2 variant of [`Self::cell_metrics`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn cell_metrics_precomputed(
        &self,
        cell: usize,
        geo: &Geo,
        tick: u64,
        sea: f64,
        global_omega: f64,
        mean_co2_conc: f64,
        mean_o2_conc: f64,
        mean_h2s_conc: f64,
        mean_np_conc: f64,
    ) -> (f64, f64, f64, f64) {
        self.cell_metrics_precomputed_elev(
            cell,
            geo.elevation_m(cell, tick),
            sea,
            global_omega,
            mean_co2_conc,
            mean_o2_conc,
            mean_h2s_conc,
            mean_np_conc,
        )
    }

    /// Fast precomputed-elevation variant of [`Self::cell_metrics_precomputed`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn cell_metrics_precomputed_elev(
        &self,
        cell: usize,
        elev_m: f64,
        sea: f64,
        global_omega: f64,
        mean_co2_conc: f64,
        mean_o2_conc: f64,
        mean_h2s_conc: f64,
        mean_np_conc: f64,
    ) -> (f64, f64, f64, f64) {
        let m = mesh();
        let depth = (sea - elev_m).max(0.0);
        let vol = depth * (m.weight[cell] as f64 * 1e-6);
        if vol <= 1e-9 || !self.is_initialized() {
            return (0.0, 0.0, 0.2, global_omega);
        }
        let inv_v = 1.0 / vol;
        let o2_c = self.o2[cell] as f64 * inv_v;
        let h2s_c = self.h2s[cell] as f64 * inv_v;
        let np_c = self.np[cell] as f64 * inv_v;
        let co2_c = self.co2[cell] as f64 * inv_v;

        let o2_norm = if mean_o2_conc > 1e-12 {
            (o2_c / mean_o2_conc).clamp(0.0, 2.5)
        } else {
            0.0
        };
        let h2s_norm = if mean_h2s_conc > 1e-12 {
            (h2s_c / mean_h2s_conc).clamp(0.0, 4.0)
        } else {
            0.0
        };
        let np_norm = if mean_np_conc > 1e-12 {
            (np_c / mean_np_conc).clamp(0.2, 2.5)
        } else {
            0.2
        };
        // Local carbonate saturation `Omega[c]` responds inversely to excess local DIC/CO2
        // (high-CO2 upwelling, volcanic, or hypoxic respired cells have lower local Omega).
        let dic_ratio = if mean_co2_conc > 1e-12 {
            (co2_c / mean_co2_conc).clamp(0.5, 2.5)
        } else {
            1.0
        };
        let local_omega = (global_omega / dic_ratio).clamp(0.2, 8.0);
        (o2_norm, h2s_norm, np_norm, local_omega)
    }

    /// Global submerged volume sum (matching `cell_metrics` volume units) and mean concentrations.
    pub fn global_conc_refs(&self, geo: &Geo, tick: u64) -> (f64, f64, f64, f64) {
        let sea = geo.sea_level_m(tick);
        let vol_sum = if geo.bed_interp_settled(tick)
            && self.topo_flow_cache_key
                == Some((sea.to_bits(), geo.l2_phase(), geo.bed_commit(), geo.elev_rev()))
            && self.scratch_vol.len() == CELLS
        {
            self.cached_vol_sum
        } else {
            let m = mesh();
            let mut sum = 0.0f64;
            for i in 0..CELLS {
                let depth = (sea - geo.elevation_m(i, tick)).max(0.0);
                sum += depth * (m.weight[i] as f64 * 1e-6);
            }
            sum
        };
        let inv_v = if vol_sum > 1e-9 { 1.0 / vol_sum } else { 0.0 };
        let tots = self.totals_fast();
        (
            vol_sum,
            tots[IDX_O2] as f64 * inv_v,
            tots[IDX_H2S] as f64 * inv_v,
            tots[IDX_NP] as f64 * inv_v,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_geo::recommended_initial_stocks;

    #[test]
    fn ocean_chem_conserves_exact_zero_drift_and_uniform_concentration() {
        let geo = Geo::new(20261126);
        let stock = recommended_initial_stocks(&geo);
        let ledger = Ledger::from_stock(stock).unwrap();
        let mut chem = OceanChem::new(&geo, &ledger);
        chem.audit(&ledger).unwrap();

        // Dry cells must carry identically zero ocean solutes.
        let sea = geo.sea_level_m(0);
        for i in 0..CELLS {
            if geo.elevation_m(i, 0) >= sea {
                assert_eq!(chem.o2[i], 0);
                assert_eq!(chem.co2[i], 0);
                assert_eq!(chem.h2s[i], 0);
                assert_eq!(chem.np[i], 0);
            }
        }

        // Exact zero drift across 128 FVM steps with active Stommel ocean currents.
        for t in 1..=128 {
            chem.step_fvm(&geo, t * 8);
            chem.audit(&ledger).unwrap();
        }

        // Uniform concentration test (zero currents -> diffusive flux == 0 identically!).
        let m = mesh();
        let mut uniform = OceanChem {
            o2: vec![0; CELLS],
            co2: vec![0; CELLS],
            h2s: vec![0; CELLS],
            np: vec![0; CELLS],
            ..OceanChem::default()
        };
        let mut sum_o2 = 0i64;
        for i in 0..CELLS {
            let depth = (sea - geo.elevation_m(i, 0)).max(0.0);
            let v = depth * (m.weight[i] as f64 * 1e-6);
            if v > 1e-9 {
                let amt = libm::round(1000.0 * v) as i64;
                uniform.o2[i] = amt;
                sum_o2 += amt;
            }
        }
        let faces = ocean_faces();
        let mut max_diff_flux = 0.0f64;
        for f in faces {
            let i = usize::from(f.i);
            let j = usize::from(f.j);
            let vi = (sea - geo.elevation_m(i, 0)).max(0.0) * (m.weight[i] as f64 * 1e-6);
            let vj = (sea - geo.elevation_m(j, 0)).max(0.0) * (m.weight[j] as f64 * 1e-6);
            if vi > 1e-9 && vj > 1e-9 {
                let ci = uniform.o2[i] as f64 / vi;
                let cj = uniform.o2[j] as f64 / vj;
                let flux = DIFF_COEFF * (ci - cj) * vi.min(vj);
                max_diff_flux = max_diff_flux.max(flux.abs());
            }
        }
        assert!(
            max_diff_flux < 0.02,
            "uniform concentration diffusive error too high: {max_diff_flux} (sum={sum_o2})"
        );
    }

    #[test]
    fn ocean_chem_vent_h2s_plume_and_emergent_lateral_hypoxia() {
        let geo = Geo::new(20261126);
        let stock = recommended_initial_stocks(&geo);
        let mut ledger = Ledger::from_stock(stock).unwrap();
        let mut chem = OceanChem::new(&geo, &ledger);
        let sea = geo.sea_level_m(0);

        // 1. Verify sulfidic vent plumes carry strictly higher H2S concentration than non-vent ocean.
        let mut vent_h2s = 0.0;
        let mut vent_n = 0;
        let mut open_h2s = 0.0;
        let mut open_n = 0;
        for i in 0..CELLS {
            if geo.elevation_m(i, 0) < sea {
                if geo.site(i, 0).is_some_and(|s| s.vent) {
                    vent_h2s += chem.h2s[i] as f64;
                    vent_n += 1;
                } else {
                    open_h2s += chem.h2s[i] as f64;
                    open_n += 1;
                }
            }
        }
        assert!(vent_n > 0 && open_n > 0);
        assert!(
            vent_h2s / vent_n as f64 > 5.0 * (open_h2s / open_n as f64),
            "vent H2S plume not enriched over background ocean"
        );

        // 2. Simulate sustained local benthic respiration in a submerged cell -> persistent lateral
        // hypoxia dead zone (`o2[dead] << distant aerated cell`) with exact 0 conservation drift.
        let dead_cell = (0..CELLS)
            .find(|&i| geo.elevation_m(i, 0) < sea - 2.0 && chem.o2[i] > 50)
            .unwrap();
        let ref_cell = (0..CELLS)
            .rev()
            .find(|&i| i != dead_cell && geo.elevation_m(i, 0) < sea - 2.0 && chem.o2[i] > 50)
            .unwrap();
        let mut bio_deltas = vec![[0i64; CHEM_SPECIES]; CELLS];
        for step in 1..=32u64 {
            let take = chem.o2[dead_cell].min(50);
            if take > 0 {
                // Mirror stoichiometric O2 consumption -> Air::O2 transfer for conservation test.
                ledger.transfer(Pool::Ocean, Pool::Air, Species::O2, take).unwrap();
                bio_deltas[dead_cell][IDX_O2] = -take;
                chem.apply_bio_deltas(&bio_deltas);
                bio_deltas[dead_cell][IDX_O2] = 0;
            }
            chem.step_fvm(&geo, step * 8);
            chem.audit(&ledger).unwrap();
        }
        assert!(
            chem.o2[dead_cell] * 3 < chem.o2[ref_cell],
            "local respiration must establish persistent lateral hypoxia: dead={} ref={}",
            chem.o2[dead_cell],
            chem.o2[ref_cell]
        );

        // 3. Checked bio-delta application rejects wrong shape, uninitialized grid, late underflow,
        // and positive overflow atomically without modifying any cell.
        let snap_o2 = chem.o2.clone();
        let snap_co2 = chem.co2.clone();
        let snap_h2s = chem.h2s.clone();
        let snap_np = chem.np.clone();
        assert!(chem.try_apply_bio_deltas(&[[0; CHEM_SPECIES]; 4]).is_err());
        let mut uninit = OceanChem::default();
        assert!(uninit.try_apply_bio_deltas(&bio_deltas).is_err());

        bio_deltas[0][IDX_O2] = 5;
        bio_deltas[dead_cell][IDX_O2] = -(chem.o2[dead_cell] + 1);
        assert!(chem.try_apply_bio_deltas(&bio_deltas).is_err());
        assert_eq!(chem.o2, snap_o2);
        assert_eq!(chem.co2, snap_co2);
        assert_eq!(chem.h2s, snap_h2s);
        assert_eq!(chem.np, snap_np);

        bio_deltas[dead_cell][IDX_O2] = 0;
        if chem.o2[ref_cell] > 0 {
            bio_deltas[ref_cell][IDX_O2] = i64::MAX;
            assert!(chem.try_apply_bio_deltas(&bio_deltas).is_err());
            assert_eq!(chem.o2, snap_o2);
            assert_eq!(chem.np, snap_np);
        }
    }

    #[test]
    fn ocean_chem_cached_totals_invalidates_and_reconciles_large_i128_deltas() {
        let geo = Geo::new(20261126);
        let stock = recommended_initial_stocks(&geo);
        let ledger = Ledger::from_stock(stock).unwrap();
        let mut chem = OceanChem::new(&geo, &ledger);
        chem.audit(&ledger).unwrap();

        let sea = geo.sea_level_m(0);
        let wet_cells: Vec<usize> = (0..CELLS)
            .filter(|&i| geo.elevation_m(i, 0) < sea - 1.0)
            .take(3)
            .collect();
        assert_eq!(wet_cells.len(), 3);

        // Warm cache, verify +1 umol bump and larger bump via o2_mut() across clone + reconcile.
        let (vol, base_o2_conc, _, _) = chem.global_conc_refs(&geo, 0);
        chem.o2_mut()[wet_cells[0]] += 1;
        let mut plus_one_clone = chem.clone();
        plus_one_clone.reconcile_with_ledger(&geo, 0, &ledger);
        plus_one_clone.audit(&ledger).unwrap();

        let big_bump = libm::round((vol * 10.0).max(1_000.0)) as i64;
        chem.o2_mut()[wet_cells[0]] += big_bump;
        let clone_chem = chem.clone();
        let (_, mutated_o2_conc, _, _) = clone_chem.global_conc_refs(&geo, 0);
        assert!(mutated_o2_conc > base_o2_conc);
        let mut clone_reconcile = clone_chem;
        clone_reconcile.reconcile_with_ledger(&geo, 0, &ledger);
        clone_reconcile.audit(&ledger).unwrap();

        // 3 * 2^62 overflow test against normal ledger target (~3 * 2^62 exceeds i64::MAX).
        let huge = 1i64 << 62;
        for &c in &wet_cells {
            chem.o2_mut()[c] = huge;
        }
        chem.reconcile_with_ledger(&geo, 0, &ledger);
        chem.audit(&ledger).unwrap();
    }

    #[test]
    fn ocean_chem_parallel_gather_matches_serial_scatter() {
        let geo = Geo::new(20261126);
        let stock = recommended_initial_stocks(&geo);
        let ledger = Ledger::from_stock(stock).unwrap();
        let mut chem_gather = OceanChem::new(&geo, &ledger);
        // Inject spatial asymmetry across cells before stepping.
        let sea = geo.sea_level_m(0);
        for c in 0..CELLS {
            if geo.elevation_m(c, 0) < sea {
                chem_gather.h2s[c] += ((c * 13) % 17) as i64;
                chem_gather.np[c] += ((c * 7) % 11) as i64;
            }
        }
        chem_gather.cached_totals = None;
        let mut chem_scatter = chem_gather.clone();

        for step in 1..=8u64 {
            let tick = step * 8;
            chem_gather.step_fvm(&geo, tick);

            // Reference serial scatter on `chem_scatter` using exact same `scratch_face_flux`.
            let sea_s = geo.sea_level_m(tick);
            let m = mesh();
            let faces = ocean_faces();
            let mut vol = vec![0.0f64; CELLS];
            let mut inv_vol = vec![0.0f64; CELLS];
            let mut uv = vec![[0.0f64; 2]; CELLS];
            for i in 0..CELLS {
                let depth = (sea_s - geo.elevation_m(i, tick)).max(0.0);
                let v = depth * (m.weight[i] as f64 * 1e-6);
                vol[i] = v;
                if v > 1e-9 {
                    inv_vol[i] = 1.0 / v;
                    uv[i] = geo.ocean_current_uv(i);
                }
            }
            let mut deltas = vec![[0i64; CHEM_SPECIES]; CELLS];
            for f in faces {
                let i = usize::from(f.i);
                let j = usize::from(f.j);
                let vi = vol[i];
                let vj = vol[j];
                if vi <= 1e-9 || vj <= 1e-9 {
                    continue;
                }
                let ui = uv[i];
                let uj = uv[j];
                let u_face = 0.5
                    * ((ui[0] * f.dir_i[0] + ui[1] * f.dir_i[1])
                        + (uj[0] * f.dir_j[0] + uj[1] * f.dir_j[1]));
                let a_ij = (u_face * ADV_SCALE).clamp(-ADV_MAX, ADV_MAX);
                let v_min = vi.min(vj);
                let inv_vi = inv_vol[i];
                let inv_vj = inv_vol[j];
                let pairs = [
                    chem_scatter.o2[i],
                    chem_scatter.co2[i],
                    chem_scatter.h2s[i],
                    chem_scatter.np[i],
                ];
                let pairs_j = [
                    chem_scatter.o2[j],
                    chem_scatter.co2[j],
                    chem_scatter.h2s[j],
                    chem_scatter.np[j],
                ];
                for k in 0..CHEM_SPECIES {
                    let ai = pairs[k];
                    let aj = pairs_j[k];
                    let ci_conc = ai as f64 * inv_vi;
                    let cj_conc = aj as f64 * inv_vj;
                    let f_diff = DIFF_COEFF * (ci_conc - cj_conc) * v_min;
                    let f_adv = if a_ij >= 0.0 {
                        a_ij * ci_conc * v_min
                    } else {
                        a_ij * cj_conc * v_min
                    };
                    let raw = (f_diff + f_adv) as i64;
                    let fl = if raw > 0 {
                        raw.min(ai / 8)
                    } else if raw < 0 {
                        -((-raw).min(aj / 8))
                    } else {
                        0
                    };
                    deltas[i][k] -= fl;
                    deltas[j][k] += fl;
                }
            }
            for c in 0..CELLS {
                chem_scatter.o2[c] += deltas[c][IDX_O2];
                chem_scatter.co2[c] += deltas[c][IDX_CO2];
                chem_scatter.h2s[c] += deltas[c][IDX_H2S];
                chem_scatter.np[c] += deltas[c][IDX_NP];
            }
            assert_eq!(chem_gather.o2, chem_scatter.o2);
            assert_eq!(chem_gather.co2, chem_scatter.co2);
            assert_eq!(chem_gather.h2s, chem_scatter.h2s);
            assert_eq!(chem_gather.np, chem_scatter.np);
        }
    }
}
