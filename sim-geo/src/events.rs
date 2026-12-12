//! Cataclysmic impact & large igneous province (LIP) physics.
//! Optical depths are nondimensional. Supports multiple concurrent events,
//! Collins (2005) pi-scaling crater excavation, linear shallow-water tsunami
//! propagation at c = sqrt(g*h) on the 2,562-cell sphere, Sedov-Taylor shockwaves,
//! global conserved Ir fallout, and volcanic lava/ash telemetry fields.

use crate::hydrology::mesh_geom;
use crate::mesh::{dot, mesh, CELLS, RADIUS};
use protocol::chemistry::{Ledger, Pool, Species};
use serde::{Deserialize, Serialize};

pub const IMPACT_WINDOW: u64 = 256;
pub const LIP_WINDOW: u64 = 98_304;
pub const SETTLING_TICKS: f64 = 49_152.0;
pub const WAVE_DT_S: f64 = 0.05;

pub fn attenuation(tau: f64, mu: f64) -> f64 {
    if mu <= 0.0 {
        0.0
    } else {
        libm::exp(-tau.max(0.0) / mu.min(1.0))
    }
}

pub fn tsunami_ms(depth_m: f64) -> f64 {
    libm::sqrt(9.81 * depth_m.max(0.0))
}

/// Gravity-regime transient crater (Collins et al. 2005). Inputs must be in SI.
pub fn transient_crater(
    projectile_m: f64,
    velocity_ms: f64,
    angle_rad: f64,
    density_ratio: f64,
    gravity: f64,
) -> f64 {
    1.161
        * libm::pow(density_ratio, 1.0 / 3.0)
        * libm::pow(projectile_m, 0.78)
        * libm::pow(velocity_ms, 0.44)
        * libm::pow(gravity, -0.22)
        * libm::pow(libm::sin(angle_rad).max(1e-6), 1.0 / 3.0)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum EventKind {
    Impact,
    Lip,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveEvent {
    pub kind: EventKind,
    pub start_tick: u64,
    pub site: u16,
    pub projectile_m: f64,
    pub velocity_ms: f64,
    pub angle_rad: f64,
    pub crater_diam_m: f64,
    pub ir_target: i64,
    pub ir_injected: i64,
    pub ir_deposited: i64,
    pub carbon_quota: Option<i64>,
    pub co2_released: i64,
    pub so2_target: i64,
    pub so2_released: i64,
    pub excavated: bool,
    pub tsunami_seeded: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Events {
    pub impact: Option<u64>,
    pub lip: Option<u64>,
    pub deposited_ir: i64,
    pub injected_ir: i64,
    pub carbon_quota: Option<i64>,
    pub released_co2: i64,
    pub released_so2: i64,
    pub site: u16,
    pub active: Vec<ActiveEvent>,
    pub cell_ir_umol: Vec<i64>,
    pub ir_cursor: usize,
    pub tsunami_m: Vec<f64>,
    pub tsunami_prev_m: Vec<f64>,
    #[serde(skip)]
    pub(crate) tsunami_next_m: Vec<f64>,
    pub tsunami_active: bool,
    pub lava_flux: Vec<f64>,
    pub lava_temp_k: Vec<f64>,
    pub ash_plume: Vec<f64>,
    pub crater_diam_m: f64,
    pub shockwave_r_m: f64,
    pub impact_stage: u8,
}

impl Default for Events {
    fn default() -> Self {
        Self {
            impact: None,
            lip: None,
            deposited_ir: 0,
            injected_ir: 0,
            carbon_quota: None,
            released_co2: 0,
            released_so2: 0,
            site: 0,
            active: Vec::new(),
            cell_ir_umol: vec![0; CELLS],
            ir_cursor: 0,
            tsunami_m: vec![0.0; CELLS],
            tsunami_prev_m: vec![0.0; CELLS],
            tsunami_next_m: vec![0.0; CELLS],
            tsunami_active: false,
            lava_flux: vec![0.0; CELLS],
            lava_temp_k: vec![288.0; CELLS],
            ash_plume: vec![0.0; CELLS],
            crater_diam_m: 0.0,
            shockwave_r_m: 0.0,
            impact_stage: 0,
        }
    }
}

impl Events {
    fn window(tick: u64, start: Option<u64>, width: u64) -> f64 {
        start
            .and_then(|s| tick.checked_sub(s))
            .map_or(0.0, |t| (t as f64 / width as f64).min(1.0))
    }

    // Solution to d(tau)/dt = j - tau/T with constant source over width.
    fn tau(tick: u64, start: Option<u64>, width: u64, settle: f64, integral: f64) -> f64 {
        let Some(age) = start.and_then(|s| tick.checked_sub(s)) else {
            return 0.0;
        };
        let rise =
            -(integral * settle / width as f64) * libm::expm1(-(age.min(width) as f64) / settle);
        rise * libm::exp(-(age.saturating_sub(width) as f64) / settle)
    }

    pub fn add_impact(&mut self, start_tick: u64, site: u16, projectile_m: f64, velocity_ms: f64, angle_rad: f64) {
        if self.impact.is_none() {
            self.impact = Some(start_tick);
            self.site = site;
        }
        let d_tc = transient_crater(projectile_m, velocity_ms, angle_rad, 1.0, 9.81);
        let final_diam = 1.25 * d_tc;
        self.crater_diam_m = self.crater_diam_m.max(final_diam);
        self.active.push(ActiveEvent {
            kind: EventKind::Impact,
            start_tick,
            site: site % (CELLS as u16),
            projectile_m,
            velocity_ms,
            angle_rad,
            crater_diam_m: final_diam,
            ir_target: 65_536,
            ir_injected: 0,
            ir_deposited: 0,
            carbon_quota: None,
            co2_released: 0,
            so2_target: 0,
            so2_released: 0,
            excavated: false,
            tsunami_seeded: false,
        });
    }

    pub fn add_lip(&mut self, start_tick: u64, site: u16) {
        if self.lip.is_none() {
            self.lip = Some(start_tick);
        }
        self.active.push(ActiveEvent {
            kind: EventKind::Lip,
            start_tick,
            site: site % (CELLS as u16),
            projectile_m: 0.0,
            velocity_ms: 0.0,
            angle_rad: 0.0,
            crater_diam_m: 0.0,
            ir_target: 0,
            ir_injected: 0,
            ir_deposited: 0,
            carbon_quota: None,
            co2_released: 0,
            so2_target: 262_144,
            so2_released: 0,
            excavated: false,
            tsunami_seeded: false,
        });
    }

    pub fn has_live_work(&self, tick: u64) -> bool {
        if self.tsunami_active {
            return true;
        }
        let impact_end = IMPACT_WINDOW + (SETTLING_TICKS as u64 * 6);
        let lip_end = LIP_WINDOW + 163_840;
        for ev in &self.active {
            match ev.kind {
                EventKind::Impact => {
                    if tick <= ev.start_tick.saturating_add(impact_end) {
                        return true;
                    }
                }
                EventKind::Lip => {
                    if tick <= ev.start_tick.saturating_add(lip_end) {
                        return true;
                    }
                }
            }
        }
        self.impact.is_some_and(|s| tick <= s.saturating_add(impact_end))
            || self.lip.is_some_and(|s| tick <= s.saturating_add(lip_end))
    }

    pub fn dust(&self, tick: u64) -> f64 {
        let mut total = 0.0;
        let mut used_active = false;
        for ev in &self.active {
            if ev.kind == EventKind::Impact {
                used_active = true;
                total += Self::tau(tick, Some(ev.start_tick), IMPACT_WINDOW, SETTLING_TICKS, 2.8);
            }
        }
        if used_active {
            total
        } else {
            Self::tau(tick, self.impact, IMPACT_WINDOW, SETTLING_TICKS, 2.8)
        }
    }

    pub fn sulfate(&self, tick: u64) -> f64 {
        let mut total = 0.0;
        let mut used_active = false;
        for ev in &self.active {
            if ev.kind == EventKind::Lip {
                used_active = true;
                total += Self::tau(
                    tick,
                    Some(ev.start_tick),
                    LIP_WINDOW,
                    8192.0,
                    ev.so2_released as f64 / 32_768.0,
                );
            }
        }
        if used_active {
            total
        } else {
            Self::tau(
                tick,
                self.lip,
                LIP_WINDOW,
                8192.0,
                self.released_so2 as f64 / 32_768.0,
            )
        }
    }

    pub fn distribute_ir(&mut self, n: i64) -> Result<Vec<i32>, &'static str> {
        if n <= 0 {
            return Ok(Vec::new());
        }
        if self.cell_ir_umol.len() != CELLS {
            return Err("cell_ir_umol length mismatch");
        }
        let mut per_cell = vec![0i32; CELLS];
        let mut next_cell_ir = self.cell_ir_umol.clone();
        let mut next_cursor = self.ir_cursor;
        let m = mesh();
        let total_w: i128 = m.weight.iter().map(|&w| i128::from(w)).sum();
        let mut allocated = 0i64;
        for i in 0..CELLS {
            let share = i64::try_from((i128::from(n) * i128::from(m.weight[i])) / total_w)
                .map_err(|_| "ir cell share overflow")?;
            per_cell[i] = i32::try_from(share).map_err(|_| "ir per_cell i32 overflow")?;
            next_cell_ir[i] = next_cell_ir[i]
                .checked_add(share)
                .ok_or("cell_ir_umol overflow")?;
            allocated = allocated
                .checked_add(share)
                .ok_or("ir allocated overflow")?;
        }
        let mut rem = n
            .checked_sub(allocated)
            .ok_or("ir remainder underflow")?;
        while rem > 0 {
            let idx = next_cursor % CELLS;
            next_cursor = (idx + 131) % CELLS;
            per_cell[idx] = per_cell[idx]
                .checked_add(1)
                .ok_or("ir per_cell i32 overflow")?;
            next_cell_ir[idx] = next_cell_ir[idx]
                .checked_add(1)
                .ok_or("cell_ir_umol overflow")?;
            rem -= 1;
        }
        self.cell_ir_umol = next_cell_ir;
        self.ir_cursor = next_cursor;
        Ok(per_cell)
    }

    pub fn material(&mut self, tick: u64, book: &mut Ledger) -> Result<Vec<i32>, &'static str> {
        use Pool::*;
        use Species::*;
        if self.impact.is_none()
            && self.lip.is_none()
            && self.active.is_empty()
            && (book.amount(Air, So2) < 2 || book.amount(Air, O2) < 1 || book.amount(Ocean, Water) < 2)
        {
            return Ok(Vec::new());
        }
        let self_backup = self.clone();
        let book_backup = book.clone();
        match self.material_inner(tick, book) {
            Ok(res) => Ok(res),
            Err(e) => {
                *self = self_backup;
                *book = book_backup;
                Err(e)
            }
        }
    }

    fn material_inner(&mut self, tick: u64, book: &mut Ledger) -> Result<Vec<i32>, &'static str> {
        use Pool::*;
        use Species::*;
        // Ensure legacy impact/lip flags also register in `active` if set externally.
        if let Some(s) = self.impact {
            if !self.active.iter().any(|e| e.kind == EventKind::Impact && e.start_tick == s) {
                let site = self.site;
                self.add_impact(s, site, 0.25, 12_000.0, std::f64::consts::FRAC_PI_4);
            }
        }
        if let Some(s) = self.lip {
            if !self.active.iter().any(|e| e.kind == EventKind::Lip && e.start_tick == s) {
                let site = self.site;
                self.add_lip(s, site);
            }
        }

        let mut total_ir_deposited_now = 0i64;

        for idx in 0..self.active.len() {
            let kind = self.active[idx].kind;
            let start = self.active[idx].start_tick;
            match kind {
                EventKind::Impact => {
                    let target = self.active[idx].ir_target;
                    let w = Self::window(tick, Some(start), IMPACT_WINDOW);
                    let ir_due = if w >= 1.0 {
                        target
                    } else {
                        ((target as f64 * w) as i64).min(target)
                    };
                    let n = ir_due
                        .saturating_sub(self.active[idx].ir_injected)
                        .max(0)
                        .min(book.amount(Space, Ir));
                    if n > 0 {
                        let next_ev_inj = self.active[idx]
                            .ir_injected
                            .checked_add(n)
                            .ok_or("impact ir_injected overflow")?;
                        let next_tot_inj = self
                            .injected_ir
                            .checked_add(n)
                            .ok_or("events injected_ir overflow")?;
                        book.transfer(Space, Air, Ir, n)?;
                        self.active[idx].ir_injected = next_ev_inj;
                        self.injected_ir = next_tot_inj;
                    }
                    let tau_ev =
                        Self::tau(tick, Some(start), IMPACT_WINDOW, SETTLING_TICKS, 2.8);
                    let in_air = (tau_ev / 2.8 * target as f64) as i64;
                    let dep = self.active[idx]
                        .ir_injected
                        .saturating_sub(self.active[idx].ir_deposited)
                        .saturating_sub(in_air)
                        .max(0)
                        .min(book.amount(Air, Ir));
                    if dep > 0 {
                        let next_ev_dep = self.active[idx]
                            .ir_deposited
                            .checked_add(dep)
                            .ok_or("impact ir_deposited overflow")?;
                        let next_tot_dep = self
                            .deposited_ir
                            .checked_add(dep)
                            .ok_or("events deposited_ir overflow")?;
                        let next_dep_now = total_ir_deposited_now
                            .checked_add(dep)
                            .ok_or("events ir deposition batch overflow")?;
                        book.transfer(Air, Sediment, Ir, dep)?;
                        self.active[idx].ir_deposited = next_ev_dep;
                        self.deposited_ir = next_tot_dep;
                        total_ir_deposited_now = next_dep_now;
                    }
                }
                EventKind::Lip => {
                    let f = Self::window(tick, Some(start), LIP_WINDOW);
                    let quota = if self.active[idx].carbon_quota.is_none() && tick >= start {
                        let mut c = 0i128;
                        for p in [
                            Air, Ocean, Fresh, Soil, Sediment, Living, Detritus, Props, Particles,
                        ] {
                            for s in [Co2, Organic, Ch4, Calcite] {
                                c += i128::from(book.amount(p, s));
                            }
                        }
                        let q = i64::try_from((c / 10).min(i128::from(book.amount(Mantle, Co2))).max(0))
                            .map_err(|_| "lip quota overflow")?;
                        self.active[idx].carbon_quota = Some(q);
                        if self.carbon_quota.is_none() {
                            self.carbon_quota = Some(q);
                        }
                        q
                    } else {
                        self.active[idx].carbon_quota.unwrap_or(0)
                    };

                    let co2_due = if f >= 1.0 {
                        quota
                    } else {
                        ((f * quota as f64) as i64).min(quota)
                    };
                    let n_co2 = co2_due
                        .saturating_sub(self.active[idx].co2_released)
                        .max(0)
                        .min(book.amount(Mantle, Co2));
                    if n_co2 > 0 {
                        let next_ev_co2 = self.active[idx]
                            .co2_released
                            .checked_add(n_co2)
                            .ok_or("lip co2_released overflow")?;
                        let next_tot_co2 = self
                            .released_co2
                            .checked_add(n_co2)
                            .ok_or("events released_co2 overflow")?;
                        book.transfer(Mantle, Air, Co2, n_co2)?;
                        self.active[idx].co2_released = next_ev_co2;
                        self.released_co2 = next_tot_co2;
                    }

                    let so2_target = self.active[idx].so2_target;
                    let so2_due = if f >= 1.0 {
                        so2_target
                    } else {
                        ((f * so2_target as f64) as i64).min(so2_target)
                    };
                    let n_so2 = so2_due
                        .saturating_sub(self.active[idx].so2_released)
                        .max(0)
                        .min(book.amount(Mantle, So2));
                    if n_so2 > 0 {
                        let next_ev_so2 = self.active[idx]
                            .so2_released
                            .checked_add(n_so2)
                            .ok_or("lip so2_released overflow")?;
                        let next_tot_so2 = self
                            .released_so2
                            .checked_add(n_so2)
                            .ok_or("events released_so2 overflow")?;
                        book.transfer(Mantle, Air, So2, n_so2)?;
                        self.active[idx].so2_released = next_ev_so2;
                        self.released_so2 = next_tot_so2;
                    }
                }
            }
        }

        let batch = (book.amount(Air, So2) / 2)
            .min(book.amount(Air, O2))
            .min(book.amount(Ocean, Water) / 2)
            .min(128);
        if batch > 0 {
            book.post(&[
                (Air, So2, -2 * batch),
                (Air, O2, -batch),
                (Ocean, Water, -2 * batch),
                (Ocean, Acid, 2 * batch),
            ])?;
        }

        self.distribute_ir(total_ir_deposited_now)
    }

    /// Initialize a radial tsunami wave disturbance around `site` over submerged cells.
    pub fn init_tsunami_pulse(&mut self, site: usize, amplitude_m: f64, depth_m: &[f64]) {
        if site >= CELLS {
            return;
        }
        let m = mesh();
        let center = m.pos[site];
        for i in 0..CELLS {
            if depth_m[i] > 0.0 {
                let r_m = RADIUS * libm::acos(dot(center, m.pos[i]).clamp(-1.0, 1.0));
                let h0 = amplitude_m * libm::exp(-(r_m / 9.0) * (r_m / 9.0));
                self.tsunami_m[i] += h0;
                self.tsunami_prev_m[i] += h0;
            }
        }
        self.tsunami_active = true;
    }

    /// Step linear shallow-water wave equation on the 2,562-cell sphere:
    /// d2(eta)/dt2 = div(g * h * grad(eta)) - gamma * d(eta)/dt.
    pub fn step_tsunami(&mut self, depth_m: &[f64]) {
        if !self.tsunami_active {
            return;
        }
        let g = mesh_geom();
        let dt2 = WAVE_DT_S * WAVE_DT_S;
        let damp = 0.012 * WAVE_DT_S;
        if self.tsunami_next_m.len() != CELLS {
            self.tsunami_next_m.resize(CELLS, 0.0);
        }
        self.tsunami_next_m.fill(0.0);
        let mut max_amp = 0.0f64;

        for i in 0..CELLS {
            let hi = depth_m[i];
            if hi <= 0.0 {
                continue;
            }
            let eta_i = self.tsunami_m[i];
            let prev_i = self.tsunami_prev_m[i];
            let deg = usize::from(g.nbr_len[i]);
            let mut accel = 0.0;
            for slot in 0..deg {
                let j = usize::from(g.nbr_idx[i][slot]);
                let hj = depth_m[j];
                if hj > 0.0 {
                    let h_face = 0.5 * (hi + hj);
                    let w = g.nbr_lap_w[i][slot];
                    accel += w * 9.81 * h_face * (self.tsunami_m[j] - eta_i);
                }
            }
            let val = 2.0 * eta_i - prev_i + dt2 * accel - damp * (eta_i - prev_i);
            self.tsunami_next_m[i] = val;
            let a = libm::fabs(val);
            if a > max_amp {
                max_amp = a;
            }
        }

        std::mem::swap(&mut self.tsunami_prev_m, &mut self.tsunami_m);
        std::mem::swap(&mut self.tsunami_m, &mut self.tsunami_next_m);
        if max_amp < 1e-5 {
            self.tsunami_active = false;
        }
    }

    pub fn update_spatial_fields(
        &mut self,
        tick: u64,
        bed_um: &[i32],
        sea_level_m: f64,
        cell_temp_k: &[f64],
    ) {
        let m = mesh();

        // Seed tsunami on impact if not yet seeded.
        let mut need_seed = false;
        for ev in &self.active {
            if ev.kind == EventKind::Impact && !ev.tsunami_seeded && tick > ev.start_tick {
                need_seed = true;
                break;
            }
        }
        if need_seed || self.tsunami_active {
            let depth_m: Vec<f64> = bed_um
                .iter()
                .map(|&z| (sea_level_m - f64::from(z) * 1e-6).max(0.0))
                .collect();
            for idx in 0..self.active.len() {
                if self.active[idx].kind == EventKind::Impact
                    && !self.active[idx].tsunami_seeded
                    && tick > self.active[idx].start_tick
                {
                    let site = usize::from(self.active[idx].site);
                    let amp = (0.18 * self.active[idx].crater_diam_m).clamp(0.4, 4.5);
                    self.active[idx].tsunami_seeded = true;
                    self.init_tsunami_pulse(site, amp, &depth_m);
                }
            }
            if self.tsunami_active {
                self.step_tsunami(&depth_m);
            }
        }

        // Update impact stage & Sedov-Taylor shockwave radius.
        let mut stage = 0u8;
        let mut max_shock = 0.0f64;
        for ev in &self.active {
            if ev.kind == EventKind::Impact {
                if let Some(age) = tick.checked_sub(ev.start_tick) {
                    let s = if age < 16 {
                        1
                    } else if age < IMPACT_WINDOW {
                        2
                    } else if age < 4096 {
                        3
                    } else if age < (3.0 * SETTLING_TICKS) as u64 {
                        4
                    } else {
                        5
                    };
                    stage = stage.max(s);
                    if age > 0 && age < 8192 {
                        let t_s = age as f64 * WAVE_DT_S;
                        let r_st = (9.0 * libm::pow(t_s, 0.4)).min(std::f64::consts::PI * RADIUS);
                        max_shock = max_shock.max(r_st);
                    }
                }
            }
        }
        self.impact_stage = stage;
        self.shockwave_r_m = max_shock;

        // Refresh 2,562-cell lava/ash plumes every 64 ticks or immediately on event onset.
        let just_started = self
            .active
            .iter()
            .any(|ev| tick.checked_sub(ev.start_tick).is_some_and(|age| age <= 1));
        if tick % 64 != 0 && !just_started {
            return;
        }

        let dust_now = self.dust(tick);
        let sulf_now = self.sulfate(tick);
        for i in 0..CELLS {
            self.lava_flux[i] = 0.0;
            self.lava_temp_k[i] = cell_temp_k[i];
            self.ash_plume[i] = (0.5 * dust_now + 0.3 * sulf_now).clamp(0.0, 4.0);
        }

        let cos_045 = libm::cos(0.45);
        let cos_055 = libm::cos(0.55);
        for ev in &self.active {
            let site_pos = m.pos[usize::from(ev.site)];
            if let Some(age) = tick.checked_sub(ev.start_tick) {
                match ev.kind {
                    EventKind::Lip => {
                        let active_frac = if age <= LIP_WINDOW {
                            1.0
                        } else {
                            libm::exp(-((age - LIP_WINDOW) as f64) / 32_768.0)
                        };
                        if active_frac > 1e-4 {
                            for i in 0..CELLS {
                                let d = dot(site_pos, m.pos[i]);
                                if d > cos_045 {
                                    let ang = libm::acos(d.clamp(-1.0, 1.0));
                                    let spatial = libm::exp(-(ang / 0.22) * (ang / 0.22));
                                    let flux = 4.5 * active_frac * spatial;
                                    self.lava_flux[i] += flux;
                                    let target_t = 1460.0;
                                    self.lava_temp_k[i] = self.lava_temp_k[i].max(
                                        cell_temp_k[i]
                                            + (target_t - cell_temp_k[i])
                                                * (active_frac * spatial).clamp(0.0, 1.0),
                                    );
                                    self.ash_plume[i] += 1.5 * active_frac * spatial;
                                }
                            }
                        }
                    }
                    EventKind::Impact => {
                        let plume_decay = libm::exp(-(age as f64) / 16_384.0);
                        if plume_decay > 1e-4 {
                            for i in 0..CELLS {
                                let d = dot(site_pos, m.pos[i]);
                                if d > cos_055 {
                                    let ang = libm::acos(d.clamp(-1.0, 1.0));
                                    let spatial = libm::exp(-(ang / 0.24) * (ang / 0.24));
                                    self.ash_plume[i] += 3.0 * plume_decay * spatial;
                                    if age < 2048 {
                                        let melt = libm::exp(-(age as f64) / 512.0) * spatial;
                                        self.lava_flux[i] += 2.0 * melt;
                                        self.lava_temp_k[i] = self.lava_temp_k[i].max(
                                            cell_temp_k[i] + (1650.0 - cell_temp_k[i]) * melt,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
