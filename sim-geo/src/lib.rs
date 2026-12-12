//! Model-frame SI geophysics. The clock is supplied by the authoritative world.
//! Couples Lagrangian crust particles, Airy + glacial isostasy, routed stream-power
//! erosion, 2D spherical orographic moisture advection, Stommel ocean gyres,
//! Henry's-law air-ocean gas exchange, ozone UV shielding, CLAW cloud optical depth,
//! shallow-water tsunami propagation, and taphonomic stratigraphy.

pub mod crust;
pub mod events;
pub mod hydrology;
mod insolation;
mod jobs;
pub mod mesh;

use crust::{Crust, FLAG_ASH, FLAG_DIAMICTITE};
use events::Events;
use hydrology::{
    advect_moisture_day_prepared, mesh_geom, prepare_moisture_day, saturation_pa,
    MoistureWorkspace, SeaSolution,
};
use jobs::{Input, Job, Output, Surface, ICE_DELAY, ROUTE_DELAY};
use mesh::{mesh, BANDS, CELLS};
use protocol::{
    chemistry::{Ledger, Pool, Species, POOLS, SPECIES},
    draw,
    wire::{GeologyCellWire, GeologyPacket, OrbitalCellWire, WeatherCellWire, WeatherPacket},
    FossilSummary, Lithology, StratumLayer, DAY, YEAR,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const STRIDE: u64 = DAY * 8;
pub const PLATE_DELAY: u64 = jobs::PLATE_DELAY;

fn next_geo_rev() -> u64 {
    static NEXT_GEO_REV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    loop {
        let v = NEXT_GEO_REV.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if v != 0 {
            return v;
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Site {
    pub elevation_m: f64,
    pub precipitation_umol_day: i64,
    pub runoff_umol_day: i64,
    pub temperature_k: f64,
    pub ice_m: f64,
    pub plate: u8,
    pub crust_age_myr: f64,
    pub vent: bool,
    pub ir_umol: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum SurfaceEdit {
    Crater {
        site: usize,
        final_diam_m: f64,
        tick: u64,
    },
    Ir {
        cell_ir: Vec<i32>,
        tick: u64,
    },
    Fossil {
        cell: usize,
        fossil: FossilSummary,
        delta13c_x10: i16,
    },
}

fn default_t_star_k() -> f64 {
    5778.0
}

fn default_one() -> f64 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Geo {
    pub seed: u64,
    pub geo_accel: u32,
    pub solar_factor: f64,
    pub weather_enabled: bool,
    pub events: Events,
    pub(crate) surface: Arc<Surface>,
    pub(crate) jobs: Vec<Job>,
    previous_bed: Vec<i32>,
    bed_commit: u64,
    pub temps: [f64; BANDS],
    cell_temp: Vec<f64>,
    pub ice: [i64; BANDS],
    cell_ice: Vec<i64>,
    rain: [i64; BANDS],
    cell_precip: Vec<i64>,
    cell_rh: Vec<f64>,
    vapor_cell: Vec<i64>,
    flow: Vec<i64>,
    sea: SeaSolution,
    previous_sea: f64,
    sea_commit: u64,
    pub geological_years: u64,
    pub orbital_years: u64,
    pub stellar_years: u64,
    pub last_tick: u64,
    pub vegetation_root_index: f64,
    fossil_draws: u64,
    moisture_ws: MoistureWorkspace,
    post_l5_edits: Vec<SurfaceEdit>,
    #[serde(default)]
    pending_ir_strata: Vec<i32>,
    #[serde(default)]
    weather_pair: f64,
    #[serde(default)]
    l2_phase: u64,
    #[serde(skip, default = "next_geo_rev")]
    elev_rev: u64,
    #[serde(skip, default = "next_geo_rev")]
    env_rev: u64,
    #[serde(skip)]
    l2_content_key: Option<(u64, u64)>,
    #[serde(default)]
    l2_rain: Vec<f64>,
    #[serde(default)]
    l2_wind_u: Vec<f64>,
    #[serde(default)]
    l2_wind_v: Vec<f64>,
    #[serde(default = "default_t_star_k")]
    pub t_star_k: f64,
    #[serde(default = "default_one")]
    pub vent_flux_scale: f64,
    #[serde(default = "default_one")]
    pub radiation_scale: f64,
}

pub fn ocean_water_umol(g: &Geo) -> i64 {
    g.surface
        .crust
        .bed_um
        .iter()
        .zip(&mesh().weight)
        .map(|(&z, &a)| -i64::from(z.min(0)) * a)
        .sum()
}

/// Calibrated initial planetary stock matrix yielding Omega_calc ~ 3.0,
/// Henry's-law Air-Ocean CO2/O2 equilibrium, and anoxic-to-early-oxygenated chemistry.
pub fn recommended_initial_stocks(geo: &Geo) -> [[i64; SPECIES]; POOLS] {
    use Pool::*;
    use Species::*;
    let water = ocean_water_umol(geo).max(1);
    let ocean_co2 = ((water as f64) * 2.70e-5) as i64; // ~1.5 mM DIC
    let ocean_cao = ((water as f64) * 1.35e-5) as i64; // ~0.75 mM Ca -> Omega ~ 3.00
    let mut stock = [[0; SPECIES]; POOLS];
    for (p, s, n) in [
        (Ocean, Water, water),
        (Ocean, Co2, ocean_co2.max(10_000_000_000)),
        (Ocean, Cao, ocean_cao.max(5_000_000_000)),
        (Ocean, Np, 10_000_000_000),
        (Ocean, H2s, 1_000_000_000),
        (Ocean, O2, 250_000),
        (Air, Co2, 1_000_000_000),
        (Air, Ch4, 100_000_000),
        (Air, Water, 2_000_000_000),
        (Air, O2, 1_000_000),
        (Mantle, So2, 100_000_000),
        (Mantle, Co2, 2_000_000_000_000),
        (Space, Ir, 1_000_000),
        (Crust, Cao, 1_000_000_000_000),
        (Crust, Feo, 2_000_000_000_000),
        (Soil, Np, 4096),
    ] {
        stock[p as usize][s as usize] = n;
    }
    stock
}

/// Ozone UV shield transmittance: tau_O3 proportional to pO2^0.4.
pub fn uv_transmittance(ledger: &Ledger) -> f64 {
    let o2 = ledger.amount(Pool::Air, Species::O2).max(0) as f64;
    let p_o2_norm = o2 / 200_000_000.0;
    let tau_o3 = 3.2 * libm::pow(p_o2_norm.max(0.0), 0.4);
    libm::exp(-tau_o3)
}

fn carbonate_speciation(l: &Ledger) -> (f64, f64, f64, f64) {
    let water = l.amount(Pool::Ocean, Species::Water) as f64;
    if water <= 0.0 {
        return (0.0, 0.0, 1.0, 0.0);
    }
    let concentration = |s| 55.508 * l.amount(Pool::Ocean, s) as f64 / water;
    let dic = concentration(Species::Co2);
    let ca = concentration(Species::Cao);
    let alkalinity = 2.0 * (ca - concentration(Species::Acid));
    let (k1, k2, kw) = (4.45e-7, 4.69e-11, 1e-14);
    let (mut lo, mut hi) = (1e-16, 1.0);
    for _ in 0..64 {
        let h = libm::sqrt(lo * hi);
        let d = h * h + k1 * h + k1 * k2;
        let a = dic * k1 * (h + 2.0 * k2) / d + kw / h - h;
        if a > alkalinity {
            lo = h;
        } else {
            hi = h;
        }
    }
    let h = libm::sqrt(lo * hi);
    let d = h * h + k1 * h + k1 * k2;
    let alpha0 = (h * h) / d;
    let co3 = dic * k1 * k2 / d;
    let omega = ca * co3 / 3.31e-9;
    (omega, alpha0, h, dic)
}

fn band_albedo(t: f64, ice_m: f64) -> f64 {
    let sea_ice_t = 1.0 / (1.0 + libm::exp((t - 272.0) / 1.0));
    let snow_cover = (ice_m / 0.04).clamp(0.0, 1.0);
    let frac = (sea_ice_t + 0.15 * snow_cover * (1.0 - sea_ice_t)).min(1.0);
    0.27 + 0.20 * frac
}

impl Geo {
    pub fn new(seed: u64) -> Self {
        let surface = Arc::new(Surface::new(Crust::initial(seed)));
        let temps = std::array::from_fn(|b| {
            let l = (b as f64 + 0.5) * 2.0 / BANDS as f64 - 1.0;
            296.0 - 34.0 * l * l
        });
        let m = mesh();
        let cell_temp = (0..CELLS).map(|i| temps[m.band[i]]).collect();
        let mut g = Self {
            seed,
            geo_accel: 20_000,
            solar_factor: 1.0,
            weather_enabled: true,
            events: Events {
                site: (draw(seed, 0, 0, 22) % CELLS as u64) as u16,
                ..Events::default()
            },
            surface,
            jobs: Vec::new(),
            previous_bed: Vec::new(),
            bed_commit: 0,
            temps,
            cell_temp,
            ice: [0; BANDS],
            cell_ice: vec![0; CELLS],
            rain: [0; BANDS],
            cell_precip: vec![0; CELLS],
            cell_rh: vec![0.5; CELLS],
            vapor_cell: vec![0; CELLS],
            flow: vec![0; CELLS],
            sea: SeaSolution::default(),
            previous_sea: 0.0,
            sea_commit: 0,
            geological_years: 0,
            orbital_years: 0,
            stellar_years: 0,
            last_tick: 0,
            vegetation_root_index: 0.0,
            fossil_draws: 0,
            moisture_ws: MoistureWorkspace::default(),
            post_l5_edits: Vec::new(),
            pending_ir_strata: Vec::new(),
            weather_pair: 0.0,
            l2_phase: 0,
            elev_rev: next_geo_rev(),
            env_rev: next_geo_rev(),
            l2_content_key: None,
            l2_rain: vec![0.0; CELLS],
            l2_wind_u: vec![0.0; CELLS],
            l2_wind_v: vec![0.0; CELLS],
            t_star_k: 5778.0,
            vent_flux_scale: 1.0,
            radiation_scale: 1.0,
        };
        g.refresh_l2(0);
        g
    }

    pub fn cell_count(&self) -> usize {
        CELLS
    }

    pub fn trigger_impact(&mut self, tick: u64) {
        let site = usize::from(self.events.site);
        self.trigger_impact_at(tick, site, 0.25, 12_000.0, std::f64::consts::FRAC_PI_4);
    }

    pub fn trigger_impact_at(
        &mut self,
        tick: u64,
        site: usize,
        projectile_m: f64,
        velocity_ms: f64,
        angle_rad: f64,
    ) {
        self.events
            .add_impact(tick, (site % CELLS) as u16, projectile_m, velocity_ms, angle_rad);
    }

    pub fn trigger_lip(&mut self, tick: u64) {
        let site = usize::from(self.events.site);
        self.trigger_lip_at(tick, site);
    }

    pub fn trigger_lip_at(&mut self, tick: u64, site: usize) {
        self.events.add_lip(tick, (site % CELLS) as u16);
    }

    pub fn pending_l5(&self) -> bool {
        self.jobs
            .iter()
            .any(|j| matches!(&*j.input, Input::Plates { .. }))
    }

    pub fn pending_commits(&self) -> Vec<(u64, u64)> {
        self.jobs.iter().map(|j| (j.launch, j.commit)).collect()
    }

    pub fn dust_tau(&self, tick: u64) -> f64 {
        self.events.dust(tick)
    }

    pub fn par(&self, tick: u64) -> f64 {
        self.solar_factor
            * events::attenuation(self.events.dust(tick) + self.events.sulfate(tick), 0.7)
    }

    #[inline]
    fn scale_stellar_uv(&self, base_uv: f64) -> f64 {
        if self.t_star_k == 5778.0 && self.radiation_scale == 1.0 {
            base_uv
        } else {
            let t_ratio = (self.t_star_k / 5778.0).clamp(0.4, 2.5);
            let stellar_uv = t_ratio * t_ratio * t_ratio;
            (base_uv * stellar_uv * self.radiation_scale.clamp(0.0, 20.0)).clamp(0.0, 20.0)
        }
    }

    pub fn uv_transmittance(&self, ledger: &Ledger) -> f64 {
        let base = uv_transmittance(ledger)
            * events::attenuation(
                self.events.dust(self.last_tick) + self.events.sulfate(self.last_tick),
                0.7,
            );
        self.scale_stellar_uv(base)
    }

    /// Ozone-only (`O2`-dependent) + stellar spectral UV factor without impact/volcanic dust
    /// attenuation, so multiplying by surface `par_local` avoids double-counting dust/sulfate.
    pub fn uv_ozone_stellar_factor(&self, ledger: &Ledger) -> f64 {
        self.scale_stellar_uv(uv_transmittance(ledger))
    }

    pub fn temperature_k(&self) -> f64 {
        self.temps.iter().sum::<f64>() / BANDS as f64
    }

    pub fn cell_temperature_k(&self, cell: usize) -> f64 {
        if cell >= CELLS {
            return self.temperature_k();
        }
        let z = f64::from(self.surface.crust.bed_um[cell]).max(0.0) * 1e-6;
        self.cell_temp[cell] - 0.0065 * z
    }

    pub fn vent_temperature_k(&self, cell: usize) -> f64 {
        if cell >= CELLS {
            return self.temperature_k();
        }
        if self.surface.crust.vent[cell] {
            self.surface.crust.vent_temp_k[cell].max(self.cell_temperature_k(cell))
        } else {
            self.cell_temperature_k(cell)
        }
    }

    pub fn sea_level_m(&self, tick: u64) -> f64 {
        let f = (tick.saturating_sub(self.sea_commit) as f64 / ICE_DELAY as f64).min(1.0);
        self.previous_sea + (self.sea.metres() - self.previous_sea) * f
    }

    pub fn is_submerged(&self, cell: usize, tick: u64) -> bool {
        if cell >= CELLS {
            return false;
        }
        self.elevation_m(cell, tick) <= self.sea_level_m(tick)
    }

    pub fn ocean_current_uv(&self, cell: usize) -> [f64; 2] {
        self.surface
            .crust
            .ocean_current_uv
            .get(cell)
            .copied()
            .unwrap_or([0.0, 0.0])
    }

    pub fn wind_uv(&self, cell: usize) -> [f64; 2] {
        if cell >= CELLS {
            return [0.0, 0.0];
        }
        let base = mesh_geom().base_wind_uv[cell];
        if self.weather_enabled {
            [
                base[0] + self.l2_wind_u[cell],
                base[1] + self.l2_wind_v[cell],
            ]
        } else {
            base
        }
    }

    pub fn l2_rain_anomaly(&self, cell: usize) -> f64 {
        if !self.weather_enabled || cell >= CELLS {
            0.0
        } else {
            self.l2_rain[cell]
        }
    }

    pub fn l2_wind_uv(&self, cell: usize) -> [f64; 2] {
        if !self.weather_enabled || cell >= CELLS {
            [0.0, 0.0]
        } else {
            [self.l2_wind_u[cell], self.l2_wind_v[cell]]
        }
    }

    /// CLAW cloud optical depth combining relative humidity & DMS/marine NPP cloud condensation nuclei.
    pub fn cloud_tau(&self, cell: usize, bio_npp: f64) -> f64 {
        if cell >= CELLS {
            return 0.0;
        }
        let rh = self.cell_rh[cell].clamp(0.0, 1.0);
        let base_tau = 0.25 + 2.2 * rh * rh;
        let marine = if !self.surface.crust.continental[cell] {
            1.0
        } else {
            0.25
        };
        let claw = marine * 0.85 * libm::log1p(bio_npp.max(0.0) / 500.0);
        (base_tau + claw).clamp(0.0, 12.0)
    }

    pub fn ocean_omega(&self, l: &Ledger) -> f64 {
        carbonate_speciation(l).0
    }

    pub fn elevation_m(&self, i: usize, tick: u64) -> f64 {
        let z = self.surface.crust.bed_um[i] as f64;
        let prev = self.previous_bed.get(i).map_or(z, |x| f64::from(*x));
        let f = (tick.saturating_sub(self.bed_commit) as f64 / PLATE_DELAY as f64).min(1.0);
        (prev + (z - prev) * f) * 1e-6
    }

    #[doc(hidden)]
    pub fn shift_cell_elevation_um_for_test(&mut self, cell: usize, delta_um: i32) {
        if cell >= CELLS {
            return;
        }
        let surf = Arc::make_mut(&mut self.surface);
        surf.crust.bed_um[cell] = surf.crust.bed_um[cell].saturating_add(delta_um);
        let bed_mut = Arc::make_mut(&mut surf.bed_um);
        if cell < bed_mut.len() {
            bed_mut[cell] = bed_mut[cell].saturating_add(delta_um);
        }
        if cell < self.previous_bed.len() {
            self.previous_bed[cell] = self.previous_bed[cell].saturating_add(delta_um);
        }
        let r = next_geo_rev();
        self.elev_rev = r;
        self.env_rev = r;
    }

    pub fn site(&self, i: usize, tick: u64) -> Option<Site> {
        let m = mesh();
        if i >= CELLS {
            return None;
        }
        let c = &self.surface.crust;
        let z = self.elevation_m(i, tick);
        let rain_mult = if self.weather_enabled {
            (1.0 + self.l2_rain[i]).max(0.0)
        } else {
            1.0
        };
        let precip = libm::round(self.cell_precip[i] as f64 * rain_mult) as i64;
        Some(Site {
            elevation_m: z,
            precipitation_umol_day: precip,
            runoff_umol_day: self.flow[i],
            temperature_k: self.cell_temp[i] - 0.0065 * z.max(0.0),
            ice_m: self.cell_ice[i] as f64 / m.weight[i] as f64 * 1e-6,
            plate: c.owner[i],
            crust_age_myr: c.age_kyr[i] as f64 / 1000.0,
            vent: c.vent[i],
            ir_umol: self.events.cell_ir_umol[i],
        })
    }

    pub fn weather_anomaly(&self, i: usize) -> f64 {
        if !self.weather_enabled || i >= CELLS {
            0.0
        } else {
            self.l2_rain[i]
        }
    }

    pub fn set_vegetation_root_index(&mut self, root_index: f64) {
        if root_index.is_finite() {
            self.vegetation_root_index = root_index.clamp(0.0, 2.0);
            self.env_rev = next_geo_rev();
        }
    }

    pub fn set_custom_physics(
        &mut self,
        t_star_k: f64,
        vent_flux_scale: f64,
        radiation_scale: f64,
    ) {
        if t_star_k.is_finite() {
            self.t_star_k = t_star_k.clamp(2500.0, 12_000.0);
        }
        if vent_flux_scale.is_finite() {
            self.vent_flux_scale = vent_flux_scale.clamp(0.0, 10.0);
        }
        if radiation_scale.is_finite() {
            self.radiation_scale = radiation_scale.clamp(0.0, 20.0);
        }
        self.env_rev = next_geo_rev();
        self.sync_vent_flux_if_changed();
    }

    fn sync_vent_flux_if_changed(&mut self) {
        let target = if self.vent_flux_scale.is_finite() {
            self.vent_flux_scale.clamp(0.0, 10.0)
        } else {
            1.0
        };
        if libm::fabs(self.surface.crust.vent_flux_scale - target) > 1e-12 {
            let m = mesh();
            let ice_m: Vec<f64> = (0..CELLS)
                .map(|i| self.cell_ice[i] as f64 / m.weight[i] as f64 * 1e-6)
                .collect();
            let runoff_m_yr: Vec<f64> = (0..CELLS)
                .map(|i| self.flow[i] as f64 / m.weight[i] as f64 * 32.0 * 1e-6)
                .collect();
            let sea_um = (self.sea_level_m(self.last_tick) * 1e6) as i64;
            let mut crust = self.surface.crust.clone();
            crust.vent_flux_scale = target;
            crust.rebuild_cell_fields(
                sea_um,
                &ice_m,
                &runoff_m_yr,
                self.vegetation_root_index,
                false,
                false,
            );
            self.surface = Arc::new(Surface::new(crust));
            let r = next_geo_rev();
            self.elev_rev = r;
            self.env_rev = r;
        }
    }

    pub fn sync_surface(&mut self) {
        let mut crust = self.surface.crust.clone();
        crust.vent_flux_scale = self.vent_flux_scale;
        self.surface = Arc::new(Surface::new(crust));
        let r = next_geo_rev();
        self.elev_rev = r;
        self.env_rev = r;
    }

    #[doc(hidden)]
    pub fn add_ice_for_test(&mut self, band: usize, cell: usize, delta_umol: i64) {
        if band < BANDS && cell < CELLS {
            self.ice[band] += delta_umol;
            self.cell_ice[cell] += delta_umol;
            self.env_rev = next_geo_rev();
        }
    }

    pub fn drill_core(&self, cell: usize) -> Vec<StratumLayer> {
        let mut core = self.surface.crust.drill_core(cell);
        if let Some(&pending_ir) = self.pending_ir_strata.get(cell) {
            if pending_ir > 0 {
                if let Some(top) = core.last_mut() {
                    if (top.flags & crust::FLAG_EJECTA) != 0 {
                        top.ir_umol = top.ir_umol.saturating_add(pending_ir);
                        return core;
                    }
                }
                core.push(StratumLayer {
                    age_kyr: 0,
                    deposited_tick: self.last_tick,
                    thickness_mm: 5,
                    lithology: Lithology::ImpactEjecta,
                    delta13c_x10: -10,
                    ir_umol: pending_ir,
                    flags: crust::FLAG_EJECTA,
                    fossil: None,
                });
                if core.len() > protocol::STRATA_CAP {
                    core.remove(0);
                }
            }
        }
        core
    }

    pub fn record_fossil(
        &mut self,
        cell: usize,
        mut fossil: FossilSummary,
        burial_rate: f64,
        o2_norm: f64,
    ) -> bool {
        if cell >= CELLS {
            return false;
        }
        let beta_mineral = f64::from(fossil.mineral_q) / 255.0;
        let br = burial_rate.max(0.0);
        let anoxia = (1.0 - o2_norm.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let p_hard = (0.05 + 0.78 * beta_mineral) * (br / (br + 1.0));
        let p_soft = 0.70 * anoxia * anoxia * (br / (br + 0.5));
        let p_preserve = p_hard.max(p_soft);

        let u = (draw(self.seed, fossil.tick, cell as u64, 500u64.wrapping_add(self.fossil_draws))
            >> 11) as f64
            / (1u64 << 53) as f64;
        self.fossil_draws = self.fossil_draws.wrapping_add(1);
        if u > p_preserve {
            return false;
        }
        let u_soft = (draw(
            self.seed,
            fossil.tick,
            cell as u64,
            500u64.wrapping_add(self.fossil_draws),
        ) >> 11) as f64
            / (1u64 << 53) as f64;
        self.fossil_draws = self.fossil_draws.wrapping_add(1);
        fossil.soft_body_preserved = fossil.soft_body_preserved && (u_soft <= p_soft);
        let d13 = if anoxia > 0.5 { -250 } else { -120 };
        Arc::make_mut(&mut self.surface)
            .crust
            .deposit_fossil_at(cell, fossil.clone(), d13);
        if self.pending_l5() {
            self.post_l5_edits.push(SurfaceEdit::Fossil {
                cell,
                fossil,
                delta13c_x10: d13,
            });
        }
        true
    }

    pub fn geology_packet(
        &self,
        _world: u32,
        tick: u64,
        start: usize,
        count: usize,
    ) -> GeologyPacket {
        let end = start.saturating_add(count).min(CELLS);
        let sea = self.sea_level_m(tick);
        let c = &self.surface.crust;
        let mut cells = Vec::with_capacity(end.saturating_sub(start));
        for i in start..end {
            let elev_m = self.elevation_m(i, tick);
            let mut flags = 0u8;
            if c.continental[i] {
                flags |= 1 << 0;
            }
            if c.convergent[i] {
                flags |= 1 << 1;
            }
            if c.spreading[i] {
                flags |= 1 << 2;
            }
            if c.vent[i] {
                flags |= 1 << 3;
            }
            if elev_m <= sea {
                flags |= 1 << 4;
            }
            let lava_flux = (c.lava_flux[i] + self.events.lava_flux[i]) as f32;
            let lava_temp_k = c.lava_temp_k[i].max(self.events.lava_temp_k[i]) as f32;
            cells.push(GeologyCellWire {
                cell: i as u16,
                elev_mm: libm::round(elev_m * 1000.0) as i32,
                plate_id: c.owner[i],
                flags,
                age_kyr: c.age_kyr[i],
                orogeny_q: libm::round((c.orogeny_m[i].max(0.0) * 100.0).min(65535.0)) as u16,
                river_q: (self.flow[i] as f32 * 1e-6).max(0.0),
                lava_flux,
                lava_temp_k,
                ash_q: libm::round((self.events.ash_plume[i].max(0.0) * 1000.0).min(65535.0))
                    as u16,
            });
        }
        let max_tsunami = self
            .events
            .tsunami_m
            .iter()
            .fold(0.0f64, |acc, &v| acc.max(libm::fabs(v)));
        GeologyPacket {
            impact_stage: self.events.impact_stage,
            crater_cell: self.events.site,
            crater_diam_m: self.events.crater_diam_m as f32,
            shockwave_r_m: self.events.shockwave_r_m as f32,
            tsunami_amp_m: max_tsunami as f32,
            cells,
        }
    }

    pub fn weather_packet(&self, _world: u32, tick: u64, start: usize, count: usize) -> WeatherPacket {
        let end = start.saturating_add(count).min(CELLS);
        let sea = self.sea_level_m(tick);
        let m = mesh();
        let mut cells = Vec::with_capacity(end.saturating_sub(start));
        for i in start..end {
            let area_m2 = m.weight[i] as f64 / 55_508.0;
            let rain_mult = if self.weather_enabled {
                (1.0 + self.l2_rain[i]).max(0.0)
            } else {
                1.0
            };
            let precip_umol_day = self.cell_precip[i] as f64 * rain_mult;
            let precip_mm_h = ((precip_umol_day / (area_m2 * 55_508.0)) * 1000.0 / 24.0) as f32;
            let t_surf = self.cell_temperature_k(i);
            let snow_frac = ((274.15 - t_surf) / 2.0).clamp(0.0, 1.0);
            let w_uv = self.wind_uv(i);
            let spd2 = w_uv[0] * w_uv[0] + w_uv[1] * w_uv[1];
            let submerged = self.elevation_m(i, tick) <= sea;
            let wind_wave = if submerged { (0.004 * spd2).min(4.0) } else { 0.0 };
            let wave_h_m = (wind_wave + libm::fabs(self.events.tsunami_m[i])) as f32;
            cells.push(WeatherCellWire {
                cell: i as u16,
                precip_mm_h,
                snow_frac_q: libm::round(snow_frac * 255.0) as u8,
                rh_q: libm::round(self.cell_rh[i].clamp(0.0, 1.0) * 255.0) as u8,
                wind_uv: [w_uv[0] as f32, w_uv[1] as f32],
                cloud_tau: self.cloud_tau(i, 0.0) as f32,
                wave_h_m,
            });
        }
        WeatherPacket { cells }
    }

    pub fn orbital_cells(
        &self,
        start: usize,
        count: usize,
        biomass_per_cell: &[f64],
    ) -> Vec<OrbitalCellWire> {
        let tick = self.last_tick;
        let end = start.saturating_add(count).min(CELLS);
        let m = mesh();
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for i in start..end {
            let elev_m = self.elevation_m(i, tick);
            let temp = self.cell_temperature_k(i);
            let ice_m = self.cell_ice[i] as f64 / m.weight[i] as f64 * 1e-6;
            let bio = biomass_per_cell.get(i).copied().unwrap_or(0.0).max(0.0);
            let alb = band_albedo(temp, ice_m);
            let c_tau = self.cloud_tau(i, bio);
            let area_m2 = m.weight[i] as f64 / 55_508.0;
            let precip_mm_h = (self.cell_precip[i] as f64 / (area_m2 * 55_508.0)) * 1000.0 / 24.0;
            let cur = self.ocean_current_uv(i);
            let wnd = self.wind_uv(i);
            out.push(OrbitalCellWire {
                cell: i as u16,
                temp_ck: libm::round(temp * 100.0).clamp(i16::MIN as f64, i16::MAX as f64) as i16,
                elev_mm: libm::round(elev_m * 1000.0) as i32,
                ice_mm: libm::round((ice_m * 1000.0).clamp(0.0, u16::MAX as f64)) as u16,
                biomass_q: libm::round(bio.clamp(0.0, u16::MAX as f64)) as u16,
                albedo_q: libm::round(alb.clamp(0.0, 1.0) * 255.0) as u8,
                cloud_q: libm::round((c_tau / 10.0).clamp(0.0, 1.0) * 255.0) as u8,
                precip_q: libm::round((precip_mm_h * 100.0).clamp(0.0, u16::MAX as f64)) as u16,
                flow_uv: [
                    libm::round((cur[0] * 100.0).clamp(-127.0, 127.0)) as i8,
                    libm::round((cur[1] * 100.0).clamp(-127.0, 127.0)) as i8,
                ],
                wind_uv: [
                    libm::round((wnd[0] * 10.0).clamp(-127.0, 127.0)) as i8,
                    libm::round((wnd[1] * 10.0).clamp(-127.0, 127.0)) as i8,
                ],
            });
        }
        out
    }

    fn refresh_l2(&mut self, phase: u64) {
        self.l2_phase = phase;
        self.env_rev = next_geo_rev();
        self.weather_pair = (draw(self.seed, phase, 0, 14) >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
        if !self.weather_enabled {
            return;
        }
        let m = mesh();
        let trig = &mesh_geom().l2_trig;
        let p0 = ((draw(self.seed, phase, 1, 15) >> 11) as f64 / (1u64 << 53) as f64)
            * std::f64::consts::TAU;
        let p1 = ((draw(self.seed, phase, 2, 15) >> 11) as f64 / (1u64 << 53) as f64)
            * std::f64::consts::TAU;
        let (sp0, cp0) = (libm::sin(p0), libm::cos(p0));
        let (sp1, cp1) = (libm::sin(p1), libm::cos(p1));
        let inv21 = 1.0 / ((1u64 << 21) as f64);

        let mut sum_w = 0.0;
        let mut sum_r = 0.0;
        let mut sum_u = 0.0;
        let mut sum_v = 0.0;

        for i in 0..CELLS {
            let [s3, c3, s2, c2] = trig[i];
            let wave = 0.20 * (s3 * cp0 + c3 * sp0) * (c2 * cp1 - s2 * sp1);
            let rnd = draw(self.seed, phase, i as u64, 14);
            let n_r = ((rnd & 0x1f_ffff) as f64) * inv21 - 0.5;
            let n_u = (((rnd >> 21) & 0x1f_ffff) as f64) * inv21 - 0.5;
            let n_v = (((rnd >> 42) & 0x1f_ffff) as f64) * inv21 - 0.5;

            let r = wave + 0.30 * n_r;
            let u = 2.4 * n_u + 1.2 * wave;
            let v = 2.4 * n_v - 0.8 * wave;
            let w = m.weight[i] as f64;
            self.l2_rain[i] = r;
            self.l2_wind_u[i] = u;
            self.l2_wind_v[i] = v;
            sum_w += w;
            sum_r += w * r;
            sum_u += w * u;
            sum_v += w * v;
        }
        let mr = sum_r / sum_w;
        let mu = sum_u / sum_w;
        let mv = sum_v / sum_w;
        for i in 0..CELLS {
            self.l2_rain[i] -= mr;
            self.l2_wind_u[i] -= mu;
            self.l2_wind_v[i] -= mv;
        }
        // Cancel residual on the final cell using the exact left-to-right sum order so
        // downstream weighted sums stay within 1 ULP (< 1e-9).
        let last = CELLS - 1;
        let tail_r: f64 = (0..last).map(|i| self.l2_rain[i] * m.weight[i] as f64).sum();
        let tail_u: f64 = (0..last).map(|i| self.l2_wind_u[i] * m.weight[i] as f64).sum();
        let tail_v: f64 = (0..last).map(|i| self.l2_wind_v[i] * m.weight[i] as f64).sum();
        let w_last = m.weight[last] as f64;
        self.l2_rain[last] = -tail_r / w_last;
        self.l2_wind_u[last] = -tail_u / w_last;
        self.l2_wind_v[last] = -tail_v / w_last;
        self.l2_content_key = Some((self.seed, phase));
    }

    fn sync_vapor_with_ledger(&mut self, l: &Ledger) {
        let target = l.amount(Pool::Air, Species::Water).max(0);
        let cur: i64 = self.vapor_cell.iter().sum();
        if cur == target {
            return;
        }
        let m = mesh();
        if cur <= 0 {
            let total_w: i128 = m.weight.iter().map(|&w| i128::from(w)).sum();
            let mut allocated = 0i64;
            for i in 0..CELLS {
                let s = ((i128::from(target) * i128::from(m.weight[i])) / total_w) as i64;
                self.vapor_cell[i] = s;
                allocated += s;
            }
            if target > allocated {
                self.vapor_cell[0] += target - allocated;
            }
        } else {
            let mut allocated = 0i64;
            for i in 0..CELLS {
                let s = ((i128::from(self.vapor_cell[i]) * i128::from(target)) / i128::from(cur))
                    as i64;
                self.vapor_cell[i] = s;
                allocated += s;
            }
            let diff = target - allocated;
            if diff != 0 {
                self.vapor_cell[0] = (self.vapor_cell[0] + diff).max(0);
            }
        }
    }

    fn climate(&mut self, t: u64, l: &mut Ledger) -> Result<(), &'static str> {
        self.env_rev = next_geo_rev();
        let m = mesh();
        let solar = self.solar_factor * 1361.0
            / (1.0 + 0.4 * (1.0 - (3.5e9 + self.stellar_years as f64) / 4.57e9));
        let orbit =
            insolation::Orbit::at((t % YEAR) as f64 / YEAR as f64, self.orbital_years as f64);

        let co2_air = l.amount(Pool::Air, Species::Co2).max(0) as f64;
        let ch4_air = l.amount(Pool::Air, Species::Ch4).max(0) as f64;
        let greenhouse = 0.46
            + 0.070 * libm::log1p(co2_air / 100_000_000.0)
            + 0.035 * libm::log1p(ch4_air / 8_000_000.0);
        let emissivity = 1.0 / (1.0 + greenhouse);
        let attenuation_factor =
            events::attenuation(self.events.dust(t) + self.events.sulfate(t), 0.7);

        // 4 substeps per day with effective relaxation rate 0.14/day (tau_therm ~ 2.4 days << 16d).
        let mut ins_band = [0.0; BANDS];
        let mut band_ice_m = [0.0; BANDS];
        for b in 0..BANDS {
            let sinlat = (b as f64 + 0.5) * 2.0 / BANDS as f64 - 1.0;
            ins_band[b] = orbit.daily_mean(sinlat, solar) * attenuation_factor;
            band_ice_m[b] = self.ice[b] as f64 / self.surface.band_area[b] as f64 * 1e-6;
        }
        for _sub in 0..4 {
            let old = self.temps;
            for b in 0..BANDS {
                let temp = old[b];
                let alb = band_albedo(temp, band_ice_m[b]);
                let rad = ins_band[b] * (1.0 - alb)
                    - emissivity * 5.670374419e-8 * temp * temp * temp * temp;
                let diff = 2.8 * (old[b.saturating_sub(1)] + old[(b + 1).min(BANDS - 1)] - 2.0 * temp);
                self.temps[b] += 0.035 * (rad + diff);
            }
        }

        // Update cell surface air temperatures smoothly across latitude & continental/maritime contrast.
        let mut open_ocean_area = 0.0;
        let mut total_ocean_area = 0.0;
        let mut sst_weighted = 0.0;
        let sea_um = (self.sea_level_m(t) * 1e6) as i64;
        for i in 0..CELLS {
            let b = m.band[i];
            let cont_bias = if self.surface.crust.continental[i] {
                1.5 * ((self.temps[b] - 285.0) / 20.0).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            self.cell_temp[i] = self.temps[b] + cont_bias;
            if i64::from(self.surface.crust.bed_um[i]) <= sea_um {
                let w = m.weight[i] as f64;
                total_ocean_area += w;
                let ice_m = self.cell_ice[i] as f64 / w * 1e-6;
                if ice_m < 0.05 && self.cell_temp[i] > 271.15 {
                    open_ocean_area += w;
                    sst_weighted += w * self.cell_temp[i];
                }
            }
        }

        // 1. Precompute daily lifted saturation & orographic factors, sync vapor, & evaporate.
        prepare_moisture_day(
            &self.surface.crust.bed_um,
            &self.cell_temp,
            &mut self.moisture_ws,
        );
        self.sync_vapor_with_ledger(l);
        let ocean_water = l.amount(Pool::Ocean, Species::Water);
        if ocean_water > 0 {
            self.moisture_ws.desired_evap.fill(0);
            let mut sum_desired = 0i128;
            for i in 0..CELLS {
                let bed_i = self.surface.crust.bed_um[i];
                let temp_i = self.cell_temp[i];
                if i64::from(bed_i) <= sea_um && temp_i > 270.0 {
                    let ice_m = self.cell_ice[i] as f64 / m.weight[i] as f64 * 1e-6;
                    let ice_damp = (1.0 - ice_m / 0.1).clamp(0.05, 1.0);
                    let cap = if bed_i <= 0 && temp_i <= 380.0 {
                        self.moisture_ws.raw_cap[i] as i64
                    } else {
                        (saturation_pa(temp_i) / 2000.0 * m.weight[i] as f64 * 260.0) as i64
                    };
                    let ev = (((cap - self.vapor_cell[i]).max(0) / 8) as f64 * ice_damp) as i64;
                    self.moisture_ws.desired_evap[i] = ev;
                    sum_desired += i128::from(ev);
                }
            }
            if sum_desired > 0 {
                let actual_total = sum_desired.min(i128::from(ocean_water)) as i64;
                if actual_total > 0 {
                    let mut granted = 0i64;
                    for i in 0..CELLS {
                        let d_ev = self.moisture_ws.desired_evap[i];
                        if d_ev > 0 {
                            let g = if sum_desired <= i128::from(actual_total) {
                                d_ev
                            } else {
                                ((i128::from(d_ev) * i128::from(actual_total)) / sum_desired)
                                    as i64
                            };
                            self.vapor_cell[i] += g;
                            granted += g;
                        }
                    }
                    l.transfer(Pool::Ocean, Pool::Air, Species::Water, granted)?;
                }
            }
        }

        // 2. Real 2D spherical orographic moisture advection & condensation.
        advect_moisture_day_prepared(
            &mut self.vapor_cell,
            &mut self.cell_precip,
            &mut self.cell_rh,
            &mut self.moisture_ws,
        );

        // 3. Partition snow vs liquid rain & latent-heat consistent polar ice melt.
        self.rain.fill(0);
        let mut total_snow = 0i64;
        let mut total_rain = 0i64;
        let mut total_melt = 0i64;

        for i in 0..CELLS {
            let b = m.band[i];
            let p_i = self.cell_precip[i];
            let z_pos = f64::from(self.surface.crust.bed_um[i]).max(0.0) * 1e-6;
            let t_surf = self.cell_temp[i] - 0.0065 * z_pos;
            let snow_frac = ((274.15 - t_surf) / 2.0).clamp(0.0, 1.0);
            let snow_i = ((p_i as f64) * snow_frac) as i64;
            let rain_i = p_i - snow_i;

            self.rain[b] += p_i;
            total_snow += snow_i;
            total_rain += rain_i;
            self.cell_ice[i] += snow_i;
            self.ice[b] += snow_i;

            if t_surf > 273.15 && self.cell_ice[i] > 0 {
                let melt = ((m.weight[i] as f64 * (t_surf - 273.15) * 380.0) as i64)
                    .min(self.cell_ice[i]);
                if melt > 0 {
                    self.cell_ice[i] -= melt;
                    self.ice[b] -= melt;
                    total_melt += melt;
                }
            }
        }
        if total_snow > 0 {
            l.transfer(Pool::Air, Pool::Ice, Species::Water, total_snow)?;
        }
        if total_rain > 0 {
            l.transfer(Pool::Air, Pool::Fresh, Species::Water, total_rain)?;
        }
        if total_melt > 0 {
            l.transfer(Pool::Ice, Pool::Fresh, Species::Water, total_melt)?;
        }

        let out = l.amount(Pool::Fresh, Species::Water) / 4;
        l.transfer(Pool::Fresh, Pool::Ocean, Species::Water, out)?;

        // 4. Henry's-law Air <-> Ocean gas exchange (O2, CO2, CH4) + photochemical CH4 oxidation.
        let f_open = if total_ocean_area > 0.0 {
            (open_ocean_area / total_ocean_area).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let t_sst = if open_ocean_area > 0.0 {
            sst_weighted / open_ocean_area
        } else {
            self.temperature_k()
        };
        if f_open > 0.0 && l.amount(Pool::Ocean, Species::Water) > 0 {
            let k_piston = 0.22 * f_open;

            // O2 with Van 't Hoff temperature-dependent solubility (warming -> deoxygenation).
            let sol_o2 =
                0.25 * libm::exp(1700.0 * (1.0 / t_sst.max(250.0) - 1.0 / 288.15));
            let air_o2 = l.amount(Pool::Air, Species::O2) as f64;
            let ocean_o2 = l.amount(Pool::Ocean, Species::O2) as f64;
            let eq_ocean_o2 = (air_o2 + ocean_o2) * (sol_o2 / (1.0 + sol_o2));
            let d_o2 = ((eq_ocean_o2 - ocean_o2) * k_piston) as i64;
            if d_o2 > 0 {
                let n = d_o2.min(l.amount(Pool::Air, Species::O2));
                l.transfer(Pool::Air, Pool::Ocean, Species::O2, n)?;
            } else if d_o2 < 0 {
                let n = (-d_o2).min(l.amount(Pool::Ocean, Species::O2));
                l.transfer(Pool::Ocean, Pool::Air, Species::O2, n)?;
            }

            // CO2 exchange with carbonate speciation alpha_0 = CO2*(aq) / DIC.
            let (_, alpha0, _, _) = carbonate_speciation(l);
            let k_h_co2 =
                10.0 * libm::exp(2400.0 * (1.0 / t_sst.max(250.0) - 1.0 / 288.15));
            let air_c = l.amount(Pool::Air, Species::Co2) as f64;
            let ocean_c = l.amount(Pool::Ocean, Species::Co2) as f64;
            let num = k_h_co2 * air_c - ocean_c * alpha0;
            let den = 1.0 + k_h_co2 * alpha0.max(1e-6);
            let d_co2 = ((num / den) * (0.14 * f_open)) as i64;
            if d_co2 > 0 {
                let n = d_co2.min(l.amount(Pool::Air, Species::Co2));
                l.transfer(Pool::Air, Pool::Ocean, Species::Co2, n)?;
            } else if d_co2 < 0 {
                let n = (-d_co2).min(l.amount(Pool::Ocean, Species::Co2));
                l.transfer(Pool::Ocean, Pool::Air, Species::Co2, n)?;
            }

            // CH4 exchange.
            let sol_ch4 =
                0.035 * libm::exp(1600.0 * (1.0 / t_sst.max(250.0) - 1.0 / 288.15));
            let air_m = l.amount(Pool::Air, Species::Ch4) as f64;
            let ocean_m = l.amount(Pool::Ocean, Species::Ch4) as f64;
            let eq_ocean_m = (air_m + ocean_m) * (sol_ch4 / (1.0 + sol_ch4));
            let d_m = ((eq_ocean_m - ocean_m) * (0.05 * f_open)) as i64;
            if d_m > 0 {
                let n = d_m.min(l.amount(Pool::Air, Species::Ch4));
                l.transfer(Pool::Air, Pool::Ocean, Species::Ch4, n)?;
            } else if d_m < 0 {
                let n = (-d_m).min(l.amount(Pool::Ocean, Species::Ch4));
                l.transfer(Pool::Ocean, Pool::Air, Species::Ch4, n)?;
            }
        }

        // 5. Photochemical methane oxidation: CH4 + 2 O2 -> CO2 + 2 H2O.
        let air_ch4 = l.amount(Pool::Air, Species::Ch4);
        let air_o2 = l.amount(Pool::Air, Species::O2);
        if air_ch4 > 0 && air_o2 > 1 {
            let par_now = self.par(t).max(0.0);
            let ox = ((2.0e-12 * par_now * (air_ch4 as f64) * (air_o2 as f64)) as i64)
                .min(air_ch4)
                .min(air_o2 / 2);
            if ox > 0 {
                l.post(&[
                    (Pool::Air, Species::Ch4, -ox),
                    (Pool::Air, Species::O2, -2 * ox),
                    (Pool::Air, Species::Co2, ox),
                    (Pool::Air, Species::Water, 2 * ox),
                ])?;
                self.vapor_cell[0] += 2 * ox;
            }
        }

        Ok(())
    }

    fn apply_surface_edit(crust: &mut Crust, edit: &SurfaceEdit) {
        match edit {
            SurfaceEdit::Crater {
                site,
                final_diam_m,
                tick,
            } => crust.excavate_crater(*site, *final_diam_m, *tick),
            SurfaceEdit::Ir { cell_ir, tick } => crust.deposit_ir_globally(cell_ir, *tick),
            SurfaceEdit::Fossil {
                cell,
                fossil,
                delta13c_x10,
            } => crust.deposit_fossil_at(*cell, fossil.clone(), *delta13c_x10),
        }
    }

    fn step(&mut self, t: u64, l: &mut Ledger, parallel: bool) -> Result<(), &'static str> {
        for job in &self.jobs {
            if job.commit == t {
                job.peek_finish()?;
            }
        }
        self.last_tick = t;
        self.sync_vent_flux_if_changed();
        let m = mesh();
        if !self.jobs.is_empty() {
            let mut i = 0;
            while i < self.jobs.len() {
                if self.jobs[i].commit != t {
                    i += 1;
                    continue;
                }
                let job = self.jobs.remove(i);
                match job.finish()? {
                    Output::Plates(mut s) => {
                        self.previous_bed = self.surface.crust.bed_um.clone();
                        if !self.post_l5_edits.is_empty() {
                            let mut crust = s.crust.clone();
                            for edit in self.post_l5_edits.drain(..) {
                                Self::apply_surface_edit(&mut crust, &edit);
                            }
                            s = Arc::new(Surface::new(crust));
                        }
                        self.surface = s;
                        self.bed_commit = t;
                        let r = next_geo_rev();
                        self.elev_rev = r;
                        self.env_rev = r;
                        self.sync_vent_flux_if_changed();
                    }
                    Output::Routing(q) => {
                        self.flow = q;
                        self.env_rev = next_geo_rev();
                    }
                    Output::Cryo(s, delta) => {
                        self.previous_sea = self.sea_level_m(t);
                        self.sea = s;
                        self.sea_commit = t;
                        self.env_rev = next_geo_rev();
                        // Debit available frozen-input ice first across bands and proportionally across band cells.
                        let demand: i64 = delta.iter().filter(|&&v| v < 0).map(|&v| -v).sum();
                        if demand > 0 {
                            let mut moved = 0i64;
                            for (b, &d) in delta.iter().enumerate() {
                                if d < 0 {
                                    let n = (-d).min(self.ice[b]);
                                    if n > 0 {
                                        let band_tot = self.ice[b];
                                        let mut rem_take = n;
                                        let mut last_cell = None;
                                        for c in 0..CELLS {
                                            if m.band[c] == b && self.cell_ice[c] > 0 {
                                                last_cell = Some(c);
                                            }
                                        }
                                        for c in 0..CELLS {
                                            if m.band[c] == b && self.cell_ice[c] > 0 {
                                                let take = if Some(c) == last_cell {
                                                    rem_take.min(self.cell_ice[c])
                                                } else {
                                                    ((i128::from(n) * i128::from(self.cell_ice[c]))
                                                        / i128::from(band_tot))
                                                        as i64
                                                }
                                                .min(self.cell_ice[c]);
                                                self.cell_ice[c] -= take;
                                                rem_take -= take;
                                            }
                                        }
                                        self.ice[b] -= n - rem_take;
                                        moved += n - rem_take;
                                    }
                                }
                            }
                            let mut rem = moved;
                            let last = delta.iter().rposition(|&v| v > 0);
                            for (b, &d) in delta.iter().enumerate() {
                                if d > 0 {
                                    let n = if Some(b) == last {
                                        rem
                                    } else {
                                        (i128::from(d) * i128::from(moved) / i128::from(demand))
                                            as i64
                                    };
                                    if n > 0 {
                                        let band_w = self.surface.band_area[b];
                                        let mut rem_add = n;
                                        let mut last_cell = None;
                                        for c in 0..CELLS {
                                            if m.band[c] == b {
                                                last_cell = Some(c);
                                            }
                                        }
                                        for c in 0..CELLS {
                                            if m.band[c] == b {
                                                let add = if Some(c) == last_cell {
                                                    rem_add
                                                } else {
                                                    ((i128::from(n) * i128::from(m.weight[c]))
                                                        / i128::from(band_w))
                                                        as i64
                                                };
                                                self.cell_ice[c] += add;
                                                rem_add -= add;
                                            }
                                        }
                                        self.ice[b] += n;
                                    }
                                    rem -= n;
                                }
                            }
                        }
                    }
                }
            }
        }

        if t % DAY == 0 {
            self.climate(t, l)?;
        }

        if t % STRIDE == 0 {
            let mut liquid_rain = vec![0i64; CELLS];
            for i in 0..CELLS {
                let z_pos = f64::from(self.surface.crust.bed_um[i]).max(0.0) * 1e-6;
                if self.cell_temp[i] - 0.0065 * z_pos >= 273.15 {
                    liquid_rain[i] = self.cell_precip[i];
                }
            }
            self.jobs.push(Job::launch(
                t,
                ROUTE_DELAY,
                Input::Routing {
                    bed_um: self.surface.bed_um.clone(),
                    sea_um: (self.sea_level_m(t) * 1e6) as i64,
                    cell_rain: liquid_rain,
                },
                parallel,
            ));
            self.jobs.push(Job::launch(
                t,
                ICE_DELAY,
                Input::Cryo {
                    curve: self.surface.curve.clone(),
                    band_area: self.surface.band_area,
                    volume: l.amount(Pool::Ocean, Species::Water),
                    ice: self.ice,
                },
                parallel,
            ));
        }

        if t % YEAR == 0 {
            // A model-year background flux. Geological acceleration never multiplies
            // nutrient, outgassing or weathering terms that feed the living surface.
            let rain: f64 = self.rain.iter().map(|v| *v as f64).sum();
            let thermal = libm::exp(((self.temperature_k() - 288.0) / 17.0).clamp(-6.0, 6.0));
            let root_boost = 1.0 + 4.0 * self.vegetation_root_index.clamp(0.0, 2.0);
            let carbon = l.amount(Pool::Air, Species::Co2);
            let dic = l.amount(Pool::Ocean, Species::Co2);
            let ceiling = ((i128::from(carbon) + i128::from(dic)) / 101) as i64;
            let weather = ((24.0 * thermal * root_boost * rain / (rain + 1e9)) as i64)
                .min(ceiling)
                .min(carbon)
                .min(l.amount(Pool::Crust, Species::Cao));
            if weather > 0 {
                l.post(&[
                    (Pool::Air, Species::Co2, -weather),
                    (Pool::Crust, Species::Cao, -weather),
                    (Pool::Sediment, Species::Calcite, weather),
                ])?;
            }
            let out = 12.min(l.amount(Pool::Mantle, Species::Co2));
            l.transfer(Pool::Mantle, Pool::Air, Species::Co2, out)?;

            // Record annual stratigraphic marker horizons (glacial diamictites vs pelagic carbonate/ooze).
            let (omega_now, _, _, _) = carbonate_speciation(l);
            let tick_now = t;
            let cell_ice_snap = &self.cell_ice;
            let cell_temp_snap = &self.cell_temp;
            let sea_m_now = self.sea_level_m(t);
            let mut strata_updates: Vec<(usize, StratumLayer)> = Vec::new();
            for i in 0..CELLS {
                let ice_m = cell_ice_snap[i] as f64 / m.weight[i] as f64 * 1e-6;
                if ice_m > 0.08 && cell_temp_snap[i] < 272.0 {
                    strata_updates.push((
                        i,
                        StratumLayer {
                            age_kyr: 0,
                            deposited_tick: tick_now,
                            thickness_mm: ((ice_m * 150.0) as u16).clamp(10, 400),
                            lithology: Lithology::Diamictite,
                            delta13c_x10: -5,
                            ir_umol: 0,
                            flags: FLAG_DIAMICTITE,
                            fossil: None,
                        },
                    ));
                } else if (i64::from(self.surface.crust.bed_um[i]) as f64 * 1e-6) <= sea_m_now
                    && omega_now > 1.2
                    && (i + (t / YEAR) as usize) % 32 == 0
                {
                    strata_updates.push((
                        i,
                        StratumLayer {
                            age_kyr: 0,
                            deposited_tick: tick_now,
                            thickness_mm: 25,
                            lithology: Lithology::Carbonate,
                            delta13c_x10: 15,
                            ir_umol: 0,
                            flags: 0,
                            fossil: None,
                        },
                    ));
                }
            }
            if !strata_updates.is_empty() {
                let surf = Arc::make_mut(&mut self.surface);
                surf.crust.deposit_cell_strata_batch(&strata_updates);
                let r = next_geo_rev();
                self.elev_rev = r;
                self.env_rev = r;
            }

            self.flush_ir_strata(t);

            self.geological_years += u64::from(self.geo_accel);
            self.stellar_years += u64::from(self.geo_accel);
            self.orbital_years += 1000;

            let ice_m_vec: Vec<f64> = (0..CELLS)
                .map(|i| self.cell_ice[i] as f64 / m.weight[i] as f64 * 1e-6)
                .collect();
            let runoff_m_yr: Vec<f64> = (0..CELLS)
                .map(|i| self.flow[i] as f64 / m.weight[i] as f64 * 32.0 * 1e-6)
                .collect();

            self.jobs.push(Job::launch(
                t,
                PLATE_DELAY,
                Input::Plates {
                    surface: self.surface.clone(),
                    accel: self.geo_accel,
                    sea_um: (self.sea_level_m(t) * 1e6) as i64,
                    ice_m: ice_m_vec,
                    runoff_m_yr,
                    root_index: self.vegetation_root_index,
                },
                parallel,
            ));
        }

        Ok(())
    }

    fn flush_ir_strata(&mut self, t: u64) {
        if self.pending_ir_strata.is_empty() {
            return;
        }
        let batch = std::mem::take(&mut self.pending_ir_strata);
        if batch.iter().any(|&v| v > 0) {
            let surf = Arc::make_mut(&mut self.surface);
            surf.crust.deposit_ir_globally(&batch, t);
            if self.pending_l5() {
                self.post_l5_edits
                    .push(SurfaceEdit::Ir { cell_ir: batch, tick: t });
            }
        }
    }

    fn process_events_tick(&mut self, t: u64, l: &mut Ledger) -> Result<(), &'static str> {
        let cell_ir = self.events.material(t, l)?;

        // Excavate any newly triggered impacts directly into Crust elevation & ejecta strata.
        let mut craters = Vec::new();
        for ev in &mut self.events.active {
            if ev.kind == events::EventKind::Impact && !ev.excavated && t > ev.start_tick {
                ev.excavated = true;
                craters.push((usize::from(ev.site), ev.crater_diam_m));
            }
        }
        if !cell_ir.is_empty() {
            if self.pending_ir_strata.len() != CELLS {
                self.pending_ir_strata.resize(CELLS, 0);
            }
            for (dst, &src) in self.pending_ir_strata.iter_mut().zip(&cell_ir) {
                *dst = dst
                    .checked_add(src)
                    .ok_or("pending_ir_strata overflow")?;
            }
        }
        if !craters.is_empty() {
            let surf = Arc::make_mut(&mut self.surface);
            for (site, diam) in &craters {
                surf.crust.excavate_crater(*site, *diam, t);
            }
            self.surface = Arc::new(Surface::new(surf.crust.clone()));
            let r = next_geo_rev();
            self.elev_rev = r;
            self.env_rev = r;
            if self.pending_l5() {
                for (site, diam) in craters {
                    self.post_l5_edits.push(SurfaceEdit::Crater {
                        site,
                        final_diam_m: diam,
                        tick: t,
                    });
                }
            }
        }
        if t % 1024 == 0 && !self.pending_ir_strata.is_empty() {
            self.flush_ir_strata(t);
        }

        // Deposit volcanic ash layers during active LIP eruption peaks.
        if t % DAY == 0 {
            let mut ash_cells = Vec::new();
            for ev in &self.events.active {
                if ev.kind == events::EventKind::Lip
                    && t.checked_sub(ev.start_tick)
                        .is_some_and(|age| age > 0 && age <= events::LIP_WINDOW)
                {
                    ash_cells.push(usize::from(ev.site));
                }
            }
            if !ash_cells.is_empty() {
                let mut ash_updates = Vec::with_capacity(ash_cells.len() * 6);
                for site in ash_cells {
                    for &nbr in &mesh().neighbors[site] {
                        ash_updates.push((
                            nbr,
                            StratumLayer {
                                age_kyr: 0,
                                deposited_tick: t,
                                thickness_mm: 30,
                                lithology: Lithology::VolcanicAsh,
                                delta13c_x10: -5,
                                ir_umol: 0,
                                flags: FLAG_ASH,
                                fossil: None,
                            },
                        ));
                    }
                }
                let surf = Arc::make_mut(&mut self.surface);
                surf.crust.deposit_cell_strata_batch(&ash_updates);
                let r = next_geo_rev();
                self.elev_rev = r;
                self.env_rev = r;
            }
        }

        let sea = self.sea_level_m(t);
        self.events
            .update_spatial_fields(t, &self.surface.crust.bed_um, sea, &self.cell_temp);
        Ok(())
    }

    pub fn l2_phase(&self) -> u64 {
        self.l2_phase
    }

    pub fn bed_commit(&self) -> u64 {
        self.bed_commit
    }

    pub fn elev_rev(&self) -> u64 {
        self.elev_rev
    }

    pub fn env_rev(&self) -> u64 {
        self.env_rev
    }

    pub fn l2_content_key(&self) -> Option<(u64, u64)> {
        self.l2_content_key
    }

    pub fn bed_interp_settled(&self, tick: u64) -> bool {
        self.previous_bed.is_empty() || tick.saturating_sub(self.bed_commit) >= PLATE_DELAY
    }

    pub fn is_geom_settled(&self, prev_tick: u64) -> bool {
        let target_sea = self.sea.metres();
        let sea_ok = prev_tick.saturating_sub(self.sea_commit) >= ICE_DELAY
            || (target_sea.is_finite()
                && target_sea.to_bits() == self.previous_sea.to_bits()
                && target_sea.to_bits() != (-0.0_f64).to_bits());
        let bed_ok = self.previous_bed.is_empty()
            || prev_tick.saturating_sub(self.bed_commit) >= PLATE_DELAY;
        sea_ok && bed_ok
    }

    #[inline]
    pub fn cell_temp(&self) -> &[f64] {
        &self.cell_temp
    }

    #[inline]
    pub fn cell_ice(&self) -> &[i64] {
        &self.cell_ice
    }

    #[inline]
    pub fn cell_precip(&self) -> &[i64] {
        &self.cell_precip
    }

    #[inline]
    pub fn cell_rh(&self) -> &[f64] {
        &self.cell_rh
    }

    #[inline]
    pub fn vapor_cell(&self) -> &[i64] {
        &self.vapor_cell
    }

    #[inline]
    pub fn flow(&self) -> &[i64] {
        &self.flow
    }

    pub fn has_pending_commit(&self, tick: u64) -> bool {
        self.jobs.iter().any(|j| j.commit == tick)
    }

    pub fn pending_jobs_len(&self) -> usize {
        self.jobs.len()
    }

    pub fn refresh_l2_now(&mut self, phase: u64) {
        self.refresh_l2(phase);
    }

    pub fn tick_split_l2(
        &mut self,
        t: u64,
        l: &mut Ledger,
        on_l2: impl FnOnce(&mut Self),
    ) -> Result<(), &'static str> {
        if t == 0 {
            return Ok(());
        }
        let has_due_job = self.jobs.iter().any(|j| j.commit == t);
        if has_due_job {
            for job in &self.jobs {
                if job.commit == t {
                    job.peek_finish()?;
                }
            }
        }
        let has_events = self.events.has_live_work(t);
        let has_step = t % DAY == 0 || has_due_job;
        if !has_events && !has_step {
            self.last_tick = t;
            if self.weather_enabled && t % 64 == 0 {
                on_l2(self);
            }
            return Ok(());
        }
        let geo_backup = self.clone();
        let ledger_backup = l.clone();
        self.last_tick = t;
        if has_events {
            if let Err(e) = self.process_events_tick(t, l) {
                *self = geo_backup;
                *l = ledger_backup;
                return Err(e);
            }
        }
        if has_step {
            if let Err(e) = self.step(t, l, true) {
                *self = geo_backup;
                *l = ledger_backup;
                return Err(e);
            }
        }
        if self.weather_enabled && t % 64 == 0 {
            on_l2(self);
        }
        Ok(())
    }

    pub fn tick(&mut self, t: u64, l: &mut Ledger) -> Result<(), &'static str> {
        self.tick_split_l2(t, l, |g| g.refresh_l2(t))
    }

    /// Advance (start, end], jumping only over ticks with no L3-L6 transition.
    pub fn planet_only(
        &mut self,
        l: &mut Ledger,
        start: u64,
        end: u64,
    ) -> Result<(), &'static str> {
        if end < start {
            return Err("time reversed");
        }
        if end == start {
            self.last_tick = end;
            return Ok(());
        }
        let geo_backup = self.clone();
        let ledger_backup = l.clone();
        match self.planet_only_inner(l, start, end) {
            Ok(()) => Ok(()),
            Err(e) => {
                *self = geo_backup;
                *l = ledger_backup;
                Err(e)
            }
        }
    }

    fn planet_only_inner(
        &mut self,
        l: &mut Ledger,
        start: u64,
        end: u64,
    ) -> Result<(), &'static str> {
        let mut t = start;
        while t < end {
            if self.events.has_live_work(t + 1) {
                t += 1;
                self.tick(t, l)?;
                continue;
            }
            let next_day = (t / DAY).checked_add(1).and_then(|d| d.checked_mul(DAY));
            let commit = self.jobs.iter().map(|j| j.commit).min();
            let next = match (next_day, commit) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => break,
            };
            if next > end {
                break;
            }
            if next <= t {
                return Err("stale pending commit");
            }
            t = next;
            self.step(t, l, false)?;
        }
        self.last_tick = end;
        if self.weather_enabled && end / 64 > start / 64 {
            let phase = end / 64 * 64;
            self.refresh_l2(phase);
        }
        Ok(())
    }
}

/// Scalar and spatial observations for the independently measured planet-only
/// experiment. No observer input participates in the integration.
impl Geo {
    pub fn elevation_field(&self, tick: u64) -> Vec<f64> {
        (0..CELLS).map(|i| self.elevation_m(i, tick)).collect()
    }
    pub fn crust_age_kyr(&self) -> &[u32] {
        &self.surface.crust.age_kyr
    }
    pub fn convergent(&self) -> &[bool] {
        &self.surface.crust.convergent
    }
    pub fn spreading(&self) -> &[bool] {
        &self.surface.crust.spreading
    }
    pub fn orbital_obliquity_rad(&self) -> f64 {
        0.41 + 0.022 * libm::cos(std::f64::consts::TAU * self.orbital_years as f64 / 41000.0)
    }
    pub fn macro_hash(&self) -> Result<Vec<u8>, &'static str> {
        // Consumers hash this shared L3-L6 state without the optional zero-mean L2 downscaling.
        let mut g = self.clone();
        g.weather_enabled = false;
        g.weather_pair = 0.0;
        g.l2_phase = 0;
        g.l2_rain.fill(0.0);
        g.l2_wind_u.fill(0.0);
        g.l2_wind_v.fill(0.0);
        g.l2_content_key = None;
        bincode::serialize(&g).map_err(|_| "geophysical encoding")
    }
    pub fn land_assembly(&self, t: u64) -> f64 {
        let sea = self.sea_level_m(t);
        let mut seen = [false; CELLS];
        for i in 0..CELLS {
            seen[i] = self.elevation_m(i, t) <= sea;
        }
        let mut big = 0i64;
        let mut total = 0i64;
        let mut queue = [0u16; CELLS];
        let m = mesh();
        for i in 0..CELLS {
            if seen[i] {
                continue;
            }
            seen[i] = true;
            queue[0] = i as u16;
            let mut q_len = 1usize;
            let mut area = 0i64;
            while q_len > 0 {
                q_len -= 1;
                let j = usize::from(queue[q_len]);
                area += m.weight[j];
                for &k in &m.neighbors[j] {
                    if !seen[k] {
                        seen[k] = true;
                        queue[q_len] = k as u16;
                        q_len += 1;
                    }
                }
            }
            big = big.max(area);
            total += area;
        }
        if total == 0 {
            0.0
        } else {
            big as f64 / total as f64
        }
    }
    pub fn hack_samples(&self, t: u64) -> Vec<(f64, f64)> {
        let m = mesh();
        let z = self
            .elevation_field(t)
            .iter()
            .map(|h| (h * 1e6) as i32)
            .collect::<Vec<_>>();
        let sea = (self.sea_level_m(t) * 1e6) as i64;
        let drainage = hydrology::Drainage::route(&z, sea);
        let mut area: Vec<f64> = m.weight.iter().map(|&w| w as f64 / 55508.0).collect();
        let mut length = vec![0f64; CELLS];
        let mut samples = Vec::new();
        for &k in drainage.order.iter().rev() {
            let i = k as usize;
            let j = drainage.parent[i] as usize;
            if i == j {
                continue;
            }
            let ds = mesh::sub(m.pos[i], m.pos[j]);
            let d = mesh::RADIUS * 2.0 * libm::asin(libm::sqrt(mesh::dot(ds, ds)) * 0.5);
            if i64::from(z[j]) <= sea {
                if length[i] > 0.0 {
                    samples.push((area[i], length[i] + d));
                }
            } else {
                area[j] += area[i];
                length[j] = length[j].max(length[i] + d);
            }
        }
        samples
    }
}

mod observations;
#[cfg(test)]
mod tests;
pub use observations::{deep_time, DeepProof};
