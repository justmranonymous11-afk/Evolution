//! Model-frame SI geophysics. The clock is supplied by the authoritative world.
//! Temperature uses a latitude-band energy balance; fluxes use integer µmol.
pub mod crust;
pub mod events;
pub mod hydrology;
mod insolation;
mod jobs;
pub mod mesh;
use crust::Crust;
use events::Events;
use hydrology::{radiation, saturation_pa, SeaSolution};
use jobs::{Input, Job, Output, Surface, ICE_DELAY, PLATE_DELAY, ROUTE_DELAY};
use mesh::{mesh, BANDS, CELLS};
use protocol::{
    chemistry::{Ledger, Pool, Species},
    draw, DAY, YEAR,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
pub const STRIDE: u64 = DAY * 8;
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
    pub ice: [i64; BANDS],
    rain: [i64; BANDS],
    pub flow: Vec<i64>,
    sea: SeaSolution,
    previous_sea: f64,
    sea_commit: u64,
    pub geological_years: u64,
    pub orbital_years: u64,
    pub stellar_years: u64,
    #[serde(default)]
    weather_pair: f64,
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
impl Geo {
    pub fn new(seed: u64) -> Self {
        let surface = Arc::new(Surface::new(Crust::initial(seed)));
        let temps = std::array::from_fn(|b| {
            let l = (b as f64 + 0.5) * 2. / BANDS as f64 - 1.;
            293. - 40. * l * l
        });
        Self {
            seed,
            geo_accel: 20000,
            solar_factor: 1.,
            weather_enabled: true,
            events: Events {
                site: (draw(seed, 0, 0, 22) % CELLS as u64) as u16,
                ..Events::default()
            },
            surface,
            jobs: vec![],
            previous_bed: vec![],
            bed_commit: 0,
            temps,
            ice: [0; BANDS],
            rain: [0; BANDS],
            flow: vec![0; CELLS],
            sea: SeaSolution::default(),
            previous_sea: 0.,
            sea_commit: 0,
            geological_years: 0,
            orbital_years: 0,
            stellar_years: 0,
            weather_pair: 0.,
        }
    }
    pub fn cell_count(&self) -> usize {
        CELLS
    }
    pub fn trigger_impact(&mut self, tick: u64) {
        if self.events.impact.is_none() {
            self.events.impact = Some(tick)
        }
    }
    pub fn trigger_lip(&mut self, tick: u64) {
        if self.events.lip.is_none() {
            self.events.lip = Some(tick)
        }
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
    pub fn temperature_k(&self) -> f64 {
        self.temps.iter().sum::<f64>() / BANDS as f64
    }
    pub fn sea_level_m(&self, tick: u64) -> f64 {
        let f = (tick.saturating_sub(self.sea_commit) as f64 / ICE_DELAY as f64).min(1.);
        self.previous_sea + (self.sea.metres() - self.previous_sea) * f
    }
    pub fn ocean_omega(&self, l: &Ledger) -> f64 {
        // Freshwater carbonate closure, 25 C reference K1, K2 and calcite Ksp.
        // DIC is a tracked carbon equivalent; proton speciation is diagnostic.
        let water = l.amount(Pool::Ocean, Species::Water) as f64;
        if water == 0. {
            return 0.;
        }
        let concentration = |s| 55.508 * l.amount(Pool::Ocean, s) as f64 / water;
        let dic = concentration(Species::Co2);
        let ca = concentration(Species::Cao);
        let alkalinity = 2. * (ca - concentration(Species::Acid));
        let (k1, k2, kw) = (4.45e-7, 4.69e-11, 1e-14);
        let (mut lo, mut hi) = (1e-16, 1.);
        for _ in 0..64 {
            let h = libm::sqrt(lo * hi);
            let d = h * h + k1 * h + k1 * k2;
            let a = dic * k1 * (h + 2. * k2) / d + kw / h - h;
            if a > alkalinity {
                lo = h
            } else {
                hi = h
            }
        }
        let h = libm::sqrt(lo * hi);
        let co3 = dic * k1 * k2 / (h * h + k1 * h + k1 * k2);
        ca * co3 / 3.31e-9
    }
    pub fn elevation_m(&self, i: usize, tick: u64) -> f64 {
        let z = self.surface.crust.bed_um[i] as f64;
        let prev = self.previous_bed.get(i).map_or(z, |x| f64::from(*x));
        let f = (tick.saturating_sub(self.bed_commit) as f64 / PLATE_DELAY as f64).min(1.);
        (prev + (z - prev) * f) * 1e-6
    }
    pub fn site(&self, i: usize, tick: u64) -> Option<Site> {
        let m = mesh();
        let &b = m.band.get(i)?;
        let c = &self.surface.crust;
        let z = self.elevation_m(i, tick);
        Some(Site {
            elevation_m: z,
            precipitation_umol_day: self.surface.precip(i, &self.rain),
            runoff_umol_day: self.flow[i],
            temperature_k: self.temps[b] - 0.0065 * z.max(0.),
            ice_m: self.ice[b] as f64 / self.surface.band_area[b] as f64 * 1e-6,
            plate: c.owner[i],
            crust_age_myr: c.age_kyr[i] as f64 / 1000.,
            vent: c.vent[i],
            ir_umol: if i == self.events.site as usize {
                self.events.deposited_ir
            } else {
                0
            },
        })
    }
    pub fn weather_anomaly(&self, i: usize) -> f64 {
        if !self.weather_enabled {
            0.
        } else if i % 2 == 0 {
            self.weather_pair / mesh().weight[i] as f64
        } else {
            -self.weather_pair / mesh().weight[i] as f64
        }
    }
    fn climate(&mut self, t: u64, l: &mut Ledger) -> Result<(), &'static str> {
        let solar = self.solar_factor * 1361.
            / (1. + 0.4 * (1. - (3.5e9 + self.stellar_years as f64) / 4.57e9));
        let orbit =
            insolation::Orbit::at((t % YEAR) as f64 / YEAR as f64, self.orbital_years as f64);
        // Grey column optical thickness depends on abundance; saturation prevents
        // extreme initial stocks from producing a negative outgoing-longwave flux.
        let greenhouse = 0.53
            + 0.042 * libm::log1p(l.amount(Pool::Air, Species::Co2) as f64 / 500000.)
            + 0.025 * libm::log1p(l.amount(Pool::Air, Species::Ch4) as f64 / 50000.);
        let emissivity = 1. / (1. + greenhouse);
        let old = self.temps;
        let extinction = events::attenuation(self.events.dust(t) + self.events.sulfate(t), 0.7);
        for b in 0..BANDS {
            let sinlat = (b as f64 + 0.5) * 2. / BANDS as f64 - 1.;
            let ins = orbit.daily_mean(sinlat, solar) * extinction;
            let temp = old[b];
            let diff = 4. * (old[b.saturating_sub(1)] + old[(b + 1).min(BANDS - 1)] - 2. * temp);
            self.temps[b] += 0.018 * (radiation(ins, temp, emissivity) + diff);
            let ocean = l.amount(Pool::Ocean, Species::Water);
            let capacity =
                (saturation_pa(temp) / 2000. * self.surface.band_area[b] as f64 * 300.) as i64;
            let evaporated = capacity.min(ocean) / 8;
            l.transfer(Pool::Ocean, Pool::Air, Species::Water, evaporated)?;
            let available = l.amount(Pool::Air, Species::Water);
            let precip = available / (BANDS as i64 + 1);
            self.rain[b] = precip;
            if self.temps[b] < 273.15 {
                l.transfer(Pool::Air, Pool::Ice, Species::Water, precip)?;
                self.ice[b] += precip
            } else {
                l.transfer(Pool::Air, Pool::Fresh, Species::Water, precip)?;
                let melt =
                    (self.surface.band_area[b] as f64 * (self.temps[b] - 273.15) * 2.) as i64;
                let melt = melt.min(self.ice[b]);
                l.transfer(Pool::Ice, Pool::Fresh, Species::Water, melt)?;
                self.ice[b] -= melt
            }
        }
        // Single bounded residence-time outflow; local drainage is derived from
        // independently routed spatial discharge sources on the frozen terrain.
        let out = l.amount(Pool::Fresh, Species::Water) / 4;
        l.transfer(Pool::Fresh, Pool::Ocean, Species::Water, out)?;
        Ok(())
    }
    fn step(&mut self, t: u64, l: &mut Ledger, parallel: bool) -> Result<(), &'static str> {
        if !self.jobs.is_empty() {
            let mut i = 0;
            while i < self.jobs.len() {
                if self.jobs[i].commit != t {
                    i += 1;
                    continue;
                }
                let job = self.jobs.remove(i);
                match job.finish()? {
                    Output::Plates(s) => {
                        self.previous_bed = self.surface.crust.bed_um.clone();
                        self.surface = s;
                        self.bed_commit = t
                    }
                    Output::Routing(q) => self.flow = q,
                    Output::Cryo(s, delta) => {
                        self.previous_sea = self.sea_level_m(t);
                        self.sea = s;
                        self.sea_commit = t;
                        // Debit available frozen-input ice first. Daily melting may have consumed
                        // some of that stock during the fixed latency.
                        let demand: i64 = delta.iter().filter(|&&v| v < 0).map(|&v| -v).sum();
                        if demand > 0 {
                            let mut moved = 0;
                            for (b, &d) in delta.iter().enumerate() {
                                if d < 0 {
                                    let n = (-d).min(self.ice[b]);
                                    self.ice[b] -= n;
                                    moved += n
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
                                    self.ice[b] += n;
                                    rem -= n
                                }
                            }
                        }
                    }
                }
            }
        }
        if t % DAY == 0 {
            self.climate(t, l)?
        }
        if t % STRIDE == 0 {
            self.jobs.push(Job::launch(
                t,
                ROUTE_DELAY,
                Input::Routing {
                    surface: self.surface.clone(),
                    sea_um: (self.sea_level_m(t) * 1e6) as i64,
                    rain: std::array::from_fn(|b| {
                        if self.temps[b] >= 273.15 {
                            self.rain[b]
                        } else {
                            0
                        }
                    }),
                },
                parallel,
            ));
            self.jobs.push(Job::launch(
                t,
                ICE_DELAY,
                Input::Cryo {
                    surface: self.surface.clone(),
                    volume: l.amount(Pool::Ocean, Species::Water),
                    ice: self.ice,
                },
                parallel,
            ))
        }
        if t % YEAR == 0 {
            // A model-year background flux. Geological acceleration never multiplies
            // nutrient, outgassing or weathering terms that feed the living surface.
            let rain: f64 = self.rain.iter().map(|v| *v as f64).sum();
            let thermal = libm::exp(((self.temperature_k() - 288.) / 17.).clamp(-6., 6.));
            let carbon = l.amount(Pool::Air, Species::Co2);
            let dic = l.amount(Pool::Ocean, Species::Co2);
            let ceiling = ((i128::from(carbon) + i128::from(dic)) / 101) as i64;
            let weather = ((24. * thermal * rain / (rain + 1e9)) as i64)
                .min(ceiling)
                .min(carbon)
                .min(l.amount(Pool::Crust, Species::Cao));
            if weather > 0 {
                l.post(&[
                    (Pool::Air, Species::Co2, -weather),
                    (Pool::Crust, Species::Cao, -weather),
                    (Pool::Sediment, Species::Calcite, weather),
                ])?
            }
            let out = 12.min(l.amount(Pool::Mantle, Species::Co2));
            l.transfer(Pool::Mantle, Pool::Air, Species::Co2, out)?;
            self.geological_years += u64::from(self.geo_accel);
            self.stellar_years += u64::from(self.geo_accel);
            self.orbital_years += 1000;
            self.jobs.push(Job::launch(
                t,
                PLATE_DELAY,
                Input::Plates {
                    surface: self.surface.clone(),
                    accel: self.geo_accel,
                },
                parallel,
            ))
        }
        Ok(())
    }
    pub fn tick(&mut self, t: u64, l: &mut Ledger) -> Result<(), &'static str> {
        if t == 0 {
            return Ok(());
        }
        if self.events.impact.is_some() || self.events.lip.is_some() {
            self.events.material(t, l)?
        }
        if self.weather_enabled && t % 64 == 0 {
            self.weather_pair = (draw(self.seed, t, 0, 14) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        }
        if t % DAY == 0 || self.jobs.iter().any(|j| j.commit == t) {
            self.step(t, l, true)?
        }
        Ok(())
    }
    /// Advance (start,end], jumping only over ticks with no L3–L6 transition.
    pub fn planet_only(
        &mut self,
        l: &mut Ledger,
        start: u64,
        end: u64,
    ) -> Result<(), &'static str> {
        if end < start {
            return Err("time reversed");
        }
        let mut t = start;
        while t < end {
            if self.events.impact.is_some() || self.events.lip.is_some() {
                t += 1;
                self.tick(t, l)?;
                continue;
            }
            let next_day = (t / DAY + 1) * DAY;
            let commit = self.jobs.iter().map(|j| j.commit).min().unwrap_or(u64::MAX);
            let next = next_day.min(commit);
            if next > end {
                break;
            }
            if next <= t {
                return Err("stale pending commit");
            }
            t = next;
            self.step(t, l, false)?;
        }
        if self.weather_enabled && end / 64 > start / 64 {
            let phase = end / 64 * 64;
            self.weather_pair =
                (draw(self.seed, phase, 0, 14) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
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
        0.41 + 0.022 * libm::cos(std::f64::consts::TAU * self.orbital_years as f64 / 41000.)
    }
    pub fn macro_hash(&self) -> Result<Vec<u8>, &'static str> {
        // Consumers hash this shared L3–L6 state without the optional zero-mean downscaling.
        let mut g = self.clone();
        g.weather_enabled = false;
        g.weather_pair = 0.;
        bincode::serialize(&g).map_err(|_| "geophysical encoding")
    }
    pub fn land_assembly(&self, t: u64) -> f64 {
        let sea = self.sea_level_m(t);
        let mut seen: Vec<bool> = (0..CELLS).map(|i| self.elevation_m(i, t) <= sea).collect();
        let mut big = 0i64;
        let mut total = 0i64;
        let m = mesh();
        for i in 0..CELLS {
            if seen[i] {
                continue;
            }
            seen[i] = true;
            let mut queue = vec![i];
            let mut area = 0i64;
            while let Some(j) = queue.pop() {
                area += m.weight[j];
                for &k in &m.neighbors[j] {
                    if !seen[k] {
                        seen[k] = true;
                        queue.push(k)
                    }
                }
            }
            big = big.max(area);
            total += area
        }
        if total == 0 {
            0.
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
        let mut area: Vec<f64> = m.weight.iter().map(|&w| w as f64 / 55508.).collect();
        let mut length = vec![0f64; CELLS];
        let mut samples = Vec::new();
        for &k in drainage.order.iter().rev() {
            let i = k as usize;
            let j = drainage.parent[i] as usize;
            if i == j {
                continue;
            }
            let ds = mesh::sub(m.pos[i], m.pos[j]);
            let d = mesh::RADIUS * 2. * libm::asin(libm::sqrt(mesh::dot(ds, ds)) * 0.5);
            if i64::from(z[j]) <= sea {
                if length[i] > 0. {
                    samples.push((area[i], length[i] + d))
                }
            } else {
                area[j] += area[i];
                length[j] = length[j].max(length[i] + d)
            }
        }
        samples
    }
}
mod observations;
#[cfg(test)]
mod tests;
pub use observations::{deep_time, DeepProof};
