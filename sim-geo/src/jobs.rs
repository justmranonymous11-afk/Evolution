//! Every transition is pure in its frozen input. Worker completion time never
//! changes the authoritative commit tick. Deserialization discards only caches.
use crate::crust::Crust;
use crate::hydrology::{Drainage, SeaSolution, VolumeCurve, WaterLedger};
use crate::mesh::{mesh, BANDS, CELLS};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};
pub const ROUTE_DELAY: u64 = 2048;
pub const ICE_DELAY: u64 = 8192;
pub const PLATE_DELAY: u64 = 65536;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Surface {
    pub crust: Crust,
    pub curve: VolumeCurve,
    pub band_area: [i64; BANDS],
    rain_den: [i64; BANDS],
    rain_prefix: Vec<i64>,
    rain_weight: Vec<i64>,
}
impl Surface {
    pub fn new(crust: Crust) -> Self {
        let m = mesh();
        let curve = VolumeCurve::new(&crust.bed_um, &m.weight);
        let mut band_area = [0; BANDS];
        for i in 0..CELLS {
            band_area[m.band[i]] += m.weight[i]
        }
        let mut rain_den = [0i64; BANDS];
        let mut rain_prefix = Vec::with_capacity(CELLS);
        let mut rain_weight = Vec::with_capacity(CELLS);
        for i in 0..CELLS {
            let b = m.band[i];
            let w = (m.weight[i] as f64 * crust.rain_gain[i]).round().max(1.) as i64;
            rain_prefix.push(rain_den[b]);
            rain_den[b] += w;
            rain_weight.push(w)
        }
        Self {
            crust,
            curve,
            band_area,
            rain_den,
            rain_prefix,
            rain_weight,
        }
    }
    pub fn precip(&self, i: usize, rain: &[i64; BANDS]) -> i64 {
        let b = mesh().band[i];
        let n = i128::from(rain[b]);
        let p = i128::from(self.rain_prefix[i]);
        let d = i128::from(self.rain_den[b]);
        (n * (p + i128::from(self.rain_weight[i])) / d - n * p / d) as i64
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Input {
    Routing {
        surface: Arc<Surface>,
        sea_um: i64,
        rain: [i64; BANDS],
    },
    Cryo {
        surface: Arc<Surface>,
        volume: i64,
        ice: [i64; BANDS],
    },
    Plates {
        surface: Arc<Surface>,
        accel: u32,
    },
}
#[derive(Clone, Debug)]
pub enum Output {
    Routing(Vec<i64>),
    Cryo(SeaSolution, [i64; BANDS]),
    Plates(Arc<Surface>),
}
impl Input {
    fn solve(&self) -> Result<Output, &'static str> {
        Ok(match self {
            Self::Routing {
                surface,
                sea_um,
                rain,
            } => {
                let route = Drainage::route(&surface.crust.bed_um, *sea_um);
                let src = (0..CELLS)
                    .map(|i| surface.precip(i, rain))
                    .collect::<Vec<_>>();
                Output::Routing(route.accumulate(&src)?)
            }
            Self::Cryo {
                surface,
                volume,
                ice,
            } => {
                let level = surface.curve.solve_sea_level(WaterLedger {
                    ocean_umol: *volume,
                })?;
                let delta = ice_deformation(*ice, &surface.band_area)?;
                Output::Cryo(level, delta)
            }
            Self::Plates { surface, accel } => {
                Output::Plates(Arc::new(Surface::new(surface.crust.advance(*accel))))
            }
        })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub launch: u64,
    pub commit: u64,
    pub input: Arc<Input>,
    #[serde(skip)]
    cache: Arc<OnceLock<Result<Output, &'static str>>>,
}
impl Job {
    pub fn launch(t: u64, delay: u64, input: Input, parallel: bool) -> Self {
        let job = Self {
            launch: t,
            commit: t + delay,
            input: Arc::new(input),
            cache: Arc::default(),
        };
        if parallel {
            let i = job.input.clone();
            let cache = job.cache.clone();
            rayon::spawn(move || {
                cache.get_or_init(|| i.solve());
            });
        }
        job
    }
    pub fn finish(self) -> Result<Output, &'static str> {
        let result = self.cache.get_or_init(|| self.input.solve());
        result.clone()
    }
}

/// Conservative explicit shallow-ice transport. Choose the interval from the
/// instantaneous donor depletion rate and reject a step exceeding the cap.
fn ice_deformation(start: [i64; BANDS], area: &[i64; BANDS]) -> Result<[i64; BANDS], &'static str> {
    let mut ice = start;
    let dx = std::f64::consts::PI * 80. / BANDS as f64;
    let mut remaining: f64 = 8. * 512. * 1000.;
    let mut used = 0u32;
    while remaining > 1e-8 {
        used += 1;
        if used > 64 {
            return Err("ice CFL requires over 64 substeps");
        }
        let h = std::array::from_fn::<_, BANDS, _>(|b| ice[b] as f64 / area[b] as f64 * 1e-6);
        let mut rates = [0.; BANDS - 1];
        let mut out = [0.; BANDS];
        for b in 0..BANDS - 1 {
            let slope = (h[b] - h[b + 1]) / dx;
            let thick = (h[b] + h[b + 1]) * 0.5;
            let q = 0.4
                * 2.4e-24
                * libm::pow(917. * 9.81, 3.)
                * libm::pow(thick, 5.)
                * slope
                * slope
                * slope;
            rates[b] = q * dx * 55_508e6;
            let donor = if q > 0. { b } else { b + 1 };
            out[donor] += rates[b].abs();
        }
        let mut dt = remaining;
        for b in 0..BANDS {
            if out[b] > 0. {
                dt = dt.min(0.5 * ice[b] as f64 / out[b]);
            }
        }
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid ice CFL");
        }
        for (b, rate) in rates.into_iter().enumerate() {
            let n = (rate * dt) as i64;
            ice[b] -= n;
            ice[b + 1] += n
        }
        remaining -= dt;
    }
    Ok(std::array::from_fn(|b| ice[b] - start[b]))
}
