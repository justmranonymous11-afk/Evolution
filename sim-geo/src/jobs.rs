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
    pub curve: Arc<VolumeCurve>,
    pub bed_um: Arc<Vec<i32>>,
    pub band_area: [i64; BANDS],
}
impl Surface {
    pub fn new(crust: Crust) -> Self {
        let m = mesh();
        let curve = Arc::new(VolumeCurve::new(&crust.bed_um, &m.weight));
        let bed_um = Arc::new(crust.bed_um.clone());
        let mut band_area = [0; BANDS];
        for i in 0..CELLS {
            band_area[m.band[i]] += m.weight[i]
        }
        Self {
            crust,
            curve,
            bed_um,
            band_area,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Input {
    Routing {
        bed_um: Arc<Vec<i32>>,
        sea_um: i64,
        cell_rain: Vec<i64>,
    },
    Cryo {
        curve: Arc<VolumeCurve>,
        band_area: [i64; BANDS],
        volume: i64,
        ice: [i64; BANDS],
    },
    Plates {
        surface: Arc<Surface>,
        accel: u32,
        sea_um: i64,
        ice_m: Vec<f64>,
        runoff_m_yr: Vec<f64>,
        root_index: f64,
    },
}
#[derive(Clone, Debug)]
pub enum Output {
    Routing(Vec<i64>),
    Cryo(SeaSolution, [i64; BANDS]),
    Plates(Arc<Surface>),
}
impl Input {
    fn solve(&self, parallel: bool) -> Result<Output, &'static str> {
        Ok(match self {
            Self::Routing {
                bed_um,
                sea_um,
                cell_rain,
            } => {
                let route = Drainage::route(bed_um, *sea_um);
                Output::Routing(route.accumulate(cell_rain)?)
            }
            Self::Cryo {
                curve,
                band_area,
                volume,
                ice,
            } => {
                let level = curve.solve_sea_level(WaterLedger {
                    ocean_umol: *volume,
                })?;
                let delta = ice_deformation(*ice, band_area)?;
                Output::Cryo(level, delta)
            }
            Self::Plates {
                surface,
                accel,
                sea_um,
                ice_m,
                runoff_m_yr,
                root_index,
            } => Output::Plates(Arc::new(Surface::new(
                surface.crust.advance_with_forcing_mode(
                    *accel,
                    *sea_um,
                    ice_m,
                    runoff_m_yr,
                    *root_index,
                    parallel,
                ),
            ))),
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
                cache.get_or_init(|| i.solve(true));
            });
        }
        job
    }
    pub fn peek_finish(&self) -> Result<Output, &'static str> {
        let result = self.cache.get_or_init(|| self.input.solve(false));
        result.clone()
    }
    pub fn finish(self) -> Result<Output, &'static str> {
        let result = self.cache.get_or_init(|| self.input.solve(false));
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
