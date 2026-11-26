//! Measurements taken after actual scheduled commits from the bulk run.
use crate::{
    mesh::{mesh, BANDS, CELLS},
    Geo,
};
use protocol::{
    chemistry::{Ledger, Pool, Species},
    YEAR,
};
use serde::Serialize;
#[derive(Debug, Serialize)]
pub struct AnnualSample {
    pub model_year: u64,
    pub geological_year: u64,
    pub orbital_year: u64,
    pub ice_umol: i64,
    pub obliquity_rad: f64,
    pub mean_temperature_k: f64,
    pub connected_land_fraction: f64,
}
#[derive(Debug, Serialize)]
pub struct DeepProof {
    pub seed: u64,
    pub model_years: u64,
    pub model_ticks: u64,
    pub geologic_years: u64,
    pub orbital_years: u64,
    pub wall_seconds: f64,
    pub initial_assemblage: f64,
    pub crossing_pairs: Vec<(u64, u64)>,
    pub samples: Vec<AnnualSample>,
    pub max_ice_model_year: u64,
    pub max_ice_umol: i64,
    pub initial_totals: [i128; 8],
    pub final_totals: [i128; 8],
    pub atomic_drift: [i128; 8],
    pub final_elevations_m: Vec<f64>,
    pub young_oceanic_area_fraction: Option<f64>,
    pub mouth_area_length_m: Vec<(f64, f64)>,
    pub final_sea_level_m: f64,
    pub grid_cells: usize,
    pub climate_bands: usize,
}
pub fn deep_time(mut g: Geo, mut l: Ledger, years: u64) -> Result<DeepProof, &'static str> {
    let end = years.checked_mul(YEAR).ok_or("model tick overflow")?;
    let started = std::time::Instant::now();
    let initial = l.totals();
    let initial_assemblage = g.land_assembly(0);
    let mut above = initial_assemblage >= 0.6;
    let mut assembly = None;
    let mut crossing_pairs = Vec::new();
    let mut samples = Vec::new();
    let (mut max_ice, mut max_year) = (0i64, 0u64);
    for yr in 1..=years {
        g.planet_only(&mut l, (yr - 1) * YEAR, yr * YEAR)?;
        let land = g.land_assembly(yr * YEAR);
        let ice = l.amount(Pool::Ice, Species::Water);
        if ice > max_ice {
            max_ice = ice;
            max_year = yr
        }
        if !above && land >= 0.6 {
            assembly = Some(yr)
        } else if above && land < 0.6 {
            if let Some(t) = assembly.take() {
                crossing_pairs.push((t, yr))
            }
        }
        above = land >= 0.6;
        samples.push(AnnualSample {
            model_year: yr,
            geological_year: g.geological_years,
            orbital_year: g.orbital_years,
            ice_umol: ice,
            obliquity_rad: g.orbital_obliquity_rad(),
            mean_temperature_k: g.temperature_k(),
            connected_land_fraction: land,
        });
    }
    let elev = g.elevation_field(end);
    let eta = g.sea_level_m(end);
    let mut area = 0i64;
    let mut young = 0i64;
    for i in 0..CELLS {
        if !g.surface.crust.continental[i] {
            let w = mesh().weight[i];
            area += w;
            if g.crust_age_kyr()[i] < 200000 {
                young += w
            }
        }
    }
    let totals = l.totals();
    let drift = std::array::from_fn(|i| totals[i] - initial[i]);
    Ok(DeepProof {
        seed: g.seed,
        model_years: years,
        model_ticks: end,
        geologic_years: g.geological_years,
        orbital_years: g.orbital_years,
        wall_seconds: started.elapsed().as_secs_f64(),
        initial_assemblage,
        crossing_pairs,
        samples,
        max_ice_model_year: max_year,
        max_ice_umol: max_ice,
        initial_totals: initial,
        final_totals: totals,
        atomic_drift: drift,
        final_elevations_m: elev,
        young_oceanic_area_fraction: (area > 0).then(|| young as f64 / area as f64),
        mouth_area_length_m: g.hack_samples(end),
        final_sea_level_m: eta,
        grid_cells: CELLS,
        climate_bands: BANDS,
    })
}
