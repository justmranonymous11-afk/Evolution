use crate::mesh::{mesh, CELLS};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
/// h = base_um + residual_umol/wetted_umol_per_um. Area is quantized once.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SeaSolution {
    pub base_um: i64,
    pub residual_umol: i64,
    pub wetted_umol_per_um: i64,
}
impl SeaSolution {
    pub fn metres(&self) -> f64 {
        (self.base_um as f64 + self.residual_umol as f64 / self.wetted_umol_per_um.max(1) as f64)
            * 1e-6
    }
}
#[derive(Clone, Copy)]
pub struct WaterLedger {
    pub ocean_umol: i64,
}
pub struct Hypsometry<'a> {
    pub bed_um: &'a [i32],
    pub umol_per_um: &'a [i64],
}
pub fn solve_sea_level(
    water: &WaterLedger,
    hypsometry: &Hypsometry<'_>,
) -> Result<SeaSolution, &'static str> {
    let h = hypsometry;
    let v = water.ocean_umol;
    if v < 0
        || h.bed_um.is_empty()
        || h.bed_um.len() != h.umol_per_um.len()
        || h.umol_per_um.iter().any(|&a| a <= 0)
    {
        return Err("invalid hypsometry");
    }
    let mut lo = i64::from(*h.bed_um.iter().min().unwrap());
    // Flooding all terrain then adding v/total_area is a guaranteed upper bound.
    let total: i128 = h.umol_per_um.iter().map(|&a| i128::from(a)).sum();
    let mut hi =
        i64::try_from(i128::from(*h.bed_um.iter().max().unwrap()) + i128::from(v) / total + 1)
            .map_err(|_| "height overflow")?;
    let volume = |level: i64| {
        h.bed_um
            .iter()
            .zip(h.umol_per_um)
            .map(|(&z, &a)| (i128::from(level) - i128::from(z)).max(0) * i128::from(a))
            .sum::<i128>()
    };
    while i128::from(hi) - i128::from(lo) > 1 {
        let m = (i128::from(lo) + (i128::from(hi) - i128::from(lo)) / 2) as i64;
        if volume(m) <= i128::from(v) {
            lo = m
        } else {
            hi = m
        }
    }
    let area: i128 = h
        .bed_um
        .iter()
        .zip(h.umol_per_um)
        .filter(|(z, _)| i64::from(**z) <= lo)
        .map(|(_, &a)| i128::from(a))
        .sum();
    Ok(SeaSolution {
        base_um: lo,
        residual_umol: (i128::from(v) - volume(lo)) as i64,
        wetted_umol_per_um: i64::try_from(area).map_err(|_| "area overflow")?,
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Drainage {
    pub parent: Vec<u16>,
    pub order: Vec<u16>,
}
impl Drainage {
    /// Seed all connected ocean cells. Closed dry basins use the deepest cell as
    /// the terminal lake. Insertion order is a deterministic flat tie-breaker.
    pub fn route(bed: &[i32], sea_um: i64) -> Self {
        let mesh = mesh();
        let mut parent = vec![u16::MAX; CELLS];
        let mut order = Vec::with_capacity(CELLS);
        let mut heap = BinaryHeap::new();
        for (i, &h) in bed.iter().enumerate() {
            if i64::from(h) <= sea_um {
                parent[i] = i as u16;
                heap.push(Reverse((h, i)))
            }
        }
        if heap.is_empty() {
            let (i, &h) = bed
                .iter()
                .enumerate()
                .min_by_key(|&(i, h)| (*h, i))
                .unwrap();
            parent[i] = i as u16;
            heap.push(Reverse((h, i)))
        }
        while let Some(Reverse((h, i))) = heap.pop() {
            order.push(i as u16);
            for &j in &mesh.neighbors[i] {
                if parent[j] == u16::MAX {
                    parent[j] = i as u16;
                    heap.push(Reverse((bed[j].max(h), j)))
                }
            }
        }
        Self { parent, order }
    }
    pub fn accumulate(&self, source: &[i64]) -> Result<Vec<i64>, &'static str> {
        if source.len() != self.parent.len() || source.iter().any(|&q| q < 0) {
            return Err("invalid runoff source");
        }
        let mut q = source.to_vec();
        for &ix in self.order.iter().rev() {
            let i = usize::from(ix);
            let j = usize::from(self.parent[i]);
            if i != j {
                q[j] = q[j].checked_add(q[i]).ok_or("runoff overflow")?
            }
        }
        Ok(q)
    }
}
pub fn saturation_pa(t: f64) -> f64 {
    611.2 * libm::exp(2.5e6 / 461.5 * (1. / 273.15 - 1. / t))
}
pub fn albedo(t: f64) -> f64 {
    0.28 + 0.34 / (1. + libm::exp((t - 267.) / 2.))
}
pub fn radiation(solar: f64, t: f64, emissivity: f64) -> f64 {
    solar * (1. - albedo(t)) - emissivity * 5.670374419e-8 * t * t * t * t
}
pub fn rain_weight(slope: f64) -> f64 {
    libm::exp((4. * slope).clamp(-3., 3.))
}
/// Prefix moments of the hypsometric curve. Inverting one affine interval is
/// exactly equivalent to volume bisection, including surfaces crossing a shelf.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VolumeCurve {
    bed: Vec<i32>,
    weights: Vec<i64>,
    moment: Vec<i128>,
    breakpoints: Vec<i128>,
}
impl VolumeCurve {
    pub fn new(z: &[i32], a: &[i64]) -> Self {
        let mut entries: Vec<_> = z.iter().copied().zip(a.iter().copied()).collect();
        entries.sort_unstable_by_key(|e| e.0);
        let mut c = Self {
            bed: vec![],
            weights: vec![],
            moment: vec![],
            breakpoints: vec![],
        };
        let (mut sum, mut moment) = (0i64, 0i128);
        for (h, w) in entries {
            sum += w;
            moment += i128::from(h) * i128::from(w);
            c.bed.push(h);
            c.weights.push(sum);
            c.moment.push(moment);
            c.breakpoints.push(i128::from(h) * i128::from(sum) - moment)
        }
        c
    }
    pub fn solve_sea_level(&self, w: WaterLedger) -> Result<SeaSolution, &'static str> {
        if w.ocean_umol < 0 {
            return Err("negative volume");
        }
        let v = i128::from(w.ocean_umol);
        let k = self.breakpoints.partition_point(|x| *x <= v) - 1;
        let a = i128::from(self.weights[k]);
        let q = v + self.moment[k];
        Ok(SeaSolution {
            base_um: i64::try_from(q.div_euclid(a)).map_err(|_| "height overflow")?,
            residual_umol: q.rem_euclid(a) as i64,
            wetted_umol_per_um: a as i64,
        })
    }
}

use crate::mesh::{add, cross, dot, scale, sub, unit, RADIUS, V};
use std::sync::OnceLock;

/// Precomputed dual-Voronoi metric and planetary wind stencil for the 2,562-cell sphere.
pub struct MeshGeom {
    pub area_m2: Vec<f64>,
    pub east: Vec<V>,
    pub north: Vec<V>,
    pub base_wind_uv: Vec<[f64; 2]>,
    pub l2_trig: Vec<[f64; 4]>,
    pub roughness: Vec<f64>,
    pub west_nbr: Vec<u16>,
    pub west_dist_m: Vec<f64>,
    pub nbr_len: Vec<u8>,
    pub nbr_idx: Vec<[u16; 6]>,
    pub nbr_dist_m: Vec<[f64; 6]>,
    pub nbr_lap_w: Vec<[f64; 6]>,
    pub nbr_dir_en: Vec<[[f64; 2]; 6]>,
    pub adv_q16: Vec<[i64; 6]>,
}

pub fn mesh_geom() -> &'static MeshGeom {
    static G: OnceLock<MeshGeom> = OnceLock::new();
    G.get_or_init(build_mesh_geom)
}

/// Planetary wind belt velocity [u_east, v_north] in m/s at unit sphere position p.
/// Easterly trades for |lat| < 30 deg (|z| < 0.5), mid-latitude westerlies for |lat| >= 30 deg.
pub fn planetary_wind_uv(p: V) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    let az = libm::fabs(p[2]).min(1.0);
    let sign_lat = if p[2] > 1e-12 {
        1.0
    } else if p[2] < -1e-12 {
        -1.0
    } else {
        0.0
    };
    if az < 0.5 {
        let u = -8.5 * libm::cos(pi * 0.5 * (az / 0.5));
        let v = -2.2 * sign_lat * libm::sin(pi * (az / 0.5));
        [u, v]
    } else {
        let frac = ((az - 0.5) / 0.5).clamp(0.0, 1.0);
        let u = 10.5 * libm::sin(pi * frac);
        let v = 1.4 * sign_lat * libm::sin(pi * frac);
        [u, v]
    }
}

fn build_mesh_geom() -> MeshGeom {
    let m = mesh();
    let mut area_m2 = Vec::with_capacity(CELLS);
    let mut east = Vec::with_capacity(CELLS);
    let mut north = Vec::with_capacity(CELLS);
    let mut base_wind_uv = Vec::with_capacity(CELLS);
    let mut l2_trig = Vec::with_capacity(CELLS);
    let mut roughness = Vec::with_capacity(CELLS);
    let mut west_nbr = Vec::with_capacity(CELLS);
    let mut west_dist_m = Vec::with_capacity(CELLS);
    let mut nbr_len = Vec::with_capacity(CELLS);
    let mut nbr_idx = Vec::with_capacity(CELLS);
    let mut nbr_dist_m = Vec::with_capacity(CELLS);
    let mut nbr_lap_w = Vec::with_capacity(CELLS);
    let mut nbr_dir_en = Vec::with_capacity(CELLS);
    let mut adv_q16 = Vec::with_capacity(CELLS);

    for i in 0..CELLS {
        let p = m.pos[i];
        area_m2.push(m.weight[i] as f64 / 55_508.0);
        let horiz2 = p[0] * p[0] + p[1] * p[1];
        let e = if horiz2 > 1e-12 {
            unit([-p[1], p[0], 0.0])
        } else {
            [1.0, 0.0, 0.0]
        };
        let n = unit(cross(p, e));
        east.push(e);
        north.push(n);
        base_wind_uv.push(planetary_wind_uv(p));
        let lon = libm::atan2(p[1], p[0]);
        let lat = libm::asin(p[2].clamp(-1.0, 1.0));
        l2_trig.push([
            libm::sin(3.0 * lon),
            libm::cos(3.0 * lon),
            libm::sin(2.0 * lat),
            libm::cos(2.0 * lat),
        ]);
        roughness.push(
            0.75 * libm::sin(5.0 * p[0] + 3.0 * p[2]) * libm::cos(6.0 * p[1] - p[2])
                + 0.35 * libm::cos(9.0 * p[0] - 4.0 * p[1] + 2.0 * p[2]),
        );
        let east_raw = cross([0.0, 0.0, 1.0], p);
        let wj = *m.neighbors[i]
            .iter()
            .min_by(|&&a, &&b| {
                dot(sub(m.pos[a], p), east_raw).total_cmp(&dot(sub(m.pos[b], p), east_raw))
            })
            .unwrap();
        let wdiff = sub(p, m.pos[wj]);
        let wdist = RADIUS * libm::sqrt(dot(wdiff, wdiff).max(1e-18));
        west_nbr.push(wj as u16);
        west_dist_m.push(wdist);
    }

    for i in 0..CELLS {
        let p = m.pos[i];
        let e = east[i];
        let n = north[i];
        let w_uv = base_wind_uv[i];
        let w_3d = add(scale(e, w_uv[0]), scale(n, w_uv[1]));
        let w_speed = libm::sqrt(dot(w_3d, w_3d));

        let mut idxs = [u16::MAX; 6];
        let mut dists = [1.0; 6];
        let mut laps = [0.0; 6];
        let mut dirs = [[0.0; 2]; 6];
        let mut raw_adv = [0.0; 6];

        let deg = m.neighbors[i].len();
        for (slot, &j) in m.neighbors[i].iter().enumerate() {
            let q = m.pos[j];
            let diff = sub(q, p);
            let chord = libm::sqrt(dot(diff, diff));
            let d_m = RADIUS * 2.0 * libm::asin((chord * 0.5).clamp(0.0, 1.0));
            let dir_tan = unit(sub(diff, scale(p, dot(diff, p))));
            let de = dot(dir_tan, e);
            let dn = dot(dir_tan, n);

            // Find the two opposite triangle vertices sharing edge (i, j) to measure dual Voronoi edge length.
            let mut opp = [usize::MAX; 2];
            let mut found = 0usize;
            for &k in &m.neighbors[i] {
                if k != j && m.neighbors[j].contains(&k) {
                    if found < 2 {
                        opp[found] = k;
                    }
                    found += 1;
                }
            }
            let dual_len_m = if found >= 2 {
                let c1 = unit(add(add(p, q), m.pos[opp[0]]));
                let c2 = unit(add(add(p, q), m.pos[opp[1]]));
                RADIUS * libm::acos(dot(c1, c2).clamp(-1.0, 1.0))
            } else {
                d_m / libm::sqrt(3.0)
            };

            idxs[slot] = j as u16;
            dists[slot] = d_m.max(1e-6);
            laps[slot] = dual_len_m / (dists[slot] * area_m2[i]);
            dirs[slot] = [de, dn];

            let proj = dot(w_3d, dir_tan);
            if proj > 0.0 {
                raw_adv[slot] = proj / dists[slot];
            }
        }

        // Normalize advection weights so up to ~0.48 of cell vapor moves per substep.
        let sum_raw: f64 = raw_adv[..deg].iter().sum();
        let mut q16 = [0i64; 6];
        if sum_raw > 0.0 && w_speed > 0.0 {
            let total_frac = (0.45 * (w_speed / 10.5).clamp(0.05, 1.0)).min(0.48);
            for slot in 0..deg {
                q16[slot] = libm::floor(raw_adv[slot] / sum_raw * total_frac * 65536.0) as i64;
            }
        }

        nbr_len.push(deg as u8);
        nbr_idx.push(idxs);
        nbr_dist_m.push(dists);
        nbr_lap_w.push(laps);
        nbr_dir_en.push(dirs);
        adv_q16.push(q16);
    }

    MeshGeom {
        area_m2,
        east,
        north,
        base_wind_uv,
        l2_trig,
        roughness,
        west_nbr,
        west_dist_m,
        nbr_len,
        nbr_idx,
        nbr_dist_m,
        nbr_lap_w,
        nbr_dir_en,
        adv_q16,
    }
}

/// Reusable scratch buffers for zero-allocation daily 2D moisture advection & condensation.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MoistureWorkspace {
    #[serde(skip)]
    pub flux_in: Vec<i64>,
    #[serde(skip)]
    pub flux_out: Vec<i64>,
    #[serde(skip)]
    pub uphill: Vec<f64>,
    #[serde(skip)]
    pub raw_cap: Vec<f64>,
    #[serde(skip)]
    pub q_sat: Vec<f64>,
    #[serde(skip)]
    pub base_frac: Vec<f64>,
    #[serde(skip)]
    pub desired_evap: Vec<i64>,
}

/// Precomputes daily terrain slope, lifted saturation capacity, and orographic condensation
/// factor once per simulated day so all 6 advection substeps (and ocean evaporation) run
/// without redundant `saturation_pa` / `libm::exp` evaluations.
pub fn prepare_moisture_day(
    bed_um: &[i32],
    cell_temp_k: &[f64],
    ws: &mut MoistureWorkspace,
) {
    let g = mesh_geom();
    let m = mesh();
    if ws.flux_in.len() != CELLS {
        ws.flux_in.resize(CELLS, 0);
        ws.flux_out.resize(CELLS, 0);
        ws.uphill.resize(CELLS, 0.0);
    }
    if ws.q_sat.len() != CELLS {
        ws.raw_cap.resize(CELLS, 0.0);
        ws.q_sat.resize(CELLS, 1.0);
        ws.base_frac.resize(CELLS, 0.045);
    }
    if ws.desired_evap.len() != CELLS {
        ws.desired_evap.resize(CELLS, 0);
    }

    // Precompute terrain slope experienced along the wind vector (windward > 0, leeward < 0),
    // lifted saturation capacity `q_sat`, and daily orographic condensation factor `base_frac`.
    for i in 0..CELLS {
        let z_i = f64::from(bed_um[i]).max(0.0) * 1e-6;
        let w = g.base_wind_uv[i];
        let deg = usize::from(g.nbr_len[i]);
        let mut slope_num = 0.0;
        let mut slope_den = 0.0;
        for slot in 0..deg {
            let j = usize::from(g.nbr_idx[i][slot]);
            let d = g.nbr_dir_en[i][slot];
            // Upwind neighbor k lies opposite to w (dot(dir_ij, w) < 0).
            let align = -(w[0] * d[0] + w[1] * d[1]);
            if align > 0.0 {
                let z_k = f64::from(bed_um[j]).max(0.0) * 1e-6;
                let s = (z_i - z_k) / g.nbr_dist_m[i][slot];
                slope_num += align * s;
                slope_den += align;
            }
        }
        let slope = if slope_den > 1e-9 {
            slope_num / slope_den
        } else {
            0.0
        };
        ws.uphill[i] = slope;

        let t_lift = (cell_temp_k[i] - 0.0065 * z_i).clamp(180.0, 380.0);
        let raw_cap = saturation_pa(t_lift) / 2000.0 * m.weight[i] as f64 * 260.0;
        ws.raw_cap[i] = raw_cap;
        ws.q_sat[i] = raw_cap.max(1.0);

        let oro_factor = if slope >= 0.0 {
            (1.0 + 4.5 * slope).min(6.0)
        } else {
            // Leeward descent warms air adiabatically and suppresses condensation.
            libm::exp((4.0 * slope).clamp(-3.5, 0.0))
        };
        ws.base_frac[i] = (0.045 * oro_factor).clamp(0.004, 0.65);
    }
}

/// Runs the 6 daily spherical moisture advection & condensation substeps using fields
/// already prepared by `prepare_moisture_day`.
pub fn advect_moisture_day_prepared(
    vapor: &mut [i64],
    precip_out: &mut [i64],
    rh_out: &mut [f64],
    ws: &mut MoistureWorkspace,
) {
    let g = mesh_geom();
    precip_out.fill(0);

    const SUBSTEPS: usize = 6;
    for _ in 0..SUBSTEPS {
        ws.flux_in.fill(0);
        ws.flux_out.fill(0);
        for i in 0..CELLS {
            let v = vapor[i];
            if v <= 0 {
                continue;
            }
            let deg = usize::from(g.nbr_len[i]);
            let q16 = g.adv_q16[i];
            let mut sent = 0i64;
            for slot in 0..deg {
                let w = q16[slot];
                if w > 0 {
                    let f = ((i128::from(v) * i128::from(w)) >> 16) as i64;
                    if f > 0 {
                        let dst = usize::from(g.nbr_idx[i][slot]);
                        ws.flux_in[dst] += f;
                        sent += f;
                    }
                }
            }
            ws.flux_out[i] = sent;
        }

        for i in 0..CELLS {
            vapor[i] = vapor[i] - ws.flux_out[i] + ws.flux_in[i];
            let v = vapor[i];
            if v <= 0 {
                rh_out[i] = 0.0;
                continue;
            }
            let q_sat = ws.q_sat[i];
            let rh = (v as f64 / q_sat).clamp(0.0, 2.5);
            rh_out[i] = rh.min(1.0);

            let slope = ws.uphill[i];
            let base_frac = ws.base_frac[i];
            let supersat_frac = if rh > 0.85 && slope >= -0.02 {
                ((rh - 0.85) * 0.45).min(0.75)
            } else {
                0.0
            };
            let cond_frac = (base_frac + supersat_frac).min(0.85);
            let cond = ((v as f64 * cond_frac) as i64).clamp(0, v);
            vapor[i] -= cond;
            precip_out[i] += cond;
        }
    }
}

/// Conserved 2D spherical moisture advection with adiabatic uplift condensation and leeward rain shadow.
/// Preserves exact integer sum: sum(vapor_after) + sum(precip_out) == sum(vapor_before).
pub fn advect_moisture_day(
    vapor: &mut [i64],
    bed_um: &[i32],
    cell_temp_k: &[f64],
    precip_out: &mut [i64],
    rh_out: &mut [f64],
    ws: &mut MoistureWorkspace,
) {
    prepare_moisture_day(bed_um, cell_temp_k, ws);
    advect_moisture_day_prepared(vapor, precip_out, rh_out, ws);
}

/// Steady Stommel (1948) wind-driven ocean gyre streamfunction & geostrophic velocity solver.
/// Solves r * Lap(psi) + beta * d(psi)/dx = curl_z(tau) on wet cells with psi = 0 on land,
/// naturally producing western boundary intensification along continental east coasts.
pub fn solve_stommel_gyres(bed_um: &[i32], sea_um: i64, continental: &[bool]) -> Vec<[f64; 2]> {
    let g = mesh_geom();
    let m = mesh();
    let mut wet = [false; CELLS];
    for i in 0..CELLS {
        wet[i] = !continental[i] && i64::from(bed_um[i]) <= sea_um;
    }

    // Wind stress tau_x proportional to |u|*u.
    let mut tau_x = [0.0; CELLS];
    for i in 0..CELLS {
        let [u, v] = g.base_wind_uv[i];
        let speed = libm::sqrt(u * u + v * v);
        tau_x[i] = u * speed;
    }

    // Curl_z(tau) = -d(tau_x)/d(north).
    let mut curl = [0.0; CELLS];
    for i in 0..CELLS {
        if !wet[i] {
            continue;
        }
        let deg = usize::from(g.nbr_len[i]);
        let mut num = 0.0;
        let mut den = 0.0;
        for slot in 0..deg {
            let j = usize::from(g.nbr_idx[i][slot]);
            let dn = g.nbr_dir_en[i][slot][1];
            let dist = g.nbr_dist_m[i][slot];
            num += (tau_x[j] - tau_x[i]) * dn / dist;
            den += dn * dn;
        }
        let d_tau_dn = if den > 1e-9 { num / den } else { 0.0 };
        curl[i] = -d_tau_dn;
    }

    // Solve r * Lap(psi) + beta * d(psi)/dx_east = curl with east-upwinded beta term.
    let mut psi = [0.0; CELLS];
    let r_drag = 0.08;
    let beta_scale = 0.025;
    for _ in 0..64 {
        for i in 0..CELLS {
            if !wet[i] {
                psi[i] = 0.0;
                continue;
            }
            let p = m.pos[i];
            let cos_lat = libm::sqrt((1.0 - p[2] * p[2]).max(0.0));
            let beta = beta_scale * cos_lat;
            let deg = usize::from(g.nbr_len[i]);
            let mut sum_w = 0.0;
            let mut rhs = -curl[i];
            for slot in 0..deg {
                let j = usize::from(g.nbr_idx[i][slot]);
                let lap_w = g.nbr_lap_w[i][slot];
                let w_lap = r_drag * lap_w;
                let de = g.nbr_dir_en[i][slot][0];
                let w_beta = if de > 0.0 {
                    beta * de / g.nbr_dist_m[i][slot]
                } else {
                    0.0
                };
                let coeff = w_lap + w_beta;
                sum_w += coeff;
                if wet[j] {
                    rhs += coeff * psi[j];
                }
            }
            if sum_w > 1e-12 {
                psi[i] = 0.8 * (rhs / sum_w) + 0.2 * psi[i];
            }
        }
    }

    // Geostrophic current: u_east = -d(psi)/d(north), v_north = +d(psi)/d(east).
    let mut uv = vec![[0.0; 2]; CELLS];
    let mut max_spd = 0.0f64;
    for i in 0..CELLS {
        if !wet[i] {
            continue;
        }
        let deg = usize::from(g.nbr_len[i]);
        let mut grad_e = 0.0;
        let mut grad_n = 0.0;
        let mut den_e = 0.0;
        let mut den_n = 0.0;
        for slot in 0..deg {
            let j = usize::from(g.nbr_idx[i][slot]);
            let [de, dn] = g.nbr_dir_en[i][slot];
            let dist = g.nbr_dist_m[i][slot];
            let pj = if wet[j] { psi[j] } else { 0.0 };
            let dp = (pj - psi[i]) / dist;
            grad_e += dp * de;
            grad_n += dp * dn;
            den_e += de * de;
            den_n += dn * dn;
        }
        let dpsi_de = if den_e > 1e-9 { grad_e / den_e } else { 0.0 };
        let dpsi_dn = if den_n > 1e-9 { grad_n / den_n } else { 0.0 };
        let u = -dpsi_dn;
        let v = dpsi_de;
        let spd = libm::sqrt(u * u + v * v);
        if spd > max_spd {
            max_spd = spd;
        }
        uv[i] = [u, v];
    }
    // Scale peak ocean current to SimilarityFrame.ocean_speed_ms (~0.10-0.18 m/s western boundary peak).
    if max_spd > 1e-12 {
        let scale_ms = 0.16 / max_spd;
        for c in &mut uv {
            c[0] *= scale_ms;
            c[1] *= scale_ms;
        }
    }
    uv
}

