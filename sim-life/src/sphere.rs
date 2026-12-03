//! Deterministic 2,562-cell level-4 icosphere dual topology (identical vertex ordering
//! and adjacency to `sim-geo/src/mesh.rs`) plus local tangent frames and default
//! multi-biome fallback environment generation when `sim-life` runs standalone.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const CELLS: usize = 2562;
pub const PLANET_RADIUS_M: f64 = 80.0;

/// Per-cell physical environment snapshot passed from `sim-world` / `sim-geo` into `sim-life`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvCell {
    pub elevation_m: f64,
    pub sea_level_m: f64,
    pub temperature_k: f64,
    pub vent_temp_k: f64,
    pub par: f64,
    pub uv_transmittance: f64,
    pub current_uv: [f64; 2],
    pub rain_umol_day: i64,
    pub runoff_umol_day: i64,
    pub is_vent: bool,
    pub local_np_norm: f64,
    /// Seawater carbonate (aragonite) saturation state `Omega`; `< 1.5` imposes hypercapnic
    /// acidosis ATP/calcification stress (pure thermodynamic maintenance cost, zero mortality shortcut).
    #[serde(default = "default_omega")]
    pub ocean_omega: f64,
    /// Local dynamic water viscosity (Pa*s) fed into the XPBD fluid solver (`StepEnv.water.mu`).
    #[serde(default = "default_viscosity")]
    pub water_viscosity_pas: f64,
    /// Local dissolved ocean cell inventories (micro-mols) for spatial ocean chemistry coupling.
    #[serde(default = "default_local_o2")]
    pub local_o2_umol: i64,
    #[serde(default = "default_local_co2")]
    pub local_co2_umol: i64,
    #[serde(default = "default_local_h2s")]
    pub local_h2s_umol: i64,
    #[serde(default = "default_local_np")]
    pub local_np_umol: i64,
    /// Normalized local O2 and H2S concentrations relative to global ocean mean.
    #[serde(default = "default_unit_f64")]
    pub local_o2_norm: f64,
    #[serde(default = "default_unit_f64")]
    pub local_h2s_norm: f64,
}

/// Modern-ocean surface carbonate saturation default (`Omega ~ 3`).
pub fn default_omega() -> f64 {
    3.0
}

/// Seawater dynamic viscosity default (Pa*s).
pub fn default_viscosity() -> f64 {
    1.0e-3
}

pub fn default_local_o2() -> i64 {
    1_000_000
}

pub fn default_local_co2() -> i64 {
    10_000_000
}

pub fn default_local_h2s() -> i64 {
    1_000_000
}

pub fn default_local_np() -> i64 {
    10_000_000
}

pub fn default_unit_f64() -> f64 {
    1.0
}

impl Default for EnvCell {
    fn default() -> Self {
        Self {
            elevation_m: -4.0,
            sea_level_m: 0.0,
            temperature_k: 291.0,
            vent_temp_k: 291.0,
            par: 1.0,
            uv_transmittance: 0.2,
            current_uv: [0.02, 0.0],
            rain_umol_day: 0,
            runoff_umol_day: 0,
            is_vent: false,
            local_np_norm: 1.0,
            ocean_omega: default_omega(),
            water_viscosity_pas: default_viscosity(),
            local_o2_umol: default_local_o2(),
            local_co2_umol: default_local_co2(),
            local_h2s_umol: default_local_h2s(),
            local_np_umol: default_local_np(),
            local_o2_norm: 1.0,
            local_h2s_norm: 1.0,
        }
    }
}

pub struct SphereGrid {
    pub pos: Vec<[f64; 3]>,
    pub neighbors: Vec<Vec<usize>>,
    /// Tangent east and north unit vectors at each cell.
    pub east: Vec<[f64; 3]>,
    pub north: Vec<[f64; 3]>,
    /// Geographic tangent basis matching `sim-geo::hydrology` (`horiz2 > 1e-12` vs `[1, 0, 0]`).
    pub geo_east: Vec<[f64; 3]>,
    pub geo_north: Vec<[f64; 3]>,
    /// Precomputed Levi-Civita parallel transport 2x2 matrices `[r00, r01, r10, r11]` mapping a
    /// neighbor `nb`'s geographic `(u_e, u_n)` velocity vector into cell `c`'s geographic basis.
    pub geo_nbr_pt: Vec<Vec<[f64; 4]>>,
    /// Precomputed 2D least-squares tangent-plane gradient weights `(neighbor, w_east, w_north)`
    /// in units per meter of local cell coordinates (continuous across the `1.5 m` cell boundary).
    pub grad_w: Vec<[(usize, f64, f64); 6]>,
    pub grad_len: Vec<u8>,
    /// Precomputed default bathymetry/vent flags for standalone tests without `sim-geo`.
    pub default_elev_m: Vec<f64>,
    pub default_vent: Vec<bool>,
    pub default_par_factor: Vec<f64>,
    pub default_temp_offset: Vec<f64>,
    pub default_current: Vec<[f64; 2]>,
    pub default_np_norm: Vec<f64>,
    pub default_shelf_cells: Vec<usize>,
    pub default_vent_cells: Vec<usize>,
}

#[inline]
fn transport_geo_vec(p_from: [f64; 3], p_to: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let denom = 1.0 + dot3(p_from, p_to);
    if denom <= 1e-12 {
        return v;
    }
    let k = dot3(v, p_to) / denom;
    [
        v[0] - k * (p_from[0] + p_to[0]),
        v[1] - k * (p_from[1] + p_to[1]),
        v[2] - k * (p_from[2] + p_to[2]),
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = libm::sqrt(dot3(a, a));
    if n < 1e-15 {
        [0.0, 0.0, 1.0]
    } else {
        [a[0] / n, a[1] / n, a[2] / n]
    }
}

pub fn sphere() -> &'static SphereGrid {
    static S: OnceLock<SphereGrid> = OnceLock::new();
    S.get_or_init(build_sphere)
}

fn build_sphere() -> SphereGrid {
    let g = (1.0 + libm::sqrt(5.0)) / 2.0;
    let mut pos: Vec<[f64; 3]> = [
        [-1.0, g, 0.0],
        [1.0, g, 0.0],
        [-1.0, -g, 0.0],
        [1.0, -g, 0.0],
        [0.0, -1.0, g],
        [0.0, 1.0, g],
        [0.0, -1.0, -g],
        [0.0, 1.0, -g],
        [g, 0.0, -1.0],
        [g, 0.0, 1.0],
        [-g, 0.0, -1.0],
        [-g, 0.0, 1.0],
    ]
    .into_iter()
    .map(unit3)
    .collect();
    let mut faces = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..4 {
        let mut cache = BTreeMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let mut mid = |i: usize, j: usize| {
                *cache.entry((i.min(j), i.max(j))).or_insert_with(|| {
                    let ix = pos.len();
                    pos.push(unit3(add3(pos[i], pos[j])));
                    ix
                })
            };
            let ab = mid(a, b);
            let bc = mid(b, c);
            let ca = mid(c, a);
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }
    let mut neighbors = vec![Vec::new(); pos.len()];
    for [a, b, c] in faces {
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            neighbors[i].extend([j, k]);
        }
    }
    for n in &mut neighbors {
        n.sort_unstable();
        n.dedup();
    }

    let mut east = Vec::with_capacity(pos.len());
    let mut north = Vec::with_capacity(pos.len());
    let mut geo_east = Vec::with_capacity(pos.len());
    let mut geo_north = Vec::with_capacity(pos.len());
    let mut default_elev_m = Vec::with_capacity(pos.len());
    let mut default_vent = Vec::with_capacity(pos.len());
    let mut default_par_factor = Vec::with_capacity(pos.len());
    let mut default_temp_offset = Vec::with_capacity(pos.len());
    let mut default_current = Vec::with_capacity(pos.len());
    let mut default_np_norm = Vec::with_capacity(pos.len());
    let mut default_shelf_cells = Vec::new();
    let mut default_vent_cells = Vec::new();

    for (i, &p) in pos.iter().enumerate() {
        let up_ref = if p[2].abs() < 0.92 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let e = unit3(cross3(up_ref, p));
        let n = unit3(cross3(p, e));
        east.push(e);
        north.push(n);
        let horiz2 = p[0] * p[0] + p[1] * p[1];
        let ge = if horiz2 > 1e-12 {
            unit3([-p[1], p[0], 0.0])
        } else {
            [1.0, 0.0, 0.0]
        };
        let gn = unit3(cross3(p, ge));
        geo_east.push(ge);
        geo_north.push(gn);

        // Multi-biome topography: sunlit continental shelves (-6..-1 m), emergent islands (+1..+8 m),
        // deep abyssal basins (-16..-10 m), and mid-ocean hydrothermal rift ridges.
        let continent = 7.5 * libm::sin(2.2 * p[0] + 0.7 * p[1]) * libm::cos(1.8 * p[2] - 0.5 * p[0])
            + 3.5 * libm::cos(3.6 * p[1] - 2.4 * p[2]);
        let elev = (continent - 5.5).clamp(-18.0, 12.0);
        // Active rift zone runs near great-circle `p[0] + 0.4 * p[1] ~ 0` in deep ocean.
        let rift_dist = (p[0] + 0.4 * p[1]).abs();
        let is_vent = elev < -8.0 && rift_dist < 0.14 && (i % 3 == 0);
        let lat_cos = libm::sqrt((1.0 - p[2] * p[2]).max(0.0));
        // Surface PAR factor (3D vertical water-column attenuation is evaluated at organism `z`).
        let par_factor = 0.30 + 0.70 * lat_cos;
        let temp_offset = -14.0 * (p[2] * p[2] - 0.33);
        let u_curr = if p[2].abs() < 0.5 { -0.04 } else { 0.05 };
        let v_curr = 0.02 * p[0];
        let np_norm = if is_vent { 1.25 } else { 0.85 + 0.3 * (1.0 - lat_cos) };

        default_elev_m.push(elev);
        default_vent.push(is_vent);
        default_par_factor.push(par_factor);
        default_temp_offset.push(temp_offset);
        default_current.push([u_curr, v_curr]);
        default_np_norm.push(np_norm);
        if elev < -0.5 && elev > -7.5 && p[2].abs() < 0.75 {
            default_shelf_cells.push(i);
        }
        if is_vent {
            default_vent_cells.push(i);
        }
    }

    // Precompute exact 2D tangent-plane least-squares gradient operators `(dF/dx, dF/dy)` in
    // units per meter of local patch coordinates (`1.5 m` cell half-span == `0.039 rad` half-chord).
    const RAD_PER_M: f64 = 0.026;
    let mut grad_w = vec![[(0usize, 0.0f64, 0.0f64); 6]; pos.len()];
    let mut grad_len = vec![0u8; pos.len()];
    for i in 0..pos.len() {
        let p = pos[i];
        let e = east[i];
        let n = north[i];
        let mut m00 = 0.0;
        let mut m01 = 0.0;
        let mut m11 = 0.0;
        let mut proj = [(0usize, 0.0f64, 0.0f64); 6];
        let mut k = 0usize;
        for &nb in &neighbors[i] {
            if k >= 6 {
                break;
            }
            let d = [pos[nb][0] - p[0], pos[nb][1] - p[1], pos[nb][2] - p[2]];
            let de = dot3(d, e);
            let dn = dot3(d, n);
            m00 += de * de;
            m01 += de * dn;
            m11 += dn * dn;
            proj[k] = (nb, de, dn);
            k += 1;
        }
        let det = m00 * m11 - m01 * m01;
        if det > 1e-18 {
            let inv_det = RAD_PER_M / det;
            for j in 0..k {
                let (nb, de, dn) = proj[j];
                let we = (m11 * de - m01 * dn) * inv_det;
                let wn = (-m01 * de + m00 * dn) * inv_det;
                grad_w[i][j] = (nb, we, wn);
            }
        }
        grad_len[i] = k as u8;
    }

    let mut geo_nbr_pt = Vec::with_capacity(pos.len());
    for i in 0..pos.len() {
        let p_c = pos[i];
        let ec = geo_east[i];
        let nc = geo_north[i];
        let mut row = Vec::with_capacity(neighbors[i].len());
        for &nb in &neighbors[i] {
            let p_nb = pos[nb];
            let et = transport_geo_vec(p_nb, p_c, geo_east[nb]);
            let nt = transport_geo_vec(p_nb, p_c, geo_north[nb]);
            row.push([dot3(et, ec), dot3(nt, ec), dot3(et, nc), dot3(nt, nc)]);
        }
        geo_nbr_pt.push(row);
    }

    SphereGrid {
        pos,
        neighbors,
        east,
        north,
        geo_east,
        geo_north,
        geo_nbr_pt,
        grad_w,
        grad_len,
        default_elev_m,
        default_vent,
        default_par_factor,
        default_temp_offset,
        default_current,
        default_np_norm,
        default_shelf_cells,
        default_vent_cells,
    }
}

/// Fill a reusable 2,562-cell `EnvCell` buffer from global `(par, temperature_k)` using
/// precomputed sphere factors (zero transcendentals, zero heap allocation after first fill).
pub fn fill_default_env_cells(out: &mut Vec<EnvCell>, par: f64, temperature_k: f64) {
    let g = sphere();
    let par_c = par.max(0.0);
    if out.len() != CELLS {
        out.resize(CELLS, EnvCell::default());
    }
    for i in 0..CELLS {
        let elev = g.default_elev_m[i];
        let is_vent = g.default_vent[i];
        let local_temp = (temperature_k + g.default_temp_offset[i]).clamp(250.0, 340.0);
        let vent_temp = if is_vent {
            local_temp.max(292.0)
        } else {
            local_temp
        };
        out[i] = EnvCell {
            elevation_m: elev,
            sea_level_m: 0.0,
            temperature_k: local_temp,
            vent_temp_k: vent_temp,
            par: par_c * g.default_par_factor[i],
            uv_transmittance: 0.25,
            current_uv: g.default_current[i],
            rain_umol_day: if elev > 0.0 { 10_000_000 } else { 0 },
            runoff_umol_day: if elev > 0.0 { 5_000_000 } else { 0 },
            is_vent,
            local_np_norm: g.default_np_norm[i],
            ocean_omega: default_omega(),
            water_viscosity_pas: default_viscosity(),
            local_o2_umol: default_local_o2(),
            local_co2_umol: default_local_co2(),
            local_h2s_umol: default_local_h2s(),
            local_np_umol: default_local_np(),
            local_o2_norm: 1.0,
            local_h2s_norm: if is_vent { 2.0 } else { 0.2 },
        };
    }
}

/// Build a physically consistent 2,562-cell `EnvCell` slice from global `(par, temperature_k)`
/// when `Life::tick` is invoked standalone without explicit `sim-geo` per-cell data.
pub fn default_env_cells(par: f64, temperature_k: f64) -> Vec<EnvCell> {
    let mut out = Vec::with_capacity(CELLS);
    fill_default_env_cells(&mut out, par, temperature_k);
    out
}

/// Choose the neighbor cell of `cell` best aligned with tangent-plane direction `(dir_e, dir_n)`.
pub fn step_to_neighbor(cell: usize, dir_e: f64, dir_n: f64) -> usize {
    let g = sphere();
    let c = cell % CELLS;
    let p = g.pos[c];
    let e = g.east[c];
    let n = g.north[c];
    let want = [
        dir_e * e[0] + dir_n * n[0],
        dir_e * e[1] + dir_n * n[1],
        dir_e * e[2] + dir_n * n[2],
    ];
    let mut best_nb = c;
    let mut best_dot = 0.0f64;
    for &nb in &g.neighbors[c] {
        let q = g.pos[nb];
        let delta = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let proj = dot3(delta, want);
        if proj > best_dot {
            best_dot = proj;
            best_nb = nb;
        }
    }
    best_nb
}

/// Parallel-transport a 2D velocity vector expressed in `from_cell`'s geographic basis (`sim-geo::hydrology`)
/// along the geodesic chord into `to_cell`'s geographic basis.
pub fn parallel_transport_geo_uv(from_cell: usize, to_cell: usize, uv: [f64; 2]) -> [f64; 2] {
    let g = sphere();
    let c0 = from_cell % CELLS;
    let c1 = to_cell % CELLS;
    let e0 = g.geo_east[c0];
    let n0 = g.geo_north[c0];
    let v3 = [
        uv[0] * e0[0] + uv[1] * n0[0],
        uv[0] * e0[1] + uv[1] * n0[1],
        uv[0] * e0[2] + uv[1] * n0[2],
    ];
    let vt = transport_geo_vec(g.pos[c0], g.pos[c1], v3);
    [dot3(vt, g.geo_east[c1]), dot3(vt, g.geo_north[c1])]
}

/// Parallel-transport a 2D tangent-frame direction across the geodesic chord from `from_cell` to `to_cell`.
/// Returns `(theta0, theta1, d_angle, cos(d_angle), sin(d_angle))` mapping `(east, north)` of
/// `from_cell` continuously into `to_cell`.
pub fn transport_tangent_frame(from_cell: usize, to_cell: usize) -> (f64, f64, f64, f64, f64) {
    let g = sphere();
    let c0 = from_cell % CELLS;
    let c1 = to_cell % CELLS;
    let p0 = g.pos[c0];
    let p1 = g.pos[c1];
    let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let dn2 = dot3(d, d);
    if dn2 <= 1e-24 {
        return (0.0, 0.0, 0.0, 1.0, 0.0);
    }
    let inv_dn = 1.0 / libm::sqrt(dn2);
    let u = [d[0] * inv_dn, d[1] * inv_dn, d[2] * inv_dn];
    let theta0 = libm::atan2(dot3(u, g.north[c0]), dot3(u, g.east[c0]));
    let theta1 = libm::atan2(dot3(u, g.north[c1]), dot3(u, g.east[c1]));
    let d_angle = (theta1 - theta0 + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    (theta0, theta1, d_angle, libm::cos(d_angle), libm::sin(d_angle))
}
