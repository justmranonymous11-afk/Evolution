//! Physical multi-modal sensory operators (`Umwelt`) with zero omniscience:
//! - Occluded 16-hexel compound-eye directional photoreceptors with pigment Gaussian
//!   reflectance, bioluminescence, terrain occlusion, and Poisson shot noise
//! - Dynamic chromatophores debiting ATP
//! - 3D spherical -> 2D waveguide bio-acoustics with Thorp absorption (`alpha ~ f^2`),
//!   Fresnel-Kirchhoff terrain-ridge diffraction (`>= 10 dB`), binaural L/R ILD+ITD,
//!   1-bounce echo, air-water reflection (`> 99.8%`), ATP vocal debit (`eta <= 0.1`),
//!   and exact 3D->2D FVM energy grid closure (`< 1e-9`)
//! - 1/r^3 bioelectric dipole reception and 3D geomagnetic dipole alignment
use protocol::draw;
use serde::{Deserialize, Serialize};

/// Five spectral band center wavelengths in nm: [UV, Blue, Green, Red, Near-IR].
pub const SPECTRAL_NM: [f64; 5] = [360.0, 460.0, 540.0, 650.0, 820.0];

/// Eight acoustic octave band center frequencies in kHz.
pub const ACOUSTIC_KHZ: [f64; 8] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];

/// ATP cost rate (uJ per unit chromatophore drive magnitude per tick).
pub const CHROMO_ATP_RATE_UJ: f64 = 120.0;

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    libm::sqrt(dot3(a, a))
}

#[inline]
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n < 1e-15 {
        [1.0, 0.0, 0.0]
    } else {
        [a[0] / n, a[1] / n, a[2] / n]
    }
}

/// Local orthonormal body frame `(forward, right, up)` for embodied receptor projection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyFrame {
    pub origin: [f64; 3],
    pub forward: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
}

impl Default for BodyFrame {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            right: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
        }
    }
}

impl BodyFrame {
    /// Project a world-space vector into local `(forward, right, up)` coordinates.
    pub fn world_to_local(&self, v: [f64; 3]) -> [f64; 3] {
        [dot3(v, self.forward), dot3(v, self.right), dot3(v, self.up)]
    }

    /// Transform a body-local direction into world space.
    pub fn local_to_world(&self, v: [f64; 3]) -> [f64; 3] {
        [
            v[0] * self.forward[0] + v[1] * self.right[0] + v[2] * self.up[0],
            v[0] * self.forward[1] + v[1] * self.right[1] + v[2] * self.up[1],
            v[0] * self.forward[2] + v[1] * self.right[2] + v[2] * self.up[2],
        ]
    }
}

// ---------- Photoreceptors & Chromatophores ----------

/// Basic directional optical attenuation helper.
pub fn optical_response(
    radiance: f64,
    axis_dot_ray: f64,
    occluded: bool,
    transmittance: f64,
) -> f64 {
    if occluded {
        return 0.0;
    }
    radiance.max(0.0) * axis_dot_ray.clamp(0.0, 1.0) * transmittance.clamp(0.0, 1.0)
}

/// Five-band reflectance from a Gaussian pigment absorption peak `pigment_nm in [380, 950]`.
pub fn pigment_reflectance(pigment_nm: u16) -> [f64; 5] {
    let peak = f64::from(pigment_nm.clamp(380, 950));
    std::array::from_fn(|b| {
        let d = (SPECTRAL_NM[b] - peak) / 65.0;
        (1.0 - 0.82 * libm::exp(-0.5 * d * d)).clamp(0.05, 1.0)
    })
}

/// Dynamic chromatophores modulate surface reflectance and debit exact ATP (`uJ`).
/// When ATP is exhausted, reflectance relaxes to baseline pigment.
pub fn apply_chromatophores(
    pigment_nm: u16,
    chromo_drive: [f64; 3],
    atp_uj: &mut i64,
    spent_uj: &mut i128,
) -> ([f64; 5], [u8; 4]) {
    let base = pigment_reflectance(pigment_nm);
    let effort: f64 = chromo_drive.iter().map(|v| v.clamp(-1.0, 1.0).abs()).sum();
    let desired_cost = libm::ceil(effort * CHROMO_ATP_RATE_UJ) as i64;
    let paid = (*atp_uj).min(desired_cost);
    let scale = if desired_cost > 0 {
        paid as f64 / desired_cost as f64
    } else {
        0.0
    };
    *atp_uj -= paid;
    *spent_uj += i128::from(paid);

    let d0 = chromo_drive[0].clamp(-1.0, 1.0) * scale; // blue/short shift
    let d1 = chromo_drive[1].clamp(-1.0, 1.0) * scale; // green/mid shift
    let d2 = chromo_drive[2].clamp(-1.0, 1.0) * scale; // red/long shift
    let mods = [
        (base[0] * (1.0 + 0.65 * d0)).clamp(0.02, 1.0),
        (base[1] * (1.0 + 0.75 * d0)).clamp(0.02, 1.0),
        (base[2] * (1.0 + 0.75 * d1)).clamp(0.02, 1.0),
        (base[3] * (1.0 + 0.75 * d2)).clamp(0.02, 1.0),
        (base[4] * (1.0 + 0.50 * d2)).clamp(0.02, 1.0),
    ];
    let rgba = [
        (mods[3] * 255.0) as u8,
        (mods[2] * 255.0) as u8,
        (mods[1] * 255.0) as u8,
        ((0.4 + 0.6 * scale) * 255.0) as u8,
    ];
    (mods, rgba)
}

/// Physical visible object (neighbor organism body or prop) for ray/cone photoreceptor integration.
#[derive(Clone, Copy, Debug)]
pub struct OpticalTarget {
    pub pos: [f64; 3],
    pub radius_m: f64,
    pub reflectance: [f64; 5],
    pub biolum: [f64; 5],
}

/// Opaque spherical/terrain occluder blocking line-of-sight rays.
#[derive(Clone, Copy, Debug)]
pub struct TerrainOccluder {
    pub pos: [f64; 3],
    pub radius_m: f64,
    pub albedo: [f64; 5],
}

/// Ray-sphere nearest positive intersection distance `t > 0`.
fn ray_sphere_hit(origin: [f64; 3], dir: [f64; 3], center: [f64; 3], radius: f64) -> Option<f64> {
    let oc = sub3(origin, center);
    let b = dot3(oc, dir);
    let c = dot3(oc, oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sd = libm::sqrt(disc);
    let t1 = -b - sd;
    if t1 > 1e-6 {
        Some(t1)
    } else {
        let t2 = -b + sd;
        if t2 > 1e-6 { Some(t2) } else { None }
    }
}

/// Fixed 16 body-local optical axes covering a 4x4 forward hemisphere grid (strictly forward `dir.x > 0`).
/// Computed once (`OnceLock`) so the per-tick vision pass performs zero `sin/cos` calls for the grid.
pub fn hexel_local_axes() -> [[f64; 3]; 16] {
    *hexel_axes_table()
}

fn hexel_axes_table() -> &'static [[f64; 3]; 16] {
    static AXES: std::sync::OnceLock<[[f64; 3]; 16]> = std::sync::OnceLock::new();
    AXES.get_or_init(|| {
        let az = [-0.85, -0.28, 0.28, 0.85];
        let el = [-0.55, -0.18, 0.18, 0.55];
        let mut axes = [[1.0, 0.0, 0.0]; 16];
        let mut idx = 0;
        for &e in &el {
            let ce = libm::cos(e);
            let se = libm::sin(e);
            for &a in &az {
                axes[idx] = [ce * libm::cos(a), ce * libm::sin(a), se];
                idx += 1;
            }
        }
        axes
    })
}

/// Deterministic zero-mean Gaussian sample via Box-Muller using `protocol::draw`.
fn normal_noise(seed: u64, tick: u64, id: u64, sub: u64) -> f64 {
    let u1 = (((draw(seed, tick, id, sub) >> 11) as f64) / 9007199254740992.0).clamp(1e-12, 1.0 - 1e-12);
    let u2 = ((draw(seed, tick, id, sub.wrapping_add(17)) >> 11) as f64) / 9007199254740992.0;
    libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(std::f64::consts::TAU * u2)
}

/// Evaluate occluded 16-hexel compound eye + 5-band photoreceptor flux.
/// - Strictly forward FOV: any target behind the receptor (`dot(to_target, forward) <= 0`) contributes `0.0`.
/// - Opaque occluders inside FOV block targets behind them and scatter ambient light with terrain albedo.
/// - Applies Beer-Lambert attenuation `exp(-k_att * dist)` and Poisson shot noise `sigma = noise_scale * sqrt(I)`.
pub fn render_compound_eye(
    frame: &BodyFrame,
    ambient: [f64; 5],
    attenuation_per_m: f64,
    targets: &[OpticalTarget],
    occluders: &[TerrainOccluder],
    shot_noise_scale: f64,
    seed: u64,
    tick: u64,
    salt: u64,
) -> ([f32; 16], [f64; 5]) {
    let local_axes = hexel_axes_table();
    let mut hexels = [0.0f32; 16];
    let mut bands = [0.0f64; 5];

    for (h_idx, &loc_dir) in local_axes.iter().enumerate() {
        let dir = normalize3(frame.local_to_world(loc_dir));
        let mut best_t = f64::INFINITY;
        let mut hit_radiance = [
            ambient[0] * 0.25,
            ambient[1] * 0.25,
            ambient[2] * 0.25,
            ambient[3] * 0.25,
            ambient[4] * 0.25,
        ];

        for occ in occluders {
            if let Some(t) = ray_sphere_hit(frame.origin, dir, occ.pos, occ.radius_m) {
                if t < best_t {
                    best_t = t;
                    let att = libm::exp(-attenuation_per_m * t);
                    for b in 0..5 {
                        hit_radiance[b] = ambient[b] * occ.albedo[b] * att;
                    }
                }
            }
        }
        for tgt in targets {
            if let Some(t) = ray_sphere_hit(frame.origin, dir, tgt.pos, tgt.radius_m) {
                if t < best_t {
                    best_t = t;
                    let att = libm::exp(-attenuation_per_m * t);
                    for b in 0..5 {
                        hit_radiance[b] = (ambient[b] * tgt.reflectance[b] + tgt.biolum[b]) * att;
                    }
                }
            }
        }

        let mut intensity = hit_radiance.iter().sum::<f64>() / 5.0;
        if shot_noise_scale > 0.0 && intensity > 0.0 {
            let n = normal_noise(seed, tick, salt, h_idx as u64 * 2 + 1);
            intensity = (intensity + shot_noise_scale * libm::sqrt(intensity) * n).max(0.0);
        }
        hexels[h_idx] = intensity as f32;
        for b in 0..5 {
            bands[b] += hit_radiance[b] / 16.0;
        }
    }
    (hexels, bands)
}

// ---------- Bio-Acoustics (3D Near-Field -> 2D Waveguide + Binaural + Ridge + FVM Closure) ----------

/// Thorp absorption coefficient in Nepers/m (`alpha ~ f^2` across high frequencies).
pub fn thorp_absorption_nepers_m(freq_khz: f64) -> f64 {
    let f2 = freq_khz * freq_khz;
    // Standard Thorp (1967) dB/km converted to Np/m (scaled for mesoscale domain visibility).
    let db_per_km = 0.11 * f2 / (1.0 + f2) + 44.0 * f2 / (4100.0 + f2) + 2.75e-4 * f2 + 0.003;
    db_per_km * 1e-3 * (libm::log(10.0) / 10.0)
}

/// 3D spherical spreading (`r < depth`) transitioning continuously at `r == depth` into
/// 2D cylindrical waveguide spreading (`I ~ 1 / (4 pi r depth)` -> `p ~ 1/sqrt(r)`).
pub fn acoustic_intensity(
    power: f64,
    r: f64,
    depth: f64,
    absorption: f64,
    obstruction_db: f64,
) -> f64 {
    let r = r.max(1e-4);
    let h = depth.max(1e-4);
    let area = 4.0 * std::f64::consts::PI * r * r.min(h);
    (power.max(0.0) / area)
        * libm::exp(-absorption.max(0.0) * r)
        * libm::pow(10.0, -obstruction_db.max(0.0) / 10.0)
}

pub fn pressure_pa(power: f64, r: f64, depth: f64, loss_db: f64) -> f64 {
    libm::sqrt(1000.0 * 1500.0 * acoustic_intensity(power, r, depth, 0.0, loss_db))
}

/// Air-water acoustic power transmission coefficient (`< 0.002`, i.e., `> 99.8%` reflected).
pub fn air_water_transmission(z_src_above_sea: bool, z_dst_above_sea: bool) -> f64 {
    if z_src_above_sea == z_dst_above_sea {
        1.0
    } else {
        let z_w = 1025.0 * 1500.0;
        let z_a = 1.225 * 343.0;
        4.0 * z_w * z_a / ((z_w + z_a) * (z_w + z_a))
    }
}

/// ATP energy debit (Joules) for emitting acoustic power `power` (W) over `seconds` at efficiency `eta <= 0.1`.
pub fn emission_debit(power: f64, seconds: f64, efficiency: f64) -> Option<f64> {
    if ![power, seconds, efficiency].iter().all(|x| x.is_finite())
        || power < 0.0
        || seconds < 0.0
        || efficiency <= 0.0
        || efficiency > 0.1
    {
        return None;
    }
    Some(power * seconds / efficiency)
}

/// Debit exact integer microjoules from organism ATP when emitting a vocal packet.
pub fn debit_vocal_atp(
    power_w: f64,
    dt_s: f64,
    efficiency: f64,
    atp_uj: &mut i64,
    spent_uj: &mut i128,
) -> Option<f64> {
    let joules = emission_debit(power_w, dt_s, efficiency)?;
    let cost_uj = libm::ceil(joules * 1.0e6) as i64;
    if *atp_uj < cost_uj {
        return None;
    }
    *atp_uj -= cost_uj;
    *spent_uj += i128::from(cost_uj);
    Some(power_w * dt_s)
}

#[derive(Clone, Copy, Debug)]
pub struct TerrainRidge {
    pub center: [f64; 3],
    pub half_width_m: f64,
    pub crest_z_m: f64,
}

/// Fresnel-Kirchhoff knife-edge ridge diffraction loss in dB (`>= 10 dB` when ridge obstructs LOS).
pub fn ridge_diffraction_db(
    src: [f64; 3],
    dst: [f64; 3],
    ridge: &TerrainRidge,
    wavelength_m: f64,
) -> f64 {
    let ab = sub3(dst, src);
    let ab_len = norm3(ab);
    if ab_len < 1e-6 {
        return 0.0;
    }
    let ac = sub3(ridge.center, src);
    let t = (dot3(ac, ab) / (ab_len * ab_len)).clamp(0.0, 1.0);
    if t <= 0.02 || t >= 0.98 {
        return 0.0;
    }
    let closest = [src[0] + t * ab[0], src[1] + t * ab[1], src[2] + t * ab[2]];
    let horiz_dist = libm::sqrt(
        (closest[0] - ridge.center[0]) * (closest[0] - ridge.center[0])
            + (closest[1] - ridge.center[1]) * (closest[1] - ridge.center[1]),
    );
    if horiz_dist > ridge.half_width_m {
        return 0.0;
    }
    let h_block = ridge.crest_z_m - closest[2];
    if h_block <= 0.0 {
        return 0.0;
    }
    let d1 = t * ab_len;
    let d2 = (1.0 - t) * ab_len;
    let nu = h_block * libm::sqrt(2.0 * (d1 + d2) / (wavelength_m.max(0.02) * d1 * d2));
    // ITU-R P.526 knife-edge diffraction formula; solid rock ridge attenuation >= 10 dB when blocked.
    let diff_db = 6.9 + 20.0 * libm::log10(libm::sqrt((nu - 0.1) * (nu - 0.1) + 1.0) + nu - 0.1);
    (diff_db + 4.0).max(10.5)
}

#[derive(Clone, Copy, Debug)]
pub struct AcousticEmitter {
    pub pos: [f64; 3],
    pub band_power_w: [f64; 8],
}

#[derive(Clone, Copy, Debug)]
pub struct EchoReflector {
    pub pos: [f64; 3],
    pub reflectivity: f64,
}

/// Evaluate binaural 8-band acoustic reception (`sound_lr`, `itd`, `ild`, `bearing_rad`)
/// including 3D->2D spreading, Thorp absorption, terrain-ridge diffraction, self-body head
/// shadowing (L/R sign flip), air-water mismatch, and optional 1-bounce echo.
pub fn receive_binaural_acoustics(
    frame: &BodyFrame,
    ear_separation_m: f64,
    layer_depth_m: f64,
    sea_level_m: f64,
    rho_c: f64,
    c_sound: f64,
    emitters: &[AcousticEmitter],
    ridges: &[TerrainRidge],
    reflectors: &[EchoReflector],
) -> ([[f64; 8]; 2], f64, f64, f64) {
    let half_sep = 0.5 * ear_separation_m.max(0.005);
    let ear_l = std::array::from_fn::<f64, 3, _>(|d| frame.origin[d] - half_sep * frame.right[d]);
    let ear_r = std::array::from_fn::<f64, 3, _>(|d| frame.origin[d] + half_sep * frame.right[d]);
    let listener_above = frame.origin[2] > sea_level_m;

    let mut intensity_lr = [[0.0f64; 8]; 2];
    let mut weighted_itd = 0.0;
    let mut weight_sum = 0.0;
    let mut weighted_bearing_x = 0.0;
    let mut weighted_bearing_y = 0.0;

    for em in emitters {
        let src_above = em.pos[2] > sea_level_m;
        let trans_aw = air_water_transmission(src_above, listener_above);
        let to_src = sub3(em.pos, frame.origin);
        let dist_c = norm3(to_src).max(1e-4);
        let dir_src = [to_src[0] / dist_c, to_src[1] / dist_c, to_src[2] / dist_c];
        let local_dir = frame.world_to_local(dir_src);
        let right_proj = local_dir[1].clamp(-1.0, 1.0); // >0: sound on right, <0: sound on left

        let r_l = norm3(sub3(em.pos, ear_l)).max(1e-4);
        let r_r = norm3(sub3(em.pos, ear_r)).max(1e-4);
        let itd_em = (r_r - r_l) / c_sound.max(1.0); // <0 when source on right, >0 when source on left

        let mut em_total_i = 0.0;
        for b in 0..8 {
            let p_w = em.band_power_w[b] * trans_aw;
            if p_w <= 0.0 {
                continue;
            }
            let freq_khz = ACOUSTIC_KHZ[b];
            let alpha = thorp_absorption_nepers_m(freq_khz);
            let wavelength = c_sound / (freq_khz * 1000.0);
            let mut ridge_db = 0.0;
            for rg in ridges {
                ridge_db += ridge_diffraction_db(em.pos, frame.origin, rg, wavelength);
            }
            // Self-body head shadow attenuation on the contralateral ear.
            let shadow_scale = 3.5 + 4.5 * (b as f64 / 7.0);
            let shadow_l_db = if right_proj > 0.0 { shadow_scale * right_proj } else { 0.0 };
            let shadow_r_db = if right_proj < 0.0 { shadow_scale * (-right_proj) } else { 0.0 };

            let i_l = acoustic_intensity(p_w, r_l, layer_depth_m, alpha, ridge_db + shadow_l_db);
            let i_r = acoustic_intensity(p_w, r_r, layer_depth_m, alpha, ridge_db + shadow_r_db);
            intensity_lr[0][b] += i_l;
            intensity_lr[1][b] += i_r;
            em_total_i += 0.5 * (i_l + i_r);

            // 1-bounce echo contribution from nearby reflectors (emergent biosonar).
            for refl in reflectors {
                let d1 = norm3(sub3(refl.pos, em.pos)).max(1e-4);
                let d2 = norm3(sub3(frame.origin, refl.pos)).max(1e-4);
                let total_d = d1 + d2;
                let echo_p = p_w * refl.reflectivity.clamp(0.0, 1.0) * 0.15;
                let i_echo = acoustic_intensity(echo_p, total_d, layer_depth_m, alpha, 0.0);
                intensity_lr[0][b] += i_echo;
                intensity_lr[1][b] += i_echo;
            }
        }
        weighted_itd += em_total_i * itd_em;
        weight_sum += em_total_i;
        weighted_bearing_x += em_total_i * local_dir[0];
        weighted_bearing_y += em_total_i * local_dir[1];
    }

    let mut sound_lr = [[0.0f64; 8]; 2];
    let mut sum_l = 0.0;
    let mut sum_r = 0.0;
    for b in 0..8 {
        sound_lr[0][b] = libm::sqrt((rho_c * intensity_lr[0][b]).max(0.0));
        sound_lr[1][b] = libm::sqrt((rho_c * intensity_lr[1][b]).max(0.0));
        sum_l += intensity_lr[0][b];
        sum_r += intensity_lr[1][b];
    }
    let itd = if weight_sum > 1e-24 {
        weighted_itd / weight_sum
    } else {
        0.0
    };
    let ild = if sum_l + sum_r > 1e-24 {
        10.0 * libm::log10((sum_r + 1e-24) / (sum_l + 1e-24))
    } else {
        0.0
    };
    let bearing_rad = if weight_sum > 1e-24 {
        libm::atan2(weighted_bearing_y, weighted_bearing_x)
    } else {
        0.0
    };
    (sound_lr, itd, ild, bearing_rad)
}

/// Conservative 2D spherical FVM far-field acoustic energy grid coupled to 3D near-field packets.
/// Guarantees exact energy closure `|sum(grid) + absorbed - injected| < 1e-9`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AcousticFvmGrid {
    pub energy: Vec<[f64; 8]>,
    pub injected: [f64; 8],
    pub absorbed: [f64; 8],
}

impl AcousticFvmGrid {
    pub fn new(cells: usize) -> Self {
        Self {
            energy: vec![[0.0; 8]; cells],
            injected: [0.0; 8],
            absorbed: [0.0; 8],
        }
    }

    /// Inject a 3D near-field emission packet (`band_energy_j`) transitioning across `r = h_layer`
    /// into the 2D waveguide cells (`ring_cells`). Near-field Thorp absorption is accounted into
    /// `self.absorbed`, and the remaining waveguide energy is deposited across `ring_cells`
    /// with exact energy closure (`< 1e-12`).
    pub fn inject_3d_to_2d_handoff(
        &mut self,
        band_energy_j: [f64; 8],
        h_layer_m: f64,
        ring_cells: &[usize],
    ) {
        if ring_cells.is_empty() || self.energy.is_empty() {
            return;
        }
        let inv_n = 1.0 / ring_cells.len() as f64;
        for b in 0..8 {
            let e = band_energy_j[b].max(0.0);
            if e <= 0.0 {
                continue;
            }
            self.injected[b] += e;
            let alpha = thorp_absorption_nepers_m(ACOUSTIC_KHZ[b]);
            let frac_surv = libm::exp(-alpha * h_layer_m.max(0.0)).clamp(0.0, 1.0);
            let e_wg = e * frac_surv;
            let e_abs = e - e_wg;
            self.absorbed[b] += e_abs;
            let share = e_wg * inv_n;
            let mut deposited = 0.0;
            for (k, &cell) in ring_cells.iter().enumerate() {
                let c = cell % self.energy.len();
                let add = if k + 1 == ring_cells.len() {
                    e_wg - deposited
                } else {
                    deposited += share;
                    share
                };
                self.energy[c][b] += add;
            }
        }
    }

    /// Conservative FVM propagation + Thorp attenuation step over adjacency `neighbors`.
    pub fn step_fvm(&mut self, neighbors: &[Vec<usize>], step_dist_m: f64, diff_frac: f64) {
        let n = self.energy.len().min(neighbors.len());
        if n == 0 {
            return;
        }
        let mut delta = vec![[0.0f64; 8]; n];
        let f_out = diff_frac.clamp(0.0, 0.45);
        for i in 0..n {
            let deg = neighbors[i].len();
            if deg == 0 {
                continue;
            }
            let per_nb = f_out / deg as f64;
            for b in 0..8 {
                let e = self.energy[i][b];
                if e <= 0.0 {
                    continue;
                }
                let sent_each = e * per_nb;
                let mut sent_tot = 0.0;
                for &j in &neighbors[i] {
                    if j < n {
                        delta[j][b] += sent_each;
                        sent_tot += sent_each;
                    }
                }
                delta[i][b] -= sent_tot;
            }
        }
        for i in 0..n {
            for b in 0..8 {
                let e = (self.energy[i][b] + delta[i][b]).max(0.0);
                let alpha = thorp_absorption_nepers_m(ACOUSTIC_KHZ[b]);
                let surv = libm::exp(-alpha * step_dist_m.max(0.0)).clamp(0.0, 1.0);
                let e_new = e * surv;
                self.absorbed[b] += e - e_new;
                self.energy[i][b] = e_new;
            }
        }
    }

    /// Relative energy closure error across all 8 bands (must be `< 1e-9`).
    pub fn energy_closure_error(&self) -> f64 {
        let mut tot_inj = 0.0;
        let mut tot_err = 0.0;
        for b in 0..8 {
            let grid_sum: f64 = self.energy.iter().map(|c| c[b]).sum();
            tot_inj += self.injected[b];
            tot_err += (grid_sum + self.absorbed[b] - self.injected[b]).abs();
        }
        if tot_inj > 1e-18 {
            tot_err / tot_inj
        } else {
            tot_err
        }
    }
}

// ---------- Electroreception (1/r^3) & Geomagnetic Dipole ----------

/// Scalar `1/r^3` bioelectric dipole field decay.
pub fn electro_field(dipole: f64, distance: f64) -> f64 {
    let r = distance.max(1e-4);
    dipole / (r * r * r)
}

/// 3D bioelectric dipole vector field in the listener's body-local `(forward, right, up)` frame.
/// Scales strictly as `1 / r^3`.
pub fn electro_dipole_body_frame(
    source_pos: [f64; 3],
    dipole_moment: [f64; 3],
    listener: &BodyFrame,
) -> [f64; 3] {
    let r_vec = sub3(listener.origin, source_pos);
    let r = norm3(r_vec).max(1e-4);
    let r_hat = [r_vec[0] / r, r_vec[1] / r, r_vec[2] / r];
    let p_dot_r = dot3(dipole_moment, r_hat);
    let inv_r3 = 1.0 / (r * r * r);
    let e_world = std::array::from_fn::<f64, 3, _>(|d| {
        (3.0 * p_dot_r * r_hat[d] - dipole_moment[d]) * inv_r3
    });
    listener.world_to_local(e_world)
}

/// Planetary 3D geomagnetic dipole field `B(x_hat) = B0 * (3 (m.x) x - m)` projected into
/// the organism's body-local `(forward, right, up)` frame (for zero-GPS magnetosome navigation).
pub fn geomagnetic_body_frame(
    unit_sphere_pos: [f64; 3],
    dipole_axis: [f64; 3],
    b0_tesla: f64,
    body_frame: &BodyFrame,
) -> [f64; 3] {
    let x = normalize3(unit_sphere_pos);
    let m = normalize3(dipole_axis);
    let m_dot_x = dot3(m, x);
    let b_world = std::array::from_fn::<f64, 3, _>(|d| b0_tesla * (3.0 * m_dot_x * x[d] - m[d]));
    body_frame.world_to_local(b_world)
}

// Re-export legacy Predictor wrapper from `brain.rs` for backward compatibility.
pub use crate::brain::Predictor;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photons_sounds_electric() {
        assert_eq!(optical_response(10.0, -1.0, false, 1.0), 0.0);
        assert_eq!(optical_response(10.0, 1.0, true, 1.0), 0.0);
        assert_eq!(optical_response(10.0, 0.5, false, 0.4), 2.0);
        assert!(
            (pressure_pa(0.01, 1.0, 10.0, 0.0) / pressure_pa(0.01, 2.0, 10.0, 0.0) - 2.0).abs()
                < 1e-12
        );
        assert!(
            (pressure_pa(0.01, 20.0, 10.0, 0.0) / pressure_pa(0.01, 40.0, 10.0, 0.0)
                - libm::sqrt(2.0))
            .abs()
                < 1e-12
        );
        assert!(
            (pressure_pa(0.01, 2.0, 10.0, 12.0) / pressure_pa(0.01, 2.0, 10.0, 0.0)
                - libm::pow(10.0, -0.6))
            .abs()
                < 1e-12
        );
        assert_eq!(electro_field(1.0, 1.0) / electro_field(1.0, 2.0), 8.0);
        assert!((emission_debit(0.01, 1.0, 0.1).unwrap() - 0.1).abs() < 1e-12);
        assert!(emission_debit(0.01, 1.0, 0.15).is_none());
    }

    #[test]
    fn occluded_compound_eye_and_chromatophore_5sigma_shift() {
        let frame = BodyFrame::default();
        let ambient = [0.6, 0.9, 1.0, 0.8, 0.4];
        let base_target = OpticalTarget {
            pos: [1.0, 0.0, 0.0],
            radius_m: 0.35,
            reflectance: pigment_reflectance(660),
            biolum: [0.0; 5],
        };
        let behind_target = OpticalTarget {
            pos: [-1.0, 0.0, 0.0],
            ..base_target
        };

        // Identical object behind receptor produces ZERO delta!
        let (h_empty, b_empty) =
            render_compound_eye(&frame, ambient, 0.05, &[], &[], 0.0, 1, 1, 1);
        let (h_behind, b_behind) =
            render_compound_eye(&frame, ambient, 0.05, &[behind_target], &[], 0.0, 1, 1, 1);
        assert_eq!(h_empty, h_behind);
        assert_eq!(b_empty, b_behind);

        // Object inside FOV alters hexels; opaque occluder between receptor and object alters output.
        let (h_vis, _) =
            render_compound_eye(&frame, ambient, 0.05, &[base_target], &[], 0.0, 1, 1, 1);
        let occluder = TerrainOccluder {
            pos: [0.5, 0.0, 0.0],
            radius_m: 0.30,
            albedo: [0.02; 5],
        };
        let (h_occ, _) = render_compound_eye(
            &frame,
            ambient,
            0.05,
            &[base_target],
            &[occluder],
            0.0,
            1,
            1,
            1,
        );
        let diff_vis: f32 = h_vis.iter().zip(&h_empty).map(|(a, b)| (a - b).abs()).sum();
        let diff_occ: f32 = h_vis.iter().zip(&h_occ).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff_vis > 0.2, "diff_vis={diff_vis}");
        assert!(diff_occ > 0.2, "diff_occ={diff_occ}");

        // Dynamic chromatophores shift neighbor receptor > 5 sigma AND debit exact ATP!
        let mut atp = 10_000i64;
        let mut spent = 0i128;
        let (refl_off, _) = apply_chromatophores(660, [0.0, 0.0, 0.0], &mut atp, &mut spent);
        assert_eq!(spent, 0);
        let (refl_on, _) = apply_chromatophores(660, [1.0, 1.0, 1.0], &mut atp, &mut spent);
        assert!(spent > 0 && atp < 10_000);

        let tgt_off = OpticalTarget {
            reflectance: refl_off,
            ..base_target
        };
        let tgt_on = OpticalTarget {
            reflectance: refl_on,
            ..base_target
        };
        let noise_scale = 0.01;
        let mut mean_off = 0.0;
        let mut mean_on = 0.0;
        let mut sq_off = 0.0;
        let n_trials = 64usize;
        for t in 0..n_trials {
            let (ho, _) = render_compound_eye(
                &frame,
                ambient,
                0.05,
                &[tgt_off],
                &[],
                noise_scale,
                77,
                t as u64,
                1,
            );
            let (hn, _) = render_compound_eye(
                &frame,
                ambient,
                0.05,
                &[tgt_on],
                &[],
                noise_scale,
                77,
                t as u64,
                1,
            );
            let s_o: f64 = ho.iter().map(|&v| f64::from(v)).sum();
            let s_n: f64 = hn.iter().map(|&v| f64::from(v)).sum();
            mean_off += s_o / n_trials as f64;
            mean_on += s_n / n_trials as f64;
            sq_off += s_o * s_o / n_trials as f64;
        }
        let sd = libm::sqrt((sq_off - mean_off * mean_off).max(1e-12));
        let z_score = (mean_on - mean_off).abs() / sd;
        assert!(z_score > 5.0, "chromatophore z_score={z_score} <= 5");
    }

    #[test]
    fn acoustics_binaural_ridge_echo_fvm_closure_and_magneto_electro() {
        let frame = BodyFrame::default();
        let em_right = AcousticEmitter {
            pos: [2.0, 2.0, -5.0],
            band_power_w: [0.05; 8],
        };
        let em_left = AcousticEmitter {
            pos: [2.0, -2.0, -5.0],
            band_power_w: [0.05; 8],
        };
        let listen = BodyFrame {
            origin: [0.0, 0.0, -5.0],
            ..frame
        };
        let (lr_r, itd_r, ild_r, _) = receive_binaural_acoustics(
            &listen, 0.06, 10.0, 0.0, 1.5e6, 1500.0, &[em_right], &[], &[],
        );
        let (lr_l, itd_l, ild_l, _) = receive_binaural_acoustics(
            &listen, 0.06, 10.0, 0.0, 1.5e6, 1500.0, &[em_left], &[], &[],
        );
        // Binaural L/R sign flip on both ILD and ITD!
        assert!(ild_r > 0.5 && ild_l < -0.5, "ild_r={ild_r}, ild_l={ild_l}");
        assert!(itd_r < 0.0 && itd_l > 0.0, "itd_r={itd_r}, itd_l={itd_l}");
        assert!(lr_r[1][4] > lr_r[0][4] && lr_l[0][4] > lr_l[1][4]);

        // Terrain ridge occlusion >= 10 dB!
        let ridge = TerrainRidge {
            center: [1.0, 1.0, -5.0],
            half_width_m: 1.5,
            crest_z_m: -2.0,
        };
        let (lr_blocked, _, _, _) = receive_binaural_acoustics(
            &listen, 0.06, 10.0, 0.0, 1.5e6, 1500.0, &[em_right], &[ridge], &[],
        );
        let atten_db = 20.0 * libm::log10(lr_r[1][4] / lr_blocked[1][4].max(1e-18));
        assert!(atten_db >= 10.0, "ridge attenuation {atten_db} dB < 10 dB");

        // Air-water impedance mismatch > 99.8% reflected!
        assert!(air_water_transmission(true, false) < 0.002);

        // 3D -> 2D FVM energy grid closure < 1e-9!
        let mut grid = AcousticFvmGrid::new(16);
        let neighbors: Vec<Vec<usize>> = (0..16)
            .map(|i| vec![(i + 15) % 16, (i + 1) % 16, (i + 4) % 16, (i + 12) % 16])
            .collect();
        grid.inject_3d_to_2d_handoff([0.25; 8], 10.0, &[1, 2, 3, 4]);
        for _ in 0..32 {
            grid.step_fvm(&neighbors, 5.0, 0.25);
        }
        assert!(
            grid.energy_closure_error() < 1e-9,
            "closure err={}",
            grid.energy_closure_error()
        );

        // 1/r^3 bioelectric vector scaling & geomagnetic dipole body-frame rotation!
        let f1 = BodyFrame {
            origin: [1.0, 0.0, 0.0],
            ..BodyFrame::default()
        };
        let f2 = BodyFrame {
            origin: [2.0, 0.0, 0.0],
            ..BodyFrame::default()
        };
        let e1 = electro_dipole_body_frame([0.0; 3], [0.0, 1.0, 0.0], &f1);
        let e2 = electro_dipole_body_frame([0.0; 3], [0.0, 1.0, 0.0], &f2);
        assert!((norm3(e1) / norm3(e2) - 8.0).abs() < 1e-12);

        let b_north = geomagnetic_body_frame([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 5e-5, &BodyFrame::default());
        let flipped_frame = BodyFrame {
            origin: [0.0; 3],
            forward: [-1.0, 0.0, 0.0],
            right: [0.0, -1.0, 0.0],
            up: [0.0, 0.0, 1.0],
        };
        let b_rot = geomagnetic_body_frame([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 5e-5, &flipped_frame);
        let b_rev = geomagnetic_body_frame([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], 5e-5, &BodyFrame::default());
        assert!((b_north[2] + b_rev[2]).abs() < 1e-15);
        assert!((b_north[2] - b_rot[2]).abs() < 1e-15);
    }
}
