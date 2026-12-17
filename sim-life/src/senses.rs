//! Physical multi-modal sensory operators (`Umwelt`) with zero omniscience:
//! - Occluded 16-hexel compound-eye directional photoreceptors with pigment Gaussian
//!   reflectance, bioluminescence, terrain occlusion, and Poisson shot noise
//! - Dynamic chromatophores debiting ATP
//! - 3D spherical -> 2D waveguide bio-acoustics with Thorp absorption (`alpha ~ f^2`),
//!   Fresnel-Kirchhoff terrain-ridge diffraction (`>= 10 dB`), binaural L/R ILD+ITD,
//!   1-bounce echo, air-water reflection (`> 99.8%`), ATP vocal debit (`eta <= 0.1`),
//!   and exact 3D->2D FVM energy grid closure (`< 1e-9`)
//! - 1/r^3 bioelectric dipole reception and 3D geomagnetic dipole alignment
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

pub(crate) fn hexel_axes_table() -> &'static [[f64; 3]; 16] {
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

pub(crate) fn hexel_axes_x4_table() -> &'static [[[f64; 4]; 3]; 4] {
    static AXES_X4: std::sync::OnceLock<[[[f64; 4]; 3]; 4]> = std::sync::OnceLock::new();
    AXES_X4.get_or_init(|| {
        let tbl = hexel_axes_table();
        let mut out = [[[0.0f64; 4]; 3]; 4];
        for grp in 0..4usize {
            let b = grp * 4;
            for d in 0..3usize {
                out[grp][d] = [tbl[b][d], tbl[b + 1][d], tbl[b + 2][d], tbl[b + 3][d]];
            }
        }
        out
    })
}

#[inline(always)]
fn draw_mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline(always)]
pub(crate) fn draw_tick_mix(seed: u64, tick: u64) -> u64 {
    draw_mix(draw_mix(seed.wrapping_add(0x9e3779b97f4a7c15)) ^ tick)
}

#[inline(always)]
fn draw_base_from_tick_mix(tick_mix: u64, id: u64) -> u64 {
    draw_mix(tick_mix ^ id)
}

#[allow(dead_code)]
#[inline(always)]
fn draw_base(seed: u64, tick: u64, id: u64) -> u64 {
    draw_base_from_tick_mix(draw_tick_mix(seed, tick), id)
}

#[inline(always)]
fn draw_sub(base: u64, sub: u64) -> u64 {
    draw_mix(base ^ sub)
}

/// Deterministic zero-mean Gaussian sample via Box-Muller using pre-mixed base state.
#[inline(always)]
fn normal_noise_parts_pre(base: u64, sub: u64) -> (f64, f64) {
    let u1 = (((draw_sub(base, sub) >> 11) as f64) / 9007199254740992.0).clamp(1e-12, 1.0 - 1e-12);
    let u2 = ((draw_sub(base, sub.wrapping_add(17)) >> 11) as f64) / 9007199254740992.0;
    (-2.0 * libm::log(u1), libm::cos(std::f64::consts::TAU * u2))
}

/// Deterministic zero-mean Gaussian sample via Box-Muller using `protocol::draw`.
#[allow(dead_code)]
#[inline]
fn normal_noise_parts(seed: u64, tick: u64, id: u64, sub: u64) -> (f64, f64) {
    normal_noise_parts_pre(draw_base(seed, tick, id), sub)
}

/// Deterministic zero-mean Gaussian sample via Box-Muller using `protocol::draw`.
#[allow(dead_code)]
fn normal_noise(seed: u64, tick: u64, id: u64, sub: u64) -> f64 {
    let (neg2_ln, cos_u2) = normal_noise_parts(seed, tick, id, sub);
    libm::sqrt(neg2_ln) * cos_u2
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mul_u64_const_x4(x: std::arch::x86_64::__m256i, c: u64) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_mul_epu32, _mm256_set1_epi64x, _mm256_slli_epi64,
        _mm256_srli_epi64,
    };
    let c_lo = _mm256_set1_epi64x((c & 0xffff_ffff) as i64);
    let c_hi = _mm256_set1_epi64x((c >> 32) as i64);
    let x_hi = _mm256_srli_epi64::<32>(x);
    let lo_lo = _mm256_mul_epu32(x, c_lo);
    let hi_lo = _mm256_mul_epu32(x_hi, c_lo);
    let lo_hi = _mm256_mul_epu32(x, c_hi);
    let cross = _mm256_slli_epi64::<32>(_mm256_add_epi64(hi_lo, lo_hi));
    _mm256_add_epi64(lo_lo, cross)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn draw_sub_u53_f64x4(base: u64, subs: [u64; 4]) -> crate::simd4::F64x4 {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_castsi256_pd, _mm256_or_si256, _mm256_set1_epi64x,
        _mm256_setr_epi64x, _mm256_srli_epi64, _mm256_sub_pd, _mm256_xor_si256,
    };
    let sub_v = _mm256_setr_epi64x(
        subs[0] as i64,
        subs[1] as i64,
        subs[2] as i64,
        subs[3] as i64,
    );
    let mut x = _mm256_xor_si256(_mm256_set1_epi64x(base as i64), sub_v);
    x = _mm256_xor_si256(x, _mm256_srli_epi64::<30>(x));
    x = mul_u64_const_x4(x, 0xbf58476d1ce4e5b9);
    x = _mm256_xor_si256(x, _mm256_srli_epi64::<27>(x));
    x = mul_u64_const_x4(x, 0x94d049bb133111eb);
    x = _mm256_xor_si256(x, _mm256_srli_epi64::<31>(x));
    let u53 = _mm256_srli_epi64::<11>(x);
    let lo32 = _mm256_and_si256(u53, _mm256_set1_epi64x(0x0000_0000_ffff_ffff));
    let hi21 = _mm256_srli_epi64::<32>(u53);
    let bias_lo = _mm256_set1_epi64x(0x4330_0000_0000_0000u64 as i64);
    let bias_hi = _mm256_set1_epi64x(0x4530_0000_0000_0000u64 as i64);
    let f_lo = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(lo32, bias_lo)),
        _mm256_castsi256_pd(bias_lo),
    );
    let f_hi = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(hi21, bias_hi)),
        _mm256_castsi256_pd(bias_hi),
    );
    crate::simd4::F64x4(f_hi).vadd(crate::simd4::F64x4(f_lo))
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn finish_hexels_shot_noise_16_avx2_body(
    raw_i: &[f64; 16],
    shot_noise_scale: f64,
    base: u64,
    hexels: &mut core::mem::MaybeUninit<[f32; 16]>,
) {
    use crate::simd4::F64x4;
    use std::arch::x86_64::{_mm_storeu_ps, _mm256_cvtpd_ps, _mm256_loadu_pd};

    let zero = F64x4::splat(0.0);
    let half = F64x4::splat(0.5);
    let neg_two = F64x4::splat(-2.0);
    let tau = F64x4::splat(std::f64::consts::TAU);
    let noise_v = F64x4::splat(shot_noise_scale);
    let inv_53 = F64x4::splat(1.0 / 9007199254740992.0);
    let u1_lo = F64x4::splat(1e-12);
    let u1_hi = F64x4::splat(1.0 - 1e-12);
    let hp = hexels.as_mut_ptr() as *mut f32;
    for grp in 0..4usize {
        let h_base = grp * 4;
        let inten_v = F64x4(_mm256_loadu_pd(raw_i.as_ptr().add(h_base)));
        let pos_mask = inten_v.vgt(zero);
        let pm = pos_mask.movemask();
        let final_i = if pm != 0 {
            let s0 = (h_base as u64) * 2 + 1;
            let u1_raw = draw_sub_u53_f64x4(base, [s0, s0 + 2, s0 + 4, s0 + 6]).vmul(inv_53);
            let u2_v = draw_sub_u53_f64x4(base, [s0 + 17, s0 + 19, s0 + 21, s0 + 23]).vmul(inv_53);
            let u1_cl = F64x4::vselect(u1_raw.vlt(u1_lo), u1_lo, u1_raw);
            let u1_cl = F64x4::vselect(u1_cl.vgt(u1_hi), u1_hi, u1_cl);
            let u1_v = F64x4::vselect(pos_mask, u1_cl, half);
            let x2_v = F64x4::vselect(pos_mask, tau.vmul(u2_v), zero);

            let n2l_v = neg_two.vmul(crate::simd4_math::log_x4_exact(u1_v));
            let c2_v = crate::simd4_math::cos_0_tau_x4_eval!(x2_v);
            let n_v = n2l_v.vsqrt().vmul(c2_v);
            let root_i = F64x4::vselect(pos_mask, inten_v, zero).vsqrt();
            let noisy = inten_v.vadd(noise_v.vmul(root_i).vmul(n_v)).vmax(zero);
            F64x4::vselect(pos_mask, noisy, inten_v)
        } else {
            inten_v
        };
        _mm_storeu_ps(hp.add(h_base), _mm256_cvtpd_ps(final_i.0));
    }
    crate::simd4::vzeroupper_after_ptr_win64(hexels.as_ptr());
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn finish_hexels_shot_noise_uniform_16_avx2_body(
    base_intensity: f64,
    shot_noise_scale: f64,
    base: u64,
    hexels: &mut core::mem::MaybeUninit<[f32; 16]>,
) {
    use crate::simd4::F64x4;
    use std::arch::x86_64::{_mm_storeu_ps, _mm256_cvtpd_ps};

    let zero = F64x4::splat(0.0);
    let base_v = F64x4::splat(base_intensity);
    let neg_two = F64x4::splat(-2.0);
    let tau = F64x4::splat(std::f64::consts::TAU);
    let scale_v = F64x4::splat(shot_noise_scale).vmul(base_v.vsqrt());
    let inv_53 = F64x4::splat(1.0 / 9007199254740992.0);
    let u1_lo = F64x4::splat(1e-12);
    let u1_hi = F64x4::splat(1.0 - 1e-12);
    let hp = hexels.as_mut_ptr() as *mut f32;
    for grp in 0..4usize {
        let h_base = grp * 4;
        let s0 = (h_base as u64) * 2 + 1;
        let u1_raw = draw_sub_u53_f64x4(base, [s0, s0 + 2, s0 + 4, s0 + 6]).vmul(inv_53);
        let u2_v = draw_sub_u53_f64x4(base, [s0 + 17, s0 + 19, s0 + 21, s0 + 23]).vmul(inv_53);
        let u1_cl = F64x4::vselect(u1_raw.vlt(u1_lo), u1_lo, u1_raw);
        let u1_v = F64x4::vselect(u1_cl.vgt(u1_hi), u1_hi, u1_cl);
        let x2_v = tau.vmul(u2_v);
        let n2l_v = neg_two.vmul(crate::simd4_math::log_x4_exact(u1_v));
        let c2_v = crate::simd4_math::cos_0_tau_x4_eval!(x2_v);
        let n_v = n2l_v.vsqrt().vmul(c2_v);
        let final_i = base_v.vadd(scale_v.vmul(n_v)).vmax(zero);
        _mm_storeu_ps(hp.add(h_base), _mm256_cvtpd_ps(final_i.0));
    }
    crate::simd4::vzeroupper_after_ptr_win64(hexels.as_ptr());
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn finish_hexels_shot_noise_uniform_16_avx2_inner(
    base_intensity: f64,
    shot_noise_scale: f64,
    base: u64,
    hexels: &mut core::mem::MaybeUninit<[f32; 16]>,
) {
    finish_hexels_shot_noise_uniform_16_avx2_body(base_intensity, shot_noise_scale, base, hexels);
    crate::simd4::vzeroupper_after_ptr_win64(hexels.as_ptr());
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn exp_hit_attenuations_avx2(
    hit_idx: &[u8; 16],
    n_hit: usize,
    neg_att: f64,
    best_t_all: &mut [f64; 16],
) {
    use crate::simd4::F64x4;

    let n_hit = n_hit.min(16);
    let mut k = 0usize;
    while k + 4 <= n_hit {
        let h0 = usize::from(hit_idx[k]) & 15;
        let h1 = usize::from(hit_idx[k + 1]) & 15;
        let h2 = usize::from(hit_idx[k + 2]) & 15;
        let h3 = usize::from(hit_idx[k + 3]) & 15;
        let ex = crate::simd4_math::exp_x4_exact(F64x4::new(
            neg_att * best_t_all[h0],
            neg_att * best_t_all[h1],
            neg_att * best_t_all[h2],
            neg_att * best_t_all[h3],
        ))
        .to_array();
        best_t_all[h0] = ex[0];
        best_t_all[h1] = ex[1];
        best_t_all[h2] = ex[2];
        best_t_all[h3] = ex[3];
        k += 4;
    }
    if k < n_hit {
        let rem = n_hit - k;
        let h0 = usize::from(hit_idx[k]) & 15;
        let h1 = usize::from(hit_idx[if rem > 1 { k + 1 } else { k }]) & 15;
        let h2 = usize::from(hit_idx[if rem > 2 { k + 2 } else { k }]) & 15;
        let ex = crate::simd4_math::exp_x4_exact(F64x4::new(
            neg_att * best_t_all[h0],
            neg_att * best_t_all[h1],
            neg_att * best_t_all[h2],
            0.0,
        ))
        .to_array();
        best_t_all[h0] = ex[0];
        if rem > 1 {
            best_t_all[h1] = ex[1];
        }
        if rem > 2 {
            best_t_all[h2] = ex[2];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn render_compound_eye_4hex_avx2(
    frame: &BodyFrame,
    known_ortho: bool,
    ambient: &[f64; 5],
    amb_default: &[f64; 5],
    attenuation_per_m: f64,
    targets: &[OpticalTarget],
    occluders: &[TerrainOccluder],
    local_axes: &[[f64; 3]; 16],
    axes_x4: Option<&[[[f64; 4]; 3]; 4]>,
    shot_noise_scale: f64,
    tick_mix: u64,
    salt: u64,
    hexels_out: &mut core::mem::MaybeUninit<[f32; 16]>,
    bands: &mut core::mem::MaybeUninit<[f64; 5]>,
) {
    use crate::simd4::F64x4;

    assert!(occluders.len() <= 8 && targets.len() <= 8);
    let fwd = frame.forward;
    let right = frame.right;
    let up = frame.up;
    let is_ortho = if known_ortho {
        #[cfg(debug_assertions)]
        {
            let chk = (dot3(fwd, fwd) - 1.0).abs() < 1e-9
                && (dot3(right, right) - 1.0).abs() < 1e-9
                && (dot3(up, up) - 1.0).abs() < 1e-9
                && dot3(fwd, right).abs() < 1e-9
                && dot3(fwd, up).abs() < 1e-9
                && dot3(right, up).abs() < 1e-9;
            debug_assert!(chk, "known_ortho passed on non-orthonormal BodyFrame");
        }
        true
    } else {
        (dot3(fwd, fwd) - 1.0).abs() < 1e-9
            && (dot3(right, right) - 1.0).abs() < 1e-9
            && (dot3(up, up) - 1.0).abs() < 1e-9
            && dot3(fwd, right).abs() < 1e-9
            && dot3(fwd, up).abs() < 1e-9
            && dot3(right, up).abs() < 1e-9
    };

    const CONE_COS2: f64 = 0.555 * 0.555;
    const CONE_SIN: f64 = 0.832;
    let mut occ_geom = [([0.0f64; 3], 0.0f64, 0u8); 8];
    let mut n_occ = 0usize;
    for (i, occ) in occluders.iter().enumerate() {
        let oc = sub3(frame.origin, occ.pos);
        let p2 = dot3(oc, oc);
        let c_term = p2 - occ.radius_m * occ.radius_m;
        // Forward-hemisphere + 16-hexel bounding-cone cull (`dot(u, fwd) >= 0.555`).
        if is_ortho && occ.radius_m >= 0.0 {
            let d_fwd = -dot3(oc, fwd);
            if d_fwd + occ.radius_m <= -(1e-6 + 1e-6 * occ.radius_m) {
                continue;
            }
            if c_term > 0.0 {
                let lhs = d_fwd * CONE_SIN + (occ.radius_m + 1e-4);
                if lhs <= 0.0 {
                    continue;
                }
                let p_perp2 = (p2 - d_fwd * d_fwd).max(0.0);
                if p_perp2 * CONE_COS2 > lhs * lhs {
                    continue;
                }
            }
        }
        occ_geom[n_occ & 7] = (oc, c_term, i as u8);
        n_occ += 1;
    }
    let mut tgt_geom = [([0.0f64; 3], 0.0f64, 0u8); 8];
    let mut n_tgt = 0usize;
    for (j, tgt) in targets.iter().enumerate() {
        let oc = sub3(frame.origin, tgt.pos);
        let p2 = dot3(oc, oc);
        let c_term = p2 - tgt.radius_m * tgt.radius_m;
        if is_ortho && tgt.radius_m >= 0.0 {
            let d_fwd = -dot3(oc, fwd);
            if d_fwd + tgt.radius_m <= -(1e-6 + 1e-6 * tgt.radius_m) {
                continue;
            }
            if c_term > 0.0 {
                let lhs = d_fwd * CONE_SIN + (tgt.radius_m + 1e-4);
                if lhs <= 0.0 {
                    continue;
                }
                let p_perp2 = (p2 - d_fwd * d_fwd).max(0.0);
                if p_perp2 * CONE_COS2 > lhs * lhs {
                    continue;
                }
            }
        }
        tgt_geom[n_tgt & 7] = (oc, c_term, j as u8);
        n_tgt += 1;
    }

    let ad0 = amb_default[0];
    let ad1 = amb_default[1];
    let ad2 = amb_default[2];
    let ad3 = amb_default[3];
    let ad4 = amb_default[4];
    if n_occ == 0 && n_tgt == 0 {
        let base_intensity = (((((-0.0 + ad0) + ad1) + ad2) + ad3) + ad4) / 5.0;
        if shot_noise_scale > 0.0 && base_intensity > 0.0 {
            let base = draw_base_from_tick_mix(tick_mix, salt);
            finish_hexels_shot_noise_uniform_16_avx2_body(
                base_intensity,
                shot_noise_scale,
                base,
                hexels_out,
            );
        } else {
            hexels_out.write([base_intensity as f32; 16]);
        }
        let d0 = ad0 / 16.0;
        let d1 = ad1 / 16.0;
        let d2 = ad2 / 16.0;
        let d3 = ad3 / 16.0;
        let d4 = ad4 / 16.0;
        let d03 = F64x4::new(d0, d1, d2, d3);
        let mut b03 = F64x4::splat(0.0);
        let mut b4 = 0.0;
        for _ in 0..16 {
            b03 = b03.vadd(d03);
            b4 += d4;
        }
        let b03_arr = b03.to_array();
        bands.write([b03_arr[0], b03_arr[1], b03_arr[2], b03_arr[3], b4]);
        crate::simd4::vzeroupper_after_ptr_win64(hexels_out.as_ptr());
        return;
    }

    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let eps6 = F64x4::splat(1e-6);
    let eps15 = F64x4::splat(1e-15);
    let inf = F64x4::splat(f64::INFINITY);
    let fx = F64x4::splat(fwd[0]);
    let fy = F64x4::splat(fwd[1]);
    let fz = F64x4::splat(fwd[2]);
    let rx = F64x4::splat(right[0]);
    let ry = F64x4::splat(right[1]);
    let rz = F64x4::splat(right[2]);
    let ux = F64x4::splat(up[0]);
    let uy = F64x4::splat(up[1]);
    let uz = F64x4::splat(up[2]);
    let n_occ = n_occ.min(8);
    let n_tgt = n_tgt.min(8);

    const BYTE_MASK_U32: [u32; 16] = [
        0x0000_0000, 0x0000_00FF, 0x0000_FF00, 0x0000_FFFF,
        0x00FF_0000, 0x00FF_00FF, 0x00FF_FF00, 0x00FF_FFFF,
        0xFF00_0000, 0xFF00_00FF, 0xFF00_FF00, 0xFF00_FFFF,
        0xFFFF_0000, 0xFFFF_00FF, 0xFFFF_FF00, 0xFFFF_FFFF,
    ];
    let mut win_u32_arr = [0xFFFF_FFFFu32; 4];

    let mut wx_arr = [zero; 4];
    let mut wy_arr = [zero; 4];
    let mut wz_arr = [zero; 4];
    let mut n_ok_arr = [zero; 4];
    let mut safe_n_arr = [one; 4];
    for grp in 0..4usize {
        let h_base = grp * 4;
        let (l0, l1, l2) = if let Some(ax4) = axes_x4 {
            let g = &ax4[grp];
            (
                F64x4::load_unaligned(&g[0]),
                F64x4::load_unaligned(&g[1]),
                F64x4::load_unaligned(&g[2]),
            )
        } else {
            let a0 = local_axes[h_base];
            let a1 = local_axes[h_base + 1];
            let a2 = local_axes[h_base + 2];
            let a3 = local_axes[h_base + 3];
            (
                F64x4::new(a0[0], a1[0], a2[0], a3[0]),
                F64x4::new(a0[1], a1[1], a2[1], a3[1]),
                F64x4::new(a0[2], a1[2], a2[2], a3[2]),
            )
        };

        let wx = l0.vmul(fx).vadd(l1.vmul(rx)).vadd(l2.vmul(ux));
        let wy = l0.vmul(fy).vadd(l1.vmul(ry)).vadd(l2.vmul(uy));
        let wz = l0.vmul(fz).vadd(l1.vmul(rz)).vadd(l2.vmul(uz));
        let norm_w = wx.vmul(wx).vadd(wy.vmul(wy)).vadd(wz.vmul(wz)).vsqrt();
        let n_ok = norm_w.vge(eps15);
        wx_arr[grp] = wx;
        wy_arr[grp] = wy;
        wz_arr[grp] = wz;
        n_ok_arr[grp] = n_ok;
        safe_n_arr[grp] = F64x4::vselect(n_ok, norm_w, one);
    }

    let p01 = safe_n_arr[0].vmul(safe_n_arr[1]);
    let p23 = safe_n_arr[2].vmul(safe_n_arr[3]);
    let prod = p01.vmul(p23);
    let fast_ok = prod
        .vis_finite()
        .vand(prod.vgt(F64x4::splat(1.0e-150)))
        .vand(prod.vlt(F64x4::splat(1.0e150)));
    let inv_n = if fast_ok.movemask() == 15 {
        let inv_all = one.vdiv(prod);
        let i01 = p23.vmul(inv_all);
        let i23 = p01.vmul(inv_all);
        [
            safe_n_arr[1].vmul(i01),
            safe_n_arr[0].vmul(i01),
            safe_n_arr[3].vmul(i23),
            safe_n_arr[2].vmul(i23),
        ]
    } else {
        #[cold]
        #[inline(never)]
        #[target_feature(enable = "avx2")]
        unsafe fn inv_n_4_cold_avx2(safe_n: [F64x4; 4], out: &mut [F64x4; 4]) {
            let one = F64x4::splat(1.0);
            *out = [
                one.vdiv(safe_n[0]),
                one.vdiv(safe_n[1]),
                one.vdiv(safe_n[2]),
                one.vdiv(safe_n[3]),
            ];
            crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
        }
        let mut out = [one; 4];
        unsafe { inv_n_4_cold_avx2(safe_n_arr, &mut out) };
        out
    };

    for grp in 0..4usize {
        let n_ok = n_ok_arr[grp];
        let inv_ng = inv_n[grp];
        wx_arr[grp] = F64x4::vselect(n_ok, wx_arr[grp].vmul(inv_ng), one);
        wy_arr[grp] = F64x4::vselect(n_ok, wy_arr[grp].vmul(inv_ng), zero);
        wz_arr[grp] = F64x4::vselect(n_ok, wz_arr[grp].vmul(inv_ng), zero);
    }

    let mut best_t_all = [0.0f64; 16];
    let mut hit_mask = 0u16;
    for grp in 0..4usize {
        let dx = wx_arr[grp];
        let dy = wy_arr[grp];
        let dz = wz_arr[grp];
        let mut best_t = inf;
        let mut grp_hit = 0i32;
        let mut win_u32 = 0xFFFF_FFFFu32;
        macro_rules! trace_spheres_grp {
            ($slice:expr, $hi_bit:expr) => {
                for &(oc, c_term, orig_idx) in $slice {
                    let ocx = F64x4::splat(oc[0]);
                    let ocy = F64x4::splat(oc[1]);
                    let ocz = F64x4::splat(oc[2]);
                    let c_v = F64x4::splat(c_term);
                    debug_assert!(orig_idx < 127);
                    let v = u32::from(orig_idx | $hi_bit).wrapping_mul(0x0101_0101u32);
                    let b = ocx.vmul(dx).vadd(ocy.vmul(dy)).vadd(ocz.vmul(dz));
                    let disc = b.vmul(b).vsub(c_v);
                    let hit_d = disc.vge(zero);
                    if hit_d.movemask() != 0 {
                        let sd = F64x4::vselect(hit_d, disc, zero).vsqrt();
                        let neg_b = b.vneg();
                        let t1 = neg_b.vsub(sd);
                        let t2 = neg_b.vadd(sd);
                        let tv2 = F64x4::vselect(t2.vgt(eps6), t2, inf);
                        let tv = F64x4::vselect(t1.vgt(eps6), t1, tv2);
                        let better = hit_d.vand(tv.vlt(best_t));
                        let bm = better.movemask();
                        if bm != 0 {
                            grp_hit |= bm;
                            best_t = F64x4::vselect(better, tv, best_t);
                            let m = BYTE_MASK_U32[(bm as usize) & 15];
                            win_u32 = (win_u32 & !m) | (v & m);
                        }
                    }
                }
            };
        }
        trace_spheres_grp!(&occ_geom[..n_occ], 0u8);
        trace_spheres_grp!(&tgt_geom[..n_tgt], 0x80u8);
        std::arch::x86_64::_mm256_storeu_pd(best_t_all.as_mut_ptr().add(grp * 4), best_t.0);
        win_u32_arr[grp] = win_u32;
        hit_mask |= ((grp_hit as u16) & 15) << (grp * 4);
    }

    if hit_mask == 0 {
        let base_intensity = (((((-0.0 + ad0) + ad1) + ad2) + ad3) + ad4) / 5.0;
        if shot_noise_scale > 0.0 && base_intensity > 0.0 {
            let base = draw_base_from_tick_mix(tick_mix, salt);
            finish_hexels_shot_noise_uniform_16_avx2_body(
                base_intensity,
                shot_noise_scale,
                base,
                hexels_out,
            );
        } else {
            hexels_out.write([base_intensity as f32; 16]);
        }
        let d0 = ad0 / 16.0;
        let d1 = ad1 / 16.0;
        let d2 = ad2 / 16.0;
        let d3 = ad3 / 16.0;
        let d4 = ad4 / 16.0;
        let d03 = F64x4::new(d0, d1, d2, d3);
        let mut b03 = zero;
        let mut b4 = 0.0;
        for _ in 0..16 {
            b03 = b03.vadd(d03);
            b4 += d4;
        }
        let b03_arr = b03.to_array();
        bands.write([b03_arr[0], b03_arr[1], b03_arr[2], b03_arr[3], b4]);
        crate::simd4::vzeroupper_after_ptr_win64(hexels_out.as_ptr());
        return;
    }

    let w0 = win_u32_arr[0].to_le_bytes();
    let w1 = win_u32_arr[1].to_le_bytes();
    let w2 = win_u32_arr[2].to_le_bytes();
    let w3 = win_u32_arr[3].to_le_bytes();
    let win_all = [
        w0[0], w0[1], w0[2], w0[3],
        w1[0], w1[1], w1[2], w1[3],
        w2[0], w2[1], w2[2], w2[3],
        w3[0], w3[1], w3[2], w3[3],
    ];
    let amb0 = ambient[0];
    let amb1 = ambient[1];
    let amb2 = ambient[2];
    let amb3 = ambient[3];
    let amb4 = ambient[4];
    let miss_hex = (((((-0.0 + ad0) + ad1) + ad2) + ad3) + ad4) / 5.0;
    let miss_b0 = ad0 / 16.0;
    let miss_b1 = ad1 / 16.0;
    let miss_b2 = ad2 / 16.0;
    let miss_b3 = ad3 / 16.0;
    let miss_b4 = ad4 / 16.0;
    let bands = bands.write([0.0f64; 5]);
    let mut raw_i = [0.0f64; 16];
    let mut hit_idx = [0u8; 16];
    let mut n_hit = 0usize;
    let mut rem_hits = hit_mask;
    while rem_hits != 0 {
        let h = rem_hits.trailing_zeros() as u8;
        hit_idx[n_hit & 15] = h;
        n_hit += 1;
        rem_hits &= rem_hits - 1;
    }
    exp_hit_attenuations_avx2(&hit_idx, n_hit, -attenuation_per_m, &mut best_t_all);
    for h in 0..16usize {
        let code = win_all[h];
        if code == 0xFF {
            raw_i[h] = miss_hex;
            bands[0] += miss_b0;
            bands[1] += miss_b1;
            bands[2] += miss_b2;
            bands[3] += miss_b3;
            bands[4] += miss_b4;
            continue;
        }
        let att = best_t_all[h];
        let (r0, r1, r2, r3, r4) = if (code & 0x80) != 0 {
            let Some(tgt) = targets.get((code & 0x7F) as usize) else {
                continue;
            };
            (
                (amb0 * tgt.reflectance[0] + tgt.biolum[0]) * att,
                (amb1 * tgt.reflectance[1] + tgt.biolum[1]) * att,
                (amb2 * tgt.reflectance[2] + tgt.biolum[2]) * att,
                (amb3 * tgt.reflectance[3] + tgt.biolum[3]) * att,
                (amb4 * tgt.reflectance[4] + tgt.biolum[4]) * att,
            )
        } else {
            let Some(occ) = occluders.get(code as usize) else {
                continue;
            };
            (
                amb0 * occ.albedo[0] * att,
                amb1 * occ.albedo[1] * att,
                amb2 * occ.albedo[2] * att,
                amb3 * occ.albedo[3] * att,
                amb4 * occ.albedo[4] * att,
            )
        };
        let s = ((((-0.0 + r0) + r1) + r2) + r3) + r4;
        raw_i[h] = s / 5.0;
        bands[0] += r0 / 16.0;
        bands[1] += r1 / 16.0;
        bands[2] += r2 / 16.0;
        bands[3] += r3 / 16.0;
        bands[4] += r4 / 16.0;
    }
    if shot_noise_scale > 0.0 && raw_i.iter().any(|&v| v > 0.0) {
        let base = draw_base_from_tick_mix(tick_mix, salt);
        finish_hexels_shot_noise_16_avx2_body(&raw_i, shot_noise_scale, base, hexels_out);
    } else {
        let mut h_arr = [0.0f32; 16];
        for h in 0..16usize {
            h_arr[h] = raw_i[h] as f32;
        }
        hexels_out.write(h_arr);
    }
    crate::simd4::vzeroupper_after_ptr_win64(hexels_out.as_ptr());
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
    render_compound_eye_mode(
        frame,
        ambient,
        attenuation_per_m,
        targets,
        occluders,
        shot_noise_scale,
        seed,
        tick,
        salt,
        crate::SimdMode::Auto,
    )
}

/// Runtime SIMD-dispatched variant of [`render_compound_eye`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn render_compound_eye_mode(
    frame: &BodyFrame,
    ambient: [f64; 5],
    attenuation_per_m: f64,
    targets: &[OpticalTarget],
    occluders: &[TerrainOccluder],
    shot_noise_scale: f64,
    seed: u64,
    tick: u64,
    salt: u64,
    simd_mode: crate::SimdMode,
) -> ([f32; 16], [f64; 5]) {
    let use_avx2 = match simd_mode {
        crate::SimdMode::Scalar | crate::SimdMode::Sse2 => false,
        crate::SimdMode::Auto | crate::SimdMode::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::simd4::avx2_available()
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
    };
    render_compound_eye_fast(
        frame,
        ambient,
        attenuation_per_m,
        targets,
        occluders,
        shot_noise_scale,
        seed,
        tick,
        salt,
        hexel_axes_table(),
        Some(hexel_axes_x4_table()),
        !matches!(simd_mode, crate::SimdMode::Scalar),
        use_avx2,
    )
}

#[inline]
fn compute_eye_ray_dirs_scalar(local_axes: &[[f64; 3]; 16], frame: &BodyFrame) -> [[f64; 3]; 16] {
    let mut wx = [0.0f64; 16];
    let mut wy = [0.0f64; 16];
    let mut wz = [0.0f64; 16];
    let mut n_ok = [false; 16];
    let mut safe_n = [1.0f64; 16];
    for (h_idx, &loc_dir) in local_axes.iter().enumerate() {
        let w = frame.local_to_world(loc_dir);
        let nw = libm::sqrt(dot3(w, w));
        let ok = nw >= 1e-15;
        wx[h_idx] = w[0];
        wy[h_idx] = w[1];
        wz[h_idx] = w[2];
        n_ok[h_idx] = ok;
        safe_n[h_idx] = if ok { nw } else { 1.0 };
    }
    let mut all_fast = true;
    let mut inv_all_arr = [0.0f64; 4];
    let mut p01_arr = [0.0f64; 4];
    let mut p23_arr = [0.0f64; 4];
    for lane in 0..4usize {
        let p01 = safe_n[lane] * safe_n[4 + lane];
        let p23 = safe_n[8 + lane] * safe_n[12 + lane];
        let prod = p01 * p23;
        p01_arr[lane] = p01;
        p23_arr[lane] = p23;
        if prod.is_finite() && prod > 1.0e-150 && prod < 1.0e150 {
            inv_all_arr[lane] = 1.0 / prod;
        } else {
            all_fast = false;
        }
    }
    let mut inv_n = [0.0f64; 16];
    if all_fast {
        for lane in 0..4usize {
            let inv_all = inv_all_arr[lane];
            let i01 = p23_arr[lane] * inv_all;
            let i23 = p01_arr[lane] * inv_all;
            inv_n[lane] = safe_n[4 + lane] * i01;
            inv_n[4 + lane] = safe_n[lane] * i01;
            inv_n[8 + lane] = safe_n[12 + lane] * i23;
            inv_n[12 + lane] = safe_n[8 + lane] * i23;
        }
    } else {
        for h_idx in 0..16usize {
            inv_n[h_idx] = 1.0 / safe_n[h_idx];
        }
    }
    let mut dirs = [[0.0f64; 3]; 16];
    for h_idx in 0..16usize {
        dirs[h_idx] = if n_ok[h_idx] {
            let inv = inv_n[h_idx];
            [wx[h_idx] * inv, wy[h_idx] * inv, wz[h_idx] * inv]
        } else {
            [1.0, 0.0, 0.0]
        };
    }
    dirs
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn render_compound_eye_fast(
    frame: &BodyFrame,
    ambient: [f64; 5],
    attenuation_per_m: f64,
    targets: &[OpticalTarget],
    occluders: &[TerrainOccluder],
    shot_noise_scale: f64,
    seed: u64,
    tick: u64,
    salt: u64,
    local_axes: &[[f64; 3]; 16],
    local_axes_x4: Option<&[[[f64; 4]; 3]; 4]>,
    enable_simd: bool,
    use_avx2: bool,
) -> ([f32; 16], [f64; 5]) {
    render_compound_eye_fast_premixed(
        frame,
        false,
        ambient,
        attenuation_per_m,
        targets,
        occluders,
        shot_noise_scale,
        draw_tick_mix(seed, tick),
        salt,
        local_axes,
        local_axes_x4,
        enable_simd,
        use_avx2,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn render_compound_eye_fast_premixed(
    frame: &BodyFrame,
    known_ortho: bool,
    ambient: [f64; 5],
    attenuation_per_m: f64,
    targets: &[OpticalTarget],
    occluders: &[TerrainOccluder],
    shot_noise_scale: f64,
    tick_mix: u64,
    salt: u64,
    local_axes: &[[f64; 3]; 16],
    local_axes_x4: Option<&[[[f64; 4]; 3]; 4]>,
    enable_simd: bool,
    use_avx2: bool,
) -> ([f32; 16], [f64; 5]) {
    let amb_default = [
        ambient[0] * 0.25,
        ambient[1] * 0.25,
        ambient[2] * 0.25,
        ambient[3] * 0.25,
        ambient[4] * 0.25,
    ];
    if occluders.is_empty() && targets.is_empty() {
        let base_intensity = amb_default.iter().sum::<f64>() / 5.0;
        let hexels = if shot_noise_scale > 0.0 && base_intensity > 0.0 {
            #[cfg(target_arch = "x86_64")]
            if enable_simd && use_avx2 {
                let base = draw_base_from_tick_mix(tick_mix, salt);
                // SAFETY: `use_avx2` verified AVX2 availability.
                let mut h_out = core::mem::MaybeUninit::uninit();
                unsafe {
                    finish_hexels_shot_noise_uniform_16_avx2_inner(
                        base_intensity,
                        shot_noise_scale,
                        base,
                        &mut h_out,
                    );
                    h_out.assume_init()
                }
            } else {
                let mut h_out = [base_intensity as f32; 16];
                let scale = shot_noise_scale * libm::sqrt(base_intensity);
                let base = draw_base_from_tick_mix(tick_mix, salt);
                for h_idx in 0..16 {
                    let (neg2_ln, cos_u2) = normal_noise_parts_pre(base, h_idx as u64 * 2 + 1);
                    let n = libm::sqrt(neg2_ln) * cos_u2;
                    h_out[h_idx] = (base_intensity + scale * n).max(0.0) as f32;
                }
                h_out
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut h_out = [base_intensity as f32; 16];
                let scale = shot_noise_scale * libm::sqrt(base_intensity);
                let base = draw_base_from_tick_mix(tick_mix, salt);
                for h_idx in 0..16 {
                    let (neg2_ln, cos_u2) = normal_noise_parts_pre(base, h_idx as u64 * 2 + 1);
                    let n = libm::sqrt(neg2_ln) * cos_u2;
                    h_out[h_idx] = (base_intensity + scale * n).max(0.0) as f32;
                }
                h_out
            }
        } else {
            [base_intensity as f32; 16]
        };
        let mut bands = [0.0f64; 5];
        for _ in 0..16 {
            for b in 0..5 {
                bands[b] += amb_default[b] / 16.0;
            }
        }
        return (hexels, bands);
    }

    #[cfg(target_arch = "x86_64")]
    if enable_simd && use_avx2 && occluders.len() <= 8 && targets.len() <= 8 {
        // SAFETY: caller verified `use_avx2` via `crate::simd4::avx2_available()`.
        let mut hexels = core::mem::MaybeUninit::uninit();
        let mut bands = core::mem::MaybeUninit::uninit();
        unsafe {
            render_compound_eye_4hex_avx2(
                frame,
                known_ortho,
                &ambient,
                &amb_default,
                attenuation_per_m,
                targets,
                occluders,
                local_axes,
                local_axes_x4,
                shot_noise_scale,
                tick_mix,
                salt,
                &mut hexels,
                &mut bands,
            );
            return (hexels.assume_init(), bands.assume_init());
        }
    }

    if enable_simd && occluders.len() <= 8 && targets.len() <= 8 {
        let mut occ_geom = [([0.0f64; 3], 0.0f64); 8];
        for (i, occ) in occluders.iter().enumerate() {
            let oc = sub3(frame.origin, occ.pos);
            occ_geom[i] = (oc, dot3(oc, oc) - occ.radius_m * occ.radius_m);
        }
        let mut tgt_geom = [([0.0f64; 3], 0.0f64); 8];
        for (j, tgt) in targets.iter().enumerate() {
            let oc = sub3(frame.origin, tgt.pos);
            tgt_geom[j] = (oc, dot3(oc, oc) - tgt.radius_m * tgt.radius_m);
        }
        let occ_slice = &occ_geom[..occluders.len()];
        let tgt_slice = &tgt_geom[..targets.len()];
        let mut hexels = [0.0f32; 16];
        let mut bands = [0.0f64; 5];
        let ray_dirs = compute_eye_ray_dirs_scalar(local_axes, frame);
        for (h_idx, &dir) in ray_dirs.iter().enumerate() {
            let mut best_t = f64::INFINITY;
            let mut win_occ: i8 = -1;
            let mut win_tgt: i8 = -1;
            for (i, &(oc, c_term)) in occ_slice.iter().enumerate() {
                let b = dot3(oc, dir);
                let disc = b * b - c_term;
                if disc >= 0.0 {
                    let sd = libm::sqrt(disc);
                    let t1 = -b - sd;
                    let tv = if t1 > 1e-6 {
                        t1
                    } else {
                        let t2 = -b + sd;
                        if t2 > 1e-6 { t2 } else { f64::INFINITY }
                    };
                    if tv < best_t {
                        best_t = tv;
                        win_occ = i as i8;
                        win_tgt = -1;
                    }
                }
            }
            for (j, &(oc, c_term)) in tgt_slice.iter().enumerate() {
                let b = dot3(oc, dir);
                let disc = b * b - c_term;
                if disc >= 0.0 {
                    let sd = libm::sqrt(disc);
                    let t1 = -b - sd;
                    let tv = if t1 > 1e-6 {
                        t1
                    } else {
                        let t2 = -b + sd;
                        if t2 > 1e-6 { t2 } else { f64::INFINITY }
                    };
                    if tv < best_t {
                        best_t = tv;
                        win_tgt = j as i8;
                    }
                }
            }
            let hit_radiance = if win_tgt >= 0 {
                let tgt = &targets[win_tgt as usize];
                let att = libm::exp(-attenuation_per_m * best_t);
                [
                    (ambient[0] * tgt.reflectance[0] + tgt.biolum[0]) * att,
                    (ambient[1] * tgt.reflectance[1] + tgt.biolum[1]) * att,
                    (ambient[2] * tgt.reflectance[2] + tgt.biolum[2]) * att,
                    (ambient[3] * tgt.reflectance[3] + tgt.biolum[3]) * att,
                    (ambient[4] * tgt.reflectance[4] + tgt.biolum[4]) * att,
                ]
            } else if win_occ >= 0 {
                let occ = &occluders[win_occ as usize];
                let att = libm::exp(-attenuation_per_m * best_t);
                [
                    ambient[0] * occ.albedo[0] * att,
                    ambient[1] * occ.albedo[1] * att,
                    ambient[2] * occ.albedo[2] * att,
                    ambient[3] * occ.albedo[3] * att,
                    ambient[4] * occ.albedo[4] * att,
                ]
            } else {
                amb_default
            };
            let mut intensity = hit_radiance.iter().sum::<f64>() / 5.0;
            if shot_noise_scale > 0.0 && intensity > 0.0 {
                let base = draw_base_from_tick_mix(tick_mix, salt);
                let (neg2_ln, cos_u2) = normal_noise_parts_pre(base, h_idx as u64 * 2 + 1);
                let n = libm::sqrt(neg2_ln) * cos_u2;
                intensity = (intensity + shot_noise_scale * libm::sqrt(intensity) * n).max(0.0);
            }
            hexels[h_idx] = intensity as f32;
            for b in 0..5 {
                bands[b] += hit_radiance[b] / 16.0;
            }
        }
        return (hexels, bands);
    }

    let local_axes = hexel_axes_table();
    let mut hexels = [0.0f32; 16];
    let mut bands = [0.0f64; 5];
    let ray_dirs = compute_eye_ray_dirs_scalar(local_axes, frame);
    for (h_idx, &dir) in ray_dirs.iter().enumerate() {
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
            let base = draw_base_from_tick_mix(tick_mix, salt);
            let (neg2_ln, cos_u2) = normal_noise_parts_pre(base, h_idx as u64 * 2 + 1);
            let n = libm::sqrt(neg2_ln) * cos_u2;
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
    let p = power.max(0.0);
    let a = absorption.max(0.0);
    let d = obstruction_db.max(0.0);
    let r = r.max(1e-4);
    let h = depth.max(1e-4);
    if p == 0.0 && a.is_finite() && d.is_finite() && r.is_finite() && h.is_finite() {
        return p;
    }
    let area = 4.0 * std::f64::consts::PI * r * r.min(h);
    let mut out = p / area;
    if a != 0.0 || !r.is_finite() {
        out *= libm::exp(-a * r);
    }
    if d != 0.0 {
        out *= libm::pow(10.0, -d / 10.0);
    }
    out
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
    let r = crate::sqrt_nonneg_exact(dot3(r_vec, r_vec)).max(1e-4);
    let r_hat = [r_vec[0] / r, r_vec[1] / r, r_vec[2] / r];
    let p_dot_r = dot3(dipole_moment, r_hat);
    let inv_r3 = 1.0 / (r * r * r);
    let e_world = std::array::from_fn::<f64, 3, _>(|d| {
        (3.0 * p_dot_r * r_hat[d] - dipole_moment[d]) * inv_r3
    });
    listener.world_to_local(e_world)
}

/// Planetary 3D geomagnetic dipole vector in world coordinates `B(x_hat) = B0 * (3 (m.x) x - m)`.
#[inline]
pub(crate) fn geomagnetic_world_field(
    unit_sphere_pos: [f64; 3],
    dipole_axis: [f64; 3],
    b0_tesla: f64,
) -> [f64; 3] {
    let x = normalize3(unit_sphere_pos);
    let m = normalize3(dipole_axis);
    let m_dot_x = dot3(m, x);
    std::array::from_fn::<f64, 3, _>(|d| b0_tesla * (3.0 * m_dot_x * x[d] - m[d]))
}

/// Planetary 3D geomagnetic dipole field `B(x_hat) = B0 * (3 (m.x) x - m)` projected into
/// the organism's body-local `(forward, right, up)` frame (for zero-GPS magnetosome navigation).
pub fn geomagnetic_body_frame(
    unit_sphere_pos: [f64; 3],
    dipole_axis: [f64; 3],
    b0_tesla: f64,
    body_frame: &BodyFrame,
) -> [f64; 3] {
    body_frame.world_to_local(geomagnetic_world_field(
        unit_sphere_pos,
        dipole_axis,
        b0_tesla,
    ))
}

// Re-export legacy Predictor wrapper from `brain.rs` for backward compatibility.
pub use crate::brain::Predictor;

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::draw;

    #[test]
    fn draw_base_sub_matches_protocol_draw_exact() {
        for i in 0..1000u64 {
            let seed = i.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(7);
            let tick = i.wrapping_mul(17);
            let id = i.wrapping_mul(31).wrapping_add(3);
            let sub = i % 37;
            let b = draw_base(seed, tick, id);
            assert_eq!(draw_sub(b, sub), draw(seed, tick, id, sub));
        }
    }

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

    #[test]
    fn compound_eye_avx2_0ulp_parity_with_scalar() {
        let frame = BodyFrame {
            origin: [0.15, -0.22, -2.5],
            forward: normalize3([0.8, 0.5, 0.1]),
            right: normalize3([0.5, -0.8, 0.0]),
            up: normalize3([-0.08, 0.05, 0.99]),
        };
        let ambient = [0.12, 0.45, 0.52, 0.35, 0.18];
        let targets = [
            OpticalTarget {
                pos: [0.95, 0.25, -2.42],
                radius_m: 0.28,
                reflectance: [0.3, 0.7, 0.6, 0.2, 0.1],
                biolum: [0.0, 0.05, 0.12, 0.0, 0.0],
            },
            OpticalTarget {
                pos: [1.4, -0.35, -2.55],
                radius_m: 0.40,
                reflectance: [0.2, 0.5, 0.8, 0.4, 0.2],
                biolum: [0.0; 5],
            },
        ];
        let occluders = [TerrainOccluder {
            pos: [1.1, 0.0, -2.48],
            radius_m: 0.22,
            albedo: [0.14; 5],
        }];
        let (h_sc, b_sc) = render_compound_eye_mode(
            &frame,
            ambient,
            0.15,
            &targets,
            &occluders,
            0.005,
            42,
            17,
            99,
            crate::SimdMode::Scalar,
        );
        let (h_av, b_av) = render_compound_eye_mode(
            &frame,
            ambient,
            0.15,
            &targets,
            &occluders,
            0.005,
            42,
            17,
            99,
            crate::SimdMode::Avx2,
        );
        for i in 0..16 {
            assert_eq!(h_sc[i].to_bits(), h_av[i].to_bits(), "hexel[{i}] mismatch");
        }
        for b in 0..5 {
            assert_eq!(b_sc[b].to_bits(), b_av[b].to_bits(), "band[{b}] mismatch");
        }

        // Empty targets/occluders & behind-viewer spheres must also match 0 ULP.
        let (h_sc0, b_sc0) = render_compound_eye_mode(
            &frame, ambient, 0.15, &[], &[], 0.005, 42, 17, 99, crate::SimdMode::Scalar,
        );
        let (h_av0, b_av0) = render_compound_eye_mode(
            &frame, ambient, 0.15, &[], &[], 0.005, 42, 17, 99, crate::SimdMode::Avx2,
        );
        for i in 0..16 {
            assert_eq!(h_sc0[i].to_bits(), h_av0[i].to_bits(), "empty hexel[{i}] mismatch");
        }
        for b in 0..5 {
            assert_eq!(b_sc0[b].to_bits(), b_av0[b].to_bits(), "empty band[{b}] mismatch");
        }
        let behind = [OpticalTarget {
            pos: [
                frame.origin[0] - 2.0 * frame.forward[0],
                frame.origin[1] - 2.0 * frame.forward[1],
                frame.origin[2] - 2.0 * frame.forward[2],
            ],
            radius_m: 0.35,
            reflectance: [0.9; 5],
            biolum: [0.5; 5],
        }];
        let (h_sc_b, b_sc_b) = render_compound_eye_mode(
            &frame, ambient, 0.15, &behind, &[], 0.005, 42, 17, 99, crate::SimdMode::Scalar,
        );
        let (h_av_b, b_av_b) = render_compound_eye_mode(
            &frame, ambient, 0.15, &behind, &[], 0.005, 42, 17, 99, crate::SimdMode::Avx2,
        );
        for i in 0..16 {
            assert_eq!(h_sc_b[i].to_bits(), h_av_b[i].to_bits(), "behind hexel[{i}] mismatch");
        }
        for b in 0..5 {
            assert_eq!(b_sc_b[b].to_bits(), b_av_b[b].to_bits(), "behind band[{b}] mismatch");
        }
    }

    #[test]
    fn compound_eye_signed_zero_scalar_vs_avx2_parity() {
        let frame = BodyFrame::default();
        let neg_zero_amb = [-0.0f64; 5];
        let behind_small = [OpticalTarget {
            pos: [
                frame.origin[0] - 5.0 * frame.forward[0],
                frame.origin[1] - 5.0 * frame.forward[1],
                frame.origin[2] - 5.0 * frame.forward[2],
            ],
            radius_m: 0.1,
            reflectance: [0.5; 5],
            biolum: [0.0; 5],
        }];
        let (h_sc_cull, b_sc_cull) = render_compound_eye_mode(
            &frame, neg_zero_amb, 0.15, &behind_small, &[], 0.0, 42, 17, 99, crate::SimdMode::Scalar,
        );
        let (h_av_cull, b_av_cull) = render_compound_eye_mode(
            &frame, neg_zero_amb, 0.15, &behind_small, &[], 0.0, 42, 17, 99, crate::SimdMode::Avx2,
        );
        for i in 0..16 {
            assert_eq!(h_sc_cull[i].to_bits(), (-0.0f32).to_bits());
            assert_eq!(h_sc_cull[i].to_bits(), h_av_cull[i].to_bits(), "cull hexel[{i}]");
        }
        for b in 0..5 {
            assert_eq!(b_sc_cull[b].to_bits(), b_av_cull[b].to_bits(), "cull band[{b}]");
        }

        // Empty lists with `-0.0` ambient.
        let (h_sc_e, b_sc_e) = render_compound_eye_mode(
            &frame, neg_zero_amb, 0.15, &[], &[], 0.0, 42, 17, 99, crate::SimdMode::Scalar,
        );
        let (h_av_e, b_av_e) = render_compound_eye_mode(
            &frame, neg_zero_amb, 0.15, &[], &[], 0.0, 42, 17, 99, crate::SimdMode::Avx2,
        );
        for i in 0..16 {
            assert_eq!(h_sc_e[i].to_bits(), h_av_e[i].to_bits(), "empty -0 hexel[{i}]");
        }
        for b in 0..5 {
            assert_eq!(b_sc_e[b].to_bits(), b_av_e[b].to_bits(), "empty -0 band[{b}]");
        }

        // In-FOV target + occluder producing `-0.0` radiance on hit rays and `-0.0` on miss rays.
        let zero_tgt = [OpticalTarget {
            pos: [
                frame.origin[0] + 2.0 * frame.forward[0],
                frame.origin[1] + 2.0 * frame.forward[1],
                frame.origin[2] + 2.0 * frame.forward[2],
            ],
            radius_m: 0.4,
            reflectance: [0.5; 5],
            biolum: [-0.0; 5],
        }];
        let zero_occ = [TerrainOccluder {
            pos: [
                frame.origin[0] + 3.0 * frame.forward[0] + 1.0 * frame.right[0],
                frame.origin[1] + 3.0 * frame.forward[1] + 1.0 * frame.right[1],
                frame.origin[2] + 3.0 * frame.forward[2] + 1.0 * frame.right[2],
            ],
            radius_m: 0.4,
            albedo: [0.5; 5],
        }];
        let (h_sc_h, b_sc_h) = render_compound_eye_mode(
            &frame, neg_zero_amb, 0.15, &zero_tgt, &zero_occ, 0.0, 42, 17, 99, crate::SimdMode::Scalar,
        );
        let (h_av_h, b_av_h) = render_compound_eye_mode(
            &frame, neg_zero_amb, 0.15, &zero_tgt, &zero_occ, 0.0, 42, 17, 99, crate::SimdMode::Avx2,
        );
        for i in 0..16 {
            assert_eq!(h_sc_h[i].to_bits(), h_av_h[i].to_bits(), "hit -0 hexel[{i}]");
        }
        for b in 0..5 {
            assert_eq!(b_sc_h[b].to_bits(), b_av_h[b].to_bits(), "hit -0 band[{b}]");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn draw_sub_u53_f64x4_matches_scalar_exact() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let bases = [
            0u64,
            1u64,
            u64::MAX,
            0x9e37_79b9_7f4a_7c15u64,
            0xffff_ffff_ffff_f800u64,
            draw_base(42, 17, 99),
        ];
        for (bi, &base) in bases.iter().enumerate() {
            for k in 0..450usize {
                let s0 = (k as u64).wrapping_mul(0x517c_c1b7_2722_0a95).wrapping_add(bi as u64);
                let subs = [s0, s0.wrapping_add(1), s0.wrapping_add(17), s0 ^ 0xffff_ffff_0000_0001];
                let got = unsafe { draw_sub_u53_f64x4(base, subs).to_array() };
                for lane in 0..4usize {
                    let expected = (draw_sub(base, subs[lane]) >> 11) as f64;
                    assert_eq!(
                        got[lane].to_bits(),
                        expected.to_bits(),
                        "mismatch base={base:#x} sub={:#x} got={} exp={}",
                        subs[lane],
                        got[lane],
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn acoustic_intensity_preserves_signed_zero_sign_bit() {
        let p_neg = (-0.0_f64).max(0.0);
        let denom = 4.0 * std::f64::consts::PI * 1.0 * 1.0;
        let expected_neg = p_neg / denom;
        let got_neg = acoustic_intensity(-0.0, 1.0, 5.0, 0.0, 0.0);
        assert_eq!(got_neg.to_bits(), expected_neg.to_bits());
        assert_eq!(acoustic_intensity(0.0, 1.0, 5.0, 0.0, 0.0).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn senses_all_miss_and_packed_spheres_0ulp_parity() {
        let ortho_frames = [
            BodyFrame::default(),
            BodyFrame {
                origin: [1.25, -2.5, 0.75],
                forward: [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0],
                right: [6.0 / 7.0, 2.0 / 7.0, -3.0 / 7.0],
                up: [-3.0 / 7.0, 6.0 / 7.0, -2.0 / 7.0],
            },
        ];
        let yaw = 0.73f64;
        let cy = libm::cos(yaw);
        let sy = libm::sin(yaw);
        let pitch = -0.31f64;
        let cp = libm::cos(pitch);
        let sp = libm::sin(pitch);
        let trig_frame = BodyFrame {
            origin: [-0.4, 3.1, -1.2],
            forward: [cy * cp, sy * cp, sp],
            right: [-sy, cy, 0.0],
            up: [-cy * sp, -sy * sp, cp],
        };
        let skewed_frame = BodyFrame {
            origin: [0.5, -0.5, 0.25],
            forward: [1.3, 0.4, -0.2],
            right: [-0.1, 0.9, 0.3],
            up: [0.05, -0.2, 1.4],
        };

        let all_behind_targets = vec![
            OpticalTarget {
                pos: [
                    ortho_frames[1].origin[0] - 5.0 * ortho_frames[1].forward[0],
                    ortho_frames[1].origin[1] - 5.0 * ortho_frames[1].forward[1],
                    ortho_frames[1].origin[2] - 5.0 * ortho_frames[1].forward[2],
                ],
                radius_m: 0.4,
                reflectance: [0.7, 0.3, 0.2, 0.8, 0.1],
                biolum: [0.0, 0.5, 0.1, 0.0, 0.2],
            },
            OpticalTarget {
                pos: [100.0, 100.0, 100.0],
                radius_m: 0.1,
                reflectance: [0.2, 0.4, 0.6, 0.8, 0.5],
                biolum: [0.1; 5],
            },
        ];
        let all_behind_occ = vec![TerrainOccluder {
            pos: [
                ortho_frames[1].origin[0] - 3.0 * ortho_frames[1].forward[0],
                ortho_frames[1].origin[1] - 3.0 * ortho_frames[1].forward[1],
                ortho_frames[1].origin[2] - 3.0 * ortho_frames[1].forward[2],
            ],
            radius_m: 0.5,
            albedo: [0.2, 0.25, 0.3, 0.15, 0.1],
        }];

        let multi_targets = vec![
            OpticalTarget {
                pos: [
                    ortho_frames[1].origin[0] + 2.2 * ortho_frames[1].forward[0] + 0.3 * ortho_frames[1].right[0],
                    ortho_frames[1].origin[1] + 2.2 * ortho_frames[1].forward[1] + 0.3 * ortho_frames[1].right[1],
                    ortho_frames[1].origin[2] + 2.2 * ortho_frames[1].forward[2] + 0.3 * ortho_frames[1].right[2],
                ],
                radius_m: 0.45,
                reflectance: [0.8, 0.5, 0.2, 0.9, 0.3],
                biolum: [0.05, 0.15, 0.35, 0.0, 0.1],
            },
            OpticalTarget {
                pos: [
                    ortho_frames[1].origin[0] + 3.5 * ortho_frames[1].forward[0] - 0.9 * ortho_frames[1].right[0] + 0.4 * ortho_frames[1].up[0],
                    ortho_frames[1].origin[1] + 3.5 * ortho_frames[1].forward[1] - 0.9 * ortho_frames[1].right[1] + 0.4 * ortho_frames[1].up[1],
                    ortho_frames[1].origin[2] + 3.5 * ortho_frames[1].forward[2] - 0.9 * ortho_frames[1].right[2] + 0.4 * ortho_frames[1].up[2],
                ],
                radius_m: 0.65,
                reflectance: [0.3, 0.7, 0.8, 0.2, 0.6],
                biolum: [0.0, 0.0, 0.2, 0.4, 0.0],
            },
            OpticalTarget {
                pos: [
                    ortho_frames[1].origin[0] + 1.4 * ortho_frames[1].forward[0],
                    ortho_frames[1].origin[1] + 1.4 * ortho_frames[1].forward[1],
                    ortho_frames[1].origin[2] + 1.4 * ortho_frames[1].forward[2],
                ],
                radius_m: 0.2,
                reflectance: [0.1, 0.9, 0.4, 0.3, 0.7],
                biolum: [0.2, 0.0, 0.0, 0.1, 0.3],
            },
        ];
        let multi_occ = vec![
            TerrainOccluder {
                pos: [
                    ortho_frames[1].origin[0] + 1.8 * ortho_frames[1].forward[0] + 0.25 * ortho_frames[1].right[0],
                    ortho_frames[1].origin[1] + 1.8 * ortho_frames[1].forward[1] + 0.25 * ortho_frames[1].right[1],
                    ortho_frames[1].origin[2] + 1.8 * ortho_frames[1].forward[2] + 0.25 * ortho_frames[1].right[2],
                ],
                radius_m: 0.35,
                albedo: [0.35, 0.28, 0.22, 0.18, 0.12],
            },
            TerrainOccluder {
                pos: [
                    ortho_frames[1].origin[0] + 4.0 * ortho_frames[1].forward[0] + 1.1 * ortho_frames[1].right[0],
                    ortho_frames[1].origin[1] + 4.0 * ortho_frames[1].forward[1] + 1.1 * ortho_frames[1].right[1],
                    ortho_frames[1].origin[2] + 4.0 * ortho_frames[1].forward[2] + 1.1 * ortho_frames[1].right[2],
                ],
                radius_m: 0.7,
                albedo: [0.4, 0.3, 0.2, 0.1, 0.05],
            },
        ];

        let ambient = [0.64, 0.52, 0.38, 0.85, 0.19];
        let seed = 0x5EED_C0DE_0011_2233u64;
        let tick = 17_409u64;
        let salt = 42u64;
        let tick_mix = draw_tick_mix(seed, tick);
        let axes = hexel_axes_table();
        let axes_x4 = Some(hexel_axes_x4_table());

        let scenarios: [(&str, &BodyFrame, bool, &[OpticalTarget], &[TerrainOccluder], f64); 8] = [
            ("empty_no_noise", &ortho_frames[0], true, &[], &[], 0.0),
            ("empty_noise", &ortho_frames[1], true, &[], &[], 0.18),
            ("all_miss_no_noise", &ortho_frames[1], true, &all_behind_targets, &all_behind_occ, 0.0),
            ("all_miss_noise", &ortho_frames[1], false, &all_behind_targets, &all_behind_occ, 0.14),
            ("multi_ortho_true", &ortho_frames[1], true, &multi_targets, &multi_occ, 0.12),
            ("multi_ortho_false", &ortho_frames[1], false, &multi_targets, &multi_occ, 0.12),
            ("multi_trig_ortho", &trig_frame, false, &multi_targets, &multi_occ, 0.09),
            ("multi_skewed_false", &skewed_frame, false, &multi_targets, &multi_occ, 0.11),
        ];

        for (name, frame, known_ortho, tgts, occs, shot) in scenarios {
            let (exp_h, exp_b) = render_compound_eye_mode(
                frame,
                ambient,
                0.15,
                tgts,
                occs,
                shot,
                seed,
                tick,
                salt,
                crate::SimdMode::Scalar,
            );
            let (got_h, got_b) = render_compound_eye_fast_premixed(
                frame,
                known_ortho,
                ambient,
                0.15,
                tgts,
                occs,
                shot,
                tick_mix,
                salt,
                axes,
                axes_x4,
                true,
                true,
            );
            for i in 0..16 {
                assert_eq!(
                    got_h[i].to_bits(),
                    exp_h[i].to_bits(),
                    "hexel[{i}] 0-ULP mismatch in scenario {name}"
                );
            }
            for b in 0..5 {
                assert_eq!(
                    got_b[b].to_bits(),
                    exp_b[b].to_bits(),
                    "band[{b}] 0-ULP mismatch in scenario {name}"
                );
            }
        }
    }
}
