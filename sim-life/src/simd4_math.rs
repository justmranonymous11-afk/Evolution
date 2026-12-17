//! Exact 0-ULP bit-identical 4-wide AVX2 transcendentals matching `libm 0.2.16`
//! (`log`, `cos` on `[0, TAU]`, `exp`, `atan`, `atan2`) with strictly NO FMA instructions.

use core::arch::x86_64::*;

use crate::simd4::F64x4;

#[cold]
#[inline(never)]
fn log_x4_fallback_cold(xs: [f64; 4], out: &mut [f64; 4]) {
    for lane in 0..4usize {
        out[lane] = libm::log(xs[lane]);
    }
}

/// Bit-exact 4-wide `libm::log` in AVX2 (`x: F64x4`).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn log_x4_exact(x: F64x4) -> F64x4 {
    let min_norm = F64x4::splat(f64::from_bits(0x0010_0000_0000_0000));
    let inf = F64x4::splat(f64::INFINITY);
    let one = F64x4::splat(1.0);
    let fast_ok = x.vge(min_norm).vand(x.vlt(inf)).vand(x.vne(one));
    if fast_ok.movemask() != 15 {
        let mut out = [0.0f64; 4];
        log_x4_fallback_cold(x.to_array(), &mut out);
        return F64x4::load_unaligned(&out);
    }

    let ui = _mm256_castpd_si256(x.0);
    let ui_adj = _mm256_add_epi64(ui, _mm256_set1_epi64x(0x0009_5f62_0000_0000u64 as i64));
    let u_exp = _mm256_srli_epi64::<52>(ui_adj);
    let dk = F64x4(_mm256_castsi256_pd(_mm256_or_si256(
        u_exp,
        _mm256_set1_epi64x(0x4330_0000_0000_0000u64 as i64),
    )))
    .vsub(F64x4::splat(f64::from_bits(0x4330_0000_0000_0000) + 1023.0));
    let ui_red = _mm256_add_epi64(
        _mm256_and_si256(ui_adj, _mm256_set1_epi64x(0x000f_ffff_ffff_ffffu64 as i64)),
        _mm256_set1_epi64x(0x3fe6_a09e_0000_0000u64 as i64),
    );
    let xr = F64x4(_mm256_castsi256_pd(ui_red));

    let half = F64x4::splat(0.5);
    let two = F64x4::splat(2.0);
    let ln2_hi = F64x4::splat(6.93147180369123816490e-01);
    let ln2_lo = F64x4::splat(1.90821492927058770002e-10);
    let lg1 = F64x4::splat(6.666666666666735130e-01);
    let lg2 = F64x4::splat(3.999999999940941908e-01);
    let lg3 = F64x4::splat(2.857142874366239149e-01);
    let lg4 = F64x4::splat(2.222219843214978396e-01);
    let lg5 = F64x4::splat(1.818357216161805012e-01);
    let lg6 = F64x4::splat(1.531383769920937332e-01);
    let lg7 = F64x4::splat(1.479819860511658591e-01);

    let f = xr.vsub(one);
    let hfsq = half.vmul(f).vmul(f);
    let s = f.vdiv(two.vadd(f));
    let z = s.vmul(s);
    let w = z.vmul(z);
    let t1 = w.vmul(lg2.vadd(w.vmul(lg4.vadd(w.vmul(lg6)))));
    let t2 = z.vmul(lg1.vadd(w.vmul(lg3.vadd(w.vmul(lg5.vadd(w.vmul(lg7)))))));
    let r = t2.vadd(t1);
    s.vmul(hfsq.vadd(r))
        .vadd(dk.vmul(ln2_lo))
        .vsub(hfsq)
        .vadd(f)
        .vadd(dk.vmul(ln2_hi))
}

#[cold]
#[inline(never)]
pub(crate) fn cos_x4_fallback_cold(xs: [f64; 4], bad_m: i32, out: &mut [f64; 4]) {
    for lane in 0..4usize {
        if (bad_m & (1 << lane)) != 0 {
            out[lane] = libm::cos(xs[lane]);
        }
    }
}

/// Bit-exact 4-wide `libm::cos` over `[0, 9*pi/4]` (covers `[0, TAU]` in Box-Muller) in AVX2.
macro_rules! cos_0_tau_x4_eval {
    ($x:expr) => {{
        #[allow(unused_imports)]
        use core::arch::x86_64::*;
        #[allow(unused_imports)]
        use crate::simd4::F64x4;

        let x: F64x4 = $x;
        let lo_bound = F64x4::splat(f64::from_bits(0x3e46_a09e_0000_0000));
        let hi_bound = F64x4::splat(f64::from_bits(0x401c_463b_ffff_ffff));
        let ui = _mm256_castpd_si256(x.0);
        let hi = _mm256_srli_epi64::<32>(ui);
        let c0 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x3ff9_21fb));
        let c1 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4009_21fb));
        let c2 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4012_d97c));
        let c3 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4019_21fb));
        let canc_v = F64x4(_mm256_castsi256_pd(_mm256_or_si256(
            _mm256_or_si256(c0, c1),
            _mm256_or_si256(c2, c3),
        )));
        let dom_ok = x.vge(lo_bound).vand(x.vle(hi_bound));
        let fast_ok = F64x4(_mm256_andnot_pd(canc_v.0, dom_ok.0));
        let bad_m = (!fast_ok.movemask()) & 15;
        if bad_m == 15 {
            let mut out = [0.0f64; 4];
            crate::simd4_math::cos_x4_fallback_cold(x.to_array(), 15, &mut out);
            F64x4::load_unaligned(&out)
        } else {
            let xv = if bad_m != 0 {
                F64x4::vselect(fast_ok, x, F64x4::splat(0.5))
            } else {
                x
            };

            let m1 = xv.vgt(F64x4::splat(f64::from_bits(0x3fe9_21fb_ffff_ffff)));
            let m2 = xv.vgt(F64x4::splat(f64::from_bits(0x4002_d97c_ffff_ffff)));
            let m3 = xv.vgt(F64x4::splat(f64::from_bits(0x400f_6a7a_ffff_ffff)));
            let m4 = xv.vgt(F64x4::splat(f64::from_bits(0x4015_fdbc_ffff_ffff)));

            let zero = F64x4::splat(0.0);
            let one = F64x4::splat(1.0);
            let half = F64x4::splat(0.5);
            let pio2_1 = F64x4::splat(1.57079632673412561417e+00);
            let pio2_1t = F64x4::splat(6.07710050650619224932e-11);

            let fn_v = F64x4::vselect(m1, one, zero)
                .vadd(F64x4::vselect(m2, one, zero))
                .vadd(F64x4::vselect(m3, one, zero))
                .vadd(F64x4::vselect(m4, one, zero));
            let k_p1 = fn_v.vmul(pio2_1);
            let k_p1t = fn_v.vmul(pio2_1t);
            let z = xv.vsub(k_p1);
            let y0 = z.vsub(k_p1t);
            let y1 = z.vsub(y0).vsub(k_p1t);

            let zz = y0.vmul(y0);
            let ww = zz.vmul(zz);

            let kc1 = F64x4::splat(4.16666666666666019037e-02);
            let kc2 = F64x4::splat(-1.38888888888741095749e-03);
            let kc3 = F64x4::splat(2.48015872894767294178e-05);
            let kc4 = F64x4::splat(-2.75573143513906633035e-07);
            let kc5 = F64x4::splat(2.08757232129817482790e-09);
            let kc6 = F64x4::splat(-1.13596475577881948265e-11);
            let rc = zz
                .vmul(kc1.vadd(zz.vmul(kc2.vadd(zz.vmul(kc3)))))
                .vadd(ww.vmul(ww).vmul(kc4.vadd(zz.vmul(kc5.vadd(zz.vmul(kc6))))));
            let hz = half.vmul(zz);
            let wc = one.vsub(hz);
            let cv = wc.vadd(one.vsub(wc).vsub(hz).vadd(zz.vmul(rc).vsub(y0.vmul(y1))));

            let ks1 = F64x4::splat(-1.66666666666666324348e-01);
            let ks2 = F64x4::splat(8.33333333332248946124e-03);
            let ks3 = F64x4::splat(-1.98412698298579493134e-04);
            let ks4 = F64x4::splat(2.75573137070700676789e-06);
            let ks5 = F64x4::splat(-2.50507602534068634195e-08);
            let ks6 = F64x4::splat(1.58969099521155010221e-10);
            let rs = ks2
                .vadd(zz.vmul(ks3.vadd(zz.vmul(ks4))))
                .vadd(zz.vmul(ww).vmul(ks5.vadd(zz.vmul(ks6))));
            let vv = zz.vmul(y0);
            let sv = y0.vsub(
                zz.vmul(half.vmul(y1).vsub(vv.vmul(rs)))
                    .vsub(y1)
                    .vsub(vv.vmul(ks1)),
            );

            let use_sin = m1.vxor(m2).vor(m3.vxor(m4));
            let neg_mask = m1.vxor(m3);
            let mag = F64x4::vselect(use_sin, sv, cv);
            let mut res = F64x4::vselect(neg_mask, mag.vneg(), mag);

            if bad_m != 0 {
                let mut out = res.to_array();
                crate::simd4_math::cos_x4_fallback_cold(x.to_array(), bad_m, &mut out);
                res = F64x4::load_unaligned(&out);
            }
            res
        }
    }};
}
pub(crate) use cos_0_tau_x4_eval;

/// Bit-exact 4-wide `libm::cos` over `[0, 9*pi/4]` (covers `[0, TAU]` in Box-Muller) in AVX2.
#[cfg(test)]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn cos_0_tau_x4_exact(x: F64x4) -> F64x4 {
    cos_0_tau_x4_eval!(x)
}

/// Bit-exact 4-wide `libm::cos` over `|x| in [0, 9*pi/4]` (signed symmetric) in AVX2 (`x: F64x4`).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn cos_sym_x4_exact(x: F64x4) -> F64x4 {
    let ax = x.vabs();
    let res = cos_0_tau_x4_eval!(ax);
    let fin_m = x.vis_finite().movemask();
    if fin_m != 15 {
        let mut out = res.to_array();
        cos_x4_fallback_cold(x.to_array(), (!fin_m) & 15, &mut out);
        return F64x4::load_unaligned(&out);
    }
    res
}

#[cold]
#[inline(never)]
fn sincos_x4_fallback_cold(
    xs: [f64; 4],
    bad_m: i32,
    s_out: &mut [f64; 4],
    c_out: &mut [f64; 4],
) {
    for lane in 0..4usize {
        if (bad_m & (1 << lane)) != 0 {
            let (s, c) = libm::sincos(xs[lane]);
            s_out[lane] = s;
            c_out[lane] = c;
        }
    }
}

/// Bit-exact 4-wide `(libm::sin(x), libm::cos(x))` on `[0, TAU]` in AVX2 (`x: F64x4`).
/// Falls back per bad lane to `libm::sincos` near multiples of `PI/2`, outside `[lo_bound, hi_bound]`,
/// or on NaN/Inf/signed-zero.
macro_rules! sincos_0_tau_x4_eval {
    ($x:expr) => {{
        let x: F64x4 = $x;
        let lo_bound = F64x4::splat(f64::from_bits(0x3e46_a09e_0000_0000));
        let hi_bound = F64x4::splat(f64::from_bits(0x401c_463b_ffff_ffff));
        let ui = _mm256_castpd_si256(x.0);
        let hi = _mm256_srli_epi64::<32>(ui);
        let c0 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x3ff9_21fb));
        let c1 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4009_21fb));
        let c2 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4012_d97c));
        let c3 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4019_21fb));
        let canc_v = F64x4(_mm256_castsi256_pd(_mm256_or_si256(
            _mm256_or_si256(c0, c1),
            _mm256_or_si256(c2, c3),
        )));
        let dom_ok = x.vge(lo_bound).vand(x.vle(hi_bound));
        let fast_ok = F64x4(_mm256_andnot_pd(canc_v.0, dom_ok.0));
        let bad_m = (!fast_ok.movemask()) & 15;
        if bad_m == 15 {
            let mut sout = [0.0f64; 4];
            let mut cout = [0.0f64; 4];
            sincos_x4_fallback_cold(x.to_array(), 15, &mut sout, &mut cout);
            (F64x4::load_unaligned(&sout), F64x4::load_unaligned(&cout))
        } else {
            let xv = if bad_m != 0 {
                F64x4::vselect(fast_ok, x, F64x4::splat(0.5))
            } else {
                x
            };

            let m1 = xv.vgt(F64x4::splat(f64::from_bits(0x3fe9_21fb_ffff_ffff)));
            let m2 = xv.vgt(F64x4::splat(f64::from_bits(0x4002_d97c_ffff_ffff)));
            let m3 = xv.vgt(F64x4::splat(f64::from_bits(0x400f_6a7a_ffff_ffff)));
            let m4 = xv.vgt(F64x4::splat(f64::from_bits(0x4015_fdbc_ffff_ffff)));

            let zero = F64x4::splat(0.0);
            let one = F64x4::splat(1.0);
            let half = F64x4::splat(0.5);
            let pio2_1 = F64x4::splat(1.57079632673412561417e+00);
            let pio2_1t = F64x4::splat(6.07710050650619224932e-11);

            let fn_v = F64x4::vselect(m1, one, zero)
                .vadd(F64x4::vselect(m2, one, zero))
                .vadd(F64x4::vselect(m3, one, zero))
                .vadd(F64x4::vselect(m4, one, zero));
            let k_p1 = fn_v.vmul(pio2_1);
            let k_p1t = fn_v.vmul(pio2_1t);
            let z = xv.vsub(k_p1);
            let y0 = z.vsub(k_p1t);
            let y1 = z.vsub(y0).vsub(k_p1t);

            let zz = y0.vmul(y0);
            let ww = zz.vmul(zz);

            let kc1 = F64x4::splat(4.16666666666666019037e-02);
            let kc2 = F64x4::splat(-1.38888888888741095749e-03);
            let kc3 = F64x4::splat(2.48015872894767294178e-05);
            let kc4 = F64x4::splat(-2.75573143513906633035e-07);
            let kc5 = F64x4::splat(2.08757232129817482790e-09);
            let kc6 = F64x4::splat(-1.13596475577881948265e-11);
            let rc = zz
                .vmul(kc1.vadd(zz.vmul(kc2.vadd(zz.vmul(kc3)))))
                .vadd(ww.vmul(ww).vmul(kc4.vadd(zz.vmul(kc5.vadd(zz.vmul(kc6))))));
            let hz = half.vmul(zz);
            let wc = one.vsub(hz);
            let cv = wc.vadd(one.vsub(wc).vsub(hz).vadd(zz.vmul(rc).vsub(y0.vmul(y1))));

            let ks1 = F64x4::splat(-1.66666666666666324348e-01);
            let ks2 = F64x4::splat(8.33333333332248946124e-03);
            let ks3 = F64x4::splat(-1.98412698298579493134e-04);
            let ks4 = F64x4::splat(2.75573137070700676789e-06);
            let ks5 = F64x4::splat(-2.50507602534068634195e-08);
            let ks6 = F64x4::splat(1.58969099521155010221e-10);
            let rs = ks2
                .vadd(zz.vmul(ks3.vadd(zz.vmul(ks4))))
                .vadd(zz.vmul(ww).vmul(ks5.vadd(zz.vmul(ks6))));
            let vv = zz.vmul(y0);
            let sv = y0.vsub(
                zz.vmul(half.vmul(y1).vsub(vv.vmul(rs)))
                    .vsub(y1)
                    .vsub(vv.vmul(ks1)),
            );
            let sv_k0 = y0.vadd(vv.vmul(ks1.vadd(zz.vmul(rs))));

            let odd_k = m1.vxor(m2).vor(m3.vxor(m4));
            let cos_neg = m1.vxor(m3);
            let sin_neg = m2.vxor(m4);
            let cos_mag = F64x4::vselect(odd_k, sv, cv);
            let sv_use = F64x4::vselect(m1, sv, sv_k0);
            let sin_mag = F64x4::vselect(odd_k, cv, sv_use);
            let mut cos_res = F64x4::vselect(cos_neg, cos_mag.vneg(), cos_mag);
            let mut sin_res = F64x4::vselect(sin_neg, sin_mag.vneg(), sin_mag);

            if bad_m != 0 {
                let mut sout = sin_res.to_array();
                let mut cout = cos_res.to_array();
                sincos_x4_fallback_cold(x.to_array(), bad_m, &mut sout, &mut cout);
                sin_res = F64x4::load_unaligned(&sout);
                cos_res = F64x4::load_unaligned(&cout);
            }
            (sin_res, cos_res)
        }
    }};
}

#[cfg(test)]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sincos_0_tau_x4_exact(x: F64x4) -> (F64x4, F64x4) {
    sincos_0_tau_x4_eval!(x)
}

/// Compute bit-exact `(libm::sin(x), libm::cos(x))` across `phases` inside a single
/// AVX2 invocation, amortizing call / `vzeroupper` overhead per Pass-1 organism chunk.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn batch_sincos_0_tau_avx2(
    phases: &[f64],
    sin_out: &mut [f64],
    cos_out: &mut [f64],
) {
    let n = phases.len().min(sin_out.len()).min(cos_out.len());
    let mut k = 0usize;
    while k + 4 <= n {
        // SAFETY: `k + 4 <= n` and caller verified AVX2 availability.
        unsafe {
            let p_arr = &*(phases.as_ptr().add(k) as *const [f64; 4]);
            let pv = F64x4::load_unaligned(p_arr);
            let (sg, cg) = sincos_0_tau_x4_eval!(pv);
            sg.store_unaligned(&mut *(sin_out.as_mut_ptr().add(k) as *mut [f64; 4]));
            cg.store_unaligned(&mut *(cos_out.as_mut_ptr().add(k) as *mut [f64; 4]));
        }
        k += 4;
    }
    if k < n {
        let rem = n - k;
        let pv = F64x4::new(
            phases[k],
            if rem > 1 { phases[k + 1] } else { 0.5 },
            if rem > 2 { phases[k + 2] } else { 0.5 },
            0.5,
        );
        let (sg, cg) = sincos_0_tau_x4_eval!(pv);
        let sa = sg.to_array();
        let ca = cg.to_array();
        for l in 0..rem {
            sin_out[k + l] = sa[l];
            cos_out[k + l] = ca[l];
        }
    }
    crate::simd4::vzeroupper_after_ptr_win64(cos_out.as_ptr());
}

/// Bit-exact 4-wide `(libm::sin(x), libm::cos(x))` for signed `x` with `|x| in [0, 9*pi/4]` in AVX2.
/// Falls back per bad lane using the ORIGINAL signed `x` (`±0.0`, subnormals, `|x|` out of range,
/// cancellation bands, `±Inf`, `NaN`) so `libm::sincos` parity is 0-ULP bit-exact.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sincos_sym_x4_exact(x: F64x4) -> (F64x4, F64x4) {
    let ax = x.vabs();
    let lo_bound = F64x4::splat(f64::from_bits(0x3e46_a09e_0000_0000));
    let hi_bound = F64x4::splat(f64::from_bits(0x401c_463b_ffff_ffff));
    let ui = _mm256_castpd_si256(ax.0);
    let hi = _mm256_srli_epi64::<32>(ui);
    let c0 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x3ff9_21fb));
    let c1 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4009_21fb));
    let c2 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4012_d97c));
    let c3 = _mm256_cmpeq_epi64(hi, _mm256_set1_epi64x(0x4019_21fb));
    let canc_v = F64x4(_mm256_castsi256_pd(_mm256_or_si256(
        _mm256_or_si256(c0, c1),
        _mm256_or_si256(c2, c3),
    )));
    let dom_ok = ax.vge(lo_bound).vand(ax.vle(hi_bound));
    let fast_ok = F64x4(_mm256_andnot_pd(canc_v.0, dom_ok.0));
    let bad_m = (!fast_ok.movemask()) & 15;
    if bad_m == 15 {
        let mut sout = [0.0f64; 4];
        let mut cout = [0.0f64; 4];
        sincos_x4_fallback_cold(x.to_array(), 15, &mut sout, &mut cout);
        return (F64x4::load_unaligned(&sout), F64x4::load_unaligned(&cout));
    }
    let xv = if bad_m != 0 {
        F64x4::vselect(fast_ok, ax, F64x4::splat(0.5))
    } else {
        ax
    };

    let m1 = xv.vgt(F64x4::splat(f64::from_bits(0x3fe9_21fb_ffff_ffff)));
    let m2 = xv.vgt(F64x4::splat(f64::from_bits(0x4002_d97c_ffff_ffff)));
    let m3 = xv.vgt(F64x4::splat(f64::from_bits(0x400f_6a7a_ffff_ffff)));
    let m4 = xv.vgt(F64x4::splat(f64::from_bits(0x4015_fdbc_ffff_ffff)));

    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let half = F64x4::splat(0.5);
    let pio2_1 = F64x4::splat(1.57079632673412561417e+00);
    let pio2_1t = F64x4::splat(6.07710050650619224932e-11);

    let fn_v = F64x4::vselect(m1, one, zero)
        .vadd(F64x4::vselect(m2, one, zero))
        .vadd(F64x4::vselect(m3, one, zero))
        .vadd(F64x4::vselect(m4, one, zero));
    let k_p1 = fn_v.vmul(pio2_1);
    let k_p1t = fn_v.vmul(pio2_1t);
    let z = xv.vsub(k_p1);
    let y0 = z.vsub(k_p1t);
    let y1 = z.vsub(y0).vsub(k_p1t);

    let zz = y0.vmul(y0);
    let ww = zz.vmul(zz);

    let kc1 = F64x4::splat(4.16666666666666019037e-02);
    let kc2 = F64x4::splat(-1.38888888888741095749e-03);
    let kc3 = F64x4::splat(2.48015872894767294178e-05);
    let kc4 = F64x4::splat(-2.75573143513906633035e-07);
    let kc5 = F64x4::splat(2.08757232129817482790e-09);
    let kc6 = F64x4::splat(-1.13596475577881948265e-11);
    let rc = zz
        .vmul(kc1.vadd(zz.vmul(kc2.vadd(zz.vmul(kc3)))))
        .vadd(ww.vmul(ww).vmul(kc4.vadd(zz.vmul(kc5.vadd(zz.vmul(kc6))))));
    let hz = half.vmul(zz);
    let wc = one.vsub(hz);
    let cv = wc.vadd(one.vsub(wc).vsub(hz).vadd(zz.vmul(rc).vsub(y0.vmul(y1))));

    let ks1 = F64x4::splat(-1.66666666666666324348e-01);
    let ks2 = F64x4::splat(8.33333333332248946124e-03);
    let ks3 = F64x4::splat(-1.98412698298579493134e-04);
    let ks4 = F64x4::splat(2.75573137070700676789e-06);
    let ks5 = F64x4::splat(-2.50507602534068634195e-08);
    let ks6 = F64x4::splat(1.58969099521155010221e-10);
    let rs = ks2
        .vadd(zz.vmul(ks3.vadd(zz.vmul(ks4))))
        .vadd(zz.vmul(ww).vmul(ks5.vadd(zz.vmul(ks6))));
    let vv = zz.vmul(y0);
    let sv = y0.vsub(
        zz.vmul(half.vmul(y1).vsub(vv.vmul(rs)))
            .vsub(y1)
            .vsub(vv.vmul(ks1)),
    );
    let sv_k0 = y0.vadd(vv.vmul(ks1.vadd(zz.vmul(rs))));

    let odd_k = m1.vxor(m2).vor(m3.vxor(m4));
    let cos_neg = m1.vxor(m3);
    let sin_neg = m2.vxor(m4);
    let cos_mag = F64x4::vselect(odd_k, sv, cv);
    let sv_use = F64x4::vselect(m1, sv, sv_k0);
    let sin_mag = F64x4::vselect(odd_k, cv, sv_use);
    let mut cos_res = F64x4::vselect(cos_neg, cos_mag.vneg(), cos_mag);
    let sin_abs = F64x4::vselect(sin_neg, sin_mag.vneg(), sin_mag);
    let sign_x = _mm256_and_pd(x.0, _mm256_set1_pd(-0.0));
    let mut sin_res = F64x4(_mm256_xor_pd(sin_abs.0, sign_x));

    if bad_m != 0 {
        let mut sout = sin_res.to_array();
        let mut cout = cos_res.to_array();
        sincos_x4_fallback_cold(x.to_array(), bad_m, &mut sout, &mut cout);
        sin_res = F64x4::load_unaligned(&sout);
        cos_res = F64x4::load_unaligned(&cout);
    }
    (sin_res, cos_res)
}

/// Compute bit-exact `(libm::sin(x), libm::cos(x))` across signed `angles` inside a single AVX2 call.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn batch_sincos_sym_avx2(
    angles: &[f64],
    sin_out: &mut [f64],
    cos_out: &mut [f64],
) {
    let n = angles.len().min(sin_out.len()).min(cos_out.len());
    let mut k = 0usize;
    while k + 4 <= n {
        // SAFETY: `k + 4 <= n` and caller verified AVX2 availability.
        unsafe {
            let p_arr = &*(angles.as_ptr().add(k) as *const [f64; 4]);
            let pv = F64x4::load_unaligned(p_arr);
            let (sg, cg) = sincos_sym_x4_exact(pv);
            sg.store_unaligned(&mut *(sin_out.as_mut_ptr().add(k) as *mut [f64; 4]));
            cg.store_unaligned(&mut *(cos_out.as_mut_ptr().add(k) as *mut [f64; 4]));
        }
        k += 4;
    }
    while k < n {
        let (s, c) = libm::sincos(angles[k]);
        sin_out[k] = s;
        cos_out[k] = c;
        k += 1;
    }
    crate::simd4::vzeroupper_after_ptr_win64(cos_out.as_ptr());
}

/// Compute bit-exact `libm::exp(x)` across `xs` inside a single AVX2 call.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn batch_exp_x4_avx2(xs: &[f64], out: &mut [f64]) {
    let n = xs.len().min(out.len());
    let mut k = 0usize;
    while k + 4 <= n {
        // SAFETY: `k + 4 <= n` and caller verified AVX2 availability.
        unsafe {
            let x_arr = &*(xs.as_ptr().add(k) as *const [f64; 4]);
            let ev = exp_x4_exact(F64x4::load_unaligned(x_arr));
            ev.store_unaligned(&mut *(out.as_mut_ptr().add(k) as *mut [f64; 4]));
        }
        k += 4;
    }
    while k < n {
        out[k] = libm::exp(xs[k]);
        k += 1;
    }
    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
}

#[cold]
#[inline(never)]
fn exp_x4_fallback_cold(xs: [f64; 4], bad_m: i32, out: &mut [f64; 4]) {
    for lane in 0..4usize {
        if (bad_m & (1 << lane)) != 0 {
            out[lane] = libm::exp(xs[lane]);
        }
    }
}

/// Bit-exact 4-wide `libm::exp` in AVX2 (`x: F64x4`).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn exp_x4_exact(x: F64x4) -> F64x4 {
    let ax = x.vabs();
    let lim = F64x4::splat(700.0);
    let dom_ok = ax.vlt(lim);
    let bad_m = (!dom_ok.movemask()) & 15;
    let xv = if bad_m != 0 {
        if bad_m == 15 {
            let mut out = [0.0f64; 4];
            exp_x4_fallback_cold(x.to_array(), 15, &mut out);
            return F64x4::load_unaligned(&out);
        }
        F64x4::vselect(dom_ok, x, F64x4::splat(0.0))
    } else {
        x
    };
    let axv = xv.vabs();

    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let neg_one = F64x4::splat(-1.0);
    let two = F64x4::splat(2.0);
    let half = F64x4::splat(0.5);
    let neg_half = F64x4::splat(-0.5);

    let ln2hi = F64x4::splat(6.93147180369123816490e-01);
    let ln2lo = F64x4::splat(1.90821492927058770002e-10);
    let invln2 = F64x4::splat(1.44269504088896338700e+00);
    let p1 = F64x4::splat(1.66666666666666019037e-01);
    let p2 = F64x4::splat(-2.77777777770155933842e-03);
    let p3 = F64x4::splat(6.61375632143793436117e-05);
    let p4 = F64x4::splat(-1.65339022054652515390e-06);
    let p5 = F64x4::splat(4.13813679705723846039e-08);

    let is_tiny = axv.vle(F64x4::splat(f64::from_bits(0x3e30_0000_ffff_ffff)));
    let gt_half = axv.vgt(F64x4::splat(f64::from_bits(0x3fd6_2e42_ffff_ffff)));
    let ge_3half = axv.vge(F64x4::splat(f64::from_bits(0x3ff0_a2b2_0000_0000)));
    let is_neg = xv.vlt(zero);
    let half_s = F64x4::vselect(is_neg, neg_half, half);

    let k_big_i32 = _mm256_cvttpd_epi32(invln2.vmul(xv).vadd(half_s).0);
    let k_big_f = F64x4(_mm256_cvtepi32_pd(k_big_i32));
    let k_one_f = F64x4::vselect(is_neg, neg_one, one);
    let kf = F64x4::vselect(gt_half, F64x4::vselect(ge_3half, k_big_f, k_one_f), zero);

    let hi = F64x4::vselect(gt_half, xv.vsub(kf.vmul(ln2hi)), xv);
    let lo = F64x4::vselect(gt_half, kf.vmul(ln2lo), zero);
    let xr = F64x4::vselect(gt_half, hi.vsub(lo), xv);

    let xx = xr.vmul(xr);
    let poly = p1.vadd(xx.vmul(p2.vadd(xx.vmul(p3.vadd(xx.vmul(p4.vadd(xx.vmul(p5))))))));
    let c = xr.vsub(xx.vmul(poly));
    let y = one.vadd(xr.vmul(c).vdiv(two.vsub(c)).vsub(lo).vadd(hi));

    let k_i32 = _mm256_cvttpd_epi32(kf.0);
    let k_i64 = _mm256_cvtepi32_epi64(k_i32);
    let pow2k = F64x4(_mm256_castsi256_pd(_mm256_slli_epi64::<52>(
        _mm256_add_epi64(k_i64, _mm256_set1_epi64x(1023)),
    )));
    let scaled = y.vmul(pow2k);
    let mut res = F64x4::vselect(is_tiny, one.vadd(xv), scaled);

    if bad_m != 0 {
        let mut out = res.to_array();
        exp_x4_fallback_cold(x.to_array(), bad_m, &mut out);
        res = F64x4::load_unaligned(&out);
    }
    res
}

/// Bit-exact 7-lane `libm::exp` in AVX2 (`a` = 4 lanes, `b` = up to 4 lanes) into caller buffers
/// with a single `vzeroupper` at exit (0-ULP identical to separate `exp4` + `exp3`).
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn exp7_x4_avx2_into(
    out_a: &mut core::mem::MaybeUninit<[f64; 4]>,
    out_b: &mut core::mem::MaybeUninit<[f64; 4]>,
    a: [f64; 4],
    b: [f64; 4],
) {
    out_a.write(exp_x4_exact(F64x4::load_unaligned(&a)).to_array());
    out_b.write(exp_x4_exact(F64x4::load_unaligned(&b)).to_array());
    crate::simd4::vzeroupper_after_ptr_win64(out_b.as_ptr());
}

/// Bit-exact 7/8-lane `libm::exp` in AVX2 with a single `vzeroupper` transition.
#[inline]
pub(crate) unsafe fn exp7_x4_avx2(a: [f64; 4], b: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    let mut oa = core::mem::MaybeUninit::uninit();
    let mut ob = core::mem::MaybeUninit::uninit();
    exp7_x4_avx2_into(&mut oa, &mut ob, a, b);
    (oa.assume_init(), ob.assume_init())
}
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn atan_x4_scalar_fallback(x: F64x4) -> F64x4 {
    let a = x.to_array();
    F64x4::new(
        libm::atan(a[0]),
        libm::atan(a[1]),
        libm::atan(a[2]),
        libm::atan(a[3]),
    )
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn atan2_x4_scalar_fallback(y: F64x4, x: F64x4) -> F64x4 {
    let ya = y.to_array();
    let xa = x.to_array();
    F64x4::new(
        libm::atan2(ya[0], xa[0]),
        libm::atan2(ya[1], xa[1]),
        libm::atan2(ya[2], xa[2]),
        libm::atan2(ya[3], xa[3]),
    )
}

/// Bit-exact 4-wide `libm::atan` in AVX2 (`x: F64x4`), strictly zero FMA.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn atan_x4_exact(x: F64x4) -> F64x4 {
    let bits = _mm256_castpd_si256(x.0);
    let ix_v = _mm256_and_si256(
        _mm256_srli_epi64::<32>(bits),
        _mm256_set1_epi64x(0x7fff_ffff),
    );
    let abs_bits = _mm256_and_si256(bits, _mm256_set1_epi64x(0x7fff_ffff_ffff_ffffu64 as i64));

    // Fall back if any lane has ix >= 0x4410_0000 (|x| >= 2^66, Inf, NaN)
    // or is a nonzero subnormal (ix < 0x0010_0000 && abs_bits != 0).
    let ge_huge = _mm256_cmpgt_epi64(ix_v, _mm256_set1_epi64x(0x440f_ffff));
    let lt_min_norm = _mm256_cmpgt_epi64(_mm256_set1_epi64x(0x0010_0000), ix_v);
    let is_zero = _mm256_cmpeq_epi64(abs_bits, _mm256_setzero_si256());
    let bad_sub = _mm256_andnot_si256(is_zero, lt_min_norm);
    let bad = _mm256_or_si256(ge_huge, bad_sub);
    if _mm256_movemask_pd(_mm256_castsi256_pd(bad)) != 0 {
        return atan_x4_scalar_fallback(x);
    }

    let m_tiny = F64x4(_mm256_castsi256_pd(_mm256_cmpgt_epi64(
        _mm256_set1_epi64x(0x3e40_0000),
        ix_v,
    )));
    if m_tiny.movemask() == 15 {
        return x;
    }

    let ax = F64x4(_mm256_castsi256_pd(abs_bits));
    let m_neg1 = F64x4(_mm256_castsi256_pd(_mm256_cmpgt_epi64(
        _mm256_set1_epi64x(0x3fdc_0000),
        ix_v,
    )));
    let neg1_mask = m_neg1.movemask();

    let one = F64x4::splat(1.0);
    let at0 = F64x4::splat(f64::from_bits(0x3fd5_5555_5555_550d));
    let at1 = F64x4::splat(f64::from_bits(0xbfc9_9999_9998_ebc4));
    let at2 = F64x4::splat(f64::from_bits(0x3fc2_4924_9200_83ff));
    let at3 = F64x4::splat(f64::from_bits(0xbfbc_71c6_fe23_1671));
    let at4 = F64x4::splat(f64::from_bits(0x3fb7_45cd_c54c_206e));
    let at5 = F64x4::splat(f64::from_bits(0xbfb3_b0f2_af74_9a6d));
    let at6 = F64x4::splat(f64::from_bits(0x3fb1_0d66_a0d0_3d51));
    let at7 = F64x4::splat(f64::from_bits(0xbfad_de2d_52de_fd9a));
    let at8 = F64x4::splat(f64::from_bits(0x3fa9_7b4b_2476_0deb));
    let at9 = F64x4::splat(f64::from_bits(0xbfa2_b444_2c6a_6c2f));
    let at10 = F64x4::splat(f64::from_bits(0x3f90_ad3a_e322_da11));

    let (xr, hi, lo) = if neg1_mask == 15 {
        (ax, ax, ax)
    } else {
        let m_lt_11_16 = F64x4(_mm256_castsi256_pd(_mm256_cmpgt_epi64(
            _mm256_set1_epi64x(0x3fe6_0000),
            ix_v,
        )));
        let m_lt_19_16 = F64x4(_mm256_castsi256_pd(_mm256_cmpgt_epi64(
            _mm256_set1_epi64x(0x3ff3_0000),
            ix_v,
        )));
        let m_lt_39_16 = F64x4(_mm256_castsi256_pd(_mm256_cmpgt_epi64(
            _mm256_set1_epi64x(0x4003_8000),
            ix_v,
        )));

        let two = F64x4::splat(2.0);
        let one_half = F64x4::splat(1.5);
        let neg_one = F64x4::splat(-1.0);
        let atanhi0 = F64x4::splat(f64::from_bits(0x3fdd_ac67_0561_bb4f));
        let atanhi1 = F64x4::splat(f64::from_bits(0x3fe9_21fb_5444_2d18));
        let atanhi2 = F64x4::splat(f64::from_bits(0x3fef_730b_d281_f69b));
        let atanhi3 = F64x4::splat(f64::from_bits(0x3ff9_21fb_5444_2d18));
        let atanlo0 = F64x4::splat(f64::from_bits(0x3c7a_2b7f_222f_65e2));
        let atanlo1 = F64x4::splat(f64::from_bits(0x3c81_a626_3314_5c07));
        let atanlo2 = F64x4::splat(f64::from_bits(0x3c70_0788_7af0_cbbd));
        let atanlo3 = F64x4::splat(f64::from_bits(0x3c91_a626_3314_5c07));

        let mut num = neg_one;
        let mut den = ax;
        let mut hi = atanhi3;
        let mut lo = atanlo3;

        num = F64x4::vselect(m_lt_39_16, ax.vsub(one_half), num);
        den = F64x4::vselect(m_lt_39_16, one.vadd(one_half.vmul(ax)), den);
        hi = F64x4::vselect(m_lt_39_16, atanhi2, hi);
        lo = F64x4::vselect(m_lt_39_16, atanlo2, lo);

        num = F64x4::vselect(m_lt_19_16, ax.vsub(one), num);
        den = F64x4::vselect(m_lt_19_16, ax.vadd(one), den);
        hi = F64x4::vselect(m_lt_19_16, atanhi1, hi);
        lo = F64x4::vselect(m_lt_19_16, atanlo1, lo);

        num = F64x4::vselect(m_lt_11_16, two.vmul(ax).vsub(one), num);
        den = F64x4::vselect(m_lt_11_16, two.vadd(ax), den);
        hi = F64x4::vselect(m_lt_11_16, atanhi0, hi);
        lo = F64x4::vselect(m_lt_11_16, atanlo0, lo);

        let safe_den = F64x4::vselect(m_neg1, one, den);
        let xr_red = num.vdiv(safe_den);
        (F64x4::vselect(m_neg1, ax, xr_red), hi, lo)
    };

    let z = xr.vmul(xr);
    let w = z.vmul(z);
    let s1 = z.vmul(at0.vadd(w.vmul(
        at2.vadd(w.vmul(at4.vadd(w.vmul(at6.vadd(w.vmul(at8.vadd(w.vmul(at10)))))))),
    )));
    let s2 = w.vmul(at1.vadd(w.vmul(at3.vadd(w.vmul(at5.vadd(w.vmul(at7.vadd(w.vmul(at9)))))))));
    let p = xr.vmul(s1.vadd(s2));

    let mag = if neg1_mask == 15 {
        xr.vsub(p)
    } else {
        let res_neg1 = xr.vsub(p);
        let res_ge0 = hi.vsub(p.vsub(lo).vsub(xr));
        F64x4::vselect(m_neg1, res_neg1, res_ge0)
    };

    let sign_bit = _mm256_and_pd(x.0, _mm256_set1_pd(f64::from_bits(0x8000_0000_0000_0000)));
    let signed = F64x4(_mm256_xor_pd(mag.0, sign_bit));
    F64x4::vselect(m_tiny, x, signed)
}

/// Bit-exact 4-wide `libm::atan2` in AVX2 (`y: F64x4, x: F64x4`), strictly zero FMA.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn atan2_x4_exact(y: F64x4, x: F64x4) -> F64x4 {
    let xb = _mm256_castpd_si256(x.0);
    let yb = _mm256_castpd_si256(y.0);
    let mask31 = _mm256_set1_epi64x(0x7fff_ffff);
    let ix_v = _mm256_and_si256(_mm256_srli_epi64::<32>(xb), mask31);
    let iy_v = _mm256_and_si256(_mm256_srli_epi64::<32>(yb), mask31);

    // Require normal finite x and y (0x0010_0000 <= hi < 0x7ff0_0000) and
    // |exp(x) - exp(y)| <= 64 so no extreme ratio/zero/Inf/NaN/subnormal paths trigger.
    let lo_ok = _mm256_set1_epi64x(0x000f_ffff);
    let hi_ok = _mm256_set1_epi64x(0x7ff0_0000);
    let x_norm = _mm256_and_si256(
        _mm256_cmpgt_epi64(ix_v, lo_ok),
        _mm256_cmpgt_epi64(hi_ok, ix_v),
    );
    let y_norm = _mm256_and_si256(
        _mm256_cmpgt_epi64(iy_v, lo_ok),
        _mm256_cmpgt_epi64(hi_ok, iy_v),
    );
    let span = _mm256_set1_epi64x(64 << 20);
    let ix_plus_64 = _mm256_add_epi64(ix_v, span);
    let iy_plus_64 = _mm256_add_epi64(iy_v, span);
    let no_hi = _mm256_cmpgt_epi64(iy_v, ix_plus_64);
    let no_lo = _mm256_cmpgt_epi64(ix_v, iy_plus_64);
    let range_ok = _mm256_andnot_si256(_mm256_or_si256(no_hi, no_lo), _mm256_and_si256(x_norm, y_norm));
    if _mm256_movemask_pd(_mm256_castsi256_pd(range_ok)) != 15 {
        return atan2_x4_scalar_fallback(y, x);
    }

    let q = y.vdiv(x).vabs();
    let z = atan_x4_exact(q);
    let pi = F64x4::splat(f64::from_bits(0x4009_21fb_5444_2d18));
    let pi_lo = F64x4::splat(f64::from_bits(0x3ca1_a626_3314_5c07));
    let zero = F64x4::splat(0.0);
    let x_neg = x.vlt(zero);
    let y_neg = y.vlt(zero);
    let pos_x = F64x4::vselect(y_neg, z.vneg(), z);
    if x_neg.movemask() == 0 {
        return pos_x;
    }
    let zm = z.vsub(pi_lo);
    let neg_x = F64x4::vselect(y_neg, zm.vsub(pi), pi.vsub(zm));
    F64x4::vselect(x_neg, neg_x, pos_x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline(always)]
    fn splitmix64(x: &mut u64) -> u64 {
        *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline(always)]
    fn unit_53(rng: &mut u64) -> f64 {
        ((splitmix64(rng) >> 11) as f64) / 9_007_199_254_740_992.0
    }

    #[test]
    fn avx2_log_x4_bit_exact_one_million() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let mut rng = 0x1234_5678_9abc_def0u64;
        for step in 0..250_000usize {
            let mut vals = [0.0f64; 4];
            for l in 0..4 {
                if step % 3 == 0 {
                    vals[l] = unit_53(&mut rng).clamp(1e-12, 1.0 - 1e-12);
                } else {
                    let e = ((splitmix64(&mut rng) % 1990) as i32) - 995;
                    let m = 1.0 + unit_53(&mut rng);
                    vals[l] = m * libm::scalbn(1.0, e);
                }
            }
            let got = unsafe { log_x4_exact(F64x4::load_unaligned(&vals)).to_array() };
            for l in 0..4 {
                assert_eq!(
                    got[l].to_bits(),
                    libm::log(vals[l]).to_bits(),
                    "log mismatch at step={step} lane={l} x={:?}",
                    vals[l]
                );
            }
        }
        let mut edges = vec![
            1e-12,
            0.5,
            1.0,
            1.0 - 1e-12,
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::from_bits(0x0010_0000_0000_0000),
            f64::MIN_POSITIVE * 0.5,
            0.0,
            -0.0,
            -1.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let sq2_2 = core::f64::consts::FRAC_1_SQRT_2;
        for delta in -20i64..=20 {
            edges.push(f64::from_bits((sq2_2.to_bits() as i64 + delta) as u64));
        }
        for chunk in edges.chunks(4) {
            let mut vals = [1.0f64; 4];
            vals[..chunk.len()].copy_from_slice(chunk);
            let got = unsafe { log_x4_exact(F64x4::load_unaligned(&vals)).to_array() };
            for l in 0..4 {
                let exp = libm::log(vals[l]);
                if exp.is_nan() {
                    assert!(got[l].is_nan());
                } else {
                    assert_eq!(got[l].to_bits(), exp.to_bits(), "log edge x={:?}", vals[l]);
                }
            }
        }
    }

    #[test]
    fn avx2_cos_0_tau_x4_bit_exact_one_million() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let mut rng = 0xfedc_ba98_7654_3210u64;
        for step in 0..250_000usize {
            let vals = [
                core::f64::consts::TAU * unit_53(&mut rng),
                core::f64::consts::TAU * unit_53(&mut rng),
                core::f64::consts::TAU * unit_53(&mut rng),
                core::f64::consts::TAU * unit_53(&mut rng),
            ];
            let got = unsafe { cos_0_tau_x4_exact(F64x4::load_unaligned(&vals)).to_array() };
            for l in 0..4 {
                assert_eq!(
                    got[l].to_bits(),
                    libm::cos(vals[l]).to_bits(),
                    "cos mismatch at step={step} lane={l} x={:?}",
                    vals[l]
                );
            }
        }
        let mut edges = vec![
            0.0,
            -0.0,
            core::f64::consts::FRAC_PI_4,
            core::f64::consts::FRAC_PI_2,
            3.0 * core::f64::consts::FRAC_PI_4,
            core::f64::consts::PI,
            5.0 * core::f64::consts::FRAC_PI_4,
            3.0 * core::f64::consts::FRAC_PI_2,
            7.0 * core::f64::consts::FRAC_PI_4,
            core::f64::consts::TAU,
            9.0 * core::f64::consts::FRAC_PI_4,
            -0.5,
            8.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let hex_bounds = [
            0x3e46_a09e_0000_0000u64,
            0x3fe9_21fb_ffff_ffffu64,
            0x3ff9_21fb_0000_0000u64,
            0x4002_d97c_ffff_ffffu64,
            0x4009_21fb_0000_0000u64,
            0x400f_6a7a_ffff_ffffu64,
            0x4012_d97c_0000_0000u64,
            0x4015_fdbc_ffff_ffffu64,
            0x4019_21fb_0000_0000u64,
            0x401c_463b_ffff_ffffu64,
        ];
        for b in hex_bounds {
            for delta in -100i64..=100 {
                edges.push(f64::from_bits((b as i64 + delta) as u64));
            }
        }
        for chunk in edges.chunks(4) {
            let mut vals = [0.5f64; 4];
            vals[..chunk.len()].copy_from_slice(chunk);
            let got = unsafe { cos_0_tau_x4_exact(F64x4::load_unaligned(&vals)).to_array() };
            for l in 0..4 {
                let exp = libm::cos(vals[l]);
                if exp.is_nan() {
                    assert!(got[l].is_nan());
                } else {
                    assert_eq!(got[l].to_bits(), exp.to_bits(), "cos edge x={:?}", vals[l]);
                }
            }
        }
    }

    #[test]
    fn avx2_sincos_0_tau_x4_bit_exact_one_million() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let mut rng = 0x1357_2468_9abc_def0u64;
        for step in 0..250_000usize {
            let vals = [
                core::f64::consts::TAU * unit_53(&mut rng),
                core::f64::consts::TAU * unit_53(&mut rng),
                core::f64::consts::TAU * unit_53(&mut rng),
                core::f64::consts::TAU * unit_53(&mut rng),
            ];
            let (sa, ca) = unsafe {
                let (sg, cg) = sincos_0_tau_x4_exact(F64x4::load_unaligned(&vals));
                (sg.to_array(), cg.to_array())
            };
            for l in 0..4 {
                let (es, ec) = libm::sincos(vals[l]);
                assert_eq!(
                    sa[l].to_bits(),
                    es.to_bits(),
                    "sin mismatch at step={step} lane={l} x={:?}",
                    vals[l]
                );
                assert_eq!(
                    ca[l].to_bits(),
                    ec.to_bits(),
                    "cos mismatch at step={step} lane={l} x={:?}",
                    vals[l]
                );
            }
        }
        let mut edges = vec![
            0.0,
            -0.0,
            1e-300,
            f64::from_bits(0x3e46_a09e_0000_0000),
            core::f64::consts::FRAC_PI_4,
            core::f64::consts::FRAC_PI_2,
            3.0 * core::f64::consts::FRAC_PI_4,
            core::f64::consts::PI,
            5.0 * core::f64::consts::FRAC_PI_4,
            3.0 * core::f64::consts::FRAC_PI_2,
            7.0 * core::f64::consts::FRAC_PI_4,
            core::f64::consts::TAU,
            9.0 * core::f64::consts::FRAC_PI_4,
            -0.5,
            8.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let hex_bounds = [
            0x3e46_a09e_0000_0000u64,
            0x3fe9_21fb_ffff_ffffu64,
            0x3ff9_21fb_0000_0000u64,
            0x4002_d97c_ffff_ffffu64,
            0x4009_21fb_0000_0000u64,
            0x400f_6a7a_ffff_ffffu64,
            0x4012_d97c_0000_0000u64,
            0x4015_fdbc_ffff_ffffu64,
            0x4019_21fb_0000_0000u64,
            0x401c_463b_ffff_ffffu64,
        ];
        for b in hex_bounds {
            for delta in -100i64..=100 {
                edges.push(f64::from_bits((b as i64 + delta) as u64));
            }
        }
        for mid in [
            core::f64::consts::FRAC_PI_2,
            core::f64::consts::PI,
            3.0 * core::f64::consts::FRAC_PI_2,
            core::f64::consts::TAU,
        ] {
            let mb = mid.to_bits() as i64;
            for delta in -10i64..=10 {
                edges.push(f64::from_bits((mb + delta) as u64));
            }
        }
        for chunk in edges.chunks(4) {
            let mut vals = [0.5f64; 4];
            vals[..chunk.len()].copy_from_slice(chunk);
            let (sa, ca) = unsafe {
                let (sg, cg) = sincos_0_tau_x4_exact(F64x4::load_unaligned(&vals));
                (sg.to_array(), cg.to_array())
            };
            for l in 0..4 {
                let (es, ec) = libm::sincos(vals[l]);
                if es.is_nan() {
                    assert!(sa[l].is_nan());
                } else {
                    assert_eq!(sa[l].to_bits(), es.to_bits(), "sin edge x={:?}", vals[l]);
                }
                if ec.is_nan() {
                    assert!(ca[l].is_nan());
                } else {
                    assert_eq!(ca[l].to_bits(), ec.to_bits(), "cos edge x={:?}", vals[l]);
                }
            }
        }
    }

    #[test]
    fn avx2_exp_x4_bit_exact_one_million() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let mut rng = 0x0bad_c0de_f00d_faceu64;
        for step in 0..250_000usize {
            let mut vals = [0.0f64; 4];
            for l in 0..4 {
                if step % 2 == 0 {
                    vals[l] = -25.0 * unit_53(&mut rng);
                } else {
                    vals[l] = 1400.0 * unit_53(&mut rng) - 700.0;
                }
            }
            let got = unsafe { exp_x4_exact(F64x4::load_unaligned(&vals)).to_array() };
            for l in 0..4 {
                assert_eq!(
                    got[l].to_bits(),
                    libm::exp(vals[l]).to_bits(),
                    "exp mismatch at step={step} lane={l} x={:?}",
                    vals[l]
                );
            }
        }
        let mut edges = vec![
            0.0,
            -0.0,
            -25.0,
            25.0,
            -700.0,
            700.0,
            -709.0,
            709.0,
            -746.0,
            746.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let hex_bounds = [
            0x3e30_0000_ffff_ffffu64,
            0x3fd6_2e42_ffff_ffffu64,
            0x3ff0_a2b2_0000_0000u64,
            0xbe30_0000_ffff_ffffu64,
            0xbfd6_2e42_ffff_ffffu64,
            0xbff0_a2b2_0000_0000u64,
        ];
        for b in hex_bounds {
            for delta in -100i64..=100 {
                edges.push(f64::from_bits((b as i64 + delta) as u64));
            }
        }
        for chunk in edges.chunks(4) {
            let mut vals = [0.0f64; 4];
            vals[..chunk.len()].copy_from_slice(chunk);
            let got = unsafe { exp_x4_exact(F64x4::load_unaligned(&vals)).to_array() };
            for l in 0..4 {
                let exp = libm::exp(vals[l]);
                if exp.is_nan() {
                    assert!(got[l].is_nan());
                } else {
                    assert_eq!(got[l].to_bits(), exp.to_bits(), "exp edge x={:?}", vals[l]);
                }
            }
        }
    }

    #[test]
    fn avx2_atan_x4_bit_exact() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let mut rng = 0x5150_a7a9_f640_1234u64;
        for step in 0..100_000usize {
            let mut vals = [0.0f64; 4];
            for l in 0..4 {
                let sign = if (splitmix64(&mut rng) & 1) == 0 { 1.0 } else { -1.0 };
                vals[l] = match step % 4 {
                    0 => sign * (2.5 * unit_53(&mut rng)),
                    1 => sign * (1.0 + unit_53(&mut rng)) * libm::scalbn(1.0, ((splitmix64(&mut rng) % 160) as i32) - 80),
                    2 => sign * unit_53(&mut rng) * 1e-12,
                    _ => sign * (1.0 + unit_53(&mut rng)) * libm::scalbn(1.0, ((splitmix64(&mut rng) % 1900) as i32) - 950),
                };
            }
            let got = unsafe { atan_x4_exact(F64x4::load_unaligned(&vals)).to_array() };
            for l in 0..4 {
                assert_eq!(
                    got[l].to_bits(),
                    libm::atan(vals[l]).to_bits(),
                    "atan mismatch at step={step} lane={l} x={:?}",
                    vals[l]
                );
            }
        }
        let mut edges = vec![
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::from_bits(0x800f_ffff_ffff_ffff),
            f64::from_bits(0x0010_0000_0000_0000),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let hex_bounds = [
            0x3e40_0000_0000_0000u64,
            0x3fdc_0000_0000_0000u64,
            0x3fe6_0000_0000_0000u64,
            0x3ff0_0000_0000_0000u64,
            0x3ff3_0000_0000_0000u64,
            0x4003_8000_0000_0000u64,
            0x4410_0000_0000_0000u64,
        ];
        for b in hex_bounds {
            for delta in -8i64..=8 {
                let bits = (b as i64 + delta) as u64;
                edges.push(f64::from_bits(bits));
                edges.push(f64::from_bits(bits | 0x8000_0000_0000_0000));
            }
        }
        for chunk in edges.chunks(4) {
            let mut vals = [0.25f64; 4];
            vals[..chunk.len()].copy_from_slice(chunk);
            let got = unsafe { atan_x4_exact(F64x4::load_unaligned(&vals)).to_array() };
            for l in 0..4 {
                let exp = libm::atan(vals[l]);
                if exp.is_nan() {
                    assert!(got[l].is_nan());
                } else {
                    assert_eq!(got[l].to_bits(), exp.to_bits(), "atan edge x={:?}", vals[l]);
                }
            }
        }
    }

    #[test]
    fn avx2_atan2_x4_bit_exact() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let mut rng = 0x7777_a7a2_cafe_babeu64;
        for step in 0..100_000usize {
            let mut ys = [0.0f64; 4];
            let mut xs = [0.0f64; 4];
            for l in 0..4 {
                if step % 3 == 0 {
                    let s2 = unit_53(&mut rng) * 0.5;
                    ys[l] = libm::sqrt(s2 + 1e-24);
                    xs[l] = (2.0 * unit_53(&mut rng) - 1.0).clamp(-1.0, 1.0);
                } else {
                    let sy = if (splitmix64(&mut rng) & 1) == 0 { 1.0 } else { -1.0 };
                    let sx = if (splitmix64(&mut rng) & 1) == 0 { 1.0 } else { -1.0 };
                    let ey = ((splitmix64(&mut rng) % 1900) as i32) - 950;
                    let ex = ((splitmix64(&mut rng) % 1900) as i32) - 950;
                    ys[l] = sy * (1.0 + unit_53(&mut rng)) * libm::scalbn(1.0, ey);
                    xs[l] = sx * (1.0 + unit_53(&mut rng)) * libm::scalbn(1.0, ex);
                }
            }
            let got = unsafe {
                atan2_x4_exact(F64x4::load_unaligned(&ys), F64x4::load_unaligned(&xs)).to_array()
            };
            for l in 0..4 {
                assert_eq!(
                    got[l].to_bits(),
                    libm::atan2(ys[l], xs[l]).to_bits(),
                    "atan2 mismatch at step={step} lane={l} y={:?} x={:?}",
                    ys[l],
                    xs[l]
                );
            }
        }
        let pairs: Vec<(f64, f64)> = vec![
            (0.0, 1.0),
            (-0.0, 1.0),
            (0.0, -1.0),
            (-0.0, -1.0),
            (1.0, 0.0),
            (-1.0, 0.0),
            (1.0, -0.0),
            (-1.0, -0.0),
            (0.0, 0.0),
            (-0.0, -0.0),
            (0.75, 1.0),
            (-0.75, 1.0),
            (2.0, -1.0),
            (-2.0, -1.0),
            (libm::scalbn(1.0, 63), 1.0),
            (libm::scalbn(1.0, 64), 1.0),
            (libm::scalbn(1.0, 65), 1.0),
            (libm::scalbn(1.0, 65), -1.0),
            (-libm::scalbn(1.0, 65), -1.0),
            (libm::scalbn(1.0, -64), -1.0),
            (libm::scalbn(1.0, -65), -1.0),
            (f64::from_bits(1), 1.0),
            (1.0, f64::from_bits(1)),
            (f64::INFINITY, 1.0),
            (1.0, f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY),
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
        ];
        for chunk in pairs.chunks(4) {
            let mut ys = [0.5f64; 4];
            let mut xs = [1.5f64; 4];
            for (l, &(y, x)) in chunk.iter().enumerate() {
                ys[l] = y;
                xs[l] = x;
            }
            let got = unsafe {
                atan2_x4_exact(F64x4::load_unaligned(&ys), F64x4::load_unaligned(&xs)).to_array()
            };
            for l in 0..4 {
                let exp = libm::atan2(ys[l], xs[l]);
                if exp.is_nan() {
                    assert!(got[l].is_nan());
                } else {
                    assert_eq!(
                        got[l].to_bits(),
                        exp.to_bits(),
                        "atan2 edge y={:?} x={:?}",
                        ys[l],
                        xs[l]
                    );
                }
            }
        }
    }

    #[test]
    fn avx2_sincos_and_cos_sym_x4_0ulp_parity_one_million() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let mut rng = 0x59a3_71e2_84c0_d6b1u64;
        for step in 0..250_000usize {
            let vals = [
                20.0 * unit_53(&mut rng) - 10.0,
                20.0 * unit_53(&mut rng) - 10.0,
                20.0 * unit_53(&mut rng) - 10.0,
                20.0 * unit_53(&mut rng) - 10.0,
            ];
            let (sa, ca, cc) = unsafe {
                let v = F64x4::load_unaligned(&vals);
                let (sg, cg) = sincos_sym_x4_exact(v);
                let cx = cos_sym_x4_exact(v);
                (sg.to_array(), cg.to_array(), cx.to_array())
            };
            for l in 0..4 {
                let (es, ec) = libm::sincos(vals[l]);
                assert_eq!(sa[l].to_bits(), es.to_bits(), "sym sin mismatch at step={step} lane={l} x={:?}", vals[l]);
                assert_eq!(ca[l].to_bits(), ec.to_bits(), "sym cos mismatch at step={step} lane={l} x={:?}", vals[l]);
                assert_eq!(cc[l].to_bits(), libm::cos(vals[l]).to_bits(), "cos_sym mismatch at step={step} lane={l} x={:?}", vals[l]);
            }
        }
        let mut edges = vec![
            0.0, -0.0, 1e-308, -1e-308, f64::MIN_POSITIVE * 0.5, -f64::MIN_POSITIVE * 0.5,
            f64::from_bits(0x3e46_a09e_0000_0000), f64::from_bits(0xbe46_a09e_0000_0000),
            -core::f64::consts::FRAC_PI_4, core::f64::consts::FRAC_PI_4,
            -core::f64::consts::FRAC_PI_2, core::f64::consts::FRAC_PI_2,
            -core::f64::consts::PI, core::f64::consts::PI,
            -3.0 * core::f64::consts::FRAC_PI_2, 3.0 * core::f64::consts::FRAC_PI_2,
            -core::f64::consts::TAU, core::f64::consts::TAU,
            -10.0, 10.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::from_bits(0xfff8_0000_0000_0001),
        ];
        for mid in [
            core::f64::consts::FRAC_PI_2,
            core::f64::consts::PI,
            3.0 * core::f64::consts::FRAC_PI_2,
            core::f64::consts::TAU,
        ] {
            let mb = mid.to_bits() as i64;
            for delta in -8i64..=8 {
                let pos = f64::from_bits((mb + delta) as u64);
                edges.push(pos);
                edges.push(-pos);
            }
        }
        for chunk in edges.chunks(4) {
            let mut vals = [-0.5f64; 4];
            vals[..chunk.len()].copy_from_slice(chunk);
            let (sa, ca, cc) = unsafe {
                let v = F64x4::load_unaligned(&vals);
                let (sg, cg) = sincos_sym_x4_exact(v);
                let cx = cos_sym_x4_exact(v);
                (sg.to_array(), cg.to_array(), cx.to_array())
            };
            for l in 0..4 {
                let (es, ec) = libm::sincos(vals[l]);
                let ec2 = libm::cos(vals[l]);
                if es.is_nan() {
                    assert!(sa[l].is_nan());
                } else {
                    assert_eq!(sa[l].to_bits(), es.to_bits(), "sym sin edge x={:?}", vals[l]);
                }
                if ec.is_nan() {
                    assert!(ca[l].is_nan());
                } else {
                    assert_eq!(ca[l].to_bits(), ec.to_bits(), "sym cos edge x={:?}", vals[l]);
                }
                if ec2.is_nan() {
                    assert!(cc[l].is_nan());
                } else {
                    assert_eq!(cc[l].to_bits(), ec2.to_bits(), "cos_sym edge x={:?}", vals[l]);
                }
            }
        }
    }

    #[test]
    fn avx2_exp7_x4_0ulp_parity() {
        if !crate::simd4::avx2_available() {
            return;
        }
        let mut rng = 0xa4b7_190e_3f2c_8d51u64;
        for step in 0..50_000usize {
            let a = [
                16.0 * unit_53(&mut rng) - 12.0,
                16.0 * unit_53(&mut rng) - 12.0,
                16.0 * unit_53(&mut rng) - 12.0,
                16.0 * unit_53(&mut rng) - 12.0,
            ];
            let b = [
                16.0 * unit_53(&mut rng) - 12.0,
                16.0 * unit_53(&mut rng) - 12.0,
                16.0 * unit_53(&mut rng) - 12.0,
                0.0,
            ];
            let (ra, rb) = unsafe { exp7_x4_avx2(a, b) };
            for l in 0..4 {
                assert_eq!(ra[l].to_bits(), libm::exp(a[l]).to_bits(), "exp7 a step={step} l={l}");
                assert_eq!(rb[l].to_bits(), libm::exp(b[l]).to_bits(), "exp7 b step={step} l={l}");
            }
        }
    }
}
