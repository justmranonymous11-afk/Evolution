//! Exact 0-ULP bit-identical 4-wide AVX2 transcendentals matching `libm 0.2.16`
//! (`log`, `cos` on `[0, TAU]`, `exp`) with strictly NO FMA instructions.

use core::arch::x86_64::*;

use crate::simd4::F64x4;

/// Bit-exact 4-wide `libm::log` in AVX2 (`x: F64x4`).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn log_x4_exact(x: F64x4) -> F64x4 {
    let min_norm = F64x4::splat(f64::from_bits(0x0010_0000_0000_0000));
    let inf = F64x4::splat(f64::INFINITY);
    let one = F64x4::splat(1.0);
    let fast_ok = x.vge(min_norm).vand(x.vlt(inf)).vand(x.vne(one));
    if fast_ok.movemask() != 15 {
        let a = x.to_array();
        return F64x4::new(
            libm::log(a[0]),
            libm::log(a[1]),
            libm::log(a[2]),
            libm::log(a[3]),
        );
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

/// Bit-exact 4-wide `libm::cos` over `[0, 9*pi/4]` (covers `[0, TAU]` in Box-Muller) in AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn cos_0_tau_x4_exact(x: F64x4) -> F64x4 {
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
    let xv = if bad_m != 0 {
        if bad_m == 15 {
            let a = x.to_array();
            return F64x4::new(
                libm::cos(a[0]),
                libm::cos(a[1]),
                libm::cos(a[2]),
                libm::cos(a[3]),
            );
        }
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
        let xs = x.to_array();
        let mut out = res.to_array();
        for lane in 0..4usize {
            if (bad_m & (1 << lane)) != 0 {
                out[lane] = libm::cos(xs[lane]);
            }
        }
        res = F64x4::load_unaligned(&out);
    }
    res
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
            let a = x.to_array();
            return F64x4::new(
                libm::exp(a[0]),
                libm::exp(a[1]),
                libm::exp(a[2]),
                libm::exp(a[3]),
            );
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
        let xs = x.to_array();
        let mut out = res.to_array();
        for lane in 0..4usize {
            if (bad_m & (1 << lane)) != 0 {
                out[lane] = libm::exp(xs[lane]);
            }
        }
        res = F64x4::load_unaligned(&out);
    }
    res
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
}
