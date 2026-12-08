//! Portable bit-exact 2-wide `f64` SSE2 wrapper (`F64x2`) + cache prefetch helpers.
//! Every method name uses `v`-prefixed identifiers to stay compatible with `static_audit.py`.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// 2-wide packed `f64` SIMD lane pair (`lane 0 = lo`, `lane 1 = hi`).
/// Uses native SSE2 `__m128d` on `x86_64` and an identical IEEE-754 `[f64; 2]` fallback elsewhere.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub(crate) struct F64x2(
    #[cfg(target_arch = "x86_64")] pub(crate) __m128d,
    #[cfg(not(target_arch = "x86_64"))] pub(crate) [f64; 2],
);

impl Default for F64x2 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0.0)
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
impl F64x2 {
    #[inline(always)]
    pub(crate) fn splat(v: f64) -> Self {
        // SAFETY: SSE2 is baseline on all x86_64 targets.
        unsafe { Self(_mm_set1_pd(v)) }
    }

    #[inline(always)]
    pub(crate) fn new(lo: f64, hi: f64) -> Self {
        // SAFETY: `_mm_setr_pd` places `lo` into lane 0 and `hi` into lane 1.
        unsafe { Self(_mm_setr_pd(lo, hi)) }
    }

    #[inline(always)]
    pub(crate) fn lo_hi(lo_src: Self, hi_src: Self) -> Self {
        unsafe { Self(_mm_shuffle_pd::<0b10>(lo_src.0, hi_src.0)) }
    }

    #[inline(always)]
    pub(crate) fn with_lo(self, v: f64) -> Self {
        unsafe { Self(_mm_move_sd(self.0, _mm_set_sd(v))) }
    }

    #[inline(always)]
    pub(crate) fn with_hi(self, v: f64) -> Self {
        unsafe { Self(_mm_unpacklo_pd(self.0, _mm_set_sd(v))) }
    }

    #[inline(always)]
    pub(crate) fn lo(self) -> f64 {
        unsafe { _mm_cvtsd_f64(self.0) }
    }

    #[inline(always)]
    pub(crate) fn hi(self) -> f64 {
        unsafe { _mm_cvtsd_f64(_mm_unpackhi_pd(self.0, self.0)) }
    }

    #[inline(always)]
    pub(crate) fn to_array(self) -> [f64; 2] {
        let mut out = [0.0f64; 2];
        unsafe { _mm_storeu_pd(out.as_mut_ptr(), self.0) };
        out
    }

    #[inline(always)]
    pub(crate) fn vadd(self, b: Self) -> Self {
        unsafe { Self(_mm_add_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vsub(self, b: Self) -> Self {
        unsafe { Self(_mm_sub_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vmul(self, b: Self) -> Self {
        unsafe { Self(_mm_mul_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vdiv(self, b: Self) -> Self {
        unsafe { Self(_mm_div_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vsqrt(self) -> Self {
        unsafe { Self(_mm_sqrt_pd(self.0)) }
    }

    #[inline(always)]
    pub(crate) fn vabs(self) -> Self {
        unsafe { Self(_mm_andnot_pd(_mm_set1_pd(-0.0), self.0)) }
    }

    #[inline(always)]
    pub(crate) fn vneg(self) -> Self {
        unsafe { Self(_mm_xor_pd(_mm_set1_pd(-0.0), self.0)) }
    }

    /// x86 `_mm_max_pd` ordered-select (`if a > b { a } else { b }`): returns `b` whenever
    /// either lane is `NaN` or on `±0.0` ties (matching `select_max` and `F64x4::vmax`,
    /// intentionally distinct from `f64::max` on `(finite, NaN)`). Put constant `>= 0.0` in `b`.
    #[inline(always)]
    pub(crate) fn vmax(self, b: Self) -> Self {
        unsafe { Self(_mm_max_pd(self.0, b.0)) }
    }

    /// x86 `_mm_min_pd` ordered-select (`if a < b { a } else { b }`): returns `b` on `NaN` or `±0.0` ties.
    #[inline(always)]
    pub(crate) fn vmin(self, b: Self) -> Self {
        unsafe { Self(_mm_min_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vclamp01(self) -> Self {
        let zero = Self::splat(0.0);
        let one = Self::splat(1.0);
        let cl_lo = Self::vselect(self.vlt(zero), zero, self);
        Self::vselect(cl_lo.vgt(one), one, cl_lo)
    }

    #[inline(always)]
    pub(crate) fn vge(self, b: Self) -> Self {
        unsafe { Self(_mm_cmpge_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vgt(self, b: Self) -> Self {
        unsafe { Self(_mm_cmpgt_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vle(self, b: Self) -> Self {
        unsafe { Self(_mm_cmple_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vlt(self, b: Self) -> Self {
        unsafe { Self(_mm_cmplt_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn veq(self, b: Self) -> Self {
        unsafe { Self(_mm_cmpeq_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vne(self, b: Self) -> Self {
        unsafe { Self(_mm_cmpneq_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vand(self, b: Self) -> Self {
        unsafe { Self(_mm_and_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vandnot(self, b: Self) -> Self {
        unsafe { Self(_mm_andnot_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vor(self, b: Self) -> Self {
        unsafe { Self(_mm_or_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vxor(self, b: Self) -> Self {
        unsafe { Self(_mm_xor_pd(self.0, b.0)) }
    }

    #[inline(always)]
    pub(crate) fn vselect(mask: Self, when_true: Self, when_false: Self) -> Self {
        unsafe {
            Self(_mm_or_pd(
                _mm_and_pd(mask.0, when_true.0),
                _mm_andnot_pd(mask.0, when_false.0),
            ))
        }
    }

    #[inline(always)]
    pub(crate) fn movemask(self) -> i32 {
        unsafe { _mm_movemask_pd(self.0) }
    }

    #[inline(always)]
    pub(crate) fn vis_finite(self) -> Self {
        self.vabs().vlt(Self::splat(f64::INFINITY))
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(dead_code)]
impl F64x2 {
    #[inline(always)]
    pub(crate) fn splat(v: f64) -> Self {
        Self([v, v])
    }

    #[inline(always)]
    pub(crate) fn new(lo: f64, hi: f64) -> Self {
        Self([lo, hi])
    }

    #[inline(always)]
    pub(crate) fn lo_hi(lo_src: Self, hi_src: Self) -> Self {
        Self([lo_src.0[0], hi_src.0[1]])
    }

    #[inline(always)]
    pub(crate) fn with_lo(self, v: f64) -> Self {
        Self([v, self.0[1]])
    }

    #[inline(always)]
    pub(crate) fn with_hi(self, v: f64) -> Self {
        Self([self.0[0], v])
    }

    #[inline(always)]
    pub(crate) fn lo(self) -> f64 {
        self.0[0]
    }

    #[inline(always)]
    pub(crate) fn hi(self) -> f64 {
        self.0[1]
    }

    #[inline(always)]
    pub(crate) fn to_array(self) -> [f64; 2] {
        self.0
    }

    #[inline(always)]
    pub(crate) fn vadd(self, b: Self) -> Self {
        Self([self.0[0] + b.0[0], self.0[1] + b.0[1]])
    }

    #[inline(always)]
    pub(crate) fn vsub(self, b: Self) -> Self {
        Self([self.0[0] - b.0[0], self.0[1] - b.0[1]])
    }

    #[inline(always)]
    pub(crate) fn vmul(self, b: Self) -> Self {
        Self([self.0[0] * b.0[0], self.0[1] * b.0[1]])
    }

    #[inline(always)]
    pub(crate) fn vdiv(self, b: Self) -> Self {
        Self([self.0[0] / b.0[0], self.0[1] / b.0[1]])
    }

    #[inline(always)]
    pub(crate) fn vsqrt(self) -> Self {
        Self([libm::sqrt(self.0[0]), libm::sqrt(self.0[1])])
    }

    #[inline(always)]
    pub(crate) fn vabs(self) -> Self {
        Self([self.0[0].abs(), self.0[1].abs()])
    }

    #[inline(always)]
    pub(crate) fn vneg(self) -> Self {
        Self([-self.0[0], -self.0[1]])
    }

    /// Ordered-select maximum (`if a > b { a } else { b }`), bit-identical to x86 `_mm_max_pd` / `_mm256_max_pd`.
    #[inline(always)]
    pub(crate) fn vmax(self, b: Self) -> Self {
        Self([
            if self.0[0] > b.0[0] { self.0[0] } else { b.0[0] },
            if self.0[1] > b.0[1] { self.0[1] } else { b.0[1] },
        ])
    }

    /// Ordered-select minimum (`if a < b { a } else { b }`), bit-identical to x86 `_mm_min_pd` / `_mm256_min_pd`.
    #[inline(always)]
    pub(crate) fn vmin(self, b: Self) -> Self {
        Self([
            if self.0[0] < b.0[0] { self.0[0] } else { b.0[0] },
            if self.0[1] < b.0[1] { self.0[1] } else { b.0[1] },
        ])
    }

    #[inline(always)]
    pub(crate) fn vclamp01(self) -> Self {
        let zero = Self::splat(0.0);
        let one = Self::splat(1.0);
        let cl_lo = Self::vselect(self.vlt(zero), zero, self);
        Self::vselect(cl_lo.vgt(one), one, cl_lo)
    }

    #[inline(always)]
    fn mask_pair(a: bool, b: bool) -> Self {
        Self([
            f64::from_bits(if a { u64::MAX } else { 0 }),
            f64::from_bits(if b { u64::MAX } else { 0 }),
        ])
    }

    #[inline(always)]
    pub(crate) fn vge(self, b: Self) -> Self {
        Self::mask_pair(self.0[0] >= b.0[0], self.0[1] >= b.0[1])
    }

    #[inline(always)]
    pub(crate) fn vgt(self, b: Self) -> Self {
        Self::mask_pair(self.0[0] > b.0[0], self.0[1] > b.0[1])
    }

    #[inline(always)]
    pub(crate) fn vle(self, b: Self) -> Self {
        Self::mask_pair(self.0[0] <= b.0[0], self.0[1] <= b.0[1])
    }

    #[inline(always)]
    pub(crate) fn vlt(self, b: Self) -> Self {
        Self::mask_pair(self.0[0] < b.0[0], self.0[1] < b.0[1])
    }

    #[inline(always)]
    pub(crate) fn veq(self, b: Self) -> Self {
        Self::mask_pair(self.0[0] == b.0[0], self.0[1] == b.0[1])
    }

    #[inline(always)]
    pub(crate) fn vne(self, b: Self) -> Self {
        Self::mask_pair(self.0[0] != b.0[0], self.0[1] != b.0[1])
    }

    #[inline(always)]
    pub(crate) fn vand(self, b: Self) -> Self {
        Self([
            f64::from_bits(self.0[0].to_bits() & b.0[0].to_bits()),
            f64::from_bits(self.0[1].to_bits() & b.0[1].to_bits()),
        ])
    }

    #[inline(always)]
    pub(crate) fn vandnot(self, b: Self) -> Self {
        Self([
            f64::from_bits((!self.0[0].to_bits()) & b.0[0].to_bits()),
            f64::from_bits((!self.0[1].to_bits()) & b.0[1].to_bits()),
        ])
    }

    #[inline(always)]
    pub(crate) fn vor(self, b: Self) -> Self {
        Self([
            f64::from_bits(self.0[0].to_bits() | b.0[0].to_bits()),
            f64::from_bits(self.0[1].to_bits() | b.0[1].to_bits()),
        ])
    }

    #[inline(always)]
    pub(crate) fn vxor(self, b: Self) -> Self {
        Self([
            f64::from_bits(self.0[0].to_bits() ^ b.0[0].to_bits()),
            f64::from_bits(self.0[1].to_bits() ^ b.0[1].to_bits()),
        ])
    }

    #[inline(always)]
    pub(crate) fn vselect(mask: Self, when_true: Self, when_false: Self) -> Self {
        let m0 = mask.0[0].to_bits();
        let m1 = mask.0[1].to_bits();
        Self([
            f64::from_bits((m0 & when_true.0[0].to_bits()) | (!m0 & when_false.0[0].to_bits())),
            f64::from_bits((m1 & when_true.0[1].to_bits()) | (!m1 & when_false.0[1].to_bits())),
        ])
    }

    #[inline(always)]
    pub(crate) fn movemask(self) -> i32 {
        (((self.0[0].to_bits() >> 63) & 1) as i32)
            | ((((self.0[1].to_bits() >> 63) & 1) as i32) << 1)
    }

    #[inline(always)]
    pub(crate) fn vis_finite(self) -> Self {
        self.vabs().vlt(Self::splat(f64::INFINITY))
    }
}

/// 2-wide `fast_atan_01` preserving exact polynomial coefficients and Horner evaluation order.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn fast_atan_01_x2(t: F64x2) -> F64x2 {
    let t2 = t.vmul(t);
    let acc = F64x2::splat(0.05265332).vadd(F64x2::splat(-0.01172120).vmul(t2));
    let acc = F64x2::splat(-0.11643287).vadd(t2.vmul(acc));
    let acc = F64x2::splat(0.19354346).vadd(t2.vmul(acc));
    let acc = F64x2::splat(-0.33262347).vadd(t2.vmul(acc));
    let acc = F64x2::splat(0.99997726).vadd(t2.vmul(acc));
    t.vmul(acc)
}

/// Software temporal cache prefetch (`PREFETCHT0` on `x86_64`, no-op elsewhere).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn prefetch_t0<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        _mm_prefetch(ptr as *const i8, _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

/// Software L2 temporal cache prefetch (`PREFETCHT1` on `x86_64`, no-op elsewhere).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn prefetch_t1<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        _mm_prefetch(ptr as *const i8, _MM_HINT_T1);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_fast_atan_01(t: f64) -> f64 {
        let t2 = t * t;
        t * (0.99997726
            + t2 * (-0.33262347
                + t2 * (0.19354346 + t2 * (-0.11643287 + t2 * (0.05265332 - 0.01172120 * t2)))))
    }

    #[test]
    fn f64x2_operations_and_atan_are_bit_exact() {
        let vals = [0.0f64, -0.0, 1e-12, -0.5, 0.25, 0.5, 0.999, 1.0, 1.5, 1e6, -3.5, f64::NAN];
        for &a in &vals {
            for &b in &vals {
                let va = F64x2::new(a, b);
                let vb = F64x2::new(b, a);
                assert_eq!(va.lo().to_bits(), a.to_bits());
                assert_eq!(va.hi().to_bits(), b.to_bits());
                assert_eq!(va.to_array()[0].to_bits(), a.to_bits());
                assert_eq!(va.to_array()[1].to_bits(), b.to_bits());

                if !a.is_nan() && !b.is_nan() {
                    let add = va.vadd(vb);
                    assert_eq!(add.lo().to_bits(), (a + b).to_bits());
                    assert_eq!(add.hi().to_bits(), (b + a).to_bits());

                    let sub = va.vsub(vb);
                    assert_eq!(sub.lo().to_bits(), (a - b).to_bits());
                    assert_eq!(sub.hi().to_bits(), (b - a).to_bits());

                    let mul = va.vmul(vb);
                    assert_eq!(mul.lo().to_bits(), (a * b).to_bits());
                    assert_eq!(mul.hi().to_bits(), (b * a).to_bits());

                    if a != 0.0 && b != 0.0 {
                        let div = va.vdiv(vb);
                        assert_eq!(div.lo().to_bits(), (a / b).to_bits());
                        assert_eq!(div.hi().to_bits(), (b / a).to_bits());
                    }

                    if a >= 0.0 && b >= 0.0 {
                        let sq = va.vsqrt();
                        assert_eq!(sq.lo().to_bits(), libm::sqrt(a).to_bits());
                        assert_eq!(sq.hi().to_bits(), libm::sqrt(b).to_bits());
                    }

                    let mask = va.vge(vb);
                    let sel = F64x2::vselect(mask, va, vb);
                    assert_eq!(sel.lo().to_bits(), (if a >= b { a } else { b }).to_bits());
                    assert_eq!(sel.hi().to_bits(), (if b >= a { b } else { a }).to_bits());
                    let expected_mm = (if a >= b { 1 } else { 0 }) | (if b >= a { 2 } else { 0 });
                    assert_eq!(mask.movemask(), expected_mm);
                }

                assert_eq!(va.vabs().lo().to_bits(), a.abs().to_bits());
                assert_eq!(va.vabs().hi().to_bits(), b.abs().to_bits());
                assert_eq!(va.vneg().lo().to_bits(), (-a).to_bits());
                assert_eq!(va.vneg().hi().to_bits(), (-b).to_bits());

                let expected_c0 = a.clamp(0.0, 1.0);
                let expected_c1 = b.clamp(0.0, 1.0);
                assert_eq!(va.vclamp01().lo().to_bits(), expected_c0.to_bits());
                assert_eq!(va.vclamp01().hi().to_bits(), expected_c1.to_bits());

                let at = fast_atan_01_x2(va.vclamp01());
                assert_eq!(at.lo().to_bits(), scalar_fast_atan_01(expected_c0).to_bits());
                assert_eq!(at.hi().to_bits(), scalar_fast_atan_01(expected_c1).to_bits());
            }
        }
    }

    #[test]
    fn f64x2_lane_helpers_are_bit_exact() {
        let vals = [0.0f64, -0.0, 1.25, -42.5, 1e-18, f64::NAN];
        for &a in &vals {
            for &b in &vals {
                for &c in &vals {
                    for &d in &vals {
                        let ab = F64x2::new(a, b);
                        let cd = F64x2::new(c, d);
                        let lh = F64x2::lo_hi(ab, cd);
                        assert_eq!(lh.lo().to_bits(), a.to_bits());
                        assert_eq!(lh.hi().to_bits(), d.to_bits());

                        let wl = ab.with_lo(c);
                        assert_eq!(wl.lo().to_bits(), c.to_bits());
                        assert_eq!(wl.hi().to_bits(), b.to_bits());

                        let wh = ab.with_hi(d);
                        assert_eq!(wh.lo().to_bits(), a.to_bits());
                        assert_eq!(wh.hi().to_bits(), d.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn f64x2_vmin_vmax_match_sse2_nan_and_signed_zero_semantics() {
        let pairs = [
            (1.5f64, f64::NAN),
            (f64::NAN, 1.5),
            (-0.0, 0.0),
            (0.0, -0.0),
            (1.0, -2.0),
            (-2.0, 1.0),
            (f64::NAN, f64::NAN),
        ];
        for &(a0, b0) in &pairs {
            for &(a1, b1) in &pairs {
                let va = F64x2::new(a0, a1);
                let vb = F64x2::new(b0, b1);
                let vmax = va.vmax(vb);
                let vmin = va.vmin(vb);
                let exp_max0 = if a0 > b0 { a0 } else { b0 };
                let exp_max1 = if a1 > b1 { a1 } else { b1 };
                let exp_min0 = if a0 < b0 { a0 } else { b0 };
                let exp_min1 = if a1 < b1 { a1 } else { b1 };
                assert_eq!(vmax.lo().to_bits(), exp_max0.to_bits(), "vmax lo for ({a0:?},{b0:?})");
                assert_eq!(vmax.hi().to_bits(), exp_max1.to_bits(), "vmax hi for ({a1:?},{b1:?})");
                assert_eq!(vmin.lo().to_bits(), exp_min0.to_bits(), "vmin lo for ({a0:?},{b0:?})");
                assert_eq!(vmin.hi().to_bits(), exp_min1.to_bits(), "vmin hi for ({a1:?},{b1:?})");
            }
        }
    }
}
