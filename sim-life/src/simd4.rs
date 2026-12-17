//! Runtime-dispatched bit-exact 4-wide `f64` AVX2 wrapper (`F64x4`, strictly NO FMA).
//! Every vector method uses `v`-prefixed identifiers to stay compatible with `static_audit.py`.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Cached runtime detection of AVX2 ISA support (never uses FMA).
#[inline(always)]
pub(crate) fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Emit `vzeroupper` before the Windows x64 SEH epilogue so LLVM does not insert
/// `vzeroupper` after `pop` and before `ret` (which breaks `RtlVirtualUnwind` epilogue matching).
#[inline]
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn exit_vzeroupper_win64<T>(val: T) -> T {
    let val = core::hint::black_box(val);
    core::arch::x86_64::_mm256_zeroupper();
    val
}

#[inline(always)]
#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub(crate) unsafe fn exit_vzeroupper_win64<T>(val: T) -> T {
    val
}

#[inline]
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vzeroupper_before_ret_win64() {
    core::arch::x86_64::_mm256_zeroupper();
}

#[inline(always)]
#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub(crate) unsafe fn vzeroupper_before_ret_win64() {}

/// Pin preceding memory writes through `ptr` before emitting `vzeroupper`.
#[inline]
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vzeroupper_after_ptr_win64<T: ?Sized>(ptr: *const T) {
    core::hint::black_box(ptr);
    core::arch::x86_64::_mm256_zeroupper();
}

#[inline(always)]
#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub(crate) unsafe fn vzeroupper_after_ptr_win64<T: ?Sized>(_ptr: *const T) {}

/// Pin preceding writes through `ptr` and small scalar return value `val` before `vzeroupper`.
#[inline]
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vzeroupper_after_ptr_with_win64<P: ?Sized, T>(ptr: *const P, val: T) -> T {
    core::hint::black_box(ptr);
    let val = core::hint::black_box(val);
    core::arch::x86_64::_mm256_zeroupper();
    val
}

#[inline(always)]
#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub(crate) unsafe fn vzeroupper_after_ptr_with_win64<P: ?Sized, T>(_ptr: *const P, val: T) -> T {
    val
}

/// 4-wide packed `f64` AVX2 register (`lanes 0..=3`).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub(crate) struct F64x4(pub(crate) __m256d);

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
impl F64x4 {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn splat(v: f64) -> Self {
        Self(_mm256_set1_pd(v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn new(v0: f64, v1: f64, v2: f64, v3: f64) -> Self {
        Self(_mm256_setr_pd(v0, v1, v2, v3))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn load_unaligned(src: &[f64; 4]) -> Self {
        Self(unsafe { _mm256_loadu_pd(src.as_ptr()) })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn store_unaligned(self, dst: &mut [f64; 4]) {
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), self.0) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn to_array(self) -> [f64; 4] {
        let mut out = [0.0f64; 4];
        unsafe { _mm256_storeu_pd(out.as_mut_ptr(), self.0) };
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn lane(self, idx: usize) -> f64 {
        self.to_array()[idx]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn with_lane(self, idx: usize, v: f64) -> Self {
        let mut arr = self.to_array();
        arr[idx] = v;
        Self::new(arr[0], arr[1], arr[2], arr[3])
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vadd(self, b: Self) -> Self {
        Self(_mm256_add_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vsub(self, b: Self) -> Self {
        Self(_mm256_sub_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vmul(self, b: Self) -> Self {
        Self(_mm256_mul_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vdiv(self, b: Self) -> Self {
        Self(_mm256_div_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vsqrt(self) -> Self {
        Self(_mm256_sqrt_pd(self.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vabs(self) -> Self {
        Self(_mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vneg(self) -> Self {
        Self(_mm256_xor_pd(_mm256_set1_pd(-0.0), self.0))
    }

    /// x86 `_mm256_max_pd` ordered-select (`if a > b { a } else { b }`): returns `b` whenever
    /// either lane is `NaN` or on `±0.0` ties (matching `select_max` and `F64x2::vmax`,
    /// intentionally distinct from `f64::max` on `(finite, NaN)`). Put constant `>= 0.0` in `b`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vmax(self, b: Self) -> Self {
        Self(_mm256_max_pd(self.0, b.0))
    }

    /// x86 `_mm256_min_pd` ordered-select (`if a < b { a } else { b }`): returns `b` on `NaN` or `±0.0` ties.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vmin(self, b: Self) -> Self {
        Self(_mm256_min_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vclamp01(self) -> Self {
        let zero = Self::splat(0.0);
        let one = Self::splat(1.0);
        let cl_lo = Self::vselect(self.vlt(zero), zero, self);
        Self::vselect(cl_lo.vgt(one), one, cl_lo)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vge(self, b: Self) -> Self {
        Self(_mm256_cmp_pd::<_CMP_GE_OQ>(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vgt(self, b: Self) -> Self {
        Self(_mm256_cmp_pd::<_CMP_GT_OQ>(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vle(self, b: Self) -> Self {
        Self(_mm256_cmp_pd::<_CMP_LE_OQ>(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vlt(self, b: Self) -> Self {
        Self(_mm256_cmp_pd::<_CMP_LT_OQ>(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn veq(self, b: Self) -> Self {
        Self(_mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vne(self, b: Self) -> Self {
        Self(_mm256_cmp_pd::<_CMP_NEQ_UQ>(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vand(self, b: Self) -> Self {
        Self(_mm256_and_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vandnot(self, b: Self) -> Self {
        Self(_mm256_andnot_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vor(self, b: Self) -> Self {
        Self(_mm256_or_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vxor(self, b: Self) -> Self {
        Self(_mm256_xor_pd(self.0, b.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vselect(mask: Self, when_true: Self, when_false: Self) -> Self {
        Self(_mm256_blendv_pd(when_false.0, when_true.0, mask.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn movemask(self) -> i32 {
        _mm256_movemask_pd(self.0)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vis_finite(self) -> Self {
        self.vabs().vlt(Self::splat(f64::INFINITY))
    }

    /// Returns a mask vector whose bit 63 in each 64-bit lane is `1` iff that lane is
    /// non-finite (`±Inf`, `qNaN`, or `sNaN`), and `0` for all finite lanes (`±0.0`,
    /// subnormals, and normals). Uses pure integer AVX2 ops so MXCSR exception status
    /// flags are never modified for any of the `2^64` IEEE-754 bit patterns.
    /// Lower bits (0..62) are unspecified; consume via `movemask`, `vselect`, or bitwise
    /// ops feeding bit-63 consumers.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn vnonfin_sign(self) -> Self {
        let abs_mask = _mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFFu64 as i64);
        let bias = _mm256_set1_epi64x(0x0010_0000_0000_0000u64 as i64);
        let a = _mm256_and_si256(_mm256_castpd_si256(self.0), abs_mask);
        Self(_mm256_castsi256_pd(_mm256_add_epi64(a, bias)))
    }
}

/// 4-wide `fast_atan_01` preserving exact polynomial coefficients and Horner evaluation order.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(dead_code)]
pub(crate) fn fast_atan_01_x4(t: F64x4) -> F64x4 {
    let t2 = t.vmul(t);
    let acc = F64x4::splat(0.05265332).vadd(F64x4::splat(-0.01172120).vmul(t2));
    let acc = F64x4::splat(-0.11643287).vadd(t2.vmul(acc));
    let acc = F64x4::splat(0.19354346).vadd(t2.vmul(acc));
    let acc = F64x4::splat(-0.33262347).vadd(t2.vmul(acc));
    let acc = F64x4::splat(0.99997726).vadd(t2.vmul(acc));
    t.vmul(acc)
}

/// 4-wide no-FMA AVX2 chunk stepper for `ModalFlora`, caching shared `Arc<ModalCoeffs>` in YMM registers
/// while preserving 0-ULP IEEE-754 identity with `ModalFlora::step`.
#[cfg(all(test, target_arch = "x86_64"))]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn step_modal_flora_chunk_avx2(
    chunk: &mut [crate::modal::ModalFlora],
    base_uv: &[[f64; 2]],
    surge: f64,
    dt: f64,
) {
    let n_cells = base_uv.len();
    let len = chunk.len();
    if n_cells == 0 || len == 0 {
        vzeroupper_after_ptr_win64(chunk.as_ptr());
        return;
    }
    let dt_bits = dt.to_bits();
    let hv = F64x4::splat(dt);
    let zero = F64x4::splat(0.0);
    let mut cached_ptr: *const crate::modal::ModalCoeffs = core::ptr::null();
    let mut cached_dt_ok = false;
    let mut fp_x = zero;
    let mut fp_y = zero;
    let mut fp_z = zero;
    let mut w2 = zero;
    let mut inv_d = zero;

    for i in 0..len {
        if i + 8 < len {
            let p8 = (&chunk[i + 8] as *const crate::modal::ModalFlora) as *const u8;
            crate::simd2::prefetch_t0(p8);
            crate::simd2::prefetch_t0(p8.add(64));
        }
        let f = &mut chunk[i];
        let ci = usize::from(f.cell);
        let uv = base_uv[if ci < n_cells { ci } else { ci % n_cells }];
        let flow = [uv[0] * surge, uv[1] * surge, 0.0];
        if f.detail.is_none() {
            if f.last_flow != flow {
                f.last_flow = flow;
            }
            if flow == [0.0; 3] && f.q == [0.0; 4] && f.q_dot == [0.0; 4] {
                continue;
            }
            let ptr = std::sync::Arc::as_ptr(&f.coeffs.0);
            if ptr != cached_ptr {
                let c = &*ptr;
                cached_ptr = ptr;
                cached_dt_ok = c.cached_dt_bits == dt_bits;
                if cached_dt_ok {
                    fp_x = F64x4::load_unaligned(&c.flow_proj_x);
                    fp_y = F64x4::load_unaligned(&c.flow_proj_y);
                    fp_z = F64x4::load_unaligned(&c.flow_proj_z);
                    w2 = F64x4::load_unaligned(&c.cached_w2);
                    inv_d = F64x4::load_unaligned(&c.cached_inv_denom);
                }
            }
            if cached_dt_ok {
                let fx = F64x4::splat(flow[0]);
                let fy = F64x4::splat(flow[1]);
                let fz = F64x4::splat(flow[2]);
                let f_mod = fp_x.vmul(fx).vadd(fp_y.vmul(fy)).vadd(fp_z.vmul(fz));
                let qv = F64x4::load_unaligned(&f.q);
                let qdv = F64x4::load_unaligned(&f.q_dot);
                let qd_new = qdv.vadd(hv.vmul(f_mod.vsub(w2.vmul(qv)))).vmul(inv_d);
                let q_new = qv.vadd(hv.vmul(qd_new));
                qd_new.store_unaligned(&mut f.q_dot);
                q_new.store_unaligned(&mut f.q);
                continue;
            }
        }
        f.step(flow, dt);
        cached_ptr = core::ptr::null();
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FloraSwayState {
    pub q: [f64; 4],
    pub q_dot: [f64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FloraSwayMeta {
    pub cell: u16,
    pub coeffs_idx: u16,
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FloraCoeffsFlat {
    pub flow_proj_x: [f64; 4],
    pub flow_proj_y: [f64; 4],
    pub flow_proj_z: [f64; 4],
    pub cached_w2: [f64; 4],
    pub cached_inv_denom: [f64; 4],
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn step_modal_flora_cold_item(item: &mut crate::modal::ModalFlora, flow: [f64; 3], dt: f64) {
    item.step(flow, dt);
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn step_modal_flora_hot_chunk_avx2(
    hot_chunk: &mut [FloraSwayState],
    meta_chunk: &[FloraSwayMeta],
    items_chunk: &mut [crate::modal::ModalFlora],
    coeffs: &[FloraCoeffsFlat],
    base_uv: &[[f64; 2]],
    surge: f64,
    dt: f64,
) {
    let n_cells = base_uv.len();
    let len = hot_chunk
        .len()
        .min(meta_chunk.len())
        .min(items_chunk.len());
    if n_cells == 0 || len == 0 {
        return;
    }
    let hv = F64x4::splat(dt);
    let zero = F64x4::splat(0.0);
    let mut cached_cidx = u16::MAX;
    let mut fp_x = zero;
    let mut fp_y = zero;
    let mut fp_z = zero;
    let mut w2 = zero;
    let mut inv_d = zero;

    for i in 0..len {
        let m = meta_chunk[i];
        let ci = usize::from(m.cell);
        let uv = base_uv[if ci < n_cells { ci } else { ci % n_cells }];
        let flow = [uv[0] * surge, uv[1] * surge, 0.0];
        let cidx = m.coeffs_idx;
        if cidx == u16::MAX {
            step_modal_flora_cold_item(&mut items_chunk[i], flow, dt);
            continue;
        }
        let st = &mut hot_chunk[i];
        if flow == [0.0; 3] && st.q == [0.0; 4] && st.q_dot == [0.0; 4] {
            continue;
        }
        if cidx != cached_cidx {
            let c = &coeffs[usize::from(cidx)];
            cached_cidx = cidx;
            fp_x = F64x4::load_unaligned(&c.flow_proj_x);
            fp_y = F64x4::load_unaligned(&c.flow_proj_y);
            fp_z = F64x4::load_unaligned(&c.flow_proj_z);
            w2 = F64x4::load_unaligned(&c.cached_w2);
            inv_d = F64x4::load_unaligned(&c.cached_inv_denom);
        }
        let fx = F64x4::splat(flow[0]);
        let fy = F64x4::splat(flow[1]);
        let fz = F64x4::splat(flow[2]);
        let f_mod = fp_x.vmul(fx).vadd(fp_y.vmul(fy)).vadd(fp_z.vmul(fz));
        let qv = F64x4::load_unaligned(&st.q);
        let qdv = F64x4::load_unaligned(&st.q_dot);
        let qd_new = qdv.vadd(hv.vmul(f_mod.vsub(w2.vmul(qv)))).vmul(inv_d);
        let q_new = qv.vadd(hv.vmul(qd_new));
        qd_new.store_unaligned(&mut st.q_dot);
        q_new.store_unaligned(&mut st.q);
    }
    vzeroupper_after_ptr_win64(hot_chunk.as_ptr());
}

#[cfg(test)]
pub(crate) fn step_modal_flora_hot_chunk_scalar(
    hot_chunk: &mut [FloraSwayState],
    meta_chunk: &[FloraSwayMeta],
    items_chunk: &mut [crate::modal::ModalFlora],
    coeffs: &[FloraCoeffsFlat],
    base_uv: &[[f64; 2]],
    surge: f64,
    dt: f64,
    cold_step: fn(&mut crate::modal::ModalFlora, [f64; 3], f64),
) {
    let n_cells = base_uv.len();
    let len = hot_chunk
        .len()
        .min(meta_chunk.len())
        .min(items_chunk.len());
    if n_cells == 0 || len == 0 {
        return;
    }
    for i in 0..len {
        let m = meta_chunk[i];
        let ci = usize::from(m.cell);
        let uv = base_uv[if ci < n_cells { ci } else { ci % n_cells }];
        let flow = [uv[0] * surge, uv[1] * surge, 0.0];
        let cidx = m.coeffs_idx;
        if cidx == u16::MAX {
            cold_step(&mut items_chunk[i], flow, dt);
            continue;
        }
        let st = &mut hot_chunk[i];
        if flow == [0.0; 3] && st.q == [0.0; 4] && st.q_dot == [0.0; 4] {
            continue;
        }
        let c = &coeffs[usize::from(cidx)];
        for mode_i in 0..4 {
            let f_m = (c.flow_proj_x[mode_i] * flow[0] + c.flow_proj_y[mode_i] * flow[1])
                + c.flow_proj_z[mode_i] * flow[2];
            let qd_new = (st.q_dot[mode_i] + dt * (f_m - c.cached_w2[mode_i] * st.q[mode_i]))
                * c.cached_inv_denom[mode_i];
            st.q_dot[mode_i] = qd_new;
            st.q[mode_i] += dt * qd_new;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn step_modal_flora_hot_chunk_avx2_prescaled_inner<const ALL_HOT: bool>(
    hot_chunk: &mut [FloraSwayState],
    meta_chunk: &[FloraSwayMeta],
    items_chunk: &mut [crate::modal::ModalFlora],
    coeffs: &[FloraCoeffsFlat],
    hot_flow: &[[f64; 2]],
    base_uv: &[[f64; 2]],
    surge: f64,
    dt: f64,
) {
    let n_cells = hot_flow.len().min(base_uv.len());
    let len = if ALL_HOT {
        hot_chunk.len().min(meta_chunk.len())
    } else {
        hot_chunk
            .len()
            .min(meta_chunk.len())
            .min(items_chunk.len())
    };
    if n_cells == 0 || len == 0 {
        return;
    }
    let hv = F64x4::splat(dt);
    let zero = F64x4::splat(0.0);
    let mut cached_cidx = u16::MAX;
    let mut fp_x = zero;
    let mut fp_y = zero;
    let mut fp_z = zero;
    let mut w2 = zero;
    let mut inv_d = zero;

    for i in 0..len {
        let m = meta_chunk[i];
        let ci = usize::from(m.cell);
        let c_idx = if ci < n_cells { ci } else { ci % n_cells };
        let cidx = m.coeffs_idx;
        if !ALL_HOT && cidx == u16::MAX {
            let uv = base_uv[c_idx];
            step_modal_flora_cold_item(
                &mut items_chunk[i],
                [uv[0] * surge, uv[1] * surge, 0.0],
                dt,
            );
            continue;
        }
        debug_assert_ne!(cidx, u16::MAX);
        let f2 = hot_flow[c_idx];
        let st = &mut hot_chunk[i];
        if f2[0] == 0.0 && f2[1] == 0.0 && st.q == [0.0; 4] && st.q_dot == [0.0; 4] {
            continue;
        }
        if cidx != cached_cidx {
            let c = &coeffs[usize::from(cidx)];
            cached_cidx = cidx;
            fp_x = F64x4::load_unaligned(&c.flow_proj_x);
            fp_y = F64x4::load_unaligned(&c.flow_proj_y);
            fp_z = F64x4::load_unaligned(&c.flow_proj_z);
            w2 = F64x4::load_unaligned(&c.cached_w2);
            inv_d = F64x4::load_unaligned(&c.cached_inv_denom);
        }
        let fx = F64x4::splat(f2[0]);
        let fy = F64x4::splat(f2[1]);
        let fz = zero;
        let f_mod = fp_x.vmul(fx).vadd(fp_y.vmul(fy)).vadd(fp_z.vmul(fz));
        let qv = F64x4::load_unaligned(&st.q);
        let qdv = F64x4::load_unaligned(&st.q_dot);
        let qd_new = qdv.vadd(hv.vmul(f_mod.vsub(w2.vmul(qv)))).vmul(inv_d);
        let q_new = qv.vadd(hv.vmul(qd_new));
        qd_new.store_unaligned(&mut st.q_dot);
        q_new.store_unaligned(&mut st.q);
    }
    vzeroupper_after_ptr_win64(hot_chunk.as_ptr());
}

/// Steps a modal-flora sway tile using pre-scaled per-cell flows and an all-hot fast path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn step_modal_flora_hot_chunk_avx2_prescaled(
    hot_chunk: &mut [FloraSwayState],
    meta_chunk: &[FloraSwayMeta],
    items_chunk: &mut [crate::modal::ModalFlora],
    coeffs: &[FloraCoeffsFlat],
    hot_flow: &[[f64; 2]],
    base_uv: &[[f64; 2]],
    surge: f64,
    all_hot: bool,
    dt: f64,
) {
    if all_hot {
        step_modal_flora_hot_chunk_avx2_prescaled_inner::<true>(
            hot_chunk,
            meta_chunk,
            items_chunk,
            coeffs,
            hot_flow,
            base_uv,
            surge,
            dt,
        );
    } else {
        step_modal_flora_hot_chunk_avx2_prescaled_inner::<false>(
            hot_chunk,
            meta_chunk,
            items_chunk,
            coeffs,
            hot_flow,
            base_uv,
            surge,
            dt,
        );
    }
}

fn step_modal_flora_hot_chunk_scalar_prescaled_inner<const ALL_HOT: bool>(
    hot_chunk: &mut [FloraSwayState],
    meta_chunk: &[FloraSwayMeta],
    items_chunk: &mut [crate::modal::ModalFlora],
    coeffs: &[FloraCoeffsFlat],
    hot_flow: &[[f64; 2]],
    base_uv: &[[f64; 2]],
    surge: f64,
    dt: f64,
    cold_step: fn(&mut crate::modal::ModalFlora, [f64; 3], f64),
) {
    let n_cells = hot_flow.len().min(base_uv.len());
    let len = if ALL_HOT {
        hot_chunk.len().min(meta_chunk.len())
    } else {
        hot_chunk
            .len()
            .min(meta_chunk.len())
            .min(items_chunk.len())
    };
    if n_cells == 0 || len == 0 {
        return;
    }
    for i in 0..len {
        let m = meta_chunk[i];
        let ci = usize::from(m.cell);
        let c_idx = if ci < n_cells { ci } else { ci % n_cells };
        let cidx = m.coeffs_idx;
        if !ALL_HOT && cidx == u16::MAX {
            let uv = base_uv[c_idx];
            cold_step(
                &mut items_chunk[i],
                [uv[0] * surge, uv[1] * surge, 0.0],
                dt,
            );
            continue;
        }
        debug_assert_ne!(cidx, u16::MAX);
        let f2 = hot_flow[c_idx];
        let flow = [f2[0], f2[1], 0.0];
        let st = &mut hot_chunk[i];
        if f2[0] == 0.0 && f2[1] == 0.0 && st.q == [0.0; 4] && st.q_dot == [0.0; 4] {
            continue;
        }
        let c = &coeffs[usize::from(cidx)];
        for mode_i in 0..4 {
            let f_m = (c.flow_proj_x[mode_i] * flow[0] + c.flow_proj_y[mode_i] * flow[1])
                + c.flow_proj_z[mode_i] * flow[2];
            let qd_new = (st.q_dot[mode_i] + dt * (f_m - c.cached_w2[mode_i] * st.q[mode_i]))
                * c.cached_inv_denom[mode_i];
            st.q_dot[mode_i] = qd_new;
            st.q[mode_i] += dt * qd_new;
        }
    }
}

/// Scalar counterpart to `step_modal_flora_hot_chunk_avx2_prescaled`.
pub(crate) fn step_modal_flora_hot_chunk_scalar_prescaled(
    hot_chunk: &mut [FloraSwayState],
    meta_chunk: &[FloraSwayMeta],
    items_chunk: &mut [crate::modal::ModalFlora],
    coeffs: &[FloraCoeffsFlat],
    hot_flow: &[[f64; 2]],
    base_uv: &[[f64; 2]],
    surge: f64,
    all_hot: bool,
    dt: f64,
    cold_step: fn(&mut crate::modal::ModalFlora, [f64; 3], f64),
) {
    if all_hot {
        step_modal_flora_hot_chunk_scalar_prescaled_inner::<true>(
            hot_chunk,
            meta_chunk,
            items_chunk,
            coeffs,
            hot_flow,
            base_uv,
            surge,
            dt,
            cold_step,
        );
    } else {
        step_modal_flora_hot_chunk_scalar_prescaled_inner::<false>(
            hot_chunk,
            meta_chunk,
            items_chunk,
            coeffs,
            hot_flow,
            base_uv,
            surge,
            dt,
            cold_step,
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn scalar_fast_atan_01(t: f64) -> f64 {
        let t2 = t * t;
        t * (0.99997726
            + t2 * (-0.33262347
                + t2 * (0.19354346 + t2 * (-0.11643287 + t2 * (0.05265332 - 0.01172120 * t2)))))
    }

    #[target_feature(enable = "avx2")]
    fn check_ops_avx2(a: f64, b: f64, c: f64, d: f64) {
        let va = F64x4::new(a, b, c, d);
        let vb = F64x4::new(b, c, d, a);
        let arr_a = [a, b, c, d];
        let arr_b = [b, c, d, a];

        for k in 0..4 {
            assert_eq!(va.lane(k).to_bits(), arr_a[k].to_bits());
            assert_eq!(va.to_array()[k].to_bits(), arr_a[k].to_bits());
            let w = va.with_lane(k, arr_b[k]);
            for j in 0..4 {
                let exp = if j == k { arr_b[k] } else { arr_a[j] };
                assert_eq!(w.lane(j).to_bits(), exp.to_bits());
            }
        }

        let all_non_nan = !a.is_nan() && !b.is_nan() && !c.is_nan() && !d.is_nan();
        if all_non_nan {
            let add = va.vadd(vb).to_array();
            let sub = va.vsub(vb).to_array();
            let mul = va.vmul(vb).to_array();
            for k in 0..4 {
                assert_eq!(add[k].to_bits(), (arr_a[k] + arr_b[k]).to_bits());
                assert_eq!(sub[k].to_bits(), (arr_a[k] - arr_b[k]).to_bits());
                assert_eq!(mul[k].to_bits(), (arr_a[k] * arr_b[k]).to_bits());
            }
            if arr_a.iter().all(|&x| x != 0.0) && arr_b.iter().all(|&x| x != 0.0) {
                let div = va.vdiv(vb).to_array();
                for k in 0..4 {
                    assert_eq!(div[k].to_bits(), (arr_a[k] / arr_b[k]).to_bits());
                }
            }
            if arr_a.iter().all(|&x| x >= 0.0) {
                let sq = va.vsqrt().to_array();
                for k in 0..4 {
                    assert_eq!(sq[k].to_bits(), libm::sqrt(arr_a[k]).to_bits());
                }
            }

            let mask_ge = va.vge(vb);
            let sel = F64x4::vselect(mask_ge, va, vb).to_array();
            let mut expected_mm = 0i32;
            for k in 0..4 {
                let exp = if arr_a[k] >= arr_b[k] {
                    expected_mm |= 1 << k;
                    arr_a[k]
                } else {
                    arr_b[k]
                };
                assert_eq!(sel[k].to_bits(), exp.to_bits());
            }
            assert_eq!(mask_ge.movemask(), expected_mm);

            let mut mm_gt = 0i32;
            let mut mm_le = 0i32;
            let mut mm_lt = 0i32;
            for k in 0..4 {
                if arr_a[k] > arr_b[k] { mm_gt |= 1 << k; }
                if arr_a[k] <= arr_b[k] { mm_le |= 1 << k; }
                if arr_a[k] < arr_b[k] { mm_lt |= 1 << k; }
            }
            assert_eq!(va.vgt(vb).movemask(), mm_gt);
            assert_eq!(va.vle(vb).movemask(), mm_le);
            assert_eq!(va.vlt(vb).movemask(), mm_lt);
        }
        let mut mm_ne = 0i32;
        for k in 0..4 {
            if arr_a[k] != arr_b[k] {
                mm_ne |= 1 << k;
            }
        }
        assert_eq!(va.vne(vb).movemask(), mm_ne);

        let vabs = va.vabs().to_array();
        let vneg = va.vneg().to_array();
        let vcl = va.vclamp01().to_array();
        let vat = fast_atan_01_x4(va.vclamp01()).to_array();
        for k in 0..4 {
            assert_eq!(vabs[k].to_bits(), arr_a[k].abs().to_bits());
            assert_eq!(vneg[k].to_bits(), (-arr_a[k]).to_bits());
            let c01 = arr_a[k].clamp(0.0, 1.0);
            assert_eq!(vcl[k].to_bits(), c01.to_bits());
            assert_eq!(vat[k].to_bits(), scalar_fast_atan_01(c01).to_bits());
        }
    }

    #[target_feature(enable = "avx2")]
    fn check_minmax_avx2(a: [f64; 4], b: [f64; 4]) {
        let va = F64x4::new(a[0], a[1], a[2], a[3]);
        let vb = F64x4::new(b[0], b[1], b[2], b[3]);
        let vmax = va.vmax(vb).to_array();
        let vmin = va.vmin(vb).to_array();
        for k in 0..4 {
            let exp_max = if a[k] > b[k] { a[k] } else { b[k] };
            let exp_min = if a[k] < b[k] { a[k] } else { b[k] };
            assert_eq!(vmax[k].to_bits(), exp_max.to_bits(), "vmax lane {k}");
            assert_eq!(vmin[k].to_bits(), exp_min.to_bits(), "vmin lane {k}");
        }
    }

    #[test]
    fn f64x4_operations_and_atan_are_bit_exact() {
        if !avx2_available() {
            return;
        }
        let vals = [0.0f64, -0.0, 1e-12, -0.5, 0.25, 0.5, 0.999, 1.0, 1.5, 1e6, -3.5, f64::NAN];
        for &a in &vals {
            for &b in &vals {
                for &c in &[0.0f64, -0.0, 0.37, 1.0, f64::NAN] {
                    for &d in &[-0.25f64, 0.75, -3.5, 1.25] {
                        unsafe { check_ops_avx2(a, b, c, d) };
                    }
                }
            }
        }
    }

    #[test]
    fn f64x4_vmin_vmax_match_avx_nan_and_signed_zero_semantics() {
        if !avx2_available() {
            return;
        }
        // Explicit ordered-select contract assertions (distinct from Rust `f64::max` on `(1.5, NaN)`):
        // `_mm256_max_pd` / `_mm256_min_pd` select `b` whenever `a > b` / `a < b` is false (`NaN` or `±0.0`).
        unsafe {
            assert!(F64x4::splat(1.5).vmax(F64x4::splat(f64::NAN)).lane(0).is_nan());
            assert_eq!(F64x4::splat(f64::NAN).vmax(F64x4::splat(1.5)).lane(0).to_bits(), 1.5f64.to_bits());
            assert!(F64x4::splat(1.5).vmin(F64x4::splat(f64::NAN)).lane(0).is_nan());
            assert_eq!(F64x4::splat(f64::NAN).vmin(F64x4::splat(1.5)).lane(0).to_bits(), 1.5f64.to_bits());
            assert_eq!(F64x4::splat(-0.0).vmax(F64x4::splat(0.0)).lane(0).to_bits(), 0.0f64.to_bits());
            assert_eq!(F64x4::splat(0.0).vmax(F64x4::splat(-0.0)).lane(0).to_bits(), (-0.0f64).to_bits());
        }
        // Finite-constant floor parity: constant `c` in operand `b` gives exact ordered-select across all inputs.
        for &c in &[0.0f64, 1e-30, 1e-18] {
            let vc = unsafe { F64x4::splat(c) };
            let probes = [f64::NAN, -0.0, 0.0, f64::NEG_INFINITY, f64::INFINITY, -1.5, 1.5];
            for &x in &probes {
                let got = unsafe { F64x4::splat(x).vmax(vc).lane(0) };
                let exp = if x > c { x } else { c };
                assert_eq!(got.to_bits(), exp.to_bits(), "floor vmax({x:?}, {c:?})");
            }
        }
        let pairs = [
            (1.5f64, f64::NAN),
            (f64::NAN, 1.5),
            (-0.0, 0.0),
            (0.0, -0.0),
            (1.0, -2.0),
            (-2.0, 1.0),
            (f64::NAN, f64::NAN),
        ];
        for &p0 in &pairs {
            for &p1 in &pairs {
                for &p2 in &[pairs[0], pairs[2], pairs[4]] {
                    for &p3 in &[pairs[1], pairs[3], pairs[6]] {
                        unsafe {
                            check_minmax_avx2([p0.0, p1.0, p2.0, p3.0], [p0.1, p1.1, p2.1, p3.1]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn modal_flora_avx2_chunk_matches_step_bit_exact() {
        if !avx2_available() {
            return;
        }
        use crate::development::{develop, eight_form_fixtures};
        use crate::mechanics::DT;
        use crate::modal::{ModalFlora, MODES};

        let fixtures = eight_form_fixtures();
        let g1 = develop(&fixtures[7].1, 1.0, 0.0);
        let g2 = develop(&fixtures[2].1, 1.0, 0.0);
        let tmpl1 = ModalFlora::from_graph(1, 0, [0.0; 3], &g1, 5.0e4, 24);
        let mut tmpl2 = ModalFlora::from_graph(2, 0, [0.0; 3], &g2, 3.0e4, 20);
        {
            let coeffs2 = std::sync::Arc::make_mut(&mut tmpl2.coeffs.0);
            coeffs2.flow_proj_z = [-0.015, 0.022, -0.009, 0.004];
        }

        let base_uv = [
            [0.0, 0.0],
            [0.08, -0.05],
            [-0.12, 0.09],
            [-0.0, 0.0],
            [0.03, 0.11],
        ];

        let mut promoted = tmpl1.clone();
        promoted.promote_to_xpbd();

        let mut chunk_avx = vec![
            tmpl1.fast_clone_at(10, 0, [0.0; 3], 4),
            tmpl1.fast_clone_at(11, 1, [0.0; 3], 4),
            tmpl2.fast_clone_at(12, 2, [0.0; 3], 4),
            tmpl1.fast_clone_at(13, 3, [0.0; 3], 4),
            promoted.clone(),
            tmpl2.fast_clone_at(14, 4, [0.0; 3], 4),
            tmpl1.fast_clone_at(15, 0, [0.0; 3], 4),
        ];
        chunk_avx[6].q = [1e-4, -2e-4, 5e-5, -1e-5];
        chunk_avx[6].q_dot = [-3e-4, 1e-4, -4e-5, 2e-5];
        let mut chunk_ref = chunk_avx.clone();

        for step_idx in 0..8 {
            let dt = if step_idx == 5 { DT * 0.5 } else { DT };
            let surge = if step_idx % 2 == 0 { 1.0 } else { 1.45 };
            unsafe { step_modal_flora_chunk_avx2(&mut chunk_avx, &base_uv, surge, dt) };
            for f in &mut chunk_ref {
                let uv = base_uv[usize::from(f.cell) % base_uv.len()];
                let flow = [uv[0] * surge, uv[1] * surge, 0.0];
                f.step(flow, dt);
            }
            for (idx, (fa, fr)) in chunk_avx.iter().zip(&chunk_ref).enumerate() {
                for d in 0..3 {
                    assert_eq!(
                        fa.last_flow[d].to_bits(),
                        fr.last_flow[d].to_bits(),
                        "step {step_idx} flora {idx} last_flow[{d}]"
                    );
                }
                for m in 0..MODES {
                    assert_eq!(
                        fa.q[m].to_bits(),
                        fr.q[m].to_bits(),
                        "step {step_idx} flora {idx} q[{m}]"
                    );
                    assert_eq!(
                        fa.q_dot[m].to_bits(),
                        fr.q_dot[m].to_bits(),
                        "step {step_idx} flora {idx} q_dot[{m}]"
                    );
                }
                assert_eq!(
                    fa.coeffs.0.cached_dt_bits,
                    fr.coeffs.0.cached_dt_bits,
                    "step {step_idx} flora {idx} cached_dt_bits"
                );
            }
        }
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    #[allow(deprecated)]
    unsafe fn check_vnonfin_sign_avx2() {
        let saved = _mm_getcsr();
        _mm_setcsr(saved & !0x3F);

        let zero = F64x4::splat(0.0);
        let cases: [([f64; 4], i32); 4] = [
            ([0.0, -0.0, 1.0, -1.0], 0b0000),
            (
                [f64::MIN_POSITIVE, f64::MIN_POSITIVE / 2.0, f64::MAX, -f64::MAX],
                0b0000,
            ),
            (
                [
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NAN,
                    f64::from_bits(0x7FF0_0000_0000_0001),
                ],
                0b1111,
            ),
            (
                [
                    f64::from_bits(0x7FEF_FFFF_FFFF_FFFF),
                    f64::from_bits(0xFFEF_FFFF_FFFF_FFFF),
                    f64::from_bits(0xFFF0_0000_0000_0000),
                    f64::from_bits(0xFFFF_FFFF_FFFF_FFFF),
                ],
                0b1100,
            ),
        ];
        for &(vals, exp_mask) in &cases {
            let v = F64x4::load_unaligned(&vals);
            let nonfin = v.vnonfin_sign();
            assert_eq!(nonfin.movemask(), exp_mask);
            assert_eq!(_mm_getcsr() & 0x3F, 0);
            let sel = F64x4::vselect(nonfin, zero, v).to_array();
            for lane in 0..4 {
                let expected_bits = if vals[lane].is_finite() {
                    vals[lane].to_bits()
                } else {
                    0.0f64.to_bits()
                };
                assert_eq!(sel[lane].to_bits(), expected_bits);
            }
        }
        assert_eq!(
            F64x4::vselect(F64x4::splat(-0.0).vnonfin_sign(), zero, F64x4::splat(-0.0))
                .to_array()[0]
                .to_bits(),
            (-0.0f64).to_bits()
        );

        _mm_setcsr(saved);
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    #[test]
    fn vnonfin_sign_exact_and_mxcsr_clean() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        unsafe { check_vnonfin_sign_avx2() };
    }
}
