//! Runtime-dispatched 4-wide AVX2 (`F64x4`, strictly NO FMA) pelagic Live Nonlinear Hybrid
//! Palindromic `SGS4` solver + pre-split GS/Jacobi lists + `HINGE_MODE` specialization.
//! Maintains 0-ULP IEEE-754 parity with scalar and SSE2 `F64x2`.

use super::*;
use crate::simd4::{fast_atan_01_x4, F64x4};

#[inline]
#[target_feature(enable = "avx2")]
fn add3_x4(a: [F64x4; 3], b: [F64x4; 3]) -> [F64x4; 3] {
    [a[0].vadd(b[0]), a[1].vadd(b[1]), a[2].vadd(b[2])]
}

#[inline]
#[target_feature(enable = "avx2")]
fn sub3_x4(a: [F64x4; 3], b: [F64x4; 3]) -> [F64x4; 3] {
    [a[0].vsub(b[0]), a[1].vsub(b[1]), a[2].vsub(b[2])]
}

#[inline]
#[target_feature(enable = "avx2")]
fn scale3_x4(a: [F64x4; 3], s: F64x4) -> [F64x4; 3] {
    [a[0].vmul(s), a[1].vmul(s), a[2].vmul(s)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn dot3_x4(a: [F64x4; 3], b: [F64x4; 3]) -> F64x4 {
    a[0].vmul(b[0]).vadd(a[1].vmul(b[1])).vadd(a[2].vmul(b[2]))
}

#[inline]
#[target_feature(enable = "avx2")]
fn cross3_x4(a: [F64x4; 3], b: [F64x4; 3]) -> [F64x4; 3] {
    [
        a[1].vmul(b[2]).vsub(a[2].vmul(b[1])),
        a[2].vmul(b[0]).vsub(a[0].vmul(b[2])),
        a[0].vmul(b[1]).vsub(a[1].vmul(b[0])),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn vclamp_x4(x: F64x4, lo: F64x4, hi: F64x4) -> F64x4 {
    let cl_lo = F64x4::vselect(x.vlt(lo), lo, x);
    F64x4::vselect(cl_lo.vgt(hi), hi, cl_lo)
}

#[inline]
#[target_feature(enable = "avx2")]
fn quat_to_mat_x4(w: F64x4, x: F64x4, y: F64x4, z: F64x4) -> [[F64x4; 3]; 3] {
    let one = F64x4::splat(1.0);
    let two = F64x4::splat(2.0);
    let xx = x.vmul(x);
    let yy = y.vmul(y);
    let zz = z.vmul(z);
    let xy = x.vmul(y);
    let xz = x.vmul(z);
    let yz = y.vmul(z);
    let wx = w.vmul(x);
    let wy = w.vmul(y);
    let wz = w.vmul(z);
    [
        [
            one.vsub(two.vmul(yy.vadd(zz))),
            two.vmul(xy.vsub(wz)),
            two.vmul(xz.vadd(wy)),
        ],
        [
            two.vmul(xy.vadd(wz)),
            one.vsub(two.vmul(xx.vadd(zz))),
            two.vmul(yz.vsub(wx)),
        ],
        [
            two.vmul(xz.vsub(wy)),
            two.vmul(yz.vadd(wx)),
            one.vsub(two.vmul(xx.vadd(yy))),
        ],
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn extract_mat_lanes_x4(m: &[[F64x4; 3]; 3]) -> [Mat3; 4] {
    let mut out = [[[0.0; 3]; 3]; 4];
    for r in 0..3 {
        for c in 0..3 {
            let v = m[r][c].to_array();
            for lane in 0..4 {
                out[lane][r][c] = v[lane];
            }
        }
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn cayley_scale_x4(w_len2: F64x4, one: F64x4, half: F64x4, eps30: F64x4) -> F64x4 {
    let gt1 = w_len2.vgt(one);
    if gt1.movemask() == 0 {
        half
    } else {
        F64x4::vselect(gt1, half.vdiv(w_len2.vmax(eps30).vsqrt()), half)
    }
}

macro_rules! montgomery_batch_inv_x4_dual_inline {
    ($cap:expr, $vals_a:expr, $vals_b:expr) => {{
        let vals_a: &mut [F64x4] = $vals_a;
        let vals_b: &mut [F64x4] = $vals_b;
        let k = vals_a.len().min(vals_b.len()).min($cap);
        if k == 1 {
            let one = F64x4::splat(1.0);
            vals_a[0] = one.vdiv(vals_a[0]);
            vals_b[0] = one.vdiv(vals_b[0]);
        } else if k > 1 {
            let vals_a = &mut vals_a[..k];
            let vals_b = &mut vals_b[..k];
            let one = F64x4::splat(1.0);
            let mut pref_a = [one; $cap];
            let mut pref_b = [one; $cap];
            for i in 1..k {
                pref_a[i] = pref_a[i - 1].vmul(vals_a[i - 1]);
                pref_b[i] = pref_b[i - 1].vmul(vals_b[i - 1]);
            }
            let prod_a = pref_a[k - 1].vmul(vals_a[k - 1]);
            let prod_b = pref_b[k - 1].vmul(vals_b[k - 1]);
            let lo150 = F64x4::splat(1.0e-150);
            let hi150 = F64x4::splat(1.0e150);
            let ok_ma = prod_a
                .vis_finite()
                .vand(prod_a.vgt(lo150))
                .vand(prod_a.vlt(hi150))
                .movemask();
            let ok_mb = prod_b
                .vis_finite()
                .vand(prod_b.vgt(lo150))
                .vand(prod_b.vlt(hi150))
                .movemask();
            if ok_ma == 15 && ok_mb == 15 {
                let mut suf_a = one.vdiv(prod_a);
                let mut suf_b = one.vdiv(prod_b);
                for i in (1..k).rev() {
                    let va = vals_a[i];
                    let vb = vals_b[i];
                    vals_a[i] = pref_a[i].vmul(suf_a);
                    vals_b[i] = pref_b[i].vmul(suf_b);
                    suf_a = suf_a.vmul(va);
                    suf_b = suf_b.vmul(vb);
                }
                vals_a[0] = suf_a;
                vals_b[0] = suf_b;
            } else {
                if ok_ma == 15 {
                    let mut suf_a = one.vdiv(prod_a);
                    for i in (1..k).rev() {
                        let va = vals_a[i];
                        vals_a[i] = pref_a[i].vmul(suf_a);
                        suf_a = suf_a.vmul(va);
                    }
                    vals_a[0] = suf_a;
                } else {
                    Self::montgomery_batch_inv_x4_inplace_cold(&mut vals_a[..k], ok_ma);
                }
                if ok_mb == 15 {
                    let mut suf_b = one.vdiv(prod_b);
                    for i in (1..k).rev() {
                        let vb = vals_b[i];
                        vals_b[i] = pref_b[i].vmul(suf_b);
                        suf_b = suf_b.vmul(vb);
                    }
                    vals_b[0] = suf_b;
                } else {
                    Self::montgomery_batch_inv_x4_inplace_cold(&mut vals_b[..k], ok_mb);
                }
            }
        }
    }};
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn extract_so3_fallback_cold_x4(
    cov_v: &[[F64x4; 3]; 3],
    raw_cy_v: F64x4,
    raw_sy_v: F64x4,
    early_mask: i32,
    r_mats_v: Option<&[[F64x4; 3]; 3]>,
    out: &mut core::mem::MaybeUninit<[Mat3; 4]>,
) {
    let a_m = extract_mat_lanes_x4(cov_v);
    let cy_a = raw_cy_v.to_array();
    let sy_a = raw_sy_v.to_array();
    out.write(if let Some(rm) = r_mats_v {
        let init_mats = extract_mat_lanes_x4(rm);
        std::array::from_fn(|k| {
            if (early_mask & (1 << k)) != 0 {
                init_mats[k]
            } else {
                extract_so3_rotation(&a_m[k], cy_a[k], sy_a[k])
            }
        })
    } else {
        std::array::from_fn(|k| extract_so3_rotation(&a_m[k], cy_a[k], sy_a[k]))
    });
    unsafe { crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr()) };
}

#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
extern "sysv64-unwind" fn extract_so3_rotation_x4(
    cov_v: &[[F64x4; 3]; 3],
    raw_cy_v: F64x4,
    raw_sy_v: F64x4,
    out: &mut core::mem::MaybeUninit<[Mat3; 4]>,
) {
    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let half = F64x4::splat(0.5);
    let tol12 = F64x4::splat(1e-12);
    let n2_v = raw_cy_v.vmul(raw_cy_v).vadd(raw_sy_v.vmul(raw_sy_v));
    let n2_ok = n2_v.vgt(tol12).vand(n2_v.vis_finite());
    let inv_seed = one.vdiv(F64x4::vselect(n2_ok, n2_v, one).vsqrt());
    let cy = F64x4::vselect(n2_ok, raw_cy_v.vmul(inv_seed), one);
    let sy = F64x4::vselect(n2_ok, raw_sy_v.vmul(inv_seed), zero);
    let a0 = [cov_v[0][0], cov_v[1][0], cov_v[2][0]];
    let a1 = [cov_v[0][1], cov_v[1][1], cov_v[2][1]];
    let a2 = [cov_v[0][2], cov_v[1][2], cov_v[2][2]];
    let neg_sy = sy.vneg();
    let t0 = cy.vmul(a0[0]).vadd(sy.vmul(a0[1]));
    let t1 = neg_sy.vmul(a1[0]).vadd(cy.vmul(a1[1]));
    let t2 = a2[2];
    let b0_ok = t1
        .vadd(t2)
        .vge(zero)
        .vand(t0.vadd(t2).vge(zero))
        .vand(t0.vadd(t1).vge(zero));
    if b0_ok.movemask() != 15 {
        extract_so3_fallback_cold_x4(cov_v, raw_cy_v, raw_sy_v, 0, None, out);
        unsafe { crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr()) };
        return;
    }
    let tr_best = t0.vadd(t1).vadd(t2);
    let r0 = [cy, sy, zero];
    let r1 = [neg_sy, cy, zero];
    let r2 = [zero, zero, one];
    let r_init = [
        [r0[0], r1[0], r2[0]],
        [r0[1], r1[1], r2[1]],
        [r0[2], r1[2], r2[2]],
    ];
    let c0_0 = cross3_x4(r0, a0);
    let c1_0 = cross3_x4(r1, a1);
    let c2_0 = cross3_x4(r2, a2);
    let num0 = [
        c0_0[0].vadd(c1_0[0]).vadd(c2_0[0]),
        c0_0[1].vadd(c1_0[1]).vadd(c2_0[1]),
        c0_0[2].vadd(c1_0[2]).vadd(c2_0[2]),
    ];
    let den0 = tr_best.vabs().vadd(F64x4::splat(1e-18));
    let inv_den0 = one.vdiv(den0);
    let om0 = [
        num0[0].vmul(inv_den0),
        num0[1].vmul(inv_den0),
        num0[2].vmul(inv_den0),
    ];
    let w0_len2 = dot3_x4(om0, om0);
    let early0 = w0_len2.vlt(tol12).movemask();
    if early0 != 0 {
        if early0 == 15 {
            out.write(extract_mat_lanes_x4(&r_init));
        } else {
            extract_so3_fallback_cold_x4(cov_v, raw_cy_v, raw_sy_v, early0, Some(&r_init), out);
        }
        unsafe { crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr()) };
        return;
    }

    let half_c = half.vmul(one.vadd(cy)).vmax(zero).vsqrt();
    let half_s_abs = half.vmul(one.vsub(cy)).vmax(zero).vsqrt();
    let half_s = F64x4::vselect(sy.vge(zero), half_s_abs, half_s_abs.vneg());
    let (qw0, qx0, qy0, qz0) = (half_c, zero, zero, half_s);
    let eps30 = F64x4::splat(1e-30);
    let scale0 = cayley_scale_x4(w0_len2, one, half, eps30);
    let (dx0, dy0, dz0) = (om0[0].vmul(scale0), om0[1].vmul(scale0), om0[2].vmul(scale0));
    let nw0 = qw0
        .vsub(dx0.vmul(qx0))
        .vsub(dy0.vmul(qy0))
        .vsub(dz0.vmul(qz0));
    let nx0 = qx0
        .vadd(dx0.vmul(qw0))
        .vadd(dy0.vmul(qz0))
        .vsub(dz0.vmul(qy0));
    let ny0 = qy0
        .vsub(dx0.vmul(qz0))
        .vadd(dy0.vmul(qw0))
        .vadd(dz0.vmul(qx0));
    let nz0 = qz0
        .vadd(dx0.vmul(qy0))
        .vsub(dy0.vmul(qx0))
        .vadd(dz0.vmul(qw0));
    let n2_0 = nw0
        .vmul(nw0)
        .vadd(nx0.vmul(nx0))
        .vadd(ny0.vmul(ny0))
        .vadd(nz0.vmul(nz0));
    let inv0 = one.vdiv(n2_0.vmax(eps30).vsqrt());
    let (mut qw, mut qx, mut qy, mut qz) = (
        nw0.vmul(inv0),
        nx0.vmul(inv0),
        ny0.vmul(inv0),
        nz0.vmul(inv0),
    );
    let eps18 = F64x4::splat(1e-18);
    for _ in 0..3 {
        let r = quat_to_mat_x4(qw, qx, qy, qz);
        let rc0 = [r[0][0], r[1][0], r[2][0]];
        let rc1 = [r[0][1], r[1][1], r[2][1]];
        let rc2 = [r[0][2], r[1][2], r[2][2]];
        let c0 = cross3_x4(rc0, a0);
        let c1 = cross3_x4(rc1, a1);
        let c2 = cross3_x4(rc2, a2);
        let num = [
            c0[0].vadd(c1[0]).vadd(c2[0]),
            c0[1].vadd(c1[1]).vadd(c2[1]),
            c0[2].vadd(c1[2]).vadd(c2[2]),
        ];
        let den = dot3_x4(rc0, a0)
            .vadd(dot3_x4(rc1, a1))
            .vadd(dot3_x4(rc2, a2))
            .vabs()
            .vadd(eps18);
        let inv_den = one.vdiv(den);
        let omega = [
            num[0].vmul(inv_den),
            num[1].vmul(inv_den),
            num[2].vmul(inv_den),
        ];
        let w_len2 = dot3_x4(omega, omega);
        let early = w_len2.vlt(tol12).movemask();
        if early != 0 {
            if early == 15 {
                out.write(extract_mat_lanes_x4(&r));
            } else {
                extract_so3_fallback_cold_x4(cov_v, raw_cy_v, raw_sy_v, early, Some(&r), out);
            }
            unsafe { crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr()) };
            return;
        }
        let scale = cayley_scale_x4(w_len2, one, half, eps30);
        let (dx, dy, dz) = (omega[0].vmul(scale), omega[1].vmul(scale), omega[2].vmul(scale));
        let nw = qw.vsub(dx.vmul(qx)).vsub(dy.vmul(qy)).vsub(dz.vmul(qz));
        let nx = qx.vadd(dx.vmul(qw)).vadd(dy.vmul(qz)).vsub(dz.vmul(qy));
        let ny = qy.vsub(dx.vmul(qz)).vadd(dy.vmul(qw)).vadd(dz.vmul(qx));
        let nz = qz.vadd(dx.vmul(qy)).vsub(dy.vmul(qx)).vadd(dz.vmul(qw));
        let n2 = nw
            .vmul(nw)
            .vadd(nx.vmul(nx))
            .vadd(ny.vmul(ny))
            .vadd(nz.vmul(nz));
        let inv = one.vdiv(n2.vmax(eps30).vsqrt());
        qw = nw.vmul(inv);
        qx = nx.vmul(inv);
        qy = ny.vmul(inv);
        qz = nz.vmul(inv);
    }
    let r = quat_to_mat_x4(qw, qx, qy, qz);
    out.write(extract_mat_lanes_x4(&r));
    unsafe { crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr()) };
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn cap_hinge_step_x4(
    raw_lt: F64x4,
    wa: [F64x4; 3],
    wb: [F64x4; 3],
    wc: [F64x4; 3],
    need_cap: F64x4,
) -> F64x4 {
    let mw2 = dot3_x4(wa, wa).vmax(dot3_x4(wb, wb)).vmax(dot3_x4(wc, wc));
    let max_step2 = F64x4::splat(0.006 * 0.006);
    let over = need_cap.vand(raw_lt.vmul(raw_lt).vmul(mw2).vgt(max_step2));
    if over.movemask() == 0 {
        return raw_lt;
    }
    let mag = max_step2
        .vdiv(F64x4::vselect(over, mw2, F64x4::splat(1.0)))
        .vsqrt();
    let signed = F64x4::vselect(raw_lt.vlt(F64x4::splat(0.0)), mag.vneg(), mag);
    F64x4::vselect(over, signed, raw_lt)
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct PelagicPosBuf {
    pub(super) px: [F64x4; INLINE_NODES],
    pub(super) py: [F64x4; INLINE_NODES],
    pub(super) pz: [F64x4; INLINE_NODES],
    pub(super) acc_x: [F64x4; INLINE_NODES],
    pub(super) acc_y: [F64x4; INLINE_NODES],
    pub(super) acc_z: [F64x4; INLINE_NODES],
    pub(crate) hinge_cold_hits: u64,
    pub(crate) dist_cold_hits: u64,
    pub(crate) hc_uv: u64,
    pub(crate) hc_planar: u64,
    pub(crate) hc_3d_col: u64,
    pub(crate) hc_3d_fast: u64,
    pub(crate) hc_u3d: u64,
    pub(crate) hc_3d_oop: u64,
    pub(crate) hc_pm_mix: u64,
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct PelagicRoBuf {
    pub(super) hg_abc: [[u8; 4]; MAX_PAIR_HINGES],
    pub(super) hg_nax_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_nay_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_naz_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_target_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_comp_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_jw_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_flip_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) t_len: [F64x4; INLINE_NODES],
    pub(super) inv_a_v: [F64x4; INLINE_NODES],
    pub(super) d_inv_v: [F64x4; INLINE_NODES],
    pub(super) tx_v: [F64x4; INLINE_NODES],
    pub(super) ty_v: [F64x4; INLINE_NODES],
    pub(super) tz_v: [F64x4; INLINE_NODES],
    pub(super) edge_jw_v: [F64x4; INLINE_NODES],
    pub(super) strut_jw_v: [F64x4; INLINE_STRUTS],
    pub(super) strut_target_v: [F64x4; INLINE_STRUTS],
    pub(super) strut_comp_v: [F64x4; INLINE_STRUTS],
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct WebRoBuf {
    pub(super) hg_abc: [[u8; 4]; MAX_PAIR_HINGES],
    pub(super) hg_nax_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_nay_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_naz_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_target_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_comp_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_jw_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) hg_flip_v: [F64x4; MAX_PAIR_HINGES],
    pub(super) t_len: [F64x4; INLINE_NODES],
    pub(super) edge_jw_v: [F64x4; INLINE_NODES],
    pub(super) base_inv_a_v: [F64x4; INLINE_NODES],
    pub(super) base_d_inv_v: [F64x4; INLINE_NODES],
    pub(super) strut_jw_v: [F64x4; INLINE_STRUTS],
    pub(super) strut_target_v: [F64x4; INLINE_STRUTS],
    pub(super) strut_comp_v: [F64x4; INLINE_STRUTS],
    pub(super) tx_v: [F64x4; INLINE_NODES],
    pub(super) ty_v: [F64x4; INLINE_NODES],
    pub(super) tz_v: [F64x4; INLINE_NODES],
    pub(super) wi00: [F64x4; INLINE_NODES],
    pub(super) wi01: [F64x4; INLINE_NODES],
    pub(super) wi02: [F64x4; INLINE_NODES],
    pub(super) wi11: [F64x4; INLINE_NODES],
    pub(super) wi12: [F64x4; INLINE_NODES],
    pub(super) wi22: [F64x4; INLINE_NODES],
    pub(super) has_web_v: [F64x4; INLINE_NODES],
    pub(super) has_web_bits: [u8; INLINE_NODES],
}

struct PelagicSolveCtx<'a> {
    n: usize,
    hinge_comp: f64,
    len_comp_v: F64x4,
    use_planar_motor: bool,
    plane_n_v: [F64x4; 3],
    neg_plane_n: [F64x4; 3],
    g0: &'a MechGeomShared,
    hhs: [&'a [HotHinge]; 4],
    body_rots: [&'a Mat3; 4],
    ro: &'a PelagicRoBuf,
}

struct GeneralSolveCtx<'a> {
    hinge_comp: f64,
    len_comp_v: F64x4,
    use_planar_motor: bool,
    plane_n_v: [F64x4; 3],
    neg_plane_n: [F64x4; 3],
    g0: &'a MechGeomShared,
    hhs: [&'a [HotHinge]; 4],
    body_rots: [&'a Mat3; 4],
    ro: &'a WebRoBuf,
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct PelagicQuadScratch {
    pub(super) pos: PelagicPosBuf,
    pub(super) ro: PelagicRoBuf,
    pub(super) old_px: [F64x4; INLINE_NODES],
    pub(super) old_py: [F64x4; INLINE_NODES],
    pub(super) old_pz: [F64x4; INLINE_NODES],
    pub(super) vx: [F64x4; INLINE_NODES],
    pub(super) vy: [F64x4; INLINE_NODES],
    pub(super) vz: [F64x4; INLINE_NODES],
    pub(super) mi_v: [F64x4; INLINE_NODES],
    pub(super) buoy_v: [F64x4; INLINE_NODES],
    pub(super) z_floor_v: [F64x4; INLINE_NODES],
    pub(super) z_ceil_v: [F64x4; INLINE_NODES],
    pub(super) inv_dm_v: [F64x4; INLINE_NODES],
    pub(super) c_par_v: [F64x4; INLINE_NODES],
    pub(super) c_q_par_v: [F64x4; INLINE_NODES],
    pub(super) c_perp_v: [F64x4; INLINE_NODES],
    pub(super) c_q_perp_v: [F64x4; INLINE_NODES],
    pub(super) web_area_v: [F64x4; INLINE_NODES],
    pub(super) web_cpar_v: [F64x4; INLINE_NODES],
    pub(super) web_cperp_v: [F64x4; INLINE_NODES],
    pub(super) base_cyl_v: [F64x4; INLINE_NODES],
    pub(super) base_inv_a_v: [F64x4; INLINE_NODES],
    pub(super) base_d_inv_v: [F64x4; INLINE_NODES],
    pub(super) base_inv_dm_v: [F64x4; INLINE_NODES],
    pub(super) fx_v: [F64x4; INLINE_NODES],
    pub(super) fy_v: [F64x4; INLINE_NODES],
    pub(super) fz_v: [F64x4; INLINE_NODES],
    pub(super) r_cur_v: [F64x4; INLINE_NODES],
    pub(super) web_geom_v: [(u8, u8, u8, F64x4, F64x4, [F64x4; 3]); INLINE_WEBS],
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct GeneralHingeBatchBuf {
    pub(super) prod: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) w_len: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) scale: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) denom_ang: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) denom_t_mass: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) w_da: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) w_dot_n: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) uv_ge0: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) oop_geom: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) fast_ok: [F64x4; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) wa_t: [[F64x4; 3]; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) wb_t: [[F64x4; 3]; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) wc_t: [[F64x4; 3]; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) abc_h: [[u8; 4]; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) fast_mask: [i32; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) uv_mask: [i32; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) planar_mask: [i32; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) is_u3d: [u8; super::GENERAL_U3D_BATCH_CHUNK],
    pub(super) reason: [u8; super::GENERAL_U3D_BATCH_CHUNK],
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct WebQuadScratch {
    pub(super) pos: PelagicPosBuf,
    pub(super) ro: WebRoBuf,
    pub(super) old_px: [F64x4; INLINE_NODES],
    pub(super) old_py: [F64x4; INLINE_NODES],
    pub(super) old_pz: [F64x4; INLINE_NODES],
    pub(super) vx: [F64x4; INLINE_NODES],
    pub(super) vy: [F64x4; INLINE_NODES],
    pub(super) vz: [F64x4; INLINE_NODES],
    pub(super) mi_v: [F64x4; INLINE_NODES],
    pub(super) buoy_z_v: [F64x4; INLINE_NODES],
    pub(super) z_floor_v: [F64x4; INLINE_NODES],
    pub(super) r_cur_v: [F64x4; INLINE_NODES],
    pub(super) base_alpha_v: [F64x4; INLINE_NODES],
    pub(super) base_diff_v: [F64x4; INLINE_NODES],
    pub(super) area_v: [F64x4; INLINE_NODES],
    pub(super) c_par_v: [F64x4; INLINE_NODES],
    pub(super) c_perp_v: [F64x4; INLINE_NODES],
    pub(super) z_ceil_inf_v: [F64x4; INLINE_NODES],
    pub(super) m00: [F64x4; INLINE_NODES],
    pub(super) m01: [F64x4; INLINE_NODES],
    pub(super) m02: [F64x4; INLINE_NODES],
    pub(super) m11: [F64x4; INLINE_NODES],
    pub(super) m12: [F64x4; INLINE_NODES],
    pub(super) m22: [F64x4; INLINE_NODES],
    pub(super) fx_v: [F64x4; INLINE_NODES],
    pub(super) fy_v: [F64x4; INLINE_NODES],
    pub(super) fz_v: [F64x4; INLINE_NODES],
    pub(super) web_geom_v: [(u8, u8, u8, F64x4, F64x4, [F64x4; 3]); INLINE_WEBS],
    pub(super) u3d_batch: GeneralHingeBatchBuf,
    pub(super) prof_enabled: bool,
    pub(super) prof_t_mark: Option<std::time::Instant>,
    pub(super) prof_web_tan_ns: u64,
    pub(super) prof_web_mass_ns: u64,
    pub(super) prof_web_aero_ns: u64,
    pub(super) prof_web_rft_ns: u64,
    pub(super) prof_web_sgs_edge_ns: u64,
    pub(super) prof_web_sgs_hgs_ns: u64,
    pub(super) prof_web_sgs_hjac_ns: u64,
    pub(super) prof_web_sgs_strut_ns: u64,
    pub(super) prof_web_fin_ns: u64,
}

impl WebQuadScratch {
    #[cold]
    #[inline(never)]
    pub(super) fn prof_start(&mut self) {
        self.prof_t_mark = Some(std::time::Instant::now());
    }

    #[cold]
    #[inline(never)]
    pub(super) fn prof_lap(&mut self, slot: u8) {
        let now = std::time::Instant::now();
        if let Some(t0) = self.prof_t_mark.replace(now) {
            let dt = now.saturating_duration_since(t0).as_nanos() as u64;
            match slot {
                0 => self.prof_web_tan_ns += dt,
                1 => self.prof_web_mass_ns += dt,
                2 => self.prof_web_aero_ns += dt,
                3 => self.prof_web_rft_ns += dt,
                4 => self.prof_web_fin_ns += dt,
                _ => {}
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub(super) struct LeggedNaRow {
    pub(super) dl: [F64x4; 3],
    pub(super) vxd: [F64x4; 3],
    pub(super) dxu: [F64x4; 3],
    pub(super) g1s: [F64x4; 3],
    pub(super) g2s: [F64x4; 3],
    pub(super) g3s: [F64x4; 3],
    pub(super) c: [F64x4; 3],
    pub(super) sref: [F64x4; 3],
    pub(super) nid: [F64x4; 3],
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct LeggedJacBuf {
    pub(crate) parents: [u8; INLINE_NODES],
    pub(super) edge_child: [u8; INLINE_NODES],
    pub(super) edge_parent: [u8; INLINE_NODES],
    pub(super) na_node: [u8; MAX_NON_ANC],
    pub(super) anc_matched_ek: [u8; 3],
    pub(super) im_arr: [F64x4; INLINE_NODES],
    pub(super) im_ih_arr: [F64x4; INLINE_NODES],
    pub(super) g1i: [F64x4; 3],
    pub(super) g2i: [F64x4; 3],
    pub(super) g3i: [F64x4; 3],
    pub(super) edge_dir: [[F64x4; 3]; INLINE_NODES],
    pub(super) edge_target: [F64x4; INLINE_NODES],
    pub(super) edge_c: [F64x4; INLINE_NODES],
    pub(super) edge_sref: [F64x4; INLINE_NODES],
    pub(super) edge_neg_inv_den: [F64x4; INLINE_NODES],
    pub(super) anc_dir: [[F64x4; 3]; 3],
    pub(super) anc_len: [F64x4; 3],
    pub(super) anc_c: [F64x4; 3],
    pub(super) anc_sref: [F64x4; 3],
    pub(super) anc_neg_inv_den: [F64x4; 3],
    pub(super) na: [LeggedNaRow; MAX_NON_ANC],
    pub(super) na_tgt: [[F64x4; 3]; MAX_NON_ANC],
    pub(super) contact_g0: [F64x4; INLINE_NODES],
    pub(super) contact_m: [F64x4; INLINE_NODES],
    pub(super) contact_mh: [F64x4; INLINE_NODES],
    pub(super) inv_l: F64x4,
    pub(super) inv_l2: F64x4,
    pub(super) mu_v: F64x4,
    pub(super) grav_h_v: F64x4,
    pub(super) gz_v: F64x4,
    pub(super) mu_pos_mask: F64x4,
    pub(super) rm_fin: F64x4,
    pub(super) inv_mt: F64x4,
    pub(super) bx_v: F64x4,
    pub(super) by_v: F64x4,
    pub(super) bz_v: F64x4,
    pub(super) cu_v: F64x4,
    pub(super) cw_v: F64x4,
    pub(super) cn_v: F64x4,
    pub(super) rest_ok_mask: i32,
    pub(super) any_mu: bool,
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct LeggedDynBuf {
    pub(crate) non_anc_idx: [usize; MAX_NON_ANC],
    pub(super) px: [F64x4; INLINE_NODES],
    pub(super) py: [F64x4; INLINE_NODES],
    pub(super) pz: [F64x4; INLINE_NODES],
    pub(super) vx: [F64x4; INLINE_NODES],
    pub(super) vy: [F64x4; INLINE_NODES],
    pub(super) vz: [F64x4; INLINE_NODES],
    pub(super) floor_z: [F64x4; INLINE_NODES],
    pub(super) mass_v: [F64x4; INLINE_NODES],
    pub(super) rad_v: [F64x4; INLINE_NODES],
    pub(super) qx: [F64x4; INLINE_NODES],
    pub(super) qy: [F64x4; INLINE_NODES],
    pub(super) qz: [F64x4; INLINE_NODES],
    pub(super) edge_lam: [F64x4; INLINE_NODES],
    pub(super) anc_lam: [F64x4; 3],
    pub(super) na_lam: [[F64x4; 3]; MAX_NON_ANC],
    pub(super) contact_lam_cn: [F64x4; INLINE_NODES],
    pub(super) contact_lam_ctx: [F64x4; INLINE_NODES],
    pub(super) contact_lam_cty: [F64x4; INLINE_NODES],
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(crate) struct LeggedQuadScratch {
    pub(crate) ik: LeggedIkQuad,
    pub(super) jac: LeggedJacBuf,
    pub(super) st: LeggedDynBuf,
    pub(super) na_d_buf: [F64x4; 3 * MAX_NON_ANC],
    pub(super) last_same_lc: Option<std::sync::Arc<super::LeggedCache>>,
    pub(super) last_same_lc_n: usize,
    pub(super) last_same_lc_nedges: usize,
    pub(super) last_same_lc_klen: u8,
    pub(crate) prof_enabled: bool,
    pub(crate) prof_jac_ns: u64,
    pub(crate) prof_sweeps_ns: u64,
    pub(crate) prof_finish_ns: u64,
    pub(crate) prof_sw_edge_anc_ns: u64,
    pub(crate) prof_sw_na_ns: u64,
    pub(crate) prof_sw_contact_ns: u64,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct WebProfCounters {
    pub(super) tan_ns: u64,
    pub(super) mass_ns: u64,
    pub(super) aero_ns: u64,
    pub(super) rft_ns: u64,
    pub(super) sgs_edge_ns: u64,
    pub(super) sgs_hgs_ns: u64,
    pub(super) sgs_hjac_ns: u64,
    pub(super) sgs_strut_ns: u64,
    pub(super) fin_ns: u64,
}

#[cold]
#[inline(never)]
#[cfg_attr(not(test), allow(dead_code))]
fn alloc_zeroed_pelagic_scratch() -> Box<PelagicQuadScratch> {
    let layout = std::alloc::Layout::new::<PelagicQuadScratch>();
    // SAFETY: Every field in `PelagicQuadScratch` is zero-valid POD (`F64x4`, `u64`, `u8`).
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut PelagicQuadScratch };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    unsafe { Box::from_raw(ptr) }
}

#[cold]
#[inline(never)]
#[cfg_attr(not(test), allow(dead_code))]
fn alloc_zeroed_web_scratch() -> Box<WebQuadScratch> {
    let layout = std::alloc::Layout::new::<WebQuadScratch>();
    // SAFETY: All numeric/bool fields are zero-valid POD; `prof_t_mark` is written `None`.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut WebQuadScratch };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    unsafe {
        core::ptr::write(&raw mut (*ptr).prof_t_mark, None);
        Box::from_raw(ptr)
    }
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(crate) struct QuadAvx2Scratch {
    pub(super) proto3: super::proto3_simd::Proto3QuadScratch,
    pub(super) proto3_wide: Option<Box<super::proto3_wide::kernel::Proto3QuadScratch>>,
    pub(super) legged_pair: [LeggedQuadScratch; 2],
    pub(super) pelagic_cold: Option<Box<PelagicQuadScratch>>,
    pub(super) web_cold: Option<Box<WebQuadScratch>>,
    pub(super) web_prof: WebProfCounters,
    pub(crate) breach_fallback_lanes: u64,
    pub(crate) general_fallback_lanes: u64,
    pub(crate) proto3_quad_hits: u64,
    pub(crate) proto3_quad_fallbacks: u64,
    pub(crate) prof_enabled: bool,
    pub(crate) leg_oct_prep_ik_ns: u64,
    pub(crate) hinge_mode_quads: [u64; 4],
    pub(crate) leg_oct_n_counts: [u64; 4],
    pub(crate) leg_oct_fallback_quads: u64,
}

impl Default for QuadAvx2Scratch {
    fn default() -> Self {
        // SAFETY: All numeric fields are zero-valid POD (`F64x4`, primitives); `Option` fields are
        // explicitly written `None` before assuming initialization.
        unsafe {
            let mut uninit = core::mem::MaybeUninit::<Self>::zeroed();
            let ptr = uninit.as_mut_ptr();
            core::ptr::write(&raw mut (*ptr).proto3.work.hd_tail, None);
            core::ptr::write(&raw mut (*ptr).proto3_wide, None);
            core::ptr::write(&raw mut (*ptr).legged_pair[0].last_same_lc, None);
            core::ptr::write(&raw mut (*ptr).legged_pair[1].last_same_lc, None);
            core::ptr::write(&raw mut (*ptr).pelagic_cold, None);
            core::ptr::write(&raw mut (*ptr).web_cold, None);
            uninit.assume_init()
        }
    }
}

impl QuadAvx2Scratch {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn pelagic_mut(&mut self) -> &mut PelagicQuadScratch {
        self.pelagic_cold.get_or_insert_with(alloc_zeroed_pelagic_scratch)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn web_mut(&mut self) -> &mut WebQuadScratch {
        let prof_en = self.prof_enabled;
        let w = self.web_cold.get_or_insert_with(alloc_zeroed_web_scratch);
        w.prof_enabled = prof_en;
        w
    }

    #[inline(always)]
    pub(crate) fn set_prof_enabled(&mut self, en: bool) {
        self.prof_enabled = en;
        self.legged_pair[0].prof_enabled = en;
        if let Some(w) = self.web_cold.as_deref_mut() {
            w.prof_enabled = en;
        }
    }

    #[inline(always)]
    pub(crate) fn cold_hit_counts(&self) -> (u64, u64) {
        let (ph, pd) = self
            .pelagic_cold
            .as_deref()
            .map_or((0, 0), |p| (p.pos.hinge_cold_hits, p.pos.dist_cold_hits));
        let (wh, wd) = self
            .web_cold
            .as_deref()
            .map_or((0, 0), |w| (w.pos.hinge_cold_hits, w.pos.dist_cold_hits));
        (ph + wh, pd + wd)
    }

    #[inline(always)]
    pub(crate) fn hc_breakdown(&self) -> ([u64; 6], [u64; 6]) {
        let pel = self.pelagic_cold.as_deref().map_or([0; 6], |p| {
            let p = &p.pos;
            [p.hc_uv, p.hc_planar, p.hc_3d_col, p.hc_3d_fast, p.hc_u3d, p.hc_pm_mix]
        });
        let web = self.web_cold.as_deref().map_or([0; 6], |w| {
            let w = &w.pos;
            [w.hc_uv, w.hc_planar, w.hc_3d_col, w.hc_3d_fast, w.hc_3d_oop, w.hc_pm_mix]
        });
        (pel, web)
    }

    #[inline(always)]
    pub(crate) fn leg_oct_sub_ns(&self) -> [u64; 4] {
        [
            self.leg_oct_prep_ik_ns,
            self.legged_pair[0].prof_jac_ns,
            self.legged_pair[0].prof_sweeps_ns,
            self.legged_pair[0].prof_finish_ns,
        ]
    }

    #[inline(always)]
    pub(crate) fn leg_oct_sw_sub_ns(&self) -> [u64; 3] {
        [
            self.legged_pair[0].prof_sw_edge_anc_ns,
            self.legged_pair[0].prof_sw_na_ns,
            self.legged_pair[0].prof_sw_contact_ns,
        ]
    }

    #[inline(always)]
    pub(crate) fn web_sub_ns(&self) -> [u64; 9] {
        let wp = &self.web_prof;
        let wc = self.web_cold.as_deref();
        [
            wp.tan_ns + wc.map_or(0, |w| w.prof_web_tan_ns),
            wp.mass_ns + wc.map_or(0, |w| w.prof_web_mass_ns),
            wp.aero_ns + wc.map_or(0, |w| w.prof_web_aero_ns),
            wp.rft_ns + wc.map_or(0, |w| w.prof_web_rft_ns),
            wp.sgs_edge_ns + wc.map_or(0, |w| w.prof_web_sgs_edge_ns),
            wp.sgs_hgs_ns + wc.map_or(0, |w| w.prof_web_sgs_hgs_ns),
            wp.sgs_hjac_ns + wc.map_or(0, |w| w.prof_web_sgs_hjac_ns),
            wp.sgs_strut_ns + wc.map_or(0, |w| w.prof_web_sgs_strut_ns),
            wp.fin_ns + wc.map_or(0, |w| w.prof_web_fin_ns),
        ]
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: All numeric fields in `QuadAvx2Scratch` are zero-valid POD (`F64x4`, primitives),
        // and the `Option` fields are explicitly written `None` before `Box::from_raw`.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `ptr` came from `alloc_zeroed(layout)` with proper size and alignment, and
        // `Option` fields are written `None` via raw pointer writes without creating uninit references.
        unsafe {
            core::ptr::write(&raw mut (*ptr).proto3.work.hd_tail, None);
            core::ptr::write(&raw mut (*ptr).proto3_wide, None);
            core::ptr::write(&raw mut (*ptr).legged_pair[0].last_same_lc, None);
            core::ptr::write(&raw mut (*ptr).legged_pair[1].last_same_lc, None);
            core::ptr::write(&raw mut (*ptr).pelagic_cold, None);
            core::ptr::write(&raw mut (*ptr).web_cold, None);
            Box::from_raw(ptr)
        }
    }
}

impl Mechanics {
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn project_planar_cold_x4(
        px: &mut [F64x4; INLINE_NODES],
        py: &mut [F64x4; INLINE_NODES],
        pz: &mut [F64x4; INLINE_NODES],
        n: usize,
        hots: [&[HotNode]; 4],
        inv_mts: [f64; 4],
        body_rots: [&Mat3; 4],
    ) -> [F64x4; 3] {
        let mut p_arr = [[[0.0; 3]; INLINE_NODES]; 4];
        for i in 0..n {
            let xs = px[i].to_array();
            let ys = py[i].to_array();
            let zs = pz[i].to_array();
            for lane in 0..4 {
                p_arr[lane][i] = [xs[lane], ys[lane], zs[lane]];
            }
        }
        let rn: [[f64; 3]; 4] = std::array::from_fn(|lane| {
            Self::project_planar_body_momentum_neutral(
                &mut p_arr[lane][..n],
                hots[lane],
                n,
                inv_mts[lane],
                body_rots[lane],
            )
        });
        for i in 0..n {
            px[i] = F64x4::new(p_arr[0][i][0], p_arr[1][i][0], p_arr[2][i][0], p_arr[3][i][0]);
            py[i] = F64x4::new(p_arr[0][i][1], p_arr[1][i][1], p_arr[2][i][1], p_arr[3][i][1]);
            pz[i] = F64x4::new(p_arr[0][i][2], p_arr[1][i][2], p_arr[2][i][2], p_arr[3][i][2]);
        }
        [
            F64x4::new(rn[0][0], rn[1][0], rn[2][0], rn[3][0]),
            F64x4::new(rn[0][1], rn[1][1], rn[2][1], rn[3][1]),
            F64x4::new(rn[0][2], rn[1][2], rn[2][2], rn[3][2]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn project_planar_body_momentum_neutral_x4(
        px: &mut [F64x4; INLINE_NODES],
        py: &mut [F64x4; INLINE_NODES],
        pz: &mut [F64x4; INLINE_NODES],
        mi_v: &[F64x4; INLINE_NODES],
        n: usize,
        inv_mt_v: F64x4,
        e1_v: &[F64x4; 3],
        e2_v: &[F64x4; 3],
        n0_v: &[F64x4; 3],
        body_rots: &[&Mat3; 4],
        hots: &[&[HotNode]; 4],
        inv_mts: &[f64; 4],
    ) -> [F64x4; 3] {
        if n < 3 {
            return *n0_v;
        }
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let tol15 = F64x4::splat(1e-15);
        let tol12 = F64x4::splat(1e-12);
        let tol18 = F64x4::splat(1e-18);

        let (mut cm_x, mut cm_y, mut cm_z) = (zero, zero, zero);
        for i in 0..n {
            let mi = mi_v[i];
            cm_x = cm_x.vadd(mi.vmul(px[i]));
            cm_y = cm_y.vadd(mi.vmul(py[i]));
            cm_z = cm_z.vadd(mi.vmul(pz[i]));
        }
        cm_x = cm_x.vmul(inv_mt_v);
        cm_y = cm_y.vmul(inv_mt_v);
        cm_z = cm_z.vmul(inv_mt_v);

        let (mut q11, mut q12, mut q22, mut b1, mut b2) = (zero, zero, zero, zero, zero);
        let mut max_abs_z = zero;
        for i in 0..n {
            let r = [px[i].vsub(cm_x), py[i].vsub(cm_y), pz[i].vsub(cm_z)];
            let q1 = dot3_x4(r, *e1_v);
            let q2 = dot3_x4(r, *e2_v);
            let z = dot3_x4(r, *n0_v);
            max_abs_z = z.vabs().vmax(max_abs_z);
            let mi = mi_v[i];
            let mq1 = mi.vmul(q1);
            let mq2 = mi.vmul(q2);
            q11 = q11.vadd(mq1.vmul(q1));
            q12 = q12.vadd(mq1.vmul(q2));
            q22 = q22.vadd(mq2.vmul(q2));
            b1 = b1.vadd(mq1.vmul(z));
            b2 = b2.vadd(mq2.vmul(z));
        }
        if max_abs_z.vle(tol15).movemask() == 15 {
            return *n0_v;
        }
        let tr = q11.vadd(q22);
        let det = q11.vmul(q22).vsub(q12.vmul(q12));
        if max_abs_z
            .vgt(tol15)
            .vand(det.vgt(tol12.vmul(tr).vmul(tr)))
            .movemask()
            != 15
        {
            return Self::project_planar_cold_x4(px, py, pz, n, *hots, *inv_mts, *body_rots);
        }
        let inv_det = one.vdiv(det);
        let a1 = q22.vmul(b1).vsub(q12.vmul(b2)).vmul(inv_det);
        let a2 = q11.vmul(b2).vsub(q12.vmul(b1)).vmul(inv_det);
        for i in 0..n {
            let r = [px[i].vsub(cm_x), py[i].vsub(cm_y), pz[i].vsub(cm_z)];
            let q1 = dot3_x4(r, *e1_v);
            let q2 = dot3_x4(r, *e2_v);
            let z = dot3_x4(r, *n0_v);
            let dz = a1.vmul(q1).vadd(a2.vmul(q2)).vsub(z);
            px[i] = px[i].vadd(dz.vmul(n0_v[0]));
            py[i] = py[i].vadd(dz.vmul(n0_v[1]));
            pz[i] = pz[i].vadd(dz.vmul(n0_v[2]));
        }
        let n_raw = [
            n0_v[0].vsub(a1.vmul(e1_v[0])).vsub(a2.vmul(e2_v[0])),
            n0_v[1].vsub(a1.vmul(e1_v[1])).vsub(a2.vmul(e2_v[1])),
            n0_v[2].vsub(a1.vmul(e1_v[2])).vsub(a2.vmul(e2_v[2])),
        ];
        let nn2 = dot3_x4(n_raw, n_raw);
        let n_ok = nn2.vgt(tol18).vand(nn2.vis_finite());
        let safe_nn2 = F64x4::vselect(n_ok, nn2, one);
        let inv_n = one.vdiv(safe_nn2.vsqrt());
        [
            F64x4::vselect(n_ok, n_raw[0].vmul(inv_n), n0_v[0]),
            F64x4::vselect(n_ok, n_raw[1].vmul(inv_n), n0_v[1]),
            F64x4::vselect(n_ok, n_raw[2].vmul(inv_n), n0_v[2]),
        ]
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn refresh_web_geom_x4(
        webs: &[[u8; 3]],
        px: &[F64x4; INLINE_NODES],
        py: &[F64x4; INLINE_NODES],
        pz: &[F64x4; INLINE_NODES],
        mi_v: &[F64x4; INLINE_NODES],
        base_cyl_v: &[F64x4],
        base_inv_a_v: &[F64x4],
        base_d_inv_v: &[F64x4],
        base_inv_dm_v: &[F64x4],
        web_cperp_v: &[F64x4],
        rho_v: F64x4,
        hv: F64x4,
        n: usize,
        inv_a_v: &mut [F64x4; INLINE_NODES],
        d_inv_v: &mut [F64x4; INLINE_NODES],
        inv_dm_v: &mut [F64x4],
        web_geom_v: &mut [(u8, u8, u8, F64x4, F64x4, [F64x4; 3])],
    ) -> usize {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let half = F64x4::splat(0.5);
        let third = F64x4::splat(1.0 / 3.0);
        let tol32 = F64x4::splat(1e-32);
        let tol18 = F64x4::splat(1e-18);
        let mut n_wg = 0usize;
        let mut m_web_v = [zero; INLINE_NODES];
        let third_rho = third.vmul(rho_v);
        for &[ia, ib, ic] in webs {
            let (a, b, c) = (usize::from(ia), usize::from(ib), usize::from(ic));
            let ab = [px[b].vsub(px[a]), py[b].vsub(py[a]), pz[b].vsub(pz[a])];
            let ac = [px[c].vsub(px[a]), py[c].vsub(py[a]), pz[c].vsub(pz[a])];
            let cr = cross3_x4(ab, ac);
            let area2_sq = dot3_x4(cr, cr);
            let valid = area2_sq.vgt(tol32);
            if valid.movemask() == 0 {
                continue;
            }
            let safe_sq = F64x4::vselect(valid, area2_sq, one);
            let area2 = safe_sq.vsqrt();
            let inv_a2 = one.vdiv(area2);
            let area = half.vmul(area2);
            let normal = [cr[0].vmul(inv_a2), cr[1].vmul(inv_a2), cr[2].vmul(inv_a2)];
            let added_scale = F64x4::vselect(
                valid,
                third_rho.vmul(area).vmul(area.vsqrt()),
                zero,
            );
            m_web_v[a] = m_web_v[a].vadd(added_scale);
            m_web_v[b] = m_web_v[b].vadd(added_scale);
            m_web_v[c] = m_web_v[c].vadd(added_scale);
            if n_wg < web_geom_v.len() {
                web_geom_v[n_wg] = (ia, ib, ic, valid, area, normal);
                n_wg += 1;
            }
        }
        for i in 0..n {
            let mw = m_web_v[i];
            let has_mw = mw.vgt(zero);
            if has_mw.movemask() == 0 {
                inv_a_v[i] = base_inv_a_v[i];
                d_inv_v[i] = base_d_inv_v[i];
                inv_dm_v[i] = base_inv_dm_v[i];
            } else {
                let m_tot = mi_v[i].vadd(base_cyl_v[i]).vadd(mw);
                let alpha = m_tot.vadd(hv.vmul(web_cperp_v[i])).vmax(tol18);
                let inv_a = one.vdiv(alpha);
                let inv_b = base_inv_a_v[i].vadd(base_d_inv_v[i]);
                let d_inv = inv_b.vsub(inv_a);
                let inv_dm = hv.vdiv(m_tot.vmax(tol18));
                inv_a_v[i] = F64x4::vselect(has_mw, inv_a, base_inv_a_v[i]);
                d_inv_v[i] = F64x4::vselect(has_mw, d_inv, base_d_inv_v[i]);
                inv_dm_v[i] = F64x4::vselect(has_mw, inv_dm, base_inv_dm_v[i]);
            }
        }
        n_wg
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn accumulate_web_forces_x4(
        web_geom_v: &[(u8, u8, u8, F64x4, F64x4, [F64x4; 3])],
        vx: &[F64x4; INLINE_NODES],
        vy: &[F64x4; INLINE_NODES],
        vz: &[F64x4; INLINE_NODES],
        mi_v: &[F64x4; INLINE_NODES],
        flow_vx: F64x4,
        flow_vy: F64x4,
        flow_vz: F64x4,
        rho_v: F64x4,
        inv_h: f64,
        fx_v: &mut [F64x4],
        fy_v: &mut [F64x4],
        fz_v: &mut [F64x4],
        n: usize,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let half = F64x4::splat(0.5);
        let third = F64x4::splat(1.0 / 3.0);
        let c18 = F64x4::splat(1.8);
        let c008 = F64x4::splat(0.08);
        let cneg32 = F64x4::splat(-3.2);
        let tol18 = F64x4::splat(1e-18);
        let tol24 = F64x4::splat(1e-24);
        let half_inv_hv = F64x4::splat(0.5 * inv_h);
        let half_rho = half.vmul(rho_v);
        for i in 0..n {
            fx_v[i] = zero;
            fy_v[i] = zero;
            fz_v[i] = zero;
        }
        for &(ia, ib, ic, valid, area, normal) in web_geom_v {
            let (a, b, c) = (usize::from(ia), usize::from(ib), usize::from(ic));
            let v_rel = [
                vx[a].vadd(vx[b]).vadd(vx[c]).vmul(third).vsub(flow_vx),
                vy[a].vadd(vy[b]).vadd(vy[c]).vmul(third).vsub(flow_vy),
                vz[a].vadd(vz[b]).vadd(vz[c]).vmul(third).vsub(flow_vz),
            ];
            let speed2 = dot3_x4(v_rel, v_rel);
            let active = valid.vand(speed2.vgt(tol18));
            if active.movemask() == 0 {
                continue;
            }
            let safe_sp2 = F64x4::vselect(active, speed2, one);
            let speed = safe_sp2.vsqrt();
            let inv_sp = one.vdiv(speed);
            let v_hat = [
                v_rel[0].vmul(inv_sp),
                v_rel[1].vmul(inv_sp),
                v_rel[2].vmul(inv_sp),
            ];
            let dot_vn = dot3_x4(v_hat, normal);
            let cl_lo = F64x4::vselect(dot_vn.vlt(neg_one), neg_one, dot_vn);
            let sin_a = F64x4::vselect(cl_lo.vgt(one), one, cl_lo);
            let k_v = c18.vmul(sin_a).vmul(sin_a).vsub(c008);
            let k_n = cneg32.vmul(sin_a);
            let q_dyn = half_rho.vmul(speed2).vmul(area);
            let f_tot = [
                q_dyn.vmul(k_v.vmul(v_hat[0]).vadd(k_n.vmul(normal[0]))),
                q_dyn.vmul(k_v.vmul(v_hat[1]).vadd(k_n.vmul(normal[1]))),
                q_dyn.vmul(k_v.vmul(v_hat[2]).vadd(k_n.vmul(normal[2]))),
            ];
            let f_mag_cap = mi_v[a]
                .vadd(mi_v[b])
                .vadd(mi_v[c])
                .vmul(speed)
                .vmul(half_inv_hv);
            let f_norm2 = dot3_x4(f_tot, f_tot);
            let cap_trip = f_norm2.vgt(f_mag_cap.vmul(f_mag_cap)).vand(f_norm2.vgt(tol24));
            let scale = if cap_trip.movemask() == 0 {
                one
            } else {
                let safe_fn2 = F64x4::vselect(cap_trip, f_norm2, one);
                F64x4::vselect(cap_trip, f_mag_cap.vdiv(safe_fn2.vsqrt()), one)
            };
            let s3 = scale.vmul(third);
            let dfx = f_tot[0].vmul(s3);
            let dfy = f_tot[1].vmul(s3);
            let dfz = f_tot[2].vmul(s3);
            for idx in [a, b, c] {
                fx_v[idx] = F64x4::vselect(active, fx_v[idx].vadd(dfx), fx_v[idx]);
                fy_v[idx] = F64x4::vselect(active, fy_v[idx].vadd(dfy), fy_v[idx]);
                fz_v[idx] = F64x4::vselect(active, fz_v[idx].vadd(dfz), fz_v[idx]);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn unpack_quad_vec(
        n: usize,
        vx: &[F64x4; INLINE_NODES],
        vy: &[F64x4; INLINE_NODES],
        vz: &[F64x4; INLINE_NODES],
        out0: &mut [[f64; 3]],
        out1: &mut [[f64; 3]],
        out2: &mut [[f64; 3]],
        out3: &mut [[f64; 3]],
    ) {
        for i in 0..n {
            let xs = vx[i].to_array();
            let ys = vy[i].to_array();
            let zs = vz[i].to_array();
            out0[i] = [xs[0], ys[0], zs[0]];
            out1[i] = [xs[1], ys[1], zs[1]];
            out2[i] = [xs[2], ys[2], zs[2]];
            out3[i] = [xs[3], ys[3], zs[3]];
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn commit_dist_lane_scalar_x4<const JACOBI: bool>(
        lane: usize,
        u_idx: usize,
        v_idx: usize,
        s: f64,
        wi_dx: [f64; 3],
        wp_dx: [f64; 3],
        pa: &mut PelagicPosBuf,
    ) {
        let (dxv, dyv, dzv) = (s * wi_dx[0], s * wi_dx[1], s * wi_dx[2]);
        let (dxu, dyu, dzu) = (s * wp_dx[0], s * wp_dx[1], s * wp_dx[2]);
        if JACOBI {
            pa.acc_x[v_idx] = pa.acc_x[v_idx].with_lane(lane, pa.acc_x[v_idx].lane(lane) - dxv);
            pa.acc_y[v_idx] = pa.acc_y[v_idx].with_lane(lane, pa.acc_y[v_idx].lane(lane) - dyv);
            pa.acc_z[v_idx] = pa.acc_z[v_idx].with_lane(lane, pa.acc_z[v_idx].lane(lane) - dzv);
            pa.acc_x[u_idx] = pa.acc_x[u_idx].with_lane(lane, pa.acc_x[u_idx].lane(lane) + dxu);
            pa.acc_y[u_idx] = pa.acc_y[u_idx].with_lane(lane, pa.acc_y[u_idx].lane(lane) + dyu);
            pa.acc_z[u_idx] = pa.acc_z[u_idx].with_lane(lane, pa.acc_z[u_idx].lane(lane) + dzu);
        } else {
            pa.px[v_idx] = pa.px[v_idx].with_lane(lane, pa.px[v_idx].lane(lane) - dxv);
            pa.py[v_idx] = pa.py[v_idx].with_lane(lane, pa.py[v_idx].lane(lane) - dyv);
            pa.pz[v_idx] = pa.pz[v_idx].with_lane(lane, pa.pz[v_idx].lane(lane) - dzv);
            pa.px[u_idx] = pa.px[u_idx].with_lane(lane, pa.px[u_idx].lane(lane) + dxu);
            pa.py[u_idx] = pa.py[u_idx].with_lane(lane, pa.py[u_idx].lane(lane) + dyu);
            pa.pz[u_idx] = pa.pz[u_idx].with_lane(lane, pa.pz[u_idx].lane(lane) + dzu);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn step_pelagic_dist_lane_local_x4<const JACOBI: bool>(
        u_idx: usize,
        v_idx: usize,
        lane: usize,
        target_l: f64,
        comp: f64,
        jw: f64,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        if u_idx >= INLINE_NODES || v_idx >= INLINE_NODES || u_idx == v_idx {
            return;
        }
        let ro = ctx.ro;
        let lp = [
            [pa.px[u_idx].lane(lane), pa.py[u_idx].lane(lane), pa.pz[u_idx].lane(lane)],
            [pa.px[v_idx].lane(lane), pa.py[v_idx].lane(lane), pa.pz[v_idx].lane(lane)],
        ];
        let lt = [
            [ro.tx_v[u_idx].lane(lane), ro.ty_v[u_idx].lane(lane), ro.tz_v[u_idx].lane(lane)],
            [ro.tx_v[v_idx].lane(lane), ro.ty_v[v_idx].lane(lane), ro.tz_v[v_idx].lane(lane)],
        ];
        let lia = [ro.inv_a_v[u_idx].lane(lane), ro.inv_a_v[v_idx].lane(lane)];
        let ldi = [ro.d_inv_v[u_idx].lane(lane), ro.d_inv_v[v_idx].lane(lane)];
        let Some((lam, wi_dx, wp_dx)) = Self::eval_pelagic_dist_delta::<true>(
            0, 1, target_l, comp, &[], &lt, &lia, &ldi, &lp,
        ) else {
            return;
        };
        let s = if JACOBI { jw * lam } else { lam };
        Self::commit_dist_lane_scalar_x4::<JACOBI>(lane, u_idx, v_idx, s, wi_dx, wp_dx, pa);
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn run_pelagic_dist_scalar_cold_x4<const JACOBI: bool>(
        is_strut: bool,
        idx: usize,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        pa.dist_cold_hits += 1;
        let ro = ctx.ro;
        let (u_idx, v_idx, t_len_v, comp_v, jw_v) = if is_strut {
            let s_idx = idx & 7;
            let [su, sv] = ctx.g0.strut_uv_inline[s_idx];
            (
                usize::from(su) & 7,
                usize::from(sv) & 7,
                ro.strut_target_v[s_idx],
                ro.strut_comp_v[s_idx],
                if JACOBI { ro.strut_jw_v[s_idx] } else { F64x4::splat(1.0) },
            )
        } else {
            let i = idx & 7;
            let pi0 = usize::from(ctx.g0.parent_inline[i]) & 7;
            (
                pi0,
                i,
                ro.t_len[i],
                ctx.len_comp_v,
                if JACOBI { ro.edge_jw_v[i] } else { F64x4::splat(1.0) },
            )
        };
        let t_arr = t_len_v.to_array();
        let c_arr = comp_v.to_array();
        let j_arr = jw_v.to_array();
        for lane in 0..4 {
            Self::step_pelagic_dist_lane_local_x4::<JACOBI>(
                u_idx, v_idx, lane, t_arr[lane], c_arr[lane], j_arr[lane], ctx, pa,
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn commit_hinge_lane_scalar_x4<const JACOBI: bool>(
        lane: usize,
        a: usize,
        b: usize,
        c: usize,
        s: f64,
        wa: [f64; 3],
        wb: [f64; 3],
        wc: [f64; 3],
        pa: &mut PelagicPosBuf,
    ) {
        let (dx_dst, dy_dst, dz_dst) = if JACOBI {
            (&mut pa.acc_x, &mut pa.acc_y, &mut pa.acc_z)
        } else {
            (&mut pa.px, &mut pa.py, &mut pa.pz)
        };
        let (ax, ay, az) = (s * wa[0], s * wa[1], s * wa[2]);
        let (bx, by, bz) = (s * wb[0], s * wb[1], s * wb[2]);
        let (cx, cy, cz) = (s * wc[0], s * wc[1], s * wc[2]);
        dx_dst[a] = dx_dst[a].with_lane(lane, dx_dst[a].lane(lane) + ax);
        dy_dst[a] = dy_dst[a].with_lane(lane, dy_dst[a].lane(lane) + ay);
        dz_dst[a] = dz_dst[a].with_lane(lane, dz_dst[a].lane(lane) + az);
        dx_dst[b] = dx_dst[b].with_lane(lane, dx_dst[b].lane(lane) + bx);
        dy_dst[b] = dy_dst[b].with_lane(lane, dy_dst[b].lane(lane) + by);
        dz_dst[b] = dz_dst[b].with_lane(lane, dz_dst[b].lane(lane) + bz);
        dx_dst[c] = dx_dst[c].with_lane(lane, dx_dst[c].lane(lane) + cx);
        dy_dst[c] = dy_dst[c].with_lane(lane, dy_dst[c].lane(lane) + cy);
        dz_dst[c] = dz_dst[c].with_lane(lane, dz_dst[c].lane(lane) + cz);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn step_pelagic_hinge_lane_local_x4<const JACOBI: bool>(
        lane: usize,
        hg: &HotHinge,
        plane_n: [f64; 3],
        body_rot: &Mat3,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let n = ctx.n;
        let ro = ctx.ro;
        let (a, b, c) = (usize::from(hg.a), usize::from(hg.b), usize::from(hg.c));
        let res = if a != b && b != c && a != c {
            let lp = [
                [pa.px[a].lane(lane), pa.py[a].lane(lane), pa.pz[a].lane(lane)],
                [pa.px[b].lane(lane), pa.py[b].lane(lane), pa.pz[b].lane(lane)],
                [pa.px[c].lane(lane), pa.py[c].lane(lane), pa.pz[c].lane(lane)],
            ];
            let lt = [
                [ro.tx_v[a].lane(lane), ro.ty_v[a].lane(lane), ro.tz_v[a].lane(lane)],
                [ro.tx_v[b].lane(lane), ro.ty_v[b].lane(lane), ro.tz_v[b].lane(lane)],
                [ro.tx_v[c].lane(lane), ro.ty_v[c].lane(lane), ro.tz_v[c].lane(lane)],
            ];
            let lia = [ro.inv_a_v[a].lane(lane), ro.inv_a_v[b].lane(lane), ro.inv_a_v[c].lane(lane)];
            let ldi = [ro.d_inv_v[a].lane(lane), ro.d_inv_v[b].lane(lane), ro.d_inv_v[c].lane(lane)];
            let hg_loc = HotHinge {
                a: 0,
                b: 1,
                c: 2,
                ..*hg
            };
            Self::eval_pelagic_hinge_delta::<true>(
                &hg_loc,
                ctx.hinge_comp,
                ctx.use_planar_motor,
                plane_n,
                body_rot,
                &[],
                &lt,
                &lia,
                &ldi,
                &lp,
            )
        } else {
            let mut pos_s = [[0.0; 3]; INLINE_NODES];
            let mut tang_s = [[0.0; 3]; INLINE_NODES];
            let mut lia_s = [0.0; INLINE_NODES];
            let mut ldi_s = [0.0; INLINE_NODES];
            for k in 0..n {
                pos_s[k] = [pa.px[k].lane(lane), pa.py[k].lane(lane), pa.pz[k].lane(lane)];
                tang_s[k] = [ro.tx_v[k].lane(lane), ro.ty_v[k].lane(lane), ro.tz_v[k].lane(lane)];
                lia_s[k] = ro.inv_a_v[k].lane(lane);
                ldi_s[k] = ro.d_inv_v[k].lane(lane);
            }
            Self::eval_pelagic_hinge_delta::<true>(
                hg,
                ctx.hinge_comp,
                ctx.use_planar_motor,
                plane_n,
                body_rot,
                &[],
                &tang_s,
                &lia_s,
                &ldi_s,
                &pos_s[..n],
            )
        };
        let Some((lambda_t, wa, wb, wc)) = res else {
            return;
        };
        let s = if JACOBI { hg.jacobi_w * lambda_t } else { lambda_t };
        Self::commit_hinge_lane_scalar_x4::<JACOBI>(lane, a, b, c, s, wa, wb, wc, pa);
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn run_pelagic_hinge_scalar_cold_x4<const JACOBI: bool>(
        lane_mask: i32,
        reason: u8,
        idx_h: usize,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        pa.hinge_cold_hits += 1;
        match reason {
            0 => pa.hc_uv += 1,
            1 => pa.hc_planar += 1,
            2 => pa.hc_3d_col += 1,
            3 => pa.hc_3d_fast += 1,
            4 => pa.hc_u3d += 1,
            _ => pa.hc_pm_mix += 1,
        }
        let hgs = [&ctx.hhs[0][idx_h], &ctx.hhs[1][idx_h], &ctx.hhs[2][idx_h], &ctx.hhs[3][idx_h]];
        let pnx = ctx.plane_n_v[0].to_array();
        let pny = ctx.plane_n_v[1].to_array();
        let pnz = ctx.plane_n_v[2].to_array();
        for lane in 0..4 {
            if (lane_mask & (1 << lane)) != 0 {
                Self::step_pelagic_hinge_lane_local_x4::<JACOBI>(
                    lane,
                    hgs[lane],
                    [pnx[lane], pny[lane], pnz[lane]],
                    ctx.body_rots[lane],
                    ctx,
                    pa,
                );
            }
        }
    }

    #[cold]
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn eval_pelagic_hinge_oop_x4(
        oop: i32,
        oop_v: F64x4,
        u: [F64x4; 3],
        v: [F64x4; 3],
        inv_u2: F64x4,
        inv_v2: F64x4,
        w: [F64x4; 3],
        theta: F64x4,
        target_v: F64x4,
        na_v: [F64x4; 3],
        inv_w: F64x4,
        comp: F64x4,
        iaa: F64x4,
        dia: F64x4,
        iab: F64x4,
        dib: F64x4,
        iac: F64x4,
        dic: F64x4,
        ta: [F64x4; 3],
        tb: [F64x4; 3],
        tc: [F64x4; 3],
        wa_reg: [F64x4; 3],
        wb_reg: [F64x4; 3],
        wc_reg: [F64x4; 3],
        raw_lt_reg: F64x4,
        err_reg: F64x4,
    ) -> Option<([F64x4; 3], [F64x4; 3], [F64x4; 3], F64x4, F64x4)> {
        let one = F64x4::splat(1.0);
        let tol18 = F64x4::splat(1e-18);
        let tol24 = F64x4::splat(1e-24);
        let bh = [w[0].vmul(inv_w), w[1].vmul(inv_w), w[2].vmul(inv_w)];
        let bh_dot_n_oop = dot3_x4(bh, na_v);
        let k = dot3_x4(u, na_v).vmul(inv_u2);
        let bh_raw = [
            na_v[0].vsub(k.vmul(u[0])),
            na_v[1].vsub(k.vmul(u[1])),
            na_v[2].vsub(k.vmul(u[2])),
        ];
        let bn2 = dot3_x4(bh_raw, bh_raw);
        let bn_ok = bn2.vge(tol18);
        let inv_bn = one.vdiv(F64x4::vselect(bn_ok, bn2, one).vsqrt());
        let bh_n = [
            bh_raw[0].vmul(inv_bn),
            bh_raw[1].vmul(inv_bn),
            bh_raw[2].vmul(inv_bn),
        ];
        let e_n = theta
            .vmul(dot3_x4(bh, bh_n))
            .vsub(target_v.vmul(dot3_x4(bh_n, na_v)));
        let b_hat = [
            F64x4::vselect(bn_ok, bh_n[0], bh[0]),
            F64x4::vselect(bn_ok, bh_n[1], bh[1]),
            F64x4::vselect(bn_ok, bh_n[2], bh[2]),
        ];
        let err_o = F64x4::vselect(bn_ok, e_n, theta.vsub(target_v.vmul(bh_dot_n_oop)));
        let ca_o = cross3_x4(b_hat, u);
        let cc_o = cross3_x4(b_hat, v);
        let g_a_o = [
            ca_o[0].vneg().vmul(inv_u2),
            ca_o[1].vneg().vmul(inv_u2),
            ca_o[2].vneg().vmul(inv_u2),
        ];
        let g_c_o = [
            cc_o[0].vmul(inv_v2),
            cc_o[1].vmul(inv_v2),
            cc_o[2].vmul(inv_v2),
        ];
        let g_b_o = [
            g_a_o[0].vadd(g_c_o[0]).vneg(),
            g_a_o[1].vadd(g_c_o[1]).vneg(),
            g_a_o[2].vadd(g_c_o[2]).vneg(),
        ];
        let ka_o = dia.vmul(dot3_x4(ta, g_a_o));
        let wa_o = [
            iaa.vmul(g_a_o[0]).vadd(ka_o.vmul(ta[0])),
            iaa.vmul(g_a_o[1]).vadd(ka_o.vmul(ta[1])),
            iaa.vmul(g_a_o[2]).vadd(ka_o.vmul(ta[2])),
        ];
        let kb_o = dib.vmul(dot3_x4(tb, g_b_o));
        let wb_o = [
            iab.vmul(g_b_o[0]).vadd(kb_o.vmul(tb[0])),
            iab.vmul(g_b_o[1]).vadd(kb_o.vmul(tb[1])),
            iab.vmul(g_b_o[2]).vadd(kb_o.vmul(tb[2])),
        ];
        let kc_o = dic.vmul(dot3_x4(tc, g_c_o));
        let wc_o = [
            iac.vmul(g_c_o[0]).vadd(kc_o.vmul(tc[0])),
            iac.vmul(g_c_o[1]).vadd(kc_o.vmul(tc[1])),
            iac.vmul(g_c_o[2]).vadd(kc_o.vmul(tc[2])),
        ];
        let denom_o = dot3_x4(g_a_o, wa_o)
            .vadd(dot3_x4(g_b_o, wb_o))
            .vadd(dot3_x4(g_c_o, wc_o))
            .vadd(comp);
        let oop_valid = denom_o.vgt(tol24).vand(denom_o.vis_finite());
        if oop_v.vand(oop_valid).movemask() != oop {
            return None;
        }
        let raw_lt_o = err_o
            .vneg()
            .vmul(one.vdiv(F64x4::vselect(oop_v, denom_o, one)));
        if oop == 15 {
            return Some((wa_o, wb_o, wc_o, raw_lt_o, err_o));
        }
        let wa = [
            F64x4::vselect(oop_v, wa_o[0], wa_reg[0]),
            F64x4::vselect(oop_v, wa_o[1], wa_reg[1]),
            F64x4::vselect(oop_v, wa_o[2], wa_reg[2]),
        ];
        let wb = [
            F64x4::vselect(oop_v, wb_o[0], wb_reg[0]),
            F64x4::vselect(oop_v, wb_o[1], wb_reg[1]),
            F64x4::vselect(oop_v, wb_o[2], wb_reg[2]),
        ];
        let wc = [
            F64x4::vselect(oop_v, wc_o[0], wc_reg[0]),
            F64x4::vselect(oop_v, wc_o[1], wc_reg[1]),
            F64x4::vselect(oop_v, wc_o[2], wc_reg[2]),
        ];
        let raw_lt = F64x4::vselect(oop_v, raw_lt_o, raw_lt_reg);
        let err = F64x4::vselect(oop_v, err_o, err_reg);
        Some((wa, wb, wc, raw_lt, err))
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn eval_pelagic_hinge_oop_mix_entry_cold_x4<const JACOBI: bool>(
        oop_mask: i32,
        idx_h: usize,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let ro = ctx.ro;
        let [ab_a, ab_b, ab_c, _] = ro.hg_abc[idx_h & 15];
        let (a, b, c) = (usize::from(ab_a) & 7, usize::from(ab_b) & 7, usize::from(ab_c) & 7);
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let two = F64x4::splat(2.0);
        let pi = F64x4::splat(std::f64::consts::PI);
        let u = [
            pa.px[a].vsub(pa.px[b]),
            pa.py[a].vsub(pa.py[b]),
            pa.pz[a].vsub(pa.pz[b]),
        ];
        let v = [
            pa.px[c].vsub(pa.px[b]),
            pa.py[c].vsub(pa.py[b]),
            pa.pz[c].vsub(pa.pz[b]),
        ];
        let u2 = dot3_x4(u, u);
        let v2 = dot3_x4(v, v);
        let u2v2 = u2.vmul(v2);
        let uv_dot = dot3_x4(u, v).vneg();
        let w = cross3_x4(v, u);
        let w2 = dot3_x4(w, w);
        let inv_u2v2 = one.vdiv(u2v2);
        let w_len = w2.vsqrt();
        let lu_lv = u2v2.vsqrt();
        let inv_u2 = v2.vmul(inv_u2v2);
        let inv_v2 = u2.vmul(inv_u2v2);
        let (iaa, dia) = (ro.inv_a_v[a], ro.d_inv_v[a]);
        let (iab, dib) = (ro.inv_a_v[b], ro.d_inv_v[b]);
        let (iac, dic) = (ro.inv_a_v[c], ro.d_inv_v[c]);
        let (ta, tb, tc) = (
            [ro.tx_v[a], ro.ty_v[a], ro.tz_v[a]],
            [ro.tx_v[b], ro.ty_v[b], ro.tz_v[b]],
            [ro.tx_v[c], ro.ty_v[c], ro.tz_v[c]],
        );
        let scale = w_len.vmul(u2v2);
        let scale2 = scale.vmul(scale);
        let g_a_t = {
            let ca = cross3_x4(w, u);
            [
                ca[0].vneg().vmul(v2),
                ca[1].vneg().vmul(v2),
                ca[2].vneg().vmul(v2),
            ]
        };
        let g_c_t = {
            let cc = cross3_x4(w, v);
            [cc[0].vmul(u2), cc[1].vmul(u2), cc[2].vmul(u2)]
        };
        let g_b_t = [
            g_a_t[0].vadd(g_c_t[0]).vneg(),
            g_a_t[1].vadd(g_c_t[1]).vneg(),
            g_a_t[2].vadd(g_c_t[2]).vneg(),
        ];
        let ka_t = dia.vmul(dot3_x4(ta, g_a_t));
        let wa_t = [
            iaa.vmul(g_a_t[0]).vadd(ka_t.vmul(ta[0])),
            iaa.vmul(g_a_t[1]).vadd(ka_t.vmul(ta[1])),
            iaa.vmul(g_a_t[2]).vadd(ka_t.vmul(ta[2])),
        ];
        let d_a = dot3_x4(g_a_t, wa_t);
        let kb_t = dib.vmul(dot3_x4(tb, g_b_t));
        let wb_t = [
            iab.vmul(g_b_t[0]).vadd(kb_t.vmul(tb[0])),
            iab.vmul(g_b_t[1]).vadd(kb_t.vmul(tb[1])),
            iab.vmul(g_b_t[2]).vadd(kb_t.vmul(tb[2])),
        ];
        let d_ab = d_a.vadd(dot3_x4(g_b_t, wb_t));
        let kc_t = dic.vmul(dot3_x4(tc, g_c_t));
        let wc_t = [
            iac.vmul(g_c_t[0]).vadd(kc_t.vmul(tc[0])),
            iac.vmul(g_c_t[1]).vadd(kc_t.vmul(tc[1])),
            iac.vmul(g_c_t[2]).vadd(kc_t.vmul(tc[2])),
        ];
        let comp_v = ro.hg_comp_v[idx_h & 15];
        let target_v = ro.hg_target_v[idx_h & 15];
        let jw_v = ro.hg_jw_v[idx_h & 15];
        let na_v = [ro.hg_nax_v[idx_h & 15], ro.hg_nay_v[idx_h & 15], ro.hg_naz_v[idx_h & 15]];
        let denom_t_mass = d_ab
            .vadd(dot3_x4(g_c_t, wc_t))
            .vadd(scale2.vmul(comp_v));
        let uv_ge0 = uv_dot.vge(zero);
        let denom_ang = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
        let w_da = w_len.vmul(denom_ang);
        let inv_all = one.vdiv(w_da.vmul(denom_t_mass));
        let inv_dm = w_da.vmul(inv_all);
        let inv_w_da = denom_t_mass.vmul(inv_all);
        let inv_w = denom_ang.vmul(inv_w_da);
        let inv_da = w_len.vmul(inv_w_da);
        let bh_dot_n = dot3_x4(w, na_v).vmul(inv_w);
        let t_arg = w_len.vmul(inv_da).vclamp01();
        let theta_p = two.vmul(fast_atan_01_x4(t_arg));
        let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));

        let jw_arr = jw_v.to_array();
        let target_arr = target_v.to_array();
        let theta_arr = theta.to_array();
        let bhn_arr = bh_dot_n.to_array();
        let scale_arr = scale.to_array();
        let idm_arr = inv_dm.to_array();
        let _ = (oop_mask, comp_v, na_v, u, v, inv_u2, inv_v2, w, inv_w, iaa, dia, iab, dib, iac, dic, ta, tb, tc);
        for lane in 0..4 {
            let err = theta_arr[lane] - target_arr[lane] * bhn_arr[lane];
            let raw_lt = (-err * scale_arr[lane]) * idm_arr[lane];
            let wa = [wa_t[0].lane(lane), wa_t[1].lane(lane), wa_t[2].lane(lane)];
            let wb = [wb_t[0].lane(lane), wb_t[1].lane(lane), wb_t[2].lane(lane)];
            let wc = [wc_t[0].lane(lane), wc_t[1].lane(lane), wc_t[2].lane(lane)];
            let lambda_t = if err.abs() <= 0.20 {
                raw_lt
            } else {
                capped_hinge_step_cold(raw_lt, wa, wb, wc)
            };
            let s = if JACOBI { jw_arr[lane] * lambda_t } else { lambda_t };
            Self::commit_hinge_lane_scalar_x4::<JACOBI>(lane, a, b, c, s, wa, wb, wc, pa);
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn eval_pelagic_hinge_oop_cold_entry_x4<const JACOBI: bool>(
        oop_mask: i32,
        idx_h: usize,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let ro = ctx.ro;
        let [ab_a, ab_b, ab_c, _] = ro.hg_abc[idx_h & 15];
        let (a0, b0, c0) = (usize::from(ab_a) & 7, usize::from(ab_b) & 7, usize::from(ab_c) & 7);
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let two = F64x4::splat(2.0);
        let pi = F64x4::splat(std::f64::consts::PI);
        let u = [pa.px[a0].vsub(pa.px[b0]), pa.py[a0].vsub(pa.py[b0]), pa.pz[a0].vsub(pa.pz[b0])];
        let v = [pa.px[c0].vsub(pa.px[b0]), pa.py[c0].vsub(pa.py[b0]), pa.pz[c0].vsub(pa.pz[b0])];
        let u2 = dot3_x4(u, u);
        let v2 = dot3_x4(v, v);
        let u2v2 = u2.vmul(v2);
        let uv_dot = dot3_x4(u, v).vneg();
        let w = cross3_x4(v, u);
        let w2 = dot3_x4(w, w);
        let inv_u2v2 = one.vdiv(u2v2);
        let w_len = w2.vsqrt();
        let lu_lv = u2v2.vsqrt();
        let inv_u2 = v2.vmul(inv_u2v2);
        let inv_v2 = u2.vmul(inv_u2v2);
        let scale = w_len.vmul(u2v2);
        let scale2 = scale.vmul(scale);
        let g_a_t = {
            let ca = cross3_x4(w, u);
            [ca[0].vneg().vmul(v2), ca[1].vneg().vmul(v2), ca[2].vneg().vmul(v2)]
        };
        let g_c_t = {
            let cc = cross3_x4(w, v);
            [cc[0].vmul(u2), cc[1].vmul(u2), cc[2].vmul(u2)]
        };
        let g_b_t = [
            g_a_t[0].vadd(g_c_t[0]).vneg(),
            g_a_t[1].vadd(g_c_t[1]).vneg(),
            g_a_t[2].vadd(g_c_t[2]).vneg(),
        ];
        let (iaa, dia) = (ro.inv_a_v[a0], ro.d_inv_v[a0]);
        let ta = [ro.tx_v[a0], ro.ty_v[a0], ro.tz_v[a0]];
        let wa_t = {
            let ka_t = dia.vmul(dot3_x4(ta, g_a_t));
            [
                iaa.vmul(g_a_t[0]).vadd(ka_t.vmul(ta[0])),
                iaa.vmul(g_a_t[1]).vadd(ka_t.vmul(ta[1])),
                iaa.vmul(g_a_t[2]).vadd(ka_t.vmul(ta[2])),
            ]
        };
        let d_a = dot3_x4(g_a_t, wa_t);
        let (iab, dib) = (ro.inv_a_v[b0], ro.d_inv_v[b0]);
        let tb = [ro.tx_v[b0], ro.ty_v[b0], ro.tz_v[b0]];
        let wb_t = {
            let kb_t = dib.vmul(dot3_x4(tb, g_b_t));
            [
                iab.vmul(g_b_t[0]).vadd(kb_t.vmul(tb[0])),
                iab.vmul(g_b_t[1]).vadd(kb_t.vmul(tb[1])),
                iab.vmul(g_b_t[2]).vadd(kb_t.vmul(tb[2])),
            ]
        };
        let d_ab = d_a.vadd(dot3_x4(g_b_t, wb_t));
        let (iac, dic) = (ro.inv_a_v[c0], ro.d_inv_v[c0]);
        let tc = [ro.tx_v[c0], ro.ty_v[c0], ro.tz_v[c0]];
        let wc_t = {
            let kc_t = dic.vmul(dot3_x4(tc, g_c_t));
            [
                iac.vmul(g_c_t[0]).vadd(kc_t.vmul(tc[0])),
                iac.vmul(g_c_t[1]).vadd(kc_t.vmul(tc[1])),
                iac.vmul(g_c_t[2]).vadd(kc_t.vmul(tc[2])),
            ]
        };
        let comp = ro.hg_comp_v[idx_h & 15];
        let denom_t_mass = d_ab
            .vadd(dot3_x4(g_c_t, wc_t))
            .vadd(scale2.vmul(comp));
        let uv_ge0 = uv_dot.vge(zero);
        let denom_ang = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
        let target_v = ro.hg_target_v[idx_h & 15];
        let na_v = [ro.hg_nax_v[idx_h & 15], ro.hg_nay_v[idx_h & 15], ro.hg_naz_v[idx_h & 15]];
        let w_da = w_len.vmul(denom_ang);
        let inv_all = one.vdiv(w_da.vmul(denom_t_mass));
        let inv_dm = w_da.vmul(inv_all);
        let inv_w_da = denom_t_mass.vmul(inv_all);
        let inv_w = denom_ang.vmul(inv_w_da);
        let inv_da = w_len.vmul(inv_w_da);
        let bh_dot_n = dot3_x4(w, na_v).vmul(inv_w);
        let t_arg = w_len.vmul(inv_da).vclamp01();
        let theta_p = two.vmul(fast_atan_01_x4(t_arg));
        let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
        let err_reg = theta.vsub(target_v.vmul(bh_dot_n));
        let raw_lt_reg = err_reg.vneg().vmul(scale).vmul(inv_dm);
        let oop_v = uv_dot
            .vgt(zero)
            .vand(w2.vlt(F64x4::splat(0.02).vmul(u2v2)))
            .vand(bh_dot_n.vabs().vlt(F64x4::splat(0.5)));
        if let Some((wa, wb, wc, raw_lt, err)) = Self::eval_pelagic_hinge_oop_x4(
            oop_mask, oop_v, u, v, inv_u2, inv_v2, w, theta, target_v, na_v, inv_w, comp,
            iaa, dia, iab, dib, iac, dic, ta, tb, tc, wa_t, wb_t, wc_t, raw_lt_reg, err_reg,
        ) {
            let need_cap = err.vabs().vgt(F64x4::splat(0.20));
            let lambda_t = if need_cap.movemask() == 0 {
                raw_lt
            } else {
                cap_hinge_step_x4(raw_lt, wa, wb, wc, need_cap)
            };
            let step_lt = if JACOBI { ro.hg_jw_v[idx_h & 15].vmul(lambda_t) } else { lambda_t };
            let dax = step_lt.vmul(wa[0]);
            let day = step_lt.vmul(wa[1]);
            let daz = step_lt.vmul(wa[2]);
            let dbx = step_lt.vmul(wb[0]);
            let dby = step_lt.vmul(wb[1]);
            let dbz = step_lt.vmul(wb[2]);
            let dcx = step_lt.vmul(wc[0]);
            let dcy = step_lt.vmul(wc[1]);
            let dcz = step_lt.vmul(wc[2]);
            if JACOBI {
                pa.acc_x[a0] = pa.acc_x[a0].vadd(dax);
                pa.acc_y[a0] = pa.acc_y[a0].vadd(day);
                pa.acc_z[a0] = pa.acc_z[a0].vadd(daz);
                pa.acc_x[b0] = pa.acc_x[b0].vadd(dbx);
                pa.acc_y[b0] = pa.acc_y[b0].vadd(dby);
                pa.acc_z[b0] = pa.acc_z[b0].vadd(dbz);
                pa.acc_x[c0] = pa.acc_x[c0].vadd(dcx);
                pa.acc_y[c0] = pa.acc_y[c0].vadd(dcy);
                pa.acc_z[c0] = pa.acc_z[c0].vadd(dcz);
            } else {
                pa.px[a0] = pa.px[a0].vadd(dax);
                pa.py[a0] = pa.py[a0].vadd(day);
                pa.pz[a0] = pa.pz[a0].vadd(daz);
                pa.px[b0] = pa.px[b0].vadd(dbx);
                pa.py[b0] = pa.py[b0].vadd(dby);
                pa.pz[b0] = pa.pz[b0].vadd(dbz);
                pa.px[c0] = pa.px[c0].vadd(dcx);
                pa.py[c0] = pa.py[c0].vadd(dcy);
                pa.pz[c0] = pa.pz[c0].vadd(dcz);
            }
        } else {
            Self::eval_pelagic_hinge_oop_mix_entry_cold_x4::<JACOBI>(oop_mask, idx_h, ctx, pa);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn commit_pelagic_hinge_step_x4<const JACOBI: bool>(
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        wa_t: [F64x4; 3],
        wb_t: [F64x4; 3],
        wc_t: [F64x4; 3],
        raw_lt: F64x4,
        err: F64x4,
        hg_jw: F64x4,
        pa: &mut PelagicPosBuf,
    ) {
        let _ = idx_h;
        let need_cap = err.vabs().vgt(F64x4::splat(0.20));
        let lambda_t = if need_cap.movemask() == 0 {
            raw_lt
        } else {
            cap_hinge_step_x4(raw_lt, wa_t, wb_t, wc_t, need_cap)
        };
        let step_lt = if JACOBI { hg_jw.vmul(lambda_t) } else { lambda_t };
        let dax = step_lt.vmul(wa_t[0]);
        let day = step_lt.vmul(wa_t[1]);
        let daz = step_lt.vmul(wa_t[2]);
        let dbx = step_lt.vmul(wb_t[0]);
        let dby = step_lt.vmul(wb_t[1]);
        let dbz = step_lt.vmul(wb_t[2]);
        let dcx = step_lt.vmul(wc_t[0]);
        let dcy = step_lt.vmul(wc_t[1]);
        let dcz = step_lt.vmul(wc_t[2]);
        if JACOBI {
            pa.acc_x[a0] = pa.acc_x[a0].vadd(dax);
            pa.acc_y[a0] = pa.acc_y[a0].vadd(day);
            pa.acc_z[a0] = pa.acc_z[a0].vadd(daz);
            pa.acc_x[b0] = pa.acc_x[b0].vadd(dbx);
            pa.acc_y[b0] = pa.acc_y[b0].vadd(dby);
            pa.acc_z[b0] = pa.acc_z[b0].vadd(dbz);
            pa.acc_x[c0] = pa.acc_x[c0].vadd(dcx);
            pa.acc_y[c0] = pa.acc_y[c0].vadd(dcy);
            pa.acc_z[c0] = pa.acc_z[c0].vadd(dcz);
        } else {
            pa.px[a0] = pa.px[a0].vadd(dax);
            pa.py[a0] = pa.py[a0].vadd(day);
            pa.pz[a0] = pa.pz[a0].vadd(daz);
            pa.px[b0] = pa.px[b0].vadd(dbx);
            pa.py[b0] = pa.py[b0].vadd(dby);
            pa.pz[b0] = pa.pz[b0].vadd(dbz);
            pa.px[c0] = pa.px[c0].vadd(dcx);
            pa.py[c0] = pa.py[c0].vadd(dcy);
            pa.pz[c0] = pa.pz[c0].vadd(dcz);
        }
    }
}

macro_rules! pelagic_hinge_planar_body_x4 {
        ($jacobi:expr, $idx_h:expr, $a0:expr, $b0:expr, $c0:expr, $u:expr, $v:expr, $u2:expr, $v2:expr, $ctx:expr, $pa:expr) => {
            'pelagic_planar: {
                let ro = $ctx.ro;
                let zero = F64x4::splat(0.0);
                let one = F64x4::splat(1.0);
                let pi = F64x4::splat(std::f64::consts::PI);
                let flip = ro.hg_flip_v[$idx_h];
                let n_act = [
                    F64x4::vselect(flip, $ctx.neg_plane_n[0], $ctx.plane_n_v[0]),
                    F64x4::vselect(flip, $ctx.neg_plane_n[1], $ctx.plane_n_v[1]),
                    F64x4::vselect(flip, $ctx.neg_plane_n[2], $ctx.plane_n_v[2]),
                ];
                let u_n = dot3_x4($u, n_act);
                let v_n = dot3_x4($v, n_act);
                let u_p = [
                    $u[0].vsub(u_n.vmul(n_act[0])),
                    $u[1].vsub(u_n.vmul(n_act[1])),
                    $u[2].vsub(u_n.vmul(n_act[2])),
                ];
                let v_p = [
                    $v[0].vsub(v_n.vmul(n_act[0])),
                    $v[1].vsub(v_n.vmul(n_act[1])),
                    $v[2].vsub(v_n.vmul(n_act[2])),
                ];
                let u_p2 = dot3_x4(u_p, u_p);
                let v_p2 = dot3_x4(v_p, v_p);
                let w = cross3_x4($v, $u);
                let s = dot3_x4(n_act, w);
                let c = dot3_x4(u_p, v_p).vneg();
                let as_ = s.vabs();
                let ac_ = c.vabs();
                let as_le_ac = as_.vle(ac_);
                let m = F64x4::vselect(as_le_ac, ac_, as_);
                let min_sc = F64x4::vselect(as_le_ac, as_, ac_);
                let tol12 = F64x4::splat(1e-12);
                let tol24 = F64x4::splat(1e-24);
                let geom_ok = u_p2
                    .vge(tol12.vmul($u2))
                    .vand(v_p2.vge(tol12.vmul($v2)))
                    .vand(u_p2.vge(tol24))
                    .vand(v_p2.vge(tol24))
                    .vand(m.vge(F64x4::splat(1e-30)));
                if geom_ok.movemask() != 15 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<$jacobi>(15, 1, $idx_h, $ctx, $pa);
                    break 'pelagic_planar;
                }
                let nu = cross3_x4(n_act, $u);
                let nv = cross3_x4(n_act, $v);
                let ga_raw = [
                    nu[0].vneg().vmul(v_p2),
                    nu[1].vneg().vmul(v_p2),
                    nu[2].vneg().vmul(v_p2),
                ];
                let gc_raw = [nv[0].vmul(u_p2), nv[1].vmul(u_p2), nv[2].vmul(u_p2)];
                let gb_raw = [
                    ga_raw[0].vadd(gc_raw[0]).vneg(),
                    ga_raw[1].vadd(gc_raw[1]).vneg(),
                    ga_raw[2].vadd(gc_raw[2]).vneg(),
                ];
                let wa_raw = {
                    let ta = [ro.tx_v[$a0], ro.ty_v[$a0], ro.tz_v[$a0]];
                    let (iaa, dia) = (ro.inv_a_v[$a0], ro.d_inv_v[$a0]);
                    let ka_w = dia.vmul(dot3_x4(ta, ga_raw));
                    [
                        iaa.vmul(ga_raw[0]).vadd(ka_w.vmul(ta[0])),
                        iaa.vmul(ga_raw[1]).vadd(ka_w.vmul(ta[1])),
                        iaa.vmul(ga_raw[2]).vadd(ka_w.vmul(ta[2])),
                    ]
                };
                let d_a = dot3_x4(ga_raw, wa_raw);
                let wb_raw = {
                    let tb = [ro.tx_v[$b0], ro.ty_v[$b0], ro.tz_v[$b0]];
                    let (iab, dib) = (ro.inv_a_v[$b0], ro.d_inv_v[$b0]);
                    let kb_w = dib.vmul(dot3_x4(tb, gb_raw));
                    [
                        iab.vmul(gb_raw[0]).vadd(kb_w.vmul(tb[0])),
                        iab.vmul(gb_raw[1]).vadd(kb_w.vmul(tb[1])),
                        iab.vmul(gb_raw[2]).vadd(kb_w.vmul(tb[2])),
                    ]
                };
                let d_ab = d_a.vadd(dot3_x4(gb_raw, wb_raw));
                let wc_raw = {
                    let tc = [ro.tx_v[$c0], ro.ty_v[$c0], ro.tz_v[$c0]];
                    let (iac, dic) = (ro.inv_a_v[$c0], ro.d_inv_v[$c0]);
                    let kc_w = dic.vmul(dot3_x4(tc, gc_raw));
                    [
                        iac.vmul(gc_raw[0]).vadd(kc_w.vmul(tc[0])),
                        iac.vmul(gc_raw[1]).vadd(kc_w.vmul(tc[1])),
                        iac.vmul(gc_raw[2]).vadd(kc_w.vmul(tc[2])),
                    ]
                };
                let up_vp = u_p2.vmul(v_p2);
                let up_vp2 = up_vp.vmul(up_vp);
                let denom_raw = d_ab.vadd(dot3_x4(gc_raw, wc_raw)).vadd(up_vp2.vmul(ro.hg_comp_v[$idx_h]));
                let prod = m.vmul(denom_raw);
                let fast_ok = prod
                    .vis_finite()
                    .vand(prod.vgt(F64x4::splat(1.0e-150)))
                    .vand(prod.vlt(F64x4::splat(1.0e150)))
                    .vand(denom_raw.vgt(tol24.vmul(up_vp2)))
                    .vand(denom_raw.vis_finite());
                if fast_ok.movemask() != 15 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<$jacobi>(15, 1, $idx_h, $ctx, $pa);
                    break 'pelagic_planar;
                }
                let inv_all = one.vdiv(prod);
                let inv_m = denom_raw.vmul(inv_all);
                let inv_dm_raw = m.vmul(inv_all);
                let t_arg = min_sc.vmul(inv_m).vclamp01();
                let at = fast_atan_01_x4(t_arg);
                let alpha = F64x4::vselect(as_le_ac, at, F64x4::splat(std::f64::consts::FRAC_PI_2).vsub(at));
                let beta = F64x4::vselect(c.vlt(zero), pi.vsub(alpha), alpha);
                let phi = F64x4::vselect(s.vlt(zero), beta.vneg(), beta);
                let err0 = phi.vsub(ro.hg_target_v[$idx_h]);
                let tau = F64x4::splat(std::f64::consts::TAU);
                let err = F64x4::vselect(
                    err0.vgt(pi),
                    err0.vsub(tau),
                    F64x4::vselect(err0.vlt(F64x4::splat(-std::f64::consts::PI)), err0.vadd(tau), err0),
                );
                let raw_lt = err.vneg().vmul(up_vp.vmul(inv_dm_raw));
                Self::commit_pelagic_hinge_step_x4::<$jacobi>(
                    $idx_h, $a0, $b0, $c0, wa_raw, wb_raw, wc_raw, raw_lt, err, ro.hg_jw_v[$idx_h], $pa,
                );
            }
        };
    }

    macro_rules! pelagic_hinge_3d_body_x4 {
        ($jacobi:expr, $idx_h:expr, $a0:expr, $b0:expr, $c0:expr, $u:expr, $v:expr, $u2:expr, $v2:expr, $u2v2:expr, $is_unsigned_3d:expr, $ctx:expr, $pa:expr) => {
            'pelagic_3d: {
                let ro = $ctx.ro;
                let zero = F64x4::splat(0.0);
                let one = F64x4::splat(1.0);
                let two = F64x4::splat(2.0);
                let pi = F64x4::splat(std::f64::consts::PI);
                let tol24 = F64x4::splat(1e-24);
                let lo150 = F64x4::splat(1.0e-150);
                let hi150 = F64x4::splat(1.0e150);
                let uv_dot = dot3_x4($u, $v).vneg();
                let w = cross3_x4($v, $u);
                let w2 = dot3_x4(w, w);
                let non_col = w2.vgt(F64x4::splat(1e-8).vmul($u2v2));
                if non_col.movemask() != 15 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<$jacobi>(15, 2, $idx_h, $ctx, $pa);
                    break 'pelagic_3d;
                }
                if $is_unsigned_3d {
                    Self::solve_pelagic_hinge_unsigned_3d_x4::<$jacobi>(
                        $idx_h, $a0, $b0, $c0, $u, $v, $u2, $v2, $u2v2, uv_dot, w, w2, $ctx, $pa,
                    );
                    break 'pelagic_3d;
                }
                let w_len = w2.vsqrt();
                let lu_lv = $u2v2.vsqrt();
                let g_a_t = {
                    let ca = cross3_x4(w, $u);
                    [
                        ca[0].vneg().vmul($v2),
                        ca[1].vneg().vmul($v2),
                        ca[2].vneg().vmul($v2),
                    ]
                };
                let g_c_t = {
                    let cc = cross3_x4(w, $v);
                    [cc[0].vmul($u2), cc[1].vmul($u2), cc[2].vmul($u2)]
                };
                let g_b_t = [
                    g_a_t[0].vadd(g_c_t[0]).vneg(),
                    g_a_t[1].vadd(g_c_t[1]).vneg(),
                    g_a_t[2].vadd(g_c_t[2]).vneg(),
                ];
                let wa_t = {
                    let ta = [ro.tx_v[$a0], ro.ty_v[$a0], ro.tz_v[$a0]];
                    let (iaa, dia) = (ro.inv_a_v[$a0], ro.d_inv_v[$a0]);
                    let ka_t = dia.vmul(dot3_x4(ta, g_a_t));
                    [
                        iaa.vmul(g_a_t[0]).vadd(ka_t.vmul(ta[0])),
                        iaa.vmul(g_a_t[1]).vadd(ka_t.vmul(ta[1])),
                        iaa.vmul(g_a_t[2]).vadd(ka_t.vmul(ta[2])),
                    ]
                };
                let d_a = dot3_x4(g_a_t, wa_t);
                let wb_t = {
                    let tb = [ro.tx_v[$b0], ro.ty_v[$b0], ro.tz_v[$b0]];
                    let (iab, dib) = (ro.inv_a_v[$b0], ro.d_inv_v[$b0]);
                    let kb_t = dib.vmul(dot3_x4(tb, g_b_t));
                    [
                        iab.vmul(g_b_t[0]).vadd(kb_t.vmul(tb[0])),
                        iab.vmul(g_b_t[1]).vadd(kb_t.vmul(tb[1])),
                        iab.vmul(g_b_t[2]).vadd(kb_t.vmul(tb[2])),
                    ]
                };
                let d_ab = d_a.vadd(dot3_x4(g_b_t, wb_t));
                let wc_t = {
                    let tc = [ro.tx_v[$c0], ro.ty_v[$c0], ro.tz_v[$c0]];
                    let (iac, dic) = (ro.inv_a_v[$c0], ro.d_inv_v[$c0]);
                    let kc_t = dic.vmul(dot3_x4(tc, g_c_t));
                    [
                        iac.vmul(g_c_t[0]).vadd(kc_t.vmul(tc[0])),
                        iac.vmul(g_c_t[1]).vadd(kc_t.vmul(tc[1])),
                        iac.vmul(g_c_t[2]).vadd(kc_t.vmul(tc[2])),
                    ]
                };
                let scale = w_len.vmul($u2v2);
                let scale2 = scale.vmul(scale);
                let comp = ro.hg_comp_v[$idx_h];
                let denom_t_mass = d_ab.vadd(dot3_x4(g_c_t, wc_t)).vadd(scale2.vmul(comp));
                let uv_ge0 = uv_dot.vge(zero);
                let denom_ang =
                    F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
                let target_v = ro.hg_target_v[$idx_h];
                let na_v = [ro.hg_nax_v[$idx_h], ro.hg_nay_v[$idx_h], ro.hg_naz_v[$idx_h]];
                let w_da = w_len.vmul(denom_ang);
                let prod = w_da.vmul(denom_t_mass);
                let fast_ok = prod
                    .vis_finite()
                    .vand(prod.vgt(lo150))
                    .vand(prod.vlt(hi150))
                    .vand(denom_t_mass.vgt(tol24.vmul(scale2)))
                    .vand(denom_t_mass.vis_finite());
                if fast_ok.movemask() != 15 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<$jacobi>(15, 3, $idx_h, $ctx, $pa);
                    break 'pelagic_3d;
                }
                let inv_all = one.vdiv(prod);
                let inv_dm = w_da.vmul(inv_all);
                let inv_w_da = denom_t_mass.vmul(inv_all);
                let inv_w = denom_ang.vmul(inv_w_da);
                let inv_da = w_len.vmul(inv_w_da);
                let bh_dot_n = dot3_x4(w, na_v).vmul(inv_w);
                let t_arg = w_len.vmul(inv_da).vclamp01();
                let theta_p = two.vmul(fast_atan_01_x4(t_arg));
                let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                let oop_v = uv_dot
                    .vgt(zero)
                    .vand(w2.vlt(F64x4::splat(0.02).vmul($u2v2)))
                    .vand(bh_dot_n.vabs().vlt(F64x4::splat(0.5)));
                let oop = oop_v.movemask();
                if oop != 0 {
                    Self::eval_pelagic_hinge_oop_cold_entry_x4::<$jacobi>(oop, $idx_h, $ctx, $pa);
                    break 'pelagic_3d;
                }
                let err = theta.vsub(target_v.vmul(bh_dot_n));
                let raw_lt = err.vneg().vmul(scale).vmul(inv_dm);
                Self::commit_pelagic_hinge_step_x4::<$jacobi>(
                    $idx_h, $a0, $b0, $c0, wa_t, wb_t, wc_t, raw_lt, err, ro.hg_jw_v[$idx_h], $pa,
                );
            }
        };
    }

impl Mechanics {
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn solve_pelagic_hinge_unsigned_3d_x4<const JACOBI: bool>(
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        u: [F64x4; 3],
        v: [F64x4; 3],
        u2: F64x4,
        v2: F64x4,
        u2v2: F64x4,
        uv_dot: F64x4,
        w: [F64x4; 3],
        w2: F64x4,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let ro = ctx.ro;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let two = F64x4::splat(2.0);
        let pi = F64x4::splat(std::f64::consts::PI);
        let tol24 = F64x4::splat(1e-24);
        let w_len = w2.vsqrt();
        let lu_lv = u2v2.vsqrt();
        let uv_ge0 = uv_dot.vge(zero);
        let denom_ang = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
        let inv_u2v2 = one.vdiv(u2v2);
        let inv_u2 = v2.vmul(inv_u2v2);
        let inv_v2 = u2.vmul(inv_u2v2);
        let g_a_t = {
            let ca = cross3_x4(w, u);
            [
                ca[0].vneg().vmul(inv_u2),
                ca[1].vneg().vmul(inv_u2),
                ca[2].vneg().vmul(inv_u2),
            ]
        };
        let g_c_t = {
            let cc = cross3_x4(w, v);
            [cc[0].vmul(inv_v2), cc[1].vmul(inv_v2), cc[2].vmul(inv_v2)]
        };
        let g_b_t = [
            g_a_t[0].vadd(g_c_t[0]).vneg(),
            g_a_t[1].vadd(g_c_t[1]).vneg(),
            g_a_t[2].vadd(g_c_t[2]).vneg(),
        ];
        let wa_t = {
            let ta = [ro.tx_v[a0], ro.ty_v[a0], ro.tz_v[a0]];
            let (iaa, dia) = (ro.inv_a_v[a0], ro.d_inv_v[a0]);
            let ka_t = dia.vmul(dot3_x4(ta, g_a_t));
            [
                iaa.vmul(g_a_t[0]).vadd(ka_t.vmul(ta[0])),
                iaa.vmul(g_a_t[1]).vadd(ka_t.vmul(ta[1])),
                iaa.vmul(g_a_t[2]).vadd(ka_t.vmul(ta[2])),
            ]
        };
        let d_a = dot3_x4(g_a_t, wa_t);
        let wb_t = {
            let tb = [ro.tx_v[b0], ro.ty_v[b0], ro.tz_v[b0]];
            let (iab, dib) = (ro.inv_a_v[b0], ro.d_inv_v[b0]);
            let kb_t = dib.vmul(dot3_x4(tb, g_b_t));
            [
                iab.vmul(g_b_t[0]).vadd(kb_t.vmul(tb[0])),
                iab.vmul(g_b_t[1]).vadd(kb_t.vmul(tb[1])),
                iab.vmul(g_b_t[2]).vadd(kb_t.vmul(tb[2])),
            ]
        };
        let d_ab = d_a.vadd(dot3_x4(g_b_t, wb_t));
        let wc_t = {
            let tc = [ro.tx_v[c0], ro.ty_v[c0], ro.tz_v[c0]];
            let (iac, dic) = (ro.inv_a_v[c0], ro.d_inv_v[c0]);
            let kc_t = dic.vmul(dot3_x4(tc, g_c_t));
            [
                iac.vmul(g_c_t[0]).vadd(kc_t.vmul(tc[0])),
                iac.vmul(g_c_t[1]).vadd(kc_t.vmul(tc[1])),
                iac.vmul(g_c_t[2]).vadd(kc_t.vmul(tc[2])),
            ]
        };
        let comp = ro.hg_comp_v[idx_h];
        let denom_t_mass = d_ab.vadd(dot3_x4(g_c_t, wc_t)).vadd(w2.vmul(comp));
        let denom_ok = denom_t_mass
            .vgt(tol24.vmul(w2))
            .vand(denom_t_mass.vis_finite());
        if denom_ok.movemask() != 15 {
            Self::run_pelagic_hinge_scalar_cold_x4::<JACOBI>(15, 4, idx_h, ctx, pa);
            return;
        }
        let inv_both = one.vdiv(denom_ang.vmul(denom_t_mass));
        let inv_da = denom_t_mass.vmul(inv_both);
        let inv_dm = denom_ang.vmul(inv_both);
        let t_arg = w_len.vmul(inv_da).vclamp01();
        let theta_p = two.vmul(fast_atan_01_x4(t_arg));
        let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
        let err = theta.vsub(ro.hg_target_v[idx_h]);
        let raw_lt = err.vneg().vmul(w_len).vmul(inv_dm);
        Self::commit_pelagic_hinge_step_x4::<JACOBI>(
            idx_h, a0, b0, c0, wa_t, wb_t, wc_t, raw_lt, err, ro.hg_jw_v[idx_h], pa,
        );
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn solve_pelagic_hinge_planar_x4<const JACOBI: bool>(
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        u: [F64x4; 3],
        v: [F64x4; 3],
        u2: F64x4,
        v2: F64x4,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        pelagic_hinge_planar_body_x4!(JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, ctx, pa);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn solve_pelagic_hinge_3d_x4<const JACOBI: bool>(
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        u: [F64x4; 3],
        v: [F64x4; 3],
        u2: F64x4,
        v2: F64x4,
        u2v2: F64x4,
        is_unsigned_3d: bool,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        pelagic_hinge_3d_body_x4!(JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, u2v2, is_unsigned_3d, ctx, pa);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn solve_pelagic_hinges_x4<const HINGE_MODE: u8, const JACOBI: bool>(
        hinge_idxs: &[u8],
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let one24 = F64x4::splat(1e-24);
        let one48 = F64x4::splat(1e-48);
        for &raw_idx_h in hinge_idxs {
            let ctx = if HINGE_MODE == 2 { core::hint::black_box(ctx) } else { ctx };
            let ro = ctx.ro;
            let idx_h = usize::from(raw_idx_h) & 15;
            let [ab_a, ab_b, ab_c, ab_u3d] = ro.hg_abc[idx_h];
            let (a0, b0, c0) = (usize::from(ab_a) & 7, usize::from(ab_b) & 7, usize::from(ab_c) & 7);
            let is_unsigned_3d = ab_u3d != 0;
            let u = [
                pa.px[a0].vsub(pa.px[b0]),
                pa.py[a0].vsub(pa.py[b0]),
                pa.pz[a0].vsub(pa.pz[b0]),
            ];
            let v = [
                pa.px[c0].vsub(pa.px[b0]),
                pa.py[c0].vsub(pa.py[b0]),
                pa.pz[c0].vsub(pa.pz[b0]),
            ];
            let u2 = dot3_x4(u, u);
            let v2 = dot3_x4(v, v);
            let u2v2 = u2.vmul(v2);
            let uv_ok = u2.vge(one24).vand(v2.vge(one24)).vand(u2v2.vge(one48));
            let uvm = uv_ok.movemask();
            if uvm != 15 {
                if uvm != 0 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<JACOBI>(uvm, 0, idx_h, ctx, pa);
                }
                continue;
            }
            if HINGE_MODE == 0 {
                unsafe {
                    pelagic_hinge_planar_body_x4!(JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, ctx, pa);
                }
            } else if HINGE_MODE == 1 {
                unsafe {
                    pelagic_hinge_3d_body_x4!(
                        JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, u2v2, is_unsigned_3d, ctx, pa
                    );
                }
            } else if !is_unsigned_3d {
                unsafe {
                    Self::solve_pelagic_hinge_planar_x4::<JACOBI>(
                        idx_h, a0, b0, c0, u, v, u2, v2, ctx, pa,
                    );
                }
            } else {
                unsafe {
                    Self::solve_pelagic_hinge_3d_x4::<JACOBI>(
                        idx_h, a0, b0, c0, u, v, u2, v2, u2v2, is_unsigned_3d, ctx, pa,
                    );
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn clamp_pelagic_quad_lane_cold(
        lane: usize,
        n: usize,
        ge: &mut u64,
        sc: &mut u64,
        nf: &mut u64,
        hot: &[HotNode],
        inv_mt: f64,
        inv_h: f64,
        check_breach: bool,
        sea_level_m: f64,
        r_cur_v: &[F64x4; INLINE_NODES],
        z_floor_v: &[F64x4; INLINE_NODES],
        z_ceil_v: &[F64x4; INLINE_NODES],
        old_px: &[F64x4; INLINE_NODES],
        old_py: &[F64x4; INLINE_NODES],
        old_pz: &[F64x4; INLINE_NODES],
        px: &mut [F64x4; INLINE_NODES],
        py: &mut [F64x4; INLINE_NODES],
        pz: &mut [F64x4; INLINE_NODES],
        vx: &mut [F64x4; INLINE_NODES],
        vy: &mut [F64x4; INLINE_NODES],
        vz: &mut [F64x4; INLINE_NODES],
    ) -> bool {
        let mut pos = [[0.0; 3]; INLINE_NODES];
        let mut old_pos = [[0.0; 3]; INLINE_NODES];
        let mut vel = [[0.0; 3]; INLINE_NODES];
        let mut zf = [0.0; INLINE_NODES];
        let mut zc = [0.0; INLINE_NODES];
        let mut r_cur = [0.0; INLINE_NODES];
        for i in 0..n {
            pos[i] = [px[i].lane(lane), py[i].lane(lane), pz[i].lane(lane)];
            old_pos[i] = [old_px[i].lane(lane), old_py[i].lane(lane), old_pz[i].lane(lane)];
            vel[i] = [vx[i].lane(lane), vy[i].lane(lane), vz[i].lane(lane)];
            zf[i] = z_floor_v[i].lane(lane);
            zc[i] = z_ceil_v[i].lane(lane);
            r_cur[i] = r_cur_v[i].lane(lane);
        }
        let grav_clamp = maybe_clamp_substep_rel_cold(
            ge,
            sc,
            nf,
            &mut pos[..n],
            &old_pos[..n],
            &mut vel[..n],
            hot,
            inv_mt,
            inv_h,
        );
        let sea_fin = check_breach && sea_level_m.is_finite();
        if sea_fin
            && (0..n).any(|i| {
                pos[i][2].is_finite()
                    && (pos[i][2] > zc[i]
                        || (sea_level_m - pos[i][2]) < r_cur[i]
                        || (pos[i][2] + r_cur[i]) > sea_level_m)
            })
        {
            return true;
        }
        if grav_clamp {
            let inf_ceil = [f64::INFINITY; INLINE_NODES];
            let zc_arg = if check_breach { &inf_ceil[..n] } else { &zc[..n] };
            Self::clamp_substep_gravity_cold(
                n,
                &zf[..n],
                zc_arg,
                &old_pos[..n],
                &mut pos[..n],
                &mut vel[..n],
                inv_h,
            );
            if sea_fin
                && (0..n).any(|i| {
                    pos[i][2].is_finite()
                        && (pos[i][2] > zc[i]
                            || (sea_level_m - pos[i][2]) < r_cur[i]
                            || (pos[i][2] + r_cur[i]) > sea_level_m)
                })
            {
                return true;
            }
        }
        for i in 0..n {
            px[i] = px[i].with_lane(lane, pos[i][0]);
            py[i] = py[i].with_lane(lane, pos[i][1]);
            pz[i] = pz[i].with_lane(lane, pos[i][2]);
            vx[i] = vx[i].with_lane(lane, vel[i][0]);
            vy[i] = vy[i].with_lane(lane, vel[i][1]);
            vz[i] = vz[i].with_lane(lane, vel[i][2]);
        }
        false
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn exact_rigid_floor_lift_x4_cold(
        n: usize,
        m_pen: i32,
        pz: &mut [F64x4; INLINE_NODES],
        z_floor_v: &[F64x4; INLINE_NODES],
    ) -> F64x4 {
        let mut pz_arr = [[0.0f64; 4]; INLINE_NODES];
        let mut zf_arr = [[0.0f64; 4]; INLINE_NODES];
        for i in 0..n {
            pz_arr[i] = pz[i].to_array();
            zf_arr[i] = z_floor_v[i].to_array();
        }
        exact_rigid_floor_lift_lanes4(n, m_pen, &mut pz_arr, &zf_arr);
        let zero = F64x4::splat(0.0);
        let mut all_pz_fin = zero.vge(zero);
        for i in 0..n {
            pz[i] = F64x4::new(pz_arr[i][0], pz_arr[i][1], pz_arr[i][2], pz_arr[i][3]);
            all_pz_fin = all_pz_fin.vand(pz[i].vis_finite());
        }
        all_pz_fin
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn exact_rigid_ceil_drop_x4_cold(
        n: usize,
        m_over: i32,
        pz: &mut [F64x4; INLINE_NODES],
        z_ceil_v: &[F64x4; INLINE_NODES],
        z_floor_v: &[F64x4; INLINE_NODES],
    ) {
        let mut pz_arr = [[0.0f64; 4]; INLINE_NODES];
        let mut zc_arr = [[0.0f64; 4]; INLINE_NODES];
        let mut zf_arr = [[0.0f64; 4]; INLINE_NODES];
        for i in 0..n {
            pz_arr[i] = pz[i].to_array();
            zc_arr[i] = z_ceil_v[i].to_array();
            zf_arr[i] = z_floor_v[i].to_array();
        }
        exact_rigid_ceil_drop_lanes4(n, m_over, &mut pz_arr, &zc_arr, &zf_arr);
        for i in 0..n {
            pz[i] = F64x4::new(pz_arr[i][0], pz_arr[i][1], pz_arr[i][2], pz_arr[i][3]);
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn resolve_tangents_full_cold_x4(
        n: usize,
        _parent_arr: &[u8; INLINE_NODES],
        px: &[F64x4; INLINE_NODES],
        py: &[F64x4; INLINE_NODES],
        pz: &[F64x4; INLINE_NODES],
        hots: [&[HotNode]; 4],
        colds: [&[ColdNode]; 4],
        body_rots: [&Mat3; 4],
        tx_v: &mut [F64x4; INLINE_NODES],
        ty_v: &mut [F64x4; INLINE_NODES],
        tz_v: &mut [F64x4; INLINE_NODES],
    ) {
        let mut out = [[[0.0f64; 3]; INLINE_NODES]; 4];
        for lane in 0..4 {
            let mut pos_s = [[0.0f64; 3]; INLINE_NODES];
            for i in 0..n {
                pos_s[i] = [px[i].lane(lane), py[i].lane(lane), pz[i].lane(lane)];
            }
            resolve_substep_tangents_scalar(
                n,
                hots[lane],
                colds[lane],
                body_rots[lane],
                &pos_s[..n],
                &mut out[lane][..n],
            );
        }
        for i in 0..n {
            tx_v[i] = F64x4::new(out[0][i][0], out[1][i][0], out[2][i][0], out[3][i][0]);
            ty_v[i] = F64x4::new(out[0][i][1], out[1][i][1], out[2][i][1], out[3][i][1]);
            tz_v[i] = F64x4::new(out[0][i][2], out[1][i][2], out[2][i][2], out[3][i][2]);
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn resolve_single_tangent_cold_x4(
        i: usize,
        td: u8,
        tax_i: F64x4,
        tay_i: F64x4,
        taz_i: F64x4,
        parent_arr: &[u8; INLINE_NODES],
        px: &[F64x4; INLINE_NODES],
        py: &[F64x4; INLINE_NODES],
        pz: &[F64x4; INLINE_NODES],
        hots: [&[HotNode]; 4],
        colds: [&[ColdNode]; 4],
        body_rots: [&Mat3; 4],
    ) -> (F64x4, F64x4, F64x4) {
        let tax_a = tax_i.to_array();
        let tay_a = tay_i.to_array();
        let taz_a = taz_i.to_array();
        let p_idx = parent_arr[i];
        let ed_lanes: [[f64; 3]; 4] = if td >= 2 && p_idx != 255 {
            let pi = usize::from(p_idx) & 7;
            let one = F64x4::splat(1.0);
            let dx = px[i].vsub(px[pi]);
            let dy = py[i].vsub(py[pi]);
            let dz = pz[i].vsub(pz[pi]);
            let len2 = dot3_x4([dx, dy, dz], [dx, dy, dz]);
            let inv_l = one.vdiv(len2.vsqrt());
            let ex = dx.vmul(inv_l).to_array();
            let ey = dy.vmul(inv_l).to_array();
            let ez = dz.vmul(inv_l).to_array();
            std::array::from_fn(|lane| [ex[lane], ey[lane], ez[lane]])
        } else {
            [[0.0; 3]; 4]
        };
        let o: [[f64; 3]; 4] = std::array::from_fn(|lane| match td {
            0 => mat3_mul_vec(body_rots[lane], colds[lane][i].rest_axis),
            1 => [tax_a[lane], tay_a[lane], taz_a[lane]],
            _ => {
                let ta_s = [tax_a[lane], tay_a[lane], taz_a[lane]];
                let tn2 = dot3(ta_s, ta_s);
                if tn2 > 0.09 {
                    let inv_t = 1.0 / libm::sqrt(tn2);
                    [ta_s[0] * inv_t, ta_s[1] * inv_t, ta_s[2] * inv_t]
                } else if hots[lane][i].parent != 255 && dot3(ed_lanes[lane], ed_lanes[lane]) > 0.5 {
                    ed_lanes[lane]
                } else {
                    mat3_mul_vec(body_rots[lane], colds[lane][i].rest_axis)
                }
            }
        });
        (
            F64x4::new(o[0][0], o[1][0], o[2][0], o[3][0]),
            F64x4::new(o[0][1], o[1][1], o[2][1], o[3][1]),
            F64x4::new(o[0][2], o[1][2], o[2][2], o[3][2]),
        )
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn finish_hydro_and_breach_cold_x4(
        n: usize,
        check_breach: bool,
        mut breach_mask: i32,
        any_hs: [bool; 4],
        c_refs: [&MechanicsCache; 4],
        poss: [&mut [[f64; 3]]; 4],
        vels: [&mut [[f64; 3]]; 4],
        rads: [&mut [f64]; 4],
        ground_zs: [f64; 4],
        sea_zs: [f64; 4],
        px: &mut [F64x4; INLINE_NODES],
        py: &mut [F64x4; INLINE_NODES],
        pz: &mut [F64x4; INLINE_NODES],
        vx: &[F64x4; INLINE_NODES],
        vy: &[F64x4; INLINE_NODES],
        vz: &[F64x4; INLINE_NODES],
    ) -> i32 {
        let mut tmp_pos = [[[0.0f64; 3]; INLINE_NODES]; 4];
        let mut tmp_vel = [[[0.0f64; 3]; INLINE_NODES]; 4];
        let mut tmp_rad = [[0.0f64; INLINE_NODES]; 4];
        for lane in 0..4 {
            if any_hs[lane] && (!check_breach || (breach_mask & (1 << lane)) == 0) {
                for i in 0..n {
                    tmp_pos[lane][i] = [px[i].lane(lane), py[i].lane(lane), pz[i].lane(lane)];
                    tmp_vel[lane][i] = [vx[i].lane(lane), vy[i].lane(lane), vz[i].lane(lane)];
                    tmp_rad[lane][i] = rads[lane][i];
                }
                Self::update_hydro_radii_cold(
                    c_refs[lane],
                    &mut tmp_pos[lane][..n],
                    Some(&mut tmp_vel[lane][..n]),
                    &mut tmp_rad[lane][..n],
                    n,
                    ground_zs[lane],
                );
                if check_breach
                    && (0..n).any(|i| {
                        tmp_pos[lane][i][2].is_finite()
                            && !super::node_fully_submerged(
                                tmp_pos[lane][i][2],
                                tmp_rad[lane][i],
                                sea_zs[lane],
                            )
                    })
                {
                    breach_mask |= 1 << lane;
                }
            }
        }
        if !check_breach || breach_mask == 0 {
            for lane in 0..4 {
                if any_hs[lane] {
                    poss[lane][..n].copy_from_slice(&tmp_pos[lane][..n]);
                    vels[lane][..n].copy_from_slice(&tmp_vel[lane][..n]);
                    rads[lane][..n].copy_from_slice(&tmp_rad[lane][..n]);
                } else {
                    for i in 0..n {
                        poss[lane][i] = [px[i].lane(lane), py[i].lane(lane), pz[i].lane(lane)];
                        vels[lane][i] = [vx[i].lane(lane), vy[i].lane(lane), vz[i].lane(lane)];
                    }
                }
            }
            for i in 0..n {
                px[i] = F64x4::new(poss[0][i][0], poss[1][i][0], poss[2][i][0], poss[3][i][0]);
                py[i] = F64x4::new(poss[0][i][1], poss[1][i][1], poss[2][i][1], poss[3][i][1]);
                pz[i] = F64x4::new(poss[0][i][2], poss[1][i][2], poss[2][i][2], poss[3][i][2]);
            }
        }
        breach_mask
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn finish_breach_cold_x4(
        n: usize,
        breach_mask: i32,
        bx_v: F64x4,
        by_v: F64x4,
        bz_v: F64x4,
        px: &[F64x4; INLINE_NODES],
        py: &[F64x4; INLINE_NODES],
        pz: &[F64x4; INLINE_NODES],
        vx: &[F64x4; INLINE_NODES],
        vy: &[F64x4; INLINE_NODES],
        vz: &[F64x4; INLINE_NODES],
        poss: [&mut [[f64; 3]]; 4],
        vels: [&mut [[f64; 3]]; 4],
        rads: [&mut [f64]; 4],
        c_muts: [&mut MechanicsCache; 4],
        cached_rots: [&mut Option<Box<Mat3>>; 4],
        any_hs: &[bool; 4],
        ground_zs: &[f64; 4],
        inv_mts: &[f64; 4],
        rest_fwds: &[f64; 4],
        lcns: [&mut f64; 4],
        lbs: [&mut f64; 4],
        last_normals: &[f64; 4],
        const_buoys: &[f64; 4],
        ges: [&mut u64; 4],
        scs: [&mut u64; 4],
        nfs: [&mut u64; 4],
        init_ge: &[u64; 4],
        init_sc: &[u64; 4],
        init_nf: &[u64; 4],
    ) -> ([([f64; 3], Option<f64>, f64, f64, f64); 4], i32) {
        let bx_a = bx_v.to_array();
        let by_a = by_v.to_array();
        let bz_a = bz_v.to_array();
        let mut out = [([0.0; 3], None, 0.0, 0.0, 0.0); 4];
        for lane in 0..4 {
            if (breach_mask & (1 << lane)) != 0 {
                *ges[lane] = init_ge[lane];
                *scs[lane] = init_sc[lane];
                *nfs[lane] = init_nf[lane];
            } else {
                for i in 0..n {
                    poss[lane][i] = [px[i].lane(lane), py[i].lane(lane), pz[i].lane(lane)];
                    vels[lane][i] = [vx[i].lane(lane), vy[i].lane(lane), vz[i].lane(lane)];
                }
                if any_hs[lane] {
                    Self::update_hydro_radii_cold(
                        c_muts[lane],
                        poss[lane],
                        Some(vels[lane]),
                        rads[lane],
                        n,
                        ground_zs[lane],
                    );
                }
                *lcns[lane] = last_normals[lane];
                *lbs[lane] = const_buoys[lane];
                out[lane] = Self::finish_post_step_scalar(
                    c_muts[lane],
                    cached_rots[lane],
                    poss[lane],
                    rads[lane],
                    n,
                    inv_mts[lane],
                    bx_a[lane],
                    by_a[lane],
                    bz_a[lane],
                    rest_fwds[lane],
                );
            }
        }
        (out, breach_mask)
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn extract_so3_mixed_cold_x4(
        cov_v: &[[F64x4; 3]; 3],
        cy_a: [f64; 4],
        sy_a: [f64; 4],
        has_3d_z: [bool; 4],
    ) -> [Mat3; 4] {
        let covs = extract_mat_lanes_x4(cov_v);
        std::array::from_fn(|k| {
            if has_3d_z[k] {
                extract_so3_rotation(&covs[k], cy_a[k], sy_a[k])
            } else {
                [[cy_a[k], -sy_a[k], 0.0], [sy_a[k], cy_a[k], 0.0], [0.0, 0.0, 1.0]]
            }
        })
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn finish_pelagic_quad_partial_yaw_cold(
        cov_v: &[[F64x4; 3]; 3],
        sc_arr: [f64; 4],
        ss_arr: [f64; 4],
        r2_arr: [f64; 4],
        p_ok: [bool; 4],
        has_3d_z: [bool; 4],
        c_muts: [&mut MechanicsCache; 4],
        cached_rots: [&mut Option<Box<Mat3>>; 4],
        rest_fwds: [f64; 4],
    ) -> [Option<f64>; 4] {
        let covs = extract_mat_lanes_x4(cov_v);
        let mut out_y = [None; 4];
        for k in 0..4 {
            out_y[k] = if p_ok[k] {
                let inv_r = 1.0 / libm::sqrt(r2_arr[k]);
                let (cy, sy) = (sc_arr[k] * inv_r, ss_arr[k] * inv_r);
                let rot = if has_3d_z[k] {
                    extract_so3_rotation(&covs[k], cy, sy)
                } else {
                    [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
                };
                c_muts[k].last_cy = cy;
                c_muts[k].last_sy = sy;
                c_muts[k].last_rot = rot;
                Self::set_cached_rot_opt(cached_rots[k], rot);
                let y = if has_3d_z[k] {
                    let [cf, sf] = c_muts[k].geom.rest_fwd_cs;
                    let fw = mat3_mul_vec(&rot, [cf, sf, 0.0]);
                    if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                        libm::atan2(fw[1], fw[0]) - rest_fwds[k]
                    } else {
                        libm::atan2(ss_arr[k], sc_arr[k])
                    }
                } else {
                    libm::atan2(ss_arr[k], sc_arr[k])
                };
                c_muts[k].last_yaw = Some(y);
                c_muts[k].yaw_valid = true;
                Some(y)
            } else {
                Self::finish_post_step_so3_tails(
                    c_muts[k],
                    cached_rots[k],
                    &covs[k],
                    has_3d_z[k],
                    sc_arr[k],
                    ss_arr[k],
                    r2_arr[k],
                    rest_fwds[k],
                )
            };
        }
        out_y
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn flush_jacobi_acc_x4(n_cl: usize, pa: &mut PelagicPosBuf) {
        let zero = F64x4::splat(0.0);
        let n_cl = n_cl.min(INLINE_NODES);
        for i in 0..n_cl {
            pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
            pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
            pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
            pa.acc_x[i] = zero;
            pa.acc_y[i] = zero;
            pa.acc_z[i] = zero;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn solve_pelagic_edges_x4<const JACOBI: bool>(
        edge_idxs: &[u8],
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let one = F64x4::splat(1.0);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        let len_comp_v = ctx.len_comp_v;
        let g0 = ctx.g0;
        let ro = ctx.ro;
        for &raw_i in edge_idxs {
            let i = usize::from(raw_i) & 7;
            let pi0 = usize::from(g0.parent_inline[i]) & 7;
            let dx = pa.px[i].vsub(pa.px[pi0]);
            let dy = pa.py[i].vsub(pa.py[pi0]);
            let dz = pa.pz[i].vsub(pa.pz[pi0]);
            let l2 = dot3_x4([dx, dy, dz], [dx, dy, dz]);
            let ejw_v = if JACOBI { ro.edge_jw_v[i] } else { one };
            if l2.vge(tol30).movemask() == 15 {
                let l = l2.vsqrt();
                let (tix, tiy, tiz) = (ro.tx_v[i], ro.ty_v[i], ro.tz_v[i]);
                let (iai, dii) = (ro.inv_a_v[i], ro.d_inv_v[i]);
                let ki = dii.vmul(dot3_x4([tix, tiy, tiz], [dx, dy, dz]));
                let wi_dx = [
                    iai.vmul(dx).vadd(ki.vmul(tix)),
                    iai.vmul(dy).vadd(ki.vmul(tiy)),
                    iai.vmul(dz).vadd(ki.vmul(tiz)),
                ];

                let (tpx, tpy, tpz) = (ro.tx_v[pi0], ro.ty_v[pi0], ro.tz_v[pi0]);
                let (iap, dip) = (ro.inv_a_v[pi0], ro.d_inv_v[pi0]);
                let kp = dip.vmul(dot3_x4([tpx, tpy, tpz], [dx, dy, dz]));
                let wp_dx = [
                    iap.vmul(dx).vadd(kp.vmul(tpx)),
                    iap.vmul(dy).vadd(kp.vmul(tpy)),
                    iap.vmul(dz).vadd(kp.vmul(tpz)),
                ];

                let denom_dx = dot3_x4([dx, dy, dz], wi_dx)
                    .vadd(dot3_x4([dx, dy, dz], wp_dx))
                    .vadd(len_comp_v.vmul(l2));
                if denom_dx.vgt(tol24.vmul(l2)).movemask() == 15 {
                    let inv_d = one.vdiv(denom_dx);
                    let lam = l.vmul(l.vsub(ro.t_len[i])).vmul(inv_d);
                    let s = if JACOBI { ejw_v.vmul(lam) } else { lam };
                    if JACOBI {
                        pa.acc_x[i] = pa.acc_x[i].vsub(s.vmul(wi_dx[0]));
                        pa.acc_y[i] = pa.acc_y[i].vsub(s.vmul(wi_dx[1]));
                        pa.acc_z[i] = pa.acc_z[i].vsub(s.vmul(wi_dx[2]));
                        pa.acc_x[pi0] = pa.acc_x[pi0].vadd(s.vmul(wp_dx[0]));
                        pa.acc_y[pi0] = pa.acc_y[pi0].vadd(s.vmul(wp_dx[1]));
                        pa.acc_z[pi0] = pa.acc_z[pi0].vadd(s.vmul(wp_dx[2]));
                    } else {
                        pa.px[i] = pa.px[i].vsub(s.vmul(wi_dx[0]));
                        pa.py[i] = pa.py[i].vsub(s.vmul(wi_dx[1]));
                        pa.pz[i] = pa.pz[i].vsub(s.vmul(wi_dx[2]));
                        pa.px[pi0] = pa.px[pi0].vadd(s.vmul(wp_dx[0]));
                        pa.py[pi0] = pa.py[pi0].vadd(s.vmul(wp_dx[1]));
                        pa.pz[pi0] = pa.pz[pi0].vadd(s.vmul(wp_dx[2]));
                    }
                    continue;
                }
            }
            Self::run_pelagic_dist_scalar_cold_x4::<JACOBI>(false, i, ctx, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn solve_pelagic_struts_x4<const JACOBI: bool>(
        strut_idxs: &[u8],
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let one = F64x4::splat(1.0);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        let g0 = ctx.g0;
        let ro = ctx.ro;
        for &raw_s_idx in strut_idxs {
            let s_idx = usize::from(raw_s_idx) & 7;
            let [su, sv] = g0.strut_uv_inline[s_idx];
            let (ui, vi) = (usize::from(su) & 7, usize::from(sv) & 7);
            let dx = [
                pa.px[vi].vsub(pa.px[ui]),
                pa.py[vi].vsub(pa.py[ui]),
                pa.pz[vi].vsub(pa.pz[ui]),
            ];
            let l2 = dot3_x4(dx, dx);
            let ok_l2 = l2.vge(tol30);
            if ok_l2.movemask() == 0 {
                continue;
            }
            let jw_v = if JACOBI { ro.strut_jw_v[s_idx] } else { one };
            if ok_l2.movemask() == 15 {
                let l = l2.vsqrt();
                let tv = [ro.tx_v[vi], ro.ty_v[vi], ro.tz_v[vi]];
                let (iav, div) = (ro.inv_a_v[vi], ro.d_inv_v[vi]);
                let kv = div.vmul(dot3_x4(tv, dx));
                let wv_dx = [
                    iav.vmul(dx[0]).vadd(kv.vmul(tv[0])),
                    iav.vmul(dx[1]).vadd(kv.vmul(tv[1])),
                    iav.vmul(dx[2]).vadd(kv.vmul(tv[2])),
                ];
                let tu = [ro.tx_v[ui], ro.ty_v[ui], ro.tz_v[ui]];
                let (iau, diu) = (ro.inv_a_v[ui], ro.d_inv_v[ui]);
                let ku = diu.vmul(dot3_x4(tu, dx));
                let wu_dx = [
                    iau.vmul(dx[0]).vadd(ku.vmul(tu[0])),
                    iau.vmul(dx[1]).vadd(ku.vmul(tu[1])),
                    iau.vmul(dx[2]).vadd(ku.vmul(tu[2])),
                ];
                let denom_dx = dot3_x4(dx, wv_dx)
                    .vadd(dot3_x4(dx, wu_dx))
                    .vadd(ro.strut_comp_v[s_idx].vmul(l2));
                if denom_dx.vgt(tol24.vmul(l2)).movemask() == 15 {
                    let inv_d = one.vdiv(denom_dx);
                    let lam = l.vmul(l.vsub(ro.strut_target_v[s_idx])).vmul(inv_d);
                    let s = if JACOBI { jw_v.vmul(lam) } else { lam };
                    if JACOBI {
                        pa.acc_x[vi] = pa.acc_x[vi].vsub(s.vmul(wv_dx[0]));
                        pa.acc_y[vi] = pa.acc_y[vi].vsub(s.vmul(wv_dx[1]));
                        pa.acc_z[vi] = pa.acc_z[vi].vsub(s.vmul(wv_dx[2]));
                        pa.acc_x[ui] = pa.acc_x[ui].vadd(s.vmul(wu_dx[0]));
                        pa.acc_y[ui] = pa.acc_y[ui].vadd(s.vmul(wu_dx[1]));
                        pa.acc_z[ui] = pa.acc_z[ui].vadd(s.vmul(wu_dx[2]));
                    } else {
                        pa.px[vi] = pa.px[vi].vsub(s.vmul(wv_dx[0]));
                        pa.py[vi] = pa.py[vi].vsub(s.vmul(wv_dx[1]));
                        pa.pz[vi] = pa.pz[vi].vsub(s.vmul(wv_dx[2]));
                        pa.px[ui] = pa.px[ui].vadd(s.vmul(wu_dx[0]));
                        pa.py[ui] = pa.py[ui].vadd(s.vmul(wu_dx[1]));
                        pa.pz[ui] = pa.pz[ui].vadd(s.vmul(wu_dx[2]));
                    }
                    continue;
                }
            }
            Self::run_pelagic_dist_scalar_cold_x4::<JACOBI>(true, s_idx, ctx, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_pelagic_sgs4_x4<const HINGE_MODE: u8>(
        n: usize,
        c0: &MechanicsCache,
        hhs: &[&[HotHinge]; 4],
        body_rots: &[&Mat3; 4],
        hinge_comp: f64,
        len_comp: f64,
        use_planar_motor: bool,
        plane_n_v: &[F64x4; 3],
        neg_plane_n: &[F64x4; 3],
        s: &mut PelagicQuadScratch,
    ) {
        let len_comp_v = F64x4::splat(len_comp);
        let g0 = &*c0.geom;
        let n_gs_e = usize::from(g0.n_gs_e)
            .min(g0.gs_e_inline.len())
            .min(g0.gs_e_rev_inline.len());
        let n_jac_e = usize::from(g0.n_jac_e).min(g0.jac_e_inline.len());
        let n_gs_h = usize::from(g0.n_gs_h)
            .min(g0.gs_h_inline.len())
            .min(g0.gs_h_rev_inline.len());
        let n_jac_h = usize::from(g0.n_jac_h).min(g0.jac_h_inline.len());
        let n_gs_s = usize::from(g0.n_gs_s)
            .min(g0.gs_s_inline.len())
            .min(g0.gs_s_rev_inline.len());
        let n_jac_s = usize::from(g0.n_jac_s).min(g0.jac_s_inline.len());
        let gs_e = &g0.gs_e_inline[..n_gs_e];
        let gs_e_rev = &g0.gs_e_rev_inline[..n_gs_e];
        let jac_e = &g0.jac_e_inline[..n_jac_e];
        let gs_h = &g0.gs_h_inline[..n_gs_h];
        let gs_h_rev = &g0.gs_h_rev_inline[..n_gs_h];
        let jac_h = &g0.jac_h_inline[..n_jac_h];
        let gs_s = &g0.gs_s_inline[..n_gs_s];
        let gs_s_rev = &g0.gs_s_rev_inline[..n_gs_s];
        let jac_s = &g0.jac_s_inline[..n_jac_s];
        let n_cl = n.min(INLINE_NODES);
        let ctx = PelagicSolveCtx {
            n,
            hinge_comp,
            len_comp_v,
            use_planar_motor,
            plane_n_v: *plane_n_v,
            neg_plane_n: *neg_plane_n,
            g0,
            hhs: *hhs,
            body_rots: *body_rots,
            ro: &s.ro,
        };
        let pa = &mut s.pos;
        if n_gs_e > 0 {
            Self::solve_pelagic_edges_x4::<false>(gs_e, &ctx, pa);
        }
        if n_jac_e > 0 {
            Self::solve_pelagic_edges_x4::<true>(jac_e, &ctx, pa);
            Self::flush_jacobi_acc_x4(n_cl, pa);
        }
        if n_gs_h > 0 {
            Self::solve_pelagic_hinges_x4::<HINGE_MODE, false>(gs_h, &ctx, pa);
        }
        if n_jac_h > 0 {
            Self::solve_pelagic_hinges_x4::<HINGE_MODE, true>(jac_h, &ctx, pa);
            Self::flush_jacobi_acc_x4(n_cl, pa);
        }
        if n_gs_s > 0 {
            Self::solve_pelagic_struts_x4::<false>(gs_s, &ctx, pa);
        }
        if n_jac_s > 0 {
            for _rev_pass in 0..2 {
                Self::solve_pelagic_struts_x4::<true>(jac_s, &ctx, pa);
                Self::flush_jacobi_acc_x4(n_cl, pa);
            }
        }
        if n_gs_s > 0 {
            Self::solve_pelagic_struts_x4::<false>(gs_s_rev, &ctx, pa);
        }
        if n_jac_h > 0 {
            Self::solve_pelagic_hinges_x4::<HINGE_MODE, true>(jac_h, &ctx, pa);
            Self::flush_jacobi_acc_x4(n_cl, pa);
        }
        if n_gs_h > 0 {
            Self::solve_pelagic_hinges_x4::<HINGE_MODE, false>(gs_h_rev, &ctx, pa);
        }
        if n_jac_e > 0 {
            Self::solve_pelagic_edges_x4::<true>(jac_e, &ctx, pa);
            Self::flush_jacobi_acc_x4(n_cl, pa);
        }
        if n_gs_e > 0 {
            Self::solve_pelagic_edges_x4::<false>(gs_e_rev, &ctx, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn predict_pelagic_rft_x4<const HAS_WEBS: bool>(
        n: usize,
        hv: F64x4,
        has_grav_mask: F64x4,
        flow_vx: F64x4,
        flow_vy: F64x4,
        flow_vz: F64x4,
        half_rho_par: F64x4,
        half_rho_perp: F64x4,
        s: &mut PelagicQuadScratch,
    ) {
        let n = n.min(INLINE_NODES);
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let h2v = hv.vmul(hv);
        let tol18 = F64x4::splat(1e-18);
        for i in 0..n {
            s.old_px[i] = s.pos.px[i];
            s.old_py[i] = s.pos.py[i];
            s.old_pz[i] = s.pos.pz[i];
            let (tx, ty, tz) = (s.ro.tx_v[i], s.ro.ty_v[i], s.ro.tz_v[i]);
            if HAS_WEBS {
                let (mut vxi, mut vyi, mut vzi) = (s.vx[i], s.vy[i], s.vz[i]);
                let (fx, fy, fz) = (s.fx_v[i].vmul(hv), s.fy_v[i].vmul(hv), s.fz_v[i].vmul(hv));
                let ia = s.ro.inv_a_v[i];
                let di = s.ro.d_inv_v[i];
                let k = di.vmul(dot3_x4([tx, ty, tz], [fx, fy, fz]));
                vxi = vxi.vadd(ia.vmul(fx).vadd(k.vmul(tx)));
                vyi = vyi.vadd(ia.vmul(fy).vadd(k.vmul(ty)));
                vzi = vzi.vadd(ia.vmul(fz).vadd(k.vmul(tz)));
                vzi = vzi.vadd(s.buoy_v[i].vmul(s.inv_dm_v[i]));
                let rx = vxi.vsub(flow_vx);
                let ry = vyi.vsub(flow_vy);
                let rz = vzi.vsub(flow_vz);
                let v_par_s = dot3_x4([rx, ry, rz], [tx, ty, tz]);
                let (vpx, vpy, vpz) = (v_par_s.vmul(tx), v_par_s.vmul(ty), v_par_s.vmul(tz));
                let (ppx, ppy, ppz) = (rx.vsub(vpx), ry.vsub(vpy), rz.vsub(vpz));
                let sp_par = v_par_s.vabs();
                let vp2 = dot3_x4([ppx, ppy, ppz], [ppx, ppy, ppz]);
                let sp_perp = F64x4::vselect(vp2.vgt(zero), vp2.vsqrt(), zero);
                let inv_dm = s.inv_dm_v[i];
                let area = s.web_area_v[i];
                let cp = s.web_cpar_v[i];
                let cq = s.web_cperp_v[i];
                let d_par = one.vadd(cp.vadd(half_rho_par.vmul(area).vmul(sp_par)).vmul(inv_dm));
                let d_perp = one.vadd(cq.vadd(half_rho_perp.vmul(area).vmul(sp_perp)).vmul(inv_dm));
                let inv_pp = one.vdiv(d_par.vmul(d_perp));
                let s_par = d_perp.vmul(inv_pp);
                let s_perp = d_par.vmul(inv_pp);
                let dpx = hv.vmul(flow_vx.vadd(vpx.vmul(s_par)).vadd(ppx.vmul(s_perp)));
                let dpy = hv.vmul(flow_vy.vadd(vpy.vmul(s_par)).vadd(ppy.vmul(s_perp)));
                let dpz = hv.vmul(flow_vz.vadd(vpz.vmul(s_par)).vadd(ppz.vmul(s_perp)));
                s.pos.px[i] = s.pos.px[i].vadd(dpx);
                s.pos.py[i] = s.pos.py[i].vadd(dpy);
                s.pos.pz[i] = s.pos.pz[i].vadd(dpz);
            } else {
                let rx = s.vx[i].vsub(flow_vx);
                let ry = s.vy[i].vsub(flow_vy);
                let rz = s.vz[i].vsub(flow_vz);
                let v_par_s = dot3_x4([rx, ry, rz], [tx, ty, tz]);
                let (vpx, vpy, vpz) = (v_par_s.vmul(tx), v_par_s.vmul(ty), v_par_s.vmul(tz));
                let (ppx, ppy, ppz) = (rx.vsub(vpx), ry.vsub(vpy), rz.vsub(vpz));
                let sp_par = v_par_s.vabs();
                let vp2 = dot3_x4([ppx, ppy, ppz], [ppx, ppy, ppz]);
                let sp_perp = F64x4::vselect(vp2.vgt(zero), vp2.vsqrt(), zero);
                let m_par = s.mi_v[i];
                let m_perp = m_par.vadd(s.base_cyl_v[i]);
                let c_q_par = s.c_q_par_v[i].vmul(sp_par);
                let c_q_perp = s.c_q_perp_v[i].vmul(sp_perp);
                let den_bw = m_par.vadd(hv.vmul(s.c_par_v[i]));
                let den_aw = m_perp.vadd(hv.vmul(s.c_perp_v[i]));
                let inv_b_w = one.vdiv(F64x4::vselect(den_bw.vgt(tol18), den_bw, tol18));
                let inv_a_w = one.vdiv(F64x4::vselect(den_aw.vgt(tol18), den_aw, tol18));
                let d_inv_w = inv_b_w.vsub(inv_a_w);
                let den_qp = m_par.vadd(hv.vmul(c_q_par));
                let den_qn = m_perp.vadd(hv.vmul(c_q_perp));
                let q_par = m_par.vdiv(F64x4::vselect(den_qp.vgt(tol18), den_qp, tol18));
                let q_perp = m_perp.vdiv(F64x4::vselect(den_qn.vgt(tol18), den_qn, tol18));
                let s_par = m_par.vmul(inv_b_w).vmul(q_par);
                let s_perp = m_perp.vmul(inv_a_w).vmul(q_perp);
                let bz = s.buoy_v[i];
                let kz = d_inv_w.vmul(dot3_x4([tx, ty, tz], [zero, zero, bz]));
                let wfx = F64x4::vselect(has_grav_mask, inv_a_w.vmul(zero).vadd(kz.vmul(tx)), zero);
                let wfy = F64x4::vselect(has_grav_mask, inv_a_w.vmul(zero).vadd(kz.vmul(ty)), zero);
                let wfz = F64x4::vselect(has_grav_mask, inv_a_w.vmul(bz).vadd(kz.vmul(tz)), zero);
                let dpx = hv
                    .vmul(flow_vx.vadd(vpx.vmul(s_par)).vadd(ppx.vmul(s_perp)))
                    .vadd(h2v.vmul(wfx));
                let dpy = hv
                    .vmul(flow_vy.vadd(vpy.vmul(s_par)).vadd(ppy.vmul(s_perp)))
                    .vadd(h2v.vmul(wfy));
                let dpz = hv
                    .vmul(flow_vz.vadd(vpz.vmul(s_par)).vadd(ppz.vmul(s_perp)))
                    .vadd(h2v.vmul(wfz));
                s.pos.px[i] = s.pos.px[i].vadd(dpx);
                s.pos.py[i] = s.pos.py[i].vadd(dpy);
                s.pos.pz[i] = s.pos.pz[i].vadd(dpz);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn init_pelagic_quad_nodes_x4<const HAS_WEBS: bool>(
        n: usize,
        pos: [&[[f64; 3]]; 4],
        vel: [&[[f64; 3]]; 4],
        rad: [&[f64]; 4],
        caches: [&MechanicsCache; 4],
        cpg_scs: [&[f64; 8]; 4],
        any_hydros: [bool; 4],
        rhos: [f64; 4],
        envs: [&StepEnv; 4],
        use_air: bool,
        s: &mut PelagicQuadScratch,
    ) -> ([f64; 4], F64x4, F64x4, F64x4) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let [pos0, pos1, pos2, pos3] = pos;
        let [vel0, vel1, vel2, vel3] = vel;
        let [rad0, rad1, rad2, rad3] = rad;
        let [cm0, cm1, cm2, cm3] = caches;
        let [cpg_sc0, cpg_sc1, cpg_sc2, cpg_sc3] = cpg_scs;
        let [any_hydro0, any_hydro1, any_hydro2, any_hydro3] = any_hydros;
        let [rho0, rho1, rho2, rho3] = rhos;
        let [env0, env1, env2, env3] = envs;
        let mut const_buoy0 = 0.0;
        let mut const_buoy1 = 0.0;
        let mut const_buoy2 = 0.0;
        let mut const_buoy3 = 0.0;
        let (mut bx_v, mut by_v, mut bz_v) = (zero, zero, zero);
        let same_nodes = std::sync::Arc::ptr_eq(&cm0.nodes, &cm1.nodes)
            && std::sync::Arc::ptr_eq(&cm0.nodes, &cm2.nodes)
            && std::sync::Arc::ptr_eq(&cm0.nodes, &cm3.nodes);
        let same_hydro = !any_hydro0 && !any_hydro1 && !any_hydro2 && !any_hydro3;
        let hot0 = cm0.hot_nodes_slice();
        let cold0 = cm0.cold_nodes_slice();
        let hot1 = cm1.hot_nodes_slice();
        let cold1 = cm1.cold_nodes_slice();
        let hot2 = cm2.hot_nodes_slice();
        let cold2 = cm2.cold_nodes_slice();
        let hot3 = cm3.hot_nodes_slice();
        let cold3 = cm3.cold_nodes_slice();
        assert!(
            hot0.len() >= n && cold0.len() >= n
                && hot1.len() >= n && cold1.len() >= n
                && hot2.len() >= n && cold2.len() >= n
                && hot3.len() >= n && cold3.len() >= n
        );
        let g0_ok = env0.gravity_ms2.is_finite() && env0.gravity_ms2 > 0.0;
        let g1_ok = env1.gravity_ms2.is_finite() && env1.gravity_ms2 > 0.0;
        let g2_ok = env2.gravity_ms2.is_finite() && env2.gravity_ms2 > 0.0;
        let g3_ok = env3.gravity_ms2.is_finite() && env3.gravity_ms2 > 0.0;
        let g0_eff = if g0_ok { env0.gravity_ms2 } else { 0.0 };
        let g1_eff = if g1_ok { env1.gravity_ms2 } else { 0.0 };
        let g2_eff = if g2_ok { env2.gravity_ms2 } else { 0.0 };
        let g3_eff = if g3_ok { env3.gravity_ms2 } else { 0.0 };
        for i in 0..n {
            s.ro.edge_jw_v[i] = one;
            s.ro.tx_v[i] = zero;
            s.ro.ty_v[i] = zero;
            s.ro.tz_v[i] = one;
            let (hn0, cn0) = (&hot0[i], &cold0[i]);
            let (p0, p1, p2, p3) = (pos0[i], pos1[i], pos2[i], pos3[i]);
            let (v0, v1, v2, v3) = (vel0[i], vel1[i], vel2[i], vel3[i]);
            let px_i = F64x4::new(p0[0], p1[0], p2[0], p3[0]);
            let py_i = F64x4::new(p0[1], p1[1], p2[1], p3[1]);
            let pz_i = F64x4::new(p0[2], p1[2], p2[2], p3[2]);
            s.pos.px[i] = px_i;
            s.pos.py[i] = py_i;
            s.pos.pz[i] = pz_i;
            s.vx[i] = F64x4::new(v0[0], v1[0], v2[0], v3[0]);
            s.vy[i] = F64x4::new(v0[1], v1[1], v2[1], v3[1]);
            s.vz[i] = F64x4::new(v0[2], v1[2], v2[2], v3[2]);

            if same_nodes {
                let mi = F64x4::splat(hn0.mi);
                s.mi_v[i] = mi;
                bx_v = bx_v.vadd(mi.vmul(px_i));
                by_v = by_v.vadd(mi.vmul(py_i));
                bz_v = bz_v.vadd(mi.vmul(pz_i));
                s.ro.t_len[i] = if same_hydro || !hn0.is_hydro {
                    F64x4::splat(cn0.rest_len)
                } else {
                    let slot = usize::from(hn0.cpg_slot & 7);
                    let f = |sc: &[f64; 8]| cn0.rest_len * (1.0 + cn0.level_sign * 0.12 * sc[slot].clamp(-1.0, 1.0));
                    F64x4::new(
                        if any_hydro0 { f(cpg_sc0) } else { cn0.rest_len },
                        if any_hydro1 { f(cpg_sc1) } else { cn0.rest_len },
                        if any_hydro2 { f(cpg_sc2) } else { cn0.rest_len },
                        if any_hydro3 { f(cpg_sc3) } else { cn0.rest_len },
                    )
                };
                s.ro.inv_a_v[i] = F64x4::splat(hn0.inv_a);
                s.ro.d_inv_v[i] = F64x4::splat(hn0.d_inv);
                if HAS_WEBS {
                    s.inv_dm_v[i] = F64x4::splat(cn0.inv_dm);
                    s.web_area_v[i] = F64x4::splat(cn0.area);
                    s.web_cpar_v[i] = F64x4::splat(cn0.c_par);
                    s.web_cperp_v[i] = F64x4::splat(cn0.c_perp);
                    s.base_inv_a_v[i] = s.ro.inv_a_v[i];
                    s.base_d_inv_v[i] = s.ro.d_inv_v[i];
                    s.base_inv_dm_v[i] = s.inv_dm_v[i];
                    s.base_cyl_v[i] = F64x4::splat(cn0.cyl_added);
                } else {
                    let hra0 = 0.5 * rho0 * cn0.area;
                    let hra1 = 0.5 * rho1 * cn0.area;
                    let hra2 = 0.5 * rho2 * cn0.area;
                    let hra3 = 0.5 * rho3 * cn0.area;
                    s.c_par_v[i] = F64x4::splat(cn0.c_par);
                    s.c_q_par_v[i] = F64x4::new(hra0 * CD_PAR, hra1 * CD_PAR, hra2 * CD_PAR, hra3 * CD_PAR);
                    s.c_perp_v[i] = F64x4::splat(cn0.c_perp);
                    s.c_q_perp_v[i] = F64x4::new(hra0 * CD_PERP, hra1 * CD_PERP, hra2 * CD_PERP, hra3 * CD_PERP);
                    s.base_cyl_v[i] = F64x4::splat(cn0.cyl_added);
                }
                let fb0 = rho0 * cn0.vol_m3 * g0_eff;
                let fb1 = rho1 * cn0.vol_m3 * g1_eff;
                let fb2 = rho2 * cn0.vol_m3 * g2_eff;
                let fb3 = rho3 * cn0.vol_m3 * g3_eff;
                const_buoy0 += fb0;
                const_buoy1 += fb1;
                const_buoy2 += fb2;
                const_buoy3 += fb3;
                let ng0 = fb0 - hn0.mi * g0_eff;
                let ng1 = fb1 - hn0.mi * g1_eff;
                let ng2 = fb2 - hn0.mi * g2_eff;
                let ng3 = fb3 - hn0.mi * g3_eff;
                s.buoy_v[i] = F64x4::new(ng0, ng1, ng2, ng3);
                if same_hydro || !hn0.is_hydro {
                    let r0_i = cn0.r0;
                    let r_v = F64x4::splat(r0_i);
                    s.r_cur_v[i] = r_v;
                    s.z_floor_v[i] = F64x4::new(
                        if env0.ground_z_m.is_finite() { env0.ground_z_m + r0_i } else { f64::NEG_INFINITY },
                        if env1.ground_z_m.is_finite() { env1.ground_z_m + r0_i } else { f64::NEG_INFINITY },
                        if env2.ground_z_m.is_finite() { env2.ground_z_m + r0_i } else { f64::NEG_INFINITY },
                        if env3.ground_z_m.is_finite() { env3.ground_z_m + r0_i } else { f64::NEG_INFINITY },
                    );
                    s.z_ceil_v[i] = if use_air {
                        F64x4::splat(f64::INFINITY)
                    } else {
                        F64x4::new(
                            if env0.sea_level_m.is_finite() { env0.sea_level_m - r0_i } else { f64::INFINITY },
                            if env1.sea_level_m.is_finite() { env1.sea_level_m - r0_i } else { f64::INFINITY },
                            if env2.sea_level_m.is_finite() { env2.sea_level_m - r0_i } else { f64::INFINITY },
                            if env3.sea_level_m.is_finite() { env3.sea_level_m - r0_i } else { f64::INFINITY },
                        )
                    };
                } else {
                    let r0_i = if any_hydro0 { rad0[i] } else { cn0.r0 };
                    let r1_i = if any_hydro1 { rad1[i] } else { cn0.r0 };
                    let r2_i = if any_hydro2 { rad2[i] } else { cn0.r0 };
                    let r3_i = if any_hydro3 { rad3[i] } else { cn0.r0 };
                    s.r_cur_v[i] = F64x4::new(r0_i, r1_i, r2_i, r3_i);
                    s.z_floor_v[i] = F64x4::new(
                        if env0.ground_z_m.is_finite() { env0.ground_z_m + r0_i } else { f64::NEG_INFINITY },
                        if env1.ground_z_m.is_finite() { env1.ground_z_m + r1_i } else { f64::NEG_INFINITY },
                        if env2.ground_z_m.is_finite() { env2.ground_z_m + r2_i } else { f64::NEG_INFINITY },
                        if env3.ground_z_m.is_finite() { env3.ground_z_m + r3_i } else { f64::NEG_INFINITY },
                    );
                    s.z_ceil_v[i] = if use_air {
                        F64x4::splat(f64::INFINITY)
                    } else {
                        F64x4::new(
                            if env0.sea_level_m.is_finite() { env0.sea_level_m - r0_i } else { f64::INFINITY },
                            if env1.sea_level_m.is_finite() { env1.sea_level_m - r1_i } else { f64::INFINITY },
                            if env2.sea_level_m.is_finite() { env2.sea_level_m - r2_i } else { f64::INFINITY },
                            if env3.sea_level_m.is_finite() { env3.sea_level_m - r3_i } else { f64::INFINITY },
                        )
                    };
                }
            } else {
                let (hn1, cn1) = (&hot1[i], &cold1[i]);
                let (hn2, cn2) = (&hot2[i], &cold2[i]);
                let (hn3, cn3) = (&hot3[i], &cold3[i]);
                let mi = F64x4::new(hn0.mi, hn1.mi, hn2.mi, hn3.mi);
                s.mi_v[i] = mi;
                bx_v = bx_v.vadd(mi.vmul(px_i));
                by_v = by_v.vadd(mi.vmul(py_i));
                bz_v = bz_v.vadd(mi.vmul(pz_i));

                let node_tlen = |any_h: bool, hn: &HotNode, cn: &ColdNode, sc: &[f64; 8]| {
                    if any_h && hn.is_hydro {
                        cn.rest_len * (1.0 + cn.level_sign * 0.12 * sc[usize::from(hn.cpg_slot & 7)].clamp(-1.0, 1.0))
                    } else {
                        cn.rest_len
                    }
                };
                let len0 = node_tlen(any_hydro0, hn0, cn0, cpg_sc0);
                let len1 = node_tlen(any_hydro1, hn1, cn1, cpg_sc1);
                let len2 = node_tlen(any_hydro2, hn2, cn2, cpg_sc2);
                let len3 = node_tlen(any_hydro3, hn3, cn3, cpg_sc3);
                s.ro.t_len[i] = F64x4::new(len0, len1, len2, len3);
                s.ro.inv_a_v[i] = F64x4::new(hn0.inv_a, hn1.inv_a, hn2.inv_a, hn3.inv_a);
                s.ro.d_inv_v[i] = F64x4::new(hn0.d_inv, hn1.d_inv, hn2.d_inv, hn3.d_inv);
                if HAS_WEBS {
                    s.inv_dm_v[i] = F64x4::new(cn0.inv_dm, cn1.inv_dm, cn2.inv_dm, cn3.inv_dm);
                    s.web_area_v[i] = F64x4::new(cn0.area, cn1.area, cn2.area, cn3.area);
                    s.web_cpar_v[i] = F64x4::new(cn0.c_par, cn1.c_par, cn2.c_par, cn3.c_par);
                    s.web_cperp_v[i] = F64x4::new(cn0.c_perp, cn1.c_perp, cn2.c_perp, cn3.c_perp);
                    s.base_inv_a_v[i] = s.ro.inv_a_v[i];
                    s.base_d_inv_v[i] = s.ro.d_inv_v[i];
                    s.base_inv_dm_v[i] = s.inv_dm_v[i];
                    s.base_cyl_v[i] = F64x4::new(cn0.cyl_added, cn1.cyl_added, cn2.cyl_added, cn3.cyl_added);
                } else {
                    let hra0 = 0.5 * rho0 * cn0.area;
                    let hra1 = 0.5 * rho1 * cn1.area;
                    let hra2 = 0.5 * rho2 * cn2.area;
                    let hra3 = 0.5 * rho3 * cn3.area;
                    s.c_par_v[i] = F64x4::new(cn0.c_par, cn1.c_par, cn2.c_par, cn3.c_par);
                    s.c_q_par_v[i] = F64x4::new(hra0 * CD_PAR, hra1 * CD_PAR, hra2 * CD_PAR, hra3 * CD_PAR);
                    s.c_perp_v[i] = F64x4::new(cn0.c_perp, cn1.c_perp, cn2.c_perp, cn3.c_perp);
                    s.c_q_perp_v[i] = F64x4::new(hra0 * CD_PERP, hra1 * CD_PERP, hra2 * CD_PERP, hra3 * CD_PERP);
                    s.base_cyl_v[i] = F64x4::new(cn0.cyl_added, cn1.cyl_added, cn2.cyl_added, cn3.cyl_added);
                }
                let fb0 = rho0 * cn0.vol_m3 * g0_eff;
                let fb1 = rho1 * cn1.vol_m3 * g1_eff;
                let fb2 = rho2 * cn2.vol_m3 * g2_eff;
                let fb3 = rho3 * cn3.vol_m3 * g3_eff;
                const_buoy0 += fb0;
                const_buoy1 += fb1;
                const_buoy2 += fb2;
                const_buoy3 += fb3;
                let ng0 = fb0 - hn0.mi * g0_eff;
                let ng1 = fb1 - hn1.mi * g1_eff;
                let ng2 = fb2 - hn2.mi * g2_eff;
                let ng3 = fb3 - hn3.mi * g3_eff;
                s.buoy_v[i] = F64x4::new(ng0, ng1, ng2, ng3);
                let r0_i = if any_hydro0 && hn0.is_hydro { rad0[i] } else { cn0.r0 };
                let r1_i = if any_hydro1 && hn1.is_hydro { rad1[i] } else { cn1.r0 };
                let r2_i = if any_hydro2 && hn2.is_hydro { rad2[i] } else { cn2.r0 };
                let r3_i = if any_hydro3 && hn3.is_hydro { rad3[i] } else { cn3.r0 };
                s.r_cur_v[i] = F64x4::new(r0_i, r1_i, r2_i, r3_i);
                s.z_floor_v[i] = F64x4::new(
                    if env0.ground_z_m.is_finite() { env0.ground_z_m + r0_i } else { f64::NEG_INFINITY },
                    if env1.ground_z_m.is_finite() { env1.ground_z_m + r1_i } else { f64::NEG_INFINITY },
                    if env2.ground_z_m.is_finite() { env2.ground_z_m + r2_i } else { f64::NEG_INFINITY },
                    if env3.ground_z_m.is_finite() { env3.ground_z_m + r3_i } else { f64::NEG_INFINITY },
                );
                s.z_ceil_v[i] = if use_air {
                    F64x4::splat(f64::INFINITY)
                } else {
                    F64x4::new(
                        if env0.sea_level_m.is_finite() { env0.sea_level_m - r0_i } else { f64::INFINITY },
                        if env1.sea_level_m.is_finite() { env1.sea_level_m - r1_i } else { f64::INFINITY },
                        if env2.sea_level_m.is_finite() { env2.sea_level_m - r2_i } else { f64::INFINITY },
                        if env3.sea_level_m.is_finite() { env3.sea_level_m - r3_i } else { f64::INFINITY },
                    )
                };
            }
        }
        let n_jac_e_init = usize::from(cm0.geom.n_jac_e).min(cm0.geom.jac_e_inline.len());
        if n_jac_e_init > 0 {
            for &raw_i in &cm0.geom.jac_e_inline[..n_jac_e_init] {
                let i = usize::from(raw_i) & 7;
                s.ro.edge_jw_v[i] = if same_nodes {
                    F64x4::splat(hot0[i].edge_jacobi_w)
                } else {
                    F64x4::new(
                        hot0[i].edge_jacobi_w,
                        hot1[i].edge_jacobi_w,
                        hot2[i].edge_jacobi_w,
                        hot3[i].edge_jacobi_w,
                    )
                };
            }
        }
        ([const_buoy0, const_buoy1, const_buoy2, const_buoy3], bx_v, by_v, bz_v)
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_pelagic_substep_floor_and_vel_x4(
        n: usize,
        inv_hv: F64x4,
        inv_h2v: F64x4,
        inv_h: f64,
        d2_cap: F64x4,
        sea_v: F64x4,
        sea_fin_v: F64x4,
        mu_v: F64x4,
        mu_pos_v: F64x4,
        check_breach: bool,
        use_air: bool,
        has_friction: bool,
        inv_mts: [f64; 4],
        envs_sea: [f64; 4],
        hots: [&[HotNode]; 4],
        ges: [&mut u64; 4],
        scs: [&mut u64; 4],
        nfs: [&mut u64; 4],
        last_normals: &mut [f64; 4],
        breach_mask: &mut i32,
        s: &mut PelagicQuadScratch,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let tol15 = F64x4::splat(1e-15);
        let mut trip_mask = 0i32;
        for i in 0..n {
            let mut pz_i = s.pos.pz[i];
            let zf = s.z_floor_v[i];
            let zc = s.z_ceil_v[i];
            let mut pz_fin = pz_i.vis_finite();
            let mut old_fin = s.old_pz[i].vis_finite();
            let old_below = old_fin.vand(s.old_pz[i].vlt(zf));
            let below_v = pz_fin.vand(pz_i.vlt(zf).vor(old_below));
            let below = below_v.movemask();
            if below != 0 {
                let pen =
                    F64x4::vselect(old_below, s.old_pz[i].vsub(pz_i).vmax(zero), zf.vsub(pz_i));
                let pen_pos_v = below_v.vand(pen.vgt(zero));
                let pen_pos = pen_pos_v.movemask();
                if pen_pos != 0 {
                    let fn_arr = s.mi_v[i].vmul(pen.vmul(inv_h2v)).to_array();
                    for lane in 0..4 {
                        if (pen_pos & (1 << lane)) != 0 {
                            last_normals[lane] += fn_arr[lane];
                        }
                    }
                }
                let up_dz = F64x4::vselect(old_below, pz_i.vsub(s.old_pz[i]).vmax(zero), zero);
                pz_i = F64x4::vselect(below_v, zf.vadd(up_dz), pz_i);
                s.old_pz[i] = F64x4::vselect(below_v.vand(old_below), zf, s.old_pz[i]);
                if has_friction && pen_pos != 0 {
                    let dx_f = s.pos.px[i].vsub(s.old_px[i]);
                    let dy_f = s.pos.py[i].vsub(s.old_py[i]);
                    let slip = dx_f.vmul(dx_f).vadd(dy_f.vmul(dy_f)).vsqrt();
                    let fric_v = pen_pos_v.vand(mu_pos_v).vand(slip.vgt(tol15));
                    if fric_v.movemask() != 0 {
                        let max_corr = mu_v.vmul(pen);
                        let corr = slip.vmin(max_corr).vdiv(F64x4::vselect(fric_v, slip, one));
                        s.pos.px[i] = F64x4::vselect(fric_v, s.pos.px[i].vsub(dx_f.vmul(corr)), s.pos.px[i]);
                        s.pos.py[i] = F64x4::vselect(fric_v, s.pos.py[i].vsub(dy_f.vmul(corr)), s.pos.py[i]);
                    }
                }
                pz_fin = pz_i.vis_finite();
                old_fin = s.old_pz[i].vis_finite();
            }
            if check_breach {
                let old_above = old_fin.vand(s.old_pz[i].vgt(zc));
                let sea_breach = sea_fin_v.vand(
                    sea_v
                        .vsub(pz_i)
                        .vlt(s.r_cur_v[i])
                        .vor(pz_i.vadd(s.r_cur_v[i]).vgt(sea_v)),
                );
                let above_v = pz_fin.vand(pz_i.vgt(zc).vor(sea_breach).vor(old_above));
                let m_above = above_v.movemask();
                if m_above != 0 {
                    *breach_mask |= m_above & 15;
                }
            } else if !use_air {
                let old_above = old_fin.vand(s.old_pz[i].vgt(zc));
                let above_v = pz_fin.vand(pz_i.vgt(zc).vor(old_above));
                let m_above = above_v.movemask();
                if m_above != 0 {
                    let down_dz =
                        F64x4::vselect(old_above, s.old_pz[i].vsub(pz_i).vmax(zero), zero);
                    let mut pz_c = zc.vsub(down_dz);
                    pz_c = F64x4::vselect(pz_c.vlt(zf), zf, pz_c);
                    pz_i = F64x4::vselect(above_v, pz_c, pz_i);
                    s.old_pz[i] = F64x4::vselect(above_v.vand(old_above), zc, s.old_pz[i]);
                }
            }
            s.pos.pz[i] = pz_i;
            let dx = s.pos.px[i].vsub(s.old_px[i]);
            let dy = s.pos.py[i].vsub(s.old_py[i]);
            let dz = pz_i.vsub(s.old_pz[i]);
            let d2 = dot3_x4([dx, dy, dz], [dx, dy, dz]);
            trip_mask |= (!d2.vle(d2_cap).movemask()) & 15;
            s.vx[i] = dx.vmul(inv_hv);
            s.vy[i] = dy.vmul(inv_hv);
            s.vz[i] = dz.vmul(inv_hv);
        }
        if trip_mask != 0 {
            let [ge0, ge1, ge2, ge3] = ges;
            let [sc0, sc1, sc2, sc3] = scs;
            let [nf0, nf1, nf2, nf3] = nfs;
            let ges_a = [ge0, ge1, ge2, ge3];
            let scs_a = [sc0, sc1, sc2, sc3];
            let nfs_a = [nf0, nf1, nf2, nf3];
            for lane in 0..4 {
                if (trip_mask & (1 << lane)) != 0
                    && Self::clamp_pelagic_quad_lane_cold(
                        lane,
                        n,
                        ges_a[lane],
                        scs_a[lane],
                        nfs_a[lane],
                        hots[lane],
                        inv_mts[lane],
                        inv_h,
                        check_breach,
                        envs_sea[lane],
                        &s.r_cur_v,
                        &s.z_floor_v,
                        &s.z_ceil_v,
                        &s.old_px,
                        &s.old_py,
                        &s.old_pz,
                        &mut s.pos.px,
                        &mut s.pos.py,
                        &mut s.pos.pz,
                        &mut s.vx,
                        &mut s.vy,
                        &mut s.vz,
                    )
                {
                    *breach_mask |= 1 << lane;
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn step_3d_pelagic_quad_impl_avx2_checked<
        const ECAP: usize,
        const WCAP: usize,
        const NCAP: usize,
        const HAS_WEBS: bool,
        const HINGE_MODE: u8,
    >(
        m0: &mut Self,
        m1: &mut Self,
        m2: &mut Self,
        m3: &mut Self,
        n: usize,
        cpg_sc0: &[f64; 8],
        cpg_sc1: &[f64; 8],
        cpg_sc2: &[f64; 8],
        cpg_sc3: &[f64; 8],
        turn0: f64,
        turn1: f64,
        turn2: f64,
        turn3: f64,
        env0: &StepEnv,
        env1: &StepEnv,
        env2: &StepEnv,
        env3: &StepEnv,
        use_air: bool,
        abort_on_breach: bool,
        s: &mut PelagicQuadScratch,
    ) -> ([([f64; 3], Option<f64>, f64, f64, f64); 4], i32) {
        let Self {
            pos: pos_vec0,
            velocity: vel_vec0,
            radii: rad0,
            cache: cache0,
            cached_rot: cached_rot0,
            substep_guard_entries: ge0,
            substep_clamp_count: sc0,
            substep_nonfinite_recoveries: nf0,
            last_contact_normal_n: lcn0,
            last_buoyancy_n: lb0,
            ..
        } = m0;
        let Self {
            pos: pos_vec1,
            velocity: vel_vec1,
            radii: rad1,
            cache: cache1,
            cached_rot: cached_rot1,
            substep_guard_entries: ge1,
            substep_clamp_count: sc1,
            substep_nonfinite_recoveries: nf1,
            last_contact_normal_n: lcn1,
            last_buoyancy_n: lb1,
            ..
        } = m1;
        let Self {
            pos: pos_vec2,
            velocity: vel_vec2,
            radii: rad2,
            cache: cache2,
            cached_rot: cached_rot2,
            substep_guard_entries: ge2,
            substep_clamp_count: sc2,
            substep_nonfinite_recoveries: nf2,
            last_contact_normal_n: lcn2,
            last_buoyancy_n: lb2,
            ..
        } = m2;
        let Self {
            pos: pos_vec3,
            velocity: vel_vec3,
            radii: rad3,
            cache: cache3,
            cached_rot: cached_rot3,
            substep_guard_entries: ge3,
            substep_clamp_count: sc3,
            substep_nonfinite_recoveries: nf3,
            last_contact_normal_n: lcn3,
            last_buoyancy_n: lb3,
            ..
        } = m3;
        assert!(
            n <= INLINE_NODES
                && pos_vec0.len() >= n && pos_vec1.len() >= n
                && pos_vec2.len() >= n && pos_vec3.len() >= n
                && vel_vec0.len() >= n && vel_vec1.len() >= n
                && vel_vec2.len() >= n && vel_vec3.len() >= n
                && rad0.len() >= n && rad1.len() >= n
                && rad2.len() >= n && rad3.len() >= n
        );
        let n = n.min(INLINE_NODES);
        let pos0 = &mut pos_vec0[..n];
        let pos1 = &mut pos_vec1[..n];
        let pos2 = &mut pos_vec2[..n];
        let pos3 = &mut pos_vec3[..n];
        let vel0 = &mut vel_vec0[..n];
        let vel1 = &mut vel_vec1[..n];
        let vel2 = &mut vel_vec2[..n];
        let vel3 = &mut vel_vec3[..n];
        let rad0 = &mut rad0[..n];
        let rad1 = &mut rad1[..n];
        let rad2 = &mut rad2[..n];
        let rad3 = &mut rad3[..n];

        let h = DT / N_SUB as f64;
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let len_comp = 1e-7 * inv_h2;
        let hinge_comp = HINGE_COMPLIANCE * inv_h2;
        let strut_comp = 5e-6 * inv_h2;
        let (rho0, mu0, flow0) = if use_air {
            (env0.air.rho, env0.air.mu, env0.wind)
        } else {
            (env0.water.rho, env0.water.mu, env0.current)
        };
        let (rho1, mu1, flow1) = if use_air {
            (env1.air.rho, env1.air.mu, env1.wind)
        } else {
            (env1.water.rho, env1.water.mu, env1.current)
        };
        let (rho2, mu2, flow2) = if use_air {
            (env2.air.rho, env2.air.mu, env2.wind)
        } else {
            (env2.water.rho, env2.water.mu, env2.current)
        };
        let (rho3, mu3, flow3) = if use_air {
            (env3.air.rho, env3.air.mu, env3.wind)
        } else {
            (env3.water.rho, env3.water.mu, env3.current)
        };
        let fkey0 = (rho0.to_bits(), mu0.to_bits());
        let fkey1 = (rho1.to_bits(), mu1.to_bits());
        let fkey2 = (rho2.to_bits(), mu2.to_bits());
        let fkey3 = (rho3.to_bits(), mu3.to_bits());

        let c_mut0 = cache0.as_deref_mut().unwrap();
        let c_mut1 = cache1.as_deref_mut().unwrap();
        let c_mut2 = cache2.as_deref_mut().unwrap();
        let c_mut3 = cache3.as_deref_mut().unwrap();
        let any_hydro0 = c_mut0.geom.any_hydro;
        let any_hydro1 = c_mut1.geom.any_hydro;
        let any_hydro2 = c_mut2.geom.any_hydro;
        let any_hydro3 = c_mut3.geom.any_hydro;
        if c_mut0.nodes.fluid_key != fkey0 || any_hydro0 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut0, rad0, n, fkey0, rho0, mu0, h);
        }
        if c_mut1.nodes.fluid_key != fkey1 || any_hydro1 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut1, rad1, n, fkey1, rho1, mu1, h);
        }
        if c_mut2.nodes.fluid_key != fkey2 || any_hydro2 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut2, rad2, n, fkey2, rho2, mu2, h);
        }
        if c_mut3.nodes.fluid_key != fkey3 || any_hydro3 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut3, rad3, n, fkey3, rho3, mu3, h);
        }

        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let rest_3d = HINGE_MODE == 1;
        debug_assert_eq!(rest_3d, c_mut0.geom.has_3d_rest);
        let use_planar_motor = !rest_3d;

        let body_rot0 = c_mut0.last_rot;
        let body_rot1 = c_mut1.last_rot;
        let body_rot2 = c_mut2.last_rot;
        let body_rot3 = c_mut3.last_rot;
        let body_rots = [&body_rot0, &body_rot1, &body_rot2, &body_rot3];
        let e1_v = [
            F64x4::new(body_rot0[0][0], body_rot1[0][0], body_rot2[0][0], body_rot3[0][0]),
            F64x4::new(body_rot0[1][0], body_rot1[1][0], body_rot2[1][0], body_rot3[1][0]),
            F64x4::new(body_rot0[2][0], body_rot1[2][0], body_rot2[2][0], body_rot3[2][0]),
        ];
        let e2_v = [
            F64x4::new(body_rot0[0][1], body_rot1[0][1], body_rot2[0][1], body_rot3[0][1]),
            F64x4::new(body_rot0[1][1], body_rot1[1][1], body_rot2[1][1], body_rot3[1][1]),
            F64x4::new(body_rot0[2][1], body_rot1[2][1], body_rot2[2][1], body_rot3[2][1]),
        ];
        let n0_v = [
            F64x4::new(body_rot0[0][2], body_rot1[0][2], body_rot2[0][2], body_rot3[0][2]),
            F64x4::new(body_rot0[1][2], body_rot1[1][2], body_rot2[1][2], body_rot3[1][2]),
            F64x4::new(body_rot0[2][2], body_rot1[2][2], body_rot2[2][2], body_rot3[2][2]),
        ];
        let inv_mts = [
            c_mut0.inv_total_mass,
            c_mut1.inv_total_mass,
            c_mut2.inv_total_mass,
            c_mut3.inv_total_mass,
        ];
        let rest_fwds = [c_mut0.geom.rest_fwd, c_mut1.geom.rest_fwd, c_mut2.geom.rest_fwd, c_mut3.geom.rest_fwd];

        // Fused 4-wide AVX2 `update_hinges_cpg` + constraint packing (eliminates 4 scalar passes).
        let n_h = Self::pack_hinges_cpg_x4::<HINGE_MODE>(
            [&mut *c_mut0, &mut *c_mut1, &mut *c_mut2, &mut *c_mut3],
            cpg_sc0,
            cpg_sc1,
            cpg_sc2,
            cpg_sc3,
            turn0,
            turn1,
            turn2,
            turn3,
            &e1_v,
            &e2_v,
            &n0_v,
            hinge_comp,
            &mut s.ro.hg_abc,
            &mut s.ro.hg_nax_v,
            &mut s.ro.hg_nay_v,
            &mut s.ro.hg_naz_v,
            &mut s.ro.hg_target_v,
            &mut s.ro.hg_comp_v,
            &mut s.ro.hg_jw_v,
            &mut s.ro.hg_flip_v,
        )
        .min(MAX_PAIR_HINGES);

        let hv = F64x4::splat(h);
        let inv_hv = F64x4::splat(inv_h);
        let inv_h2v = F64x4::splat(inv_h2);
        let inv_mt_v = F64x4::new(inv_mts[0], inv_mts[1], inv_mts[2], inv_mts[3]);
        let flow_vx = F64x4::new(flow0[0], flow1[0], flow2[0], flow3[0]);
        let flow_vy = F64x4::new(flow0[1], flow1[1], flow2[1], flow3[1]);
        let flow_vz = F64x4::new(flow0[2], flow1[2], flow2[2], flow3[2]);
        let half_rho_par = F64x4::new(
            0.5 * rho0 * CD_PAR,
            0.5 * rho1 * CD_PAR,
            0.5 * rho2 * CD_PAR,
            0.5 * rho3 * CD_PAR,
        );
        let half_rho_perp = F64x4::new(
            0.5 * rho0 * CD_PERP,
            0.5 * rho1 * CD_PERP,
            0.5 * rho2 * CD_PERP,
            0.5 * rho3 * CD_PERP,
        );
        let rho_v = F64x4::new(rho0, rho1, rho2, rho3);

        let check_breach = abort_on_breach && !use_air;
        let init_ge = [*ge0, *ge1, *ge2, *ge3];
        let init_sc = [*sc0, *sc1, *sc2, *sc3];
        let init_nf = [*nf0, *nf1, *nf2, *nf3];
        let sea_v = F64x4::new(
            env0.sea_level_m,
            env1.sea_level_m,
            env2.sea_level_m,
            env3.sea_level_m,
        );
        let sea_fin_v = if check_breach {
            sea_v.vis_finite()
        } else {
            zero
        };
        let mut breach_mask = 0i32;

        let ([const_buoy0, const_buoy1, const_buoy2, const_buoy3], bx_v, by_v, bz_v) =
            Self::init_pelagic_quad_nodes_x4::<HAS_WEBS>(
                n,
                [pos0, pos1, pos2, pos3],
                [vel0, vel1, vel2, vel3],
                [rad0, rad1, rad2, rad3],
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                [cpg_sc0, cpg_sc1, cpg_sc2, cpg_sc3],
                [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                [rho0, rho1, rho2, rho3],
                [env0, env1, env2, env3],
                use_air,
                s,
            );

        let n_s = c_mut0.geom.n_struts.min(INLINE_STRUTS);
        if n_s > 0 {
            Self::pack_struts_quad_x4(
                n,
                n_s,
                strut_comp,
                [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                &s.ro.t_len,
                &mut s.ro.strut_jw_v,
                &mut s.ro.strut_target_v,
                &mut s.ro.strut_comp_v,
            );
        }

        let mut n_wg_v = 0usize;
        let mut last_normals = [0.0f64; 4];

        let has_grav_mask = F64x4::new(
            if env0.gravity_ms2.is_finite() && env0.gravity_ms2 > 0.0 { 1.0 } else { 0.0 },
            if env1.gravity_ms2.is_finite() && env1.gravity_ms2 > 0.0 { 1.0 } else { 0.0 },
            if env2.gravity_ms2.is_finite() && env2.gravity_ms2 > 0.0 { 1.0 } else { 0.0 },
            if env3.gravity_ms2.is_finite() && env3.gravity_ms2 > 0.0 { 1.0 } else { 0.0 },
        )
        .vgt(zero);
        let d2_cap = F64x4::splat(0.00015625);
        let has_friction = use_air
            && (env0.ground_mu > 0.0
                || env1.ground_mu > 0.0
                || env2.ground_mu > 0.0
                || env3.ground_mu > 0.0);
        let mu_v = if use_air {
            F64x4::new(
                env0.ground_mu.max(0.0),
                env1.ground_mu.max(0.0),
                env2.ground_mu.max(0.0),
                env3.ground_mu.max(0.0),
            )
        } else {
            zero
        };
        let mu_pos_v = mu_v.vgt(zero);

        {
            let hot0 = c_mut0.hot_nodes_slice();
            let cold0 = c_mut0.cold_nodes_slice();
            let hh0 = c_mut0.hot_hinges_slice();
            let webs0_all = c_mut0.webs_slice();
            let webs0 = &webs0_all[..webs0_all.len().min(INLINE_WEBS)];
            let hot1 = c_mut1.hot_nodes_slice();
            let cold1 = c_mut1.cold_nodes_slice();
            let hh1 = c_mut1.hot_hinges_slice();
            let hot2 = c_mut2.hot_nodes_slice();
            let cold2 = c_mut2.cold_nodes_slice();
            let hh2 = c_mut2.hot_hinges_slice();
            let hot3 = c_mut3.hot_nodes_slice();
            let cold3 = c_mut3.cold_nodes_slice();
            let hh3 = c_mut3.hot_hinges_slice();
            let hots = [hot0, hot1, hot2, hot3];
            let colds = [cold0, cold1, cold2, cold3];
            let hhs = [hh0, hh1, hh2, hh3];
            let parent_arr = &c_mut0.geom.parent_inline;

        if n > 0 {
            let mut all_pz_fin = zero.vge(zero);
            let mut any_pen = zero;
            for i in 0..n {
                let pzi = s.pos.pz[i];
                let zf = s.z_floor_v[i];
                all_pz_fin = all_pz_fin.vand(pzi.vis_finite());
                any_pen = any_pen.vor(zf.vis_finite().vand(pzi.vlt(zf)));
            }
            let m_pen = all_pz_fin.vand(any_pen).movemask();
            if m_pen != 0 {
                all_pz_fin = Self::exact_rigid_floor_lift_x4_cold(n, m_pen, &mut s.pos.pz, &s.z_floor_v);
            }
            if check_breach {
                let mut any_over = zero;
                for i in 0..n {
                    let zc = s.z_ceil_v[i];
                    let over_zc = zc.vis_finite().vand(s.pos.pz[i].vgt(zc));
                    let over_sea = sea_fin_v.vand(
                        sea_v
                            .vsub(s.pos.pz[i])
                            .vlt(s.r_cur_v[i])
                            .vor(s.pos.pz[i].vadd(s.r_cur_v[i]).vgt(sea_v)),
                    );
                    any_over = any_over.vor(over_zc).vor(over_sea);
                }
                let fin_mask = all_pz_fin.movemask() & 15;
                let over_mask = all_pz_fin.vand(any_over).movemask() & 15;
                breach_mask |= over_mask | ((!fin_mask) & 15);
            } else if !use_air {
                let mut any_over = zero;
                for i in 0..n {
                    let zc = s.z_ceil_v[i];
                    any_over = any_over.vor(zc.vis_finite().vand(s.pos.pz[i].vgt(zc)));
                }
                let m_over = all_pz_fin.vand(any_over).movemask();
                if m_over != 0 {
                    Self::exact_rigid_ceil_drop_x4_cold(n, m_over, &mut s.pos.pz, &s.z_ceil_v, &s.z_floor_v);
                }
            }
        }

        for sub in 0..N_SUB {
            if check_breach && (breach_mask & 15) == 15 {
                break;
            }
            last_normals = [0.0; 4];

            if sub == 0 || sub == 2 {
                Self::resolve_substep_tangents_x4(
                    n,
                    parent_arr,
                    &s.pos.px,
                    &s.pos.py,
                    &s.pos.pz,
                    hots,
                    colds,
                    body_rots,
                    &mut s.ro.tx_v,
                    &mut s.ro.ty_v,
                    &mut s.ro.tz_v,
                );
                if HAS_WEBS {
                    n_wg_v = Self::refresh_web_geom_x4(
                        webs0,
                        &s.pos.px,
                        &s.pos.py,
                        &s.pos.pz,
                        &s.mi_v,
                        &s.base_cyl_v,
                        &s.base_inv_a_v,
                        &s.base_d_inv_v,
                        &s.base_inv_dm_v,
                        &s.web_cperp_v,
                        rho_v,
                        hv,
                        n,
                        &mut s.ro.inv_a_v,
                        &mut s.ro.d_inv_v,
                        &mut s.inv_dm_v,
                        &mut s.web_geom_v,
                    );
                }
            }

            if HAS_WEBS {
                Self::accumulate_web_forces_x4(
                    &s.web_geom_v[..n_wg_v],
                    &s.vx,
                    &s.vy,
                    &s.vz,
                    &s.mi_v,
                    flow_vx,
                    flow_vy,
                    flow_vz,
                    rho_v,
                    inv_h,
                    &mut s.fx_v,
                    &mut s.fy_v,
                    &mut s.fz_v,
                    n,
                );
            }

            // 2. Semi-implicit RFT drag + buoyancy prediction in 4-lane `F64x4`.
            Self::predict_pelagic_rft_x4::<HAS_WEBS>(
                n,
                hv,
                has_grav_mask,
                flow_vx,
                flow_vy,
                flow_vz,
                half_rho_par,
                half_rho_perp,
                s,
            );

            let plane_n_v = if use_planar_motor {
                Self::project_planar_body_momentum_neutral_x4(
                    &mut s.pos.px,
                    &mut s.pos.py,
                    &mut s.pos.pz,
                    &s.mi_v,
                    n,
                    inv_mt_v,
                    &e1_v,
                    &e2_v,
                    &n0_v,
                    &body_rots,
                    &hots,
                    &inv_mts,
                )
            } else {
                [zero, zero, one]
            };

            let neg_plane_n = if (HINGE_MODE == 0 || HINGE_MODE == 2) && use_planar_motor {
                let npn = [plane_n_v[0].vneg(), plane_n_v[1].vneg(), plane_n_v[2].vneg()];
                for h_i in 0..n_h {
                    if HINGE_MODE == 0 || s.ro.hg_abc[h_i][3] == 0 {
                        let na = [s.ro.hg_nax_v[h_i], s.ro.hg_nay_v[h_i], s.ro.hg_naz_v[h_i]];
                        s.ro.hg_flip_v[h_i] = dot3_x4(na, plane_n_v).vlt(zero);
                    }
                }
                npn
            } else {
                [zero; 3]
            };

            // 3. Live nonlinear Hybrid Palindromic SGS4 in 4-lane `F64x4` with pre-split lists:
            //    F = P_Js * L_s * P_Jh * L_h * P_Je * L_e;
            //    F* = L_e* * P_Je * L_h* * P_Jh * L_s* * P_Js.
            Self::run_pelagic_sgs4_x4::<HINGE_MODE>(
                n,
                c_mut0,
                &hhs,
                &body_rots,
                hinge_comp,
                len_comp,
                use_planar_motor,
                &plane_n_v,
                &neg_plane_n,
                s,
            );

            // 3b & 4. Seabed/surface clamp + velocity derivation in `F64x4`.
            Self::finish_pelagic_substep_floor_and_vel_x4(
                n,
                inv_hv,
                inv_h2v,
                inv_h,
                d2_cap,
                sea_v,
                sea_fin_v,
                mu_v,
                mu_pos_v,
                check_breach,
                use_air,
                has_friction,
                inv_mts,
                [env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m],
                hots,
                [&mut *ge0, &mut *ge1, &mut *ge2, &mut *ge3],
                [&mut *sc0, &mut *sc1, &mut *sc2, &mut *sc3],
                [&mut *nf0, &mut *nf1, &mut *nf2, &mut *nf3],
                &mut last_normals,
                &mut breach_mask,
                s,
            );
            if check_breach && (breach_mask & 15) == 15 {
                break;
            }
        }
        }

        let any_hydro_any = any_hydro0 || any_hydro1 || any_hydro2 || any_hydro3;
        let any_hydros = [any_hydro0, any_hydro1, any_hydro2, any_hydro3];
        let ground_zs = [env0.ground_z_m, env1.ground_z_m, env2.ground_z_m, env3.ground_z_m];
        let const_buoys = [const_buoy0, const_buoy1, const_buoy2, const_buoy3];
        if any_hydro_any {
            breach_mask = Self::finish_hydro_and_breach_cold_x4(
                n,
                check_breach,
                breach_mask,
                any_hydros,
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                [&mut *pos0, &mut *pos1, &mut *pos2, &mut *pos3],
                [&mut *vel0, &mut *vel1, &mut *vel2, &mut *vel3],
                [&mut *rad0, &mut *rad1, &mut *rad2, &mut *rad3],
                ground_zs,
                [env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m],
                &mut s.pos.px,
                &mut s.pos.py,
                &mut s.pos.pz,
                &s.vx,
                &s.vy,
                &s.vz,
            );
        }
        if check_breach && breach_mask != 0 {
            return Self::finish_breach_cold_x4(
                n,
                breach_mask,
                bx_v,
                by_v,
                bz_v,
                &s.pos.px,
                &s.pos.py,
                &s.pos.pz,
                &s.vx,
                &s.vy,
                &s.vz,
                [&mut *pos0, &mut *pos1, &mut *pos2, &mut *pos3],
                [&mut *vel0, &mut *vel1, &mut *vel2, &mut *vel3],
                [&mut *rad0, &mut *rad1, &mut *rad2, &mut *rad3],
                [&mut *c_mut0, &mut *c_mut1, &mut *c_mut2, &mut *c_mut3],
                [&mut *cached_rot0, &mut *cached_rot1, &mut *cached_rot2, &mut *cached_rot3],
                &any_hydros,
                &ground_zs,
                &inv_mts,
                &rest_fwds,
                [&mut *lcn0, &mut *lcn1, &mut *lcn2, &mut *lcn3],
                [&mut *lb0, &mut *lb1, &mut *lb2, &mut *lb3],
                &last_normals,
                &const_buoys,
                [&mut *ge0, &mut *ge1, &mut *ge2, &mut *ge3],
                [&mut *sc0, &mut *sc1, &mut *sc2, &mut *sc3],
                [&mut *nf0, &mut *nf1, &mut *nf2, &mut *nf3],
                &init_ge,
                &init_sc,
                &init_nf,
            );
        }
        if !any_hydro_any {
            Self::unpack_quad_vec(n, &s.pos.px, &s.pos.py, &s.pos.pz, pos0, pos1, pos2, pos3);
            Self::unpack_quad_vec(n, &s.vx, &s.vy, &s.vz, vel0, vel1, vel2, vel3);
        }

        *lcn0 = last_normals[0];
        *lb0 = const_buoy0;
        *lcn1 = last_normals[1];
        *lb1 = const_buoy1;
        *lcn2 = last_normals[2];
        *lb2 = const_buoy2;
        *lcn3 = last_normals[3];
        *lb3 = const_buoy3;

        let mut out = core::mem::MaybeUninit::uninit();
        Self::finish_quad_epilogue_x4(
            n,
            any_hydro_any,
            rest_3d,
            &s.pos.px,
            &s.pos.py,
            &s.pos.pz,
            &s.mi_v,
            [rad0, rad1, rad2, rad3],
            bx_v,
            by_v,
            bz_v,
            inv_mt_v,
            [c_mut0, c_mut1, c_mut2, c_mut3],
            [cached_rot0, cached_rot1, cached_rot2, cached_rot3],
            &rest_fwds,
            &mut out,
        );
        (unsafe { out.assume_init() }, 0)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn norm3_or_x4(a: [F64x4; 3], fallback: [F64x4; 3]) -> [F64x4; 3] {
        let one = F64x4::splat(1.0);
        let n2 = dot3_x4(a, a);
        let ok = n2.vgt(F64x4::splat(1e-24)).vand(n2.vis_finite());
        let inv = one.vdiv(F64x4::vselect(ok, n2, one).vsqrt());
        [
            F64x4::vselect(ok, a[0].vmul(inv), fallback[0]),
            F64x4::vselect(ok, a[1].vmul(inv), fallback[1]),
            F64x4::vselect(ok, a[2].vmul(inv), fallback[2]),
        ]
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn rotate_vec_to_vec_cold_x4(
        v_from: [F64x4; 3],
        v_to: [F64x4; 3],
        vec: [F64x4; 3],
        out: &mut [F64x4; 3],
    ) {
        let vf_a = [v_from[0].to_array(), v_from[1].to_array(), v_from[2].to_array()];
        let vt_a = [v_to[0].to_array(), v_to[1].to_array(), v_to[2].to_array()];
        let vc_a = [vec[0].to_array(), vec[1].to_array(), vec[2].to_array()];
        let mut ox = [0.0; 4];
        let mut oy = [0.0; 4];
        let mut oz = [0.0; 4];
        for lane in 0..4 {
            let r = rotate_vec_to_vec(
                [vf_a[0][lane], vf_a[1][lane], vf_a[2][lane]],
                [vt_a[0][lane], vt_a[1][lane], vt_a[2][lane]],
                [vc_a[0][lane], vc_a[1][lane], vc_a[2][lane]],
            );
            ox[lane] = r[0];
            oy[lane] = r[1];
            oz[lane] = r[2];
        }
        *out = [
            F64x4::new(ox[0], ox[1], ox[2], ox[3]),
            F64x4::new(oy[0], oy[1], oy[2], oy[3]),
            F64x4::new(oz[0], oz[1], oz[2], oz[3]),
        ];
        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn rotate_vec_to_vec_x4(
        v_from: [F64x4; 3],
        v_to: [F64x4; 3],
        vec: [F64x4; 3],
    ) -> [F64x4; 3] {
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let eps12 = F64x4::splat(1e-12);
        let eps18 = F64x4::splat(1e-18);
        let c = vclamp_x4(dot3_x4(v_from, v_to), neg_one, one);
        let k = cross3_x4(v_from, v_to);
        let s2 = dot3_x4(k, k);
        let deg = s2.vlt(eps18).vor(one.vadd(c).vle(eps12));
        if deg.movemask() != 0 {
            let mut out = [one; 3];
            Self::rotate_vec_to_vec_cold_x4(v_from, v_to, vec, &mut out);
            return out;
        }
        let inv_1pc = one.vdiv(one.vadd(c));
        let kxv = cross3_x4(k, vec);
        let kdv = dot3_x4(k, vec).vmul(inv_1pc);
        [
            vec[0].vmul(c).vadd(kxv[0]).vadd(k[0].vmul(kdv)),
            vec[1].vmul(c).vadd(kxv[1]).vadd(k[1].vmul(kdv)),
            vec[2].vmul(c).vadd(kxv[2]).vadd(k[2].vmul(kdv)),
        ]
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_legged_ik_multi_seg_offs_cold_x4(
        ch0: &LegChainMeta,
        ch1: &LegChainMeta,
        ch2: &LegChainMeta,
        ch3: &LegChainMeta,
        qh: [F64x4; 3],
        qk: [F64x4; 3],
        qf: [F64x4; 3],
        s: &mut LeggedQuadScratch,
    ) {
        if ch0.k_pos > 1 {
            let c1_dir0 = [
                F64x4::new(ch0.c1_dir0[0], ch1.c1_dir0[0], ch2.c1_dir0[0], ch3.c1_dir0[0]),
                F64x4::new(ch0.c1_dir0[1], ch1.c1_dir0[1], ch2.c1_dir0[1], ch3.c1_dir0[1]),
                F64x4::new(ch0.c1_dir0[2], ch1.c1_dir0[2], ch2.c1_dir0[2], ch3.c1_dir0[2]),
            ];
            let c1_new = Self::norm3_or_x4(sub3_x4(qk, qh), c1_dir0);
            let p0 = ch0.path_slice();
            for (off_i, &nid) in p0.iter().take(ch0.k_pos).skip(1).enumerate() {
                let o0 = ch0.c1_offs[off_i];
                let o1 = ch1.c1_offs[off_i];
                let o2 = ch2.c1_offs[off_i];
                let o3 = ch3.c1_offs[off_i];
                let ov = [
                    F64x4::new(o0[0], o1[0], o2[0], o3[0]),
                    F64x4::new(o0[1], o1[1], o2[1], o3[1]),
                    F64x4::new(o0[2], o1[2], o2[2], o3[2]),
                ];
                let rq = add3_x4(qh, Self::rotate_vec_to_vec_x4(c1_dir0, c1_new, ov));
                let ni = usize::from(nid) & 7;
                s.st.qx[ni] = rq[0];
                s.st.qy[ni] = rq[1];
                s.st.qz[ni] = rq[2];
            }
        }
        let p0 = ch0.path_slice();
        if ch0.k_pos + 2 < p0.len() {
            let c2_dir0 = [
                F64x4::new(ch0.c2_dir0[0], ch1.c2_dir0[0], ch2.c2_dir0[0], ch3.c2_dir0[0]),
                F64x4::new(ch0.c2_dir0[1], ch1.c2_dir0[1], ch2.c2_dir0[1], ch3.c2_dir0[1]),
                F64x4::new(ch0.c2_dir0[2], ch1.c2_dir0[2], ch2.c2_dir0[2], ch3.c2_dir0[2]),
            ];
            let c2_new = Self::norm3_or_x4(sub3_x4(qf, qk), c2_dir0);
            for (off_i, &nid) in p0
                .iter()
                .take(p0.len() - 1)
                .skip(ch0.k_pos + 1)
                .enumerate()
            {
                let o0 = ch0.c2_offs[off_i];
                let o1 = ch1.c2_offs[off_i];
                let o2 = ch2.c2_offs[off_i];
                let o3 = ch3.c2_offs[off_i];
                let ov = [
                    F64x4::new(o0[0], o1[0], o2[0], o3[0]),
                    F64x4::new(o0[1], o1[1], o2[1], o3[1]),
                    F64x4::new(o0[2], o1[2], o2[2], o3[2]),
                ];
                let rq = add3_x4(qk, Self::rotate_vec_to_vec_x4(c2_dir0, c2_new, ov));
                let ni = usize::from(nid) & 7;
                s.st.qx[ni] = rq[0];
                s.st.qy[ni] = rq[1];
                s.st.qz[ni] = rq[2];
            }
        }
        crate::simd4::vzeroupper_after_ptr_win64(s as *const LeggedQuadScratch);
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn montgomery_batch_inv_x4_cold(vals: &[F64x4], out: &mut [F64x4], ok_mask: i32) {
        const COLD_CAP: usize = 3 * MAX_NON_ANC;
        let k = vals.len().min(COLD_CAP).min(out.len());
        if k == 0 {
            crate::simd4::vzeroupper_before_ret_win64();
            return;
        }
        let one = F64x4::splat(1.0);
        if ok_mask == 0 {
            for i in 0..k {
                out[i] = one.vdiv(vals[i]);
            }
            crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
            return;
        }
        let mut tmp_in = [[0.0f64; 4]; COLD_CAP];
        let mut tmp_out = [[0.0f64; 4]; COLD_CAP];
        for i in 0..k {
            tmp_in[i] = vals[i].to_array();
        }
        for lane in 0..4usize {
            let mut pref = [1.0f64; COLD_CAP];
            for i in 1..k {
                pref[i] = pref[i - 1] * tmp_in[i - 1][lane];
            }
            let prod = pref[k - 1] * tmp_in[k - 1][lane];
            if (ok_mask & (1 << lane)) != 0 {
                let mut suf = 1.0 / prod;
                for i in (1..k).rev() {
                    tmp_out[i][lane] = pref[i] * suf;
                    suf *= tmp_in[i][lane];
                }
                tmp_out[0][lane] = suf;
            } else {
                for i in 0..k {
                    tmp_out[i][lane] = 1.0 / tmp_in[i][lane];
                }
            }
        }
        for i in 0..k {
            out[i] = F64x4::new(tmp_out[i][0], tmp_out[i][1], tmp_out[i][2], tmp_out[i][3]);
        }
        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn montgomery_batch_inv_x4_inplace_cold(vals: &mut [F64x4], ok_mask: i32) {
        const COLD_CAP: usize = 3 * MAX_NON_ANC;
        let k = vals.len().min(COLD_CAP);
        let mut tmp = [F64x4::splat(1.0); COLD_CAP];
        for i in 0..k {
            tmp[i] = vals[i];
        }
        Self::montgomery_batch_inv_x4_cold(&tmp[..k], &mut vals[..k], ok_mask);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn montgomery_batch_inv_x4_inplace<const CAP: usize>(vals: &mut [F64x4]) {
        let k = vals.len().min(CAP);
        if k == 0 {
            return;
        }
        let vals = &mut vals[..k];
        let one = F64x4::splat(1.0);
        if k == 1 {
            vals[0] = one.vdiv(vals[0]);
            return;
        }
        let mut pref = [one; CAP];
        for i in 1..k {
            pref[i] = pref[i - 1].vmul(vals[i - 1]);
        }
        let prod = pref[k - 1].vmul(vals[k - 1]);
        let ok_m = prod
            .vis_finite()
            .vand(prod.vgt(F64x4::splat(1.0e-150)))
            .vand(prod.vlt(F64x4::splat(1.0e150)))
            .movemask();
        if ok_m == 15 {
            let mut suf = one.vdiv(prod);
            for i in (1..k).rev() {
                let vi = vals[i];
                vals[i] = pref[i].vmul(suf);
                suf = suf.vmul(vi);
            }
            vals[0] = suf;
        } else {
            Self::montgomery_batch_inv_x4_inplace_cold(&mut vals[..k], ok_m);
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn clamp_legged_ik_target_cold_x4<const SAME_LC: bool>(
        m_le12: F64x4,
        m_gtmax: F64x4,
        m_ltmin: F64x4,
        one: F64x4,
        qh: [F64x4; 3],
        qf: [F64x4; 3],
        d: [F64x4; 3],
        r: F64x4,
        r_min: F64x4,
        r_max: F64x4,
        ch0: &LegChainMeta,
        ch1: &LegChainMeta,
        ch2: &LegChainMeta,
        ch3: &LegChainMeta,
        out_d: &mut [F64x4; 3],
        out_r: &mut F64x4,
    ) {
        let e0 = if SAME_LC {
            [F64x4::splat(ch0.e0[0]), F64x4::splat(ch0.e0[1]), F64x4::splat(ch0.e0[2])]
        } else {
            [
                F64x4::new(ch0.e0[0], ch1.e0[0], ch2.e0[0], ch3.e0[0]),
                F64x4::new(ch0.e0[1], ch1.e0[1], ch2.e0[1], ch3.e0[1]),
                F64x4::new(ch0.e0[2], ch1.e0[2], ch2.e0[2], ch3.e0[2]),
            ]
        };
        let safe_r = F64x4::vselect(m_le12, one, r);
        let qf_le12 = add3_x4(qh, scale3_x4(e0, r_min));
        let qf_max = add3_x4(qh, scale3_x4(d, r_max.vdiv(safe_r)));
        let qf_min = add3_x4(qh, scale3_x4(d, r_min.vdiv(safe_r)));
        let qf_cl = [
            F64x4::vselect(m_le12, qf_le12[0], F64x4::vselect(m_gtmax, qf_max[0], F64x4::vselect(m_ltmin, qf_min[0], qf[0]))),
            F64x4::vselect(m_le12, qf_le12[1], F64x4::vselect(m_gtmax, qf_max[1], F64x4::vselect(m_ltmin, qf_min[1], qf[1]))),
            F64x4::vselect(m_le12, qf_le12[2], F64x4::vselect(m_gtmax, qf_max[2], F64x4::vselect(m_ltmin, qf_min[2], qf[2]))),
        ];
        *out_d = sub3_x4(qf_cl, qh);
        *out_r = F64x4::vselect(m_le12, r_min, F64x4::vselect(m_gtmax, r_max, F64x4::vselect(m_ltmin, r_min, r)));
        crate::simd4::vzeroupper_after_ptr_win64(out_d.as_ptr());
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn prepare_legged_ik_chains_core_x4<const SAME_LC: bool, const ALLOW_CALLS: bool, const CHAIN_CAP: usize>(
        n: usize,
        n_chains: usize,
        lcs: [&LeggedCache; 4],
        phases: [f64; 4],
        amplitudes: [f64; 4],
        s: &mut LeggedQuadScratch,
    ) -> bool {
        let [lc0, lc1, lc2, lc3] = lcs;
        assert!(
            n <= INLINE_NODES
                && CHAIN_CAP >= 1
                && CHAIN_CAP <= INLINE_NODES
                && (1..=CHAIN_CAP).contains(&n_chains)
                && lc0.chains.len() >= n_chains
                && lc1.chains.len() >= n_chains
                && lc2.chains.len() >= n_chains
                && lc3.chains.len() >= n_chains
        );
        let n = n.min(INLINE_NODES);
        let n_chains = n_chains.min(CHAIN_CAP);
        let chains0 = &lc0.chains[..n_chains];
        let chains1 = &lc1.chains[..n_chains];
        let chains2 = &lc2.chains[..n_chains];
        let chains3 = &lc3.chains[..n_chains];

        if SAME_LC {
            for i in 0..n {
                let rp = lc0.rest_pos_inline[i];
                s.st.qx[i] = F64x4::splat(rp[0]);
                s.st.qy[i] = F64x4::splat(rp[1]);
                s.st.qz[i] = F64x4::splat(rp[2]);
            }
        } else {
            for i in 0..n {
                s.st.qx[i] = F64x4::new(lc0.rest_pos_inline[i][0], lc1.rest_pos_inline[i][0], lc2.rest_pos_inline[i][0], lc3.rest_pos_inline[i][0]);
                s.st.qy[i] = F64x4::new(lc0.rest_pos_inline[i][1], lc1.rest_pos_inline[i][1], lc2.rest_pos_inline[i][1], lc3.rest_pos_inline[i][1]);
                s.st.qz[i] = F64x4::new(lc0.rest_pos_inline[i][2], lc1.rest_pos_inline[i][2], lc2.rest_pos_inline[i][2], lc3.rest_pos_inline[i][2]);
            }
        }

        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let two = F64x4::splat(2.0);
        let eps12 = F64x4::splat(1e-12);
        let phase_v = F64x4::new(phases[0], phases[1], phases[2], phases[3]);
        let phase_over_tau = phase_v.vdiv(F64x4::splat(std::f64::consts::TAU));
        let a_cl = vclamp_x4(
            F64x4::new(amplitudes[0], amplitudes[1], amplitudes[2], amplitudes[3]),
            zero,
            one,
        );
        let (duty_v, body_len_v, d_leg_v, h_sole_v, inv_denom, inv_d) = if SAME_LC {
            (
                F64x4::splat(lc0.duty),
                F64x4::splat(lc0.body_len),
                F64x4::splat(lc0.d_leg),
                F64x4::splat(lc0.h_sole),
                F64x4::splat(lc0.inv_one_minus_duty),
                F64x4::splat(lc0.inv_duty),
            )
        } else {
            let dv = F64x4::new(lc0.duty, lc1.duty, lc2.duty, lc3.duty);
            (
                dv,
                F64x4::new(lc0.body_len, lc1.body_len, lc2.body_len, lc3.body_len),
                F64x4::new(lc0.d_leg, lc1.d_leg, lc2.d_leg, lc3.d_leg),
                F64x4::new(lc0.h_sole, lc1.h_sole, lc2.h_sole, lc3.h_sole),
                one.vdiv(one.vsub(dv).vmax(F64x4::splat(1e-6))),
                one.vdiv(dv.vmax(F64x4::splat(1e-6))),
            )
        };
        let amp_u = F64x4::splat(0.08).vmul(a_cl).vmul(body_len_v);
        let amp_w = F64x4::splat(0.20).vmul(a_cl).vmul(d_leg_v);
        let (e_fwd_v, e_lat_v, e_up_v) = if SAME_LC {
            (
                [F64x4::splat(lc0.e_fwd[0]), F64x4::splat(lc0.e_fwd[1]), F64x4::splat(lc0.e_fwd[2])],
                [F64x4::splat(lc0.e_lat[0]), F64x4::splat(lc0.e_lat[1]), F64x4::splat(lc0.e_lat[2])],
                [F64x4::splat(lc0.e_up[0]), F64x4::splat(lc0.e_up[1]), F64x4::splat(lc0.e_up[2])],
            )
        } else {
            (
                [
                    F64x4::new(lc0.e_fwd[0], lc1.e_fwd[0], lc2.e_fwd[0], lc3.e_fwd[0]),
                    F64x4::new(lc0.e_fwd[1], lc1.e_fwd[1], lc2.e_fwd[1], lc3.e_fwd[1]),
                    F64x4::new(lc0.e_fwd[2], lc1.e_fwd[2], lc2.e_fwd[2], lc3.e_fwd[2]),
                ],
                [
                    F64x4::new(lc0.e_lat[0], lc1.e_lat[0], lc2.e_lat[0], lc3.e_lat[0]),
                    F64x4::new(lc0.e_lat[1], lc1.e_lat[1], lc2.e_lat[1], lc3.e_lat[1]),
                    F64x4::new(lc0.e_lat[2], lc1.e_lat[2], lc2.e_lat[2], lc3.e_lat[2]),
                ],
                [
                    F64x4::new(lc0.e_up[0], lc1.e_up[0], lc2.e_up[0], lc3.e_up[0]),
                    F64x4::new(lc0.e_up[1], lc1.e_up[1], lc2.e_up[1], lc3.e_up[1]),
                    F64x4::new(lc0.e_up[2], lc1.e_up[2], lc2.e_up[2], lc3.e_up[2]),
                ],
            )
        };

        // Reuse `s.jac` / `s.st` fields that are unconditionally overwritten before sweeps
        // (`contact_lam_*` -> `qh`/`b_perp`, `edge_dir` -> `d`/`qf`, `contact_g0` -> `r`,
        // `edge_lam` -> `eta`, `edge_c` -> `bp_ok`) so stack stays small with zero `memset`/`__chkstk`.
        let mut r_in = [one; CHAIN_CAP];
        let mut bp_in = [one; CHAIN_CAP];
        let mut qkb_x = [core::mem::MaybeUninit::<F64x4>::uninit(); CHAIN_CAP];
        let mut qkb_y = [core::mem::MaybeUninit::<F64x4>::uninit(); CHAIN_CAP];
        let mut qkb_z = [core::mem::MaybeUninit::<F64x4>::uninit(); CHAIN_CAP];
        let mut any_plen3 = false;
        for c_idx in 0..n_chains {
            let (ch0, ch1, ch2, ch3) = if SAME_LC {
                let ch = &chains0[c_idx];
                (ch, ch, ch, ch)
            } else {
                (&chains0[c_idx], &chains1[c_idx], &chains2[c_idx], &chains3[c_idx])
            };
            let c_arr = c_idx.min(CHAIN_CAP - 1);
            let phi_v = if SAME_LC { F64x4::splat(ch0.phi) } else { F64x4::new(ch0.phi, ch1.phi, ch2.phi, ch3.phi) };
            let x = phase_over_tau.vadd(phi_v);
            let xf = x.vsub(F64x4(core::arch::x86_64::_mm256_floor_pd(x.0)));
            let sv = F64x4::vselect(
                x.vgt(zero).vand(x.vlt(one)),
                x,
                F64x4::vselect(x.vge(one).vand(x.vlt(two)), x.vsub(one), xf),
            );
            let t = vclamp_x4(sv.vsub(duty_v).vmul(inv_denom), zero, one);
            let t3 = t.vmul(t).vmul(t);
            let p = t3.vmul(
                F64x4::splat(10.0)
                    .vsub(F64x4::splat(15.0).vmul(t))
                    .vadd(F64x4::splat(6.0).vmul(t).vmul(t)),
            );
            let fs = one.vsub(two.vmul(sv).vmul(inv_d)).vadd(two.vmul(p).vmul(inv_d));
            let f_phi0_v = if SAME_LC { F64x4::splat(ch0.f_phi0) } else { F64x4::new(ch0.f_phi0, ch1.f_phi0, ch2.f_phi0, ch3.f_phi0) };
            let u0_v = if SAME_LC { F64x4::splat(ch0.u0) } else { F64x4::new(ch0.u0, ch1.u0, ch2.u0, ch3.u0) };
            let v_t = if SAME_LC { F64x4::splat(ch0.v0) } else { F64x4::new(ch0.v0, ch1.v0, ch2.v0, ch3.v0) };
            let foot_r_v = if SAME_LC { F64x4::splat(ch0.foot_r) } else { F64x4::new(ch0.foot_r, ch1.foot_r, ch2.foot_r, ch3.foot_r) };
            let u_t = u0_v.vadd(amp_u.vmul(fs.vsub(f_phi0_v)));
            let om_t = one.vsub(t);
            let lift_shape = F64x4::splat(64.0).vmul(t).vmul(t).vmul(t).vmul(om_t).vmul(om_t).vmul(om_t);
            let w_t = h_sole_v.vadd(foot_r_v).vadd(amp_w.vmul(lift_shape));
            let qf = add3_x4(
                add3_x4(scale3_x4(e_fwd_v, u_t), scale3_x4(e_lat_v, v_t)),
                scale3_x4(e_up_v, w_t),
            );
            let plen = usize::from(ch0.path_len).clamp(2, INLINE_NODES);
            let h_idx = usize::from(ch0.path_inline[0]) & 7;
            let qh = [s.st.qx[h_idx], s.st.qy[h_idx], s.st.qz[h_idx]];
            let mut d = sub3_x4(qf, qh);
            let mut r = dot3_x4(d, d).vsqrt();
            if plen >= 3 {
                any_plen3 = true;
                let l1 = if SAME_LC { F64x4::splat(ch0.l1) } else { F64x4::new(ch0.l1, ch1.l1, ch2.l1, ch3.l1) };
                let l2 = if SAME_LC { F64x4::splat(ch0.l2) } else { F64x4::new(ch0.l2, ch1.l2, ch2.l2, ch3.l2) };
                let r_min = l1.vsub(l2).vabs().vadd(F64x4::splat(0.02).vmul(l1.vadd(l2)));
                let r_max = l1.vadd(l2).vmul(F64x4::splat(0.995));
                let m_le12 = r.vle(eps12);
                let m_gtmax = r.vgt(r_max);
                let m_ltmin = r.vlt(r_min);
                if m_le12.vor(m_gtmax).vor(m_ltmin).movemask() != 0 {
                    Self::clamp_legged_ik_target_cold_x4::<SAME_LC>(
                        m_le12, m_gtmax, m_ltmin, one, qh, qf, d, r, r_min, r_max, ch0, ch1, ch2, ch3,
                        &mut d, &mut r,
                    );
                }
                r_in[c_arr] = r;
            } else {
                r_in[c_arr] = F64x4::vselect(r.vgt(eps12), r, one);
            }
            s.st.contact_lam_cn[c_arr] = qh[0];
            s.st.contact_lam_ctx[c_arr] = qh[1];
            s.st.contact_lam_cty[c_arr] = qh[2];
            s.jac.edge_dir[c_arr] = d;
            s.jac.contact_g0[c_arr] = r;
        }
        Self::montgomery_batch_inv_x4_inplace::<CHAIN_CAP>(&mut r_in[..n_chains]);

        let mut deg_any = false;
        let eps18 = F64x4::splat(1e-18);
        let eps24 = F64x4::splat(1e-24);
        let neg_one = F64x4::splat(-1.0);
        if any_plen3 {
            for c_idx in 0..n_chains {
                let (ch0, ch1, ch2, ch3) = if SAME_LC {
                    let ch = &chains0[c_idx];
                    (ch, ch, ch, ch)
                } else {
                    (&chains0[c_idx], &chains1[c_idx], &chains2[c_idx], &chains3[c_idx])
                };
                let plen = usize::from(ch0.path_len).clamp(2, INLINE_NODES);
                if plen < 3 {
                    continue;
                }
                let c_arr = c_idx.min(CHAIN_CAP - 1);
                let r = s.jac.contact_g0[c_arr];
                let inv_r = r_in[c_arr];
                let qh = [
                    s.st.contact_lam_cn[c_arr],
                    s.st.contact_lam_ctx[c_arr],
                    s.st.contact_lam_cty[c_arr],
                ];
                let d = s.jac.edge_dir[c_arr];
                let l1 = if SAME_LC { F64x4::splat(ch0.l1) } else { F64x4::new(ch0.l1, ch1.l1, ch2.l1, ch3.l1) };
                let l2 = if SAME_LC { F64x4::splat(ch0.l2) } else { F64x4::new(ch0.l2, ch1.l2, ch2.l2, ch3.l2) };
                let e = scale3_x4(d, inv_r);
                let qf = add3_x4(qh, d);
                let xi = l1
                    .vmul(l1)
                    .vsub(l2.vmul(l2))
                    .vadd(r.vmul(r))
                    .vmul(F64x4::splat(0.5).vmul(inv_r));
                let eta = l1.vmul(l1).vsub(xi.vmul(xi)).vmax(zero).vsqrt();
                let qk_base = add3_x4(qh, scale3_x4(e, xi));
                let e0 = if SAME_LC {
                    [F64x4::splat(ch0.e0[0]), F64x4::splat(ch0.e0[1]), F64x4::splat(ch0.e0[2])]
                } else {
                    [
                        F64x4::new(ch0.e0[0], ch1.e0[0], ch2.e0[0], ch3.e0[0]),
                        F64x4::new(ch0.e0[1], ch1.e0[1], ch2.e0[1], ch3.e0[1]),
                        F64x4::new(ch0.e0[2], ch1.e0[2], ch2.e0[2], ch3.e0[2]),
                    ]
                };
                let b0 = if SAME_LC {
                    [F64x4::splat(ch0.b0[0]), F64x4::splat(ch0.b0[1]), F64x4::splat(ch0.b0[2])]
                } else {
                    [
                        F64x4::new(ch0.b0[0], ch1.b0[0], ch2.b0[0], ch3.b0[0]),
                        F64x4::new(ch0.b0[1], ch1.b0[1], ch2.b0[1], ch3.b0[1]),
                        F64x4::new(ch0.b0[2], ch1.b0[2], ch2.b0[2], ch3.b0[2]),
                    ]
                };
                let c_rot = vclamp_x4(dot3_x4(e0, e), neg_one, one);
                let k_rot = cross3_x4(e0, e);
                let s2 = dot3_x4(k_rot, k_rot);
                let op_c = one.vadd(c_rot);
                let deg = s2.vlt(eps18).vor(op_c.vle(F64x4::splat(0.1)));
                let kxv = cross3_x4(k_rot, b0);
                let b_scaled = [
                    b0[0].vmul(c_rot).vadd(kxv[0]).vmul(op_c).vadd(k_rot[0].vmul(dot3_x4(k_rot, b0))),
                    b0[1].vmul(c_rot).vadd(kxv[1]).vmul(op_c).vadd(k_rot[1].vmul(dot3_x4(k_rot, b0))),
                    b0[2].vmul(c_rot).vadd(kxv[2]).vmul(op_c).vadd(k_rot[2].vmul(dot3_x4(k_rot, b0))),
                ];
                let b_rot_raw = if ALLOW_CALLS {
                    if deg.movemask() != 0 {
                        let b_deg = Self::rotate_vec_to_vec_x4(e0, e, b0);
                        [
                            F64x4::vselect(deg, b_deg[0], b_scaled[0]),
                            F64x4::vselect(deg, b_deg[1], b_scaled[1]),
                            F64x4::vselect(deg, b_deg[2], b_scaled[2]),
                        ]
                    } else {
                        b_scaled
                    }
                } else {
                    if deg.movemask() != 0 {
                        deg_any = true;
                    }
                    b_scaled
                };
                let b_perp = sub3_x4(b_rot_raw, scale3_x4(e, dot3_x4(b_rot_raw, e)));
                let n2 = dot3_x4(b_perp, b_perp);
                let bp_ok = n2.vgt(eps24).vand(n2.vis_finite());
                bp_in[c_arr] = F64x4::vselect(bp_ok, F64x4::vselect(bp_ok, n2, one).vsqrt(), one);
                s.jac.edge_dir[c_arr] = qf;
                s.st.contact_lam_cn[c_arr] = b_perp[0];
                s.st.contact_lam_ctx[c_arr] = b_perp[1];
                s.st.contact_lam_cty[c_arr] = b_perp[2];
                s.st.edge_lam[c_arr] = eta;
                s.jac.edge_c[c_arr] = bp_ok;
                qkb_x[c_arr].write(qk_base[0]);
                qkb_y[c_arr].write(qk_base[1]);
                qkb_z[c_arr].write(qk_base[2]);
            }
            Self::montgomery_batch_inv_x4_inplace::<CHAIN_CAP>(&mut bp_in[..n_chains]);
        }

        for c_idx in 0..n_chains {
            let (ch0, ch1, ch2, ch3) = if SAME_LC {
                let ch = &chains0[c_idx];
                (ch, ch, ch, ch)
            } else {
                (&chains0[c_idx], &chains1[c_idx], &chains2[c_idx], &chains3[c_idx])
            };
            let c_arr = c_idx.min(CHAIN_CAP - 1);
            let plen = usize::from(ch0.path_len).clamp(2, INLINE_NODES);
            let f_idx = usize::from(ch0.path_inline[plen - 1]) & 7;
            if plen >= 3 {
                let bp_ok = s.jac.edge_c[c_arr];
                let inv_bp = bp_in[c_arr];
                let bp_raw = [
                    s.st.contact_lam_cn[c_arr],
                    s.st.contact_lam_ctx[c_arr],
                    s.st.contact_lam_cty[c_arr],
                ];
                let b_rot = [
                    F64x4::vselect(bp_ok, bp_raw[0].vmul(inv_bp), e_up_v[0]),
                    F64x4::vselect(bp_ok, bp_raw[1].vmul(inv_bp), e_up_v[1]),
                    F64x4::vselect(bp_ok, bp_raw[2].vmul(inv_bp), e_up_v[2]),
                ];
                let qk_base = [
                    qkb_x[c_arr].assume_init_read(),
                    qkb_y[c_arr].assume_init_read(),
                    qkb_z[c_arr].assume_init_read(),
                ];
                let eta = s.st.edge_lam[c_arr];
                let qk = add3_x4(qk_base, scale3_x4(b_rot, eta));
                let qf = s.jac.edge_dir[c_arr];
                let k_pos = ch0.k_pos.min(plen - 1);
                let k_idx = usize::from(ch0.path_inline[k_pos]) & 7;
                s.st.qx[k_idx] = qk[0];
                s.st.qy[k_idx] = qk[1];
                s.st.qz[k_idx] = qk[2];
                s.st.qx[f_idx] = qf[0];
                s.st.qy[f_idx] = qf[1];
                s.st.qz[f_idx] = qf[2];
                if ALLOW_CALLS && (k_pos > 1 || k_pos + 2 < plen) {
                    let h_idx = usize::from(ch0.path_inline[0]) & 7;
                    let qh = [s.st.qx[h_idx], s.st.qy[h_idx], s.st.qz[h_idx]];
                    Self::apply_legged_ik_multi_seg_offs_cold_x4(ch0, ch1, ch2, ch3, qh, qk, qf, s);
                }
            } else {
                let qh = [
                    s.st.contact_lam_cn[c_arr],
                    s.st.contact_lam_ctx[c_arr],
                    s.st.contact_lam_cty[c_arr],
                ];
                let r = s.jac.contact_g0[c_arr];
                let l1 = if SAME_LC { F64x4::splat(ch0.l1) } else { F64x4::new(ch0.l1, ch1.l1, ch2.l1, ch3.l1) };
                let e0 = if SAME_LC {
                    [F64x4::splat(ch0.e0[0]), F64x4::splat(ch0.e0[1]), F64x4::splat(ch0.e0[2])]
                } else {
                    [
                        F64x4::new(ch0.e0[0], ch1.e0[0], ch2.e0[0], ch3.e0[0]),
                        F64x4::new(ch0.e0[1], ch1.e0[1], ch2.e0[1], ch3.e0[1]),
                        F64x4::new(ch0.e0[2], ch1.e0[2], ch2.e0[2], ch3.e0[2]),
                    ]
                };
                let m12 = r.vgt(eps12);
                let qf_gt = add3_x4(qh, scale3_x4(s.jac.edge_dir[c_arr], l1.vmul(r_in[c_arr])));
                let qf_le = add3_x4(qh, scale3_x4(e0, l1));
                s.st.qx[f_idx] = F64x4::vselect(m12, qf_gt[0], qf_le[0]);
                s.st.qy[f_idx] = F64x4::vselect(m12, qf_gt[1], qf_le[1]);
                s.st.qz[f_idx] = F64x4::vselect(m12, qf_gt[2], qf_le[2]);
            }
        }
        crate::simd4::vzeroupper_after_ptr_with_win64(s as *const LeggedQuadScratch, deg_any)
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn repair_legged_ik_deg_cold_x4<const SAME_LC: bool>(
        n: usize,
        n_chains: usize,
        lcs: [&LeggedCache; 4],
        phases: [f64; 4],
        amplitudes: [f64; 4],
        s: &mut LeggedQuadScratch,
    ) {
        if n_chains <= 4 {
            let _ = Self::prepare_legged_ik_chains_core_x4::<SAME_LC, true, 4>(
                n, n_chains, lcs, phases, amplitudes, s,
            );
        } else {
            let _ = Self::prepare_legged_ik_chains_core_x4::<SAME_LC, true, INLINE_NODES>(
                n, n_chains, lcs, phases, amplitudes, s,
            );
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn prepare_legged_ik_chains_plen2_x4<const SAME_LC: bool, const CHAIN_CAP: usize>(
        n: usize,
        n_chains: usize,
        lcs: [&LeggedCache; 4],
        phases: [f64; 4],
        amplitudes: [f64; 4],
        s: &mut LeggedQuadScratch,
    ) {
        let [lc0, lc1, lc2, lc3] = lcs;
        assert!(
            n <= INLINE_NODES
                && CHAIN_CAP >= 1
                && CHAIN_CAP <= INLINE_NODES
                && (1..=CHAIN_CAP).contains(&n_chains)
                && lc0.chains.len() >= n_chains
                && lc1.chains.len() >= n_chains
                && lc2.chains.len() >= n_chains
                && lc3.chains.len() >= n_chains
        );
        let n = n.min(INLINE_NODES);
        let n_chains = n_chains.min(CHAIN_CAP);
        let chains0 = &lc0.chains[..n_chains];
        let chains1 = &lc1.chains[..n_chains];
        let chains2 = &lc2.chains[..n_chains];
        let chains3 = &lc3.chains[..n_chains];

        if SAME_LC {
            for i in 0..n {
                let rp = lc0.rest_pos_inline[i];
                s.st.qx[i] = F64x4::splat(rp[0]);
                s.st.qy[i] = F64x4::splat(rp[1]);
                s.st.qz[i] = F64x4::splat(rp[2]);
            }
        } else {
            for i in 0..n {
                s.st.qx[i] = F64x4::new(lc0.rest_pos_inline[i][0], lc1.rest_pos_inline[i][0], lc2.rest_pos_inline[i][0], lc3.rest_pos_inline[i][0]);
                s.st.qy[i] = F64x4::new(lc0.rest_pos_inline[i][1], lc1.rest_pos_inline[i][1], lc2.rest_pos_inline[i][1], lc3.rest_pos_inline[i][1]);
                s.st.qz[i] = F64x4::new(lc0.rest_pos_inline[i][2], lc1.rest_pos_inline[i][2], lc2.rest_pos_inline[i][2], lc3.rest_pos_inline[i][2]);
            }
        }

        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let two = F64x4::splat(2.0);
        let eps12 = F64x4::splat(1e-12);
        let phase_v = F64x4::new(phases[0], phases[1], phases[2], phases[3]);
        let phase_over_tau = phase_v.vdiv(F64x4::splat(std::f64::consts::TAU));
        let a_cl = vclamp_x4(
            F64x4::new(amplitudes[0], amplitudes[1], amplitudes[2], amplitudes[3]),
            zero,
            one,
        );
        let (duty_v, body_len_v, d_leg_v, h_sole_v, inv_denom, inv_d) = if SAME_LC {
            (
                F64x4::splat(lc0.duty),
                F64x4::splat(lc0.body_len),
                F64x4::splat(lc0.d_leg),
                F64x4::splat(lc0.h_sole),
                F64x4::splat(lc0.inv_one_minus_duty),
                F64x4::splat(lc0.inv_duty),
            )
        } else {
            let dv = F64x4::new(lc0.duty, lc1.duty, lc2.duty, lc3.duty);
            (
                dv,
                F64x4::new(lc0.body_len, lc1.body_len, lc2.body_len, lc3.body_len),
                F64x4::new(lc0.d_leg, lc1.d_leg, lc2.d_leg, lc3.d_leg),
                F64x4::new(lc0.h_sole, lc1.h_sole, lc2.h_sole, lc3.h_sole),
                one.vdiv(one.vsub(dv).vmax(F64x4::splat(1e-6))),
                one.vdiv(dv.vmax(F64x4::splat(1e-6))),
            )
        };
        let amp_u = F64x4::splat(0.08).vmul(a_cl).vmul(body_len_v);
        let amp_w = F64x4::splat(0.20).vmul(a_cl).vmul(d_leg_v);
        let (e_fwd_v, e_lat_v, e_up_v) = if SAME_LC {
            (
                [F64x4::splat(lc0.e_fwd[0]), F64x4::splat(lc0.e_fwd[1]), F64x4::splat(lc0.e_fwd[2])],
                [F64x4::splat(lc0.e_lat[0]), F64x4::splat(lc0.e_lat[1]), F64x4::splat(lc0.e_lat[2])],
                [F64x4::splat(lc0.e_up[0]), F64x4::splat(lc0.e_up[1]), F64x4::splat(lc0.e_up[2])],
            )
        } else {
            (
                [
                    F64x4::new(lc0.e_fwd[0], lc1.e_fwd[0], lc2.e_fwd[0], lc3.e_fwd[0]),
                    F64x4::new(lc0.e_fwd[1], lc1.e_fwd[1], lc2.e_fwd[1], lc3.e_fwd[1]),
                    F64x4::new(lc0.e_fwd[2], lc1.e_fwd[2], lc2.e_fwd[2], lc3.e_fwd[2]),
                ],
                [
                    F64x4::new(lc0.e_lat[0], lc1.e_lat[0], lc2.e_lat[0], lc3.e_lat[0]),
                    F64x4::new(lc0.e_lat[1], lc1.e_lat[1], lc2.e_lat[1], lc3.e_lat[1]),
                    F64x4::new(lc0.e_lat[2], lc1.e_lat[2], lc2.e_lat[2], lc3.e_lat[2]),
                ],
                [
                    F64x4::new(lc0.e_up[0], lc1.e_up[0], lc2.e_up[0], lc3.e_up[0]),
                    F64x4::new(lc0.e_up[1], lc1.e_up[1], lc2.e_up[1], lc3.e_up[1]),
                    F64x4::new(lc0.e_up[2], lc1.e_up[2], lc2.e_up[2], lc3.e_up[2]),
                ],
            )
        };

        let mut r_in = [one; CHAIN_CAP];
        for c_idx in 0..n_chains {
            let (ch0, ch1, ch2, ch3) = if SAME_LC {
                let ch = &chains0[c_idx];
                (ch, ch, ch, ch)
            } else {
                (&chains0[c_idx], &chains1[c_idx], &chains2[c_idx], &chains3[c_idx])
            };
            let c_arr = c_idx.min(CHAIN_CAP - 1);
            let phi_v = if SAME_LC { F64x4::splat(ch0.phi) } else { F64x4::new(ch0.phi, ch1.phi, ch2.phi, ch3.phi) };
            let x = phase_over_tau.vadd(phi_v);
            let xf = x.vsub(F64x4(core::arch::x86_64::_mm256_floor_pd(x.0)));
            let sv = F64x4::vselect(
                x.vgt(zero).vand(x.vlt(one)),
                x,
                F64x4::vselect(x.vge(one).vand(x.vlt(two)), x.vsub(one), xf),
            );
            let t = vclamp_x4(sv.vsub(duty_v).vmul(inv_denom), zero, one);
            let t3 = t.vmul(t).vmul(t);
            let p = t3.vmul(
                F64x4::splat(10.0)
                    .vsub(F64x4::splat(15.0).vmul(t))
                    .vadd(F64x4::splat(6.0).vmul(t).vmul(t)),
            );
            let fs = one.vsub(two.vmul(sv).vmul(inv_d)).vadd(two.vmul(p).vmul(inv_d));
            let f_phi0_v = if SAME_LC { F64x4::splat(ch0.f_phi0) } else { F64x4::new(ch0.f_phi0, ch1.f_phi0, ch2.f_phi0, ch3.f_phi0) };
            let u0_v = if SAME_LC { F64x4::splat(ch0.u0) } else { F64x4::new(ch0.u0, ch1.u0, ch2.u0, ch3.u0) };
            let v_t = if SAME_LC { F64x4::splat(ch0.v0) } else { F64x4::new(ch0.v0, ch1.v0, ch2.v0, ch3.v0) };
            let foot_r_v = if SAME_LC { F64x4::splat(ch0.foot_r) } else { F64x4::new(ch0.foot_r, ch1.foot_r, ch2.foot_r, ch3.foot_r) };
            let u_t = u0_v.vadd(amp_u.vmul(fs.vsub(f_phi0_v)));
            let om_t = one.vsub(t);
            let lift_shape = F64x4::splat(64.0).vmul(t).vmul(t).vmul(t).vmul(om_t).vmul(om_t).vmul(om_t);
            let w_t = h_sole_v.vadd(foot_r_v).vadd(amp_w.vmul(lift_shape));
            let qf = add3_x4(
                add3_x4(scale3_x4(e_fwd_v, u_t), scale3_x4(e_lat_v, v_t)),
                scale3_x4(e_up_v, w_t),
            );
            let h_idx = usize::from(ch0.path_inline[0]) & 7;
            let qh = [s.st.qx[h_idx], s.st.qy[h_idx], s.st.qz[h_idx]];
            let d = sub3_x4(qf, qh);
            let r = dot3_x4(d, d).vsqrt();
            r_in[c_arr] = F64x4::vselect(r.vgt(eps12), r, one);
            s.st.contact_lam_cn[c_arr] = qh[0];
            s.st.contact_lam_ctx[c_arr] = qh[1];
            s.st.contact_lam_cty[c_arr] = qh[2];
            s.jac.edge_dir[c_arr] = d;
            s.jac.contact_g0[c_arr] = r;
        }
        Self::montgomery_batch_inv_x4_inplace::<CHAIN_CAP>(&mut r_in[..n_chains]);
        for c_idx in 0..n_chains {
            let (ch0, ch1, ch2, ch3) = if SAME_LC {
                let ch = &chains0[c_idx];
                (ch, ch, ch, ch)
            } else {
                (&chains0[c_idx], &chains1[c_idx], &chains2[c_idx], &chains3[c_idx])
            };
            let c_arr = c_idx.min(CHAIN_CAP - 1);
            let f_idx = usize::from(ch0.path_inline[1]) & 7;
            let qh = [
                s.st.contact_lam_cn[c_arr],
                s.st.contact_lam_ctx[c_arr],
                s.st.contact_lam_cty[c_arr],
            ];
            let r = s.jac.contact_g0[c_arr];
            let l1 = if SAME_LC { F64x4::splat(ch0.l1) } else { F64x4::new(ch0.l1, ch1.l1, ch2.l1, ch3.l1) };
            let e0 = if SAME_LC {
                [F64x4::splat(ch0.e0[0]), F64x4::splat(ch0.e0[1]), F64x4::splat(ch0.e0[2])]
            } else {
                [
                    F64x4::new(ch0.e0[0], ch1.e0[0], ch2.e0[0], ch3.e0[0]),
                    F64x4::new(ch0.e0[1], ch1.e0[1], ch2.e0[1], ch3.e0[1]),
                    F64x4::new(ch0.e0[2], ch1.e0[2], ch2.e0[2], ch3.e0[2]),
                ]
            };
            let m12 = r.vgt(eps12);
            let qf_gt = add3_x4(qh, scale3_x4(s.jac.edge_dir[c_arr], l1.vmul(r_in[c_arr])));
            let qf_le = add3_x4(qh, scale3_x4(e0, l1));
            s.st.qx[f_idx] = F64x4::vselect(m12, qf_gt[0], qf_le[0]);
            s.st.qy[f_idx] = F64x4::vselect(m12, qf_gt[1], qf_le[1]);
            s.st.qz[f_idx] = F64x4::vselect(m12, qf_gt[2], qf_le[2]);
        }
        crate::simd4::vzeroupper_after_ptr_win64(s as *const LeggedQuadScratch);
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_legged_ik_all_multi_seg_cold_x4(
        n_chains: usize,
        chains0: &[LegChainMeta],
        chains1: &[LegChainMeta],
        chains2: &[LegChainMeta],
        chains3: &[LegChainMeta],
        s: &mut LeggedQuadScratch,
    ) {
        for c_idx in 0..n_chains {
            let (ch0, ch1, ch2, ch3) = (&chains0[c_idx], &chains1[c_idx], &chains2[c_idx], &chains3[c_idx]);
            let plen = usize::from(ch0.path_len);
            if plen >= 3 && (ch0.k_pos > 1 || ch0.k_pos + 2 < plen) {
                let h_idx = usize::from(ch0.path_inline[0]) & 7;
                let k_idx = usize::from(ch0.path_inline[ch0.k_pos]) & 7;
                let f_idx = usize::from(ch0.path_inline[plen - 1]) & 7;
                let qh = [s.st.qx[h_idx], s.st.qy[h_idx], s.st.qz[h_idx]];
                let qk = [s.st.qx[k_idx], s.st.qy[k_idx], s.st.qz[k_idx]];
                let qf = [s.st.qx[f_idx], s.st.qy[f_idx], s.st.qz[f_idx]];
                Self::apply_legged_ik_multi_seg_offs_cold_x4(ch0, ch1, ch2, ch3, qh, qk, qf, s);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
    pub(super) unsafe extern "sysv64-unwind" fn prepare_legged_ik_targets_x4<const SAME_LC: bool>(
        n: usize,
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        m_non_anc: usize,
        prev_hit: bool,
        lcs: [&LeggedCache; 4],
        phases: [f64; 4],
        amplitudes: [f64; 4],
        s: &mut LeggedQuadScratch,
    ) {
        let [lc0, lc1, lc2, lc3] = lcs;
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;
        let n = n.min(INLINE_NODES);
        let m_non_anc = m_non_anc.min(MAX_NON_ANC);
        let n_chains = lc0.chains.len();
        assert!(
            lc0.inline_valid
                && lc1.inline_valid
                && lc2.inline_valid
                && lc3.inline_valid
                && usize::from(lc0.n_cached) >= n
                && usize::from(lc1.n_cached) >= n
                && usize::from(lc2.n_cached) >= n
                && usize::from(lc3.n_cached) >= n
                && usize::from(lc0.m_non_anc) >= m_non_anc
                && usize::from(lc1.m_non_anc) >= m_non_anc
                && usize::from(lc2.m_non_anc) >= m_non_anc
                && usize::from(lc3.m_non_anc) >= m_non_anc
                && lc1.chains.len() == n_chains
                && lc2.chains.len() == n_chains
                && lc3.chains.len() == n_chains
        );
        let all_plen2 = n_chains > 0
            && lc0.all_chains_plen2
            && (SAME_LC || (lc1.all_chains_plen2 && lc2.all_chains_plen2 && lc3.all_chains_plen2));
        let deg_any = if all_plen2 {
            if n_chains <= 4 {
                Self::prepare_legged_ik_chains_plen2_x4::<SAME_LC, 4>(
                    n, n_chains, lcs, phases, amplitudes, s,
                );
            } else {
                Self::prepare_legged_ik_chains_plen2_x4::<SAME_LC, INLINE_NODES>(
                    n, n_chains, lcs, phases, amplitudes, s,
                );
            }
            false
        } else if n_chains <= 4 {
            Self::prepare_legged_ik_chains_core_x4::<SAME_LC, false, 4>(
                n, n_chains, lcs, phases, amplitudes, s,
            )
        } else {
            Self::prepare_legged_ik_chains_core_x4::<SAME_LC, false, INLINE_NODES>(
                n, n_chains, lcs, phases, amplitudes, s,
            )
        };
        if deg_any {
            Self::repair_legged_ik_deg_cold_x4::<SAME_LC>(
                n, n_chains, lcs, phases, amplitudes, s,
            );
        } else if lc0.any_multi_seg_chain {
            Self::apply_legged_ik_all_multi_seg_cold_x4(
                n_chains,
                &lc0.chains[..n_chains],
                &lc1.chains[..n_chains],
                &lc2.chains[..n_chains],
                &lc3.chains[..n_chains],
                s,
            );
        }

        let (qa, qu, qv, quxv) = if !lc0.any_anc_moved {
            if SAME_LC {
                if !prev_hit {
                    for k in 0..3 {
                        s.jac.anc_len[k] = F64x4::splat(lc0.rest_anc_len[k]);
                    }
                }
                (
                    [
                        F64x4::splat(lc0.rest_pos_inline[a_anc][0]),
                        F64x4::splat(lc0.rest_pos_inline[a_anc][1]),
                        F64x4::splat(lc0.rest_pos_inline[a_anc][2]),
                    ],
                    [F64x4::splat(lc0.rest_qu[0]), F64x4::splat(lc0.rest_qu[1]), F64x4::splat(lc0.rest_qu[2])],
                    [F64x4::splat(lc0.rest_qv[0]), F64x4::splat(lc0.rest_qv[1]), F64x4::splat(lc0.rest_qv[2])],
                    [F64x4::splat(lc0.rest_quxv[0]), F64x4::splat(lc0.rest_quxv[1]), F64x4::splat(lc0.rest_quxv[2])],
                )
            } else {
                for k in 0..3 {
                    s.jac.anc_len[k] = F64x4::new(
                        lc0.rest_anc_len[k],
                        lc1.rest_anc_len[k],
                        lc2.rest_anc_len[k],
                        lc3.rest_anc_len[k],
                    );
                }
                (
                    [
                        F64x4::new(lc0.rest_pos_inline[a_anc][0], lc1.rest_pos_inline[a_anc][0], lc2.rest_pos_inline[a_anc][0], lc3.rest_pos_inline[a_anc][0]),
                        F64x4::new(lc0.rest_pos_inline[a_anc][1], lc1.rest_pos_inline[a_anc][1], lc2.rest_pos_inline[a_anc][1], lc3.rest_pos_inline[a_anc][1]),
                        F64x4::new(lc0.rest_pos_inline[a_anc][2], lc1.rest_pos_inline[a_anc][2], lc2.rest_pos_inline[a_anc][2], lc3.rest_pos_inline[a_anc][2]),
                    ],
                    [
                        F64x4::new(lc0.rest_qu[0], lc1.rest_qu[0], lc2.rest_qu[0], lc3.rest_qu[0]),
                        F64x4::new(lc0.rest_qu[1], lc1.rest_qu[1], lc2.rest_qu[1], lc3.rest_qu[1]),
                        F64x4::new(lc0.rest_qu[2], lc1.rest_qu[2], lc2.rest_qu[2], lc3.rest_qu[2]),
                    ],
                    [
                        F64x4::new(lc0.rest_qv[0], lc1.rest_qv[0], lc2.rest_qv[0], lc3.rest_qv[0]),
                        F64x4::new(lc0.rest_qv[1], lc1.rest_qv[1], lc2.rest_qv[1], lc3.rest_qv[1]),
                        F64x4::new(lc0.rest_qv[2], lc1.rest_qv[2], lc2.rest_qv[2], lc3.rest_qv[2]),
                    ],
                    [
                        F64x4::new(lc0.rest_quxv[0], lc1.rest_quxv[0], lc2.rest_quxv[0], lc3.rest_quxv[0]),
                        F64x4::new(lc0.rest_quxv[1], lc1.rest_quxv[1], lc2.rest_quxv[1], lc3.rest_quxv[1]),
                        F64x4::new(lc0.rest_quxv[2], lc1.rest_quxv[2], lc2.rest_quxv[2], lc3.rest_quxv[2]),
                    ],
                )
            }
        } else {
            let qa = [s.st.qx[a_anc], s.st.qy[a_anc], s.st.qz[a_anc]];
            let qb = [s.st.qx[b_anc], s.st.qy[b_anc], s.st.qz[b_anc]];
            let qc = [s.st.qx[c_anc], s.st.qy[c_anc], s.st.qz[c_anc]];
            let qu = sub3_x4(qb, qa);
            let qv = sub3_x4(qc, qa);
            let qcb = sub3_x4(qc, qb);
            let quxv = cross3_x4(qu, qv);
            s.jac.anc_len[0] = dot3_x4(qu, qu).vsqrt();
            s.jac.anc_len[1] = dot3_x4(qv, qv).vsqrt();
            s.jac.anc_len[2] = dot3_x4(qcb, qcb).vsqrt();
            (qa, qu, qv, quxv)
        };

        let inv_l = if SAME_LC {
            F64x4::splat(lc0.inv_l_anc)
        } else {
            F64x4::new(lc0.inv_l_anc, lc1.inv_l_anc, lc2.inv_l_anc, lc3.inv_l_anc)
        };
        let inv_l2 = inv_l.vmul(inv_l);
        for idx in 0..m_non_anc {
            if !lc0.any_anc_moved && !lc0.non_anc_moved_inline[idx] {
                if SAME_LC {
                    if !prev_hit {
                        let t0 = lc0.rest_node_tgt_inline[idx];
                        s.jac.na_tgt[idx] = [F64x4::splat(t0[0]), F64x4::splat(t0[1]), F64x4::splat(t0[2])];
                    }
                } else {
                    let (t0, t1, t2, t3) = (
                        lc0.rest_node_tgt_inline[idx],
                        lc1.rest_node_tgt_inline[idx],
                        lc2.rest_node_tgt_inline[idx],
                        lc3.rest_node_tgt_inline[idx],
                    );
                    s.jac.na_tgt[idx] = [
                        F64x4::new(t0[0], t1[0], t2[0], t3[0]),
                        F64x4::new(t0[1], t1[1], t2[1], t3[1]),
                        F64x4::new(t0[2], t1[2], t2[2], t3[2]),
                    ];
                }
            } else {
                let nid = usize::from(lc0.non_anc_inline[idx]) & 7;
                let qd = sub3_x4([s.st.qx[nid], s.st.qy[nid], s.st.qz[nid]], qa);
                s.jac.na_tgt[idx] = [
                    dot3_x4(qd, qu).vmul(inv_l),
                    dot3_x4(qd, qv).vmul(inv_l),
                    dot3_x4(qd, quxv).vmul(inv_l2),
                ];
            }
        }
        crate::simd4::vzeroupper_after_ptr_win64(s as *const LeggedQuadScratch);
    }

    #[cold]
    #[inline(never)]
    pub(super) unsafe fn transpose_legged_ik_from_scalar_x4(
        m_non_anc: usize,
        s: &mut LeggedQuadScratch,
    ) {
        let m_non_anc = m_non_anc.min(MAX_NON_ANC);
        for k in 0..3 {
            core::ptr::write(
                (&mut s.jac.anc_len[k].0 as *mut std::arch::x86_64::__m256d).cast::<[f64; 4]>(),
                [
                    s.ik.q_anc_len[0][k],
                    s.ik.q_anc_len[1][k],
                    s.ik.q_anc_len[2][k],
                    s.ik.q_anc_len[3][k],
                ],
            );
        }
        let qt = &s.ik.q_node_tgt;
        for idx in 0..m_non_anc {
            let [d0, d1, d2] = &mut s.jac.na_tgt[idx];
            core::ptr::write(
                (&mut d0.0 as *mut std::arch::x86_64::__m256d).cast::<[f64; 4]>(),
                [qt[0][idx][0], qt[1][idx][0], qt[2][idx][0], qt[3][idx][0]],
            );
            core::ptr::write(
                (&mut d1.0 as *mut std::arch::x86_64::__m256d).cast::<[f64; 4]>(),
                [qt[0][idx][1], qt[1][idx][1], qt[2][idx][1], qt[3][idx][1]],
            );
            core::ptr::write(
                (&mut d2.0 as *mut std::arch::x86_64::__m256d).cast::<[f64; 4]>(),
                [qt[0][idx][2], qt[1][idx][2], qt[2][idx][2], qt[3][idx][2]],
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn step_legged_na_sweep_x4<const M_NA: usize>(
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        h_v: F64x4,
        jac: &LeggedJacBuf,
        st: &mut LeggedDynBuf,
    ) {
        let mut va = [st.vx[a_anc], st.vy[a_anc], st.vz[a_anc]];
        for idx in 0..core::hint::black_box(M_NA).min(MAX_NON_ANC) {
            let jac = core::hint::black_box(jac);
            let i = usize::from(jac.na_node[idx]) & 7;
            let row = core::hint::black_box(&jac.na[idx]);
            let mut vi = [st.vx[i], st.vy[i], st.vz[i]];
            {
                let dl1 = {
                    let vb = [st.vx[b_anc], st.vy[b_anc], st.vz[b_anc]];
                    let jv1 = dot3_x4(jac.g1i, sub3_x4(vi, va))
                        .vadd(dot3_x4(row.dl, sub3_x4(vb, va)));
                    let old_l1 = st.na_lam[idx][0];
                    let dl1 = row.c[0]
                        .vadd(h_v.vmul(jv1))
                        .vadd(row.sref[0].vmul(old_l1))
                        .vmul(row.nid[0]);
                    st.na_lam[idx][0] = old_l1.vadd(dl1);
                    dl1
                };
                let si1 = jac.im_ih_arr[i].vmul(dl1);
                vi[0] = vi[0].vadd(jac.g1i[0].vmul(si1));
                vi[1] = vi[1].vadd(jac.g1i[1].vmul(si1));
                vi[2] = vi[2].vadd(jac.g1i[2].vmul(si1));
                let sb1 = jac.im_ih_arr[b_anc].vmul(dl1);
                st.vx[b_anc] = st.vx[b_anc].vadd(row.dl[0].vmul(sb1));
                st.vy[b_anc] = st.vy[b_anc].vadd(row.dl[1].vmul(sb1));
                st.vz[b_anc] = st.vz[b_anc].vadd(row.dl[2].vmul(sb1));
                let sa1 = jac.im_ih_arr[a_anc].vmul(dl1);
                va[0] = va[0].vsub(row.g1s[0].vmul(sa1));
                va[1] = va[1].vsub(row.g1s[1].vmul(sa1));
                va[2] = va[2].vsub(row.g1s[2].vmul(sa1));
            }
            {
                let jac = core::hint::black_box(jac);
                let row = core::hint::black_box(&jac.na[idx]);
                let dl2 = {
                    let vc = [st.vx[c_anc], st.vy[c_anc], st.vz[c_anc]];
                    let jv2 = dot3_x4(jac.g2i, sub3_x4(vi, va))
                        .vadd(dot3_x4(row.dl, sub3_x4(vc, va)));
                    let old_l2 = st.na_lam[idx][1];
                    let dl2 = row.c[1]
                        .vadd(h_v.vmul(jv2))
                        .vadd(row.sref[1].vmul(old_l2))
                        .vmul(row.nid[1]);
                    st.na_lam[idx][1] = old_l2.vadd(dl2);
                    dl2
                };
                let si2 = jac.im_ih_arr[i].vmul(dl2);
                vi[0] = vi[0].vadd(jac.g2i[0].vmul(si2));
                vi[1] = vi[1].vadd(jac.g2i[1].vmul(si2));
                vi[2] = vi[2].vadd(jac.g2i[2].vmul(si2));
                let sc2 = jac.im_ih_arr[c_anc].vmul(dl2);
                st.vx[c_anc] = st.vx[c_anc].vadd(row.dl[0].vmul(sc2));
                st.vy[c_anc] = st.vy[c_anc].vadd(row.dl[1].vmul(sc2));
                st.vz[c_anc] = st.vz[c_anc].vadd(row.dl[2].vmul(sc2));
                let sa2 = jac.im_ih_arr[a_anc].vmul(dl2);
                va[0] = va[0].vsub(row.g2s[0].vmul(sa2));
                va[1] = va[1].vsub(row.g2s[1].vmul(sa2));
                va[2] = va[2].vsub(row.g2s[2].vmul(sa2));
            }
            {
                let jac = core::hint::black_box(jac);
                let row = core::hint::black_box(&jac.na[idx]);
                let dl3 = {
                    let vb = [st.vx[b_anc], st.vy[b_anc], st.vz[b_anc]];
                    let vc = [st.vx[c_anc], st.vy[c_anc], st.vz[c_anc]];
                    let jv3 = dot3_x4(jac.g3i, sub3_x4(vi, va))
                        .vadd(dot3_x4(row.vxd, sub3_x4(vb, va)))
                        .vadd(dot3_x4(row.dxu, sub3_x4(vc, va)));
                    let old_l3 = st.na_lam[idx][2];
                    let dl3 = row.c[2]
                        .vadd(h_v.vmul(jv3))
                        .vadd(row.sref[2].vmul(old_l3))
                        .vmul(row.nid[2]);
                    st.na_lam[idx][2] = old_l3.vadd(dl3);
                    dl3
                };
                let si3 = jac.im_ih_arr[i].vmul(dl3);
                vi[0] = vi[0].vadd(jac.g3i[0].vmul(si3));
                vi[1] = vi[1].vadd(jac.g3i[1].vmul(si3));
                vi[2] = vi[2].vadd(jac.g3i[2].vmul(si3));
                let sb3 = jac.im_ih_arr[b_anc].vmul(dl3);
                st.vx[b_anc] = st.vx[b_anc].vadd(row.vxd[0].vmul(sb3));
                st.vy[b_anc] = st.vy[b_anc].vadd(row.vxd[1].vmul(sb3));
                st.vz[b_anc] = st.vz[b_anc].vadd(row.vxd[2].vmul(sb3));
                let sc3 = jac.im_ih_arr[c_anc].vmul(dl3);
                st.vx[c_anc] = st.vx[c_anc].vadd(row.dxu[0].vmul(sc3));
                st.vy[c_anc] = st.vy[c_anc].vadd(row.dxu[1].vmul(sc3));
                st.vz[c_anc] = st.vz[c_anc].vadd(row.dxu[2].vmul(sc3));
                let sa3 = jac.im_ih_arr[a_anc].vmul(dl3);
                va[0] = va[0].vsub(row.g3s[0].vmul(sa3));
                va[1] = va[1].vsub(row.g3s[1].vmul(sa3));
                va[2] = va[2].vsub(row.g3s[2].vmul(sa3));
            }
            st.vx[i] = vi[0];
            st.vy[i] = vi[1];
            st.vz[i] = vi[2];
        }
        st.vx[a_anc] = va[0];
        st.vy[a_anc] = va[1];
        st.vz[a_anc] = va[2];
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn step_legged_contacts_sweep_x4<const N: usize>(
        any_mu: bool,
        h_v: F64x4,
        mu_v: F64x4,
        mu_pos_mask: F64x4,
        cn_active_mask: &mut u8,
        ct_active_mask: &mut u8,
        jac: &LeggedJacBuf,
        st: &mut LeggedDynBuf,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let eps60 = F64x4::splat(1e-60);
        for i in 0..core::hint::black_box(N).min(INLINE_NODES) {
            let gi = jac.contact_g0[i].vadd(h_v.vmul(st.vz[i]));
            let old_ln = st.contact_lam_cn[i];
            let new_ln = old_ln.vsub(gi.vmul(jac.contact_m[i])).vmax(zero);
            let dln = new_ln.vsub(old_ln);
            let dln_nz = dln.vne(zero);
            let dln_m = dln_nz.movemask();
            let bit = 1u8 << (i & 7);
            if dln_m != 0 {
                let chosen_ln = if dln_m == 15 {
                    st.contact_lam_cn[i] = new_ln;
                    st.vz[i] = st.vz[i].vadd(jac.im_ih_arr[i].vmul(dln));
                    new_ln
                } else {
                    let chosen = F64x4::vselect(dln_nz, new_ln, old_ln);
                    st.contact_lam_cn[i] = chosen;
                    st.vz[i] = F64x4::vselect(
                        dln_nz,
                        st.vz[i].vadd(jac.im_ih_arr[i].vmul(dln)),
                        st.vz[i],
                    );
                    chosen
                };
                if chosen_ln.vgt(zero).movemask() != 0 {
                    *cn_active_mask |= bit;
                } else {
                    *cn_active_mask &= !bit;
                }
            }
            if any_mu && (dln_m != 0 || ((*cn_active_mask | *ct_active_mask) & bit) != 0) {
                let in_contact = new_ln.vgt(zero).vand(mu_pos_mask);
                let in_c_m = in_contact.movemask();
                if in_c_m == 15 {
                    let orig_vx = st.vx[i];
                    let orig_vy = st.vy[i];
                    let orig_ltx = st.contact_lam_ctx[i];
                    let orig_lty = st.contact_lam_cty[i];
                    let sc = jac.im_ih_arr[i];
                    let mh = jac.contact_mh[i];

                    let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
                    let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
                    let lim = mu_v.vmul(new_ln);
                    let tn2 = tx0.vmul(tx0).vadd(ty0.vmul(ty0));
                    let slip = tn2.vgt(lim.vmul(lim)).vand(tn2.vgt(eps60));
                    let (tx_c, ty_c) = if slip.movemask() != 0 {
                        let s = lim.vdiv(F64x4::vselect(slip, tn2, one).vsqrt());
                        (
                            F64x4::vselect(slip, tx0.vmul(s), tx0),
                            F64x4::vselect(slip, ty0.vmul(s), ty0),
                        )
                    } else {
                        (tx0, ty0)
                    };
                    let dtx = tx_c.vsub(orig_ltx);
                    let dty = ty_c.vsub(orig_lty);
                    st.vx[i] = orig_vx.vadd(sc.vmul(dtx));
                    st.vy[i] = orig_vy.vadd(sc.vmul(dty));
                    st.contact_lam_ctx[i] = tx_c;
                    st.contact_lam_cty[i] = ty_c;
                    if tx_c.vne(zero).vor(ty_c.vne(zero)).movemask() != 0 {
                        *ct_active_mask |= bit;
                    } else {
                        *ct_active_mask &= !bit;
                    }
                } else if in_c_m != 0 || (*ct_active_mask & bit) != 0 {
                    let has_ct = if (*ct_active_mask & bit) != 0 {
                        st.contact_lam_ctx[i]
                            .vne(zero)
                            .vor(st.contact_lam_cty[i].vne(zero))
                            .vand(mu_pos_mask)
                    } else {
                        zero
                    };
                    if in_c_m != 0 || has_ct.movemask() != 0 {
                        let orig_vx = st.vx[i];
                        let orig_vy = st.vy[i];
                        let orig_ltx = st.contact_lam_ctx[i];
                        let orig_lty = st.contact_lam_cty[i];
                        let sc = jac.im_ih_arr[i];
                        let mh = jac.contact_mh[i];

                        let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
                        let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
                        let lim = mu_v.vmul(new_ln);
                        let tn2 = tx0.vmul(tx0).vadd(ty0.vmul(ty0));
                        let slip = tn2.vgt(lim.vmul(lim)).vand(tn2.vgt(eps60));
                        let (tx_c, ty_c) = if slip.movemask() != 0 {
                            let s = lim.vdiv(F64x4::vselect(slip, tn2, one).vsqrt());
                            (
                                F64x4::vselect(slip, tx0.vmul(s), tx0),
                                F64x4::vselect(slip, ty0.vmul(s), ty0),
                            )
                        } else {
                            (tx0, ty0)
                        };
                        let dtx = tx_c.vsub(orig_ltx);
                        let dty = ty_c.vsub(orig_lty);
                        let vx_c = orig_vx.vadd(sc.vmul(dtx));
                        let vy_c = orig_vy.vadd(sc.vmul(dty));

                        let vx_r = orig_vx.vsub(sc.vmul(orig_ltx));
                        let vy_r = orig_vy.vsub(sc.vmul(orig_lty));

                        let vx_ro = F64x4::vselect(has_ct, vx_r, orig_vx);
                        let vy_ro = F64x4::vselect(has_ct, vy_r, orig_vy);
                        let ltx_ro = F64x4::vselect(has_ct, zero, orig_ltx);
                        let lty_ro = F64x4::vselect(has_ct, zero, orig_lty);

                        st.vx[i] = F64x4::vselect(in_contact, vx_c, vx_ro);
                        st.vy[i] = F64x4::vselect(in_contact, vy_c, vy_ro);
                        let ltx_new = F64x4::vselect(in_contact, tx_c, ltx_ro);
                        let lty_new = F64x4::vselect(in_contact, ty_c, lty_ro);
                        st.contact_lam_ctx[i] = ltx_new;
                        st.contact_lam_cty[i] = lty_new;
                        if ltx_new.vne(zero).vor(lty_new.vne(zero)).movemask() != 0 {
                            *ct_active_mask |= bit;
                        } else {
                            *ct_active_mask &= !bit;
                        }
                    } else {
                        *ct_active_mask &= !bit;
                    }
                }
            }
        }
        crate::simd4::vzeroupper_after_ptr_win64(st as *const LeggedDynBuf);
    }

    /// Non-ancestral NA quaternion sweeps on an aligned organism pair (`x8` registers).
    ///
    /// # Safety
    /// Caller must ensure `s_a` and `s_b` are distinct, valid, aligned pointers,
    /// `a_anc`, `b_anc`, `c_anc`, and `na_node[idx]` are `< INLINE_NODES`, and `M_NA <= MAX_NON_ANC`;
    /// `sysv64-unwind` preserves Rust unwinding semantics on `panic = "unwind"`.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn step_legged_na_sweep_x8<const M_NA: usize>(
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        h: f64,
        s_a: *mut LeggedQuadScratch,
        s_b: *mut LeggedQuadScratch,
    ) {
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;
        let h_v = F64x4::splat(h);
        let s_a = &mut *s_a;
        let s_b = &mut *s_b;
        let jac_a = &s_a.jac;
        let jac_b = &s_b.jac;
        let st_a = &mut s_a.st;
        let st_b = &mut s_b.st;

        macro_rules! na_row12_dl {
            ($st:expr, $jac:expr, $r:expr, $i:expr, $idx:expr, $col:expr, $g_i:ident, $other_anc:expr) => {{
                let va = [$st.vx[a_anc], $st.vy[a_anc], $st.vz[a_anc]];
                let vi = [$st.vx[$i], $st.vy[$i], $st.vz[$i]];
                let vo = [$st.vx[$other_anc], $st.vy[$other_anc], $st.vz[$other_anc]];
                let jv = dot3_x4($jac.$g_i, sub3_x4(vi, va))
                    .vadd(dot3_x4($r.dl, sub3_x4(vo, va)));
                let old_l = $st.na_lam[$idx][$col];
                let dl = $r.c[$col]
                    .vadd(h_v.vmul(jv))
                    .vadd($r.sref[$col].vmul(old_l))
                    .vmul($r.nid[$col]);
                $st.na_lam[$idx][$col] = old_l.vadd(dl);
                dl
            }};
        }

        macro_rules! na_row12_upd {
            ($st:expr, $jac:expr, $r:expr, $i:expr, $g_i:ident, $g_s:ident, $other_anc:expr, $dl:expr) => {{
                let si = $jac.im_ih_arr[$i].vmul($dl);
                $st.vx[$i] = $st.vx[$i].vadd($jac.$g_i[0].vmul(si));
                $st.vy[$i] = $st.vy[$i].vadd($jac.$g_i[1].vmul(si));
                $st.vz[$i] = $st.vz[$i].vadd($jac.$g_i[2].vmul(si));
                let so = $jac.im_ih_arr[$other_anc].vmul($dl);
                $st.vx[$other_anc] = $st.vx[$other_anc].vadd($r.dl[0].vmul(so));
                $st.vy[$other_anc] = $st.vy[$other_anc].vadd($r.dl[1].vmul(so));
                $st.vz[$other_anc] = $st.vz[$other_anc].vadd($r.dl[2].vmul(so));
                let sa = $jac.im_ih_arr[a_anc].vmul($dl);
                $st.vx[a_anc] = $st.vx[a_anc].vsub($r.$g_s[0].vmul(sa));
                $st.vy[a_anc] = $st.vy[a_anc].vsub($r.$g_s[1].vmul(sa));
                $st.vz[a_anc] = $st.vz[a_anc].vsub($r.$g_s[2].vmul(sa));
            }};
        }

        macro_rules! na_row3_dl {
            ($st:expr, $jac:expr, $r:expr, $i:expr, $idx:expr) => {{
                let va = [$st.vx[a_anc], $st.vy[a_anc], $st.vz[a_anc]];
                let vi = [$st.vx[$i], $st.vy[$i], $st.vz[$i]];
                let vb = [$st.vx[b_anc], $st.vy[b_anc], $st.vz[b_anc]];
                let vc = [$st.vx[c_anc], $st.vy[c_anc], $st.vz[c_anc]];
                let jv = dot3_x4($jac.g3i, sub3_x4(vi, va))
                    .vadd(dot3_x4($r.vxd, sub3_x4(vb, va)))
                    .vadd(dot3_x4($r.dxu, sub3_x4(vc, va)));
                let old_l = $st.na_lam[$idx][2];
                let dl = $r.c[2]
                    .vadd(h_v.vmul(jv))
                    .vadd($r.sref[2].vmul(old_l))
                    .vmul($r.nid[2]);
                $st.na_lam[$idx][2] = old_l.vadd(dl);
                dl
            }};
        }

        macro_rules! na_row3_upd {
            ($st:expr, $jac:expr, $r:expr, $i:expr, $dl:expr) => {{
                let si = $jac.im_ih_arr[$i].vmul($dl);
                $st.vx[$i] = $st.vx[$i].vadd($jac.g3i[0].vmul(si));
                $st.vy[$i] = $st.vy[$i].vadd($jac.g3i[1].vmul(si));
                $st.vz[$i] = $st.vz[$i].vadd($jac.g3i[2].vmul(si));
                let sb = $jac.im_ih_arr[b_anc].vmul($dl);
                $st.vx[b_anc] = $st.vx[b_anc].vadd($r.vxd[0].vmul(sb));
                $st.vy[b_anc] = $st.vy[b_anc].vadd($r.vxd[1].vmul(sb));
                $st.vz[b_anc] = $st.vz[b_anc].vadd($r.vxd[2].vmul(sb));
                let sc = $jac.im_ih_arr[c_anc].vmul($dl);
                $st.vx[c_anc] = $st.vx[c_anc].vadd($r.dxu[0].vmul(sc));
                $st.vy[c_anc] = $st.vy[c_anc].vadd($r.dxu[1].vmul(sc));
                $st.vz[c_anc] = $st.vz[c_anc].vadd($r.dxu[2].vmul(sc));
                let sa = $jac.im_ih_arr[a_anc].vmul($dl);
                $st.vx[a_anc] = $st.vx[a_anc].vsub($r.g3s[0].vmul(sa));
                $st.vy[a_anc] = $st.vy[a_anc].vsub($r.g3s[1].vmul(sa));
                $st.vz[a_anc] = $st.vz[a_anc].vsub($r.g3s[2].vmul(sa));
            }};
        }

        for idx in 0..core::hint::black_box(M_NA).min(MAX_NON_ANC) {
            let i = usize::from(jac_a.na_node[idx]) & 7;
            let ra = &jac_a.na[idx];
            let rb = &jac_b.na[idx];

            // Row 1: d . u / L
            let dl1_a = na_row12_dl!(st_a, jac_a, ra, i, idx, 0, g1i, b_anc);
            let dl1_b = na_row12_dl!(st_b, jac_b, rb, i, idx, 0, g1i, b_anc);
            na_row12_upd!(st_a, jac_a, ra, i, g1i, g1s, b_anc, dl1_a);
            na_row12_upd!(st_b, jac_b, rb, i, g1i, g1s, b_anc, dl1_b);

            // Row 2: d . v / L
            let dl2_a = na_row12_dl!(st_a, jac_a, ra, i, idx, 1, g2i, c_anc);
            let dl2_b = na_row12_dl!(st_b, jac_b, rb, i, idx, 1, g2i, c_anc);
            na_row12_upd!(st_a, jac_a, ra, i, g2i, g2s, c_anc, dl2_a);
            na_row12_upd!(st_b, jac_b, rb, i, g2i, g2s, c_anc, dl2_b);

            // Row 3: d . (u x v) / L^2
            let dl3_a = na_row3_dl!(st_a, jac_a, ra, i, idx);
            let dl3_b = na_row3_dl!(st_b, jac_b, rb, i, idx);
            na_row3_upd!(st_a, jac_a, ra, i, dl3_a);
            na_row3_upd!(st_b, jac_b, rb, i, dl3_b);
        }
        crate::simd4::vzeroupper_after_ptr_win64(s_b as *const LeggedQuadScratch);
    }

    /// Legged ground contact + friction sweeps on an aligned organism pair (`x8` registers).
    ///
    /// # Safety
    /// Caller must ensure `s_a`, `s_b`, and `masks` are mutually disjoint, valid, aligned
    /// pointers and `N <= INLINE_NODES`; `sysv64-unwind` preserves Rust unwinding on `panic = "unwind"`.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn step_legged_contacts_sweep_x8<const N: usize, const ALL_MU_POS: bool>(
        any_mu_flags: u8,
        h: f64,
        masks: *mut [u8; 4],
        s_a: *mut LeggedQuadScratch,
        s_b: *mut LeggedQuadScratch,
    ) {
        let any_mu_a = (any_mu_flags & 1) != 0;
        let any_mu_b = (any_mu_flags & 2) != 0;
        let h_v = F64x4::splat(h);
        let masks_ref = &mut *masks;
        let s_a = &mut *s_a;
        let s_b = &mut *s_b;
        let jac_a = &s_a.jac;
        let jac_b = &s_b.jac;
        let st_a = &mut s_a.st;
        let st_b = &mut s_b.st;
        let mu_v_a = jac_a.mu_v;
        let mu_pos_a = jac_a.mu_pos_mask;
        let mu_v_b = jac_b.mu_v;
        let mu_pos_b = jac_b.mu_pos_mask;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let eps60 = F64x4::splat(1e-60);
        let [mut cna, mut cta, mut cnb, mut ctb] = *masks_ref;
        macro_rules! contact_node_quad {
            ($i:expr, $bit:expr, $any_mu:expr, $mu_v:expr, $mu_pos:expr, $cn_mask:ident, $ct_mask:ident, $jac:expr, $st:expr) => {{
                let vz = $st.vz[$i];
                let gi = $jac.contact_g0[$i].vadd(h_v.vmul(vz));
                if (($cn_mask | $ct_mask) & $bit) != 0 || gi.vgt(zero).movemask() != 15 {
                    let old_ln = $st.contact_lam_cn[$i];
                    let new_ln = old_ln.vsub(gi.vmul($jac.contact_m[$i])).vmax(zero);
                    let dln = new_ln.vsub(old_ln);
                    let dln_nz = dln.vne(zero);
                    let dln_m = dln_nz.movemask();
                    if dln_m != 0 {
                        let chosen = if dln_m == 15 {
                            $st.contact_lam_cn[$i] = new_ln;
                            $st.vz[$i] = vz.vadd($jac.im_ih_arr[$i].vmul(dln));
                            new_ln
                        } else {
                            let c = F64x4::vselect(dln_nz, new_ln, old_ln);
                            $st.contact_lam_cn[$i] = c;
                            $st.vz[$i] = F64x4::vselect(
                                dln_nz,
                                vz.vadd($jac.im_ih_arr[$i].vmul(dln)),
                                vz,
                            );
                            c
                        };
                        if chosen.vgt(zero).movemask() != 0 {
                            $cn_mask |= $bit;
                        } else {
                            $cn_mask &= !$bit;
                        }
                    }
                    let act = dln_m != 0 || (($cn_mask | $ct_mask) & $bit) != 0;
                    let need_mu = if ALL_MU_POS { act } else { $any_mu && act };
                    if need_mu {
                        let in_contact = if ALL_MU_POS {
                            new_ln.vgt(zero)
                        } else {
                            new_ln.vgt(zero).vand($mu_pos)
                        };
                        let in_c_m = in_contact.movemask();
                        if in_c_m == 15 {
                            let orig_vx = $st.vx[$i];
                            let orig_vy = $st.vy[$i];
                            let orig_ltx = $st.contact_lam_ctx[$i];
                            let orig_lty = $st.contact_lam_cty[$i];
                            let sc = $jac.im_ih_arr[$i];
                            let mh = $jac.contact_mh[$i];
                            let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
                            let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
                            let lim = $mu_v.vmul(new_ln);
                            let tn2 = tx0.vmul(tx0).vadd(ty0.vmul(ty0));
                            let slip = tn2.vgt(lim.vmul(lim)).vand(tn2.vgt(eps60));
                            let (tx_c, ty_c) = if slip.movemask() != 0 {
                                let s = lim.vdiv(F64x4::vselect(slip, tn2, one).vsqrt());
                                (
                                    F64x4::vselect(slip, tx0.vmul(s), tx0),
                                    F64x4::vselect(slip, ty0.vmul(s), ty0),
                                )
                            } else {
                                (tx0, ty0)
                            };
                            let dtx = tx_c.vsub(orig_ltx);
                            let dty = ty_c.vsub(orig_lty);
                            $st.vx[$i] = orig_vx.vadd(sc.vmul(dtx));
                            $st.vy[$i] = orig_vy.vadd(sc.vmul(dty));
                            $st.contact_lam_ctx[$i] = tx_c;
                            $st.contact_lam_cty[$i] = ty_c;
                            if tx_c.vne(zero).vor(ty_c.vne(zero)).movemask() != 0 {
                                $ct_mask |= $bit;
                            } else {
                                $ct_mask &= !$bit;
                            }
                        } else if in_c_m != 0 || ($ct_mask & $bit) != 0 {
                            let has_ct = if ($ct_mask & $bit) != 0 {
                                $st.contact_lam_ctx[$i]
                                    .vne(zero)
                                    .vor($st.contact_lam_cty[$i].vne(zero))
                                    .vand($mu_pos)
                            } else {
                                zero
                            };
                            let release = in_contact.vandnot(has_ct);
                            let rel_m = release.movemask();
                            if in_c_m == 0 {
                                if rel_m != 0 {
                                    let orig_vx = $st.vx[$i];
                                    let orig_vy = $st.vy[$i];
                                    let orig_ltx = $st.contact_lam_ctx[$i];
                                    let orig_lty = $st.contact_lam_cty[$i];
                                    let sc = $jac.im_ih_arr[$i];
                                    $st.vx[$i] = F64x4::vselect(
                                        release,
                                        orig_vx.vsub(sc.vmul(orig_ltx)),
                                        orig_vx,
                                    );
                                    $st.vy[$i] = F64x4::vselect(
                                        release,
                                        orig_vy.vsub(sc.vmul(orig_lty)),
                                        orig_vy,
                                    );
                                    let ltx_new = F64x4::vselect(release, zero, orig_ltx);
                                    let lty_new = F64x4::vselect(release, zero, orig_lty);
                                    $st.contact_lam_ctx[$i] = ltx_new;
                                    $st.contact_lam_cty[$i] = lty_new;
                                    if ALL_MU_POS {
                                        $ct_mask &= !$bit;
                                    } else if ltx_new.vne(zero).vor(lty_new.vne(zero)).movemask() != 0 {
                                        $ct_mask |= $bit;
                                    } else {
                                        $ct_mask &= !$bit;
                                    }
                                } else {
                                    $ct_mask &= !$bit;
                                }
                            } else {
                                let orig_vx = $st.vx[$i];
                                let orig_vy = $st.vy[$i];
                                let orig_ltx = $st.contact_lam_ctx[$i];
                                let orig_lty = $st.contact_lam_cty[$i];
                                let sc = $jac.im_ih_arr[$i];
                                let mh = $jac.contact_mh[$i];
                                let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
                                let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
                                let lim = $mu_v.vmul(new_ln);
                                let tn2 = tx0.vmul(tx0).vadd(ty0.vmul(ty0));
                                let slip = tn2.vgt(lim.vmul(lim)).vand(tn2.vgt(eps60));
                                let (tx_c, ty_c) = if slip.movemask() != 0 {
                                    let s = lim.vdiv(F64x4::vselect(slip, tn2, one).vsqrt());
                                    (
                                        F64x4::vselect(slip, tx0.vmul(s), tx0),
                                        F64x4::vselect(slip, ty0.vmul(s), ty0),
                                    )
                                } else {
                                    (tx0, ty0)
                                };
                                let dtx = tx_c.vsub(orig_ltx);
                                let dty = ty_c.vsub(orig_lty);
                                let vx_c = orig_vx.vadd(sc.vmul(dtx));
                                let vy_c = orig_vy.vadd(sc.vmul(dty));
                                let (vx_ro, vy_ro, ltx_ro, lty_ro) = if rel_m != 0 {
                                    (
                                        F64x4::vselect(
                                            release,
                                            orig_vx.vsub(sc.vmul(orig_ltx)),
                                            orig_vx,
                                        ),
                                        F64x4::vselect(
                                            release,
                                            orig_vy.vsub(sc.vmul(orig_lty)),
                                            orig_vy,
                                        ),
                                        F64x4::vselect(release, zero, orig_ltx),
                                        F64x4::vselect(release, zero, orig_lty),
                                    )
                                } else {
                                    (orig_vx, orig_vy, orig_ltx, orig_lty)
                                };
                                $st.vx[$i] = F64x4::vselect(in_contact, vx_c, vx_ro);
                                $st.vy[$i] = F64x4::vselect(in_contact, vy_c, vy_ro);
                                let ltx_new = F64x4::vselect(in_contact, tx_c, ltx_ro);
                                let lty_new = F64x4::vselect(in_contact, ty_c, lty_ro);
                                $st.contact_lam_ctx[$i] = ltx_new;
                                $st.contact_lam_cty[$i] = lty_new;
                                if ltx_new.vne(zero).vor(lty_new.vne(zero)).movemask() != 0 {
                                    $ct_mask |= $bit;
                                } else {
                                    $ct_mask &= !$bit;
                                }
                            }
                        }
                    }
                }
            }};
        }

        for i in 0..core::hint::black_box(N).min(INLINE_NODES) {
            let bit = 1u8 << (i & 7);
            contact_node_quad!(i, bit, any_mu_a, mu_v_a, mu_pos_a, cna, cta, jac_a, st_a);
            contact_node_quad!(i, bit, any_mu_b, mu_v_b, mu_pos_b, cnb, ctb, jac_b, st_b);
        }
        *masks_ref = [cna, cta, cnb, ctb];
        crate::simd4::vzeroupper_after_ptr_win64(masks_ref as *const [u8; 4]);
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn step_legged_contacts_sweep_x8_mixed<const N: usize>(
        any_mu_flags: u8,
        h: f64,
        masks: *mut [u8; 4],
        s_a: *mut LeggedQuadScratch,
        s_b: *mut LeggedQuadScratch,
    ) {
        Self::step_legged_contacts_sweep_x8::<N, false>(
            any_mu_flags,
            h,
            masks,
            s_a,
            s_b,
        );
    }

    /// Coupled edge, anchor, NA, and contact XPBD sweeps on an aligned organism pair (`x8` registers).
    ///
    /// # Safety
    /// Internal `#[cfg(target_arch = "x86_64")]` Rust-only helper invoked solely from
    /// `step_legged_3d_oct_impl_avx2`; `sysv64-unwind` preserves Rust unwinding on `panic = "unwind"`.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn step_legged_sweeps_x8_const<
        const N: usize,
        const N_EDGES: usize,
        const M_NA: usize,
        const SWEEPS: usize,
        const PROF: bool,
    >(
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        any_mu_a: bool,
        any_mu_b: bool,
        compute_ns: bool,
        h: f64,
        pair: &mut [LeggedQuadScratch; 2],
        out_ns: &mut (F64x4, F64x4),
    ) {
        assert!(N <= INLINE_NODES && N_EDGES <= INLINE_NODES && M_NA <= MAX_NON_ANC);
        let zero = F64x4::splat(0.0);
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;
        assert!(a_anc != b_anc && a_anc != c_anc && b_anc != c_anc);
        #[cfg(debug_assertions)]
        {
            for idx in 0..M_NA {
                let ni_a = usize::from(pair[0].jac.na_node[idx]) & 7;
                let ni_b = usize::from(pair[1].jac.na_node[idx]) & 7;
                debug_assert!(ni_a == ni_b);
                debug_assert!(ni_a != a_anc && ni_a != b_anc && ni_a != c_anc);
                debug_assert!(ni_b != a_anc && ni_b != b_anc && ni_b != c_anc);
            }
            for k in 0..N_EDGES {
                debug_assert!(
                    pair[0].jac.edge_child[k] == pair[1].jac.edge_child[k]
                        && pair[0].jac.edge_parent[k] == pair[1].jac.edge_parent[k]
                );
                debug_assert!(
                    usize::from(pair[0].jac.edge_child[k]) & 7
                        != usize::from(pair[0].jac.edge_parent[k]) & 7
                );
            }
        }
        let h_v = F64x4::splat(h);
        let all_mu_pos =
            pair[0].jac.mu_pos_mask.vand(pair[1].jac.mu_pos_mask).movemask() == 15;
        let any_mu_flags = u8::from(any_mu_a) | (u8::from(any_mu_b) << 1);
        let mut c_masks = [0u8; 4];
        let mut sw_ea_ns = 0u64;
        let mut sw_na_ns = 0u64;
        let mut sw_ct_ns = 0u64;

        for _sw in 0..core::hint::black_box(SWEEPS) {
            let t0 = if PROF { Some(std::time::Instant::now()) } else { None };
            {
                let [s_a, s_b] = pair;
                let jac_a = &s_a.jac;
                let jac_b = &s_b.jac;
                let st_a = &mut s_a.st;
                let st_b = &mut s_b.st;

                for k in 0..N_EDGES {
                    let i = usize::from(jac_a.edge_child[k]) & 7;
                    let pi = usize::from(jac_a.edge_parent[k]) & 7;
                    debug_assert!(
                        jac_a.edge_child[k] == jac_b.edge_child[k]
                            && jac_a.edge_parent[k] == jac_b.edge_parent[k]
                    );
                    debug_assert_ne!(i, pi);

                    macro_rules! edge_step_half {
                        ($jac:expr, $st:expr) => {{
                            let ed = $jac.edge_dir[k];
                            let vxi = $st.vx[i];
                            let vyi = $st.vy[i];
                            let vzi = $st.vz[i];
                            let vxp = $st.vx[pi];
                            let vyp = $st.vy[pi];
                            let vzp = $st.vz[pi];
                            let dv = [vxi.vsub(vxp), vyi.vsub(vyp), vzi.vsub(vzp)];
                            let jv = dot3_x4(ed, dv);
                            let old_l = $st.edge_lam[k];
                            let dl = $jac.edge_c[k]
                                .vadd(h_v.vmul(jv))
                                .vadd($jac.edge_sref[k].vmul(old_l))
                                .vmul($jac.edge_neg_inv_den[k]);
                            $st.edge_lam[k] = old_l.vadd(dl);
                            let sci = $jac.im_ih_arr[i].vmul(dl);
                            let scp = $jac.im_ih_arr[pi].vmul(dl);
                            $st.vx[i] = vxi.vadd(ed[0].vmul(sci));
                            $st.vy[i] = vyi.vadd(ed[1].vmul(sci));
                            $st.vz[i] = vzi.vadd(ed[2].vmul(sci));
                            $st.vx[pi] = vxp.vsub(ed[0].vmul(scp));
                            $st.vy[pi] = vyp.vsub(ed[1].vmul(scp));
                            $st.vz[pi] = vzp.vsub(ed[2].vmul(scp));
                        }};
                    }
                    edge_step_half!(jac_a, st_a);
                    edge_step_half!(jac_b, st_b);
                }

                macro_rules! anc_step_x8 {
                    ($idx_a:expr, $ia:expr, $ib:expr) => {{
                        macro_rules! anc_step_half {
                            ($jac:expr, $st:expr) => {{
                                let ad = $jac.anc_dir[$idx_a];
                                let va = [$st.vx[$ia], $st.vy[$ia], $st.vz[$ia]];
                                let vb = [$st.vx[$ib], $st.vy[$ib], $st.vz[$ib]];
                                let jv = dot3_x4(
                                    ad,
                                    [vb[0].vsub(va[0]), vb[1].vsub(va[1]), vb[2].vsub(va[2])],
                                );
                                let old_l = $st.anc_lam[$idx_a];
                                let dl = $jac.anc_c[$idx_a]
                                    .vadd(h_v.vmul(jv))
                                    .vadd($jac.anc_sref[$idx_a].vmul(old_l))
                                    .vmul($jac.anc_neg_inv_den[$idx_a]);
                                $st.anc_lam[$idx_a] = old_l.vadd(dl);
                                let scb = $jac.im_ih_arr[$ib].vmul(dl);
                                let sca = $jac.im_ih_arr[$ia].vmul(dl);
                                $st.vx[$ib] = vb[0].vadd(ad[0].vmul(scb));
                                $st.vy[$ib] = vb[1].vadd(ad[1].vmul(scb));
                                $st.vz[$ib] = vb[2].vadd(ad[2].vmul(scb));
                                $st.vx[$ia] = va[0].vsub(ad[0].vmul(sca));
                                $st.vy[$ia] = va[1].vsub(ad[1].vmul(sca));
                                $st.vz[$ia] = va[2].vsub(ad[2].vmul(sca));
                            }};
                        }
                        anc_step_half!(jac_a, st_a);
                        anc_step_half!(jac_b, st_b);
                    }};
                }
                anc_step_x8!(0, a_anc, b_anc);
                anc_step_x8!(1, a_anc, c_anc);
                anc_step_x8!(2, b_anc, c_anc);
            }

            let t1 = if let Some(s0) = t0 {
                let now = std::time::Instant::now();
                sw_ea_ns += now.saturating_duration_since(s0).as_nanos() as u64;
                Some(now)
            } else {
                None
            };
            {
                let [s_a, s_b] = pair;
                let s_a_ptr: *mut LeggedQuadScratch = s_a;
                let s_b_ptr: *mut LeggedQuadScratch = s_b;
                // SAFETY: `s_a_ptr` and `s_b_ptr` are distinct elements of `pair`, all ancestor/NA indices
                // are validated above and masked `& 7`, and `M_NA <= MAX_NON_ANC`.
                Self::step_legged_na_sweep_x8::<M_NA>(
                    a_anc, b_anc, c_anc, h, s_a_ptr, s_b_ptr,
                );
            }
            let t2 = if let Some(s1) = t1 {
                let now = std::time::Instant::now();
                sw_na_ns += now.saturating_duration_since(s1).as_nanos() as u64;
                Some(now)
            } else {
                None
            };
            {
                let [s_a, s_b] = pair;
                let s_a_ptr: *mut LeggedQuadScratch = s_a;
                let s_b_ptr: *mut LeggedQuadScratch = s_b;
                let masks_ptr = core::ptr::addr_of_mut!(c_masks);
                if all_mu_pos {
                    // SAFETY: `s_a_ptr`, `s_b_ptr`, and stack `masks_ptr` are disjoint aligned pointers
                    // and `N <= INLINE_NODES` is asserted above.
                    Self::step_legged_contacts_sweep_x8::<N, true>(
                        3, h, masks_ptr, s_a_ptr, s_b_ptr,
                    );
                } else {
                    Self::step_legged_contacts_sweep_x8_mixed::<N>(
                        any_mu_flags,
                        h,
                        masks_ptr,
                        s_a_ptr,
                        s_b_ptr,
                    );
                }
            }
            if let Some(s2) = t2 {
                sw_ct_ns += s2.elapsed().as_nanos() as u64;
            }
        }

        if PROF {
            pair[0].prof_sw_edge_anc_ns += sw_ea_ns;
            pair[0].prof_sw_na_ns += sw_na_ns;
            pair[0].prof_sw_contact_ns += sw_ct_ns;
        }
        if compute_ns {
            let [s_a, s_b] = pair;
            let mut ns_a = zero;
            let mut ns_b = zero;
            for i in 0..N {
                ns_a = ns_a.vadd(s_a.st.contact_lam_cn[i]);
                ns_b = ns_b.vadd(s_b.st.contact_lam_cn[i]);
            }
            *out_ns = (ns_a, ns_b);
        }
        crate::simd4::vzeroupper_after_ptr_win64(out_ns as *const (F64x4, F64x4));
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn step_legged_sweeps_x4_const<
        const N: usize,
        const N_EDGES: usize,
        const M_NA: usize,
        const SWEEPS: usize,
    >(
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        any_mu: bool,
        h_v: F64x4,
        mu_v: F64x4,
        mu_pos_mask: F64x4,
        jac: &LeggedJacBuf,
        st: &mut LeggedDynBuf,
        out_ns: &mut F64x4,
    ) {
        assert!(N <= INLINE_NODES && N_EDGES <= INLINE_NODES && M_NA <= MAX_NON_ANC);
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;
        assert!(a_anc != b_anc && a_anc != c_anc && b_anc != c_anc);
        for idx in 0..M_NA {
            let ni = usize::from(jac.na_node[idx]) & 7;
            assert!(ni != a_anc && ni != b_anc && ni != c_anc);
        }
        let zero = F64x4::splat(0.0);
        let mut ct_active_mask: u8 = 0;
        let mut cn_active_mask: u8 = 0;

        for _sw in 0..core::hint::black_box(SWEEPS) {
            let jac = core::hint::black_box(jac);
            for k in 0..N_EDGES {
                let i = usize::from(jac.edge_child[k]) & 7;
                let pi = usize::from(jac.edge_parent[k]) & 7;
                let ed = jac.edge_dir[k];
                let dv = [
                    st.vx[i].vsub(st.vx[pi]),
                    st.vy[i].vsub(st.vy[pi]),
                    st.vz[i].vsub(st.vz[pi]),
                ];
                let jv = dot3_x4(ed, dv);
                let old_lam = st.edge_lam[k];
                let dl = jac.edge_c[k]
                    .vadd(h_v.vmul(jv))
                    .vadd(jac.edge_sref[k].vmul(old_lam))
                    .vmul(jac.edge_neg_inv_den[k]);
                st.edge_lam[k] = old_lam.vadd(dl);
                let sci = jac.im_ih_arr[i].vmul(dl);
                let scp = jac.im_ih_arr[pi].vmul(dl);
                st.vx[i] = st.vx[i].vadd(ed[0].vmul(sci));
                st.vy[i] = st.vy[i].vadd(ed[1].vmul(sci));
                st.vz[i] = st.vz[i].vadd(ed[2].vmul(sci));
                st.vx[pi] = st.vx[pi].vsub(ed[0].vmul(scp));
                st.vy[pi] = st.vy[pi].vsub(ed[1].vmul(scp));
                st.vz[pi] = st.vz[pi].vsub(ed[2].vmul(scp));
            }

            let mut va = [st.vx[a_anc], st.vy[a_anc], st.vz[a_anc]];
            {
                macro_rules! anc_step_a_x4 {
                    ($idx_a:expr, $ib_idx:expr) => {{
                        let ad = jac.anc_dir[$idx_a];
                        let dv = [
                            st.vx[$ib_idx].vsub(va[0]),
                            st.vy[$ib_idx].vsub(va[1]),
                            st.vz[$ib_idx].vsub(va[2]),
                        ];
                        let jv = dot3_x4(ad, dv);
                        let old_lam = st.anc_lam[$idx_a];
                        let dl = jac.anc_c[$idx_a]
                            .vadd(h_v.vmul(jv))
                            .vadd(jac.anc_sref[$idx_a].vmul(old_lam))
                            .vmul(jac.anc_neg_inv_den[$idx_a]);
                        st.anc_lam[$idx_a] = old_lam.vadd(dl);
                        let scb = jac.im_ih_arr[$ib_idx].vmul(dl);
                        let sca = jac.im_ih_arr[a_anc].vmul(dl);
                        st.vx[$ib_idx] = st.vx[$ib_idx].vadd(ad[0].vmul(scb));
                        st.vy[$ib_idx] = st.vy[$ib_idx].vadd(ad[1].vmul(scb));
                        st.vz[$ib_idx] = st.vz[$ib_idx].vadd(ad[2].vmul(scb));
                        va[0] = va[0].vsub(ad[0].vmul(sca));
                        va[1] = va[1].vsub(ad[1].vmul(sca));
                        va[2] = va[2].vsub(ad[2].vmul(sca));
                    }};
                }
                anc_step_a_x4!(0, b_anc);
                anc_step_a_x4!(1, c_anc);
                {
                    let ad = jac.anc_dir[2];
                    let dv = [
                        st.vx[c_anc].vsub(st.vx[b_anc]),
                        st.vy[c_anc].vsub(st.vy[b_anc]),
                        st.vz[c_anc].vsub(st.vz[b_anc]),
                    ];
                    let jv = dot3_x4(ad, dv);
                    let old_lam = st.anc_lam[2];
                    let dl = jac.anc_c[2]
                        .vadd(h_v.vmul(jv))
                        .vadd(jac.anc_sref[2].vmul(old_lam))
                        .vmul(jac.anc_neg_inv_den[2]);
                    st.anc_lam[2] = old_lam.vadd(dl);
                    let scb = jac.im_ih_arr[c_anc].vmul(dl);
                    let sca = jac.im_ih_arr[b_anc].vmul(dl);
                    st.vx[c_anc] = st.vx[c_anc].vadd(ad[0].vmul(scb));
                    st.vy[c_anc] = st.vy[c_anc].vadd(ad[1].vmul(scb));
                    st.vz[c_anc] = st.vz[c_anc].vadd(ad[2].vmul(scb));
                    st.vx[b_anc] = st.vx[b_anc].vsub(ad[0].vmul(sca));
                    st.vy[b_anc] = st.vy[b_anc].vsub(ad[1].vmul(sca));
                    st.vz[b_anc] = st.vz[b_anc].vsub(ad[2].vmul(sca));
                }
            }
            st.vx[a_anc] = va[0];
            st.vy[a_anc] = va[1];
            st.vz[a_anc] = va[2];

            Self::step_legged_na_sweep_x4::<M_NA>(a_anc, b_anc, c_anc, h_v, jac, st);
            Self::step_legged_contacts_sweep_x4::<N>(
                any_mu,
                h_v,
                mu_v,
                mu_pos_mask,
                &mut cn_active_mask,
                &mut ct_active_mask,
                jac,
                st,
            );
        }

        let mut normal_sum = zero;
        for i in 0..N {
            normal_sum = normal_sum.vadd(st.contact_lam_cn[i]);
        }
        *out_ns = normal_sum;
        crate::simd4::vzeroupper_after_ptr_win64(out_ns as *const F64x4);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn step_legged_sweeps_x4(
        sweeps: usize,
        n: usize,
        n_edges: usize,
        m_non_anc: usize,
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        anc_ia: [u8; 3],
        anc_ib: [u8; 3],
        any_mu: bool,
        h_v: F64x4,
        mu_v: F64x4,
        mu_pos_mask: F64x4,
        jac: &LeggedJacBuf,
        st: &mut LeggedDynBuf,
        out_ns: &mut F64x4,
    ) {
        let n = n.min(INLINE_NODES);
        let n_edges = n_edges.min(INLINE_NODES);
        let m_non_anc = m_non_anc.min(MAX_NON_ANC);
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let eps60 = F64x4::splat(1e-60);
        let mut ct_active_mask: u8 = 0;
        let mut cn_active_mask: u8 = 0;

        for _sw in 0..sweeps {
            for k in 0..n_edges {
                let i = usize::from(jac.edge_child[k]) & 7;
                let pi = usize::from(jac.edge_parent[k]) & 7;
                let ed = jac.edge_dir[k];
                let dv = [
                    st.vx[i].vsub(st.vx[pi]),
                    st.vy[i].vsub(st.vy[pi]),
                    st.vz[i].vsub(st.vz[pi]),
                ];
                let jv = dot3_x4(ed, dv);
                let old_lam = st.edge_lam[k];
                let dl = jac.edge_c[k]
                    .vadd(h_v.vmul(jv))
                    .vadd(jac.edge_sref[k].vmul(old_lam))
                    .vmul(jac.edge_neg_inv_den[k]);
                st.edge_lam[k] = old_lam.vadd(dl);
                let sci = jac.im_ih_arr[i].vmul(dl);
                let scp = jac.im_ih_arr[pi].vmul(dl);
                st.vx[i] = st.vx[i].vadd(ed[0].vmul(sci));
                st.vy[i] = st.vy[i].vadd(ed[1].vmul(sci));
                st.vz[i] = st.vz[i].vadd(ed[2].vmul(sci));
                st.vx[pi] = st.vx[pi].vsub(ed[0].vmul(scp));
                st.vy[pi] = st.vy[pi].vsub(ed[1].vmul(scp));
                st.vz[pi] = st.vz[pi].vsub(ed[2].vmul(scp));
            }

            for idx_a in 0..3 {
                let ia = usize::from(anc_ia[idx_a]) & 7;
                let ib = usize::from(anc_ib[idx_a]) & 7;
                let ad = jac.anc_dir[idx_a];
                let dv = [
                    st.vx[ib].vsub(st.vx[ia]),
                    st.vy[ib].vsub(st.vy[ia]),
                    st.vz[ib].vsub(st.vz[ia]),
                ];
                let jv = dot3_x4(ad, dv);
                let old_lam = st.anc_lam[idx_a];
                let dl = jac.anc_c[idx_a]
                    .vadd(h_v.vmul(jv))
                    .vadd(jac.anc_sref[idx_a].vmul(old_lam))
                    .vmul(jac.anc_neg_inv_den[idx_a]);
                st.anc_lam[idx_a] = old_lam.vadd(dl);
                let scb = jac.im_ih_arr[ib].vmul(dl);
                let sca = jac.im_ih_arr[ia].vmul(dl);
                st.vx[ib] = st.vx[ib].vadd(ad[0].vmul(scb));
                st.vy[ib] = st.vy[ib].vadd(ad[1].vmul(scb));
                st.vz[ib] = st.vz[ib].vadd(ad[2].vmul(scb));
                st.vx[ia] = st.vx[ia].vsub(ad[0].vmul(sca));
                st.vy[ia] = st.vy[ia].vsub(ad[1].vmul(sca));
                st.vz[ia] = st.vz[ia].vsub(ad[2].vmul(sca));
            }

            for idx in 0..m_non_anc {
                let i = usize::from(jac.na_node[idx]) & 7;
                let row = core::hint::black_box(&jac.na[idx]);
                {
                    let g1i = jac.g1i;
                    let va = [st.vx[a_anc], st.vy[a_anc], st.vz[a_anc]];
                    let vb = [st.vx[b_anc], st.vy[b_anc], st.vz[b_anc]];
                    let vi = [st.vx[i], st.vy[i], st.vz[i]];
                    let jv1 = dot3_x4(g1i, sub3_x4(vi, va))
                        .vadd(dot3_x4(row.dl, sub3_x4(vb, va)));
                    let old_l1 = st.na_lam[idx][0];
                    let dl1 = row.c[0]
                        .vadd(h_v.vmul(jv1))
                        .vadd(row.sref[0].vmul(old_l1))
                        .vmul(row.nid[0]);
                    st.na_lam[idx][0] = old_l1.vadd(dl1);
                    let si1 = jac.im_ih_arr[i].vmul(dl1);
                    st.vx[i] = st.vx[i].vadd(g1i[0].vmul(si1));
                    st.vy[i] = st.vy[i].vadd(g1i[1].vmul(si1));
                    st.vz[i] = st.vz[i].vadd(g1i[2].vmul(si1));
                    let sb1 = jac.im_ih_arr[b_anc].vmul(dl1);
                    st.vx[b_anc] = st.vx[b_anc].vadd(row.dl[0].vmul(sb1));
                    st.vy[b_anc] = st.vy[b_anc].vadd(row.dl[1].vmul(sb1));
                    st.vz[b_anc] = st.vz[b_anc].vadd(row.dl[2].vmul(sb1));
                    let sa1 = jac.im_ih_arr[a_anc].vmul(dl1);
                    st.vx[a_anc] = st.vx[a_anc].vsub(g1i[0].vadd(row.dl[0]).vmul(sa1));
                    st.vy[a_anc] = st.vy[a_anc].vsub(g1i[1].vadd(row.dl[1]).vmul(sa1));
                    st.vz[a_anc] = st.vz[a_anc].vsub(g1i[2].vadd(row.dl[2]).vmul(sa1));
                }
                {
                    let g2i = jac.g2i;
                    let va = [st.vx[a_anc], st.vy[a_anc], st.vz[a_anc]];
                    let vc = [st.vx[c_anc], st.vy[c_anc], st.vz[c_anc]];
                    let vi = [st.vx[i], st.vy[i], st.vz[i]];
                    let jv2 = dot3_x4(g2i, sub3_x4(vi, va))
                        .vadd(dot3_x4(row.dl, sub3_x4(vc, va)));
                    let old_l2 = st.na_lam[idx][1];
                    let dl2 = row.c[1]
                        .vadd(h_v.vmul(jv2))
                        .vadd(row.sref[1].vmul(old_l2))
                        .vmul(row.nid[1]);
                    st.na_lam[idx][1] = old_l2.vadd(dl2);
                    let si2 = jac.im_ih_arr[i].vmul(dl2);
                    st.vx[i] = st.vx[i].vadd(g2i[0].vmul(si2));
                    st.vy[i] = st.vy[i].vadd(g2i[1].vmul(si2));
                    st.vz[i] = st.vz[i].vadd(g2i[2].vmul(si2));
                    let sc2 = jac.im_ih_arr[c_anc].vmul(dl2);
                    st.vx[c_anc] = st.vx[c_anc].vadd(row.dl[0].vmul(sc2));
                    st.vy[c_anc] = st.vy[c_anc].vadd(row.dl[1].vmul(sc2));
                    st.vz[c_anc] = st.vz[c_anc].vadd(row.dl[2].vmul(sc2));
                    let sa2 = jac.im_ih_arr[a_anc].vmul(dl2);
                    st.vx[a_anc] = st.vx[a_anc].vsub(g2i[0].vadd(row.dl[0]).vmul(sa2));
                    st.vy[a_anc] = st.vy[a_anc].vsub(g2i[1].vadd(row.dl[1]).vmul(sa2));
                    st.vz[a_anc] = st.vz[a_anc].vsub(g2i[2].vadd(row.dl[2]).vmul(sa2));
                }
                {
                    let g3i = jac.g3i;
                    let va = [st.vx[a_anc], st.vy[a_anc], st.vz[a_anc]];
                    let vb = [st.vx[b_anc], st.vy[b_anc], st.vz[b_anc]];
                    let vc = [st.vx[c_anc], st.vy[c_anc], st.vz[c_anc]];
                    let vi = [st.vx[i], st.vy[i], st.vz[i]];
                    let jv3 = dot3_x4(g3i, sub3_x4(vi, va))
                        .vadd(dot3_x4(row.vxd, sub3_x4(vb, va)))
                        .vadd(dot3_x4(row.dxu, sub3_x4(vc, va)));
                    let old_l3 = st.na_lam[idx][2];
                    let dl3 = row.c[2]
                        .vadd(h_v.vmul(jv3))
                        .vadd(row.sref[2].vmul(old_l3))
                        .vmul(row.nid[2]);
                    st.na_lam[idx][2] = old_l3.vadd(dl3);
                    let si3 = jac.im_ih_arr[i].vmul(dl3);
                    st.vx[i] = st.vx[i].vadd(g3i[0].vmul(si3));
                    st.vy[i] = st.vy[i].vadd(g3i[1].vmul(si3));
                    st.vz[i] = st.vz[i].vadd(g3i[2].vmul(si3));
                    let sb3 = jac.im_ih_arr[b_anc].vmul(dl3);
                    st.vx[b_anc] = st.vx[b_anc].vadd(row.vxd[0].vmul(sb3));
                    st.vy[b_anc] = st.vy[b_anc].vadd(row.vxd[1].vmul(sb3));
                    st.vz[b_anc] = st.vz[b_anc].vadd(row.vxd[2].vmul(sb3));
                    let sc3 = jac.im_ih_arr[c_anc].vmul(dl3);
                    st.vx[c_anc] = st.vx[c_anc].vadd(row.dxu[0].vmul(sc3));
                    st.vy[c_anc] = st.vy[c_anc].vadd(row.dxu[1].vmul(sc3));
                    st.vz[c_anc] = st.vz[c_anc].vadd(row.dxu[2].vmul(sc3));
                    let sa3 = jac.im_ih_arr[a_anc].vmul(dl3);
                    st.vx[a_anc] = st.vx[a_anc].vsub(g3i[0].vadd(row.vxd[0]).vadd(row.dxu[0]).vmul(sa3));
                    st.vy[a_anc] = st.vy[a_anc].vsub(g3i[1].vadd(row.vxd[1]).vadd(row.dxu[1]).vmul(sa3));
                    st.vz[a_anc] = st.vz[a_anc].vsub(g3i[2].vadd(row.vxd[2]).vadd(row.dxu[2]).vmul(sa3));
                }
            }

            for i in 0..n {
                let gi = jac.contact_g0[i].vadd(h_v.vmul(st.vz[i]));
                let old_ln = st.contact_lam_cn[i];
                let new_ln = old_ln.vsub(gi.vmul(jac.contact_m[i])).vmax(zero);
                let dln = new_ln.vsub(old_ln);
                let dln_nz = dln.vne(zero);
                let dln_m = dln_nz.movemask();
                let bit = 1u8 << (i & 7);
                if dln_m != 0 {
                    let chosen_ln = if dln_m == 15 {
                        st.contact_lam_cn[i] = new_ln;
                        st.vz[i] = st.vz[i].vadd(jac.im_ih_arr[i].vmul(dln));
                        new_ln
                    } else {
                        let chosen = F64x4::vselect(dln_nz, new_ln, old_ln);
                        st.contact_lam_cn[i] = chosen;
                        st.vz[i] = F64x4::vselect(
                            dln_nz,
                            st.vz[i].vadd(jac.im_ih_arr[i].vmul(dln)),
                            st.vz[i],
                        );
                        chosen
                    };
                    if chosen_ln.vgt(zero).movemask() != 0 {
                        cn_active_mask |= bit;
                    } else {
                        cn_active_mask &= !bit;
                    }
                }
                if any_mu && (dln_m != 0 || ((cn_active_mask | ct_active_mask) & bit) != 0) {
                    let in_contact = new_ln.vgt(zero).vand(mu_pos_mask);
                    let in_c_m = in_contact.movemask();
                    if in_c_m == 15 {
                        let orig_vx = st.vx[i];
                        let orig_vy = st.vy[i];
                        let orig_ltx = st.contact_lam_ctx[i];
                        let orig_lty = st.contact_lam_cty[i];
                        let sc = jac.im_ih_arr[i];
                        let mh = jac.contact_mh[i];

                        let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
                        let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
                        let lim = mu_v.vmul(new_ln);
                        let tn2 = tx0.vmul(tx0).vadd(ty0.vmul(ty0));
                        let slip = tn2.vgt(lim.vmul(lim)).vand(tn2.vgt(eps60));
                        let (tx_c, ty_c) = if slip.movemask() != 0 {
                            let s = lim.vdiv(F64x4::vselect(slip, tn2, one).vsqrt());
                            (
                                F64x4::vselect(slip, tx0.vmul(s), tx0),
                                F64x4::vselect(slip, ty0.vmul(s), ty0),
                            )
                        } else {
                            (tx0, ty0)
                        };
                        let dtx = tx_c.vsub(orig_ltx);
                        let dty = ty_c.vsub(orig_lty);
                        st.vx[i] = orig_vx.vadd(sc.vmul(dtx));
                        st.vy[i] = orig_vy.vadd(sc.vmul(dty));
                        st.contact_lam_ctx[i] = tx_c;
                        st.contact_lam_cty[i] = ty_c;
                        if tx_c.vne(zero).vor(ty_c.vne(zero)).movemask() != 0 {
                            ct_active_mask |= bit;
                        } else {
                            ct_active_mask &= !bit;
                        }
                    } else if in_c_m != 0 || (ct_active_mask & bit) != 0 {
                        let has_ct = if (ct_active_mask & bit) != 0 {
                            st.contact_lam_ctx[i]
                                .vne(zero)
                                .vor(st.contact_lam_cty[i].vne(zero))
                                .vand(mu_pos_mask)
                        } else {
                            zero
                        };
                        if in_c_m != 0 || has_ct.movemask() != 0 {
                            let orig_vx = st.vx[i];
                            let orig_vy = st.vy[i];
                            let orig_ltx = st.contact_lam_ctx[i];
                            let orig_lty = st.contact_lam_cty[i];
                            let sc = jac.im_ih_arr[i];
                            let mh = jac.contact_mh[i];

                            let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
                            let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
                            let lim = mu_v.vmul(new_ln);
                            let tn2 = tx0.vmul(tx0).vadd(ty0.vmul(ty0));
                            let slip = tn2.vgt(lim.vmul(lim)).vand(tn2.vgt(eps60));
                            let (tx_c, ty_c) = if slip.movemask() != 0 {
                                let s = lim.vdiv(F64x4::vselect(slip, tn2, one).vsqrt());
                                (
                                    F64x4::vselect(slip, tx0.vmul(s), tx0),
                                    F64x4::vselect(slip, ty0.vmul(s), ty0),
                                )
                            } else {
                                (tx0, ty0)
                            };
                            let dtx = tx_c.vsub(orig_ltx);
                            let dty = ty_c.vsub(orig_lty);
                            let vx_c = orig_vx.vadd(sc.vmul(dtx));
                            let vy_c = orig_vy.vadd(sc.vmul(dty));

                            let vx_r = orig_vx.vsub(sc.vmul(orig_ltx));
                            let vy_r = orig_vy.vsub(sc.vmul(orig_lty));

                            let vx_ro = F64x4::vselect(has_ct, vx_r, orig_vx);
                            let vy_ro = F64x4::vselect(has_ct, vy_r, orig_vy);
                            let ltx_ro = F64x4::vselect(has_ct, zero, orig_ltx);
                            let lty_ro = F64x4::vselect(has_ct, zero, orig_lty);

                            st.vx[i] = F64x4::vselect(in_contact, vx_c, vx_ro);
                            st.vy[i] = F64x4::vselect(in_contact, vy_c, vy_ro);
                            let ltx_new = F64x4::vselect(in_contact, tx_c, ltx_ro);
                            let lty_new = F64x4::vselect(in_contact, ty_c, lty_ro);
                            st.contact_lam_ctx[i] = ltx_new;
                            st.contact_lam_cty[i] = lty_new;
                            if ltx_new.vne(zero).vor(lty_new.vne(zero)).movemask() != 0 {
                                ct_active_mask |= bit;
                            } else {
                                ct_active_mask &= !bit;
                            }
                        } else {
                            ct_active_mask &= !bit;
                        }
                    }
                }
            }
        }

        let mut normal_sum = zero;
        for i in 0..n {
            normal_sum = normal_sum.vadd(st.contact_lam_cn[i]);
        }
        *out_ns = normal_sum;
        unsafe { crate::simd4::vzeroupper_after_ptr_win64(out_ns as *const F64x4) };
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn build_legged_substep_jacobians_x4(
        n: usize,
        n_edges: usize,
        m_non_anc: usize,
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        anc_ia: [u8; 3],
        anc_ib: [u8; 3],
        inv_l: F64x4,
        inv_l2: F64x4,
        grav_h_v: F64x4,
        jac: &mut LeggedJacBuf,
        st: &mut LeggedDynBuf,
    ) {
        let n = n.min(INLINE_NODES);
        let n_edges = n_edges.min(INLINE_NODES);
        let m_non_anc = m_non_anc.min(MAX_NON_ANC);
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let eps15 = F64x4::splat(1e-15);

        for i in 0..n {
            st.vz[i] = st.vz[i].vsub(grav_h_v);
            let raw_g0 = st.pz[i].vsub(st.floor_z[i]);
            jac.contact_g0[i] = F64x4::vselect(raw_g0.vlt(zero), zero, raw_g0);
            st.contact_lam_cn[i] = zero;
            st.contact_lam_ctx[i] = zero;
            st.contact_lam_cty[i] = zero;
        }
        let mut edge_l = [zero; INLINE_NODES];
        let mut edge_mask = [zero; INLINE_NODES];
        let mut batch_len = [one; INLINE_NODES + 4];
        for ek in 0..n_edges {
            let i = usize::from(jac.edge_child[ek]) & 7;
            let pi = usize::from(jac.edge_parent[ek]) & 7;
            let dx = [
                st.px[i].vsub(st.px[pi]),
                st.py[i].vsub(st.py[pi]),
                st.pz[i].vsub(st.pz[pi]),
            ];
            let l = dot3_x4(dx, dx).vsqrt();
            let mask = l.vgt(eps15);
            jac.edge_dir[ek] = dx;
            edge_l[ek] = l;
            edge_mask[ek] = mask;
            let tgt = jac.edge_target[ek];
            jac.edge_c[ek] = F64x4::vselect(mask, l.vsub(tgt), tgt.vneg());
            st.edge_lam[ek] = zero;
            batch_len[ek] = F64x4::vselect(mask, l, one);
        }
        let mut n_um = 0usize;
        let mut um_aks = [0usize; 3];
        let mut um_mask = [zero; 3];
        for ak in 0..3 {
            let matched_ek = jac.anc_matched_ek[ak];
            if matched_ek == 255 {
                let ia = usize::from(anc_ia[ak]) & 7;
                let ib = usize::from(anc_ib[ak]) & 7;
                let dx = [
                    st.px[ib].vsub(st.px[ia]),
                    st.py[ib].vsub(st.py[ia]),
                    st.pz[ib].vsub(st.pz[ia]),
                ];
                let l = dot3_x4(dx, dx).vsqrt();
                let mask = l.vgt(eps15);
                jac.anc_dir[ak] = dx;
                let alen = jac.anc_len[ak];
                jac.anc_c[ak] = F64x4::vselect(mask, l.vsub(alen), alen.vneg());
                st.anc_lam[ak] = zero;
                if n_um < 3 {
                    um_aks[n_um] = ak;
                    um_mask[n_um] = mask;
                    let slot = (n_edges + n_um).min(11);
                    batch_len[slot] = F64x4::vselect(mask, l, one);
                    n_um += 1;
                }
            } else {
                let ek = usize::from(matched_ek) & 7;
                let l = edge_l[ek];
                let mask = edge_mask[ek];
                let alen = jac.anc_len[ak];
                jac.anc_c[ak] = F64x4::vselect(mask, l.vsub(alen), alen.vneg());
                st.anc_lam[ak] = zero;
            }
        }
        let total_inv = (n_edges + n_um).min(12);
        Self::montgomery_batch_inv_x4_inplace::<12>(&mut batch_len[..total_inv]);
        for ek in 0..n_edges {
            let mask = edge_mask[ek];
            let inv_len = batch_len[ek];
            let dx = jac.edge_dir[ek];
            jac.edge_dir[ek] = [
                F64x4::vselect(mask, dx[0].vmul(inv_len), one),
                F64x4::vselect(mask, dx[1].vmul(inv_len), zero),
                F64x4::vselect(mask, dx[2].vmul(inv_len), zero),
            ];
        }
        for ak in 0..3 {
            let matched_ek = jac.anc_matched_ek[ak];
            if matched_ek != 255 {
                jac.anc_dir[ak] = jac.edge_dir[usize::from(matched_ek) & 7];
            }
        }
        for u_i in 0..n_um.min(3) {
            let ak = um_aks[u_i];
            let mask = um_mask[u_i];
            let slot = (n_edges + u_i).min(11);
            let inv_len = batch_len[slot];
            let dx = jac.anc_dir[ak];
            jac.anc_dir[ak] = [
                F64x4::vselect(mask, dx[0].vmul(inv_len), one),
                F64x4::vselect(mask, dx[1].vmul(inv_len), zero),
                F64x4::vselect(mask, dx[2].vmul(inv_len), zero),
            ];
        }

        Self::build_legged_na_jac_dyn_x4(m_non_anc, a_anc, b_anc, c_anc, inv_l, inv_l2, jac, st);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn build_legged_na_jac_dyn_x4(
        m_non_anc: usize,
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        inv_l: F64x4,
        inv_l2: F64x4,
        jac: &mut LeggedJacBuf,
        st: &mut LeggedDynBuf,
    ) {
        let m_na = m_non_anc.min(MAX_NON_ANC);
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let xa = [st.px[a_anc], st.py[a_anc], st.pz[a_anc]];
        let xb = [st.px[b_anc], st.py[b_anc], st.pz[b_anc]];
        let xc = [st.px[c_anc], st.py[c_anc], st.pz[c_anc]];
        let u = sub3_x4(xb, xa);
        let v = sub3_x4(xc, xa);
        let uxv = cross3_x4(u, v);
        let g1i = scale3_x4(u, inv_l);
        let g2i = scale3_x4(v, inv_l);
        let g3i = scale3_x4(uxv, inv_l2);
        jac.g1i = g1i;
        jac.g2i = g2i;
        jac.g3i = g3i;
        let g1i2 = dot3_x4(g1i, g1i);
        let g2i2 = dot3_x4(g2i, g2i);
        let g3i2 = dot3_x4(g3i, g3i);
        let im_a = jac.im_arr[a_anc];
        let im_b = jac.im_arr[b_anc];
        let im_c = jac.im_arr[c_anc];
        let mut d_buf = [one; 3 * MAX_NON_ANC];
        for idx in 0..m_na {
            let i = usize::from(jac.na_node[idx]) & 7;
            let im_i = jac.im_arr[i];
            let d = sub3_x4([st.px[i], st.py[i], st.pz[i]], xa);
            let dl = scale3_x4(d, inv_l);
            let dl2 = dot3_x4(dl, dl);
            let vxd = scale3_x4(cross3_x4(v, d), inv_l2);
            let dxu = scale3_x4(cross3_x4(d, u), inv_l2);
            let tgt = jac.na_tgt[idx];
            let row = &mut jac.na[idx];
            row.dl = dl;
            row.vxd = vxd;
            row.dxu = dxu;
            let d0 = {
                let g1s = add3_x4(g1i, dl);
                row.g1s = g1s;
                let g1a = scale3_x4(g1s, neg_one);
                row.c[0] = dot3_x4(d, u).vmul(inv_l).vsub(tgt[0]);
                im_i.vmul(g1i2)
                    .vadd(im_b.vmul(dl2))
                    .vadd(im_a.vmul(dot3_x4(g1a, g1a)))
                    .vadd(row.sref[0])
            };
            let d1 = {
                let g2s = add3_x4(g2i, dl);
                row.g2s = g2s;
                let g2a = scale3_x4(g2s, neg_one);
                row.c[1] = dot3_x4(d, v).vmul(inv_l).vsub(tgt[1]);
                im_i.vmul(g2i2)
                    .vadd(im_c.vmul(dl2))
                    .vadd(im_a.vmul(dot3_x4(g2a, g2a)))
                    .vadd(row.sref[1])
            };
            let d2 = {
                row.c[2] = dot3_x4(d, uxv).vmul(inv_l2).vsub(tgt[2]);
                let g3s = add3_x4(add3_x4(g3i, vxd), dxu);
                row.g3s = g3s;
                let g3a = scale3_x4(g3s, neg_one);
                im_i.vmul(g3i2)
                    .vadd(im_b.vmul(dot3_x4(vxd, vxd)))
                    .vadd(im_c.vmul(dot3_x4(dxu, dxu)))
                    .vadd(im_a.vmul(dot3_x4(g3a, g3a)))
                    .vadd(row.sref[2])
            };
            d_buf[3 * idx] = d0;
            d_buf[3 * idx + 1] = d1;
            d_buf[3 * idx + 2] = d2;
            st.na_lam[idx] = [zero; 3];
        }
        Self::montgomery_batch_inv_x4_inplace::<{ 3 * MAX_NON_ANC }>(&mut d_buf[..3 * m_na]);
        for idx in 0..m_na {
            jac.na[idx].nid = [
                d_buf[3 * idx].vneg(),
                d_buf[3 * idx + 1].vneg(),
                d_buf[3 * idx + 2].vneg(),
            ];
        }
        crate::simd4::vzeroupper_after_ptr_win64(jac as *const LeggedJacBuf);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn fill_legged_na_jac_buf_x4<const M_NA: usize, const D_CAP: usize>(
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        jac: &mut LeggedJacBuf,
        st: &mut LeggedDynBuf,
        d_buf: &mut [F64x4; D_CAP],
    ) {
        let m_na = M_NA.min(D_CAP / 3).min(MAX_NON_ANC);
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;
        let zero = F64x4::splat(0.0);
        let inv_l = jac.inv_l;
        let inv_l2 = jac.inv_l2;
        let xa = [st.px[a_anc], st.py[a_anc], st.pz[a_anc]];
        let xb = [st.px[b_anc], st.py[b_anc], st.pz[b_anc]];
        let xc = [st.px[c_anc], st.py[c_anc], st.pz[c_anc]];
        let u = sub3_x4(xb, xa);
        let v = sub3_x4(xc, xa);
        let uxv = cross3_x4(u, v);
        let g1i = scale3_x4(u, inv_l);
        let g2i = scale3_x4(v, inv_l);
        let g3i = scale3_x4(uxv, inv_l2);
        jac.g1i = g1i;
        jac.g2i = g2i;
        jac.g3i = g3i;
        let g1i2 = dot3_x4(g1i, g1i);
        let g2i2 = dot3_x4(g2i, g2i);
        let g3i2 = dot3_x4(g3i, g3i);
        let im_a = jac.im_arr[a_anc];
        let im_b = jac.im_arr[b_anc];
        let im_c = jac.im_arr[c_anc];
        for idx in 0..m_na {
            let i = usize::from(jac.na_node[idx]) & 7;
            let im_i = jac.im_arr[i];
            let d = sub3_x4([st.px[i], st.py[i], st.pz[i]], xa);
            let dl = scale3_x4(d, inv_l);
            let dl2 = dot3_x4(dl, dl);
            let vxd = scale3_x4(cross3_x4(v, d), inv_l2);
            let dxu = scale3_x4(cross3_x4(d, u), inv_l2);
            let tgt = jac.na_tgt[idx];
            let row = &mut jac.na[idx];
            row.dl = dl;
            row.vxd = vxd;
            row.dxu = dxu;
            let d0 = {
                let g1s = add3_x4(g1i, dl);
                row.g1s = g1s;
                let c0 = dot3_x4(d, u).vmul(inv_l).vsub(tgt[0]);
                row.c[0] = c0;
                im_i.vmul(g1i2)
                    .vadd(im_b.vmul(dl2))
                    .vadd(im_a.vmul(dot3_x4(g1s, g1s)))
                    .vadd(row.sref[0])
            };
            let d1 = {
                let g2s = add3_x4(g2i, dl);
                row.g2s = g2s;
                let c1 = dot3_x4(d, v).vmul(inv_l).vsub(tgt[1]);
                row.c[1] = c1;
                im_i.vmul(g2i2)
                    .vadd(im_c.vmul(dl2))
                    .vadd(im_a.vmul(dot3_x4(g2s, g2s)))
                    .vadd(row.sref[1])
            };
            let d2 = {
                let g3s = add3_x4(add3_x4(g3i, vxd), dxu);
                row.g3s = g3s;
                let c2 = dot3_x4(d, uxv).vmul(inv_l2).vsub(tgt[2]);
                row.c[2] = c2;
                im_i.vmul(g3i2)
                    .vadd(im_b.vmul(dot3_x4(vxd, vxd)))
                    .vadd(im_c.vmul(dot3_x4(dxu, dxu)))
                    .vadd(im_a.vmul(dot3_x4(g3s, g3s)))
                    .vadd(row.sref[2])
            };
            d_buf[3 * idx] = d0;
            d_buf[3 * idx + 1] = d1;
            d_buf[3 * idx + 2] = d2;
            st.na_lam[idx] = [zero; 3];
        }
        crate::simd4::vzeroupper_after_ptr_win64(d_buf.as_ptr());
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn build_legged_na_jac_x8<const M_NA: usize, const D_CAP: usize>(
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        pair: &mut [LeggedQuadScratch; 2],
    ) {
        let m_na = M_NA.min(MAX_NON_ANC);
        assert!(m_na >= 1 && D_CAP >= 3 * m_na && D_CAP <= 3 * MAX_NON_ANC);
        let [s_a, s_b] = pair;
        Self::fill_legged_na_jac_buf_x4::<M_NA, { 3 * MAX_NON_ANC }>(
            a_anc, b_anc, c_anc, &mut s_a.jac, &mut s_a.st, &mut s_a.na_d_buf,
        );
        Self::fill_legged_na_jac_buf_x4::<M_NA, { 3 * MAX_NON_ANC }>(
            a_anc, b_anc, c_anc, &mut s_b.jac, &mut s_b.st, &mut s_b.na_d_buf,
        );
        montgomery_batch_inv_x4_dual_inline!(
            D_CAP,
            &mut s_a.na_d_buf[..3 * m_na],
            &mut s_b.na_d_buf[..3 * m_na]
        );
        for idx in 0..m_na {
            s_a.jac.na[idx].nid = [
                s_a.na_d_buf[3 * idx].vneg(),
                s_a.na_d_buf[3 * idx + 1].vneg(),
                s_a.na_d_buf[3 * idx + 2].vneg(),
            ];
            s_b.jac.na[idx].nid = [
                s_b.na_d_buf[3 * idx].vneg(),
                s_b.na_d_buf[3 * idx + 1].vneg(),
                s_b.na_d_buf[3 * idx + 2].vneg(),
            ];
        }
        crate::simd4::vzeroupper_after_ptr_win64(pair as *const [LeggedQuadScratch; 2]);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
    pub(super) unsafe extern "sysv64-unwind" fn load_legged_quad_inputs_x4<const SAME_LC: bool>(
        n: usize,
        m_non_anc: usize,
        compute_bounds: bool,
        prev_hit: bool,
        ms: &[(&Self, f64, f64, f64, f64, f64)],
        lcs: [&LeggedCache; 4],
        s: &mut LeggedQuadScratch,
        out: &mut core::mem::MaybeUninit<(usize, [(f64, f64, f64, f64); 4])>,
    ) {
        let k_len = ms.len();
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let eps18 = F64x4::splat(1e-18);

        if !(SAME_LC && prev_hit) {
            s.jac.inv_l = F64x4::new(s.ik.inv_l[0], s.ik.inv_l[1], s.ik.inv_l[2], s.ik.inv_l[3]);
            s.jac.inv_l2 = F64x4::new(s.ik.inv_l2[0], s.ik.inv_l2[1], s.ik.inv_l2[2], s.ik.inv_l2[3]);
        }
        let mu_v = F64x4::new(s.ik.mu[0], s.ik.mu[1], s.ik.mu[2], s.ik.mu[3]);
        s.jac.mu_v = mu_v;
        s.jac.grav_h_v = F64x4::new(s.ik.grav_h[0], s.ik.grav_h[1], s.ik.grav_h[2], s.ik.grav_h[3]);
        let gz_v = F64x4::new(s.ik.ground_z_m[0], s.ik.ground_z_m[1], s.ik.ground_z_m[2], s.ik.ground_z_m[3]);
        s.jac.gz_v = gz_v;
        let mu_pos_mask = mu_v.vgt(zero);
        s.jac.mu_pos_mask = mu_pos_mask;
        s.jac.any_mu = mu_pos_mask.movemask() != 0;

        let m0 = ms[0].0;
        let m1 = ms[1].0;
        let m2 = if k_len > 2 { ms[2].0 } else { m0 };
        let m3 = if k_len > 3 { ms[3].0 } else { m0 };
        let [lc0, lc1, lc2, lc3] = lcs;
        assert!(
            n <= INLINE_NODES
                && m_non_anc <= MAX_NON_ANC
                && lc0.inline_valid && lc1.inline_valid && lc2.inline_valid && lc3.inline_valid
                && m0.pos.len() >= n && m1.pos.len() >= n && m2.pos.len() >= n && m3.pos.len() >= n
                && m0.velocity.len() >= n && m1.velocity.len() >= n && m2.velocity.len() >= n && m3.velocity.len() >= n
                && m0.lengths.len() >= n && m1.lengths.len() >= n && m2.lengths.len() >= n && m3.lengths.len() >= n
                && m0.radii.len() >= n && m1.radii.len() >= n && m2.radii.len() >= n && m3.radii.len() >= n
                && (!compute_bounds || (m0.mass.len() >= n && m1.mass.len() >= n && m2.mass.len() >= n && m3.mass.len() >= n))
        );
        let (p0, p1, p2, p3) = (&m0.pos[..n], &m1.pos[..n], &m2.pos[..n], &m3.pos[..n]);
        let (v0, v1, v2, v3) = (&m0.velocity[..n], &m1.velocity[..n], &m2.velocity[..n], &m3.velocity[..n]);
        let (l0, l1, l2, l3) = (&m0.lengths[..n], &m1.lengths[..n], &m2.lengths[..n], &m3.lengths[..n]);
        let (r0, r1, r2, r3) = (&m0.radii[..n], &m1.radii[..n], &m2.radii[..n], &m3.radii[..n]);
        let (nc0, nc1, nc2, nc3) = (
            &lc0.node_consts_inline[..n],
            &lc1.node_consts_inline[..n],
            &lc2.node_consts_inline[..n],
            &lc3.node_consts_inline[..n],
        );

        let mut rm_fin = zero.vis_finite();
        let mut m_tot = zero;
        let (mut bx, mut by, mut bz) = (zero, zero, zero);
        for i in 0..n {
            let pxi = F64x4::new(p0[i][0], p1[i][0], p2[i][0], p3[i][0]);
            let pyi = F64x4::new(p0[i][1], p1[i][1], p2[i][1], p3[i][1]);
            let pzi = F64x4::new(p0[i][2], p1[i][2], p2[i][2], p3[i][2]);
            s.st.px[i] = pxi;
            s.st.py[i] = pyi;
            s.st.pz[i] = pzi;
            s.st.vx[i] = F64x4::new(v0[i][0], v1[i][0], v2[i][0], v3[i][0]);
            s.st.vy[i] = F64x4::new(v0[i][1], v1[i][1], v2[i][1], v3[i][1]);
            s.st.vz[i] = F64x4::new(v0[i][2], v1[i][2], v2[i][2], v3[i][2]);
            let r_i = F64x4::new(r0[i], r1[i], r2[i], r3[i]);
            s.st.rad_v[i] = r_i;
            s.st.floor_z[i] = gz_v.vadd(r_i);
            if compute_bounds {
                let mi = if SAME_LC {
                    debug_assert_eq!(m0.mass[i].to_bits(), lc0.cached_mass_bits_inline[i]);
                    F64x4::splat(f64::from_bits(lc0.cached_mass_bits_inline[i]))
                } else {
                    F64x4::new(m0.mass[i], m1.mass[i], m2.mass[i], m3.mass[i])
                };
                s.st.mass_v[i] = mi;
                rm_fin = rm_fin.vand(mi.vis_finite()).vand(r_i.vis_finite());
                if !SAME_LC {
                    m_tot = m_tot.vadd(mi);
                }
                bx = bx.vadd(mi.vmul(pxi));
                by = by.vadd(mi.vmul(pyi));
                bz = bz.vadd(mi.vmul(pzi));
            }
            if !(SAME_LC && prev_hit) {
                if SAME_LC {
                    let nc = nc0[i];
                    s.jac.im_arr[i] = F64x4::splat(nc.inv_m);
                    s.jac.im_ih_arr[i] = F64x4::splat(nc.im_ih);
                    s.jac.contact_m[i] = F64x4::splat(nc.m_eff);
                    s.jac.contact_mh[i] = F64x4::splat(nc.mh);
                } else {
                    s.jac.im_arr[i] = F64x4::new(nc0[i].inv_m, nc1[i].inv_m, nc2[i].inv_m, nc3[i].inv_m);
                    s.jac.im_ih_arr[i] = F64x4::new(nc0[i].im_ih, nc1[i].im_ih, nc2[i].im_ih, nc3[i].im_ih);
                    s.jac.contact_m[i] = F64x4::new(nc0[i].m_eff, nc1[i].m_eff, nc2[i].m_eff, nc3[i].m_eff);
                    s.jac.contact_mh[i] = F64x4::new(nc0[i].mh, nc1[i].mh, nc2[i].mh, nc3[i].mh);
                }
            }
        }

        let n_edges = if SAME_LC && prev_hit {
            let n_edges = s.last_same_lc_nedges.min(INLINE_NODES);
            for ek in 0..n_edges {
                let i = usize::from(s.jac.edge_child[ek]) & 7;
                s.jac.edge_target[ek] = F64x4::new(l0[i], l1[i], l2[i], l3[i]);
            }
            n_edges
        } else {
            let mut n_edges = 0usize;
            for i in 1..n {
                let p = s.jac.parents[i];
                if p == 255 {
                    continue;
                }
                let pi = usize::from(p) & 7;
                assert!(pi < n);
                let ek = n_edges & 7;
                s.jac.edge_child[ek] = (i & 7) as u8;
                s.jac.edge_parent[ek] = pi as u8;
                s.jac.edge_target[ek] = F64x4::new(l0[i], l1[i], l2[i], l3[i]);
                if SAME_LC {
                    s.jac.edge_sref[ek] = F64x4::splat(nc0[i].sref_edge);
                    s.jac.edge_neg_inv_den[ek] = F64x4::splat(nc0[i].edge_inv_den).vneg();
                } else {
                    s.jac.edge_sref[ek] = F64x4::new(nc0[i].sref_edge, nc1[i].sref_edge, nc2[i].sref_edge, nc3[i].sref_edge);
                    s.jac.edge_neg_inv_den[ek] = F64x4::new(
                        nc0[i].edge_inv_den,
                        nc1[i].edge_inv_den,
                        nc2[i].edge_inv_den,
                        nc3[i].edge_inv_den,
                    )
                    .vneg();
                }
                n_edges += 1;
            }
            let a_anc = usize::from(lc0.a_anc) & 7;
            let b_anc = usize::from(lc0.b_anc) & 7;
            let c_anc = usize::from(lc0.c_anc) & 7;
            let anc_ia = [a_anc as u8, a_anc as u8, b_anc as u8];
            let anc_ib = [b_anc as u8, c_anc as u8, c_anc as u8];
            for ak in 0..3 {
                let ia = anc_ia[ak] & 7;
                let ib = anc_ib[ak] & 7;
                let mut matched_ek = 255u8;
                for ek in 0..n_edges {
                    if (s.jac.edge_parent[ek] & 7) == ia && (s.jac.edge_child[ek] & 7) == ib {
                        matched_ek = ek as u8;
                        break;
                    }
                }
                s.jac.anc_matched_ek[ak] = matched_ek;
            }
            if SAME_LC {
                for k in 0..3 {
                    s.jac.anc_sref[k] = F64x4::splat(lc0.sref_anc[k]);
                    s.jac.anc_neg_inv_den[k] = F64x4::splat(lc0.anc_inv_den[k]).vneg();
                }
                let sn0 = &lc0.sref_node_inline[..m_non_anc];
                for idx in 0..m_non_anc {
                    let ni = s.st.non_anc_idx[idx];
                    assert!(ni < n);
                    s.jac.na_node[idx] = (ni & 7) as u8;
                    s.jac.na[idx].sref = [
                        F64x4::splat(sn0[idx][0]),
                        F64x4::splat(sn0[idx][1]),
                        F64x4::splat(sn0[idx][2]),
                    ];
                }
            } else {
                for k in 0..3 {
                    s.jac.anc_sref[k] = F64x4::new(lc0.sref_anc[k], lc1.sref_anc[k], lc2.sref_anc[k], lc3.sref_anc[k]);
                    s.jac.anc_neg_inv_den[k] = F64x4::new(
                        lc0.anc_inv_den[k],
                        lc1.anc_inv_den[k],
                        lc2.anc_inv_den[k],
                        lc3.anc_inv_den[k],
                    )
                    .vneg();
                }
                let (sn0, sn1, sn2, sn3) = (
                    &lc0.sref_node_inline[..m_non_anc],
                    &lc1.sref_node_inline[..m_non_anc],
                    &lc2.sref_node_inline[..m_non_anc],
                    &lc3.sref_node_inline[..m_non_anc],
                );
                for idx in 0..m_non_anc {
                    let ni = s.st.non_anc_idx[idx];
                    assert!(ni < n);
                    s.jac.na_node[idx] = (ni & 7) as u8;
                    s.jac.na[idx].sref = [
                        F64x4::new(sn0[idx][0], sn1[idx][0], sn2[idx][0], sn3[idx][0]),
                        F64x4::new(sn0[idx][1], sn1[idx][1], sn2[idx][1], sn3[idx][1]),
                        F64x4::new(sn0[idx][2], sn1[idx][2], sn2[idx][2], sn3[idx][2]),
                    ];
                }
            }
            let (hr0, hr1, hr2, hr3) = if SAME_LC {
                let hr = lc0.heading_rest_c;
                (hr, hr, if k_len > 2 { hr } else { None }, if k_len > 3 { hr } else { None })
            } else {
                (
                    lc0.heading_rest_c,
                    lc1.heading_rest_c,
                    if k_len > 2 { lc2.heading_rest_c } else { None },
                    if k_len > 3 { lc3.heading_rest_c } else { None },
                )
            };
            s.jac.rest_ok_mask = i32::from(hr0.is_some())
                | (i32::from(hr1.is_some()) << 1)
                | (i32::from(hr2.is_some()) << 2)
                | (i32::from(hr3.is_some()) << 3);
            let h0 = hr0.unwrap_or([0.0; 3]);
            let h1 = hr1.unwrap_or([0.0; 3]);
            let h2 = hr2.unwrap_or([0.0; 3]);
            let h3 = hr3.unwrap_or([0.0; 3]);
            s.jac.cu_v = F64x4::new(h0[0], h1[0], h2[0], h3[0]);
            s.jac.cw_v = F64x4::new(h0[1], h1[1], h2[1], h3[1]);
            s.jac.cn_v = F64x4::new(h0[2], h1[2], h2[2], h3[2]);
            n_edges
        };
        s.jac.rm_fin = rm_fin;

        let inv_mt = if compute_bounds {
            if SAME_LC {
                F64x4::splat(lc0.inv_total_mass_inline)
            } else {
                F64x4::vselect(m_tot.vgt(eps18), one.vdiv(m_tot), zero)
            }
        } else {
            zero
        };
        s.jac.inv_mt = inv_mt;
        let pre_coms = if compute_bounds {
            let bx_c = bx.vmul(inv_mt);
            let by_c = by.vmul(inv_mt);
            let bz_c = bz.vmul(inv_mt);
            s.jac.bx_v = bx_c;
            s.jac.by_v = by_c;
            s.jac.bz_v = bz_c;
            let imta = inv_mt.to_array();
            let bxa = bx_c.to_array();
            let bya = by_c.to_array();
            let bza = bz_c.to_array();
            [
                (imta[0], bxa[0], bya[0], bza[0]),
                (imta[1], bxa[1], bya[1], bza[1]),
                (imta[2], bxa[2], bya[2], bza[2]),
                (imta[3], bxa[3], bya[3], bza[3]),
            ]
        } else {
            s.jac.bx_v = zero;
            s.jac.by_v = zero;
            s.jac.bz_v = zero;
            [(0.0, 0.0, 0.0, 0.0); 4]
        };
        out.write((n_edges, pre_coms));
        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn finish_legged_quad_outputs_x4(
        n: usize,
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        inv_h: f64,
        final_normal_sum: F64x4,
        compute_bounds: bool,
        lanes: &mut [(&mut Self, &Graph, f64, f64, f64, f64, f64)],
        s: &LeggedQuadScratch,
        out: &mut core::mem::MaybeUninit<(i32, i32, [[f64; 3]; 4], [f64; 4], [f64; 4], (i32, [f64; 4], [f64; 4]))>,
    ) {
        let k_len = lanes.len();
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let eps12 = F64x4::splat(1e-12);
        let eps20 = F64x4::splat(1e-20);
        let inv_h_v = F64x4::splat(inv_h);
        let jac = &s.jac;
        let st = &s.st;

        let final_normal_v = final_normal_sum.vmul(inv_h_v).vmul(inv_h_v);
        let mut nonfin = final_normal_v.vnonfin_sign();
        let (bounds_accum_opt, finite_mask) = if compute_bounds {
            let mut m_ax = zero;
            let mut m_ay = zero;
            let mut m_az = zero;
            let mut z_lo_v = F64x4::splat(f64::INFINITY);
            let mut z_hi_v = F64x4::splat(f64::NEG_INFINITY);
            for i in 0..n {
                let (px, py, pz) = (st.px[i], st.py[i], st.pz[i]);
                let (vx, vy, vz) = (st.vx[i], st.vy[i], st.vz[i]);
                nonfin = nonfin
                    .vor(px.vnonfin_sign())
                    .vor(py.vnonfin_sign())
                    .vor(pz.vnonfin_sign())
                    .vor(vx.vnonfin_sign())
                    .vor(vy.vnonfin_sign())
                    .vor(vz.vnonfin_sign());
                let mi = st.mass_v[i];
                let rk = st.rad_v[i];
                m_ax = m_ax.vadd(mi.vmul(px));
                m_ay = m_ay.vadd(mi.vmul(py));
                m_az = m_az.vadd(mi.vmul(pz));
                let lo_i = pz.vsub(rk);
                let hi_i = pz.vadd(rk);
                z_lo_v = F64x4::vselect(lo_i.vlt(z_lo_v), lo_i, z_lo_v);
                z_hi_v = F64x4::vselect(hi_i.vgt(z_hi_v), hi_i, z_hi_v);
            }
            (Some((m_ax, m_ay, m_az, z_lo_v, z_hi_v)), nonfin.movemask() ^ 15)
        } else {
            for i in 0..n {
                let (px, py, pz) = (st.px[i], st.py[i], st.pz[i]);
                let (vx, vy, vz) = (st.vx[i], st.vy[i], st.vz[i]);
                nonfin = nonfin
                    .vor(px.vnonfin_sign())
                    .vor(py.vnonfin_sign())
                    .vor(pz.vnonfin_sign())
                    .vor(vx.vnonfin_sign())
                    .vor(vy.vnonfin_sign())
                    .vor(vz.vnonfin_sign());
            }
            (None, nonfin.movemask() ^ 15)
        };
        let final_normal_arr = final_normal_v.to_array();
        if finite_mask == 15 && k_len == 4 {
            let (r0, rest1) = lanes.split_at_mut(1);
            let (r1, rest2) = rest1.split_at_mut(1);
            let (r2, r3) = rest2.split_at_mut(1);
            let m0 = &mut *r0[0].0;
            let m1 = &mut *r1[0].0;
            let m2 = &mut *r2[0].0;
            let m3 = &mut *r3[0].0;
            m0.last_contact_normal_n = final_normal_arr[0];
            m1.last_contact_normal_n = final_normal_arr[1];
            m2.last_contact_normal_n = final_normal_arr[2];
            m3.last_contact_normal_n = final_normal_arr[3];
            let (p0, v0) = (&mut m0.pos[..n], &mut m0.velocity[..n]);
            let (p1, v1) = (&mut m1.pos[..n], &mut m1.velocity[..n]);
            let (p2, v2) = (&mut m2.pos[..n], &mut m2.velocity[..n]);
            let (p3, v3) = (&mut m3.pos[..n], &mut m3.velocity[..n]);
            for i in 0..n {
                let pxa = st.px[i].to_array();
                let pya = st.py[i].to_array();
                let pza = st.pz[i].to_array();
                let vxa = st.vx[i].to_array();
                let vya = st.vy[i].to_array();
                let vza = st.vz[i].to_array();
                p0[i] = [pxa[0], pya[0], pza[0]];
                p1[i] = [pxa[1], pya[1], pza[1]];
                p2[i] = [pxa[2], pya[2], pza[2]];
                p3[i] = [pxa[3], pya[3], pza[3]];
                v0[i] = [vxa[0], vya[0], vza[0]];
                v1[i] = [vxa[1], vya[1], vza[1]];
                v2[i] = [vxa[2], vya[2], vza[2]];
                v3[i] = [vxa[3], vya[3], vza[3]];
            }
        } else {
            for (k, lane) in lanes.iter_mut().enumerate() {
                if (finite_mask & (1 << k)) != 0 {
                    lane.0.last_contact_normal_n = final_normal_arr[k];
                }
            }
            for i in 0..n {
                let pxa = st.px[i].to_array();
                let pya = st.py[i].to_array();
                let pza = st.pz[i].to_array();
                let vxa = st.vx[i].to_array();
                let vya = st.vy[i].to_array();
                let vza = st.vz[i].to_array();
                for (k, lane) in lanes.iter_mut().enumerate() {
                    if (finite_mask & (1 << k)) != 0 {
                        lane.0.pos[i] = [pxa[k], pya[k], pza[k]];
                        lane.0.velocity[i] = [vxa[k], vya[k], vza[k]];
                    }
                }
            }
        }

        let (bounds_ok_mask, deltas, z_los, z_his) = if let Some((m_ax, m_ay, m_az, z_lo_v, z_hi_v)) = bounds_accum_opt {
            let inv_mt = jac.inv_mt;
            let bx_v = jac.bx_v;
            let by_v = jac.by_v;
            let bz_v = jac.bz_v;
            let dx0 = m_ax.vmul(inv_mt).vsub(bx_v);
            let dy0 = m_ay.vmul(inv_mt).vsub(by_v);
            let dz0 = m_az.vmul(inv_mt).vsub(bz_v);
            let dx = F64x4::vselect(dx0.vnonfin_sign(), zero, dx0);
            let dy = F64x4::vselect(dy0.vnonfin_sign(), zero, dy0);
            let dz = F64x4::vselect(dz0.vnonfin_sign(), zero, dz0);
            let dxa = dx.to_array();
            let dya = dy.to_array();
            let dza = dz.to_array();
            let z_nonfin = z_lo_v.vnonfin_sign().vor(z_hi_v.vnonfin_sign());
            let b_ok = z_nonfin.vandnot(jac.rm_fin).movemask();
            (
                b_ok,
                [
                    [dxa[0], dya[0], dza[0]],
                    [dxa[1], dya[1], dza[1]],
                    [dxa[2], dya[2], dza[2]],
                    [dxa[3], dya[3], dza[3]],
                ],
                z_lo_v.to_array(),
                z_hi_v.to_array(),
            )
        } else {
            (0, [[0.0; 3]; 4], [0.0; 4], [0.0; 4])
        };

        let mut ok_h = 0i32;
        let mut wf0_a = [0.0; 4];
        let mut wf1_a = [0.0; 4];
        if compute_bounds {
            let valid_h = jac.rest_ok_mask & finite_mask;
            if valid_h != 0 {
                let pa = [st.px[a_anc], st.py[a_anc], st.pz[a_anc]];
                let pb = [st.px[b_anc], st.py[b_anc], st.pz[b_anc]];
                let pc = [st.px[c_anc], st.py[c_anc], st.pz[c_anc]];
                let pab = sub3_x4(pb, pa);
                let pac = sub3_x4(pc, pa);
                let pab2 = dot3_x4(pab, pab);
                let ok1 = pab2.vgt(eps20);
                let inv_pab = one.vdiv(F64x4::vselect(ok1, pab2, one).vsqrt());
                let pu = scale3_x4(pab, inv_pab);
                let pn_raw = cross3_x4(pu, pac);
                let pn2 = dot3_x4(pn_raw, pn_raw);
                let ok2 = ok1.vand(pn2.vgt(eps20));
                let inv_pn = one.vdiv(F64x4::vselect(ok2, pn2, one).vsqrt());
                let pn = scale3_x4(pn_raw, inv_pn);
                let pw = cross3_x4(pn, pu);
                let w_fwd = add3_x4(
                    add3_x4(scale3_x4(pu, jac.cu_v), scale3_x4(pw, jac.cw_v)),
                    scale3_x4(pn, jac.cn_v),
                );
                let wf2 = w_fwd[0].vmul(w_fwd[0]).vadd(w_fwd[1].vmul(w_fwd[1]));
                ok_h = ok2.vand(wf2.vgt(eps12)).movemask() & valid_h;
                if ok_h != 0 {
                    wf0_a = w_fwd[0].to_array();
                    wf1_a = w_fwd[1].to_array();
                }
            }
        }
        out.write((finite_mask, bounds_ok_mask, deltas, z_los, z_his, (ok_h, wf0_a, wf1_a)));
        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn step_legged_3d_quad_impl_avx2(
        sweeps: usize,
        n: usize,
        n_edges: usize,
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        m_non_anc: usize,
        compute_bounds: bool,
        lanes: &mut [(&mut Self, &Graph, f64, f64, f64, f64, f64)],
        s: &mut LeggedQuadScratch,
        out: &mut core::mem::MaybeUninit<(i32, i32, [[f64; 3]; 4], [f64; 4], [f64; 4], (i32, [f64; 4], [f64; 4]))>,
    ) {
        let k_len = lanes.len();
        assert!(
            (5..=INLINE_NODES).contains(&n)
                && n_edges <= INLINE_NODES
                && m_non_anc <= MAX_NON_ANC
                && a_anc < n
                && b_anc < n
                && c_anc < n
                && (2..=4).contains(&k_len)
        );
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;

        const SUB_N: usize = 4;
        let h = DT / (SUB_N as f64);
        let inv_h = 1.0 / h;
        let h_v = F64x4::splat(h);
        let zero = F64x4::splat(0.0);

        let jac = &mut s.jac;
        let st = &mut s.st;
        let inv_l = jac.inv_l;
        let inv_l2 = jac.inv_l2;
        let mu_v = jac.mu_v;
        let grav_h_v = jac.grav_h_v;
        let mu_pos_mask = jac.mu_pos_mask;
        let any_mu = jac.any_mu;
        let anc_ia = [(a_anc & 7) as u8, (a_anc & 7) as u8, (b_anc & 7) as u8];
        let anc_ib = [(b_anc & 7) as u8, (c_anc & 7) as u8, (c_anc & 7) as u8];

        let mut max_pen = zero;
        for i in 0..n {
            let pen = st.floor_z[i].vsub(st.pz[i]);
            max_pen = F64x4::vselect(pen.vgt(max_pen), pen, max_pen);
        }
        let lift_mask = max_pen.vgt(zero);
        if lift_mask.movemask() != 0 {
            for i in 0..n {
                st.pz[i] = F64x4::vselect(lift_mask, st.pz[i].vadd(max_pen), st.pz[i]);
            }
        }
        let mut final_normal_sum = zero;
        for _sub in 0..SUB_N {
            Self::build_legged_substep_jacobians_x4(
                n,
                n_edges,
                m_non_anc,
                a_anc,
                b_anc,
                c_anc,
                anc_ia,
                anc_ib,
                inv_l,
                inv_l2,
                grav_h_v,
                jac,
                st,
            );

            match (n, n_edges, m_non_anc, sweeps) {
                (5, 4, 2, 4) => Self::step_legged_sweeps_x4_const::<5, 4, 2, 4>(
                    a_anc,
                    b_anc,
                    c_anc,
                    any_mu,
                    h_v,
                    mu_v,
                    mu_pos_mask,
                    jac,
                    st,
                    &mut final_normal_sum,
                ),
                (6, 5, 3, 4) => Self::step_legged_sweeps_x4_const::<6, 5, 3, 4>(
                    a_anc,
                    b_anc,
                    c_anc,
                    any_mu,
                    h_v,
                    mu_v,
                    mu_pos_mask,
                    jac,
                    st,
                    &mut final_normal_sum,
                ),
                (7, 6, 4, 8) => Self::step_legged_sweeps_x4_const::<7, 6, 4, 8>(
                    a_anc,
                    b_anc,
                    c_anc,
                    any_mu,
                    h_v,
                    mu_v,
                    mu_pos_mask,
                    jac,
                    st,
                    &mut final_normal_sum,
                ),
                (8, 7, 5, 8) => Self::step_legged_sweeps_x4_const::<8, 7, 5, 8>(
                    a_anc,
                    b_anc,
                    c_anc,
                    any_mu,
                    h_v,
                    mu_v,
                    mu_pos_mask,
                    jac,
                    st,
                    &mut final_normal_sum,
                ),
                _ => Self::step_legged_sweeps_x4(
                    sweeps,
                    n,
                    n_edges,
                    m_non_anc,
                    a_anc,
                    b_anc,
                    c_anc,
                    anc_ia,
                    anc_ib,
                    any_mu,
                    h_v,
                    mu_v,
                    mu_pos_mask,
                    jac,
                    st,
                    &mut final_normal_sum,
                ),
            }

            for i in 0..n {
                st.px[i] = st.px[i].vadd(h_v.vmul(st.vx[i]));
                st.py[i] = st.py[i].vadd(h_v.vmul(st.vy[i]));
                let pz_next = st.pz[i].vadd(h_v.vmul(st.vz[i]));
                st.pz[i] = F64x4::vselect(pz_next.vlt(st.floor_z[i]), st.floor_z[i], pz_next);
            }
        }

        Self::finish_legged_quad_outputs_x4(
            n,
            a_anc,
            b_anc,
            c_anc,
            inv_h,
            final_normal_sum,
            compute_bounds,
            lanes,
            s,
            out,
        );
        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn build_legged_substep_jacobians_x8<
        const N: usize,
        const N_EDGES: usize,
        const M_NA: usize,
        const INV_CAP: usize,
        const D_CAP: usize,
    >(
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        anc_ia: [u8; 3],
        anc_ib: [u8; 3],
        pair: &mut [LeggedQuadScratch; 2],
    ) {
        assert!(
            N <= INLINE_NODES
                && N_EDGES < INLINE_NODES
                && M_NA <= MAX_NON_ANC
                && INV_CAP >= N_EDGES + 3
                && INV_CAP <= 3 * MAX_NON_ANC
                && D_CAP == 3 * M_NA
        );
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let eps15 = F64x4::splat(1e-15);

        let mut edge_mask_a = [zero; N_EDGES];
        let mut edge_mask_b = [zero; N_EDGES];
        let mut um_aks = [0usize; 4];
        let mut n_um = 0usize;
        let mut um_mask_a = [zero; 4];
        let mut um_mask_b = [zero; 4];
        {
            let [s_a, s_b] = pair;
            {
                let grav_h_a = s_a.jac.grav_h_v;
                for i in 0..N {
                    s_a.st.vz[i] = s_a.st.vz[i].vsub(grav_h_a);
                    let raw_g0 = s_a.st.pz[i].vsub(s_a.st.floor_z[i]);
                    s_a.jac.contact_g0[i] = F64x4::vselect(raw_g0.vlt(zero), zero, raw_g0);
                    s_a.st.contact_lam_cn[i] = zero;
                    s_a.st.contact_lam_ctx[i] = zero;
                    s_a.st.contact_lam_cty[i] = zero;
                }
                for ek in 0..N_EDGES {
                    let i = usize::from(s_a.jac.edge_child[ek]) & 7;
                    let pi = usize::from(s_a.jac.edge_parent[ek]) & 7;
                    let dx = [
                        s_a.st.px[i].vsub(s_a.st.px[pi]),
                        s_a.st.py[i].vsub(s_a.st.py[pi]),
                        s_a.st.pz[i].vsub(s_a.st.pz[pi]),
                    ];
                    let l = dot3_x4(dx, dx).vsqrt();
                    let mask = l.vgt(eps15);
                    s_a.jac.edge_dir[ek] = dx;
                    edge_mask_a[ek] = mask;
                    let tgt = s_a.jac.edge_target[ek];
                    s_a.jac.edge_c[ek] = F64x4::vselect(mask, l.vsub(tgt), tgt.vneg());
                    s_a.st.edge_lam[ek] = zero;
                    s_a.na_d_buf[ek] = F64x4::vselect(mask, l, one);
                }
            }
            {
                let grav_h_b = s_b.jac.grav_h_v;
                for i in 0..N {
                    s_b.st.vz[i] = s_b.st.vz[i].vsub(grav_h_b);
                    let raw_g0 = s_b.st.pz[i].vsub(s_b.st.floor_z[i]);
                    s_b.jac.contact_g0[i] = F64x4::vselect(raw_g0.vlt(zero), zero, raw_g0);
                    s_b.st.contact_lam_cn[i] = zero;
                    s_b.st.contact_lam_ctx[i] = zero;
                    s_b.st.contact_lam_cty[i] = zero;
                }
                for ek in 0..N_EDGES {
                    let i = usize::from(s_b.jac.edge_child[ek]) & 7;
                    let pi = usize::from(s_b.jac.edge_parent[ek]) & 7;
                    let dx = [
                        s_b.st.px[i].vsub(s_b.st.px[pi]),
                        s_b.st.py[i].vsub(s_b.st.py[pi]),
                        s_b.st.pz[i].vsub(s_b.st.pz[pi]),
                    ];
                    let l = dot3_x4(dx, dx).vsqrt();
                    let mask = l.vgt(eps15);
                    s_b.jac.edge_dir[ek] = dx;
                    edge_mask_b[ek] = mask;
                    let tgt = s_b.jac.edge_target[ek];
                    s_b.jac.edge_c[ek] = F64x4::vselect(mask, l.vsub(tgt), tgt.vneg());
                    s_b.st.edge_lam[ek] = zero;
                    s_b.na_d_buf[ek] = F64x4::vselect(mask, l, one);
                }
            }
            for ak in 0..3 {
                let matched_ek = usize::from(s_a.jac.anc_matched_ek[ak]);
                if matched_ek >= N_EDGES {
                    let ia = usize::from(anc_ia[ak]) & 7;
                    let ib = usize::from(anc_ib[ak]) & 7;
                    let dx_a = [
                        s_a.st.px[ib].vsub(s_a.st.px[ia]),
                        s_a.st.py[ib].vsub(s_a.st.py[ia]),
                        s_a.st.pz[ib].vsub(s_a.st.pz[ia]),
                    ];
                    let l_a = dot3_x4(dx_a, dx_a).vsqrt();
                    let mask_a = l_a.vgt(eps15);
                    s_a.jac.anc_dir[ak] = dx_a;
                    let alen_a = s_a.jac.anc_len[ak];
                    s_a.jac.anc_c[ak] = F64x4::vselect(mask_a, l_a.vsub(alen_a), alen_a.vneg());
                    s_a.st.anc_lam[ak] = zero;

                    let dx_b = [
                        s_b.st.px[ib].vsub(s_b.st.px[ia]),
                        s_b.st.py[ib].vsub(s_b.st.py[ia]),
                        s_b.st.pz[ib].vsub(s_b.st.pz[ia]),
                    ];
                    let l_b = dot3_x4(dx_b, dx_b).vsqrt();
                    let mask_b = l_b.vgt(eps15);
                    s_b.jac.anc_dir[ak] = dx_b;
                    let alen_b = s_b.jac.anc_len[ak];
                    s_b.jac.anc_c[ak] = F64x4::vselect(mask_b, l_b.vsub(alen_b), alen_b.vneg());
                    s_b.st.anc_lam[ak] = zero;

                    if n_um < 3 {
                        let u_slot = n_um;
                        let slot = (N_EDGES + u_slot).min(INV_CAP - 1);
                        um_aks[u_slot] = ak;
                        um_mask_a[u_slot] = mask_a;
                        um_mask_b[u_slot] = mask_b;
                        s_a.na_d_buf[slot] = F64x4::vselect(mask_a, l_a, one);
                        s_b.na_d_buf[slot] = F64x4::vselect(mask_b, l_b, one);
                        n_um += 1;
                    }
                } else {
                    let ek = matched_ek.min(N_EDGES - 1);
                    let alen_a = s_a.jac.anc_len[ak];
                    let alen_b = s_b.jac.anc_len[ak];
                    s_a.jac.anc_c[ak] = F64x4::vselect(edge_mask_a[ek], s_a.na_d_buf[ek].vsub(alen_a), alen_a.vneg());
                    s_b.jac.anc_c[ak] = F64x4::vselect(edge_mask_b[ek], s_b.na_d_buf[ek].vsub(alen_b), alen_b.vneg());
                    s_a.st.anc_lam[ak] = zero;
                    s_b.st.anc_lam[ak] = zero;
                }
            }
            let total_inv = (N_EDGES + n_um).min(INV_CAP);
            montgomery_batch_inv_x4_dual_inline!(
                INV_CAP,
                &mut s_a.na_d_buf[..total_inv],
                &mut s_b.na_d_buf[..total_inv]
            );
            for ek in 0..N_EDGES {
                let mask_a = edge_mask_a[ek];
                let inv_len_a = s_a.na_d_buf[ek];
                let dx_a = s_a.jac.edge_dir[ek];
                s_a.jac.edge_dir[ek] = [
                    F64x4::vselect(mask_a, dx_a[0].vmul(inv_len_a), one),
                    F64x4::vselect(mask_a, dx_a[1].vmul(inv_len_a), zero),
                    F64x4::vselect(mask_a, dx_a[2].vmul(inv_len_a), zero),
                ];
            }
            for ek in 0..N_EDGES {
                let mask_b = edge_mask_b[ek];
                let inv_len_b = s_b.na_d_buf[ek];
                let dx_b = s_b.jac.edge_dir[ek];
                s_b.jac.edge_dir[ek] = [
                    F64x4::vselect(mask_b, dx_b[0].vmul(inv_len_b), one),
                    F64x4::vselect(mask_b, dx_b[1].vmul(inv_len_b), zero),
                    F64x4::vselect(mask_b, dx_b[2].vmul(inv_len_b), zero),
                ];
            }
            for ak in 0..3 {
                let matched_ek = usize::from(s_a.jac.anc_matched_ek[ak]);
                if matched_ek < N_EDGES {
                    let ek = matched_ek.min(N_EDGES - 1);
                    s_a.jac.anc_dir[ak] = s_a.jac.edge_dir[ek];
                    s_b.jac.anc_dir[ak] = s_b.jac.edge_dir[ek];
                }
            }
            for u_i in 0..n_um.min(3) {
                let ak = um_aks[u_i].min(2);
                let mask_a = um_mask_a[u_i];
                let mask_b = um_mask_b[u_i];
                let slot = (N_EDGES + u_i).min(INV_CAP - 1);
                let inv_len_a = s_a.na_d_buf[slot];
                let inv_len_b = s_b.na_d_buf[slot];
                let dx_a = s_a.jac.anc_dir[ak];
                let dx_b = s_b.jac.anc_dir[ak];
                s_a.jac.anc_dir[ak] = [
                    F64x4::vselect(mask_a, dx_a[0].vmul(inv_len_a), one),
                    F64x4::vselect(mask_a, dx_a[1].vmul(inv_len_a), zero),
                    F64x4::vselect(mask_a, dx_a[2].vmul(inv_len_a), zero),
                ];
                s_b.jac.anc_dir[ak] = [
                    F64x4::vselect(mask_b, dx_b[0].vmul(inv_len_b), one),
                    F64x4::vselect(mask_b, dx_b[1].vmul(inv_len_b), zero),
                    F64x4::vselect(mask_b, dx_b[2].vmul(inv_len_b), zero),
                ];
            }
        }

        Self::build_legged_na_jac_x8::<M_NA, D_CAP>(a_anc, b_anc, c_anc, pair);
        crate::simd4::vzeroupper_after_ptr_win64(pair as *const [LeggedQuadScratch; 2]);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
    pub(super) unsafe extern "sysv64-unwind" fn step_legged_3d_oct_impl_avx2<
        const N: usize,
        const N_EDGES: usize,
        const M_NA: usize,
        const SWEEPS: usize,
        const INV_CAP: usize,
        const D_CAP: usize,
    >(
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        compute_bounds_a: bool,
        compute_bounds_b: bool,
        lanes: &mut [(&mut Self, &Graph, f64, f64, f64, f64, f64); 8],
        pair: &mut [LeggedQuadScratch; 2],
        out: &mut [core::mem::MaybeUninit<(i32, i32, [[f64; 3]; 4], [f64; 4], [f64; 4], (i32, [f64; 4], [f64; 4]))>; 2],
    ) {
        assert!(a_anc < N && b_anc < N && c_anc < N && N <= INLINE_NODES && N_EDGES < INLINE_NODES && M_NA <= MAX_NON_ANC);
        let a_anc = a_anc & 7;
        let b_anc = b_anc & 7;
        let c_anc = c_anc & 7;

        const SUB_N: usize = 4;
        let h = DT / (SUB_N as f64);
        let inv_h = 1.0 / h;
        let h_v = F64x4::splat(h);
        let zero = F64x4::splat(0.0);

        let anc_ia = [a_anc as u8, a_anc as u8, b_anc as u8];
        let anc_ib = [b_anc as u8, c_anc as u8, c_anc as u8];
        assert!(a_anc != b_anc && a_anc != c_anc && b_anc != c_anc);
        for ek in 0..N_EDGES {
            assert_eq!(pair[0].jac.edge_parent[ek], pair[1].jac.edge_parent[ek]);
            assert_eq!(pair[0].jac.edge_child[ek], pair[1].jac.edge_child[ek]);
            assert_ne!(
                usize::from(pair[0].jac.edge_child[ek]) & 7,
                usize::from(pair[0].jac.edge_parent[ek]) & 7
            );
        }
        for idx in 0..M_NA {
            let ni_a = usize::from(pair[0].jac.na_node[idx]) & 7;
            let ni_b = usize::from(pair[1].jac.na_node[idx]) & 7;
            assert_eq!(pair[0].jac.na_node[idx], pair[1].jac.na_node[idx]);
            assert_eq!(ni_a, ni_b);
            assert!(ni_a != a_anc && ni_a != b_anc && ni_a != c_anc);
        }
        for ak in 0..3 {
            debug_assert_eq!(pair[0].jac.anc_matched_ek[ak], pair[1].jac.anc_matched_ek[ak]);
        }

        {
            let [s_a, s_b] = pair;
            let st_a = &mut s_a.st;
            let st_b = &mut s_b.st;
            let mut max_pen_a = zero;
            let mut max_pen_b = zero;
            for i in 0..N {
                let pen_a = st_a.floor_z[i].vsub(st_a.pz[i]);
                let pen_b = st_b.floor_z[i].vsub(st_b.pz[i]);
                max_pen_a = F64x4::vselect(pen_a.vgt(max_pen_a), pen_a, max_pen_a);
                max_pen_b = F64x4::vselect(pen_b.vgt(max_pen_b), pen_b, max_pen_b);
            }
            let lift_a = max_pen_a.vgt(zero);
            let lift_b = max_pen_b.vgt(zero);
            if lift_a.movemask() != 0 {
                for i in 0..N {
                    st_a.pz[i] = F64x4::vselect(lift_a, st_a.pz[i].vadd(max_pen_a), st_a.pz[i]);
                }
            }
            if lift_b.movemask() != 0 {
                for i in 0..N {
                    st_b.pz[i] = F64x4::vselect(lift_b, st_b.pz[i].vadd(max_pen_b), st_b.pz[i]);
                }
            }
        }

        let prof_en = pair[0].prof_enabled;
        let any_mu_a = pair[0].jac.any_mu;
        let any_mu_b = pair[1].jac.any_mu;
        let mut final_ns_pair = (zero, zero);
        if prof_en {
            let mut jac_ns = 0u64;
            let mut sweeps_ns = 0u64;
            for sub in 0..SUB_N {
                let tj0 = std::time::Instant::now();
                Self::build_legged_substep_jacobians_x8::<N, N_EDGES, M_NA, INV_CAP, D_CAP>(
                    a_anc, b_anc, c_anc, anc_ia, anc_ib, pair,
                );
                jac_ns += tj0.elapsed().as_nanos() as u64;
                let ts0 = std::time::Instant::now();
                Self::step_legged_sweeps_x8_const::<N, N_EDGES, M_NA, SWEEPS, true>(
                    a_anc, b_anc, c_anc, any_mu_a, any_mu_b, sub + 1 == SUB_N, h, pair, &mut final_ns_pair,
                );
                let [s_a, s_b] = pair;
                let st_a = &mut s_a.st;
                let st_b = &mut s_b.st;
                for i in 0..N {
                    st_a.px[i] = st_a.px[i].vadd(h_v.vmul(st_a.vx[i]));
                    st_a.py[i] = st_a.py[i].vadd(h_v.vmul(st_a.vy[i]));
                    let pzn_a = st_a.pz[i].vadd(h_v.vmul(st_a.vz[i]));
                    st_a.pz[i] = F64x4::vselect(pzn_a.vlt(st_a.floor_z[i]), st_a.floor_z[i], pzn_a);

                    st_b.px[i] = st_b.px[i].vadd(h_v.vmul(st_b.vx[i]));
                    st_b.py[i] = st_b.py[i].vadd(h_v.vmul(st_b.vy[i]));
                    let pzn_b = st_b.pz[i].vadd(h_v.vmul(st_b.vz[i]));
                    st_b.pz[i] = F64x4::vselect(pzn_b.vlt(st_b.floor_z[i]), st_b.floor_z[i], pzn_b);
                }
                sweeps_ns += ts0.elapsed().as_nanos() as u64;
            }
            pair[0].prof_jac_ns += jac_ns;
            pair[0].prof_sweeps_ns += sweeps_ns;
        } else {
            for sub in 0..SUB_N {
                Self::build_legged_substep_jacobians_x8::<N, N_EDGES, M_NA, INV_CAP, D_CAP>(
                    a_anc, b_anc, c_anc, anc_ia, anc_ib, pair,
                );
                Self::step_legged_sweeps_x8_const::<N, N_EDGES, M_NA, SWEEPS, false>(
                    a_anc, b_anc, c_anc, any_mu_a, any_mu_b, sub + 1 == SUB_N, h, pair, &mut final_ns_pair,
                );
                let [s_a, s_b] = pair;
                let st_a = &mut s_a.st;
                let st_b = &mut s_b.st;
                for i in 0..N {
                    st_a.px[i] = st_a.px[i].vadd(h_v.vmul(st_a.vx[i]));
                    st_a.py[i] = st_a.py[i].vadd(h_v.vmul(st_a.vy[i]));
                    let pzn_a = st_a.pz[i].vadd(h_v.vmul(st_a.vz[i]));
                    st_a.pz[i] = F64x4::vselect(pzn_a.vlt(st_a.floor_z[i]), st_a.floor_z[i], pzn_a);

                    st_b.px[i] = st_b.px[i].vadd(h_v.vmul(st_b.vx[i]));
                    st_b.py[i] = st_b.py[i].vadd(h_v.vmul(st_b.vy[i]));
                    let pzn_b = st_b.pz[i].vadd(h_v.vmul(st_b.vz[i]));
                    st_b.pz[i] = F64x4::vselect(pzn_b.vlt(st_b.floor_z[i]), st_b.floor_z[i], pzn_b);
                }
            }
        }

        let tf0 = if prof_en { Some(std::time::Instant::now()) } else { None };
        let (final_ns_a, final_ns_b) = final_ns_pair;
        let (lanes_a, lanes_b) = lanes.split_at_mut(4);
        let [s_a, s_b] = pair;
        let (out_a, out_b) = out.split_at_mut(1);
        Self::finish_legged_quad_outputs_x4(
            N,
            a_anc,
            b_anc,
            c_anc,
            inv_h,
            final_ns_a,
            compute_bounds_a,
            lanes_a,
            s_a,
            &mut out_a[0],
        );
        Self::finish_legged_quad_outputs_x4(
            N,
            a_anc,
            b_anc,
            c_anc,
            inv_h,
            final_ns_b,
            compute_bounds_b,
            lanes_b,
            s_b,
            &mut out_b[0],
        );
        if let Some(t0) = tf0 {
            pair[0].prof_finish_ns += t0.elapsed().as_nanos() as u64;
        }
        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn pack_struts_quad_x4(
        n: usize,
        n_s: usize,
        strut_comp: f64,
        any_hydros: [bool; 4],
        c_muts: [&MechanicsCache; 4],
        t_len: &[F64x4; INLINE_NODES],
        strut_jw_v: &mut [F64x4; INLINE_STRUTS],
        strut_target_v: &mut [F64x4; INLINE_STRUTS],
        strut_comp_v: &mut [F64x4; INLINE_STRUTS],
    ) {
        let [c0, c1, c2, c3] = c_muts;
        let struts0 = c0.struts_slice();
        let struts1 = c1.struts_slice();
        let struts2 = c2.struts_slice();
        let struts3 = c3.struts_slice();
        let hh0 = c0.hot_hinges_slice();
        let hh1 = c1.hot_hinges_slice();
        let hh2 = c2.hot_hinges_slice();
        let hh3 = c3.hot_hinges_slice();
        let hm0 = c0.hinge_meta_slice();
        let hm1 = c1.hinge_meta_slice();
        let hm2 = c2.hinge_meta_slice();
        let hm3 = c3.hinge_meta_slice();
        let mut r_len0 = [0.0; INLINE_NODES];
        let mut r_len1 = [0.0; INLINE_NODES];
        let mut r_len2 = [0.0; INLINE_NODES];
        let mut r_len3 = [0.0; INLINE_NODES];
        for i in 0..n {
            let tl = t_len[i].to_array();
            r_len0[i] = tl[0];
            r_len1[i] = tl[1];
            r_len2[i] = tl[2];
            r_len3[i] = tl[3];
        }
        let mut strut_targets0 = [(0.0f64, 0.0f64); INLINE_STRUTS];
        let mut strut_targets1 = [(0.0f64, 0.0f64); INLINE_STRUTS];
        let mut strut_targets2 = [(0.0f64, 0.0f64); INLINE_STRUTS];
        let mut strut_targets3 = [(0.0f64, 0.0f64); INLINE_STRUTS];
        let n_cs0 = Self::resolve_pelagic_struts_cold(c0, &r_len0[..n], strut_comp, any_hydros[0], &mut strut_targets0);
        let n_cs1 = Self::resolve_pelagic_struts_cold(c1, &r_len1[..n], strut_comp, any_hydros[1], &mut strut_targets1);
        let n_cs2 = Self::resolve_pelagic_struts_cold(c2, &r_len2[..n], strut_comp, any_hydros[2], &mut strut_targets2);
        let n_cs3 = Self::resolve_pelagic_struts_cold(c3, &r_len3[..n], strut_comp, any_hydros[3], &mut strut_targets3);
        let get_st = |s_idx: usize, n_cs: usize, st: &[(f64, f64); INLINE_STRUTS], strs: &[CrossStrut], r_l: &[f64], hh: &[HotHinge], hm: &[HingeMeta], any_h: bool| {
            if s_idx < n_cs {
                st[s_idx]
            } else {
                resolve_strut_target(&strs[s_idx], r_l, hh, hm, strut_comp, any_h)
            }
        };
        for s_idx in 0..n_s {
            assert!(
                usize::from(struts0[s_idx].u) < INLINE_NODES
                    && usize::from(struts0[s_idx].v) < INLINE_NODES
            );
            strut_jw_v[s_idx] = F64x4::new(
                struts0[s_idx].jacobi_w,
                struts1[s_idx].jacobi_w,
                struts2[s_idx].jacobi_w,
                struts3[s_idx].jacobi_w,
            );
            let (tl0, sc0_v) = get_st(s_idx, n_cs0, &strut_targets0, struts0, &r_len0[..n], hh0, hm0, any_hydros[0]);
            let (tl1, sc1_v) = get_st(s_idx, n_cs1, &strut_targets1, struts1, &r_len1[..n], hh1, hm1, any_hydros[1]);
            let (tl2, sc2_v) = get_st(s_idx, n_cs2, &strut_targets2, struts2, &r_len2[..n], hh2, hm2, any_hydros[2]);
            let (tl3, sc3_v) = get_st(s_idx, n_cs3, &strut_targets3, struts3, &r_len3[..n], hh3, hm3, any_hydros[3]);
            strut_target_v[s_idx] = F64x4::new(tl0, tl1, tl2, tl3);
            strut_comp_v[s_idx] = F64x4::new(sc0_v, sc1_v, sc2_v, sc3_v);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn pack_hinges_cpg_x4<const HINGE_MODE: u8>(
        c_muts: [&mut MechanicsCache; 4],
        cpg_sc0: &[f64; 8],
        cpg_sc1: &[f64; 8],
        cpg_sc2: &[f64; 8],
        cpg_sc3: &[f64; 8],
        turn0: f64,
        turn1: f64,
        turn2: f64,
        turn3: f64,
        e1_v: &[F64x4; 3],
        e2_v: &[F64x4; 3],
        n0_v: &[F64x4; 3],
        hinge_comp: f64,
        hg_abc: &mut [[u8; 4]; MAX_PAIR_HINGES],
        hg_nax_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_nay_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_naz_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_target_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_comp_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_jw_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_flip_v: &mut [F64x4; MAX_PAIR_HINGES],
    ) -> usize {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let [cm0, cm1, cm2, cm3] = c_muts;
        let same_geom = std::sync::Arc::ptr_eq(&cm0.geom, &cm1.geom)
            && std::sync::Arc::ptr_eq(&cm0.geom, &cm2.geom)
            && std::sync::Arc::ptr_eq(&cm0.geom, &cm3.geom);
        let n_h = cm0
            .n_hinges
            .min(cm1.n_hinges)
            .min(cm2.n_hinges)
            .min(cm3.n_hinges)
            .min(MAX_PAIR_HINGES);
        if n_h > 0 {
            let prep_turn = |tb: f64, c: &MechanicsCache| {
                let t = (tb * c.geom.turn_sign).clamp(-0.75, 0.75);
                let tn = (t / (BEND_GAIN * 0.65)).clamp(-1.0, 1.0);
                let bt = t * c.geom.curv_scale;
                (0.65 * tn, bt, 0.85 * bt, 0.35 * bt)
            };
            let (sl0, bt0, b85_0, b35_0) = prep_turn(turn0, cm0);
            let (sl1, bt1, b85_1, b35_1) = prep_turn(turn1, cm1);
            let (sl2, bt2, b85_2, b35_2) = prep_turn(turn2, cm2);
            let (sl3, bt3, b85_3, b35_3) = prep_turn(turn3, cm3);
            let steer_lat_v = F64x4::new(sl0, sl1, sl2, sl3);
            let bend_turn_v = F64x4::new(bt0, bt1, bt2, bt3);
            let b85_v = F64x4::new(b85_0, b85_1, b85_2, b85_3);
            let b35_v = F64x4::new(b35_0, b35_1, b35_2, b35_3);
            let neg_145 = F64x4::splat(-1.45);
            let pos_145 = F64x4::splat(1.45);
            let signed_lo = F64x4::splat(-std::f64::consts::PI + 0.30);
            let signed_hi = F64x4::splat(std::f64::consts::PI - 0.30);
            let (hh_mut0, hm0) = cm0.hot_hinges_and_meta_mut();
            let (hh_mut1, hm1) = cm1.hot_hinges_and_meta_mut();
            let (hh_mut2, hm2) = cm2.hot_hinges_and_meta_mut();
            let (hh_mut3, hm3) = cm3.hot_hinges_and_meta_mut();
            for h_i in 0..n_h {
                let (h0, m0_h) = (&mut hh_mut0[h_i], &hm0[h_i]);
                let (h1, m1_h) = (&mut hh_mut1[h_i], &hm1[h_i]);
                let (h2, m2_h) = (&mut hh_mut2[h_i], &hm2[h_i]);
                let (h3, m3_h) = (&mut hh_mut3[h_i], &hm3[h_i]);
                let is_u3d = if HINGE_MODE == 3 {
                    debug_assert!(h0.unsigned_3d);
                    true
                } else {
                    HINGE_MODE != 0 && h0.unsigned_3d
                };
                assert!(
                    usize::from(h0.a) < INLINE_NODES
                        && usize::from(h0.b) < INLINE_NODES
                        && usize::from(h0.c) < INLINE_NODES
                );
                hg_abc[h_i] = [h0.a, h0.b, h0.c, u8::from(h0.unsigned_3d)];
                hg_flip_v[h_i] = zero;
                hg_comp_v[h_i] = F64x4::splat(if h0.is_root_ring { 4.0 * hinge_comp } else { hinge_comp });
                hg_jw_v[h_i] = F64x4::new(h0.jacobi_w, h1.jacobi_w, h2.jacobi_w, h3.jacobi_w);
                if !is_u3d {
                    let (nrx, nry, nrz) = if same_geom {
                        (
                            F64x4::splat(m0_h.n_ref[0]),
                            F64x4::splat(m0_h.n_ref[1]),
                            F64x4::splat(m0_h.n_ref[2]),
                        )
                    } else {
                        (
                            F64x4::new(m0_h.n_ref[0], m1_h.n_ref[0], m2_h.n_ref[0], m3_h.n_ref[0]),
                            F64x4::new(m0_h.n_ref[1], m1_h.n_ref[1], m2_h.n_ref[1], m3_h.n_ref[1]),
                            F64x4::new(m0_h.n_ref[2], m1_h.n_ref[2], m2_h.n_ref[2], m3_h.n_ref[2]),
                        )
                    };
                    let nax = e1_v[0].vmul(nrx).vadd(e2_v[0].vmul(nry)).vadd(n0_v[0].vmul(nrz));
                    let nay = e1_v[1].vmul(nrx).vadd(e2_v[1].vmul(nry)).vadd(n0_v[1].vmul(nrz));
                    let naz = e1_v[2].vmul(nrx).vadd(e2_v[2].vmul(nry)).vadd(n0_v[2].vmul(nrz));
                    hg_nax_v[h_i] = nax;
                    hg_nay_v[h_i] = nay;
                    hg_naz_v[h_i] = naz;
                    let nax_a = nax.to_array();
                    let nay_a = nay.to_array();
                    let naz_a = naz.to_array();
                    h0.n_active = [nax_a[0], nay_a[0], naz_a[0]];
                    h1.n_active = [nax_a[1], nay_a[1], naz_a[1]];
                    h2.n_active = [nax_a[2], nay_a[2], naz_a[2]];
                    h3.n_active = [nax_a[3], nay_a[3], naz_a[3]];
                }
                let act_v = vclamp_x4(
                    F64x4::new(
                        cpg_sc0[usize::from(h0.b_cpg_slot & 7)],
                        cpg_sc1[usize::from(h1.b_cpg_slot & 7)],
                        cpg_sc2[usize::from(h2.b_cpg_slot & 7)],
                        cpg_sc3[usize::from(h3.b_cpg_slot & 7)],
                    ),
                    neg_one,
                    one,
                );
                let (lat_arm_v, bend_gain_v, yaw_align_v) = if same_geom {
                    (
                        F64x4::splat(m0_h.lat_arm),
                        F64x4::splat(m0_h.bend_gain),
                        F64x4::splat(m0_h.yaw_align),
                    )
                } else {
                    (
                        F64x4::new(m0_h.lat_arm, m1_h.lat_arm, m2_h.lat_arm, m3_h.lat_arm),
                        F64x4::new(m0_h.bend_gain, m1_h.bend_gain, m2_h.bend_gain, m3_h.bend_gain),
                        F64x4::new(m0_h.yaw_align, m1_h.yaw_align, m2_h.yaw_align, m3_h.yaw_align),
                    )
                };
                let act_steered = vclamp_x4(
                    act_v.vmul(one.vsub(steer_lat_v.vmul(lat_arm_v))),
                    neg_145,
                    pos_145,
                );
                let target_v = if is_u3d {
                    let (p0_v, lo_v, hi_v) = if same_geom {
                        (
                            F64x4::splat(m0_h.p0),
                            F64x4::splat(m0_h.lo),
                            F64x4::splat(m0_h.hi),
                        )
                    } else {
                        (
                            F64x4::new(m0_h.p0, m1_h.p0, m2_h.p0, m3_h.p0),
                            F64x4::new(m0_h.lo, m1_h.lo, m2_h.lo, m3_h.lo),
                            F64x4::new(m0_h.hi, m1_h.hi, m2_h.hi, m3_h.hi),
                        )
                    };
                    let act_cl = vclamp_x4(act_steered, neg_one, one);
                    let steer_term = if h0.is_root_ring {
                        b35_v.vmul(lat_arm_v)
                    } else {
                        b85_v.vmul(yaw_align_v).vadd(b35_v.vmul(lat_arm_v))
                    };
                    let t_raw = p0_v.vadd(bend_gain_v.vmul(act_cl)).vadd(steer_term);
                    vclamp_x4(t_raw, lo_v, hi_v)
                } else {
                    let phi_rest_v = if same_geom {
                        F64x4::splat(m0_h.phi_rest)
                    } else {
                        F64x4::new(m0_h.phi_rest, m1_h.phi_rest, m2_h.phi_rest, m3_h.phi_rest)
                    };
                    let t_raw = phi_rest_v
                        .vadd(bend_gain_v.vmul(act_steered))
                        .vadd(bend_turn_v.vmul(yaw_align_v));
                    vclamp_x4(t_raw, signed_lo, signed_hi)
                };
                hg_target_v[h_i] = target_v;
                let t_arr = target_v.to_array();
                h0.target = t_arr[0];
                h1.target = t_arr[1];
                h2.target = t_arr[2];
                h3.target = t_arr[3];
            }
        }
        n_h
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn resolve_substep_tangents_x4(
        n: usize,
        parent_arr: &[u8; INLINE_NODES],
        px: &[F64x4; INLINE_NODES],
        py: &[F64x4; INLINE_NODES],
        pz: &[F64x4; INLINE_NODES],
        hots: [&[HotNode]; 4],
        colds: [&[ColdNode]; 4],
        body_rots: [&Mat3; 4],
        tx_v: &mut [F64x4; INLINE_NODES],
        ty_v: &mut [F64x4; INLINE_NODES],
        tz_v: &mut [F64x4; INLINE_NODES],
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let tol24 = F64x4::splat(1e-24);
        let tol09 = F64x4::splat(0.09);
        let mut tax = [zero; INLINE_NODES];
        let mut tay = [zero; INLINE_NODES];
        let mut taz = [zero; INLINE_NODES];
        let mut t_deg_s = [0u8; INLINE_NODES];
        let mut all_edges_ok = true;
        for i in 1..n {
            let p_idx = parent_arr[i];
            if p_idx != 255 {
                let pi = usize::from(p_idx) & 7;
                let dx = px[i].vsub(px[pi]);
                let dy = py[i].vsub(py[pi]);
                let dz = pz[i].vsub(pz[pi]);
                let len2 = dot3_x4([dx, dy, dz], [dx, dy, dz]);
                if len2.vgt(tol24).movemask() == 15 {
                    let inv_l = one.vdiv(len2.vsqrt());
                    let ex = dx.vmul(inv_l);
                    let ey = dy.vmul(inv_l);
                    let ez = dz.vmul(inv_l);
                    tax[i] = tax[i].vadd(ex);
                    tay[i] = tay[i].vadd(ey);
                    taz[i] = taz[i].vadd(ez);
                    tax[pi] = tax[pi].vadd(ex);
                    tay[pi] = tay[pi].vadd(ey);
                    taz[pi] = taz[pi].vadd(ez);
                    t_deg_s[i] += 1;
                    t_deg_s[pi] += 1;
                } else {
                    all_edges_ok = false;
                    break;
                }
            }
        }
        if !all_edges_ok {
            Self::resolve_tangents_full_cold_x4(
                n, parent_arr, px, py, pz, hots, colds, body_rots, tx_v, ty_v, tz_v,
            );
            return;
        }
        for i in 0..n {
            let td = t_deg_s[i];
            if td == 1 {
                tx_v[i] = tax[i];
                ty_v[i] = tay[i];
                tz_v[i] = taz[i];
            } else if td == 0 {
                let r0 = mat3_mul_vec(body_rots[0], colds[0][i].rest_axis);
                let r1 = mat3_mul_vec(body_rots[1], colds[1][i].rest_axis);
                let r2 = mat3_mul_vec(body_rots[2], colds[2][i].rest_axis);
                let r3 = mat3_mul_vec(body_rots[3], colds[3][i].rest_axis);
                tx_v[i] = F64x4::new(r0[0], r1[0], r2[0], r3[0]);
                ty_v[i] = F64x4::new(r0[1], r1[1], r2[1], r3[1]);
                tz_v[i] = F64x4::new(r0[2], r1[2], r2[2], r3[2]);
            } else {
                let (ax, ay, az) = (tax[i], tay[i], taz[i]);
                let tn2 = dot3_x4([ax, ay, az], [ax, ay, az]);
                let mm = tn2.vgt(tol09).movemask();
                if mm == 15 {
                    let inv_t = one.vdiv(tn2.vsqrt());
                    tx_v[i] = ax.vmul(inv_t);
                    ty_v[i] = ay.vmul(inv_t);
                    tz_v[i] = az.vmul(inv_t);
                } else if mm == 0 && parent_arr[i] == 255 {
                    let r0 = mat3_mul_vec(body_rots[0], colds[0][i].rest_axis);
                    let r1 = mat3_mul_vec(body_rots[1], colds[1][i].rest_axis);
                    let r2 = mat3_mul_vec(body_rots[2], colds[2][i].rest_axis);
                    let r3 = mat3_mul_vec(body_rots[3], colds[3][i].rest_axis);
                    tx_v[i] = F64x4::new(r0[0], r1[0], r2[0], r3[0]);
                    ty_v[i] = F64x4::new(r0[1], r1[1], r2[1], r3[1]);
                    tz_v[i] = F64x4::new(r0[2], r1[2], r2[2], r3[2]);
                } else {
                    let (txi, tyi, tzi) = Self::resolve_single_tangent_cold_x4(
                        i,
                        td,
                        ax,
                        ay,
                        az,
                        parent_arr,
                        px,
                        py,
                        pz,
                        hots,
                        colds,
                        body_rots,
                    );
                    tx_v[i] = txi;
                    ty_v[i] = tyi;
                    tz_v[i] = tzi;
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
    pub(super) extern "sysv64-unwind" fn finish_quad_epilogue_x4<const CAP: usize>(
        n: usize,
        any_hydro_any: bool,
        rest_3d: bool,
        px: &[F64x4; CAP],
        py: &[F64x4; CAP],
        pz: &[F64x4; CAP],
        mi_v: &[F64x4; CAP],
        rads: [&[f64]; 4],
        bx_v: F64x4,
        by_v: F64x4,
        bz_v: F64x4,
        inv_mt_v: F64x4,
        c_muts: [&mut MechanicsCache; 4],
        cached_rots: [&mut Option<Box<Mat3>>; 4],
        rest_fwds: &[f64; 4],
        out_res: &mut core::mem::MaybeUninit<[([f64; 3], Option<f64>, f64, f64, f64); 4]>,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        assert!(
            n <= CAP
                && rads[0].len() >= n
                && rads[1].len() >= n
                && rads[2].len() >= n
                && rads[3].len() >= n
        );
        let (px_s, py_s, pz_s, mi_s) = (&px[..n], &py[..n], &pz[..n], &mi_v[..n]);
        let (rad0, rad1, rad2, rad3) = (&rads[0][..n], &rads[1][..n], &rads[2][..n], &rads[3][..n]);
        let same_nodes = std::sync::Arc::ptr_eq(&c_muts[0].nodes, &c_muts[1].nodes)
            && std::sync::Arc::ptr_eq(&c_muts[0].nodes, &c_muts[2].nodes)
            && std::sync::Arc::ptr_eq(&c_muts[0].nodes, &c_muts[3].nodes);
        let same_fast = same_nodes && !any_hydro_any;
        let (mut ax_v, mut ay_v, mut az_v) = (zero, zero, zero);
        let mut zlo_v = F64x4::splat(f64::INFINITY);
        let mut zhi_v = F64x4::splat(f64::NEG_INFINITY);
        let (px_root, py_root, pz_root) = (px[0], py[0], pz[0]);
        let mut has_3d_z = [rest_3d; 4];
        let (sc_v, ss_v, cov_v) = if same_fast {
            let cold0_all = c_muts[0].cold_nodes_slice();
            assert!(cold0_all.len() >= n);
            let cold0 = &cold0_all[..n];
            if rest_3d {
                let mut sc_v = zero;
                let mut ss_v = zero;
                let mut cov_v = [[zero; 3]; 3];
                for i in 0..n {
                    let cn0 = &cold0[i];
                    let r_i_v = F64x4::splat(cn0.r0);
                    let pxi = px_s[i];
                    let pyi = py_s[i];
                    let pzi = pz_s[i];
                    let zlo_i = pzi.vsub(r_i_v);
                    let zhi_i = pzi.vadd(r_i_v);
                    zlo_v = F64x4::vselect(zlo_i.vlt(zlo_v), zlo_i, zlo_v);
                    zhi_v = F64x4::vselect(zhi_i.vgt(zhi_v), zhi_i, zhi_v);
                    let dp_x = pxi.vsub(px_root);
                    let dp_y = pyi.vsub(py_root);
                    let dp_z = pzi.vsub(pz_root);
                    let mi = mi_s[i];
                    ax_v = ax_v.vadd(mi.vmul(pxi));
                    ay_v = ay_v.vadd(mi.vmul(pyi));
                    az_v = az_v.vadd(mi.vmul(pzi));
                    let mrx = F64x4::splat(cn0.m_rest_xyz[0]);
                    let mry = F64x4::splat(cn0.m_rest_xyz[1]);
                    let mrz = F64x4::splat(cn0.m_rest_xyz[2]);
                    let dx_mrx = dp_x.vmul(mrx);
                    let dy_mry = dp_y.vmul(mry);
                    let dy_mrx = dp_y.vmul(mrx);
                    let dx_mry = dp_x.vmul(mry);
                    sc_v = sc_v.vadd(dx_mrx.vadd(dy_mry));
                    ss_v = ss_v.vadd(dy_mrx.vsub(dx_mry));
                    cov_v[0][0] = cov_v[0][0].vadd(dx_mrx);
                    cov_v[0][1] = cov_v[0][1].vadd(dx_mry);
                    cov_v[0][2] = cov_v[0][2].vadd(dp_x.vmul(mrz));
                    cov_v[1][0] = cov_v[1][0].vadd(dy_mrx);
                    cov_v[1][1] = cov_v[1][1].vadd(dy_mry);
                    cov_v[1][2] = cov_v[1][2].vadd(dp_y.vmul(mrz));
                    cov_v[2][0] = cov_v[2][0].vadd(dp_z.vmul(mrx));
                    cov_v[2][1] = cov_v[2][1].vadd(dp_z.vmul(mry));
                    cov_v[2][2] = cov_v[2][2].vadd(dp_z.vmul(mrz));
                }
                (sc_v, ss_v, cov_v)
            } else {
                let (mut a00_v, mut a01_v, mut a10_v, mut a11_v, mut a20_v, mut a21_v) =
                    (zero, zero, zero, zero, zero, zero);
                let tol09_z = F64x4::splat(1e-9);
                let mut z_mask = 0i32;
                for i in 0..n {
                    let cn0 = &cold0[i];
                    let r_i_v = F64x4::splat(cn0.r0);
                    let pxi = px_s[i];
                    let pyi = py_s[i];
                    let pzi = pz_s[i];
                    let zlo_i = pzi.vsub(r_i_v);
                    let zhi_i = pzi.vadd(r_i_v);
                    zlo_v = F64x4::vselect(zlo_i.vlt(zlo_v), zlo_i, zlo_v);
                    zhi_v = F64x4::vselect(zhi_i.vgt(zhi_v), zhi_i, zhi_v);
                    let dp_x = pxi.vsub(px_root);
                    let dp_y = pyi.vsub(py_root);
                    let dp_z = pzi.vsub(pz_root);
                    let mi = mi_s[i];
                    ax_v = ax_v.vadd(mi.vmul(pxi));
                    ay_v = ay_v.vadd(mi.vmul(pyi));
                    az_v = az_v.vadd(mi.vmul(pzi));
                    let mrx = F64x4::splat(cn0.m_rest_xyz[0]);
                    let mry = F64x4::splat(cn0.m_rest_xyz[1]);
                    a00_v = a00_v.vadd(dp_x.vmul(mrx));
                    a01_v = a01_v.vadd(dp_x.vmul(mry));
                    a10_v = a10_v.vadd(dp_y.vmul(mrx));
                    a11_v = a11_v.vadd(dp_y.vmul(mry));
                    a20_v = a20_v.vadd(dp_z.vmul(mrx));
                    a21_v = a21_v.vadd(dp_z.vmul(mry));
                    z_mask |= dp_z.vabs().vgt(tol09_z).movemask();
                }
                for lane in 0..4 {
                    if (z_mask & (1 << lane)) != 0 {
                        has_3d_z[lane] = true;
                    }
                }
                (
                    a00_v.vadd(a11_v),
                    a10_v.vsub(a01_v),
                    [[a00_v, a01_v, zero], [a10_v, a11_v, zero], [a20_v, a21_v, zero]],
                )
            }
        } else {
            let (any_hydro0, any_hydro1, any_hydro2, any_hydro3) = (
                c_muts[0].geom.any_hydro,
                c_muts[1].geom.any_hydro,
                c_muts[2].geom.any_hydro,
                c_muts[3].geom.any_hydro,
            );
            let (hot0_all, cold0_all) = (c_muts[0].hot_nodes_slice(), c_muts[0].cold_nodes_slice());
            let (hot1_all, cold1_all) = (c_muts[1].hot_nodes_slice(), c_muts[1].cold_nodes_slice());
            let (hot2_all, cold2_all) = (c_muts[2].hot_nodes_slice(), c_muts[2].cold_nodes_slice());
            let (hot3_all, cold3_all) = (c_muts[3].hot_nodes_slice(), c_muts[3].cold_nodes_slice());
            assert!(
                hot0_all.len() >= n && cold0_all.len() >= n
                    && hot1_all.len() >= n && cold1_all.len() >= n
                    && hot2_all.len() >= n && cold2_all.len() >= n
                    && hot3_all.len() >= n && cold3_all.len() >= n
            );
            let (hot0, cold0) = (&hot0_all[..n], &cold0_all[..n]);
            let (hot1, cold1) = (&hot1_all[..n], &cold1_all[..n]);
            let (hot2, cold2) = (&hot2_all[..n], &cold2_all[..n]);
            let (hot3, cold3) = (&hot3_all[..n], &cold3_all[..n]);
            macro_rules! epilogue_r_i {
                ($i:expr) => {
                    if any_hydro_any {
                        F64x4::new(
                            if any_hydro0 && hot0[$i].is_hydro { rad0[$i] } else { cold0[$i].r0 },
                            if any_hydro1 && hot1[$i].is_hydro { rad1[$i] } else { cold1[$i].r0 },
                            if any_hydro2 && hot2[$i].is_hydro { rad2[$i] } else { cold2[$i].r0 },
                            if any_hydro3 && hot3[$i].is_hydro { rad3[$i] } else { cold3[$i].r0 },
                        )
                    } else {
                        F64x4::new(cold0[$i].r0, cold1[$i].r0, cold2[$i].r0, cold3[$i].r0)
                    }
                };
            }
            if rest_3d {
                let mut sc_v = zero;
                let mut ss_v = zero;
                let mut cov_v = [[zero; 3]; 3];
                for i in 0..n {
                    let r_i_v = epilogue_r_i!(i);
                    let pxi = px_s[i];
                    let pyi = py_s[i];
                    let pzi = pz_s[i];
                    let zlo_i = pzi.vsub(r_i_v);
                    let zhi_i = pzi.vadd(r_i_v);
                    zlo_v = F64x4::vselect(zlo_i.vlt(zlo_v), zlo_i, zlo_v);
                    zhi_v = F64x4::vselect(zhi_i.vgt(zhi_v), zhi_i, zhi_v);
                    let dp_x = pxi.vsub(px_root);
                    let dp_y = pyi.vsub(py_root);
                    let dp_z = pzi.vsub(pz_root);
                    let mi = mi_s[i];
                    ax_v = ax_v.vadd(mi.vmul(pxi));
                    ay_v = ay_v.vadd(mi.vmul(pyi));
                    az_v = az_v.vadd(mi.vmul(pzi));
                    let (mrx, mry, mrz) = (
                        F64x4::new(cold0[i].m_rest_xyz[0], cold1[i].m_rest_xyz[0], cold2[i].m_rest_xyz[0], cold3[i].m_rest_xyz[0]),
                        F64x4::new(cold0[i].m_rest_xyz[1], cold1[i].m_rest_xyz[1], cold2[i].m_rest_xyz[1], cold3[i].m_rest_xyz[1]),
                        F64x4::new(cold0[i].m_rest_xyz[2], cold1[i].m_rest_xyz[2], cold2[i].m_rest_xyz[2], cold3[i].m_rest_xyz[2]),
                    );
                    let dx_mrx = dp_x.vmul(mrx);
                    let dy_mry = dp_y.vmul(mry);
                    let dy_mrx = dp_y.vmul(mrx);
                    let dx_mry = dp_x.vmul(mry);
                    sc_v = sc_v.vadd(dx_mrx.vadd(dy_mry));
                    ss_v = ss_v.vadd(dy_mrx.vsub(dx_mry));
                    cov_v[0][0] = cov_v[0][0].vadd(dx_mrx);
                    cov_v[0][1] = cov_v[0][1].vadd(dx_mry);
                    cov_v[0][2] = cov_v[0][2].vadd(dp_x.vmul(mrz));
                    cov_v[1][0] = cov_v[1][0].vadd(dy_mrx);
                    cov_v[1][1] = cov_v[1][1].vadd(dy_mry);
                    cov_v[1][2] = cov_v[1][2].vadd(dp_y.vmul(mrz));
                    cov_v[2][0] = cov_v[2][0].vadd(dp_z.vmul(mrx));
                    cov_v[2][1] = cov_v[2][1].vadd(dp_z.vmul(mry));
                    cov_v[2][2] = cov_v[2][2].vadd(dp_z.vmul(mrz));
                }
                (sc_v, ss_v, cov_v)
            } else {
                let (mut a00_v, mut a01_v, mut a10_v, mut a11_v, mut a20_v, mut a21_v) =
                    (zero, zero, zero, zero, zero, zero);
                let tol09_z = F64x4::splat(1e-9);
                let mut z_mask = 0i32;
                for i in 0..n {
                    let r_i_v = epilogue_r_i!(i);
                    let pxi = px_s[i];
                    let pyi = py_s[i];
                    let pzi = pz_s[i];
                    let zlo_i = pzi.vsub(r_i_v);
                    let zhi_i = pzi.vadd(r_i_v);
                    zlo_v = F64x4::vselect(zlo_i.vlt(zlo_v), zlo_i, zlo_v);
                    zhi_v = F64x4::vselect(zhi_i.vgt(zhi_v), zhi_i, zhi_v);
                    let dp_x = pxi.vsub(px_root);
                    let dp_y = pyi.vsub(py_root);
                    let dp_z = pzi.vsub(pz_root);
                    let mi = mi_s[i];
                    ax_v = ax_v.vadd(mi.vmul(pxi));
                    ay_v = ay_v.vadd(mi.vmul(pyi));
                    az_v = az_v.vadd(mi.vmul(pzi));
                    let (mrx, mry) = (
                        F64x4::new(cold0[i].m_rest_xyz[0], cold1[i].m_rest_xyz[0], cold2[i].m_rest_xyz[0], cold3[i].m_rest_xyz[0]),
                        F64x4::new(cold0[i].m_rest_xyz[1], cold1[i].m_rest_xyz[1], cold2[i].m_rest_xyz[1], cold3[i].m_rest_xyz[1]),
                    );
                    a00_v = a00_v.vadd(dp_x.vmul(mrx));
                    a01_v = a01_v.vadd(dp_x.vmul(mry));
                    a10_v = a10_v.vadd(dp_y.vmul(mrx));
                    a11_v = a11_v.vadd(dp_y.vmul(mry));
                    a20_v = a20_v.vadd(dp_z.vmul(mrx));
                    a21_v = a21_v.vadd(dp_z.vmul(mry));
                    z_mask |= dp_z.vabs().vgt(tol09_z).movemask();
                }
                for lane in 0..4 {
                    if (z_mask & (1 << lane)) != 0 {
                        has_3d_z[lane] = true;
                    }
                }
                (
                    a00_v.vadd(a11_v),
                    a10_v.vsub(a01_v),
                    [[a00_v, a01_v, zero], [a10_v, a11_v, zero], [a20_v, a21_v, zero]],
                )
            }
        };
        let zlo = zlo_v.to_array();
        let zhi = zhi_v.to_array();
        let dcm_x_raw = ax_v.vsub(bx_v).vmul(inv_mt_v);
        let dcm_y_raw = ay_v.vsub(by_v).vmul(inv_mt_v);
        let dcm_z_raw = az_v.vsub(bz_v).vmul(inv_mt_v);
        let dcm_x = F64x4::vselect(dcm_x_raw.vis_finite(), dcm_x_raw, zero).to_array();
        let dcm_y = F64x4::vselect(dcm_y_raw.vis_finite(), dcm_y_raw, zero).to_array();
        let dcm_z = F64x4::vselect(dcm_z_raw.vis_finite(), dcm_z_raw, zero).to_array();

        let r2_v = sc_v.vmul(sc_v).vadd(ss_v.vmul(ss_v));
        let sc_arr = sc_v.to_array();
        let ss_arr = ss_v.to_array();
        let r2_arr = r2_v.to_array();
        let p_ok = [
            c_muts[0].geom.has_planar_extent && r2_arr[0] > c_muts[0].geom.rest_inertia_sq_tol,
            c_muts[1].geom.has_planar_extent && r2_arr[1] > c_muts[1].geom.rest_inertia_sq_tol,
            c_muts[2].geom.has_planar_extent && r2_arr[2] > c_muts[2].geom.rest_inertia_sq_tol,
            c_muts[3].geom.has_planar_extent && r2_arr[3] > c_muts[3].geom.rest_inertia_sq_tol,
        ];
        let yaws: [Option<f64>; 4] = if p_ok.iter().all(|&b| b) {
            let inv_r = one.vdiv(r2_v.vsqrt());
            let cy_v = sc_v.vmul(inv_r);
            let sy_v = ss_v.vmul(inv_r);
            let cy_a = cy_v.to_array();
            let sy_a = sy_v.to_array();
            let rots = if has_3d_z.iter().all(|&b| b) {
                let mut rots = core::mem::MaybeUninit::uninit();
                extract_so3_rotation_x4(&cov_v, cy_v, sy_v, &mut rots);
                unsafe { rots.assume_init() }
            } else if !has_3d_z.iter().any(|&b| b) {
                std::array::from_fn(|k| {
                    [[cy_a[k], -sy_a[k], 0.0], [sy_a[k], cy_a[k], 0.0], [0.0, 0.0, 1.0]]
                })
            } else {
                Self::extract_so3_mixed_cold_x4(&cov_v, cy_a, sy_a, has_3d_z)
            };
            let mut out_y = [None; 4];
            let mut use_fw = [false; 4];
            let mut at_y = [0.0f64; 4];
            let mut at_x = [0.0f64; 4];
            for k in 0..4 {
                c_muts[k].last_cy = cy_a[k];
                c_muts[k].last_sy = sy_a[k];
                c_muts[k].last_rot = rots[k];
                Self::set_cached_rot_opt(cached_rots[k], rots[k]);
                if has_3d_z[k] {
                    let [cf, sf] = c_muts[k].geom.rest_fwd_cs;
                    let fw = mat3_mul_vec(&rots[k], [cf, sf, 0.0]);
                    if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                        use_fw[k] = true;
                        at_y[k] = fw[1];
                        at_x[k] = fw[0];
                    } else {
                        at_y[k] = ss_arr[k];
                        at_x[k] = sc_arr[k];
                    }
                } else {
                    at_y[k] = ss_arr[k];
                    at_x[k] = sc_arr[k];
                }
            }
            let angles = unsafe {
                crate::simd4_math::atan2_x4_exact(
                    F64x4::load_unaligned(&at_y),
                    F64x4::load_unaligned(&at_x),
                )
            }
            .to_array();
            for k in 0..4 {
                let y = if use_fw[k] {
                    angles[k] - rest_fwds[k]
                } else {
                    angles[k]
                };
                c_muts[k].last_yaw = Some(y);
                c_muts[k].yaw_valid = true;
                out_y[k] = Some(y);
            }
            out_y
        } else {
            Self::finish_pelagic_quad_partial_yaw_cold(
                &cov_v,
                sc_arr,
                ss_arr,
                r2_arr,
                p_ok,
                has_3d_z,
                c_muts,
                cached_rots,
                *rest_fwds,
            )
        };
        out_res.write([
            ([dcm_x[0], dcm_y[0], dcm_z[0]], yaws[0], rest_fwds[0], zlo[0], zhi[0]),
            ([dcm_x[1], dcm_y[1], dcm_z[1]], yaws[1], rest_fwds[1], zlo[1], zhi[1]),
            ([dcm_x[2], dcm_y[2], dcm_z[2]], yaws[2], rest_fwds[2], zlo[2], zhi[2]),
            ([dcm_x[3], dcm_y[3], dcm_z[3]], yaws[3], rest_fwds[3], zlo[3], zhi[3]),
        ]);
        unsafe { crate::simd4::vzeroupper_after_ptr_win64(out_res.as_ptr()) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn apply_general_w_x4(idx: usize, v: [F64x4; 3], ro: &WebRoBuf) -> [F64x4; 3] {
        let i = idx & 7;
        let hw = ro.has_web_bits[i];
        if hw == 15 {
            let (a00, a01, a02) = (ro.wi00[i], ro.wi01[i], ro.wi02[i]);
            let (a11, a12, a22) = (ro.wi11[i], ro.wi12[i], ro.wi22[i]);
            return [
                a00.vmul(v[0]).vadd(a01.vmul(v[1])).vadd(a02.vmul(v[2])),
                a01.vmul(v[0]).vadd(a11.vmul(v[1])).vadd(a12.vmul(v[2])),
                a02.vmul(v[0]).vadd(a12.vmul(v[1])).vadd(a22.vmul(v[2])),
            ];
        }
        let t = [ro.tx_v[i], ro.ty_v[i], ro.tz_v[i]];
        let ia = ro.base_inv_a_v[i];
        let k = ro.base_d_inv_v[i].vmul(dot3_x4(t, v));
        let t_out = [
            ia.vmul(v[0]).vadd(k.vmul(t[0])),
            ia.vmul(v[1]).vadd(k.vmul(t[1])),
            ia.vmul(v[2]).vadd(k.vmul(t[2])),
        ];
        if hw == 0 {
            return t_out;
        }
        let (a00, a01, a02) = (ro.wi00[i], ro.wi01[i], ro.wi02[i]);
        let (a11, a12, a22) = (ro.wi11[i], ro.wi12[i], ro.wi22[i]);
        let w_out = [
            a00.vmul(v[0]).vadd(a01.vmul(v[1])).vadd(a02.vmul(v[2])),
            a01.vmul(v[0]).vadd(a11.vmul(v[1])).vadd(a12.vmul(v[2])),
            a02.vmul(v[0]).vadd(a12.vmul(v[1])).vadd(a22.vmul(v[2])),
        ];
        let m = ro.has_web_v[i];
        [
            F64x4::vselect(m, w_out[0], t_out[0]),
            F64x4::vselect(m, w_out[1], t_out[1]),
            F64x4::vselect(m, w_out[2], t_out[2]),
        ]
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn run_general_dist_scalar_cold_x4<const JACOBI: bool>(
        is_strut: bool,
        idx: usize,
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        pa.dist_cold_hits += 1;
        let ro = ctx.ro;
        let (ui, vi, t_len_v, comp_v, jw_v) = if is_strut {
            let s_idx = idx & 7;
            let [su, sv] = ctx.g0.strut_uv_inline[s_idx];
            (
                usize::from(su) & 7,
                usize::from(sv) & 7,
                ro.strut_target_v[s_idx],
                ro.strut_comp_v[s_idx],
                if JACOBI { ro.strut_jw_v[s_idx] } else { F64x4::splat(1.0) },
            )
        } else {
            let i = idx & 7;
            let pi0 = usize::from(ctx.g0.parent_inline[i]) & 7;
            (
                pi0,
                i,
                ro.t_len[i],
                ctx.len_comp_v,
                if JACOBI { ro.edge_jw_v[i] } else { F64x4::splat(1.0) },
            )
        };
        let tl_arr = t_len_v.to_array();
        let comp_arr = comp_v.to_array();
        let jw_arr = jw_v.to_array();
        let apply_w_lane = |node_i: usize, lane: usize, v: [f64; 3]| -> [f64; 3] {
            if (ro.has_web_bits[node_i] & (1 << lane)) != 0 {
                let (a00, a01, a02) = (ro.wi00[node_i].lane(lane), ro.wi01[node_i].lane(lane), ro.wi02[node_i].lane(lane));
                let (a11, a12, a22) = (ro.wi11[node_i].lane(lane), ro.wi12[node_i].lane(lane), ro.wi22[node_i].lane(lane));
                [
                    a00 * v[0] + a01 * v[1] + a02 * v[2],
                    a01 * v[0] + a11 * v[1] + a12 * v[2],
                    a02 * v[0] + a12 * v[1] + a22 * v[2],
                ]
            } else {
                let t = [ro.tx_v[node_i].lane(lane), ro.ty_v[node_i].lane(lane), ro.tz_v[node_i].lane(lane)];
                let ia = ro.base_inv_a_v[node_i].lane(lane);
                let k = ro.base_d_inv_v[node_i].lane(lane) * dot3(t, v);
                [ia * v[0] + k * t[0], ia * v[1] + k * t[1], ia * v[2] + k * t[2]]
            }
        };
        for lane in 0..4 {
            let pvi = [pa.px[vi].lane(lane), pa.py[vi].lane(lane), pa.pz[vi].lane(lane)];
            let pui = [pa.px[ui].lane(lane), pa.py[ui].lane(lane), pa.pz[ui].lane(lane)];
            let dx = sub3(pvi, pui);
            let l2 = dot3(dx, dx);
            if !(l2 >= 1e-30) {
                continue;
            }
            let l = libm::sqrt(l2);
            let wv_dx = apply_w_lane(vi, lane, dx);
            let wu_dx = apply_w_lane(ui, lane, dx);
            let denom_dx = dot3(dx, wv_dx) + dot3(dx, wu_dx) + comp_arr[lane] * l2;
            if !(denom_dx > 1e-24 * l2) {
                continue;
            }
            let inv_d = 1.0 / denom_dx;
            let lam = (l * (l - tl_arr[lane])) * inv_d;
            if JACOBI {
                let s = jw_arr[lane] * lam;
                pa.acc_x[vi] = pa.acc_x[vi].with_lane(lane, pa.acc_x[vi].lane(lane) - s * wv_dx[0]);
                pa.acc_y[vi] = pa.acc_y[vi].with_lane(lane, pa.acc_y[vi].lane(lane) - s * wv_dx[1]);
                pa.acc_z[vi] = pa.acc_z[vi].with_lane(lane, pa.acc_z[vi].lane(lane) - s * wv_dx[2]);
                pa.acc_x[ui] = pa.acc_x[ui].with_lane(lane, pa.acc_x[ui].lane(lane) + s * wu_dx[0]);
                pa.acc_y[ui] = pa.acc_y[ui].with_lane(lane, pa.acc_y[ui].lane(lane) + s * wu_dx[1]);
                pa.acc_z[ui] = pa.acc_z[ui].with_lane(lane, pa.acc_z[ui].lane(lane) + s * wu_dx[2]);
            } else {
                pa.px[vi] = pa.px[vi].with_lane(lane, pvi[0] - lam * wv_dx[0]);
                pa.py[vi] = pa.py[vi].with_lane(lane, pvi[1] - lam * wv_dx[1]);
                pa.pz[vi] = pa.pz[vi].with_lane(lane, pvi[2] - lam * wv_dx[2]);
                pa.px[ui] = pa.px[ui].with_lane(lane, pui[0] + lam * wu_dx[0]);
                pa.py[ui] = pa.py[ui].with_lane(lane, pui[1] + lam * wu_dx[1]);
                pa.pz[ui] = pa.pz[ui].with_lane(lane, pui[2] + lam * wu_dx[2]);
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn run_general_hinge_scalar_cold_x4<const JACOBI: bool>(
        lane_mask: i32,
        reason: u8,
        idx_h: usize,
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        pa.hinge_cold_hits += 1;
        match reason {
            0 => pa.hc_uv += 1,
            1 => pa.hc_planar += 1,
            2 => pa.hc_3d_col += 1,
            3 => pa.hc_3d_fast += 1,
            4 => pa.hc_3d_oop += 1,
            _ => pa.hc_pm_mix += 1,
        }
        let ro = ctx.ro;
        let pnx = ctx.plane_n_v[0].to_array();
        let pny = ctx.plane_n_v[1].to_array();
        let pnz = ctx.plane_n_v[2].to_array();
        let apply_w_lane = |idx: usize, lane: usize, v: [f64; 3]| -> [f64; 3] {
            if (ro.has_web_bits[idx] & (1 << lane)) != 0 {
                let (a00, a01, a02) = (ro.wi00[idx].lane(lane), ro.wi01[idx].lane(lane), ro.wi02[idx].lane(lane));
                let (a11, a12, a22) = (ro.wi11[idx].lane(lane), ro.wi12[idx].lane(lane), ro.wi22[idx].lane(lane));
                [
                    a00 * v[0] + a01 * v[1] + a02 * v[2],
                    a01 * v[0] + a11 * v[1] + a12 * v[2],
                    a02 * v[0] + a12 * v[1] + a22 * v[2],
                ]
            } else {
                let t = [ro.tx_v[idx].lane(lane), ro.ty_v[idx].lane(lane), ro.tz_v[idx].lane(lane)];
                let ia = ro.base_inv_a_v[idx].lane(lane);
                let k = ro.base_d_inv_v[idx].lane(lane) * dot3(t, v);
                [ia * v[0] + k * t[0], ia * v[1] + k * t[1], ia * v[2] + k * t[2]]
            }
        };
        for lane in 0..4 {
            if (lane_mask & (1 << lane)) == 0 {
                continue;
            }
            let hg = &ctx.hhs[lane][idx_h];
            let (a, b, c) = (usize::from(hg.a) & 7, usize::from(hg.b) & 7, usize::from(hg.c) & 7);
            let pn = [pnx[lane], pny[lane], pnz[lane]];
            let n_arg = if ctx.use_planar_motor && !hg.unsigned_3d {
                if dot3(hg.n_active, pn) < 0.0 {
                    [-pn[0], -pn[1], -pn[2]]
                } else {
                    pn
                }
            } else {
                hg.n_active
            };
            let xa = [pa.px[a].lane(lane), pa.py[a].lane(lane), pa.pz[a].lane(lane)];
            let xb = [pa.px[b].lane(lane), pa.py[b].lane(lane), pa.pz[b].lane(lane)];
            let xc = [pa.px[c].lane(lane), pa.py[c].lane(lane), pa.pz[c].lane(lane)];
            let comp = if hg.is_root_ring { 4.0 * ctx.hinge_comp } else { ctx.hinge_comp };
            let nodes = [a, b, c];
            let Some((lam, wa, wb, wc)) = eval_general_hinge_step_scalar(
                xa,
                xb,
                xc,
                n_arg,
                if hg.unsigned_3d { Some(ctx.body_rots[lane]) } else { None },
                hg.target,
                hg.unsigned_3d,
                comp,
                |slot, g| apply_w_lane(nodes[usize::from(slot)], lane, g),
            ) else {
                continue;
            };
            let s = if JACOBI { hg.jacobi_w * lam } else { lam };
            Self::commit_hinge_lane_scalar_x4::<JACOBI>(lane, a, b, c, s, wa, wb, wc, pa);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn commit_general_hinge_step_x4<const JACOBI: bool>(
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        wa: [F64x4; 3],
        wb: [F64x4; 3],
        wc: [F64x4; 3],
        raw_lt: F64x4,
        err: F64x4,
        ro: &WebRoBuf,
        pa: &mut PelagicPosBuf,
    ) {
        let need_cap = err.vabs().vgt(F64x4::splat(0.20));
        let lam = if need_cap.movemask() == 0 {
            raw_lt
        } else {
            cap_hinge_step_x4(raw_lt, wa, wb, wc, need_cap)
        };
        let s = if JACOBI { ro.hg_jw_v[idx_h].vmul(lam) } else { lam };
        if JACOBI {
            pa.acc_x[a0] = pa.acc_x[a0].vadd(s.vmul(wa[0]));
            pa.acc_y[a0] = pa.acc_y[a0].vadd(s.vmul(wa[1]));
            pa.acc_z[a0] = pa.acc_z[a0].vadd(s.vmul(wa[2]));
            pa.acc_x[b0] = pa.acc_x[b0].vadd(s.vmul(wb[0]));
            pa.acc_y[b0] = pa.acc_y[b0].vadd(s.vmul(wb[1]));
            pa.acc_z[b0] = pa.acc_z[b0].vadd(s.vmul(wb[2]));
            pa.acc_x[c0] = pa.acc_x[c0].vadd(s.vmul(wc[0]));
            pa.acc_y[c0] = pa.acc_y[c0].vadd(s.vmul(wc[1]));
            pa.acc_z[c0] = pa.acc_z[c0].vadd(s.vmul(wc[2]));
        } else {
            pa.px[a0] = pa.px[a0].vadd(s.vmul(wa[0]));
            pa.py[a0] = pa.py[a0].vadd(s.vmul(wa[1]));
            pa.pz[a0] = pa.pz[a0].vadd(s.vmul(wa[2]));
            pa.px[b0] = pa.px[b0].vadd(s.vmul(wb[0]));
            pa.py[b0] = pa.py[b0].vadd(s.vmul(wb[1]));
            pa.pz[b0] = pa.pz[b0].vadd(s.vmul(wb[2]));
            pa.px[c0] = pa.px[c0].vadd(s.vmul(wc[0]));
            pa.py[c0] = pa.py[c0].vadd(s.vmul(wc[1]));
            pa.pz[c0] = pa.pz[c0].vadd(s.vmul(wc[2]));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn commit_general_hinge_step_masked_x4<const JACOBI: bool>(
        lane_mask: F64x4,
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        wa: [F64x4; 3],
        wb: [F64x4; 3],
        wc: [F64x4; 3],
        raw_lt: F64x4,
        err: F64x4,
        ro: &WebRoBuf,
        pa: &mut PelagicPosBuf,
    ) {
        let need_cap = err.vabs().vgt(F64x4::splat(0.20)).vand(lane_mask);
        let lam = if need_cap.movemask() == 0 {
            raw_lt
        } else {
            cap_hinge_step_x4(raw_lt, wa, wb, wc, need_cap)
        };
        let s = if JACOBI { ro.hg_jw_v[idx_h].vmul(lam) } else { lam };
        if JACOBI {
            pa.acc_x[a0] = F64x4::vselect(lane_mask, pa.acc_x[a0].vadd(s.vmul(wa[0])), pa.acc_x[a0]);
            pa.acc_y[a0] = F64x4::vselect(lane_mask, pa.acc_y[a0].vadd(s.vmul(wa[1])), pa.acc_y[a0]);
            pa.acc_z[a0] = F64x4::vselect(lane_mask, pa.acc_z[a0].vadd(s.vmul(wa[2])), pa.acc_z[a0]);
            pa.acc_x[b0] = F64x4::vselect(lane_mask, pa.acc_x[b0].vadd(s.vmul(wb[0])), pa.acc_x[b0]);
            pa.acc_y[b0] = F64x4::vselect(lane_mask, pa.acc_y[b0].vadd(s.vmul(wb[1])), pa.acc_y[b0]);
            pa.acc_z[b0] = F64x4::vselect(lane_mask, pa.acc_z[b0].vadd(s.vmul(wb[2])), pa.acc_z[b0]);
            pa.acc_x[c0] = F64x4::vselect(lane_mask, pa.acc_x[c0].vadd(s.vmul(wc[0])), pa.acc_x[c0]);
            pa.acc_y[c0] = F64x4::vselect(lane_mask, pa.acc_y[c0].vadd(s.vmul(wc[1])), pa.acc_y[c0]);
            pa.acc_z[c0] = F64x4::vselect(lane_mask, pa.acc_z[c0].vadd(s.vmul(wc[2])), pa.acc_z[c0]);
        } else {
            pa.px[a0] = F64x4::vselect(lane_mask, pa.px[a0].vadd(s.vmul(wa[0])), pa.px[a0]);
            pa.py[a0] = F64x4::vselect(lane_mask, pa.py[a0].vadd(s.vmul(wa[1])), pa.py[a0]);
            pa.pz[a0] = F64x4::vselect(lane_mask, pa.pz[a0].vadd(s.vmul(wa[2])), pa.pz[a0]);
            pa.px[b0] = F64x4::vselect(lane_mask, pa.px[b0].vadd(s.vmul(wb[0])), pa.px[b0]);
            pa.py[b0] = F64x4::vselect(lane_mask, pa.py[b0].vadd(s.vmul(wb[1])), pa.py[b0]);
            pa.pz[b0] = F64x4::vselect(lane_mask, pa.pz[b0].vadd(s.vmul(wb[2])), pa.pz[b0]);
            pa.px[c0] = F64x4::vselect(lane_mask, pa.px[c0].vadd(s.vmul(wc[0])), pa.px[c0]);
            pa.py[c0] = F64x4::vselect(lane_mask, pa.py[c0].vadd(s.vmul(wc[1])), pa.py[c0]);
            pa.pz[c0] = F64x4::vselect(lane_mask, pa.pz[c0].vadd(s.vmul(wc[2])), pa.pz[c0]);
        }
    }
}

macro_rules! general_hinge_planar_body_x4 {
        ($jacobi:expr, $idx_h:expr, $a0:expr, $b0:expr, $c0:expr, $u:expr, $v:expr, $u2:expr, $v2:expr, $n_arg:expr, $n2:expr, $ctx:expr, $pa:expr) => {
            'general_planar: {
                let ro = $ctx.ro;
                let zero = F64x4::splat(0.0);
                let one = F64x4::splat(1.0);
                let pi = F64x4::splat(std::f64::consts::PI);
                let tol12 = F64x4::splat(1e-12);
                let tol24 = F64x4::splat(1e-24);
                let unit_mask = $n2.vsub(one).vabs().vlt(tol12);
                let n_unit = if unit_mask.movemask() == 15 {
                    $n_arg
                } else {
                    let inv_n = one.vdiv($n2.vsqrt());
                    [
                        F64x4::vselect(unit_mask, $n_arg[0], $n_arg[0].vmul(inv_n)),
                        F64x4::vselect(unit_mask, $n_arg[1], $n_arg[1].vmul(inv_n)),
                        F64x4::vselect(unit_mask, $n_arg[2], $n_arg[2].vmul(inv_n)),
                    ]
                };
                let u_nu = dot3_x4($u, n_unit);
                let v_nu = dot3_x4($v, n_unit);
                let u_p = [
                    $u[0].vsub(u_nu.vmul(n_unit[0])),
                    $u[1].vsub(u_nu.vmul(n_unit[1])),
                    $u[2].vsub(u_nu.vmul(n_unit[2])),
                ];
                let v_p = [
                    $v[0].vsub(v_nu.vmul(n_unit[0])),
                    $v[1].vsub(v_nu.vmul(n_unit[1])),
                    $v[2].vsub(v_nu.vmul(n_unit[2])),
                ];
                let u_p2 = dot3_x4(u_p, u_p);
                let v_p2 = dot3_x4(v_p, v_p);
                let w = cross3_x4($v, $u);
                let s = dot3_x4(n_unit, w);
                let c = dot3_x4(u_p, v_p).vneg();
                let as_ = s.vabs();
                let ac_ = c.vabs();
                let as_le_ac = as_.vle(ac_);
                let m = F64x4::vselect(as_le_ac, ac_, as_);
                let min_sc = F64x4::vselect(as_le_ac, as_, ac_);
                let geom_ok = u_p2
                    .vge(tol12.vmul($u2))
                    .vand(v_p2.vge(tol12.vmul($v2)))
                    .vand(u_p2.vge(tol24))
                    .vand(v_p2.vge(tol24))
                    .vand(m.vge(F64x4::splat(1e-30)));
                if geom_ok.movemask() != 15 {
                    Self::run_general_hinge_scalar_cold_x4::<$jacobi>(0xF, 1, $idx_h, $ctx, $pa);
                    break 'general_planar;
                }
                let nu = cross3_x4(n_unit, $u);
                let nv = cross3_x4(n_unit, $v);
                let ga_raw = [
                    nu[0].vneg().vmul(v_p2),
                    nu[1].vneg().vmul(v_p2),
                    nu[2].vneg().vmul(v_p2),
                ];
                let gc_raw = [nv[0].vmul(u_p2), nv[1].vmul(u_p2), nv[2].vmul(u_p2)];
                let gb_raw = [
                    ga_raw[0].vadd(gc_raw[0]).vneg(),
                    ga_raw[1].vadd(gc_raw[1]).vneg(),
                    ga_raw[2].vadd(gc_raw[2]).vneg(),
                ];
                let wa_raw = Self::apply_general_w_x4($a0, ga_raw, ro);
                let d_a = dot3_x4(ga_raw, wa_raw);
                let wb_raw = Self::apply_general_w_x4($b0, gb_raw, ro);
                let d_ab = d_a.vadd(dot3_x4(gb_raw, wb_raw));
                let wc_raw = Self::apply_general_w_x4($c0, gc_raw, ro);
                let up_vp = u_p2.vmul(v_p2);
                let up_vp2 = up_vp.vmul(up_vp);
                let denom_raw = d_ab.vadd(dot3_x4(gc_raw, wc_raw)).vadd(up_vp2.vmul(ro.hg_comp_v[$idx_h]));
                let prod = m.vmul(denom_raw);
                let fast_ok = prod
                    .vis_finite()
                    .vand(prod.vgt(F64x4::splat(1.0e-150)))
                    .vand(prod.vlt(F64x4::splat(1.0e150)))
                    .vand(denom_raw.vgt(tol24.vmul(up_vp2)))
                    .vand(denom_raw.vis_finite());
                if fast_ok.movemask() != 15 {
                    Self::run_general_hinge_scalar_cold_x4::<$jacobi>(0xF, 1, $idx_h, $ctx, $pa);
                    break 'general_planar;
                }
                let inv_all = one.vdiv(prod);
                let inv_m = denom_raw.vmul(inv_all);
                let inv_dm_raw = m.vmul(inv_all);
                let at = fast_atan_01_x4(min_sc.vmul(inv_m).vclamp01());
                let alpha = F64x4::vselect(as_le_ac, at, F64x4::splat(std::f64::consts::FRAC_PI_2).vsub(at));
                let beta = F64x4::vselect(c.vlt(zero), pi.vsub(alpha), alpha);
                let phi = F64x4::vselect(s.vlt(zero), beta.vneg(), beta);
                let err0 = phi.vsub(ro.hg_target_v[$idx_h]);
                let tau = F64x4::splat(std::f64::consts::TAU);
                let err = F64x4::vselect(
                    err0.vgt(pi),
                    err0.vsub(tau),
                    F64x4::vselect(err0.vlt(pi.vneg()), err0.vadd(tau), err0),
                );
                let raw_lt = err.vneg().vmul(up_vp).vmul(inv_dm_raw);
                Self::commit_general_hinge_step_x4::<$jacobi>(
                    $idx_h, $a0, $b0, $c0, wa_raw, wb_raw, wc_raw, raw_lt, err, ro, $pa,
                );
            }
        };
    }

    macro_rules! general_hinge_3d_body_x4 {
        ($unsigned_3d:expr, $jacobi:expr, $idx_h:expr, $a0:expr, $b0:expr, $c0:expr, $u:expr, $v:expr, $u2:expr, $v2:expr, $u2v2:expr, $n_arg:expr, $ctx:expr, $pa:expr) => {
            'general_3d: {
                let ro = $ctx.ro;
                let zero = F64x4::splat(0.0);
                let one = F64x4::splat(1.0);
                let pi = F64x4::splat(std::f64::consts::PI);
                let tol24 = F64x4::splat(1e-24);
                let lo150 = F64x4::splat(1.0e-150);
                let hi150 = F64x4::splat(1.0e150);
                let uv_dot = dot3_x4($u, $v).vneg();
                let w = cross3_x4($v, $u);
                let w2 = dot3_x4(w, w);
                if w2.vle(F64x4::splat(1e-8).vmul($u2v2)).movemask() != 0 {
                    Self::run_general_hinge_scalar_cold_x4::<$jacobi>(0xF, 2, $idx_h, $ctx, $pa);
                    break 'general_3d;
                }
                let w_len = w2.vsqrt();
                let lu_lv = $u2v2.vsqrt();
                let ca = cross3_x4(w, $u);
                let cc = cross3_x4(w, $v);
                let ga_t = [
                    ca[0].vneg().vmul($v2),
                    ca[1].vneg().vmul($v2),
                    ca[2].vneg().vmul($v2),
                ];
                let gc_t = [cc[0].vmul($u2), cc[1].vmul($u2), cc[2].vmul($u2)];
                let gb_t = [
                    ga_t[0].vadd(gc_t[0]).vneg(),
                    ga_t[1].vadd(gc_t[1]).vneg(),
                    ga_t[2].vadd(gc_t[2]).vneg(),
                ];
                let wa_t = Self::apply_general_w_x4($a0, ga_t, ro);
                let d_a = dot3_x4(ga_t, wa_t);
                let wb_t = Self::apply_general_w_x4($b0, gb_t, ro);
                let d_ab = d_a.vadd(dot3_x4(gb_t, wb_t));
                let wc_t = Self::apply_general_w_x4($c0, gc_t, ro);
                let scale = w_len.vmul($u2v2);
                let scale2 = w2.vmul($u2v2.vmul($u2v2));
                let denom_t_mass = d_ab.vadd(dot3_x4(gc_t, wc_t)).vadd(scale2.vmul(ro.hg_comp_v[$idx_h]));
                let uv_ge0 = uv_dot.vge(zero);
                let denom_ang = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
                let (raw_lt, err) = if $unsigned_3d {
                    let prod = denom_ang.vmul(denom_t_mass);
                    let fast_ok = prod
                        .vis_finite()
                        .vand(prod.vgt(lo150))
                        .vand(prod.vlt(hi150))
                        .vand(denom_t_mass.vgt(tol24.vmul(scale2)))
                        .vand(denom_t_mass.vis_finite());
                    if fast_ok.movemask() != 15 {
                        Self::run_general_hinge_scalar_cold_x4::<$jacobi>(0xF, 3, $idx_h, $ctx, $pa);
                        break 'general_3d;
                    }
                    let inv_both = one.vdiv(prod);
                    let inv_da = denom_t_mass.vmul(inv_both);
                    let inv_dm = denom_ang.vmul(inv_both);
                    let t_arg = w_len.vmul(inv_da).vclamp01();
                    let theta_p = F64x4::splat(2.0).vmul(fast_atan_01_x4(t_arg));
                    let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                    let err = theta.vsub(ro.hg_target_v[$idx_h]);
                    (err.vneg().vmul(scale).vmul(inv_dm), err)
                } else {
                    let w_da = w_len.vmul(denom_ang);
                    let prod = w_da.vmul(denom_t_mass);
                    let fast_ok = prod
                        .vis_finite()
                        .vand(prod.vgt(lo150))
                        .vand(prod.vlt(hi150))
                        .vand(denom_t_mass.vgt(tol24.vmul(scale2)))
                        .vand(denom_t_mass.vis_finite());
                    if fast_ok.movemask() != 15 {
                        Self::run_general_hinge_scalar_cold_x4::<$jacobi>(0xF, 3, $idx_h, $ctx, $pa);
                        break 'general_3d;
                    }
                    let inv_all = one.vdiv(prod);
                    let inv_dm = w_da.vmul(inv_all);
                    let inv_w_da = denom_t_mass.vmul(inv_all);
                    let inv_w = denom_ang.vmul(inv_w_da);
                    let inv_da = w_len.vmul(inv_w_da);
                    let bh_dot_n = dot3_x4(w, $n_arg).vmul(inv_w);
                    let oop = uv_dot
                        .vgt(zero)
                        .vand(w2.vlt(F64x4::splat(0.02).vmul($u2v2)))
                        .vand(bh_dot_n.vabs().vlt(F64x4::splat(0.5)));
                    let oop_m = oop.movemask();
                    if oop_m != 0 {
                        if oop_m != 15 {
                            let t_arg = w_len.vmul(inv_da).vclamp01();
                            let theta_p = F64x4::splat(2.0).vmul(fast_atan_01_x4(t_arg));
                            let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                            let err = theta.vsub(ro.hg_target_v[$idx_h].vmul(bh_dot_n));
                            let raw_lt = err.vneg().vmul(scale).vmul(inv_dm);
                            let reg_v = oop.vandnot(fast_ok);
                            Self::commit_general_hinge_step_masked_x4::<$jacobi>(
                                reg_v, $idx_h, $a0, $b0, $c0, wa_t, wb_t, wc_t, raw_lt, err, ro, $pa,
                            );
                        }
                        Self::eval_general_hinge_oop_cold_entry_x4::<$jacobi>(
                            &oop, oop_m, $idx_h, $a0, $b0, $c0, &$n_arg, $ctx, $pa,
                        );
                        break 'general_3d;
                    }
                    let t_arg = w_len.vmul(inv_da).vclamp01();
                    let theta_p = F64x4::splat(2.0).vmul(fast_atan_01_x4(t_arg));
                    let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                    let err = theta.vsub(ro.hg_target_v[$idx_h].vmul(bh_dot_n));
                    (err.vneg().vmul(scale).vmul(inv_dm), err)
                };
                Self::commit_general_hinge_step_x4::<$jacobi>(
                    $idx_h, $a0, $b0, $c0, wa_t, wb_t, wc_t, raw_lt, err, ro, $pa,
                );
            }
        };
    }

impl Mechanics {
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_general_hinge_oop_cold_entry_x4<const JACOBI: bool>(
        oop_v: &F64x4,
        oop_m: i32,
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        n_arg: &[F64x4; 3],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        Self::eval_general_hinge_oop_x4::<JACOBI>(
            *oop_v, oop_m, idx_h, a0, b0, c0, *n_arg, ctx, pa,
        );
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_general_hinge_oop_x4<const JACOBI: bool>(
        oop_v: F64x4,
        oop_m: i32,
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        n_arg: [F64x4; 3],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let ro = ctx.ro;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let two = F64x4::splat(2.0);
        let pi = F64x4::splat(std::f64::consts::PI);
        let tol18 = F64x4::splat(1e-18);
        let tol24 = F64x4::splat(1e-24);
        let u = [
            pa.px[a0].vsub(pa.px[b0]),
            pa.py[a0].vsub(pa.py[b0]),
            pa.pz[a0].vsub(pa.pz[b0]),
        ];
        let v = [
            pa.px[c0].vsub(pa.px[b0]),
            pa.py[c0].vsub(pa.py[b0]),
            pa.pz[c0].vsub(pa.pz[b0]),
        ];
        let u2 = dot3_x4(u, u);
        let v2 = dot3_x4(v, v);
        let u2v2 = u2.vmul(v2);
        let uv_dot = dot3_x4(u, v).vneg();
        let w = cross3_x4(v, u);
        let w2 = dot3_x4(w, w);
        let w_len = F64x4::vselect(oop_v, w2, one).vsqrt();
        let lu_lv = F64x4::vselect(oop_v, u2v2, one).vsqrt();
        let uv_ge0 = uv_dot.vge(zero);
        let denom_t = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
        let w_u2v2 = w_len.vmul(u2v2);
        let prod_fb = w_u2v2.vmul(denom_t);
        let prod_ok = oop_v.vand(prod_fb.vis_finite()).vand(prod_fb.vgt(zero));
        let inv_all = one.vdiv(F64x4::vselect(prod_ok, prod_fb, one));
        let inv_w_uv = denom_t.vmul(inv_all);
        let inv_dt = w_u2v2.vmul(inv_all);
        let inv_w = u2v2.vmul(inv_w_uv);
        let w_inv_uv = w_len.vmul(inv_w_uv);
        let inv_u2 = v2.vmul(w_inv_uv);
        let inv_v2 = u2.vmul(w_inv_uv);
        let bh = [w[0].vmul(inv_w), w[1].vmul(inv_w), w[2].vmul(inv_w)];
        let t_arg = w_len.vmul(inv_dt).vclamp01();
        let theta_p = two.vmul(fast_atan_01_x4(t_arg));
        let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
        let bh_dot_n_fb = dot3_x4(bh, n_arg);
        let still_oop = prod_ok
            .vand(uv_dot.vgt(zero))
            .vand(w2.vlt(F64x4::splat(0.02).vmul(u2v2)))
            .vand(bh_dot_n_fb.vabs().vlt(F64x4::splat(0.5)));

        let k = dot3_x4(u, n_arg).vmul(inv_u2);
        let bh_raw = [
            n_arg[0].vsub(k.vmul(u[0])),
            n_arg[1].vsub(k.vmul(u[1])),
            n_arg[2].vsub(k.vmul(u[2])),
        ];
        let bn2 = dot3_x4(bh_raw, bh_raw);
        let bn_ok = bn2.vge(tol18);
        let inv_bn = one.vdiv(F64x4::vselect(bn_ok, bn2, one).vsqrt());
        let bh_n = [
            bh_raw[0].vmul(inv_bn),
            bh_raw[1].vmul(inv_bn),
            bh_raw[2].vmul(inv_bn),
        ];
        let target_v = ro.hg_target_v[idx_h];
        let e_n = theta
            .vmul(dot3_x4(bh, bh_n))
            .vsub(target_v.vmul(dot3_x4(bh_n, n_arg)));
        let b_hat = [
            F64x4::vselect(bn_ok, bh_n[0], bh[0]),
            F64x4::vselect(bn_ok, bh_n[1], bh[1]),
            F64x4::vselect(bn_ok, bh_n[2], bh[2]),
        ];
        let err_o = F64x4::vselect(bn_ok, e_n, theta.vsub(target_v.vmul(bh_dot_n_fb)));
        let ca_o = cross3_x4(b_hat, u);
        let cc_o = cross3_x4(b_hat, v);
        let ga_o = [
            ca_o[0].vneg().vmul(inv_u2),
            ca_o[1].vneg().vmul(inv_u2),
            ca_o[2].vneg().vmul(inv_u2),
        ];
        let gc_o = [
            cc_o[0].vmul(inv_v2),
            cc_o[1].vmul(inv_v2),
            cc_o[2].vmul(inv_v2),
        ];
        let gb_o = [
            ga_o[0].vadd(gc_o[0]).vneg(),
            ga_o[1].vadd(gc_o[1]).vneg(),
            ga_o[2].vadd(gc_o[2]).vneg(),
        ];
        let wa_o = Self::apply_general_w_x4(a0, ga_o, ro);
        let wb_o = Self::apply_general_w_x4(b0, gb_o, ro);
        let wc_o = Self::apply_general_w_x4(c0, gc_o, ro);
        let denom_o = dot3_x4(ga_o, wa_o)
            .vadd(dot3_x4(gb_o, wb_o))
            .vadd(dot3_x4(gc_o, wc_o))
            .vadd(ro.hg_comp_v[idx_h]);
        let valid_oop = still_oop.vand(denom_o.vgt(tol24)).vand(denom_o.vis_finite());
        if valid_oop.movemask() != 0 {
            let inv_dm_o = one.vdiv(F64x4::vselect(valid_oop, denom_o, one));
            let raw_lt_o = err_o.vneg().vmul(inv_dm_o);
            Self::commit_general_hinge_step_masked_x4::<JACOBI>(
                valid_oop, idx_h, a0, b0, c0, wa_o, wb_o, wc_o, raw_lt_o, err_o, ro, pa,
            );
        }
        let flipped_m = oop_m & !still_oop.movemask() & 0xF;
        if flipped_m != 0 {
            Self::run_general_hinge_scalar_cold_x4::<JACOBI>(flipped_m, 4, idx_h, ctx, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn solve_general_hinge_planar_x4<const JACOBI: bool>(
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        u: [F64x4; 3],
        v: [F64x4; 3],
        u2: F64x4,
        v2: F64x4,
        n_arg: [F64x4; 3],
        n2: F64x4,
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        general_hinge_planar_body_x4!(JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, n_arg, n2, ctx, pa);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn solve_general_hinge_3d_x4<const UNSIGNED_3D: bool, const JACOBI: bool>(
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        u: [F64x4; 3],
        v: [F64x4; 3],
        u2: F64x4,
        v2: F64x4,
        u2v2: F64x4,
        n_arg: [F64x4; 3],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        general_hinge_3d_body_x4!(UNSIGNED_3D, JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, u2v2, n_arg, ctx, pa);
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn solve_general_hinge_pm_mix_cold_x4<const JACOBI: bool>(
        idx_h: usize,
        a0: usize,
        b0: usize,
        c0: usize,
        u: [F64x4; 3],
        v: [F64x4; 3],
        u2: F64x4,
        v2: F64x4,
        u2v2: F64x4,
        n_arg: [F64x4; 3],
        n2: F64x4,
        planar_v: F64x4,
        pm: i32,
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let n_planar = pm.count_ones();
        if n_planar == 2 {
            Self::run_general_hinge_scalar_cold_x4::<JACOBI>(0xF, 5, idx_h, ctx, pa);
            return;
        }
        let ro = ctx.ro;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let pi = F64x4::splat(std::f64::consts::PI);
        let tol12 = F64x4::splat(1e-12);
        let tol24 = F64x4::splat(1e-24);
        let lo150 = F64x4::splat(1.0e-150);
        let hi150 = F64x4::splat(1.0e150);
        if n_planar == 3 {
            let u_s = [
                F64x4::vselect(planar_v, u[0], one),
                F64x4::vselect(planar_v, u[1], zero),
                F64x4::vselect(planar_v, u[2], zero),
            ];
            let v_s = [
                F64x4::vselect(planar_v, v[0], zero),
                F64x4::vselect(planar_v, v[1], one),
                F64x4::vselect(planar_v, v[2], zero),
            ];
            let u2_s = F64x4::vselect(planar_v, u2, one);
            let v2_s = F64x4::vselect(planar_v, v2, one);
            let n_s = [
                F64x4::vselect(planar_v, n_arg[0], zero),
                F64x4::vselect(planar_v, n_arg[1], zero),
                F64x4::vselect(planar_v, n_arg[2], one),
            ];
            let n2_s = F64x4::vselect(planar_v, n2, one);
            let unit_mask = n2_s.vsub(one).vabs().vlt(tol12);
            let n_unit = if unit_mask.movemask() == 15 {
                n_s
            } else {
                let inv_n = one.vdiv(n2_s.vsqrt());
                [
                    F64x4::vselect(unit_mask, n_s[0], n_s[0].vmul(inv_n)),
                    F64x4::vselect(unit_mask, n_s[1], n_s[1].vmul(inv_n)),
                    F64x4::vselect(unit_mask, n_s[2], n_s[2].vmul(inv_n)),
                ]
            };
            let u_nu = dot3_x4(u_s, n_unit);
            let v_nu = dot3_x4(v_s, n_unit);
            let u_p = [
                u_s[0].vsub(u_nu.vmul(n_unit[0])),
                u_s[1].vsub(u_nu.vmul(n_unit[1])),
                u_s[2].vsub(u_nu.vmul(n_unit[2])),
            ];
            let v_p = [
                v_s[0].vsub(v_nu.vmul(n_unit[0])),
                v_s[1].vsub(v_nu.vmul(n_unit[1])),
                v_s[2].vsub(v_nu.vmul(n_unit[2])),
            ];
            let u_p2 = dot3_x4(u_p, u_p);
            let v_p2 = dot3_x4(v_p, v_p);
            let w = cross3_x4(v_s, u_s);
            let s = dot3_x4(n_unit, w);
            let c = dot3_x4(u_p, v_p).vneg();
            let as_ = s.vabs();
            let ac_ = c.vabs();
            let as_le_ac = as_.vle(ac_);
            let m = F64x4::vselect(as_le_ac, ac_, as_);
            let min_sc = F64x4::vselect(as_le_ac, as_, ac_);
            let geom_ok = u_p2
                .vge(tol12.vmul(u2_s))
                .vand(v_p2.vge(tol12.vmul(v2_s)))
                .vand(u_p2.vge(tol24))
                .vand(v_p2.vge(tol24))
                .vand(m.vge(F64x4::splat(1e-30)));
            if (geom_ok.movemask() & pm) != pm {
                Self::run_general_hinge_scalar_cold_x4::<JACOBI>(0xF, 5, idx_h, ctx, pa);
                return;
            }
            let nu = cross3_x4(n_unit, u_s);
            let nv = cross3_x4(n_unit, v_s);
            let ga_raw = [nu[0].vneg().vmul(v_p2), nu[1].vneg().vmul(v_p2), nu[2].vneg().vmul(v_p2)];
            let gc_raw = [nv[0].vmul(u_p2), nv[1].vmul(u_p2), nv[2].vmul(u_p2)];
            let gb_raw = [
                ga_raw[0].vadd(gc_raw[0]).vneg(),
                ga_raw[1].vadd(gc_raw[1]).vneg(),
                ga_raw[2].vadd(gc_raw[2]).vneg(),
            ];
            let wa_raw = Self::apply_general_w_x4(a0, ga_raw, ro);
            let d_a = dot3_x4(ga_raw, wa_raw);
            let wb_raw = Self::apply_general_w_x4(b0, gb_raw, ro);
            let d_ab = d_a.vadd(dot3_x4(gb_raw, wb_raw));
            let wc_raw = Self::apply_general_w_x4(c0, gc_raw, ro);
            let up_vp = u_p2.vmul(v_p2);
            let up_vp2 = up_vp.vmul(up_vp);
            let denom_raw = d_ab.vadd(dot3_x4(gc_raw, wc_raw)).vadd(up_vp2.vmul(ro.hg_comp_v[idx_h]));
            let prod = m.vmul(denom_raw);
            let fast_ok = prod
                .vis_finite()
                .vand(prod.vgt(lo150))
                .vand(prod.vlt(hi150))
                .vand(denom_raw.vgt(tol24.vmul(up_vp2)))
                .vand(denom_raw.vis_finite());
            if (fast_ok.movemask() & pm) != pm {
                Self::run_general_hinge_scalar_cold_x4::<JACOBI>(0xF, 5, idx_h, ctx, pa);
                return;
            }
            let inv_all = one.vdiv(F64x4::vselect(planar_v, prod, one));
            let inv_m = denom_raw.vmul(inv_all);
            let inv_dm_raw = m.vmul(inv_all);
            let at = fast_atan_01_x4(min_sc.vmul(inv_m).vclamp01());
            let alpha = F64x4::vselect(as_le_ac, at, F64x4::splat(std::f64::consts::FRAC_PI_2).vsub(at));
            let beta = F64x4::vselect(c.vlt(zero), pi.vsub(alpha), alpha);
            let phi = F64x4::vselect(s.vlt(zero), beta.vneg(), beta);
            let err0 = phi.vsub(ro.hg_target_v[idx_h]);
            let tau = F64x4::splat(std::f64::consts::TAU);
            let err = F64x4::vselect(
                err0.vgt(pi),
                err0.vsub(tau),
                F64x4::vselect(err0.vlt(pi.vneg()), err0.vadd(tau), err0),
            );
            let raw_lt = err.vneg().vmul(up_vp).vmul(inv_dm_raw);
            let wa = [
                F64x4::vselect(planar_v, wa_raw[0], zero),
                F64x4::vselect(planar_v, wa_raw[1], zero),
                F64x4::vselect(planar_v, wa_raw[2], zero),
            ];
            let wb = [
                F64x4::vselect(planar_v, wb_raw[0], zero),
                F64x4::vselect(planar_v, wb_raw[1], zero),
                F64x4::vselect(planar_v, wb_raw[2], zero),
            ];
            let wc = [
                F64x4::vselect(planar_v, wc_raw[0], zero),
                F64x4::vselect(planar_v, wc_raw[1], zero),
                F64x4::vselect(planar_v, wc_raw[2], zero),
            ];
            Self::commit_general_hinge_step_masked_x4::<JACOBI>(
                planar_v,
                idx_h,
                a0,
                b0,
                c0,
                wa,
                wb,
                wc,
                F64x4::vselect(planar_v, raw_lt, zero),
                F64x4::vselect(planar_v, err, zero),
                ro,
                pa,
            );
            Self::run_general_hinge_scalar_cold_x4::<JACOBI>((!pm) & 0xF, 5, idx_h, ctx, pa);
        } else {
            let m3d = (!pm) & 0xF;
            let not_planar_v = F64x4::new(
                f64::from_bits(if (m3d & 1) != 0 { u64::MAX } else { 0 }),
                f64::from_bits(if (m3d & 2) != 0 { u64::MAX } else { 0 }),
                f64::from_bits(if (m3d & 4) != 0 { u64::MAX } else { 0 }),
                f64::from_bits(if (m3d & 8) != 0 { u64::MAX } else { 0 }),
            );
            let u_s = [
                F64x4::vselect(not_planar_v, u[0], one),
                F64x4::vselect(not_planar_v, u[1], zero),
                F64x4::vselect(not_planar_v, u[2], zero),
            ];
            let v_s = [
                F64x4::vselect(not_planar_v, v[0], zero),
                F64x4::vselect(not_planar_v, v[1], one),
                F64x4::vselect(not_planar_v, v[2], zero),
            ];
            let u2_s = F64x4::vselect(not_planar_v, u2, one);
            let v2_s = F64x4::vselect(not_planar_v, v2, one);
            let u2v2_s = F64x4::vselect(not_planar_v, u2v2, one);
            let n_s = [
                F64x4::vselect(not_planar_v, n_arg[0], zero),
                F64x4::vselect(not_planar_v, n_arg[1], zero),
                F64x4::vselect(not_planar_v, n_arg[2], one),
            ];
            let uv_dot = dot3_x4(u_s, v_s).vneg();
            let w = cross3_x4(v_s, u_s);
            let w2 = dot3_x4(w, w);
            if (w2.vgt(F64x4::splat(1e-8).vmul(u2v2_s)).movemask() & m3d) != m3d {
                Self::run_general_hinge_scalar_cold_x4::<JACOBI>(0xF, 5, idx_h, ctx, pa);
                return;
            }
            let w_len = F64x4::vselect(not_planar_v, w2, one).vsqrt();
            let lu_lv = F64x4::vselect(not_planar_v, u2v2_s, one).vsqrt();
            let ca = cross3_x4(w, u_s);
            let cc = cross3_x4(w, v_s);
            let ga_t = [ca[0].vneg().vmul(v2_s), ca[1].vneg().vmul(v2_s), ca[2].vneg().vmul(v2_s)];
            let gc_t = [cc[0].vmul(u2_s), cc[1].vmul(u2_s), cc[2].vmul(u2_s)];
            let gb_t = [
                ga_t[0].vadd(gc_t[0]).vneg(),
                ga_t[1].vadd(gc_t[1]).vneg(),
                ga_t[2].vadd(gc_t[2]).vneg(),
            ];
            let wa_t = Self::apply_general_w_x4(a0, ga_t, ro);
            let d_a = dot3_x4(ga_t, wa_t);
            let wb_t = Self::apply_general_w_x4(b0, gb_t, ro);
            let d_ab = d_a.vadd(dot3_x4(gb_t, wb_t));
            let wc_t = Self::apply_general_w_x4(c0, gc_t, ro);
            let scale = w_len.vmul(u2v2_s);
            let scale2 = w2.vmul(u2v2_s.vmul(u2v2_s));
            let denom_t_mass = d_ab.vadd(dot3_x4(gc_t, wc_t)).vadd(scale2.vmul(ro.hg_comp_v[idx_h]));
            let uv_ge0 = uv_dot.vge(zero);
            let denom_ang = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
            let w_da = w_len.vmul(denom_ang);
            let prod = w_da.vmul(denom_t_mass);
            let fast_ok = prod
                .vis_finite()
                .vand(prod.vgt(lo150))
                .vand(prod.vlt(hi150))
                .vand(denom_t_mass.vgt(tol24.vmul(scale2)))
                .vand(denom_t_mass.vis_finite());
            if (fast_ok.movemask() & m3d) != m3d {
                Self::run_general_hinge_scalar_cold_x4::<JACOBI>(0xF, 5, idx_h, ctx, pa);
                return;
            }
            let inv_all = one.vdiv(F64x4::vselect(not_planar_v, prod, one));
            let inv_dm = w_da.vmul(inv_all);
            let inv_w_da = denom_t_mass.vmul(inv_all);
            let inv_w = denom_ang.vmul(inv_w_da);
            let inv_da = w_len.vmul(inv_w_da);
            let bh_dot_n = dot3_x4(w, n_s).vmul(inv_w);
            let oop = uv_dot
                .vgt(zero)
                .vand(w2.vlt(F64x4::splat(0.02).vmul(u2v2_s)))
                .vand(bh_dot_n.vabs().vlt(F64x4::splat(0.5)));
            if (oop.movemask() & m3d) != 0 {
                Self::run_general_hinge_scalar_cold_x4::<JACOBI>(0xF, 5, idx_h, ctx, pa);
                return;
            }
            let t_arg = w_len.vmul(inv_da).vclamp01();
            let theta_p = F64x4::splat(2.0).vmul(fast_atan_01_x4(t_arg));
            let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
            let err = theta.vsub(ro.hg_target_v[idx_h].vmul(bh_dot_n));
            let raw_lt = err.vneg().vmul(scale).vmul(inv_dm);
            let wa = [
                F64x4::vselect(not_planar_v, wa_t[0], zero),
                F64x4::vselect(not_planar_v, wa_t[1], zero),
                F64x4::vselect(not_planar_v, wa_t[2], zero),
            ];
            let wb = [
                F64x4::vselect(not_planar_v, wb_t[0], zero),
                F64x4::vselect(not_planar_v, wb_t[1], zero),
                F64x4::vselect(not_planar_v, wb_t[2], zero),
            ];
            let wc = [
                F64x4::vselect(not_planar_v, wc_t[0], zero),
                F64x4::vselect(not_planar_v, wc_t[1], zero),
                F64x4::vselect(not_planar_v, wc_t[2], zero),
            ];
            Self::commit_general_hinge_step_masked_x4::<JACOBI>(
                not_planar_v,
                idx_h,
                a0,
                b0,
                c0,
                wa,
                wb,
                wc,
                F64x4::vselect(not_planar_v, raw_lt, zero),
                F64x4::vselect(not_planar_v, err, zero),
                ro,
                pa,
            );
            Self::run_general_hinge_scalar_cold_x4::<JACOBI>(pm & 0xF, 5, idx_h, ctx, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn stage_general_hinges_jac_3d_x4(
        chunk: &[u8],
        ctx: &GeneralSolveCtx<'_>,
        pa: &PelagicPosBuf,
        buf: &mut GeneralHingeBatchBuf,
    ) -> bool {
        let ro = ctx.ro;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let one24 = F64x4::splat(1e-24);
        let one48 = F64x4::splat(1e-48);
        let tol8 = F64x4::splat(1e-8);
        let tol12 = F64x4::splat(1e-12);
        let tol18 = F64x4::splat(1e-18);
        let tol24 = F64x4::splat(1e-24);
        let lo150 = F64x4::splat(1.0e-150);
        let hi150 = F64x4::splat(1.0e150);
        let mut any_fast = false;
        let m = chunk.len().min(super::GENERAL_U3D_BATCH_CHUNK);
        for j in 0..m {
            let idx_h = usize::from(chunk[j]) & 15;
            let [ab_a, ab_b, ab_c, ab_u3d] = ro.hg_abc[idx_h];
            let (a0, b0, c0) = (usize::from(ab_a) & 7, usize::from(ab_b) & 7, usize::from(ab_c) & 7);
            let is_u3d = ab_u3d != 0;
            let u = [pa.px[a0].vsub(pa.px[b0]), pa.py[a0].vsub(pa.py[b0]), pa.pz[a0].vsub(pa.pz[b0])];
            let v = [pa.px[c0].vsub(pa.px[b0]), pa.py[c0].vsub(pa.py[b0]), pa.pz[c0].vsub(pa.pz[b0])];
            let u2 = dot3_x4(u, u);
            let v2 = dot3_x4(v, v);
            let u2v2 = u2.vmul(v2);
            let uv_ok = u2.vge(one24).vand(v2.vge(one24)).vand(u2v2.vge(one48));
            let uvm = uv_ok.movemask();
            let (planar_v, n_arg) = if is_u3d {
                (zero, [zero; 3])
            } else {
                debug_assert!(!ctx.use_planar_motor);
                let n_arg = [ro.hg_nax_v[idx_h], ro.hg_nay_v[idx_h], ro.hg_naz_v[idx_h]];
                let n2 = dot3_x4(n_arg, n_arg);
                let u_n = dot3_x4(u, n_arg);
                let v_n = dot3_x4(v, n_arg);
                let pv = uv_ok
                    .vand(n2.vgt(tol18))
                    .vand(u_n.vmul(u_n).vle(tol12.vmul(u2).vmul(n2)))
                    .vand(v_n.vmul(v_n).vle(tol12.vmul(v2).vmul(n2)));
                (pv, n_arg)
            };
            let planar_m = planar_v.movemask();
            let uv_dot = dot3_x4(u, v).vneg();
            let w = cross3_x4(v, u);
            let w2 = dot3_x4(w, w);
            let non_planar_uv = planar_v.vandnot(uv_ok);
            let non_col = non_planar_uv.vand(w2.vgt(tol8.vmul(u2v2)));
            let w_len = F64x4::vselect(non_col, w2, one).vsqrt();
            let lu_lv = F64x4::vselect(non_col, u2v2, one).vsqrt();
            let ca = cross3_x4(w, u);
            let cc = cross3_x4(w, v);
            let ga_t = [ca[0].vneg().vmul(v2), ca[1].vneg().vmul(v2), ca[2].vneg().vmul(v2)];
            let gc_t = [cc[0].vmul(u2), cc[1].vmul(u2), cc[2].vmul(u2)];
            let gb_t = [
                ga_t[0].vadd(gc_t[0]).vneg(),
                ga_t[1].vadd(gc_t[1]).vneg(),
                ga_t[2].vadd(gc_t[2]).vneg(),
            ];
            let wa_t = Self::apply_general_w_x4(a0, ga_t, ro);
            let d_a = dot3_x4(ga_t, wa_t);
            let wb_t = Self::apply_general_w_x4(b0, gb_t, ro);
            let d_ab = d_a.vadd(dot3_x4(gb_t, wb_t));
            let wc_t = Self::apply_general_w_x4(c0, gc_t, ro);
            let scale = w_len.vmul(u2v2);
            let scale2 = w2.vmul(u2v2.vmul(u2v2));
            let denom_t_mass = d_ab.vadd(dot3_x4(gc_t, wc_t)).vadd(scale2.vmul(ro.hg_comp_v[idx_h]));
            let uv_ge0 = uv_dot.vge(zero);
            let denom_ang = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
            let (w_da, prod) = if is_u3d {
                (zero, denom_ang.vmul(denom_t_mass))
            } else {
                let w_da = w_len.vmul(denom_ang);
                (w_da, w_da.vmul(denom_t_mass))
            };
            let fast_ok = non_col
                .vand(prod.vis_finite())
                .vand(prod.vgt(lo150))
                .vand(prod.vlt(hi150))
                .vand(denom_t_mass.vgt(tol24.vmul(scale2)))
                .vand(denom_t_mass.vis_finite());
            let fm = fast_ok.movemask();
            any_fast |= fm != 0;
            let ncm = non_col.movemask();
            let other_cold = (!fm) & uvm & 0xF;
            buf.prod[j] = F64x4::vselect(fast_ok, prod, one);
            buf.w_len[j] = w_len;
            buf.scale[j] = scale;
            buf.denom_ang[j] = denom_ang;
            buf.denom_t_mass[j] = denom_t_mass;
            buf.w_da[j] = w_da;
            if !is_u3d {
                buf.w_dot_n[j] = dot3_x4(w, n_arg);
                buf.oop_geom[j] = uv_dot.vgt(zero).vand(w2.vlt(F64x4::splat(0.02).vmul(u2v2)));
            }
            buf.uv_ge0[j] = uv_ge0;
            buf.fast_ok[j] = fast_ok;
            buf.wa_t[j] = wa_t;
            buf.wb_t[j] = wb_t;
            buf.wc_t[j] = wc_t;
            buf.abc_h[j] = [a0 as u8, b0 as u8, c0 as u8, idx_h as u8];
            buf.fast_mask[j] = fm;
            buf.uv_mask[j] = uvm;
            buf.planar_mask[j] = planar_m;
            buf.is_u3d[j] = u8::from(is_u3d);
            buf.reason[j] = if (other_cold & planar_m) != 0 {
                1
            } else if (other_cold & (!ncm)) != 0 {
                2
            } else {
                3
            };
        }
        any_fast
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn commit_general_hinge_jac_3d_slow_x4(
        j: usize,
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
        buf: &GeneralHingeBatchBuf,
    ) {
        let ro = ctx.ro;
        let zero = F64x4::splat(0.0);
        let two = F64x4::splat(2.0);
        let half = F64x4::splat(0.5);
        let pi = F64x4::splat(std::f64::consts::PI);
        let fm = buf.fast_mask[j];
        let uvm = buf.uv_mask[j];
        let is_u3d = buf.is_u3d[j] != 0;
        let [ab_a, ab_b, ab_c, h_byte] = buf.abc_h[j];
        let (a0, b0, c0, idx_h) = (
            usize::from(ab_a) & 7,
            usize::from(ab_b) & 7,
            usize::from(ab_c) & 7,
            usize::from(h_byte) & 15,
        );
        if is_u3d {
            if fm != 0 {
                let inv_both = buf.prod[j];
                let inv_da = buf.denom_t_mass[j].vmul(inv_both);
                let inv_dm = buf.denom_ang[j].vmul(inv_both);
                let t_arg = buf.w_len[j].vmul(inv_da).vclamp01();
                let theta_p = two.vmul(fast_atan_01_x4(t_arg));
                let theta = F64x4::vselect(buf.uv_ge0[j], theta_p, pi.vsub(theta_p));
                let err = theta.vsub(ro.hg_target_v[idx_h]);
                let raw_lt = err.vneg().vmul(buf.scale[j]).vmul(inv_dm);
                if fm == 15 {
                    Self::commit_general_hinge_step_x4::<true>(
                        idx_h, a0, b0, c0, buf.wa_t[j], buf.wb_t[j], buf.wc_t[j], raw_lt, err, ro, pa,
                    );
                } else {
                    let mask_v = buf.fast_ok[j];
                    let wa = [
                        F64x4::vselect(mask_v, buf.wa_t[j][0], zero),
                        F64x4::vselect(mask_v, buf.wa_t[j][1], zero),
                        F64x4::vselect(mask_v, buf.wa_t[j][2], zero),
                    ];
                    let wb = [
                        F64x4::vselect(mask_v, buf.wb_t[j][0], zero),
                        F64x4::vselect(mask_v, buf.wb_t[j][1], zero),
                        F64x4::vselect(mask_v, buf.wb_t[j][2], zero),
                    ];
                    let wc = [
                        F64x4::vselect(mask_v, buf.wc_t[j][0], zero),
                        F64x4::vselect(mask_v, buf.wc_t[j][1], zero),
                        F64x4::vselect(mask_v, buf.wc_t[j][2], zero),
                    ];
                    Self::commit_general_hinge_step_masked_x4::<true>(
                        mask_v,
                        idx_h,
                        a0,
                        b0,
                        c0,
                        wa,
                        wb,
                        wc,
                        F64x4::vselect(mask_v, raw_lt, zero),
                        F64x4::vselect(mask_v, err, zero),
                        ro,
                        pa,
                    );
                }
            }
            let need_cold = (!fm) & uvm & 0xF;
            if need_cold != 0 {
                Self::run_general_hinge_scalar_cold_x4::<true>(need_cold, buf.reason[j], idx_h, ctx, pa);
            }
            return;
        }

        if fm != 0 {
            let inv_all = buf.prod[j];
            let inv_dm = buf.w_da[j].vmul(inv_all);
            let inv_w_da = buf.denom_t_mass[j].vmul(inv_all);
            let inv_w = buf.denom_ang[j].vmul(inv_w_da);
            let inv_da = buf.w_len[j].vmul(inv_w_da);
            let bh_dot_n = buf.w_dot_n[j].vmul(inv_w);
            let oop_v = buf.fast_ok[j].vand(buf.oop_geom[j]).vand(bh_dot_n.vabs().vlt(half));
            let oop_m = oop_v.movemask();
            let reg_m = fm & !oop_m & 0xF;
            if reg_m != 0 {
                let t_arg = buf.w_len[j].vmul(inv_da).vclamp01();
                let theta_p = two.vmul(fast_atan_01_x4(t_arg));
                let theta = F64x4::vselect(buf.uv_ge0[j], theta_p, pi.vsub(theta_p));
                let err = theta.vsub(ro.hg_target_v[idx_h].vmul(bh_dot_n));
                let raw_lt = err.vneg().vmul(buf.scale[j]).vmul(inv_dm);
                if reg_m == 15 {
                    Self::commit_general_hinge_step_x4::<true>(
                        idx_h, a0, b0, c0, buf.wa_t[j], buf.wb_t[j], buf.wc_t[j], raw_lt, err, ro, pa,
                    );
                } else {
                    let reg_v = oop_v.vandnot(buf.fast_ok[j]);
                    let wa = [
                        F64x4::vselect(reg_v, buf.wa_t[j][0], zero),
                        F64x4::vselect(reg_v, buf.wa_t[j][1], zero),
                        F64x4::vselect(reg_v, buf.wa_t[j][2], zero),
                    ];
                    let wb = [
                        F64x4::vselect(reg_v, buf.wb_t[j][0], zero),
                        F64x4::vselect(reg_v, buf.wb_t[j][1], zero),
                        F64x4::vselect(reg_v, buf.wb_t[j][2], zero),
                    ];
                    let wc = [
                        F64x4::vselect(reg_v, buf.wc_t[j][0], zero),
                        F64x4::vselect(reg_v, buf.wc_t[j][1], zero),
                        F64x4::vselect(reg_v, buf.wc_t[j][2], zero),
                    ];
                    Self::commit_general_hinge_step_masked_x4::<true>(
                        reg_v,
                        idx_h,
                        a0,
                        b0,
                        c0,
                        wa,
                        wb,
                        wc,
                        F64x4::vselect(reg_v, raw_lt, zero),
                        F64x4::vselect(reg_v, err, zero),
                        ro,
                        pa,
                    );
                }
            }
            if oop_m != 0 {
                let n_arg = [ro.hg_nax_v[idx_h], ro.hg_nay_v[idx_h], ro.hg_naz_v[idx_h]];
                Self::eval_general_hinge_oop_x4::<true>(
                    oop_v, oop_m, idx_h, a0, b0, c0, n_arg, ctx, pa,
                );
            }
        }
        let other_cold = (!fm) & uvm & 0xF;
        if other_cold != 0 {
            if buf.planar_mask[j] == 15 && uvm == 15 {
                let u = [
                    pa.px[a0].vsub(pa.px[b0]),
                    pa.py[a0].vsub(pa.py[b0]),
                    pa.pz[a0].vsub(pa.pz[b0]),
                ];
                let v = [
                    pa.px[c0].vsub(pa.px[b0]),
                    pa.py[c0].vsub(pa.py[b0]),
                    pa.pz[c0].vsub(pa.pz[b0]),
                ];
                let u2 = dot3_x4(u, u);
                let v2 = dot3_x4(v, v);
                let n_arg = [ro.hg_nax_v[idx_h], ro.hg_nay_v[idx_h], ro.hg_naz_v[idx_h]];
                let n2 = dot3_x4(n_arg, n_arg);
                Self::solve_general_hinge_planar_x4::<true>(
                    idx_h, a0, b0, c0, u, v, u2, v2, n_arg, n2, ctx, pa,
                );
            } else {
                Self::run_general_hinge_scalar_cold_x4::<true>(
                    other_cold, buf.reason[j], idx_h, ctx, pa,
                );
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn commit_general_hinges_jac_3d_x4(
        m: usize,
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
        buf: &GeneralHingeBatchBuf,
    ) {
        let ro = ctx.ro;
        let two = F64x4::splat(2.0);
        let half = F64x4::splat(0.5);
        let pi = F64x4::splat(std::f64::consts::PI);
        for j in 0..m {
            if buf.fast_mask[j] != 15 {
                Self::commit_general_hinge_jac_3d_slow_x4(j, ctx, pa, buf);
                continue;
            }
            let [ab_a, ab_b, ab_c, h_byte] = buf.abc_h[j];
            let (a0, b0, c0, idx_h) = (
                usize::from(ab_a) & 7,
                usize::from(ab_b) & 7,
                usize::from(ab_c) & 7,
                usize::from(h_byte) & 15,
            );
            if buf.is_u3d[j] != 0 {
                let inv_both = buf.prod[j];
                let inv_da = buf.denom_t_mass[j].vmul(inv_both);
                let inv_dm = buf.denom_ang[j].vmul(inv_both);
                let t_arg = buf.w_len[j].vmul(inv_da).vclamp01();
                let theta_p = two.vmul(fast_atan_01_x4(t_arg));
                let theta = F64x4::vselect(buf.uv_ge0[j], theta_p, pi.vsub(theta_p));
                let err = theta.vsub(ro.hg_target_v[idx_h]);
                let raw_lt = err.vneg().vmul(buf.scale[j]).vmul(inv_dm);
                Self::commit_general_hinge_step_x4::<true>(
                    idx_h, a0, b0, c0, buf.wa_t[j], buf.wb_t[j], buf.wc_t[j], raw_lt, err, ro, pa,
                );
            } else {
                let inv_all = buf.prod[j];
                let inv_dm = buf.w_da[j].vmul(inv_all);
                let inv_w_da = buf.denom_t_mass[j].vmul(inv_all);
                let inv_w = buf.denom_ang[j].vmul(inv_w_da);
                let inv_da = buf.w_len[j].vmul(inv_w_da);
                let bh_dot_n = buf.w_dot_n[j].vmul(inv_w);
                let oop_v = buf.oop_geom[j].vand(bh_dot_n.vabs().vlt(half));
                if oop_v.movemask() != 0 {
                    Self::commit_general_hinge_jac_3d_slow_x4(j, ctx, pa, buf);
                    continue;
                }
                let t_arg = buf.w_len[j].vmul(inv_da).vclamp01();
                let theta_p = two.vmul(fast_atan_01_x4(t_arg));
                let theta = F64x4::vselect(buf.uv_ge0[j], theta_p, pi.vsub(theta_p));
                let err = theta.vsub(ro.hg_target_v[idx_h].vmul(bh_dot_n));
                let raw_lt = err.vneg().vmul(buf.scale[j]).vmul(inv_dm);
                Self::commit_general_hinge_step_x4::<true>(
                    idx_h, a0, b0, c0, buf.wa_t[j], buf.wb_t[j], buf.wc_t[j], raw_lt, err, ro, pa,
                );
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn solve_general_hinges_jac_3d_batch_x4(
        hinge_idxs: &[u8],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
        buf: &mut GeneralHingeBatchBuf,
    ) {
        for chunk in hinge_idxs.chunks(super::GENERAL_U3D_BATCH_CHUNK) {
            let m = chunk.len();
            let any_fast = Self::stage_general_hinges_jac_3d_x4(chunk, ctx, pa, buf);
            if any_fast {
                Self::montgomery_batch_inv_x4_inplace::<{ super::GENERAL_U3D_BATCH_CHUNK }>(&mut buf.prod[..m]);
            }
            Self::commit_general_hinges_jac_3d_x4(m, ctx, pa, buf);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn solve_general_hinges_x4<const HINGE_MODE: u8, const JACOBI: bool>(
        hinge_idxs: &[u8],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let zero = F64x4::splat(0.0);
        let one24 = F64x4::splat(1e-24);
        let one48 = F64x4::splat(1e-48);
        let tol12 = F64x4::splat(1e-12);
        let tol18 = F64x4::splat(1e-18);
        for &raw_idx in hinge_idxs {
            let ctx = if HINGE_MODE == 2 { core::hint::black_box(ctx) } else { ctx };
            let ro = ctx.ro;
            let idx_h = usize::from(raw_idx) & 15;
            let [ab_a, ab_b, ab_c, ab_u3d] = ro.hg_abc[idx_h];
            let (a0, b0, c0) = (usize::from(ab_a) & 7, usize::from(ab_b) & 7, usize::from(ab_c) & 7);
            let u = [pa.px[a0].vsub(pa.px[b0]), pa.py[a0].vsub(pa.py[b0]), pa.pz[a0].vsub(pa.pz[b0])];
            let v = [pa.px[c0].vsub(pa.px[b0]), pa.py[c0].vsub(pa.py[b0]), pa.pz[c0].vsub(pa.pz[b0])];
            let u2 = dot3_x4(u, u);
            let v2 = dot3_x4(v, v);
            let u2v2 = u2.vmul(v2);
            let uv_ok = u2.vge(one24).vand(v2.vge(one24)).vand(u2v2.vge(one48));
            let uvm = uv_ok.movemask();
            if uvm != 15 {
                if uvm != 0 {
                    Self::run_general_hinge_scalar_cold_x4::<JACOBI>(uvm, 0, idx_h, ctx, pa);
                }
                continue;
            }
            if HINGE_MODE == 3 {
                unsafe {
                    general_hinge_3d_body_x4!(
                        true, JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, u2v2, [zero; 3], ctx, pa
                    );
                }
                continue;
            }
            let is_unsigned_3d = HINGE_MODE != 0 && ab_u3d != 0;
            if HINGE_MODE == 1 {
                let mut n_arg_use = [zero; 3];
                let do_3d = if is_unsigned_3d {
                    true
                } else {
                    let n_arg = if ctx.use_planar_motor {
                        let flip = ro.hg_flip_v[idx_h];
                        [
                            F64x4::vselect(flip, ctx.neg_plane_n[0], ctx.plane_n_v[0]),
                            F64x4::vselect(flip, ctx.neg_plane_n[1], ctx.plane_n_v[1]),
                            F64x4::vselect(flip, ctx.neg_plane_n[2], ctx.plane_n_v[2]),
                        ]
                    } else {
                        [ro.hg_nax_v[idx_h], ro.hg_nay_v[idx_h], ro.hg_naz_v[idx_h]]
                    };
                    let n2 = dot3_x4(n_arg, n_arg);
                    let u_n = dot3_x4(u, n_arg);
                    let v_n = dot3_x4(v, n_arg);
                    let planar_v = n2
                        .vgt(tol18)
                        .vand(u_n.vmul(u_n).vle(tol12.vmul(u2).vmul(n2)))
                        .vand(v_n.vmul(v_n).vle(tol12.vmul(v2).vmul(n2)));
                    let pm = planar_v.movemask();
                    if pm == 15 {
                        unsafe {
                            Self::solve_general_hinge_planar_x4::<JACOBI>(
                                idx_h, a0, b0, c0, u, v, u2, v2, n_arg, n2, ctx, pa,
                            );
                        }
                        false
                    } else if pm == 0 {
                        n_arg_use = n_arg;
                        true
                    } else {
                        unsafe {
                            Self::solve_general_hinge_pm_mix_cold_x4::<JACOBI>(
                                idx_h, a0, b0, c0, u, v, u2, v2, u2v2, n_arg, n2, planar_v, pm, ctx, pa,
                            );
                        }
                        false
                    }
                };
                if do_3d {
                    unsafe {
                        general_hinge_3d_body_x4!(
                            is_unsigned_3d, JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, u2v2, n_arg_use, ctx, pa
                        );
                    }
                }
            } else if is_unsigned_3d {
                unsafe {
                    Self::solve_general_hinge_3d_x4::<true, JACOBI>(
                        idx_h, a0, b0, c0, u, v, u2, v2, u2v2, [zero; 3], ctx, pa,
                    );
                }
            } else {
                let n_arg = if ctx.use_planar_motor {
                    let flip = ro.hg_flip_v[idx_h];
                    [
                        F64x4::vselect(flip, ctx.neg_plane_n[0], ctx.plane_n_v[0]),
                        F64x4::vselect(flip, ctx.neg_plane_n[1], ctx.plane_n_v[1]),
                        F64x4::vselect(flip, ctx.neg_plane_n[2], ctx.plane_n_v[2]),
                    ]
                } else {
                    [ro.hg_nax_v[idx_h], ro.hg_nay_v[idx_h], ro.hg_naz_v[idx_h]]
                };
                let n2 = dot3_x4(n_arg, n_arg);
                let u_n = dot3_x4(u, n_arg);
                let v_n = dot3_x4(v, n_arg);
                let planar_v = n2
                    .vgt(tol18)
                    .vand(u_n.vmul(u_n).vle(tol12.vmul(u2).vmul(n2)))
                    .vand(v_n.vmul(v_n).vle(tol12.vmul(v2).vmul(n2)));
                let pm = planar_v.movemask();
                if pm == 15 {
                    unsafe {
                        if HINGE_MODE == 0 {
                            general_hinge_planar_body_x4!(
                                JACOBI, idx_h, a0, b0, c0, u, v, u2, v2, n_arg, n2, ctx, pa
                            );
                        } else {
                            Self::solve_general_hinge_planar_x4::<JACOBI>(
                                idx_h, a0, b0, c0, u, v, u2, v2, n_arg, n2, ctx, pa,
                            );
                        }
                    }
                } else if pm == 0 {
                    unsafe {
                        Self::solve_general_hinge_3d_x4::<false, JACOBI>(
                            idx_h, a0, b0, c0, u, v, u2, v2, u2v2, n_arg, ctx, pa,
                        );
                    }
                } else {
                    unsafe {
                        Self::solve_general_hinge_pm_mix_cold_x4::<JACOBI>(
                            idx_h, a0, b0, c0, u, v, u2, v2, u2v2, n_arg, n2, planar_v, pm, ctx, pa,
                        );
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn cap_web_aero_force_cold_x4(
        f_mag_cap: F64x4,
        f_norm2: F64x4,
        cap_trip: F64x4,
    ) -> F64x4 {
        let one = F64x4::splat(1.0);
        let safe_fn2 = F64x4::vselect(cap_trip, f_norm2, one);
        F64x4::vselect(cap_trip, f_mag_cap.vdiv(safe_fn2.vsqrt()), one)
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn eval_general_web_mass_inv_w_x4(
        n: usize,
        webs0: &[[u8; 3]],
        rho_tri_v: F64x4,
        s: &mut WebQuadScratch,
    ) -> usize {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let half = F64x4::splat(0.5);
        let third = F64x4::splat(1.0 / 3.0);
        let tol30 = F64x4::splat(1e-30);
        let tol32 = F64x4::splat(1e-32);
        let n = n.min(INLINE_NODES);

        for i in 0..n {
            s.ro.has_web_v[i] = zero;
            s.fx_v[i] = zero;
            s.fy_v[i] = zero;
            s.fz_v[i] = zero;
            let (tx, ty, tz) = (s.ro.tx_v[i], s.ro.ty_v[i], s.ro.tz_v[i]);
            let diff = s.base_diff_v[i];
            let alpha = s.base_alpha_v[i];
            let d0 = diff.vmul(tx);
            let d1 = diff.vmul(ty);
            s.m00[i] = alpha.vadd(d0.vmul(tx));
            s.m01[i] = d0.vmul(ty);
            s.m02[i] = d0.vmul(tz);
            s.m11[i] = alpha.vadd(d1.vmul(ty));
            s.m12[i] = d1.vmul(tz);
            s.m22[i] = alpha.vadd(diff.vmul(tz).vmul(tz));
        }
        let mut n_wg_v = 0usize;
        let third_rho_tri = third.vmul(rho_tri_v);
        let rho_tri_pos = rho_tri_v.vgt(zero);
        let has_rho_tri = rho_tri_pos.movemask() != 0;
        let webs0 = &webs0[..webs0.len().min(INLINE_WEBS)];
        for chunk in webs0.chunks(INLINE_NODES) {
            let k = chunk.len().min(INLINE_NODES);
            let mut cr_x = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut cr_y = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut cr_z = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut valids = [zero; INLINE_NODES];
            let mut a2_v = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut a2_in = [one; INLINE_NODES];
            let mut any_valid = zero;
            for j in 0..k {
                let [ia, ib, ic] = chunk[j];
                let (a, b, c) = (usize::from(ia) & 7, usize::from(ib) & 7, usize::from(ic) & 7);
                let ab = [s.pos.px[b].vsub(s.pos.px[a]), s.pos.py[b].vsub(s.pos.py[a]), s.pos.pz[b].vsub(s.pos.pz[a])];
                let ac = [s.pos.px[c].vsub(s.pos.px[a]), s.pos.py[c].vsub(s.pos.py[a]), s.pos.pz[c].vsub(s.pos.pz[a])];
                let cr = cross3_x4(ab, ac);
                let area2_sq = dot3_x4(cr, cr);
                let valid = area2_sq.vgt(tol32);
                let area2 = F64x4::vselect(valid, area2_sq, one).vsqrt();
                cr_x[j].write(cr[0]);
                cr_y[j].write(cr[1]);
                cr_z[j].write(cr[2]);
                valids[j] = valid;
                a2_v[j].write(area2);
                a2_in[j] = F64x4::vselect(valid, area2, one);
                any_valid = any_valid.vor(valid);
            }
            if any_valid.movemask() != 0 {
                unsafe {
                    Self::montgomery_batch_inv_x4_inplace::<INLINE_NODES>(&mut a2_in[..k]);
                }
            }
            for j in 0..k {
                let [ia, ib, ic] = chunk[j];
                let valid = valids[j];
                let (area, normal, vf) = if valid.movemask() != 0 {
                    let (a, b, c) = (usize::from(ia) & 7, usize::from(ib) & 7, usize::from(ic) & 7);
                    let inv_a2 = a2_in[j];
                    let area = half.vmul(unsafe { a2_v[j].assume_init_read() });
                    let cr = unsafe {
                        [
                            cr_x[j].assume_init_read(),
                            cr_y[j].assume_init_read(),
                            cr_z[j].assume_init_read(),
                        ]
                    };
                    let normal = [cr[0].vmul(inv_a2), cr[1].vmul(inv_a2), cr[2].vmul(inv_a2)];
                    if has_rho_tri {
                        let added_scale = third_rho_tri.vmul(area).vmul(area.vsqrt());
                        let s0 = added_scale.vmul(normal[0]);
                        let s1 = added_scale.vmul(normal[1]);
                        let d00 = s0.vmul(normal[0]);
                        let d01 = s0.vmul(normal[1]);
                        let d02 = s0.vmul(normal[2]);
                        let d11 = s1.vmul(normal[1]);
                        let d12 = s1.vmul(normal[2]);
                        let d22 = added_scale.vmul(normal[2]).vmul(normal[2]);
                        let vf = valid.vand(rho_tri_pos);
                        if vf.movemask() == 15 {
                            for raw_idx in [a, b, c] {
                                let idx = raw_idx & 7;
                                s.m00[idx] = s.m00[idx].vadd(d00);
                                s.m01[idx] = s.m01[idx].vadd(d01);
                                s.m02[idx] = s.m02[idx].vadd(d02);
                                s.m11[idx] = s.m11[idx].vadd(d11);
                                s.m12[idx] = s.m12[idx].vadd(d12);
                                s.m22[idx] = s.m22[idx].vadd(d22);
                                s.ro.has_web_v[idx] = vf;
                            }
                        } else {
                            for raw_idx in [a, b, c] {
                                let idx = raw_idx & 7;
                                s.m00[idx] = F64x4::vselect(vf, s.m00[idx].vadd(d00), s.m00[idx]);
                                s.m01[idx] = F64x4::vselect(vf, s.m01[idx].vadd(d01), s.m01[idx]);
                                s.m02[idx] = F64x4::vselect(vf, s.m02[idx].vadd(d02), s.m02[idx]);
                                s.m11[idx] = F64x4::vselect(vf, s.m11[idx].vadd(d11), s.m11[idx]);
                                s.m12[idx] = F64x4::vselect(vf, s.m12[idx].vadd(d12), s.m12[idx]);
                                s.m22[idx] = F64x4::vselect(vf, s.m22[idx].vadd(d22), s.m22[idx]);
                                s.ro.has_web_v[idx] = s.ro.has_web_v[idx].vor(vf);
                            }
                        }
                        (area, normal, vf)
                    } else {
                        (area, normal, zero)
                    }
                } else {
                    (zero, [zero; 3], zero)
                };
                if n_wg_v < INLINE_WEBS {
                    s.web_geom_v[n_wg_v & 15] = (ia, ib, ic, vf, area, normal);
                    n_wg_v += 1;
                }
            }
        }
        let mut any_hw = false;
        let mut det_ok_c = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
        let mut safe_dets = [one; INLINE_NODES];
        for i in 0..n {
            let hw_b = s.ro.has_web_v[i].movemask() as u8;
            s.ro.has_web_bits[i] = hw_b;
            if hw_b != 0 {
                any_hw = true;
                let (a00, a01, a02) = (s.m00[i], s.m01[i], s.m02[i]);
                let (a11, a12, a22) = (s.m11[i], s.m12[i], s.m22[i]);
                let c00 = a11.vmul(a22).vsub(a12.vmul(a12));
                let c01 = a02.vmul(a12).vsub(a01.vmul(a22));
                let c02 = a01.vmul(a12).vsub(a11.vmul(a02));
                let det = a00.vmul(c00).vadd(a01.vmul(c01)).vadd(a02.vmul(c02));
                let det_ok = s.ro.has_web_v[i].vand(det.vgt(tol30)).vand(det.vis_finite());
                s.ro.wi00[i] = c00;
                s.ro.wi01[i] = c01;
                s.ro.wi02[i] = c02;
                s.ro.wi11[i] = a00.vmul(a22).vsub(a02.vmul(a02));
                s.ro.wi12[i] = a01.vmul(a02).vsub(a00.vmul(a12));
                s.ro.wi22[i] = a00.vmul(a11).vsub(a01.vmul(a01));
                det_ok_c[i].write(det_ok);
                safe_dets[i] = F64x4::vselect(det_ok, det, one);
            }
        }
        if any_hw {
            unsafe {
                Self::montgomery_batch_inv_x4_inplace::<INLINE_NODES>(&mut safe_dets[..n]);
            }
            for i in 0..n {
                if s.ro.has_web_bits[i] != 0 {
                    let det_ok = unsafe { det_ok_c[i].assume_init_read() };
                    if det_ok.movemask() == 15 {
                        let inv = safe_dets[i];
                        s.ro.wi00[i] = s.ro.wi00[i].vmul(inv);
                        s.ro.wi01[i] = s.ro.wi01[i].vmul(inv);
                        s.ro.wi02[i] = s.ro.wi02[i].vmul(inv);
                        s.ro.wi11[i] = s.ro.wi11[i].vmul(inv);
                        s.ro.wi12[i] = s.ro.wi12[i].vmul(inv);
                        s.ro.wi22[i] = s.ro.wi22[i].vmul(inv);
                    } else {
                        let inv = F64x4::vselect(det_ok, safe_dets[i], zero);
                        s.ro.wi00[i] = F64x4::vselect(det_ok, s.ro.wi00[i].vmul(inv), zero);
                        s.ro.wi01[i] = F64x4::vselect(det_ok, s.ro.wi01[i].vmul(inv), zero);
                        s.ro.wi02[i] = F64x4::vselect(det_ok, s.ro.wi02[i].vmul(inv), zero);
                        s.ro.wi11[i] = F64x4::vselect(det_ok, s.ro.wi11[i].vmul(inv), zero);
                        s.ro.wi12[i] = F64x4::vselect(det_ok, s.ro.wi12[i].vmul(inv), zero);
                        s.ro.wi22[i] = F64x4::vselect(det_ok, s.ro.wi22[i].vmul(inv), zero);
                    }
                }
            }
        }
        n_wg_v
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn eval_general_web_aero_forces_x4(
        n_wg_v: usize,
        flow_vx: F64x4,
        flow_vy: F64x4,
        flow_vz: F64x4,
        rho_tri_v: F64x4,
        half_inv_hv: F64x4,
        s: &mut WebQuadScratch,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let half = F64x4::splat(0.5);
        let third = F64x4::splat(1.0 / 3.0);
        let neg_one = F64x4::splat(-1.0);
        let c18 = F64x4::splat(1.8);
        let c008 = F64x4::splat(0.08);
        let cneg32 = F64x4::splat(-3.2);
        let tol18 = F64x4::splat(1e-18);
        let tol24 = F64x4::splat(1e-24);

        if n_wg_v == 0 || rho_tri_v.vgt(zero).movemask() == 0 {
            return;
        }
        for chunk in s.web_geom_v[..n_wg_v.min(INLINE_WEBS)].chunks(INLINE_NODES) {
            let k = chunk.len().min(INLINE_NODES);
            let mut vrel_x = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut vrel_y = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut vrel_z = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut sp2s = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut sps = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
            let mut actives = [zero; INLINE_NODES];
            let mut sp_in = [one; INLINE_NODES];
            let mut any_active = zero;
            for j in 0..k {
                let (ia, ib, ic, valid, _area, _normal) = chunk[j];
                let (a, b, c) = (usize::from(ia) & 7, usize::from(ib) & 7, usize::from(ic) & 7);
                let v_rel = [
                    s.vx[a].vadd(s.vx[b]).vadd(s.vx[c]).vsub(flow_vx).vsub(flow_vx).vsub(flow_vx).vmul(third),
                    s.vy[a].vadd(s.vy[b]).vadd(s.vy[c]).vsub(flow_vy).vsub(flow_vy).vsub(flow_vy).vmul(third),
                    s.vz[a].vadd(s.vz[b]).vadd(s.vz[c]).vsub(flow_vz).vsub(flow_vz).vsub(flow_vz).vmul(third),
                ];
                let speed2 = dot3_x4(v_rel, v_rel);
                let active = valid.vand(speed2.vgt(tol18));
                let speed = F64x4::vselect(active, speed2, one).vsqrt();
                vrel_x[j].write(v_rel[0]);
                vrel_y[j].write(v_rel[1]);
                vrel_z[j].write(v_rel[2]);
                sp2s[j].write(speed2);
                sps[j].write(speed);
                actives[j] = active;
                sp_in[j] = F64x4::vselect(active, speed, one);
                any_active = any_active.vor(active);
            }
            if any_active.movemask() != 0 {
                unsafe {
                    Self::montgomery_batch_inv_x4_inplace::<INLINE_NODES>(&mut sp_in[..k]);
                }
            } else {
                continue;
            }
            for j in 0..k {
                let (ia, ib, ic, _valid, area, normal) = chunk[j];
                let active = actives[j];
                if active.movemask() == 0 {
                    continue;
                }
                let (a, b, c) = (usize::from(ia) & 7, usize::from(ib) & 7, usize::from(ic) & 7);
                let v_rel = unsafe {
                    [
                        vrel_x[j].assume_init_read(),
                        vrel_y[j].assume_init_read(),
                        vrel_z[j].assume_init_read(),
                    ]
                };
                let speed2 = unsafe { sp2s[j].assume_init_read() };
                let speed = unsafe { sps[j].assume_init_read() };
                let inv_sp = sp_in[j];
                let v_hat = [v_rel[0].vmul(inv_sp), v_rel[1].vmul(inv_sp), v_rel[2].vmul(inv_sp)];
                let dot_vn = dot3_x4(v_hat, normal);
                let cl_lo = F64x4::vselect(dot_vn.vlt(neg_one), neg_one, dot_vn);
                let sin_a = F64x4::vselect(cl_lo.vgt(one), one, cl_lo);
                let k_v = c18.vmul(sin_a).vmul(sin_a).vsub(c008);
                let k_n = cneg32.vmul(sin_a);
                let q_dyn = half.vmul(rho_tri_v).vmul(speed2).vmul(area);
                let f_tot = [
                    q_dyn.vmul(k_v.vmul(v_hat[0]).vadd(k_n.vmul(normal[0]))),
                    q_dyn.vmul(k_v.vmul(v_hat[1]).vadd(k_n.vmul(normal[1]))),
                    q_dyn.vmul(k_v.vmul(v_hat[2]).vadd(k_n.vmul(normal[2]))),
                ];
                let f_mag_cap = s.mi_v[a].vadd(s.mi_v[b]).vadd(s.mi_v[c]).vmul(speed).vmul(half_inv_hv);
                let f_norm2 = dot3_x4(f_tot, f_tot);
                let cap_trip = f_norm2.vgt(f_mag_cap.vmul(f_mag_cap)).vand(f_norm2.vgt(tol24));
                let scale = if cap_trip.movemask() == 0 {
                    one
                } else {
                    unsafe { Self::cap_web_aero_force_cold_x4(f_mag_cap, f_norm2, cap_trip) }
                };
                let s3 = scale.vmul(third);
                let dfx = f_tot[0].vmul(s3);
                let dfy = f_tot[1].vmul(s3);
                let dfz = f_tot[2].vmul(s3);
                if active.movemask() == 15 {
                    for raw_idx in [a, b, c] {
                        let idx = raw_idx & 7;
                        s.fx_v[idx] = s.fx_v[idx].vadd(dfx);
                        s.fy_v[idx] = s.fy_v[idx].vadd(dfy);
                        s.fz_v[idx] = s.fz_v[idx].vadd(dfz);
                    }
                } else {
                    for raw_idx in [a, b, c] {
                        let idx = raw_idx & 7;
                        s.fx_v[idx] = F64x4::vselect(active, s.fx_v[idx].vadd(dfx), s.fx_v[idx]);
                        s.fy_v[idx] = F64x4::vselect(active, s.fy_v[idx].vadd(dfy), s.fy_v[idx]);
                        s.fz_v[idx] = F64x4::vselect(active, s.fz_v[idx].vadd(dfz), s.fz_v[idx]);
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_general_substep_floor_and_vel_x4(
        n: usize,
        inv_h: f64,
        has_friction: bool,
        mu_v: F64x4,
        mu_pos_v: F64x4,
        hots: &[&[HotNode]; 4],
        inv_mts: &[f64; 4],
        envs_sea: &[f64; 4],
        last_normals: &mut [f64; 4],
        ges: [&mut u64; 4],
        scs: [&mut u64; 4],
        nfs: [&mut u64; 4],
        s: &mut WebQuadScratch,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let tol15 = F64x4::splat(1e-15);
        let d2_cap = F64x4::splat(0.00015625);
        let inv_hv = F64x4::splat(inv_h);
        let inv_h2v = F64x4::splat(inv_h * inv_h);
        let mut trip_mask = 0i32;
        for i in 0..n {
            let mut pz_i = s.pos.pz[i];
            let zf = s.z_floor_v[i];
            let pz_fin = pz_i.vis_finite();
            let old_fin = s.old_pz[i].vis_finite();
            let old_below = old_fin.vand(s.old_pz[i].vlt(zf));
            let below_v = pz_fin.vand(pz_i.vlt(zf).vor(old_below));
            if below_v.movemask() != 0 {
                let pen = F64x4::vselect(old_below, s.old_pz[i].vsub(pz_i).vmax(zero), zf.vsub(pz_i));
                let pen_pos_v = below_v.vand(pen.vgt(zero));
                let pen_pos = pen_pos_v.movemask();
                if pen_pos != 0 {
                    let fn_arr = s.mi_v[i].vmul(pen.vmul(inv_h2v)).to_array();
                    for lane in 0..4 {
                        if (pen_pos & (1 << lane)) != 0 {
                            last_normals[lane] += fn_arr[lane];
                        }
                    }
                }
                let up_dz = F64x4::vselect(old_below, pz_i.vsub(s.old_pz[i]).vmax(zero), zero);
                pz_i = F64x4::vselect(below_v, zf.vadd(up_dz), pz_i);
                s.old_pz[i] = F64x4::vselect(below_v.vand(old_below), zf, s.old_pz[i]);
                if has_friction && pen_pos != 0 {
                    let dx_f = s.pos.px[i].vsub(s.old_px[i]);
                    let dy_f = s.pos.py[i].vsub(s.old_py[i]);
                    let slip = dx_f.vmul(dx_f).vadd(dy_f.vmul(dy_f)).vsqrt();
                    let fric_v = pen_pos_v.vand(mu_pos_v).vand(slip.vgt(tol15));
                    if fric_v.movemask() != 0 {
                        let max_corr = mu_v.vmul(pen);
                        let corr = slip.vmin(max_corr).vdiv(F64x4::vselect(fric_v, slip, one));
                        s.pos.px[i] = F64x4::vselect(fric_v, s.pos.px[i].vsub(dx_f.vmul(corr)), s.pos.px[i]);
                        s.pos.py[i] = F64x4::vselect(fric_v, s.pos.py[i].vsub(dy_f.vmul(corr)), s.pos.py[i]);
                    }
                }
            }
            s.pos.pz[i] = pz_i;
            let dx = s.pos.px[i].vsub(s.old_px[i]);
            let dy = s.pos.py[i].vsub(s.old_py[i]);
            let dz = pz_i.vsub(s.old_pz[i]);
            let d2 = dot3_x4([dx, dy, dz], [dx, dy, dz]);
            trip_mask |= (!d2.vle(d2_cap).movemask()) & 15;
            s.vx[i] = dx.vmul(inv_hv);
            s.vy[i] = dy.vmul(inv_hv);
            s.vz[i] = dz.vmul(inv_hv);
        }
        if trip_mask != 0 {
            for lane in 0..4 {
                if (trip_mask & (1 << lane)) != 0 {
                    let _ = Self::clamp_pelagic_quad_lane_cold(
                        lane, n, ges[lane], scs[lane], nfs[lane], hots[lane], inv_mts[lane],
                        inv_h, false, envs_sea[lane], &s.r_cur_v, &s.z_floor_v, &s.z_ceil_inf_v,
                        &s.old_px, &s.old_py, &s.old_pz, &mut s.pos.px, &mut s.pos.py, &mut s.pos.pz, &mut s.vx, &mut s.vy, &mut s.vz,
                    );
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn predict_general_rft_x4(
        n: usize,
        hv: F64x4,
        flow_vx: F64x4,
        flow_vy: F64x4,
        flow_vz: F64x4,
        half_rho_v: F64x4,
        has_grav_mask: F64x4,
        s: &mut WebQuadScratch,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let cd_par_v = F64x4::splat(CD_PAR);
        let cd_perp_v = F64x4::splat(CD_PERP);
        let tol30 = F64x4::splat(1e-30);
        let n = n.min(INLINE_NODES);
        let mut raw0_c = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
        let mut raw1_c = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
        let mut raw2_c = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
        let mut det_ok_c = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
        let mut safe_dets = [one; INLINE_NODES];
        let has_grav_all = has_grav_mask.movemask() == 15;
        for i in 0..n {
            let (tx, ty, tz) = (s.ro.tx_v[i], s.ro.ty_v[i], s.ro.tz_v[i]);
            let fz_tot = if has_grav_all {
                s.fz_v[i].vadd(s.buoy_z_v[i])
            } else {
                F64x4::vselect(has_grav_mask, s.fz_v[i].vadd(s.buoy_z_v[i]), s.fz_v[i])
            };
            let (h_fx, h_fy, h_fz) = (s.fx_v[i].vmul(hv), s.fy_v[i].vmul(hv), fz_tot.vmul(hv));
            let (rhs0, rhs1, rhs2) = {
                let r0x = s.vx[i].vsub(flow_vx);
                let r0y = s.vy[i].vsub(flow_vy);
                let r0z = s.vz[i].vsub(flow_vz);
                let v0_par_s = dot3_x4([r0x, r0y, r0z], [tx, ty, tz]);
                let (v0px, v0py, v0pz) = (v0_par_s.vmul(tx), v0_par_s.vmul(ty), v0_par_s.vmul(tz));
                let (pp0x, pp0y, pp0z) = (r0x.vsub(v0px), r0y.vsub(v0py), r0z.vsub(v0pz));
                let (a00, a01, a02) = (s.m00[i], s.m01[i], s.m02[i]);
                let (a11, a12, a22) = (s.m11[i], s.m12[i], s.m22[i]);
                let me0 = a00.vmul(r0x).vadd(a01.vmul(r0y)).vadd(a02.vmul(r0z));
                let me1 = a01.vmul(r0x).vadd(a11.vmul(r0y)).vadd(a12.vmul(r0z));
                let me2 = a02.vmul(r0x).vadd(a12.vmul(r0y)).vadd(a22.vmul(r0z));
                let hc_par = hv.vmul(s.c_par_v[i]);
                let hc_perp = hv.vmul(s.c_perp_v[i]);
                (
                    me0.vsub(hc_par.vmul(v0px).vadd(hc_perp.vmul(pp0x))).vadd(h_fx),
                    me1.vsub(hc_par.vmul(v0py).vadd(hc_perp.vmul(pp0y))).vadd(h_fy),
                    me2.vsub(hc_par.vmul(v0pz).vadd(hc_perp.vmul(pp0z))).vadd(h_fz),
                )
            };
            let (rx, ry, rz) = {
                let dv_ext = Self::apply_general_w_x4(i, [h_fx, h_fy, h_fz], &s.ro);
                (
                    s.vx[i].vadd(dv_ext[0]).vsub(flow_vx),
                    s.vy[i].vadd(dv_ext[1]).vsub(flow_vy),
                    s.vz[i].vadd(dv_ext[2]).vsub(flow_vz),
                )
            };
            let (d00, d01, d02, d11, d12, d22) = {
                let v_par_s = dot3_x4([rx, ry, rz], [tx, ty, tz]);
                let (ppx, ppy, ppz) = (
                    rx.vsub(v_par_s.vmul(tx)),
                    ry.vsub(v_par_s.vmul(ty)),
                    rz.vsub(v_par_s.vmul(tz)),
                );
                let sp_par = v_par_s.vabs();
                let vp2 = dot3_x4([ppx, ppy, ppz], [ppx, ppy, ppz]);
                let sp_perp = F64x4::vselect(vp2.vgt(zero), vp2.vsqrt(), zero);
                let h_ra = half_rho_v.vmul(s.area_v[i]);
                let hq_par = hv.vmul(h_ra.vmul(cd_par_v).vmul(sp_par));
                let hq_perp = hv.vmul(h_ra.vmul(cd_perp_v).vmul(sp_perp));
                let dq = hq_par.vsub(hq_perp);
                let s0 = dq.vmul(tx);
                let s1 = dq.vmul(ty);
                (
                    s.m00[i].vadd(hq_perp).vadd(s0.vmul(tx)),
                    s.m01[i].vadd(s0.vmul(ty)),
                    s.m02[i].vadd(s0.vmul(tz)),
                    s.m11[i].vadd(hq_perp).vadd(s1.vmul(ty)),
                    s.m12[i].vadd(s1.vmul(tz)),
                    s.m22[i].vadd(hq_perp).vadd(dq.vmul(tz).vmul(tz)),
                )
            };
            let c00 = d11.vmul(d22).vsub(d12.vmul(d12));
            let c01 = d02.vmul(d12).vsub(d01.vmul(d22));
            let c02 = d01.vmul(d12).vsub(d11.vmul(d02));
            let det = d00.vmul(c00).vadd(d01.vmul(c01)).vadd(d02.vmul(c02));
            let c11 = d00.vmul(d22).vsub(d02.vmul(d02));
            let c12 = d01.vmul(d02).vsub(d00.vmul(d12));
            let c22 = d00.vmul(d11).vsub(d01.vmul(d01));
            let det_ok = det.vgt(tol30).vand(det.vis_finite());
            raw0_c[i].write(c00.vmul(rhs0).vadd(c01.vmul(rhs1)).vadd(c02.vmul(rhs2)));
            raw1_c[i].write(c01.vmul(rhs0).vadd(c11.vmul(rhs1)).vadd(c12.vmul(rhs2)));
            raw2_c[i].write(c02.vmul(rhs0).vadd(c12.vmul(rhs1)).vadd(c22.vmul(rhs2)));
            det_ok_c[i].write(det_ok);
            safe_dets[i] = F64x4::vselect(det_ok, det, one);
        }
        Self::montgomery_batch_inv_x4_inplace::<INLINE_NODES>(&mut safe_dets[..n]);
        for i in 0..n {
            let det_ok = unsafe { det_ok_c[i].assume_init_read() };
            let inv = safe_dets[i];
            let raw0 = unsafe { raw0_c[i].assume_init_read() };
            let raw1 = unsafe { raw1_c[i].assume_init_read() };
            let raw2 = unsafe { raw2_c[i].assume_init_read() };
            let (vn0, vn1, vn2) = if det_ok.movemask() == 15 {
                (raw0.vmul(inv), raw1.vmul(inv), raw2.vmul(inv))
            } else {
                (
                    F64x4::vselect(det_ok, raw0.vmul(inv), zero),
                    F64x4::vselect(det_ok, raw1.vmul(inv), zero),
                    F64x4::vselect(det_ok, raw2.vmul(inv), zero),
                )
            };
            let dv_w = [flow_vx.vadd(vn0), flow_vy.vadd(vn1), flow_vz.vadd(vn2)];
            s.pos.px[i] = s.pos.px[i].vadd(hv.vmul(dv_w[0]));
            s.pos.py[i] = s.pos.py[i].vadd(hv.vmul(dv_w[1]));
            s.pos.pz[i] = s.pos.pz[i].vadd(hv.vmul(dv_w[2]));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn solve_general_edges_x4<const JACOBI: bool>(
        edge_idxs: &[u8],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let one = F64x4::splat(1.0);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        let len_comp_v = ctx.len_comp_v;
        let g0 = ctx.g0;
        let ro = ctx.ro;
        if JACOBI {
            for chunk in edge_idxs.chunks(INLINE_NODES) {
                let k = chunk.len().min(INLINE_NODES);
                let zero = F64x4::splat(0.0);
                let mut i_arr = [0u8; INLINE_NODES];
                let mut pi_arr = [0u8; INLINE_NODES];
                let mut ok_arr = [zero; INLINE_NODES];
                let mut safe_denoms = [one; INLINE_NODES];
                let mut num_arr = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wix = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wiy = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wiz = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wpx = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wpy = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wpz = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut any_ok = zero;
                for c in 0..k {
                    let i = usize::from(chunk[c]) & 7;
                    let pi0 = usize::from(g0.parent_inline[i]) & 7;
                    i_arr[c] = i as u8;
                    pi_arr[c] = pi0 as u8;
                    let dx = [pa.px[i].vsub(pa.px[pi0]), pa.py[i].vsub(pa.py[pi0]), pa.pz[i].vsub(pa.pz[pi0])];
                    let l2 = dot3_x4(dx, dx);
                    let ok_l2 = l2.vge(tol30);
                    if ok_l2.movemask() == 0 {
                        continue;
                    }
                    let l = F64x4::vselect(ok_l2, l2, one).vsqrt();
                    let wi_dx = Self::apply_general_w_x4(i, dx, ro);
                    let d_wi = dot3_x4(dx, wi_dx);
                    let wp_dx = Self::apply_general_w_x4(pi0, dx, ro);
                    let denom_dx = d_wi
                        .vadd(dot3_x4(dx, wp_dx))
                        .vadd(len_comp_v.vmul(l2));
                    let ok_den = ok_l2.vand(denom_dx.vgt(tol24.vmul(l2)));
                    ok_arr[c] = ok_den;
                    any_ok = any_ok.vor(ok_den);
                    safe_denoms[c] = F64x4::vselect(ok_den, denom_dx, one);
                    num_arr[c].write(l.vmul(l.vsub(ro.t_len[i])));
                    wix[c].write(wi_dx[0]);
                    wiy[c].write(wi_dx[1]);
                    wiz[c].write(wi_dx[2]);
                    wpx[c].write(wp_dx[0]);
                    wpy[c].write(wp_dx[1]);
                    wpz[c].write(wp_dx[2]);
                }
                if any_ok.movemask() == 0 {
                    continue;
                }
                unsafe {
                    Self::montgomery_batch_inv_x4_inplace::<INLINE_NODES>(&mut safe_denoms[..k]);
                }
                for c in 0..k {
                    let ok_c = ok_arr[c];
                    let om = ok_c.movemask();
                    if om == 0 {
                        continue;
                    }
                    let i = usize::from(i_arr[c]) & 7;
                    let pi0 = usize::from(pi_arr[c]) & 7;
                    let inv_d = safe_denoms[c];
                    let lam = unsafe { num_arr[c].assume_init_read() }.vmul(inv_d);
                    let s = ro.edge_jw_v[i].vmul(lam);
                    let (wx, wy, wz) = unsafe {
                        (
                            wix[c].assume_init_read(),
                            wiy[c].assume_init_read(),
                            wiz[c].assume_init_read(),
                        )
                    };
                    let (px, py, pz) = unsafe {
                        (
                            wpx[c].assume_init_read(),
                            wpy[c].assume_init_read(),
                            wpz[c].assume_init_read(),
                        )
                    };
                    if om == 15 {
                        pa.acc_x[i] = pa.acc_x[i].vsub(s.vmul(wx));
                        pa.acc_y[i] = pa.acc_y[i].vsub(s.vmul(wy));
                        pa.acc_z[i] = pa.acc_z[i].vsub(s.vmul(wz));
                        pa.acc_x[pi0] = pa.acc_x[pi0].vadd(s.vmul(px));
                        pa.acc_y[pi0] = pa.acc_y[pi0].vadd(s.vmul(py));
                        pa.acc_z[pi0] = pa.acc_z[pi0].vadd(s.vmul(pz));
                    } else {
                        pa.acc_x[i] = F64x4::vselect(ok_c, pa.acc_x[i].vsub(s.vmul(wx)), pa.acc_x[i]);
                        pa.acc_y[i] = F64x4::vselect(ok_c, pa.acc_y[i].vsub(s.vmul(wy)), pa.acc_y[i]);
                        pa.acc_z[i] = F64x4::vselect(ok_c, pa.acc_z[i].vsub(s.vmul(wz)), pa.acc_z[i]);
                        pa.acc_x[pi0] = F64x4::vselect(ok_c, pa.acc_x[pi0].vadd(s.vmul(px)), pa.acc_x[pi0]);
                        pa.acc_y[pi0] = F64x4::vselect(ok_c, pa.acc_y[pi0].vadd(s.vmul(py)), pa.acc_y[pi0]);
                        pa.acc_z[pi0] = F64x4::vselect(ok_c, pa.acc_z[pi0].vadd(s.vmul(pz)), pa.acc_z[pi0]);
                    }
                }
            }
            return;
        }
        for &raw_i in edge_idxs {
            let i = usize::from(raw_i) & 7;
            let pi0 = usize::from(g0.parent_inline[i]) & 7;
            let dx = [pa.px[i].vsub(pa.px[pi0]), pa.py[i].vsub(pa.py[pi0]), pa.pz[i].vsub(pa.pz[pi0])];
            let l2 = dot3_x4(dx, dx);
            let ok_l2 = l2.vge(tol30);
            if ok_l2.movemask() == 0 {
                continue;
            }
            let ejw_v = if JACOBI { ro.edge_jw_v[i] } else { one };
            if ok_l2.movemask() == 15 {
                let l = l2.vsqrt();
                let wi_dx = Self::apply_general_w_x4(i, dx, ro);
                let d_wi = dot3_x4(dx, wi_dx);
                let wp_dx = Self::apply_general_w_x4(pi0, dx, ro);
                let denom_dx = d_wi
                    .vadd(dot3_x4(dx, wp_dx))
                    .vadd(len_comp_v.vmul(l2));
                if denom_dx.vgt(tol24.vmul(l2)).movemask() == 15 {
                    let inv_d = one.vdiv(denom_dx);
                    let lam = l.vmul(l.vsub(ro.t_len[i])).vmul(inv_d);
                    let s = if JACOBI { ejw_v.vmul(lam) } else { lam };
                    if JACOBI {
                        pa.acc_x[i] = pa.acc_x[i].vsub(s.vmul(wi_dx[0]));
                        pa.acc_y[i] = pa.acc_y[i].vsub(s.vmul(wi_dx[1]));
                        pa.acc_z[i] = pa.acc_z[i].vsub(s.vmul(wi_dx[2]));
                        pa.acc_x[pi0] = pa.acc_x[pi0].vadd(s.vmul(wp_dx[0]));
                        pa.acc_y[pi0] = pa.acc_y[pi0].vadd(s.vmul(wp_dx[1]));
                        pa.acc_z[pi0] = pa.acc_z[pi0].vadd(s.vmul(wp_dx[2]));
                    } else {
                        pa.px[i] = pa.px[i].vsub(s.vmul(wi_dx[0]));
                        pa.py[i] = pa.py[i].vsub(s.vmul(wi_dx[1]));
                        pa.pz[i] = pa.pz[i].vsub(s.vmul(wi_dx[2]));
                        pa.px[pi0] = pa.px[pi0].vadd(s.vmul(wp_dx[0]));
                        pa.py[pi0] = pa.py[pi0].vadd(s.vmul(wp_dx[1]));
                        pa.pz[pi0] = pa.pz[pi0].vadd(s.vmul(wp_dx[2]));
                    }
                    continue;
                }
            }
            Self::run_general_dist_scalar_cold_x4::<JACOBI>(false, i, ctx, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn solve_general_struts_x4<const JACOBI: bool>(
        strut_idxs: &[u8],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut PelagicPosBuf,
    ) {
        let one = F64x4::splat(1.0);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        let g0 = ctx.g0;
        let ro = ctx.ro;
        if JACOBI {
            for chunk in strut_idxs.chunks(INLINE_NODES) {
                let k = chunk.len().min(INLINE_NODES);
                let zero = F64x4::splat(0.0);
                let mut s_arr = [0u8; INLINE_NODES];
                let mut ok_arr = [zero; INLINE_NODES];
                let mut safe_denoms = [one; INLINE_NODES];
                let mut num_arr = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wvx = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wvy = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wvz = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wux = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wuy = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut wuz = [core::mem::MaybeUninit::<F64x4>::uninit(); INLINE_NODES];
                let mut any_ok = zero;
                for c in 0..k {
                    let s_idx = usize::from(chunk[c]) & 7;
                    let [su, sv] = g0.strut_uv_inline[s_idx];
                    let (ui, vi) = (usize::from(su) & 7, usize::from(sv) & 7);
                    s_arr[c] = s_idx as u8;
                    let dx = [pa.px[vi].vsub(pa.px[ui]), pa.py[vi].vsub(pa.py[ui]), pa.pz[vi].vsub(pa.pz[ui])];
                    let l2 = dot3_x4(dx, dx);
                    let ok_l2 = l2.vge(tol30);
                    if ok_l2.movemask() == 0 {
                        continue;
                    }
                    let l = F64x4::vselect(ok_l2, l2, one).vsqrt();
                    let wv_dx = Self::apply_general_w_x4(vi, dx, ro);
                    let d_wv = dot3_x4(dx, wv_dx);
                    let wu_dx = Self::apply_general_w_x4(ui, dx, ro);
                    let denom_dx = d_wv
                        .vadd(dot3_x4(dx, wu_dx))
                        .vadd(ro.strut_comp_v[s_idx].vmul(l2));
                    let ok_den = ok_l2.vand(denom_dx.vgt(tol24.vmul(l2)));
                    ok_arr[c] = ok_den;
                    any_ok = any_ok.vor(ok_den);
                    safe_denoms[c] = F64x4::vselect(ok_den, denom_dx, one);
                    num_arr[c].write(l.vmul(l.vsub(ro.strut_target_v[s_idx])));
                    wvx[c].write(wv_dx[0]);
                    wvy[c].write(wv_dx[1]);
                    wvz[c].write(wv_dx[2]);
                    wux[c].write(wu_dx[0]);
                    wuy[c].write(wu_dx[1]);
                    wuz[c].write(wu_dx[2]);
                }
                if any_ok.movemask() == 0 {
                    continue;
                }
                unsafe {
                    Self::montgomery_batch_inv_x4_inplace::<INLINE_NODES>(&mut safe_denoms[..k]);
                }
                for c in 0..k {
                    let ok_c = ok_arr[c];
                    let om = ok_c.movemask();
                    if om == 0 {
                        continue;
                    }
                    let s_idx = usize::from(s_arr[c]) & 7;
                    let [su, sv] = g0.strut_uv_inline[s_idx];
                    let (ui, vi) = (usize::from(su) & 7, usize::from(sv) & 7);
                    let inv_d = safe_denoms[c];
                    let lam = unsafe { num_arr[c].assume_init_read() }.vmul(inv_d);
                    let s = ro.strut_jw_v[s_idx].vmul(lam);
                    let (vx, vy, vz) = unsafe {
                        (
                            wvx[c].assume_init_read(),
                            wvy[c].assume_init_read(),
                            wvz[c].assume_init_read(),
                        )
                    };
                    let (ux, uy, uz) = unsafe {
                        (
                            wux[c].assume_init_read(),
                            wuy[c].assume_init_read(),
                            wuz[c].assume_init_read(),
                        )
                    };
                    if om == 15 {
                        pa.acc_x[vi] = pa.acc_x[vi].vsub(s.vmul(vx));
                        pa.acc_y[vi] = pa.acc_y[vi].vsub(s.vmul(vy));
                        pa.acc_z[vi] = pa.acc_z[vi].vsub(s.vmul(vz));
                        pa.acc_x[ui] = pa.acc_x[ui].vadd(s.vmul(ux));
                        pa.acc_y[ui] = pa.acc_y[ui].vadd(s.vmul(uy));
                        pa.acc_z[ui] = pa.acc_z[ui].vadd(s.vmul(uz));
                    } else {
                        pa.acc_x[vi] = F64x4::vselect(ok_c, pa.acc_x[vi].vsub(s.vmul(vx)), pa.acc_x[vi]);
                        pa.acc_y[vi] = F64x4::vselect(ok_c, pa.acc_y[vi].vsub(s.vmul(vy)), pa.acc_y[vi]);
                        pa.acc_z[vi] = F64x4::vselect(ok_c, pa.acc_z[vi].vsub(s.vmul(vz)), pa.acc_z[vi]);
                        pa.acc_x[ui] = F64x4::vselect(ok_c, pa.acc_x[ui].vadd(s.vmul(ux)), pa.acc_x[ui]);
                        pa.acc_y[ui] = F64x4::vselect(ok_c, pa.acc_y[ui].vadd(s.vmul(uy)), pa.acc_y[ui]);
                        pa.acc_z[ui] = F64x4::vselect(ok_c, pa.acc_z[ui].vadd(s.vmul(uz)), pa.acc_z[ui]);
                    }
                }
            }
            return;
        }
        for &raw_s_idx in strut_idxs {
            let s_idx = usize::from(raw_s_idx) & 7;
            let [su, sv] = g0.strut_uv_inline[s_idx];
            let (ui, vi) = (usize::from(su) & 7, usize::from(sv) & 7);
            let dx = [pa.px[vi].vsub(pa.px[ui]), pa.py[vi].vsub(pa.py[ui]), pa.pz[vi].vsub(pa.pz[ui])];
            let l2 = dot3_x4(dx, dx);
            let ok_l2 = l2.vge(tol30);
            if ok_l2.movemask() == 0 {
                continue;
            }
            let jw_v = if JACOBI { ro.strut_jw_v[s_idx] } else { one };
            if ok_l2.movemask() == 15 {
                let l = l2.vsqrt();
                let wv_dx = Self::apply_general_w_x4(vi, dx, ro);
                let d_wv = dot3_x4(dx, wv_dx);
                let wu_dx = Self::apply_general_w_x4(ui, dx, ro);
                let denom_dx = d_wv
                    .vadd(dot3_x4(dx, wu_dx))
                    .vadd(ro.strut_comp_v[s_idx].vmul(l2));
                if denom_dx.vgt(tol24.vmul(l2)).movemask() == 15 {
                    let inv_d = one.vdiv(denom_dx);
                    let lam = l.vmul(l.vsub(ro.strut_target_v[s_idx])).vmul(inv_d);
                    let s = if JACOBI { jw_v.vmul(lam) } else { lam };
                    if JACOBI {
                        pa.acc_x[vi] = pa.acc_x[vi].vsub(s.vmul(wv_dx[0]));
                        pa.acc_y[vi] = pa.acc_y[vi].vsub(s.vmul(wv_dx[1]));
                        pa.acc_z[vi] = pa.acc_z[vi].vsub(s.vmul(wv_dx[2]));
                        pa.acc_x[ui] = pa.acc_x[ui].vadd(s.vmul(wu_dx[0]));
                        pa.acc_y[ui] = pa.acc_y[ui].vadd(s.vmul(wu_dx[1]));
                        pa.acc_z[ui] = pa.acc_z[ui].vadd(s.vmul(wu_dx[2]));
                    } else {
                        pa.px[vi] = pa.px[vi].vsub(s.vmul(wv_dx[0]));
                        pa.py[vi] = pa.py[vi].vsub(s.vmul(wv_dx[1]));
                        pa.pz[vi] = pa.pz[vi].vsub(s.vmul(wv_dx[2]));
                        pa.px[ui] = pa.px[ui].vadd(s.vmul(wu_dx[0]));
                        pa.py[ui] = pa.py[ui].vadd(s.vmul(wu_dx[1]));
                        pa.pz[ui] = pa.pz[ui].vadd(s.vmul(wu_dx[2]));
                    }
                    continue;
                }
            }
            Self::run_general_dist_scalar_cold_x4::<JACOBI>(true, s_idx, ctx, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_general_sgs4_x4<const HINGE_MODE: u8>(
        n: usize,
        c0: &MechanicsCache,
        hhs: &[&[HotHinge]; 4],
        body_rots: &[&Mat3; 4],
        hinge_comp: f64,
        len_comp: f64,
        use_planar_motor: bool,
        plane_n_v: &[F64x4; 3],
        neg_plane_n: &[F64x4; 3],
        s: &mut WebQuadScratch,
    ) {
        let len_comp_v = F64x4::splat(len_comp);
        let g0 = &*c0.geom;
        let n_s = g0.n_struts.min(INLINE_STRUTS);
        let n_gs_e = usize::from(g0.n_gs_e)
            .min(g0.gs_e_inline.len())
            .min(g0.gs_e_rev_inline.len());
        let n_jac_e = usize::from(g0.n_jac_e).min(g0.jac_e_inline.len());
        let n_gs_h = usize::from(g0.n_gs_h)
            .min(g0.gs_h_inline.len())
            .min(g0.gs_h_rev_inline.len());
        let n_jac_h = usize::from(g0.n_jac_h).min(g0.jac_h_inline.len());
        let n_gs_s = usize::from(g0.n_gs_s)
            .min(g0.gs_s_inline.len())
            .min(g0.gs_s_rev_inline.len());
        let n_jac_s = usize::from(g0.n_jac_s).min(g0.jac_s_inline.len());
        let gs_e = &g0.gs_e_inline[..n_gs_e];
        let gs_e_rev = &g0.gs_e_rev_inline[..n_gs_e];
        let jac_e = &g0.jac_e_inline[..n_jac_e];
        let gs_h = &g0.gs_h_inline[..n_gs_h];
        let gs_h_rev = &g0.gs_h_rev_inline[..n_gs_h];
        let jac_h = &g0.jac_h_inline[..n_jac_h];
        let gs_s = &g0.gs_s_inline[..n_gs_s];
        let gs_s_rev = &g0.gs_s_rev_inline[..n_gs_s];
        let jac_s = &g0.jac_s_inline[..n_jac_s];
        let n_cl = n.min(INLINE_NODES);
        let ctx = GeneralSolveCtx {
            hinge_comp,
            len_comp_v,
            use_planar_motor,
            plane_n_v: *plane_n_v,
            neg_plane_n: *neg_plane_n,
            g0,
            hhs: *hhs,
            body_rots: *body_rots,
            ro: &s.ro,
        };
        let prof_en = s.prof_enabled;
        if n_gs_e > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            Self::solve_general_edges_x4::<false>(gs_e, &ctx, &mut s.pos);
            if let Some(t) = t0 { s.prof_web_sgs_edge_ns += t.elapsed().as_nanos() as u64; }
        }
        if n_jac_e > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            Self::solve_general_edges_x4::<true>(jac_e, &ctx, &mut s.pos);
            Self::flush_jacobi_acc_x4(n_cl, &mut s.pos);
            if let Some(t) = t0 { s.prof_web_sgs_edge_ns += t.elapsed().as_nanos() as u64; }
        }
        if n_gs_h > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            Self::solve_general_hinges_x4::<HINGE_MODE, false>(gs_h, &ctx, &mut s.pos);
            if let Some(t) = t0 { s.prof_web_sgs_hgs_ns += t.elapsed().as_nanos() as u64; }
        }
        if n_jac_h > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            if HINGE_MODE == 1 || HINGE_MODE == 3 {
                Self::solve_general_hinges_jac_3d_batch_x4(jac_h, &ctx, &mut s.pos, &mut s.u3d_batch);
            } else {
                Self::solve_general_hinges_x4::<HINGE_MODE, true>(jac_h, &ctx, &mut s.pos);
            }
            Self::flush_jacobi_acc_x4(n_cl, &mut s.pos);
            if let Some(t) = t0 { s.prof_web_sgs_hjac_ns += t.elapsed().as_nanos() as u64; }
        }
        if n_s > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            if n_gs_s > 0 {
                Self::solve_general_struts_x4::<false>(gs_s, &ctx, &mut s.pos);
            }
            if n_jac_s > 0 {
                for _rev_pass in 0..2 {
                    Self::solve_general_struts_x4::<true>(jac_s, &ctx, &mut s.pos);
                    Self::flush_jacobi_acc_x4(n_cl, &mut s.pos);
                }
            }
            if n_gs_s > 0 {
                Self::solve_general_struts_x4::<false>(gs_s_rev, &ctx, &mut s.pos);
            }
            if let Some(t) = t0 { s.prof_web_sgs_strut_ns += t.elapsed().as_nanos() as u64; }
        }
        if n_jac_h > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            if HINGE_MODE == 1 || HINGE_MODE == 3 {
                Self::solve_general_hinges_jac_3d_batch_x4(jac_h, &ctx, &mut s.pos, &mut s.u3d_batch);
            } else {
                Self::solve_general_hinges_x4::<HINGE_MODE, true>(jac_h, &ctx, &mut s.pos);
            }
            Self::flush_jacobi_acc_x4(n_cl, &mut s.pos);
            if let Some(t) = t0 { s.prof_web_sgs_hjac_ns += t.elapsed().as_nanos() as u64; }
        }
        if n_gs_h > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            Self::solve_general_hinges_x4::<HINGE_MODE, false>(gs_h_rev, &ctx, &mut s.pos);
            if let Some(t) = t0 { s.prof_web_sgs_hgs_ns += t.elapsed().as_nanos() as u64; }
        }
        if n_jac_e > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            Self::solve_general_edges_x4::<true>(jac_e, &ctx, &mut s.pos);
            Self::flush_jacobi_acc_x4(n_cl, &mut s.pos);
            if let Some(t) = t0 { s.prof_web_sgs_edge_ns += t.elapsed().as_nanos() as u64; }
        }
        if n_gs_e > 0 {
            let t0 = if prof_en { Some(std::time::Instant::now()) } else { None };
            Self::solve_general_edges_x4::<false>(gs_e_rev, &ctx, &mut s.pos);
            if let Some(t) = t0 { s.prof_web_sgs_edge_ns += t.elapsed().as_nanos() as u64; }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn init_general_web_quad_nodes_x4(
        n: usize,
        h: f64,
        c_muts: [&MechanicsCache; 4],
        any_hydros: [bool; 4],
        poss: [&[[f64; 3]]; 4],
        vels: [&[[f64; 3]]; 4],
        rads: [&[f64]; 4],
        cpg_scs: [&[f64; 8]; 4],
        rhos: [f64; 4],
        gravs: [f64; 4],
        ground_zs: [f64; 4],
        s: &mut WebQuadScratch,
    ) -> ([f64; 4], F64x4, F64x4, F64x4) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let inf_v = F64x4::splat(f64::INFINITY);
        let [cm0, cm1, cm2, cm3] = c_muts;
        let [pos0, pos1, pos2, pos3] = poss;
        let [vel0, vel1, vel2, vel3] = vels;
        let [rad0, rad1, rad2, rad3] = rads;
        let [cpg_sc0, cpg_sc1, cpg_sc2, cpg_sc3] = cpg_scs;
        let [any_hydro0, any_hydro1, any_hydro2, any_hydro3] = any_hydros;
        let same_nodes = std::sync::Arc::ptr_eq(&cm0.nodes, &cm1.nodes)
            && std::sync::Arc::ptr_eq(&cm0.nodes, &cm2.nodes)
            && std::sync::Arc::ptr_eq(&cm0.nodes, &cm3.nodes);
        let same_hydro = !any_hydro0 && !any_hydro1 && !any_hydro2 && !any_hydro3;
        let same_env = rhos[0].to_bits() == rhos[1].to_bits()
            && rhos[0].to_bits() == rhos[2].to_bits()
            && rhos[0].to_bits() == rhos[3].to_bits()
            && gravs[0].to_bits() == gravs[1].to_bits()
            && gravs[0].to_bits() == gravs[2].to_bits()
            && gravs[0].to_bits() == gravs[3].to_bits();
        let hot0 = cm0.hot_nodes_slice();
        let cold0 = cm0.cold_nodes_slice();
        let hot1 = cm1.hot_nodes_slice();
        let cold1 = cm1.cold_nodes_slice();
        let hot2 = cm2.hot_nodes_slice();
        let cold2 = cm2.cold_nodes_slice();
        let hot3 = cm3.hot_nodes_slice();
        let cold3 = cm3.cold_nodes_slice();
        assert!(
            hot0.len() >= n && cold0.len() >= n
                && hot1.len() >= n && cold1.len() >= n
                && hot2.len() >= n && cold2.len() >= n
                && hot3.len() >= n && cold3.len() >= n
                && cm0.geom.n_webs <= INLINE_WEBS
                && cm0.geom.n_struts <= INLINE_STRUTS
        );
        for &[ia, ib, ic] in &cm0.webs_slice()[..cm0.webs_slice().len().min(INLINE_WEBS)] {
            assert!(
                usize::from(ia) < INLINE_NODES
                    && usize::from(ib) < INLINE_NODES
                    && usize::from(ic) < INLINE_NODES
            );
        }
        let mut const_buoy0 = 0.0;
        let mut const_buoy1 = 0.0;
        let mut const_buoy2 = 0.0;
        let mut const_buoy3 = 0.0;
        let (mut bx_v, mut by_v, mut bz_v) = (zero, zero, zero);
        for i in 0..n {
            s.ro.edge_jw_v[i] = one;
            s.ro.tx_v[i] = zero;
            s.ro.ty_v[i] = zero;
            s.ro.tz_v[i] = one;
            s.z_ceil_inf_v[i] = inf_v;
            let (hn0, cn0) = (&hot0[i], &cold0[i]);
            let px_i = F64x4::new(pos0[i][0], pos1[i][0], pos2[i][0], pos3[i][0]);
            let py_i = F64x4::new(pos0[i][1], pos1[i][1], pos2[i][1], pos3[i][1]);
            let pz_i = F64x4::new(pos0[i][2], pos1[i][2], pos2[i][2], pos3[i][2]);
            s.pos.px[i] = px_i;
            s.pos.py[i] = py_i;
            s.pos.pz[i] = pz_i;
            s.vx[i] = F64x4::new(vel0[i][0], vel1[i][0], vel2[i][0], vel3[i][0]);
            s.vy[i] = F64x4::new(vel0[i][1], vel1[i][1], vel2[i][1], vel3[i][1]);
            s.vz[i] = F64x4::new(vel0[i][2], vel1[i][2], vel2[i][2], vel3[i][2]);
            if same_nodes {
                let mi = F64x4::splat(hn0.mi);
                s.mi_v[i] = mi;
                bx_v = bx_v.vadd(mi.vmul(px_i));
                by_v = by_v.vadd(mi.vmul(py_i));
                bz_v = bz_v.vadd(mi.vmul(pz_i));
                s.ro.t_len[i] = if same_hydro || !hn0.is_hydro {
                    F64x4::splat(cn0.rest_len)
                } else {
                    let slot = usize::from(hn0.cpg_slot & 7);
                    let f = |sc: &[f64; 8]| cn0.rest_len * (1.0 + cn0.level_sign * 0.12 * sc[slot].clamp(-1.0, 1.0));
                    F64x4::new(
                        if any_hydro0 { f(cpg_sc0) } else { cn0.rest_len },
                        if any_hydro1 { f(cpg_sc1) } else { cn0.rest_len },
                        if any_hydro2 { f(cpg_sc2) } else { cn0.rest_len },
                        if any_hydro3 { f(cpg_sc3) } else { cn0.rest_len },
                    )
                };
                let prep_cached = |rho: f64, g: f64| {
                    let alpha = hn0.mi + cn0.cyl_added + h * cn0.c_perp;
                    let beta = hn0.mi + h * cn0.c_par;
                    let f_b = buoyancy(rho, cn0.vol_m3, 1.0, g);
                    (alpha, beta - alpha, f_b, f_b - hn0.mi * g)
                };
                s.c_par_v[i] = F64x4::splat(cn0.c_par);
                s.c_perp_v[i] = F64x4::splat(cn0.c_perp);
                s.area_v[i] = F64x4::splat(cn0.area);
                s.ro.base_inv_a_v[i] = F64x4::splat(hn0.inv_a);
                s.ro.base_d_inv_v[i] = F64x4::splat(hn0.d_inv);
                if same_env {
                    let n_p = prep_cached(rhos[0], gravs[0]);
                    s.base_alpha_v[i] = F64x4::splat(n_p.0);
                    s.base_diff_v[i] = F64x4::splat(n_p.1);
                    const_buoy0 += n_p.2;
                    const_buoy1 += n_p.2;
                    const_buoy2 += n_p.2;
                    const_buoy3 += n_p.2;
                    s.buoy_z_v[i] = F64x4::splat(n_p.3);
                } else {
                    let n0_p = prep_cached(rhos[0], gravs[0]);
                    let n1_p = prep_cached(rhos[1], gravs[1]);
                    let n2_p = prep_cached(rhos[2], gravs[2]);
                    let n3_p = prep_cached(rhos[3], gravs[3]);
                    s.base_alpha_v[i] = F64x4::new(n0_p.0, n1_p.0, n2_p.0, n3_p.0);
                    s.base_diff_v[i] = F64x4::new(n0_p.1, n1_p.1, n2_p.1, n3_p.1);
                    const_buoy0 += n0_p.2;
                    const_buoy1 += n1_p.2;
                    const_buoy2 += n2_p.2;
                    const_buoy3 += n3_p.2;
                    s.buoy_z_v[i] = F64x4::new(n0_p.3, n1_p.3, n2_p.3, n3_p.3);
                }
            } else {
                let (hn1, cn1) = (&hot1[i], &cold1[i]);
                let (hn2, cn2) = (&hot2[i], &cold2[i]);
                let (hn3, cn3) = (&hot3[i], &cold3[i]);
                let mi = F64x4::new(hn0.mi, hn1.mi, hn2.mi, hn3.mi);
                s.mi_v[i] = mi;
                bx_v = bx_v.vadd(mi.vmul(px_i));
                by_v = by_v.vadd(mi.vmul(py_i));
                bz_v = bz_v.vadd(mi.vmul(pz_i));

                let node_tlen = |any_h: bool, hn: &HotNode, cn: &ColdNode, sc: &[f64; 8]| {
                    if any_h && hn.is_hydro {
                        cn.rest_len * (1.0 + cn.level_sign * 0.12 * sc[usize::from(hn.cpg_slot & 7)].clamp(-1.0, 1.0))
                    } else {
                        cn.rest_len
                    }
                };
                s.ro.t_len[i] = F64x4::new(
                    node_tlen(any_hydro0, hn0, cn0, cpg_sc0),
                    node_tlen(any_hydro1, hn1, cn1, cpg_sc1),
                    node_tlen(any_hydro2, hn2, cn2, cpg_sc2),
                    node_tlen(any_hydro3, hn3, cn3, cpg_sc3),
                );

                let prep_cached = |hn: &HotNode, cn: &ColdNode, rho: f64, g: f64| {
                    let alpha = hn.mi + cn.cyl_added + h * cn.c_perp;
                    let beta = hn.mi + h * cn.c_par;
                    let f_b = buoyancy(rho, cn.vol_m3, 1.0, g);
                    (alpha, beta - alpha, f_b, f_b - hn.mi * g)
                };
                let n0_p = prep_cached(hn0, cn0, rhos[0], gravs[0]);
                let n1_p = prep_cached(hn1, cn1, rhos[1], gravs[1]);
                let n2_p = prep_cached(hn2, cn2, rhos[2], gravs[2]);
                let n3_p = prep_cached(hn3, cn3, rhos[3], gravs[3]);
                s.c_par_v[i] = F64x4::new(cn0.c_par, cn1.c_par, cn2.c_par, cn3.c_par);
                s.c_perp_v[i] = F64x4::new(cn0.c_perp, cn1.c_perp, cn2.c_perp, cn3.c_perp);
                s.area_v[i] = F64x4::new(cn0.area, cn1.area, cn2.area, cn3.area);
                s.base_alpha_v[i] = F64x4::new(n0_p.0, n1_p.0, n2_p.0, n3_p.0);
                s.base_diff_v[i] = F64x4::new(n0_p.1, n1_p.1, n2_p.1, n3_p.1);
                s.ro.base_inv_a_v[i] = F64x4::new(hn0.inv_a, hn1.inv_a, hn2.inv_a, hn3.inv_a);
                s.ro.base_d_inv_v[i] = F64x4::new(hn0.d_inv, hn1.d_inv, hn2.d_inv, hn3.d_inv);
                const_buoy0 += n0_p.2;
                const_buoy1 += n1_p.2;
                const_buoy2 += n2_p.2;
                const_buoy3 += n3_p.2;
                s.buoy_z_v[i] = F64x4::new(n0_p.3, n1_p.3, n2_p.3, n3_p.3);
            }

            if same_nodes && (same_hydro || !hn0.is_hydro) {
                let r0_i = cn0.r0;
                s.r_cur_v[i] = F64x4::splat(r0_i);
                s.z_floor_v[i] = F64x4::new(
                    ground_zs[0] + r0_i,
                    ground_zs[1] + r0_i,
                    ground_zs[2] + r0_i,
                    ground_zs[3] + r0_i,
                );
            } else {
                let (r0_i, r1_i, r2_i, r3_i) = (rad0[i], rad1[i], rad2[i], rad3[i]);
                s.r_cur_v[i] = F64x4::new(r0_i, r1_i, r2_i, r3_i);
                s.z_floor_v[i] = F64x4::new(
                    ground_zs[0] + r0_i,
                    ground_zs[1] + r1_i,
                    ground_zs[2] + r2_i,
                    ground_zs[3] + r3_i,
                );
            }
        }
        let n_jac_e_init = usize::from(cm0.geom.n_jac_e).min(cm0.geom.jac_e_inline.len());
        if n_jac_e_init > 0 {
            for &raw_i in &cm0.geom.jac_e_inline[..n_jac_e_init] {
                let i = usize::from(raw_i) & 7;
                s.ro.edge_jw_v[i] = if same_nodes {
                    F64x4::splat(hot0[i].edge_jacobi_w)
                } else {
                    F64x4::new(
                        hot0[i].edge_jacobi_w,
                        hot1[i].edge_jacobi_w,
                        hot2[i].edge_jacobi_w,
                        hot3[i].edge_jacobi_w,
                    )
                };
            }
        }
        ([const_buoy0, const_buoy1, const_buoy2, const_buoy3], bx_v, by_v, bz_v)
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_general_web_quad_outputs_x4(
        n: usize,
        fallback_mask: i32,
        rest_3d: bool,
        bx_v: F64x4,
        by_v: F64x4,
        bz_v: F64x4,
        inv_mt_v: F64x4,
        any_hydros: [bool; 4],
        ground_zs: [f64; 4],
        inv_mts: [f64; 4],
        envs_sea: [f64; 4],
        rest_fwds: [f64; 4],
        last_normals: [f64; 4],
        const_buoys: [f64; 4],
        init_ge: [u64; 4],
        init_sc: [u64; 4],
        init_nf: [u64; 4],
        pos0: &mut [[f64; 3]],
        pos1: &mut [[f64; 3]],
        pos2: &mut [[f64; 3]],
        pos3: &mut [[f64; 3]],
        vel0: &mut [[f64; 3]],
        vel1: &mut [[f64; 3]],
        vel2: &mut [[f64; 3]],
        vel3: &mut [[f64; 3]],
        rad0: &mut [f64],
        rad1: &mut [f64],
        rad2: &mut [f64],
        rad3: &mut [f64],
        c_mut0: &mut MechanicsCache,
        c_mut1: &mut MechanicsCache,
        c_mut2: &mut MechanicsCache,
        c_mut3: &mut MechanicsCache,
        cached_rot0: &mut Option<Box<Mat3>>,
        cached_rot1: &mut Option<Box<Mat3>>,
        cached_rot2: &mut Option<Box<Mat3>>,
        cached_rot3: &mut Option<Box<Mat3>>,
        lcn0: &mut f64,
        lcn1: &mut f64,
        lcn2: &mut f64,
        lcn3: &mut f64,
        lb0: &mut f64,
        lb1: &mut f64,
        lb2: &mut f64,
        lb3: &mut f64,
        ge0: &mut u64,
        ge1: &mut u64,
        ge2: &mut u64,
        ge3: &mut u64,
        sc0: &mut u64,
        sc1: &mut u64,
        sc2: &mut u64,
        sc3: &mut u64,
        nf0: &mut u64,
        nf1: &mut u64,
        nf2: &mut u64,
        nf3: &mut u64,
        s: &mut WebQuadScratch,
    ) -> ([([f64; 3], Option<f64>, f64, f64, f64); 4], i32) {
        if fallback_mask != 0 {
            return Self::finish_breach_cold_x4(
                n, fallback_mask, bx_v, by_v, bz_v, &s.pos.px, &s.pos.py, &s.pos.pz, &s.vx, &s.vy, &s.vz,
                [pos0, pos1, pos2, pos3],
                [vel0, vel1, vel2, vel3],
                [rad0, rad1, rad2, rad3],
                [c_mut0, c_mut1, c_mut2, c_mut3],
                [cached_rot0, cached_rot1, cached_rot2, cached_rot3],
                &any_hydros, &ground_zs, &inv_mts, &rest_fwds,
                [lcn0, lcn1, lcn2, lcn3],
                [lb0, lb1, lb2, lb3],
                &last_normals, &const_buoys,
                [ge0, ge1, ge2, ge3],
                [sc0, sc1, sc2, sc3],
                [nf0, nf1, nf2, nf3],
                &init_ge, &init_sc, &init_nf,
            );
        }

        let any_hydro_any = any_hydros[0] || any_hydros[1] || any_hydros[2] || any_hydros[3];
        if any_hydro_any {
            let _ = Self::finish_hydro_and_breach_cold_x4(
                n, false, 0, any_hydros,
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                [&mut *pos0, &mut *pos1, &mut *pos2, &mut *pos3],
                [&mut *vel0, &mut *vel1, &mut *vel2, &mut *vel3],
                [&mut *rad0, &mut *rad1, &mut *rad2, &mut *rad3],
                ground_zs,
                envs_sea,
                &mut s.pos.px, &mut s.pos.py, &mut s.pos.pz, &s.vx, &s.vy, &s.vz,
            );
        } else {
            Self::unpack_quad_vec(n, &s.pos.px, &s.pos.py, &s.pos.pz, pos0, pos1, pos2, pos3);
            Self::unpack_quad_vec(n, &s.vx, &s.vy, &s.vz, vel0, vel1, vel2, vel3);
        }

        *lcn0 = last_normals[0];
        *lb0 = const_buoys[0];
        *lcn1 = last_normals[1];
        *lb1 = const_buoys[1];
        *lcn2 = last_normals[2];
        *lb2 = const_buoys[2];
        *lcn3 = last_normals[3];
        *lb3 = const_buoys[3];

        let mut out = core::mem::MaybeUninit::uninit();
        Self::finish_quad_epilogue_x4(
            n, any_hydro_any, rest_3d, &s.pos.px, &s.pos.py, &s.pos.pz, &s.mi_v,
            [rad0, rad1, rad2, rad3], bx_v, by_v, bz_v, inv_mt_v,
            [c_mut0, c_mut1, c_mut2, c_mut3], [cached_rot0, cached_rot1, cached_rot2, cached_rot3], &rest_fwds,
            &mut out,
        );
        (unsafe { out.assume_init() }, 0)
    }

    /// 0-ULP 4-wide AVX2 general solver for dry-land/aerial and submerged webbed (`n_webs > 0`) bodies,
    /// preserving exact 3x3 symmetric `normal * normal^T` fluid-added mass tensors and exact
    /// scalar `hinge_gradients_mode_rot` / `apply_general_w` / sub-step RFT drag ordering.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn step_3d_general_air_web_quad_impl_avx2<const HINGE_MODE: u8>(
        m0: &mut Self,
        m1: &mut Self,
        m2: &mut Self,
        m3: &mut Self,
        n: usize,
        cpg_sc0: &[f64; 8],
        cpg_sc1: &[f64; 8],
        cpg_sc2: &[f64; 8],
        cpg_sc3: &[f64; 8],
        turn0: f64,
        turn1: f64,
        turn2: f64,
        turn3: f64,
        env0: &StepEnv,
        env1: &StepEnv,
        env2: &StepEnv,
        env3: &StepEnv,
        use_air: bool,
        s: &mut WebQuadScratch,
    ) -> ([([f64; 3], Option<f64>, f64, f64, f64); 4], i32) {
        let Self {
            pos: pos_vec0,
            velocity: vel_vec0,
            radii: rad0,
            cache: cache0,
            cached_rot: cached_rot0,
            substep_guard_entries: ge0,
            substep_clamp_count: sc0,
            substep_nonfinite_recoveries: nf0,
            last_contact_normal_n: lcn0,
            last_buoyancy_n: lb0,
            ..
        } = m0;
        let Self {
            pos: pos_vec1,
            velocity: vel_vec1,
            radii: rad1,
            cache: cache1,
            cached_rot: cached_rot1,
            substep_guard_entries: ge1,
            substep_clamp_count: sc1,
            substep_nonfinite_recoveries: nf1,
            last_contact_normal_n: lcn1,
            last_buoyancy_n: lb1,
            ..
        } = m1;
        let Self {
            pos: pos_vec2,
            velocity: vel_vec2,
            radii: rad2,
            cache: cache2,
            cached_rot: cached_rot2,
            substep_guard_entries: ge2,
            substep_clamp_count: sc2,
            substep_nonfinite_recoveries: nf2,
            last_contact_normal_n: lcn2,
            last_buoyancy_n: lb2,
            ..
        } = m2;
        let Self {
            pos: pos_vec3,
            velocity: vel_vec3,
            radii: rad3,
            cache: cache3,
            cached_rot: cached_rot3,
            substep_guard_entries: ge3,
            substep_clamp_count: sc3,
            substep_nonfinite_recoveries: nf3,
            last_contact_normal_n: lcn3,
            last_buoyancy_n: lb3,
            ..
        } = m3;
        assert!(
            (2..=INLINE_NODES).contains(&n)
                && pos_vec0.len() >= n && pos_vec1.len() >= n
                && pos_vec2.len() >= n && pos_vec3.len() >= n
                && vel_vec0.len() >= n && vel_vec1.len() >= n
                && vel_vec2.len() >= n && vel_vec3.len() >= n
                && rad0.len() >= n && rad1.len() >= n
                && rad2.len() >= n && rad3.len() >= n
        );
        let n = n.min(INLINE_NODES);
        let pos0 = &mut pos_vec0[..n];
        let pos1 = &mut pos_vec1[..n];
        let pos2 = &mut pos_vec2[..n];
        let pos3 = &mut pos_vec3[..n];
        let vel0 = &mut vel_vec0[..n];
        let vel1 = &mut vel_vec1[..n];
        let vel2 = &mut vel_vec2[..n];
        let vel3 = &mut vel_vec3[..n];
        let rad0 = &mut rad0[..n];
        let rad1 = &mut rad1[..n];
        let rad2 = &mut rad2[..n];
        let rad3 = &mut rad3[..n];

        let h = DT / N_SUB as f64;
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let len_comp = 1e-7 * inv_h2;
        let hinge_comp = HINGE_COMPLIANCE * inv_h2;
        let strut_comp = 5e-6 * inv_h2;
        let (rho0, mu0, flow0) = if use_air {
            (env0.air.rho, env0.air.mu, env0.wind)
        } else {
            (env0.water.rho, env0.water.mu, env0.current)
        };
        let (rho1, mu1, flow1) = if use_air {
            (env1.air.rho, env1.air.mu, env1.wind)
        } else {
            (env1.water.rho, env1.water.mu, env1.current)
        };
        let (rho2, mu2, flow2) = if use_air {
            (env2.air.rho, env2.air.mu, env2.wind)
        } else {
            (env2.water.rho, env2.water.mu, env2.current)
        };
        let (rho3, mu3, flow3) = if use_air {
            (env3.air.rho, env3.air.mu, env3.wind)
        } else {
            (env3.water.rho, env3.water.mu, env3.current)
        };
        let fkey0 = (rho0.to_bits(), mu0.to_bits());
        let fkey1 = (rho1.to_bits(), mu1.to_bits());
        let fkey2 = (rho2.to_bits(), mu2.to_bits());
        let fkey3 = (rho3.to_bits(), mu3.to_bits());

        let c_mut0 = cache0.as_deref_mut().unwrap();
        let c_mut1 = cache1.as_deref_mut().unwrap();
        let c_mut2 = cache2.as_deref_mut().unwrap();
        let c_mut3 = cache3.as_deref_mut().unwrap();
        let any_hydro0 = c_mut0.geom.any_hydro;
        let any_hydro1 = c_mut1.geom.any_hydro;
        let any_hydro2 = c_mut2.geom.any_hydro;
        let any_hydro3 = c_mut3.geom.any_hydro;
        if c_mut0.nodes.fluid_key != fkey0 || any_hydro0 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut0, rad0, n, fkey0, rho0, mu0, h);
        }
        if c_mut1.nodes.fluid_key != fkey1 || any_hydro1 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut1, rad1, n, fkey1, rho1, mu1, h);
        }
        if c_mut2.nodes.fluid_key != fkey2 || any_hydro2 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut2, rad2, n, fkey2, rho2, mu2, h);
        }
        if c_mut3.nodes.fluid_key != fkey3 || any_hydro3 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut3, rad3, n, fkey3, rho3, mu3, h);
        }

        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let half = F64x4::splat(0.5);
        let third = F64x4::splat(1.0 / 3.0);
        let rest_3d = HINGE_MODE == 1;
        debug_assert_eq!(rest_3d, c_mut0.geom.has_3d_rest);
        let use_planar_motor = !rest_3d;

        let body_rot0 = c_mut0.last_rot;
        let body_rot1 = c_mut1.last_rot;
        let body_rot2 = c_mut2.last_rot;
        let body_rot3 = c_mut3.last_rot;
        let body_rots = [&body_rot0, &body_rot1, &body_rot2, &body_rot3];
        let e1_v = [
            F64x4::new(body_rot0[0][0], body_rot1[0][0], body_rot2[0][0], body_rot3[0][0]),
            F64x4::new(body_rot0[1][0], body_rot1[1][0], body_rot2[1][0], body_rot3[1][0]),
            F64x4::new(body_rot0[2][0], body_rot1[2][0], body_rot2[2][0], body_rot3[2][0]),
        ];
        let e2_v = [
            F64x4::new(body_rot0[0][1], body_rot1[0][1], body_rot2[0][1], body_rot3[0][1]),
            F64x4::new(body_rot0[1][1], body_rot1[1][1], body_rot2[1][1], body_rot3[1][1]),
            F64x4::new(body_rot0[2][1], body_rot1[2][1], body_rot2[2][1], body_rot3[2][1]),
        ];
        let n0_v = [
            F64x4::new(body_rot0[0][2], body_rot1[0][2], body_rot2[0][2], body_rot3[0][2]),
            F64x4::new(body_rot0[1][2], body_rot1[1][2], body_rot2[1][2], body_rot3[1][2]),
            F64x4::new(body_rot0[2][2], body_rot1[2][2], body_rot2[2][2], body_rot3[2][2]),
        ];
        let inv_mts = [
            c_mut0.inv_total_mass,
            c_mut1.inv_total_mass,
            c_mut2.inv_total_mass,
            c_mut3.inv_total_mass,
        ];
        let rest_fwds = [c_mut0.geom.rest_fwd, c_mut1.geom.rest_fwd, c_mut2.geom.rest_fwd, c_mut3.geom.rest_fwd];

        let n_h = Self::pack_hinges_cpg_x4::<HINGE_MODE>(
            [&mut *c_mut0, &mut *c_mut1, &mut *c_mut2, &mut *c_mut3],
            cpg_sc0, cpg_sc1, cpg_sc2, cpg_sc3, turn0, turn1, turn2, turn3,
            &e1_v, &e2_v, &n0_v, hinge_comp,
            &mut s.ro.hg_abc, &mut s.ro.hg_nax_v, &mut s.ro.hg_nay_v, &mut s.ro.hg_naz_v,
            &mut s.ro.hg_target_v, &mut s.ro.hg_comp_v, &mut s.ro.hg_jw_v, &mut s.ro.hg_flip_v,
        )
        .min(MAX_PAIR_HINGES);

        let hv = F64x4::splat(h);
        let inv_mt_v = F64x4::new(inv_mts[0], inv_mts[1], inv_mts[2], inv_mts[3]);
        let flow_vx = F64x4::new(flow0[0], flow1[0], flow2[0], flow3[0]);
        let flow_vy = F64x4::new(flow0[1], flow1[1], flow2[1], flow3[1]);
        let flow_vz = F64x4::new(flow0[2], flow1[2], flow2[2], flow3[2]);
        let rho_v = F64x4::new(rho0, rho1, rho2, rho3);
        let rho_tri_v = rho_v.vadd(rho_v).vadd(rho_v).vmul(third);
        let half_rho_v = half.vmul(rho_v);

        let ground_zs = [env0.ground_z_m, env1.ground_z_m, env2.ground_z_m, env3.ground_z_m];
        let (const_buoys, bx_v, by_v, bz_v) = Self::init_general_web_quad_nodes_x4(
            n,
            h,
            [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
            [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
            [&*pos0, &*pos1, &*pos2, &*pos3],
            [&*vel0, &*vel1, &*vel2, &*vel3],
            [&*rad0, &*rad1, &*rad2, &*rad3],
            [cpg_sc0, cpg_sc1, cpg_sc2, cpg_sc3],
            [rho0, rho1, rho2, rho3],
            [env0.gravity_ms2, env1.gravity_ms2, env2.gravity_ms2, env3.gravity_ms2],
            ground_zs,
            s,
        );

        let n_s = c_mut0.geom.n_struts.min(INLINE_STRUTS);
        if n_s > 0 {
            Self::pack_struts_quad_x4(
                n,
                n_s,
                strut_comp,
                [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                &s.ro.t_len,
                &mut s.ro.strut_jw_v,
                &mut s.ro.strut_target_v,
                &mut s.ro.strut_comp_v,
            );
        }

        let init_ge = [*ge0, *ge1, *ge2, *ge3];
        let init_sc = [*sc0, *sc1, *sc2, *sc3];
        let init_nf = [*nf0, *nf1, *nf2, *nf3];
        let sea_v = F64x4::new(env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m);
        let sea_fin_v = sea_v.vis_finite();
        let mu_v = F64x4::new(
            env0.ground_mu.max(0.0),
            env1.ground_mu.max(0.0),
            env2.ground_mu.max(0.0),
            env3.ground_mu.max(0.0),
        );
        let mu_pos_v = mu_v.vgt(zero);
        let has_friction = env0.ground_mu > 0.0 || env1.ground_mu > 0.0 || env2.ground_mu > 0.0 || env3.ground_mu > 0.0;
        let grav_v = F64x4::new(env0.gravity_ms2, env1.gravity_ms2, env2.gravity_ms2, env3.gravity_ms2);
        let has_grav_mask = grav_v.vis_finite().vand(grav_v.vgt(zero));

        let tol12 = F64x4::splat(1e-12);
        let half_inv_hv = F64x4::splat(0.5 * inv_h);

        let mut pz_nonfin = zero;
        let mut any_pen = zero;
        for i in 0..n {
            let pzi = s.pos.pz[i];
            let zf = s.z_floor_v[i];
            pz_nonfin = pz_nonfin.vor(pzi.vnonfin_sign());
            any_pen = any_pen.vor(zf.vnonfin_sign().vandnot(pzi.vlt(zf)));
        }
        let m_pen = pz_nonfin.vandnot(any_pen).movemask();
        if m_pen != 0 {
            let _ = Self::exact_rigid_floor_lift_x4_cold(n, m_pen, &mut s.pos.pz, &s.z_floor_v);
        }

        let mut last_normals = [0.0f64; 4];
        let mut fallback_mask = 0i32;

        {
            let hot0 = c_mut0.hot_nodes_slice();
            let cold0 = c_mut0.cold_nodes_slice();
            let hh0 = c_mut0.hot_hinges_slice();
            let webs0_all = c_mut0.webs_slice();
            let webs0 = &webs0_all[..webs0_all.len().min(INLINE_WEBS)];
            let hot1 = c_mut1.hot_nodes_slice();
            let cold1 = c_mut1.cold_nodes_slice();
            let hh1 = c_mut1.hot_hinges_slice();
            let hot2 = c_mut2.hot_nodes_slice();
            let cold2 = c_mut2.cold_nodes_slice();
            let hh2 = c_mut2.hot_hinges_slice();
            let hot3 = c_mut3.hot_nodes_slice();
            let cold3 = c_mut3.cold_nodes_slice();
            let hh3 = c_mut3.hot_hinges_slice();
            let hots = [hot0, hot1, hot2, hot3];
            let colds = [cold0, cold1, cold2, cold3];
            let hhs = [hh0, hh1, hh2, hh3];
            let parent_arr = &c_mut0.geom.parent_inline;

            for _sub in 0..N_SUB {
                let mut ok_all = zero.vge(zero);
                if use_air {
                    let mut bad_air = zero;
                    for i in 0..n {
                        let pz_i = s.pos.pz[i];
                        let r_i = s.r_cur_v[i];
                        ok_all = ok_all.vand(r_i.vis_finite()).vand(r_i.vgt(tol12)).vand(pz_i.vis_finite());
                        bad_air = bad_air.vor(
                            sea_fin_v.vand(sea_v.vsub(pz_i).vgt(r_i.vneg()).vor(pz_i.vsub(r_i).vle(sea_v))),
                        );
                    }
                    fallback_mask |= ((!ok_all.movemask()) | bad_air.movemask()) & 15;
                } else {
                    for i in 0..n {
                        let pz_i = s.pos.pz[i];
                        let r_i = s.r_cur_v[i];
                        ok_all = ok_all
                            .vand(r_i.vis_finite())
                            .vand(r_i.vgt(tol12))
                            .vand(pz_i.vis_finite())
                            .vand(sea_fin_v)
                            .vand(pz_i.vadd(r_i).vlt(sea_v));
                    }
                    fallback_mask |= (!ok_all.movemask()) & 15;
                }
                if (fallback_mask & 15) == 15 {
                    break;
                }
                last_normals = [0.0; 4];
                for i in 0..n {
                    s.old_px[i] = s.pos.px[i];
                    s.old_py[i] = s.pos.py[i];
                    s.old_pz[i] = s.pos.pz[i];
                }

                if s.prof_enabled {
                    s.prof_start();
                }
                Self::resolve_substep_tangents_x4(
                    n, parent_arr, &s.pos.px, &s.pos.py, &s.pos.pz, hots, colds, body_rots, &mut s.ro.tx_v, &mut s.ro.ty_v, &mut s.ro.tz_v,
                );
                if s.prof_enabled {
                    s.prof_lap(0);
                }

                let n_wg_v = Self::eval_general_web_mass_inv_w_x4(n, webs0, rho_tri_v, s);
                if s.prof_enabled {
                    s.prof_lap(1);
                }
                Self::eval_general_web_aero_forces_x4(
                    n_wg_v, flow_vx, flow_vy, flow_vz, rho_tri_v, half_inv_hv, s,
                );
                if s.prof_enabled {
                    s.prof_lap(2);
                }

            Self::predict_general_rft_x4(
                n,
                hv,
                flow_vx,
                flow_vy,
                flow_vz,
                half_rho_v,
                has_grav_mask,
                s,
            );
            if s.prof_enabled {
                s.prof_lap(3);
            }

            let plane_n_v = if use_planar_motor {
                Self::project_planar_body_momentum_neutral_x4(
                    &mut s.pos.px, &mut s.pos.py, &mut s.pos.pz, &s.mi_v, n, inv_mt_v, &e1_v, &e2_v, &n0_v, &body_rots, &hots, &inv_mts,
                )
            } else {
                [zero, zero, one]
            };
            let neg_plane_n = if (HINGE_MODE == 0 || HINGE_MODE == 2) && use_planar_motor {
                let npn = [plane_n_v[0].vneg(), plane_n_v[1].vneg(), plane_n_v[2].vneg()];
                for h_i in 0..n_h {
                    if HINGE_MODE == 0 || s.ro.hg_abc[h_i][3] == 0 {
                        let na = [s.ro.hg_nax_v[h_i], s.ro.hg_nay_v[h_i], s.ro.hg_naz_v[h_i]];
                        s.ro.hg_flip_v[h_i] = dot3_x4(na, plane_n_v).vlt(zero);
                    }
                }
                npn
            } else {
                [zero; 3]
            };

            Self::run_general_sgs4_x4::<HINGE_MODE>(
                n,
                c_mut0,
                &hhs,
                &body_rots,
                hinge_comp,
                len_comp,
                use_planar_motor,
                &plane_n_v,
                &neg_plane_n,
                s,
            );

            let envs_sea = [env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m];
            if s.prof_enabled {
                s.prof_start();
            }
            Self::finish_general_substep_floor_and_vel_x4(
                n,
                inv_h,
                has_friction,
                mu_v,
                mu_pos_v,
                &hots,
                &inv_mts,
                &envs_sea,
                &mut last_normals,
                [&mut *ge0, &mut *ge1, &mut *ge2, &mut *ge3],
                [&mut *sc0, &mut *sc1, &mut *sc2, &mut *sc3],
                [&mut *nf0, &mut *nf1, &mut *nf2, &mut *nf3],
                s,
            );
            if s.prof_enabled {
                s.prof_lap(4);
            }
        }
        }

        if s.prof_enabled {
            s.prof_start();
        }
        let web_out = Self::finish_general_web_quad_outputs_x4(
            n,
            fallback_mask,
            rest_3d,
            bx_v,
            by_v,
            bz_v,
            inv_mt_v,
            [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
            ground_zs,
            inv_mts,
            [env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m],
            rest_fwds,
            last_normals,
            const_buoys,
            init_ge,
            init_sc,
            init_nf,
            pos0, pos1, pos2, pos3,
            vel0, vel1, vel2, vel3,
            rad0, rad1, rad2, rad3,
            c_mut0, c_mut1, c_mut2, c_mut3,
            cached_rot0, cached_rot1, cached_rot2, cached_rot3,
            lcn0, lcn1, lcn2, lcn3,
            lb0, lb1, lb2, lb3,
            ge0, ge1, ge2, ge3,
            sc0, sc1, sc2, sc3,
            nf0, nf1, nf2, nf3,
            s,
        );
        if s.prof_enabled {
            s.prof_lap(4);
        }
        web_out
    }

    #[cfg(test)]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn step_3d_pelagic_quad_impl_avx2<
        const ECAP: usize,
        const WCAP: usize,
        const NCAP: usize,
        const HAS_WEBS: bool,
        const HINGE_MODE: u8,
    >(
        m0: &mut Self,
        m1: &mut Self,
        m2: &mut Self,
        m3: &mut Self,
        n: usize,
        cpg_sc0: &[f64; 8],
        cpg_sc1: &[f64; 8],
        cpg_sc2: &[f64; 8],
        cpg_sc3: &[f64; 8],
        turn0: f64,
        turn1: f64,
        turn2: f64,
        turn3: f64,
        env0: &StepEnv,
        env1: &StepEnv,
        env2: &StepEnv,
        env3: &StepEnv,
        use_air: bool,
    ) -> [([f64; 3], Option<f64>, f64, f64, f64); 4] {
        let mut scratch = alloc_zeroed_pelagic_scratch();
        Self::step_3d_pelagic_quad_impl_avx2_checked::<ECAP, WCAP, NCAP, HAS_WEBS, HINGE_MODE>(
            m0, m1, m2, m3, n, cpg_sc0, cpg_sc1, cpg_sc2, cpg_sc3, turn0, turn1, turn2, turn3,
            env0, env1, env2, env3, use_air, false, &mut scratch,
        )
        .0
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn test_trigger_sysv64_unwind_panic() -> ! {
        let mut scratch = QuadAvx2Scratch::new_boxed();
        let mut ns_pair = (F64x4::splat(0.0), F64x4::splat(0.0));
        Self::step_legged_sweeps_x8_const::<5, 4, 2, 4, false>(
            0,
            0,
            1,
            false,
            false,
            false,
            1.0 / 32.0,
            &mut scratch.legged_pair,
            &mut ns_pair,
        );
        unreachable!("duplicate anchor assertion must panic")
    }
}
