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

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn extract_so3_fallback_cold_x4(
    cov_v: &[[F64x4; 3]; 3],
    raw_cy_v: F64x4,
    raw_sy_v: F64x4,
    early_mask: i32,
    r_mats_v: Option<&[[F64x4; 3]; 3]>,
) -> [Mat3; 4] {
    let a_m = extract_mat_lanes_x4(cov_v);
    let cy_a = raw_cy_v.to_array();
    let sy_a = raw_sy_v.to_array();
    if let Some(rm) = r_mats_v {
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
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn extract_so3_rotation_x4(
    cov_v: &[[F64x4; 3]; 3],
    raw_cy_v: F64x4,
    raw_sy_v: F64x4,
) -> [Mat3; 4] {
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
        return extract_so3_fallback_cold_x4(cov_v, raw_cy_v, raw_sy_v, 0, None);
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
            return extract_mat_lanes_x4(&r_init);
        }
        return extract_so3_fallback_cold_x4(cov_v, raw_cy_v, raw_sy_v, early0, Some(&r_init));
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
                return extract_mat_lanes_x4(&r);
            }
            return extract_so3_fallback_cold_x4(cov_v, raw_cy_v, raw_sy_v, early, Some(&r));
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
    extract_mat_lanes_x4(&r)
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

struct QuadPosAcc<'a> {
    px: &'a mut [F64x4; INLINE_NODES],
    py: &'a mut [F64x4; INLINE_NODES],
    pz: &'a mut [F64x4; INLINE_NODES],
    acc_x: &'a mut [F64x4; INLINE_NODES],
    acc_y: &'a mut [F64x4; INLINE_NODES],
    acc_z: &'a mut [F64x4; INLINE_NODES],
}

impl QuadPosAcc<'_> {
    #[inline(always)]
    fn clear_acc(&mut self, zero: F64x4) {
        *self.acc_x = [zero; INLINE_NODES];
        *self.acc_y = [zero; INLINE_NODES];
        *self.acc_z = [zero; INLINE_NODES];
    }
}

struct PelagicSolveCtx<'a> {
    n: usize,
    hinge_comp: f64,
    len_comp_v: F64x4,
    use_planar_motor: bool,
    plane_n_v: [F64x4; 3],
    neg_plane_n: [F64x4; 3],
    parent_arr: &'a [u8; INLINE_NODES],
    strut_uv: &'a [[u8; 2]; INLINE_STRUTS],
    hhs: [&'a [HotHinge]; 4],
    body_rots: [&'a Mat3; 4],
    edge_jw_v: &'a [F64x4; INLINE_NODES],
    t_len: &'a [F64x4; INLINE_NODES],
    inv_a_v: &'a [F64x4; INLINE_NODES],
    d_inv_v: &'a [F64x4; INLINE_NODES],
    tx_v: &'a [F64x4; INLINE_NODES],
    ty_v: &'a [F64x4; INLINE_NODES],
    tz_v: &'a [F64x4; INLINE_NODES],
    hg_abc: &'a [[u8; 4]; MAX_PAIR_HINGES],
    hg_flip_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_comp_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_target_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_nax_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_nay_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_naz_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_jw_v: &'a [F64x4; MAX_PAIR_HINGES],
    strut_jw_v: &'a [F64x4; INLINE_STRUTS],
    strut_target_v: &'a [F64x4; INLINE_STRUTS],
    strut_comp_v: &'a [F64x4; INLINE_STRUTS],
}

struct GeneralSolveCtx<'a> {
    hinge_comp: f64,
    len_comp_v: F64x4,
    use_planar_motor: bool,
    plane_n_v: [F64x4; 3],
    neg_plane_n: [F64x4; 3],
    parent_arr: &'a [u8; INLINE_NODES],
    strut_uv: &'a [[u8; 2]; INLINE_STRUTS],
    hhs: [&'a [HotHinge]; 4],
    body_rots: [&'a Mat3; 4],
    edge_jw_v: &'a [F64x4; INLINE_NODES],
    t_len: &'a [F64x4; INLINE_NODES],
    has_web_v: &'a [F64x4; INLINE_NODES],
    has_web_bits: &'a [u8; INLINE_NODES],
    wi00: &'a [F64x4; INLINE_NODES],
    wi01: &'a [F64x4; INLINE_NODES],
    wi02: &'a [F64x4; INLINE_NODES],
    wi11: &'a [F64x4; INLINE_NODES],
    wi12: &'a [F64x4; INLINE_NODES],
    wi22: &'a [F64x4; INLINE_NODES],
    inv_a_v: &'a [F64x4; INLINE_NODES],
    d_inv_v: &'a [F64x4; INLINE_NODES],
    tx_v: &'a [F64x4; INLINE_NODES],
    ty_v: &'a [F64x4; INLINE_NODES],
    tz_v: &'a [F64x4; INLINE_NODES],
    hg_abc: &'a [[u8; 4]; MAX_PAIR_HINGES],
    hg_flip_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_comp_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_target_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_nax_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_nay_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_naz_v: &'a [F64x4; MAX_PAIR_HINGES],
    hg_jw_v: &'a [F64x4; MAX_PAIR_HINGES],
    strut_jw_v: &'a [F64x4; INLINE_STRUTS],
    strut_target_v: &'a [F64x4; INLINE_STRUTS],
    strut_comp_v: &'a [F64x4; INLINE_STRUTS],
}

struct LeggedVelState<'a> {
    vx: &'a mut [F64x4; INLINE_NODES],
    vy: &'a mut [F64x4; INLINE_NODES],
    vz: &'a mut [F64x4; INLINE_NODES],
}

struct LeggedSweepCtx<'a> {
    n: usize,
    a_anc: usize,
    b_anc: usize,
    c_anc: usize,
    n_edges: usize,
    m_non_anc: usize,
    any_mu: bool,
    h_v: F64x4,
    mu_v: F64x4,
    mu_pos_mask: F64x4,
    g1i: [F64x4; 3],
    g2i: [F64x4; 3],
    g3i: [F64x4; 3],
    edge_child: &'a [u8; INLINE_NODES],
    edge_parent: &'a [u8; INLINE_NODES],
    edge_dir_x: &'a [F64x4; INLINE_NODES],
    edge_dir_y: &'a [F64x4; INLINE_NODES],
    edge_dir_z: &'a [F64x4; INLINE_NODES],
    edge_c: &'a [F64x4; INLINE_NODES],
    edge_sref: &'a [F64x4; INLINE_NODES],
    edge_neg_inv_den: &'a [F64x4; INLINE_NODES],
    anc_ia: &'a [u8; 3],
    anc_ib: &'a [u8; 3],
    anc_dir_x: &'a [F64x4; 3],
    anc_dir_y: &'a [F64x4; 3],
    anc_dir_z: &'a [F64x4; 3],
    anc_c: &'a [F64x4; 3],
    anc_sref: &'a [F64x4; 3],
    anc_neg_inv_den: &'a [F64x4; 3],
    na_node: &'a [u8; MAX_NON_ANC],
    na_dl_x: &'a [F64x4; MAX_NON_ANC],
    na_dl_y: &'a [F64x4; MAX_NON_ANC],
    na_dl_z: &'a [F64x4; MAX_NON_ANC],
    na_vxd_x: &'a [F64x4; MAX_NON_ANC],
    na_vxd_y: &'a [F64x4; MAX_NON_ANC],
    na_vxd_z: &'a [F64x4; MAX_NON_ANC],
    na_dxu_x: &'a [F64x4; MAX_NON_ANC],
    na_dxu_y: &'a [F64x4; MAX_NON_ANC],
    na_dxu_z: &'a [F64x4; MAX_NON_ANC],
    na_c0: &'a [F64x4; MAX_NON_ANC],
    na_c1: &'a [F64x4; MAX_NON_ANC],
    na_c2: &'a [F64x4; MAX_NON_ANC],
    na_sref0: &'a [F64x4; MAX_NON_ANC],
    na_sref1: &'a [F64x4; MAX_NON_ANC],
    na_sref2: &'a [F64x4; MAX_NON_ANC],
    na_nid0: &'a [F64x4; MAX_NON_ANC],
    na_nid1: &'a [F64x4; MAX_NON_ANC],
    na_nid2: &'a [F64x4; MAX_NON_ANC],
    im_ih_arr: &'a [F64x4; INLINE_NODES],
    m_arr: &'a [F64x4; INLINE_NODES],
    mh_arr: &'a [F64x4; INLINE_NODES],
    g0: &'a [F64x4; INLINE_NODES],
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
        e1_v: [F64x4; 3],
        e2_v: [F64x4; 3],
        n0_v: [F64x4; 3],
        body_rots: [&Mat3; 4],
        hots: [&[HotNode]; 4],
        inv_mts: [f64; 4],
    ) -> [F64x4; 3] {
        if n < 3 {
            return n0_v;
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
            let q1 = dot3_x4(r, e1_v);
            let q2 = dot3_x4(r, e2_v);
            let z = dot3_x4(r, n0_v);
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
            return n0_v;
        }
        let tr = q11.vadd(q22);
        let det = q11.vmul(q22).vsub(q12.vmul(q12));
        if max_abs_z
            .vgt(tol15)
            .vand(det.vgt(tol12.vmul(tr).vmul(tr)))
            .movemask()
            != 15
        {
            return Self::project_planar_cold_x4(px, py, pz, n, hots, inv_mts, body_rots);
        }
        let inv_det = one.vdiv(det);
        let a1 = q22.vmul(b1).vsub(q12.vmul(b2)).vmul(inv_det);
        let a2 = q11.vmul(b2).vsub(q12.vmul(b1)).vmul(inv_det);
        for i in 0..n {
            let r = [px[i].vsub(cm_x), py[i].vsub(cm_y), pz[i].vsub(cm_z)];
            let q1 = dot3_x4(r, e1_v);
            let q2 = dot3_x4(r, e2_v);
            let z = dot3_x4(r, n0_v);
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

    #[inline]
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
                third.vmul(rho_v).vmul(area).vmul(area.vsqrt()),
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

    #[inline]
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
            let q_dyn = half.vmul(rho_v).vmul(speed2).vmul(area);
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
            let safe_fn2 = F64x4::vselect(cap_trip, f_norm2, one);
            let scale = F64x4::vselect(cap_trip, f_mag_cap.vdiv(safe_fn2.vsqrt()), one);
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
        pa: &mut QuadPosAcc<'_>,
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
        pa: &mut QuadPosAcc<'_>,
    ) {
        if u_idx >= INLINE_NODES || v_idx >= INLINE_NODES || u_idx == v_idx {
            return;
        }
        let lp = [
            [pa.px[u_idx].lane(lane), pa.py[u_idx].lane(lane), pa.pz[u_idx].lane(lane)],
            [pa.px[v_idx].lane(lane), pa.py[v_idx].lane(lane), pa.pz[v_idx].lane(lane)],
        ];
        let lt = [
            [ctx.tx_v[u_idx].lane(lane), ctx.ty_v[u_idx].lane(lane), ctx.tz_v[u_idx].lane(lane)],
            [ctx.tx_v[v_idx].lane(lane), ctx.ty_v[v_idx].lane(lane), ctx.tz_v[v_idx].lane(lane)],
        ];
        let lia = [ctx.inv_a_v[u_idx].lane(lane), ctx.inv_a_v[v_idx].lane(lane)];
        let ldi = [ctx.d_inv_v[u_idx].lane(lane), ctx.d_inv_v[v_idx].lane(lane)];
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
        pa: &mut QuadPosAcc<'_>,
    ) {
        let (u_idx, v_idx, t_len_v, comp_v, jw_v) = if is_strut {
            let s_idx = idx & 7;
            let [su, sv] = ctx.strut_uv[s_idx];
            (
                usize::from(su) & 7,
                usize::from(sv) & 7,
                ctx.strut_target_v[s_idx],
                ctx.strut_comp_v[s_idx],
                if JACOBI { ctx.strut_jw_v[s_idx] } else { F64x4::splat(1.0) },
            )
        } else {
            let i = idx & 7;
            let pi0 = usize::from(ctx.parent_arr[i]) & 7;
            (
                pi0,
                i,
                ctx.t_len[i],
                ctx.len_comp_v,
                if JACOBI { ctx.edge_jw_v[i] } else { F64x4::splat(1.0) },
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
        pa: &mut QuadPosAcc<'_>,
    ) {
        let (dx_dst, dy_dst, dz_dst) = if JACOBI {
            (&mut *pa.acc_x, &mut *pa.acc_y, &mut *pa.acc_z)
        } else {
            (&mut *pa.px, &mut *pa.py, &mut *pa.pz)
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
        pa: &mut QuadPosAcc<'_>,
    ) {
        let n = ctx.n;
        let (a, b, c) = (usize::from(hg.a), usize::from(hg.b), usize::from(hg.c));
        let res = if a != b && b != c && a != c {
            let lp = [
                [pa.px[a].lane(lane), pa.py[a].lane(lane), pa.pz[a].lane(lane)],
                [pa.px[b].lane(lane), pa.py[b].lane(lane), pa.pz[b].lane(lane)],
                [pa.px[c].lane(lane), pa.py[c].lane(lane), pa.pz[c].lane(lane)],
            ];
            let lt = [
                [ctx.tx_v[a].lane(lane), ctx.ty_v[a].lane(lane), ctx.tz_v[a].lane(lane)],
                [ctx.tx_v[b].lane(lane), ctx.ty_v[b].lane(lane), ctx.tz_v[b].lane(lane)],
                [ctx.tx_v[c].lane(lane), ctx.ty_v[c].lane(lane), ctx.tz_v[c].lane(lane)],
            ];
            let lia = [ctx.inv_a_v[a].lane(lane), ctx.inv_a_v[b].lane(lane), ctx.inv_a_v[c].lane(lane)];
            let ldi = [ctx.d_inv_v[a].lane(lane), ctx.d_inv_v[b].lane(lane), ctx.d_inv_v[c].lane(lane)];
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
                tang_s[k] = [ctx.tx_v[k].lane(lane), ctx.ty_v[k].lane(lane), ctx.tz_v[k].lane(lane)];
                lia_s[k] = ctx.inv_a_v[k].lane(lane);
                ldi_s[k] = ctx.d_inv_v[k].lane(lane);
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
        idx_h: usize,
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut QuadPosAcc<'_>,
    ) {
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
        pa: &mut QuadPosAcc<'_>,
    ) {
        let [ab_a, ab_b, ab_c, _] = ctx.hg_abc[idx_h & 15];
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
        let (iaa, dia) = (ctx.inv_a_v[a], ctx.d_inv_v[a]);
        let (iab, dib) = (ctx.inv_a_v[b], ctx.d_inv_v[b]);
        let (iac, dic) = (ctx.inv_a_v[c], ctx.d_inv_v[c]);
        let (ta, tb, tc) = (
            [ctx.tx_v[a], ctx.ty_v[a], ctx.tz_v[a]],
            [ctx.tx_v[b], ctx.ty_v[b], ctx.tz_v[b]],
            [ctx.tx_v[c], ctx.ty_v[c], ctx.tz_v[c]],
        );
        let ca = cross3_x4(w, u);
        let cc = cross3_x4(w, v);
        let g_a_t = [
            ca[0].vneg().vmul(inv_u2),
            ca[1].vneg().vmul(inv_u2),
            ca[2].vneg().vmul(inv_u2),
        ];
        let g_c_t = [cc[0].vmul(inv_v2), cc[1].vmul(inv_v2), cc[2].vmul(inv_v2)];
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
        let kb_t = dib.vmul(dot3_x4(tb, g_b_t));
        let wb_t = [
            iab.vmul(g_b_t[0]).vadd(kb_t.vmul(tb[0])),
            iab.vmul(g_b_t[1]).vadd(kb_t.vmul(tb[1])),
            iab.vmul(g_b_t[2]).vadd(kb_t.vmul(tb[2])),
        ];
        let kc_t = dic.vmul(dot3_x4(tc, g_c_t));
        let wc_t = [
            iac.vmul(g_c_t[0]).vadd(kc_t.vmul(tc[0])),
            iac.vmul(g_c_t[1]).vadd(kc_t.vmul(tc[1])),
            iac.vmul(g_c_t[2]).vadd(kc_t.vmul(tc[2])),
        ];
        let comp_v = ctx.hg_comp_v[idx_h & 15];
        let target_v = ctx.hg_target_v[idx_h & 15];
        let jw_v = ctx.hg_jw_v[idx_h & 15];
        let na_v = [ctx.hg_nax_v[idx_h & 15], ctx.hg_nay_v[idx_h & 15], ctx.hg_naz_v[idx_h & 15]];
        let denom_t_mass = dot3_x4(g_a_t, wa_t)
            .vadd(dot3_x4(g_b_t, wb_t))
            .vadd(dot3_x4(g_c_t, wc_t))
            .vadd(w2.vmul(comp_v));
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
        let comp_arr = comp_v.to_array();
        let target_arr = target_v.to_array();
        let theta_arr = theta.to_array();
        let bhn_arr = bh_dot_n.to_array();
        let wl_arr = w_len.to_array();
        let idm_arr = inv_dm.to_array();
        for lane in 0..4 {
            let is_oop = (oop_mask & (1 << lane)) != 0;
            let (lambda_t, wa, wb, wc) = if is_oop {
                let Some(res) = Self::hinge_oop_delta_cold(
                    [u[0].lane(lane), u[1].lane(lane), u[2].lane(lane)],
                    [v[0].lane(lane), v[1].lane(lane), v[2].lane(lane)],
                    inv_u2.lane(lane),
                    inv_v2.lane(lane),
                    [w[0].lane(lane), w[1].lane(lane), w[2].lane(lane)],
                    inv_w.lane(lane),
                    theta_arr[lane],
                    [na_v[0].lane(lane), na_v[1].lane(lane), na_v[2].lane(lane)],
                    target_arr[lane],
                    comp_arr[lane],
                    iaa.lane(lane),
                    dia.lane(lane),
                    iab.lane(lane),
                    dib.lane(lane),
                    iac.lane(lane),
                    dic.lane(lane),
                    [ta[0].lane(lane), ta[1].lane(lane), ta[2].lane(lane)],
                    [tb[0].lane(lane), tb[1].lane(lane), tb[2].lane(lane)],
                    [tc[0].lane(lane), tc[1].lane(lane), tc[2].lane(lane)],
                ) else {
                    continue;
                };
                res
            } else {
                let err = theta_arr[lane] - target_arr[lane] * bhn_arr[lane];
                let raw_lt = (-err * wl_arr[lane]) * idm_arr[lane];
                let wa = [wa_t[0].lane(lane), wa_t[1].lane(lane), wa_t[2].lane(lane)];
                let wb = [wb_t[0].lane(lane), wb_t[1].lane(lane), wb_t[2].lane(lane)];
                let wc = [wc_t[0].lane(lane), wc_t[1].lane(lane), wc_t[2].lane(lane)];
                let lambda_t = if err.abs() <= 0.20 {
                    raw_lt
                } else {
                    capped_hinge_step_cold(raw_lt, wa, wb, wc)
                };
                (lambda_t, wa, wb, wc)
            };
            let s = if JACOBI { jw_arr[lane] * lambda_t } else { lambda_t };
            Self::commit_hinge_lane_scalar_x4::<JACOBI>(lane, a, b, c, s, wa, wb, wc, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn solve_pelagic_edges_x4<const JACOBI: bool>(
        edge_idxs: &[u8],
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut QuadPosAcc<'_>,
    ) {
        let one = F64x4::splat(1.0);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        let len_comp_v = ctx.len_comp_v;
        for &raw_i in edge_idxs {
            let i = usize::from(raw_i) & 7;
            let pi0 = usize::from(ctx.parent_arr[i]) & 7;
            let dx = pa.px[i].vsub(pa.px[pi0]);
            let dy = pa.py[i].vsub(pa.py[pi0]);
            let dz = pa.pz[i].vsub(pa.pz[pi0]);
            let l2 = dot3_x4([dx, dy, dz], [dx, dy, dz]);
            let ejw_v = if JACOBI { ctx.edge_jw_v[i] } else { one };
            if l2.vge(tol30).movemask() == 15 {
                let l = l2.vsqrt();
                let (tix, tiy, tiz) = (ctx.tx_v[i], ctx.ty_v[i], ctx.tz_v[i]);
                let (iai, dii) = (ctx.inv_a_v[i], ctx.d_inv_v[i]);
                let ki = dii.vmul(dot3_x4([tix, tiy, tiz], [dx, dy, dz]));
                let wi_dx = [
                    iai.vmul(dx).vadd(ki.vmul(tix)),
                    iai.vmul(dy).vadd(ki.vmul(tiy)),
                    iai.vmul(dz).vadd(ki.vmul(tiz)),
                ];

                let (tpx, tpy, tpz) = (ctx.tx_v[pi0], ctx.ty_v[pi0], ctx.tz_v[pi0]);
                let (iap, dip) = (ctx.inv_a_v[pi0], ctx.d_inv_v[pi0]);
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
                    let lam = l.vmul(l.vsub(ctx.t_len[i])).vmul(inv_d);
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
    fn solve_pelagic_hinges_x4<const HINGE_MODE: u8, const JACOBI: bool>(
        hinge_idxs: &[u8],
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut QuadPosAcc<'_>,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let two = F64x4::splat(2.0);
        let half = F64x4::splat(0.5);
        let pi = F64x4::splat(std::f64::consts::PI);
        let half_pi = F64x4::splat(std::f64::consts::FRAC_PI_2);
        let tau = F64x4::splat(std::f64::consts::TAU);
        let neg_pi = F64x4::splat(-std::f64::consts::PI);
        let tol48 = F64x4::splat(1e-48);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        let tol12 = F64x4::splat(1e-12);
        let tol08 = F64x4::splat(1e-8);
        let tol02 = F64x4::splat(0.02);
        let tol20 = F64x4::splat(0.20);
        let plane_n_v = ctx.plane_n_v;
        let neg_plane_n = ctx.neg_plane_n;

        for &raw_idx_h in hinge_idxs {
            let idx_h = usize::from(raw_idx_h) & 15;
            let [ab_a, ab_b, ab_c, ab_u3d] = ctx.hg_abc[idx_h];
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
            let uv_ok = u2.vge(tol24).vand(v2.vge(tol24)).vand(u2v2.vge(tol48));
            if uv_ok.movemask() != 15 {
                Self::run_pelagic_hinge_scalar_cold_x4::<JACOBI>(15, idx_h, ctx, pa);
                continue;
            }
            let ((iaa, dia), (iab, dib), (iac, dic), ta, tb, tc) = (
                (ctx.inv_a_v[a0], ctx.d_inv_v[a0]),
                (ctx.inv_a_v[b0], ctx.d_inv_v[b0]),
                (ctx.inv_a_v[c0], ctx.d_inv_v[c0]),
                [ctx.tx_v[a0], ctx.ty_v[a0], ctx.tz_v[a0]],
                [ctx.tx_v[b0], ctx.ty_v[b0], ctx.tz_v[b0]],
                [ctx.tx_v[c0], ctx.ty_v[c0], ctx.tz_v[c0]],
            );
            let comp = ctx.hg_comp_v[idx_h];
            let target_v = ctx.hg_target_v[idx_h];
            let jw_v = ctx.hg_jw_v[idx_h];
            let use_planar = HINGE_MODE == 0 || (HINGE_MODE == 2 && !is_unsigned_3d);
            let (wa_t, wb_t, wc_t, raw_lt, err) = if use_planar {
                let flip = ctx.hg_flip_v[idx_h];
                let n_act = [
                    F64x4::vselect(flip, neg_plane_n[0], plane_n_v[0]),
                    F64x4::vselect(flip, neg_plane_n[1], plane_n_v[1]),
                    F64x4::vselect(flip, neg_plane_n[2], plane_n_v[2]),
                ];
                let u_n = dot3_x4(u, n_act);
                let v_n = dot3_x4(v, n_act);
                let u_p = [
                    u[0].vsub(u_n.vmul(n_act[0])),
                    u[1].vsub(u_n.vmul(n_act[1])),
                    u[2].vsub(u_n.vmul(n_act[2])),
                ];
                let v_p = [
                    v[0].vsub(v_n.vmul(n_act[0])),
                    v[1].vsub(v_n.vmul(n_act[1])),
                    v[2].vsub(v_n.vmul(n_act[2])),
                ];
                let u_p2 = dot3_x4(u_p, u_p);
                let v_p2 = dot3_x4(v_p, v_p);
                let w = cross3_x4(v, u);
                let s = dot3_x4(n_act, w);
                let c = dot3_x4(u_p, v_p).vneg();
                let as_ = s.vabs();
                let ac_ = c.vabs();
                let as_le_ac = as_.vle(ac_);
                let m = F64x4::vselect(as_le_ac, ac_, as_);
                let min_sc = F64x4::vselect(as_le_ac, as_, ac_);
                let geom_ok = u_p2
                    .vge(tol12.vmul(u2))
                    .vand(v_p2.vge(tol12.vmul(v2)))
                    .vand(u_p2.vge(tol24))
                    .vand(v_p2.vge(tol24))
                    .vand(m.vge(tol30));
                if geom_ok.movemask() != 15 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<JACOBI>(15, idx_h, ctx, pa);
                    continue;
                }
                let up_vp = u_p2.vmul(v_p2);
                let inv_all = one.vdiv(up_vp.vmul(m));
                let inv_m = up_vp.vmul(inv_all);
                let inv_uv = m.vmul(inv_all);
                let inv_up2 = v_p2.vmul(inv_uv);
                let inv_vp2 = u_p2.vmul(inv_uv);

                let t_arg = min_sc.vmul(inv_m).vclamp01();
                let at = fast_atan_01_x4(t_arg);
                let alpha = F64x4::vselect(as_le_ac, at, half_pi.vsub(at));
                let beta = F64x4::vselect(c.vlt(zero), pi.vsub(alpha), alpha);
                let phi = F64x4::vselect(s.vlt(zero), beta.vneg(), beta);
                let err0 = phi.vsub(target_v);
                let err = F64x4::vselect(
                    err0.vgt(pi),
                    err0.vsub(tau),
                    F64x4::vselect(err0.vlt(neg_pi), err0.vadd(tau), err0),
                );
                let nu = cross3_x4(n_act, u);
                let nv = cross3_x4(n_act, v);
                let g_a = [
                    nu[0].vneg().vmul(inv_up2),
                    nu[1].vneg().vmul(inv_up2),
                    nu[2].vneg().vmul(inv_up2),
                ];
                let g_c = [
                    nv[0].vmul(inv_vp2),
                    nv[1].vmul(inv_vp2),
                    nv[2].vmul(inv_vp2),
                ];
                let g_b = [
                    g_a[0].vadd(g_c[0]).vneg(),
                    g_a[1].vadd(g_c[1]).vneg(),
                    g_a[2].vadd(g_c[2]).vneg(),
                ];
                let ka_w = dia.vmul(dot3_x4(ta, g_a));
                let wa = [
                    iaa.vmul(g_a[0]).vadd(ka_w.vmul(ta[0])),
                    iaa.vmul(g_a[1]).vadd(ka_w.vmul(ta[1])),
                    iaa.vmul(g_a[2]).vadd(ka_w.vmul(ta[2])),
                ];
                let kb_w = dib.vmul(dot3_x4(tb, g_b));
                let wb = [
                    iab.vmul(g_b[0]).vadd(kb_w.vmul(tb[0])),
                    iab.vmul(g_b[1]).vadd(kb_w.vmul(tb[1])),
                    iab.vmul(g_b[2]).vadd(kb_w.vmul(tb[2])),
                ];
                let kc_w = dic.vmul(dot3_x4(tc, g_c));
                let wc = [
                    iac.vmul(g_c[0]).vadd(kc_w.vmul(tc[0])),
                    iac.vmul(g_c[1]).vadd(kc_w.vmul(tc[1])),
                    iac.vmul(g_c[2]).vadd(kc_w.vmul(tc[2])),
                ];
                let denom = dot3_x4(g_a, wa)
                    .vadd(dot3_x4(g_b, wb))
                    .vadd(dot3_x4(g_c, wc))
                    .vadd(comp);
                if denom.vgt(tol24).vand(denom.vis_finite()).movemask() != 15 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<JACOBI>(15, idx_h, ctx, pa);
                    continue;
                }
                let inv_dm = one.vdiv(denom);
                let raw_lt = err.vneg().vmul(inv_dm);
                (wa, wb, wc, raw_lt, err)
            } else {
                let uv_dot = dot3_x4(u, v).vneg();
                let w = cross3_x4(v, u);
                let w2 = dot3_x4(w, w);
                let non_col = w2.vgt(tol08.vmul(u2v2));
                if non_col.movemask() != 15 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<JACOBI>(15, idx_h, ctx, pa);
                    continue;
                }
                let inv_u2v2 = one.vdiv(u2v2);
                let w_len = w2.vsqrt();
                let lu_lv = u2v2.vsqrt();
                let inv_u2 = v2.vmul(inv_u2v2);
                let inv_v2 = u2.vmul(inv_u2v2);
                let ca = cross3_x4(w, u);
                let cc = cross3_x4(w, v);
                let g_a_t = [
                    ca[0].vneg().vmul(inv_u2),
                    ca[1].vneg().vmul(inv_u2),
                    ca[2].vneg().vmul(inv_u2),
                ];
                let g_c_t = [cc[0].vmul(inv_v2), cc[1].vmul(inv_v2), cc[2].vmul(inv_v2)];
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
                let kb_t = dib.vmul(dot3_x4(tb, g_b_t));
                let wb_t = [
                    iab.vmul(g_b_t[0]).vadd(kb_t.vmul(tb[0])),
                    iab.vmul(g_b_t[1]).vadd(kb_t.vmul(tb[1])),
                    iab.vmul(g_b_t[2]).vadd(kb_t.vmul(tb[2])),
                ];
                let kc_t = dic.vmul(dot3_x4(tc, g_c_t));
                let wc_t = [
                    iac.vmul(g_c_t[0]).vadd(kc_t.vmul(tc[0])),
                    iac.vmul(g_c_t[1]).vadd(kc_t.vmul(tc[1])),
                    iac.vmul(g_c_t[2]).vadd(kc_t.vmul(tc[2])),
                ];
                let denom_t_mass = dot3_x4(g_a_t, wa_t)
                    .vadd(dot3_x4(g_b_t, wb_t))
                    .vadd(dot3_x4(g_c_t, wc_t))
                    .vadd(w2.vmul(comp));
                let d_ok = denom_t_mass
                    .vgt(tol24.vmul(w2))
                    .vand(denom_t_mass.vis_finite())
                    .movemask();
                if d_ok != 15 {
                    Self::run_pelagic_hinge_scalar_cold_x4::<JACOBI>(d_ok, idx_h, ctx, pa);
                    continue;
                }
                let uv_ge0 = uv_dot.vge(zero);
                let denom_ang =
                    F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
                if is_unsigned_3d {
                    let inv_both = one.vdiv(denom_ang.vmul(denom_t_mass));
                    let inv_da = denom_t_mass.vmul(inv_both);
                    let inv_dm = denom_ang.vmul(inv_both);
                    let t_arg = w_len.vmul(inv_da).vclamp01();
                    let theta_p = two.vmul(fast_atan_01_x4(t_arg));
                    let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                    let err = theta.vsub(target_v);
                    let raw_lt = err.vneg().vmul(w_len).vmul(inv_dm);
                    (wa_t, wb_t, wc_t, raw_lt, err)
                } else {
                    let na_v = [ctx.hg_nax_v[idx_h], ctx.hg_nay_v[idx_h], ctx.hg_naz_v[idx_h]];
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
                    let raw_lt_reg = err_reg.vneg().vmul(w_len).vmul(inv_dm);
                    let oop_v = uv_dot
                        .vgt(zero)
                        .vand(w2.vlt(tol02.vmul(u2v2)))
                        .vand(bh_dot_n.vabs().vlt(half));
                    let oop = oop_v.movemask();
                    if oop == 0 {
                        (wa_t, wb_t, wc_t, raw_lt_reg, err_reg)
                    } else if let Some(res) = Self::eval_pelagic_hinge_oop_x4(
                        oop, oop_v, u, v, inv_u2, inv_v2, w, theta, target_v, na_v, inv_w, comp,
                        iaa, dia, iab, dib, iac, dic, ta, tb, tc, wa_t, wb_t, wc_t, raw_lt_reg, err_reg,
                    ) {
                        res
                    } else {
                        Self::eval_pelagic_hinge_oop_mix_entry_cold_x4::<JACOBI>(oop, idx_h, ctx, pa);
                        continue;
                    }
                }
            };

            let need_cap = err.vabs().vgt(tol20);
            let lambda_t = if need_cap.movemask() == 0 {
                raw_lt
            } else {
                cap_hinge_step_x4(raw_lt, wa_t, wb_t, wc_t, need_cap)
            };
            let step_lt = if JACOBI { jw_v.vmul(lambda_t) } else { lambda_t };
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

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn solve_pelagic_struts_x4<const JACOBI: bool>(
        strut_idxs: &[u8],
        ctx: &PelagicSolveCtx<'_>,
        pa: &mut QuadPosAcc<'_>,
    ) {
        let one = F64x4::splat(1.0);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        for &raw_s_idx in strut_idxs {
            let s_idx = usize::from(raw_s_idx) & 7;
            let [su, sv] = ctx.strut_uv[s_idx];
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
            let jw_v = if JACOBI { ctx.strut_jw_v[s_idx] } else { one };
            if ok_l2.movemask() == 15 {
                let l = l2.vsqrt();
                let tv = [ctx.tx_v[vi], ctx.ty_v[vi], ctx.tz_v[vi]];
                let (iav, div) = (ctx.inv_a_v[vi], ctx.d_inv_v[vi]);
                let kv = div.vmul(dot3_x4(tv, dx));
                let wv_dx = [
                    iav.vmul(dx[0]).vadd(kv.vmul(tv[0])),
                    iav.vmul(dx[1]).vadd(kv.vmul(tv[1])),
                    iav.vmul(dx[2]).vadd(kv.vmul(tv[2])),
                ];
                let tu = [ctx.tx_v[ui], ctx.ty_v[ui], ctx.tz_v[ui]];
                let (iau, diu) = (ctx.inv_a_v[ui], ctx.d_inv_v[ui]);
                let ku = diu.vmul(dot3_x4(tu, dx));
                let wu_dx = [
                    iau.vmul(dx[0]).vadd(ku.vmul(tu[0])),
                    iau.vmul(dx[1]).vadd(ku.vmul(tu[1])),
                    iau.vmul(dx[2]).vadd(ku.vmul(tu[2])),
                ];
                let denom_dx = dot3_x4(dx, wv_dx)
                    .vadd(dot3_x4(dx, wu_dx))
                    .vadd(ctx.strut_comp_v[s_idx].vmul(l2));
                if denom_dx.vgt(tol24.vmul(l2)).movemask() == 15 {
                    let inv_d = one.vdiv(denom_dx);
                    let lam = l.vmul(l.vsub(ctx.strut_target_v[s_idx])).vmul(inv_d);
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
        let mut out = [[[0.0f64; 3]; INLINE_NODES]; 4];
        for lane in 0..4 {
            let mut t_acc = [[0.0f64; 3]; INLINE_NODES];
            let mut edge_dir = [[0.0f64; 3]; INLINE_NODES];
            let mut t_deg = [0u8; INLINE_NODES];
            for i in 1..n {
                let p_idx = parent_arr[i];
                if p_idx != 255 {
                    let pi = usize::from(p_idx);
                    let dx = px[i].lane(lane) - px[pi].lane(lane);
                    let dy = py[i].lane(lane) - py[pi].lane(lane);
                    let dz = pz[i].lane(lane) - pz[pi].lane(lane);
                    let len2 = dx * dx + dy * dy + dz * dz;
                    if len2 > 1e-24 {
                        let inv_l = 1.0 / libm::sqrt(len2);
                        let e = [dx * inv_l, dy * inv_l, dz * inv_l];
                        edge_dir[i] = e;
                        t_acc[i][0] += e[0];
                        t_acc[i][1] += e[1];
                        t_acc[i][2] += e[2];
                        t_deg[i] += 1;
                        t_acc[pi][0] += e[0];
                        t_acc[pi][1] += e[1];
                        t_acc[pi][2] += e[2];
                        t_deg[pi] += 1;
                    }
                }
            }
            for i in 0..n {
                out[lane][i] = match t_deg[i] {
                    1 => t_acc[i],
                    0 => mat3_mul_vec(body_rots[lane], colds[lane][i].rest_axis),
                    _ => {
                        let tn2 = dot3(t_acc[i], t_acc[i]);
                        if tn2 > 0.09 {
                            let inv_t = 1.0 / libm::sqrt(tn2);
                            [t_acc[i][0] * inv_t, t_acc[i][1] * inv_t, t_acc[i][2] * inv_t]
                        } else if hots[lane][i].parent != 255 && dot3(edge_dir[i], edge_dir[i]) > 0.5 {
                            edge_dir[i]
                        } else {
                            mat3_mul_vec(body_rots[lane], colds[lane][i].rest_axis)
                        }
                    }
                };
            }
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
            let pi = usize::from(p_idx);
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
        cached_rots: [&mut Option<Mat3>; 4],
        any_hs: [bool; 4],
        ground_zs: [f64; 4],
        inv_mts: [f64; 4],
        rest_fwds: [f64; 4],
        lcns: [&mut f64; 4],
        lbs: [&mut f64; 4],
        last_normals: [f64; 4],
        const_buoys: [f64; 4],
        ges: [&mut u64; 4],
        scs: [&mut u64; 4],
        nfs: [&mut u64; 4],
        init_ge: [u64; 4],
        init_sc: [u64; 4],
        init_nf: [u64; 4],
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
        cached_rots: [&mut Option<Mat3>; 4],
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
                *cached_rots[k] = Some(rot);
                let y = if has_3d_z[k] {
                    let [cf, sf] = c_muts[k].rest_fwd_cs;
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
        let any_hydro0 = c_mut0.any_hydro;
        let any_hydro1 = c_mut1.any_hydro;
        let any_hydro2 = c_mut2.any_hydro;
        let any_hydro3 = c_mut3.any_hydro;
        if c_mut0.fluid_key != fkey0 || any_hydro0 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut0, rad0, n, fkey0, rho0, mu0, h);
        }
        if c_mut1.fluid_key != fkey1 || any_hydro1 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut1, rad1, n, fkey1, rho1, mu1, h);
        }
        if c_mut2.fluid_key != fkey2 || any_hydro2 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut2, rad2, n, fkey2, rho2, mu2, h);
        }
        if c_mut3.fluid_key != fkey3 || any_hydro3 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut3, rad3, n, fkey3, rho3, mu3, h);
        }

        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let rest_3d = HINGE_MODE == 1;
        debug_assert_eq!(rest_3d, c_mut0.has_3d_rest);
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
        let rest_fwds = [c_mut0.rest_fwd, c_mut1.rest_fwd, c_mut2.rest_fwd, c_mut3.rest_fwd];

        // Fused 4-wide AVX2 `update_hinges_cpg` + constraint packing (eliminates 4 scalar passes).
        let mut hg_abc = [[0u8; 4]; MAX_PAIR_HINGES];
        let mut hg_nax_v = [zero; MAX_PAIR_HINGES];
        let mut hg_nay_v = [zero; MAX_PAIR_HINGES];
        let mut hg_naz_v = [zero; MAX_PAIR_HINGES];
        let mut hg_target_v = [zero; MAX_PAIR_HINGES];
        let mut hg_comp_v = [zero; MAX_PAIR_HINGES];
        let mut hg_jw_v = [one; MAX_PAIR_HINGES];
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
            e1_v,
            e2_v,
            n0_v,
            hinge_comp,
            &mut hg_abc,
            &mut hg_nax_v,
            &mut hg_nay_v,
            &mut hg_naz_v,
            &mut hg_target_v,
            &mut hg_comp_v,
            &mut hg_jw_v,
        );

        let hv = F64x4::splat(h);
        let inv_hv = F64x4::splat(inv_h);
        let inv_h2v = F64x4::splat(inv_h2);
        let len_comp_v = F64x4::splat(len_comp);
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

        let mut px = [zero; INLINE_NODES];
        let mut py = [zero; INLINE_NODES];
        let mut pz = [zero; INLINE_NODES];
        let mut old_px = [zero; INLINE_NODES];
        let mut old_py = [zero; INLINE_NODES];
        let mut old_pz = [zero; INLINE_NODES];
        let mut vx = [zero; INLINE_NODES];
        let mut vy = [zero; INLINE_NODES];
        let mut vz = [zero; INLINE_NODES];
        let mut mi_v = [zero; INLINE_NODES];
        let mut t_len = [zero; INLINE_NODES];
        let mut buoy_v = [zero; INLINE_NODES];
        let mut z_floor_v = [zero; INLINE_NODES];
        let mut z_ceil_v = [zero; INLINE_NODES];
        let mut inv_a_v = [zero; INLINE_NODES];
        let mut d_inv_v = [zero; INLINE_NODES];
        let mut inv_dm_v = [zero; ECAP];
        let mut c_par_v = [zero; NCAP];
        let mut c_q_par_v = [zero; NCAP];
        let mut c_perp_v = [zero; NCAP];
        let mut c_q_perp_v = [zero; NCAP];
        let rho_v = F64x4::new(rho0, rho1, rho2, rho3);
        let mut web_area_v = [zero; ECAP];
        let mut web_cpar_v = [zero; ECAP];
        let mut web_cperp_v = [zero; ECAP];
        let mut base_cyl_v = [zero; ECAP];
        let mut base_inv_a_v = [zero; ECAP];
        let mut base_d_inv_v = [zero; ECAP];
        let mut base_inv_dm_v = [zero; ECAP];
        let mut fx_v = [zero; ECAP];
        let mut fy_v = [zero; ECAP];
        let mut fz_v = [zero; ECAP];
        let mut tx_v = [zero; INLINE_NODES];
        let mut ty_v = [zero; INLINE_NODES];
        let mut tz_v = [one; INLINE_NODES];
        let mut edge_jw_v = [one; INLINE_NODES];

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
        let mut r_cur_v = [zero; INLINE_NODES];
        let mut breach_mask = 0i32;

        let mut const_buoy0 = 0.0;
        let mut const_buoy1 = 0.0;
        let mut const_buoy2 = 0.0;
        let mut const_buoy3 = 0.0;
        let (mut bx_v, mut by_v, mut bz_v) = (zero, zero, zero);
        {
            let hot0 = c_mut0.hot_nodes_slice();
            let cold0 = c_mut0.cold_nodes_slice();
            let hot1 = c_mut1.hot_nodes_slice();
            let cold1 = c_mut1.cold_nodes_slice();
            let hot2 = c_mut2.hot_nodes_slice();
            let cold2 = c_mut2.cold_nodes_slice();
            let hot3 = c_mut3.hot_nodes_slice();
            let cold3 = c_mut3.cold_nodes_slice();
            assert!(
                hot0.len() >= n && cold0.len() >= n
                    && hot1.len() >= n && cold1.len() >= n
                    && hot2.len() >= n && cold2.len() >= n
                    && hot3.len() >= n && cold3.len() >= n
            );
            let n_jac_e_init = usize::from(c_mut0.n_jac_e);
            if n_jac_e_init > 0 {
                for &raw_i in &c_mut0.jac_e_inline[..n_jac_e_init] {
                    let i = usize::from(raw_i) & 7;
                    edge_jw_v[i] = F64x4::new(
                        hot0[i].edge_jacobi_w,
                        hot1[i].edge_jacobi_w,
                        hot2[i].edge_jacobi_w,
                        hot3[i].edge_jacobi_w,
                    );
                }
            }
            for i in 0..n {
                let (hn0, cn0) = (&hot0[i], &cold0[i]);
                let (hn1, cn1) = (&hot1[i], &cold1[i]);
                let (hn2, cn2) = (&hot2[i], &cold2[i]);
                let (hn3, cn3) = (&hot3[i], &cold3[i]);
                let (p0, p1, p2, p3) = (pos0[i], pos1[i], pos2[i], pos3[i]);
                let (v0, v1, v2, v3) = (vel0[i], vel1[i], vel2[i], vel3[i]);
                let px_i = F64x4::new(p0[0], p1[0], p2[0], p3[0]);
                let py_i = F64x4::new(p0[1], p1[1], p2[1], p3[1]);
                let pz_i = F64x4::new(p0[2], p1[2], p2[2], p3[2]);
                px[i] = px_i;
                py[i] = py_i;
                pz[i] = pz_i;
                vx[i] = F64x4::new(v0[0], v1[0], v2[0], v3[0]);
                vy[i] = F64x4::new(v0[1], v1[1], v2[1], v3[1]);
                vz[i] = F64x4::new(v0[2], v1[2], v2[2], v3[2]);
                let mi = F64x4::new(hn0.mi, hn1.mi, hn2.mi, hn3.mi);
                mi_v[i] = mi;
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
                t_len[i] = F64x4::new(len0, len1, len2, len3);
                inv_a_v[i] = F64x4::new(hn0.inv_a, hn1.inv_a, hn2.inv_a, hn3.inv_a);
                d_inv_v[i] = F64x4::new(hn0.d_inv, hn1.d_inv, hn2.d_inv, hn3.d_inv);
                if HAS_WEBS {
                    inv_dm_v[i] = F64x4::new(cn0.inv_dm, cn1.inv_dm, cn2.inv_dm, cn3.inv_dm);
                    web_area_v[i] = F64x4::new(cn0.area, cn1.area, cn2.area, cn3.area);
                    web_cpar_v[i] = F64x4::new(cn0.c_par, cn1.c_par, cn2.c_par, cn3.c_par);
                    web_cperp_v[i] = F64x4::new(cn0.c_perp, cn1.c_perp, cn2.c_perp, cn3.c_perp);
                    base_inv_a_v[i] = inv_a_v[i];
                    base_d_inv_v[i] = d_inv_v[i];
                    base_inv_dm_v[i] = inv_dm_v[i];
                    base_cyl_v[i] = F64x4::new(cn0.cyl_added, cn1.cyl_added, cn2.cyl_added, cn3.cyl_added);
                } else {
                    c_par_v[i] = F64x4::new(hn0.c_par_dm, hn1.c_par_dm, hn2.c_par_dm, hn3.c_par_dm);
                    c_q_par_v[i] = F64x4::new(hn0.c_q_par_dm, hn1.c_q_par_dm, hn2.c_q_par_dm, hn3.c_q_par_dm);
                    c_perp_v[i] = F64x4::new(hn0.c_perp_dm, hn1.c_perp_dm, hn2.c_perp_dm, hn3.c_perp_dm);
                    c_q_perp_v[i] = F64x4::new(hn0.c_q_perp_dm, hn1.c_q_perp_dm, hn2.c_q_perp_dm, hn3.c_q_perp_dm);
                }
                let fb0 = rho0 * cn0.vol_m3 * env0.gravity_ms2;
                let fb1 = rho1 * cn1.vol_m3 * env1.gravity_ms2;
                let fb2 = rho2 * cn2.vol_m3 * env2.gravity_ms2;
                let fb3 = rho3 * cn3.vol_m3 * env3.gravity_ms2;
                const_buoy0 += fb0;
                const_buoy1 += fb1;
                const_buoy2 += fb2;
                const_buoy3 += fb3;
                let ng0 = fb0 - hn0.mi * env0.gravity_ms2;
                let ng1 = fb1 - hn1.mi * env1.gravity_ms2;
                let ng2 = fb2 - hn2.mi * env2.gravity_ms2;
                let ng3 = fb3 - hn3.mi * env3.gravity_ms2;
                buoy_v[i] = if HAS_WEBS {
                    F64x4::new(ng0, ng1, ng2, ng3)
                } else {
                    F64x4::new(ng0 * cn0.inv_dm, ng1 * cn1.inv_dm, ng2 * cn2.inv_dm, ng3 * cn3.inv_dm)
                };
                let r0_i = if any_hydro0 && hn0.is_hydro { rad0[i] } else { cn0.r0 };
                let r1_i = if any_hydro1 && hn1.is_hydro { rad1[i] } else { cn1.r0 };
                let r2_i = if any_hydro2 && hn2.is_hydro { rad2[i] } else { cn2.r0 };
                let r3_i = if any_hydro3 && hn3.is_hydro { rad3[i] } else { cn3.r0 };
                r_cur_v[i] = F64x4::new(r0_i, r1_i, r2_i, r3_i);
                z_floor_v[i] = F64x4::new(
                    if env0.ground_z_m.is_finite() { env0.ground_z_m + r0_i } else { f64::NEG_INFINITY },
                    if env1.ground_z_m.is_finite() { env1.ground_z_m + r1_i } else { f64::NEG_INFINITY },
                    if env2.ground_z_m.is_finite() { env2.ground_z_m + r2_i } else { f64::NEG_INFINITY },
                    if env3.ground_z_m.is_finite() { env3.ground_z_m + r3_i } else { f64::NEG_INFINITY },
                );
                z_ceil_v[i] = if use_air {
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

        let n_s = c_mut0.n_struts;
        let mut strut_jw_v = [one; INLINE_STRUTS];
        let mut strut_target_v = [zero; INLINE_STRUTS];
        let mut strut_comp_v = [zero; INLINE_STRUTS];
        if n_s > 0 {
            Self::pack_struts_quad_x4(
                n,
                n_s,
                strut_comp,
                [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                &t_len,
                &mut strut_jw_v,
                &mut strut_target_v,
                &mut strut_comp_v,
            );
        }

        let mut acc_x = [zero; INLINE_NODES];
        let mut acc_y = [zero; INLINE_NODES];
        let mut acc_z = [zero; INLINE_NODES];
        let mut web_geom_v: [(u8, u8, u8, F64x4, F64x4, [F64x4; 3]); WCAP] =
            [(0, 0, 0, zero, zero, [zero; 3]); WCAP];
        let mut n_wg_v = 0usize;
        let mut last_normals = [0.0f64; 4];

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
        let tol15 = F64x4::splat(1e-15);

        let mut hg_flip_v = [zero; MAX_PAIR_HINGES];
        {
            let hot0 = c_mut0.hot_nodes_slice();
            let cold0 = c_mut0.cold_nodes_slice();
            let hh0 = c_mut0.hot_hinges_slice();
            let webs0 = c_mut0.webs_slice();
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
            let n_gs_e = usize::from(c_mut0.n_gs_e);
            let n_jac_e = usize::from(c_mut0.n_jac_e);
            let n_gs_h = usize::from(c_mut0.n_gs_h);
            let n_jac_h = usize::from(c_mut0.n_jac_h);
            let n_gs_s = usize::from(c_mut0.n_gs_s);
            let n_jac_s = usize::from(c_mut0.n_jac_s);
            let parent_arr = &c_mut0.parent_inline;
            let gs_e = &c_mut0.gs_e_inline[..n_gs_e];
            let gs_e_rev = &c_mut0.gs_e_rev_inline[..n_gs_e];
            let jac_e = &c_mut0.jac_e_inline[..n_jac_e];
            let gs_h = &c_mut0.gs_h_inline[..n_gs_h];
            let gs_h_rev = &c_mut0.gs_h_rev_inline[..n_gs_h];
            let jac_h = &c_mut0.jac_h_inline[..n_jac_h];
            let gs_s = &c_mut0.gs_s_inline[..n_gs_s];
            let gs_s_rev = &c_mut0.gs_s_rev_inline[..n_gs_s];
            let jac_s = &c_mut0.jac_s_inline[..n_jac_s];
            let strut_uv = &c_mut0.strut_uv_inline;

        if n > 0 {
            let mut all_pz_fin = zero.vge(zero);
            let mut any_pen = zero;
            for i in 0..n {
                let pzi = pz[i];
                let zf = z_floor_v[i];
                all_pz_fin = all_pz_fin.vand(pzi.vis_finite());
                any_pen = any_pen.vor(zf.vis_finite().vand(pzi.vlt(zf)));
            }
            let m_pen = all_pz_fin.vand(any_pen).movemask();
            if m_pen != 0 {
                all_pz_fin = Self::exact_rigid_floor_lift_x4_cold(n, m_pen, &mut pz, &z_floor_v);
            }
            if check_breach {
                let mut any_over = zero;
                for i in 0..n {
                    let zc = z_ceil_v[i];
                    let over_zc = zc.vis_finite().vand(pz[i].vgt(zc));
                    let over_sea = sea_fin_v.vand(
                        sea_v
                            .vsub(pz[i])
                            .vlt(r_cur_v[i])
                            .vor(pz[i].vadd(r_cur_v[i]).vgt(sea_v)),
                    );
                    any_over = any_over.vor(over_zc).vor(over_sea);
                }
                let fin_mask = all_pz_fin.movemask() & 15;
                let over_mask = all_pz_fin.vand(any_over).movemask() & 15;
                breach_mask |= over_mask | ((!fin_mask) & 15);
            } else if !use_air {
                let mut any_over = zero;
                for i in 0..n {
                    let zc = z_ceil_v[i];
                    any_over = any_over.vor(zc.vis_finite().vand(pz[i].vgt(zc)));
                }
                let m_over = all_pz_fin.vand(any_over).movemask();
                if m_over != 0 {
                    Self::exact_rigid_ceil_drop_x4_cold(n, m_over, &mut pz, &z_ceil_v, &z_floor_v);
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
                    &px,
                    &py,
                    &pz,
                    hots,
                    colds,
                    body_rots,
                    &mut tx_v,
                    &mut ty_v,
                    &mut tz_v,
                );
                if HAS_WEBS {
                    n_wg_v = Self::refresh_web_geom_x4(
                        webs0,
                        &px,
                        &py,
                        &pz,
                        &mi_v,
                        &base_cyl_v,
                        &base_inv_a_v,
                        &base_d_inv_v,
                        &base_inv_dm_v,
                        &web_cperp_v,
                        rho_v,
                        hv,
                        n,
                        &mut inv_a_v,
                        &mut d_inv_v,
                        &mut inv_dm_v,
                        &mut web_geom_v,
                    );
                }
            }

            if HAS_WEBS {
                Self::accumulate_web_forces_x4(
                    &web_geom_v[..n_wg_v],
                    &vx,
                    &vy,
                    &vz,
                    &mi_v,
                    flow_vx,
                    flow_vy,
                    flow_vz,
                    rho_v,
                    inv_h,
                    &mut fx_v,
                    &mut fy_v,
                    &mut fz_v,
                    n,
                );
            }

            // 2. Semi-implicit RFT drag + buoyancy prediction in 4-lane `F64x4`.
            for i in 0..n {
                old_px[i] = px[i];
                old_py[i] = py[i];
                old_pz[i] = pz[i];
                let (tx, ty, tz) = (tx_v[i], ty_v[i], tz_v[i]);
                let (mut vxi, mut vyi, mut vzi) = (vx[i], vy[i], vz[i]);
                if HAS_WEBS {
                    let (fx, fy, fz) = (fx_v[i].vmul(hv), fy_v[i].vmul(hv), fz_v[i].vmul(hv));
                    let ia = inv_a_v[i];
                    let di = d_inv_v[i];
                    let k = di.vmul(dot3_x4([tx, ty, tz], [fx, fy, fz]));
                    vxi = vxi.vadd(ia.vmul(fx).vadd(k.vmul(tx)));
                    vyi = vyi.vadd(ia.vmul(fy).vadd(k.vmul(ty)));
                    vzi = vzi.vadd(ia.vmul(fz).vadd(k.vmul(tz)));
                    vzi = vzi.vadd(buoy_v[i].vmul(inv_dm_v[i]));
                } else {
                    vzi = vzi.vadd(buoy_v[i]);
                }
                let rx = vxi.vsub(flow_vx);
                let ry = vyi.vsub(flow_vy);
                let rz = vzi.vsub(flow_vz);
                let v_par_s = dot3_x4([rx, ry, rz], [tx, ty, tz]);
                let (vpx, vpy, vpz) = (v_par_s.vmul(tx), v_par_s.vmul(ty), v_par_s.vmul(tz));
                let (ppx, ppy, ppz) = (rx.vsub(vpx), ry.vsub(vpy), rz.vsub(vpz));
                let sp_par = v_par_s.vabs();
                let vp2 = dot3_x4([ppx, ppy, ppz], [ppx, ppy, ppz]);
                let sp_perp = F64x4::vselect(vp2.vgt(zero), vp2.vsqrt(), zero);
                let (d_par, d_perp) = if HAS_WEBS {
                    let inv_dm = inv_dm_v[i];
                    let area = web_area_v[i];
                    let cp = web_cpar_v[i];
                    let cq = web_cperp_v[i];
                    (
                        one.vadd(cp.vadd(half_rho_par.vmul(area).vmul(sp_par)).vmul(inv_dm)),
                        one.vadd(cq.vadd(half_rho_perp.vmul(area).vmul(sp_perp)).vmul(inv_dm)),
                    )
                } else {
                    (
                        c_par_v[i].vadd(c_q_par_v[i].vmul(sp_par)),
                        c_perp_v[i].vadd(c_q_perp_v[i].vmul(sp_perp)),
                    )
                };
                let inv_pp = one.vdiv(d_par.vmul(d_perp));
                let s_par = d_perp.vmul(inv_pp);
                let s_perp = d_par.vmul(inv_pp);
                let dpx = hv.vmul(flow_vx.vadd(vpx.vmul(s_par)).vadd(ppx.vmul(s_perp)));
                let dpy = hv.vmul(flow_vy.vadd(vpy.vmul(s_par)).vadd(ppy.vmul(s_perp)));
                let dpz = hv.vmul(flow_vz.vadd(vpz.vmul(s_par)).vadd(ppz.vmul(s_perp)));
                px[i] = px[i].vadd(dpx);
                py[i] = py[i].vadd(dpy);
                pz[i] = pz[i].vadd(dpz);
            }

            let plane_n_v = if use_planar_motor {
                Self::project_planar_body_momentum_neutral_x4(
                    &mut px,
                    &mut py,
                    &mut pz,
                    &mi_v,
                    n,
                    inv_mt_v,
                    e1_v,
                    e2_v,
                    n0_v,
                    body_rots,
                    hots,
                    inv_mts,
                )
            } else {
                [zero, zero, one]
            };

            let neg_plane_n = if HINGE_MODE != 1 && use_planar_motor {
                let npn = [plane_n_v[0].vneg(), plane_n_v[1].vneg(), plane_n_v[2].vneg()];
                for h_i in 0..n_h {
                    if HINGE_MODE == 0 || hg_abc[h_i][3] == 0 {
                        let na = [hg_nax_v[h_i], hg_nay_v[h_i], hg_naz_v[h_i]];
                        hg_flip_v[h_i] = dot3_x4(na, plane_n_v).vlt(zero);
                    }
                }
                npn
            } else {
                [zero; 3]
            };

            // 3. Live nonlinear Hybrid Palindromic SGS4 in 4-lane `F64x4` with pre-split lists:
            //    F = P_Js * L_s * P_Jh * L_h * P_Je * L_e;
            //    F* = L_e* * P_Je * L_h* * P_Jh * L_s* * P_Js.
            let n_cl = n.min(INLINE_NODES);
            let ctx = PelagicSolveCtx {
                n,
                hinge_comp,
                len_comp_v,
                use_planar_motor,
                plane_n_v,
                neg_plane_n,
                parent_arr,
                strut_uv,
                hhs,
                body_rots,
                edge_jw_v: &edge_jw_v,
                t_len: &t_len,
                inv_a_v: &inv_a_v,
                d_inv_v: &d_inv_v,
                tx_v: &tx_v,
                ty_v: &ty_v,
                tz_v: &tz_v,
                hg_abc: &hg_abc,
                hg_flip_v: &hg_flip_v,
                hg_comp_v: &hg_comp_v,
                hg_target_v: &hg_target_v,
                hg_nax_v: &hg_nax_v,
                hg_nay_v: &hg_nay_v,
                hg_naz_v: &hg_naz_v,
                hg_jw_v: &hg_jw_v,
                strut_jw_v: &strut_jw_v,
                strut_target_v: &strut_target_v,
                strut_comp_v: &strut_comp_v,
            };
            let mut pa = QuadPosAcc {
                px: &mut px,
                py: &mut py,
                pz: &mut pz,
                acc_x: &mut acc_x,
                acc_y: &mut acc_y,
                acc_z: &mut acc_z,
            };
            if n_gs_e > 0 {
                Self::solve_pelagic_edges_x4::<false>(gs_e, &ctx, &mut pa);
            }
            if n_jac_e > 0 {
                pa.clear_acc(zero);
                Self::solve_pelagic_edges_x4::<true>(jac_e, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_gs_h > 0 {
                Self::solve_pelagic_hinges_x4::<HINGE_MODE, false>(gs_h, &ctx, &mut pa);
            }
            if n_jac_h > 0 {
                pa.clear_acc(zero);
                Self::solve_pelagic_hinges_x4::<HINGE_MODE, true>(jac_h, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_gs_s > 0 {
                Self::solve_pelagic_struts_x4::<false>(gs_s, &ctx, &mut pa);
            }
            if n_jac_s > 0 {
                pa.clear_acc(zero);
                Self::solve_pelagic_struts_x4::<true>(jac_s, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
                pa.clear_acc(zero);
                Self::solve_pelagic_struts_x4::<true>(jac_s, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_gs_s > 0 {
                Self::solve_pelagic_struts_x4::<false>(gs_s_rev, &ctx, &mut pa);
            }
            if n_jac_h > 0 {
                pa.clear_acc(zero);
                Self::solve_pelagic_hinges_x4::<HINGE_MODE, true>(jac_h, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_gs_h > 0 {
                Self::solve_pelagic_hinges_x4::<HINGE_MODE, false>(gs_h_rev, &ctx, &mut pa);
            }
            if n_jac_e > 0 {
                pa.clear_acc(zero);
                Self::solve_pelagic_edges_x4::<true>(jac_e, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_gs_e > 0 {
                Self::solve_pelagic_edges_x4::<false>(gs_e_rev, &ctx, &mut pa);
            }

            // 3b & 4. Seabed/surface clamp + velocity derivation in `F64x4`.
            let mut trip_mask = 0i32;
            for i in 0..n {
                let mut pz_i = pz[i];
                let zf = z_floor_v[i];
                let zc = z_ceil_v[i];
                let mut pz_fin = pz_i.vis_finite();
                let mut old_fin = old_pz[i].vis_finite();
                let old_below = old_fin.vand(old_pz[i].vlt(zf));
                let below_v = pz_fin.vand(pz_i.vlt(zf).vor(old_below));
                let below = below_v.movemask();
                if below != 0 {
                    let pen =
                        F64x4::vselect(old_below, old_pz[i].vsub(pz_i).vmax(zero), zf.vsub(pz_i));
                    let pen_pos_v = below_v.vand(pen.vgt(zero));
                    let pen_pos = pen_pos_v.movemask();
                    if pen_pos != 0 {
                        let fn_arr = mi_v[i].vmul(pen.vmul(inv_h2v)).to_array();
                        for lane in 0..4 {
                            if (pen_pos & (1 << lane)) != 0 {
                                last_normals[lane] += fn_arr[lane];
                            }
                        }
                    }
                    let up_dz = F64x4::vselect(old_below, pz_i.vsub(old_pz[i]).vmax(zero), zero);
                    pz_i = F64x4::vselect(below_v, zf.vadd(up_dz), pz_i);
                    old_pz[i] = F64x4::vselect(below_v.vand(old_below), zf, old_pz[i]);
                    if has_friction && pen_pos != 0 {
                        let dx_f = px[i].vsub(old_px[i]);
                        let dy_f = py[i].vsub(old_py[i]);
                        let slip = dx_f.vmul(dx_f).vadd(dy_f.vmul(dy_f)).vsqrt();
                        let fric_v = pen_pos_v.vand(mu_pos_v).vand(slip.vgt(tol15));
                        if fric_v.movemask() != 0 {
                            let max_corr = mu_v.vmul(pen);
                            let corr = slip.vmin(max_corr).vdiv(F64x4::vselect(fric_v, slip, one));
                            px[i] = F64x4::vselect(fric_v, px[i].vsub(dx_f.vmul(corr)), px[i]);
                            py[i] = F64x4::vselect(fric_v, py[i].vsub(dy_f.vmul(corr)), py[i]);
                        }
                    }
                    pz_fin = pz_i.vis_finite();
                    old_fin = old_pz[i].vis_finite();
                }
                if check_breach {
                    let old_above = old_fin.vand(old_pz[i].vgt(zc));
                    let sea_breach = sea_fin_v.vand(
                        sea_v
                            .vsub(pz_i)
                            .vlt(r_cur_v[i])
                            .vor(pz_i.vadd(r_cur_v[i]).vgt(sea_v)),
                    );
                    let above_v = pz_fin.vand(pz_i.vgt(zc).vor(sea_breach).vor(old_above));
                    let m_above = above_v.movemask();
                    if m_above != 0 {
                        breach_mask |= m_above & 15;
                    }
                } else if !use_air {
                    let old_above = old_fin.vand(old_pz[i].vgt(zc));
                    let above_v = pz_fin.vand(pz_i.vgt(zc).vor(old_above));
                    let m_above = above_v.movemask();
                    if m_above != 0 {
                        let down_dz =
                            F64x4::vselect(old_above, old_pz[i].vsub(pz_i).vmax(zero), zero);
                        let mut pz_c = zc.vsub(down_dz);
                        pz_c = F64x4::vselect(pz_c.vlt(zf), zf, pz_c);
                        pz_i = F64x4::vselect(above_v, pz_c, pz_i);
                        old_pz[i] = F64x4::vselect(above_v.vand(old_above), zc, old_pz[i]);
                    }
                }
                pz[i] = pz_i;
                let dx = px[i].vsub(old_px[i]);
                let dy = py[i].vsub(old_py[i]);
                let dz = pz_i.vsub(old_pz[i]);
                let d2 = dot3_x4([dx, dy, dz], [dx, dy, dz]);
                trip_mask |= (!d2.vle(d2_cap).movemask()) & 15;
                vx[i] = dx.vmul(inv_hv);
                vy[i] = dy.vmul(inv_hv);
                vz[i] = dz.vmul(inv_hv);
            }
            if trip_mask != 0 {
                let ges = [&mut *ge0, &mut *ge1, &mut *ge2, &mut *ge3];
                let scs = [&mut *sc0, &mut *sc1, &mut *sc2, &mut *sc3];
                let nfs = [&mut *nf0, &mut *nf1, &mut *nf2, &mut *nf3];
                let envs_sea = [env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m];
                for lane in 0..4 {
                    if (trip_mask & (1 << lane)) != 0
                        && Self::clamp_pelagic_quad_lane_cold(
                            lane,
                            n,
                            ges[lane],
                            scs[lane],
                            nfs[lane],
                            hots[lane],
                            inv_mts[lane],
                            inv_h,
                            check_breach,
                            envs_sea[lane],
                            &r_cur_v,
                            &z_floor_v,
                            &z_ceil_v,
                            &old_px,
                            &old_py,
                            &old_pz,
                            &mut px,
                            &mut py,
                            &mut pz,
                            &mut vx,
                            &mut vy,
                            &mut vz,
                        )
                    {
                        breach_mask |= 1 << lane;
                    }
                }
            }
            if check_breach && (breach_mask & 15) == 15 {
                break;
            }
        }
        }

        let any_hydro_any = any_hydro0 || any_hydro1 || any_hydro2 || any_hydro3;
        if any_hydro_any {
            breach_mask = Self::finish_hydro_and_breach_cold_x4(
                n,
                check_breach,
                breach_mask,
                [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                [&mut *pos0, &mut *pos1, &mut *pos2, &mut *pos3],
                [&mut *vel0, &mut *vel1, &mut *vel2, &mut *vel3],
                [&mut *rad0, &mut *rad1, &mut *rad2, &mut *rad3],
                [env0.ground_z_m, env1.ground_z_m, env2.ground_z_m, env3.ground_z_m],
                [env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m],
                &mut px,
                &mut py,
                &mut pz,
                &vx,
                &vy,
                &vz,
            );
            if check_breach && breach_mask != 0 {
                return Self::finish_breach_cold_x4(
                    n,
                    breach_mask,
                    bx_v,
                    by_v,
                    bz_v,
                    &px,
                    &py,
                    &pz,
                    &vx,
                    &vy,
                    &vz,
                    [&mut *pos0, &mut *pos1, &mut *pos2, &mut *pos3],
                    [&mut *vel0, &mut *vel1, &mut *vel2, &mut *vel3],
                    [&mut *rad0, &mut *rad1, &mut *rad2, &mut *rad3],
                    [&mut *c_mut0, &mut *c_mut1, &mut *c_mut2, &mut *c_mut3],
                    [&mut *cached_rot0, &mut *cached_rot1, &mut *cached_rot2, &mut *cached_rot3],
                    [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                    [env0.ground_z_m, env1.ground_z_m, env2.ground_z_m, env3.ground_z_m],
                    inv_mts,
                    rest_fwds,
                    [&mut *lcn0, &mut *lcn1, &mut *lcn2, &mut *lcn3],
                    [&mut *lb0, &mut *lb1, &mut *lb2, &mut *lb3],
                    last_normals,
                    [const_buoy0, const_buoy1, const_buoy2, const_buoy3],
                    [&mut *ge0, &mut *ge1, &mut *ge2, &mut *ge3],
                    [&mut *sc0, &mut *sc1, &mut *sc2, &mut *sc3],
                    [&mut *nf0, &mut *nf1, &mut *nf2, &mut *nf3],
                    init_ge,
                    init_sc,
                    init_nf,
                );
            }
        } else {
            if check_breach && breach_mask != 0 {
                return Self::finish_breach_cold_x4(
                    n,
                    breach_mask,
                    bx_v,
                    by_v,
                    bz_v,
                    &px,
                    &py,
                    &pz,
                    &vx,
                    &vy,
                    &vz,
                    [&mut *pos0, &mut *pos1, &mut *pos2, &mut *pos3],
                    [&mut *vel0, &mut *vel1, &mut *vel2, &mut *vel3],
                    [&mut *rad0, &mut *rad1, &mut *rad2, &mut *rad3],
                    [&mut *c_mut0, &mut *c_mut1, &mut *c_mut2, &mut *c_mut3],
                    [&mut *cached_rot0, &mut *cached_rot1, &mut *cached_rot2, &mut *cached_rot3],
                    [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                    [env0.ground_z_m, env1.ground_z_m, env2.ground_z_m, env3.ground_z_m],
                    inv_mts,
                    rest_fwds,
                    [&mut *lcn0, &mut *lcn1, &mut *lcn2, &mut *lcn3],
                    [&mut *lb0, &mut *lb1, &mut *lb2, &mut *lb3],
                    last_normals,
                    [const_buoy0, const_buoy1, const_buoy2, const_buoy3],
                    [&mut *ge0, &mut *ge1, &mut *ge2, &mut *ge3],
                    [&mut *sc0, &mut *sc1, &mut *sc2, &mut *sc3],
                    [&mut *nf0, &mut *nf1, &mut *nf2, &mut *nf3],
                    init_ge,
                    init_sc,
                    init_nf,
                );
            }
            Self::unpack_quad_vec(n, &px, &py, &pz, pos0, pos1, pos2, pos3);
            Self::unpack_quad_vec(n, &vx, &vy, &vz, vel0, vel1, vel2, vel3);
        }

        *lcn0 = last_normals[0];
        *lb0 = const_buoy0;
        *lcn1 = last_normals[1];
        *lb1 = const_buoy1;
        *lcn2 = last_normals[2];
        *lb2 = const_buoy2;
        *lcn3 = last_normals[3];
        *lb3 = const_buoy3;

        let out = Self::finish_quad_epilogue_x4(
            n,
            any_hydro_any,
            rest_3d,
            &px,
            &py,
            &pz,
            &mi_v,
            [rad0, rad1, rad2, rad3],
            bx_v,
            by_v,
            bz_v,
            inv_mt_v,
            [c_mut0, c_mut1, c_mut2, c_mut3],
            [cached_rot0, cached_rot1, cached_rot2, cached_rot3],
            rest_fwds,
        );
        (out, 0)
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn step_legged_sweeps_x4(
        sweeps: usize,
        ctx: &LeggedSweepCtx<'_>,
        vel: &mut LeggedVelState<'_>,
    ) -> F64x4 {
        let n = ctx.n.min(INLINE_NODES);
        let n_edges = ctx.n_edges.min(INLINE_NODES);
        let m_non_anc = ctx.m_non_anc.min(MAX_NON_ANC);
        let a_anc = ctx.a_anc & 7;
        let b_anc = ctx.b_anc & 7;
        let c_anc = ctx.c_anc & 7;
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let eps60 = F64x4::splat(1e-60);
        let h_v = ctx.h_v;
        let mu_v = ctx.mu_v;
        let mu_pos_mask = ctx.mu_pos_mask;
        let g1i = ctx.g1i;
        let g2i = ctx.g2i;
        let g3i = ctx.g3i;
        let any_mu = ctx.any_mu;

        let mut g1a_x = [zero; MAX_NON_ANC];
        let mut g1a_y = [zero; MAX_NON_ANC];
        let mut g1a_z = [zero; MAX_NON_ANC];
        let mut g2a_x = [zero; MAX_NON_ANC];
        let mut g2a_y = [zero; MAX_NON_ANC];
        let mut g2a_z = [zero; MAX_NON_ANC];
        let mut g3a_x = [zero; MAX_NON_ANC];
        let mut g3a_y = [zero; MAX_NON_ANC];
        let mut g3a_z = [zero; MAX_NON_ANC];

        let dl_x = &ctx.na_dl_x[..m_non_anc];
        let dl_y = &ctx.na_dl_y[..m_non_anc];
        let dl_z = &ctx.na_dl_z[..m_non_anc];
        let vxd_x = &ctx.na_vxd_x[..m_non_anc];
        let vxd_y = &ctx.na_vxd_y[..m_non_anc];
        let vxd_z = &ctx.na_vxd_z[..m_non_anc];
        let dxu_x = &ctx.na_dxu_x[..m_non_anc];
        let dxu_y = &ctx.na_dxu_y[..m_non_anc];
        let dxu_z = &ctx.na_dxu_z[..m_non_anc];
        for idx in 0..m_non_anc {
            let dl = [dl_x[idx], dl_y[idx], dl_z[idx]];
            let g1a = scale3_x4(add3_x4(g1i, dl), neg_one);
            let g2a = scale3_x4(add3_x4(g2i, dl), neg_one);
            let vxd = [vxd_x[idx], vxd_y[idx], vxd_z[idx]];
            let dxu = [dxu_x[idx], dxu_y[idx], dxu_z[idx]];
            let g3a = scale3_x4(add3_x4(add3_x4(g3i, vxd), dxu), neg_one);
            g1a_x[idx] = g1a[0];
            g1a_y[idx] = g1a[1];
            g1a_z[idx] = g1a[2];
            g2a_x[idx] = g2a[0];
            g2a_y[idx] = g2a[1];
            g2a_z[idx] = g2a[2];
            g3a_x[idx] = g3a[0];
            g3a_y[idx] = g3a[1];
            g3a_z[idx] = g3a[2];
        }

        let mut lam_e = [zero; INLINE_NODES];
        let mut lam_a = [zero; 3];
        let mut lam_n0 = [zero; MAX_NON_ANC];
        let mut lam_n1 = [zero; MAX_NON_ANC];
        let mut lam_n2 = [zero; MAX_NON_ANC];
        let mut lam_cn = [zero; INLINE_NODES];
        let mut lam_ctx = [zero; INLINE_NODES];
        let mut lam_cty = [zero; INLINE_NODES];
        let mut ct_active_mask: u8 = 0;

        let e_ch = &ctx.edge_child[..n_edges];
        let e_pa = &ctx.edge_parent[..n_edges];
        let e_dx = &ctx.edge_dir_x[..n_edges];
        let e_dy = &ctx.edge_dir_y[..n_edges];
        let e_dz = &ctx.edge_dir_z[..n_edges];
        let e_c = &ctx.edge_c[..n_edges];
        let e_sr = &ctx.edge_sref[..n_edges];
        let e_id = &ctx.edge_neg_inv_den[..n_edges];
        let na_nd = &ctx.na_node[..m_non_anc];
        let na_c0 = &ctx.na_c0[..m_non_anc];
        let na_c1 = &ctx.na_c1[..m_non_anc];
        let na_c2 = &ctx.na_c2[..m_non_anc];
        let na_sr0 = &ctx.na_sref0[..m_non_anc];
        let na_sr1 = &ctx.na_sref1[..m_non_anc];
        let na_sr2 = &ctx.na_sref2[..m_non_anc];
        let na_id0 = &ctx.na_nid0[..m_non_anc];
        let na_id1 = &ctx.na_nid1[..m_non_anc];
        let na_id2 = &ctx.na_nid2[..m_non_anc];
        let im_ih = &ctx.im_ih_arr[..n];
        let m_s = &ctx.m_arr[..n];
        let mh_s = &ctx.mh_arr[..n];
        let g0_s = &ctx.g0[..n];
        let vx = &mut *vel.vx;
        let vy = &mut *vel.vy;
        let vz = &mut *vel.vz;

        for _sw in 0..sweeps {
            for k in 0..n_edges {
                let i = usize::from(e_ch[k]) & 7;
                let pi = usize::from(e_pa[k]) & 7;
                let ed = [e_dx[k], e_dy[k], e_dz[k]];
                let dv = [vx[i].vsub(vx[pi]), vy[i].vsub(vy[pi]), vz[i].vsub(vz[pi])];
                let jv = dot3_x4(ed, dv);
                let dl = e_c[k]
                    .vadd(h_v.vmul(jv))
                    .vadd(e_sr[k].vmul(lam_e[k]))
                    .vmul(e_id[k]);
                lam_e[k] = lam_e[k].vadd(dl);
                let sci = ctx.im_ih_arr[i].vmul(dl);
                let scp = ctx.im_ih_arr[pi].vmul(dl);
                vx[i] = vx[i].vadd(ed[0].vmul(sci));
                vy[i] = vy[i].vadd(ed[1].vmul(sci));
                vz[i] = vz[i].vadd(ed[2].vmul(sci));
                vx[pi] = vx[pi].vsub(ed[0].vmul(scp));
                vy[pi] = vy[pi].vsub(ed[1].vmul(scp));
                vz[pi] = vz[pi].vsub(ed[2].vmul(scp));
            }

            for idx_a in 0..3 {
                let ia = usize::from(ctx.anc_ia[idx_a]) & 7;
                let ib = usize::from(ctx.anc_ib[idx_a]) & 7;
                let ad = [ctx.anc_dir_x[idx_a], ctx.anc_dir_y[idx_a], ctx.anc_dir_z[idx_a]];
                let dv = [vx[ib].vsub(vx[ia]), vy[ib].vsub(vy[ia]), vz[ib].vsub(vz[ia])];
                let jv = dot3_x4(ad, dv);
                let dl = ctx.anc_c[idx_a]
                    .vadd(h_v.vmul(jv))
                    .vadd(ctx.anc_sref[idx_a].vmul(lam_a[idx_a]))
                    .vmul(ctx.anc_neg_inv_den[idx_a]);
                lam_a[idx_a] = lam_a[idx_a].vadd(dl);
                let scb = ctx.im_ih_arr[ib].vmul(dl);
                let sca = ctx.im_ih_arr[ia].vmul(dl);
                vx[ib] = vx[ib].vadd(ad[0].vmul(scb));
                vy[ib] = vy[ib].vadd(ad[1].vmul(scb));
                vz[ib] = vz[ib].vadd(ad[2].vmul(scb));
                vx[ia] = vx[ia].vsub(ad[0].vmul(sca));
                vy[ia] = vy[ia].vsub(ad[1].vmul(sca));
                vz[ia] = vz[ia].vsub(ad[2].vmul(sca));
            }

            let mut va = [vx[a_anc], vy[a_anc], vz[a_anc]];
            let mut vb = [vx[b_anc], vy[b_anc], vz[b_anc]];
            let mut vc = [vx[c_anc], vy[c_anc], vz[c_anc]];
            let imh_a = ctx.im_ih_arr[a_anc];
            let imh_b = ctx.im_ih_arr[b_anc];
            let imh_c = ctx.im_ih_arr[c_anc];
            for idx in 0..m_non_anc {
                let i = usize::from(na_nd[idx]) & 7;
                let mut vi = [vx[i], vy[i], vz[i]];
                let imh_i = ctx.im_ih_arr[i];
                let dl_v = [dl_x[idx], dl_y[idx], dl_z[idx]];

                // Row 1: d . u / L
                let g1a = [g1a_x[idx], g1a_y[idx], g1a_z[idx]];
                let jv1 = dot3_x4(g1i, vi)
                    .vadd(dot3_x4(dl_v, vb))
                    .vadd(dot3_x4(g1a, va));
                let dl1 = na_c0[idx]
                    .vadd(h_v.vmul(jv1))
                    .vadd(na_sr0[idx].vmul(lam_n0[idx]))
                    .vmul(na_id0[idx]);
                lam_n0[idx] = lam_n0[idx].vadd(dl1);
                let si1 = imh_i.vmul(dl1);
                let sb1 = imh_b.vmul(dl1);
                let sa1 = imh_a.vmul(dl1);
                vi = add3_x4(vi, scale3_x4(g1i, si1));
                vb = add3_x4(vb, scale3_x4(dl_v, sb1));
                va = add3_x4(va, scale3_x4(g1a, sa1));

                // Row 2: d . v / L
                let g2a = [g2a_x[idx], g2a_y[idx], g2a_z[idx]];
                let jv2 = dot3_x4(g2i, vi)
                    .vadd(dot3_x4(dl_v, vc))
                    .vadd(dot3_x4(g2a, va));
                let dl2 = na_c1[idx]
                    .vadd(h_v.vmul(jv2))
                    .vadd(na_sr1[idx].vmul(lam_n1[idx]))
                    .vmul(na_id1[idx]);
                lam_n1[idx] = lam_n1[idx].vadd(dl2);
                let si2 = imh_i.vmul(dl2);
                let sc2 = imh_c.vmul(dl2);
                let sa2 = imh_a.vmul(dl2);
                vi = add3_x4(vi, scale3_x4(g2i, si2));
                vc = add3_x4(vc, scale3_x4(dl_v, sc2));
                va = add3_x4(va, scale3_x4(g2a, sa2));

                // Row 3: d . (u x v) / L^2
                let vxd = [vxd_x[idx], vxd_y[idx], vxd_z[idx]];
                let dxu = [dxu_x[idx], dxu_y[idx], dxu_z[idx]];
                let g3a = [g3a_x[idx], g3a_y[idx], g3a_z[idx]];
                let jv3 = dot3_x4(g3i, vi)
                    .vadd(dot3_x4(vxd, vb))
                    .vadd(dot3_x4(dxu, vc))
                    .vadd(dot3_x4(g3a, va));
                let dl3 = na_c2[idx]
                    .vadd(h_v.vmul(jv3))
                    .vadd(na_sr2[idx].vmul(lam_n2[idx]))
                    .vmul(na_id2[idx]);
                lam_n2[idx] = lam_n2[idx].vadd(dl3);
                let si3 = imh_i.vmul(dl3);
                let sb3 = imh_b.vmul(dl3);
                let sc3 = imh_c.vmul(dl3);
                let sa3 = imh_a.vmul(dl3);
                vi = add3_x4(vi, scale3_x4(g3i, si3));
                vb = add3_x4(vb, scale3_x4(vxd, sb3));
                vc = add3_x4(vc, scale3_x4(dxu, sc3));
                va = add3_x4(va, scale3_x4(g3a, sa3));

                vx[i] = vi[0];
                vy[i] = vi[1];
                vz[i] = vi[2];
            }
            vx[a_anc] = va[0];
            vy[a_anc] = va[1];
            vz[a_anc] = va[2];
            vx[b_anc] = vb[0];
            vy[b_anc] = vb[1];
            vz[b_anc] = vb[2];
            vx[c_anc] = vc[0];
            vy[c_anc] = vc[1];
            vz[c_anc] = vc[2];

            let lcn_s = &mut lam_cn[..n];
            let ltx_s = &mut lam_ctx[..n];
            let lty_s = &mut lam_cty[..n];
            let vx_s = &mut vx[..n];
            let vy_s = &mut vy[..n];
            let vz_s = &mut vz[..n];
            for i in 0..n {
                let gi = g0_s[i].vadd(h_v.vmul(vz_s[i]));
                let old_ln = lcn_s[i];
                let new_ln = old_ln.vsub(gi.vmul(m_s[i])).vmax(zero);
                let dln = new_ln.vsub(old_ln);
                let dln_nz = dln.vne(zero);
                if dln_nz.movemask() != 0 {
                    lcn_s[i] = F64x4::vselect(dln_nz, new_ln, old_ln);
                    vz_s[i] = F64x4::vselect(
                        dln_nz,
                        vz_s[i].vadd(im_ih[i].vmul(dln)),
                        vz_s[i],
                    );
                }
                if any_mu {
                    let in_contact = new_ln.vgt(zero).vand(mu_pos_mask);
                    let in_c_m = in_contact.movemask();
                    let bit = 1u8 << (i & 7);
                    if in_c_m != 0 || (ct_active_mask & bit) != 0 {
                        let has_ct = if (ct_active_mask & bit) != 0 {
                            ltx_s[i]
                                .vne(zero)
                                .vor(lty_s[i].vne(zero))
                                .vand(mu_pos_mask)
                        } else {
                            zero
                        };
                        if in_c_m != 0 || has_ct.movemask() != 0 {
                            let orig_vx = vx_s[i];
                            let orig_vy = vy_s[i];
                            let orig_ltx = ltx_s[i];
                            let orig_lty = lty_s[i];
                            let sc = im_ih[i];

                            let tx0 = orig_ltx.vsub(mh_s[i].vmul(orig_vx));
                            let ty0 = orig_lty.vsub(mh_s[i].vmul(orig_vy));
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

                            vx_s[i] = F64x4::vselect(in_contact, vx_c, vx_ro);
                            vy_s[i] = F64x4::vselect(in_contact, vy_c, vy_ro);
                            let ltx_new = F64x4::vselect(in_contact, tx_c, ltx_ro);
                            let lty_new = F64x4::vselect(in_contact, ty_c, lty_ro);
                            ltx_s[i] = ltx_new;
                            lty_s[i] = lty_new;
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
        for &ln in &lam_cn[..n] {
            normal_sum = normal_sum.vadd(ln);
        }
        normal_sum
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn step_legged_3d_quad_impl_avx2(
        sweeps: usize,
        n: usize,
        parents: &[u8; INLINE_NODES],
        a_anc: usize,
        b_anc: usize,
        c_anc: usize,
        m_non_anc: usize,
        non_anc_idx: &[usize; MAX_NON_ANC],
        ik: &LeggedIkQuad,
        compute_bounds: bool,
        lanes: &mut [(&mut Self, &Graph, f64, f64, f64, f64, f64)],
    ) -> (i32, i32, [[f64; 3]; 4], [f64; 4], [f64; 4], [(f64, f64, f64, f64); 4], [Option<f64>; 4]) {
        let k_len = lanes.len();
        assert!(
            (5..=INLINE_NODES).contains(&n)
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
        let inv_h_v = F64x4::splat(inv_h);
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let eps12 = F64x4::splat(1e-12);
        let eps15 = F64x4::splat(1e-15);
        let eps18 = F64x4::splat(1e-18);
        let eps20 = F64x4::splat(1e-20);

        let inv_l = F64x4::new(ik.inv_l[0], ik.inv_l[1], ik.inv_l[2], ik.inv_l[3]);
        let inv_l2 = F64x4::new(ik.inv_l2[0], ik.inv_l2[1], ik.inv_l2[2], ik.inv_l2[3]);
        let mu_v = F64x4::new(ik.mu[0], ik.mu[1], ik.mu[2], ik.mu[3]);
        let grav_h_v = F64x4::new(ik.grav_h[0], ik.grav_h[1], ik.grav_h[2], ik.grav_h[3]);
        let mu_pos_mask = mu_v.vgt(zero);
        let any_mu = mu_pos_mask.movemask() != 0;

        let mut px = [zero; INLINE_NODES];
        let mut py = [zero; INLINE_NODES];
        let mut pz = [zero; INLINE_NODES];
        let mut vx = [zero; INLINE_NODES];
        let mut vy = [zero; INLINE_NODES];
        let mut vz = [zero; INLINE_NODES];
        let mut floor_z = [zero; INLINE_NODES];
        let mut im_arr = [zero; INLINE_NODES];
        let mut m_arr = [zero; INLINE_NODES];
        let mut im_ih_arr = [zero; INLINE_NODES];
        let mut mh_arr = [zero; INLINE_NODES];
        let mut g0 = [zero; INLINE_NODES];

        let mut edge_child = [0u8; INLINE_NODES];
        let mut edge_parent = [0u8; INLINE_NODES];
        let mut edge_dir_x = [zero; INLINE_NODES];
        let mut edge_dir_y = [zero; INLINE_NODES];
        let mut edge_dir_z = [zero; INLINE_NODES];
        let mut edge_c = [zero; INLINE_NODES];
        let mut edge_target = [zero; INLINE_NODES];
        let mut edge_sref = [zero; INLINE_NODES];
        let mut edge_neg_inv_den = [zero; INLINE_NODES];

        let anc_ia = [(a_anc & 7) as u8, (a_anc & 7) as u8, (b_anc & 7) as u8];
        let anc_ib = [(b_anc & 7) as u8, (c_anc & 7) as u8, (c_anc & 7) as u8];
        let mut anc_dir_x = [zero; 3];
        let mut anc_dir_y = [zero; 3];
        let mut anc_dir_z = [zero; 3];
        let mut anc_c = [zero; 3];
        let mut anc_len = [zero; 3];
        let mut anc_sref = [zero; 3];
        let mut anc_neg_inv_den = [zero; 3];

        let mut na_node = [0u8; MAX_NON_ANC];
        let mut na_dl_x = [zero; MAX_NON_ANC];
        let mut na_dl_y = [zero; MAX_NON_ANC];
        let mut na_dl_z = [zero; MAX_NON_ANC];
        let mut na_vxd_x = [zero; MAX_NON_ANC];
        let mut na_vxd_y = [zero; MAX_NON_ANC];
        let mut na_vxd_z = [zero; MAX_NON_ANC];
        let mut na_dxu_x = [zero; MAX_NON_ANC];
        let mut na_dxu_y = [zero; MAX_NON_ANC];
        let mut na_dxu_z = [zero; MAX_NON_ANC];
        let mut na_c0 = [zero; MAX_NON_ANC];
        let mut na_c1 = [zero; MAX_NON_ANC];
        let mut na_c2 = [zero; MAX_NON_ANC];
        let mut na_sref0 = [zero; MAX_NON_ANC];
        let mut na_sref1 = [zero; MAX_NON_ANC];
        let mut na_sref2 = [zero; MAX_NON_ANC];
        let mut na_nid0 = [zero; MAX_NON_ANC];
        let mut na_nid1 = [zero; MAX_NON_ANC];
        let mut na_nid2 = [zero; MAX_NON_ANC];

        let (
            n_edges,
            rm_finite_v,
            m_tot_v,
            mut bx_v,
            mut by_v,
            mut bz_v,
            rest_ok_mask,
            cu_v,
            cw_v,
            cn_v,
        ) = {
            let m0 = &*lanes[0].0;
            let m1 = &*lanes[1].0;
            let m2 = if k_len > 2 { &*lanes[2].0 } else { m0 };
            let m3 = if k_len > 3 { &*lanes[3].0 } else { m0 };
            let lc0 = m0.cache.as_deref().unwrap().legged.as_deref().unwrap();
            let lc1 = m1.cache.as_deref().unwrap().legged.as_deref().unwrap();
            let lc2 = m2.cache.as_deref().unwrap().legged.as_deref().unwrap();
            let lc3 = m3.cache.as_deref().unwrap().legged.as_deref().unwrap();
            assert!(
                m0.pos.len() >= n && m1.pos.len() >= n && m2.pos.len() >= n && m3.pos.len() >= n
                    && m0.velocity.len() >= n && m1.velocity.len() >= n && m2.velocity.len() >= n && m3.velocity.len() >= n
                    && m0.lengths.len() >= n && m1.lengths.len() >= n && m2.lengths.len() >= n && m3.lengths.len() >= n
                    && m0.radii.len() >= n && m1.radii.len() >= n && m2.radii.len() >= n && m3.radii.len() >= n
                    && (!compute_bounds || (m0.mass.len() >= n && m1.mass.len() >= n && m2.mass.len() >= n && m3.mass.len() >= n))
                    && lc0.inv_m.len() >= n && lc1.inv_m.len() >= n && lc2.inv_m.len() >= n && lc3.inv_m.len() >= n
                    && lc0.m_eff.len() >= n && lc1.m_eff.len() >= n && lc2.m_eff.len() >= n && lc3.m_eff.len() >= n
                    && lc0.im_ih.len() >= n && lc1.im_ih.len() >= n && lc2.im_ih.len() >= n && lc3.im_ih.len() >= n
                    && lc0.mh.len() >= n && lc1.mh.len() >= n && lc2.mh.len() >= n && lc3.mh.len() >= n
                    && lc0.sref_edge.len() >= n && lc1.sref_edge.len() >= n && lc2.sref_edge.len() >= n && lc3.sref_edge.len() >= n
                    && lc0.edge_inv_den.len() >= n && lc1.edge_inv_den.len() >= n && lc2.edge_inv_den.len() >= n && lc3.edge_inv_den.len() >= n
                    && lc0.sref_node.len() >= m_non_anc && lc1.sref_node.len() >= m_non_anc
                    && lc2.sref_node.len() >= m_non_anc && lc3.sref_node.len() >= m_non_anc
            );
            let gz_v = F64x4::new(
                ik.ground_z_m[0],
                ik.ground_z_m[1],
                ik.ground_z_m[2],
                ik.ground_z_m[3],
            );
            let (p0, p1, p2, p3) = (&m0.pos[..n], &m1.pos[..n], &m2.pos[..n], &m3.pos[..n]);
            let (v0, v1, v2, v3) = (&m0.velocity[..n], &m1.velocity[..n], &m2.velocity[..n], &m3.velocity[..n]);
            let (l0, l1, l2, l3) = (&m0.lengths[..n], &m1.lengths[..n], &m2.lengths[..n], &m3.lengths[..n]);
            let (r0, r1, r2, r3) = (&m0.radii[..n], &m1.radii[..n], &m2.radii[..n], &m3.radii[..n]);
            let (im0, im1, im2, im3) = (&lc0.inv_m[..n], &lc1.inv_m[..n], &lc2.inv_m[..n], &lc3.inv_m[..n]);
            let (me0, me1, me2, me3) = (&lc0.m_eff[..n], &lc1.m_eff[..n], &lc2.m_eff[..n], &lc3.m_eff[..n]);
            let (ii0, ii1, ii2, ii3) = (&lc0.im_ih[..n], &lc1.im_ih[..n], &lc2.im_ih[..n], &lc3.im_ih[..n]);
            let (mh0, mh1, mh2, mh3) = (&lc0.mh[..n], &lc1.mh[..n], &lc2.mh[..n], &lc3.mh[..n]);
            let (se0, se1, se2, se3) = (&lc0.sref_edge[..n], &lc1.sref_edge[..n], &lc2.sref_edge[..n], &lc3.sref_edge[..n]);
            let (ed0, ed1, ed2, ed3) = (&lc0.edge_inv_den[..n], &lc1.edge_inv_den[..n], &lc2.edge_inv_den[..n], &lc3.edge_inv_den[..n]);
            let mut rm_fin = zero.vis_finite();
            let mut m_tot = zero;
            let (mut bx, mut by, mut bz) = (zero, zero, zero);
            let px_s = &mut px[..n];
            let py_s = &mut py[..n];
            let pz_s = &mut pz[..n];
            let vx_s = &mut vx[..n];
            let vy_s = &mut vy[..n];
            let vz_s = &mut vz[..n];
            let fz_s = &mut floor_z[..n];
            let im_s = &mut im_arr[..n];
            let ma_s = &mut m_arr[..n];
            let ii_s = &mut im_ih_arr[..n];
            let mh_s = &mut mh_arr[..n];
            for i in 0..n {
                let pxi = F64x4::new(p0[i][0], p1[i][0], p2[i][0], p3[i][0]);
                let pyi = F64x4::new(p0[i][1], p1[i][1], p2[i][1], p3[i][1]);
                let pzi = F64x4::new(p0[i][2], p1[i][2], p2[i][2], p3[i][2]);
                px_s[i] = pxi;
                py_s[i] = pyi;
                pz_s[i] = pzi;
                vx_s[i] = F64x4::new(v0[i][0], v1[i][0], v2[i][0], v3[i][0]);
                vy_s[i] = F64x4::new(v0[i][1], v1[i][1], v2[i][1], v3[i][1]);
                vz_s[i] = F64x4::new(v0[i][2], v1[i][2], v2[i][2], v3[i][2]);
                let r_i = F64x4::new(r0[i], r1[i], r2[i], r3[i]);
                fz_s[i] = gz_v.vadd(r_i);
                if compute_bounds {
                    let mi = F64x4::new(m0.mass[i], m1.mass[i], m2.mass[i], m3.mass[i]);
                    rm_fin = rm_fin.vand(mi.vis_finite()).vand(r_i.vis_finite());
                    m_tot = m_tot.vadd(mi);
                    bx = bx.vadd(mi.vmul(pxi));
                    by = by.vadd(mi.vmul(pyi));
                    bz = bz.vadd(mi.vmul(pzi));
                }
                im_s[i] = F64x4::new(im0[i], im1[i], im2[i], im3[i]);
                ma_s[i] = F64x4::new(me0[i], me1[i], me2[i], me3[i]);
                ii_s[i] = F64x4::new(ii0[i], ii1[i], ii2[i], ii3[i]);
                mh_s[i] = F64x4::new(mh0[i], mh1[i], mh2[i], mh3[i]);
            }
            let mut n_edges = 0usize;
            for i in 1..n {
                let p = parents[i];
                if p == 255 {
                    continue;
                }
                let pi = usize::from(p) & 7;
                assert!(pi < n);
                let ek = n_edges & 7;
                edge_child[ek] = (i & 7) as u8;
                edge_parent[ek] = pi as u8;
                edge_target[ek] = F64x4::new(l0[i], l1[i], l2[i], l3[i]);
                edge_sref[ek] = F64x4::new(se0[i], se1[i], se2[i], se3[i]);
                edge_neg_inv_den[ek] = F64x4::new(ed0[i], ed1[i], ed2[i], ed3[i]).vneg();
                n_edges += 1;
            }
            for k in 0..3 {
                anc_len[k] = F64x4::new(ik.q_anc_len[0][k], ik.q_anc_len[1][k], ik.q_anc_len[2][k], ik.q_anc_len[3][k]);
                anc_sref[k] = F64x4::new(lc0.sref_anc[k], lc1.sref_anc[k], lc2.sref_anc[k], lc3.sref_anc[k]);
                anc_neg_inv_den[k] = F64x4::new(lc0.anc_inv_den[k], lc1.anc_inv_den[k], lc2.anc_inv_den[k], lc3.anc_inv_den[k]).vneg();
            }
            let (sn0, sn1, sn2, sn3) = (
                &lc0.sref_node[..m_non_anc],
                &lc1.sref_node[..m_non_anc],
                &lc2.sref_node[..m_non_anc],
                &lc3.sref_node[..m_non_anc],
            );
            let na_nd_s = &mut na_node[..m_non_anc];
            let na_s0_s = &mut na_sref0[..m_non_anc];
            let na_s1_s = &mut na_sref1[..m_non_anc];
            let na_s2_s = &mut na_sref2[..m_non_anc];
            for idx in 0..m_non_anc {
                let ni = non_anc_idx[idx];
                assert!(ni < n);
                na_nd_s[idx] = (ni & 7) as u8;
                na_s0_s[idx] = F64x4::new(sn0[idx][0], sn1[idx][0], sn2[idx][0], sn3[idx][0]);
                na_s1_s[idx] = F64x4::new(sn0[idx][1], sn1[idx][1], sn2[idx][1], sn3[idx][1]);
                na_s2_s[idx] = F64x4::new(sn0[idx][2], sn1[idx][2], sn2[idx][2], sn3[idx][2]);
            }
            let (hr0, hr1, hr2, hr3) = (
                lc0.heading_rest_c,
                lc1.heading_rest_c,
                if k_len > 2 { lc2.heading_rest_c } else { None },
                if k_len > 3 { lc3.heading_rest_c } else { None },
            );
            let rest_ok_mask = i32::from(hr0.is_some())
                | (i32::from(hr1.is_some()) << 1)
                | (i32::from(hr2.is_some()) << 2)
                | (i32::from(hr3.is_some()) << 3);
            let h0 = hr0.unwrap_or([0.0; 3]);
            let h1 = hr1.unwrap_or([0.0; 3]);
            let h2 = hr2.unwrap_or([0.0; 3]);
            let h3 = hr3.unwrap_or([0.0; 3]);
            (
                n_edges,
                rm_fin,
                m_tot,
                bx,
                by,
                bz,
                rest_ok_mask,
                F64x4::new(h0[0], h1[0], h2[0], h3[0]),
                F64x4::new(h0[1], h1[1], h2[1], h3[1]),
                F64x4::new(h0[2], h1[2], h2[2], h3[2]),
            )
        };

        let inv_mt = if compute_bounds {
            F64x4::vselect(m_tot_v.vgt(eps18), one.vdiv(m_tot_v), zero)
        } else {
            zero
        };
        let pre_coms = if compute_bounds {
            bx_v = bx_v.vmul(inv_mt);
            by_v = by_v.vmul(inv_mt);
            bz_v = bz_v.vmul(inv_mt);
            let imta = inv_mt.to_array();
            let bxa = bx_v.to_array();
            let bya = by_v.to_array();
            let bza = bz_v.to_array();
            [
                (imta[0], bxa[0], bya[0], bza[0]),
                (imta[1], bxa[1], bya[1], bza[1]),
                (imta[2], bxa[2], bya[2], bza[2]),
                (imta[3], bxa[3], bya[3], bza[3]),
            ]
        } else {
            [(0.0, 0.0, 0.0, 0.0); 4]
        };

        let mut max_pen = zero;
        for i in 0..n {
            let pen = floor_z[i].vsub(pz[i]);
            max_pen = F64x4::vselect(pen.vgt(max_pen), pen, max_pen);
        }
        let lift_mask = max_pen.vgt(zero);
        if lift_mask.movemask() != 0 {
            for i in 0..n {
                pz[i] = F64x4::vselect(lift_mask, pz[i].vadd(max_pen), pz[i]);
            }
        }
        let mut final_normal_sum = zero;
        for _sub in 0..SUB_N {
            {
                let vz_s = &mut vz[..n];
                let pz_s = &pz[..n];
                let fz_s = &floor_z[..n];
                let g0_s = &mut g0[..n];
                for i in 0..n {
                    vz_s[i] = vz_s[i].vsub(grav_h_v);
                    let raw_g0 = pz_s[i].vsub(fz_s[i]);
                    g0_s[i] = F64x4::vselect(raw_g0.vlt(zero), zero, raw_g0);
                }
            }
            {
                let e_ch = &edge_child[..n_edges];
                let e_pa = &edge_parent[..n_edges];
                let e_dx = &mut edge_dir_x[..n_edges];
                let e_dy = &mut edge_dir_y[..n_edges];
                let e_dz = &mut edge_dir_z[..n_edges];
                let e_c = &mut edge_c[..n_edges];
                let e_tgt = &edge_target[..n_edges];
                for ek in 0..n_edges {
                    let i = usize::from(e_ch[ek]) & 7;
                    let pi = usize::from(e_pa[ek]) & 7;
                    let dx = [px[i].vsub(px[pi]), py[i].vsub(py[pi]), pz[i].vsub(pz[pi])];
                    let l = dot3_x4(dx, dx).vsqrt();
                    let mask = l.vgt(eps15);
                    let inv_len = one.vdiv(F64x4::vselect(mask, l, one));
                    e_dx[ek] = F64x4::vselect(mask, dx[0].vmul(inv_len), one);
                    e_dy[ek] = F64x4::vselect(mask, dx[1].vmul(inv_len), zero);
                    e_dz[ek] = F64x4::vselect(mask, dx[2].vmul(inv_len), zero);
                    e_c[ek] = F64x4::vselect(mask, l.vsub(e_tgt[ek]), e_tgt[ek].vneg());
                }
            }

            for ak in 0..3 {
                let ia = usize::from(anc_ia[ak]) & 7;
                let ib = usize::from(anc_ib[ak]) & 7;
                let dx = [px[ib].vsub(px[ia]), py[ib].vsub(py[ia]), pz[ib].vsub(pz[ia])];
                let l = dot3_x4(dx, dx).vsqrt();
                let mask = l.vgt(eps15);
                let inv_len = one.vdiv(F64x4::vselect(mask, l, one));
                anc_dir_x[ak] = F64x4::vselect(mask, dx[0].vmul(inv_len), one);
                anc_dir_y[ak] = F64x4::vselect(mask, dx[1].vmul(inv_len), zero);
                anc_dir_z[ak] = F64x4::vselect(mask, dx[2].vmul(inv_len), zero);
                anc_c[ak] = F64x4::vselect(mask, l.vsub(anc_len[ak]), anc_len[ak].vneg());
            }

            let xa = [px[a_anc], py[a_anc], pz[a_anc]];
            let xb = [px[b_anc], py[b_anc], pz[b_anc]];
            let xc = [px[c_anc], py[c_anc], pz[c_anc]];
            let u = sub3_x4(xb, xa);
            let v = sub3_x4(xc, xa);
            let uxv = cross3_x4(u, v);
            let g1i = scale3_x4(u, inv_l);
            let g2i = scale3_x4(v, inv_l);
            let g3i = scale3_x4(uxv, inv_l2);
            let g1i2 = dot3_x4(g1i, g1i);
            let g2i2 = dot3_x4(g2i, g2i);
            let g3i2 = dot3_x4(g3i, g3i);
            let im_a = im_arr[a_anc];
            let im_b = im_arr[b_anc];
            let im_c = im_arr[c_anc];
            {
                let na_nd_s = &na_node[..m_non_anc];
                let na_dlx_s = &mut na_dl_x[..m_non_anc];
                let na_dly_s = &mut na_dl_y[..m_non_anc];
                let na_dlz_s = &mut na_dl_z[..m_non_anc];
                let na_vxdx_s = &mut na_vxd_x[..m_non_anc];
                let na_vxdy_s = &mut na_vxd_y[..m_non_anc];
                let na_vxdz_s = &mut na_vxd_z[..m_non_anc];
                let na_dxux_s = &mut na_dxu_x[..m_non_anc];
                let na_dxuy_s = &mut na_dxu_y[..m_non_anc];
                let na_dxuz_s = &mut na_dxu_z[..m_non_anc];
                let na_c0_s = &mut na_c0[..m_non_anc];
                let na_c1_s = &mut na_c1[..m_non_anc];
                let na_c2_s = &mut na_c2[..m_non_anc];
                let na_sr0_s = &na_sref0[..m_non_anc];
                let na_sr1_s = &na_sref1[..m_non_anc];
                let na_sr2_s = &na_sref2[..m_non_anc];
                let na_id0_s = &mut na_nid0[..m_non_anc];
                let na_id1_s = &mut na_nid1[..m_non_anc];
                let na_id2_s = &mut na_nid2[..m_non_anc];
                for idx in 0..m_non_anc {
                    let i = usize::from(na_nd_s[idx]) & 7;
                    let im_i = im_arr[i];
                    let d = sub3_x4([px[i], py[i], pz[i]], xa);
                    let dl = scale3_x4(d, inv_l);
                    let vxd = scale3_x4(cross3_x4(v, d), inv_l2);
                    let dxu = scale3_x4(cross3_x4(d, u), inv_l2);
                    na_dlx_s[idx] = dl[0];
                    na_dly_s[idx] = dl[1];
                    na_dlz_s[idx] = dl[2];
                    na_vxdx_s[idx] = vxd[0];
                    na_vxdy_s[idx] = vxd[1];
                    na_vxdz_s[idx] = vxd[2];
                    na_dxux_s[idx] = dxu[0];
                    na_dxuy_s[idx] = dxu[1];
                    na_dxuz_s[idx] = dxu[2];
                    let tgt0 = F64x4::new(ik.q_node_tgt[0][idx][0], ik.q_node_tgt[1][idx][0], ik.q_node_tgt[2][idx][0], ik.q_node_tgt[3][idx][0]);
                    let tgt1 = F64x4::new(ik.q_node_tgt[0][idx][1], ik.q_node_tgt[1][idx][1], ik.q_node_tgt[2][idx][1], ik.q_node_tgt[3][idx][1]);
                    let tgt2 = F64x4::new(ik.q_node_tgt[0][idx][2], ik.q_node_tgt[1][idx][2], ik.q_node_tgt[2][idx][2], ik.q_node_tgt[3][idx][2]);
                    na_c0_s[idx] = dot3_x4(d, u).vmul(inv_l).vsub(tgt0);
                    na_c1_s[idx] = dot3_x4(d, v).vmul(inv_l).vsub(tgt1);
                    na_c2_s[idx] = dot3_x4(d, uxv).vmul(inv_l2).vsub(tgt2);
                    let g1a = scale3_x4(add3_x4(g1i, dl), neg_one);
                    let g2a = scale3_x4(add3_x4(g2i, dl), neg_one);
                    let g3a = scale3_x4(add3_x4(add3_x4(g3i, vxd), dxu), neg_one);
                    let dl2 = dot3_x4(dl, dl);
                    let s0 = im_i.vmul(g1i2).vadd(im_b.vmul(dl2)).vadd(im_a.vmul(dot3_x4(g1a, g1a)));
                    let s1 = im_i.vmul(g2i2).vadd(im_c.vmul(dl2)).vadd(im_a.vmul(dot3_x4(g2a, g2a)));
                    let s2 = im_i
                        .vmul(g3i2)
                        .vadd(im_b.vmul(dot3_x4(vxd, vxd)))
                        .vadd(im_c.vmul(dot3_x4(dxu, dxu)))
                        .vadd(im_a.vmul(dot3_x4(g3a, g3a)));
                    na_id0_s[idx] = one.vdiv(s0.vadd(na_sr0_s[idx])).vneg();
                    na_id1_s[idx] = one.vdiv(s1.vadd(na_sr1_s[idx])).vneg();
                    na_id2_s[idx] = one.vdiv(s2.vadd(na_sr2_s[idx])).vneg();
                }
            }

            {
                let ctx = LeggedSweepCtx {
                    n,
                    a_anc,
                    b_anc,
                    c_anc,
                    n_edges,
                    m_non_anc,
                    any_mu,
                    h_v,
                    mu_v,
                    mu_pos_mask,
                    g1i,
                    g2i,
                    g3i,
                    edge_child: &edge_child,
                    edge_parent: &edge_parent,
                    edge_dir_x: &edge_dir_x,
                    edge_dir_y: &edge_dir_y,
                    edge_dir_z: &edge_dir_z,
                    edge_c: &edge_c,
                    edge_sref: &edge_sref,
                    edge_neg_inv_den: &edge_neg_inv_den,
                    anc_ia: &anc_ia,
                    anc_ib: &anc_ib,
                    anc_dir_x: &anc_dir_x,
                    anc_dir_y: &anc_dir_y,
                    anc_dir_z: &anc_dir_z,
                    anc_c: &anc_c,
                    anc_sref: &anc_sref,
                    anc_neg_inv_den: &anc_neg_inv_den,
                    na_node: &na_node,
                    na_dl_x: &na_dl_x,
                    na_dl_y: &na_dl_y,
                    na_dl_z: &na_dl_z,
                    na_vxd_x: &na_vxd_x,
                    na_vxd_y: &na_vxd_y,
                    na_vxd_z: &na_vxd_z,
                    na_dxu_x: &na_dxu_x,
                    na_dxu_y: &na_dxu_y,
                    na_dxu_z: &na_dxu_z,
                    na_c0: &na_c0,
                    na_c1: &na_c1,
                    na_c2: &na_c2,
                    na_sref0: &na_sref0,
                    na_sref1: &na_sref1,
                    na_sref2: &na_sref2,
                    na_nid0: &na_nid0,
                    na_nid1: &na_nid1,
                    na_nid2: &na_nid2,
                    im_ih_arr: &im_ih_arr,
                    m_arr: &m_arr,
                    mh_arr: &mh_arr,
                    g0: &g0,
                };
                let mut vel = LeggedVelState {
                    vx: &mut vx,
                    vy: &mut vy,
                    vz: &mut vz,
                };
                final_normal_sum = Self::step_legged_sweeps_x4(sweeps, &ctx, &mut vel);
            }

            {
                let px_s = &mut px[..n];
                let py_s = &mut py[..n];
                let pz_s = &mut pz[..n];
                let vx_s = &vx[..n];
                let vy_s = &vy[..n];
                let vz_s = &vz[..n];
                let fz_s = &floor_z[..n];
                for i in 0..n {
                    px_s[i] = px_s[i].vadd(h_v.vmul(vx_s[i]));
                    py_s[i] = py_s[i].vadd(h_v.vmul(vy_s[i]));
                    let pz_next = pz_s[i].vadd(h_v.vmul(vz_s[i]));
                    pz_s[i] = F64x4::vselect(pz_next.vlt(fz_s[i]), fz_s[i], pz_next);
                }
            }
        }

        let final_normal_v = final_normal_sum.vmul(inv_h_v).vmul(inv_h_v);
        let mut finite_v = final_normal_v.vis_finite();
        for i in 0..n {
            finite_v = finite_v
                .vand(px[i].vis_finite())
                .vand(py[i].vis_finite())
                .vand(pz[i].vis_finite())
                .vand(vx[i].vis_finite())
                .vand(vy[i].vis_finite())
                .vand(vz[i].vis_finite());
        }
        let finite_mask = finite_v.movemask();
        let final_normal_arr = final_normal_v.to_array();
        for (k, lane) in lanes.iter_mut().enumerate() {
            if (finite_mask & (1 << k)) != 0 {
                lane.0.last_contact_normal_n = final_normal_arr[k];
            }
        }
        for i in 0..n {
            let pxa = px[i].to_array();
            let pya = py[i].to_array();
            let pza = pz[i].to_array();
            let vxa = vx[i].to_array();
            let vya = vy[i].to_array();
            let vza = vz[i].to_array();
            for (k, lane) in lanes.iter_mut().enumerate() {
                if (finite_mask & (1 << k)) != 0 {
                    lane.0.pos[i] = [pxa[k], pya[k], pza[k]];
                    lane.0.velocity[i] = [vxa[k], vya[k], vza[k]];
                }
            }
        }

        let (bounds_ok_mask, deltas, z_los, z_his) = if compute_bounds {
            let mut m_ax = zero;
            let mut m_ay = zero;
            let mut m_az = zero;
            let mut z_lo_v = F64x4::splat(f64::INFINITY);
            let mut z_hi_v = F64x4::splat(f64::NEG_INFINITY);
            {
                let m0 = &*lanes[0].0;
                let m1 = &*lanes[1].0;
                let m2 = if k_len > 2 { &*lanes[2].0 } else { m0 };
                let m3 = if k_len > 3 { &*lanes[3].0 } else { m0 };
                let (ms0, ms1, ms2, ms3) = (&m0.mass[..n], &m1.mass[..n], &m2.mass[..n], &m3.mass[..n]);
                let (r0, r1, r2, r3) = (&m0.radii[..n], &m1.radii[..n], &m2.radii[..n], &m3.radii[..n]);
                let px_s = &px[..n];
                let py_s = &py[..n];
                let pz_s = &pz[..n];
                for i in 0..n {
                    let mi = F64x4::new(ms0[i], ms1[i], ms2[i], ms3[i]);
                    let rk = F64x4::new(r0[i], r1[i], r2[i], r3[i]);
                    m_ax = m_ax.vadd(mi.vmul(px_s[i]));
                    m_ay = m_ay.vadd(mi.vmul(py_s[i]));
                    m_az = m_az.vadd(mi.vmul(pz_s[i]));
                    let lo_i = pz_s[i].vsub(rk);
                    let hi_i = pz_s[i].vadd(rk);
                    z_lo_v = F64x4::vselect(lo_i.vlt(z_lo_v), lo_i, z_lo_v);
                    z_hi_v = F64x4::vselect(hi_i.vgt(z_hi_v), hi_i, z_hi_v);
                }
            }
            let dx = F64x4::vselect(
                m_ax.vis_finite().vand(bx_v.vis_finite()),
                m_ax.vmul(inv_mt).vsub(bx_v),
                zero,
            );
            let dy = F64x4::vselect(
                m_ay.vis_finite().vand(by_v.vis_finite()),
                m_ay.vmul(inv_mt).vsub(by_v),
                zero,
            );
            let dz = F64x4::vselect(
                m_az.vis_finite().vand(bz_v.vis_finite()),
                m_az.vmul(inv_mt).vsub(bz_v),
                zero,
            );
            let dx = F64x4::vselect(dx.vis_finite(), dx, zero);
            let dy = F64x4::vselect(dy.vis_finite(), dy, zero);
            let dz = F64x4::vselect(dz.vis_finite(), dz, zero);
            let dxa = dx.to_array();
            let dya = dy.to_array();
            let dza = dz.to_array();
            let b_ok = rm_finite_v
                .vand(z_lo_v.vis_finite())
                .vand(z_hi_v.vis_finite())
                .movemask();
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

        let mut headings = [None; 4];
        if compute_bounds {
            let valid_h = rest_ok_mask & finite_mask;
            if valid_h != 0 {
                let pa = [px[a_anc], py[a_anc], pz[a_anc]];
                let pb = [px[b_anc], py[b_anc], pz[b_anc]];
                let pc = [px[c_anc], py[c_anc], pz[c_anc]];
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
                    add3_x4(scale3_x4(pu, cu_v), scale3_x4(pw, cw_v)),
                    scale3_x4(pn, cn_v),
                );
                let wf2 = w_fwd[0].vmul(w_fwd[0]).vadd(w_fwd[1].vmul(w_fwd[1]));
                let ok_h = ok2.vand(wf2.vgt(eps12)).movemask() & valid_h;
                if ok_h != 0 {
                    let wf0_a = w_fwd[0].to_array();
                    let wf1_a = w_fwd[1].to_array();
                    for (k, h_out) in headings.iter_mut().enumerate().take(k_len) {
                        if (ok_h & (1 << k)) != 0 {
                            let raw_h = libm::atan2(wf1_a[k], wf0_a[k]);
                            let hv = if raw_h < 0.0 {
                                raw_h + std::f64::consts::TAU
                            } else {
                                raw_h
                            };
                            if hv.is_finite() {
                                *h_out = Some(hv);
                            }
                        }
                    }
                }
            }
        }
        (finite_mask, bounds_ok_mask, deltas, z_los, z_his, pre_coms, headings)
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
        e1_v: [F64x4; 3],
        e2_v: [F64x4; 3],
        n0_v: [F64x4; 3],
        hinge_comp: f64,
        hg_abc: &mut [[u8; 4]; MAX_PAIR_HINGES],
        hg_nax_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_nay_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_naz_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_target_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_comp_v: &mut [F64x4; MAX_PAIR_HINGES],
        hg_jw_v: &mut [F64x4; MAX_PAIR_HINGES],
    ) -> usize {
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let [cm0, cm1, cm2, cm3] = c_muts;
        let n_h = cm0
            .n_hinges
            .min(cm1.n_hinges)
            .min(cm2.n_hinges)
            .min(cm3.n_hinges)
            .min(MAX_PAIR_HINGES);
        if n_h > 0 {
            let prep_turn = |tb: f64, c: &MechanicsCache| {
                let t = (tb * c.turn_sign).clamp(-0.75, 0.75);
                let tn = (t / (BEND_GAIN * 0.65)).clamp(-1.0, 1.0);
                let bt = t * c.curv_scale;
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
                let is_u3d = HINGE_MODE != 0 && h0.unsigned_3d;
                assert!(
                    usize::from(h0.a) < INLINE_NODES
                        && usize::from(h0.b) < INLINE_NODES
                        && usize::from(h0.c) < INLINE_NODES
                );
                hg_abc[h_i] = [h0.a, h0.b, h0.c, u8::from(h0.unsigned_3d)];
                hg_comp_v[h_i] = F64x4::splat(if h0.is_root_ring { 4.0 * hinge_comp } else { hinge_comp });
                hg_jw_v[h_i] = F64x4::new(h0.jacobi_w, h1.jacobi_w, h2.jacobi_w, h3.jacobi_w);
                if !is_u3d {
                    let nrx = F64x4::new(m0_h.n_ref[0], m1_h.n_ref[0], m2_h.n_ref[0], m3_h.n_ref[0]);
                    let nry = F64x4::new(m0_h.n_ref[1], m1_h.n_ref[1], m2_h.n_ref[1], m3_h.n_ref[1]);
                    let nrz = F64x4::new(m0_h.n_ref[2], m1_h.n_ref[2], m2_h.n_ref[2], m3_h.n_ref[2]);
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
                let lat_arm_v = F64x4::new(m0_h.lat_arm, m1_h.lat_arm, m2_h.lat_arm, m3_h.lat_arm);
                let act_steered = vclamp_x4(
                    act_v.vmul(one.vsub(steer_lat_v.vmul(lat_arm_v))),
                    neg_145,
                    pos_145,
                );
                let bend_gain_v = F64x4::new(m0_h.bend_gain, m1_h.bend_gain, m2_h.bend_gain, m3_h.bend_gain);
                let yaw_align_v = F64x4::new(m0_h.yaw_align, m1_h.yaw_align, m2_h.yaw_align, m3_h.yaw_align);
                let target_v = if is_u3d {
                    let p0_v = F64x4::new(m0_h.p0, m1_h.p0, m2_h.p0, m3_h.p0);
                    let lo_v = F64x4::new(m0_h.lo, m1_h.lo, m2_h.lo, m3_h.lo);
                    let hi_v = F64x4::new(m0_h.hi, m1_h.hi, m2_h.hi, m3_h.hi);
                    let act_cl = vclamp_x4(act_steered, neg_one, one);
                    let steer_term = if h0.is_root_ring {
                        b35_v.vmul(lat_arm_v)
                    } else {
                        b85_v.vmul(yaw_align_v).vadd(b35_v.vmul(lat_arm_v))
                    };
                    let t_raw = p0_v.vadd(bend_gain_v.vmul(act_cl)).vadd(steer_term);
                    vclamp_x4(t_raw, lo_v, hi_v)
                } else {
                    let phi_rest_v = F64x4::new(m0_h.phi_rest, m1_h.phi_rest, m2_h.phi_rest, m3_h.phi_rest);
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
                n,
                parent_arr,
                px,
                py,
                pz,
                hots,
                colds,
                body_rots,
                tx_v,
                ty_v,
                tz_v,
            );
            return;
        }
        for i in 0..n {
            let td = t_deg_s[i];
            if td == 1 {
                tx_v[i] = tax[i];
                ty_v[i] = tay[i];
                tz_v[i] = taz[i];
                continue;
            }
            if td >= 2 {
                let (ax, ay, az) = (tax[i], tay[i], taz[i]);
                let tn2 = dot3_x4([ax, ay, az], [ax, ay, az]);
                if tn2.vgt(tol09).movemask() == 15 {
                    let inv_t = one.vdiv(tn2.vsqrt());
                    tx_v[i] = ax.vmul(inv_t);
                    ty_v[i] = ay.vmul(inv_t);
                    tz_v[i] = az.vmul(inv_t);
                    continue;
                }
            }
            let (txi, tyi, tzi) = Self::resolve_single_tangent_cold_x4(
                i,
                td,
                tax[i],
                tay[i],
                taz[i],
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

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn finish_quad_epilogue_x4(
        n: usize,
        any_hydro_any: bool,
        rest_3d: bool,
        px: &[F64x4; INLINE_NODES],
        py: &[F64x4; INLINE_NODES],
        pz: &[F64x4; INLINE_NODES],
        mi_v: &[F64x4; INLINE_NODES],
        rads: [&[f64]; 4],
        bx_v: F64x4,
        by_v: F64x4,
        bz_v: F64x4,
        inv_mt_v: F64x4,
        c_muts: [&mut MechanicsCache; 4],
        cached_rots: [&mut Option<Mat3>; 4],
        rest_fwds: [f64; 4],
    ) -> [([f64; 3], Option<f64>, f64, f64, f64); 4] {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        assert!(n <= INLINE_NODES);
        let (px_s, py_s, pz_s, mi_s) = (&px[..n], &py[..n], &pz[..n], &mi_v[..n]);
        let (rad0, rad1, rad2, rad3) = (&rads[0][..n], &rads[1][..n], &rads[2][..n], &rads[3][..n]);
        let (any_hydro0, any_hydro1, any_hydro2, any_hydro3) = (
            c_muts[0].any_hydro,
            c_muts[1].any_hydro,
            c_muts[2].any_hydro,
            c_muts[3].any_hydro,
        );
        let (mut ax_v, mut ay_v, mut az_v) = (zero, zero, zero);
        let mut zlo_v = F64x4::splat(f64::INFINITY);
        let mut zhi_v = F64x4::splat(f64::NEG_INFINITY);
        let (px_root, py_root, pz_root) = (px[0], py[0], pz[0]);
        let mut has_3d_z = [rest_3d; 4];
        let (sc_v, ss_v, cov_v) = {
            let (hot0, cold0) = (&c_muts[0].hot_nodes_slice()[..n], &c_muts[0].cold_nodes_slice()[..n]);
            let (hot1, cold1) = (&c_muts[1].hot_nodes_slice()[..n], &c_muts[1].cold_nodes_slice()[..n]);
            let (hot2, cold2) = (&c_muts[2].hot_nodes_slice()[..n], &c_muts[2].cold_nodes_slice()[..n]);
            let (hot3, cold3) = (&c_muts[3].hot_nodes_slice()[..n], &c_muts[3].cold_nodes_slice()[..n]);
            if rest_3d {
                let mut sc_v = zero;
                let mut ss_v = zero;
                let mut cov_v = [[zero; 3]; 3];
                for i in 0..n {
                    let (cn0, cn1, cn2, cn3) = (&cold0[i], &cold1[i], &cold2[i], &cold3[i]);
                    let r_i_v = if any_hydro_any {
                        F64x4::new(
                            if any_hydro0 && hot0[i].is_hydro { rad0[i] } else { cn0.r0 },
                            if any_hydro1 && hot1[i].is_hydro { rad1[i] } else { cn1.r0 },
                            if any_hydro2 && hot2[i].is_hydro { rad2[i] } else { cn2.r0 },
                            if any_hydro3 && hot3[i].is_hydro { rad3[i] } else { cn3.r0 },
                        )
                    } else {
                        F64x4::new(cn0.r0, cn1.r0, cn2.r0, cn3.r0)
                    };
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
                    let mrx = F64x4::new(cn0.m_rest_xyz[0], cn1.m_rest_xyz[0], cn2.m_rest_xyz[0], cn3.m_rest_xyz[0]);
                    let mry = F64x4::new(cn0.m_rest_xyz[1], cn1.m_rest_xyz[1], cn2.m_rest_xyz[1], cn3.m_rest_xyz[1]);
                    let mrz = F64x4::new(cn0.m_rest_xyz[2], cn1.m_rest_xyz[2], cn2.m_rest_xyz[2], cn3.m_rest_xyz[2]);
                    sc_v = sc_v.vadd(mrx.vmul(dp_x).vadd(mry.vmul(dp_y)));
                    ss_v = ss_v.vadd(mrx.vmul(dp_y).vsub(mry.vmul(dp_x)));
                    cov_v[0][0] = cov_v[0][0].vadd(dp_x.vmul(mrx));
                    cov_v[0][1] = cov_v[0][1].vadd(dp_x.vmul(mry));
                    cov_v[0][2] = cov_v[0][2].vadd(dp_x.vmul(mrz));
                    cov_v[1][0] = cov_v[1][0].vadd(dp_y.vmul(mrx));
                    cov_v[1][1] = cov_v[1][1].vadd(dp_y.vmul(mry));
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
                    let (cn0, cn1, cn2, cn3) = (&cold0[i], &cold1[i], &cold2[i], &cold3[i]);
                    let r_i_v = if any_hydro_any {
                        F64x4::new(
                            if any_hydro0 && hot0[i].is_hydro { rad0[i] } else { cn0.r0 },
                            if any_hydro1 && hot1[i].is_hydro { rad1[i] } else { cn1.r0 },
                            if any_hydro2 && hot2[i].is_hydro { rad2[i] } else { cn2.r0 },
                            if any_hydro3 && hot3[i].is_hydro { rad3[i] } else { cn3.r0 },
                        )
                    } else {
                        F64x4::new(cn0.r0, cn1.r0, cn2.r0, cn3.r0)
                    };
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
                    let mrx = F64x4::new(cn0.m_rest_xyz[0], cn1.m_rest_xyz[0], cn2.m_rest_xyz[0], cn3.m_rest_xyz[0]);
                    let mry = F64x4::new(cn0.m_rest_xyz[1], cn1.m_rest_xyz[1], cn2.m_rest_xyz[1], cn3.m_rest_xyz[1]);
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
            c_muts[0].has_planar_extent && r2_arr[0] > c_muts[0].rest_inertia_sq_tol,
            c_muts[1].has_planar_extent && r2_arr[1] > c_muts[1].rest_inertia_sq_tol,
            c_muts[2].has_planar_extent && r2_arr[2] > c_muts[2].rest_inertia_sq_tol,
            c_muts[3].has_planar_extent && r2_arr[3] > c_muts[3].rest_inertia_sq_tol,
        ];
        let yaws: [Option<f64>; 4] = if p_ok.iter().all(|&b| b) {
            let inv_r = one.vdiv(r2_v.vsqrt());
            let cy_v = sc_v.vmul(inv_r);
            let sy_v = ss_v.vmul(inv_r);
            let cy_a = cy_v.to_array();
            let sy_a = sy_v.to_array();
            let rots = if has_3d_z.iter().all(|&b| b) {
                extract_so3_rotation_x4(&cov_v, cy_v, sy_v)
            } else if !has_3d_z.iter().any(|&b| b) {
                std::array::from_fn(|k| {
                    [[cy_a[k], -sy_a[k], 0.0], [sy_a[k], cy_a[k], 0.0], [0.0, 0.0, 1.0]]
                })
            } else {
                Self::extract_so3_mixed_cold_x4(&cov_v, cy_a, sy_a, has_3d_z)
            };
            let mut out_y = [None; 4];
            for k in 0..4 {
                c_muts[k].last_cy = cy_a[k];
                c_muts[k].last_sy = sy_a[k];
                c_muts[k].last_rot = rots[k];
                *cached_rots[k] = Some(rots[k]);
                let y = if has_3d_z[k] {
                    let [cf, sf] = c_muts[k].rest_fwd_cs;
                    let fw = mat3_mul_vec(&rots[k], [cf, sf, 0.0]);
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
                rest_fwds,
            )
        };
        [
            ([dcm_x[0], dcm_y[0], dcm_z[0]], yaws[0], rest_fwds[0], zlo[0], zhi[0]),
            ([dcm_x[1], dcm_y[1], dcm_z[1]], yaws[1], rest_fwds[1], zlo[1], zhi[1]),
            ([dcm_x[2], dcm_y[2], dcm_z[2]], yaws[2], rest_fwds[2], zlo[2], zhi[2]),
            ([dcm_x[3], dcm_y[3], dcm_z[3]], yaws[3], rest_fwds[3], zlo[3], zhi[3]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn apply_general_w_x4(
        idx: usize,
        v: [F64x4; 3],
        has_web_v: &[F64x4; INLINE_NODES],
        has_web_bits: &[u8; INLINE_NODES],
        wi00: &[F64x4; INLINE_NODES],
        wi01: &[F64x4; INLINE_NODES],
        wi02: &[F64x4; INLINE_NODES],
        wi11: &[F64x4; INLINE_NODES],
        wi12: &[F64x4; INLINE_NODES],
        wi22: &[F64x4; INLINE_NODES],
        tx_v: &[F64x4; INLINE_NODES],
        ty_v: &[F64x4; INLINE_NODES],
        tz_v: &[F64x4; INLINE_NODES],
        inv_a_v: &[F64x4; INLINE_NODES],
        d_inv_v: &[F64x4; INLINE_NODES],
    ) -> [F64x4; 3] {
        let i = idx & 7;
        let hw = has_web_bits[i];
        if hw == 15 {
            let (a00, a01, a02) = (wi00[i], wi01[i], wi02[i]);
            let (a11, a12, a22) = (wi11[i], wi12[i], wi22[i]);
            return [
                a00.vmul(v[0]).vadd(a01.vmul(v[1])).vadd(a02.vmul(v[2])),
                a01.vmul(v[0]).vadd(a11.vmul(v[1])).vadd(a12.vmul(v[2])),
                a02.vmul(v[0]).vadd(a12.vmul(v[1])).vadd(a22.vmul(v[2])),
            ];
        }
        let t = [tx_v[i], ty_v[i], tz_v[i]];
        let ia = inv_a_v[i];
        let k = d_inv_v[i].vmul(dot3_x4(t, v));
        let t_out = [
            ia.vmul(v[0]).vadd(k.vmul(t[0])),
            ia.vmul(v[1]).vadd(k.vmul(t[1])),
            ia.vmul(v[2]).vadd(k.vmul(t[2])),
        ];
        if hw == 0 {
            return t_out;
        }
        let (a00, a01, a02) = (wi00[i], wi01[i], wi02[i]);
        let (a11, a12, a22) = (wi11[i], wi12[i], wi22[i]);
        let w_out = [
            a00.vmul(v[0]).vadd(a01.vmul(v[1])).vadd(a02.vmul(v[2])),
            a01.vmul(v[0]).vadd(a11.vmul(v[1])).vadd(a12.vmul(v[2])),
            a02.vmul(v[0]).vadd(a12.vmul(v[1])).vadd(a22.vmul(v[2])),
        ];
        let m = has_web_v[i];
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
        pa: &mut QuadPosAcc<'_>,
    ) {
        let (ui, vi, t_len_v, comp_v, jw_v) = if is_strut {
            let s_idx = idx & 7;
            let [su, sv] = ctx.strut_uv[s_idx];
            (
                usize::from(su) & 7,
                usize::from(sv) & 7,
                ctx.strut_target_v[s_idx],
                ctx.strut_comp_v[s_idx],
                if JACOBI { ctx.strut_jw_v[s_idx] } else { F64x4::splat(1.0) },
            )
        } else {
            let i = idx & 7;
            let pi0 = usize::from(ctx.parent_arr[i]) & 7;
            (
                pi0,
                i,
                ctx.t_len[i],
                ctx.len_comp_v,
                if JACOBI { ctx.edge_jw_v[i] } else { F64x4::splat(1.0) },
            )
        };
        let tl_arr = t_len_v.to_array();
        let comp_arr = comp_v.to_array();
        let jw_arr = jw_v.to_array();
        let apply_w_lane = |node_i: usize, lane: usize, v: [f64; 3]| -> [f64; 3] {
            if (ctx.has_web_bits[node_i] & (1 << lane)) != 0 {
                let (a00, a01, a02) = (ctx.wi00[node_i].lane(lane), ctx.wi01[node_i].lane(lane), ctx.wi02[node_i].lane(lane));
                let (a11, a12, a22) = (ctx.wi11[node_i].lane(lane), ctx.wi12[node_i].lane(lane), ctx.wi22[node_i].lane(lane));
                [
                    a00 * v[0] + a01 * v[1] + a02 * v[2],
                    a01 * v[0] + a11 * v[1] + a12 * v[2],
                    a02 * v[0] + a12 * v[1] + a22 * v[2],
                ]
            } else {
                let t = [ctx.tx_v[node_i].lane(lane), ctx.ty_v[node_i].lane(lane), ctx.tz_v[node_i].lane(lane)];
                let ia = ctx.inv_a_v[node_i].lane(lane);
                let k = ctx.d_inv_v[node_i].lane(lane) * dot3(t, v);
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

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn solve_general_edges_x4<const JACOBI: bool>(
        edge_idxs: &[u8],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut QuadPosAcc<'_>,
    ) {
        let one = F64x4::splat(1.0);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        let len_comp_v = ctx.len_comp_v;
        for &raw_i in edge_idxs {
            let i = usize::from(raw_i) & 7;
            let pi0 = usize::from(ctx.parent_arr[i]) & 7;
            let dx = [pa.px[i].vsub(pa.px[pi0]), pa.py[i].vsub(pa.py[pi0]), pa.pz[i].vsub(pa.pz[pi0])];
            let l2 = dot3_x4(dx, dx);
            let ok_l2 = l2.vge(tol30);
            if ok_l2.movemask() == 0 {
                continue;
            }
            let ejw_v = if JACOBI { ctx.edge_jw_v[i] } else { one };
            if ok_l2.movemask() == 15 {
                let l = l2.vsqrt();
                let wi_dx = Self::apply_general_w_x4(
                    i, dx, ctx.has_web_v, ctx.has_web_bits, ctx.wi00, ctx.wi01, ctx.wi02, ctx.wi11, ctx.wi12, ctx.wi22,
                    ctx.tx_v, ctx.ty_v, ctx.tz_v, ctx.inv_a_v, ctx.d_inv_v,
                );
                let wp_dx = Self::apply_general_w_x4(
                    pi0, dx, ctx.has_web_v, ctx.has_web_bits, ctx.wi00, ctx.wi01, ctx.wi02, ctx.wi11, ctx.wi12, ctx.wi22,
                    ctx.tx_v, ctx.ty_v, ctx.tz_v, ctx.inv_a_v, ctx.d_inv_v,
                );
                let denom_dx = dot3_x4(dx, wi_dx)
                    .vadd(dot3_x4(dx, wp_dx))
                    .vadd(len_comp_v.vmul(l2));
                if denom_dx.vgt(tol24.vmul(l2)).movemask() == 15 {
                    let inv_d = one.vdiv(denom_dx);
                    let lam = l.vmul(l.vsub(ctx.t_len[i])).vmul(inv_d);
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
        pa: &mut QuadPosAcc<'_>,
    ) {
        let one = F64x4::splat(1.0);
        let tol30 = F64x4::splat(1e-30);
        let tol24 = F64x4::splat(1e-24);
        for &raw_s_idx in strut_idxs {
            let s_idx = usize::from(raw_s_idx) & 7;
            let [su, sv] = ctx.strut_uv[s_idx];
            let (ui, vi) = (usize::from(su) & 7, usize::from(sv) & 7);
            let dx = [pa.px[vi].vsub(pa.px[ui]), pa.py[vi].vsub(pa.py[ui]), pa.pz[vi].vsub(pa.pz[ui])];
            let l2 = dot3_x4(dx, dx);
            let ok_l2 = l2.vge(tol30);
            if ok_l2.movemask() == 0 {
                continue;
            }
            let jw_v = if JACOBI { ctx.strut_jw_v[s_idx] } else { one };
            if ok_l2.movemask() == 15 {
                let l = l2.vsqrt();
                let wv_dx = Self::apply_general_w_x4(
                    vi, dx, ctx.has_web_v, ctx.has_web_bits, ctx.wi00, ctx.wi01, ctx.wi02, ctx.wi11, ctx.wi12, ctx.wi22,
                    ctx.tx_v, ctx.ty_v, ctx.tz_v, ctx.inv_a_v, ctx.d_inv_v,
                );
                let wu_dx = Self::apply_general_w_x4(
                    ui, dx, ctx.has_web_v, ctx.has_web_bits, ctx.wi00, ctx.wi01, ctx.wi02, ctx.wi11, ctx.wi12, ctx.wi22,
                    ctx.tx_v, ctx.ty_v, ctx.tz_v, ctx.inv_a_v, ctx.d_inv_v,
                );
                let denom_dx = dot3_x4(dx, wv_dx)
                    .vadd(dot3_x4(dx, wu_dx))
                    .vadd(ctx.strut_comp_v[s_idx].vmul(l2));
                if denom_dx.vgt(tol24.vmul(l2)).movemask() == 15 {
                    let inv_d = one.vdiv(denom_dx);
                    let lam = l.vmul(l.vsub(ctx.strut_target_v[s_idx])).vmul(inv_d);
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

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn run_general_hinge_scalar_cold_x4<const JACOBI: bool>(
        idx_h: usize,
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut QuadPosAcc<'_>,
    ) {
        let pnx = ctx.plane_n_v[0].to_array();
        let pny = ctx.plane_n_v[1].to_array();
        let pnz = ctx.plane_n_v[2].to_array();
        let apply_w_lane = |idx: usize, lane: usize, v: [f64; 3]| -> [f64; 3] {
            if (ctx.has_web_bits[idx] & (1 << lane)) != 0 {
                let (a00, a01, a02) = (ctx.wi00[idx].lane(lane), ctx.wi01[idx].lane(lane), ctx.wi02[idx].lane(lane));
                let (a11, a12, a22) = (ctx.wi11[idx].lane(lane), ctx.wi12[idx].lane(lane), ctx.wi22[idx].lane(lane));
                [
                    a00 * v[0] + a01 * v[1] + a02 * v[2],
                    a01 * v[0] + a11 * v[1] + a12 * v[2],
                    a02 * v[0] + a12 * v[1] + a22 * v[2],
                ]
            } else {
                let t = [ctx.tx_v[idx].lane(lane), ctx.ty_v[idx].lane(lane), ctx.tz_v[idx].lane(lane)];
                let ia = ctx.inv_a_v[idx].lane(lane);
                let k = ctx.d_inv_v[idx].lane(lane) * dot3(t, v);
                [ia * v[0] + k * t[0], ia * v[1] + k * t[1], ia * v[2] + k * t[2]]
            }
        };
        for lane in 0..4 {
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
            let Some((err, [ga, gb, gc])) = hinge_gradients_mode_rot(
                xa,
                xb,
                xc,
                n_arg,
                if hg.unsigned_3d { Some(ctx.body_rots[lane]) } else { None },
                hg.target,
                hg.unsigned_3d,
            ) else {
                continue;
            };
            let wa = apply_w_lane(a, lane, ga);
            let wb = apply_w_lane(b, lane, gb);
            let wc = apply_w_lane(c, lane, gc);
            let comp = if hg.is_root_ring { 4.0 * ctx.hinge_comp } else { ctx.hinge_comp };
            let denom = dot3(ga, wa) + dot3(gb, wb) + dot3(gc, wc) + comp;
            if denom <= 1e-24 || !denom.is_finite() {
                continue;
            }
            let lam = capped_hinge_step(err, denom, wa, wb, wc);
            let s = if JACOBI { hg.jacobi_w * lam } else { lam };
            Self::commit_hinge_lane_scalar_x4::<JACOBI>(lane, a, b, c, s, wa, wb, wc, pa);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn solve_general_hinges_x4<const HINGE_MODE: u8, const JACOBI: bool>(
        hinge_idxs: &[u8],
        ctx: &GeneralSolveCtx<'_>,
        pa: &mut QuadPosAcc<'_>,
    ) {
        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let two = F64x4::splat(2.0);
        let half = F64x4::splat(0.5);
        let pi = F64x4::splat(std::f64::consts::PI);
        let half_pi = F64x4::splat(std::f64::consts::FRAC_PI_2);
        let tau = F64x4::splat(std::f64::consts::TAU);
        let neg_pi = pi.vneg();
        let cap_err = F64x4::splat(0.20);
        let tol02 = F64x4::splat(0.02);
        let tol08 = F64x4::splat(1e-8);
        let tol12 = F64x4::splat(1e-12);
        let tol18 = F64x4::splat(1e-18);
        let tol24 = F64x4::splat(1e-24);
        let tol30 = F64x4::splat(1e-30);
        let tol48 = F64x4::splat(1e-48);
        let plane_n_v = ctx.plane_n_v;
        let neg_plane_n = ctx.neg_plane_n;
        for &raw_idx in hinge_idxs {
            let idx_h = usize::from(raw_idx) & 15;
            let [ab_a, ab_b, ab_c, ab_u3d] = ctx.hg_abc[idx_h];
            let (a0, b0, c0) = (usize::from(ab_a) & 7, usize::from(ab_b) & 7, usize::from(ab_c) & 7);
            let u = [pa.px[a0].vsub(pa.px[b0]), pa.py[a0].vsub(pa.py[b0]), pa.pz[a0].vsub(pa.pz[b0])];
            let v = [pa.px[c0].vsub(pa.px[b0]), pa.py[c0].vsub(pa.py[b0]), pa.pz[c0].vsub(pa.pz[b0])];
            let u2 = dot3_x4(u, u);
            let v2 = dot3_x4(v, v);
            let u2v2 = u2.vmul(v2);
            let uv_ok = u2.vge(tol24).vand(v2.vge(tol24)).vand(u2v2.vge(tol48));
            if uv_ok.movemask() != 15 {
                Self::run_general_hinge_scalar_cold_x4::<JACOBI>(idx_h, ctx, pa);
                continue;
            }
            let is_unsigned_3d = HINGE_MODE != 0 && ab_u3d != 0;
            let target_v = ctx.hg_target_v[idx_h];
            let comp = ctx.hg_comp_v[idx_h];
            let jw_v = ctx.hg_jw_v[idx_h];

            let (err, g_a, g_b, g_c) = if !is_unsigned_3d {
                let n_arg = if ctx.use_planar_motor {
                    let flip = ctx.hg_flip_v[idx_h];
                    [
                        F64x4::vselect(flip, neg_plane_n[0], plane_n_v[0]),
                        F64x4::vselect(flip, neg_plane_n[1], plane_n_v[1]),
                        F64x4::vselect(flip, neg_plane_n[2], plane_n_v[2]),
                    ]
                } else {
                    [ctx.hg_nax_v[idx_h], ctx.hg_nay_v[idx_h], ctx.hg_naz_v[idx_h]]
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
                    let unit_mask = n2.vsub(one).vabs().vlt(tol12);
                    let n_unit = if unit_mask.movemask() == 15 {
                        n_arg
                    } else {
                        let inv_n = one.vdiv(n2.vsqrt());
                        [
                            F64x4::vselect(unit_mask, n_arg[0], n_arg[0].vmul(inv_n)),
                            F64x4::vselect(unit_mask, n_arg[1], n_arg[1].vmul(inv_n)),
                            F64x4::vselect(unit_mask, n_arg[2], n_arg[2].vmul(inv_n)),
                        ]
                    };
                    let u_nu = dot3_x4(u, n_unit);
                    let v_nu = dot3_x4(v, n_unit);
                    let u_p = [
                        u[0].vsub(u_nu.vmul(n_unit[0])),
                        u[1].vsub(u_nu.vmul(n_unit[1])),
                        u[2].vsub(u_nu.vmul(n_unit[2])),
                    ];
                    let v_p = [
                        v[0].vsub(v_nu.vmul(n_unit[0])),
                        v[1].vsub(v_nu.vmul(n_unit[1])),
                        v[2].vsub(v_nu.vmul(n_unit[2])),
                    ];
                    let u_p2 = dot3_x4(u_p, u_p);
                    let v_p2 = dot3_x4(v_p, v_p);
                    let w = cross3_x4(v, u);
                    let s = dot3_x4(n_unit, w);
                    let c = dot3_x4(u_p, v_p).vneg();
                    let as_ = s.vabs();
                    let ac_ = c.vabs();
                    let as_le_ac = as_.vle(ac_);
                    let m = F64x4::vselect(as_le_ac, ac_, as_);
                    let min_sc = F64x4::vselect(as_le_ac, as_, ac_);
                    let geom_ok = u_p2
                        .vge(tol12.vmul(u2))
                        .vand(v_p2.vge(tol12.vmul(v2)))
                        .vand(u_p2.vge(tol24))
                        .vand(v_p2.vge(tol24))
                        .vand(m.vge(tol30));
                    if geom_ok.movemask() != 15 {
                        Self::run_general_hinge_scalar_cold_x4::<JACOBI>(idx_h, ctx, pa);
                        continue;
                    }
                    let up_vp = u_p2.vmul(v_p2);
                    let inv_all = one.vdiv(up_vp.vmul(m));
                    let inv_m = up_vp.vmul(inv_all);
                    let inv_uv = m.vmul(inv_all);
                    let inv_up2 = v_p2.vmul(inv_uv);
                    let inv_vp2 = u_p2.vmul(inv_uv);
                    let at = fast_atan_01_x4(min_sc.vmul(inv_m).vclamp01());
                    let alpha = F64x4::vselect(as_le_ac, at, half_pi.vsub(at));
                    let beta = F64x4::vselect(c.vlt(zero), pi.vsub(alpha), alpha);
                    let phi = F64x4::vselect(s.vlt(zero), beta.vneg(), beta);
                    let err0 = phi.vsub(target_v);
                    let err = F64x4::vselect(
                        err0.vgt(pi),
                        err0.vsub(tau),
                        F64x4::vselect(err0.vlt(neg_pi), err0.vadd(tau), err0),
                    );
                    let nu = cross3_x4(n_unit, u);
                    let nv = cross3_x4(n_unit, v);
                    let ga = [
                        nu[0].vneg().vmul(inv_up2),
                        nu[1].vneg().vmul(inv_up2),
                        nu[2].vneg().vmul(inv_up2),
                    ];
                    let gc = [nv[0].vmul(inv_vp2), nv[1].vmul(inv_vp2), nv[2].vmul(inv_vp2)];
                    let gb = [
                        ga[0].vadd(gc[0]).vneg(),
                        ga[1].vadd(gc[1]).vneg(),
                        ga[2].vadd(gc[2]).vneg(),
                    ];
                    (err, ga, gb, gc)
                } else if pm == 0 {
                    let uv_dot = dot3_x4(u, v).vneg();
                    let w = cross3_x4(v, u);
                    let w2 = dot3_x4(w, w);
                    if w2.vle(tol08.vmul(u2v2)).movemask() != 0 {
                        Self::run_general_hinge_scalar_cold_x4::<JACOBI>(idx_h, ctx, pa);
                        continue;
                    }
                    let w_len = w2.vsqrt();
                    let lu_lv = u2v2.vsqrt();
                    let uv_ge0 = uv_dot.vge(zero);
                    let denom_t = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
                    let w_u2v2 = w_len.vmul(u2v2);
                    let inv_all = one.vdiv(w_u2v2.vmul(denom_t));
                    let inv_w_uv = denom_t.vmul(inv_all);
                    let inv_dt = w_u2v2.vmul(inv_all);
                    let inv_w = u2v2.vmul(inv_w_uv);
                    let w_inv_uv = w_len.vmul(inv_w_uv);
                    let inv_u2 = v2.vmul(w_inv_uv);
                    let inv_v2 = u2.vmul(w_inv_uv);
                    let b_hat = [w[0].vmul(inv_w), w[1].vmul(inv_w), w[2].vmul(inv_w)];
                    let t_arg = w_len.vmul(inv_dt).vclamp01();
                    let theta_p = two.vmul(fast_atan_01_x4(t_arg));
                    let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                    let bh_dot_n = dot3_x4(b_hat, n_arg);
                    let oop = uv_dot
                        .vgt(zero)
                        .vand(w2.vlt(tol02.vmul(u2v2)))
                        .vand(bh_dot_n.vabs().vlt(half));
                    if oop.movemask() != 0 {
                        Self::run_general_hinge_scalar_cold_x4::<JACOBI>(idx_h, ctx, pa);
                        continue;
                    }
                    let err = theta.vsub(target_v.vmul(bh_dot_n));
                    let ca = cross3_x4(b_hat, u);
                    let cc = cross3_x4(b_hat, v);
                    let ga = [
                        ca[0].vneg().vmul(inv_u2),
                        ca[1].vneg().vmul(inv_u2),
                        ca[2].vneg().vmul(inv_u2),
                    ];
                    let gc = [cc[0].vmul(inv_v2), cc[1].vmul(inv_v2), cc[2].vmul(inv_v2)];
                    let gb = [
                        ga[0].vadd(gc[0]).vneg(),
                        ga[1].vadd(gc[1]).vneg(),
                        ga[2].vadd(gc[2]).vneg(),
                    ];
                    (err, ga, gb, gc)
                } else {
                    Self::run_general_hinge_scalar_cold_x4::<JACOBI>(idx_h, ctx, pa);
                    continue;
                }
            } else {
                let uv_dot = dot3_x4(u, v).vneg();
                let w = cross3_x4(v, u);
                let w2 = dot3_x4(w, w);
                if w2.vle(tol08.vmul(u2v2)).movemask() != 0 {
                    Self::run_general_hinge_scalar_cold_x4::<JACOBI>(idx_h, ctx, pa);
                    continue;
                }
                let w_len = w2.vsqrt();
                let lu_lv = u2v2.vsqrt();
                let uv_ge0 = uv_dot.vge(zero);
                let denom_t = F64x4::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
                let w_u2v2 = w_len.vmul(u2v2);
                let inv_all = one.vdiv(w_u2v2.vmul(denom_t));
                let inv_w_uv = denom_t.vmul(inv_all);
                let inv_dt = w_u2v2.vmul(inv_all);
                let inv_w = u2v2.vmul(inv_w_uv);
                let w_inv_uv = w_len.vmul(inv_w_uv);
                let inv_u2 = v2.vmul(w_inv_uv);
                let inv_v2 = u2.vmul(w_inv_uv);
                let b_hat = [w[0].vmul(inv_w), w[1].vmul(inv_w), w[2].vmul(inv_w)];
                let t_arg = w_len.vmul(inv_dt).vclamp01();
                let theta_p = two.vmul(fast_atan_01_x4(t_arg));
                let theta = F64x4::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                let err = theta.vsub(target_v);
                let ca = cross3_x4(b_hat, u);
                let cc = cross3_x4(b_hat, v);
                let ga = [
                    ca[0].vneg().vmul(inv_u2),
                    ca[1].vneg().vmul(inv_u2),
                    ca[2].vneg().vmul(inv_u2),
                ];
                let gc = [cc[0].vmul(inv_v2), cc[1].vmul(inv_v2), cc[2].vmul(inv_v2)];
                let gb = [
                    ga[0].vadd(gc[0]).vneg(),
                    ga[1].vadd(gc[1]).vneg(),
                    ga[2].vadd(gc[2]).vneg(),
                ];
                (err, ga, gb, gc)
            };

            let wa = Self::apply_general_w_x4(
                a0, g_a, ctx.has_web_v, ctx.has_web_bits, ctx.wi00, ctx.wi01, ctx.wi02, ctx.wi11, ctx.wi12, ctx.wi22,
                ctx.tx_v, ctx.ty_v, ctx.tz_v, ctx.inv_a_v, ctx.d_inv_v,
            );
            let wb = Self::apply_general_w_x4(
                b0, g_b, ctx.has_web_v, ctx.has_web_bits, ctx.wi00, ctx.wi01, ctx.wi02, ctx.wi11, ctx.wi12, ctx.wi22,
                ctx.tx_v, ctx.ty_v, ctx.tz_v, ctx.inv_a_v, ctx.d_inv_v,
            );
            let wc = Self::apply_general_w_x4(
                c0, g_c, ctx.has_web_v, ctx.has_web_bits, ctx.wi00, ctx.wi01, ctx.wi02, ctx.wi11, ctx.wi12, ctx.wi22,
                ctx.tx_v, ctx.ty_v, ctx.tz_v, ctx.inv_a_v, ctx.d_inv_v,
            );
            let denom = dot3_x4(g_a, wa)
                .vadd(dot3_x4(g_b, wb))
                .vadd(dot3_x4(g_c, wc))
                .vadd(comp);
            let denom_ok = denom.vgt(tol24).vand(denom.vis_finite());
            if denom_ok.movemask() != 15 {
                Self::run_general_hinge_scalar_cold_x4::<JACOBI>(idx_h, ctx, pa);
                continue;
            }
            let inv_dm = one.vdiv(denom);
            let raw_lt = err.vneg().vmul(inv_dm);
            let need_cap = err.vabs().vgt(cap_err);
            let lam = if need_cap.movemask() != 0 {
                cap_hinge_step_x4(raw_lt, wa, wb, wc, need_cap)
            } else {
                raw_lt
            };
            let s = if JACOBI { jw_v.vmul(lam) } else { lam };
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
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn eval_general_web_mass_and_forces_x4(
        n: usize,
        webs0: &[[u8; 3]],
        px: &[F64x4; INLINE_NODES],
        py: &[F64x4; INLINE_NODES],
        pz: &[F64x4; INLINE_NODES],
        vx: &[F64x4; INLINE_NODES],
        vy: &[F64x4; INLINE_NODES],
        vz: &[F64x4; INLINE_NODES],
        mi_v: &[F64x4; INLINE_NODES],
        tx_v: &[F64x4; INLINE_NODES],
        ty_v: &[F64x4; INLINE_NODES],
        tz_v: &[F64x4; INLINE_NODES],
        base_alpha_v: &[F64x4; INLINE_NODES],
        base_diff_v: &[F64x4; INLINE_NODES],
        flow_vx: F64x4,
        flow_vy: F64x4,
        flow_vz: F64x4,
        rho_tri_v: F64x4,
        half_inv_hv: F64x4,
        has_web_v: &mut [F64x4; INLINE_NODES],
        has_web_bits: &mut [u8; INLINE_NODES],
        wi00: &mut [F64x4; INLINE_NODES],
        wi01: &mut [F64x4; INLINE_NODES],
        wi02: &mut [F64x4; INLINE_NODES],
        wi11: &mut [F64x4; INLINE_NODES],
        wi12: &mut [F64x4; INLINE_NODES],
        wi22: &mut [F64x4; INLINE_NODES],
        m00: &mut [F64x4; INLINE_NODES],
        m01: &mut [F64x4; INLINE_NODES],
        m02: &mut [F64x4; INLINE_NODES],
        m11: &mut [F64x4; INLINE_NODES],
        m12: &mut [F64x4; INLINE_NODES],
        m22: &mut [F64x4; INLINE_NODES],
        fx_v: &mut [F64x4; INLINE_NODES],
        fy_v: &mut [F64x4; INLINE_NODES],
        fz_v: &mut [F64x4; INLINE_NODES],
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
        let tol30 = F64x4::splat(1e-30);
        let tol32 = F64x4::splat(1e-32);

        let mut web_geom_v: [(u8, u8, u8, F64x4, F64x4, [F64x4; 3]); INLINE_WEBS] =
            [(0, 0, 0, zero, zero, [zero; 3]); INLINE_WEBS];

        for i in 0..n {
            has_web_v[i] = zero;
            let (tx, ty, tz) = (tx_v[i], ty_v[i], tz_v[i]);
            let diff = base_diff_v[i];
            let alpha = base_alpha_v[i];
            let d0 = diff.vmul(tx);
            let d1 = diff.vmul(ty);
            m00[i] = alpha.vadd(d0.vmul(tx));
            m01[i] = d0.vmul(ty);
            m02[i] = d0.vmul(tz);
            m11[i] = alpha.vadd(d1.vmul(ty));
            m12[i] = d1.vmul(tz);
            m22[i] = alpha.vadd(diff.vmul(tz).vmul(tz));
        }
        let mut n_wg_v = 0usize;
        for &[ia, ib, ic] in webs0 {
            let (a, b, c) = (usize::from(ia) & 7, usize::from(ib) & 7, usize::from(ic) & 7);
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
            let added_scale = third.vmul(rho_tri_v).vmul(area).vmul(area.vsqrt());
            let s0 = added_scale.vmul(normal[0]);
            let s1 = added_scale.vmul(normal[1]);
            let d00 = s0.vmul(normal[0]);
            let d01 = s0.vmul(normal[1]);
            let d02 = s0.vmul(normal[2]);
            let d11 = s1.vmul(normal[1]);
            let d12 = s1.vmul(normal[2]);
            let d22 = added_scale.vmul(normal[2]).vmul(normal[2]);
            for idx in [a, b, c] {
                m00[idx] = F64x4::vselect(valid, m00[idx].vadd(d00), m00[idx]);
                m01[idx] = F64x4::vselect(valid, m01[idx].vadd(d01), m01[idx]);
                m02[idx] = F64x4::vselect(valid, m02[idx].vadd(d02), m02[idx]);
                m11[idx] = F64x4::vselect(valid, m11[idx].vadd(d11), m11[idx]);
                m12[idx] = F64x4::vselect(valid, m12[idx].vadd(d12), m12[idx]);
                m22[idx] = F64x4::vselect(valid, m22[idx].vadd(d22), m22[idx]);
                has_web_v[idx] = has_web_v[idx].vor(valid);
            }
            if n_wg_v < web_geom_v.len() {
                web_geom_v[n_wg_v] = (ia, ib, ic, valid, area, normal);
                n_wg_v += 1;
            }
        }
        for i in 0..n {
            let hw_b = has_web_v[i].movemask() as u8;
            has_web_bits[i] = hw_b;
            if hw_b != 0 {
                let (a00, a01, a02) = (m00[i], m01[i], m02[i]);
                let (a11, a12, a22) = (m11[i], m12[i], m22[i]);
                let c00 = a11.vmul(a22).vsub(a12.vmul(a12));
                let c01 = a02.vmul(a12).vsub(a01.vmul(a22));
                let c02 = a01.vmul(a12).vsub(a11.vmul(a02));
                let det = a00.vmul(c00).vadd(a01.vmul(c01)).vadd(a02.vmul(c02));
                let det_ok = det.vgt(tol30).vand(det.vis_finite());
                let inv = F64x4::vselect(det_ok, one.vdiv(F64x4::vselect(det_ok, det, one)), zero);
                let c11 = a00.vmul(a22).vsub(a02.vmul(a02));
                let c12 = a01.vmul(a02).vsub(a00.vmul(a12));
                let c22 = a00.vmul(a11).vsub(a01.vmul(a01));
                wi00[i] = F64x4::vselect(det_ok, c00.vmul(inv), zero);
                wi01[i] = F64x4::vselect(det_ok, c01.vmul(inv), zero);
                wi02[i] = F64x4::vselect(det_ok, c02.vmul(inv), zero);
                wi11[i] = F64x4::vselect(det_ok, c11.vmul(inv), zero);
                wi12[i] = F64x4::vselect(det_ok, c12.vmul(inv), zero);
                wi22[i] = F64x4::vselect(det_ok, c22.vmul(inv), zero);
            }
            fx_v[i] = zero;
            fy_v[i] = zero;
            fz_v[i] = zero;
        }
        for &(ia, ib, ic, valid, area, normal) in &web_geom_v[..n_wg_v] {
            let (a, b, c) = (usize::from(ia) & 7, usize::from(ib) & 7, usize::from(ic) & 7);
            let v_rel = [
                vx[a].vadd(vx[b]).vadd(vx[c]).vsub(flow_vx).vsub(flow_vx).vsub(flow_vx).vmul(third),
                vy[a].vadd(vy[b]).vadd(vy[c]).vsub(flow_vy).vsub(flow_vy).vsub(flow_vy).vmul(third),
                vz[a].vadd(vz[b]).vadd(vz[c]).vsub(flow_vz).vsub(flow_vz).vsub(flow_vz).vmul(third),
            ];
            let speed2 = dot3_x4(v_rel, v_rel);
            let active = valid.vand(speed2.vgt(tol18));
            if active.movemask() == 0 {
                continue;
            }
            let safe_sp2 = F64x4::vselect(active, speed2, one);
            let speed = safe_sp2.vsqrt();
            let inv_sp = one.vdiv(speed);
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
            let f_mag_cap = mi_v[a].vadd(mi_v[b]).vadd(mi_v[c]).vmul(speed).vmul(half_inv_hv);
            let f_norm2 = dot3_x4(f_tot, f_tot);
            let cap_trip = f_norm2.vgt(f_mag_cap.vmul(f_mag_cap)).vand(f_norm2.vgt(tol24));
            let safe_fn2 = F64x4::vselect(cap_trip, f_norm2, one);
            let scale = F64x4::vselect(cap_trip, f_mag_cap.vdiv(safe_fn2.vsqrt()), one);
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

    /// 0-ULP 4-wide AVX2 general solver for dry-land/aerial and submerged webbed (`n_webs > 0`) bodies,
    /// preserving exact 3x3 symmetric `normal * normal^T` fluid-added mass tensors and exact
    /// scalar `hinge_gradients_mode_rot` / `apply_general_w` / sub-step RFT drag ordering.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn step_3d_general_air_web_quad_impl_avx2<
        const HINGE_MODE: u8,
        const USE_AIR: bool,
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
        let (rho0, mu0, flow0) = if USE_AIR {
            (env0.air.rho, env0.air.mu, env0.wind)
        } else {
            (env0.water.rho, env0.water.mu, env0.current)
        };
        let (rho1, mu1, flow1) = if USE_AIR {
            (env1.air.rho, env1.air.mu, env1.wind)
        } else {
            (env1.water.rho, env1.water.mu, env1.current)
        };
        let (rho2, mu2, flow2) = if USE_AIR {
            (env2.air.rho, env2.air.mu, env2.wind)
        } else {
            (env2.water.rho, env2.water.mu, env2.current)
        };
        let (rho3, mu3, flow3) = if USE_AIR {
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
        let any_hydro0 = c_mut0.any_hydro;
        let any_hydro1 = c_mut1.any_hydro;
        let any_hydro2 = c_mut2.any_hydro;
        let any_hydro3 = c_mut3.any_hydro;
        if c_mut0.fluid_key != fkey0 || any_hydro0 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut0, rad0, n, fkey0, rho0, mu0, h);
        }
        if c_mut1.fluid_key != fkey1 || any_hydro1 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut1, rad1, n, fkey1, rho1, mu1, h);
        }
        if c_mut2.fluid_key != fkey2 || any_hydro2 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut2, rad2, n, fkey2, rho2, mu2, h);
        }
        if c_mut3.fluid_key != fkey3 || any_hydro3 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut3, rad3, n, fkey3, rho3, mu3, h);
        }

        let zero = F64x4::splat(0.0);
        let one = F64x4::splat(1.0);
        let half = F64x4::splat(0.5);
        let third = F64x4::splat(1.0 / 3.0);
        let rest_3d = HINGE_MODE == 1;
        debug_assert_eq!(rest_3d, c_mut0.has_3d_rest);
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
        let rest_fwds = [c_mut0.rest_fwd, c_mut1.rest_fwd, c_mut2.rest_fwd, c_mut3.rest_fwd];

        let mut hg_abc = [[0u8; 4]; MAX_PAIR_HINGES];
        let mut hg_nax_v = [zero; MAX_PAIR_HINGES];
        let mut hg_nay_v = [zero; MAX_PAIR_HINGES];
        let mut hg_naz_v = [zero; MAX_PAIR_HINGES];
        let mut hg_target_v = [zero; MAX_PAIR_HINGES];
        let mut hg_comp_v = [zero; MAX_PAIR_HINGES];
        let mut hg_jw_v = [one; MAX_PAIR_HINGES];
        let n_h = Self::pack_hinges_cpg_x4::<HINGE_MODE>(
            [&mut *c_mut0, &mut *c_mut1, &mut *c_mut2, &mut *c_mut3],
            cpg_sc0, cpg_sc1, cpg_sc2, cpg_sc3, turn0, turn1, turn2, turn3,
            e1_v, e2_v, n0_v, hinge_comp,
            &mut hg_abc, &mut hg_nax_v, &mut hg_nay_v, &mut hg_naz_v,
            &mut hg_target_v, &mut hg_comp_v, &mut hg_jw_v,
        );

        let hv = F64x4::splat(h);
        let inv_hv = F64x4::splat(inv_h);
        let inv_h2v = F64x4::splat(inv_h2);
        let len_comp_v = F64x4::splat(len_comp);
        let inv_mt_v = F64x4::new(inv_mts[0], inv_mts[1], inv_mts[2], inv_mts[3]);
        let flow_vx = F64x4::new(flow0[0], flow1[0], flow2[0], flow3[0]);
        let flow_vy = F64x4::new(flow0[1], flow1[1], flow2[1], flow3[1]);
        let flow_vz = F64x4::new(flow0[2], flow1[2], flow2[2], flow3[2]);
        let rho_v = F64x4::new(rho0, rho1, rho2, rho3);
        let rho_tri_v = rho_v.vadd(rho_v).vadd(rho_v).vmul(third);
        let half_rho_v = half.vmul(rho_v);
        let cd_par_v = F64x4::splat(CD_PAR);
        let cd_perp_v = F64x4::splat(CD_PERP);

        let mut px = [zero; INLINE_NODES];
        let mut py = [zero; INLINE_NODES];
        let mut pz = [zero; INLINE_NODES];
        let mut old_px = [zero; INLINE_NODES];
        let mut old_py = [zero; INLINE_NODES];
        let mut old_pz = [zero; INLINE_NODES];
        let mut vx = [zero; INLINE_NODES];
        let mut vy = [zero; INLINE_NODES];
        let mut vz = [zero; INLINE_NODES];
        let mut mi_v = [zero; INLINE_NODES];
        let mut t_len = [zero; INLINE_NODES];
        let mut buoy_z_v = [zero; INLINE_NODES];
        let mut z_floor_v = [zero; INLINE_NODES];
        let mut r_cur_v = [zero; INLINE_NODES];
        let mut edge_jw_v = [one; INLINE_NODES];

        let mut base_inv_a_v = [zero; INLINE_NODES];
        let mut base_d_inv_v = [zero; INLINE_NODES];
        let mut base_alpha_v = [zero; INLINE_NODES];
        let mut base_diff_v = [zero; INLINE_NODES];
        let mut area_v = [zero; INLINE_NODES];
        let mut c_par_v = [zero; INLINE_NODES];
        let mut c_perp_v = [zero; INLINE_NODES];

        let mut const_buoy0 = 0.0;
        let mut const_buoy1 = 0.0;
        let mut const_buoy2 = 0.0;
        let mut const_buoy3 = 0.0;
        let (mut bx_v, mut by_v, mut bz_v) = (zero, zero, zero);

        {
            let hot0 = c_mut0.hot_nodes_slice();
            let cold0 = c_mut0.cold_nodes_slice();
            let hot1 = c_mut1.hot_nodes_slice();
            let cold1 = c_mut1.cold_nodes_slice();
            let hot2 = c_mut2.hot_nodes_slice();
            let cold2 = c_mut2.cold_nodes_slice();
            let hot3 = c_mut3.hot_nodes_slice();
            let cold3 = c_mut3.cold_nodes_slice();
            assert!(
                hot0.len() >= n && cold0.len() >= n
                    && hot1.len() >= n && cold1.len() >= n
                    && hot2.len() >= n && cold2.len() >= n
                    && hot3.len() >= n && cold3.len() >= n
                    && c_mut0.n_webs <= INLINE_WEBS
                    && c_mut0.n_struts <= INLINE_STRUTS
            );
            for &[ia, ib, ic] in c_mut0.webs_slice() {
                assert!(
                    usize::from(ia) < INLINE_NODES
                        && usize::from(ib) < INLINE_NODES
                        && usize::from(ic) < INLINE_NODES
                );
            }
            let n_jac_e_init = usize::from(c_mut0.n_jac_e);
            if n_jac_e_init > 0 {
                for &raw_i in &c_mut0.jac_e_inline[..n_jac_e_init] {
                    let i = usize::from(raw_i) & 7;
                    edge_jw_v[i] = F64x4::new(
                        hot0[i].edge_jacobi_w,
                        hot1[i].edge_jacobi_w,
                        hot2[i].edge_jacobi_w,
                        hot3[i].edge_jacobi_w,
                    );
                }
            }
            for i in 0..n {
                let (hn0, cn0) = (&hot0[i], &cold0[i]);
                let (hn1, cn1) = (&hot1[i], &cold1[i]);
                let (hn2, cn2) = (&hot2[i], &cold2[i]);
                let (hn3, cn3) = (&hot3[i], &cold3[i]);
                let px_i = F64x4::new(pos0[i][0], pos1[i][0], pos2[i][0], pos3[i][0]);
                let py_i = F64x4::new(pos0[i][1], pos1[i][1], pos2[i][1], pos3[i][1]);
                let pz_i = F64x4::new(pos0[i][2], pos1[i][2], pos2[i][2], pos3[i][2]);
                px[i] = px_i;
                py[i] = py_i;
                pz[i] = pz_i;
                vx[i] = F64x4::new(vel0[i][0], vel1[i][0], vel2[i][0], vel3[i][0]);
                vy[i] = F64x4::new(vel0[i][1], vel1[i][1], vel2[i][1], vel3[i][1]);
                vz[i] = F64x4::new(vel0[i][2], vel1[i][2], vel2[i][2], vel3[i][2]);
                let mi = F64x4::new(hn0.mi, hn1.mi, hn2.mi, hn3.mi);
                mi_v[i] = mi;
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
                t_len[i] = F64x4::new(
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
                let n0_p = prep_cached(hn0, cn0, rho0, env0.gravity_ms2);
                let n1_p = prep_cached(hn1, cn1, rho1, env1.gravity_ms2);
                let n2_p = prep_cached(hn2, cn2, rho2, env2.gravity_ms2);
                let n3_p = prep_cached(hn3, cn3, rho3, env3.gravity_ms2);
                c_par_v[i] = F64x4::new(cn0.c_par, cn1.c_par, cn2.c_par, cn3.c_par);
                c_perp_v[i] = F64x4::new(cn0.c_perp, cn1.c_perp, cn2.c_perp, cn3.c_perp);
                area_v[i] = F64x4::new(cn0.area, cn1.area, cn2.area, cn3.area);
                base_alpha_v[i] = F64x4::new(n0_p.0, n1_p.0, n2_p.0, n3_p.0);
                base_diff_v[i] = F64x4::new(n0_p.1, n1_p.1, n2_p.1, n3_p.1);
                base_inv_a_v[i] = F64x4::new(hn0.inv_a, hn1.inv_a, hn2.inv_a, hn3.inv_a);
                base_d_inv_v[i] = F64x4::new(hn0.d_inv, hn1.d_inv, hn2.d_inv, hn3.d_inv);
                const_buoy0 += n0_p.2;
                const_buoy1 += n1_p.2;
                const_buoy2 += n2_p.2;
                const_buoy3 += n3_p.2;
                buoy_z_v[i] = F64x4::new(n0_p.3, n1_p.3, n2_p.3, n3_p.3);

                let (r0_i, r1_i, r2_i, r3_i) = (rad0[i], rad1[i], rad2[i], rad3[i]);
                r_cur_v[i] = F64x4::new(r0_i, r1_i, r2_i, r3_i);
                z_floor_v[i] = F64x4::new(
                    env0.ground_z_m + r0_i,
                    env1.ground_z_m + r1_i,
                    env2.ground_z_m + r2_i,
                    env3.ground_z_m + r3_i,
                );
            }
        }

        let n_s = c_mut0.n_struts;
        let mut strut_jw_v = [one; INLINE_STRUTS];
        let mut strut_target_v = [zero; INLINE_STRUTS];
        let mut strut_comp_v = [zero; INLINE_STRUTS];
        if n_s > 0 {
            Self::pack_struts_quad_x4(
                n,
                n_s,
                strut_comp,
                [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                &t_len,
                &mut strut_jw_v,
                &mut strut_target_v,
                &mut strut_comp_v,
            );
        }

        let init_ge = [*ge0, *ge1, *ge2, *ge3];
        let init_sc = [*sc0, *sc1, *sc2, *sc3];
        let init_nf = [*nf0, *nf1, *nf2, *nf3];
        let sea_v = F64x4::new(env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m);
        let sea_fin_v = sea_v.vis_finite();
        let z_ceil_inf_v = [F64x4::splat(f64::INFINITY); INLINE_NODES];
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
        let tol15 = F64x4::splat(1e-15);
        let d2_cap = F64x4::splat(0.00015625);
        let half_inv_hv = F64x4::splat(0.5 * inv_h);

        let mut all_pz_fin = zero.vge(zero);
        let mut any_pen = zero;
        for i in 0..n {
            let pzi = pz[i];
            let zf = z_floor_v[i];
            all_pz_fin = all_pz_fin.vand(pzi.vis_finite());
            any_pen = any_pen.vor(zf.vis_finite().vand(pzi.vlt(zf)));
        }
        let m_pen = all_pz_fin.vand(any_pen).movemask();
        if m_pen != 0 {
            let _ = Self::exact_rigid_floor_lift_x4_cold(n, m_pen, &mut pz, &z_floor_v);
        }

        let mut tx_v = [zero; INLINE_NODES];
        let mut ty_v = [zero; INLINE_NODES];
        let mut tz_v = [one; INLINE_NODES];
        let mut wi00 = [zero; INLINE_NODES];
        let mut wi01 = [zero; INLINE_NODES];
        let mut wi02 = [zero; INLINE_NODES];
        let mut wi11 = [zero; INLINE_NODES];
        let mut wi12 = [zero; INLINE_NODES];
        let mut wi22 = [zero; INLINE_NODES];
        let mut m00 = [zero; INLINE_NODES];
        let mut m01 = [zero; INLINE_NODES];
        let mut m02 = [zero; INLINE_NODES];
        let mut m11 = [zero; INLINE_NODES];
        let mut m12 = [zero; INLINE_NODES];
        let mut m22 = [zero; INLINE_NODES];
        let mut fx_v = [zero; INLINE_NODES];
        let mut fy_v = [zero; INLINE_NODES];
        let mut fz_v = [zero; INLINE_NODES];
        let mut has_web_v = [zero; INLINE_NODES];
        let mut has_web_bits = [0u8; INLINE_NODES];
        let mut acc_x = [zero; INLINE_NODES];
        let mut acc_y = [zero; INLINE_NODES];
        let mut acc_z = [zero; INLINE_NODES];
        let mut hg_flip_v = [zero; MAX_PAIR_HINGES];
        let mut last_normals = [0.0f64; 4];
        let mut fallback_mask = 0i32;

        {
            let hot0 = c_mut0.hot_nodes_slice();
            let cold0 = c_mut0.cold_nodes_slice();
            let hh0 = c_mut0.hot_hinges_slice();
            let webs0 = c_mut0.webs_slice();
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
            let n_gs_e = usize::from(c_mut0.n_gs_e);
            let n_jac_e = usize::from(c_mut0.n_jac_e);
            let n_gs_h = usize::from(c_mut0.n_gs_h);
            let n_jac_h = usize::from(c_mut0.n_jac_h);
            let n_gs_s = usize::from(c_mut0.n_gs_s);
            let n_jac_s = usize::from(c_mut0.n_jac_s);
            let parent_arr = &c_mut0.parent_inline;
            let gs_e = &c_mut0.gs_e_inline[..n_gs_e];
            let gs_e_rev = &c_mut0.gs_e_rev_inline[..n_gs_e];
            let jac_e = &c_mut0.jac_e_inline[..n_jac_e];
            let gs_h = &c_mut0.gs_h_inline[..n_gs_h];
            let gs_h_rev = &c_mut0.gs_h_rev_inline[..n_gs_h];
            let jac_h = &c_mut0.jac_h_inline[..n_jac_h];
            let gs_s = &c_mut0.gs_s_inline[..n_gs_s];
            let gs_s_rev = &c_mut0.gs_s_rev_inline[..n_gs_s];
            let jac_s = &c_mut0.jac_s_inline[..n_jac_s];
            let strut_uv = &c_mut0.strut_uv_inline;

            for _sub in 0..N_SUB {
                for i in 0..n {
                    let pz_i = pz[i];
                    let r_i = r_cur_v[i];
                    let fin_r_ok = r_i.vis_finite().vand(r_i.vgt(tol12)).vand(pz_i.vis_finite()).movemask();
                    let sl_bad = if USE_AIR {
                        sea_fin_v
                            .vand(sea_v.vsub(pz_i).vgt(r_i.vneg()).vor(pz_i.vsub(r_i).vle(sea_v)))
                            .movemask()
                    } else {
                        (!sea_fin_v.vand(pz_i.vadd(r_i).vlt(sea_v)).movemask()) & 15
                    };
                    fallback_mask |= ((!fin_r_ok) | sl_bad) & 15;
                }
                if (fallback_mask & 15) == 15 {
                    break;
                }
                last_normals = [0.0; 4];
                for i in 0..n {
                    old_px[i] = px[i];
                    old_py[i] = py[i];
                    old_pz[i] = pz[i];
                }

                Self::resolve_substep_tangents_x4(
                    n, parent_arr, &px, &py, &pz, hots, colds, body_rots, &mut tx_v, &mut ty_v, &mut tz_v,
                );

                Self::eval_general_web_mass_and_forces_x4(
                    n, webs0, &px, &py, &pz, &vx, &vy, &vz, &mi_v, &tx_v, &ty_v, &tz_v,
                    &base_alpha_v, &base_diff_v,
                    flow_vx, flow_vy, flow_vz, rho_tri_v, half_inv_hv,
                    &mut has_web_v, &mut has_web_bits,
                    &mut wi00, &mut wi01, &mut wi02, &mut wi11, &mut wi12, &mut wi22,
                    &mut m00, &mut m01, &mut m02, &mut m11, &mut m12, &mut m22,
                    &mut fx_v, &mut fy_v, &mut fz_v,
                );

            let tol30 = F64x4::splat(1e-30);
            for i in 0..n {
                let (tx, ty, tz) = (tx_v[i], ty_v[i], tz_v[i]);
                let fz_tot = F64x4::vselect(has_grav_mask, fz_v[i].vadd(buoy_z_v[i]), fz_v[i]);
                let (h_fx, h_fy, h_fz) = (fx_v[i].vmul(hv), fy_v[i].vmul(hv), fz_tot.vmul(hv));
                let dv_ext = Self::apply_general_w_x4(
                    i,
                    [h_fx, h_fy, h_fz],
                    &has_web_v, &has_web_bits, &wi00, &wi01, &wi02, &wi11, &wi12, &wi22,
                    &tx_v, &ty_v, &tz_v, &base_inv_a_v, &base_d_inv_v,
                );
                let vxi = vx[i].vadd(dv_ext[0]);
                let vyi = vy[i].vadd(dv_ext[1]);
                let vzi = vz[i].vadd(dv_ext[2]);
                let rx = vxi.vsub(flow_vx);
                let ry = vyi.vsub(flow_vy);
                let rz = vzi.vsub(flow_vz);
                let v_par_s = dot3_x4([rx, ry, rz], [tx, ty, tz]);
                let (vpx, vpy, vpz) = (v_par_s.vmul(tx), v_par_s.vmul(ty), v_par_s.vmul(tz));
                let (ppx, ppy, ppz) = (rx.vsub(vpx), ry.vsub(vpy), rz.vsub(vpz));
                let sp_par = v_par_s.vabs();
                let vp2 = dot3_x4([ppx, ppy, ppz], [ppx, ppy, ppz]);
                let sp_perp = F64x4::vselect(vp2.vgt(zero), vp2.vsqrt(), zero);
                let area = area_v[i];
                let h_ra = half_rho_v.vmul(area);
                let c_par_i = c_par_v[i];
                let c_perp_i = c_perp_v[i];
                let q_par = h_ra.vmul(cd_par_v).vmul(sp_par);
                let q_perp = h_ra.vmul(cd_perp_v).vmul(sp_perp);
                let r0x = vx[i].vsub(flow_vx);
                let r0y = vy[i].vsub(flow_vy);
                let r0z = vz[i].vsub(flow_vz);
                let v0_par_s = dot3_x4([r0x, r0y, r0z], [tx, ty, tz]);
                let (v0px, v0py, v0pz) = (v0_par_s.vmul(tx), v0_par_s.vmul(ty), v0_par_s.vmul(tz));
                let (pp0x, pp0y, pp0z) = (r0x.vsub(v0px), r0y.vsub(v0py), r0z.vsub(v0pz));
                let (a00, a01, a02) = (m00[i], m01[i], m02[i]);
                let (a11, a12, a22) = (m11[i], m12[i], m22[i]);
                let me0 = a00.vmul(r0x).vadd(a01.vmul(r0y)).vadd(a02.vmul(r0z));
                let me1 = a01.vmul(r0x).vadd(a11.vmul(r0y)).vadd(a12.vmul(r0z));
                let me2 = a02.vmul(r0x).vadd(a12.vmul(r0y)).vadd(a22.vmul(r0z));
                let hc_par = hv.vmul(c_par_i);
                let hc_perp = hv.vmul(c_perp_i);
                let rhs0 = me0.vsub(hc_par.vmul(v0px).vadd(hc_perp.vmul(pp0x))).vadd(h_fx);
                let rhs1 = me1.vsub(hc_par.vmul(v0py).vadd(hc_perp.vmul(pp0y))).vadd(h_fy);
                let rhs2 = me2.vsub(hc_par.vmul(v0pz).vadd(hc_perp.vmul(pp0z))).vadd(h_fz);
                let hq_par = hv.vmul(q_par);
                let hq_perp = hv.vmul(q_perp);
                let dq = hq_par.vsub(hq_perp);
                let s0 = dq.vmul(tx);
                let s1 = dq.vmul(ty);
                let d00 = a00.vadd(hq_perp).vadd(s0.vmul(tx));
                let d01 = a01.vadd(s0.vmul(ty));
                let d02 = a02.vadd(s0.vmul(tz));
                let d11 = a11.vadd(hq_perp).vadd(s1.vmul(ty));
                let d12 = a12.vadd(s1.vmul(tz));
                let d22 = a22.vadd(hq_perp).vadd(dq.vmul(tz).vmul(tz));
                let c00 = d11.vmul(d22).vsub(d12.vmul(d12));
                let c01 = d02.vmul(d12).vsub(d01.vmul(d22));
                let c02 = d01.vmul(d12).vsub(d11.vmul(d02));
                let det = d00.vmul(c00).vadd(d01.vmul(c01)).vadd(d02.vmul(c02));
                let det_ok = det.vgt(tol30).vand(det.vis_finite());
                let inv = F64x4::vselect(det_ok, one.vdiv(F64x4::vselect(det_ok, det, one)), zero);
                let c11 = d00.vmul(d22).vsub(d02.vmul(d02));
                let c12 = d01.vmul(d02).vsub(d00.vmul(d12));
                let c22 = d00.vmul(d11).vsub(d01.vmul(d01));
                let i00 = F64x4::vselect(det_ok, c00.vmul(inv), zero);
                let i01 = F64x4::vselect(det_ok, c01.vmul(inv), zero);
                let i02 = F64x4::vselect(det_ok, c02.vmul(inv), zero);
                let i11 = F64x4::vselect(det_ok, c11.vmul(inv), zero);
                let i12 = F64x4::vselect(det_ok, c12.vmul(inv), zero);
                let i22 = F64x4::vselect(det_ok, c22.vmul(inv), zero);
                let vn0 = i00.vmul(rhs0).vadd(i01.vmul(rhs1)).vadd(i02.vmul(rhs2));
                let vn1 = i01.vmul(rhs0).vadd(i11.vmul(rhs1)).vadd(i12.vmul(rhs2));
                let vn2 = i02.vmul(rhs0).vadd(i12.vmul(rhs1)).vadd(i22.vmul(rhs2));
                let dv_w = [flow_vx.vadd(vn0), flow_vy.vadd(vn1), flow_vz.vadd(vn2)];
                px[i] = px[i].vadd(hv.vmul(dv_w[0]));
                py[i] = py[i].vadd(hv.vmul(dv_w[1]));
                pz[i] = pz[i].vadd(hv.vmul(dv_w[2]));
            }

            let plane_n_v = if use_planar_motor {
                Self::project_planar_body_momentum_neutral_x4(
                    &mut px, &mut py, &mut pz, &mi_v, n, inv_mt_v, e1_v, e2_v, n0_v, body_rots, hots, inv_mts,
                )
            } else {
                [zero, zero, one]
            };
            let neg_plane_n = if HINGE_MODE != 1 && use_planar_motor {
                let npn = [plane_n_v[0].vneg(), plane_n_v[1].vneg(), plane_n_v[2].vneg()];
                for h_i in 0..n_h {
                    if HINGE_MODE == 0 || hg_abc[h_i][3] == 0 {
                        let na = [hg_nax_v[h_i], hg_nay_v[h_i], hg_naz_v[h_i]];
                        hg_flip_v[h_i] = dot3_x4(na, plane_n_v).vlt(zero);
                    }
                }
                npn
            } else {
                [zero; 3]
            };

            let n_cl = n.min(INLINE_NODES);
            let ctx = GeneralSolveCtx {
                hinge_comp,
                len_comp_v,
                use_planar_motor,
                plane_n_v,
                neg_plane_n,
                parent_arr,
                strut_uv,
                hhs,
                body_rots,
                edge_jw_v: &edge_jw_v,
                t_len: &t_len,
                has_web_v: &has_web_v,
                has_web_bits: &has_web_bits,
                wi00: &wi00,
                wi01: &wi01,
                wi02: &wi02,
                wi11: &wi11,
                wi12: &wi12,
                wi22: &wi22,
                inv_a_v: &base_inv_a_v,
                d_inv_v: &base_d_inv_v,
                tx_v: &tx_v,
                ty_v: &ty_v,
                tz_v: &tz_v,
                hg_abc: &hg_abc,
                hg_flip_v: &hg_flip_v,
                hg_comp_v: &hg_comp_v,
                hg_target_v: &hg_target_v,
                hg_nax_v: &hg_nax_v,
                hg_nay_v: &hg_nay_v,
                hg_naz_v: &hg_naz_v,
                hg_jw_v: &hg_jw_v,
                strut_jw_v: &strut_jw_v,
                strut_target_v: &strut_target_v,
                strut_comp_v: &strut_comp_v,
            };
            let mut pa = QuadPosAcc {
                px: &mut px,
                py: &mut py,
                pz: &mut pz,
                acc_x: &mut acc_x,
                acc_y: &mut acc_y,
                acc_z: &mut acc_z,
            };
            if n_gs_e > 0 {
                Self::solve_general_edges_x4::<false>(gs_e, &ctx, &mut pa);
            }
            if n_jac_e > 0 {
                pa.clear_acc(zero);
                Self::solve_general_edges_x4::<true>(jac_e, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_gs_h > 0 {
                Self::solve_general_hinges_x4::<HINGE_MODE, false>(gs_h, &ctx, &mut pa);
            }
            if n_jac_h > 0 {
                pa.clear_acc(zero);
                Self::solve_general_hinges_x4::<HINGE_MODE, true>(jac_h, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_s > 0 {
                if n_gs_s > 0 {
                    Self::solve_general_struts_x4::<false>(gs_s, &ctx, &mut pa);
                }
                if n_jac_s > 0 {
                    for _rev_pass in 0..2 {
                        pa.clear_acc(zero);
                        Self::solve_general_struts_x4::<true>(jac_s, &ctx, &mut pa);
                        for i in 0..n_cl {
                            pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                            pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                            pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                        }
                    }
                }
                if n_gs_s > 0 {
                    Self::solve_general_struts_x4::<false>(gs_s_rev, &ctx, &mut pa);
                }
            }
            if n_jac_h > 0 {
                pa.clear_acc(zero);
                Self::solve_general_hinges_x4::<HINGE_MODE, true>(jac_h, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_gs_h > 0 {
                Self::solve_general_hinges_x4::<HINGE_MODE, false>(gs_h_rev, &ctx, &mut pa);
            }
            if n_jac_e > 0 {
                pa.clear_acc(zero);
                Self::solve_general_edges_x4::<true>(jac_e, &ctx, &mut pa);
                for i in 0..n_cl {
                    pa.px[i] = pa.px[i].vadd(pa.acc_x[i]);
                    pa.py[i] = pa.py[i].vadd(pa.acc_y[i]);
                    pa.pz[i] = pa.pz[i].vadd(pa.acc_z[i]);
                }
            }
            if n_gs_e > 0 {
                Self::solve_general_edges_x4::<false>(gs_e_rev, &ctx, &mut pa);
            }

            let mut trip_mask = 0i32;
            for i in 0..n {
                let mut pz_i = pz[i];
                let zf = z_floor_v[i];
                let pz_fin = pz_i.vis_finite();
                let old_fin = old_pz[i].vis_finite();
                let old_below = old_fin.vand(old_pz[i].vlt(zf));
                let below_v = pz_fin.vand(pz_i.vlt(zf).vor(old_below));
                if below_v.movemask() != 0 {
                    let pen = F64x4::vselect(old_below, old_pz[i].vsub(pz_i).vmax(zero), zf.vsub(pz_i));
                    let pen_pos_v = below_v.vand(pen.vgt(zero));
                    let pen_pos = pen_pos_v.movemask();
                    if pen_pos != 0 {
                        let fn_arr = mi_v[i].vmul(pen.vmul(inv_h2v)).to_array();
                        for lane in 0..4 {
                            if (pen_pos & (1 << lane)) != 0 {
                                last_normals[lane] += fn_arr[lane];
                            }
                        }
                    }
                    let up_dz = F64x4::vselect(old_below, pz_i.vsub(old_pz[i]).vmax(zero), zero);
                    pz_i = F64x4::vselect(below_v, zf.vadd(up_dz), pz_i);
                    old_pz[i] = F64x4::vselect(below_v.vand(old_below), zf, old_pz[i]);
                    if has_friction && pen_pos != 0 {
                        let dx_f = px[i].vsub(old_px[i]);
                        let dy_f = py[i].vsub(old_py[i]);
                        let slip = dx_f.vmul(dx_f).vadd(dy_f.vmul(dy_f)).vsqrt();
                        let fric_v = pen_pos_v.vand(mu_pos_v).vand(slip.vgt(tol15));
                        if fric_v.movemask() != 0 {
                            let max_corr = mu_v.vmul(pen);
                            let corr = slip.vmin(max_corr).vdiv(F64x4::vselect(fric_v, slip, one));
                            px[i] = F64x4::vselect(fric_v, px[i].vsub(dx_f.vmul(corr)), px[i]);
                            py[i] = F64x4::vselect(fric_v, py[i].vsub(dy_f.vmul(corr)), py[i]);
                        }
                    }
                }
                pz[i] = pz_i;
                let dx = px[i].vsub(old_px[i]);
                let dy = py[i].vsub(old_py[i]);
                let dz = pz_i.vsub(old_pz[i]);
                let d2 = dot3_x4([dx, dy, dz], [dx, dy, dz]);
                trip_mask |= (!d2.vle(d2_cap).movemask()) & 15;
                vx[i] = dx.vmul(inv_hv);
                vy[i] = dy.vmul(inv_hv);
                vz[i] = dz.vmul(inv_hv);
            }
            if trip_mask != 0 {
                let ges = [&mut *ge0, &mut *ge1, &mut *ge2, &mut *ge3];
                let scs = [&mut *sc0, &mut *sc1, &mut *sc2, &mut *sc3];
                let nfs = [&mut *nf0, &mut *nf1, &mut *nf2, &mut *nf3];
                let envs_sea = [env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m];
                for lane in 0..4 {
                    if (trip_mask & (1 << lane)) != 0 {
                        let _ = Self::clamp_pelagic_quad_lane_cold(
                            lane, n, ges[lane], scs[lane], nfs[lane], hots[lane], inv_mts[lane],
                            inv_h, false, envs_sea[lane], &r_cur_v, &z_floor_v, &z_ceil_inf_v,
                            &old_px, &old_py, &old_pz, &mut px, &mut py, &mut pz, &mut vx, &mut vy, &mut vz,
                        );
                    }
                }
            }
        }
        }

        if fallback_mask != 0 {
            return Self::finish_breach_cold_x4(
                n, fallback_mask, bx_v, by_v, bz_v, &px, &py, &pz, &vx, &vy, &vz,
                [&mut *pos0, &mut *pos1, &mut *pos2, &mut *pos3],
                [&mut *vel0, &mut *vel1, &mut *vel2, &mut *vel3],
                [&mut *rad0, &mut *rad1, &mut *rad2, &mut *rad3],
                [&mut *c_mut0, &mut *c_mut1, &mut *c_mut2, &mut *c_mut3],
                [&mut *cached_rot0, &mut *cached_rot1, &mut *cached_rot2, &mut *cached_rot3],
                [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                [env0.ground_z_m, env1.ground_z_m, env2.ground_z_m, env3.ground_z_m],
                inv_mts, rest_fwds,
                [&mut *lcn0, &mut *lcn1, &mut *lcn2, &mut *lcn3],
                [&mut *lb0, &mut *lb1, &mut *lb2, &mut *lb3],
                last_normals, [const_buoy0, const_buoy1, const_buoy2, const_buoy3],
                [&mut *ge0, &mut *ge1, &mut *ge2, &mut *ge3],
                [&mut *sc0, &mut *sc1, &mut *sc2, &mut *sc3],
                [&mut *nf0, &mut *nf1, &mut *nf2, &mut *nf3],
                init_ge, init_sc, init_nf,
            );
        }

        let any_hydro_any = any_hydro0 || any_hydro1 || any_hydro2 || any_hydro3;
        if any_hydro_any {
            let _ = Self::finish_hydro_and_breach_cold_x4(
                n, false, 0, [any_hydro0, any_hydro1, any_hydro2, any_hydro3],
                [&*c_mut0, &*c_mut1, &*c_mut2, &*c_mut3],
                [&mut *pos0, &mut *pos1, &mut *pos2, &mut *pos3],
                [&mut *vel0, &mut *vel1, &mut *vel2, &mut *vel3],
                [&mut *rad0, &mut *rad1, &mut *rad2, &mut *rad3],
                [env0.ground_z_m, env1.ground_z_m, env2.ground_z_m, env3.ground_z_m],
                [env0.sea_level_m, env1.sea_level_m, env2.sea_level_m, env3.sea_level_m],
                &mut px, &mut py, &mut pz, &vx, &vy, &vz,
            );
        } else {
            Self::unpack_quad_vec(n, &px, &py, &pz, pos0, pos1, pos2, pos3);
            Self::unpack_quad_vec(n, &vx, &vy, &vz, vel0, vel1, vel2, vel3);
        }

        *lcn0 = last_normals[0];
        *lb0 = const_buoy0;
        *lcn1 = last_normals[1];
        *lb1 = const_buoy1;
        *lcn2 = last_normals[2];
        *lb2 = const_buoy2;
        *lcn3 = last_normals[3];
        *lb3 = const_buoy3;

        let out = Self::finish_quad_epilogue_x4(
            n, any_hydro_any, rest_3d, &px, &py, &pz, &mi_v,
            [rad0, rad1, rad2, rad3], bx_v, by_v, bz_v, inv_mt_v,
            [c_mut0, c_mut1, c_mut2, c_mut3], [cached_rot0, cached_rot1, cached_rot2, cached_rot3], rest_fwds,
        );
        (out, 0)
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
        Self::step_3d_pelagic_quad_impl_avx2_checked::<ECAP, WCAP, NCAP, HAS_WEBS, HINGE_MODE>(
            m0, m1, m2, m3, n, cpg_sc0, cpg_sc1, cpg_sc2, cpg_sc3, turn0, turn1, turn2, turn3,
            env0, env1, env2, env3, use_air, false,
        )
        .0
    }
}
