//! Paired-quad interleaved (`s_a`, `s_b`) 4-wide AVX2 legged 8-lane solver split into three
//! compact single-entry kernels (`build_legged_substep_jac_x8_opt`, `step_legged_sweeps_x8_opt`,
//! `finish_legged_oct_outputs_x8_opt`) strictly without FMA or ZMM.
//! Keeps GS sweeps completely free of inner `extern` calls and `vzeroupper`s while eliminating
//! multi-KB stack spills, maintaining exact 0-ULP IEEE-754 parity with
//! `quad_avx2::step_legged_3d_oct_impl_avx2` and scalar `step_legged_3d_bounds`.

use super::quad_avx2::{LeggedDynBuf, LeggedJacBuf, LeggedNaRow, LeggedQuadScratch};
use super::*;
use crate::simd4::F64x4;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add3_x4(a: [F64x4; 3], b: [F64x4; 3]) -> [F64x4; 3] {
    [a[0].vadd(b[0]), a[1].vadd(b[1]), a[2].vadd(b[2])]
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sub3_x4(a: [F64x4; 3], b: [F64x4; 3]) -> [F64x4; 3] {
    [a[0].vsub(b[0]), a[1].vsub(b[1]), a[2].vsub(b[2])]
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn scale3_x4(a: [F64x4; 3], s: F64x4) -> [F64x4; 3] {
    [a[0].vmul(s), a[1].vmul(s), a[2].vmul(s)]
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot3_x4(a: [F64x4; 3], b: [F64x4; 3]) -> F64x4 {
    a[0].vmul(b[0]).vadd(a[1].vmul(b[1])).vadd(a[2].vmul(b[2]))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn vmul_na_row_off<const OFF: usize>(row: &LeggedNaRow, rhs: F64x4) -> F64x4 {
    let out: core::arch::x86_64::__m256d;
    core::arch::asm!(
        "vmulpd {out}, {rhs}, ymmword ptr [{base} + {off}]",
        out = lateout(ymm_reg) out,
        rhs = in(ymm_reg) rhs.0,
        base = in(reg) (row as *const LeggedNaRow),
        off = const OFF,
        options(readonly, nostack),
    );
    F64x4(out)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn vclamp_x4(x: F64x4, lo: F64x4, hi: F64x4) -> F64x4 {
    hi.vmin(lo.vmax(x))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn cross3_x4(a: [F64x4; 3], b: [F64x4; 3]) -> [F64x4; 3] {
    [
        a[1].vmul(b[2]).vsub(a[2].vmul(b[1])),
        a[2].vmul(b[0]).vsub(a[0].vmul(b[2])),
        a[0].vmul(b[1]).vsub(a[1].vmul(b[0])),
    ]
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn montgomery_inv_x4_cold(vals: &mut [F64x4], ok_mask: i32) {
    const COLD_CAP: usize = 3 * MAX_NON_ANC;
    let k = vals.len().min(COLD_CAP);
    if k == 0 {
        crate::simd4::vzeroupper_after_ptr_win64(vals.as_ptr());
        return;
    }
    let one = F64x4::splat(1.0);
    if ok_mask == 0 {
        for v in vals.iter_mut().take(k) {
            *v = one.vdiv(*v);
        }
        crate::simd4::vzeroupper_after_ptr_win64(vals.as_ptr());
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
        vals[i] = F64x4::new(tmp_out[i][0], tmp_out[i][1], tmp_out[i][2], tmp_out[i][3]);
    }
    crate::simd4::vzeroupper_after_ptr_win64(vals.as_ptr());
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn montgomery_inv_x4_dual_partial_cold<const CAP: usize>(
    vals_a: &mut [F64x4],
    vals_b: &mut [F64x4],
    pref_a: &[F64x4; CAP],
    pref_b: &[F64x4; CAP],
    prod_a: &F64x4,
    prod_b: &F64x4,
    ok_ma: i32,
    ok_mb: i32,
) {
    let k = vals_a.len().min(vals_b.len()).min(CAP);
    let one = F64x4::splat(1.0);
    if ok_ma == 15 {
        let mut suf_a = one.vdiv(*prod_a);
        for i in (1..k).rev() {
            let va = vals_a[i];
            vals_a[i] = pref_a[i].vmul(suf_a);
            suf_a = suf_a.vmul(va);
        }
        vals_a[0] = suf_a;
    } else {
        montgomery_inv_x4_cold(vals_a, ok_ma);
    }
    if ok_mb == 15 {
        let mut suf_b = one.vdiv(*prod_b);
        for i in (1..k).rev() {
            let vb = vals_b[i];
            vals_b[i] = pref_b[i].vmul(suf_b);
            suf_b = suf_b.vmul(vb);
        }
        vals_b[0] = suf_b;
    } else {
        montgomery_inv_x4_cold(vals_b, ok_mb);
    }
    crate::simd4::vzeroupper_after_ptr_win64(vals_b.as_ptr());
}

#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn montgomery_inv_x4_dual_inplace<const CAP: usize>(
    vals_a: &mut [F64x4],
    vals_b: &mut [F64x4],
) {
    let k = vals_a.len().min(vals_b.len()).min(CAP);
    let one = F64x4::splat(1.0);
    if k == 1 {
        vals_a[0] = one.vdiv(vals_a[0]);
        vals_b[0] = one.vdiv(vals_b[0]);
    } else if k > 1 {
        let vals_a = &mut vals_a[..k];
        let vals_b = &mut vals_b[..k];
        let mut pref_a = [one; CAP];
        let mut pref_b = [one; CAP];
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
            montgomery_inv_x4_dual_partial_cold::<CAP>(
                vals_a,
                vals_b,
                &pref_a,
                &pref_b,
                &prod_a,
                &prod_b,
                ok_ma,
                ok_mb,
            );
        }
    }
    crate::simd4::vzeroupper_after_ptr_win64(vals_a.as_ptr());
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn contact_friction_partial_inline<const ALL_MU_POS: bool>(
    i: usize,
    bit: u8,
    in_c_m: i32,
    mut ct_mask: u8,
    in_contact: F64x4,
    new_ln: F64x4,
    jac: &LeggedJacBuf,
    st: &mut LeggedDynBuf,
) -> u8 {
    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let eps60 = F64x4::splat(1e-60);
    let mu_pos_mask = jac.mu_pos_mask;
    if in_c_m != 0 || (ct_mask & bit) != 0 {
        let has_ct = if (ct_mask & bit) != 0 {
            st.contact_lam_ctx[i]
                .vne(zero)
                .vor(st.contact_lam_cty[i].vne(zero))
                .vand(mu_pos_mask)
        } else {
            zero
        };
        let release = in_contact.vandnot(has_ct);
        let rel_m = release.movemask();
        let orig_vx = st.vx[i];
        let orig_vy = st.vy[i];
        let orig_ltx = st.contact_lam_ctx[i];
        let orig_lty = st.contact_lam_cty[i];
        let sc = jac.im_ih_arr[i];
        if in_c_m == 0 {
            if rel_m != 0 {
                st.vx[i] = F64x4::vselect(release, orig_vx.vsub(sc.vmul(orig_ltx)), orig_vx);
                st.vy[i] = F64x4::vselect(release, orig_vy.vsub(sc.vmul(orig_lty)), orig_vy);
                let ltx_new = F64x4::vselect(release, zero, orig_ltx);
                let lty_new = F64x4::vselect(release, zero, orig_lty);
                st.contact_lam_ctx[i] = ltx_new;
                st.contact_lam_cty[i] = lty_new;
                if ALL_MU_POS {
                    ct_mask &= !bit;
                } else if ltx_new.vne(zero).vor(lty_new.vne(zero)).movemask() != 0 {
                    ct_mask |= bit;
                } else {
                    ct_mask &= !bit;
                }
            } else {
                ct_mask &= !bit;
            }
        } else {
            let mh = jac.contact_mh[i];
            let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
            let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
            let lim = jac.mu_v.vmul(new_ln);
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
            let vx_c = orig_vx.vadd(sc.vmul(tx_c.vsub(orig_ltx)));
            let vy_c = orig_vy.vadd(sc.vmul(ty_c.vsub(orig_lty)));
            if rel_m != 0 {
                let vx_ro = orig_vx.vsub(sc.vmul(orig_ltx));
                let vy_ro = orig_vy.vsub(sc.vmul(orig_lty));
                let vx_rel = F64x4::vselect(release, vx_ro, orig_vx);
                let vy_rel = F64x4::vselect(release, vy_ro, orig_vy);
                let ltx_rel = F64x4::vselect(release, zero, orig_ltx);
                let lty_rel = F64x4::vselect(release, zero, orig_lty);
                st.vx[i] = F64x4::vselect(in_contact, vx_c, vx_rel);
                st.vy[i] = F64x4::vselect(in_contact, vy_c, vy_rel);
                let ltx_new = F64x4::vselect(in_contact, tx_c, ltx_rel);
                let lty_new = F64x4::vselect(in_contact, ty_c, lty_rel);
                st.contact_lam_ctx[i] = ltx_new;
                st.contact_lam_cty[i] = lty_new;
                if ltx_new.vne(zero).vor(lty_new.vne(zero)).movemask() != 0 {
                    ct_mask |= bit;
                } else {
                    ct_mask &= !bit;
                }
            } else {
                st.vx[i] = F64x4::vselect(in_contact, vx_c, orig_vx);
                st.vy[i] = F64x4::vselect(in_contact, vy_c, orig_vy);
                let ltx_new = F64x4::vselect(in_contact, tx_c, orig_ltx);
                let lty_new = F64x4::vselect(in_contact, ty_c, orig_lty);
                st.contact_lam_ctx[i] = ltx_new;
                st.contact_lam_cty[i] = lty_new;
                if ltx_new.vne(zero).vor(lty_new.vne(zero)).movemask() != 0 {
                    ct_mask |= bit;
                } else {
                    ct_mask &= !bit;
                }
            }
        }
    }
    ct_mask
}

pub(super) enum OctPrepStatus {
    Ok(usize, usize),
    MassMismatch,
    Fallback,
}

#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
pub(super) unsafe extern "sysv64-unwind" fn prepare_legged_oct_x8_opt_avx2<
    const SAME_A: bool,
    const SAME_B: bool,
>(
    n0: usize,
    m_non_anc: usize,
    a_anc: usize,
    b_anc: usize,
    c_anc: usize,
    h: f64,
    prev_hit_a: bool,
    prev_hit_b: bool,
    skip_ik_a: bool,
    skip_ik_b: bool,
    hot0_a: &[HotNode],
    hot0_b: &[HotNode],
    lcs: [&LeggedCache; 8],
    lanes: &[(&mut Mechanics, &Graph, f64, f64, f64, f64, f64); 8],
    pair: &mut [LeggedQuadScratch; 2],
    rest_targets_dirty: &mut [bool; 2],
    out: &mut core::mem::MaybeUninit<OctPrepStatus>,
) {
    let a_anc = a_anc & 7;
    let b_anc = b_anc & 7;
    let c_anc = c_anc & 7;
    let n_chains = lcs[0].chains.len();
    assert!(
        (5..=INLINE_NODES).contains(&n0)
            && m_non_anc <= MAX_NON_ANC
            && (1..=4).contains(&n_chains)
            && hot0_a.len() >= n0
            && hot0_b.len() >= n0
    );
    for k in 0..8usize {
        let lc = lcs[k];
        let m = &lanes[k].0;
        assert!(
            lc.inline_valid
                && usize::from(lc.n_cached) >= n0
                && usize::from(lc.m_non_anc) >= m_non_anc
                && lc.chains.len() == n_chains
                && m.pos.len() == n0
                && m.velocity.len() >= n0
                && m.lengths.len() >= n0
                && m.radii.len() >= n0
                && m.mass.len() == n0
        );
    }

    // Inline 8-lane mass bit verification first (matches `eq_8lanes_inline_mass_bits_avx2`).
    {
        use core::arch::x86_64::*;
        let tail = n0 - 4;
        let mut diff_all = _mm256_setzero_si256();
        for k in 0..8usize {
            let cp = lcs[k].cached_mass_bits_inline.as_ptr();
            let mp = lanes[k].0.mass.as_ptr();
            let c0 = _mm256_loadu_si256(cp as *const __m256i);
            let m0 = _mm256_loadu_si256(mp as *const __m256i);
            let c1 = _mm256_loadu_si256(cp.add(tail) as *const __m256i);
            let m1 = _mm256_loadu_si256(mp.add(tail) as *const __m256i);
            diff_all = _mm256_or_si256(
                diff_all,
                _mm256_or_si256(_mm256_xor_si256(c0, m0), _mm256_xor_si256(c1, m1)),
            );
        }
        if _mm256_testz_si256(diff_all, diff_all) == 0 {
            out.write(OctPrepStatus::MassMismatch);
            crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
            return;
        }
    }

    let [s_a, s_b] = pair;
    let [lc0, lc1, lc2, lc3, lc4, lc5, lc6, lc7] = lcs;

    macro_rules! setup_parents {
        ($same:expr, $prev_hit:expr, $s:expr, $hot0:expr, $lc0:expr) => {{
            if !($same && $prev_hit) {
                for i in 0..n0 {
                    $s.jac.parents[i] = $hot0[i].parent;
                }
                for i in n0..INLINE_NODES {
                    $s.jac.parents[i] = 255;
                }
                for idx in 0..m_non_anc {
                    $s.st.non_anc_idx[idx] = usize::from($lc0.non_anc_inline[idx]);
                }
            }
        }};
    }
    setup_parents!(SAME_A, prev_hit_a, s_a, hot0_a, lc0);
    setup_parents!(SAME_B, prev_hit_b, s_b, hot0_b, lc4);

    // 1. Interleaved IK chains for `s_a` and `s_b`.
    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let two = F64x4::splat(2.0);
    let neg_one = F64x4::splat(-1.0);
    let eps12 = F64x4::splat(1e-12);
    let eps18 = F64x4::splat(1e-18);
    let eps24 = F64x4::splat(1e-24);
    let inv_tau_v = F64x4::splat(1.0); // unused dummy; divide by TAU directly
    let _ = inv_tau_v;
    let tau_v = F64x4::splat(std::f64::consts::TAU);

    let mut r_in_a = [one; 4];
    let mut r_in_b = [one; 4];
    let mut bp_in_a = [one; 4];
    let mut bp_in_b = [one; 4];
    let mut qkb_x_a = [core::mem::MaybeUninit::<F64x4>::uninit(); 4];
    let mut qkb_y_a = [core::mem::MaybeUninit::<F64x4>::uninit(); 4];
    let mut qkb_z_a = [core::mem::MaybeUninit::<F64x4>::uninit(); 4];
    let mut qkb_x_b = [core::mem::MaybeUninit::<F64x4>::uninit(); 4];
    let mut qkb_y_b = [core::mem::MaybeUninit::<F64x4>::uninit(); 4];
    let mut qkb_z_b = [core::mem::MaybeUninit::<F64x4>::uninit(); 4];
    let mut any_plen3_a = false;
    let mut any_plen3_b = false;

    macro_rules! ik_phase1_quad {
        ($same:expr, $s:expr, $lc_a:expr, $lc_b:expr, $lc_c:expr, $lc_d:expr, $base:expr, $r_in:expr, $any_p3:expr) => {{
            if $same {
                for i in 0..n0 {
                    let rp = $lc_a.rest_pos_inline[i];
                    $s.st.qx[i] = F64x4::splat(rp[0]);
                    $s.st.qy[i] = F64x4::splat(rp[1]);
                    $s.st.qz[i] = F64x4::splat(rp[2]);
                }
            } else {
                for i in 0..n0 {
                    $s.st.qx[i] = F64x4::new(
                        $lc_a.rest_pos_inline[i][0],
                        $lc_b.rest_pos_inline[i][0],
                        $lc_c.rest_pos_inline[i][0],
                        $lc_d.rest_pos_inline[i][0],
                    );
                    $s.st.qy[i] = F64x4::new(
                        $lc_a.rest_pos_inline[i][1],
                        $lc_b.rest_pos_inline[i][1],
                        $lc_c.rest_pos_inline[i][1],
                        $lc_d.rest_pos_inline[i][1],
                    );
                    $s.st.qz[i] = F64x4::new(
                        $lc_a.rest_pos_inline[i][2],
                        $lc_b.rest_pos_inline[i][2],
                        $lc_c.rest_pos_inline[i][2],
                        $lc_d.rest_pos_inline[i][2],
                    );
                }
            }
            let phase_v = F64x4::new(
                lanes[$base].2,
                lanes[$base + 1].2,
                lanes[$base + 2].2,
                lanes[$base + 3].2,
            );
            let phase_over_tau = phase_v.vdiv(tau_v);
            let a_cl = vclamp_x4(
                F64x4::new(
                    lanes[$base].3,
                    lanes[$base + 1].3,
                    lanes[$base + 2].3,
                    lanes[$base + 3].3,
                ),
                zero,
                one,
            );
            let (duty_v, body_len_v, d_leg_v, h_sole_v, inv_denom, inv_d) = if $same {
                (
                    F64x4::splat($lc_a.duty),
                    F64x4::splat($lc_a.body_len),
                    F64x4::splat($lc_a.d_leg),
                    F64x4::splat($lc_a.h_sole),
                    F64x4::splat($lc_a.inv_one_minus_duty),
                    F64x4::splat($lc_a.inv_duty),
                )
            } else {
                let dv = F64x4::new($lc_a.duty, $lc_b.duty, $lc_c.duty, $lc_d.duty);
                (
                    dv,
                    F64x4::new($lc_a.body_len, $lc_b.body_len, $lc_c.body_len, $lc_d.body_len),
                    F64x4::new($lc_a.d_leg, $lc_b.d_leg, $lc_c.d_leg, $lc_d.d_leg),
                    F64x4::new($lc_a.h_sole, $lc_b.h_sole, $lc_c.h_sole, $lc_d.h_sole),
                    one.vdiv(one.vsub(dv).vmax(F64x4::splat(1e-6))),
                    one.vdiv(dv.vmax(F64x4::splat(1e-6))),
                )
            };
            let amp_u = F64x4::splat(0.08).vmul(a_cl).vmul(body_len_v);
            let amp_w = F64x4::splat(0.20).vmul(a_cl).vmul(d_leg_v);
            let (e_fwd_v, e_lat_v, e_up_v) = if $same {
                (
                    [F64x4::splat($lc_a.e_fwd[0]), F64x4::splat($lc_a.e_fwd[1]), F64x4::splat($lc_a.e_fwd[2])],
                    [F64x4::splat($lc_a.e_lat[0]), F64x4::splat($lc_a.e_lat[1]), F64x4::splat($lc_a.e_lat[2])],
                    [F64x4::splat($lc_a.e_up[0]), F64x4::splat($lc_a.e_up[1]), F64x4::splat($lc_a.e_up[2])],
                )
            } else {
                (
                    [
                        F64x4::new($lc_a.e_fwd[0], $lc_b.e_fwd[0], $lc_c.e_fwd[0], $lc_d.e_fwd[0]),
                        F64x4::new($lc_a.e_fwd[1], $lc_b.e_fwd[1], $lc_c.e_fwd[1], $lc_d.e_fwd[1]),
                        F64x4::new($lc_a.e_fwd[2], $lc_b.e_fwd[2], $lc_c.e_fwd[2], $lc_d.e_fwd[2]),
                    ],
                    [
                        F64x4::new($lc_a.e_lat[0], $lc_b.e_lat[0], $lc_c.e_lat[0], $lc_d.e_lat[0]),
                        F64x4::new($lc_a.e_lat[1], $lc_b.e_lat[1], $lc_c.e_lat[1], $lc_d.e_lat[1]),
                        F64x4::new($lc_a.e_lat[2], $lc_b.e_lat[2], $lc_c.e_lat[2], $lc_d.e_lat[2]),
                    ],
                    [
                        F64x4::new($lc_a.e_up[0], $lc_b.e_up[0], $lc_c.e_up[0], $lc_d.e_up[0]),
                        F64x4::new($lc_a.e_up[1], $lc_b.e_up[1], $lc_c.e_up[1], $lc_d.e_up[1]),
                        F64x4::new($lc_a.e_up[2], $lc_b.e_up[2], $lc_c.e_up[2], $lc_d.e_up[2]),
                    ],
                )
            };
            let c0_s = &$lc_a.chains[..n_chains];
            let c1_s = &$lc_b.chains[..n_chains];
            let c2_s = &$lc_c.chains[..n_chains];
            let c3_s = &$lc_d.chains[..n_chains];
            for c_idx in 0..n_chains {
                let (ch0, ch1, ch2, ch3) = if $same {
                    let ch = &c0_s[c_idx];
                    (ch, ch, ch, ch)
                } else {
                    (&c0_s[c_idx], &c1_s[c_idx], &c2_s[c_idx], &c3_s[c_idx])
                };
                let c_arr = c_idx & 3;
                let phi_v = if $same { F64x4::splat(ch0.phi) } else { F64x4::new(ch0.phi, ch1.phi, ch2.phi, ch3.phi) };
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
                let f_phi0_v = if $same { F64x4::splat(ch0.f_phi0) } else { F64x4::new(ch0.f_phi0, ch1.f_phi0, ch2.f_phi0, ch3.f_phi0) };
                let u0_v = if $same { F64x4::splat(ch0.u0) } else { F64x4::new(ch0.u0, ch1.u0, ch2.u0, ch3.u0) };
                let v_t = if $same { F64x4::splat(ch0.v0) } else { F64x4::new(ch0.v0, ch1.v0, ch2.v0, ch3.v0) };
                let foot_r_v = if $same { F64x4::splat(ch0.foot_r) } else { F64x4::new(ch0.foot_r, ch1.foot_r, ch2.foot_r, ch3.foot_r) };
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
                let qh = [$s.st.qx[h_idx], $s.st.qy[h_idx], $s.st.qz[h_idx]];
                let d = sub3_x4(qf, qh);
                let r = dot3_x4(d, d).vsqrt();
                if plen >= 3 {
                    $any_p3 = true;
                    let l1 = if $same { F64x4::splat(ch0.l1) } else { F64x4::new(ch0.l1, ch1.l1, ch2.l1, ch3.l1) };
                    let l2 = if $same { F64x4::splat(ch0.l2) } else { F64x4::new(ch0.l2, ch1.l2, ch2.l2, ch3.l2) };
                    let r_min = l1.vsub(l2).vabs().vadd(F64x4::splat(0.02).vmul(l1.vadd(l2)));
                    let r_max = l1.vadd(l2).vmul(F64x4::splat(0.995));
                    if r.vle(eps12).vor(r.vgt(r_max)).vor(r.vlt(r_min)).movemask() != 0 {
                        out.write(OctPrepStatus::Fallback);
                        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
                        return;
                    }
                    $r_in[c_arr] = r;
                } else {
                    $r_in[c_arr] = F64x4::vselect(r.vgt(eps12), r, one);
                }
                $s.st.contact_lam_cn[c_arr] = qh[0];
                $s.st.contact_lam_ctx[c_arr] = qh[1];
                $s.st.contact_lam_cty[c_arr] = qh[2];
                $s.jac.edge_dir[c_arr] = d;
                $s.jac.contact_g0[c_arr] = r;
            }
        }};
    }
    let dirty_a = rest_targets_dirty[0];
    let dirty_b = rest_targets_dirty[1];
    if !skip_ik_a {
        ik_phase1_quad!(SAME_A, s_a, lc0, lc1, lc2, lc3, 0, r_in_a, any_plen3_a);
    }
    if !skip_ik_b {
        ik_phase1_quad!(SAME_B, s_b, lc4, lc5, lc6, lc7, 4, r_in_b, any_plen3_b);
    }

    if !skip_ik_a || !skip_ik_b {
        montgomery_inv_x4_dual_inplace::<4>(&mut r_in_a[..n_chains], &mut r_in_b[..n_chains]);
    }

    macro_rules! ik_phase2_plen3_quad {
        ($same:expr, $s:expr, $lc_a:expr, $lc_b:expr, $lc_c:expr, $lc_d:expr, $r_in:expr, $bp_in:expr, $qkb_x:expr, $qkb_y:expr, $qkb_z:expr) => {{
            let c0_s = &$lc_a.chains[..n_chains];
            let c1_s = &$lc_b.chains[..n_chains];
            let c2_s = &$lc_c.chains[..n_chains];
            let c3_s = &$lc_d.chains[..n_chains];
            for c_idx in 0..n_chains {
                let (ch0, ch1, ch2, ch3) = if $same {
                    let ch = &c0_s[c_idx];
                    (ch, ch, ch, ch)
                } else {
                    (&c0_s[c_idx], &c1_s[c_idx], &c2_s[c_idx], &c3_s[c_idx])
                };
                let plen = usize::from(ch0.path_len).clamp(2, INLINE_NODES);
                if plen < 3 {
                    continue;
                }
                let c_arr = c_idx & 3;
                let r = $s.jac.contact_g0[c_arr];
                let inv_r = $r_in[c_arr];
                let qh = [
                    $s.st.contact_lam_cn[c_arr],
                    $s.st.contact_lam_ctx[c_arr],
                    $s.st.contact_lam_cty[c_arr],
                ];
                let d = $s.jac.edge_dir[c_arr];
                let l1 = if $same { F64x4::splat(ch0.l1) } else { F64x4::new(ch0.l1, ch1.l1, ch2.l1, ch3.l1) };
                let l2 = if $same { F64x4::splat(ch0.l2) } else { F64x4::new(ch0.l2, ch1.l2, ch2.l2, ch3.l2) };
                let e = scale3_x4(d, inv_r);
                let qf = add3_x4(qh, d);
                let xi = l1
                    .vmul(l1)
                    .vsub(l2.vmul(l2))
                    .vadd(r.vmul(r))
                    .vmul(F64x4::splat(0.5).vmul(inv_r));
                let eta = l1.vmul(l1).vsub(xi.vmul(xi)).vmax(zero).vsqrt();
                let qk_base = add3_x4(qh, scale3_x4(e, xi));
                let e0 = if $same {
                    [F64x4::splat(ch0.e0[0]), F64x4::splat(ch0.e0[1]), F64x4::splat(ch0.e0[2])]
                } else {
                    [
                        F64x4::new(ch0.e0[0], ch1.e0[0], ch2.e0[0], ch3.e0[0]),
                        F64x4::new(ch0.e0[1], ch1.e0[1], ch2.e0[1], ch3.e0[1]),
                        F64x4::new(ch0.e0[2], ch1.e0[2], ch2.e0[2], ch3.e0[2]),
                    ]
                };
                let b0 = if $same {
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
                if s2.vlt(eps18).vor(op_c.vle(F64x4::splat(0.1))).movemask() != 0 {
                    out.write(OctPrepStatus::Fallback);
                    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
                    return;
                }
                let kxv = cross3_x4(k_rot, b0);
                let b_rot_raw = [
                    b0[0].vmul(c_rot).vadd(kxv[0]).vmul(op_c).vadd(k_rot[0].vmul(dot3_x4(k_rot, b0))),
                    b0[1].vmul(c_rot).vadd(kxv[1]).vmul(op_c).vadd(k_rot[1].vmul(dot3_x4(k_rot, b0))),
                    b0[2].vmul(c_rot).vadd(kxv[2]).vmul(op_c).vadd(k_rot[2].vmul(dot3_x4(k_rot, b0))),
                ];
                let b_perp = sub3_x4(b_rot_raw, scale3_x4(e, dot3_x4(b_rot_raw, e)));
                let n2 = dot3_x4(b_perp, b_perp);
                let bp_ok = n2.vgt(eps24).vand(n2.vis_finite());
                $bp_in[c_arr] = F64x4::vselect(bp_ok, F64x4::vselect(bp_ok, n2, one).vsqrt(), one);
                $s.jac.edge_dir[c_arr] = qf;
                $s.st.contact_lam_cn[c_arr] = b_perp[0];
                $s.st.contact_lam_ctx[c_arr] = b_perp[1];
                $s.st.contact_lam_cty[c_arr] = b_perp[2];
                $s.st.edge_lam[c_arr] = eta;
                $s.jac.edge_c[c_arr] = bp_ok;
                $qkb_x[c_arr].write(qk_base[0]);
                $qkb_y[c_arr].write(qk_base[1]);
                $qkb_z[c_arr].write(qk_base[2]);
            }
        }};
    }
    if any_plen3_a {
        ik_phase2_plen3_quad!(SAME_A, s_a, lc0, lc1, lc2, lc3, r_in_a, bp_in_a, qkb_x_a, qkb_y_a, qkb_z_a);
    }
    if any_plen3_b {
        ik_phase2_plen3_quad!(SAME_B, s_b, lc4, lc5, lc6, lc7, r_in_b, bp_in_b, qkb_x_b, qkb_y_b, qkb_z_b);
    }
    if any_plen3_a || any_plen3_b {
        montgomery_inv_x4_dual_inplace::<4>(&mut bp_in_a[..n_chains], &mut bp_in_b[..n_chains]);
    }

    macro_rules! ik_phase3_write_quad {
        ($same:expr, $prev_hit:expr, $rest_dirty:expr, $s:expr, $lc_a:expr, $lc_b:expr, $lc_c:expr, $lc_d:expr, $r_in:expr, $bp_in:expr, $qkb_x:expr, $qkb_y:expr, $qkb_z:expr) => {{
            let e_up_v = if $same {
                [F64x4::splat($lc_a.e_up[0]), F64x4::splat($lc_a.e_up[1]), F64x4::splat($lc_a.e_up[2])]
            } else {
                [
                    F64x4::new($lc_a.e_up[0], $lc_b.e_up[0], $lc_c.e_up[0], $lc_d.e_up[0]),
                    F64x4::new($lc_a.e_up[1], $lc_b.e_up[1], $lc_c.e_up[1], $lc_d.e_up[1]),
                    F64x4::new($lc_a.e_up[2], $lc_b.e_up[2], $lc_c.e_up[2], $lc_d.e_up[2]),
                ]
            };
            let c0_s = &$lc_a.chains[..n_chains];
            let c1_s = &$lc_b.chains[..n_chains];
            let c2_s = &$lc_c.chains[..n_chains];
            let c3_s = &$lc_d.chains[..n_chains];
            for c_idx in 0..n_chains {
                let (ch0, ch1, ch2, ch3) = if $same {
                    let ch = &c0_s[c_idx];
                    (ch, ch, ch, ch)
                } else {
                    (&c0_s[c_idx], &c1_s[c_idx], &c2_s[c_idx], &c3_s[c_idx])
                };
                let c_arr = c_idx & 3;
                let plen = usize::from(ch0.path_len).clamp(2, INLINE_NODES);
                let f_idx = usize::from(ch0.path_inline[plen - 1]) & 7;
                if plen >= 3 {
                    let bp_ok = $s.jac.edge_c[c_arr];
                    let inv_bp = $bp_in[c_arr];
                    let bp_raw = [
                        $s.st.contact_lam_cn[c_arr],
                        $s.st.contact_lam_ctx[c_arr],
                        $s.st.contact_lam_cty[c_arr],
                    ];
                    let b_rot = [
                        F64x4::vselect(bp_ok, bp_raw[0].vmul(inv_bp), e_up_v[0]),
                        F64x4::vselect(bp_ok, bp_raw[1].vmul(inv_bp), e_up_v[1]),
                        F64x4::vselect(bp_ok, bp_raw[2].vmul(inv_bp), e_up_v[2]),
                    ];
                    let qk_base = [
                        $qkb_x[c_arr].assume_init_read(),
                        $qkb_y[c_arr].assume_init_read(),
                        $qkb_z[c_arr].assume_init_read(),
                    ];
                    let eta = $s.st.edge_lam[c_arr];
                    let qk = add3_x4(qk_base, scale3_x4(b_rot, eta));
                    let qf = $s.jac.edge_dir[c_arr];
                    let k_pos = ch0.k_pos.min(plen - 1);
                    let k_idx = usize::from(ch0.path_inline[k_pos]) & 7;
                    $s.st.qx[k_idx] = qk[0];
                    $s.st.qy[k_idx] = qk[1];
                    $s.st.qz[k_idx] = qk[2];
                    $s.st.qx[f_idx] = qf[0];
                    $s.st.qy[f_idx] = qf[1];
                    $s.st.qz[f_idx] = qf[2];
                } else {
                    let qh = [
                        $s.st.contact_lam_cn[c_arr],
                        $s.st.contact_lam_ctx[c_arr],
                        $s.st.contact_lam_cty[c_arr],
                    ];
                    let r = $s.jac.contact_g0[c_arr];
                    let l1 = if $same { F64x4::splat(ch0.l1) } else { F64x4::new(ch0.l1, ch1.l1, ch2.l1, ch3.l1) };
                    let e0 = if $same {
                        [F64x4::splat(ch0.e0[0]), F64x4::splat(ch0.e0[1]), F64x4::splat(ch0.e0[2])]
                    } else {
                        [
                            F64x4::new(ch0.e0[0], ch1.e0[0], ch2.e0[0], ch3.e0[0]),
                            F64x4::new(ch0.e0[1], ch1.e0[1], ch2.e0[1], ch3.e0[1]),
                            F64x4::new(ch0.e0[2], ch1.e0[2], ch2.e0[2], ch3.e0[2]),
                        ]
                    };
                    let m12 = r.vgt(eps12);
                    let qf_gt = add3_x4(qh, scale3_x4($s.jac.edge_dir[c_arr], l1.vmul($r_in[c_arr])));
                    let qf_le = add3_x4(qh, scale3_x4(e0, l1));
                    $s.st.qx[f_idx] = F64x4::vselect(m12, qf_gt[0], qf_le[0]);
                    $s.st.qy[f_idx] = F64x4::vselect(m12, qf_gt[1], qf_le[1]);
                    $s.st.qz[f_idx] = F64x4::vselect(m12, qf_gt[2], qf_le[2]);
                }
            }
            let (qa, qu, qv, quxv) = if !$lc_a.any_anc_moved {
                if $same {
                    if !$prev_hit || $rest_dirty {
                        for k in 0..3 {
                            $s.jac.anc_len[k] = F64x4::splat($lc_a.rest_anc_len[k]);
                        }
                    }
                    (
                        [
                            F64x4::splat($lc_a.rest_pos_inline[a_anc][0]),
                            F64x4::splat($lc_a.rest_pos_inline[a_anc][1]),
                            F64x4::splat($lc_a.rest_pos_inline[a_anc][2]),
                        ],
                        [F64x4::splat($lc_a.rest_qu[0]), F64x4::splat($lc_a.rest_qu[1]), F64x4::splat($lc_a.rest_qu[2])],
                        [F64x4::splat($lc_a.rest_qv[0]), F64x4::splat($lc_a.rest_qv[1]), F64x4::splat($lc_a.rest_qv[2])],
                        [F64x4::splat($lc_a.rest_quxv[0]), F64x4::splat($lc_a.rest_quxv[1]), F64x4::splat($lc_a.rest_quxv[2])],
                    )
                } else {
                    for k in 0..3 {
                        $s.jac.anc_len[k] = F64x4::new(
                            $lc_a.rest_anc_len[k],
                            $lc_b.rest_anc_len[k],
                            $lc_c.rest_anc_len[k],
                            $lc_d.rest_anc_len[k],
                        );
                    }
                    (
                        [
                            F64x4::new($lc_a.rest_pos_inline[a_anc][0], $lc_b.rest_pos_inline[a_anc][0], $lc_c.rest_pos_inline[a_anc][0], $lc_d.rest_pos_inline[a_anc][0]),
                            F64x4::new($lc_a.rest_pos_inline[a_anc][1], $lc_b.rest_pos_inline[a_anc][1], $lc_c.rest_pos_inline[a_anc][1], $lc_d.rest_pos_inline[a_anc][1]),
                            F64x4::new($lc_a.rest_pos_inline[a_anc][2], $lc_b.rest_pos_inline[a_anc][2], $lc_c.rest_pos_inline[a_anc][2], $lc_d.rest_pos_inline[a_anc][2]),
                        ],
                        [
                            F64x4::new($lc_a.rest_qu[0], $lc_b.rest_qu[0], $lc_c.rest_qu[0], $lc_d.rest_qu[0]),
                            F64x4::new($lc_a.rest_qu[1], $lc_b.rest_qu[1], $lc_c.rest_qu[1], $lc_d.rest_qu[1]),
                            F64x4::new($lc_a.rest_qu[2], $lc_b.rest_qu[2], $lc_c.rest_qu[2], $lc_d.rest_qu[2]),
                        ],
                        [
                            F64x4::new($lc_a.rest_qv[0], $lc_b.rest_qv[0], $lc_c.rest_qv[0], $lc_d.rest_qv[0]),
                            F64x4::new($lc_a.rest_qv[1], $lc_b.rest_qv[1], $lc_c.rest_qv[1], $lc_d.rest_qv[1]),
                            F64x4::new($lc_a.rest_qv[2], $lc_b.rest_qv[2], $lc_c.rest_qv[2], $lc_d.rest_qv[2]),
                        ],
                        [
                            F64x4::new($lc_a.rest_quxv[0], $lc_b.rest_quxv[0], $lc_c.rest_quxv[0], $lc_d.rest_quxv[0]),
                            F64x4::new($lc_a.rest_quxv[1], $lc_b.rest_quxv[1], $lc_c.rest_quxv[1], $lc_d.rest_quxv[1]),
                            F64x4::new($lc_a.rest_quxv[2], $lc_b.rest_quxv[2], $lc_c.rest_quxv[2], $lc_d.rest_quxv[2]),
                        ],
                    )
                }
            } else {
                let qa = [$s.st.qx[a_anc], $s.st.qy[a_anc], $s.st.qz[a_anc]];
                let qb = [$s.st.qx[b_anc], $s.st.qy[b_anc], $s.st.qz[b_anc]];
                let qc = [$s.st.qx[c_anc], $s.st.qy[c_anc], $s.st.qz[c_anc]];
                let qu = sub3_x4(qb, qa);
                let qv = sub3_x4(qc, qa);
                let qcb = sub3_x4(qc, qb);
                let quxv = cross3_x4(qu, qv);
                $s.jac.anc_len[0] = dot3_x4(qu, qu).vsqrt();
                $s.jac.anc_len[1] = dot3_x4(qv, qv).vsqrt();
                $s.jac.anc_len[2] = dot3_x4(qcb, qcb).vsqrt();
                (qa, qu, qv, quxv)
            };
            let inv_l = if $same {
                F64x4::splat($lc_a.inv_l_anc)
            } else {
                F64x4::new($lc_a.inv_l_anc, $lc_b.inv_l_anc, $lc_c.inv_l_anc, $lc_d.inv_l_anc)
            };
            let inv_l2 = inv_l.vmul(inv_l);
            for idx in 0..m_non_anc {
                if !$lc_a.any_anc_moved && !$lc_a.non_anc_moved_inline[idx] {
                    if $same {
                        if !$prev_hit || $rest_dirty {
                            let t0 = $lc_a.rest_node_tgt_inline[idx];
                            $s.jac.na_tgt[idx] = [F64x4::splat(t0[0]), F64x4::splat(t0[1]), F64x4::splat(t0[2])];
                        }
                    } else {
                        let (t0, t1, t2, t3) = (
                            $lc_a.rest_node_tgt_inline[idx],
                            $lc_b.rest_node_tgt_inline[idx],
                            $lc_c.rest_node_tgt_inline[idx],
                            $lc_d.rest_node_tgt_inline[idx],
                        );
                        $s.jac.na_tgt[idx] = [
                            F64x4::new(t0[0], t1[0], t2[0], t3[0]),
                            F64x4::new(t0[1], t1[1], t2[1], t3[1]),
                            F64x4::new(t0[2], t1[2], t2[2], t3[2]),
                        ];
                    }
                } else {
                    let nid = usize::from($lc_a.non_anc_inline[idx]) & 7;
                    let qd = sub3_x4([$s.st.qx[nid], $s.st.qy[nid], $s.st.qz[nid]], qa);
                    $s.jac.na_tgt[idx] = [
                        dot3_x4(qd, qu).vmul(inv_l),
                        dot3_x4(qd, qv).vmul(inv_l),
                        dot3_x4(qd, quxv).vmul(inv_l2),
                    ];
                }
            }
        }};
    }
    if skip_ik_a {
        rest_targets_dirty[0] = true;
    } else {
        ik_phase3_write_quad!(SAME_A, prev_hit_a, dirty_a, s_a, lc0, lc1, lc2, lc3, r_in_a, bp_in_a, qkb_x_a, qkb_y_a, qkb_z_a);
        rest_targets_dirty[0] = false;
    }
    if skip_ik_b {
        rest_targets_dirty[1] = true;
    } else {
        ik_phase3_write_quad!(SAME_B, prev_hit_b, dirty_b, s_b, lc4, lc5, lc6, lc7, r_in_b, bp_in_b, qkb_x_b, qkb_y_b, qkb_z_b);
        rest_targets_dirty[1] = false;
    }

    // 2. Direct quad input loading for `s_a` and `s_b` (zero `s.ik` bounce & zero unused `pre_coms` scalar unpack).
    macro_rules! load_quad_half {
        ($same:expr, $prev_hit:expr, $s:expr, $lc_a:expr, $lc_b:expr, $lc_c:expr, $lc_d:expr, $base:expr) => {{
            if !($same && $prev_hit) {
                let il = if $same {
                    F64x4::splat($lc_a.inv_l_anc)
                } else {
                    F64x4::new($lc_a.inv_l_anc, $lc_b.inv_l_anc, $lc_c.inv_l_anc, $lc_d.inv_l_anc)
                };
                $s.jac.inv_l = il;
                $s.jac.inv_l2 = il.vmul(il);
            }
            let mu_v = F64x4::new(
                lanes[$base].4,
                lanes[$base + 1].4,
                lanes[$base + 2].4,
                lanes[$base + 3].4,
            );
            $s.jac.mu_v = mu_v;
            $s.jac.grav_h_v = F64x4::new(
                lanes[$base].5 * h,
                lanes[$base + 1].5 * h,
                lanes[$base + 2].5 * h,
                lanes[$base + 3].5 * h,
            );
            let gz_v = F64x4::new(
                lanes[$base].6,
                lanes[$base + 1].6,
                lanes[$base + 2].6,
                lanes[$base + 3].6,
            );
            $s.jac.gz_v = gz_v;
            let mu_pos_mask = mu_v.vgt(zero);
            $s.jac.mu_pos_mask = mu_pos_mask;
            $s.jac.any_mu = mu_pos_mask.movemask() != 0;

            let (m0, m1, m2, m3) = (&lanes[$base].0, &lanes[$base + 1].0, &lanes[$base + 2].0, &lanes[$base + 3].0);
            let (p0, p1, p2, p3) = (&m0.pos[..n0], &m1.pos[..n0], &m2.pos[..n0], &m3.pos[..n0]);
            let (v0, v1, v2, v3) = (&m0.velocity[..n0], &m1.velocity[..n0], &m2.velocity[..n0], &m3.velocity[..n0]);
            let (l0, l1, l2, l3) = (&m0.lengths[..n0], &m1.lengths[..n0], &m2.lengths[..n0], &m3.lengths[..n0]);
            let (r0, r1, r2, r3) = (&m0.radii[..n0], &m1.radii[..n0], &m2.radii[..n0], &m3.radii[..n0]);
            let (nc0, nc1, nc2, nc3) = (
                &$lc_a.node_consts_inline[..n0],
                &$lc_b.node_consts_inline[..n0],
                &$lc_c.node_consts_inline[..n0],
                &$lc_d.node_consts_inline[..n0],
            );

            let mut rm_fin = zero.vis_finite();
            let mut m_tot = zero;
            let (mut bx, mut by, mut bz) = (zero, zero, zero);
            for i in 0..n0 {
                let pxi = F64x4::new(p0[i][0], p1[i][0], p2[i][0], p3[i][0]);
                let pyi = F64x4::new(p0[i][1], p1[i][1], p2[i][1], p3[i][1]);
                let pzi = F64x4::new(p0[i][2], p1[i][2], p2[i][2], p3[i][2]);
                $s.st.px[i] = pxi;
                $s.st.py[i] = pyi;
                $s.st.pz[i] = pzi;
                $s.st.vx[i] = F64x4::new(v0[i][0], v1[i][0], v2[i][0], v3[i][0]);
                $s.st.vy[i] = F64x4::new(v0[i][1], v1[i][1], v2[i][1], v3[i][1]);
                $s.st.vz[i] = F64x4::new(v0[i][2], v1[i][2], v2[i][2], v3[i][2]);
                let r_i = F64x4::new(r0[i], r1[i], r2[i], r3[i]);
                $s.st.rad_v[i] = r_i;
                $s.st.floor_z[i] = gz_v.vadd(r_i);
                let mi = if $same {
                    F64x4::splat(f64::from_bits($lc_a.cached_mass_bits_inline[i]))
                } else {
                    F64x4::new(m0.mass[i], m1.mass[i], m2.mass[i], m3.mass[i])
                };
                $s.st.mass_v[i] = mi;
                rm_fin = rm_fin.vand(mi.vis_finite()).vand(r_i.vis_finite());
                if !$same {
                    m_tot = m_tot.vadd(mi);
                }
                bx = bx.vadd(mi.vmul(pxi));
                by = by.vadd(mi.vmul(pyi));
                bz = bz.vadd(mi.vmul(pzi));
                if !($same && $prev_hit) {
                    if $same {
                        let nc = nc0[i];
                        $s.jac.im_arr[i] = F64x4::splat(nc.inv_m);
                        $s.jac.im_ih_arr[i] = F64x4::splat(nc.im_ih);
                        $s.jac.contact_m[i] = F64x4::splat(nc.m_eff);
                        $s.jac.contact_mh[i] = F64x4::splat(nc.mh);
                    } else {
                        $s.jac.im_arr[i] = F64x4::new(nc0[i].inv_m, nc1[i].inv_m, nc2[i].inv_m, nc3[i].inv_m);
                        $s.jac.im_ih_arr[i] = F64x4::new(nc0[i].im_ih, nc1[i].im_ih, nc2[i].im_ih, nc3[i].im_ih);
                        $s.jac.contact_m[i] = F64x4::new(nc0[i].m_eff, nc1[i].m_eff, nc2[i].m_eff, nc3[i].m_eff);
                        $s.jac.contact_mh[i] = F64x4::new(nc0[i].mh, nc1[i].mh, nc2[i].mh, nc3[i].mh);
                    }
                }
            }
            let n_edges = if $same && $prev_hit {
                let n_edges = $s.last_same_lc_nedges.min(INLINE_NODES);
                for ek in 0..n_edges {
                    let i = usize::from($s.jac.edge_child[ek]) & 7;
                    $s.jac.edge_target[ek] = F64x4::new(l0[i], l1[i], l2[i], l3[i]);
                }
                n_edges
            } else {
                let mut n_edges = 0usize;
                for i in 1..n0 {
                    let p = $s.jac.parents[i];
                    if p == 255 {
                        continue;
                    }
                    let pi = usize::from(p) & 7;
                    assert!(pi < n0);
                    let ek = n_edges & 7;
                    $s.jac.edge_child[ek] = (i & 7) as u8;
                    $s.jac.edge_parent[ek] = pi as u8;
                    $s.jac.edge_target[ek] = F64x4::new(l0[i], l1[i], l2[i], l3[i]);
                    if $same {
                        $s.jac.edge_sref[ek] = F64x4::splat(nc0[i].sref_edge);
                        $s.jac.edge_neg_inv_den[ek] = F64x4::splat(nc0[i].edge_inv_den).vneg();
                    } else {
                        $s.jac.edge_sref[ek] = F64x4::new(nc0[i].sref_edge, nc1[i].sref_edge, nc2[i].sref_edge, nc3[i].sref_edge);
                        $s.jac.edge_neg_inv_den[ek] = F64x4::new(
                            nc0[i].edge_inv_den,
                            nc1[i].edge_inv_den,
                            nc2[i].edge_inv_den,
                            nc3[i].edge_inv_den,
                        )
                        .vneg();
                    }
                    n_edges += 1;
                }
                let anc_ia = [a_anc as u8, a_anc as u8, b_anc as u8];
                let anc_ib = [b_anc as u8, c_anc as u8, c_anc as u8];
                for ak in 0..3 {
                    let ia = anc_ia[ak] & 7;
                    let ib = anc_ib[ak] & 7;
                    let mut matched_ek = 255u8;
                    for ek in 0..n_edges {
                        if ($s.jac.edge_parent[ek] & 7) == ia && ($s.jac.edge_child[ek] & 7) == ib {
                            matched_ek = ek as u8;
                            break;
                        }
                    }
                    $s.jac.anc_matched_ek[ak] = matched_ek;
                }
                if $same {
                    for k in 0..3 {
                        $s.jac.anc_sref[k] = F64x4::splat($lc_a.sref_anc[k]);
                        $s.jac.anc_neg_inv_den[k] = F64x4::splat($lc_a.anc_inv_den[k]).vneg();
                    }
                    let sn0 = &$lc_a.sref_node_inline[..m_non_anc];
                    for idx in 0..m_non_anc {
                        let ni = $s.st.non_anc_idx[idx];
                        assert!(ni < n0);
                        $s.jac.na_node[idx] = (ni & 7) as u8;
                        $s.jac.na[idx].sref = [
                            F64x4::splat(sn0[idx][0]),
                            F64x4::splat(sn0[idx][1]),
                            F64x4::splat(sn0[idx][2]),
                        ];
                    }
                } else {
                    for k in 0..3 {
                        $s.jac.anc_sref[k] = F64x4::new($lc_a.sref_anc[k], $lc_b.sref_anc[k], $lc_c.sref_anc[k], $lc_d.sref_anc[k]);
                        $s.jac.anc_neg_inv_den[k] = F64x4::new(
                            $lc_a.anc_inv_den[k],
                            $lc_b.anc_inv_den[k],
                            $lc_c.anc_inv_den[k],
                            $lc_d.anc_inv_den[k],
                        )
                        .vneg();
                    }
                    let (sn0, sn1, sn2, sn3) = (
                        &$lc_a.sref_node_inline[..m_non_anc],
                        &$lc_b.sref_node_inline[..m_non_anc],
                        &$lc_c.sref_node_inline[..m_non_anc],
                        &$lc_d.sref_node_inline[..m_non_anc],
                    );
                    for idx in 0..m_non_anc {
                        let ni = $s.st.non_anc_idx[idx];
                        assert!(ni < n0);
                        $s.jac.na_node[idx] = (ni & 7) as u8;
                        $s.jac.na[idx].sref = [
                            F64x4::new(sn0[idx][0], sn1[idx][0], sn2[idx][0], sn3[idx][0]),
                            F64x4::new(sn0[idx][1], sn1[idx][1], sn2[idx][1], sn3[idx][1]),
                            F64x4::new(sn0[idx][2], sn1[idx][2], sn2[idx][2], sn3[idx][2]),
                        ];
                    }
                }
                let (hr0, hr1, hr2, hr3) = if $same {
                    let hr = $lc_a.heading_rest_c;
                    (hr, hr, hr, hr)
                } else {
                    ($lc_a.heading_rest_c, $lc_b.heading_rest_c, $lc_c.heading_rest_c, $lc_d.heading_rest_c)
                };
                $s.jac.rest_ok_mask = i32::from(hr0.is_some())
                    | (i32::from(hr1.is_some()) << 1)
                    | (i32::from(hr2.is_some()) << 2)
                    | (i32::from(hr3.is_some()) << 3);
                let h0 = hr0.unwrap_or([0.0; 3]);
                let h1 = hr1.unwrap_or([0.0; 3]);
                let h2 = hr2.unwrap_or([0.0; 3]);
                let h3 = hr3.unwrap_or([0.0; 3]);
                $s.jac.cu_v = F64x4::new(h0[0], h1[0], h2[0], h3[0]);
                $s.jac.cw_v = F64x4::new(h0[1], h1[1], h2[1], h3[1]);
                $s.jac.cn_v = F64x4::new(h0[2], h1[2], h2[2], h3[2]);
                n_edges
            };
            $s.jac.rm_fin = rm_fin;
            let inv_mt = if $same {
                F64x4::splat($lc_a.inv_total_mass_inline)
            } else {
                F64x4::vselect(m_tot.vgt(eps18), one.vdiv(m_tot), zero)
            };
            $s.jac.inv_mt = inv_mt;
            $s.jac.bx_v = bx.vmul(inv_mt);
            $s.jac.by_v = by.vmul(inv_mt);
            $s.jac.bz_v = bz.vmul(inv_mt);
            n_edges
        }};
    }
    let n_edges_a = load_quad_half!(SAME_A, prev_hit_a, s_a, lc0, lc1, lc2, lc3, 0);
    let n_edges_b = load_quad_half!(SAME_B, prev_hit_b, s_b, lc4, lc5, lc6, lc7, 4);
    out.write(OctPrepStatus::Ok(n_edges_a, n_edges_b));
    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
}

pub(super) type QuadOctOut = (
    i32,
    i32,
    [[f64; 3]; 4],
    [f64; 4],
    [f64; 4],
    (i32, [f64; 4], [f64; 4]),
    Option<[f64; 4]>,
);

#[derive(Clone, Copy, Default)]
struct QuadProfNs {
    jac_ns: u64,
    sweeps_ns: u64,
    finish_ns: u64,
    sw_ea_ns: u64,
    sw_na_ns: u64,
    sw_ct_ns: u64,
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn build_legged_edges_ancs_masked_cold<
    const N_EDGES: usize,
    const INV_CAP: usize,
>(
    a_anc: usize,
    b_anc: usize,
    c_anc: usize,
    pair: &mut [LeggedQuadScratch; 2],
) {
    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let eps15 = F64x4::splat(1e-15);
    let anc_ia = [a_anc as u8, a_anc as u8, b_anc as u8];
    let anc_ib = [b_anc as u8, c_anc as u8, c_anc as u8];

    let [s_a, s_b] = pair;
    let mut edge_mask_a = [zero; N_EDGES];
    let mut edge_mask_b = [zero; N_EDGES];
    let mut um_aks = [0usize; 4];
    let mut n_um = 0usize;
    let mut um_mask_a = [zero; 4];
    let mut um_mask_b = [zero; 4];

    for ek in 0..N_EDGES {
        let i = usize::from(s_a.jac.edge_child[ek]) & 7;
        let pi = usize::from(s_a.jac.edge_parent[ek]) & 7;
        let dx_a = [
            s_a.st.px[i].vsub(s_a.st.px[pi]),
            s_a.st.py[i].vsub(s_a.st.py[pi]),
            s_a.st.pz[i].vsub(s_a.st.pz[pi]),
        ];
        let dx_b = [
            s_b.st.px[i].vsub(s_b.st.px[pi]),
            s_b.st.py[i].vsub(s_b.st.py[pi]),
            s_b.st.pz[i].vsub(s_b.st.pz[pi]),
        ];
        let l_a = dot3_x4(dx_a, dx_a).vsqrt();
        let l_b = dot3_x4(dx_b, dx_b).vsqrt();
        let mask_a = l_a.vgt(eps15);
        let mask_b = l_b.vgt(eps15);
        s_a.jac.edge_dir[ek] = dx_a;
        s_b.jac.edge_dir[ek] = dx_b;
        edge_mask_a[ek] = mask_a;
        edge_mask_b[ek] = mask_b;
        let tgt_a = s_a.jac.edge_target[ek];
        let tgt_b = s_b.jac.edge_target[ek];
        s_a.jac.edge_c[ek] = F64x4::vselect(mask_a, l_a.vsub(tgt_a), tgt_a.vneg());
        s_b.jac.edge_c[ek] = F64x4::vselect(mask_b, l_b.vsub(tgt_b), tgt_b.vneg());
        s_a.st.edge_lam[ek] = zero;
        s_b.st.edge_lam[ek] = zero;
        s_a.na_d_buf[ek] = F64x4::vselect(mask_a, l_a, one);
        s_b.na_d_buf[ek] = F64x4::vselect(mask_b, l_b, one);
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
            let dx_b = [
                s_b.st.px[ib].vsub(s_b.st.px[ia]),
                s_b.st.py[ib].vsub(s_b.st.py[ia]),
                s_b.st.pz[ib].vsub(s_b.st.pz[ia]),
            ];
            let l_a = dot3_x4(dx_a, dx_a).vsqrt();
            let l_b = dot3_x4(dx_b, dx_b).vsqrt();
            let mask_a = l_a.vgt(eps15);
            let mask_b = l_b.vgt(eps15);
            s_a.jac.anc_dir[ak] = dx_a;
            s_b.jac.anc_dir[ak] = dx_b;
            let alen_a = s_a.jac.anc_len[ak];
            let alen_b = s_b.jac.anc_len[ak];
            s_a.jac.anc_c[ak] = F64x4::vselect(mask_a, l_a.vsub(alen_a), alen_a.vneg());
            s_b.jac.anc_c[ak] = F64x4::vselect(mask_b, l_b.vsub(alen_b), alen_b.vneg());
            s_a.st.anc_lam[ak] = zero;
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
            s_a.jac.anc_c[ak] =
                F64x4::vselect(edge_mask_a[ek], s_a.na_d_buf[ek].vsub(alen_a), alen_a.vneg());
            s_b.jac.anc_c[ak] =
                F64x4::vselect(edge_mask_b[ek], s_b.na_d_buf[ek].vsub(alen_b), alen_b.vneg());
            s_a.st.anc_lam[ak] = zero;
            s_b.st.anc_lam[ak] = zero;
        }
    }

    let total_inv = (N_EDGES + n_um).min(INV_CAP);
    montgomery_inv_x4_dual_inplace::<INV_CAP>(
        &mut s_a.na_d_buf[..total_inv],
        &mut s_b.na_d_buf[..total_inv],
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
    crate::simd4::vzeroupper_after_ptr_win64(pair as *const [LeggedQuadScratch; 2]);
}

#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn build_legged_substep_jac_x8_opt<
    const N: usize,
    const N_EDGES: usize,
    const M_NA: usize,
    const INV_CAP: usize,
    const D_CAP: usize,
>(
    a_anc: usize,
    b_anc: usize,
    c_anc: usize,
    pair: &mut [LeggedQuadScratch; 2],
) {
    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let eps15 = F64x4::splat(1e-15);
    let anc_ia = [a_anc as u8, a_anc as u8, b_anc as u8];
    let anc_ib = [b_anc as u8, c_anc as u8, c_anc as u8];

    let (all_ok_a, all_ok_b, n_um, um_aks) = {
        let [s_a, s_b] = pair;
        macro_rules! prep_edges_ancs_half {
            ($s:expr) => {{
                let grav_h = $s.jac.grav_h_v;
                for i in 0..N {
                    $s.st.vz[i] = $s.st.vz[i].vsub(grav_h);
                    let raw_g0 = $s.st.pz[i].vsub($s.st.floor_z[i]);
                    $s.jac.contact_g0[i] = F64x4::vselect(raw_g0.vlt(zero), zero, raw_g0);
                    $s.st.contact_lam_cn[i] = zero;
                    $s.st.contact_lam_ctx[i] = zero;
                    $s.st.contact_lam_cty[i] = zero;
                }
                let mut all_ok = one.vgt(zero);
                for ek in 0..N_EDGES {
                    let i = usize::from($s.jac.edge_child[ek]) & 7;
                    let pi = usize::from($s.jac.edge_parent[ek]) & 7;
                    let dx = [
                        $s.st.px[i].vsub($s.st.px[pi]),
                        $s.st.py[i].vsub($s.st.py[pi]),
                        $s.st.pz[i].vsub($s.st.pz[pi]),
                    ];
                    let l = dot3_x4(dx, dx).vsqrt();
                    all_ok = all_ok.vand(l.vgt(eps15));
                    $s.jac.edge_dir[ek] = dx;
                    $s.jac.edge_c[ek] = l.vsub($s.jac.edge_target[ek]);
                    $s.st.edge_lam[ek] = zero;
                    $s.na_d_buf[ek] = l;
                }
                let mut um_aks = [0usize; 4];
                let mut n_um = 0usize;
                for ak in 0..3 {
                    let matched_ek = usize::from($s.jac.anc_matched_ek[ak]);
                    if matched_ek >= N_EDGES {
                        let ia = usize::from(anc_ia[ak]) & 7;
                        let ib = usize::from(anc_ib[ak]) & 7;
                        let dx = [
                            $s.st.px[ib].vsub($s.st.px[ia]),
                            $s.st.py[ib].vsub($s.st.py[ia]),
                            $s.st.pz[ib].vsub($s.st.pz[ia]),
                        ];
                        let l = dot3_x4(dx, dx).vsqrt();
                        all_ok = all_ok.vand(l.vgt(eps15));
                        $s.jac.anc_dir[ak] = dx;
                        $s.jac.anc_c[ak] = l.vsub($s.jac.anc_len[ak]);
                        $s.st.anc_lam[ak] = zero;
                        if n_um < 3 {
                            let u_slot = n_um;
                            let slot = (N_EDGES + u_slot).min(INV_CAP - 1);
                            um_aks[u_slot] = ak;
                            $s.na_d_buf[slot] = l;
                            n_um += 1;
                        }
                    } else {
                        let ek = matched_ek.min(N_EDGES - 1);
                        $s.jac.anc_c[ak] = $s.na_d_buf[ek].vsub($s.jac.anc_len[ak]);
                        $s.st.anc_lam[ak] = zero;
                    }
                }
                (all_ok.movemask() == 15, n_um, um_aks)
            }};
        }
        let (ok_a, n_um_a, um_aks_a) = prep_edges_ancs_half!(s_a);
        let (ok_b, _n_um_b, _um_aks_b) = prep_edges_ancs_half!(s_b);
        (ok_a, ok_b, n_um_a, um_aks_a)
    };

    if all_ok_a && all_ok_b {
        let [s_a, s_b] = pair;
        let total_inv = (N_EDGES + n_um).min(INV_CAP);
        montgomery_inv_x4_dual_inplace::<INV_CAP>(
            &mut s_a.na_d_buf[..total_inv],
            &mut s_b.na_d_buf[..total_inv],
        );

        macro_rules! scale_edges_ancs_half {
            ($s:expr) => {{
                for ek in 0..N_EDGES {
                    let inv_len = $s.na_d_buf[ek];
                    let dx = $s.jac.edge_dir[ek];
                    $s.jac.edge_dir[ek] = [
                        dx[0].vmul(inv_len),
                        dx[1].vmul(inv_len),
                        dx[2].vmul(inv_len),
                    ];
                }
                for ak in 0..3 {
                    let matched_ek = usize::from($s.jac.anc_matched_ek[ak]);
                    if matched_ek < N_EDGES {
                        let ek = matched_ek.min(N_EDGES - 1);
                        $s.jac.anc_dir[ak] = $s.jac.edge_dir[ek];
                    }
                }
                for u_i in 0..n_um.min(3) {
                    let ak = um_aks[u_i].min(2);
                    let slot = (N_EDGES + u_i).min(INV_CAP - 1);
                    let inv_len = $s.na_d_buf[slot];
                    let dx = $s.jac.anc_dir[ak];
                    $s.jac.anc_dir[ak] = [
                        dx[0].vmul(inv_len),
                        dx[1].vmul(inv_len),
                        dx[2].vmul(inv_len),
                    ];
                }
            }};
        }
        scale_edges_ancs_half!(s_a);
        scale_edges_ancs_half!(s_b);
    } else {
        build_legged_edges_ancs_masked_cold::<N_EDGES, INV_CAP>(a_anc, b_anc, c_anc, pair);
    }
    let [s_a, s_b] = pair;

    let m_na_rt = core::hint::black_box(M_NA).min(MAX_NON_ANC);
    macro_rules! build_na_jac_quad {
        ($s:expr) => {{
            let inv_l = $s.jac.inv_l;
            let inv_l2 = $s.jac.inv_l2;
            let xa = [$s.st.px[a_anc], $s.st.py[a_anc], $s.st.pz[a_anc]];
            let u = sub3_x4([$s.st.px[b_anc], $s.st.py[b_anc], $s.st.pz[b_anc]], xa);
            let v = sub3_x4([$s.st.px[c_anc], $s.st.py[c_anc], $s.st.pz[c_anc]], xa);
            let uxv = cross3_x4(u, v);
            let (g1i2, g2i2, g3i2) = {
                let g1i = scale3_x4(u, inv_l);
                let g2i = scale3_x4(v, inv_l);
                let g3i = scale3_x4(uxv, inv_l2);
                $s.jac.g1i = g1i;
                $s.jac.g2i = g2i;
                $s.jac.g3i = g3i;
                (dot3_x4(g1i, g1i), dot3_x4(g2i, g2i), dot3_x4(g3i, g3i))
            };
            let im_a = $s.jac.im_arr[a_anc];
            let im_b = $s.jac.im_arr[b_anc];
            let im_c = $s.jac.im_arr[c_anc];
            for idx in 0..m_na_rt {
                let i = usize::from($s.jac.na_node[idx]) & 7;
                let im_i = $s.jac.im_arr[i];
                let d = sub3_x4([$s.st.px[i], $s.st.py[i], $s.st.pz[i]], xa);
                let dl = scale3_x4(d, inv_l);
                let dl2 = dot3_x4(dl, dl);
                {
                    let g1s = add3_x4($s.jac.g1i, dl);
                    $s.jac.na[idx].dl = dl;
                    $s.jac.na[idx].g1s = g1s;
                    $s.jac.na[idx].c[0] = dot3_x4(d, u).vmul(inv_l).vsub($s.jac.na_tgt[idx][0]);
                    $s.na_d_buf[3 * idx] = im_i
                        .vmul(g1i2)
                        .vadd(im_b.vmul(dl2))
                        .vadd(im_a.vmul(dot3_x4(g1s, g1s)))
                        .vadd($s.jac.na[idx].sref[0]);
                }
                {
                    let g2s = add3_x4($s.jac.g2i, dl);
                    $s.jac.na[idx].g2s = g2s;
                    $s.jac.na[idx].c[1] = dot3_x4(d, v).vmul(inv_l).vsub($s.jac.na_tgt[idx][1]);
                    $s.na_d_buf[3 * idx + 1] = im_i
                        .vmul(g2i2)
                        .vadd(im_c.vmul(dl2))
                        .vadd(im_a.vmul(dot3_x4(g2s, g2s)))
                        .vadd($s.jac.na[idx].sref[1]);
                }
                {
                    let vxd = scale3_x4(cross3_x4(v, d), inv_l2);
                    let dxu = scale3_x4(cross3_x4(d, u), inv_l2);
                    $s.jac.na[idx].vxd = vxd;
                    $s.jac.na[idx].dxu = dxu;
                    let g3s = add3_x4(add3_x4($s.jac.g3i, vxd), dxu);
                    $s.jac.na[idx].g3s = g3s;
                    $s.jac.na[idx].c[2] =
                        dot3_x4(d, uxv).vmul(inv_l2).vsub($s.jac.na_tgt[idx][2]);
                    $s.na_d_buf[3 * idx + 2] = im_i
                        .vmul(g3i2)
                        .vadd(im_b.vmul(dot3_x4(vxd, vxd)))
                        .vadd(im_c.vmul(dot3_x4(dxu, dxu)))
                        .vadd(im_a.vmul(dot3_x4(g3s, g3s)))
                        .vadd($s.jac.na[idx].sref[2]);
                }
                $s.st.na_lam[idx] = [zero; 3];
            }
        }};
    }
    build_na_jac_quad!(s_a);
    build_na_jac_quad!(s_b);
    montgomery_inv_x4_dual_inplace::<D_CAP>(
        &mut s_a.na_d_buf[..3 * m_na_rt],
        &mut s_b.na_d_buf[..3 * m_na_rt],
    );
    for idx in 0..m_na_rt {
        s_a.jac.na[idx].nid = [
            s_a.na_d_buf[3 * idx].vneg(),
            s_a.na_d_buf[3 * idx + 1].vneg(),
            s_a.na_d_buf[3 * idx + 2].vneg(),
        ];
    }
    for idx in 0..m_na_rt {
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
unsafe extern "sysv64-unwind" fn step_legged_sweeps_x8_opt<
    const N: usize,
    const N_EDGES: usize,
    const M_NA: usize,
    const SWEEPS: usize,
    const ALL_MU_POS: bool,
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
    prof_acc: &mut QuadProfNs,
) {
    let ts0 = if PROF {
        Some(std::time::Instant::now())
    } else {
        None
    };

    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let h_v = F64x4::splat(h);
    let eps60 = F64x4::splat(1e-60);
    let [s_a, s_b] = pair;
    let jac_a = &s_a.jac;
    let jac_b = &s_b.jac;
    let st_a = &mut s_a.st;
    let st_b = &mut s_b.st;

    let mut cna: u8 = 0;
    let mut cta: u8 = 0;
    let mut cnb: u8 = 0;
    let mut ctb: u8 = 0;

    let a_anc = a_anc & 7;
    let b_anc = b_anc & 7;
    let c_anc = c_anc & 7;
    assert!(a_anc != b_anc && a_anc != c_anc && b_anc != c_anc);

    let sweeps_rt = core::hint::black_box(SWEEPS);
    let m_na_rt = core::hint::black_box(M_NA).min(MAX_NON_ANC);
    let n_ct_rt = core::hint::black_box(N).min(INLINE_NODES);

    for _sw in 0..sweeps_rt {
        let te0 = if PROF {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Edges interleaved (`s_a`, `s_b`) with minimal live YMMs (component-wise).
        for k in 0..N_EDGES {
            let i = usize::from(jac_a.edge_child[k]) & 7;
            let pi = usize::from(jac_a.edge_parent[k]) & 7;
            debug_assert!(i != pi);

            let mut jv_a = jac_a.edge_dir[k][0].vmul(st_a.vx[i].vsub(st_a.vx[pi]));
            let mut jv_b = jac_b.edge_dir[k][0].vmul(st_b.vx[i].vsub(st_b.vx[pi]));
            jv_a = jv_a.vadd(jac_a.edge_dir[k][1].vmul(st_a.vy[i].vsub(st_a.vy[pi])));
            jv_b = jv_b.vadd(jac_b.edge_dir[k][1].vmul(st_b.vy[i].vsub(st_b.vy[pi])));
            jv_a = jv_a.vadd(jac_a.edge_dir[k][2].vmul(st_a.vz[i].vsub(st_a.vz[pi])));
            jv_b = jv_b.vadd(jac_b.edge_dir[k][2].vmul(st_b.vz[i].vsub(st_b.vz[pi])));

            let old_la = st_a.edge_lam[k];
            let dl_a = jac_a.edge_c[k]
                .vadd(h_v.vmul(jv_a))
                .vadd(jac_a.edge_sref[k].vmul(old_la))
                .vmul(jac_a.edge_neg_inv_den[k]);
            st_a.edge_lam[k] = old_la.vadd(dl_a);

            let old_lb = st_b.edge_lam[k];
            let dl_b = jac_b.edge_c[k]
                .vadd(h_v.vmul(jv_b))
                .vadd(jac_b.edge_sref[k].vmul(old_lb))
                .vmul(jac_b.edge_neg_inv_den[k]);
            st_b.edge_lam[k] = old_lb.vadd(dl_b);

            let sci_a = jac_a.im_ih_arr[i].vmul(dl_a);
            let scp_a = jac_a.im_ih_arr[pi].vmul(dl_a);
            let sci_b = jac_b.im_ih_arr[i].vmul(dl_b);
            let scp_b = jac_b.im_ih_arr[pi].vmul(dl_b);
            {
                let d0_a = jac_a.edge_dir[k][0];
                let d0_b = jac_b.edge_dir[k][0];
                st_a.vx[i] = st_a.vx[i].vadd(d0_a.vmul(sci_a));
                st_a.vx[pi] = st_a.vx[pi].vsub(d0_a.vmul(scp_a));
                st_b.vx[i] = st_b.vx[i].vadd(d0_b.vmul(sci_b));
                st_b.vx[pi] = st_b.vx[pi].vsub(d0_b.vmul(scp_b));
            }
            {
                let d1_a = jac_a.edge_dir[k][1];
                let d1_b = jac_b.edge_dir[k][1];
                st_a.vy[i] = st_a.vy[i].vadd(d1_a.vmul(sci_a));
                st_a.vy[pi] = st_a.vy[pi].vsub(d1_a.vmul(scp_a));
                st_b.vy[i] = st_b.vy[i].vadd(d1_b.vmul(sci_b));
                st_b.vy[pi] = st_b.vy[pi].vsub(d1_b.vmul(scp_b));
            }
            {
                let d2_a = jac_a.edge_dir[k][2];
                let d2_b = jac_b.edge_dir[k][2];
                st_a.vz[i] = st_a.vz[i].vadd(d2_a.vmul(sci_a));
                st_a.vz[pi] = st_a.vz[pi].vsub(d2_a.vmul(scp_a));
                st_b.vz[i] = st_b.vz[i].vadd(d2_b.vmul(sci_b));
                st_b.vz[pi] = st_b.vz[pi].vsub(d2_b.vmul(scp_b));
            }
        }

        // Anchors component-wise (`s_a`, `s_b`) directly on L1d `st_a`/`st_b`.
        let anc_ia = [a_anc, a_anc, b_anc];
        let anc_ib = [b_anc, c_anc, c_anc];
        let n_anc_rt = core::hint::black_box(3usize);
        for ak in 0..n_anc_rt {
            let ia = anc_ia[ak] & 7;
            let ib = anc_ib[ak] & 7;

            let mut jv_a = jac_a.anc_dir[ak][0].vmul(st_a.vx[ib].vsub(st_a.vx[ia]));
            let mut jv_b = jac_b.anc_dir[ak][0].vmul(st_b.vx[ib].vsub(st_b.vx[ia]));
            jv_a = jv_a.vadd(jac_a.anc_dir[ak][1].vmul(st_a.vy[ib].vsub(st_a.vy[ia])));
            jv_b = jv_b.vadd(jac_b.anc_dir[ak][1].vmul(st_b.vy[ib].vsub(st_b.vy[ia])));
            jv_a = jv_a.vadd(jac_a.anc_dir[ak][2].vmul(st_a.vz[ib].vsub(st_a.vz[ia])));
            jv_b = jv_b.vadd(jac_b.anc_dir[ak][2].vmul(st_b.vz[ib].vsub(st_b.vz[ia])));

            let old_la = st_a.anc_lam[ak];
            let dl_a = jac_a.anc_c[ak]
                .vadd(h_v.vmul(jv_a))
                .vadd(jac_a.anc_sref[ak].vmul(old_la))
                .vmul(jac_a.anc_neg_inv_den[ak]);
            st_a.anc_lam[ak] = old_la.vadd(dl_a);

            let old_lb = st_b.anc_lam[ak];
            let dl_b = jac_b.anc_c[ak]
                .vadd(h_v.vmul(jv_b))
                .vadd(jac_b.anc_sref[ak].vmul(old_lb))
                .vmul(jac_b.anc_neg_inv_den[ak]);
            st_b.anc_lam[ak] = old_lb.vadd(dl_b);

            let sc2_a = jac_a.im_ih_arr[ib].vmul(dl_a);
            let sc1_a = jac_a.im_ih_arr[ia].vmul(dl_a);
            let sc2_b = jac_b.im_ih_arr[ib].vmul(dl_b);
            let sc1_b = jac_b.im_ih_arr[ia].vmul(dl_b);
            {
                let a0_a = jac_a.anc_dir[ak][0];
                let a0_b = jac_b.anc_dir[ak][0];
                st_a.vx[ib] = st_a.vx[ib].vadd(a0_a.vmul(sc2_a));
                st_a.vx[ia] = st_a.vx[ia].vsub(a0_a.vmul(sc1_a));
                st_b.vx[ib] = st_b.vx[ib].vadd(a0_b.vmul(sc2_b));
                st_b.vx[ia] = st_b.vx[ia].vsub(a0_b.vmul(sc1_b));
            }
            {
                let a1_a = jac_a.anc_dir[ak][1];
                let a1_b = jac_b.anc_dir[ak][1];
                st_a.vy[ib] = st_a.vy[ib].vadd(a1_a.vmul(sc2_a));
                st_a.vy[ia] = st_a.vy[ia].vsub(a1_a.vmul(sc1_a));
                st_b.vy[ib] = st_b.vy[ib].vadd(a1_b.vmul(sc2_b));
                st_b.vy[ia] = st_b.vy[ia].vsub(a1_b.vmul(sc1_b));
            }
            {
                let a2_a = jac_a.anc_dir[ak][2];
                let a2_b = jac_b.anc_dir[ak][2];
                st_a.vz[ib] = st_a.vz[ib].vadd(a2_a.vmul(sc2_a));
                st_a.vz[ia] = st_a.vz[ia].vsub(a2_a.vmul(sc1_a));
                st_b.vz[ib] = st_b.vz[ib].vadd(a2_b.vmul(sc2_b));
                st_b.vz[ia] = st_b.vz[ia].vsub(a2_b.vmul(sc1_b));
            }
        }

        let tna0 = if let Some(s0) = te0 {
            let now = std::time::Instant::now();
            prof_acc.sw_ea_ns += now.saturating_duration_since(s0).as_nanos() as u64;
            Some(now)
        } else {
            None
        };

        // Non-anchor sweeps: stream component-by-component directly against L1d `st_a`/`st_b`
        // (eliminating cross-row `vi_a`/`vi_b` YMM pressure and stack spills, 0-ULP bit-exact).
        const OFF_DL0: usize = core::mem::offset_of!(LeggedNaRow, dl);
        const OFF_DL1: usize = OFF_DL0 + 32;
        const OFF_DL2: usize = OFF_DL0 + 64;
        for idx in 0..m_na_rt {
            let i = usize::from(jac_a.na_node[idx]) & 7;
            debug_assert!(i != a_anc && i != b_anc && i != c_anc);
            let ra = &jac_a.na[idx];
            let rb = &jac_b.na[idx];

            // Row 1: d . u / L
            {
                let (mut t1_a, mut t2_a) = {
                    let va_x = st_a.vx[a_anc];
                    (
                        jac_a.g1i[0].vmul(st_a.vx[i].vsub(va_x)),
                        ra.dl[0].vmul(st_a.vx[b_anc].vsub(va_x)),
                    )
                };
                let (mut t1_b, mut t2_b) = {
                    let va_x = st_b.vx[a_anc];
                    (
                        jac_b.g1i[0].vmul(st_b.vx[i].vsub(va_x)),
                        rb.dl[0].vmul(st_b.vx[b_anc].vsub(va_x)),
                    )
                };
                {
                    let va_y = st_a.vy[a_anc];
                    t1_a = t1_a.vadd(jac_a.g1i[1].vmul(st_a.vy[i].vsub(va_y)));
                    t2_a = t2_a.vadd(ra.dl[1].vmul(st_a.vy[b_anc].vsub(va_y)));
                }
                {
                    let va_y = st_b.vy[a_anc];
                    t1_b = t1_b.vadd(jac_b.g1i[1].vmul(st_b.vy[i].vsub(va_y)));
                    t2_b = t2_b.vadd(rb.dl[1].vmul(st_b.vy[b_anc].vsub(va_y)));
                }
                {
                    let va_z = st_a.vz[a_anc];
                    t1_a = t1_a.vadd(jac_a.g1i[2].vmul(st_a.vz[i].vsub(va_z)));
                    t2_a = t2_a.vadd(ra.dl[2].vmul(st_a.vz[b_anc].vsub(va_z)));
                }
                {
                    let va_z = st_b.vz[a_anc];
                    t1_b = t1_b.vadd(jac_b.g1i[2].vmul(st_b.vz[i].vsub(va_z)));
                    t2_b = t2_b.vadd(rb.dl[2].vmul(st_b.vz[b_anc].vsub(va_z)));
                }
                let jv1_a = t1_a.vadd(t2_a);
                let jv1_b = t1_b.vadd(t2_b);

                let old_l_a = st_a.na_lam[idx][0];
                let dl1_a = ra.c[0]
                    .vadd(h_v.vmul(jv1_a))
                    .vadd(ra.sref[0].vmul(old_l_a))
                    .vmul(ra.nid[0]);
                st_a.na_lam[idx][0] = old_l_a.vadd(dl1_a);

                let old_l_b = st_b.na_lam[idx][0];
                let dl1_b = rb.c[0]
                    .vadd(h_v.vmul(jv1_b))
                    .vadd(rb.sref[0].vmul(old_l_b))
                    .vmul(rb.nid[0]);
                st_b.na_lam[idx][0] = old_l_b.vadd(dl1_b);

                {
                    let si_a = jac_a.im_ih_arr[i].vmul(dl1_a);
                    let sb_a = jac_a.im_ih_arr[b_anc].vmul(dl1_a);
                    let sa_a = jac_a.im_ih_arr[a_anc].vmul(dl1_a);
                    st_a.vx[i] = st_a.vx[i].vadd(jac_a.g1i[0].vmul(si_a));
                    st_a.vx[a_anc] = st_a.vx[a_anc].vsub(ra.g1s[0].vmul(sa_a));
                    st_a.vx[b_anc] = st_a.vx[b_anc].vadd(vmul_na_row_off::<OFF_DL0>(ra, sb_a));
                    st_a.vy[i] = st_a.vy[i].vadd(jac_a.g1i[1].vmul(si_a));
                    st_a.vy[a_anc] = st_a.vy[a_anc].vsub(ra.g1s[1].vmul(sa_a));
                    st_a.vy[b_anc] = st_a.vy[b_anc].vadd(vmul_na_row_off::<OFF_DL1>(ra, sb_a));
                    st_a.vz[i] = st_a.vz[i].vadd(jac_a.g1i[2].vmul(si_a));
                    st_a.vz[a_anc] = st_a.vz[a_anc].vsub(ra.g1s[2].vmul(sa_a));
                    st_a.vz[b_anc] = st_a.vz[b_anc].vadd(vmul_na_row_off::<OFF_DL2>(ra, sb_a));
                }
                {
                    let si_b = jac_b.im_ih_arr[i].vmul(dl1_b);
                    let sb_b = jac_b.im_ih_arr[b_anc].vmul(dl1_b);
                    let sa_b = jac_b.im_ih_arr[a_anc].vmul(dl1_b);
                    st_b.vx[i] = st_b.vx[i].vadd(jac_b.g1i[0].vmul(si_b));
                    st_b.vx[a_anc] = st_b.vx[a_anc].vsub(rb.g1s[0].vmul(sa_b));
                    st_b.vx[b_anc] = st_b.vx[b_anc].vadd(vmul_na_row_off::<OFF_DL0>(rb, sb_b));
                    st_b.vy[i] = st_b.vy[i].vadd(jac_b.g1i[1].vmul(si_b));
                    st_b.vy[a_anc] = st_b.vy[a_anc].vsub(rb.g1s[1].vmul(sa_b));
                    st_b.vy[b_anc] = st_b.vy[b_anc].vadd(vmul_na_row_off::<OFF_DL1>(rb, sb_b));
                    st_b.vz[i] = st_b.vz[i].vadd(jac_b.g1i[2].vmul(si_b));
                    st_b.vz[a_anc] = st_b.vz[a_anc].vsub(rb.g1s[2].vmul(sa_b));
                    st_b.vz[b_anc] = st_b.vz[b_anc].vadd(vmul_na_row_off::<OFF_DL2>(rb, sb_b));
                }
            }

            // Row 2: d . v / L
            {
                let (mut t1_a, mut t2_a) = {
                    let va_x = st_a.vx[a_anc];
                    (
                        jac_a.g2i[0].vmul(st_a.vx[i].vsub(va_x)),
                        vmul_na_row_off::<OFF_DL0>(ra, st_a.vx[c_anc].vsub(va_x)),
                    )
                };
                let (mut t1_b, mut t2_b) = {
                    let va_x = st_b.vx[a_anc];
                    (
                        jac_b.g2i[0].vmul(st_b.vx[i].vsub(va_x)),
                        vmul_na_row_off::<OFF_DL0>(rb, st_b.vx[c_anc].vsub(va_x)),
                    )
                };
                {
                    let va_y = st_a.vy[a_anc];
                    t1_a = t1_a.vadd(jac_a.g2i[1].vmul(st_a.vy[i].vsub(va_y)));
                    t2_a = t2_a.vadd(vmul_na_row_off::<OFF_DL1>(ra, st_a.vy[c_anc].vsub(va_y)));
                }
                {
                    let va_y = st_b.vy[a_anc];
                    t1_b = t1_b.vadd(jac_b.g2i[1].vmul(st_b.vy[i].vsub(va_y)));
                    t2_b = t2_b.vadd(vmul_na_row_off::<OFF_DL1>(rb, st_b.vy[c_anc].vsub(va_y)));
                }
                {
                    let va_z = st_a.vz[a_anc];
                    t1_a = t1_a.vadd(jac_a.g2i[2].vmul(st_a.vz[i].vsub(va_z)));
                    t2_a = t2_a.vadd(vmul_na_row_off::<OFF_DL2>(ra, st_a.vz[c_anc].vsub(va_z)));
                }
                {
                    let va_z = st_b.vz[a_anc];
                    t1_b = t1_b.vadd(jac_b.g2i[2].vmul(st_b.vz[i].vsub(va_z)));
                    t2_b = t2_b.vadd(vmul_na_row_off::<OFF_DL2>(rb, st_b.vz[c_anc].vsub(va_z)));
                }
                let jv2_a = t1_a.vadd(t2_a);
                let jv2_b = t1_b.vadd(t2_b);

                let old_l_a = st_a.na_lam[idx][1];
                let dl2_a = ra.c[1]
                    .vadd(h_v.vmul(jv2_a))
                    .vadd(ra.sref[1].vmul(old_l_a))
                    .vmul(ra.nid[1]);
                st_a.na_lam[idx][1] = old_l_a.vadd(dl2_a);

                let old_l_b = st_b.na_lam[idx][1];
                let dl2_b = rb.c[1]
                    .vadd(h_v.vmul(jv2_b))
                    .vadd(rb.sref[1].vmul(old_l_b))
                    .vmul(rb.nid[1]);
                st_b.na_lam[idx][1] = old_l_b.vadd(dl2_b);

                {
                    let si_a = jac_a.im_ih_arr[i].vmul(dl2_a);
                    let sc_a = jac_a.im_ih_arr[c_anc].vmul(dl2_a);
                    let sa_a = jac_a.im_ih_arr[a_anc].vmul(dl2_a);
                    st_a.vx[i] = st_a.vx[i].vadd(jac_a.g2i[0].vmul(si_a));
                    st_a.vx[a_anc] = st_a.vx[a_anc].vsub(ra.g2s[0].vmul(sa_a));
                    st_a.vx[c_anc] = st_a.vx[c_anc].vadd(vmul_na_row_off::<OFF_DL0>(ra, sc_a));
                    st_a.vy[i] = st_a.vy[i].vadd(jac_a.g2i[1].vmul(si_a));
                    st_a.vy[a_anc] = st_a.vy[a_anc].vsub(ra.g2s[1].vmul(sa_a));
                    st_a.vy[c_anc] = st_a.vy[c_anc].vadd(vmul_na_row_off::<OFF_DL1>(ra, sc_a));
                    st_a.vz[i] = st_a.vz[i].vadd(jac_a.g2i[2].vmul(si_a));
                    st_a.vz[a_anc] = st_a.vz[a_anc].vsub(ra.g2s[2].vmul(sa_a));
                    st_a.vz[c_anc] = st_a.vz[c_anc].vadd(vmul_na_row_off::<OFF_DL2>(ra, sc_a));
                }
                {
                    let si_b = jac_b.im_ih_arr[i].vmul(dl2_b);
                    let sc_b = jac_b.im_ih_arr[c_anc].vmul(dl2_b);
                    let sa_b = jac_b.im_ih_arr[a_anc].vmul(dl2_b);
                    st_b.vx[i] = st_b.vx[i].vadd(jac_b.g2i[0].vmul(si_b));
                    st_b.vx[a_anc] = st_b.vx[a_anc].vsub(rb.g2s[0].vmul(sa_b));
                    st_b.vx[c_anc] = st_b.vx[c_anc].vadd(vmul_na_row_off::<OFF_DL0>(rb, sc_b));
                    st_b.vy[i] = st_b.vy[i].vadd(jac_b.g2i[1].vmul(si_b));
                    st_b.vy[a_anc] = st_b.vy[a_anc].vsub(rb.g2s[1].vmul(sa_b));
                    st_b.vy[c_anc] = st_b.vy[c_anc].vadd(vmul_na_row_off::<OFF_DL1>(rb, sc_b));
                    st_b.vz[i] = st_b.vz[i].vadd(jac_b.g2i[2].vmul(si_b));
                    st_b.vz[a_anc] = st_b.vz[a_anc].vsub(rb.g2s[2].vmul(sa_b));
                    st_b.vz[c_anc] = st_b.vz[c_anc].vadd(vmul_na_row_off::<OFF_DL2>(rb, sc_b));
                }
            }

            // Row 3: d . (u x v) / L^2
            {
                let (mut t1_a, mut t2_a, mut t3_a) = {
                    let va_x = st_a.vx[a_anc];
                    (
                        jac_a.g3i[0].vmul(st_a.vx[i].vsub(va_x)),
                        ra.vxd[0].vmul(st_a.vx[b_anc].vsub(va_x)),
                        ra.dxu[0].vmul(st_a.vx[c_anc].vsub(va_x)),
                    )
                };
                let (mut t1_b, mut t2_b, mut t3_b) = {
                    let va_x = st_b.vx[a_anc];
                    (
                        jac_b.g3i[0].vmul(st_b.vx[i].vsub(va_x)),
                        rb.vxd[0].vmul(st_b.vx[b_anc].vsub(va_x)),
                        rb.dxu[0].vmul(st_b.vx[c_anc].vsub(va_x)),
                    )
                };
                {
                    let va_y = st_a.vy[a_anc];
                    t1_a = t1_a.vadd(jac_a.g3i[1].vmul(st_a.vy[i].vsub(va_y)));
                    t2_a = t2_a.vadd(ra.vxd[1].vmul(st_a.vy[b_anc].vsub(va_y)));
                    t3_a = t3_a.vadd(ra.dxu[1].vmul(st_a.vy[c_anc].vsub(va_y)));
                }
                {
                    let va_y = st_b.vy[a_anc];
                    t1_b = t1_b.vadd(jac_b.g3i[1].vmul(st_b.vy[i].vsub(va_y)));
                    t2_b = t2_b.vadd(rb.vxd[1].vmul(st_b.vy[b_anc].vsub(va_y)));
                    t3_b = t3_b.vadd(rb.dxu[1].vmul(st_b.vy[c_anc].vsub(va_y)));
                }
                {
                    let va_z = st_a.vz[a_anc];
                    t1_a = t1_a.vadd(jac_a.g3i[2].vmul(st_a.vz[i].vsub(va_z)));
                    t2_a = t2_a.vadd(ra.vxd[2].vmul(st_a.vz[b_anc].vsub(va_z)));
                    t3_a = t3_a.vadd(ra.dxu[2].vmul(st_a.vz[c_anc].vsub(va_z)));
                }
                {
                    let va_z = st_b.vz[a_anc];
                    t1_b = t1_b.vadd(jac_b.g3i[2].vmul(st_b.vz[i].vsub(va_z)));
                    t2_b = t2_b.vadd(rb.vxd[2].vmul(st_b.vz[b_anc].vsub(va_z)));
                    t3_b = t3_b.vadd(rb.dxu[2].vmul(st_b.vz[c_anc].vsub(va_z)));
                }
                let jv3_a = t1_a.vadd(t2_a).vadd(t3_a);
                let jv3_b = t1_b.vadd(t2_b).vadd(t3_b);

                let old_l_a = st_a.na_lam[idx][2];
                let dl3_a = ra.c[2]
                    .vadd(h_v.vmul(jv3_a))
                    .vadd(ra.sref[2].vmul(old_l_a))
                    .vmul(ra.nid[2]);
                st_a.na_lam[idx][2] = old_l_a.vadd(dl3_a);

                let old_l_b = st_b.na_lam[idx][2];
                let dl3_b = rb.c[2]
                    .vadd(h_v.vmul(jv3_b))
                    .vadd(rb.sref[2].vmul(old_l_b))
                    .vmul(rb.nid[2]);
                st_b.na_lam[idx][2] = old_l_b.vadd(dl3_b);

                const OFF_VXD0: usize = core::mem::offset_of!(LeggedNaRow, vxd);
                const OFF_VXD1: usize = OFF_VXD0 + 32;
                const OFF_VXD2: usize = OFF_VXD0 + 64;
                const OFF_DXU0: usize = core::mem::offset_of!(LeggedNaRow, dxu);
                const OFF_DXU1: usize = OFF_DXU0 + 32;
                const OFF_DXU2: usize = OFF_DXU0 + 64;
                {
                    let si_a = jac_a.im_ih_arr[i].vmul(dl3_a);
                    let sb_a = jac_a.im_ih_arr[b_anc].vmul(dl3_a);
                    let sc_a = jac_a.im_ih_arr[c_anc].vmul(dl3_a);
                    let sa_a = jac_a.im_ih_arr[a_anc].vmul(dl3_a);
                    st_a.vx[i] = st_a.vx[i].vadd(jac_a.g3i[0].vmul(si_a));
                    st_a.vx[b_anc] = st_a.vx[b_anc].vadd(vmul_na_row_off::<OFF_VXD0>(ra, sb_a));
                    st_a.vx[c_anc] = st_a.vx[c_anc].vadd(vmul_na_row_off::<OFF_DXU0>(ra, sc_a));
                    st_a.vx[a_anc] = st_a.vx[a_anc].vsub(ra.g3s[0].vmul(sa_a));
                    st_a.vy[i] = st_a.vy[i].vadd(jac_a.g3i[1].vmul(si_a));
                    st_a.vy[b_anc] = st_a.vy[b_anc].vadd(vmul_na_row_off::<OFF_VXD1>(ra, sb_a));
                    st_a.vy[c_anc] = st_a.vy[c_anc].vadd(vmul_na_row_off::<OFF_DXU1>(ra, sc_a));
                    st_a.vy[a_anc] = st_a.vy[a_anc].vsub(ra.g3s[1].vmul(sa_a));
                    st_a.vz[i] = st_a.vz[i].vadd(jac_a.g3i[2].vmul(si_a));
                    st_a.vz[b_anc] = st_a.vz[b_anc].vadd(vmul_na_row_off::<OFF_VXD2>(ra, sb_a));
                    st_a.vz[c_anc] = st_a.vz[c_anc].vadd(vmul_na_row_off::<OFF_DXU2>(ra, sc_a));
                    st_a.vz[a_anc] = st_a.vz[a_anc].vsub(ra.g3s[2].vmul(sa_a));
                }
                {
                    let si_b = jac_b.im_ih_arr[i].vmul(dl3_b);
                    let sb_b = jac_b.im_ih_arr[b_anc].vmul(dl3_b);
                    let sc_b = jac_b.im_ih_arr[c_anc].vmul(dl3_b);
                    let sa_b = jac_b.im_ih_arr[a_anc].vmul(dl3_b);
                    st_b.vx[i] = st_b.vx[i].vadd(jac_b.g3i[0].vmul(si_b));
                    st_b.vx[b_anc] = st_b.vx[b_anc].vadd(vmul_na_row_off::<OFF_VXD0>(rb, sb_b));
                    st_b.vx[c_anc] = st_b.vx[c_anc].vadd(vmul_na_row_off::<OFF_DXU0>(rb, sc_b));
                    st_b.vx[a_anc] = st_b.vx[a_anc].vsub(rb.g3s[0].vmul(sa_b));
                    st_b.vy[i] = st_b.vy[i].vadd(jac_b.g3i[1].vmul(si_b));
                    st_b.vy[b_anc] = st_b.vy[b_anc].vadd(vmul_na_row_off::<OFF_VXD1>(rb, sb_b));
                    st_b.vy[c_anc] = st_b.vy[c_anc].vadd(vmul_na_row_off::<OFF_DXU1>(rb, sc_b));
                    st_b.vy[a_anc] = st_b.vy[a_anc].vsub(rb.g3s[1].vmul(sa_b));
                    st_b.vz[i] = st_b.vz[i].vadd(jac_b.g3i[2].vmul(si_b));
                    st_b.vz[b_anc] = st_b.vz[b_anc].vadd(vmul_na_row_off::<OFF_VXD2>(rb, sb_b));
                    st_b.vz[c_anc] = st_b.vz[c_anc].vadd(vmul_na_row_off::<OFF_DXU2>(rb, sc_b));
                    st_b.vz[a_anc] = st_b.vz[a_anc].vsub(rb.g3s[2].vmul(sa_b));
                }
            }
        }

        let tc0 = if let Some(s1) = tna0 {
            let now = std::time::Instant::now();
            prof_acc.sw_na_ns += now.saturating_duration_since(s1).as_nanos() as u64;
            Some(now)
        } else {
            None
        };

        // Contacts + Coulomb friction: keep airborne/no-slip fast guards while removing unpredictable
        // full-vs-partial `dln_m == 15` branches in normal updates (0-ULP bit-identical).
        for i in 0..n_ct_rt {
            let bit = 1u8 << (i & 7);
            let vz_a = st_a.vz[i];
            let gi_a = jac_a.contact_g0[i].vadd(h_v.vmul(vz_a));
            let vz_b = st_b.vz[i];
            let gi_b = jac_b.contact_g0[i].vadd(h_v.vmul(vz_b));

            let touch_a = ((cna | cta) & bit) != 0 || gi_a.vgt(zero).movemask() != 15;
            let touch_b = ((cnb | ctb) & bit) != 0 || gi_b.vgt(zero).movemask() != 15;
            if !touch_a && !touch_b {
                continue;
            }

            let mut new_ln_a = zero;
            let mut pos_a = zero;
            let mut pos_ma = 0i32;
            let mut need_mu_a = false;
            if touch_a {
                let old_ln = st_a.contact_lam_cn[i];
                new_ln_a = old_ln.vsub(gi_a.vmul(jac_a.contact_m[i])).vmax(zero);
                pos_a = new_ln_a.vgt(zero);
                pos_ma = pos_a.movemask();
                let dln = new_ln_a.vsub(old_ln);
                let dln_nz = dln.vne(zero);
                let dln_m = dln_nz.movemask();
                if dln_m != 0 {
                    st_a.contact_lam_cn[i] = new_ln_a;
                    st_a.vz[i] =
                        F64x4::vselect(dln_nz, vz_a.vadd(jac_a.im_ih_arr[i].vmul(dln)), vz_a);
                    if pos_ma != 0 {
                        cna |= bit;
                    } else {
                        cna &= !bit;
                    }
                }
                let act_a = dln_m != 0 || ((cna | cta) & bit) != 0;
                need_mu_a = if ALL_MU_POS { act_a } else { any_mu_a && act_a };
            }

            let mut new_ln_b = zero;
            let mut pos_b = zero;
            let mut pos_mb = 0i32;
            let mut need_mu_b = false;
            if touch_b {
                let old_ln = st_b.contact_lam_cn[i];
                new_ln_b = old_ln.vsub(gi_b.vmul(jac_b.contact_m[i])).vmax(zero);
                pos_b = new_ln_b.vgt(zero);
                pos_mb = pos_b.movemask();
                let dln = new_ln_b.vsub(old_ln);
                let dln_nz = dln.vne(zero);
                let dln_m = dln_nz.movemask();
                if dln_m != 0 {
                    st_b.contact_lam_cn[i] = new_ln_b;
                    st_b.vz[i] =
                        F64x4::vselect(dln_nz, vz_b.vadd(jac_b.im_ih_arr[i].vmul(dln)), vz_b);
                    if pos_mb != 0 {
                        cnb |= bit;
                    } else {
                        cnb &= !bit;
                    }
                }
                let act_b = dln_m != 0 || ((cnb | ctb) & bit) != 0;
                need_mu_b = if ALL_MU_POS { act_b } else { any_mu_b && act_b };
            }

            if !need_mu_a && !need_mu_b {
                continue;
            }

            let in_contact_a = if !need_mu_a {
                zero
            } else if ALL_MU_POS {
                pos_a
            } else {
                pos_a.vand(jac_a.mu_pos_mask)
            };
            let in_c_ma = if !need_mu_a {
                0
            } else if ALL_MU_POS {
                pos_ma
            } else {
                in_contact_a.movemask()
            };
            let in_contact_b = if !need_mu_b {
                zero
            } else if ALL_MU_POS {
                pos_b
            } else {
                pos_b.vand(jac_b.mu_pos_mask)
            };
            let in_c_mb = if !need_mu_b {
                0
            } else if ALL_MU_POS {
                pos_mb
            } else {
                in_contact_b.movemask()
            };

            macro_rules! dual_quad_slip_eval {
                () => {{
                    let (tx0_a, ty0_a, lim_a, tn2_a, slip_a) = {
                        let mh_a = jac_a.contact_mh[i];
                        let tx0_a = st_a.contact_lam_ctx[i].vsub(mh_a.vmul(st_a.vx[i]));
                        let ty0_a = st_a.contact_lam_cty[i].vsub(mh_a.vmul(st_a.vy[i]));
                        let lim_a = jac_a.mu_v.vmul(new_ln_a);
                        let tn2_a = tx0_a.vmul(tx0_a).vadd(ty0_a.vmul(ty0_a));
                        let slip_a = tn2_a.vgt(lim_a.vmul(lim_a)).vand(tn2_a.vgt(eps60));
                        (tx0_a, ty0_a, lim_a, tn2_a, slip_a)
                    };
                    let (tx0_b, ty0_b, lim_b, tn2_b, slip_b) = {
                        let mh_b = jac_b.contact_mh[i];
                        let tx0_b = st_b.contact_lam_ctx[i].vsub(mh_b.vmul(st_b.vx[i]));
                        let ty0_b = st_b.contact_lam_cty[i].vsub(mh_b.vmul(st_b.vy[i]));
                        let lim_b = jac_b.mu_v.vmul(new_ln_b);
                        let tn2_b = tx0_b.vmul(tx0_b).vadd(ty0_b.vmul(ty0_b));
                        let slip_b = tn2_b.vgt(lim_b.vmul(lim_b)).vand(tn2_b.vgt(eps60));
                        (tx0_b, ty0_b, lim_b, tn2_b, slip_b)
                    };
                    let slip_ma = slip_a.movemask();
                    let slip_mb = slip_b.movemask();
                    if slip_ma != 0 && slip_mb != 0 {
                        let sq_a = F64x4::vselect(slip_a, tn2_a, one).vsqrt();
                        let sq_b = F64x4::vselect(slip_b, tn2_b, one).vsqrt();
                        let s_fa = lim_a.vdiv(sq_a);
                        let s_fb = lim_b.vdiv(sq_b);
                        (
                            F64x4::vselect(slip_a, tx0_a.vmul(s_fa), tx0_a),
                            F64x4::vselect(slip_a, ty0_a.vmul(s_fa), ty0_a),
                            F64x4::vselect(slip_b, tx0_b.vmul(s_fb), tx0_b),
                            F64x4::vselect(slip_b, ty0_b.vmul(s_fb), ty0_b),
                        )
                    } else if slip_ma != 0 {
                        let s_fa = lim_a.vdiv(F64x4::vselect(slip_a, tn2_a, one).vsqrt());
                        (
                            F64x4::vselect(slip_a, tx0_a.vmul(s_fa), tx0_a),
                            F64x4::vselect(slip_a, ty0_a.vmul(s_fa), ty0_a),
                            tx0_b,
                            ty0_b,
                        )
                    } else if slip_mb != 0 {
                        let s_fb = lim_b.vdiv(F64x4::vselect(slip_b, tn2_b, one).vsqrt());
                        (
                            tx0_a,
                            ty0_a,
                            F64x4::vselect(slip_b, tx0_b.vmul(s_fb), tx0_b),
                            F64x4::vselect(slip_b, ty0_b.vmul(s_fb), ty0_b),
                        )
                    } else {
                        (tx0_a, ty0_a, tx0_b, ty0_b)
                    }
                }};
            }

            if need_mu_a && in_c_ma != 0 && need_mu_b && in_c_mb != 0 {
                let (tx_ca, ty_ca, tx_cb, ty_cb) = dual_quad_slip_eval!();
                if in_c_ma == 15 && in_c_mb == 15 {
                    {
                        let orig_ltx_a = st_a.contact_lam_ctx[i];
                        let orig_lty_a = st_a.contact_lam_cty[i];
                        let sc_a = jac_a.im_ih_arr[i];
                        st_a.vx[i] = st_a.vx[i].vadd(sc_a.vmul(tx_ca.vsub(orig_ltx_a)));
                        st_a.vy[i] = st_a.vy[i].vadd(sc_a.vmul(ty_ca.vsub(orig_lty_a)));
                        st_a.contact_lam_ctx[i] = tx_ca;
                        st_a.contact_lam_cty[i] = ty_ca;
                        cta |= bit;
                    }
                    {
                        let orig_ltx_b = st_b.contact_lam_ctx[i];
                        let orig_lty_b = st_b.contact_lam_cty[i];
                        let sc_b = jac_b.im_ih_arr[i];
                        st_b.vx[i] = st_b.vx[i].vadd(sc_b.vmul(tx_cb.vsub(orig_ltx_b)));
                        st_b.vy[i] = st_b.vy[i].vadd(sc_b.vmul(ty_cb.vsub(orig_lty_b)));
                        st_b.contact_lam_ctx[i] = tx_cb;
                        st_b.contact_lam_cty[i] = ty_cb;
                        ctb |= bit;
                    }
                } else {
                    macro_rules! commit_mixed_friction {
                        ($in_cm:expr, $in_contact:expr, $tx_c:expr, $ty_c:expr, $ct:expr, $jac:expr, $st:expr) => {{
                            let orig_vx = $st.vx[i];
                            let orig_vy = $st.vy[i];
                            let orig_ltx = $st.contact_lam_ctx[i];
                            let orig_lty = $st.contact_lam_cty[i];
                            let sc = $jac.im_ih_arr[i];
                            if $in_cm == 15 {
                                $st.vx[i] = orig_vx.vadd(sc.vmul($tx_c.vsub(orig_ltx)));
                                $st.vy[i] = orig_vy.vadd(sc.vmul($ty_c.vsub(orig_lty)));
                                $st.contact_lam_ctx[i] = $tx_c;
                                $st.contact_lam_cty[i] = $ty_c;
                            } else {
                                let has_ct = if ($ct & bit) != 0 {
                                    orig_ltx.vne(zero).vor(orig_lty.vne(zero)).vand($jac.mu_pos_mask)
                                } else {
                                    zero
                                };
                                let release = $in_contact.vandnot(has_ct);
                                let vx_c = orig_vx.vadd(sc.vmul($tx_c.vsub(orig_ltx)));
                                let vy_c = orig_vy.vadd(sc.vmul($ty_c.vsub(orig_lty)));
                                if release.movemask() != 0 {
                                    let vx_ro = orig_vx.vsub(sc.vmul(orig_ltx));
                                    let vy_ro = orig_vy.vsub(sc.vmul(orig_lty));
                                    let vx_rel = F64x4::vselect(release, vx_ro, orig_vx);
                                    let vy_rel = F64x4::vselect(release, vy_ro, orig_vy);
                                    let ltx_rel = F64x4::vselect(release, zero, orig_ltx);
                                    let lty_rel = F64x4::vselect(release, zero, orig_lty);
                                    $st.vx[i] = F64x4::vselect($in_contact, vx_c, vx_rel);
                                    $st.vy[i] = F64x4::vselect($in_contact, vy_c, vy_rel);
                                    $st.contact_lam_ctx[i] = F64x4::vselect($in_contact, $tx_c, ltx_rel);
                                    $st.contact_lam_cty[i] = F64x4::vselect($in_contact, $ty_c, lty_rel);
                                } else {
                                    $st.vx[i] = F64x4::vselect($in_contact, vx_c, orig_vx);
                                    $st.vy[i] = F64x4::vselect($in_contact, vy_c, orig_vy);
                                    $st.contact_lam_ctx[i] = F64x4::vselect($in_contact, $tx_c, orig_ltx);
                                    $st.contact_lam_cty[i] = F64x4::vselect($in_contact, $ty_c, orig_lty);
                                }
                            }
                            $ct |= bit;
                        }};
                    }
                    commit_mixed_friction!(in_c_ma, in_contact_a, tx_ca, ty_ca, cta, jac_a, st_a);
                    commit_mixed_friction!(in_c_mb, in_contact_b, tx_cb, ty_cb, ctb, jac_b, st_b);
                }
            } else {
                if need_mu_a {
                    if in_c_ma == 15 {
                        let orig_vx = st_a.vx[i];
                        let orig_vy = st_a.vy[i];
                        let orig_ltx = st_a.contact_lam_ctx[i];
                        let orig_lty = st_a.contact_lam_cty[i];
                        let sc = jac_a.im_ih_arr[i];
                        let mh = jac_a.contact_mh[i];
                        let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
                        let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
                        let lim = jac_a.mu_v.vmul(new_ln_a);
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
                        st_a.vx[i] = orig_vx.vadd(sc.vmul(tx_c.vsub(orig_ltx)));
                        st_a.vy[i] = orig_vy.vadd(sc.vmul(ty_c.vsub(orig_lty)));
                        st_a.contact_lam_ctx[i] = tx_c;
                        st_a.contact_lam_cty[i] = ty_c;
                        cta |= bit;
                    } else if in_c_ma != 0 || (cta & bit) != 0 {
                        cta = contact_friction_partial_inline::<ALL_MU_POS>(
                            i,
                            bit,
                            in_c_ma,
                            cta,
                            in_contact_a,
                            new_ln_a,
                            jac_a,
                            st_a,
                        );
                    }
                }
                if need_mu_b {
                    if in_c_mb == 15 {
                        let orig_vx = st_b.vx[i];
                        let orig_vy = st_b.vy[i];
                        let orig_ltx = st_b.contact_lam_ctx[i];
                        let orig_lty = st_b.contact_lam_cty[i];
                        let sc = jac_b.im_ih_arr[i];
                        let mh = jac_b.contact_mh[i];
                        let tx0 = orig_ltx.vsub(mh.vmul(orig_vx));
                        let ty0 = orig_lty.vsub(mh.vmul(orig_vy));
                        let lim = jac_b.mu_v.vmul(new_ln_b);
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
                        st_b.vx[i] = orig_vx.vadd(sc.vmul(tx_c.vsub(orig_ltx)));
                        st_b.vy[i] = orig_vy.vadd(sc.vmul(ty_c.vsub(orig_lty)));
                        st_b.contact_lam_ctx[i] = tx_c;
                        st_b.contact_lam_cty[i] = ty_c;
                        ctb |= bit;
                    } else if in_c_mb != 0 || (ctb & bit) != 0 {
                        ctb = contact_friction_partial_inline::<ALL_MU_POS>(
                            i,
                            bit,
                            in_c_mb,
                            ctb,
                            in_contact_b,
                            new_ln_b,
                            jac_b,
                            st_b,
                        );
                    }
                }
            }
        }

        if let Some(s2) = tc0 {
            prof_acc.sw_ct_ns += s2.elapsed().as_nanos() as u64;
        }
    }

    if compute_ns {
        let mut ns_a = zero;
        let mut ns_b = zero;
        for i in 0..N {
            ns_a = ns_a.vadd(st_a.contact_lam_cn[i]);
            ns_b = ns_b.vadd(st_b.contact_lam_cn[i]);
        }
        *out_ns = (ns_a, ns_b);
    }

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

    if let Some(s0) = ts0 {
        prof_acc.sweeps_ns += s0.elapsed().as_nanos() as u64;
    }

    crate::simd4::vzeroupper_after_ptr_win64(out_ns as *const (F64x4, F64x4));
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn step_legged_sweeps_x8_mixed_cold<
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
    prof_acc: &mut QuadProfNs,
) {
    step_legged_sweeps_x8_opt::<N, N_EDGES, M_NA, SWEEPS, false, PROF>(
        a_anc, b_anc, c_anc, any_mu_a, any_mu_b, compute_ns, h, pair, out_ns, prof_acc,
    );
    crate::simd4::vzeroupper_after_ptr_win64(out_ns as *const (F64x4, F64x4));
}

#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn atan2_heading_x4_avx2(
    y: &F64x4,
    x: &F64x4,
    out: &mut [f64; 4],
) {
    let zero = F64x4::splat(0.0);
    let tau_v = F64x4::splat(std::f64::consts::TAU);
    let r = crate::simd4_math::atan2_x4_exact(*y, *x);
    let h_v = F64x4::vselect(r.vlt(zero), r.vadd(tau_v), r);
    *out = h_v.to_array();
    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
}

#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn finish_legged_oct_outputs_x8_opt<const N: usize>(
    a_anc: usize,
    b_anc: usize,
    c_anc: usize,
    inv_h: f64,
    final_ns: &(F64x4, F64x4),
    compute_bounds_a: bool,
    compute_bounds_b: bool,
    lanes: &mut [(&mut Mechanics, &Graph, f64, f64, f64, f64, f64); 8],
    pair: &mut [LeggedQuadScratch; 2],
    out: &mut [core::mem::MaybeUninit<QuadOctOut>; 2],
) {
    let a_anc = a_anc & 7;
    let b_anc = b_anc & 7;
    let c_anc = c_anc & 7;
    let [l0, l1, l2, l3, l4, l5, l6, l7] = lanes;
    assert!(
        N <= INLINE_NODES
            && l0.0.pos.len() >= N && l0.0.velocity.len() >= N
            && l1.0.pos.len() >= N && l1.0.velocity.len() >= N
            && l2.0.pos.len() >= N && l2.0.velocity.len() >= N
            && l3.0.pos.len() >= N && l3.0.velocity.len() >= N
            && l4.0.pos.len() >= N && l4.0.velocity.len() >= N
            && l5.0.pos.len() >= N && l5.0.velocity.len() >= N
            && l6.0.pos.len() >= N && l6.0.velocity.len() >= N
            && l7.0.pos.len() >= N && l7.0.velocity.len() >= N
    );
    let inv_h_v = F64x4::splat(inv_h);
    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let eps12 = F64x4::splat(1e-12);
    let eps20 = F64x4::splat(1e-20);
    let [s_a, s_b] = pair;

    macro_rules! finish_quad_half {
        ($s:expr, $final_ns:expr, $compute_bounds:expr, $q0:expr, $q1:expr, $q2:expr, $q3:expr, $out_slot:expr) => {{
            let jac = &$s.jac;
            let st = &$s.st;
            let final_normal = $final_ns.vmul(inv_h_v).vmul(inv_h_v);
            let mut nonfin = final_normal.vnonfin_sign();
            let mut m_ax = zero;
            let mut m_ay = zero;
            let mut m_az = zero;
            let mut z_lo_v = F64x4::splat(f64::INFINITY);
            let mut z_hi_v = F64x4::splat(f64::NEG_INFINITY);

            if $compute_bounds {
                for i in 0..N {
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
            } else {
                for i in 0..N {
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
            }

            let finite_mask = nonfin.movemask() ^ 15;
            let final_normal_arr = final_normal.to_array();
            if finite_mask == 15 {
                $q0.0.last_contact_normal_n = final_normal_arr[0];
                $q1.0.last_contact_normal_n = final_normal_arr[1];
                $q2.0.last_contact_normal_n = final_normal_arr[2];
                $q3.0.last_contact_normal_n = final_normal_arr[3];
                let (p0, v0) = (&mut $q0.0.pos[..N], &mut $q0.0.velocity[..N]);
                let (p1, v1) = (&mut $q1.0.pos[..N], &mut $q1.0.velocity[..N]);
                let (p2, v2) = (&mut $q2.0.pos[..N], &mut $q2.0.velocity[..N]);
                let (p3, v3) = (&mut $q3.0.pos[..N], &mut $q3.0.velocity[..N]);
                for i in 0..N {
                    {
                        let pxa = st.px[i].to_array();
                        let pya = st.py[i].to_array();
                        let pza = st.pz[i].to_array();
                        p0[i] = [pxa[0], pya[0], pza[0]];
                        p1[i] = [pxa[1], pya[1], pza[1]];
                        p2[i] = [pxa[2], pya[2], pza[2]];
                        p3[i] = [pxa[3], pya[3], pza[3]];
                    }
                    {
                        let vxa = st.vx[i].to_array();
                        let vya = st.vy[i].to_array();
                        let vza = st.vz[i].to_array();
                        v0[i] = [vxa[0], vya[0], vza[0]];
                        v1[i] = [vxa[1], vya[1], vza[1]];
                        v2[i] = [vxa[2], vya[2], vza[2]];
                        v3[i] = [vxa[3], vya[3], vza[3]];
                    }
                }
            } else {
                let mut qs = [&mut *$q0, &mut *$q1, &mut *$q2, &mut *$q3];
                for (k, lane) in qs.iter_mut().enumerate() {
                    if (finite_mask & (1 << k)) != 0 {
                        lane.0.last_contact_normal_n = final_normal_arr[k];
                    }
                }
                for i in 0..N {
                    {
                        let pxa = st.px[i].to_array();
                        let pya = st.py[i].to_array();
                        let pza = st.pz[i].to_array();
                        for (k, lane) in qs.iter_mut().enumerate() {
                            if (finite_mask & (1 << k)) != 0 {
                                lane.0.pos[i] = [pxa[k], pya[k], pza[k]];
                            }
                        }
                    }
                    {
                        let vxa = st.vx[i].to_array();
                        let vya = st.vy[i].to_array();
                        let vza = st.vz[i].to_array();
                        for (k, lane) in qs.iter_mut().enumerate() {
                            if (finite_mask & (1 << k)) != 0 {
                                lane.0.velocity[i] = [vxa[k], vya[k], vza[k]];
                            }
                        }
                    }
                }
            }

            let (bounds_ok_mask, deltas, z_los, z_his) = if $compute_bounds {
                let dx0 = m_ax.vmul(jac.inv_mt).vsub(jac.bx_v);
                let dy0 = m_ay.vmul(jac.inv_mt).vsub(jac.by_v);
                let dz0 = m_az.vmul(jac.inv_mt).vsub(jac.bz_v);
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
            let mut wf0 = [0.0; 4];
            let mut wf1 = [0.0; 4];
            let mut inline_hs: Option<[f64; 4]> = None;
            let valid_h = if $compute_bounds { jac.rest_ok_mask & finite_mask } else { 0 };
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
                    if finite_mask == 15 && bounds_ok_mask == 15 && ok_h == 15 {
                        let mut hs = [0.0f64; 4];
                        atan2_heading_x4_avx2(&w_fwd[1], &w_fwd[0], &mut hs);
                        inline_hs = Some(hs);
                    } else {
                        wf0 = w_fwd[0].to_array();
                        wf1 = w_fwd[1].to_array();
                    }
                }
            }

            $out_slot.write((
                finite_mask,
                bounds_ok_mask,
                deltas,
                z_los,
                z_his,
                (ok_h, wf0, wf1),
                inline_hs,
            ));
        }};
    }

    finish_quad_half!(s_a, final_ns.0, compute_bounds_a, l0, l1, l2, l3, out[0]);
    finish_quad_half!(s_b, final_ns.1, compute_bounds_b, l4, l5, l6, l7, out[1]);
    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn step_legged_3d_oct_opt_prof_cold<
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
    h: f64,
    inv_h: f64,
    compute_bounds_a: bool,
    compute_bounds_b: bool,
    lanes: &mut [(&mut Mechanics, &Graph, f64, f64, f64, f64, f64); 8],
    pair: &mut [LeggedQuadScratch; 2],
    out: &mut [core::mem::MaybeUninit<QuadOctOut>; 2],
) {
    const SUB_N: usize = 4;
    let zero = F64x4::splat(0.0);
    let any_mu_a = pair[0].jac.any_mu;
    let any_mu_b = pair[1].jac.any_mu;
    let all_mu_both =
        pair[0].jac.mu_pos_mask.vand(pair[1].jac.mu_pos_mask).movemask() == 15;
    let mut final_ns_pair = (zero, zero);
    let mut prof_acc = QuadProfNs::default();

    for sub in 0..SUB_N {
        let tj0 = std::time::Instant::now();
        build_legged_substep_jac_x8_opt::<N, N_EDGES, M_NA, INV_CAP, D_CAP>(
            a_anc, b_anc, c_anc, pair,
        );
        prof_acc.jac_ns += tj0.elapsed().as_nanos() as u64;
        if all_mu_both {
            step_legged_sweeps_x8_opt::<N, N_EDGES, M_NA, SWEEPS, true, true>(
                a_anc,
                b_anc,
                c_anc,
                any_mu_a,
                any_mu_b,
                sub + 1 == SUB_N,
                h,
                pair,
                &mut final_ns_pair,
                &mut prof_acc,
            );
        } else {
            step_legged_sweeps_x8_mixed_cold::<N, N_EDGES, M_NA, SWEEPS, true>(
                a_anc,
                b_anc,
                c_anc,
                any_mu_a,
                any_mu_b,
                sub + 1 == SUB_N,
                h,
                pair,
                &mut final_ns_pair,
                &mut prof_acc,
            );
        }
    }

    let tf0 = std::time::Instant::now();
    finish_legged_oct_outputs_x8_opt::<N>(
        a_anc,
        b_anc,
        c_anc,
        inv_h,
        &final_ns_pair,
        compute_bounds_a,
        compute_bounds_b,
        lanes,
        pair,
        out,
    );
    prof_acc.finish_ns += tf0.elapsed().as_nanos() as u64;

    pair[0].prof_jac_ns += prof_acc.jac_ns;
    pair[0].prof_sweeps_ns += prof_acc.sweeps_ns;
    pair[0].prof_finish_ns += prof_acc.finish_ns;
    pair[0].prof_sw_edge_anc_ns += prof_acc.sw_ea_ns;
    pair[0].prof_sw_na_ns += prof_acc.sw_na_ns;
    pair[0].prof_sw_contact_ns += prof_acc.sw_ct_ns;
    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
}

#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
pub(super) unsafe extern "sysv64-unwind" fn step_legged_3d_oct_opt_avx2<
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
    lanes: &mut [(&mut Mechanics, &Graph, f64, f64, f64, f64, f64); 8],
    pair: &mut [LeggedQuadScratch; 2],
    out: &mut [core::mem::MaybeUninit<QuadOctOut>; 2],
) {
    assert!(
        a_anc < N
            && b_anc < N
            && c_anc < N
            && N <= INLINE_NODES
            && N_EDGES < INLINE_NODES
            && M_NA <= MAX_NON_ANC
            && INV_CAP >= N_EDGES + 3
            && INV_CAP <= 3 * MAX_NON_ANC
            && D_CAP == 3 * M_NA
    );
    let a_anc = a_anc & 7;
    let b_anc = b_anc & 7;
    let c_anc = c_anc & 7;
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

    const SUB_N: usize = 4;
    let h = DT / (SUB_N as f64);
    let inv_h = 1.0 / h;
    let zero = F64x4::splat(0.0);

    // Initial floor penetration lift (`s_a`, `s_b`).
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

    if pair[0].prof_enabled {
        step_legged_3d_oct_opt_prof_cold::<N, N_EDGES, M_NA, SWEEPS, INV_CAP, D_CAP>(
            a_anc,
            b_anc,
            c_anc,
            h,
            inv_h,
            compute_bounds_a,
            compute_bounds_b,
            lanes,
            pair,
            out,
        );
        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
        return;
    }

    let any_mu_a = pair[0].jac.any_mu;
    let any_mu_b = pair[1].jac.any_mu;
    let all_mu_both =
        pair[0].jac.mu_pos_mask.vand(pair[1].jac.mu_pos_mask).movemask() == 15;
    let mut final_ns_pair = (zero, zero);
    let mut dummy_prof = QuadProfNs::default();

    for sub in 0..SUB_N {
        build_legged_substep_jac_x8_opt::<N, N_EDGES, M_NA, INV_CAP, D_CAP>(
            a_anc, b_anc, c_anc, pair,
        );
        if all_mu_both {
            step_legged_sweeps_x8_opt::<N, N_EDGES, M_NA, SWEEPS, true, false>(
                a_anc,
                b_anc,
                c_anc,
                any_mu_a,
                any_mu_b,
                sub + 1 == SUB_N,
                h,
                pair,
                &mut final_ns_pair,
                &mut dummy_prof,
            );
        } else {
            step_legged_sweeps_x8_mixed_cold::<N, N_EDGES, M_NA, SWEEPS, false>(
                a_anc,
                b_anc,
                c_anc,
                any_mu_a,
                any_mu_b,
                sub + 1 == SUB_N,
                h,
                pair,
                &mut final_ns_pair,
                &mut dummy_prof,
            );
        }
    }

    finish_legged_oct_outputs_x8_opt::<N>(
        a_anc,
        b_anc,
        c_anc,
        inv_h,
        &final_ns_pair,
        compute_bounds_a,
        compute_bounds_b,
        lanes,
        pair,
        out,
    );
    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
}

/// Out-of-line half-quad pose + elastic history commit for `step_legged_3d_oct_opt_audited_avx2`.
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn commit_audited_half_history<
    const N: usize,
    const N_EDGES: usize,
    const M_NA: usize,
>(
    accept_q: u8,
    zb_mask_q: u8,
    final_normal_arr: [f64; 4],
    h2: f64,
    inv_h2: f64,
    s: &LeggedQuadScratch,
    mut ms: [&mut Mechanics; 4],
) {
    let half_v = F64x4::splat(0.5);
    let h2_v = F64x4::splat(h2);
    let inv_h2_v = F64x4::splat(inv_h2);
    let jac = &s.jac;
    let st = &s.st;
    if accept_q == 15 {
        let [m0, m1, m2, m3] = ms;
        m0.last_contact_normal_n = final_normal_arr[0];
        m1.last_contact_normal_n = final_normal_arr[1];
        m2.last_contact_normal_n = final_normal_arr[2];
        m3.last_contact_normal_n = final_normal_arr[3];
        {
            let (p0, v0) = (&mut m0.pos[..N], &mut m0.velocity[..N]);
            let (p1, v1) = (&mut m1.pos[..N], &mut m1.velocity[..N]);
            let (p2, v2) = (&mut m2.pos[..N], &mut m2.velocity[..N]);
            let (p3, v3) = (&mut m3.pos[..N], &mut m3.velocity[..N]);
            for i in 0..N {
                let pxa = st.px[i].to_array();
                let pya = st.py[i].to_array();
                let pza = st.pz[i].to_array();
                p0[i] = [pxa[0], pya[0], pza[0]];
                p1[i] = [pxa[1], pya[1], pza[1]];
                p2[i] = [pxa[2], pya[2], pza[2]];
                p3[i] = [pxa[3], pya[3], pza[3]];
                let vxa = st.vx[i].to_array();
                let vya = st.vy[i].to_array();
                let vza = st.vz[i].to_array();
                v0[i] = [vxa[0], vya[0], vza[0]];
                v1[i] = [vxa[1], vya[1], vza[1]];
                v2[i] = [vxa[2], vya[2], vza[2]];
                v3[i] = [vxa[3], vya[3], vza[3]];
            }
        }
        let st0 = m0.actuator_energy.as_deref_mut().unwrap();
        let st1 = m1.actuator_energy.as_deref_mut().unwrap();
        let st2 = m2.actuator_energy.as_deref_mut().unwrap();
        let st3 = m3.actuator_energy.as_deref_mut().unwrap();
        for ek in 0..N_EDGES {
            let i = usize::from(jac.edge_child[ek]) & 7;
            let fe_v = st.edge_lam[ek].vmul(inv_h2_v);
            let ue_v = half_v.vmul(jac.edge_sref[ek].vmul(h2_v)).vmul(fe_v).vmul(fe_v);
            let fea = fe_v.to_array();
            let uea = ue_v.to_array();
            st0.prev_edge_f[i] = fea[0];
            st1.prev_edge_f[i] = fea[1];
            st2.prev_edge_f[i] = fea[2];
            st3.prev_edge_f[i] = fea[3];
            st0.prev_edge_u_j[i] = uea[0];
            st1.prev_edge_u_j[i] = uea[1];
            st2.prev_edge_u_j[i] = uea[2];
            st3.prev_edge_u_j[i] = uea[3];
        }
        if zb_mask_q == 0 {
            let al0 = jac.anc_len[0].to_array();
            let al1 = jac.anc_len[1].to_array();
            let al2 = jac.anc_len[2].to_array();
            st0.legged_prev_q_anc_len = Some([al0[0], al1[0], al2[0]]);
            st1.legged_prev_q_anc_len = Some([al0[1], al1[1], al2[1]]);
            st2.legged_prev_q_anc_len = Some([al0[2], al1[2], al2[2]]);
            st3.legged_prev_q_anc_len = Some([al0[3], al1[3], al2[3]]);
        } else if zb_mask_q != 15 {
            let al0 = jac.anc_len[0].to_array();
            let al1 = jac.anc_len[1].to_array();
            let al2 = jac.anc_len[2].to_array();
            if (zb_mask_q & 1) == 0 {
                st0.legged_prev_q_anc_len = Some([al0[0], al1[0], al2[0]]);
            }
            if (zb_mask_q & 2) == 0 {
                st1.legged_prev_q_anc_len = Some([al0[1], al1[1], al2[1]]);
            }
            if (zb_mask_q & 4) == 0 {
                st2.legged_prev_q_anc_len = Some([al0[2], al1[2], al2[2]]);
            }
            if (zb_mask_q & 8) == 0 {
                st3.legged_prev_q_anc_len = Some([al0[3], al1[3], al2[3]]);
            }
        } else {
            debug_assert!(
                st0.legged_prev_q_anc_len.is_some()
                    && st1.legged_prev_q_anc_len.is_some()
                    && st2.legged_prev_q_anc_len.is_some()
                    && st3.legged_prev_q_anc_len.is_some()
            );
        }
        for ak in 0..3 {
            let fa_v = st.anc_lam[ak].vmul(inv_h2_v);
            let ua_v = half_v.vmul(jac.anc_sref[ak].vmul(h2_v)).vmul(fa_v).vmul(fa_v);
            let faa = fa_v.to_array();
            let uaa = ua_v.to_array();
            st0.prev_leg_anc_f[ak] = faa[0];
            st1.prev_leg_anc_f[ak] = faa[1];
            st2.prev_leg_anc_f[ak] = faa[2];
            st3.prev_leg_anc_f[ak] = faa[3];
            st0.prev_leg_anc_u_j[ak] = uaa[0];
            st1.prev_leg_anc_u_j[ak] = uaa[1];
            st2.prev_leg_anc_u_j[ak] = uaa[2];
            st3.prev_leg_anc_u_j[ak] = uaa[3];
        }
        if zb_mask_q == 15 {
            debug_assert!(
                st0.legged_na.len() == M_NA
                    && st1.legged_na.len() == M_NA
                    && st2.legged_na.len() == M_NA
                    && st3.legged_na.len() == M_NA
            );
            let (_, u0, f0) = st0.legged_na.tri_mut();
            let (_, u1, f1) = st1.legged_na.tri_mut();
            let (_, u2, f2) = st2.legged_na.tri_mut();
            let (_, u3, f3) = st3.legged_na.tri_mut();
            for idx in 0..M_NA {
                for d in 0..3 {
                    let fn_v = st.na_lam[idx][d].vmul(inv_h2_v);
                    let un_v = half_v
                        .vmul(jac.na[idx].sref[d].vmul(h2_v))
                        .vmul(fn_v)
                        .vmul(fn_v);
                    let fna = fn_v.to_array();
                    let una = un_v.to_array();
                    f0[idx][d] = fna[0];
                    f1[idx][d] = fna[1];
                    f2[idx][d] = fna[2];
                    f3[idx][d] = fna[3];
                    u0[idx][d] = una[0];
                    u1[idx][d] = una[1];
                    u2[idx][d] = una[2];
                    u3[idx][d] = una[3];
                }
            }
        } else if zb_mask_q == 0 {
            if st0.legged_na.len() != M_NA {
                st0.legged_na.resize(M_NA);
            }
            if st1.legged_na.len() != M_NA {
                st1.legged_na.resize(M_NA);
            }
            if st2.legged_na.len() != M_NA {
                st2.legged_na.resize(M_NA);
            }
            if st3.legged_na.len() != M_NA {
                st3.legged_na.resize(M_NA);
            }
            let (q0, u0, f0) = st0.legged_na.tri_mut();
            let (q1, u1, f1) = st1.legged_na.tri_mut();
            let (q2, u2, f2) = st2.legged_na.tri_mut();
            let (q3, u3, f3) = st3.legged_na.tri_mut();
            for idx in 0..M_NA {
                for d in 0..3 {
                    let tgt_a = jac.na_tgt[idx][d].to_array();
                    let fn_v = st.na_lam[idx][d].vmul(inv_h2_v);
                    let un_v = half_v
                        .vmul(jac.na[idx].sref[d].vmul(h2_v))
                        .vmul(fn_v)
                        .vmul(fn_v);
                    let fna = fn_v.to_array();
                    let una = un_v.to_array();
                    q0[idx][d] = tgt_a[0];
                    q1[idx][d] = tgt_a[1];
                    q2[idx][d] = tgt_a[2];
                    q3[idx][d] = tgt_a[3];
                    f0[idx][d] = fna[0];
                    f1[idx][d] = fna[1];
                    f2[idx][d] = fna[2];
                    f3[idx][d] = fna[3];
                    u0[idx][d] = una[0];
                    u1[idx][d] = una[1];
                    u2[idx][d] = una[2];
                    u3[idx][d] = una[3];
                }
            }
        } else {
            if (zb_mask_q & 1) == 0 && st0.legged_na.len() != M_NA {
                st0.legged_na.resize(M_NA);
            }
            if (zb_mask_q & 2) == 0 && st1.legged_na.len() != M_NA {
                st1.legged_na.resize(M_NA);
            }
            if (zb_mask_q & 4) == 0 && st2.legged_na.len() != M_NA {
                st2.legged_na.resize(M_NA);
            }
            if (zb_mask_q & 8) == 0 && st3.legged_na.len() != M_NA {
                st3.legged_na.resize(M_NA);
            }
            let (q0, u0, f0) = st0.legged_na.tri_mut();
            let (q1, u1, f1) = st1.legged_na.tri_mut();
            let (q2, u2, f2) = st2.legged_na.tri_mut();
            let (q3, u3, f3) = st3.legged_na.tri_mut();
            for idx in 0..M_NA {
                for d in 0..3 {
                    let tgt_a = jac.na_tgt[idx][d].to_array();
                    let fn_v = st.na_lam[idx][d].vmul(inv_h2_v);
                    let un_v = half_v
                        .vmul(jac.na[idx].sref[d].vmul(h2_v))
                        .vmul(fn_v)
                        .vmul(fn_v);
                    let fna = fn_v.to_array();
                    let una = un_v.to_array();
                    if (zb_mask_q & 1) == 0 {
                        q0[idx][d] = tgt_a[0];
                    }
                    if (zb_mask_q & 2) == 0 {
                        q1[idx][d] = tgt_a[1];
                    }
                    if (zb_mask_q & 4) == 0 {
                        q2[idx][d] = tgt_a[2];
                    }
                    if (zb_mask_q & 8) == 0 {
                        q3[idx][d] = tgt_a[3];
                    }
                    f0[idx][d] = fna[0];
                    f1[idx][d] = fna[1];
                    f2[idx][d] = fna[2];
                    f3[idx][d] = fna[3];
                    u0[idx][d] = una[0];
                    u1[idx][d] = una[1];
                    u2[idx][d] = una[2];
                    u3[idx][d] = una[3];
                }
            }
        }
    } else if accept_q != 0 {
        for (k, lane) in ms.iter_mut().enumerate() {
            if (accept_q & (1u8 << k)) != 0 {
                lane.last_contact_normal_n = final_normal_arr[k];
            }
        }
        for i in 0..N {
            let pxa = st.px[i].to_array();
            let pya = st.py[i].to_array();
            let pza = st.pz[i].to_array();
            let vxa = st.vx[i].to_array();
            let vya = st.vy[i].to_array();
            let vza = st.vz[i].to_array();
            for (k, lane) in ms.iter_mut().enumerate() {
                if (accept_q & (1u8 << k)) != 0 {
                    lane.pos[i] = [pxa[k], pya[k], pza[k]];
                    lane.velocity[i] = [vxa[k], vya[k], vza[k]];
                }
            }
        }
        let mut edge_fe = [[0.0f64; 4]; INLINE_NODES];
        let mut edge_ue = [[0.0f64; 4]; INLINE_NODES];
        let mut edge_i = [0usize; INLINE_NODES];
        for ek in 0..N_EDGES {
            edge_i[ek] = usize::from(jac.edge_child[ek]) & 7;
            let fe_v = st.edge_lam[ek].vmul(inv_h2_v);
            let ue_v = half_v.vmul(jac.edge_sref[ek].vmul(h2_v)).vmul(fe_v).vmul(fe_v);
            edge_fe[ek] = fe_v.to_array();
            edge_ue[ek] = ue_v.to_array();
        }
        let (al0, al1, al2) = if zb_mask_q != 15 {
            (
                jac.anc_len[0].to_array(),
                jac.anc_len[1].to_array(),
                jac.anc_len[2].to_array(),
            )
        } else {
            ([0.0; 4], [0.0; 4], [0.0; 4])
        };
        let mut anc_fa = [[0.0f64; 4]; 3];
        let mut anc_ua = [[0.0f64; 4]; 3];
        for ak in 0..3 {
            let fa_v = st.anc_lam[ak].vmul(inv_h2_v);
            let ua_v = half_v.vmul(jac.anc_sref[ak].vmul(h2_v)).vmul(fa_v).vmul(fa_v);
            anc_fa[ak] = fa_v.to_array();
            anc_ua[ak] = ua_v.to_array();
        }
        let mut na_f = [[[0.0f64; 4]; 3]; MAX_NON_ANC];
        let mut na_u = [[[0.0f64; 4]; 3]; MAX_NON_ANC];
        let mut na_t = [[[0.0f64; 4]; 3]; MAX_NON_ANC];
        for idx in 0..M_NA {
            for d in 0..3 {
                if zb_mask_q != 15 {
                    na_t[idx][d] = jac.na_tgt[idx][d].to_array();
                }
                let fn_v = st.na_lam[idx][d].vmul(inv_h2_v);
                let un_v = half_v
                    .vmul(jac.na[idx].sref[d].vmul(h2_v))
                    .vmul(fn_v)
                    .vmul(fn_v);
                na_f[idx][d] = fn_v.to_array();
                na_u[idx][d] = un_v.to_array();
            }
        }
        for (k, lane) in ms.iter_mut().enumerate() {
            if (accept_q & (1u8 << k)) == 0 {
                continue;
            }
            let st_k = lane.actuator_energy.as_deref_mut().unwrap();
            for ek in 0..N_EDGES {
                let i = edge_i[ek];
                st_k.prev_edge_f[i] = edge_fe[ek][k];
                st_k.prev_edge_u_j[i] = edge_ue[ek][k];
            }
            let write_t = (zb_mask_q & (1u8 << k)) == 0;
            if write_t {
                st_k.legged_prev_q_anc_len = Some([al0[k], al1[k], al2[k]]);
                if st_k.legged_na.len() != M_NA {
                    st_k.legged_na.resize(M_NA);
                }
            }
            for ak in 0..3 {
                st_k.prev_leg_anc_f[ak] = anc_fa[ak][k];
                st_k.prev_leg_anc_u_j[ak] = anc_ua[ak][k];
            }
            let (qk, uk, fk) = st_k.legged_na.tri_mut();
            for idx in 0..M_NA {
                for d in 0..3 {
                    if write_t {
                        qk[idx][d] = na_t[idx][d][k];
                    }
                    fk[idx][d] = na_f[idx][d][k];
                    uk[idx][d] = na_u[idx][d][k];
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(32))]
pub(super) struct LeggedOctAuditInputs {
    pub(super) budget_j: [f64; 8],
    pub(super) enforce_budget: [bool; 8],
    pub(super) zb_a_mask: u8,
    pub(super) zb_b_mask: u8,
}

pub(super) struct LeggedOctAuditOutputs {
    pub(super) out_a: QuadOctOut,
    pub(super) out_b: QuadOctOut,
    pub(super) accept_mask: u8,
    pub(super) budget_reject_mask: u8,
    pub(super) other_reject_mask: u8,
    pub(super) zb_mask: u8,
    pub(super) act_work_pos_j: [f64; 8],
    pub(super) act_work_net_j: [f64; 8],
}

/// 8-wide AVX2 audited legged XPBD oct solver matching `step_legged_3d_audited_impl` bit-for-bit.
/// Leaves rejected lanes' `Mechanics` state untouched so caller can run scalar retry per rejected lane.
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
pub(super) unsafe extern "sysv64-unwind" fn step_legged_3d_oct_opt_audited_avx2<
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
    lanes: &mut [(&mut Mechanics, &Graph, f64, f64, f64, f64, f64); 8],
    pair: &mut [LeggedQuadScratch; 2],
    rest_targets_dirty: &mut [bool; 2],
    audit_in: &LeggedOctAuditInputs,
    audit_out: &mut core::mem::MaybeUninit<LeggedOctAuditOutputs>,
) {
    assert!(
        a_anc < N
            && b_anc < N
            && c_anc < N
            && N <= INLINE_NODES
            && N_EDGES < INLINE_NODES
            && M_NA <= MAX_NON_ANC
            && INV_CAP >= N_EDGES + 3
            && INV_CAP <= 3 * MAX_NON_ANC
            && D_CAP == 3 * M_NA
    );
    let a_anc = a_anc & 7;
    let b_anc = b_anc & 7;
    let c_anc = c_anc & 7;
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

    const SUB_N: usize = 4;
    let h = DT / (SUB_N as f64);
    let h2 = h * h;
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    let zero = F64x4::splat(0.0);
    let one = F64x4::splat(1.0);
    let inv_h_v = F64x4::splat(inv_h);
    let inv_h2_v = F64x4::splat(inv_h2);
    let eps12 = F64x4::splat(1e-12);
    let eps20 = F64x4::splat(1e-20);

    // Initial floor penetration lift (`s_a`, `s_b`).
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

    let zb_a_mask = audit_in.zb_a_mask;
    let zb_b_mask = audit_in.zb_b_mask;
    let zb_mask = zb_a_mask | (zb_b_mask << 4);
    let make_zb_v = |mask: u8| -> F64x4 {
        F64x4::new(
            if (mask & 1) != 0 { 1.0 } else { 0.0 },
            if (mask & 2) != 0 { 1.0 } else { 0.0 },
            if (mask & 4) != 0 { 1.0 } else { 0.0 },
            if (mask & 8) != 0 { 1.0 } else { 0.0 },
        )
        .vgt(zero)
    };
    let zb_a_v = if zb_a_mask > 0 && zb_a_mask < 15 {
        make_zb_v(zb_a_mask)
    } else {
        zero
    };
    let zb_b_v = if zb_b_mask > 0 && zb_b_mask < 15 {
        make_zb_v(zb_b_mask)
    } else {
        zero
    };

    let mut dca_anc_a = [zero; 3];
    let mut dca_anc_b = [zero; 3];
    let mut held_tgt_nf_a = zero.vgt(one);
    let mut held_tgt_nf_b = zero.vgt(one);
    let mut dca_na_a = [[zero; 3]; MAX_NON_ANC];
    let mut dca_na_b = [[zero; 3]; MAX_NON_ANC];
    {
        let st0 = lanes[0].0.actuator_energy.as_deref().unwrap();
        let st1 = lanes[1].0.actuator_energy.as_deref().unwrap();
        let st2 = lanes[2].0.actuator_energy.as_deref().unwrap();
        let st3 = lanes[3].0.actuator_energy.as_deref().unwrap();
        let st4 = lanes[4].0.actuator_energy.as_deref().unwrap();
        let st5 = lanes[5].0.actuator_energy.as_deref().unwrap();
        let st6 = lanes[6].0.actuator_energy.as_deref().unwrap();
        let st7 = lanes[7].0.actuator_energy.as_deref().unwrap();
        let pa0 = st0.legged_prev_q_anc_len.unwrap();
        let pa1 = st1.legged_prev_q_anc_len.unwrap();
        let pa2 = st2.legged_prev_q_anc_len.unwrap();
        let pa3 = st3.legged_prev_q_anc_len.unwrap();
        let pa4 = st4.legged_prev_q_anc_len.unwrap();
        let pa5 = st5.legged_prev_q_anc_len.unwrap();
        let pa6 = st6.legged_prev_q_anc_len.unwrap();
        let pa7 = st7.legged_prev_q_anc_len.unwrap();
        for ak in 0..3 {
            let pa = F64x4::new(pa0[ak], pa1[ak], pa2[ak], pa3[ak]);
            let pb = F64x4::new(pa4[ak], pa5[ak], pa6[ak], pa7[ak]);
            if zb_a_mask == 15 {
                pair[0].jac.anc_len[ak] = pa;
                held_tgt_nf_a = held_tgt_nf_a.vor(pa.vnonfin_sign());
            } else {
                if zb_a_mask != 0 {
                    pair[0].jac.anc_len[ak] = F64x4::vselect(zb_a_v, pa, pair[0].jac.anc_len[ak]);
                }
                dca_anc_a[ak] = pair[0].jac.anc_len[ak].vsub(pa).vneg();
            }
            if zb_b_mask == 15 {
                pair[1].jac.anc_len[ak] = pb;
                held_tgt_nf_b = held_tgt_nf_b.vor(pb.vnonfin_sign());
            } else {
                if zb_b_mask != 0 {
                    pair[1].jac.anc_len[ak] = F64x4::vselect(zb_b_v, pb, pair[1].jac.anc_len[ak]);
                }
                dca_anc_b[ak] = pair[1].jac.anc_len[ak].vsub(pb).vneg();
            }
        }

        let pq0 = &st0.legged_na.q_node_tgt()[..M_NA];
        let pq1 = &st1.legged_na.q_node_tgt()[..M_NA];
        let pq2 = &st2.legged_na.q_node_tgt()[..M_NA];
        let pq3 = &st3.legged_na.q_node_tgt()[..M_NA];
        let pq4 = &st4.legged_na.q_node_tgt()[..M_NA];
        let pq5 = &st5.legged_na.q_node_tgt()[..M_NA];
        let pq6 = &st6.legged_na.q_node_tgt()[..M_NA];
        let pq7 = &st7.legged_na.q_node_tgt()[..M_NA];
        for idx in 0..M_NA {
            for d in 0..3 {
                let pna = F64x4::new(pq0[idx][d], pq1[idx][d], pq2[idx][d], pq3[idx][d]);
                let pnb = F64x4::new(pq4[idx][d], pq5[idx][d], pq6[idx][d], pq7[idx][d]);
                if zb_a_mask == 15 {
                    pair[0].jac.na_tgt[idx][d] = pna;
                    held_tgt_nf_a = held_tgt_nf_a.vor(pna.vnonfin_sign());
                } else {
                    if zb_a_mask != 0 {
                        pair[0].jac.na_tgt[idx][d] =
                            F64x4::vselect(zb_a_v, pna, pair[0].jac.na_tgt[idx][d]);
                    }
                    dca_na_a[idx][d] = pair[0].jac.na_tgt[idx][d].vsub(pna).vneg();
                }
                if zb_b_mask == 15 {
                    pair[1].jac.na_tgt[idx][d] = pnb;
                    held_tgt_nf_b = held_tgt_nf_b.vor(pnb.vnonfin_sign());
                } else {
                    if zb_b_mask != 0 {
                        pair[1].jac.na_tgt[idx][d] =
                            F64x4::vselect(zb_b_v, pnb, pair[1].jac.na_tgt[idx][d]);
                    }
                    dca_na_b[idx][d] = pair[1].jac.na_tgt[idx][d].vsub(pnb).vneg();
                }
            }
        }
    }

    let any_mu_a = pair[0].jac.any_mu;
    let any_mu_b = pair[1].jac.any_mu;
    let all_mu_both =
        pair[0].jac.mu_pos_mask.vand(pair[1].jac.mu_pos_mask).movemask() == 15;
    let mut final_ns_pair = (zero, zero);
    let mut dummy_prof = QuadProfNs::default();
    let mut work_pos_a = zero;
    let mut work_net_a = zero;
    let mut work_pos_b = zero;
    let mut work_net_b = zero;
    let mut lam_nonfin_a = zero;
    let mut lam_nonfin_b = zero;

    for sub in 0..SUB_N {
        build_legged_substep_jac_x8_opt::<N, N_EDGES, M_NA, INV_CAP, D_CAP>(
            a_anc, b_anc, c_anc, pair,
        );
        if all_mu_both {
            step_legged_sweeps_x8_opt::<N, N_EDGES, M_NA, SWEEPS, true, false>(
                a_anc,
                b_anc,
                c_anc,
                any_mu_a,
                any_mu_b,
                sub + 1 == SUB_N,
                h,
                pair,
                &mut final_ns_pair,
                &mut dummy_prof,
            );
        } else {
            step_legged_sweeps_x8_mixed_cold::<N, N_EDGES, M_NA, SWEEPS, false>(
                a_anc,
                b_anc,
                c_anc,
                any_mu_a,
                any_mu_b,
                sub + 1 == SUB_N,
                h,
                pair,
                &mut final_ns_pair,
                &mut dummy_prof,
            );
        }
        let [s_a, s_b] = pair;
        let mut nf_e_a = zero;
        let mut nf_e_b = zero;
        for ek in 0..N_EDGES {
            nf_e_a = nf_e_a.vor(s_a.st.edge_lam[ek].vnonfin_sign());
            nf_e_b = nf_e_b.vor(s_b.st.edge_lam[ek].vnonfin_sign());
        }
        let mut nf_a_a = zero;
        let mut nf_a_b = zero;
        let mut nf_n0_a = zero;
        let mut nf_n0_b = zero;
        let mut nf_n1_a = zero;
        let mut nf_n1_b = zero;
        if sub == 0 {
            if zb_a_mask == 15 {
                let mut nf_a = held_tgt_nf_a;
                for ak in 0..3 {
                    let lam_a = s_a.st.anc_lam[ak];
                    nf_a_a = nf_a_a.vor(lam_a.vnonfin_sign());
                    nf_a = nf_a.vor(lam_a.vmul(inv_h2_v).vnonfin_sign());
                }
                for idx in 0..M_NA {
                    let l0 = s_a.st.na_lam[idx][0];
                    let l1 = s_a.st.na_lam[idx][1];
                    let l2 = s_a.st.na_lam[idx][2];
                    nf_n0_a = nf_n0_a.vor(l0.vnonfin_sign());
                    nf_n1_a = nf_n1_a.vor(l1.vnonfin_sign()).vor(l2.vnonfin_sign());
                    nf_a = nf_a
                        .vor(l0.vmul(inv_h2_v).vnonfin_sign())
                        .vor(l1.vmul(inv_h2_v).vnonfin_sign())
                        .vor(l2.vmul(inv_h2_v).vnonfin_sign());
                }
                if nf_a.movemask() != 0 {
                    work_net_a = F64x4::vselect(nf_a, F64x4::splat(f64::NAN), zero);
                }
            } else {
                for ak in 0..3 {
                    let lam_a = s_a.st.anc_lam[ak];
                    nf_a_a = nf_a_a.vor(lam_a.vnonfin_sign());
                    let f1_a = lam_a.vmul(inv_h2_v);
                    let dca_a = dca_anc_a[ak];
                    let w_a = f1_a.vneg().vmul(dca_a);
                    work_net_a = work_net_a.vadd(w_a);
                    let m_a = dca_a.vne(zero).vand(w_a.vgt(zero));
                    work_pos_a = work_pos_a.vadd(F64x4::vselect(m_a, w_a, zero));
                }
                for idx in 0..M_NA {
                    let l0 = s_a.st.na_lam[idx][0];
                    let l1 = s_a.st.na_lam[idx][1];
                    let l2 = s_a.st.na_lam[idx][2];
                    nf_n0_a = nf_n0_a.vor(l0.vnonfin_sign());
                    nf_n1_a = nf_n1_a.vor(l1.vnonfin_sign()).vor(l2.vnonfin_sign());
                    for (d, lam_n) in [l0, l1, l2].into_iter().enumerate() {
                        let f1_a = lam_n.vmul(inv_h2_v);
                        let dca_a = dca_na_a[idx][d];
                        let w_a = f1_a.vneg().vmul(dca_a);
                        work_net_a = work_net_a.vadd(w_a);
                        let m_a = dca_a.vne(zero).vand(w_a.vgt(zero));
                        work_pos_a = work_pos_a.vadd(F64x4::vselect(m_a, w_a, zero));
                    }
                }
            }
            if zb_b_mask == 15 {
                let mut nf_b = held_tgt_nf_b;
                for ak in 0..3 {
                    let lam_b = s_b.st.anc_lam[ak];
                    nf_a_b = nf_a_b.vor(lam_b.vnonfin_sign());
                    nf_b = nf_b.vor(lam_b.vmul(inv_h2_v).vnonfin_sign());
                }
                for idx in 0..M_NA {
                    let l0 = s_b.st.na_lam[idx][0];
                    let l1 = s_b.st.na_lam[idx][1];
                    let l2 = s_b.st.na_lam[idx][2];
                    nf_n0_b = nf_n0_b.vor(l0.vnonfin_sign());
                    nf_n1_b = nf_n1_b.vor(l1.vnonfin_sign()).vor(l2.vnonfin_sign());
                    nf_b = nf_b
                        .vor(l0.vmul(inv_h2_v).vnonfin_sign())
                        .vor(l1.vmul(inv_h2_v).vnonfin_sign())
                        .vor(l2.vmul(inv_h2_v).vnonfin_sign());
                }
                if nf_b.movemask() != 0 {
                    work_net_b = F64x4::vselect(nf_b, F64x4::splat(f64::NAN), zero);
                }
            } else {
                for ak in 0..3 {
                    let lam_b = s_b.st.anc_lam[ak];
                    nf_a_b = nf_a_b.vor(lam_b.vnonfin_sign());
                    let f1_b = lam_b.vmul(inv_h2_v);
                    let dca_b = dca_anc_b[ak];
                    let w_b = f1_b.vneg().vmul(dca_b);
                    work_net_b = work_net_b.vadd(w_b);
                    let m_b = dca_b.vne(zero).vand(w_b.vgt(zero));
                    work_pos_b = work_pos_b.vadd(F64x4::vselect(m_b, w_b, zero));
                }
                for idx in 0..M_NA {
                    let l0 = s_b.st.na_lam[idx][0];
                    let l1 = s_b.st.na_lam[idx][1];
                    let l2 = s_b.st.na_lam[idx][2];
                    nf_n0_b = nf_n0_b.vor(l0.vnonfin_sign());
                    nf_n1_b = nf_n1_b.vor(l1.vnonfin_sign()).vor(l2.vnonfin_sign());
                    for (d, lam_n) in [l0, l1, l2].into_iter().enumerate() {
                        let f1_b = lam_n.vmul(inv_h2_v);
                        let dca_b = dca_na_b[idx][d];
                        let w_b = f1_b.vneg().vmul(dca_b);
                        work_net_b = work_net_b.vadd(w_b);
                        let m_b = dca_b.vne(zero).vand(w_b.vgt(zero));
                        work_pos_b = work_pos_b.vadd(F64x4::vselect(m_b, w_b, zero));
                    }
                }
            }
        } else {
            for ak in 0..3 {
                nf_a_a = nf_a_a.vor(s_a.st.anc_lam[ak].vnonfin_sign());
                nf_a_b = nf_a_b.vor(s_b.st.anc_lam[ak].vnonfin_sign());
            }
            for idx in 0..M_NA {
                nf_n0_a = nf_n0_a.vor(s_a.st.na_lam[idx][0].vnonfin_sign());
                nf_n0_b = nf_n0_b.vor(s_b.st.na_lam[idx][0].vnonfin_sign());
                nf_n1_a = nf_n1_a
                    .vor(s_a.st.na_lam[idx][1].vnonfin_sign())
                    .vor(s_a.st.na_lam[idx][2].vnonfin_sign());
                nf_n1_b = nf_n1_b
                    .vor(s_b.st.na_lam[idx][1].vnonfin_sign())
                    .vor(s_b.st.na_lam[idx][2].vnonfin_sign());
            }
        }
        lam_nonfin_a = lam_nonfin_a.vor(nf_e_a.vor(nf_a_a).vor(nf_n0_a.vor(nf_n1_a)));
        lam_nonfin_b = lam_nonfin_b.vor(nf_e_b.vor(nf_a_b).vor(nf_n0_b.vor(nf_n1_b)));
    }

    let [l0, l1, l2, l3, l4, l5, l6, l7] = lanes;
    let [s_a, s_b] = pair;
    let wp_a_arr = work_pos_a.to_array();
    let wn_a_arr = work_net_a.to_array();
    let wp_b_arr = work_pos_b.to_array();
    let wn_b_arr = work_net_b.to_array();

    macro_rules! finish_audited_half {
        (
            $s:expr,
            $final_ns:expr,
            $lam_nf:expr,
            $work_pos:expr,
            $work_net:expr,
            $wp_arr:expr,
            $base:expr,
            $compute_bounds:expr,
            $q0:expr,
            $q1:expr,
            $q2:expr,
            $q3:expr
        ) => {{
            let zb_mask_q = (zb_mask >> $base) & 15;
            let jac = &$s.jac;
            let st = &$s.st;
            let final_normal = $final_ns.vmul(inv_h_v).vmul(inv_h_v);
            let mut nonfin = final_normal
                .vnonfin_sign()
                .vor($lam_nf)
                .vor($work_pos.vnonfin_sign())
                .vor($work_net.vnonfin_sign());
            let mut m_ax = zero;
            let mut m_ay = zero;
            let mut m_az = zero;
            let mut z_lo_v = F64x4::splat(f64::INFINITY);
            let mut z_hi_v = F64x4::splat(f64::NEG_INFINITY);

            if $compute_bounds {
                for i in 0..N {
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
            } else {
                for i in 0..N {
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
            }

            let finite_mask = (nonfin.movemask() ^ 15) as u8;
            let mut accept_q: u8 = 0;
            let mut budget_rej_q: u8 = 0;
            let mut other_rej_q: u8 = 0;
            for k in 0..4usize {
                if (finite_mask & (1u8 << k)) == 0 {
                    other_rej_q |= 1u8 << k;
                } else if audit_in.enforce_budget[$base + k]
                    && (zb_mask_q & (1u8 << k)) == 0
                    && !($wp_arr[k] <= audit_in.budget_j[$base + k])
                {
                    budget_rej_q |= 1u8 << k;
                } else {
                    accept_q |= 1u8 << k;
                }
            }

            if accept_q != 0 {
                let final_normal_arr = final_normal.to_array();
                commit_audited_half_history::<N, N_EDGES, M_NA>(
                    accept_q,
                    zb_mask_q,
                    final_normal_arr,
                    h2,
                    inv_h2,
                    $s,
                    [
                        &mut *$q0.0,
                        &mut *$q1.0,
                        &mut *$q2.0,
                        &mut *$q3.0,
                    ],
                );
            }

            let (bounds_ok_mask, deltas, z_los, z_his) = if $compute_bounds && accept_q != 0 {
                let dx0 = m_ax.vmul(jac.inv_mt).vsub(jac.bx_v);
                let dy0 = m_ay.vmul(jac.inv_mt).vsub(jac.by_v);
                let dz0 = m_az.vmul(jac.inv_mt).vsub(jac.bz_v);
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
            let mut wf0 = [0.0; 4];
            let mut wf1 = [0.0; 4];
            let mut inline_hs: Option<[f64; 4]> = None;
            let accept_i32 = i32::from(accept_q);
            let valid_h = if $compute_bounds { jac.rest_ok_mask & accept_i32 } else { 0 };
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
                    if accept_q == 15 && bounds_ok_mask == 15 && ok_h == 15 {
                        let mut hs = [0.0f64; 4];
                        atan2_heading_x4_avx2(&w_fwd[1], &w_fwd[0], &mut hs);
                        inline_hs = Some(hs);
                    } else {
                        wf0 = w_fwd[0].to_array();
                        wf1 = w_fwd[1].to_array();
                    }
                }
            }

            (
                (
                    i32::from(accept_q),
                    bounds_ok_mask,
                    deltas,
                    z_los,
                    z_his,
                    (ok_h, wf0, wf1),
                    inline_hs,
                ),
                accept_q,
                budget_rej_q,
                other_rej_q,
            )
        }};
    }

    let (out_a, acc_a, brej_a, orej_a) = finish_audited_half!(
        s_a,
        final_ns_pair.0,
        lam_nonfin_a,
        work_pos_a,
        work_net_a,
        wp_a_arr,
        0,
        compute_bounds_a,
        l0,
        l1,
        l2,
        l3
    );
    let (out_b, acc_b, brej_b, orej_b) = finish_audited_half!(
        s_b,
        final_ns_pair.1,
        lam_nonfin_b,
        work_pos_b,
        work_net_b,
        wp_b_arr,
        4,
        compute_bounds_b,
        l4,
        l5,
        l6,
        l7
    );

    if zb_a_mask != 0 {
        rest_targets_dirty[0] = true;
    }
    if zb_b_mask != 0 {
        rest_targets_dirty[1] = true;
    }

    audit_out.write(LeggedOctAuditOutputs {
        out_a,
        out_b,
        accept_mask: acc_a | (acc_b << 4),
        budget_reject_mask: brej_a | (brej_b << 4),
        other_reject_mask: orej_a | (orej_b << 4),
        zb_mask,
        act_work_pos_j: [
            wp_a_arr[0],
            wp_a_arr[1],
            wp_a_arr[2],
            wp_a_arr[3],
            wp_b_arr[0],
            wp_b_arr[1],
            wp_b_arr[2],
            wp_b_arr[3],
        ],
        act_work_net_j: [
            wn_a_arr[0],
            wn_a_arr[1],
            wn_a_arr[2],
            wn_a_arr[3],
            wn_b_arr[0],
            wn_b_arr[1],
            wn_b_arr[2],
            wn_b_arr[3],
        ],
    });
    crate::simd4::vzeroupper_after_ptr_win64(audit_out.as_ptr());
}
