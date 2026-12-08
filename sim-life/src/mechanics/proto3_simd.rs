//! Runtime-dispatched 4-wide AVX2 (`F64x4`, strictly NO FMA) and 2-wide SSE2 (`F64x2`)
//! `Proto 3` XPBD pelagic & webbed/aerial solvers preserving 0-ULP IEEE-754 parity with scalar
//! `step_3d_pelagic_impl` (`!HAS_WEBS`) and `step_3d_general_impl` (`HAS_WEBS`), including
//! `libm::atan`/`libm::atan2` hinges, consistent Lie-Trotter + `W_lin` quadratic drag,
//! SHAKE centripetal arc length constraints, 5-node `H-D` hinges, and grounded Coulomb contact.

use super::*;
#[cfg(target_arch = "x86_64")]
use crate::simd4::F64x4;

#[inline(always)]
fn pack_f64x2(v: [f64; 2]) -> F64x2 {
    F64x2::new(v[0], v[1])
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn pack_f64x4(v: [f64; 4]) -> F64x4 {
    F64x4::new(v[0], v[1], v[2], v[3])
}

#[inline(always)]
fn atan_01_f64x2(t: F64x2) -> F64x2 {
    let a = t.to_array();
    F64x2::new(libm::atan(a[0]), libm::atan(a[1]))
}

#[inline(always)]
fn atan2_f64x2(y: F64x2, x: F64x2) -> F64x2 {
    let ya = y.to_array();
    let xa = x.to_array();
    F64x2::new(libm::atan2(ya[0], xa[0]), libm::atan2(ya[1], xa[1]))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn atan_01_f64x4(t: F64x4) -> F64x4 {
    let a = t.to_array();
    F64x4::new(
        libm::atan(a[0]),
        libm::atan(a[1]),
        libm::atan(a[2]),
        libm::atan(a[3]),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn atan2_f64x4(y: F64x4, x: F64x4) -> F64x4 {
    let ya = y.to_array();
    let xa = x.to_array();
    F64x4::new(
        libm::atan2(ya[0], xa[0]),
        libm::atan2(ya[1], xa[1]),
        libm::atan2(ya[2], xa[2]),
        libm::atan2(ya[3], xa[3]),
    )
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub(super) struct Proto3Work<V: Copy, const LANES: usize> {
    px: [V; INLINE_NODES],
    py: [V; INLINE_NODES],
    pz: [V; INLINE_NODES],
    old_px: [V; INLINE_NODES],
    old_py: [V; INLINE_NODES],
    old_pz: [V; INLINE_NODES],
    vx: [V; INLINE_NODES],
    vy: [V; INLINE_NODES],
    vz: [V; INLINE_NODES],
    tx: [V; INLINE_NODES],
    ty: [V; INLINE_NODES],
    tz: [V; INLINE_NODES],
    dpx: [V; INLINE_NODES],
    dpy: [V; INLINE_NODES],
    dpz: [V; INLINE_NODES],
    accx: [V; INLINE_NODES],
    accy: [V; INLINE_NODES],
    accz: [V; INLINE_NODES],
    dpf_x: [V; INLINE_NODES],
    dpf_y: [V; INLINE_NODES],
    dpf_z: [V; INLINE_NODES],
    inv_a: [V; INLINE_NODES],
    d_inv: [V; INLINE_NODES],
    weff_mat: [[V; 6]; INLINE_NODES],
    mi: [V; INLINE_NODES],
    m_par: [V; INLINE_NODES],
    m_perp: [V; INLINE_NODES],
    c_par: [V; INLINE_NODES],
    c_perp: [V; INLINE_NODES],
    half_q_par: [V; INLINE_NODES],
    half_q_perp: [V; INLINE_NODES],
    half_rho_area: [V; INLINE_NODES],
    m_par_ib: [V; INLINE_NODES],
    m_perp_ia: [V; INLINE_NODES],
    alpha_node: [V; INLINE_NODES],
    diff_node: [V; INLINE_NODES],
    net_g: [V; INLINE_NODES],
    r_v: [V; INLINE_NODES],
    z_floor: [V; INLINE_NODES],
    z_ceil: [V; INLINE_NODES],
    t_len: [V; INLINE_NODES],
    rot_rx: [V; INLINE_NODES],
    rot_ry: [V; INLINE_NODES],
    rot_rz: [V; INLINE_NODES],
    ext_fx: [V; INLINE_NODES],
    ext_fy: [V; INLINE_NODES],
    ext_fz: [V; INLINE_NODES],
    meff: [[V; 6]; INLINE_NODES],
    has_web_node: [bool; INLINE_NODES],
    c0_n: [V; INLINE_NODES],
    lam_n: [V; INLINE_NODES],
    lam_tx: [V; INLINE_NODES],
    lam_ty: [V; INLINE_NODES],

    web_a: [u8; INLINE_WEBS],
    web_b: [u8; INLINE_WEBS],
    web_c: [u8; INLINE_WEBS],
    web_area: [V; INLINE_WEBS],
    web_nx: [V; INLINE_WEBS],
    web_ny: [V; INLINE_WEBS],
    web_nz: [V; INLINE_WEBS],
    web_active: [bool; INLINE_WEBS],

    e_u: [u8; INLINE_NODES],
    e_v: [u8; INLINE_NODES],
    e_src_is_jac: [bool; INLINE_NODES],
    e_is_jac: [bool; INLINE_NODES],
    e_wj: [V; INLINE_NODES],
    e_src_half_inv_l: [V; INLINE_NODES],
    e_src_max_arc: [V; INLINE_NODES],
    e_half_inv_l: [V; INLINE_NODES],
    e_max_arc: [V; INLINE_NODES],
    e_gx: [V; INLINE_NODES],
    e_gy: [V; INLINE_NODES],
    e_gz: [V; INLINE_NODES],
    e_c0: [V; INLINE_NODES],
    e_wux: [V; INLINE_NODES],
    e_wuy: [V; INLINE_NODES],
    e_wuz: [V; INLINE_NODES],
    e_wvx: [V; INLINE_NODES],
    e_wvy: [V; INLINE_NODES],
    e_wvz: [V; INLINE_NODES],
    e_inv_d: [V; INLINE_NODES],
    lam_e: [V; INLINE_NODES],

    s_src_u: [u8; INLINE_STRUTS],
    s_src_v: [u8; INLINE_STRUTS],
    s_src_is_jac: [bool; INLINE_STRUTS],
    s_src_comp: [V; INLINE_STRUTS],
    s_src_half_inv_l: [V; INLINE_STRUTS],
    s_src_max_arc: [V; INLINE_STRUTS],
    s_u: [u8; INLINE_STRUTS],
    s_v: [u8; INLINE_STRUTS],
    s_is_jac: [bool; INLINE_STRUTS],
    s_wj: [V; INLINE_STRUTS],
    s_tl: [V; INLINE_STRUTS],
    s_comp: [V; INLINE_STRUTS],
    s_half_inv_l: [V; INLINE_STRUTS],
    s_max_arc: [V; INLINE_STRUTS],
    s_gx: [V; INLINE_STRUTS],
    s_gy: [V; INLINE_STRUTS],
    s_gz: [V; INLINE_STRUTS],
    s_c0: [V; INLINE_STRUTS],
    s_wux: [V; INLINE_STRUTS],
    s_wuy: [V; INLINE_STRUTS],
    s_wuz: [V; INLINE_STRUTS],
    s_wvx: [V; INLINE_STRUTS],
    s_wvy: [V; INLINE_STRUTS],
    s_wvz: [V; INLINE_STRUTS],
    s_inv_d: [V; INLINE_STRUTS],
    lam_s: [V; INLINE_STRUTS],

    hd_dstar: [[V; 3]; MAX_PAIR_HINGES],
    hd_tin: [[V; 3]; MAX_PAIR_HINGES],
    hd_t2: [[V; 3]; MAX_PAIR_HINGES],
    h_target: [V; MAX_PAIR_HINGES],
    h_wj: [V; MAX_PAIR_HINGES],
    h_comp: [V; MAX_PAIR_HINGES],
    h_nact: [[V; 3]; MAX_PAIR_HINGES],
    h_nref: [[V; 3]; MAX_PAIR_HINGES],
    h_is_jac: [bool; MAX_PAIR_HINGES],
    h_src_is_jac: [bool; MAX_PAIR_HINGES],
    h_src_comp: [V; MAX_PAIR_HINGES],
    h_well_sup: [bool; MAX_PAIR_HINGES],
    h_mode: [u8; MAX_PAIR_HINGES],
    h_len: [u8; MAX_PAIR_HINGES],
    h_nodes: [[u8; 5]; MAX_PAIR_HINGES],
    hr1_c0: [V; MAX_PAIR_HINGES],
    hr1_inv_d: [V; MAX_PAIR_HINGES],
    hr1_lam_cap: [V; MAX_PAIR_HINGES],
    hr1_gx: [[V; 5]; MAX_PAIR_HINGES],
    hr1_gy: [[V; 5]; MAX_PAIR_HINGES],
    hr1_gz: [[V; 5]; MAX_PAIR_HINGES],
    hr1_wx: [[V; 5]; MAX_PAIR_HINGES],
    hr1_wy: [[V; 5]; MAX_PAIR_HINGES],
    hr1_wz: [[V; 5]; MAX_PAIR_HINGES],
    hr2_c0: [V; MAX_PAIR_HINGES],
    hr2_inv_d: [V; MAX_PAIR_HINGES],
    hr2_lam_cap: [V; MAX_PAIR_HINGES],
    hr2_gx: [[V; 5]; MAX_PAIR_HINGES],
    hr2_gy: [[V; 5]; MAX_PAIR_HINGES],
    hr2_gz: [[V; 5]; MAX_PAIR_HINGES],
    hr2_wx: [[V; 5]; MAX_PAIR_HINGES],
    hr2_wy: [[V; 5]; MAX_PAIR_HINGES],
    hr2_wz: [[V; 5]; MAX_PAIR_HINGES],
    lam_h1: [V; MAX_PAIR_HINGES],
    lam_h2: [V; MAX_PAIR_HINGES],
}

impl<V: Copy + Default, const LANES: usize> Default for Proto3Work<V, LANES> {
    fn default() -> Self {
        Self {
            px: [V::default(); INLINE_NODES],
            py: [V::default(); INLINE_NODES],
            pz: [V::default(); INLINE_NODES],
            old_px: [V::default(); INLINE_NODES],
            old_py: [V::default(); INLINE_NODES],
            old_pz: [V::default(); INLINE_NODES],
            vx: [V::default(); INLINE_NODES],
            vy: [V::default(); INLINE_NODES],
            vz: [V::default(); INLINE_NODES],
            tx: [V::default(); INLINE_NODES],
            ty: [V::default(); INLINE_NODES],
            tz: [V::default(); INLINE_NODES],
            dpx: [V::default(); INLINE_NODES],
            dpy: [V::default(); INLINE_NODES],
            dpz: [V::default(); INLINE_NODES],
            accx: [V::default(); INLINE_NODES],
            accy: [V::default(); INLINE_NODES],
            accz: [V::default(); INLINE_NODES],
            dpf_x: [V::default(); INLINE_NODES],
            dpf_y: [V::default(); INLINE_NODES],
            dpf_z: [V::default(); INLINE_NODES],
            inv_a: [V::default(); INLINE_NODES],
            d_inv: [V::default(); INLINE_NODES],
            weff_mat: [[V::default(); 6]; INLINE_NODES],
            mi: [V::default(); INLINE_NODES],
            m_par: [V::default(); INLINE_NODES],
            m_perp: [V::default(); INLINE_NODES],
            c_par: [V::default(); INLINE_NODES],
            c_perp: [V::default(); INLINE_NODES],
            half_q_par: [V::default(); INLINE_NODES],
            half_q_perp: [V::default(); INLINE_NODES],
            half_rho_area: [V::default(); INLINE_NODES],
            m_par_ib: [V::default(); INLINE_NODES],
            m_perp_ia: [V::default(); INLINE_NODES],
            alpha_node: [V::default(); INLINE_NODES],
            diff_node: [V::default(); INLINE_NODES],
            net_g: [V::default(); INLINE_NODES],
            r_v: [V::default(); INLINE_NODES],
            z_floor: [V::default(); INLINE_NODES],
            z_ceil: [V::default(); INLINE_NODES],
            t_len: [V::default(); INLINE_NODES],
            rot_rx: [V::default(); INLINE_NODES],
            rot_ry: [V::default(); INLINE_NODES],
            rot_rz: [V::default(); INLINE_NODES],
            ext_fx: [V::default(); INLINE_NODES],
            ext_fy: [V::default(); INLINE_NODES],
            ext_fz: [V::default(); INLINE_NODES],
            meff: [[V::default(); 6]; INLINE_NODES],
            has_web_node: [false; INLINE_NODES],
            c0_n: [V::default(); INLINE_NODES],
            lam_n: [V::default(); INLINE_NODES],
            lam_tx: [V::default(); INLINE_NODES],
            lam_ty: [V::default(); INLINE_NODES],

            web_a: [0; INLINE_WEBS],
            web_b: [0; INLINE_WEBS],
            web_c: [0; INLINE_WEBS],
            web_area: [V::default(); INLINE_WEBS],
            web_nx: [V::default(); INLINE_WEBS],
            web_ny: [V::default(); INLINE_WEBS],
            web_nz: [V::default(); INLINE_WEBS],
            web_active: [false; INLINE_WEBS],

            e_u: [0; INLINE_NODES],
            e_v: [0; INLINE_NODES],
            e_src_is_jac: [false; INLINE_NODES],
            e_is_jac: [false; INLINE_NODES],
            e_wj: [V::default(); INLINE_NODES],
            e_src_half_inv_l: [V::default(); INLINE_NODES],
            e_src_max_arc: [V::default(); INLINE_NODES],
            e_half_inv_l: [V::default(); INLINE_NODES],
            e_max_arc: [V::default(); INLINE_NODES],
            e_gx: [V::default(); INLINE_NODES],
            e_gy: [V::default(); INLINE_NODES],
            e_gz: [V::default(); INLINE_NODES],
            e_c0: [V::default(); INLINE_NODES],
            e_wux: [V::default(); INLINE_NODES],
            e_wuy: [V::default(); INLINE_NODES],
            e_wuz: [V::default(); INLINE_NODES],
            e_wvx: [V::default(); INLINE_NODES],
            e_wvy: [V::default(); INLINE_NODES],
            e_wvz: [V::default(); INLINE_NODES],
            e_inv_d: [V::default(); INLINE_NODES],
            lam_e: [V::default(); INLINE_NODES],

            s_src_u: [0; INLINE_STRUTS],
            s_src_v: [0; INLINE_STRUTS],
            s_src_is_jac: [false; INLINE_STRUTS],
            s_src_comp: [V::default(); INLINE_STRUTS],
            s_src_half_inv_l: [V::default(); INLINE_STRUTS],
            s_src_max_arc: [V::default(); INLINE_STRUTS],
            s_u: [0; INLINE_STRUTS],
            s_v: [0; INLINE_STRUTS],
            s_is_jac: [false; INLINE_STRUTS],
            s_wj: [V::default(); INLINE_STRUTS],
            s_tl: [V::default(); INLINE_STRUTS],
            s_comp: [V::default(); INLINE_STRUTS],
            s_half_inv_l: [V::default(); INLINE_STRUTS],
            s_max_arc: [V::default(); INLINE_STRUTS],
            s_gx: [V::default(); INLINE_STRUTS],
            s_gy: [V::default(); INLINE_STRUTS],
            s_gz: [V::default(); INLINE_STRUTS],
            s_c0: [V::default(); INLINE_STRUTS],
            s_wux: [V::default(); INLINE_STRUTS],
            s_wuy: [V::default(); INLINE_STRUTS],
            s_wuz: [V::default(); INLINE_STRUTS],
            s_wvx: [V::default(); INLINE_STRUTS],
            s_wvy: [V::default(); INLINE_STRUTS],
            s_wvz: [V::default(); INLINE_STRUTS],
            s_inv_d: [V::default(); INLINE_STRUTS],
            lam_s: [V::default(); INLINE_STRUTS],

            hd_dstar: [[V::default(); 3]; MAX_PAIR_HINGES],
            hd_tin: [[V::default(); 3]; MAX_PAIR_HINGES],
            hd_t2: [[V::default(); 3]; MAX_PAIR_HINGES],
            h_target: [V::default(); MAX_PAIR_HINGES],
            h_wj: [V::default(); MAX_PAIR_HINGES],
            h_comp: [V::default(); MAX_PAIR_HINGES],
            h_nact: [[V::default(); 3]; MAX_PAIR_HINGES],
            h_nref: [[V::default(); 3]; MAX_PAIR_HINGES],
            h_is_jac: [false; MAX_PAIR_HINGES],
            h_src_is_jac: [false; MAX_PAIR_HINGES],
            h_src_comp: [V::default(); MAX_PAIR_HINGES],
            h_well_sup: [false; MAX_PAIR_HINGES],
            h_mode: [0; MAX_PAIR_HINGES],
            h_len: [0; MAX_PAIR_HINGES],
            h_nodes: [[0; 5]; MAX_PAIR_HINGES],
            hr1_c0: [V::default(); MAX_PAIR_HINGES],
            hr1_inv_d: [V::default(); MAX_PAIR_HINGES],
            hr1_lam_cap: [V::default(); MAX_PAIR_HINGES],
            hr1_gx: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr1_gy: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr1_gz: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr1_wx: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr1_wy: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr1_wz: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr2_c0: [V::default(); MAX_PAIR_HINGES],
            hr2_inv_d: [V::default(); MAX_PAIR_HINGES],
            hr2_lam_cap: [V::default(); MAX_PAIR_HINGES],
            hr2_gx: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr2_gy: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr2_gz: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr2_wx: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr2_wy: [[V::default(); 5]; MAX_PAIR_HINGES],
            hr2_wz: [[V::default(); 5]; MAX_PAIR_HINGES],
            lam_h1: [V::default(); MAX_PAIR_HINGES],
            lam_h2: [V::default(); MAX_PAIR_HINGES],
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) type Proto3QuadScratch = Proto3Work<F64x4, 4>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(super) enum BatchFail {
    Breach,
    General,
}

#[derive(Clone, Copy)]
struct PrecheckedBatch {
    n: usize,
    use_air: bool,
    has_webs: bool,
    has_gravity: bool,
    any_hydro: bool,
    deep_water: bool,
    gz_fin: bool,
    has_bounds: bool,
    check_breach: bool,
    use_planar_motor: bool,
    has_hub_edges: bool,
    has_jacobi_hinges: bool,
    has_jacobi_struts: bool,
    has_cg_opt: bool,
    n_h: usize,
    n_struts: usize,
    n_webs: usize,
    hm_bucket: usize,
}

fn prevalidate_batch<const LANES: usize>(
    ms: &mut [&mut Mechanics; LANES],
    gs: &[&Graph; LANES],
    envs: &[&StepEnv; LANES],
) -> Option<PrecheckedBatch> {
    let n = ms[0].pos.len().min(gs[0].nodes.len()).min(MAX_NODES);
    if !(2..=INLINE_NODES).contains(&n) {
        return None;
    }
    for lane in 0..LANES {
        let nl = ms[lane].pos.len().min(gs[lane].nodes.len()).min(MAX_NODES);
        if nl != n
            || ms[lane].cosserat.is_some()
            || ms[lane].pos.len() < n
            || ms[lane].velocity.len() < n
            || ms[lane].radii.len() < n
        {
            return None;
        }
    }
    let has_gravity = envs[0].gravity_ms2.is_finite() && envs[0].gravity_ms2 > 0.0;
    let gz_fin = envs[0].ground_z_m.is_finite();
    let sl_fin = envs[0].sea_level_m.is_finite();
    for lane in 1..LANES {
        let gk = envs[lane].gravity_ms2.is_finite() && envs[lane].gravity_ms2 > 0.0;
        if gk != has_gravity
            || envs[lane].ground_z_m.is_finite() != gz_fin
            || envs[lane].sea_level_m.is_finite() != sl_fin
        {
            return None;
        }
    }
    for lane in 0..LANES {
        ms[lane].ensure_cache(gs[lane], n);
    }

    let c0 = ms[0].cache.as_deref()?;
    if c0.geom.pair_key_base == u32::MAX || c0.geom.needs_cosserat_3d || c0.n != n {
        return None;
    }
    let n_h = c0.n_hinges;
    if n_h > MAX_PAIR_HINGES
        || c0.geom.n_struts > INLINE_STRUTS
        || c0.geom.n_webs > INLINE_WEBS
    {
        return None;
    }
    let mut any_cg = c0.geom.cosserat_geom.is_some();
    for lane in 1..LANES {
        let cl = ms[lane].cache.as_deref()?;
        if !Mechanics::caches_match_for_batch(c0, cl).1
            || cl.geom.topo_sig_128 != c0.geom.topo_sig_128
            || cl.geom.any_hydro != c0.geom.any_hydro
        {
            return None;
        }
        any_cg |= cl.geom.cosserat_geom.is_some();
    }

    let has_webs_raw = c0.geom.n_webs > 0;

    let any_hydro = c0.geom.any_hydro;
    let hm_bucket = if c0.geom.has_3d_rest {
        1usize
    } else if (c0.geom.pair_key_base & (0xFFFF << 12)) != 0 {
        2usize
    } else if has_webs_raw {
        3usize
    } else {
        0usize
    };

    if has_webs_raw {
        for lane in 0..LANES {
            if !(envs[lane].water.rho > 0.0 || envs[lane].air.rho > 0.0) {
                return None;
            }
        }
        let mut dw_all = true;
        let mut dw_any = false;
        let mut sub_all = true;
        let mut air_all = true;
        for lane in 0..LANES {
            let env = envs[lane];
            let cl = ms[lane].cache.as_deref().unwrap();
            let hot = cl.hot_nodes_slice();
            let cold = cl.cold_nodes_slice();
            let pos = &ms[lane].pos[..n];
            let vel = &ms[lane].velocity[..n];
            let rad = &ms[lane].radii[..n];
            let gz = env.ground_z_m;
            let sea = env.sea_level_m;
            let dw = !has_gravity
                && gz < -1.0e3
                && gz < sea
                && (0..n).all(|i| {
                    let rb = if hot[i].is_hydro {
                        1.8 * cold[i].r0
                    } else {
                        cold[i].r0
                    };
                    let v_l1 = vel[i][0].abs() + vel[i][1].abs() + vel[i][2].abs();
                    let c_l1 =
                        env.current[0].abs() + env.current[1].abs() + env.current[2].abs();
                    let zm = rb + 1.0 + DT * (v_l1 + 2.0 * c_l1);
                    pos[i][2] + zm < sea && pos[i][2] - zm > gz
                });
            dw_all &= dw;
            dw_any |= dw;
            for i in 0..n {
                let pz = pos[i][2];
                let r_i = rad[i];
                if !pz.is_finite() || !r_i.is_finite() || (gz_fin && pz < gz + r_i) {
                    return None;
                }
                if !dw {
                    let is_s = node_fully_submerged(pz, r_i, sea)
                        && sphere_submerged_fraction(pz, r_i, sea) >= 1.0;
                    let is_a = (!sea.is_finite() && sea.is_sign_negative())
                        || (sea.is_finite()
                            && !node_fully_submerged(pz, r_i, sea)
                            && (sea - pz) <= -r_i
                            && sphere_submerged_fraction(pz, r_i, sea) <= 0.0);
                    sub_all &= is_s;
                    air_all &= is_a;
                }
            }
        }
        if dw_all != dw_any {
            return None;
        }
        let use_air = if dw_all {
            false
        } else if sub_all && !air_all {
            false
        } else if air_all && !sub_all {
            true
        } else {
            return None;
        };
        for lane in 0..LANES {
            let med_rho = if use_air {
                envs[lane].air.rho
            } else {
                envs[lane].water.rho
            };
            if !(med_rho > 0.0) {
                return None;
            }
        }
        for lane in 0..LANES {
            let cl = ms[lane].cache.as_deref().unwrap();
            if cl.geom.cosserat_geom.is_some()
                && (!cl.yaw_valid
                    || any_cosserat_hinge_off_plane(
                        &ms[lane].pos[..n],
                        n,
                        cl.hot_nodes_slice(),
                        cl.inv_total_mass,
                        cl.hot_hinges_slice(),
                        cl.hd_frames_slice(),
                        &cl.last_rot,
                    ))
            {
                return None;
            }
        }
        let use_planar_motor = !c0.geom.has_3d_rest;
        let hf0 = c0.hd_frames_slice();
        for idx in 0..n_h {
            if !use_planar_motor && !hf0[idx].well_supported() && hf0[idx].valid {
                return None;
            }
        }
        for lane in 1..LANES {
            let hfl = ms[lane].cache.as_deref().unwrap().hd_frames_slice();
            for idx in 0..n_h {
                let (a, b) = (&hfl[idx], &hf0[idx]);
                if a.well_supported() != b.well_supported()
                    || a.valid != b.valid
                    || a.d1 != b.d1
                    || a.d2 != b.d2
                    || a.dedup_len != b.dedup_len
                    || a.dedup_idx != b.dedup_idx
                    || a.slot_map != b.slot_map
                {
                    return None;
                }
            }
        }
        return Some(PrecheckedBatch {
            n,
            use_air,
            has_webs: true,
            has_gravity,
            any_hydro,
            deep_water: dw_all,
            gz_fin,
            has_bounds: gz_fin,
            check_breach: false,
            use_planar_motor,
            has_hub_edges: c0.geom.has_hub_edges,
            has_jacobi_hinges: c0.geom.has_jacobi_hinges,
            has_jacobi_struts: c0.geom.has_jacobi_struts,
            has_cg_opt: any_cg,
            n_h,
            n_struts: c0.geom.n_struts.min(INLINE_STRUTS),
            n_webs: c0.geom.n_webs.min(INLINE_WEBS),
            hm_bucket,
        });
    }

    let mut sub_all = true;
    let mut air_all = has_gravity && gz_fin;
    for lane in 0..LANES {
        let env = envs[lane];
        let cl = ms[lane].cache.as_deref().unwrap();
        let hot = cl.hot_nodes_slice();
        let cold = cl.cold_nodes_slice();
        let pos = &ms[lane].pos[..n];
        let rad = &ms[lane].radii[..n];
        let gz = env.ground_z_m;
        let sea = env.sea_level_m;
        let mut s_ok = env.ground_mu == 0.0;
        let mut a_ok = air_all
            && gz >= sea
            && env.ground_mu.is_finite()
            && env.ground_mu >= 0.0;
        for i in 0..n {
            let pz = pos[i][2];
            let r_i = if any_hydro && hot[i].is_hydro {
                rad[i]
            } else {
                cold[i].r0
            };
            if !pz.is_finite() || (gz_fin && pz < gz + r_i) {
                return None;
            }
            if s_ok {
                let z_ceil = if sl_fin { sea - r_i } else { sea };
                if !(node_fully_submerged(pz, r_i, sea)
                    && gz + 2.0 * r_i < sea
                    && (!gz_fin || gz + r_i <= z_ceil))
                {
                    s_ok = false;
                }
            }
            if a_ok && !(pz - r_i >= sea - 1e-9) {
                a_ok = false;
            }
        }
        sub_all &= s_ok;
        air_all &= a_ok;
    }
    let use_air = if sub_all && !air_all {
        false
    } else if air_all && !sub_all {
        true
    } else {
        return None;
    };
    for lane in 0..LANES {
        let cl = ms[lane].cache.as_deref().unwrap();
        if cl.geom.cosserat_geom.is_some()
            && (!cl.yaw_valid
                || any_cosserat_hinge_off_plane(
                    &ms[lane].pos[..n],
                    n,
                    cl.hot_nodes_slice(),
                    cl.inv_total_mass,
                    cl.hot_hinges_slice(),
                    cl.hd_frames_slice(),
                    &cl.last_rot,
                ))
        {
            return None;
        }
    }
    let use_planar_motor = !c0.geom.has_3d_rest;
    let hf0 = c0.hd_frames_slice();
    for idx in 0..n_h {
        if !use_planar_motor && !hf0[idx].well_supported() && hf0[idx].valid {
            return None;
        }
    }
    for lane in 1..LANES {
        let hfl = ms[lane].cache.as_deref().unwrap().hd_frames_slice();
        for idx in 0..n_h {
            let (a, b) = (&hfl[idx], &hf0[idx]);
            if a.well_supported() != b.well_supported()
                || a.valid != b.valid
                || a.d1 != b.d1
                || a.d2 != b.d2
                || a.dedup_len != b.dedup_len
                || a.dedup_idx != b.dedup_idx
                || a.slot_map != b.slot_map
            {
                return None;
            }
        }
    }
    let has_bounds = has_gravity || gz_fin || (!use_air && sl_fin);
    let check_breach = !use_air && sl_fin;
    Some(PrecheckedBatch {
        n,
        use_air,
        has_webs: false,
        has_gravity,
        any_hydro,
        deep_water: false,
        gz_fin,
        has_bounds,
        check_breach,
        use_planar_motor,
        has_hub_edges: c0.geom.has_hub_edges,
        has_jacobi_hinges: c0.geom.has_jacobi_hinges,
        has_jacobi_struts: c0.geom.has_jacobi_struts,
        has_cg_opt: any_cg,
        n_h,
        n_struts: c0.geom.n_struts.min(INLINE_STRUTS),
        n_webs: 0,
        hm_bucket,
    })
}

macro_rules! define_proto3_backend {
    (
        mod $mod_name:ident,
        $vec_ty:ty,
        $lanes:expr,
        $all_mask:expr,
        $pack_fn:path,
        $atan_fn:path,
        $atan2_fn:path,
        $(#[$tf_attr:meta])*
    ) => {
        mod $mod_name {
            use super::*;

            $(#[$tf_attr])*
            #[inline]
            fn dot3_v(a: [$vec_ty; 3], b: [$vec_ty; 3]) -> $vec_ty {
                a[0].vmul(b[0]).vadd(a[1].vmul(b[1])).vadd(a[2].vmul(b[2]))
            }

            $(#[$tf_attr])*
            #[inline]
            fn cross3_v(a: [$vec_ty; 3], b: [$vec_ty; 3]) -> [$vec_ty; 3] {
                [
                    a[1].vmul(b[2]).vsub(a[2].vmul(b[1])),
                    a[2].vmul(b[0]).vsub(a[0].vmul(b[2])),
                    a[0].vmul(b[1]).vsub(a[1].vmul(b[0])),
                ]
            }

            $(#[$tf_attr])*
            #[inline]
            fn clamp_pm1(x: $vec_ty) -> $vec_ty {
                let neg1 = <$vec_ty>::splat(-1.0);
                let pos1 = <$vec_ty>::splat(1.0);
                let lo = <$vec_ty>::vselect(x.vlt(neg1), neg1, x);
                <$vec_ty>::vselect(lo.vgt(pos1), pos1, lo)
            }

            $(#[$tf_attr])*
            #[inline]
            fn clamp_range(x: $vec_ty, cap: $vec_ty) -> $vec_ty {
                let neg_cap = cap.vneg();
                let lo = <$vec_ty>::vselect(x.vlt(neg_cap), neg_cap, x);
                <$vec_ty>::vselect(lo.vgt(cap), cap, lo)
            }

            $(#[$tf_attr])*
            #[inline]
            fn weff_apply(
                w: &Proto3Work<$vec_ty, $lanes>,
                i: usize,
                g: [$vec_ty; 3],
            ) -> [$vec_ty; 3] {
                if w.has_web_node[i] {
                    let m = &w.weff_mat[i];
                    [
                        m[0].vmul(g[0]).vadd(m[1].vmul(g[1])).vadd(m[2].vmul(g[2])),
                        m[1].vmul(g[0]).vadd(m[3].vmul(g[1])).vadd(m[4].vmul(g[2])),
                        m[2].vmul(g[0]).vadd(m[4].vmul(g[1])).vadd(m[5].vmul(g[2])),
                    ]
                } else {
                    let t = [w.tx[i], w.ty[i], w.tz[i]];
                    let k = w.d_inv[i].vmul(dot3_v(t, g));
                    let ia = w.inv_a[i];
                    [
                        ia.vmul(g[0]).vadd(k.vmul(t[0])),
                        ia.vmul(g[1]).vadd(k.vmul(t[1])),
                        ia.vmul(g[2]).vadd(k.vmul(t[2])),
                    ]
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn montgomery_inv_slice(vals: &[$vec_ty], out: &mut [$vec_ty]) {
                let k = vals.len();
                let one = <$vec_ty>::splat(1.0);
                if k == 0 {
                    return;
                }
                if k == 1 {
                    out[0] = one.vdiv(vals[0]);
                    return;
                }
                let mut pref = [one; MAX_NODES + 4];
                for i in 1..k {
                    pref[i] = pref[i - 1].vmul(vals[i - 1]);
                }
                let prod = pref[k - 1].vmul(vals[k - 1]);
                let lo_b = <$vec_ty>::splat(1.0e-150);
                let hi_b = <$vec_ty>::splat(1.0e150);
                let ok = prod.vis_finite().vand(prod.vgt(lo_b)).vand(prod.vlt(hi_b));
                let om = ok.movemask();
                if om == $all_mask {
                    let mut suf = one.vdiv(prod);
                    for i in (1..k).rev() {
                        out[i] = pref[i].vmul(suf);
                        suf = suf.vmul(vals[i]);
                    }
                    out[0] = suf;
                } else if om == 0 {
                    for i in 0..k {
                        out[i] = one.vdiv(vals[i]);
                    }
                } else {
                    let mut arr_out = [[0.0f64; $lanes]; MAX_NODES + 4];
                    for lane in 0..$lanes {
                        let mut v_sc = [0.0f64; MAX_NODES + 4];
                        let mut o_sc = [0.0f64; MAX_NODES + 4];
                        for i in 0..k {
                            v_sc[i] = vals[i].to_array()[lane];
                        }
                        montgomery_batch_inv_slice(&v_sc[..k], &mut o_sc[..k]);
                        for i in 0..k {
                            arr_out[i][lane] = o_sc[i];
                        }
                    }
                    for i in 0..k {
                        out[i] = $pack_fn(arr_out[i]);
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn resolve_substep_tangents(
                n: usize,
                hot0: &[HotNode],
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) -> bool {
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol24 = <$vec_ty>::splat(1e-24);
                let tol09 = <$vec_ty>::splat(0.09);
                let half = <$vec_ty>::splat(0.5);
                let mut acc_x = [zero; INLINE_NODES];
                let mut acc_y = [zero; INLINE_NODES];
                let mut acc_z = [zero; INLINE_NODES];
                let mut edx = [zero; INLINE_NODES];
                let mut edy = [zero; INLINE_NODES];
                let mut edz = [zero; INLINE_NODES];
                let mut t_deg = [0u8; INLINE_NODES];
                for i in 1..n {
                    let p = hot0[i].parent;
                    if p == 255 {
                        continue;
                    }
                    let pi = usize::from(p);
                    let dx = [
                        w.px[i].vsub(w.px[pi]),
                        w.py[i].vsub(w.py[pi]),
                        w.pz[i].vsub(w.pz[pi]),
                    ];
                    let len2 = dot3_v(dx, dx);
                    let mask = len2.vgt(tol24).movemask();
                    if mask == 0 {
                        continue;
                    }
                    if mask != $all_mask {
                        return false;
                    }
                    let inv_l = one.vdiv(len2.vsqrt());
                    let ex = dx[0].vmul(inv_l);
                    let ey = dx[1].vmul(inv_l);
                    let ez = dx[2].vmul(inv_l);
                    edx[i] = ex;
                    edy[i] = ey;
                    edz[i] = ez;
                    acc_x[i] = acc_x[i].vadd(ex);
                    acc_y[i] = acc_y[i].vadd(ey);
                    acc_z[i] = acc_z[i].vadd(ez);
                    t_deg[i] += 1;
                    acc_x[pi] = acc_x[pi].vadd(ex);
                    acc_y[pi] = acc_y[pi].vadd(ey);
                    acc_z[pi] = acc_z[pi].vadd(ez);
                    t_deg[pi] += 1;
                }
                for i in 0..n {
                    match t_deg[i] {
                        1 => {
                            w.tx[i] = acc_x[i];
                            w.ty[i] = acc_y[i];
                            w.tz[i] = acc_z[i];
                        }
                        0 => {
                            w.tx[i] = w.rot_rx[i];
                            w.ty[i] = w.rot_ry[i];
                            w.tz[i] = w.rot_rz[i];
                        }
                        _ => {
                            let tn2 = dot3_v(
                                [acc_x[i], acc_y[i], acc_z[i]],
                                [acc_x[i], acc_y[i], acc_z[i]],
                            );
                            let norm_ok = tn2.vgt(tol09);
                            let safe_tn2 = <$vec_ty>::vselect(norm_ok, tn2, one);
                            let inv_t = one.vdiv(safe_tn2.vsqrt());
                            let norm_x = acc_x[i].vmul(inv_t);
                            let norm_y = acc_y[i].vmul(inv_t);
                            let norm_z = acc_z[i].vmul(inv_t);
                            if hot0[i].parent != 255 {
                                let ed2 = dot3_v([edx[i], edy[i], edz[i]], [edx[i], edy[i], edz[i]]);
                                let ed_ok = ed2.vgt(half);
                                let fb_x = <$vec_ty>::vselect(ed_ok, edx[i], w.rot_rx[i]);
                                let fb_y = <$vec_ty>::vselect(ed_ok, edy[i], w.rot_ry[i]);
                                let fb_z = <$vec_ty>::vselect(ed_ok, edz[i], w.rot_rz[i]);
                                w.tx[i] = <$vec_ty>::vselect(norm_ok, norm_x, fb_x);
                                w.ty[i] = <$vec_ty>::vselect(norm_ok, norm_y, fb_y);
                                w.tz[i] = <$vec_ty>::vselect(norm_ok, norm_z, fb_z);
                            } else {
                                w.tx[i] = <$vec_ty>::vselect(norm_ok, norm_x, w.rot_rx[i]);
                                w.ty[i] = <$vec_ty>::vselect(norm_ok, norm_y, w.rot_ry[i]);
                                w.tz[i] = <$vec_ty>::vselect(norm_ok, norm_z, w.rot_rz[i]);
                            }
                        }
                    }
                }
                true
            }

            $(#[$tf_attr])*
            #[inline]
            #[allow(clippy::too_many_arguments)]
            fn project_planar_v(
                n: usize,
                px: &mut [$vec_ty; INLINE_NODES],
                py: &mut [$vec_ty; INLINE_NODES],
                pz: &mut [$vec_ty; INLINE_NODES],
                mi_v: &[$vec_ty; INLINE_NODES],
                inv_mt_v: $vec_ty,
                e1_v: [$vec_ty; 3],
                e2_v: [$vec_ty; 3],
                n0_v: [$vec_ty; 3],
                hots: &[&[HotNode]; $lanes],
                inv_mts: &[f64; $lanes],
                body_rots: &[&Mat3; $lanes],
            ) -> [$vec_ty; 3] {
                if n < 3 {
                    return n0_v;
                }
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol15 = <$vec_ty>::splat(1e-15);
                let tol12 = <$vec_ty>::splat(1e-12);
                let tol18 = <$vec_ty>::splat(1e-18);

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
                    let q1 = dot3_v(r, e1_v);
                    let q2 = dot3_v(r, e2_v);
                    let z = dot3_v(r, n0_v);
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
                if max_abs_z.vle(tol15).movemask() == $all_mask {
                    return n0_v;
                }
                let tr = q11.vadd(q22);
                let det = q11.vmul(q22).vsub(q12.vmul(q12));
                if max_abs_z
                    .vgt(tol15)
                    .vand(det.vgt(tol12.vmul(tr).vmul(tr)))
                    .movemask()
                    != $all_mask
                {
                    let mut p_arr = [[[0.0f64; 3]; INLINE_NODES]; $lanes];
                    for i in 0..n {
                        let xs = px[i].to_array();
                        let ys = py[i].to_array();
                        let zs = pz[i].to_array();
                        for lane in 0..$lanes {
                            p_arr[lane][i] = [xs[lane], ys[lane], zs[lane]];
                        }
                    }
                    let mut rn_x = [0.0f64; $lanes];
                    let mut rn_y = [0.0f64; $lanes];
                    let mut rn_z = [0.0f64; $lanes];
                    for lane in 0..$lanes {
                        let rn = Mechanics::project_planar_body_momentum_neutral(
                            &mut p_arr[lane][..n],
                            hots[lane],
                            n,
                            inv_mts[lane],
                            body_rots[lane],
                        );
                        rn_x[lane] = rn[0];
                        rn_y[lane] = rn[1];
                        rn_z[lane] = rn[2];
                    }
                    for i in 0..n {
                        let mut xs = [0.0f64; $lanes];
                        let mut ys = [0.0f64; $lanes];
                        let mut zs = [0.0f64; $lanes];
                        for lane in 0..$lanes {
                            xs[lane] = p_arr[lane][i][0];
                            ys[lane] = p_arr[lane][i][1];
                            zs[lane] = p_arr[lane][i][2];
                        }
                        px[i] = $pack_fn(xs);
                        py[i] = $pack_fn(ys);
                        pz[i] = $pack_fn(zs);
                    }
                    return [$pack_fn(rn_x), $pack_fn(rn_y), $pack_fn(rn_z)];
                }
                let inv_det = one.vdiv(det);
                let a1 = q22.vmul(b1).vsub(q12.vmul(b2)).vmul(inv_det);
                let a2 = q11.vmul(b2).vsub(q12.vmul(b1)).vmul(inv_det);
                for i in 0..n {
                    let r = [px[i].vsub(cm_x), py[i].vsub(cm_y), pz[i].vsub(cm_z)];
                    let q1 = dot3_v(r, e1_v);
                    let q2 = dot3_v(r, e2_v);
                    let z = dot3_v(r, n0_v);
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
                let nn2 = dot3_v(n_raw, n_raw);
                let n_ok = nn2.vgt(tol18).vand(nn2.vis_finite());
                let safe_nn2 = <$vec_ty>::vselect(n_ok, nn2, one);
                let inv_n = one.vdiv(safe_nn2.vsqrt());
                [
                    <$vec_ty>::vselect(n_ok, n_raw[0].vmul(inv_n), n0_v[0]),
                    <$vec_ty>::vselect(n_ok, n_raw[1].vmul(inv_n), n0_v[1]),
                    <$vec_ty>::vselect(n_ok, n_raw[2].vmul(inv_n), n0_v[2]),
                ]
            }

            $(#[$tf_attr])*
            #[inline]
            #[allow(clippy::too_many_arguments)]
            fn compute_plane_n_from_old(
                n: usize,
                w: &Proto3Work<$vec_ty, $lanes>,
                inv_mt_v: $vec_ty,
                e1_v: [$vec_ty; 3],
                e2_v: [$vec_ty; 3],
                n0_v: [$vec_ty; 3],
                hots: &[&[HotNode]; $lanes],
                inv_mts: &[f64; $lanes],
                body_rots: &[&Mat3; $lanes],
            ) -> [$vec_ty; 3] {
                let mut tx = [w.old_px[0]; INLINE_NODES];
                let mut ty = [w.old_py[0]; INLINE_NODES];
                let mut tz = [w.old_pz[0]; INLINE_NODES];
                for i in 0..n {
                    tx[i] = w.old_px[i];
                    ty[i] = w.old_py[i];
                    tz[i] = w.old_pz[i];
                }
                project_planar_v(
                    n, &mut tx, &mut ty, &mut tz, &w.mi, inv_mt_v, e1_v, e2_v, n0_v, hots,
                    inv_mts, body_rots,
                )
            }

            $(#[$tf_attr])*
            #[inline]
            fn is_hinge_in_plane_v(
                u: [$vec_ty; 3],
                v: [$vec_ty; 3],
                u2: $vec_ty,
                v2: $vec_ty,
                plane_n: [$vec_ty; 3],
            ) -> $vec_ty {
                let tol18 = <$vec_ty>::splat(1e-18);
                let tol28 = <$vec_ty>::splat(1e-28);
                let n2 = dot3_v(plane_n, plane_n);
                let u_n = dot3_v(u, plane_n);
                let v_n = dot3_v(v, plane_n);
                n2.vgt(tol18)
                    .vand(u_n.vmul(u_n).vle(tol28.vmul(u2).vmul(n2)))
                    .vand(v_n.vmul(v_n).vle(tol28.vmul(v2).vmul(n2)))
            }

            $(#[$tf_attr])*
            #[inline]
            fn eval_projected_plane_hinge_v(
                u: [$vec_ty; 3],
                v: [$vec_ty; 3],
                u2: $vec_ty,
                v2: $vec_ty,
                n_act: [$vec_ty; 3],
                target: $vec_ty,
            ) -> Option<($vec_ty, [[$vec_ty; 3]; 3])> {
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol12 = <$vec_ty>::splat(1e-12);
                let tol24 = <$vec_ty>::splat(1e-24);
                let tol30 = <$vec_ty>::splat(1e-30);
                let half_pi = <$vec_ty>::splat(std::f64::consts::FRAC_PI_2);
                let pi = <$vec_ty>::splat(std::f64::consts::PI);
                let tau = <$vec_ty>::splat(std::f64::consts::TAU);

                let u_n = dot3_v(u, n_act);
                let v_n = dot3_v(v, n_act);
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
                let u_p2 = dot3_v(u_p, u_p);
                let v_p2 = dot3_v(v_p, v_p);
                let ok_p = u_p2
                    .vge(tol12.vmul(u2))
                    .vand(v_p2.vge(tol12.vmul(v2)))
                    .vand(u_p2.vge(tol24))
                    .vand(v_p2.vge(tol24));
                if ok_p.movemask() != $all_mask {
                    return None;
                }
                let w_cr = cross3_v(v, u);
                let s = dot3_v(n_act, w_cr);
                let c = dot3_v(u_p, v_p).vneg();
                let as_ = s.vabs();
                let ac_ = c.vabs();
                let as_le_ac = as_.vle(ac_);
                let m = <$vec_ty>::vselect(as_le_ac, ac_, as_);
                let min_sc = <$vec_ty>::vselect(as_le_ac, as_, ac_);
                if m.vge(tol30).movemask() != $all_mask {
                    return None;
                }
                let up_vp = u_p2.vmul(v_p2);
                let inv_all = one.vdiv(up_vp.vmul(m));
                let inv_m = up_vp.vmul(inv_all);
                let inv_uv = m.vmul(inv_all);
                let inv_up2 = v_p2.vmul(inv_uv);
                let inv_vp2 = u_p2.vmul(inv_uv);

                let t_arg = min_sc.vmul(inv_m).vclamp01();
                let at = $atan_fn(t_arg);
                let alpha = <$vec_ty>::vselect(as_le_ac, at, half_pi.vsub(at));
                let beta = <$vec_ty>::vselect(c.vlt(zero), pi.vsub(alpha), alpha);
                let phi = <$vec_ty>::vselect(s.vlt(zero), beta.vneg(), beta);
                let err0 = phi.vsub(target);
                let err = <$vec_ty>::vselect(
                    err0.vgt(pi),
                    err0.vsub(tau),
                    <$vec_ty>::vselect(err0.vlt(pi.vneg()), err0.vadd(tau), err0),
                );
                let nu = cross3_v(n_act, u);
                let nv = cross3_v(n_act, v);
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
                Some((err, [g_a, g_b, g_c]))
            }

            $(#[$tf_attr])*
            #[inline]
            fn eval_unsigned3d_hinge_v(
                u: [$vec_ty; 3],
                v: [$vec_ty; 3],
                target: $vec_ty,
            ) -> Option<($vec_ty, [[$vec_ty; 3]; 3])> {
                let one = <$vec_ty>::splat(1.0);
                let tol24 = <$vec_ty>::splat(1e-24);
                let tol48 = <$vec_ty>::splat(1e-48);
                let eps2 = <$vec_ty>::splat(UNSIGNED_REG_EPS2);

                let u2 = dot3_v(u, u);
                let v2 = dot3_v(v, v);
                let u2v2 = u2.vmul(v2);
                let ok = u2.vge(tol24).vand(v2.vge(tol24)).vand(u2v2.vge(tol48));
                if ok.movemask() != $all_mask {
                    return None;
                }
                let lu = u2.vsqrt();
                let lv = v2.vsqrt();
                let inv_lu = one.vdiv(lu);
                let inv_lv = one.vdiv(lv);
                let e1 = [
                    u[0].vneg().vmul(inv_lu),
                    u[1].vneg().vmul(inv_lu),
                    u[2].vneg().vmul(inv_lu),
                ];
                let vh = [
                    v[0].vmul(inv_lv),
                    v[1].vmul(inv_lv),
                    v[2].vmul(inv_lv),
                ];
                let q = clamp_pm1(dot3_v(e1, vh));
                let e1xvh = cross3_v(e1, vh);
                let s2 = dot3_v(e1xvh, e1xvh);
                let r = s2.vadd(eps2).vsqrt();
                let inv_r = one.vdiv(r);
                let theta_reg = $atan2_fn(r, q);
                let err = theta_reg.vsub(target);
                let du_p = cross3_v(e1xvh, e1);
                let dv_p = cross3_v(vh, e1xvh);
                let sa = inv_r.vmul(inv_lu);
                let sc = inv_r.vneg().vmul(inv_lv);
                let g_a = [du_p[0].vmul(sa), du_p[1].vmul(sa), du_p[2].vmul(sa)];
                let g_c = [dv_p[0].vmul(sc), dv_p[1].vmul(sc), dv_p[2].vmul(sc)];
                let g_b = [
                    g_a[0].vadd(g_c[0]).vneg(),
                    g_a[1].vadd(g_c[1]).vneg(),
                    g_a[2].vadd(g_c[2]).vneg(),
                ];
                Some((err, [g_a, g_b, g_c]))
            }

            $(#[$tf_attr])*
            #[inline]
            fn hd_grad_dot_v(
                f: [$vec_ty; 3],
                vh: [$vec_ty; 3],
                inv_lu: $vec_ty,
                inv_lv: $vec_ty,
                inv_p2: $vec_ty,
                p1_div_p2: $vec_ty,
                e1: [$vec_ty; 3],
                e2: [$vec_ty; 3],
                e3: [$vec_ty; 3],
            ) -> [[$vec_ty; 3]; 5] {
                let fv = dot3_v(f, vh);
                let gv = [
                    f[0].vsub(fv.vmul(vh[0])).vmul(inv_lv),
                    f[1].vsub(fv.vmul(vh[1])).vmul(inv_lv),
                    f[2].vsub(fv.vmul(vh[2])).vmul(inv_lv),
                ];
                let m = cross3_v(f, vh);
                let m1 = dot3_v(m, e1);
                let m2 = dot3_v(m, e2);
                let m3 = dot3_v(m, e3);
                let gp_s = m1.vmul(inv_p2);
                let gp = [gp_s.vmul(e3[0]), gp_s.vmul(e3[1]), gp_s.vmul(e3[2])];
                let gu_e3 = m2.vadd(m1.vmul(p1_div_p2)).vmul(inv_lu);
                let gu_e2 = m3.vneg().vmul(inv_lu);
                let gu = [
                    gu_e3.vmul(e3[0]).vadd(gu_e2.vmul(e2[0])),
                    gu_e3.vmul(e3[1]).vadd(gu_e2.vmul(e2[1])),
                    gu_e3.vmul(e3[2]).vadd(gu_e2.vmul(e2[2])),
                ];
                let gb = [
                    gu[0].vadd(gv[0]).vneg(),
                    gu[1].vadd(gv[1]).vneg(),
                    gu[2].vadd(gv[2]).vneg(),
                ];
                let neg_gp = [gp[0].vneg(), gp[1].vneg(), gp[2].vneg()];
                [gu, gb, gv, gp, neg_gp]
            }

            $(#[$tf_attr])*
            #[inline]
            #[allow(clippy::too_many_arguments)]
            fn eval_hd_pair_and_push(
                idx: usize,
                a: usize,
                b: usize,
                c: usize,
                hf0: &HdFrame,
                comp: $vec_ty,
                wj: $vec_ty,
                is_jac: bool,
                w: &mut Proto3Work<$vec_ty, $lanes>,
                n_lh: &mut usize,
            ) -> bool {
                if !hf0.valid {
                    return false;
                }
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol24 = <$vec_ty>::splat(1e-24);
                let hd_p_hi = <$vec_ty>::splat(HD_P_SQ_HI);
                let hd_p2_s_hi = <$vec_ty>::splat(HD_P2_S_HI);
                let hd_anti_eps = <$vec_ty>::splat(HD_ANTI_EPS);
                let c020 = <$vec_ty>::splat(0.20);
                let max_step = <$vec_ty>::splat(0.006);
                let inf = <$vec_ty>::splat(f64::INFINITY);

                let (d1, d2) = (usize::from(hf0.d1), usize::from(hf0.d2));
                let u = [
                    w.old_px[a].vsub(w.old_px[b]),
                    w.old_py[a].vsub(w.old_py[b]),
                    w.old_pz[a].vsub(w.old_pz[b]),
                ];
                let v = [
                    w.old_px[c].vsub(w.old_px[b]),
                    w.old_py[c].vsub(w.old_py[b]),
                    w.old_pz[c].vsub(w.old_pz[b]),
                ];
                let p = [
                    w.old_px[d1].vsub(w.old_px[d2]),
                    w.old_py[d1].vsub(w.old_py[d2]),
                    w.old_pz[d1].vsub(w.old_pz[d2]),
                ];
                let u2 = dot3_v(u, u);
                let v2 = dot3_v(v, v);
                let p_sq = dot3_v(p, p);
                let ok0 = u2
                    .vge(tol24)
                    .vand(v2.vge(tol24))
                    .vand(u2.vis_finite())
                    .vand(v2.vis_finite())
                    .vand(p_sq.vis_finite())
                    .vand(p_sq.vgt(hd_p_hi));
                if ok0.movemask() != $all_mask {
                    return false;
                }
                let lu = u2.vsqrt();
                let lv = v2.vsqrt();
                let inv_lu = one.vdiv(lu);
                let inv_lv = one.vdiv(lv);
                let e1 = [
                    u[0].vneg().vmul(inv_lu),
                    u[1].vneg().vmul(inv_lu),
                    u[2].vneg().vmul(inv_lu),
                ];
                let vh = [
                    v[0].vmul(inv_lv),
                    v[1].vmul(inv_lv),
                    v[2].vmul(inv_lv),
                ];
                let e1xp = cross3_v(e1, p);
                let p2_sq = dot3_v(e1xp, e1xp);
                let ok1 = p2_sq.vgt(hd_p2_s_hi.vmul(p_sq)).vand(p2_sq.vis_finite());
                if ok1.movemask() != $all_mask {
                    return false;
                }
                let p2 = p2_sq.vsqrt();
                let inv_p2 = one.vdiv(p2);
                let e3 = [
                    e1xp[0].vmul(inv_p2),
                    e1xp[1].vmul(inv_p2),
                    e1xp[2].vmul(inv_p2),
                ];
                let e2 = cross3_v(e3, e1);
                let p1 = dot3_v(p, e1);
                let p1_div_p2 = p1.vmul(inv_p2);

                let ds_loc = w.hd_dstar[idx];
                let dstar = [
                    ds_loc[0].vmul(e1[0]).vadd(ds_loc[1].vmul(e2[0])).vadd(ds_loc[2].vmul(e3[0])),
                    ds_loc[0].vmul(e1[1]).vadd(ds_loc[1].vmul(e2[1])).vadd(ds_loc[2].vmul(e3[1])),
                    ds_loc[0].vmul(e1[2]).vadd(ds_loc[1].vmul(e2[2])).vadd(ds_loc[2].vmul(e3[2])),
                ];
                let c0 = dot3_v(vh, dstar);
                let one_plus_c0 = one.vadd(c0);
                let ok2 = one_plus_c0
                    .vgt(hd_anti_eps)
                    .vand(one_plus_c0.vis_finite());
                if ok2.movemask() != $all_mask {
                    return false;
                }
                let hc = <$vec_ty>::splat(0.5).vmul(one_plus_c0).vsqrt();
                let ih = one.vdiv(hc);
                let tin_loc = w.hd_tin[idx];
                let t2_loc = w.hd_t2[idx];
                let tin = [
                    tin_loc[0].vmul(e1[0]).vadd(tin_loc[1].vmul(e2[0])).vadd(tin_loc[2].vmul(e3[0])),
                    tin_loc[0].vmul(e1[1]).vadd(tin_loc[1].vmul(e2[1])).vadd(tin_loc[2].vmul(e3[1])),
                    tin_loc[0].vmul(e1[2]).vadd(tin_loc[1].vmul(e2[2])).vadd(tin_loc[2].vmul(e3[2])),
                ];
                let t2 = [
                    t2_loc[0].vmul(e1[0]).vadd(t2_loc[1].vmul(e2[0])).vadd(t2_loc[2].vmul(e3[0])),
                    t2_loc[0].vmul(e1[1]).vadd(t2_loc[1].vmul(e2[1])).vadd(t2_loc[2].vmul(e3[1])),
                    t2_loc[0].vmul(e1[2]).vadd(t2_loc[1].vmul(e2[2])).vadd(t2_loc[2].vmul(e3[2])),
                ];
                let c1 = dot3_v(vh, tin).vmul(ih);
                let c2 = dot3_v(vh, t2).vmul(ih);

                let gd0 = hd_grad_dot_v(dstar, vh, inv_lu, inv_lv, inv_p2, p1_div_p2, e1, e2, e3);
                let gds1 = hd_grad_dot_v(tin, vh, inv_lu, inv_lv, inv_p2, p1_div_p2, e1, e2, e3);
                let gds2 = hd_grad_dot_v(t2, vh, inv_lu, inv_lv, inv_p2, p1_div_p2, e1, e2, e3);

                let inv_4hc2 = <$vec_ty>::splat(0.25).vdiv(hc.vmul(hc));
                let k1 = c1.vmul(inv_4hc2);
                let k2 = c2.vmul(inv_4hc2);

                let mut g1x = [zero; 5];
                let mut g1y = [zero; 5];
                let mut g1z = [zero; 5];
                let mut g2x = [zero; 5];
                let mut g2y = [zero; 5];
                let mut g2z = [zero; 5];
                for s in 0..5 {
                    let dk = usize::from(hf0.slot_map[s]);
                    g1x[dk] = g1x[dk].vadd(gds1[s][0].vmul(ih).vsub(gd0[s][0].vmul(k1)));
                    g1y[dk] = g1y[dk].vadd(gds1[s][1].vmul(ih).vsub(gd0[s][1].vmul(k1)));
                    g1z[dk] = g1z[dk].vadd(gds1[s][2].vmul(ih).vsub(gd0[s][2].vmul(k1)));
                    g2x[dk] = g2x[dk].vadd(gds2[s][0].vmul(ih).vsub(gd0[s][0].vmul(k2)));
                    g2y[dk] = g2y[dk].vadd(gds2[s][1].vmul(ih).vsub(gd0[s][1].vmul(k2)));
                    g2z[dk] = g2z[dk].vadd(gds2[s][2].vmul(ih).vsub(gd0[s][2].vmul(k2)));
                }

                let len = usize::from(hf0.dedup_len);
                let mut w1x = [zero; 5];
                let mut w1y = [zero; 5];
                let mut w1z = [zero; 5];
                let mut d1_sum = comp;
                let mut mw2_1 = zero;
                for k in 0..len {
                    let ni = usize::from(hf0.dedup_idx[k]);
                    let gk = [g1x[k], g1y[k], g1z[k]];
                    let wk = weff_apply(w, ni, gk);
                    w1x[k] = wk[0];
                    w1y[k] = wk[1];
                    w1z[k] = wk[2];
                    d1_sum = d1_sum.vadd(dot3_v(gk, wk));
                    let wn2 = dot3_v(wk, wk);
                    mw2_1 = <$vec_ty>::vselect(wn2.vgt(mw2_1), wn2, mw2_1);
                }
                let d1_ok = d1_sum.vgt(tol24).vand(d1_sum.vis_finite());
                let safe_d1 = <$vec_ty>::vselect(d1_ok, d1_sum, one);
                let inv_d1 = <$vec_ty>::vselect(d1_ok, wj.vdiv(safe_d1), zero);
                let cap1_ok = c1.vabs().vgt(c020).vand(mw2_1.vgt(zero));
                let safe_mw1 = <$vec_ty>::vselect(cap1_ok, mw2_1, one);
                let lam_cap1 = <$vec_ty>::vselect(cap1_ok, max_step.vdiv(safe_mw1.vsqrt()), inf);

                let mut w2x = [zero; 5];
                let mut w2y = [zero; 5];
                let mut w2z = [zero; 5];
                let mut d2_sum = comp;
                let mut mw2_2 = zero;
                for k in 0..len {
                    let ni = usize::from(hf0.dedup_idx[k]);
                    let gk = [g2x[k], g2y[k], g2z[k]];
                    let wk = weff_apply(w, ni, gk);
                    w2x[k] = wk[0];
                    w2y[k] = wk[1];
                    w2z[k] = wk[2];
                    d2_sum = d2_sum.vadd(dot3_v(gk, wk));
                    let wn2 = dot3_v(wk, wk);
                    mw2_2 = <$vec_ty>::vselect(wn2.vgt(mw2_2), wn2, mw2_2);
                }
                let d2_ok = d2_sum.vgt(tol24).vand(d2_sum.vis_finite());
                let safe_d2 = <$vec_ty>::vselect(d2_ok, d2_sum, one);
                let inv_d2 = <$vec_ty>::vselect(d2_ok, wj.vdiv(safe_d2), zero);
                let cap2_ok = c2.vabs().vgt(c020).vand(mw2_2.vgt(zero));
                let safe_mw2 = <$vec_ty>::vselect(cap2_ok, mw2_2, one);
                let lam_cap2 = <$vec_ty>::vselect(cap2_ok, max_step.vdiv(safe_mw2.vsqrt()), inf);

                let emit_mask = inv_d1.vgt(zero).vor(inv_d2.vgt(zero)).movemask();
                if emit_mask == 0 {
                    return true;
                }
                if emit_mask != $all_mask {
                    return false;
                }
                let lh = *n_lh;
                w.h_mode[lh] = 2;
                w.h_len[lh] = hf0.dedup_len;
                w.h_nodes[lh] = hf0.dedup_idx;
                w.h_comp[lh] = comp;
                w.h_is_jac[lh] = is_jac;
                w.hr1_c0[lh] = c1;
                w.hr1_inv_d[lh] = inv_d1;
                w.hr1_lam_cap[lh] = lam_cap1;
                w.hr1_gx[lh] = g1x;
                w.hr1_gy[lh] = g1y;
                w.hr1_gz[lh] = g1z;
                w.hr1_wx[lh] = w1x;
                w.hr1_wy[lh] = w1y;
                w.hr1_wz[lh] = w1z;
                w.hr2_c0[lh] = c2;
                w.hr2_inv_d[lh] = inv_d2;
                w.hr2_lam_cap[lh] = lam_cap2;
                w.hr2_gx[lh] = g2x;
                w.hr2_gy[lh] = g2y;
                w.hr2_gz[lh] = g2z;
                w.hr2_wx[lh] = w2x;
                w.hr2_wy[lh] = w2y;
                w.hr2_wz[lh] = w2z;
                *n_lh = lh + 1;
                true
            }

            $(#[$tf_attr])*
            #[inline]
            fn solve_pairs_edges(
                n_le: usize,
                comp: $vec_ty,
                rev: bool,
                do_jac: bool,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                for step in 0..n_le {
                    let idx = if rev { n_le - 1 - step } else { step };
                    if w.e_is_jac[idx] != do_jac {
                        continue;
                    }
                    let u = usize::from(w.e_u[idx]);
                    let v = usize::from(w.e_v[idx]);
                    let rel = [
                        w.dpx[v].vsub(w.dpx[u]),
                        w.dpy[v].vsub(w.dpy[u]),
                        w.dpz[v].vsub(w.dpz[u]),
                    ];
                    let d_par = dot3_v([w.e_gx[idx], w.e_gy[idx], w.e_gz[idx]], rel);
                    let zero = <$vec_ty>::splat(0.0);
                    let d_perp2 = dot3_v(rel, rel).vsub(d_par.vmul(d_par)).vmax(zero);
                    let arc = d_perp2.vmul(w.e_half_inv_l[idx]).vmin(w.e_max_arc[idx]);
                    let c = w.e_c0[idx].vadd(d_par).vadd(arc);
                    let dl = c.vneg().vsub(comp.vmul(w.lam_e[idx])).vmul(w.e_inv_d[idx]);
                    w.lam_e[idx] = w.lam_e[idx].vadd(dl);
                    if do_jac {
                        w.accx[v] = w.accx[v].vadd(dl.vmul(w.e_wvx[idx]));
                        w.accy[v] = w.accy[v].vadd(dl.vmul(w.e_wvy[idx]));
                        w.accz[v] = w.accz[v].vadd(dl.vmul(w.e_wvz[idx]));
                        w.accx[u] = w.accx[u].vsub(dl.vmul(w.e_wux[idx]));
                        w.accy[u] = w.accy[u].vsub(dl.vmul(w.e_wuy[idx]));
                        w.accz[u] = w.accz[u].vsub(dl.vmul(w.e_wuz[idx]));
                    } else {
                        w.dpx[v] = w.dpx[v].vadd(dl.vmul(w.e_wvx[idx]));
                        w.dpy[v] = w.dpy[v].vadd(dl.vmul(w.e_wvy[idx]));
                        w.dpz[v] = w.dpz[v].vadd(dl.vmul(w.e_wvz[idx]));
                        w.dpx[u] = w.dpx[u].vsub(dl.vmul(w.e_wux[idx]));
                        w.dpy[u] = w.dpy[u].vsub(dl.vmul(w.e_wuy[idx]));
                        w.dpz[u] = w.dpz[u].vsub(dl.vmul(w.e_wuz[idx]));
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn solve_pairs_struts(
                n_ls: usize,
                rev: bool,
                do_jac: bool,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                let zero = <$vec_ty>::splat(0.0);
                for step in 0..n_ls {
                    let idx = if rev { n_ls - 1 - step } else { step };
                    if w.s_is_jac[idx] != do_jac {
                        continue;
                    }
                    let u = usize::from(w.s_u[idx]);
                    let v = usize::from(w.s_v[idx]);
                    let rel = [
                        w.dpx[v].vsub(w.dpx[u]),
                        w.dpy[v].vsub(w.dpy[u]),
                        w.dpz[v].vsub(w.dpz[u]),
                    ];
                    let d_par = dot3_v([w.s_gx[idx], w.s_gy[idx], w.s_gz[idx]], rel);
                    let d_perp2 = dot3_v(rel, rel).vsub(d_par.vmul(d_par)).vmax(zero);
                    let arc = d_perp2.vmul(w.s_half_inv_l[idx]).vmin(w.s_max_arc[idx]);
                    let c = w.s_c0[idx].vadd(d_par).vadd(arc);
                    let dl = c
                        .vneg()
                        .vsub(w.s_comp[idx].vmul(w.lam_s[idx]))
                        .vmul(w.s_inv_d[idx]);
                    w.lam_s[idx] = w.lam_s[idx].vadd(dl);
                    if do_jac {
                        w.accx[v] = w.accx[v].vadd(dl.vmul(w.s_wvx[idx]));
                        w.accy[v] = w.accy[v].vadd(dl.vmul(w.s_wvy[idx]));
                        w.accz[v] = w.accz[v].vadd(dl.vmul(w.s_wvz[idx]));
                        w.accx[u] = w.accx[u].vsub(dl.vmul(w.s_wux[idx]));
                        w.accy[u] = w.accy[u].vsub(dl.vmul(w.s_wuy[idx]));
                        w.accz[u] = w.accz[u].vsub(dl.vmul(w.s_wuz[idx]));
                    } else {
                        w.dpx[v] = w.dpx[v].vadd(dl.vmul(w.s_wvx[idx]));
                        w.dpy[v] = w.dpy[v].vadd(dl.vmul(w.s_wvy[idx]));
                        w.dpz[v] = w.dpz[v].vadd(dl.vmul(w.s_wvz[idx]));
                        w.dpx[u] = w.dpx[u].vsub(dl.vmul(w.s_wux[idx]));
                        w.dpy[u] = w.dpy[u].vsub(dl.vmul(w.s_wuy[idx]));
                        w.dpz[u] = w.dpz[u].vsub(dl.vmul(w.s_wuz[idx]));
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn solve_hinge_row1(idx: usize, do_jac: bool, w: &mut Proto3Work<$vec_ty, $lanes>) {
                let zero = <$vec_ty>::splat(0.0);
                let inv_d = w.hr1_inv_d[idx];
                let active_inv = inv_d.vgt(zero);
                if active_inv.movemask() == 0 {
                    return;
                }
                let len = usize::from(w.h_len[idx]);
                let nodes = w.h_nodes[idx];
                let mut c = w.hr1_c0[idx];
                for k in 0..len {
                    let ni = usize::from(nodes[k]);
                    c = c.vadd(dot3_v(
                        [w.hr1_gx[idx][k], w.hr1_gy[idx][k], w.hr1_gz[idx][k]],
                        [w.dpx[ni], w.dpy[ni], w.dpz[ni]],
                    ));
                }
                let lam0 = w.lam_h1[idx];
                let raw = c.vneg().vsub(w.h_comp[idx].vmul(lam0)).vmul(inv_d);
                let cap = w.hr1_lam_cap[idx];
                let has_cap = cap.vis_finite();
                let dl = <$vec_ty>::vselect(has_cap, clamp_range(lam0.vadd(raw), cap).vsub(lam0), raw);
                w.lam_h1[idx] = <$vec_ty>::vselect(active_inv, lam0.vadd(dl), lam0);
                let upd = active_inv.vand(dl.vne(zero));
                if upd.movemask() == 0 {
                    return;
                }
                if do_jac {
                    for k in 0..len {
                        let ni = usize::from(nodes[k]);
                        w.accx[ni] = <$vec_ty>::vselect(upd, w.accx[ni].vadd(dl.vmul(w.hr1_wx[idx][k])), w.accx[ni]);
                        w.accy[ni] = <$vec_ty>::vselect(upd, w.accy[ni].vadd(dl.vmul(w.hr1_wy[idx][k])), w.accy[ni]);
                        w.accz[ni] = <$vec_ty>::vselect(upd, w.accz[ni].vadd(dl.vmul(w.hr1_wz[idx][k])), w.accz[ni]);
                    }
                } else {
                    for k in 0..len {
                        let ni = usize::from(nodes[k]);
                        w.dpx[ni] = <$vec_ty>::vselect(upd, w.dpx[ni].vadd(dl.vmul(w.hr1_wx[idx][k])), w.dpx[ni]);
                        w.dpy[ni] = <$vec_ty>::vselect(upd, w.dpy[ni].vadd(dl.vmul(w.hr1_wy[idx][k])), w.dpy[ni]);
                        w.dpz[ni] = <$vec_ty>::vselect(upd, w.dpz[ni].vadd(dl.vmul(w.hr1_wz[idx][k])), w.dpz[ni]);
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn solve_hinge_row2(idx: usize, do_jac: bool, w: &mut Proto3Work<$vec_ty, $lanes>) {
                let zero = <$vec_ty>::splat(0.0);
                let inv_d = w.hr2_inv_d[idx];
                let active_inv = inv_d.vgt(zero);
                if active_inv.movemask() == 0 {
                    return;
                }
                let len = usize::from(w.h_len[idx]);
                let nodes = w.h_nodes[idx];
                let mut c = w.hr2_c0[idx];
                for k in 0..len {
                    let ni = usize::from(nodes[k]);
                    c = c.vadd(dot3_v(
                        [w.hr2_gx[idx][k], w.hr2_gy[idx][k], w.hr2_gz[idx][k]],
                        [w.dpx[ni], w.dpy[ni], w.dpz[ni]],
                    ));
                }
                let lam0 = w.lam_h2[idx];
                let raw = c.vneg().vsub(w.h_comp[idx].vmul(lam0)).vmul(inv_d);
                let cap = w.hr2_lam_cap[idx];
                let has_cap = cap.vis_finite();
                let dl = <$vec_ty>::vselect(has_cap, clamp_range(lam0.vadd(raw), cap).vsub(lam0), raw);
                w.lam_h2[idx] = <$vec_ty>::vselect(active_inv, lam0.vadd(dl), lam0);
                let upd = active_inv.vand(dl.vne(zero));
                if upd.movemask() == 0 {
                    return;
                }
                if do_jac {
                    for k in 0..len {
                        let ni = usize::from(nodes[k]);
                        w.accx[ni] = <$vec_ty>::vselect(upd, w.accx[ni].vadd(dl.vmul(w.hr2_wx[idx][k])), w.accx[ni]);
                        w.accy[ni] = <$vec_ty>::vselect(upd, w.accy[ni].vadd(dl.vmul(w.hr2_wy[idx][k])), w.accy[ni]);
                        w.accz[ni] = <$vec_ty>::vselect(upd, w.accz[ni].vadd(dl.vmul(w.hr2_wz[idx][k])), w.accz[ni]);
                    }
                } else {
                    for k in 0..len {
                        let ni = usize::from(nodes[k]);
                        w.dpx[ni] = <$vec_ty>::vselect(upd, w.dpx[ni].vadd(dl.vmul(w.hr2_wx[idx][k])), w.dpx[ni]);
                        w.dpy[ni] = <$vec_ty>::vselect(upd, w.dpy[ni].vadd(dl.vmul(w.hr2_wy[idx][k])), w.dpy[ni]);
                        w.dpz[ni] = <$vec_ty>::vselect(upd, w.dpz[ni].vadd(dl.vmul(w.hr2_wz[idx][k])), w.dpz[ni]);
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn solve_lin_hinges_v(
                n_lh: usize,
                rev: bool,
                do_jac: bool,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                for step in 0..n_lh {
                    let idx = if rev { n_lh - 1 - step } else { step };
                    if w.h_is_jac[idx] != do_jac {
                        continue;
                    }
                    if w.h_mode[idx] == 2 {
                        if rev && !do_jac {
                            solve_hinge_row2(idx, false, w);
                            solve_hinge_row1(idx, false, w);
                        } else {
                            solve_hinge_row1(idx, do_jac, w);
                            solve_hinge_row2(idx, do_jac, w);
                        }
                    } else {
                        solve_hinge_row1(idx, do_jac, w);
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn project_contact_mu0_v(n: usize, w: &mut Proto3Work<$vec_ty, $lanes>) {
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol30 = <$vec_ty>::splat(1e-30);
                for i in 0..n {
                    let c0 = w.c0_n[i];
                    let c_fin = c0.vis_finite();
                    if c_fin.movemask() == 0 {
                        continue;
                    }
                    let (wz0, wz1, wz2) = if w.has_web_node[i] {
                        (w.weff_mat[i][2], w.weff_mat[i][4], w.weff_mat[i][5])
                    } else {
                        let k = w.d_inv[i].vmul(w.tz[i]);
                        (
                            k.vmul(w.tx[i]),
                            k.vmul(w.ty[i]),
                            k.vmul(w.tz[i]).vadd(w.inv_a[i]),
                        )
                    };
                    let active = c_fin.vand(wz2.vgt(tol30)).vand(wz2.vis_finite());
                    if active.movemask() == 0 {
                        continue;
                    }
                    let inv_wzz = one.vdiv(<$vec_ty>::vselect(active, wz2, one));
                    let old_n = w.lam_n[i];
                    let c_n = c0.vadd(w.dpz[i]);
                    let new_n = old_n.vsub(c_n.vmul(inv_wzz)).vmax(zero);
                    let dl_n = new_n.vsub(old_n);
                    let nz = active.vand(dl_n.vne(zero));
                    if nz.movemask() == 0 {
                        continue;
                    }
                    w.lam_n[i] = <$vec_ty>::vselect(nz, new_n, old_n);
                    w.dpx[i] = <$vec_ty>::vselect(nz, w.dpx[i].vadd(dl_n.vmul(wz0)), w.dpx[i]);
                    w.dpy[i] = <$vec_ty>::vselect(nz, w.dpy[i].vadd(dl_n.vmul(wz1)), w.dpy[i]);
                    w.dpz[i] = <$vec_ty>::vselect(nz, w.dpz[i].vadd(dl_n.vmul(wz2)), w.dpz[i]);
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn project_contact_mu_pos_scalar(
                n: usize,
                polish: bool,
                ground_mu: &[f64; $lanes],
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                for lane in 0..$lanes {
                    let mu = ground_mu[lane];
                    let mut weff_sc = [NodeWeff::default(); INLINE_NODES];
                    let mut dp_sc = [[0.0f64; 3]; INLINE_NODES];
                    let mut c0_sc = [0.0f64; INLINE_NODES];
                    let mut ln_sc = [0.0f64; INLINE_NODES];
                    let mut ltx_sc = [0.0f64; INLINE_NODES];
                    let mut lty_sc = [0.0f64; INLINE_NODES];
                    for i in 0..n {
                        dp_sc[i] = [
                            w.dpx[i].to_array()[lane],
                            w.dpy[i].to_array()[lane],
                            w.dpz[i].to_array()[lane],
                        ];
                        c0_sc[i] = w.c0_n[i].to_array()[lane];
                        ln_sc[i] = w.lam_n[i].to_array()[lane];
                        ltx_sc[i] = w.lam_tx[i].to_array()[lane];
                        lty_sc[i] = w.lam_ty[i].to_array()[lane];
                        if w.has_web_node[i] {
                            let m00 = w.weff_mat[i][0].to_array()[lane];
                            let m01 = w.weff_mat[i][1].to_array()[lane];
                            let m02 = w.weff_mat[i][2].to_array()[lane];
                            let m11 = w.weff_mat[i][3].to_array()[lane];
                            let m12 = w.weff_mat[i][4].to_array()[lane];
                            let m22 = w.weff_mat[i][5].to_array()[lane];
                            weff_sc[i] = NodeWeff {
                                inv_a: 0.0,
                                d_inv: 0.0,
                                t: [
                                    w.tx[i].to_array()[lane],
                                    w.ty[i].to_array()[lane],
                                    w.tz[i].to_array()[lane],
                                ],
                                has_mat: true,
                                mat: [[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]],
                            };
                        } else {
                            weff_sc[i] = NodeWeff {
                                inv_a: w.inv_a[i].to_array()[lane],
                                d_inv: w.d_inv[i].to_array()[lane],
                                t: [
                                    w.tx[i].to_array()[lane],
                                    w.ty[i].to_array()[lane],
                                    w.tz[i].to_array()[lane],
                                ],
                                has_mat: false,
                                mat: [[0.0; 3]; 3],
                            };
                        }
                    }
                    if polish && mu > 0.0 {
                        let mut active = [true; INLINE_NODES];
                        for _pol in 0..32 {
                            let mut any = false;
                            for i in 0..n {
                                if !active[i] {
                                    continue;
                                }
                                let changed = Mechanics::project_contact_node(
                                    i,
                                    c0_sc[i],
                                    &weff_sc[i],
                                    mu,
                                    &mut dp_sc[..n],
                                    &mut ln_sc[..n],
                                    &mut ltx_sc[..n],
                                    &mut lty_sc[..n],
                                );
                                active[i] = changed;
                                any |= changed;
                            }
                            if !any {
                                break;
                            }
                        }
                    } else {
                        for i in 0..n {
                            let _ = Mechanics::project_contact_node(
                                i,
                                c0_sc[i],
                                &weff_sc[i],
                                mu,
                                &mut dp_sc[..n],
                                &mut ln_sc[..n],
                                &mut ltx_sc[..n],
                                &mut lty_sc[..n],
                            );
                        }
                    }
                    for i in 0..n {
                        let mut dx = w.dpx[i].to_array();
                        let mut dy = w.dpy[i].to_array();
                        let mut dz = w.dpz[i].to_array();
                        let mut ln = w.lam_n[i].to_array();
                        let mut lx = w.lam_tx[i].to_array();
                        let mut ly = w.lam_ty[i].to_array();
                        dx[lane] = dp_sc[i][0];
                        dy[lane] = dp_sc[i][1];
                        dz[lane] = dp_sc[i][2];
                        ln[lane] = ln_sc[i];
                        lx[lane] = ltx_sc[i];
                        ly[lane] = lty_sc[i];
                        w.dpx[i] = $pack_fn(dx);
                        w.dpy[i] = $pack_fn(dy);
                        w.dpz[i] = $pack_fn(dz);
                        w.lam_n[i] = $pack_fn(ln);
                        w.lam_tx[i] = $pack_fn(lx);
                        w.lam_ty[i] = $pack_fn(ly);
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn step_batch_inner(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                _gs: &[&Graph; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) -> Result<[([f64; 3], Option<f64>, f64, f64, f64); $lanes], BatchFail> {
                let n = info.n;
                let has_webs = info.has_webs;
                let has_gravity = info.has_gravity;
                let use_air = info.use_air;
                let any_hydro = info.any_hydro;
                let deep_water = info.deep_water;
                let use_planar_motor = info.use_planar_motor;
                let has_hub_edges = info.has_hub_edges;
                let has_jacobi_hinges = info.has_jacobi_hinges;
                let has_jacobi_struts = info.has_jacobi_struts;
                let has_bounds = info.has_bounds;
                let check_breach = info.check_breach;
                let gz_fin = info.gz_fin;
                let n_h = info.n_h;
                let n_struts = info.n_struts;
                let n_webs = info.n_webs;

                let h = DT / (N_SUB as f64);
                let inv_h = 1.0 / h;
                let inv_h2 = inv_h * inv_h;
                let len_comp = 1e-7 * inv_h2;
                let hinge_comp = HINGE_COMPLIANCE * inv_h2;
                let strut_comp = 5e-6 * inv_h2;

                let hv = <$vec_ty>::splat(h);
                let h2v = hv.vmul(hv);
                let inv_hv = <$vec_ty>::splat(inv_h);
                let inv_h2v = <$vec_ty>::splat(inv_h2);
                let len_comp_v = <$vec_ty>::splat(len_comp);
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let one_third = <$vec_ty>::splat(1.0 / 3.0);
                let tol18 = <$vec_ty>::splat(1e-18);
                let tol24 = <$vec_ty>::splat(1e-24);
                let tol30 = <$vec_ty>::splat(1e-30);
                let tol32 = <$vec_ty>::splat(1e-32);
                let c020 = <$vec_ty>::splat(0.20);
                let max_step = <$vec_ty>::splat(0.006);
                let inf = <$vec_ty>::splat(f64::INFINITY);
                let neg_inf = <$vec_ty>::splat(f64::NEG_INFINITY);

                let mut bx = [0.0f64; $lanes];
                let mut by = [0.0f64; $lanes];
                let mut bz = [0.0f64; $lanes];
                let mut inv_mts = [0.0f64; $lanes];
                let mut rest_fwds = [0.0f64; $lanes];
                let mut scaled_cpgs = [[0.0f64; 8]; $lanes];
                let mut rho_arr = [0.0f64; $lanes];
                let mut mu_arr = [0.0f64; $lanes];
                let mut flow_arr = [[0.0f64; 3]; $lanes];
                let mut ground_mu_arr = [0.0f64; $lanes];
                let mut g_eff_arr = [0.0f64; $lanes];
                let mut sea_arr = [0.0f64; $lanes];
                let mut gz_arr = [0.0f64; $lanes];

                // Reject initial surface breach BEFORE mutating any fluid cache (`refresh_pelagic_fluid_rft_cold`).
                // Remaining cache warm-ups (`ensure_cache`, `refresh_pelagic_fluid_rft_cold`,
                // `update_hinges_cpg`) are idempotent across scalar retries; physical state commits
                // atomically at the end once every substep succeeds.
                if !has_webs && check_breach {
                    for lane in 0..$lanes {
                        let cl = ms[lane].cache.as_deref().unwrap();
                        let hot = cl.hot_nodes_slice();
                        let cold = cl.cold_nodes_slice();
                        let sea = envs[lane].sea_level_m;
                        for i in 0..n {
                            let r_i = if any_hydro && hot[i].is_hydro {
                                ms[lane].radii[i]
                            } else {
                                cold[i].r0
                            };
                            let pz = ms[lane].pos[i][2];
                            let z_ceil = sea - r_i;
                            if pz > z_ceil || (sea - pz) < r_i || (pz + r_i) > sea {
                                return Err(BatchFail::Breach);
                            }
                        }
                    }
                }

                for lane in 0..$lanes {
                    for k in 0..8 {
                        scaled_cpgs[lane][k] = cpgs[lane][k] * scales[lane];
                    }
                    let env = envs[lane];
                    let (rho, mu, flow) = if use_air {
                        (env.air.rho, env.air.mu, env.wind)
                    } else {
                        (env.water.rho, env.water.mu, env.current)
                    };
                    rho_arr[lane] = rho;
                    mu_arr[lane] = mu;
                    flow_arr[lane] = flow;
                    ground_mu_arr[lane] = if has_webs {
                        if env.ground_mu.is_finite() {
                            env.ground_mu.max(0.0)
                        } else {
                            0.0
                        }
                    } else if use_air {
                        env.ground_mu.max(0.0)
                    } else {
                        0.0
                    };
                    g_eff_arr[lane] = if has_gravity { env.gravity_ms2 } else { 0.0 };
                    sea_arr[lane] = env.sea_level_m;
                    gz_arr[lane] = env.ground_z_m;

                    if !has_webs {
                        let fkey = (rho.to_bits(), mu.to_bits());
                        let cm = ms[lane].cache.as_deref_mut().unwrap();
                        if cm.nodes.fluid_key != fkey || any_hydro {
                            Mechanics::refresh_pelagic_fluid_rft_cold(
                                cm,
                                &ms[lane].radii[..n],
                                n,
                                fkey,
                                rho,
                                mu,
                                h,
                            );
                        }
                    }

                    let cl = ms[lane].cache.as_deref().unwrap();
                    let hot = cl.hot_nodes_slice();
                    for i in 0..n {
                        let mi = hot[i].mi;
                        let p = ms[lane].pos[i];
                        bx[lane] += mi * p[0];
                        by[lane] += mi * p[1];
                        bz[lane] += mi * p[2];
                    }
                    inv_mts[lane] = cl.inv_total_mass;
                    rest_fwds[lane] = cl.geom.rest_fwd;
                }

                // Update CPG hinge targets cleanly per lane before reading hinge inputs.
                for lane in 0..$lanes {
                    ms[lane].update_hinges_cpg(n, &scaled_cpgs[lane], turns[lane]);
                }
                if info.has_cg_opt {
                    for lane in 0..$lanes {
                        let cl = ms[lane].cache.as_deref().unwrap();
                        if cl.geom.cosserat_geom.is_some()
                            && any_cosserat_hinge_off_plane(
                                &ms[lane].pos[..n],
                                n,
                                cl.hot_nodes_slice(),
                                cl.inv_total_mass,
                                cl.hot_hinges_slice(),
                                cl.hd_frames_slice(),
                                &cl.last_rot,
                            )
                        {
                            return Err(BatchFail::General);
                        }
                    }
                }

                let rho_v = $pack_fn(rho_arr);
                let flow_vx = $pack_fn([0; $lanes].map(|_| 0.0)); // replaced right below
                let _ = flow_vx;
                let flow_vx = $pack_fn({
                    let mut a = [0.0f64; $lanes];
                    for l in 0..$lanes { a[l] = flow_arr[l][0]; }
                    a
                });
                let flow_vy = $pack_fn({
                    let mut a = [0.0f64; $lanes];
                    for l in 0..$lanes { a[l] = flow_arr[l][1]; }
                    a
                });
                let flow_vz = $pack_fn({
                    let mut a = [0.0f64; $lanes];
                    for l in 0..$lanes { a[l] = flow_arr[l][2]; }
                    a
                });
                let rho_tri_v = if has_webs && !deep_water {
                    rho_v.vadd(rho_v).vadd(rho_v).vmul(one_third)
                } else {
                    rho_v
                };
                let all_mu_zero = ground_mu_arr.iter().all(|&m| m <= 0.0);
                let mu_v = $pack_fn(ground_mu_arr);
                let half_cd_par_pel = $pack_fn({
                    let mut a = [0.0f64; $lanes];
                    for l in 0..$lanes { a[l] = 0.5 * rho_arr[l] * CD_PAR; }
                    a
                });
                let half_cd_perp_pel = $pack_fn({
                    let mut a = [0.0f64; $lanes];
                    for l in 0..$lanes { a[l] = 0.5 * rho_arr[l] * CD_PERP; }
                    a
                });
                let inv_mt_v = $pack_fn(inv_mts);

                let c_refs: [&MechanicsCache; $lanes] = std::array::from_fn(|l| ms[l].cache.as_deref().unwrap());
                let hots: [&[HotNode]; $lanes] = std::array::from_fn(|l| c_refs[l].hot_nodes_slice());
                let colds: [&[ColdNode]; $lanes] = std::array::from_fn(|l| c_refs[l].cold_nodes_slice());
                let hh_slices: [&[HotHinge]; $lanes] = std::array::from_fn(|l| c_refs[l].hot_hinges_slice());
                let hm_slices: [&[HingeMeta]; $lanes] = std::array::from_fn(|l| c_refs[l].hinge_meta_slice());
                let hf_slices: [&[HdFrame]; $lanes] = std::array::from_fn(|l| c_refs[l].hd_frames_slice());
                let br_refs: [&Mat3; $lanes] = std::array::from_fn(|l| &c_refs[l].last_rot);

                let e1_v = [
                    $pack_fn(std::array::from_fn(|l| br_refs[l][0][0])),
                    $pack_fn(std::array::from_fn(|l| br_refs[l][1][0])),
                    $pack_fn(std::array::from_fn(|l| br_refs[l][2][0])),
                ];
                let e2_v = [
                    $pack_fn(std::array::from_fn(|l| br_refs[l][0][1])),
                    $pack_fn(std::array::from_fn(|l| br_refs[l][1][1])),
                    $pack_fn(std::array::from_fn(|l| br_refs[l][2][1])),
                ];
                let n0_v = [
                    $pack_fn(std::array::from_fn(|l| br_refs[l][0][2])),
                    $pack_fn(std::array::from_fn(|l| br_refs[l][1][2])),
                    $pack_fn(std::array::from_fn(|l| br_refs[l][2][2])),
                ];

                let mut const_buoy_arr = [0.0f64; $lanes];
                for i in 0..n {
                    w.has_web_node[i] = false;
                    w.px[i] = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][0]));
                    w.py[i] = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][1]));
                    w.pz[i] = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][2]));
                    w.vx[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][0]));
                    w.vy[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][1]));
                    w.vz[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][2]));
                    w.mi[i] = $pack_fn(std::array::from_fn(|l| hots[l][i].mi));

                    let rot_r: [[f64; 3]; $lanes] = std::array::from_fn(|l| {
                        mat3_mul_vec(br_refs[l], colds[l][i].rest_axis)
                    });
                    w.rot_rx[i] = $pack_fn(std::array::from_fn(|l| rot_r[l][0]));
                    w.rot_ry[i] = $pack_fn(std::array::from_fn(|l| rot_r[l][1]));
                    w.rot_rz[i] = $pack_fn(std::array::from_fn(|l| rot_r[l][2]));

                    w.t_len[i] = $pack_fn(std::array::from_fn(|l| {
                        let cn = &colds[l][i];
                        if any_hydro && hots[l][i].is_hydro {
                            let act = scaled_cpgs[l][usize::from(hots[l][i].cpg_slot)].clamp(-1.0, 1.0);
                            cn.rest_len * (1.0 + cn.level_sign * 0.12 * act)
                        } else {
                            cn.rest_len
                        }
                    }));

                    let mut r_arr_i = [0.0f64; $lanes];
                    let mut zf_arr_i = [f64::NEG_INFINITY; $lanes];
                    let mut zc_arr_i = [f64::INFINITY; $lanes];
                    let mut cp_arr_i = [0.0f64; $lanes];
                    let mut cq_arr_i = [0.0f64; $lanes];
                    let mut ca_arr_i = [0.0f64; $lanes];
                    let mut ar_arr_i = [0.0f64; $lanes];
                    let mut ng_arr_i = [0.0f64; $lanes];

                    for l in 0..$lanes {
                        let hn = &hots[l][i];
                        let cn = &colds[l][i];
                        let r_i = if has_webs {
                            ms[l].radii[i]
                        } else if any_hydro && hn.is_hydro {
                            ms[l].radii[i]
                        } else {
                            cn.r0
                        };
                        r_arr_i[l] = r_i;
                        if gz_fin {
                            let zf = gz_arr[l] + r_i;
                            if zf.is_finite() {
                                zf_arr_i[l] = zf;
                            }
                        }
                        if !has_webs && !use_air && envs[l].sea_level_m.is_finite() {
                            zc_arr_i[l] = envs[l].sea_level_m - r_i;
                        }
                        let (cp, cperp, cyl, area) = if has_webs {
                            let (c_p, cy, ar) = if hn.is_hydro {
                                hydro_rft(cn, r_i, rho_arr[l], mu_arr[l])
                            } else {
                                (
                                    mu_arr[l] * cn.c_par_per_mu,
                                    if rho_arr[l] > 0.0 {
                                        rho_arr[l] * cn.cyl_added_per_rho
                                    } else {
                                        0.0
                                    },
                                    cn.area,
                                )
                            };
                            (c_p, 2.0 * c_p, cy, ar)
                        } else {
                            (cn.c_par, cn.c_perp, cn.cyl_added, cn.area)
                        };
                        cp_arr_i[l] = cp;
                        cq_arr_i[l] = cperp;
                        ca_arr_i[l] = cyl;
                        ar_arr_i[l] = area;
                        if has_gravity {
                            let f_b = if has_webs {
                                buoyancy(rho_arr[l], cn.vol_m3, 1.0, g_eff_arr[l])
                            } else {
                                rho_arr[l] * cn.vol_m3 * g_eff_arr[l]
                            };
                            const_buoy_arr[l] += f_b;
                            ng_arr_i[l] = f_b - hn.mi * g_eff_arr[l];
                        }
                    }

                    w.r_v[i] = $pack_fn(r_arr_i);
                    w.z_floor[i] = $pack_fn(zf_arr_i);
                    w.z_ceil[i] = $pack_fn(zc_arr_i);
                    let c_par_i = $pack_fn(cp_arr_i);
                    let c_perp_i = $pack_fn(cq_arr_i);
                    let cyl_i = $pack_fn(ca_arr_i);
                    let area_i = $pack_fn(ar_arr_i);
                    w.c_par[i] = c_par_i;
                    w.c_perp[i] = c_perp_i;
                    let m_par_i = w.mi[i];
                    let m_perp_i = w.mi[i].vadd(cyl_i);
                    w.m_par[i] = m_par_i;
                    w.m_perp[i] = m_perp_i;
                    w.net_g[i] = $pack_fn(ng_arr_i);

                    if has_webs {
                        let alpha = m_perp_i.vadd(hv.vmul(c_perp_i));
                        let beta = m_par_i.vadd(hv.vmul(c_par_i));
                        w.alpha_node[i] = alpha;
                        w.diff_node[i] = beta.vsub(alpha);
                        let inv_b_w = one.vdiv(m_par_i.vadd(hv.vmul(c_par_i)).vmax(tol18));
                        let inv_a_w = one.vdiv(m_perp_i.vadd(hv.vmul(c_perp_i)).vmax(tol18));
                        w.inv_a[i] = inv_a_w;
                        w.d_inv[i] = inv_b_w.vsub(inv_a_w);
                        w.m_par_ib[i] = m_par_i.vmul(inv_b_w);
                        w.m_perp_ia[i] = m_perp_i.vmul(inv_a_w);
                        w.half_q_par[i] = <$vec_ty>::splat(0.5 * CD_PAR).vmul(rho_v).vmul(area_i);
                        w.half_q_perp[i] = <$vec_ty>::splat(0.5 * CD_PERP).vmul(rho_v).vmul(area_i);
                        w.half_rho_area[i] = <$vec_ty>::splat(0.5).vmul(rho_v).vmul(area_i);
                    } else {
                        let inv_b_w = one.vdiv(m_par_i.vadd(hv.vmul(c_par_i)).vmax(tol18));
                        let inv_a_w = one.vdiv(m_perp_i.vadd(hv.vmul(c_perp_i)).vmax(tol18));
                        w.inv_a[i] = inv_a_w;
                        w.d_inv[i] = inv_b_w.vsub(inv_a_w);
                        w.m_par_ib[i] = m_par_i.vmul(inv_b_w);
                        w.m_perp_ia[i] = m_perp_i.vmul(inv_a_w);
                        w.half_q_par[i] = half_cd_par_pel.vmul(area_i);
                        w.half_q_perp[i] = half_cd_perp_pel.vmul(area_i);
                    }
                }

                // Hoisted struts + targets.
                let struts0 = c_refs[0].struts_slice();
                let mut tlen_lanes = [[0.0f64; INLINE_NODES]; $lanes];
                for i in 0..n {
                    let a = w.t_len[i].to_array();
                    for l in 0..$lanes {
                        tlen_lanes[l][i] = a[l];
                    }
                }
                for s_idx in 0..n_struts {
                    w.s_src_u[s_idx] = struts0[s_idx].u;
                    w.s_src_v[s_idx] = struts0[s_idx].v;
                    w.s_src_is_jac[s_idx] = has_jacobi_struts && struts0[s_idx].jacobi_w < 0.999;
                    let mut tl_a = [0.0f64; $lanes];
                    let mut sc_a = [0.0f64; $lanes];
                    let mut hi_a = [0.0f64; $lanes];
                    let mut ma_a = [0.0f64; $lanes];
                    let mut wj_a = [1.0f64; $lanes];
                    for l in 0..$lanes {
                        let cs = &c_refs[l].struts_slice()[s_idx];
                        let (tl, comp) = resolve_strut_target(
                            cs,
                            &tlen_lanes[l][..n],
                            hh_slices[l],
                            hm_slices[l],
                            strut_comp,
                            any_hydro,
                        );
                        tl_a[l] = tl;
                        sc_a[l] = comp;
                        if tl.is_finite() && tl > 1e-12 {
                            hi_a[l] = 0.5 / tl;
                            ma_a[l] = 0.25 * tl;
                        }
                        if has_jacobi_struts && cs.jacobi_w < 0.999 {
                            wj_a[l] = cs.jacobi_w;
                        }
                    }
                    w.s_tl[s_idx] = $pack_fn(tl_a);
                    w.s_src_comp[s_idx] = $pack_fn(sc_a);
                    w.s_src_half_inv_l[s_idx] = $pack_fn(hi_a);
                    w.s_src_max_arc[s_idx] = $pack_fn(ma_a);
                    w.s_wj[s_idx] = $pack_fn(wj_a);
                }

                // Hoisted edge geometry constants (jacobi weights, half_inv_l, max_arc_corr).
                for i in 1..n {
                    w.e_src_is_jac[i] = has_hub_edges && hots[0][i].edge_jacobi_w < 0.999;
                    let mut wj_a = [1.0f64; $lanes];
                    let mut hi_a = [0.0f64; $lanes];
                    let mut ma_a = [0.0f64; $lanes];
                    for l in 0..$lanes {
                        if has_hub_edges && hots[l][i].edge_jacobi_w < 0.999 {
                            wj_a[l] = hots[l][i].edge_jacobi_w;
                        }
                        let tl = tlen_lanes[l][i];
                        if tl.is_finite() && tl > 1e-12 {
                            hi_a[l] = 0.5 / tl;
                            ma_a[l] = 0.25 * tl;
                        }
                    }
                    w.e_wj[i] = $pack_fn(wj_a);
                    w.e_src_half_inv_l[i] = $pack_fn(hi_a);
                    w.e_src_max_arc[i] = $pack_fn(ma_a);
                }

                // Hoisted hinge parameters and HD target bases.
                for idx in 0..n_h {
                    let hg0 = &hh_slices[0][idx];
                    let well_sup = hf_slices[0][idx].well_supported();
                    w.h_well_sup[idx] = well_sup;
                    w.h_src_is_jac[idx] = has_jacobi_hinges && hg0.jacobi_w < 0.999;
                    let comp_s = if hg0.is_root_ring {
                        4.0 * hinge_comp
                    } else {
                        hinge_comp
                    };
                    w.h_src_comp[idx] = <$vec_ty>::splat(comp_s);
                    let mut tg_a = [0.0f64; $lanes];
                    let mut wj_a = [1.0f64; $lanes];
                    let mut na_x = [0.0f64; $lanes];
                    let mut na_y = [0.0f64; $lanes];
                    let mut na_z = [0.0f64; $lanes];
                    let mut nr_x = [0.0f64; $lanes];
                    let mut nr_y = [0.0f64; $lanes];
                    let mut nr_z = [0.0f64; $lanes];
                    let mut ds_x = [0.0f64; $lanes];
                    let mut ds_y = [0.0f64; $lanes];
                    let mut ds_z = [0.0f64; $lanes];
                    let mut ti_x = [0.0f64; $lanes];
                    let mut ti_y = [0.0f64; $lanes];
                    let mut ti_z = [0.0f64; $lanes];
                    let mut t2_x = [0.0f64; $lanes];
                    let mut t2_y = [0.0f64; $lanes];
                    let mut t2_z = [0.0f64; $lanes];
                    let need_basis = !hg0.unsigned_3d
                        && ((well_sup) || (use_planar_motor && hf_slices[0][idx].valid));
                    for l in 0..$lanes {
                        let hg = &hh_slices[l][idx];
                        let hm = &hm_slices[l][idx];
                        let hf = &hf_slices[l][idx];
                        tg_a[l] = hg.target;
                        if has_jacobi_hinges && hg.jacobi_w < 0.999 {
                            wj_a[l] = hg.jacobi_w;
                        }
                        na_x[l] = hg.n_active[0];
                        na_y[l] = hg.n_active[1];
                        na_z[l] = hg.n_active[2];
                        nr_x[l] = hm.n_ref[0];
                        nr_y[l] = hm.n_ref[1];
                        nr_z[l] = hm.n_ref[2];
                        if need_basis {
                            let b = compute_hd_target_basis(hf, hg.target);
                            ds_x[l] = b.dstar_loc[0];
                            ds_y[l] = b.dstar_loc[1];
                            ds_z[l] = b.dstar_loc[2];
                            ti_x[l] = b.tin_loc[0];
                            ti_y[l] = b.tin_loc[1];
                            ti_z[l] = b.tin_loc[2];
                            t2_x[l] = b.t2_loc[0];
                            t2_y[l] = b.t2_loc[1];
                            t2_z[l] = b.t2_loc[2];
                        }
                    }
                    w.h_target[idx] = $pack_fn(tg_a);
                    w.h_wj[idx] = $pack_fn(wj_a);
                    w.h_nact[idx] = [$pack_fn(na_x), $pack_fn(na_y), $pack_fn(na_z)];
                    w.h_nref[idx] = [$pack_fn(nr_x), $pack_fn(nr_y), $pack_fn(nr_z)];
                    w.hd_dstar[idx] = [$pack_fn(ds_x), $pack_fn(ds_y), $pack_fn(ds_z)];
                    w.hd_tin[idx] = [$pack_fn(ti_x), $pack_fn(ti_y), $pack_fn(ti_z)];
                    w.hd_t2[idx] = [$pack_fn(t2_x), $pack_fn(t2_y), $pack_fn(t2_z)];
                }

                if has_webs {
                    let webs0 = c_refs[0].webs_slice();
                    for wi in 0..n_webs {
                        w.web_a[wi] = webs0[wi][0];
                        w.web_b[wi] = webs0[wi][1];
                        w.web_c[wi] = webs0[wi][2];
                    }
                }

                let mut last_normal = zero;
                for sub in 0..N_SUB {
                    if !has_webs && (sub == 0 || sub == 2) && !resolve_substep_tangents(n, hots[0], w)
                    {
                        return Err(BatchFail::General);
                    }
                    if has_webs {
                        if !deep_water && sub > 0 {
                            let pz_fin = (0..n)
                                .fold(one.veq(one), |acc, i| acc.vand(w.pz[i].vis_finite()));
                            if pz_fin.movemask() != $all_mask {
                                return Err(BatchFail::General);
                            }
                            for lane in 0..$lanes {
                                let sea = sea_arr[lane];
                                for i in 0..n {
                                    let pz = w.pz[i].to_array()[lane];
                                    let r_i = w.r_v[i].to_array()[lane];
                                    if use_air {
                                        let is_a = (!sea.is_finite() && sea.is_sign_negative())
                                            || (sea.is_finite()
                                                && !node_fully_submerged(pz, r_i, sea)
                                                && (sea - pz) <= -r_i
                                                && sphere_submerged_fraction(pz, r_i, sea) <= 0.0);
                                        if !is_a {
                                            return Err(BatchFail::General);
                                        }
                                    } else {
                                        let is_s = node_fully_submerged(pz, r_i, sea)
                                            && sphere_submerged_fraction(pz, r_i, sea) >= 1.0;
                                        if !is_s {
                                            return Err(BatchFail::General);
                                        }
                                    }
                                }
                            }
                        }

                        if !resolve_substep_tangents(n, hots[0], w) {
                            return Err(BatchFail::General);
                        }

                        for i in 0..n {
                            w.has_web_node[i] = false;
                            let alpha = w.alpha_node[i];
                            let diff = w.diff_node[i];
                            let d0 = diff.vmul(w.tx[i]);
                            let d1 = diff.vmul(w.ty[i]);
                            w.meff[i][0] = alpha.vadd(d0.vmul(w.tx[i]));
                            w.meff[i][1] = d0.vmul(w.ty[i]);
                            w.meff[i][2] = d0.vmul(w.tz[i]);
                            w.meff[i][3] = alpha.vadd(d1.vmul(w.ty[i]));
                            w.meff[i][4] = d1.vmul(w.tz[i]);
                            w.meff[i][5] = alpha.vadd(diff.vmul(w.tz[i]).vmul(w.tz[i]));
                        }

                        for base in (0..n_webs).step_by(8) {
                            let k = (n_webs - base).min(8);
                            let mut a2_in = [one; 8];
                            let mut any_val = false;
                            let mut crs = [[zero; 3]; 8];
                            for j in 0..k {
                                let wi = base + j;
                                let (a, b, c) = (
                                    usize::from(w.web_a[wi]),
                                    usize::from(w.web_b[wi]),
                                    usize::from(w.web_c[wi]),
                                );
                                let ab = [
                                    w.px[b].vsub(w.px[a]),
                                    w.py[b].vsub(w.py[a]),
                                    w.pz[b].vsub(w.pz[a]),
                                ];
                                let ac = [
                                    w.px[c].vsub(w.px[a]),
                                    w.py[c].vsub(w.py[a]),
                                    w.pz[c].vsub(w.pz[a]),
                                ];
                                let cr = cross3_v(ab, ac);
                                let area2_sq = dot3_v(cr, cr);
                                let mask = area2_sq.vgt(tol32).movemask();
                                if mask != 0 && mask != $all_mask {
                                    return Err(BatchFail::General);
                                }
                                let active = mask == $all_mask;
                                w.web_active[wi] = active;
                                crs[j] = cr;
                                if active {
                                    any_val = true;
                                    a2_in[j] = area2_sq.vsqrt();
                                }
                            }
                            let mut a2_inv = [one; 8];
                            if any_val {
                                montgomery_inv_slice(&a2_in[..k], &mut a2_inv[..k]);
                            }
                            for j in 0..k {
                                let wi = base + j;
                                if !w.web_active[wi] {
                                    continue;
                                }
                                let (a, b, c) = (
                                    usize::from(w.web_a[wi]),
                                    usize::from(w.web_b[wi]),
                                    usize::from(w.web_c[wi]),
                                );
                                let inv_a2 = a2_inv[j];
                                let area = <$vec_ty>::splat(0.5).vmul(a2_in[j]);
                                let cr = crs[j];
                                let nx = cr[0].vmul(inv_a2);
                                let ny = cr[1].vmul(inv_a2);
                                let nz = cr[2].vmul(inv_a2);
                                w.web_area[wi] = area;
                                w.web_nx[wi] = nx;
                                w.web_ny[wi] = ny;
                                w.web_nz[wi] = nz;
                                let rho_pos = rho_tri_v.vgt(zero).movemask();
                                if rho_pos != 0 && rho_pos != $all_mask {
                                    return Err(BatchFail::General);
                                }
                                if rho_pos == $all_mask {
                                    let added_scale = one_third
                                        .vmul(rho_tri_v)
                                        .vmul(area)
                                        .vmul(area.vsqrt());
                                    let s0 = added_scale.vmul(nx);
                                    let s1 = added_scale.vmul(ny);
                                    let d00 = s0.vmul(nx);
                                    let d01 = s0.vmul(ny);
                                    let d02 = s0.vmul(nz);
                                    let d11 = s1.vmul(ny);
                                    let d12 = s1.vmul(nz);
                                    let d22 = added_scale.vmul(nz).vmul(nz);
                                    for &idx in &[a, b, c] {
                                        w.meff[idx][0] = w.meff[idx][0].vadd(d00);
                                        w.meff[idx][1] = w.meff[idx][1].vadd(d01);
                                        w.meff[idx][2] = w.meff[idx][2].vadd(d02);
                                        w.meff[idx][3] = w.meff[idx][3].vadd(d11);
                                        w.meff[idx][4] = w.meff[idx][4].vadd(d12);
                                        w.meff[idx][5] = w.meff[idx][5].vadd(d22);
                                        w.has_web_node[idx] = true;
                                    }
                                }
                            }
                        }

                        for i in 0..n {
                            w.ext_fx[i] = zero;
                            w.ext_fy[i] = zero;
                            w.ext_fz[i] = zero;
                        }
                        let half = <$vec_ty>::splat(0.5);
                        let half_invh = half.vmul(inv_hv);
                        let k18 = <$vec_ty>::splat(1.8);
                        let k008 = <$vec_ty>::splat(0.08);
                        let kn32 = <$vec_ty>::splat(-3.2);
                        for base in (0..n_webs).step_by(8) {
                            let k = (n_webs - base).min(8);
                            let mut sp_in = [one; 8];
                            let mut sp2s = [zero; 8];
                            let mut vrx = [zero; 8];
                            let mut vry = [zero; 8];
                            let mut vrz = [zero; 8];
                            let mut active_arr = [zero; 8];
                            let mut any_act = false;
                            for j in 0..k {
                                let wi = base + j;
                                if !w.web_active[wi] {
                                    continue;
                                }
                                let (a, b, c) = (
                                    usize::from(w.web_a[wi]),
                                    usize::from(w.web_b[wi]),
                                    usize::from(w.web_c[wi]),
                                );
                                let rx = w.vx[a]
                                    .vadd(w.vx[b])
                                    .vadd(w.vx[c])
                                    .vsub(flow_vx)
                                    .vsub(flow_vx)
                                    .vsub(flow_vx)
                                    .vmul(one_third);
                                let ry = w.vy[a]
                                    .vadd(w.vy[b])
                                    .vadd(w.vy[c])
                                    .vsub(flow_vy)
                                    .vsub(flow_vy)
                                    .vsub(flow_vy)
                                    .vmul(one_third);
                                let rz = w.vz[a]
                                    .vadd(w.vz[b])
                                    .vadd(w.vz[c])
                                    .vsub(flow_vz)
                                    .vsub(flow_vz)
                                    .vsub(flow_vz)
                                    .vmul(one_third);
                                let sp2 = dot3_v([rx, ry, rz], [rx, ry, rz]);
                                let act_v = rho_tri_v.vgt(zero).vand(sp2.vgt(tol18));
                                active_arr[j] = act_v;
                                vrx[j] = rx;
                                vry[j] = ry;
                                vrz[j] = rz;
                                sp2s[j] = sp2;
                                if act_v.movemask() != 0 {
                                    any_act = true;
                                    let safe_sp2 = <$vec_ty>::vselect(act_v, sp2, one);
                                    sp_in[j] = <$vec_ty>::vselect(act_v, safe_sp2.vsqrt(), one);
                                }
                            }
                            let mut sp_inv = [one; 8];
                            if any_act {
                                montgomery_inv_slice(&sp_in[..k], &mut sp_inv[..k]);
                            }
                            for j in 0..k {
                                let wi = base + j;
                                let act_v = active_arr[j];
                                if !w.web_active[wi] || act_v.movemask() == 0 {
                                    continue;
                                }
                                let (a, b, c) = (
                                    usize::from(w.web_a[wi]),
                                    usize::from(w.web_b[wi]),
                                    usize::from(w.web_c[wi]),
                                );
                                let speed2 = sp2s[j];
                                let speed = sp_in[j];
                                let inv_sp = sp_inv[j];
                                let vhx = vrx[j].vmul(inv_sp);
                                let vhy = vry[j].vmul(inv_sp);
                                let vhz = vrz[j].vmul(inv_sp);
                                let nx = w.web_nx[wi];
                                let ny = w.web_ny[wi];
                                let nz = w.web_nz[wi];
                                let sin_a = clamp_pm1(dot3_v([vhx, vhy, vhz], [nx, ny, nz]));
                                let k_v = k18.vmul(sin_a).vmul(sin_a).vsub(k008);
                                let k_n = kn32.vmul(sin_a);
                                let q_dyn = half.vmul(rho_tri_v).vmul(speed2).vmul(w.web_area[wi]);
                                let fx = q_dyn.vmul(k_v.vmul(vhx).vadd(k_n.vmul(nx)));
                                let fy = q_dyn.vmul(k_v.vmul(vhy).vadd(k_n.vmul(ny)));
                                let fz = q_dyn.vmul(k_v.vmul(vhz).vadd(k_n.vmul(nz)));
                                let f_mag_cap = w.mi[a]
                                    .vadd(w.mi[b])
                                    .vadd(w.mi[c])
                                    .vmul(speed)
                                    .vmul(half_invh);
                                let f_norm2 = dot3_v([fx, fy, fz], [fx, fy, fz]);
                                let need_cap = f_norm2
                                    .vgt(f_mag_cap.vmul(f_mag_cap))
                                    .vand(f_norm2.vgt(tol24));
                                let safe_fn2 = <$vec_ty>::vselect(need_cap, f_norm2, one);
                                let scale = <$vec_ty>::vselect(
                                    need_cap,
                                    f_mag_cap.vdiv(safe_fn2.vsqrt()),
                                    one,
                                );
                                let s3 = scale.vmul(one_third);
                                let add_x = <$vec_ty>::vselect(act_v, fx.vmul(s3), zero);
                                let add_y = <$vec_ty>::vselect(act_v, fy.vmul(s3), zero);
                                let add_z = <$vec_ty>::vselect(act_v, fz.vmul(s3), zero);
                                for &idx in &[a, b, c] {
                                    w.ext_fx[idx] = w.ext_fx[idx].vadd(add_x);
                                    w.ext_fy[idx] = w.ext_fy[idx].vadd(add_y);
                                    w.ext_fz[idx] = w.ext_fz[idx].vadd(add_z);
                                }
                            }
                        }
                    }

                    let mut near_floor_mask = 0i32;
                    let tol1e6 = <$vec_ty>::splat(1e-6);
                    for i in 0..n {
                        w.old_px[i] = w.px[i];
                        w.old_py[i] = w.py[i];
                        w.old_pz[i] = w.pz[i];
                        if gz_fin {
                            let zf = w.z_floor[i];
                            let m = zf
                                .vis_finite()
                                .vand(w.old_pz[i].vle(zf.vadd(tol1e6)))
                                .movemask();
                            near_floor_mask |= m;
                        }
                    }
                    if near_floor_mask != 0 && near_floor_mask != $all_mask {
                        return Err(BatchFail::General);
                    }

                    // Drag + gravity prediction.
                    if has_webs {
                        let mut c00 = [zero; INLINE_NODES];
                        let mut c01 = [zero; INLINE_NODES];
                        let mut c02 = [zero; INLINE_NODES];
                        let mut c11 = [zero; INLINE_NODES];
                        let mut c12 = [zero; INLINE_NODES];
                        let mut c22 = [zero; INLINE_NODES];
                        let mut r_cx = [zero; INLINE_NODES];
                        let mut r_cy = [zero; INLINE_NODES];
                        let mut r_cz = [zero; INLINE_NODES];
                        let mut safe_dets = [one; INLINE_NODES];
                        let mut any_cov = false;
                        for j in 0..n {
                            if !w.has_web_node[j] {
                                continue;
                            }
                            any_cov = true;
                            let tx = w.tx[j];
                            let ty = w.ty[j];
                            let tz = w.tz[j];
                            let mut fz_tot = w.ext_fz[j];
                            if has_gravity {
                                fz_tot = fz_tot.vadd(w.net_g[j]);
                            }
                            let hfx = w.ext_fx[j].vmul(hv);
                            let hfy = w.ext_fy[j].vmul(hv);
                            let hfz = fz_tot.vmul(hv);
                            let rx = w.vx[j].vsub(flow_vx);
                            let ry = w.vy[j].vsub(flow_vy);
                            let rz = w.vz[j].vsub(flow_vz);
                            let vps = dot3_v([rx, ry, rz], [tx, ty, tz]);
                            let vpx = vps.vmul(tx);
                            let vpy = vps.vmul(ty);
                            let vpz = vps.vmul(tz);
                            let ppx = rx.vsub(vpx);
                            let ppy = ry.vsub(vpy);
                            let ppz = rz.vsub(vpz);
                            let m = &w.meff[j];
                            let me_x = m[0].vmul(rx).vadd(m[1].vmul(ry)).vadd(m[2].vmul(rz));
                            let me_y = m[1].vmul(rx).vadd(m[3].vmul(ry)).vadd(m[4].vmul(rz));
                            let me_z = m[2].vmul(rx).vadd(m[4].vmul(ry)).vadd(m[5].vmul(rz));
                            let hcp = hv.vmul(w.c_par[j]);
                            let hcq = hv.vmul(w.c_perp[j]);
                            r_cx[j] = me_x.vsub(hcp.vmul(vpx).vadd(hcq.vmul(ppx))).vadd(hfx);
                            r_cy[j] = me_y.vsub(hcp.vmul(vpy).vadd(hcq.vmul(ppy))).vadd(hfy);
                            r_cz[j] = me_z.vsub(hcp.vmul(vpz).vadd(hcq.vmul(ppz))).vadd(hfz);

                            let sp_par = vps.vabs();
                            let vp2 = dot3_v([ppx, ppy, ppz], [ppx, ppy, ppz]);
                            let safe_vp2 = <$vec_ty>::vselect(vp2.vgt(zero), vp2, one);
                            let sp_perp = <$vec_ty>::vselect(vp2.vgt(zero), safe_vp2.vsqrt(), zero);
                            let hra = w.half_rho_area[j];
                            let hq_par = hv.vmul(hra.vmul(<$vec_ty>::splat(CD_PAR)).vmul(sp_par));
                            let hq_perp = hv.vmul(hra.vmul(<$vec_ty>::splat(CD_PERP)).vmul(sp_perp));
                            let md_diff = hq_par.vsub(hq_perp);
                            let ms0 = md_diff.vmul(tx);
                            let ms1 = md_diff.vmul(ty);
                            let d00 = m[0].vadd(hq_perp).vadd(ms0.vmul(tx));
                            let d01 = m[1].vadd(ms0.vmul(ty));
                            let d02 = m[2].vadd(ms0.vmul(tz));
                            let d11 = m[3].vadd(hq_perp).vadd(ms1.vmul(ty));
                            let d12 = m[4].vadd(ms1.vmul(tz));
                            let d22 = m[5].vadd(hq_perp).vadd(md_diff.vmul(tz).vmul(tz));
                            let x00 = d11.vmul(d22).vsub(d12.vmul(d12));
                            let x01 = d02.vmul(d12).vsub(d01.vmul(d22));
                            let x02 = d01.vmul(d12).vsub(d11.vmul(d02));
                            let det = d00.vmul(x00).vadd(d01.vmul(x01)).vadd(d02.vmul(x02));
                            if det.vgt(tol30).vand(det.vis_finite()).movemask() != $all_mask {
                                return Err(BatchFail::General);
                            }
                            safe_dets[j] = det;
                            c00[j] = x00;
                            c01[j] = x01;
                            c02[j] = x02;
                            c11[j] = d00.vmul(d22).vsub(d02.vmul(d02));
                            c12[j] = d01.vmul(d02).vsub(d00.vmul(d12));
                            c22[j] = d00.vmul(d11).vsub(d01.vmul(d01));
                        }
                        let mut invs = [one; INLINE_NODES];
                        if any_cov {
                            montgomery_inv_slice(&safe_dets[..n], &mut invs[..n]);
                        }
                        for j in 0..n {
                            if w.has_web_node[j] {
                                let inv = invs[j];
                                let w00 = c00[j].vmul(inv);
                                let w01 = c01[j].vmul(inv);
                                let w02 = c02[j].vmul(inv);
                                let w11 = c11[j].vmul(inv);
                                let w12 = c12[j].vmul(inv);
                                let w22 = c22[j].vmul(inv);
                                w.weff_mat[j] = [w00, w01, w02, w11, w12, w22];
                                let r0 = r_cx[j];
                                let r1 = r_cy[j];
                                let r2 = r_cz[j];
                                let vnx = w00.vmul(r0).vadd(w01.vmul(r1)).vadd(w02.vmul(r2));
                                let vny = w01.vmul(r0).vadd(w11.vmul(r1)).vadd(w12.vmul(r2));
                                let vnz = w02.vmul(r0).vadd(w12.vmul(r1)).vadd(w22.vmul(r2));
                                w.dpf_x[j] = hv.vmul(flow_vx.vadd(vnx));
                                w.dpf_y[j] = hv.vmul(flow_vy.vadd(vny));
                                w.dpf_z[j] = hv.vmul(flow_vz.vadd(vnz));
                            } else {
                                let tx = w.tx[j];
                                let ty = w.ty[j];
                                let tz = w.tz[j];
                                let rx = w.vx[j].vsub(flow_vx);
                                let ry = w.vy[j].vsub(flow_vy);
                                let rz = w.vz[j].vsub(flow_vz);
                                let vps = dot3_v([rx, ry, rz], [tx, ty, tz]);
                                let vpx = vps.vmul(tx);
                                let vpy = vps.vmul(ty);
                                let vpz = vps.vmul(tz);
                                let ppx = rx.vsub(vpx);
                                let ppy = ry.vsub(vpy);
                                let ppz = rz.vsub(vpz);
                                let sp_par = vps.vabs();
                                let vp2 = dot3_v([ppx, ppy, ppz], [ppx, ppy, ppz]);
                                let vp_pos = vp2.vgt(zero);
                                let safe_vp2 = <$vec_ty>::vselect(vp_pos, vp2, one);
                                let sp_perp = <$vec_ty>::vselect(vp_pos, safe_vp2.vsqrt(), zero);
                                let cq_par = w.half_q_par[j].vmul(sp_par);
                                let cq_perp = w.half_q_perp[j].vmul(sp_perp);
                                let q_par = w.m_par[j].vdiv(w.m_par[j].vadd(hv.vmul(cq_par)).vmax(tol18));
                                let q_perp = w.m_perp[j].vdiv(w.m_perp[j].vadd(hv.vmul(cq_perp)).vmax(tol18));
                                let s_par = w.m_par_ib[j].vmul(q_par);
                                let s_perp = w.m_perp_ia[j].vmul(q_perp);
                                let mut fz_tot = w.ext_fz[j];
                                if has_gravity {
                                    fz_tot = fz_tot.vadd(w.net_g[j]);
                                }
                                let wf = weff_apply(w, j, [w.ext_fx[j], w.ext_fy[j], fz_tot]);
                                w.dpf_x[j] = hv
                                    .vmul(flow_vx.vadd(s_par.vmul(vpx)).vadd(s_perp.vmul(ppx)))
                                    .vadd(h2v.vmul(wf[0]));
                                w.dpf_y[j] = hv
                                    .vmul(flow_vy.vadd(s_par.vmul(vpy)).vadd(s_perp.vmul(ppy)))
                                    .vadd(h2v.vmul(wf[1]));
                                w.dpf_z[j] = hv
                                    .vmul(flow_vz.vadd(s_par.vmul(vpz)).vadd(s_perp.vmul(ppz)))
                                    .vadd(h2v.vmul(wf[2]));
                            }
                        }
                    } else {
                        for j in 0..n {
                            let tx = w.tx[j];
                            let ty = w.ty[j];
                            let tz = w.tz[j];
                            let rx = w.vx[j].vsub(flow_vx);
                            let ry = w.vy[j].vsub(flow_vy);
                            let rz = w.vz[j].vsub(flow_vz);
                            let vps = dot3_v([rx, ry, rz], [tx, ty, tz]);
                            let vpx = vps.vmul(tx);
                            let vpy = vps.vmul(ty);
                            let vpz = vps.vmul(tz);
                            let ppx = rx.vsub(vpx);
                            let ppy = ry.vsub(vpy);
                            let ppz = rz.vsub(vpz);
                            let sp_par = vps.vabs();
                            let vp2 = dot3_v([ppx, ppy, ppz], [ppx, ppy, ppz]);
                            let vp_pos = vp2.vgt(zero);
                            let safe_vp2 = <$vec_ty>::vselect(vp_pos, vp2, one);
                            let sp_perp = <$vec_ty>::vselect(vp_pos, safe_vp2.vsqrt(), zero);
                            let cq_par = w.half_q_par[j].vmul(sp_par);
                            let cq_perp = w.half_q_perp[j].vmul(sp_perp);
                            let q_par = w.m_par[j].vdiv(w.m_par[j].vadd(hv.vmul(cq_par)).vmax(tol18));
                            let q_perp = w.m_perp[j].vdiv(w.m_perp[j].vadd(hv.vmul(cq_perp)).vmax(tol18));
                            let s_par = w.m_par_ib[j].vmul(q_par);
                            let s_perp = w.m_perp_ia[j].vmul(q_perp);
                            if has_gravity {
                                let wf = weff_apply(w, j, [zero, zero, w.net_g[j]]);
                                w.dpf_x[j] = hv
                                    .vmul(flow_vx.vadd(vpx.vmul(s_par)).vadd(ppx.vmul(s_perp)))
                                    .vadd(h2v.vmul(wf[0]));
                                w.dpf_y[j] = hv
                                    .vmul(flow_vy.vadd(vpy.vmul(s_par)).vadd(ppy.vmul(s_perp)))
                                    .vadd(h2v.vmul(wf[1]));
                                w.dpf_z[j] = hv
                                    .vmul(flow_vz.vadd(vpz.vmul(s_par)).vadd(ppz.vmul(s_perp)))
                                    .vadd(h2v.vmul(wf[2]));
                            } else {
                                // Match scalar `h * (...) + h2 * 0.0` (+0.0 canonicalizes -0.0).
                                w.dpf_x[j] = hv
                                    .vmul(flow_vx.vadd(vpx.vmul(s_par)).vadd(ppx.vmul(s_perp)))
                                    .vadd(zero);
                                w.dpf_y[j] = hv
                                    .vmul(flow_vy.vadd(vpy.vmul(s_par)).vadd(ppy.vmul(s_perp)))
                                    .vadd(zero);
                                w.dpf_z[j] = hv
                                    .vmul(flow_vz.vadd(vpz.vmul(s_par)).vadd(ppz.vmul(s_perp)))
                                    .vadd(zero);
                            }
                        }
                    }

                    let mut sub_gnd_mask = near_floor_mask;
                    if sub_gnd_mask == 0 && gz_fin {
                        for i in 0..n {
                            let zf = w.z_floor[i];
                            let m = zf
                                .vis_finite()
                                .vand(w.old_pz[i].vadd(w.dpf_z[i]).vlt(zf))
                                .movemask();
                            sub_gnd_mask |= m;
                        }
                        if sub_gnd_mask != 0 && sub_gnd_mask != $all_mask {
                            return Err(BatchFail::General);
                        }
                    }
                    let sub_grounded = sub_gnd_mask == $all_mask;
                    if sub_grounded && use_planar_motor && info.has_cg_opt {
                        return Err(BatchFail::General);
                    }

                    let plane_n = if !sub_grounded && use_planar_motor {
                        let pn = compute_plane_n_from_old(
                            n, w, inv_mt_v, e1_v, e2_v, n0_v, &hots, &inv_mts, &br_refs,
                        );
                        if info.has_cg_opt {
                            for idx in 0..n_h {
                                let hg0 = &hh_slices[0][idx];
                                if hg0.unsigned_3d || w.h_well_sup[idx] {
                                    continue;
                                }
                                let (a, b, c) = (
                                    usize::from(hg0.a),
                                    usize::from(hg0.b),
                                    usize::from(hg0.c),
                                );
                                let u = [
                                    w.old_px[a].vsub(w.old_px[b]),
                                    w.old_py[a].vsub(w.old_py[b]),
                                    w.old_pz[a].vsub(w.old_pz[b]),
                                ];
                                let v = [
                                    w.old_px[c].vsub(w.old_px[b]),
                                    w.old_py[c].vsub(w.old_py[b]),
                                    w.old_pz[c].vsub(w.old_pz[b]),
                                ];
                                let u2 = dot3_v(u, u);
                                let v2 = dot3_v(v, v);
                                let off_p = is_hinge_in_plane_v(u, v, u2, v2, pn)
                                    .vandnot(u2.vge(tol24).vand(v2.vge(tol24)));
                                if off_p.movemask() != 0 {
                                    return Err(BatchFail::General);
                                }
                            }
                        }
                        let mut ppx = [zero; INLINE_NODES];
                        let mut ppy = [zero; INLINE_NODES];
                        let mut ppz = [zero; INLINE_NODES];
                        for i in 0..n {
                            ppx[i] = w.old_px[i].vadd(w.dpf_x[i]);
                            ppy[i] = w.old_py[i].vadd(w.dpf_y[i]);
                            ppz[i] = w.old_pz[i].vadd(w.dpf_z[i]);
                        }
                        let _ = project_planar_v(
                            n, &mut ppx, &mut ppy, &mut ppz, &w.mi, inv_mt_v, e1_v, e2_v, n0_v,
                            &hots, &inv_mts, &br_refs,
                        );
                        for i in 0..n {
                            w.dpf_x[i] = ppx[i].vsub(w.old_px[i]);
                            w.dpf_y[i] = ppy[i].vsub(w.old_py[i]);
                            w.dpf_z[i] = ppz[i].vsub(w.old_pz[i]);
                        }
                        pn
                    } else {
                        [zero, zero, one]
                    };

                    // Build `Proto 3` contact bounds, edges, hinges, struts at `old_pos`.
                    if sub_grounded {
                        for i in 0..n {
                            let zf = w.z_floor[i];
                            let ok = zf.vis_finite().vand(w.old_pz[i].vis_finite());
                            w.c0_n[i] = <$vec_ty>::vselect(
                                ok,
                                w.old_pz[i].vsub(zf).vmax(zero),
                                inf,
                            );
                        }
                    }

                    let mut n_le = 0usize;
                    for i in 1..n {
                        let p = hots[0][i].parent;
                        if p == 255 {
                            continue;
                        }
                        let pi = usize::from(p);
                        let dx = [
                            w.old_px[i].vsub(w.old_px[pi]),
                            w.old_py[i].vsub(w.old_py[pi]),
                            w.old_pz[i].vsub(w.old_pz[pi]),
                        ];
                        let l2 = dot3_v(dx, dx);
                        let l2_mask = l2.vge(tol30).movemask();
                        if l2_mask == 0 {
                            continue;
                        }
                        if l2_mask != $all_mask {
                            return Err(BatchFail::General);
                        }
                        let l = l2.vsqrt();
                        let inv_l = one.vdiv(l);
                        let g = [dx[0].vmul(inv_l), dx[1].vmul(inv_l), dx[2].vmul(inv_l)];
                        let wv = weff_apply(w, i, g);
                        let wu = weff_apply(w, pi, g);
                        let den = dot3_v(g, wv).vadd(dot3_v(g, wu)).vadd(len_comp_v);
                        let den_mask = den.vgt(tol24).vand(den.vis_finite()).movemask();
                        if den_mask == 0 {
                            continue;
                        }
                        if den_mask != $all_mask {
                            return Err(BatchFail::General);
                        }
                        w.e_u[n_le] = p;
                        w.e_v[n_le] = i as u8;
                        w.e_gx[n_le] = g[0];
                        w.e_gy[n_le] = g[1];
                        w.e_gz[n_le] = g[2];
                        w.e_c0[n_le] = l.vsub(w.t_len[i]);
                        w.e_wux[n_le] = wu[0];
                        w.e_wuy[n_le] = wu[1];
                        w.e_wuz[n_le] = wu[2];
                        w.e_wvx[n_le] = wv[0];
                        w.e_wvy[n_le] = wv[1];
                        w.e_wvz[n_le] = wv[2];
                        w.e_inv_d[n_le] = w.e_wj[i].vdiv(den);
                        w.e_is_jac[n_le] = w.e_src_is_jac[i];
                        w.e_half_inv_l[n_le] = w.e_src_half_inv_l[i];
                        w.e_max_arc[n_le] = w.e_src_max_arc[i];
                        n_le += 1;
                    }

                    let mut n_lh = 0usize;
                    let mut any_jac_h = has_jacobi_hinges;
                    for idx in 0..n_h {
                        let hg0 = &hh_slices[0][idx];
                        let (a, b, c) = (
                            usize::from(hg0.a),
                            usize::from(hg0.b),
                            usize::from(hg0.c),
                        );
                        let comp = w.h_src_comp[idx];
                        let wj = w.h_wj[idx];
                        let is_jac = w.h_src_is_jac[idx];
                        let in_plane = if !sub_grounded
                            && use_planar_motor
                            && !hg0.unsigned_3d
                            && !w.h_well_sup[idx]
                        {
                            let u = [
                                w.old_px[a].vsub(w.old_px[b]),
                                w.old_py[a].vsub(w.old_py[b]),
                                w.old_pz[a].vsub(w.old_pz[b]),
                            ];
                            let v = [
                                w.old_px[c].vsub(w.old_px[b]),
                                w.old_py[c].vsub(w.old_py[b]),
                                w.old_pz[c].vsub(w.old_pz[b]),
                            ];
                            let u2 = dot3_v(u, u);
                            let v2 = dot3_v(v, v);
                            let ip_v = u2
                                .vge(tol24)
                                .vand(v2.vge(tol24))
                                .vand(is_hinge_in_plane_v(u, v, u2, v2, plane_n));
                            let ip_mask = ip_v.movemask();
                            if ip_mask != 0 && ip_mask != $all_mask {
                                return Err(BatchFail::General);
                            }
                            ip_mask == $all_mask
                        } else {
                            false
                        };

                        let mut used_hd = false;
                        if !hg0.unsigned_3d && (!use_planar_motor || !in_plane) {
                            let hf0 = &hf_slices[0][idx];
                            if w.h_well_sup[idx] || hf0.valid {
                                if !eval_hd_pair_and_push(
                                    idx, a, b, c, hf0, comp, wj, is_jac, w, &mut n_lh,
                                ) {
                                    return Err(BatchFail::General);
                                }
                                used_hd = true;
                            }
                        }
                        if !used_hd {
                            let u = [
                                w.old_px[a].vsub(w.old_px[b]),
                                w.old_py[a].vsub(w.old_py[b]),
                                w.old_pz[a].vsub(w.old_pz[b]),
                            ];
                            let v = [
                                w.old_px[c].vsub(w.old_px[b]),
                                w.old_py[c].vsub(w.old_py[b]),
                                w.old_pz[c].vsub(w.old_pz[b]),
                            ];
                            let res = if use_planar_motor && !hg0.unsigned_3d && in_plane {
                                let u2 = dot3_v(u, u);
                                let v2 = dot3_v(v, v);
                                if u2.vge(tol24).vand(v2.vge(tol24)).vand(u2.vmul(v2).vge(<$vec_ty>::splat(1e-48))).movemask() != $all_mask {
                                    None
                                } else {
                                    let flip = dot3_v(w.h_nact[idx], plane_n).vlt(zero);
                                    let n_use = [
                                        <$vec_ty>::vselect(flip, plane_n[0].vneg(), plane_n[0]),
                                        <$vec_ty>::vselect(flip, plane_n[1].vneg(), plane_n[1]),
                                        <$vec_ty>::vselect(flip, plane_n[2].vneg(), plane_n[2]),
                                    ];
                                    eval_projected_plane_hinge_v(
                                        u,
                                        v,
                                        u2,
                                        v2,
                                        n_use,
                                        w.h_target[idx],
                                    )
                                }
                            } else {
                                let tgt = if hg0.unsigned_3d {
                                    w.h_target[idx]
                                } else {
                                    w.h_target[idx].vabs()
                                };
                                eval_unsigned3d_hinge_v(u, v, tgt)
                            };
                            let Some((err0, [ga, gb, gc])) = res else {
                                return Err(BatchFail::General);
                            };
                            let wa = weff_apply(w, a, ga);
                            let wb = weff_apply(w, b, gb);
                            let wc = weff_apply(w, c, gc);
                            let den = dot3_v(ga, wa)
                                .vadd(dot3_v(gb, wb))
                                .vadd(dot3_v(gc, wc))
                                .vadd(comp);
                            let den_mask = den.vgt(tol24).vand(den.vis_finite()).movemask();
                            if den_mask == 0 {
                                continue;
                            }
                            if den_mask != $all_mask {
                                return Err(BatchFail::General);
                            }
                            let mw2 = dot3_v(wa, wa)
                                .vmax(dot3_v(wb, wb))
                                .vmax(dot3_v(wc, wc))
                                .vmax(tol30);
                            let need_cap = err0.vabs().vgt(c020);
                            let lam_cap =
                                <$vec_ty>::vselect(need_cap, max_step.vdiv(mw2.vsqrt()), inf);
                            w.h_mode[n_lh] = 1;
                            w.h_len[n_lh] = 3;
                            w.h_nodes[n_lh] = [a as u8, b as u8, c as u8, 0, 0];
                            w.h_comp[n_lh] = comp;
                            w.h_is_jac[n_lh] = is_jac;
                            w.hr1_c0[n_lh] = err0;
                            w.hr1_inv_d[n_lh] = wj.vdiv(den);
                            w.hr1_lam_cap[n_lh] = lam_cap;
                            w.hr1_gx[n_lh][0] = ga[0];
                            w.hr1_gx[n_lh][1] = gb[0];
                            w.hr1_gx[n_lh][2] = gc[0];
                            w.hr1_gy[n_lh][0] = ga[1];
                            w.hr1_gy[n_lh][1] = gb[1];
                            w.hr1_gy[n_lh][2] = gc[1];
                            w.hr1_gz[n_lh][0] = ga[2];
                            w.hr1_gz[n_lh][1] = gb[2];
                            w.hr1_gz[n_lh][2] = gc[2];
                            w.hr1_wx[n_lh][0] = wa[0];
                            w.hr1_wx[n_lh][1] = wb[0];
                            w.hr1_wx[n_lh][2] = wc[0];
                            w.hr1_wy[n_lh][0] = wa[1];
                            w.hr1_wy[n_lh][1] = wb[1];
                            w.hr1_wy[n_lh][2] = wc[1];
                            w.hr1_wz[n_lh][0] = wa[2];
                            w.hr1_wz[n_lh][1] = wb[2];
                            w.hr1_wz[n_lh][2] = wc[2];
                            n_lh += 1;
                        }
                    }
                    let _ = &mut any_jac_h;

                    let mut n_ls = 0usize;
                    for s_idx in 0..n_struts {
                        let (ui, vi) = (usize::from(w.s_src_u[s_idx]), usize::from(w.s_src_v[s_idx]));
                        let dx = [
                            w.old_px[vi].vsub(w.old_px[ui]),
                            w.old_py[vi].vsub(w.old_py[ui]),
                            w.old_pz[vi].vsub(w.old_pz[ui]),
                        ];
                        let l2 = dot3_v(dx, dx);
                        let l2_mask = l2.vge(tol30).movemask();
                        if l2_mask == 0 {
                            continue;
                        }
                        if l2_mask != $all_mask {
                            return Err(BatchFail::General);
                        }
                        let l = l2.vsqrt();
                        let inv_l = one.vdiv(l);
                        let g = [dx[0].vmul(inv_l), dx[1].vmul(inv_l), dx[2].vmul(inv_l)];
                        let wv = weff_apply(w, vi, g);
                        let wu = weff_apply(w, ui, g);
                        let cs_comp = w.s_src_comp[s_idx];
                        let den = dot3_v(g, wv).vadd(dot3_v(g, wu)).vadd(cs_comp);
                        let den_mask = den.vgt(tol24).vand(den.vis_finite()).movemask();
                        if den_mask == 0 {
                            continue;
                        }
                        if den_mask != $all_mask {
                            return Err(BatchFail::General);
                        }
                        w.s_u[n_ls] = ui as u8;
                        w.s_v[n_ls] = vi as u8;
                        w.s_gx[n_ls] = g[0];
                        w.s_gy[n_ls] = g[1];
                        w.s_gz[n_ls] = g[2];
                        w.s_c0[n_ls] = l.vsub(w.s_tl[s_idx]);
                        w.s_comp[n_ls] = cs_comp;
                        w.s_wux[n_ls] = wu[0];
                        w.s_wuy[n_ls] = wu[1];
                        w.s_wuz[n_ls] = wu[2];
                        w.s_wvx[n_ls] = wv[0];
                        w.s_wvy[n_ls] = wv[1];
                        w.s_wvz[n_ls] = wv[2];
                        w.s_inv_d[n_ls] = w.s_wj[s_idx].vdiv(den);
                        w.s_is_jac[n_ls] = w.s_src_is_jac[s_idx];
                        w.s_half_inv_l[n_ls] = w.s_src_half_inv_l[s_idx];
                        w.s_max_arc[n_ls] = w.s_src_max_arc[s_idx];
                        n_ls += 1;
                    }

                    for i in 0..n {
                        w.dpx[i] = w.dpf_x[i];
                        w.dpy[i] = w.dpf_y[i];
                        w.dpz[i] = w.dpf_z[i];
                        w.lam_n[i] = zero;
                        w.lam_tx[i] = zero;
                        w.lam_ty[i] = zero;
                    }
                    for i in 0..n_le {
                        w.lam_e[i] = zero;
                    }
                    for i in 0..n_lh {
                        w.lam_h1[i] = zero;
                        w.lam_h2[i] = zero;
                    }
                    for i in 0..n_ls {
                        w.lam_s[i] = zero;
                    }

                    for _it in 0..2 {
                        solve_pairs_edges(n_le, len_comp_v, false, false, w);
                        if has_hub_edges {
                            for i in 0..n {
                                w.accx[i] = zero;
                                w.accy[i] = zero;
                                w.accz[i] = zero;
                            }
                            solve_pairs_edges(n_le, len_comp_v, false, true, w);
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                            }
                        }
                        solve_lin_hinges_v(n_lh, false, false, w);
                        if has_jacobi_hinges {
                            for i in 0..n {
                                w.accx[i] = zero;
                                w.accy[i] = zero;
                                w.accz[i] = zero;
                            }
                            solve_lin_hinges_v(n_lh, false, true, w);
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                            }
                        }
                        if n_ls > 0 {
                            solve_pairs_struts(n_ls, false, false, w);
                            if has_jacobi_struts {
                                for i in 0..n {
                                    w.accx[i] = zero;
                                    w.accy[i] = zero;
                                    w.accz[i] = zero;
                                }
                                solve_pairs_struts(n_ls, false, true, w);
                                for i in 0..n {
                                    w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                    w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                    w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                                }
                            }
                        }
                        if sub_grounded {
                            if all_mu_zero {
                                project_contact_mu0_v(n, w);
                            } else {
                                project_contact_mu_pos_scalar(n, false, &ground_mu_arr, w);
                            }
                        }
                        if n_ls > 0 {
                            if has_jacobi_struts {
                                for i in 0..n {
                                    w.accx[i] = zero;
                                    w.accy[i] = zero;
                                    w.accz[i] = zero;
                                }
                                solve_pairs_struts(n_ls, true, true, w);
                                for i in 0..n {
                                    w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                    w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                    w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                                }
                            }
                            solve_pairs_struts(n_ls, true, false, w);
                        }
                        if has_jacobi_hinges {
                            for i in 0..n {
                                w.accx[i] = zero;
                                w.accy[i] = zero;
                                w.accz[i] = zero;
                            }
                            solve_lin_hinges_v(n_lh, true, true, w);
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                            }
                        }
                        solve_lin_hinges_v(n_lh, true, false, w);
                        if has_hub_edges {
                            for i in 0..n {
                                w.accx[i] = zero;
                                w.accy[i] = zero;
                                w.accz[i] = zero;
                            }
                            solve_pairs_edges(n_le, len_comp_v, true, true, w);
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                            }
                        }
                        solve_pairs_edges(n_le, len_comp_v, true, false, w);
                    }

                    if sub_grounded {
                        if all_mu_zero {
                            project_contact_mu0_v(n, w);
                        } else {
                            project_contact_mu_pos_scalar(n, true, &ground_mu_arr, w);
                        }
                    }

                    let mut sub_fn = zero;
                    for i in 0..n {
                        w.px[i] = w.old_px[i].vadd(w.dpx[i]);
                        w.py[i] = w.old_py[i].vadd(w.dpy[i]);
                        w.pz[i] = w.old_pz[i].vadd(w.dpz[i]);
                        if sub_grounded {
                            sub_fn = sub_fn.vadd(w.lam_n[i].vmul(inv_h2v));
                        }
                    }
                    last_normal = sub_fn;

                    // Bail on induced ground contact (retry) or surface breach or fast_trip clamp.
                    let mut fast_mask = 0i32;
                    let max_d2 = <$vec_ty>::splat(0.00015625);
                    for i in 0..n {
                        if w.pz[i].vis_finite().movemask() != $all_mask {
                            return Err(BatchFail::General);
                        }
                        if !sub_grounded && has_bounds && gz_fin {
                            let zf = w.z_floor[i];
                            let induced = zf
                                .vis_finite()
                                .vand(w.pz[i].vis_finite())
                                .vand(w.pz[i].vlt(zf).vor(w.old_pz[i].vis_finite().vand(w.old_pz[i].vlt(zf))));
                            if induced.movemask() != 0 {
                                return Err(BatchFail::General);
                            }
                        }
                        if !has_webs && check_breach {
                            let zc = w.z_ceil[i];
                            let sl_v = $pack_fn(sea_arr);
                            let breach = w.pz[i].vis_finite().vand(
                                w.pz[i]
                                    .vgt(zc)
                                    .vor(w.old_pz[i].vis_finite().vand(w.old_pz[i].vgt(zc)))
                                    .vor(sl_v.vsub(w.pz[i]).vlt(w.r_v[i]))
                                    .vor(w.pz[i].vadd(w.r_v[i]).vgt(sl_v)),
                            );
                            if breach.movemask() != 0 {
                                return Err(BatchFail::Breach);
                            }
                        }
                        let dx = w.px[i].vsub(w.old_px[i]);
                        let dy = w.py[i].vsub(w.old_py[i]);
                        let dz = w.pz[i].vsub(w.old_pz[i]);
                        let d2 = dot3_v([dx, dy, dz], [dx, dy, dz]);
                        fast_mask |= d2.vle(max_d2).movemask() ^ $all_mask;
                        w.vx[i] = dx.vmul(inv_hv);
                        w.vy[i] = dy.vmul(inv_hv);
                        w.vz[i] = dz.vmul(inv_hv);
                    }
                    if fast_mask != 0 {
                        return Err(BatchFail::General);
                    }
                }
                let _ = (mu_v, neg_inf);

                // Extract final positions & velocities into temporary per-lane buffers for `any_hydro` validation.
                let mut pos_out = [[[0.0f64; 3]; INLINE_NODES]; $lanes];
                let mut vel_out = [[[0.0f64; 3]; INLINE_NODES]; $lanes];
                let mut rad_out = [[0.0f64; INLINE_NODES]; $lanes];
                for i in 0..n {
                    let xs = w.px[i].to_array();
                    let ys = w.py[i].to_array();
                    let zs = w.pz[i].to_array();
                    let vxs = w.vx[i].to_array();
                    let vys = w.vy[i].to_array();
                    let vzs = w.vz[i].to_array();
                    for l in 0..$lanes {
                        pos_out[l][i] = [xs[l], ys[l], zs[l]];
                        vel_out[l][i] = [vxs[l], vys[l], vzs[l]];
                        rad_out[l][i] = ms[l].radii[i];
                    }
                }
                if any_hydro {
                    for l in 0..$lanes {
                        Mechanics::update_hydro_radii_cold(
                            c_refs[l],
                            &mut pos_out[l][..n],
                            Some(&mut vel_out[l][..n]),
                            &mut rad_out[l][..n],
                            n,
                            gz_arr[l],
                        );
                        if !has_webs && check_breach {
                            let sea = sea_arr[l];
                            if (0..n).any(|i| {
                                pos_out[l][i][2].is_finite()
                                    && !node_fully_submerged(pos_out[l][i][2], rad_out[l][i], sea)
                            }) {
                                return Err(BatchFail::Breach);
                            }
                        }
                    }
                }

                // All substeps succeeded — commit exact state back & compute post-step kinematics.
                let ln_arr = last_normal.to_array();
                let mut out_res = [([0.0; 3], None, 0.0, 0.0, 0.0); $lanes];
                for l in 0..$lanes {
                    ms[l].pos[..n].copy_from_slice(&pos_out[l][..n]);
                    ms[l].velocity[..n].copy_from_slice(&vel_out[l][..n]);
                    if any_hydro {
                        ms[l].radii[..n].copy_from_slice(&rad_out[l][..n]);
                    }
                    ms[l].last_contact_normal_n = ln_arr[l];
                    ms[l].last_buoyancy_n = if has_gravity { const_buoy_arr[l] } else { 0.0 };
                    let Mechanics {
                        cache,
                        cached_rot,
                        pos,
                        radii,
                        ..
                    } = ms[l];
                    out_res[l] = Mechanics::finish_post_step_scalar(
                        cache.as_deref_mut().unwrap(),
                        cached_rot,
                        pos,
                        radii,
                        n,
                        inv_mts[l],
                        bx[l],
                        by[l],
                        bz[l],
                        rest_fwds[l],
                    );
                }
                Ok(out_res)
            }
        }
    };
}

fn alloc_zeroed_pair_work() -> Box<Proto3Work<F64x2, 2>> {
    let layout = std::alloc::Layout::new::<Proto3Work<F64x2, 2>>();
    debug_assert!(layout.size() > 0);
    // SAFETY: `Proto3Work<F64x2, 2>` consists strictly of zero-valid POD (`F64x2`, primitives,
    // `bool` where `false` == 0, and fixed arrays thereof).
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Proto3Work<F64x2, 2> };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    unsafe { Box::from_raw(ptr) }
}

thread_local! {
    static PROTO3_PAIR_SCRATCH: std::cell::RefCell<Box<Proto3Work<F64x2, 2>>> =
        std::cell::RefCell::new(alloc_zeroed_pair_work());
}

#[cfg(target_arch = "x86_64")]
define_proto3_backend!(
    mod avx2_backend,
    F64x4,
    4,
    15,
    pack_f64x4,
    atan_01_f64x4,
    atan2_f64x4,
    #[target_feature(enable = "avx2")]
);

define_proto3_backend!(
    mod sse2_backend,
    F64x2,
    2,
    3,
    pack_f64x2,
    atan_01_f64x2,
    atan2_f64x2,
);

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_step_pelagic_proto3_quad_avx2(
    m0: &mut Mechanics,
    m1: &mut Mechanics,
    m2: &mut Mechanics,
    m3: &mut Mechanics,
    g0: &Graph,
    g1: &Graph,
    g2: &Graph,
    g3: &Graph,
    cpg0: &[f64; 8],
    scale0: f64,
    turn0: f64,
    env0: &StepEnv,
    cpg1: &[f64; 8],
    scale1: f64,
    turn1: f64,
    env1: &StepEnv,
    cpg2: &[f64; 8],
    scale2: f64,
    turn2: f64,
    env2: &StepEnv,
    cpg3: &[f64; 8],
    scale3: f64,
    turn3: f64,
    env3: &StepEnv,
    scratch: &mut QuadAvx2Scratch,
) -> Result<[([f64; 3], Option<f64>, f64, f64, f64); 4], BatchFail> {
    let mut ms = [m0, m1, m2, m3];
    let gs = [g0, g1, g2, g3];
    let envs = [env0, env1, env2, env3];
    let info = prevalidate_batch(&mut ms, &gs, &envs).ok_or(BatchFail::General)?;
    let cpgs = [cpg0, cpg1, cpg2, cpg3];
    let scales = [scale0, scale1, scale2, scale3];
    let turns = [turn0, turn1, turn2, turn3];
    let res = unsafe {
        avx2_backend::step_batch_inner(
            &info,
            &mut ms,
            &gs,
            &cpgs,
            &scales,
            &turns,
            &envs,
            &mut scratch.proto3,
        )
    };
    if res.is_ok() {
        scratch.hinge_mode_quads[info.hm_bucket] += 1;
    }
    res
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_step_pelagic_proto3_pair_sse2(
    m0: &mut Mechanics,
    m1: &mut Mechanics,
    g0: &Graph,
    g1: &Graph,
    cpg0: &[f64; 8],
    scale0: f64,
    turn0: f64,
    env0: &StepEnv,
    cpg1: &[f64; 8],
    scale1: f64,
    turn1: f64,
    env1: &StepEnv,
) -> Option<(
    ([f64; 3], Option<f64>, f64, f64, f64),
    ([f64; 3], Option<f64>, f64, f64, f64),
)> {
    let mut ms = [m0, m1];
    let gs = [g0, g1];
    let envs = [env0, env1];
    let info = prevalidate_batch(&mut ms, &gs, &envs)?;
    let cpgs = [cpg0, cpg1];
    let scales = [scale0, scale1];
    let turns = [turn0, turn1];
    let [r0, r1] = PROTO3_PAIR_SCRATCH.with(|cell| {
        let mut work = cell.borrow_mut();
        sse2_backend::step_batch_inner(&info, &mut ms, &gs, &cpgs, &scales, &turns, &envs, &mut work)
            .ok()
    })?;
    Some((r0, r1))
}
