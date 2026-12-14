//! Runtime-dispatched 4-wide AVX2 (`F64x4`, strictly NO FMA) and 2-wide SSE2 (`F64x2`)
//! `Proto 3` XPBD pelagic & webbed/aerial solvers preserving 0-ULP IEEE-754 parity with scalar
//! `step_3d_pelagic_impl` (`!HAS_WEBS`) and `step_3d_general_impl` (`HAS_WEBS`), including
//! 0-ULP AVX2 `atan`/`atan2` hinges, consistent Lie-Trotter + `W_lin` quadratic drag,
//! SHAKE centripetal arc length constraints, 5-node `H-D` hinges, grounded Coulomb contact,
//! and cache-compact AoS constraint rows fitting within Zen 2 32 KiB L1D.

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
    unsafe { crate::simd4_math::atan_x4_exact(t) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn atan2_f64x4(y: F64x4, x: F64x4) -> F64x4 {
    unsafe { crate::simd4_math::atan2_x4_exact(y, x) }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Proto3Edge<V: Copy> {
    gx: V,
    gy: V,
    gz: V,
    c0: V,
    wux: V,
    wuy: V,
    wuz: V,
    wvx: V,
    wvy: V,
    wvz: V,
    inv_d: V,
    half_inv_l: V,
    max_arc: V,
    lam: V,
    u: u8,
    v: u8,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Proto3Strut<V: Copy> {
    gx: V,
    gy: V,
    gz: V,
    c0: V,
    comp: V,
    wux: V,
    wuy: V,
    wuz: V,
    wvx: V,
    wvy: V,
    wvz: V,
    inv_d: V,
    half_inv_l: V,
    max_arc: V,
    lam: V,
    u: u8,
    v: u8,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Proto3HingeRow3<V: Copy> {
    c0: V,
    inv_d: V,
    comp: V,
    lam_cap: V,
    lam: V,
    gx: [V; 3],
    gy: [V; 3],
    gz: [V; 3],
    wx: [V; 3],
    wy: [V; 3],
    wz: [V; 3],
    nodes: [u8; 3],
    has_cap: bool,
    all_active: bool,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Proto3HingeRow5<V: Copy> {
    c0: V,
    inv_d: V,
    comp: V,
    lam_cap: V,
    lam: V,
    gw: [[V; 6]; 5],
    nodes: [u8; 5],
    len: u8,
    has_cap: bool,
    all_active: bool,
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub(super) struct Proto3HdPlanarTail<V: Copy, const LANES: usize> {
    h_rows5: [Proto3HingeRow5<V>; 2 * MAX_PAIR_HINGES],
    h_nact: [[V; 3]; MAX_PAIR_HINGES],
    hd_dstar: [[V; 3]; MAX_PAIR_HINGES],
    hd_tin: [[V; 3]; MAX_PAIR_HINGES],
    hd_t2: [[V; 3]; MAX_PAIR_HINGES],
}

fn alloc_zeroed_hd_tail<V: Copy, const LANES: usize>() -> Box<Proto3HdPlanarTail<V, LANES>> {
    let layout = std::alloc::Layout::new::<Proto3HdPlanarTail<V, LANES>>();
    debug_assert!(layout.size() > 0);
    // SAFETY: `Proto3HdPlanarTail` consists strictly of zero-valid POD (`V`, primitives, fixed arrays).
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Proto3HdPlanarTail<V, LANES> };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    unsafe { Box::from_raw(ptr) }
}

#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(super) struct Proto3Work<V: Copy, const LANES: usize> {
    // 1. Hot 16-pass inner sweep block (first in cache; < 16 KiB active on Zen 2 L1D).
    dpx: [V; INLINE_NODES],
    dpy: [V; INLINE_NODES],
    dpz: [V; INLINE_NODES],
    accx: [V; INLINE_NODES],
    accy: [V; INLINE_NODES],
    accz: [V; INLINE_NODES],
    gs_edges: [Proto3Edge<V>; INLINE_NODES],
    jac_edges: [Proto3Edge<V>; INLINE_NODES],
    h_rows3: [Proto3HingeRow3<V>; MAX_PAIR_HINGES],
    gs_h_ops: [u8; 2 * MAX_PAIR_HINGES],
    jac_h_pair: [[u8; 2]; MAX_PAIR_HINGES],

    // 2. Active per-substep node/setup arrays.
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
    dpf_x: [V; INLINE_NODES],
    dpf_y: [V; INLINE_NODES],
    dpf_z: [V; INLINE_NODES],
    inv_a: [V; INLINE_NODES],
    d_inv: [V; INLINE_NODES],
    mi: [V; INLINE_NODES],
    m_par: [V; INLINE_NODES],
    m_perp: [V; INLINE_NODES],
    h_c_par: [V; INLINE_NODES],
    h_c_perp: [V; INLINE_NODES],
    half_q_par: [V; INLINE_NODES],
    half_q_perp: [V; INLINE_NODES],
    m_par_ib: [V; INLINE_NODES],
    m_perp_ia: [V; INLINE_NODES],
    net_g: [V; INLINE_NODES],
    r_v: [V; INLINE_NODES],
    z_floor: [V; INLINE_NODES],
    z_ceil: [V; INLINE_NODES],
    t_len: [V; INLINE_NODES],
    c0_n: [V; INLINE_NODES],
    lam_n: [V; INLINE_NODES],
    lam_tx: [V; INLINE_NODES],
    lam_ty: [V; INLINE_NODES],

    e_wj: [V; INLINE_NODES],
    e_src_half_inv_l: [V; INLINE_NODES],
    e_src_max_arc: [V; INLINE_NODES],
    e_src_is_jac: [bool; INLINE_NODES],
    edge_l: [V; INLINE_NODES],
    edge_inv_l: [V; INLINE_NODES],
    edge_ex: [V; INLINE_NODES],
    edge_ey: [V; INLINE_NODES],
    edge_ez: [V; INLINE_NODES],
    edge_cache_mask: u8,

    h_target: [V; MAX_PAIR_HINGES],
    h_wj: [V; MAX_PAIR_HINGES],
    h_src_comp: [V; MAX_PAIR_HINGES],
    h_src_is_jac: [bool; MAX_PAIR_HINGES],
    h_well_sup: [bool; MAX_PAIR_HINGES],
    h_u_edge: [u8; MAX_PAIR_HINGES],
    h_v_edge: [u8; MAX_PAIR_HINGES],

    // 3. Cold strut tail (untouched when n_struts == 0).
    gs_struts: [Proto3Strut<V>; INLINE_STRUTS],
    jac_struts: [Proto3Strut<V>; INLINE_STRUTS],
    s_tl: [V; INLINE_STRUTS],
    s_src_comp: [V; INLINE_STRUTS],
    s_src_half_inv_l: [V; INLINE_STRUTS],
    s_src_max_arc: [V; INLINE_STRUTS],
    s_wj: [V; INLINE_STRUTS],
    s_src_u: [u8; INLINE_STRUTS],
    s_src_v: [u8; INLINE_STRUTS],
    s_src_is_jac: [bool; INLINE_STRUTS],

    // 4. Cold web tail (untouched when !HAS_WEBS).
    weff_mat: [[V; 6]; INLINE_NODES],
    meff: [[V; 6]; INLINE_NODES],
    alpha_node: [V; INLINE_NODES],
    diff_node: [V; INLINE_NODES],
    hra_cd_par: [V; INLINE_NODES],
    hra_cd_perp: [V; INLINE_NODES],
    ext_fx: [V; INLINE_NODES],
    ext_fy: [V; INLINE_NODES],
    ext_fz: [V; INLINE_NODES],
    has_web_node: [bool; INLINE_NODES],
    web_area: [V; INLINE_WEBS],
    web_nx: [V; INLINE_WEBS],
    web_ny: [V; INLINE_WEBS],
    web_nz: [V; INLINE_WEBS],
    web_a: [u8; INLINE_WEBS],
    web_b: [u8; INLINE_WEBS],
    web_c: [u8; INLINE_WEBS],
    web_active: [bool; INLINE_WEBS],

    // 5. Cold HD / planar tail (lazily allocated; untouched for unsigned_3d hinges).
    pub(super) hd_tail: Option<Box<Proto3HdPlanarTail<V, LANES>>>,
}

impl<V: Copy, const LANES: usize> Proto3Work<V, LANES> {
    #[cold]
    #[inline(never)]
    fn ensure_hd_tail(&mut self) -> &mut Proto3HdPlanarTail<V, LANES> {
        self.hd_tail
            .get_or_insert_with(alloc_zeroed_hd_tail::<V, LANES>)
    }
}

impl<V: Copy + Default, const LANES: usize> Default for Proto3Work<V, LANES> {
    fn default() -> Self {
        Self {
            dpx: [V::default(); INLINE_NODES],
            dpy: [V::default(); INLINE_NODES],
            dpz: [V::default(); INLINE_NODES],
            accx: [V::default(); INLINE_NODES],
            accy: [V::default(); INLINE_NODES],
            accz: [V::default(); INLINE_NODES],
            gs_edges: [Proto3Edge::default(); INLINE_NODES],
            jac_edges: [Proto3Edge::default(); INLINE_NODES],
            h_rows3: [Proto3HingeRow3::default(); MAX_PAIR_HINGES],
            gs_h_ops: [0; 2 * MAX_PAIR_HINGES],
            jac_h_pair: [[0; 2]; MAX_PAIR_HINGES],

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
            dpf_x: [V::default(); INLINE_NODES],
            dpf_y: [V::default(); INLINE_NODES],
            dpf_z: [V::default(); INLINE_NODES],
            inv_a: [V::default(); INLINE_NODES],
            d_inv: [V::default(); INLINE_NODES],
            mi: [V::default(); INLINE_NODES],
            m_par: [V::default(); INLINE_NODES],
            m_perp: [V::default(); INLINE_NODES],
            h_c_par: [V::default(); INLINE_NODES],
            h_c_perp: [V::default(); INLINE_NODES],
            half_q_par: [V::default(); INLINE_NODES],
            half_q_perp: [V::default(); INLINE_NODES],
            m_par_ib: [V::default(); INLINE_NODES],
            m_perp_ia: [V::default(); INLINE_NODES],
            net_g: [V::default(); INLINE_NODES],
            r_v: [V::default(); INLINE_NODES],
            z_floor: [V::default(); INLINE_NODES],
            z_ceil: [V::default(); INLINE_NODES],
            t_len: [V::default(); INLINE_NODES],
            c0_n: [V::default(); INLINE_NODES],
            lam_n: [V::default(); INLINE_NODES],
            lam_tx: [V::default(); INLINE_NODES],
            lam_ty: [V::default(); INLINE_NODES],

            e_wj: [V::default(); INLINE_NODES],
            e_src_half_inv_l: [V::default(); INLINE_NODES],
            e_src_max_arc: [V::default(); INLINE_NODES],
            e_src_is_jac: [false; INLINE_NODES],
            edge_l: [V::default(); INLINE_NODES],
            edge_inv_l: [V::default(); INLINE_NODES],
            edge_ex: [V::default(); INLINE_NODES],
            edge_ey: [V::default(); INLINE_NODES],
            edge_ez: [V::default(); INLINE_NODES],
            edge_cache_mask: 0,

            h_target: [V::default(); MAX_PAIR_HINGES],
            h_wj: [V::default(); MAX_PAIR_HINGES],
            h_src_comp: [V::default(); MAX_PAIR_HINGES],
            h_src_is_jac: [false; MAX_PAIR_HINGES],
            h_well_sup: [false; MAX_PAIR_HINGES],
            h_u_edge: [0; MAX_PAIR_HINGES],
            h_v_edge: [0; MAX_PAIR_HINGES],

            gs_struts: [Proto3Strut::default(); INLINE_STRUTS],
            jac_struts: [Proto3Strut::default(); INLINE_STRUTS],
            s_tl: [V::default(); INLINE_STRUTS],
            s_src_comp: [V::default(); INLINE_STRUTS],
            s_src_half_inv_l: [V::default(); INLINE_STRUTS],
            s_src_max_arc: [V::default(); INLINE_STRUTS],
            s_wj: [V::default(); INLINE_STRUTS],
            s_src_u: [0; INLINE_STRUTS],
            s_src_v: [0; INLINE_STRUTS],
            s_src_is_jac: [false; INLINE_STRUTS],

            weff_mat: [[V::default(); 6]; INLINE_NODES],
            meff: [[V::default(); 6]; INLINE_NODES],
            alpha_node: [V::default(); INLINE_NODES],
            diff_node: [V::default(); INLINE_NODES],
            hra_cd_par: [V::default(); INLINE_NODES],
            hra_cd_perp: [V::default(); INLINE_NODES],
            ext_fx: [V::default(); INLINE_NODES],
            ext_fy: [V::default(); INLINE_NODES],
            ext_fz: [V::default(); INLINE_NODES],
            has_web_node: [false; INLINE_NODES],
            web_area: [V::default(); INLINE_WEBS],
            web_nx: [V::default(); INLINE_WEBS],
            web_ny: [V::default(); INLINE_WEBS],
            web_nz: [V::default(); INLINE_WEBS],
            web_a: [0; INLINE_WEBS],
            web_b: [0; INLINE_WEBS],
            web_c: [0; INLINE_WEBS],
            web_active: [false; INLINE_WEBS],

            hd_tail: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct Proto3BatchSetup<V, const LANES: usize> {
    inv_mts: [f64; LANES],
    rest_fwds: [f64; LANES],
    ground_mu_arr: [f64; LANES],
    sea_arr: [f64; LANES],
    gz_arr: [f64; LANES],
    const_buoy_arr: [f64; LANES],
    flow_vx: V,
    flow_vy: V,
    flow_vz: V,
    sl_v: V,
    rho_tri_v: V,
    inv_mt_v: V,
    bx_v: V,
    by_v: V,
    bz_v: V,
    e1_v: [V; 3],
    e2_v: [V; 3],
    n0_v: [V; 3],
    all_mu_zero: bool,
    rho_tri_pos_mask: i32,
}

impl<V: Copy + Default, const LANES: usize> Default for Proto3BatchSetup<V, LANES> {
    fn default() -> Self {
        Self {
            inv_mts: [0.0; LANES],
            rest_fwds: [0.0; LANES],
            ground_mu_arr: [0.0; LANES],
            sea_arr: [0.0; LANES],
            gz_arr: [0.0; LANES],
            const_buoy_arr: [0.0; LANES],
            flow_vx: V::default(),
            flow_vy: V::default(),
            flow_vz: V::default(),
            sl_v: V::default(),
            rho_tri_v: V::default(),
            inv_mt_v: V::default(),
            bx_v: V::default(),
            by_v: V::default(),
            bz_v: V::default(),
            e1_v: [V::default(); 3],
            e2_v: [V::default(); 3],
            n0_v: [V::default(); 3],
            all_mu_zero: false,
            rho_tri_pos_mask: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
#[repr(C)]
pub(super) struct Proto3Scratch<V: Copy, const LANES: usize> {
    pub(super) work: Proto3Work<V, LANES>,
    pub(super) setup: Proto3BatchSetup<V, LANES>,
}

#[cfg(target_arch = "x86_64")]
pub(super) type Proto3QuadScratch = Proto3Scratch<F64x4, 4>;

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
    sl_fin: bool,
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
    let mut same_geom_lanes = true;
    let mut any_cg = c0.geom.cosserat_geom.is_some();
    for lane in 1..LANES {
        let cl = ms[lane].cache.as_deref()?;
        if std::sync::Arc::ptr_eq(&c0.geom, &cl.geom) {
            if cl.n != c0.n || cl.n_hinges != c0.n_hinges {
                return None;
            }
        } else {
            same_geom_lanes = false;
            if !Mechanics::caches_match_for_batch(c0, cl).1
                || cl.geom.topo_sig_128 != c0.geom.topo_sig_128
                || cl.geom.any_hydro != c0.geom.any_hydro
            {
                return None;
            }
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
                    let top = pz + r_i;
                    let (is_s, is_a) =
                        if sea.is_finite() && r_i > 1e-12 && top.is_finite() && top < sea {
                            (true, false)
                        } else {
                            let is_s = node_fully_submerged(pz, r_i, sea)
                                && sphere_submerged_fraction(pz, r_i, sea) >= 1.0;
                            let is_a = (!sea.is_finite() && sea.is_sign_negative())
                                || (sea.is_finite()
                                    && !node_fully_submerged(pz, r_i, sea)
                                    && (sea - pz) <= -r_i
                                    && sphere_submerged_fraction(pz, r_i, sea) <= 0.0);
                            (is_s, is_a)
                        };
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
        if !same_geom_lanes {
            for lane in 1..LANES {
                let cl = ms[lane].cache.as_deref().unwrap();
                if std::sync::Arc::ptr_eq(&c0.geom, &cl.geom) {
                    continue;
                }
                let hfl = cl.hd_frames_slice();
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
        }
        return Some(PrecheckedBatch {
            n,
            use_air,
            has_webs: true,
            has_gravity,
            any_hydro,
            deep_water: dw_all,
            gz_fin,
            sl_fin,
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
    if !same_geom_lanes {
        for lane in 1..LANES {
            let cl = ms[lane].cache.as_deref().unwrap();
            if std::sync::Arc::ptr_eq(&c0.geom, &cl.geom) {
                continue;
            }
            let hfl = cl.hd_frames_slice();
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
        sl_fin,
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn finish_non_hydro_avx2<const USE_PLANAR: bool>(
    n: usize,
    has_gravity: bool,
    const_buoy_arr: [f64; 4],
    ln_arr: [f64; 4],
    bx_v: F64x4,
    by_v: F64x4,
    bz_v: F64x4,
    inv_mt_v: F64x4,
    rest_fwds: &[f64; 4],
    w: &Proto3Work<F64x4, 4>,
    ms: &mut [&mut Mechanics; 4],
    out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); 4],
) {
    let [m0, m1, m2, m3] = ms;
    m0.last_contact_normal_n = ln_arr[0];
    m0.last_buoyancy_n = if has_gravity { const_buoy_arr[0] } else { 0.0 };
    m1.last_contact_normal_n = ln_arr[1];
    m1.last_buoyancy_n = if has_gravity { const_buoy_arr[1] } else { 0.0 };
    m2.last_contact_normal_n = ln_arr[2];
    m2.last_buoyancy_n = if has_gravity { const_buoy_arr[2] } else { 0.0 };
    m3.last_contact_normal_n = ln_arr[3];
    m3.last_buoyancy_n = if has_gravity { const_buoy_arr[3] } else { 0.0 };
    {
        let (p0, v0) = (&mut m0.pos[..n], &mut m0.velocity[..n]);
        let (p1, v1) = (&mut m1.pos[..n], &mut m1.velocity[..n]);
        let (p2, v2) = (&mut m2.pos[..n], &mut m2.velocity[..n]);
        let (p3, v3) = (&mut m3.pos[..n], &mut m3.velocity[..n]);
        for i in 0..n {
            let xs = w.px[i].to_array();
            let ys = w.py[i].to_array();
            let zs = w.pz[i].to_array();
            let vxs = w.vx[i].to_array();
            let vys = w.vy[i].to_array();
            let vzs = w.vz[i].to_array();
            p0[i] = [xs[0], ys[0], zs[0]];
            p1[i] = [xs[1], ys[1], zs[1]];
            p2[i] = [xs[2], ys[2], zs[2]];
            p3[i] = [xs[3], ys[3], zs[3]];
            v0[i] = [vxs[0], vys[0], vzs[0]];
            v1[i] = [vxs[1], vys[1], vzs[1]];
            v2[i] = [vxs[2], vys[2], vzs[2]];
            v3[i] = [vxs[3], vys[3], vzs[3]];
        }
    }
    let Mechanics {
        cache: c0,
        cached_rot: cr0,
        radii: r0,
        ..
    } = &mut **m0;
    let Mechanics {
        cache: c1,
        cached_rot: cr1,
        radii: r1,
        ..
    } = &mut **m1;
    let Mechanics {
        cache: c2,
        cached_rot: cr2,
        radii: r2,
        ..
    } = &mut **m2;
    let Mechanics {
        cache: c3,
        cached_rot: cr3,
        radii: r3,
        ..
    } = &mut **m3;
    Mechanics::finish_quad_epilogue_x4(
        n,
        false,
        !USE_PLANAR,
        &w.px,
        &w.py,
        &w.pz,
        &w.mi,
        [r0.as_slice(), r1.as_slice(), r2.as_slice(), r3.as_slice()],
        bx_v,
        by_v,
        bz_v,
        inv_mt_v,
        [
            c0.as_deref_mut().unwrap(),
            c1.as_deref_mut().unwrap(),
            c2.as_deref_mut().unwrap(),
            c3.as_deref_mut().unwrap(),
        ],
        [cr0, cr1, cr2, cr3],
        rest_fwds,
        // SAFETY: `finish_quad_epilogue_x4` never reads uninit or writes uninit into `out_res`.
        unsafe {
            &mut *(out_res as *mut [([f64; 3], Option<f64>, f64, f64, f64); 4]
                as *mut core::mem::MaybeUninit<[([f64; 3], Option<f64>, f64, f64, f64); 4]>)
        },
    );
    unsafe { crate::simd4::vzeroupper_after_ptr_win64(out_res.as_ptr()) };
}

#[allow(clippy::too_many_arguments)]
fn finish_non_hydro_sse2<const USE_PLANAR: bool>(
    n: usize,
    has_gravity: bool,
    const_buoy_arr: [f64; 2],
    ln_arr: [f64; 2],
    bx_v: F64x2,
    by_v: F64x2,
    bz_v: F64x2,
    _inv_mt_v: F64x2,
    rest_fwds: &[f64; 2],
    w: &Proto3Work<F64x2, 2>,
    ms: &mut [&mut Mechanics; 2],
    out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); 2],
) {
    for i in 0..n {
        let xs = w.px[i].to_array();
        let ys = w.py[i].to_array();
        let zs = w.pz[i].to_array();
        let vxs = w.vx[i].to_array();
        let vys = w.vy[i].to_array();
        let vzs = w.vz[i].to_array();
        for l in 0..2 {
            ms[l].pos[i] = [xs[l], ys[l], zs[l]];
            ms[l].velocity[i] = [vxs[l], vys[l], vzs[l]];
        }
    }
    let bx = bx_v.to_array();
    let by = by_v.to_array();
    let bz = bz_v.to_array();
    for l in 0..2 {
        ms[l].last_contact_normal_n = ln_arr[l];
        ms[l].last_buoyancy_n = if has_gravity { const_buoy_arr[l] } else { 0.0 };
        let Mechanics {
            cache,
            cached_rot,
            pos,
            radii,
            ..
        } = ms[l];
        let c_mut = cache.as_deref_mut().unwrap();
        let inv_mt = c_mut.inv_total_mass;
        out_res[l] = Mechanics::finish_post_step_scalar(
            c_mut,
            cached_rot,
            pos,
            radii,
            n,
            inv_mt,
            bx[l],
            by[l],
            bz[l],
            rest_fwds[l],
        );
    }
}

#[inline(always)]
#[allow(dead_code)]
unsafe fn noop_exit_vzu<T>(val: T) -> T {
    val
}

#[inline(always)]
#[allow(dead_code)]
unsafe fn noop_vzu_ret() {}

#[inline(always)]
#[allow(dead_code)]
unsafe fn noop_vzu_ptr<T: ?Sized>(_ptr: *const T) {}

#[inline(always)]
#[allow(dead_code)]
unsafe fn noop_vzu_ptr_with<P: ?Sized, T>(_ptr: *const P, val: T) -> T {
    val
}

macro_rules! define_proto3_backend {
    (
        mod $mod_name:ident,
        $abi:literal,
        $vec_ty:ty,
        $lanes:expr,
        $all_mask:expr,
        $pack_fn:path,
        $atan_fn:path,
        $atan2_fn:path,
        $non_hydro_fin:ident,
        $exit_vzu:path,
        $vzu_ret:path,
        $vzu_ptr:path,
        $vzu_ptr_with:path,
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
            fn weff_apply<const HAS_WEBS: bool>(
                w: &Proto3Work<$vec_ty, $lanes>,
                i: usize,
                g: [$vec_ty; 3],
            ) -> [$vec_ty; 3] {
                if HAS_WEBS && w.has_web_node[i] {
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

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            fn montgomery_inv_mixed_cold(vals: &[$vec_ty], out: &mut [$vec_ty]) {
                let k = vals.len();
                let mut arr_out = [[0.0f64; $lanes]; INLINE_NODES];
                for lane in 0..$lanes {
                    let mut v_sc = [0.0f64; INLINE_NODES];
                    let mut o_sc = [0.0f64; INLINE_NODES];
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
                unsafe { $vzu_ptr(out.as_ptr()) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            fn montgomery_inv_slice(vals: &[$vec_ty], out: &mut [$vec_ty]) {
                let k = vals.len();
                assert!(k <= INLINE_NODES);
                let one = <$vec_ty>::splat(1.0);
                if k == 0 {
                    unsafe { $vzu_ret() };
                    return;
                }
                if k == 1 {
                    out[0] = one.vdiv(vals[0]);
                    unsafe { $vzu_ptr(out.as_ptr()) };
                    return;
                }
                let mut pref = [one; INLINE_NODES];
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
                    montgomery_inv_mixed_cold(vals, out);
                }
                unsafe { $vzu_ptr(out.as_ptr()) };
            }

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(improper_ctypes_definitions)]
            extern $abi fn pack_rot_axis(
                i: usize,
                colds: &[&[ColdNode]; $lanes],
                br_refs: &[&Mat3; $lanes],
                out: &mut [$vec_ty; 3],
            ) {
                let mut rx = [0.0f64; $lanes];
                let mut ry = [0.0f64; $lanes];
                let mut rz = [0.0f64; $lanes];
                for l in 0..$lanes {
                    let rr = mat3_mul_vec(br_refs[l], colds[l][i].rest_axis);
                    rx[l] = rr[0];
                    ry[l] = rr[1];
                    rz[l] = rr[2];
                }
                *out = [$pack_fn(rx), $pack_fn(ry), $pack_fn(rz)];
                unsafe { $vzu_ptr(out.as_ptr()) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn resolve_substep_tangents(
                n: usize,
                hot0: &[HotNode],
                colds: &[&[ColdNode]; $lanes],
                br_refs: &[&Mat3; $lanes],
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) -> bool {
                assert!(n <= INLINE_NODES);
                let n = n.min(INLINE_NODES);
                w.edge_cache_mask = 0;
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol24 = <$vec_ty>::splat(1e-24);
                let tol09 = <$vec_ty>::splat(0.09);
                let half = <$vec_ty>::splat(0.5);
                let mut acc_x = [zero; INLINE_NODES];
                let mut acc_y = [zero; INLINE_NODES];
                let mut acc_z = [zero; INLINE_NODES];
                let mut t_deg = [0u8; INLINE_NODES];
                macro_rules! commit_edge_len {
                    ($ei:expr, $epi:expr, $edx:expr, $el:expr, $einv:expr) => {{
                        let ex = $edx[0].vmul($einv);
                        let ey = $edx[1].vmul($einv);
                        let ez = $edx[2].vmul($einv);
                        w.edge_l[$ei] = $el;
                        w.edge_inv_l[$ei] = $einv;
                        w.edge_ex[$ei] = ex;
                        w.edge_ey[$ei] = ey;
                        w.edge_ez[$ei] = ez;
                        w.edge_cache_mask |= 1u8 << $ei;
                        acc_x[$ei] = acc_x[$ei].vadd(ex);
                        acc_y[$ei] = acc_y[$ei].vadd(ey);
                        acc_z[$ei] = acc_z[$ei].vadd(ez);
                        t_deg[$ei] += 1;
                        acc_x[$epi] = acc_x[$epi].vadd(ex);
                        acc_y[$epi] = acc_y[$epi].vadd(ey);
                        acc_z[$epi] = acc_z[$epi].vadd(ez);
                        t_deg[$epi] += 1;
                    }};
                }
                let mut staged: Option<(usize, usize, [$vec_ty; 3], $vec_ty)> = None;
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
                        return unsafe { $exit_vzu(false) };
                    }
                    if let Some((i0, pi0, dx0, len2_0)) = staged.take() {
                        let l0 = len2_0.vsqrt();
                        let l1 = len2.vsqrt();
                        let inv_l0 = one.vdiv(l0);
                        let inv_l1 = one.vdiv(l1);
                        commit_edge_len!(i0, pi0, dx0, l0, inv_l0);
                        commit_edge_len!(i, pi, dx, l1, inv_l1);
                    } else {
                        staged = Some((i, pi, dx, len2));
                    }
                }
                if let Some((i0, pi0, dx0, len2_0)) = staged {
                    let l0 = len2_0.vsqrt();
                    let inv_l0 = one.vdiv(l0);
                    commit_edge_len!(i0, pi0, dx0, l0, inv_l0);
                }
                for i in 0..n {
                    match t_deg[i] {
                        1 => {
                            w.tx[i] = acc_x[i];
                            w.ty[i] = acc_y[i];
                            w.tz[i] = acc_z[i];
                        }
                        0 => {
                            let mut rr = [zero; 3];
                            pack_rot_axis(i, colds, br_refs, &mut rr);
                            w.tx[i] = rr[0];
                            w.ty[i] = rr[1];
                            w.tz[i] = rr[2];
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
                            if norm_ok.movemask() == $all_mask {
                                w.tx[i] = norm_x;
                                w.ty[i] = norm_y;
                                w.tz[i] = norm_z;
                            } else {
                                let mut rr = [zero; 3];
                                pack_rot_axis(i, colds, br_refs, &mut rr);
                                if hot0[i].parent != 255 && (w.edge_cache_mask & (1u8 << i)) != 0 {
                                    let ex = w.edge_ex[i];
                                    let ey = w.edge_ey[i];
                                    let ez = w.edge_ez[i];
                                    let ed2 = dot3_v([ex, ey, ez], [ex, ey, ez]);
                                    let ed_ok = ed2.vgt(half);
                                    let fb_x = <$vec_ty>::vselect(ed_ok, ex, rr[0]);
                                    let fb_y = <$vec_ty>::vselect(ed_ok, ey, rr[1]);
                                    let fb_z = <$vec_ty>::vselect(ed_ok, ez, rr[2]);
                                    w.tx[i] = <$vec_ty>::vselect(norm_ok, norm_x, fb_x);
                                    w.ty[i] = <$vec_ty>::vselect(norm_ok, norm_y, fb_y);
                                    w.tz[i] = <$vec_ty>::vselect(norm_ok, norm_z, fb_z);
                                } else {
                                    w.tx[i] = <$vec_ty>::vselect(norm_ok, norm_x, rr[0]);
                                    w.ty[i] = <$vec_ty>::vselect(norm_ok, norm_y, rr[1]);
                                    w.tz[i] = <$vec_ty>::vselect(norm_ok, norm_z, rr[2]);
                                }
                            }
                        }
                    }
                }
                unsafe { $exit_vzu(true) }
            }

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(clippy::too_many_arguments)]
            fn project_planar_fallback(
                n: usize,
                px: &mut [$vec_ty; INLINE_NODES],
                py: &mut [$vec_ty; INLINE_NODES],
                pz: &mut [$vec_ty; INLINE_NODES],
                hots: &[&[HotNode]; $lanes],
                inv_mts: &[f64; $lanes],
                body_rots: &[&Mat3; $lanes],
                out: &mut [$vec_ty; 3],
            ) {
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
                *out = [$pack_fn(rn_x), $pack_fn(rn_y), $pack_fn(rn_z)];
                unsafe { $vzu_ptr(out.as_ptr()) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn project_planar_v(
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
                out: &mut [$vec_ty; 3],
            ) {
                if n < 3 {
                    *out = n0_v;
                    unsafe { $vzu_ptr(out.as_ptr()) };
                    return;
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
                    *out = n0_v;
                    unsafe { $vzu_ptr(out.as_ptr()) };
                    return;
                }
                let tr = q11.vadd(q22);
                let det = q11.vmul(q22).vsub(q12.vmul(q12));
                if max_abs_z
                    .vgt(tol15)
                    .vand(det.vgt(tol12.vmul(tr).vmul(tr)))
                    .movemask()
                    != $all_mask
                {
                    project_planar_fallback(
                        n, px, py, pz, hots, inv_mts, body_rots, out,
                    );
                    unsafe { $vzu_ptr(out.as_ptr()) };
                    return;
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
                *out = [
                    <$vec_ty>::vselect(n_ok, n_raw[0].vmul(inv_n), n0_v[0]),
                    <$vec_ty>::vselect(n_ok, n_raw[1].vmul(inv_n), n0_v[1]),
                    <$vec_ty>::vselect(n_ok, n_raw[2].vmul(inv_n), n0_v[2]),
                ];
                unsafe { $vzu_ptr(out.as_ptr()) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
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
                out: &mut [$vec_ty; 3],
            ) {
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
                    inv_mts, body_rots, out,
                );
                unsafe { $vzu_ptr(out.as_ptr()) };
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
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn eval_projected_plane_hinge_v(
                u: [$vec_ty; 3],
                v: [$vec_ty; 3],
                u2: $vec_ty,
                v2: $vec_ty,
                n_act: [$vec_ty; 3],
                target: $vec_ty,
                out: &mut core::mem::MaybeUninit<($vec_ty, [[$vec_ty; 3]; 3])>,
            ) -> bool {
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
                    return unsafe { $exit_vzu(false) };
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
                    return unsafe { $exit_vzu(false) };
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
                out.write((err, [g_a, g_b, g_c]));
                unsafe { $vzu_ptr_with(out.as_ptr(), true) }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn eval_unsigned3d_hinge_v(
                u: [$vec_ty; 3],
                v: [$vec_ty; 3],
                target: $vec_ty,
                out: &mut core::mem::MaybeUninit<($vec_ty, [[$vec_ty; 3]; 3])>,
            ) -> bool {
                let one = <$vec_ty>::splat(1.0);
                let tol24 = <$vec_ty>::splat(1e-24);
                let tol48 = <$vec_ty>::splat(1e-48);
                let eps2 = <$vec_ty>::splat(UNSIGNED_REG_EPS2);

                let u2 = dot3_v(u, u);
                let v2 = dot3_v(v, v);
                let u2v2 = u2.vmul(v2);
                let ok = u2.vge(tol24).vand(v2.vge(tol24)).vand(u2v2.vge(tol48));
                if ok.movemask() != $all_mask {
                    return unsafe { $exit_vzu(false) };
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
                out.write((err, [g_a, g_b, g_c]));
                unsafe { $vzu_ptr_with(out.as_ptr(), true) }
            }

            $(#[$tf_attr])*
            #[inline]
            #[allow(clippy::too_many_arguments)]
            fn hd_grad_dot_v(
                f: [$vec_ty; 3],
                vh: [$vec_ty; 3],
                fv: $vec_ty,
                inv_lu: $vec_ty,
                inv_lv: $vec_ty,
                inv_p2: $vec_ty,
                p1_div_p2: $vec_ty,
                e1: [$vec_ty; 3],
                e2: [$vec_ty; 3],
                e3: [$vec_ty; 3],
            ) -> [[$vec_ty; 3]; 5] {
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
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn eval_hd_pair_and_push<const HAS_WEBS: bool>(
                idx: usize,
                a: usize,
                b: usize,
                c: usize,
                hf0: &HdFrame,
                comp: $vec_ty,
                wj: $vec_ty,
                is_jac: bool,
                w: &mut Proto3Work<$vec_ty, $lanes>,
                n_lh5: &mut usize,
                gs_h_ops_len: &mut usize,
                jac_h_len: &mut usize,
            ) -> bool {
                if !hf0.valid {
                    return unsafe { $exit_vzu(false) };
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

                debug_assert!(
                    a < INLINE_NODES
                        && b < INLINE_NODES
                        && c < INLINE_NODES
                        && usize::from(hf0.d1) < INLINE_NODES
                        && usize::from(hf0.d2) < INLINE_NODES
                );
                let (a, b, c) = (a & 7, b & 7, c & 7);
                let (d1, d2) = (usize::from(hf0.d1) & 7, usize::from(hf0.d2) & 7);
                let _ = w.ensure_hd_tail();
                assert!(idx < MAX_PAIR_HINGES);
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
                    return unsafe { $exit_vzu(false) };
                }
                let ue = usize::from(w.h_u_edge[idx]) & 7;
                let ve = usize::from(w.h_v_edge[idx]) & 7;
                let inv_lu = if (w.edge_cache_mask & (1u8 << ue)) != 0 {
                    w.edge_inv_l[ue]
                } else {
                    one.vdiv(u2.vsqrt())
                };
                let inv_lv = if (w.edge_cache_mask & (1u8 << ve)) != 0 {
                    w.edge_inv_l[ve]
                } else {
                    one.vdiv(v2.vsqrt())
                };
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
                    return unsafe { $exit_vzu(false) };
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

                let ds_loc = w.hd_tail.as_deref().unwrap().hd_dstar[idx];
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
                    return unsafe { $exit_vzu(false) };
                }
                let hc = <$vec_ty>::splat(0.5).vmul(one_plus_c0).vsqrt();
                let ih = one.vdiv(hc);
                let inv_4hc2 = <$vec_ty>::splat(0.25).vdiv(hc.vmul(hc));
                let gd0 = hd_grad_dot_v(dstar, vh, c0, inv_lu, inv_lv, inv_p2, p1_div_p2, e1, e2, e3);

                let s1 = *n_lh5;
                let s2 = s1 + 1;
                assert!(s2 < 2 * MAX_PAIR_HINGES);
                let len = usize::from(hf0.dedup_len).min(5);

                let (c1, inv_d1, lam_cap1, cap1_m, inv1_act) = {
                    let tin_loc = w.hd_tail.as_deref().unwrap().hd_tin[idx];
                    let tin = [
                        tin_loc[0].vmul(e1[0]).vadd(tin_loc[1].vmul(e2[0])).vadd(tin_loc[2].vmul(e3[0])),
                        tin_loc[0].vmul(e1[1]).vadd(tin_loc[1].vmul(e2[1])).vadd(tin_loc[2].vmul(e3[1])),
                        tin_loc[0].vmul(e1[2]).vadd(tin_loc[1].vmul(e2[2])).vadd(tin_loc[2].vmul(e3[2])),
                    ];
                    let vt1 = dot3_v(vh, tin);
                    let c1 = vt1.vmul(ih);
                    let k1 = c1.vmul(inv_4hc2);
                    let gds1 = hd_grad_dot_v(tin, vh, vt1, inv_lu, inv_lv, inv_p2, p1_div_p2, e1, e2, e3);
                    let mut g1x = [zero; 5];
                    let mut g1y = [zero; 5];
                    let mut g1z = [zero; 5];
                    for s in 0..5 {
                        let dk = usize::from(hf0.slot_map[s]).min(4);
                        g1x[dk] = g1x[dk].vadd(gds1[s][0].vmul(ih).vsub(gd0[s][0].vmul(k1)));
                        g1y[dk] = g1y[dk].vadd(gds1[s][1].vmul(ih).vsub(gd0[s][1].vmul(k1)));
                        g1z[dk] = g1z[dk].vadd(gds1[s][2].vmul(ih).vsub(gd0[s][2].vmul(k1)));
                    }
                    let mut d1_sum = comp;
                    let mut mw2_1 = zero;
                    for k in 0..len {
                        debug_assert!(usize::from(hf0.dedup_idx[k]) < INLINE_NODES);
                        let ni = usize::from(hf0.dedup_idx[k]) & 7;
                        let gk1 = [g1x[k], g1y[k], g1z[k]];
                        let wk1 = weff_apply::<HAS_WEBS>(w, ni, gk1);
                        w.hd_tail.as_deref_mut().unwrap().h_rows5[s1].gw[k] = [gk1[0], gk1[1], gk1[2], wk1[0], wk1[1], wk1[2]];
                        d1_sum = d1_sum.vadd(dot3_v(gk1, wk1));
                        let wn2_1 = dot3_v(wk1, wk1);
                        mw2_1 = <$vec_ty>::vselect(wn2_1.vgt(mw2_1), wn2_1, mw2_1);
                    }
                    let d1_ok = d1_sum.vgt(tol24).vand(d1_sum.vis_finite());
                    let safe_d1 = <$vec_ty>::vselect(d1_ok, d1_sum, one);
                    let inv_d1 = <$vec_ty>::vselect(d1_ok, wj.vdiv(safe_d1), zero);
                    let cap1_ok = c1.vabs().vgt(c020).vand(mw2_1.vgt(zero));
                    let cap1_m = cap1_ok.movemask();
                    let lam_cap1 = if cap1_m != 0 {
                        let safe_mw1 = <$vec_ty>::vselect(cap1_ok, mw2_1, one);
                        <$vec_ty>::vselect(cap1_ok, max_step.vdiv(safe_mw1.vsqrt()), inf)
                    } else {
                        inf
                    };
                    let inv1_act = inv_d1.vgt(zero);
                    (c1, inv_d1, lam_cap1, cap1_m, inv1_act)
                };

                let (c2, inv_d2, lam_cap2, cap2_m, inv2_act) = {
                    let t2_loc = w.hd_tail.as_deref().unwrap().hd_t2[idx];
                    let t2 = [
                        t2_loc[0].vmul(e1[0]).vadd(t2_loc[1].vmul(e2[0])).vadd(t2_loc[2].vmul(e3[0])),
                        t2_loc[0].vmul(e1[1]).vadd(t2_loc[1].vmul(e2[1])).vadd(t2_loc[2].vmul(e3[1])),
                        t2_loc[0].vmul(e1[2]).vadd(t2_loc[1].vmul(e2[2])).vadd(t2_loc[2].vmul(e3[2])),
                    ];
                    let vt2 = dot3_v(vh, t2);
                    let c2 = vt2.vmul(ih);
                    let k2 = c2.vmul(inv_4hc2);
                    let gds2 = hd_grad_dot_v(t2, vh, vt2, inv_lu, inv_lv, inv_p2, p1_div_p2, e1, e2, e3);
                    let mut g2x = [zero; 5];
                    let mut g2y = [zero; 5];
                    let mut g2z = [zero; 5];
                    for s in 0..5 {
                        let dk = usize::from(hf0.slot_map[s]).min(4);
                        g2x[dk] = g2x[dk].vadd(gds2[s][0].vmul(ih).vsub(gd0[s][0].vmul(k2)));
                        g2y[dk] = g2y[dk].vadd(gds2[s][1].vmul(ih).vsub(gd0[s][1].vmul(k2)));
                        g2z[dk] = g2z[dk].vadd(gds2[s][2].vmul(ih).vsub(gd0[s][2].vmul(k2)));
                    }
                    let mut d2_sum = comp;
                    let mut mw2_2 = zero;
                    for k in 0..len {
                        debug_assert!(usize::from(hf0.dedup_idx[k]) < INLINE_NODES);
                        let ni = usize::from(hf0.dedup_idx[k]) & 7;
                        let gk2 = [g2x[k], g2y[k], g2z[k]];
                        let wk2 = weff_apply::<HAS_WEBS>(w, ni, gk2);
                        w.hd_tail.as_deref_mut().unwrap().h_rows5[s2].gw[k] = [gk2[0], gk2[1], gk2[2], wk2[0], wk2[1], wk2[2]];
                        d2_sum = d2_sum.vadd(dot3_v(gk2, wk2));
                        let wn2_2 = dot3_v(wk2, wk2);
                        mw2_2 = <$vec_ty>::vselect(wn2_2.vgt(mw2_2), wn2_2, mw2_2);
                    }
                    let d2_ok = d2_sum.vgt(tol24).vand(d2_sum.vis_finite());
                    let safe_d2 = <$vec_ty>::vselect(d2_ok, d2_sum, one);
                    let inv_d2 = <$vec_ty>::vselect(d2_ok, wj.vdiv(safe_d2), zero);
                    let cap2_ok = c2.vabs().vgt(c020).vand(mw2_2.vgt(zero));
                    let cap2_m = cap2_ok.movemask();
                    let lam_cap2 = if cap2_m != 0 {
                        let safe_mw2 = <$vec_ty>::vselect(cap2_ok, mw2_2, one);
                        <$vec_ty>::vselect(cap2_ok, max_step.vdiv(safe_mw2.vsqrt()), inf)
                    } else {
                        inf
                    };
                    let inv2_act = inv_d2.vgt(zero);
                    (c2, inv_d2, lam_cap2, cap2_m, inv2_act)
                };

                let emit_mask = inv1_act.vor(inv2_act).movemask();
                if emit_mask == 0 {
                    return unsafe { $exit_vzu(true) };
                }
                if emit_mask != $all_mask {
                    return unsafe { $exit_vzu(false) };
                }
                let hr5 = &mut w.hd_tail.as_deref_mut().unwrap().h_rows5;
                hr5[s1].c0 = c1;
                hr5[s1].inv_d = inv_d1;
                hr5[s1].comp = comp;
                hr5[s1].lam_cap = lam_cap1;
                hr5[s1].lam = zero;
                hr5[s1].nodes = hf0.dedup_idx;
                hr5[s1].len = hf0.dedup_len;
                hr5[s1].has_cap = cap1_m != 0;
                hr5[s1].all_active = inv1_act.movemask() == $all_mask;
                hr5[s2].c0 = c2;
                hr5[s2].inv_d = inv_d2;
                hr5[s2].comp = comp;
                hr5[s2].lam_cap = lam_cap2;
                hr5[s2].lam = zero;
                hr5[s2].nodes = hf0.dedup_idx;
                hr5[s2].len = hf0.dedup_len;
                hr5[s2].has_cap = cap2_m != 0;
                hr5[s2].all_active = inv2_act.movemask() == $all_mask;
                *n_lh5 = s2 + 1;
                let op1 = 0x80u8 | (s1 as u8);
                let op2 = 0x80u8 | (s2 as u8);
                if is_jac {
                    w.jac_h_pair[*jac_h_len] = [op1, op2];
                    *jac_h_len += 1;
                } else {
                    w.gs_h_ops[*gs_h_ops_len] = op1;
                    w.gs_h_ops[*gs_h_ops_len + 1] = op2;
                    *gs_h_ops_len += 2;
                }
                unsafe { $vzu_ptr_with(w as *const _, true) }
            }

            $(#[$tf_attr])*
            #[inline]
            fn solve_edges<const DO_JAC: bool, const REV: bool>(
                edges: &mut [Proto3Edge<$vec_ty>],
                comp: $vec_ty,
                dpx: &mut [$vec_ty; INLINE_NODES],
                dpy: &mut [$vec_ty; INLINE_NODES],
                dpz: &mut [$vec_ty; INLINE_NODES],
                accx: &mut [$vec_ty; INLINE_NODES],
                accy: &mut [$vec_ty; INLINE_NODES],
                accz: &mut [$vec_ty; INLINE_NODES],
            ) {
                let zero = <$vec_ty>::splat(0.0);
                let n_e = edges.len();
                for step in 0..n_e {
                    let e = if REV {
                        &mut edges[n_e - 1 - step]
                    } else {
                        &mut edges[step]
                    };
                    debug_assert!(usize::from(e.u) < INLINE_NODES && usize::from(e.v) < INLINE_NODES);
                    let u = usize::from(e.u) & 7;
                    let v = usize::from(e.v) & 7;
                    let dpx_u = dpx[u];
                    let dpy_u = dpy[u];
                    let dpz_u = dpz[u];
                    let dpx_v = dpx[v];
                    let dpy_v = dpy[v];
                    let dpz_v = dpz[v];
                    let rel = [dpx_v.vsub(dpx_u), dpy_v.vsub(dpy_u), dpz_v.vsub(dpz_u)];
                    let d_par = dot3_v([e.gx, e.gy, e.gz], rel);
                    let d_perp2 = dot3_v(rel, rel).vsub(d_par.vmul(d_par)).vmax(zero);
                    let arc = d_perp2.vmul(e.half_inv_l).vmin(e.max_arc);
                    let c = e.c0.vadd(d_par).vadd(arc);
                    let old_lam = e.lam;
                    let dl = c.vneg().vsub(comp.vmul(old_lam)).vmul(e.inv_d);
                    e.lam = old_lam.vadd(dl);
                    if DO_JAC {
                        accx[v] = accx[v].vadd(dl.vmul(e.wvx));
                        accy[v] = accy[v].vadd(dl.vmul(e.wvy));
                        accz[v] = accz[v].vadd(dl.vmul(e.wvz));
                        accx[u] = accx[u].vsub(dl.vmul(e.wux));
                        accy[u] = accy[u].vsub(dl.vmul(e.wuy));
                        accz[u] = accz[u].vsub(dl.vmul(e.wuz));
                    } else {
                        dpx[v] = dpx_v.vadd(dl.vmul(e.wvx));
                        dpy[v] = dpy_v.vadd(dl.vmul(e.wvy));
                        dpz[v] = dpz_v.vadd(dl.vmul(e.wvz));
                        dpx[u] = dpx_u.vsub(dl.vmul(e.wux));
                        dpy[u] = dpy_u.vsub(dl.vmul(e.wuy));
                        dpz[u] = dpz_u.vsub(dl.vmul(e.wuz));
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline]
            fn solve_struts<const DO_JAC: bool, const REV: bool>(
                struts: &mut [Proto3Strut<$vec_ty>],
                dpx: &mut [$vec_ty; INLINE_NODES],
                dpy: &mut [$vec_ty; INLINE_NODES],
                dpz: &mut [$vec_ty; INLINE_NODES],
                accx: &mut [$vec_ty; INLINE_NODES],
                accy: &mut [$vec_ty; INLINE_NODES],
                accz: &mut [$vec_ty; INLINE_NODES],
            ) {
                let zero = <$vec_ty>::splat(0.0);
                let n_s = struts.len();
                for step in 0..n_s {
                    let s = if REV {
                        &mut struts[n_s - 1 - step]
                    } else {
                        &mut struts[step]
                    };
                    debug_assert!(usize::from(s.u) < INLINE_NODES && usize::from(s.v) < INLINE_NODES);
                    let u = usize::from(s.u) & 7;
                    let v = usize::from(s.v) & 7;
                    let dpx_u = dpx[u];
                    let dpy_u = dpy[u];
                    let dpz_u = dpz[u];
                    let dpx_v = dpx[v];
                    let dpy_v = dpy[v];
                    let dpz_v = dpz[v];
                    let rel = [dpx_v.vsub(dpx_u), dpy_v.vsub(dpy_u), dpz_v.vsub(dpz_u)];
                    let d_par = dot3_v([s.gx, s.gy, s.gz], rel);
                    let d_perp2 = dot3_v(rel, rel).vsub(d_par.vmul(d_par)).vmax(zero);
                    let arc = d_perp2.vmul(s.half_inv_l).vmin(s.max_arc);
                    let c = s.c0.vadd(d_par).vadd(arc);
                    let old_lam = s.lam;
                    let dl = c.vneg().vsub(s.comp.vmul(old_lam)).vmul(s.inv_d);
                    s.lam = old_lam.vadd(dl);
                    if DO_JAC {
                        accx[v] = accx[v].vadd(dl.vmul(s.wvx));
                        accy[v] = accy[v].vadd(dl.vmul(s.wvy));
                        accz[v] = accz[v].vadd(dl.vmul(s.wvz));
                        accx[u] = accx[u].vsub(dl.vmul(s.wux));
                        accy[u] = accy[u].vsub(dl.vmul(s.wuy));
                        accz[u] = accz[u].vsub(dl.vmul(s.wuz));
                    } else {
                        dpx[v] = dpx_v.vadd(dl.vmul(s.wvx));
                        dpy[v] = dpy_v.vadd(dl.vmul(s.wvy));
                        dpz[v] = dpz_v.vadd(dl.vmul(s.wvz));
                        dpx[u] = dpx_u.vsub(dl.vmul(s.wux));
                        dpy[u] = dpy_u.vsub(dl.vmul(s.wuy));
                        dpz[u] = dpz_u.vsub(dl.vmul(s.wuz));
                    }
                }
            }

            macro_rules! solve_hinge_row3_impl {
                ($idx:expr, $do_jac:expr, $w:expr) => {
                    'row: {
                        let zero = <$vec_ty>::splat(0.0);
                        let r = &mut $w.h_rows3[$idx];
                        let inv_d = r.inv_d;
                        let active_inv = if r.all_active {
                            zero.veq(zero)
                        } else {
                            let a = inv_d.vgt(zero);
                            if a.movemask() == 0 {
                                break 'row;
                            }
                            a
                        };
                        debug_assert!(
                            usize::from(r.nodes[0]) < INLINE_NODES
                                && usize::from(r.nodes[1]) < INLINE_NODES
                                && usize::from(r.nodes[2]) < INLINE_NODES
                        );
                        let n0 = usize::from(r.nodes[0]) & 7;
                        let n1 = usize::from(r.nodes[1]) & 7;
                        let n2 = usize::from(r.nodes[2]) & 7;
                        let (c, dx0, dy0, dz0, dx1, dy1, dz1, dx2, dy2, dz2) = if $do_jac {
                            let mut c = r.c0;
                            c = c.vadd(dot3_v([r.gx[0], r.gy[0], r.gz[0]], [$w.dpx[n0], $w.dpy[n0], $w.dpz[n0]]));
                            c = c.vadd(dot3_v([r.gx[1], r.gy[1], r.gz[1]], [$w.dpx[n1], $w.dpy[n1], $w.dpz[n1]]));
                            c = c.vadd(dot3_v([r.gx[2], r.gy[2], r.gz[2]], [$w.dpx[n2], $w.dpy[n2], $w.dpz[n2]]));
                            (c, zero, zero, zero, zero, zero, zero, zero, zero, zero)
                        } else {
                            let dx0 = $w.dpx[n0];
                            let dy0 = $w.dpy[n0];
                            let dz0 = $w.dpz[n0];
                            let dx1 = $w.dpx[n1];
                            let dy1 = $w.dpy[n1];
                            let dz1 = $w.dpz[n1];
                            let dx2 = $w.dpx[n2];
                            let dy2 = $w.dpy[n2];
                            let dz2 = $w.dpz[n2];
                            let mut c = r.c0;
                            c = c.vadd(dot3_v([r.gx[0], r.gy[0], r.gz[0]], [dx0, dy0, dz0]));
                            c = c.vadd(dot3_v([r.gx[1], r.gy[1], r.gz[1]], [dx1, dy1, dz1]));
                            c = c.vadd(dot3_v([r.gx[2], r.gy[2], r.gz[2]], [dx2, dy2, dz2]));
                            (c, dx0, dy0, dz0, dx1, dy1, dz1, dx2, dy2, dz2)
                        };

                        let lam0 = r.lam;
                        let raw = c.vneg().vsub(r.comp.vmul(lam0)).vmul(inv_d);
                        let dl = if r.has_cap {
                            let cap = r.lam_cap;
                            let has_cap = cap.vis_finite();
                            <$vec_ty>::vselect(has_cap, clamp_range(lam0.vadd(raw), cap).vsub(lam0), raw)
                        } else {
                            raw
                        };
                        let next_lam = lam0.vadd(dl);
                        r.lam = if r.all_active {
                            next_lam
                        } else {
                            <$vec_ty>::vselect(active_inv, next_lam, lam0)
                        };
                        let upd = if r.all_active {
                            dl.vne(zero)
                        } else {
                            active_inv.vand(dl.vne(zero))
                        };
                        let upd_m = upd.movemask();
                        if upd_m == 0 {
                            break 'row;
                        }
                        if upd_m == $all_mask {
                            if $do_jac {
                                $w.accx[n0] = $w.accx[n0].vadd(dl.vmul(r.wx[0]));
                                $w.accy[n0] = $w.accy[n0].vadd(dl.vmul(r.wy[0]));
                                $w.accz[n0] = $w.accz[n0].vadd(dl.vmul(r.wz[0]));
                                $w.accx[n1] = $w.accx[n1].vadd(dl.vmul(r.wx[1]));
                                $w.accy[n1] = $w.accy[n1].vadd(dl.vmul(r.wy[1]));
                                $w.accz[n1] = $w.accz[n1].vadd(dl.vmul(r.wz[1]));
                                $w.accx[n2] = $w.accx[n2].vadd(dl.vmul(r.wx[2]));
                                $w.accy[n2] = $w.accy[n2].vadd(dl.vmul(r.wy[2]));
                                $w.accz[n2] = $w.accz[n2].vadd(dl.vmul(r.wz[2]));
                            } else {
                                $w.dpx[n0] = dx0.vadd(dl.vmul(r.wx[0]));
                                $w.dpy[n0] = dy0.vadd(dl.vmul(r.wy[0]));
                                $w.dpz[n0] = dz0.vadd(dl.vmul(r.wz[0]));
                                $w.dpx[n1] = dx1.vadd(dl.vmul(r.wx[1]));
                                $w.dpy[n1] = dy1.vadd(dl.vmul(r.wy[1]));
                                $w.dpz[n1] = dz1.vadd(dl.vmul(r.wz[1]));
                                $w.dpx[n2] = dx2.vadd(dl.vmul(r.wx[2]));
                                $w.dpy[n2] = dy2.vadd(dl.vmul(r.wy[2]));
                                $w.dpz[n2] = dz2.vadd(dl.vmul(r.wz[2]));
                            }
                        } else if $do_jac {
                            $w.accx[n0] = <$vec_ty>::vselect(upd, $w.accx[n0].vadd(dl.vmul(r.wx[0])), $w.accx[n0]);
                            $w.accy[n0] = <$vec_ty>::vselect(upd, $w.accy[n0].vadd(dl.vmul(r.wy[0])), $w.accy[n0]);
                            $w.accz[n0] = <$vec_ty>::vselect(upd, $w.accz[n0].vadd(dl.vmul(r.wz[0])), $w.accz[n0]);
                            $w.accx[n1] = <$vec_ty>::vselect(upd, $w.accx[n1].vadd(dl.vmul(r.wx[1])), $w.accx[n1]);
                            $w.accy[n1] = <$vec_ty>::vselect(upd, $w.accy[n1].vadd(dl.vmul(r.wy[1])), $w.accy[n1]);
                            $w.accz[n1] = <$vec_ty>::vselect(upd, $w.accz[n1].vadd(dl.vmul(r.wz[1])), $w.accz[n1]);
                            $w.accx[n2] = <$vec_ty>::vselect(upd, $w.accx[n2].vadd(dl.vmul(r.wx[2])), $w.accx[n2]);
                            $w.accy[n2] = <$vec_ty>::vselect(upd, $w.accy[n2].vadd(dl.vmul(r.wy[2])), $w.accy[n2]);
                            $w.accz[n2] = <$vec_ty>::vselect(upd, $w.accz[n2].vadd(dl.vmul(r.wz[2])), $w.accz[n2]);
                        } else {
                            $w.dpx[n0] = <$vec_ty>::vselect(upd, dx0.vadd(dl.vmul(r.wx[0])), dx0);
                            $w.dpy[n0] = <$vec_ty>::vselect(upd, dy0.vadd(dl.vmul(r.wy[0])), dy0);
                            $w.dpz[n0] = <$vec_ty>::vselect(upd, dz0.vadd(dl.vmul(r.wz[0])), dz0);
                            $w.dpx[n1] = <$vec_ty>::vselect(upd, dx1.vadd(dl.vmul(r.wx[1])), dx1);
                            $w.dpy[n1] = <$vec_ty>::vselect(upd, dy1.vadd(dl.vmul(r.wy[1])), dy1);
                            $w.dpz[n1] = <$vec_ty>::vselect(upd, dz1.vadd(dl.vmul(r.wz[1])), dz1);
                            $w.dpx[n2] = <$vec_ty>::vselect(upd, dx2.vadd(dl.vmul(r.wx[2])), dx2);
                            $w.dpy[n2] = <$vec_ty>::vselect(upd, dy2.vadd(dl.vmul(r.wy[2])), dy2);
                            $w.dpz[n2] = <$vec_ty>::vselect(upd, dz2.vadd(dl.vmul(r.wz[2])), dz2);
                        }
                    }
                };
            }

            macro_rules! solve_hinge_row5_impl {
                ($idx:expr, $do_jac:expr, $w:expr) => {
                    'row: {
                        let zero = <$vec_ty>::splat(0.0);
                        let r = &mut $w.hd_tail.as_deref_mut().unwrap().h_rows5[$idx];
                        let inv_d = r.inv_d;
                        let active_inv = if r.all_active {
                            zero.veq(zero)
                        } else {
                            let a = inv_d.vgt(zero);
                            if a.movemask() == 0 {
                                break 'row;
                            }
                            a
                        };
                        let len = usize::from(r.len).min(5);
                        let nodes = r.nodes;
                        let mut c = r.c0;
                        for k in 0..len {
                            debug_assert!(usize::from(nodes[k]) < INLINE_NODES);
                            let ni = usize::from(nodes[k]) & 7;
                            let gk = &r.gw[k];
                            c = c.vadd(dot3_v([gk[0], gk[1], gk[2]], [$w.dpx[ni], $w.dpy[ni], $w.dpz[ni]]));
                        }
                        let lam0 = r.lam;
                        let raw = c.vneg().vsub(r.comp.vmul(lam0)).vmul(inv_d);
                        let dl = if r.has_cap {
                            let cap = r.lam_cap;
                            let has_cap = cap.vis_finite();
                            <$vec_ty>::vselect(has_cap, clamp_range(lam0.vadd(raw), cap).vsub(lam0), raw)
                        } else {
                            raw
                        };
                        let next_lam = lam0.vadd(dl);
                        r.lam = if r.all_active {
                            next_lam
                        } else {
                            <$vec_ty>::vselect(active_inv, next_lam, lam0)
                        };
                        let upd = if r.all_active {
                            dl.vne(zero)
                        } else {
                            active_inv.vand(dl.vne(zero))
                        };
                        let upd_m = upd.movemask();
                        if upd_m == 0 {
                            break 'row;
                        }
                        if upd_m == $all_mask {
                            if $do_jac {
                                for k in 0..len {
                                    let ni = usize::from(nodes[k]) & 7;
                                    let gk = &r.gw[k];
                                    $w.accx[ni] = $w.accx[ni].vadd(dl.vmul(gk[3]));
                                    $w.accy[ni] = $w.accy[ni].vadd(dl.vmul(gk[4]));
                                    $w.accz[ni] = $w.accz[ni].vadd(dl.vmul(gk[5]));
                                }
                            } else {
                                for k in 0..len {
                                    let ni = usize::from(nodes[k]) & 7;
                                    let gk = &r.gw[k];
                                    $w.dpx[ni] = $w.dpx[ni].vadd(dl.vmul(gk[3]));
                                    $w.dpy[ni] = $w.dpy[ni].vadd(dl.vmul(gk[4]));
                                    $w.dpz[ni] = $w.dpz[ni].vadd(dl.vmul(gk[5]));
                                }
                            }
                        } else if $do_jac {
                            for k in 0..len {
                                let ni = usize::from(nodes[k]) & 7;
                                let gk = &r.gw[k];
                                $w.accx[ni] = <$vec_ty>::vselect(upd, $w.accx[ni].vadd(dl.vmul(gk[3])), $w.accx[ni]);
                                $w.accy[ni] = <$vec_ty>::vselect(upd, $w.accy[ni].vadd(dl.vmul(gk[4])), $w.accy[ni]);
                                $w.accz[ni] = <$vec_ty>::vselect(upd, $w.accz[ni].vadd(dl.vmul(gk[5])), $w.accz[ni]);
                            }
                        } else {
                            for k in 0..len {
                                let ni = usize::from(nodes[k]) & 7;
                                let gk = &r.gw[k];
                                $w.dpx[ni] = <$vec_ty>::vselect(upd, $w.dpx[ni].vadd(dl.vmul(gk[3])), $w.dpx[ni]);
                                $w.dpy[ni] = <$vec_ty>::vselect(upd, $w.dpy[ni].vadd(dl.vmul(gk[4])), $w.dpy[ni]);
                                $w.dpz[ni] = <$vec_ty>::vselect(upd, $w.dpz[ni].vadd(dl.vmul(gk[5])), $w.dpz[ni]);
                            }
                        }
                    }
                };
            }

            macro_rules! solve_hinge_op_impl {
                ($op:expr, $do_jac:expr, $w:expr) => {
                    if ($op & 0x80) == 0 {
                        solve_hinge_row3_impl!(usize::from($op), $do_jac, $w);
                    } else {
                        solve_hinge_row5_impl!(usize::from($op & 0x7f), $do_jac, $w);
                    }
                };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn solve_hinges_gs<const REV: bool>(
                n_ops: usize,
                has_row5: bool,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                assert!(n_ops <= w.gs_h_ops.len());
                if !has_row5 {
                    for step in 0..n_ops {
                        let idx = if REV { n_ops - 1 - step } else { step };
                        let op = w.gs_h_ops[idx];
                        solve_hinge_row3_impl!(usize::from(op), false, w);
                    }
                } else {
                    for step in 0..n_ops {
                        let idx = if REV { n_ops - 1 - step } else { step };
                        let op = w.gs_h_ops[idx];
                        solve_hinge_op_impl!(op, false, w);
                    }
                }
                unsafe { $vzu_ptr(w as *const _) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn solve_hinges_jac<const REV: bool>(
                n_jac_h: usize,
                has_row5: bool,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                assert!(n_jac_h <= w.jac_h_pair.len());
                if !has_row5 {
                    for step in 0..n_jac_h {
                        let idx = if REV { n_jac_h - 1 - step } else { step };
                        let op1 = w.jac_h_pair[idx][0];
                        solve_hinge_row3_impl!(usize::from(op1), true, w);
                    }
                } else {
                    // Notice: Jacobi reverse iterates hinges in reverse order, but runs
                    // row1 (op1) BEFORE row2 (op2) inside each H-D pair, matching scalar.
                    for step in 0..n_jac_h {
                        let idx = if REV { n_jac_h - 1 - step } else { step };
                        let [op1, op2] = w.jac_h_pair[idx];
                        solve_hinge_op_impl!(op1, true, w);
                        if op2 != 0xff {
                            solve_hinge_op_impl!(op2, true, w);
                        }
                    }
                }
                unsafe { $vzu_ptr(w as *const _) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn project_contact_mu0_v<const HAS_WEBS: bool>(
                n: usize,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol30 = <$vec_ty>::splat(1e-30);
                for i in 0..n {
                    let c0 = w.c0_n[i];
                    let c_fin = c0.vis_finite();
                    if c_fin.movemask() == 0 {
                        continue;
                    }
                    let (wz0, wz1, wz2) = if HAS_WEBS && w.has_web_node[i] {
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
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn project_contact_mu_pos_scalar<const HAS_WEBS: bool>(
                n: usize,
                polish: bool,
                ground_mu: &[f64; $lanes],
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                let zero = <$vec_ty>::splat(0.0);
                for i in 0..n {
                    let c0_v = w.c0_n[i];
                    let dpz_v = w.dpz[i];
                    let ln_v = w.lam_n[i];
                    let lx_v = w.lam_tx[i];
                    let ly_v = w.lam_ty[i];
                    let skip = c0_v
                        .vadd(dpz_v)
                        .vge(zero)
                        .vand(ln_v.veq(zero))
                        .vand(lx_v.veq(zero))
                        .vand(ly_v.veq(zero));
                    let need_m = c0_v.vis_finite().movemask() & !skip.movemask();
                    if need_m == 0 {
                        continue;
                    }
                    let mut dpx = w.dpx[i].to_array();
                    let mut dpy = w.dpy[i].to_array();
                    let mut dpz = dpz_v.to_array();
                    let c0_arr = c0_v.to_array();
                    let mut ln = ln_v.to_array();
                    let mut ltx = lx_v.to_array();
                    let mut lty = ly_v.to_array();
                    let tx_a = w.tx[i].to_array();
                    let ty_a = w.ty[i].to_array();
                    let tz_a = w.tz[i].to_array();
                    let has_mat = HAS_WEBS && w.has_web_node[i];
                    let ia_a = if has_mat {
                        [0.0; $lanes]
                    } else {
                        w.inv_a[i].to_array()
                    };
                    let di_a = if has_mat {
                        [0.0; $lanes]
                    } else {
                        w.d_inv[i].to_array()
                    };
                    for lane in 0..$lanes {
                        if (need_m & (1 << lane)) == 0 {
                            continue;
                        }
                        let weff = if has_mat {
                            let m00 = w.weff_mat[i][0].to_array()[lane];
                            let m01 = w.weff_mat[i][1].to_array()[lane];
                            let m02 = w.weff_mat[i][2].to_array()[lane];
                            let m11 = w.weff_mat[i][3].to_array()[lane];
                            let m12 = w.weff_mat[i][4].to_array()[lane];
                            let m22 = w.weff_mat[i][5].to_array()[lane];
                            NodeWeff {
                                inv_a: 0.0,
                                d_inv: 0.0,
                                t: [tx_a[lane], ty_a[lane], tz_a[lane]],
                                has_mat: true,
                                mat: [[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]],
                            }
                        } else {
                            NodeWeff {
                                inv_a: ia_a[lane],
                                d_inv: di_a[lane],
                                t: [tx_a[lane], ty_a[lane], tz_a[lane]],
                                has_mat: false,
                                mat: [[0.0; 3]; 3],
                            }
                        };
                        let mu = ground_mu[lane];
                        let mut dp1 = [[dpx[lane], dpy[lane], dpz[lane]]];
                        let mut ln1 = [ln[lane]];
                        let mut ltx1 = [ltx[lane]];
                        let mut lty1 = [lty[lane]];
                        if polish && mu > 0.0 {
                            for _pol in 0..32 {
                                if !Mechanics::project_contact_node(
                                    0,
                                    c0_arr[lane],
                                    &weff,
                                    mu,
                                    &mut dp1,
                                    &mut ln1,
                                    &mut ltx1,
                                    &mut lty1,
                                ) {
                                    break;
                                }
                            }
                        } else {
                            let _ = Mechanics::project_contact_node(
                                0,
                                c0_arr[lane],
                                &weff,
                                mu,
                                &mut dp1,
                                &mut ln1,
                                &mut ltx1,
                                &mut lty1,
                            );
                        }
                        dpx[lane] = dp1[0][0];
                        dpy[lane] = dp1[0][1];
                        dpz[lane] = dp1[0][2];
                        ln[lane] = ln1[0];
                        ltx[lane] = ltx1[0];
                        lty[lane] = lty1[0];
                    }
                    w.dpx[i] = $pack_fn(dpx);
                    w.dpy[i] = $pack_fn(dpy);
                    w.dpz[i] = $pack_fn(dpz);
                    w.lam_n[i] = $pack_fn(ln);
                    w.lam_tx[i] = $pack_fn(ltx);
                    w.lam_ty[i] = $pack_fn(lty);
                }
                unsafe { $vzu_ptr(w as *const _) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn finish_hydro_commit(
                n: usize,
                has_webs: bool,
                check_breach: bool,
                any_hydro: bool,
                has_gravity: bool,
                const_buoy_arr: &[f64; $lanes],
                last_normal: $vec_ty,
                bx_v: $vec_ty,
                by_v: $vec_ty,
                bz_v: $vec_ty,
                inv_mts: &[f64; $lanes],
                rest_fwds: &[f64; $lanes],
                gz_arr: &[f64; $lanes],
                sea_arr: &[f64; $lanes],
                w: &Proto3Work<$vec_ty, $lanes>,
                ms: &mut [&mut Mechanics; $lanes],
                out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); $lanes],
            ) -> Result<(), BatchFail> {
                assert!(n <= INLINE_NODES);
                for l in 0..$lanes {
                    assert!(ms[l].pos.len() >= n && ms[l].velocity.len() >= n);
                }
                if !any_hydro || has_webs || !check_breach {
                    for i in 0..n {
                        let xs = w.px[i].to_array();
                        let ys = w.py[i].to_array();
                        let zs = w.pz[i].to_array();
                        let vxs = w.vx[i].to_array();
                        let vys = w.vy[i].to_array();
                        let vzs = w.vz[i].to_array();
                        for l in 0..$lanes {
                            ms[l].pos[i] = [xs[l], ys[l], zs[l]];
                            ms[l].velocity[i] = [vxs[l], vys[l], vzs[l]];
                        }
                    }
                    if any_hydro {
                        for l in 0..$lanes {
                            let Mechanics {
                                cache,
                                pos,
                                velocity,
                                radii,
                                ..
                            } = ms[l];
                            Mechanics::update_hydro_radii_cold(
                                cache.as_deref().unwrap(),
                                &mut pos[..n],
                                Some(&mut velocity[..n]),
                                &mut radii[..n],
                                n,
                                gz_arr[l],
                            );
                        }
                    }
                } else {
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
                    for l in 0..$lanes {
                        Mechanics::update_hydro_radii_cold(
                            ms[l].cache.as_deref().unwrap(),
                            &mut pos_out[l][..n],
                            Some(&mut vel_out[l][..n]),
                            &mut rad_out[l][..n],
                            n,
                            gz_arr[l],
                        );
                        let sea = sea_arr[l];
                        if (0..n).any(|i| {
                            pos_out[l][i][2].is_finite()
                                && !node_fully_submerged(pos_out[l][i][2], rad_out[l][i], sea)
                        }) {
                            return unsafe { $exit_vzu(Err(BatchFail::Breach)) };
                        }
                    }
                    for l in 0..$lanes {
                        ms[l].pos[..n].copy_from_slice(&pos_out[l][..n]);
                        ms[l].velocity[..n].copy_from_slice(&vel_out[l][..n]);
                        ms[l].radii[..n].copy_from_slice(&rad_out[l][..n]);
                    }
                }
                let bx = bx_v.to_array();
                let by = by_v.to_array();
                let bz = bz_v.to_array();
                let ln_arr = last_normal.to_array();
                for l in 0..$lanes {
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
                unsafe { $vzu_ptr_with(out_res.as_ptr(), Ok(())) }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn web_mass_substep_v(
                n: usize,
                n_webs: usize,
                rho_tri_pos_mask: i32,
                rho_tri_v: $vec_ty,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) -> Result<(), BatchFail> {
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let half = <$vec_ty>::splat(0.5);
                let one_third = <$vec_ty>::splat(1.0 / 3.0);
                let tol32 = <$vec_ty>::splat(1e-32);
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
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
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
                        let area = half.vmul(a2_in[j]);
                        let cr = crs[j];
                        let nx = cr[0].vmul(inv_a2);
                        let ny = cr[1].vmul(inv_a2);
                        let nz = cr[2].vmul(inv_a2);
                        w.web_area[wi] = area;
                        w.web_nx[wi] = nx;
                        w.web_ny[wi] = ny;
                        w.web_nz[wi] = nz;
                        if rho_tri_pos_mask == $all_mask {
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
                unsafe { $vzu_ptr_with(w as *const _, Ok(())) }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn web_aero_substep_v(
                n: usize,
                n_webs: usize,
                rho_tri_pos_mask: i32,
                rho_tri_v: $vec_ty,
                flow_vx: $vec_ty,
                flow_vy: $vec_ty,
                flow_vz: $vec_ty,
                inv_hv: $vec_ty,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                let zero = <$vec_ty>::splat(0.0);
                for i in 0..n {
                    w.ext_fx[i] = zero;
                    w.ext_fy[i] = zero;
                    w.ext_fz[i] = zero;
                }
                if rho_tri_pos_mask == 0 {
                    unsafe { $vzu_ptr(w as *const _) };
                    return;
                }
                let one = <$vec_ty>::splat(1.0);
                let half = <$vec_ty>::splat(0.5);
                let one_third = <$vec_ty>::splat(1.0 / 3.0);
                let tol18 = <$vec_ty>::splat(1e-18);
                let tol24 = <$vec_ty>::splat(1e-24);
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
                        let act_v = if rho_tri_pos_mask == $all_mask {
                            sp2.vgt(tol18)
                        } else {
                            rho_tri_v.vgt(zero).vand(sp2.vgt(tol18))
                        };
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
                        let scale = if need_cap.movemask() != 0 {
                            let safe_fn2 = <$vec_ty>::vselect(need_cap, f_norm2, one);
                            <$vec_ty>::vselect(
                                need_cap,
                                f_mag_cap.vdiv(safe_fn2.vsqrt()),
                                one,
                            )
                        } else {
                            one
                        };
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
                unsafe { $vzu_ptr(w as *const _) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn web_drag_predict_v(
                n: usize,
                has_gravity: bool,
                hv: $vec_ty,
                h2v: $vec_ty,
                flow_vx: $vec_ty,
                flow_vy: $vec_ty,
                flow_vz: $vec_ty,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) -> Result<(), BatchFail> {
                assert!(n <= INLINE_NODES);
                let n = n.min(INLINE_NODES);
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol18 = <$vec_ty>::splat(1e-18);
                let tol30 = <$vec_ty>::splat(1e-30);
                let mut safe_dets = [one; INLINE_NODES];
                let mut any_cov = false;
                let mut all_cov = true;
                for j in 0..n {
                    if !w.has_web_node[j] {
                        all_cov = false;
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
                    let hcp = w.h_c_par[j];
                    let hcq = w.h_c_perp[j];
                    w.dpf_x[j] = me_x.vsub(hcp.vmul(vpx).vadd(hcq.vmul(ppx))).vadd(hfx);
                    w.dpf_y[j] = me_y.vsub(hcp.vmul(vpy).vadd(hcq.vmul(ppy))).vadd(hfy);
                    w.dpf_z[j] = me_z.vsub(hcp.vmul(vpz).vadd(hcq.vmul(ppz))).vadd(hfz);

                    let sp_par = vps.vabs();
                    let vp2 = dot3_v([ppx, ppy, ppz], [ppx, ppy, ppz]);
                    let vp_pos = vp2.vgt(zero);
                    let sp_perp = if vp_pos.movemask() != 0 {
                        let safe_vp2 = <$vec_ty>::vselect(vp_pos, vp2, one);
                        <$vec_ty>::vselect(vp_pos, safe_vp2.vsqrt(), zero)
                    } else {
                        zero
                    };
                    let hq_par = hv.vmul(w.hra_cd_par[j].vmul(sp_par));
                    let hq_perp = hv.vmul(w.hra_cd_perp[j].vmul(sp_perp));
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
                        return unsafe { $exit_vzu(Err(BatchFail::General)) };
                    }
                    safe_dets[j] = det;
                    w.weff_mat[j] = [
                        x00,
                        x01,
                        x02,
                        d00.vmul(d22).vsub(d02.vmul(d02)),
                        d01.vmul(d02).vsub(d00.vmul(d12)),
                        d00.vmul(d11).vsub(d01.vmul(d01)),
                    ];
                }
                let mut invs = [one; INLINE_NODES];
                if any_cov {
                    montgomery_inv_slice(&safe_dets[..n], &mut invs[..n]);
                }
                if all_cov {
                    for j in 0..n {
                        let inv = invs[j];
                        let [c00, c01, c02, c11, c12, c22] = w.weff_mat[j];
                        let w00 = c00.vmul(inv);
                        let w01 = c01.vmul(inv);
                        let w02 = c02.vmul(inv);
                        let w11 = c11.vmul(inv);
                        let w12 = c12.vmul(inv);
                        let w22 = c22.vmul(inv);
                        w.weff_mat[j] = [w00, w01, w02, w11, w12, w22];
                        let r0 = w.dpf_x[j];
                        let r1 = w.dpf_y[j];
                        let r2 = w.dpf_z[j];
                        let vnx = w00.vmul(r0).vadd(w01.vmul(r1)).vadd(w02.vmul(r2));
                        let vny = w01.vmul(r0).vadd(w11.vmul(r1)).vadd(w12.vmul(r2));
                        let vnz = w02.vmul(r0).vadd(w12.vmul(r1)).vadd(w22.vmul(r2));
                        w.dpf_x[j] = hv.vmul(flow_vx.vadd(vnx));
                        w.dpf_y[j] = hv.vmul(flow_vy.vadd(vny));
                        w.dpf_z[j] = hv.vmul(flow_vz.vadd(vnz));
                    }
                } else {
                for j in 0..n {
                    if w.has_web_node[j] {
                        let inv = invs[j];
                        let [c00, c01, c02, c11, c12, c22] = w.weff_mat[j];
                        let w00 = c00.vmul(inv);
                        let w01 = c01.vmul(inv);
                        let w02 = c02.vmul(inv);
                        let w11 = c11.vmul(inv);
                        let w12 = c12.vmul(inv);
                        let w22 = c22.vmul(inv);
                        w.weff_mat[j] = [w00, w01, w02, w11, w12, w22];
                        let r0 = w.dpf_x[j];
                        let r1 = w.dpf_y[j];
                        let r2 = w.dpf_z[j];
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
                        let sp_perp = if vp_pos.movemask() != 0 {
                            let safe_vp2 = <$vec_ty>::vselect(vp_pos, vp2, one);
                            <$vec_ty>::vselect(vp_pos, safe_vp2.vsqrt(), zero)
                        } else {
                            zero
                        };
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
                        let wf = weff_apply::<true>(w, j, [w.ext_fx[j], w.ext_fy[j], fz_tot]);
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
                }
                unsafe { $vzu_ptr_with(w as *const _, Ok(())) }
            }

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(clippy::too_many_arguments)]
            fn step_batch_spec_prof<const USE_PLANAR: bool>(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                gs: &[&Graph; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                scratch: &mut Proto3Scratch<$vec_ty, $lanes>,
                prof_out: &mut [u64; 9],
                out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); $lanes],
            ) -> Result<(), BatchFail> {
                step_batch_spec::<true, USE_PLANAR, true>(
                    info,
                    ms,
                    gs,
                    cpgs,
                    scales,
                    turns,
                    envs,
                    scratch,
                    Some(prof_out),
                    out_res,
                )
            }

            $(#[$tf_attr])*
            #[inline]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn step_batch_inner(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                gs: &[&Graph; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                scratch: &mut Proto3Scratch<$vec_ty, $lanes>,
                prof_out: Option<&mut [u64; 9]>,
                out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); $lanes],
            ) -> Result<(), BatchFail> {
                match (info.has_webs, info.use_planar_motor, prof_out) {
                    (false, false, _) => step_batch_spec::<false, false, false>(
                        info, ms, gs, cpgs, scales, turns, envs, scratch, None, out_res,
                    ),
                    (false, true, _) => step_batch_spec::<false, true, false>(
                        info, ms, gs, cpgs, scales, turns, envs, scratch, None, out_res,
                    ),
                    (true, false, None) => step_batch_spec::<true, false, false>(
                        info, ms, gs, cpgs, scales, turns, envs, scratch, None, out_res,
                    ),
                    (true, true, None) => step_batch_spec::<true, true, false>(
                        info, ms, gs, cpgs, scales, turns, envs, scratch, None, out_res,
                    ),
                    (true, false, Some(po)) => step_batch_spec_prof::<false>(
                        info, ms, gs, cpgs, scales, turns, envs, scratch, po, out_res,
                    ),
                    (true, true, Some(po)) => step_batch_spec_prof::<true>(
                        info, ms, gs, cpgs, scales, turns, envs, scratch, po, out_res,
                    ),
                }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn pack_batch_setup<const HAS_WEBS: bool, const USE_PLANAR: bool>(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                w: &mut Proto3Work<$vec_ty, $lanes>,
                out: &mut Proto3BatchSetup<$vec_ty, $lanes>,
            ) -> Result<(), BatchFail> {
                assert!(info.n <= INLINE_NODES);
                let n = info.n.min(INLINE_NODES);
                let has_gravity = info.has_gravity;
                let use_air = info.use_air;
                let any_hydro = info.any_hydro;
                let deep_water = info.deep_water;
                let has_hub_edges = info.has_hub_edges;
                let has_jacobi_hinges = info.has_jacobi_hinges;
                let has_jacobi_struts = info.has_jacobi_struts;
                let check_breach = info.check_breach;
                let gz_fin = info.gz_fin;
                let sl_fin = info.sl_fin;
                let n_h = info.n_h;
                let n_struts = info.n_struts;
                let n_webs = info.n_webs;

                let h = DT / (N_SUB as f64);
                let inv_h = 1.0 / h;
                let inv_h2 = inv_h * inv_h;
                let hinge_comp = HINGE_COMPLIANCE * inv_h2;
                let strut_comp = 5e-6 * inv_h2;

                let hv = <$vec_ty>::splat(h);
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let half = <$vec_ty>::splat(0.5);
                let quarter = <$vec_ty>::splat(0.25);
                let one_third = <$vec_ty>::splat(1.0 / 3.0);
                let tol12 = <$vec_ty>::splat(1e-12);
                let tol18 = <$vec_ty>::splat(1e-18);
                let inf = <$vec_ty>::splat(f64::INFINITY);
                let neg_inf = <$vec_ty>::splat(f64::NEG_INFINITY);

                // Reject initial surface breach BEFORE mutating any fluid cache.
                if !HAS_WEBS && check_breach {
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
                                return unsafe { $exit_vzu(Err(BatchFail::Breach)) };
                            }
                        }
                    }
                }

                let mut inv_mts = [0.0f64; $lanes];
                let mut rest_fwds = [0.0f64; $lanes];
                let mut scaled_cpgs = [[0.0f64; 8]; $lanes];
                let mut rho_arr = [0.0f64; $lanes];
                let mut mu_arr = [0.0f64; $lanes];
                let mut flow_x_arr = [0.0f64; $lanes];
                let mut flow_y_arr = [0.0f64; $lanes];
                let mut flow_z_arr = [0.0f64; $lanes];
                let mut ground_mu_arr = [0.0f64; $lanes];
                let mut g_eff_arr = [0.0f64; $lanes];
                let mut sea_arr = [0.0f64; $lanes];
                let mut gz_arr = [0.0f64; $lanes];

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
                    flow_x_arr[lane] = flow[0];
                    flow_y_arr[lane] = flow[1];
                    flow_z_arr[lane] = flow[2];
                    ground_mu_arr[lane] = if HAS_WEBS {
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

                    if !HAS_WEBS {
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
                    inv_mts[lane] = cl.inv_total_mass;
                    rest_fwds[lane] = cl.geom.rest_fwd;
                }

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
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
                        }
                    }
                }

                let rho_v = $pack_fn(rho_arr);
                let g_eff_v = $pack_fn(g_eff_arr);
                let gz_v = $pack_fn(gz_arr);
                let sl_v = $pack_fn(sea_arr);
                let flow_vx = $pack_fn(flow_x_arr);
                let flow_vy = $pack_fn(flow_y_arr);
                let flow_vz = $pack_fn(flow_z_arr);
                let rho_tri_v = if HAS_WEBS && !deep_water {
                    rho_v.vadd(rho_v).vadd(rho_v).vmul(one_third)
                } else {
                    rho_v
                };
                let all_mu_zero = ground_mu_arr.iter().all(|&m| m <= 0.0);
                let half_cd_par_pel = <$vec_ty>::splat(0.5 * CD_PAR).vmul(rho_v);
                let half_cd_perp_pel = <$vec_ty>::splat(0.5 * CD_PERP).vmul(rho_v);
                let half_rho_v = half.vmul(rho_v);
                let rho_tri_pos_mask = if HAS_WEBS {
                    rho_tri_v.vgt(zero).movemask()
                } else {
                    0
                };
                if HAS_WEBS && rho_tri_pos_mask != 0 && rho_tri_pos_mask != $all_mask {
                    return unsafe { $exit_vzu(Err(BatchFail::General)) };
                }
                let inv_mt_v = $pack_fn(inv_mts);

                let c_refs: [&MechanicsCache; $lanes] =
                    std::array::from_fn(|l| ms[l].cache.as_deref().unwrap());
                let hots: [&[HotNode]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].hot_nodes_slice());
                let colds: [&[ColdNode]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].cold_nodes_slice());
                let hh_slices: [&[HotHinge]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].hot_hinges_slice());
                let hm_slices: [&[HingeMeta]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].hinge_meta_slice());
                let hf_slices: [&[HdFrame]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].hd_frames_slice());
                let br_refs: [&Mat3; $lanes] =
                    std::array::from_fn(|l| &c_refs[l].last_rot);

                let (e1_v, e2_v, n0_v) = if USE_PLANAR {
                    (
                        [
                            $pack_fn(std::array::from_fn(|l| br_refs[l][0][0])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][1][0])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][2][0])),
                        ],
                        [
                            $pack_fn(std::array::from_fn(|l| br_refs[l][0][1])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][1][1])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][2][1])),
                        ],
                        [
                            $pack_fn(std::array::from_fn(|l| br_refs[l][0][2])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][1][2])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][2][2])),
                        ],
                    )
                } else {
                    ([zero; 3], [zero; 3], [zero; 3])
                };

                let all_same_nodes =
                    (1..$lanes).all(|l| std::sync::Arc::ptr_eq(&c_refs[0].nodes, &c_refs[l].nodes));
                let mut bx_v = zero;
                let mut by_v = zero;
                let mut bz_v = zero;
                let mut const_buoy_v = zero;
                let mut const_buoy_arr = [0.0f64; $lanes];
                let mut tlen_lanes = [[0.0f64; INLINE_NODES]; $lanes];

                if !HAS_WEBS && !any_hydro && all_same_nodes {
                    let hot0 = hots[0];
                    let cold0 = colds[0];
                    for i in 0..n {
                        let pxi = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][0]));
                        let pyi = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][1]));
                        let pzi = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][2]));
                        w.px[i] = pxi;
                        w.py[i] = pyi;
                        w.pz[i] = pzi;
                        w.vx[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][0]));
                        w.vy[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][1]));
                        w.vz[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][2]));

                        let mi_i = <$vec_ty>::splat(hot0[i].mi);
                        w.mi[i] = mi_i;
                        bx_v = bx_v.vadd(mi_i.vmul(pxi));
                        by_v = by_v.vadd(mi_i.vmul(pyi));
                        bz_v = bz_v.vadd(mi_i.vmul(pzi));

                        let cn = &cold0[i];
                        w.t_len[i] = <$vec_ty>::splat(cn.rest_len);
                        if n_struts > 0 {
                            for l in 0..$lanes {
                                tlen_lanes[l][i] = cn.rest_len;
                            }
                        }
                        let r_v_i = <$vec_ty>::splat(cn.r0);
                        w.r_v[i] = r_v_i;
                        w.z_floor[i] = if gz_fin {
                            let zf_v = gz_v.vadd(r_v_i);
                            <$vec_ty>::vselect(zf_v.vis_finite(), zf_v, neg_inf)
                        } else {
                            neg_inf
                        };
                        w.z_ceil[i] = if !use_air && sl_fin {
                            sl_v.vsub(r_v_i)
                        } else {
                            inf
                        };

                        let c_par_i = <$vec_ty>::splat(cn.c_par);
                        let c_perp_i = <$vec_ty>::splat(cn.c_perp);
                        let cyl_i = <$vec_ty>::splat(cn.cyl_added);
                        let area_i = <$vec_ty>::splat(cn.area);
                        let m_par_i = mi_i;
                        let m_perp_i = mi_i.vadd(cyl_i);
                        w.m_par[i] = m_par_i;
                        w.m_perp[i] = m_perp_i;
                        if has_gravity {
                            let fb_v = rho_v.vmul(<$vec_ty>::splat(cn.vol_m3)).vmul(g_eff_v);
                            const_buoy_v = const_buoy_v.vadd(fb_v);
                            w.net_g[i] = fb_v.vsub(mi_i.vmul(g_eff_v));
                        }
                        let inv_b_w = one.vdiv(m_par_i.vadd(hv.vmul(c_par_i)).vmax(tol18));
                        let inv_a_w = one.vdiv(m_perp_i.vadd(hv.vmul(c_perp_i)).vmax(tol18));
                        w.inv_a[i] = inv_a_w;
                        w.d_inv[i] = inv_b_w.vsub(inv_a_w);
                        w.m_par_ib[i] = m_par_i.vmul(inv_b_w);
                        w.m_perp_ia[i] = m_perp_i.vmul(inv_a_w);
                        w.half_q_par[i] = half_cd_par_pel.vmul(area_i);
                        w.half_q_perp[i] = half_cd_perp_pel.vmul(area_i);
                    }
                    if has_gravity {
                        const_buoy_arr = const_buoy_v.to_array();
                    }
                } else {
                    for i in 0..n {
                        if HAS_WEBS {
                            w.has_web_node[i] = false;
                        }
                        let pxi = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][0]));
                        let pyi = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][1]));
                        let pzi = $pack_fn(std::array::from_fn(|l| ms[l].pos[i][2]));
                        w.px[i] = pxi;
                        w.py[i] = pyi;
                        w.pz[i] = pzi;
                        w.vx[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][0]));
                        w.vy[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][1]));
                        w.vz[i] = $pack_fn(std::array::from_fn(|l| ms[l].velocity[i][2]));
                        let mi_i = if all_same_nodes {
                            <$vec_ty>::splat(hots[0][i].mi)
                        } else {
                            $pack_fn(std::array::from_fn(|l| hots[l][i].mi))
                        };
                        w.mi[i] = mi_i;
                        bx_v = bx_v.vadd(mi_i.vmul(pxi));
                        by_v = by_v.vadd(mi_i.vmul(pyi));
                        bz_v = bz_v.vadd(mi_i.vmul(pzi));

                        if !any_hydro && all_same_nodes {
                            let rl = colds[0][i].rest_len;
                            w.t_len[i] = <$vec_ty>::splat(rl);
                            if n_struts > 0 {
                                for l in 0..$lanes {
                                    tlen_lanes[l][i] = rl;
                                }
                            }
                        } else {
                            let mut tl_a = [0.0f64; $lanes];
                            for l in 0..$lanes {
                                let cn = &colds[l][i];
                                tl_a[l] = if any_hydro && hots[l][i].is_hydro {
                                    let act = scaled_cpgs[l][usize::from(hots[l][i].cpg_slot)]
                                        .clamp(-1.0, 1.0);
                                    cn.rest_len * (1.0 + cn.level_sign * 0.12 * act)
                                } else {
                                    cn.rest_len
                                };
                            }
                            w.t_len[i] = $pack_fn(tl_a);
                            if n_struts > 0 {
                                for l in 0..$lanes {
                                    tlen_lanes[l][i] = tl_a[l];
                                }
                            }
                        }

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
                            let r_i = if HAS_WEBS {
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
                            if !HAS_WEBS && !use_air && sl_fin {
                                zc_arr_i[l] = sea_arr[l] - r_i;
                            }
                            let (cp, cperp, cyl, area) = if HAS_WEBS {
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
                                let f_b = if HAS_WEBS {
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
                        let m_par_i = mi_i;
                        let m_perp_i = mi_i.vadd(cyl_i);
                        w.m_par[i] = m_par_i;
                        w.m_perp[i] = m_perp_i;
                        if has_gravity {
                            w.net_g[i] = $pack_fn(ng_arr_i);
                        }

                        if HAS_WEBS {
                            let h_c_perp = hv.vmul(c_perp_i);
                            let h_c_par = hv.vmul(c_par_i);
                            let alpha = m_perp_i.vadd(h_c_perp);
                            let beta = m_par_i.vadd(h_c_par);
                            w.alpha_node[i] = alpha;
                            w.diff_node[i] = beta.vsub(alpha);
                            w.h_c_par[i] = h_c_par;
                            w.h_c_perp[i] = h_c_perp;
                            let inv_b_w = one.vdiv(beta.vmax(tol18));
                            let inv_a_w = one.vdiv(alpha.vmax(tol18));
                            w.inv_a[i] = inv_a_w;
                            w.d_inv[i] = inv_b_w.vsub(inv_a_w);
                            w.m_par_ib[i] = m_par_i.vmul(inv_b_w);
                            w.m_perp_ia[i] = m_perp_i.vmul(inv_a_w);
                            w.half_q_par[i] = <$vec_ty>::splat(0.5 * CD_PAR).vmul(rho_v).vmul(area_i);
                            w.half_q_perp[i] = <$vec_ty>::splat(0.5 * CD_PERP).vmul(rho_v).vmul(area_i);
                            let hra = half_rho_v.vmul(area_i);
                            w.hra_cd_par[i] = hra.vmul(<$vec_ty>::splat(CD_PAR));
                            w.hra_cd_perp[i] = hra.vmul(<$vec_ty>::splat(CD_PERP));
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
                }

                // Hoisted struts + targets.
                if n_struts > 0 {
                    let struts0 = c_refs[0].struts_slice();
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
                }

                // Hoisted edge geometry constants (jacobi weights, half_inv_l, max_arc_corr).
                if !any_hydro && all_same_nodes {
                    for i in 1..n {
                        let is_j = has_hub_edges && hots[0][i].edge_jacobi_w < 0.999;
                        w.e_src_is_jac[i] = is_j;
                        w.e_wj[i] = if is_j {
                            <$vec_ty>::splat(hots[0][i].edge_jacobi_w)
                        } else {
                            one
                        };
                        let tl = colds[0][i].rest_len;
                        let (hi, ma) = if tl.is_finite() && tl > 1e-12 {
                            (0.5 / tl, 0.25 * tl)
                        } else {
                            (0.0, 0.0)
                        };
                        w.e_src_half_inv_l[i] = <$vec_ty>::splat(hi);
                        w.e_src_max_arc[i] = <$vec_ty>::splat(ma);
                    }
                } else {
                    for i in 1..n {
                        w.e_src_is_jac[i] = has_hub_edges && hots[0][i].edge_jacobi_w < 0.999;
                        w.e_wj[i] = if has_hub_edges {
                            $pack_fn(std::array::from_fn(|l| {
                                if hots[l][i].edge_jacobi_w < 0.999 {
                                    hots[l][i].edge_jacobi_w
                                } else {
                                    1.0
                                }
                            }))
                        } else {
                            one
                        };
                        let tl_v = w.t_len[i];
                        let tl_ok = tl_v.vis_finite().vand(tl_v.vgt(tol12));
                        if tl_ok.movemask() == $all_mask {
                            w.e_src_half_inv_l[i] = half.vdiv(tl_v);
                            w.e_src_max_arc[i] = quarter.vmul(tl_v);
                        } else {
                            let safe_tl = <$vec_ty>::vselect(tl_ok, tl_v, one);
                            w.e_src_half_inv_l[i] = <$vec_ty>::vselect(tl_ok, half.vdiv(safe_tl), zero);
                            w.e_src_max_arc[i] = <$vec_ty>::vselect(tl_ok, quarter.vmul(tl_v), zero);
                        }
                    }
                }

                // Hoisted hinge parameters and HD target bases (skipping dead fields when unused).
                let hot0 = hots[0];
                for idx in 0..n_h {
                    let hg0 = &hh_slices[0][idx];
                    let a_u8 = hg0.a;
                    let b_u8 = hg0.b;
                    let c_u8 = hg0.c;
                    w.h_u_edge[idx] = if hot0[usize::from(a_u8)].parent == b_u8 {
                        a_u8
                    } else if hot0[usize::from(b_u8)].parent == a_u8 {
                        b_u8
                    } else {
                        0
                    };
                    w.h_v_edge[idx] = if hot0[usize::from(c_u8)].parent == b_u8 {
                        c_u8
                    } else if hot0[usize::from(b_u8)].parent == c_u8 {
                        b_u8
                    } else {
                        0
                    };
                    let well_sup = hf_slices[0][idx].well_supported();
                    w.h_well_sup[idx] = well_sup;
                    let is_jac = has_jacobi_hinges && hg0.jacobi_w < 0.999;
                    w.h_src_is_jac[idx] = is_jac;
                    let comp_s = if hg0.is_root_ring {
                        4.0 * hinge_comp
                    } else {
                        hinge_comp
                    };
                    w.h_src_comp[idx] = <$vec_ty>::splat(comp_s);
                    w.h_target[idx] = $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].target));
                    w.h_wj[idx] = if is_jac {
                        $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].jacobi_w))
                    } else {
                        one
                    };

                    let need_basis =
                        !hg0.unsigned_3d && (well_sup || (USE_PLANAR && hf_slices[0][idx].valid));
                    if (USE_PLANAR && !hg0.unsigned_3d) || need_basis {
                        let hd = w.ensure_hd_tail();
                        if USE_PLANAR && !hg0.unsigned_3d {
                            hd.h_nact[idx] = [
                                $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].n_active[0])),
                                $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].n_active[1])),
                                $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].n_active[2])),
                            ];
                        }
                        if need_basis {
                            let mut ds_x = [0.0f64; $lanes];
                            let mut ds_y = [0.0f64; $lanes];
                            let mut ds_z = [0.0f64; $lanes];
                            let mut ti_x = [0.0f64; $lanes];
                            let mut ti_y = [0.0f64; $lanes];
                            let mut ti_z = [0.0f64; $lanes];
                            let mut t2_x = [0.0f64; $lanes];
                            let mut t2_y = [0.0f64; $lanes];
                            let mut t2_z = [0.0f64; $lanes];
                            for l in 0..$lanes {
                                let b = compute_hd_target_basis(&hf_slices[l][idx], hh_slices[l][idx].target);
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
                            hd.hd_dstar[idx] = [$pack_fn(ds_x), $pack_fn(ds_y), $pack_fn(ds_z)];
                            hd.hd_tin[idx] = [$pack_fn(ti_x), $pack_fn(ti_y), $pack_fn(ti_z)];
                            hd.hd_t2[idx] = [$pack_fn(t2_x), $pack_fn(t2_y), $pack_fn(t2_z)];
                        }
                    }
                }

                if HAS_WEBS {
                    let webs0 = c_refs[0].webs_slice();
                    for wi in 0..n_webs {
                        w.web_a[wi] = webs0[wi][0];
                        w.web_b[wi] = webs0[wi][1];
                        w.web_c[wi] = webs0[wi][2];
                    }
                }

                out.inv_mts = inv_mts;
                out.rest_fwds = rest_fwds;
                out.ground_mu_arr = ground_mu_arr;
                out.sea_arr = sea_arr;
                out.gz_arr = gz_arr;
                out.const_buoy_arr = const_buoy_arr;
                out.flow_vx = flow_vx;
                out.flow_vy = flow_vy;
                out.flow_vz = flow_vz;
                out.sl_v = sl_v;
                out.rho_tri_v = rho_tri_v;
                out.inv_mt_v = inv_mt_v;
                out.bx_v = bx_v;
                out.by_v = by_v;
                out.bz_v = bz_v;
                out.e1_v = e1_v;
                out.e2_v = e2_v;
                out.n0_v = n0_v;
                out.all_mu_zero = all_mu_zero;
                out.rho_tri_pos_mask = rho_tri_pos_mask;
                unsafe { $vzu_ptr_with(out as *const _, Ok(())) }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn apply_planar_substep(
                n: usize,
                n_h: usize,
                has_cg_opt: bool,
                inv_mt_v: $vec_ty,
                e1_v: [$vec_ty; 3],
                e2_v: [$vec_ty; 3],
                n0_v: [$vec_ty; 3],
                hots: &[&[HotNode]; $lanes],
                hh0: &[HotHinge],
                inv_mts: &[f64; $lanes],
                br_refs: &[&Mat3; $lanes],
                w: &mut Proto3Work<$vec_ty, $lanes>,
                out_pn: &mut core::mem::MaybeUninit<[$vec_ty; 3]>,
            ) -> Result<(), BatchFail> {
                let zero = <$vec_ty>::splat(0.0);
                let tol24 = <$vec_ty>::splat(1e-24);
                let mut pn = [zero; 3];
                compute_plane_n_from_old(
                    n, w, inv_mt_v, e1_v, e2_v, n0_v, hots, inv_mts, br_refs, &mut pn,
                );
                if has_cg_opt {
                    for idx in 0..n_h {
                        let hg0 = &hh0[idx];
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
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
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
                let mut unused_n = [zero; 3];
                project_planar_v(
                    n, &mut ppx, &mut ppy, &mut ppz, &w.mi, inv_mt_v, e1_v, e2_v, n0_v,
                    hots, inv_mts, br_refs, &mut unused_n,
                );
                for i in 0..n {
                    w.dpf_x[i] = ppx[i].vsub(w.old_px[i]);
                    w.dpf_y[i] = ppy[i].vsub(w.old_py[i]);
                    w.dpf_z[i] = ppz[i].vsub(w.old_pz[i]);
                }
                out_pn.write(pn);
                unsafe { $vzu_ptr_with(out_pn.as_ptr(), Ok(())) }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn run_substep_sweeps<const HAS_WEBS: bool, const PROF: bool>(
                n: usize,
                n_gs_e: usize,
                n_jac_e: usize,
                n_gs_s: usize,
                n_jac_s: usize,
                gs_h_ops_len: usize,
                jac_h_len: usize,
                has_hub_edges: bool,
                has_jacobi_hinges: bool,
                has_jacobi_struts: bool,
                has_row5: bool,
                has_struts: bool,
                sub_grounded: bool,
                all_mu_zero: bool,
                len_comp_v: $vec_ty,
                ground_mu_arr: &[f64; $lanes],
                w: &mut Proto3Work<$vec_ty, $lanes>,
                mut prof_out: Option<&mut [u64; 9]>,
            ) {
                assert!(n <= INLINE_NODES);
                let n = n.min(INLINE_NODES);
                let zero = <$vec_ty>::splat(0.0);
                macro_rules! zero_acc_v {
                    () => {{
                        let z = core::hint::black_box(zero);
                        for i in 0..n {
                            w.accx[i] = z;
                            w.accy[i] = z;
                            w.accz[i] = z;
                        }
                    }};
                }
                for _it in 0..2 {
                    let t_sw = if PROF && HAS_WEBS {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    solve_edges::<false, false>(
                        &mut w.gs_edges[..n_gs_e],
                        len_comp_v,
                        &mut w.dpx,
                        &mut w.dpy,
                        &mut w.dpz,
                        &mut w.accx,
                        &mut w.accy,
                        &mut w.accz,
                    );
                    if has_hub_edges {
                        if n_jac_e > 0 {
                            zero_acc_v!();
                            solve_edges::<true, false>(
                                &mut w.jac_edges[..n_jac_e],
                                len_comp_v,
                                &mut w.dpx,
                                &mut w.dpy,
                                &mut w.dpz,
                                &mut w.accx,
                                &mut w.accy,
                                &mut w.accz,
                            );
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                            }
                        } else {
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(zero);
                                w.dpy[i] = w.dpy[i].vadd(zero);
                                w.dpz[i] = w.dpz[i].vadd(zero);
                            }
                        }
                    }
                    let mut t_sw = if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[4] += now.saturating_duration_since(ts).as_nanos() as u64;
                        Some(now)
                    } else {
                        None
                    };

                    if gs_h_ops_len > 0 {
                        solve_hinges_gs::<false>(gs_h_ops_len, has_row5, w);
                    }
                    if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[5] += now.saturating_duration_since(ts).as_nanos() as u64;
                        t_sw = Some(now);
                    }

                    if has_jacobi_hinges {
                        if jac_h_len > 0 {
                            zero_acc_v!();
                            solve_hinges_jac::<false>(jac_h_len, has_row5, w);
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                            }
                        } else {
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(zero);
                                w.dpy[i] = w.dpy[i].vadd(zero);
                                w.dpz[i] = w.dpz[i].vadd(zero);
                            }
                        }
                    }
                    if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[6] += now.saturating_duration_since(ts).as_nanos() as u64;
                        t_sw = Some(now);
                    }

                    if has_struts {
                        solve_struts::<false, false>(
                            &mut w.gs_struts[..n_gs_s],
                            &mut w.dpx,
                            &mut w.dpy,
                            &mut w.dpz,
                            &mut w.accx,
                            &mut w.accy,
                            &mut w.accz,
                        );
                        if has_jacobi_struts {
                            if n_jac_s > 0 {
                                zero_acc_v!();
                                solve_struts::<true, false>(
                                    &mut w.jac_struts[..n_jac_s],
                                    &mut w.dpx,
                                    &mut w.dpy,
                                    &mut w.dpz,
                                    &mut w.accx,
                                    &mut w.accy,
                                    &mut w.accz,
                                );
                                for i in 0..n {
                                    w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                    w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                    w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                                }
                            } else {
                                for i in 0..n {
                                    w.dpx[i] = w.dpx[i].vadd(zero);
                                    w.dpy[i] = w.dpy[i].vadd(zero);
                                    w.dpz[i] = w.dpz[i].vadd(zero);
                                }
                            }
                        }
                    }
                    if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[7] += now.saturating_duration_since(ts).as_nanos() as u64;
                        t_sw = Some(now);
                    }

                    if sub_grounded {
                        if all_mu_zero {
                            project_contact_mu0_v::<HAS_WEBS>(n, w);
                        } else {
                            project_contact_mu_pos_scalar::<HAS_WEBS>(
                                n,
                                false,
                                ground_mu_arr,
                                w,
                            );
                        }
                        if let Some(ts) = t_sw {
                            t_sw = Some(std::time::Instant::now());
                            let _ = ts;
                        }
                    }

                    if has_struts {
                        if has_jacobi_struts {
                            if n_jac_s > 0 {
                                zero_acc_v!();
                                solve_struts::<true, true>(
                                    &mut w.jac_struts[..n_jac_s],
                                    &mut w.dpx,
                                    &mut w.dpy,
                                    &mut w.dpz,
                                    &mut w.accx,
                                    &mut w.accy,
                                    &mut w.accz,
                                );
                                for i in 0..n {
                                    w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                    w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                    w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                                }
                            } else {
                                for i in 0..n {
                                    w.dpx[i] = w.dpx[i].vadd(zero);
                                    w.dpy[i] = w.dpy[i].vadd(zero);
                                    w.dpz[i] = w.dpz[i].vadd(zero);
                                }
                            }
                        }
                        solve_struts::<false, true>(
                            &mut w.gs_struts[..n_gs_s],
                            &mut w.dpx,
                            &mut w.dpy,
                            &mut w.dpz,
                            &mut w.accx,
                            &mut w.accy,
                            &mut w.accz,
                        );
                    }
                    if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[7] += now.saturating_duration_since(ts).as_nanos() as u64;
                        t_sw = Some(now);
                    }

                    if has_jacobi_hinges {
                        if jac_h_len > 0 {
                            zero_acc_v!();
                            solve_hinges_jac::<true>(jac_h_len, has_row5, w);
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                            }
                        } else {
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(zero);
                                w.dpy[i] = w.dpy[i].vadd(zero);
                                w.dpz[i] = w.dpz[i].vadd(zero);
                            }
                        }
                    }
                    if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[6] += now.saturating_duration_since(ts).as_nanos() as u64;
                        t_sw = Some(now);
                    }

                    if gs_h_ops_len > 0 {
                        solve_hinges_gs::<true>(gs_h_ops_len, has_row5, w);
                    }
                    if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[5] += now.saturating_duration_since(ts).as_nanos() as u64;
                        t_sw = Some(now);
                    }

                    if has_hub_edges {
                        if n_jac_e > 0 {
                            zero_acc_v!();
                            solve_edges::<true, true>(
                                &mut w.jac_edges[..n_jac_e],
                                len_comp_v,
                                &mut w.dpx,
                                &mut w.dpy,
                                &mut w.dpz,
                                &mut w.accx,
                                &mut w.accy,
                                &mut w.accz,
                            );
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(w.accx[i]);
                                w.dpy[i] = w.dpy[i].vadd(w.accy[i]);
                                w.dpz[i] = w.dpz[i].vadd(w.accz[i]);
                            }
                        } else {
                            for i in 0..n {
                                w.dpx[i] = w.dpx[i].vadd(zero);
                                w.dpy[i] = w.dpy[i].vadd(zero);
                                w.dpz[i] = w.dpz[i].vadd(zero);
                            }
                        }
                    }
                    solve_edges::<false, true>(
                        &mut w.gs_edges[..n_gs_e],
                        len_comp_v,
                        &mut w.dpx,
                        &mut w.dpy,
                        &mut w.dpz,
                        &mut w.accx,
                        &mut w.accy,
                        &mut w.accz,
                    );
                    if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        po[4] += ts.elapsed().as_nanos() as u64;
                    }
                }
                unsafe { $vzu_ptr(w as *const _) };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn step_batch_spec<const HAS_WEBS: bool, const USE_PLANAR: bool, const PROF: bool>(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                _gs: &[&Graph; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                scratch: &mut Proto3Scratch<$vec_ty, $lanes>,
                mut prof_out: Option<&mut [u64; 9]>,
                out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); $lanes],
            ) -> Result<(), BatchFail> {
                let t_setup0 = if PROF && HAS_WEBS {
                    Some(std::time::Instant::now())
                } else {
                    None
                };

                let Proto3Scratch { work: w, setup } = scratch;
                if let Err(err) = pack_batch_setup::<HAS_WEBS, USE_PLANAR>(
                    info, ms, cpgs, scales, turns, envs, w, setup,
                ) {
                    return unsafe { $exit_vzu(Err(err)) };
                }

                if let (Some(t0), Some(ref mut po)) = (t_setup0, prof_out.as_deref_mut()) {
                    po[0] += t0.elapsed().as_nanos() as u64;
                }

                assert!(info.n <= INLINE_NODES);
                let n = info.n.min(INLINE_NODES);
                let has_gravity = info.has_gravity;
                let any_hydro = info.any_hydro;
                let has_hub_edges = info.has_hub_edges;
                let has_jacobi_hinges = info.has_jacobi_hinges;
                let has_jacobi_struts = info.has_jacobi_struts;
                let has_bounds = info.has_bounds;
                let gz_fin = info.gz_fin;
                let n_h = info.n_h;
                let n_struts = info.n_struts;

                let h = DT / (N_SUB as f64);
                let inv_h = 1.0 / h;
                let inv_h2 = inv_h * inv_h;
                let len_comp = 1e-7 * inv_h2;
                let hv = <$vec_ty>::splat(h);
                let h2v = hv.vmul(hv);
                let inv_hv = <$vec_ty>::splat(inv_h);
                let inv_h2v = <$vec_ty>::splat(inv_h2);
                let len_comp_v = <$vec_ty>::splat(len_comp);
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol12 = <$vec_ty>::splat(1e-12);
                let tol18 = <$vec_ty>::splat(1e-18);
                let tol24 = <$vec_ty>::splat(1e-24);
                let tol30 = <$vec_ty>::splat(1e-30);
                let c020 = <$vec_ty>::splat(0.20);
                let max_step = <$vec_ty>::splat(0.006);
                let inf = <$vec_ty>::splat(f64::INFINITY);

                let c_refs: [&MechanicsCache; $lanes] =
                    std::array::from_fn(|l| ms[l].cache.as_deref().unwrap());
                let hots: [&[HotNode]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].hot_nodes_slice());
                let colds: [&[ColdNode]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].cold_nodes_slice());
                let hh_slices: [&[HotHinge]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].hot_hinges_slice());
                let hf_slices: [&[HdFrame]; $lanes] =
                    std::array::from_fn(|l| c_refs[l].hd_frames_slice());
                let br_refs: [&Mat3; $lanes] =
                    std::array::from_fn(|l| &c_refs[l].last_rot);

                let tol1e6 = <$vec_ty>::splat(1e-6);
                let mut last_normal = zero;
                for sub in 0..N_SUB {
                    let mut t_sub = if PROF && HAS_WEBS {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    if !HAS_WEBS {
                        if sub == 0 || sub == 2 {
                            if !resolve_substep_tangents(n, hots[0], &colds, &br_refs, w) {
                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                            }
                        } else {
                            w.edge_cache_mask = 0;
                        }
                    }
                    if HAS_WEBS {
                        if !info.deep_water && sub > 0 {
                            let fast_sub_ok = if !info.use_air && info.sl_fin {
                                let mut all_sub = zero.veq(zero);
                                for i in 0..n {
                                    all_sub = all_sub
                                        .vand(w.pz[i].vis_finite())
                                        .vand(w.r_v[i].vgt(tol12))
                                        .vand(w.pz[i].vadd(w.r_v[i]).vlt(setup.sl_v));
                                }
                                all_sub.movemask() == $all_mask
                            } else if info.use_air && info.sl_fin {
                                let mut all_air = zero.veq(zero);
                                for i in 0..n {
                                    all_air = all_air
                                        .vand(w.pz[i].vis_finite())
                                        .vand(w.pz[i].vsub(w.r_v[i]).vgt(setup.sl_v));
                                }
                                all_air.movemask() == $all_mask
                            } else {
                                false
                            };
                            if !fast_sub_ok {
                                let pz_fin = (0..n)
                                    .fold(one.veq(one), |acc, i| acc.vand(w.pz[i].vis_finite()));
                                if pz_fin.movemask() != $all_mask {
                                    return unsafe { $exit_vzu(Err(BatchFail::General)) };
                                }
                                for lane in 0..$lanes {
                                    let sea = setup.sea_arr[lane];
                                    for i in 0..n {
                                        let pz = w.pz[i].to_array()[lane];
                                        let r_i = w.r_v[i].to_array()[lane];
                                        if info.use_air {
                                            let is_a = (!sea.is_finite() && sea.is_sign_negative())
                                                || (sea.is_finite()
                                                    && !node_fully_submerged(pz, r_i, sea)
                                                    && (sea - pz) <= -r_i
                                                    && sphere_submerged_fraction(pz, r_i, sea) <= 0.0);
                                            if !is_a {
                                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                                            }
                                        } else {
                                            let is_s = node_fully_submerged(pz, r_i, sea)
                                                && sphere_submerged_fraction(pz, r_i, sea) >= 1.0;
                                            if !is_s {
                                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if !resolve_substep_tangents(n, hots[0], &colds, &br_refs, w) {
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
                        }
                        if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                            let now = std::time::Instant::now();
                            po[0] += now.saturating_duration_since(ts).as_nanos() as u64;
                            t_sub = Some(now);
                        }

                        if let Err(err) = web_mass_substep_v(n, info.n_webs, setup.rho_tri_pos_mask, setup.rho_tri_v, w) {
                            return unsafe { $exit_vzu(Err(err)) };
                        }

                        if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                            let now = std::time::Instant::now();
                            po[1] += now.saturating_duration_since(ts).as_nanos() as u64;
                            t_sub = Some(now);
                        }

                        web_aero_substep_v(
                            n,
                            info.n_webs,
                            setup.rho_tri_pos_mask,
                            setup.rho_tri_v,
                            setup.flow_vx,
                            setup.flow_vy,
                            setup.flow_vz,
                            inv_hv,
                            w,
                        );
                        if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                            let now = std::time::Instant::now();
                            po[2] += now.saturating_duration_since(ts).as_nanos() as u64;
                            t_sub = Some(now);
                        }
                    }

                    let saved_edge_cache_mask = w.edge_cache_mask;
                    let mut near_floor_v = zero.vgt(zero);
                    for i in 0..n {
                        w.old_px[i] = w.px[i];
                        w.old_py[i] = w.py[i];
                        w.old_pz[i] = w.pz[i];
                        if has_bounds && gz_fin {
                            let zf = w.z_floor[i];
                            near_floor_v = near_floor_v
                                .vor(zf.vis_finite().vand(w.old_pz[i].vle(zf.vadd(tol1e6))));
                        }
                    }
                    let near_floor_mask = near_floor_v.movemask();
                    if USE_PLANAR && near_floor_mask != 0 && near_floor_mask != $all_mask {
                        return unsafe { $exit_vzu(Err(BatchFail::General)) };
                    }

                    // Drag + gravity prediction.
                    if HAS_WEBS {
                        if let Err(err) = web_drag_predict_v(n, has_gravity, hv, h2v, setup.flow_vx, setup.flow_vy, setup.flow_vz, w) {
                            return unsafe { $exit_vzu(Err(err)) };
                        }
                    } else {
                        for j in 0..n {
                            let tx = w.tx[j];
                            let ty = w.ty[j];
                            let tz = w.tz[j];
                            let rx = w.vx[j].vsub(setup.flow_vx);
                            let ry = w.vy[j].vsub(setup.flow_vy);
                            let rz = w.vz[j].vsub(setup.flow_vz);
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
                            let sp_perp = if vp_pos.movemask() != 0 {
                                let safe_vp2 = <$vec_ty>::vselect(vp_pos, vp2, one);
                                <$vec_ty>::vselect(vp_pos, safe_vp2.vsqrt(), zero)
                            } else {
                                zero
                            };
                            let cq_par = w.half_q_par[j].vmul(sp_par);
                            let cq_perp = w.half_q_perp[j].vmul(sp_perp);
                            let q_par = w.m_par[j].vdiv(w.m_par[j].vadd(hv.vmul(cq_par)).vmax(tol18));
                            let q_perp = w.m_perp[j].vdiv(w.m_perp[j].vadd(hv.vmul(cq_perp)).vmax(tol18));
                            let s_par = w.m_par_ib[j].vmul(q_par);
                            let s_perp = w.m_perp_ia[j].vmul(q_perp);
                            if has_gravity {
                                let wf = weff_apply::<false>(w, j, [zero, zero, w.net_g[j]]);
                                w.dpf_x[j] = hv
                                    .vmul(setup.flow_vx.vadd(vpx.vmul(s_par)).vadd(ppx.vmul(s_perp)))
                                    .vadd(h2v.vmul(wf[0]));
                                w.dpf_y[j] = hv
                                    .vmul(setup.flow_vy.vadd(vpy.vmul(s_par)).vadd(ppy.vmul(s_perp)))
                                    .vadd(h2v.vmul(wf[1]));
                                w.dpf_z[j] = hv
                                    .vmul(setup.flow_vz.vadd(vpz.vmul(s_par)).vadd(ppz.vmul(s_perp)))
                                    .vadd(h2v.vmul(wf[2]));
                            } else {
                                // Match scalar `h * (...) + h2 * 0.0` (+0.0 canonicalizes -0.0).
                                w.dpf_x[j] = hv
                                    .vmul(setup.flow_vx.vadd(vpx.vmul(s_par)).vadd(ppx.vmul(s_perp)))
                                    .vadd(zero);
                                w.dpf_y[j] = hv
                                    .vmul(setup.flow_vy.vadd(vpy.vmul(s_par)).vadd(ppy.vmul(s_perp)))
                                    .vadd(zero);
                                w.dpf_z[j] = hv
                                    .vmul(setup.flow_vz.vadd(vpz.vmul(s_par)).vadd(ppz.vmul(s_perp)))
                                    .vadd(zero);
                            }
                        }
                    }

                    let mut sub_gnd_v = near_floor_v;
                    let mut sub_gnd_mask = near_floor_mask;
                    if has_bounds && gz_fin && sub_gnd_mask != $all_mask {
                        let mut pred_gnd_v = zero.vgt(zero);
                        for i in 0..n {
                            let zf = w.z_floor[i];
                            pred_gnd_v = pred_gnd_v
                                .vor(zf.vis_finite().vand(w.old_pz[i].vadd(w.dpf_z[i]).vlt(zf)));
                        }
                        sub_gnd_v = sub_gnd_v.vor(pred_gnd_v);
                        sub_gnd_mask = sub_gnd_v.movemask();
                    }
                    if USE_PLANAR
                        && ((sub_gnd_mask != 0 && sub_gnd_mask != $all_mask)
                            || (sub_gnd_mask != 0 && info.has_cg_opt))
                    {
                        return unsafe { $exit_vzu(Err(BatchFail::General)) };
                    }
                    let mut dpf_raw_x = [zero; INLINE_NODES];
                    let mut dpf_raw_y = [zero; INLINE_NODES];
                    let mut dpf_raw_z = [zero; INLINE_NODES];
                    if USE_PLANAR && sub_gnd_mask == 0 && !info.has_cg_opt && has_bounds && gz_fin {
                        dpf_raw_x[..n].copy_from_slice(&w.dpf_x[..n]);
                        dpf_raw_y[..n].copy_from_slice(&w.dpf_y[..n]);
                        dpf_raw_z[..n].copy_from_slice(&w.dpf_z[..n]);
                    }

                    let plane_n = if sub_gnd_mask == 0 && USE_PLANAR {
                        let mut pn_out = core::mem::MaybeUninit::uninit();
                        if let Err(err) = apply_planar_substep(
                            n,
                            n_h,
                            info.has_cg_opt,
                            setup.inv_mt_v,
                            setup.e1_v,
                            setup.e2_v,
                            setup.n0_v,
                            &hots,
                            hh_slices[0],
                            &setup.inv_mts,
                            &br_refs,
                            w,
                            &mut pn_out,
                        ) {
                            return unsafe { $exit_vzu(Err(err)) };
                        }
                        unsafe { pn_out.assume_init() }
                    } else {
                        [zero, zero, one]
                    };

                    loop {
                    let any_sub_gnd = sub_gnd_mask != 0;
                    let sub_grounded_all = sub_gnd_mask == $all_mask;
                    if any_sub_gnd {
                        for i in 0..n {
                            let zf = w.z_floor[i];
                            let ok = sub_gnd_v
                                .vand(zf.vis_finite())
                                .vand(w.old_pz[i].vis_finite());
                            w.c0_n[i] = <$vec_ty>::vselect(
                                ok,
                                w.old_pz[i].vsub(zf).vmax(zero),
                                inf,
                            );
                        }
                    }

                    // Build compact AoS pre-partitioned edge, hinge, and strut constraints (`lam = zero`).
                    let mut n_gs_e = 0usize;
                    let mut n_jac_e = 0usize;
                    for i in 1..n {
                        let p = hots[0][i].parent;
                        if p == 255 {
                            continue;
                        }
                        let pi = usize::from(p);
                        let e_bit = 1u8 << i;
                        let (l, g) = if (w.edge_cache_mask & e_bit) != 0 {
                            (w.edge_l[i], [w.edge_ex[i], w.edge_ey[i], w.edge_ez[i]])
                        } else {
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
                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                            }
                            let l = l2.vsqrt();
                            let inv_l = one.vdiv(l);
                            w.edge_l[i] = l;
                            w.edge_inv_l[i] = inv_l;
                            w.edge_cache_mask |= e_bit;
                            (l, [dx[0].vmul(inv_l), dx[1].vmul(inv_l), dx[2].vmul(inv_l)])
                        };
                        let wv = weff_apply::<HAS_WEBS>(w, i, g);
                        let wu = weff_apply::<HAS_WEBS>(w, pi, g);
                        let den = dot3_v(g, wv).vadd(dot3_v(g, wu)).vadd(len_comp_v);
                        let den_mask = den.vgt(tol24).vand(den.vis_finite()).movemask();
                        if den_mask == 0 {
                            continue;
                        }
                        if den_mask != $all_mask {
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
                        }
                        let e = if has_hub_edges && w.e_src_is_jac[i] {
                            let slot = n_jac_e;
                            n_jac_e += 1;
                            &mut w.jac_edges[slot]
                        } else {
                            let slot = n_gs_e;
                            n_gs_e += 1;
                            &mut w.gs_edges[slot]
                        };
                        e.gx = g[0];
                        e.gy = g[1];
                        e.gz = g[2];
                        e.c0 = l.vsub(w.t_len[i]);
                        e.wux = wu[0];
                        e.wuy = wu[1];
                        e.wuz = wu[2];
                        e.wvx = wv[0];
                        e.wvy = wv[1];
                        e.wvz = wv[2];
                        e.inv_d = w.e_wj[i].vdiv(den);
                        e.half_inv_l = w.e_src_half_inv_l[i];
                        e.max_arc = w.e_src_max_arc[i];
                        e.lam = zero;
                        e.u = p;
                        e.v = i as u8;
                    }

                    let mut n_lh3 = 0usize;
                    let mut n_lh5 = 0usize;
                    let mut gs_h_ops_len = 0usize;
                    let mut jac_h_len = 0usize;
                    for idx in 0..n_h {
                        let hg0 = &hh_slices[0][idx];
                        let (a, b, c) = (
                            usize::from(hg0.a),
                            usize::from(hg0.b),
                            usize::from(hg0.c),
                        );
                        let comp = w.h_src_comp[idx];
                        let wj = w.h_wj[idx];
                        let is_jac = has_jacobi_hinges && w.h_src_is_jac[idx];

                        let (mut uv_opt, in_plane) = if !sub_grounded_all
                            && USE_PLANAR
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
                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                            }
                            (Some((u, v, u2, v2)), ip_mask == $all_mask)
                        } else {
                            (None, false)
                        };

                        let mut used_hd = false;
                        if !hg0.unsigned_3d && (!USE_PLANAR || !in_plane) {
                            let hf0 = &hf_slices[0][idx];
                            if w.h_well_sup[idx] || hf0.valid {
                                if !eval_hd_pair_and_push::<HAS_WEBS>(
                                    idx,
                                    a,
                                    b,
                                    c,
                                    hf0,
                                    comp,
                                    wj,
                                    is_jac,
                                    w,
                                    &mut n_lh5,
                                    &mut gs_h_ops_len,
                                    &mut jac_h_len,
                                ) {
                                    return unsafe { $exit_vzu(Err(BatchFail::General)) };
                                }
                                used_hd = true;
                            }
                        }
                        if !used_hd {
                            let mut h_out = core::mem::MaybeUninit::uninit();
                            let h_ok = if USE_PLANAR && !hg0.unsigned_3d && in_plane {
                                let (u, v, u2, v2) = uv_opt.take().unwrap();
                                if u2.vge(tol24)
                                    .vand(v2.vge(tol24))
                                    .vand(u2.vmul(v2).vge(<$vec_ty>::splat(1e-48)))
                                    .movemask()
                                    != $all_mask
                                {
                                    false
                                } else {
                                    let flip = dot3_v(w.hd_tail.as_deref().unwrap().h_nact[idx], plane_n).vlt(zero);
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
                                        &mut h_out,
                                    )
                                }
                            } else {
                                let (u, v) = if let Some((uu, vv, _, _)) = uv_opt {
                                    (uu, vv)
                                } else {
                                    (
                                        [
                                            w.old_px[a].vsub(w.old_px[b]),
                                            w.old_py[a].vsub(w.old_py[b]),
                                            w.old_pz[a].vsub(w.old_pz[b]),
                                        ],
                                        [
                                            w.old_px[c].vsub(w.old_px[b]),
                                            w.old_py[c].vsub(w.old_py[b]),
                                            w.old_pz[c].vsub(w.old_pz[b]),
                                        ],
                                    )
                                };
                                let tgt = if hg0.unsigned_3d {
                                    w.h_target[idx]
                                } else {
                                    w.h_target[idx].vabs()
                                };
                                eval_unsigned3d_hinge_v(u, v, tgt, &mut h_out)
                            };
                            if !h_ok {
                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                            }
                            let (err0, [ga, gb, gc]) = unsafe { h_out.assume_init() };
                            let wa = weff_apply::<HAS_WEBS>(w, a, ga);
                            let wb = weff_apply::<HAS_WEBS>(w, b, gb);
                            let wc = weff_apply::<HAS_WEBS>(w, c, gc);
                            let den = dot3_v(ga, wa)
                                .vadd(dot3_v(gb, wb))
                                .vadd(dot3_v(gc, wc))
                                .vadd(comp);
                            let den_mask = den.vgt(tol24).vand(den.vis_finite()).movemask();
                            if den_mask == 0 {
                                continue;
                            }
                            if den_mask != $all_mask {
                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                            }
                            let need_cap = err0.vabs().vgt(c020);
                            let has_cap = need_cap.movemask() != 0;
                            let lam_cap = if has_cap {
                                let mw2 = dot3_v(wa, wa)
                                    .vmax(dot3_v(wb, wb))
                                    .vmax(dot3_v(wc, wc))
                                    .vmax(tol30);
                                <$vec_ty>::vselect(need_cap, max_step.vdiv(mw2.vsqrt()), inf)
                            } else {
                                inf
                            };
                            let inv_d = wj.vdiv(den);
                            let all_active = inv_d.vgt(zero).movemask() == $all_mask;
                            let hr = &mut w.h_rows3[n_lh3];
                            hr.c0 = err0;
                            hr.inv_d = inv_d;
                            hr.comp = comp;
                            hr.lam_cap = lam_cap;
                            hr.lam = zero;
                            hr.gx = [ga[0], gb[0], gc[0]];
                            hr.gy = [ga[1], gb[1], gc[1]];
                            hr.gz = [ga[2], gb[2], gc[2]];
                            hr.wx = [wa[0], wb[0], wc[0]];
                            hr.wy = [wa[1], wb[1], wc[1]];
                            hr.wz = [wa[2], wb[2], wc[2]];
                            hr.nodes = [a as u8, b as u8, c as u8];
                            hr.has_cap = has_cap;
                            hr.all_active = all_active;
                            let op = n_lh3 as u8;
                            n_lh3 += 1;
                            if is_jac {
                                w.jac_h_pair[jac_h_len] = [op, 0xff];
                                jac_h_len += 1;
                            } else {
                                w.gs_h_ops[gs_h_ops_len] = op;
                                gs_h_ops_len += 1;
                            }
                        }
                    }

                    let mut n_gs_s = 0usize;
                    let mut n_jac_s = 0usize;
                    if n_struts > 0 {
                        for s_idx in 0..n_struts {
                            let (ui, vi) =
                                (usize::from(w.s_src_u[s_idx]), usize::from(w.s_src_v[s_idx]));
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
                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                            }
                            let l = l2.vsqrt();
                            let inv_l = one.vdiv(l);
                            let g = [dx[0].vmul(inv_l), dx[1].vmul(inv_l), dx[2].vmul(inv_l)];
                            let wv = weff_apply::<HAS_WEBS>(w, vi, g);
                            let wu = weff_apply::<HAS_WEBS>(w, ui, g);
                            let cs_comp = w.s_src_comp[s_idx];
                            let den = dot3_v(g, wv).vadd(dot3_v(g, wu)).vadd(cs_comp);
                            let den_mask = den.vgt(tol24).vand(den.vis_finite()).movemask();
                            if den_mask == 0 {
                                continue;
                            }
                            if den_mask != $all_mask {
                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                            }
                            let st = if has_jacobi_struts && w.s_src_is_jac[s_idx] {
                                let slot = n_jac_s;
                                n_jac_s += 1;
                                &mut w.jac_struts[slot]
                            } else {
                                let slot = n_gs_s;
                                n_gs_s += 1;
                                &mut w.gs_struts[slot]
                            };
                            st.gx = g[0];
                            st.gy = g[1];
                            st.gz = g[2];
                            st.c0 = l.vsub(w.s_tl[s_idx]);
                            st.comp = cs_comp;
                            st.wux = wu[0];
                            st.wuy = wu[1];
                            st.wuz = wu[2];
                            st.wvx = wv[0];
                            st.wvy = wv[1];
                            st.wvz = wv[2];
                            st.inv_d = w.s_wj[s_idx].vdiv(den);
                            st.half_inv_l = w.s_src_half_inv_l[s_idx];
                            st.max_arc = w.s_src_max_arc[s_idx];
                            st.lam = zero;
                            st.u = ui as u8;
                            st.v = vi as u8;
                        }
                    }

                    for i in 0..n {
                        w.dpx[i] = w.dpf_x[i];
                        w.dpy[i] = w.dpf_y[i];
                        w.dpz[i] = w.dpf_z[i];
                        if any_sub_gnd {
                            w.lam_n[i] = zero;
                            w.lam_tx[i] = zero;
                            w.lam_ty[i] = zero;
                        }
                    }
                    let has_row5 = n_lh5 > 0;
                    let has_struts = n_gs_s + n_jac_s > 0;

                    if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[3] += now.saturating_duration_since(ts).as_nanos() as u64;
                        t_sub = Some(now);
                    }

                    run_substep_sweeps::<HAS_WEBS, PROF>(
                        n,
                        n_gs_e,
                        n_jac_e,
                        n_gs_s,
                        n_jac_s,
                        gs_h_ops_len,
                        jac_h_len,
                        has_hub_edges,
                        has_jacobi_hinges,
                        has_jacobi_struts,
                        has_row5,
                        has_struts,
                        any_sub_gnd,
                        setup.all_mu_zero,
                        len_comp_v,
                        &setup.ground_mu_arr,
                        w,
                        prof_out.as_deref_mut(),
                    );

                    if PROF && HAS_WEBS {
                        t_sub = Some(std::time::Instant::now());
                    }

                    if any_sub_gnd {
                        if setup.all_mu_zero {
                            project_contact_mu0_v::<HAS_WEBS>(n, w);
                        } else {
                            project_contact_mu_pos_scalar::<HAS_WEBS>(
                                n,
                                true,
                                &setup.ground_mu_arr,
                                w,
                            );
                        }
                    }

                    let mut sub_fn = zero;
                    let mut induced_new_v = zero.vgt(zero);
                    let check_induced = sub_gnd_mask != $all_mask && has_bounds && gz_fin;
                    let check_breach_here = !HAS_WEBS && info.check_breach;
                    let mut breach_any = false;
                    let mut all_ok_v = zero.vle(zero);
                    let max_d2 = <$vec_ty>::splat(0.00015625);
                    for i in 0..n {
                        let old_pxi = w.old_px[i];
                        let old_pyi = w.old_py[i];
                        let old_pzi = w.old_pz[i];
                        let pxi = old_pxi.vadd(w.dpx[i]);
                        let pyi = old_pyi.vadd(w.dpy[i]);
                        let pzi = old_pzi.vadd(w.dpz[i]);
                        w.px[i] = pxi;
                        w.py[i] = pyi;
                        w.pz[i] = pzi;
                        if any_sub_gnd {
                            sub_fn = sub_fn.vadd(w.lam_n[i].vmul(inv_h2v));
                        }
                        if pzi.vis_finite().movemask() != $all_mask {
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
                        }
                        if check_induced {
                            let zf = w.z_floor[i];
                            let ind_i = zf.vis_finite().vand(
                                pzi.vlt(zf)
                                    .vor(old_pzi.vis_finite().vand(old_pzi.vlt(zf))),
                            );
                            induced_new_v = induced_new_v.vor(sub_gnd_v.vandnot(ind_i));
                        }
                        if check_breach_here {
                            let zc = w.z_ceil[i];
                            let breach = pzi
                                .vgt(zc)
                                .vor(old_pzi.vis_finite().vand(old_pzi.vgt(zc)))
                                .vor(setup.sl_v.vsub(pzi).vlt(w.r_v[i]))
                                .vor(pzi.vadd(w.r_v[i]).vgt(setup.sl_v));
                            if breach.movemask() != 0 {
                                breach_any = true;
                            }
                        }
                        let dx = pxi.vsub(old_pxi);
                        let dy = pyi.vsub(old_pyi);
                        let dz = pzi.vsub(old_pzi);
                        let d2 = dot3_v([dx, dy, dz], [dx, dy, dz]);
                        all_ok_v = all_ok_v.vand(d2.vle(max_d2));
                        w.vx[i] = dx.vmul(inv_hv);
                        w.vy[i] = dy.vmul(inv_hv);
                        w.vz[i] = dz.vmul(inv_hv);
                    }
                    let induced_new_mask = induced_new_v.movemask();
                    if induced_new_mask == 0 {
                        if breach_any {
                            return unsafe { $exit_vzu(Err(BatchFail::Breach)) };
                        }
                        if all_ok_v.movemask() != $all_mask {
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
                        }
                        last_normal = sub_fn;
                        break;
                    }
                    if USE_PLANAR && (info.has_cg_opt || induced_new_mask != $all_mask) {
                        return unsafe { $exit_vzu(Err(BatchFail::General)) };
                    }
                    if USE_PLANAR {
                        w.dpf_x[..n].copy_from_slice(&dpf_raw_x[..n]);
                        w.dpf_y[..n].copy_from_slice(&dpf_raw_y[..n]);
                        w.dpf_z[..n].copy_from_slice(&dpf_raw_z[..n]);
                    }
                    w.edge_cache_mask = saved_edge_cache_mask;
                    sub_gnd_v = sub_gnd_v.vor(induced_new_v);
                    sub_gnd_mask = sub_gnd_v.movemask();
                    }

                    if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                        po[8] += ts.elapsed().as_nanos() as u64;
                    }
                }

                let t_fin0 = if PROF && HAS_WEBS {
                    Some(std::time::Instant::now())
                } else {
                    None
                };

                let res = if !any_hydro {
                    let ln_arr = last_normal.to_array();
                    $non_hydro_fin::<USE_PLANAR>(
                        n,
                        has_gravity,
                        setup.const_buoy_arr,
                        ln_arr,
                        setup.bx_v,
                        setup.by_v,
                        setup.bz_v,
                        setup.inv_mt_v,
                        &setup.rest_fwds,
                        w,
                        ms,
                        out_res,
                    );
                    Ok(())
                } else {
                    finish_hydro_commit(
                        n,
                        HAS_WEBS,
                        info.check_breach,
                        any_hydro,
                        has_gravity,
                        &setup.const_buoy_arr,
                        last_normal,
                        setup.bx_v,
                        setup.by_v,
                        setup.bz_v,
                        &setup.inv_mts,
                        &setup.rest_fwds,
                        &setup.gz_arr,
                        &setup.sea_arr,
                        w,
                        ms,
                        out_res,
                    )
                };
                if let (Some(tf), Some(ref mut po)) = (t_fin0, prof_out) {
                    po[8] += tf.elapsed().as_nanos() as u64;
                }
                unsafe { $vzu_ptr_with(out_res.as_ptr(), res) }
            }
        }
    };
}

fn alloc_zeroed_pair_scratch() -> Box<Proto3Scratch<F64x2, 2>> {
    let layout = std::alloc::Layout::new::<Proto3Scratch<F64x2, 2>>();
    debug_assert!(layout.size() > 0);
    // SAFETY: `Proto3Scratch<F64x2, 2>` consists strictly of zero-valid POD (`F64x2`, primitives,
    // `bool` where `false` == 0, and fixed arrays thereof), and `hd_tail` is explicitly written `None`.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Proto3Scratch<F64x2, 2> };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    unsafe {
        core::ptr::write(&raw mut (*ptr).work.hd_tail, None);
        Box::from_raw(ptr)
    }
}

thread_local! {
    static PROTO3_PAIR_SCRATCH: std::cell::RefCell<Box<Proto3Scratch<F64x2, 2>>> =
        std::cell::RefCell::new(alloc_zeroed_pair_scratch());
}

#[cfg(target_arch = "x86_64")]
define_proto3_backend!(
    mod avx2_backend,
    "sysv64-unwind",
    F64x4,
    4,
    15,
    pack_f64x4,
    atan_01_f64x4,
    atan2_f64x4,
    finish_non_hydro_avx2,
    crate::simd4::exit_vzeroupper_win64,
    crate::simd4::vzeroupper_before_ret_win64,
    crate::simd4::vzeroupper_after_ptr_win64,
    crate::simd4::vzeroupper_after_ptr_with_win64,
    #[target_feature(enable = "avx2")]
);

define_proto3_backend!(
    mod sse2_backend,
    "Rust",
    F64x2,
    2,
    3,
    pack_f64x2,
    atan_01_f64x2,
    atan2_f64x2,
    finish_non_hydro_sse2,
    super::noop_exit_vzu,
    super::noop_vzu_ret,
    super::noop_vzu_ptr,
    super::noop_vzu_ptr_with,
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
    let mut wp_buf = [0u64; 9];
    let prof_arg = if scratch.prof_enabled && info.has_webs {
        Some(&mut wp_buf)
    } else {
        None
    };
    let mut out = [([0.0; 3], None, 0.0, 0.0, 0.0); 4];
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
            prof_arg,
            &mut out,
        )
    };
    if scratch.prof_enabled && info.has_webs {
        scratch.web_prof.tan_ns += wp_buf[0];
        scratch.web_prof.mass_ns += wp_buf[1];
        scratch.web_prof.aero_ns += wp_buf[2];
        scratch.web_prof.rft_ns += wp_buf[3];
        scratch.web_prof.sgs_edge_ns += wp_buf[4];
        scratch.web_prof.sgs_hgs_ns += wp_buf[5];
        scratch.web_prof.sgs_hjac_ns += wp_buf[6];
        scratch.web_prof.sgs_strut_ns += wp_buf[7];
        scratch.web_prof.fin_ns += wp_buf[8];
    }
    if res.is_ok() {
        scratch.hinge_mode_quads[info.hm_bucket] += 1;
    }
    res.map(|()| out)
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
    let mut out = [([0.0; 3], None, 0.0, 0.0, 0.0); 2];
    let ok = PROTO3_PAIR_SCRATCH.with(|cell| {
        let mut work = cell.borrow_mut();
        sse2_backend::step_batch_inner(
            &info, &mut ms, &gs, &cpgs, &scales, &turns, &envs, &mut work, None, &mut out,
        )
        .is_ok()
    });
    ok.then_some((out[0], out[1]))
}
