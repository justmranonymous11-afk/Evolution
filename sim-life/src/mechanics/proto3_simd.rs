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

#[inline(always)]
fn sincos_sym_f64x2(x: F64x2) -> (F64x2, F64x2) {
    let a = x.to_array();
    let (s0, c0) = libm::sincos(a[0]);
    let (s1, c1) = libm::sincos(a[1]);
    (F64x2::new(s0, s1), F64x2::new(c0, c1))
}

#[inline(always)]
fn cos_sym_f64x2(x: F64x2) -> F64x2 {
    let a = x.to_array();
    F64x2::new(libm::cos(a[0]), libm::cos(a[1]))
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

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn sincos_sym_f64x4_out(
    x: &F64x4,
    out: &mut core::mem::MaybeUninit<(F64x4, F64x4)>,
) {
    out.write(crate::simd4_math::sincos_sym_x4_exact(*x));
    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
}

#[inline(always)]
unsafe fn sincos_sym_f64x2_out(
    x: &F64x2,
    out: &mut core::mem::MaybeUninit<(F64x2, F64x2)>,
) {
    out.write(sincos_sym_f64x2(*x));
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(improper_ctypes_definitions)]
unsafe extern "sysv64-unwind" fn cos_sym_f64x4_out(
    x: &F64x4,
    out: &mut core::mem::MaybeUninit<F64x4>,
) {
    out.write(crate::simd4_math::cos_sym_x4_exact(*x));
    crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
}

#[inline(always)]
unsafe fn cos_sym_f64x2_out(x: &F64x2, out: &mut core::mem::MaybeUninit<F64x2>) {
    out.write(cos_sym_f64x2(*x));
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
pub(in crate::mechanics) struct Proto3HdPlanarTail<V: Copy, const LANES: usize> {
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
pub(in crate::mechanics) struct Proto3Work<V: Copy, const LANES: usize> {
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
    edge_cache_mask: NodeMask,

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
    web_mass_sum: [V; INLINE_WEBS],
    web_nx: [V; INLINE_WEBS],
    web_ny: [V; INLINE_WEBS],
    web_nz: [V; INLINE_WEBS],
    web_a: [u8; INLINE_WEBS],
    web_b: [u8; INLINE_WEBS],
    web_c: [u8; INLINE_WEBS],
    web_active: [bool; INLINE_WEBS],

    // 5. Cold HD / planar tail (lazily allocated; untouched for unsigned_3d hinges).
    pub(in crate::mechanics) hd_tail: Option<Box<Proto3HdPlanarTail<V, LANES>>>,
    audit_grad_ok: bool,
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
            web_mass_sum: [V::default(); INLINE_WEBS],
            web_nx: [V::default(); INLINE_WEBS],
            web_ny: [V::default(); INLINE_WEBS],
            web_nz: [V::default(); INLINE_WEBS],
            web_a: [0; INLINE_WEBS],
            web_b: [0; INLINE_WEBS],
            web_c: [0; INLINE_WEBS],
            web_active: [false; INLINE_WEBS],

            hd_tail: None,
            audit_grad_ok: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(in crate::mechanics) struct Proto3BatchSetup<V, const LANES: usize> {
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
pub(in crate::mechanics) struct Proto3Scratch<V: Copy, const LANES: usize> {
    pub(in crate::mechanics) work: Proto3Work<V, LANES>,
    pub(in crate::mechanics) setup: Proto3BatchSetup<V, LANES>,
    pub(in crate::mechanics) audited_hits: u64,
    pub(in crate::mechanics) audited_budget_fallbacks: u64,
    pub(in crate::mechanics) audited_other_fallbacks: u64,
    pub(in crate::mechanics) audited_internal_replays: u64,
    pub(in crate::mechanics) audited_leg_oct_hits: u64,
    pub(in crate::mechanics) audited_leg_oct_budget_fallbacks: u64,
    pub(in crate::mechanics) audited_leg_oct_other_fallbacks: u64,
    pub(in crate::mechanics) leg_diag_enabled: bool,
    pub(in crate::mechanics) leg_budget_rej_popcount: [u64; 9],
    pub(in crate::mechanics) leg_scalar_fb_ns: u64,
    pub(in crate::mechanics) leg_rest_targets_dirty: [bool; 2],
    #[cfg(target_arch = "x86_64")]
    pub(in crate::mechanics) leg_audit_in: super::legged_oct_avx2::LeggedOctAuditInputs,
}

#[cfg(target_arch = "x86_64")]
pub(in crate::mechanics) type Proto3QuadScratch = Proto3Scratch<F64x4, 4>;


#[derive(Clone, Debug)]
struct Proto3AuditBuf<const LANES: usize> {
    cand_hinge_target: [[f64; MAX_PAIR_HINGES]; LANES],
    cand_hydro_target: [[f64; INLINE_NODES]; LANES],
    budget_j: [f64; LANES],
    clamped: [bool; LANES],
    nonfinite: [bool; LANES],
    any_changed_mask: u8,
    fast_ledger_ok: bool,
    act_work_pos_j: [f64; LANES],
    act_work_net_j: [f64; LANES],
    substep_work_pos_j: [f64; LANES],
    substep_work_net_j: [f64; LANES],
    run_hydro_u_v: [[f64; LANES]; INLINE_NODES],
    run_hinge_u_v: [[f64; LANES]; MAX_PAIR_HINGES],
    run_strut_u_v: [[f64; LANES]; INLINE_STRUTS],
    stage_edge_f_v: [[f64; LANES]; INLINE_NODES],
    stage_edge_u_v: [[f64; LANES]; INLINE_NODES],
    stage_hydro_f_v: [[f64; LANES]; INLINE_NODES],
    stage_hydro_u_v: [[f64; LANES]; INLINE_NODES],
    stage_hinge_f0_v: [[f64; LANES]; MAX_PAIR_HINGES],
    stage_hinge_f1_v: [[f64; LANES]; MAX_PAIR_HINGES],
    stage_hinge_u_v: [[f64; LANES]; MAX_PAIR_HINGES],
    stage_strut_f_v: [[f64; LANES]; INLINE_STRUTS],
    stage_strut_u_v: [[f64; LANES]; INLINE_STRUTS],
    h3_src: [u8; MAX_PAIR_HINGES],
    h5_pair_src: [u8; MAX_PAIR_HINGES],
    gs_s_src: [u8; INLINE_STRUTS],
    jac_s_src: [u8; INLINE_STRUTS],
    h3_planar_phi: [[f64; LANES]; MAX_PAIR_HINGES],
    h3_planar_valid_mask: HingeMask,
    is_hydro_bits: [u8; INLINE_NODES],
}

fn alloc_zeroed_audit_buf<const LANES: usize>() -> Box<Proto3AuditBuf<LANES>> {
    let layout = std::alloc::Layout::new::<Proto3AuditBuf<LANES>>();
    // SAFETY: `Proto3AuditBuf<LANES>` contains strictly zero-valid POD primitives and fixed arrays.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Proto3AuditBuf<LANES> };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    unsafe { Box::from_raw(ptr) }
}

#[cold]
#[inline(never)]
fn ensure_and_reconcile_actuator_energy_cold(m: &mut Mechanics, enforce_budget: bool) {
    let Mechanics {
        cache,
        actuator_energy,
        ..
    } = m;
    let c_ref = cache.as_deref().unwrap();
    if let Some(st) = actuator_energy.as_deref_mut() {
        Mechanics::reconcile_state_with_cache(c_ref, st, enforce_budget);
    } else {
        *actuator_energy = Some(Mechanics::init_actuator_energy_for_cache(
            c_ref,
            enforce_budget,
        ));
    }
}

thread_local! {
    static PROTO3_PAIR_AUDIT: std::cell::RefCell<Box<Proto3AuditBuf<2>>> =
        std::cell::RefCell::new(alloc_zeroed_audit_buf::<2>());
    #[cfg(target_arch = "x86_64")]
    static PROTO3_QUAD_AUDIT: std::cell::RefCell<Box<Proto3AuditBuf<4>>> =
        std::cell::RefCell::new(alloc_zeroed_audit_buf::<4>());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    prevalidate_batch_with_hint(ms, gs, envs, false)
}

fn prevalidate_batch_with_hint<const LANES: usize>(
    ms: &mut [&mut Mechanics; LANES],
    gs: &[&Graph; LANES],
    envs: &[&StepEnv; LANES],
    all_sub_hint: bool,
) -> Option<PrecheckedBatch> {
    let res = prevalidate_batch_core(ms, gs, envs, all_sub_hint);
    #[cfg(debug_assertions)]
    if all_sub_hint {
        let full_res = prevalidate_batch_core(ms, gs, envs, false);
        debug_assert_eq!(res, full_res);
    }
    res
}

fn prevalidate_batch_core<const LANES: usize>(
    ms: &mut [&mut Mechanics; LANES],
    gs: &[&Graph; LANES],
    envs: &[&StepEnv; LANES],
    all_sub_hint: bool,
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
        let use_sub_fast = all_sub_hint
            && has_gravity
            && gz_fin
            && sl_fin
            && (0..LANES).all(|lane| {
                let env = envs[lane];
                env.ground_mu == 0.0
                    && env.water.rho > 0.0
                    && env.ground_z_m < env.sea_level_m
            });
        let (dw_all, use_air) = if use_sub_fast {
            (false, false)
        } else {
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
            (dw_all, use_air)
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

    let use_sub_fast = all_sub_hint
        && has_gravity
        && gz_fin
        && sl_fin
        && (0..LANES).all(|lane| {
            let env = envs[lane];
            let cl = ms[lane].cache.as_deref().unwrap();
            let df = &ms[lane].dispatch_fast;
            env.ground_mu == 0.0
                && env.ground_z_m < env.sea_level_m
                && df.key == cl.key
                && (df.pel_flags & (8 | 16)) != 0
                && (env.ground_z_m + 2.0 * df.max_r0 + 1e-9) < env.sea_level_m
        });
    let use_air = if use_sub_fast {
        false
    } else {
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
        if sub_all && !air_all {
            false
        } else if air_all && !sub_all {
            true
        } else {
            return None;
        }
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

/// Fast-path 4-wide AVX2 hydro radius update + `finish_quad_epilogue_x4` for unpinned same-node quads.
/// Returns `Ok(true)` on full commit, `Ok(false)` without mutating `ms` if cold fallback is required.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
extern "sysv64-unwind" fn try_finish_hydro_avx2<const HAS_WEBS: bool, const USE_PLANAR: bool>(
    n: usize,
    check_breach: bool,
    has_gravity: bool,
    const_buoy_arr: &[f64; 4],
    ln_arr: &[f64; 4],
    bx_v: F64x4,
    by_v: F64x4,
    bz_v: F64x4,
    inv_mt_v: F64x4,
    rest_fwds: &[f64; 4],
    gz_arr: &[f64; 4],
    sea_arr: &[f64; 4],
    w: &Proto3Work<F64x4, 4>,
    ms: &mut [&mut Mechanics; 4],
    out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); 4],
) -> bool {
    let zero = F64x4::splat(0.0);
    let tol12 = F64x4::splat(1e-12);
    let tol18 = F64x4::splat(1e-18);
    let gz_fin = gz_arr[0].is_finite();
    let gz_v = F64x4::load_unaligned(gz_arr);
    let sl_v = F64x4::load_unaligned(sea_arr);
    let sl_fin = sea_arr[0].is_finite();
    if gz_arr[1].is_finite() != gz_fin
        || gz_arr[2].is_finite() != gz_fin
        || gz_arr[3].is_finite() != gz_fin
        || sea_arr[1].is_finite() != sl_fin
        || sea_arr[2].is_finite() != sl_fin
        || sea_arr[3].is_finite() != sl_fin
    {
        return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
    }
    let all_same_nodes = {
        let c0 = ms[0].cache.as_deref().unwrap();
        let c1 = ms[1].cache.as_deref().unwrap();
        let c2 = ms[2].cache.as_deref().unwrap();
        let c3 = ms[3].cache.as_deref().unwrap();
        std::sync::Arc::ptr_eq(&c0.nodes, &c1.nodes)
            && std::sync::Arc::ptr_eq(&c0.nodes, &c2.nodes)
            && std::sync::Arc::ptr_eq(&c0.nodes, &c3.nodes)
    };
    if !all_same_nodes || n == 0 {
        return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
    }
    let c0 = ms[0].cache.as_deref().unwrap();
    let hot0 = c0.hot_nodes_slice();
    let cold0 = c0.cold_nodes_slice();
    if hot0.len() < n || cold0.len() < n {
        return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
    }
    let mut new_r = [zero; INLINE_NODES];
    for i in 0..n {
        if w.mi[i].vgt(zero).vand(w.mi[i].vis_finite()).movemask() != 15 {
            return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
        }
        let hn = &hot0[i];
        let cn = &cold0[i];
        if !hn.is_hydro {
            if gz_fin {
                let z_fl = gz_v.vadd(F64x4::splat(cn.r0));
                if w.pz[i].vge(z_fl).movemask() != 15 {
                    return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
                }
            }
            continue;
        }
        let p = hn.parent;
        if p == 255 || usize::from(p) >= n || usize::from(p) == i || cn.rest_len <= 1e-9 {
            return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
        }
        let pi = usize::from(p);
        let dx = w.px[i].vsub(w.px[pi]);
        let dy = w.py[i].vsub(w.py[pi]);
        let dz = w.pz[i].vsub(w.pz[pi]);
        let dx_xy2 = dx.vmul(dx).vadd(dy.vmul(dy));
        let l_geom = dx_xy2.vadd(dz.vmul(dz)).vsqrt();
        if l_geom.vgt(tol18).vand(l_geom.vis_finite()).movemask() != 15 {
            return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
        }
        let r0 = cn.r0;
        let r_lo = 0.5 * r0;
        let r_hi = 1.8 * r0;
        let r_free = F64x4::splat(r0)
            .vmul(F64x4::splat(cn.rest_len).vdiv(l_geom).vsqrt())
            .vmax(F64x4::splat(r_lo))
            .vmin(F64x4::splat(r_hi));
        if gz_fin {
            let z_fl = gz_v.vadd(r_free);
            if w.pz[i].vge(z_fl).movemask() != 15 {
                return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
            }
        }
        let l_min = (r0 * r0 * cn.rest_len) / (r_hi * r_hi);
        let l_max = (r0 * r0 * cn.rest_len) / (r_lo * r_lo);
        let lo_lim = F64x4::splat(l_min * (1.0 - 1.0e-14));
        let hi_lim = F64x4::splat(l_max * (1.0 + 1.0e-14));
        if l_geom.vge(lo_lim).vand(l_geom.vle(hi_lim)).movemask() != 15 {
            return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
        }
        if !HAS_WEBS && check_breach && sl_fin {
            let top = w.pz[i].vadd(r_free);
            let sub_ok = w.pz[i].vis_finite()
                .vand(r_free.vgt(tol12))
                .vand(top.vis_finite())
                .vand(top.vlt(sl_v));
            if sub_ok.movemask() != 15 {
                return unsafe { crate::simd4::exit_vzeroupper_win64(false) };
            }
        }
        new_r[i] = r_free;
    }

    let is_hydro_flags: [bool; INLINE_NODES] =
        std::array::from_fn(|i| i < n && hot0[i].is_hydro);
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
        let (p0, v0, rad0) = (&mut m0.pos[..n], &mut m0.velocity[..n], &mut m0.radii[..n]);
        let (p1, v1, rad1) = (&mut m1.pos[..n], &mut m1.velocity[..n], &mut m1.radii[..n]);
        let (p2, v2, rad2) = (&mut m2.pos[..n], &mut m2.velocity[..n], &mut m2.radii[..n]);
        let (p3, v3, rad3) = (&mut m3.pos[..n], &mut m3.velocity[..n], &mut m3.radii[..n]);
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
            if is_hydro_flags[i] {
                let rs = new_r[i].to_array();
                rad0[i] = rs[0];
                rad1[i] = rs[1];
                rad2[i] = rs[2];
                rad3[i] = rs[3];
            }
        }
    }
    let Mechanics { cache: c0, cached_rot: cr0, radii: r0, .. } = &mut **m0;
    let Mechanics { cache: c1, cached_rot: cr1, radii: r1, .. } = &mut **m1;
    let Mechanics { cache: c2, cached_rot: cr2, radii: r2, .. } = &mut **m2;
    let Mechanics { cache: c3, cached_rot: cr3, radii: r3, .. } = &mut **m3;
    Mechanics::finish_quad_epilogue_x4(
        n,
        true,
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
    unsafe { crate::simd4::vzeroupper_after_ptr_with_win64(out_res.as_ptr(), true) }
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
#[allow(clippy::too_many_arguments)]
fn try_finish_hydro_sse2_noop<const HAS_WEBS: bool, const USE_PLANAR: bool>(
    _n: usize,
    _check_breach: bool,
    _has_gravity: bool,
    _const_buoy_arr: &[f64; 2],
    _ln_arr: &[f64; 2],
    _bx_v: F64x2,
    _by_v: F64x2,
    _bz_v: F64x2,
    _inv_mt_v: F64x2,
    _rest_fwds: &[f64; 2],
    _gz_arr: &[f64; 2],
    _sea_arr: &[f64; 2],
    _w: &Proto3Work<F64x2, 2>,
    _ms: &mut [&mut Mechanics; 2],
    _out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); 2],
) -> bool {
    false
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
        $sincos_sym_out_fn:path,
        $cos_sym_out_fn:path,
        $non_hydro_fin:ident,
        $try_hydro_fin:ident,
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

            macro_rules! weff_apply_parts_val {
                ($has_webs:expr, $all_web_cov:expr, $has_web_node:expr, $weff_mat:expr, $tx_arr:expr, $ty_arr:expr, $tz_arr:expr, $inv_a_arr:expr, $d_inv_arr:expr, $i:expr, $g:expr) => {{
                    let g = $g;
                    let i = $i;
                    if $has_webs && ($all_web_cov || $has_web_node[i]) {
                        let m = &$weff_mat[i];
                        [
                            m[0].vmul(g[0]).vadd(m[1].vmul(g[1])).vadd(m[2].vmul(g[2])),
                            m[1].vmul(g[0]).vadd(m[3].vmul(g[1])).vadd(m[4].vmul(g[2])),
                            m[2].vmul(g[0]).vadd(m[4].vmul(g[1])).vadd(m[5].vmul(g[2])),
                        ]
                    } else {
                        let t = [$tx_arr[i], $ty_arr[i], $tz_arr[i]];
                        let k = $d_inv_arr[i].vmul(dot3_v(t, g));
                        let ia = $inv_a_arr[i];
                        [
                            ia.vmul(g[0]).vadd(k.vmul(t[0])),
                            ia.vmul(g[1]).vadd(k.vmul(t[1])),
                            ia.vmul(g[2]).vadd(k.vmul(t[2])),
                        ]
                    }
                }};
            }

            $(#[$tf_attr])*
            #[inline]
            fn weff_apply<const HAS_WEBS: bool, const ALL_WEB_COV: bool>(
                w: &Proto3Work<$vec_ty, $lanes>,
                i: usize,
                g: [$vec_ty; 3],
            ) -> [$vec_ty; 3] {
                weff_apply_parts_val!(
                    HAS_WEBS,
                    ALL_WEB_COV,
                    w.has_web_node,
                    w.weff_mat,
                    w.tx,
                    w.ty,
                    w.tz,
                    w.inv_a,
                    w.d_inv,
                    i,
                    g
                )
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

            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(improper_ctypes_definitions)]
            extern $abi fn montgomery_inv_slice(vals: &[$vec_ty], out: &mut [$vec_ty]) {
                let k = vals.len();
                assert!(k <= INLINE_NODES);
                if k > 0 {
                    let one = <$vec_ty>::splat(1.0);
                    if k == 1 {
                        out[0] = one.vdiv(vals[0]);
                    } else {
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
                    }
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

            macro_rules! resolve_substep_tangents_macro {
                ($n_in:expr, $hot0_in:expr, $colds_in:expr, $br_refs_in:expr, $w_in:expr) => {{
                    let n = $n_in;
                    let hot0: &[HotNode] = $hot0_in;
                    let colds: &[&[ColdNode]; $lanes] = $colds_in;
                    let br_refs: &[&Mat3; $lanes] = $br_refs_in;
                    let w: &mut Proto3Work<$vec_ty, $lanes> = $w_in;
                    assert!(n <= INLINE_NODES && hot0.len() >= n);
                    let n = n.min(INLINE_NODES);
                    w.edge_cache_mask = 0;
                    let zero = <$vec_ty>::splat(0.0);
                    let one = <$vec_ty>::splat(1.0);
                    let tol24 = <$vec_ty>::splat(1e-24);
                    let tol09 = <$vec_ty>::splat(0.09);
                    let half = <$vec_ty>::splat(0.5);
                    let z0 = core::hint::black_box(zero);
                    let n_acc = if WIDE_BODIES { n } else { INLINE_NODES };
                    for i in 0..n_acc {
                        w.accx[i] = z0;
                        w.accy[i] = z0;
                        w.accz[i] = z0;
                    }
                    let mut t_deg = [0u8; INLINE_NODES];
                    macro_rules! commit_edge_len {
                        ($ei:expr, $epi:expr, $edx:expr, $el:expr, $einv:expr) => {{
                            let e_i = ($ei) & NODE_IX;
                            let e_pi = ($epi) & NODE_IX;
                            let ex = $edx[0].vmul($einv);
                            let ey = $edx[1].vmul($einv);
                            let ez = $edx[2].vmul($einv);
                            w.edge_l[e_i] = $el;
                            w.edge_inv_l[e_i] = $einv;
                            w.edge_ex[e_i] = ex;
                            w.edge_ey[e_i] = ey;
                            w.edge_ez[e_i] = ez;
                            w.edge_cache_mask |= (1 as NodeMask) << e_i;
                            w.accx[e_i] = w.accx[e_i].vadd(ex);
                            w.accy[e_i] = w.accy[e_i].vadd(ey);
                            w.accz[e_i] = w.accz[e_i].vadd(ez);
                            t_deg[e_i] += 1;
                            w.accx[e_pi] = w.accx[e_pi].vadd(ex);
                            w.accy[e_pi] = w.accy[e_pi].vadd(ey);
                            w.accz[e_pi] = w.accz[e_pi].vadd(ez);
                            t_deg[e_pi] += 1;
                        }};
                    }
                    let mut staged: Option<(usize, usize, [$vec_ty; 3], $vec_ty)> = None;
                    for i in 1..n {
                        let p = hot0[i].parent;
                        if p == 255 {
                            continue;
                        }
                        let pi = usize::from(p) & NODE_IX;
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
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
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
                    let mut deg2_idx = [0usize; INLINE_NODES];
                    let mut deg2_safe = [zero; INLINE_NODES];
                    let mut deg2_ok = [zero; INLINE_NODES];
                    let mut deg2_len = 0usize;
                    for i in 0..n {
                        match t_deg[i] {
                            1 => {
                                w.tx[i] = w.accx[i];
                                w.ty[i] = w.accy[i];
                                w.tz[i] = w.accz[i];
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
                                    [w.accx[i], w.accy[i], w.accz[i]],
                                    [w.accx[i], w.accy[i], w.accz[i]],
                                );
                                let norm_ok = tn2.vgt(tol09);
                                let safe_tn2 = <$vec_ty>::vselect(norm_ok, tn2, one);
                                deg2_idx[deg2_len] = i;
                                deg2_safe[deg2_len] = safe_tn2;
                                deg2_ok[deg2_len] = norm_ok;
                                deg2_len += 1;
                            }
                        }
                    }
                    if deg2_len > 0 {
                        assert!(deg2_len <= INLINE_NODES);
                        let deg2_len = deg2_len.min(INLINE_NODES);
                        macro_rules! finish_deg2_node {
                            ($idx:expr, $inv_t:expr, $norm_ok:expr) => {{
                                let ii = ($idx) & NODE_IX;
                                let inv_t = $inv_t;
                                let norm_ok = $norm_ok;
                                let norm_x = w.accx[ii].vmul(inv_t);
                                let norm_y = w.accy[ii].vmul(inv_t);
                                let norm_z = w.accz[ii].vmul(inv_t);
                                if norm_ok.movemask() == $all_mask {
                                    w.tx[ii] = norm_x;
                                    w.ty[ii] = norm_y;
                                    w.tz[ii] = norm_z;
                                } else {
                                    let mut rr = [zero; 3];
                                    pack_rot_axis(ii, colds, br_refs, &mut rr);
                                    if hot0[ii].parent != 255
                                        && (w.edge_cache_mask & ((1 as NodeMask) << ii)) != 0
                                    {
                                        let ex = w.edge_ex[ii];
                                        let ey = w.edge_ey[ii];
                                        let ez = w.edge_ez[ii];
                                        let ed2 = dot3_v([ex, ey, ez], [ex, ey, ez]);
                                        let ed_ok = ed2.vgt(half);
                                        let fb_x = <$vec_ty>::vselect(ed_ok, ex, rr[0]);
                                        let fb_y = <$vec_ty>::vselect(ed_ok, ey, rr[1]);
                                        let fb_z = <$vec_ty>::vselect(ed_ok, ez, rr[2]);
                                        w.tx[ii] = <$vec_ty>::vselect(norm_ok, norm_x, fb_x);
                                        w.ty[ii] = <$vec_ty>::vselect(norm_ok, norm_y, fb_y);
                                        w.tz[ii] = <$vec_ty>::vselect(norm_ok, norm_z, fb_z);
                                    } else {
                                        w.tx[ii] = <$vec_ty>::vselect(norm_ok, norm_x, rr[0]);
                                        w.ty[ii] = <$vec_ty>::vselect(norm_ok, norm_y, rr[1]);
                                        w.tz[ii] = <$vec_ty>::vselect(norm_ok, norm_z, rr[2]);
                                    }
                                }
                            }};
                        }
                        let mut k = 0usize;
                        while k + 1 < deg2_len {
                            let sq0 = deg2_safe[k].vsqrt();
                            let sq1 = deg2_safe[k + 1].vsqrt();
                            let inv0 = one.vdiv(sq0);
                            let inv1 = one.vdiv(sq1);
                            finish_deg2_node!(deg2_idx[k], inv0, deg2_ok[k]);
                            finish_deg2_node!(deg2_idx[k + 1], inv1, deg2_ok[k + 1]);
                            k += 2;
                        }
                        if k < deg2_len {
                            let inv0 = one.vdiv(deg2_safe[k].vsqrt());
                            finish_deg2_node!(deg2_idx[k], inv0, deg2_ok[k]);
                        }
                    }
                }};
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
                out: &mut core::mem::MaybeUninit<($vec_ty, $vec_ty, [[$vec_ty; 3]; 3])>,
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
                out.write((err, phi, [g_a, g_b, g_c]));
                unsafe { $vzu_ptr_with(out.as_ptr(), true) }
            }

            macro_rules! eval_unsigned3d_hinge_macro {
                ($u_in:expr, $v_in:expr, $target_in:expr) => {{
                    let u: [$vec_ty; 3] = $u_in;
                    let v: [$vec_ty; 3] = $v_in;
                    let target: $vec_ty = $target_in;
                    let one = <$vec_ty>::splat(1.0);
                    let tol24 = <$vec_ty>::splat(1e-24);
                    let tol48 = <$vec_ty>::splat(1e-48);
                    let eps2 = <$vec_ty>::splat(UNSIGNED_REG_EPS2);

                    let u2 = dot3_v(u, u);
                    let v2 = dot3_v(v, v);
                    let u2v2 = u2.vmul(v2);
                    let ok = u2.vge(tol24).vand(v2.vge(tol24)).vand(u2v2.vge(tol48));
                    if ok.movemask() != $all_mask {
                        return unsafe { $exit_vzu(Err(BatchFail::General)) };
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
                    (err, [g_a, g_b, g_c])
                }};
            }

            macro_rules! hd_grad_dot_v {
                ($f:expr, $vh:expr, $fv:expr, $inv_lu:expr, $inv_lv:expr, $inv_p2:expr, $p1_div_p2:expr, $e1:expr, $e2:expr, $e3:expr) => {{
                    let f = $f;
                    let vh = $vh;
                    let fv = $fv;
                    let inv_lu = $inv_lu;
                    let inv_lv = $inv_lv;
                    let inv_p2 = $inv_p2;
                    let p1_div_p2 = $p1_div_p2;
                    let e1 = $e1;
                    let e2 = $e2;
                    let e3 = $e3;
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
                }};
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn eval_hd_pair_and_push_v<const HAS_WEBS: bool, const ALL_WEB_COV: bool>(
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
                    return unsafe { $vzu_ptr_with(w as *const _, false) };
                }
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);

                debug_assert!(
                    a < INLINE_NODES
                        && b < INLINE_NODES
                        && c < INLINE_NODES
                        && usize::from(hf0.d1) < INLINE_NODES
                        && usize::from(hf0.d2) < INLINE_NODES
                );
                let (a, b, c) = (a & NODE_IX, b & NODE_IX, c & NODE_IX);
                let (d1, d2) = (usize::from(hf0.d1) & NODE_IX, usize::from(hf0.d2) & NODE_IX);
                assert!(idx < MAX_PAIR_HINGES);
                let (e1, e2, e3, vh, inv_lu, inv_lv, inv_p2, p1_div_p2, ih, inv_4hc2, gd0) = {
                    let tol12_safe = <$vec_ty>::splat(2e-12);
                    let tol24 = <$vec_ty>::splat(1e-24);
                    let hd_p_hi = <$vec_ty>::splat(HD_P_SQ_HI);
                    let hd_p2_s_hi = <$vec_ty>::splat(HD_P2_S_HI);
                    let hd_anti_eps = <$vec_ty>::splat(HD_ANTI_EPS);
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
                    let p_sq = dot3_v(p, p);
                    let mut ok0 = p_sq.vis_finite().vand(p_sq.vgt(hd_p_hi));
                    let ue = usize::from(w.h_u_edge[idx]) & NODE_IX;
                    let ve = usize::from(w.h_v_edge[idx]) & NODE_IX;
                    let u_cached = (w.edge_cache_mask & ((1 as NodeMask) << ue)) != 0
                        && w.edge_l[ue].vge(tol12_safe).vand(w.edge_l[ue].vis_finite()).movemask() == $all_mask;
                    let v_cached = (w.edge_cache_mask & ((1 as NodeMask) << ve)) != 0
                        && w.edge_l[ve].vge(tol12_safe).vand(w.edge_l[ve].vis_finite()).movemask() == $all_mask;
                    let u2 = if u_cached {
                        zero
                    } else {
                        let u2 = dot3_v(u, u);
                        ok0 = ok0.vand(u2.vge(tol24)).vand(u2.vis_finite());
                        u2
                    };
                    let v2 = if v_cached {
                        zero
                    } else {
                        let v2 = dot3_v(v, v);
                        ok0 = ok0.vand(v2.vge(tol24)).vand(v2.vis_finite());
                        v2
                    };
                    if ok0.movemask() != $all_mask {
                        return unsafe { $vzu_ptr_with(w as *const _, false) };
                    }
                    let inv_lu = if u_cached || (w.edge_cache_mask & ((1 as NodeMask) << ue)) != 0 {
                        w.edge_inv_l[ue]
                    } else {
                        one.vdiv(u2.vsqrt())
                    };
                    let inv_lv = if v_cached || (w.edge_cache_mask & ((1 as NodeMask) << ve)) != 0 {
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
                        return unsafe { $vzu_ptr_with(w as *const _, false) };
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

                    let dstar = {
                        let ds_loc = if let Some(hd_ro) = w.hd_tail.as_deref() {
                            hd_ro.hd_dstar[idx]
                        } else {
                            w.ensure_hd_tail().hd_dstar[idx]
                        };
                        [
                            ds_loc[0].vmul(e1[0]).vadd(ds_loc[1].vmul(e2[0])).vadd(ds_loc[2].vmul(e3[0])),
                            ds_loc[0].vmul(e1[1]).vadd(ds_loc[1].vmul(e2[1])).vadd(ds_loc[2].vmul(e3[1])),
                            ds_loc[0].vmul(e1[2]).vadd(ds_loc[1].vmul(e2[2])).vadd(ds_loc[2].vmul(e3[2])),
                        ]
                    };
                    let c0 = dot3_v(vh, dstar);
                    let one_plus_c0 = one.vadd(c0);
                    let ok2 = one_plus_c0
                        .vgt(hd_anti_eps)
                        .vand(one_plus_c0.vis_finite());
                    if ok2.movemask() != $all_mask {
                        return unsafe { $vzu_ptr_with(w as *const _, false) };
                    }
                    let hc = <$vec_ty>::splat(0.5).vmul(one_plus_c0).vsqrt();
                    let ih = one.vdiv(hc);
                    let inv_4hc2 = <$vec_ty>::splat(0.25).vdiv(hc.vmul(hc));
                    let gd0 = hd_grad_dot_v!(dstar, vh, c0, inv_lu, inv_lv, inv_p2, p1_div_p2, e1, e2, e3);
                    (e1, e2, e3, vh, inv_lu, inv_lv, inv_p2, p1_div_p2, ih, inv_4hc2, gd0)
                };

                if w.hd_tail.is_none() {
                    let _ = w.ensure_hd_tail();
                }
                let Some(hd) = w.hd_tail.as_deref_mut() else {
                    return unsafe { $vzu_ptr_with(w as *const _, false) };
                };
                let s1 = *n_lh5;
                let s2 = s1 + 1;
                assert!(s2 < hd.h_rows5.len());
                let len = usize::from(hf0.dedup_len).min(5);

                macro_rules! eval_and_write_hd_row {
                    ($row_idx:expr, $loc:expr) => {{
                        let row = &mut hd.h_rows5[$row_idx];
                        let loc = $loc;
                        for k in 0..len {
                            row.gw[k][0] = zero;
                            row.gw[k][1] = zero;
                            row.gw[k][2] = zero;
                        }
                        let (c_val, d_sum, mw2) = {
                            let f = [
                                loc[0].vmul(e1[0]).vadd(loc[1].vmul(e2[0])).vadd(loc[2].vmul(e3[0])),
                                loc[0].vmul(e1[1]).vadd(loc[1].vmul(e2[1])).vadd(loc[2].vmul(e3[1])),
                                loc[0].vmul(e1[2]).vadd(loc[1].vmul(e2[2])).vadd(loc[2].vmul(e3[2])),
                            ];
                            let vt = dot3_v(vh, f);
                            let c_val = vt.vmul(ih);
                            let k_scale = c_val.vmul(inv_4hc2);
                            let gv = [
                                f[0].vsub(vt.vmul(vh[0])).vmul(inv_lv),
                                f[1].vsub(vt.vmul(vh[1])).vmul(inv_lv),
                                f[2].vsub(vt.vmul(vh[2])).vmul(inv_lv),
                            ];
                            let m = cross3_v(f, vh);
                            let m1 = dot3_v(m, e1);
                            let m2 = dot3_v(m, e2);
                            let m3 = dot3_v(m, e3);
                            let gu_e3 = m2.vadd(m1.vmul(p1_div_p2)).vmul(inv_lu);
                            let gu_e2 = m3.vneg().vmul(inv_lu);
                            let gu = [
                                gu_e3.vmul(e3[0]).vadd(gu_e2.vmul(e2[0])),
                                gu_e3.vmul(e3[1]).vadd(gu_e2.vmul(e2[1])),
                                gu_e3.vmul(e3[2]).vadd(gu_e2.vmul(e2[2])),
                            ];
                            macro_rules! accum_hd_slot {
                                ($s_idx:expr, $gvec:expr) => {{
                                    let dk = usize::from(hf0.slot_map[$s_idx]).min(4);
                                    let dst = &mut row.gw[dk];
                                    dst[0] = dst[0].vadd($gvec[0].vmul(ih).vsub(gd0[$s_idx][0].vmul(k_scale)));
                                    dst[1] = dst[1].vadd($gvec[1].vmul(ih).vsub(gd0[$s_idx][1].vmul(k_scale)));
                                    dst[2] = dst[2].vadd($gvec[2].vmul(ih).vsub(gd0[$s_idx][2].vmul(k_scale)));
                                }};
                            }
                            accum_hd_slot!(0, gu);
                            let gb = [
                                gu[0].vadd(gv[0]).vneg(),
                                gu[1].vadd(gv[1]).vneg(),
                                gu[2].vadd(gv[2]).vneg(),
                            ];
                            accum_hd_slot!(1, gb);
                            accum_hd_slot!(2, gv);
                            let gp_s = m1.vmul(inv_p2);
                            let gp = [gp_s.vmul(e3[0]), gp_s.vmul(e3[1]), gp_s.vmul(e3[2])];
                            accum_hd_slot!(3, gp);
                            let neg_gp = [gp[0].vneg(), gp[1].vneg(), gp[2].vneg()];
                            accum_hd_slot!(4, neg_gp);

                            let mut d_sum = comp;
                            let mut mw2 = zero;
                            for k in 0..len {
                                debug_assert!(usize::from(hf0.dedup_idx[k]) < INLINE_NODES);
                                let ni = usize::from(hf0.dedup_idx[k]) & NODE_IX;
                                let gk = [
                                    row.gw[k][0],
                                    row.gw[k][1],
                                    row.gw[k][2],
                                ];
                                let wk = weff_apply_parts_val!(
                                    HAS_WEBS, ALL_WEB_COV, w.has_web_node, w.weff_mat, w.tx, w.ty, w.tz, w.inv_a, w.d_inv, ni, gk
                                );
                                row.gw[k][3] = wk[0];
                                row.gw[k][4] = wk[1];
                                row.gw[k][5] = wk[2];
                                d_sum = d_sum.vadd(dot3_v(gk, wk));
                                let wn2 = dot3_v(wk, wk);
                                mw2 = <$vec_ty>::vselect(wn2.vgt(mw2), wn2, mw2);
                            }
                            (c_val, d_sum, mw2)
                        };
                        let tol24_row = <$vec_ty>::splat(1e-24);
                        let d_ok = d_sum.vgt(tol24_row).vand(d_sum.vis_finite());
                        let safe_d = <$vec_ty>::vselect(d_ok, d_sum, one);
                        let inv_d = <$vec_ty>::vselect(d_ok, wj.vdiv(safe_d), zero);
                        let c020 = <$vec_ty>::splat(0.20);
                        let inf = <$vec_ty>::splat(f64::INFINITY);
                        let cap_ok = c_val.vabs().vgt(c020).vand(mw2.vgt(zero));
                        let cap_m = cap_ok.movemask();
                        let lam_cap = if cap_m != 0 {
                            let max_step = <$vec_ty>::splat(0.006);
                            let safe_mw = <$vec_ty>::vselect(cap_ok, mw2, one);
                            <$vec_ty>::vselect(cap_ok, max_step.vdiv(safe_mw.vsqrt()), inf)
                        } else {
                            inf
                        };
                        let inv_act = inv_d.vgt(zero);
                        row.c0 = c_val;
                        row.inv_d = inv_d;
                        row.comp = comp;
                        row.lam_cap = lam_cap;
                        row.lam = zero;
                        row.nodes = hf0.dedup_idx;
                        row.len = hf0.dedup_len;
                        row.has_cap = cap_m != 0;
                        row.all_active = inv_act.movemask() == $all_mask;
                        inv_act
                    }};
                }

                let inv1_act = {
                    let tin_loc = hd.hd_tin[idx];
                    eval_and_write_hd_row!(s1, tin_loc)
                };
                let inv2_act = {
                    let t2_loc = hd.hd_t2[idx];
                    eval_and_write_hd_row!(s2, t2_loc)
                };

                let emit_mask = inv1_act.vor(inv2_act).movemask();
                if emit_mask == 0 {
                    return unsafe { $vzu_ptr_with(w as *const _, true) };
                }
                if emit_mask != $all_mask {
                    return unsafe { $vzu_ptr_with(w as *const _, false) };
                }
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
                    let u = usize::from(e.u) & NODE_IX;
                    let v = usize::from(e.v) & NODE_IX;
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
                    let u = usize::from(s.u) & NODE_IX;
                    let v = usize::from(s.v) & NODE_IX;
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

            macro_rules! solve_hinge_row3_parts {
                ($idx:expr, $do_jac:expr, $h_rows3:expr, $dpx:expr, $dpy:expr, $dpz:expr, $accx:expr, $accy:expr, $accz:expr) => {
                    'row: {
                        let zero = <$vec_ty>::splat(0.0);
                        let r = &mut $h_rows3[$idx];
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
                        let n0 = usize::from(r.nodes[0]) & NODE_IX;
                        let n1 = usize::from(r.nodes[1]) & NODE_IX;
                        let n2 = usize::from(r.nodes[2]) & NODE_IX;
                        debug_assert!(n0 != n1 && n1 != n2 && n0 != n2);
                        let mut c = r.c0;
                        c = c.vadd(dot3_v([r.gx[0], r.gy[0], r.gz[0]], [$dpx[n0], $dpy[n0], $dpz[n0]]));
                        c = c.vadd(dot3_v([r.gx[1], r.gy[1], r.gz[1]], [$dpx[n1], $dpy[n1], $dpz[n1]]));
                        c = c.vadd(dot3_v([r.gx[2], r.gy[2], r.gz[2]], [$dpx[n2], $dpy[n2], $dpz[n2]]));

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
                                $accx[n0] = $accx[n0].vadd(dl.vmul(r.wx[0]));
                                $accy[n0] = $accy[n0].vadd(dl.vmul(r.wy[0]));
                                $accz[n0] = $accz[n0].vadd(dl.vmul(r.wz[0]));
                                $accx[n1] = $accx[n1].vadd(dl.vmul(r.wx[1]));
                                $accy[n1] = $accy[n1].vadd(dl.vmul(r.wy[1]));
                                $accz[n1] = $accz[n1].vadd(dl.vmul(r.wz[1]));
                                $accx[n2] = $accx[n2].vadd(dl.vmul(r.wx[2]));
                                $accy[n2] = $accy[n2].vadd(dl.vmul(r.wy[2]));
                                $accz[n2] = $accz[n2].vadd(dl.vmul(r.wz[2]));
                            } else {
                                $dpx[n0] = $dpx[n0].vadd(dl.vmul(r.wx[0]));
                                $dpy[n0] = $dpy[n0].vadd(dl.vmul(r.wy[0]));
                                $dpz[n0] = $dpz[n0].vadd(dl.vmul(r.wz[0]));
                                $dpx[n1] = $dpx[n1].vadd(dl.vmul(r.wx[1]));
                                $dpy[n1] = $dpy[n1].vadd(dl.vmul(r.wy[1]));
                                $dpz[n1] = $dpz[n1].vadd(dl.vmul(r.wz[1]));
                                $dpx[n2] = $dpx[n2].vadd(dl.vmul(r.wx[2]));
                                $dpy[n2] = $dpy[n2].vadd(dl.vmul(r.wy[2]));
                                $dpz[n2] = $dpz[n2].vadd(dl.vmul(r.wz[2]));
                            }
                        } else if $do_jac {
                            $accx[n0] = <$vec_ty>::vselect(upd, $accx[n0].vadd(dl.vmul(r.wx[0])), $accx[n0]);
                            $accy[n0] = <$vec_ty>::vselect(upd, $accy[n0].vadd(dl.vmul(r.wy[0])), $accy[n0]);
                            $accz[n0] = <$vec_ty>::vselect(upd, $accz[n0].vadd(dl.vmul(r.wz[0])), $accz[n0]);
                            $accx[n1] = <$vec_ty>::vselect(upd, $accx[n1].vadd(dl.vmul(r.wx[1])), $accx[n1]);
                            $accy[n1] = <$vec_ty>::vselect(upd, $accy[n1].vadd(dl.vmul(r.wy[1])), $accy[n1]);
                            $accz[n1] = <$vec_ty>::vselect(upd, $accz[n1].vadd(dl.vmul(r.wz[1])), $accz[n1]);
                            $accx[n2] = <$vec_ty>::vselect(upd, $accx[n2].vadd(dl.vmul(r.wx[2])), $accx[n2]);
                            $accy[n2] = <$vec_ty>::vselect(upd, $accy[n2].vadd(dl.vmul(r.wy[2])), $accy[n2]);
                            $accz[n2] = <$vec_ty>::vselect(upd, $accz[n2].vadd(dl.vmul(r.wz[2])), $accz[n2]);
                        } else {
                            $dpx[n0] = <$vec_ty>::vselect(upd, $dpx[n0].vadd(dl.vmul(r.wx[0])), $dpx[n0]);
                            $dpy[n0] = <$vec_ty>::vselect(upd, $dpy[n0].vadd(dl.vmul(r.wy[0])), $dpy[n0]);
                            $dpz[n0] = <$vec_ty>::vselect(upd, $dpz[n0].vadd(dl.vmul(r.wz[0])), $dpz[n0]);
                            $dpx[n1] = <$vec_ty>::vselect(upd, $dpx[n1].vadd(dl.vmul(r.wx[1])), $dpx[n1]);
                            $dpy[n1] = <$vec_ty>::vselect(upd, $dpy[n1].vadd(dl.vmul(r.wy[1])), $dpy[n1]);
                            $dpz[n1] = <$vec_ty>::vselect(upd, $dpz[n1].vadd(dl.vmul(r.wz[1])), $dpz[n1]);
                            $dpx[n2] = <$vec_ty>::vselect(upd, $dpx[n2].vadd(dl.vmul(r.wx[2])), $dpx[n2]);
                            $dpy[n2] = <$vec_ty>::vselect(upd, $dpy[n2].vadd(dl.vmul(r.wy[2])), $dpy[n2]);
                            $dpz[n2] = <$vec_ty>::vselect(upd, $dpz[n2].vadd(dl.vmul(r.wz[2])), $dpz[n2]);
                        }
                    }
                };
            }

            macro_rules! solve_hinge_row5_parts {
                ($idx:expr, $do_jac:expr, $hr5:expr, $dpx:expr, $dpy:expr, $dpz:expr, $accx:expr, $accy:expr, $accz:expr) => {
                    'row: {
                        let zero = <$vec_ty>::splat(0.0);
                        let r = &mut $hr5[$idx];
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
                            let ni = usize::from(nodes[k]) & NODE_IX;
                            let gk = &r.gw[k];
                            c = c.vadd(dot3_v([gk[0], gk[1], gk[2]], [$dpx[ni], $dpy[ni], $dpz[ni]]));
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
                                    let ni = usize::from(nodes[k]) & NODE_IX;
                                    let gk = &r.gw[k];
                                    $accx[ni] = $accx[ni].vadd(dl.vmul(gk[3]));
                                    $accy[ni] = $accy[ni].vadd(dl.vmul(gk[4]));
                                    $accz[ni] = $accz[ni].vadd(dl.vmul(gk[5]));
                                }
                            } else {
                                for k in 0..len {
                                    let ni = usize::from(nodes[k]) & NODE_IX;
                                    let gk = &r.gw[k];
                                    $dpx[ni] = $dpx[ni].vadd(dl.vmul(gk[3]));
                                    $dpy[ni] = $dpy[ni].vadd(dl.vmul(gk[4]));
                                    $dpz[ni] = $dpz[ni].vadd(dl.vmul(gk[5]));
                                }
                            }
                        } else if $do_jac {
                            for k in 0..len {
                                let ni = usize::from(nodes[k]) & NODE_IX;
                                let gk = &r.gw[k];
                                $accx[ni] = <$vec_ty>::vselect(upd, $accx[ni].vadd(dl.vmul(gk[3])), $accx[ni]);
                                $accy[ni] = <$vec_ty>::vselect(upd, $accy[ni].vadd(dl.vmul(gk[4])), $accy[ni]);
                                $accz[ni] = <$vec_ty>::vselect(upd, $accz[ni].vadd(dl.vmul(gk[5])), $accz[ni]);
                            }
                        } else {
                            for k in 0..len {
                                let ni = usize::from(nodes[k]) & NODE_IX;
                                let gk = &r.gw[k];
                                $dpx[ni] = <$vec_ty>::vselect(upd, $dpx[ni].vadd(dl.vmul(gk[3])), $dpx[ni]);
                                $dpy[ni] = <$vec_ty>::vselect(upd, $dpy[ni].vadd(dl.vmul(gk[4])), $dpy[ni]);
                                $dpz[ni] = <$vec_ty>::vselect(upd, $dpz[ni].vadd(dl.vmul(gk[5])), $dpz[ni]);
                            }
                        }
                    }
                };
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn solve_hinges_gs_row5_cold<const REV: bool>(
                n_ops: usize,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                let Proto3Work {
                    dpx, dpy, dpz, accx, accy, accz,
                    h_rows3, gs_h_ops, hd_tail, ..
                } = w;
                let hr5 = &mut hd_tail.as_deref_mut().unwrap().h_rows5;
                for step in 0..n_ops {
                    let idx = if REV { n_ops - 1 - step } else { step };
                    let op = gs_h_ops[idx];
                    if (op & 0x80) == 0 {
                        solve_hinge_row3_parts!(usize::from(op), false, h_rows3, dpx, dpy, dpz, accx, accy, accz);
                    } else {
                        solve_hinge_row5_parts!(usize::from(op & 0x7f), false, hr5, dpx, dpy, dpz, accx, accy, accz);
                    }
                }
                unsafe { $vzu_ptr(w as *const _) };
            }

            macro_rules! solve_hinges_gs_macro {
                ($rev:expr, $n_ops_in:expr, $has_row5_in:expr, $w_in:expr) => {{
                    let n_ops = $n_ops_in;
                    let has_row5 = $has_row5_in;
                    let w: &mut Proto3Work<$vec_ty, $lanes> = $w_in;
                    assert!(n_ops <= w.gs_h_ops.len());
                    if has_row5 {
                        solve_hinges_gs_row5_cold::<$rev>(n_ops, w);
                    } else {
                        let Proto3Work {
                            dpx, dpy, dpz, accx, accy, accz,
                            h_rows3, gs_h_ops, ..
                        } = w;
                        for step in 0..n_ops {
                            let idx = if $rev { n_ops - 1 - step } else { step };
                            let op = gs_h_ops[idx];
                            solve_hinge_row3_parts!(usize::from(op), false, h_rows3, dpx, dpy, dpz, accx, accy, accz);
                        }
                    }
                }};
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(improper_ctypes_definitions)]
            extern $abi fn solve_hinges_jac_row5_cold<const REV: bool>(
                n_jac_h: usize,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                let Proto3Work {
                    dpx, dpy, dpz, accx, accy, accz,
                    h_rows3, jac_h_pair, hd_tail, ..
                } = w;
                let hr5 = &mut hd_tail.as_deref_mut().unwrap().h_rows5;
                for step in 0..n_jac_h {
                    let idx = if REV { n_jac_h - 1 - step } else { step };
                    let [op1, op2] = jac_h_pair[idx];
                    if (op1 & 0x80) == 0 {
                        solve_hinge_row3_parts!(usize::from(op1), true, h_rows3, dpx, dpy, dpz, accx, accy, accz);
                    } else {
                        solve_hinge_row5_parts!(usize::from(op1 & 0x7f), true, hr5, dpx, dpy, dpz, accx, accy, accz);
                    }
                    if op2 != 0xff {
                        if (op2 & 0x80) == 0 {
                            solve_hinge_row3_parts!(usize::from(op2), true, h_rows3, dpx, dpy, dpz, accx, accy, accz);
                        } else {
                            solve_hinge_row5_parts!(usize::from(op2 & 0x7f), true, hr5, dpx, dpy, dpz, accx, accy, accz);
                        }
                    }
                }
                unsafe { $vzu_ptr(w as *const _) };
            }

            macro_rules! solve_hinges_jac_macro {
                ($rev:expr, $n_jac_h_in:expr, $has_row5_in:expr, $w_in:expr) => {{
                    let n_jac_h = $n_jac_h_in;
                    let has_row5 = $has_row5_in;
                    let w: &mut Proto3Work<$vec_ty, $lanes> = $w_in;
                    assert!(n_jac_h <= w.jac_h_pair.len());
                    if has_row5 {
                        solve_hinges_jac_row5_cold::<$rev>(n_jac_h, w);
                    } else {
                        let Proto3Work {
                            dpx, dpy, dpz, accx, accy, accz,
                            h_rows3, jac_h_pair, ..
                        } = w;
                        for step in 0..n_jac_h {
                            let idx = if $rev { n_jac_h - 1 - step } else { step };
                            let op1 = jac_h_pair[idx][0];
                            solve_hinge_row3_parts!(usize::from(op1), true, h_rows3, dpx, dpy, dpz, accx, accy, accz);
                        }
                    }
                }};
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

            macro_rules! web_mass_substep_macro {
                ($n_in:expr, $n_webs_in:expr, $rho_mask_in:expr, $rho_v_in:expr, $w_in:expr) => {{
                    let n = $n_in;
                    let n_webs = $n_webs_in;
                    let rho_tri_pos_mask = $rho_mask_in;
                    let rho_tri_v = $rho_v_in;
                    let w: &mut Proto3Work<$vec_ty, $lanes> = $w_in;
                    assert!(n <= INLINE_NODES && n_webs <= INLINE_WEBS);
                    let n = n.min(INLINE_NODES);
                    let n_webs = n_webs.min(INLINE_WEBS);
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
                    let one = <$vec_ty>::splat(1.0);
                    let half = <$vec_ty>::splat(0.5);
                    let one_third = <$vec_ty>::splat(1.0 / 3.0);
                    let tol32 = <$vec_ty>::splat(1e-32);
                    for base in (0..n_webs).step_by(8) {
                        let k = (n_webs - base).min(8);
                        let mut a2_in = [one; 8];
                        let mut any_val = false;
                        let mut crs = [core::mem::MaybeUninit::<[$vec_ty; 3]>::uninit(); 8];
                        for j in 0..k {
                            let wi = (base + j) & 15;
                            let j = j & 7;
                            let (a, b, c) = (
                                usize::from(w.web_a[wi]) & NODE_IX,
                                usize::from(w.web_b[wi]) & NODE_IX,
                                usize::from(w.web_c[wi]) & NODE_IX,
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
                            crs[j].write(cr);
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
                            let wi = (base + j) & 15;
                            let j = j & 7;
                            if !w.web_active[wi] {
                                continue;
                            }
                            let (a, b, c) = (
                                usize::from(w.web_a[wi]) & NODE_IX,
                                usize::from(w.web_b[wi]) & NODE_IX,
                                usize::from(w.web_c[wi]) & NODE_IX,
                            );
                            let inv_a2 = a2_inv[j];
                            let area = half.vmul(a2_in[j]);
                            let cr = unsafe { crs[j].assume_init() };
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
                }};
            }

            macro_rules! web_aero_substep_macro {
                (
                    $n_in:expr,
                    $n_webs_in:expr,
                    $rho_mask_in:expr,
                    $rho_v_in:expr,
                    $fvx_in:expr,
                    $fvy_in:expr,
                    $fvz_in:expr,
                    $invh_in:expr,
                    $w_in:expr
                ) => {{
                    let n = $n_in;
                    let n_webs = $n_webs_in;
                    let rho_tri_pos_mask = $rho_mask_in;
                    let rho_tri_v = $rho_v_in;
                    let flow_vx = $fvx_in;
                    let flow_vy = $fvy_in;
                    let flow_vz = $fvz_in;
                    let inv_hv = $invh_in;
                    let w: &mut Proto3Work<$vec_ty, $lanes> = $w_in;
                    assert!(n <= INLINE_NODES && n_webs <= INLINE_WEBS);
                    let n_webs = n_webs.min(INLINE_WEBS);
                    let zero = <$vec_ty>::splat(0.0);
                    let z0 = core::hint::black_box(zero);
                    for i in 0..INLINE_NODES {
                        w.ext_fx[i] = z0;
                        w.ext_fy[i] = z0;
                        w.ext_fz[i] = z0;
                    }
                    if rho_tri_pos_mask != 0 {
                        let one = <$vec_ty>::splat(1.0);
                        let half = <$vec_ty>::splat(0.5);
                        let one_third = <$vec_ty>::splat(1.0 / 3.0);
                        let tol18 = <$vec_ty>::splat(1e-18);
                        let tol24 = <$vec_ty>::splat(1e-24);
                        let half_invh = half.vmul(inv_hv);
                        let k18 = <$vec_ty>::splat(1.8);
                        let k008 = <$vec_ty>::splat(0.08);
                        let kn32 = <$vec_ty>::splat(-3.2);
                        let half_rho_tri_v = half.vmul(rho_tri_v);
                        for base in (0..n_webs).step_by(8) {
                            let k = (n_webs - base).min(8);
                            let mut sp_in = [one; 8];
                            let mut sp2s = [core::mem::MaybeUninit::<$vec_ty>::uninit(); 8];
                            let mut vrx = [core::mem::MaybeUninit::<$vec_ty>::uninit(); 8];
                            let mut vry = [core::mem::MaybeUninit::<$vec_ty>::uninit(); 8];
                            let mut vrz = [core::mem::MaybeUninit::<$vec_ty>::uninit(); 8];
                            let mut active_arr = [core::mem::MaybeUninit::<$vec_ty>::uninit(); 8];
                            let mut any_act = false;
                            for j in 0..k {
                                let wi = (base + j) & 15;
                                let j = j & 7;
                                if !w.web_active[wi] {
                                    continue;
                                }
                                let (a, b, c) = (
                                    usize::from(w.web_a[wi]) & NODE_IX,
                                    usize::from(w.web_b[wi]) & NODE_IX,
                                    usize::from(w.web_c[wi]) & NODE_IX,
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
                                active_arr[j].write(act_v);
                                vrx[j].write(rx);
                                vry[j].write(ry);
                                vrz[j].write(rz);
                                sp2s[j].write(sp2);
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
                                let wi = (base + j) & 15;
                                let j = j & 7;
                                if !w.web_active[wi] {
                                    continue;
                                }
                                let act_v = unsafe { active_arr[j].assume_init() };
                                if act_v.movemask() == 0 {
                                    continue;
                                }
                                let (a, b, c) = (
                                    usize::from(w.web_a[wi]) & NODE_IX,
                                    usize::from(w.web_b[wi]) & NODE_IX,
                                    usize::from(w.web_c[wi]) & NODE_IX,
                                );
                                let speed2 = unsafe { sp2s[j].assume_init() };
                                let speed = sp_in[j];
                                let inv_sp = sp_inv[j];
                                let vrx_j = unsafe { vrx[j].assume_init() };
                                let vry_j = unsafe { vry[j].assume_init() };
                                let vrz_j = unsafe { vrz[j].assume_init() };
                                let vhx = vrx_j.vmul(inv_sp);
                                let vhy = vry_j.vmul(inv_sp);
                                let vhz = vrz_j.vmul(inv_sp);
                                let nx = w.web_nx[wi];
                                let ny = w.web_ny[wi];
                                let nz = w.web_nz[wi];
                                let sin_a = clamp_pm1(dot3_v([vhx, vhy, vhz], [nx, ny, nz]));
                                let k_v = k18.vmul(sin_a).vmul(sin_a).vsub(k008);
                                let k_n = kn32.vmul(sin_a);
                                let q_dyn = half_rho_tri_v.vmul(speed2).vmul(w.web_area[wi]);
                                let fx = q_dyn.vmul(k_v.vmul(vhx).vadd(k_n.vmul(nx)));
                                let fy = q_dyn.vmul(k_v.vmul(vhy).vadd(k_n.vmul(ny)));
                                let fz = q_dyn.vmul(k_v.vmul(vhz).vadd(k_n.vmul(nz)));
                                let f_mag_cap = w.web_mass_sum[wi]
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
                    }
                }};
            }

            macro_rules! web_drag_predict_macro {
                (
                    $n_in:expr,
                    $has_grav_in:expr,
                    $hv_in:expr,
                    $h2v_in:expr,
                    $fvx_in:expr,
                    $fvy_in:expr,
                    $fvz_in:expr,
                    $w_in:expr
                ) => {{
                    let n = $n_in;
                    let has_gravity = $has_grav_in;
                    let hv = $hv_in;
                    let h2v = $h2v_in;
                    let flow_vx = $fvx_in;
                    let flow_vy = $fvy_in;
                    let flow_vz = $fvz_in;
                    let w: &mut Proto3Work<$vec_ty, $lanes> = $w_in;
                    assert!(n <= INLINE_NODES);
                    let n = n.min(INLINE_NODES);
                    let zero = <$vec_ty>::splat(0.0);
                    let one = <$vec_ty>::splat(1.0);
                    let tol18 = <$vec_ty>::splat(1e-18);
                    let tol30 = <$vec_ty>::splat(1e-30);
                    let mut safe_dets = [one; INLINE_NODES];
                    let all_cov = n > 0 && w.has_web_node[..n].iter().all(|&b| b);
                    let mut det_ok_all = one.veq(one);
                    macro_rules! web_cov_det_step {
                        ($j:expr) => {{
                            let j = ($j) & NODE_IX;
                            let (sp_par, sp_perp, tx, ty, tz) = {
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
                                let mut fz_tot = w.ext_fz[j];
                                if has_gravity {
                                    fz_tot = fz_tot.vadd(w.net_g[j]);
                                }
                                let m = &w.meff[j];
                                let me_x = m[0].vmul(rx).vadd(m[1].vmul(ry)).vadd(m[2].vmul(rz));
                                let me_y = m[1].vmul(rx).vadd(m[3].vmul(ry)).vadd(m[4].vmul(rz));
                                let me_z = m[2].vmul(rx).vadd(m[4].vmul(ry)).vadd(m[5].vmul(rz));
                                let hcp = w.h_c_par[j];
                                let hcq = w.h_c_perp[j];
                                w.dpf_x[j] = me_x.vsub(hcp.vmul(vpx).vadd(hcq.vmul(ppx))).vadd(w.ext_fx[j].vmul(hv));
                                w.dpf_y[j] = me_y.vsub(hcp.vmul(vpy).vadd(hcq.vmul(ppy))).vadd(w.ext_fy[j].vmul(hv));
                                w.dpf_z[j] = me_z.vsub(hcp.vmul(vpz).vadd(hcq.vmul(ppz))).vadd(fz_tot.vmul(hv));

                                let sp_par = vps.vabs();
                                let vp2 = dot3_v([ppx, ppy, ppz], [ppx, ppy, ppz]);
                                let vp_pos = vp2.vgt(zero);
                                let safe_vp2 = <$vec_ty>::vselect(vp_pos, vp2, one);
                                let sp_perp = <$vec_ty>::vselect(vp_pos, safe_vp2.vsqrt(), zero);
                                (sp_par, sp_perp, tx, ty, tz)
                            };
                            let hq_par = hv.vmul(w.hra_cd_par[j].vmul(sp_par));
                            let hq_perp = hv.vmul(w.hra_cd_perp[j].vmul(sp_perp));
                            let md_diff = hq_par.vsub(hq_perp);
                            let ms0 = md_diff.vmul(tx);
                            let ms1 = md_diff.vmul(ty);
                            let m = &w.meff[j];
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
                            let det_ok = det.vgt(tol30).vand(det.vis_finite());
                            det_ok_all = det_ok_all.vand(det_ok);
                            safe_dets[j] = <$vec_ty>::vselect(det_ok, det, one);
                            w.weff_mat[j] = [
                                x00,
                                x01,
                                x02,
                                d00.vmul(d22).vsub(d02.vmul(d02)),
                                d01.vmul(d02).vsub(d00.vmul(d12)),
                                d00.vmul(d11).vsub(d01.vmul(d01)),
                            ];
                        }};
                    }
                    let mut invs = [one; INLINE_NODES];
                    if all_cov {
                        let mut sp_par_arr = [zero; INLINE_NODES];
                        let mut vp_pos_arr = [zero; INLINE_NODES];
                        // Holds `safe_vp2` first, then overwritten in-place with `sp_perp`.
                        let mut sp_perp_buf = [one; INLINE_NODES];
                        for j in 0..n {
                            let j = j & NODE_IX;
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
                            let mut fz_tot = w.ext_fz[j];
                            if has_gravity {
                                fz_tot = fz_tot.vadd(w.net_g[j]);
                            }
                            let m = &w.meff[j];
                            let me_x = m[0].vmul(rx).vadd(m[1].vmul(ry)).vadd(m[2].vmul(rz));
                            let me_y = m[1].vmul(rx).vadd(m[3].vmul(ry)).vadd(m[4].vmul(rz));
                            let me_z = m[2].vmul(rx).vadd(m[4].vmul(ry)).vadd(m[5].vmul(rz));
                            let hcp = w.h_c_par[j];
                            let hcq = w.h_c_perp[j];
                            w.dpf_x[j] = me_x.vsub(hcp.vmul(vpx).vadd(hcq.vmul(ppx))).vadd(w.ext_fx[j].vmul(hv));
                            w.dpf_y[j] = me_y.vsub(hcp.vmul(vpy).vadd(hcq.vmul(ppy))).vadd(w.ext_fy[j].vmul(hv));
                            w.dpf_z[j] = me_z.vsub(hcp.vmul(vpz).vadd(hcq.vmul(ppz))).vadd(fz_tot.vmul(hv));

                            sp_par_arr[j] = vps.vabs();
                            let vp2 = dot3_v([ppx, ppy, ppz], [ppx, ppy, ppz]);
                            let vp_pos = vp2.vgt(zero);
                            vp_pos_arr[j] = vp_pos;
                            sp_perp_buf[j] = <$vec_ty>::vselect(vp_pos, vp2, one);
                        }
                        {
                            let mut j = 0usize;
                            while j + 1 < n {
                                let sq0 = sp_perp_buf[j].vsqrt();
                                let sq1 = sp_perp_buf[j + 1].vsqrt();
                                sp_perp_buf[j] = <$vec_ty>::vselect(vp_pos_arr[j], sq0, zero);
                                sp_perp_buf[j + 1] = <$vec_ty>::vselect(vp_pos_arr[j + 1], sq1, zero);
                                j += 2;
                            }
                            if j < n {
                                let sq0 = sp_perp_buf[j].vsqrt();
                                sp_perp_buf[j] = <$vec_ty>::vselect(vp_pos_arr[j], sq0, zero);
                            }
                        }
                        for j in 0..n {
                            let j = j & NODE_IX;
                            let tx = w.tx[j];
                            let ty = w.ty[j];
                            let tz = w.tz[j];
                            let hq_par = hv.vmul(w.hra_cd_par[j].vmul(sp_par_arr[j]));
                            let hq_perp = hv.vmul(w.hra_cd_perp[j].vmul(sp_perp_buf[j]));
                            let md_diff = hq_par.vsub(hq_perp);
                            let ms0 = md_diff.vmul(tx);
                            let ms1 = md_diff.vmul(ty);
                            let m = &w.meff[j];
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
                            let det_ok = det.vgt(tol30).vand(det.vis_finite());
                            det_ok_all = det_ok_all.vand(det_ok);
                            safe_dets[j] = <$vec_ty>::vselect(det_ok, det, one);
                            w.weff_mat[j] = [
                                x00,
                                x01,
                                x02,
                                d00.vmul(d22).vsub(d02.vmul(d02)),
                                d01.vmul(d02).vsub(d00.vmul(d12)),
                                d00.vmul(d11).vsub(d01.vmul(d01)),
                            ];
                        }
                        if det_ok_all.movemask() != $all_mask {
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
                        }
                        montgomery_inv_slice(&safe_dets[..n], &mut invs[..n]);
                    } else {
                        let mut any_cov = false;
                        for j in 0..n {
                            if !w.has_web_node[j] {
                                continue;
                            }
                            any_cov = true;
                            web_cov_det_step!(j);
                        }
                        if det_ok_all.movemask() != $all_mask {
                            return unsafe { $exit_vzu(Err(BatchFail::General)) };
                        }
                        if any_cov {
                            montgomery_inv_slice(&safe_dets[..n], &mut invs[..n]);
                        }
                    }
                    if all_cov {
                        for j in 0..n {
                            let j = j & NODE_IX;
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
                            let j = j & NODE_IX;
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
                                let wf = weff_apply::<true, false>(w, j, [w.ext_fx[j], w.ext_fy[j], fz_tot]);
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
                }};
            }

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(improper_ctypes_definitions)]
            extern $abi fn check_web_sub_surface_cold(
                n: usize,
                use_air: bool,
                sea_arr: &[f64; $lanes],
                w: &Proto3Work<$vec_ty, $lanes>,
            ) -> Result<(), BatchFail> {
                let n = n.min(INLINE_NODES);
                let one = <$vec_ty>::splat(1.0);
                let pz_fin = (0..n).fold(one.veq(one), |acc, i| acc.vand(w.pz[i].vis_finite()));
                if pz_fin.movemask() != $all_mask {
                    return unsafe { $exit_vzu(Err(BatchFail::General)) };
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
                unsafe { $vzu_ptr_with(w as *const _, Ok(())) }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn web_presolve_substep_v<const USE_PLANAR: bool>(
                n: usize,
                sub: usize,
                check_fast_sub: bool,
                use_air: bool,
                sl_fin: bool,
                has_gravity: bool,
                n_webs: usize,
                rho_tri_pos_mask: i32,
                rho_tri_v: $vec_ty,
                sl_v: $vec_ty,
                sea_arr: &[f64; $lanes],
                hv: $vec_ty,
                h2v: $vec_ty,
                inv_hv: $vec_ty,
                flow_vx: $vec_ty,
                flow_vy: $vec_ty,
                flow_vz: $vec_ty,
                hot0: &[HotNode],
                colds: &[&[ColdNode]; $lanes],
                br_refs: &[&Mat3; $lanes],
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) -> Result<bool, BatchFail> {
                if check_fast_sub && sub > 0 {
                    let zero = <$vec_ty>::splat(0.0);
                    let tol12 = <$vec_ty>::splat(1e-12);
                    let fast_sub_ok = if !use_air && sl_fin {
                        let mut all_sub = zero.veq(zero);
                        for i in 0..n {
                            all_sub = all_sub
                                .vand(w.pz[i].vis_finite())
                                .vand(w.r_v[i].vgt(tol12))
                                .vand(w.pz[i].vadd(w.r_v[i]).vlt(sl_v));
                        }
                        all_sub.movemask() == $all_mask
                    } else if use_air && sl_fin {
                        let mut all_air = zero.veq(zero);
                        for i in 0..n {
                            all_air = all_air
                                .vand(w.pz[i].vis_finite())
                                .vand(w.pz[i].vsub(w.r_v[i]).vgt(sl_v));
                        }
                        all_air.movemask() == $all_mask
                    } else {
                        false
                    };
                    if !fast_sub_ok {
                        if let Err(err) = check_web_sub_surface_cold(n, use_air, sea_arr, w) {
                            return unsafe { $exit_vzu(Err(err)) };
                        }
                    }
                }
                {
                    resolve_substep_tangents_macro!(n, hot0, colds, br_refs, w);
                }
                {
                    web_mass_substep_macro!(n, n_webs, rho_tri_pos_mask, rho_tri_v, w);
                }
                {
                    web_aero_substep_macro!(
                        n,
                        n_webs,
                        rho_tri_pos_mask,
                        rho_tri_v,
                        flow_vx,
                        flow_vy,
                        flow_vz,
                        inv_hv,
                        w
                    );
                }
                {
                    web_drag_predict_macro!(
                        n,
                        has_gravity,
                        hv,
                        h2v,
                        flow_vx,
                        flow_vy,
                        flow_vz,
                        w
                    );
                }
                let all_cov = n > 0 && w.has_web_node[..n].iter().all(|&b| b);
                unsafe { $vzu_ptr_with(w as *const _, Ok(all_cov)) }
            }

            $(#[$tf_attr])*
            #[inline]
            unsafe fn load_lanes(arr: &[f64; $lanes]) -> $vec_ty {
                $pack_fn(*arr)
            }

            $(#[$tf_attr])*
            #[inline]
            unsafe fn store_lanes(arr: &mut [f64; $lanes], v: $vec_ty) {
                *arr = v.to_array();
            }

            $(#[$tf_attr])*
            #[inline]
            unsafe fn all_true_mask_v() -> $vec_ty {
                let z = <$vec_ty>::splat(0.0);
                z.veq(z)
            }

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(clippy::too_many_arguments)]
            fn step_batch_spec_prof<const USE_PLANAR: bool, const AUDIT: bool>(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                gs: &[&Graph; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                budgets: &[f64; $lanes],
                enforce_budget: bool,
                collect_ledgers: bool,
                scratch: &mut Proto3Scratch<$vec_ty, $lanes>,
                prof_out: &mut [u64; 9],
                out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); $lanes],
                audit_buf: Option<&mut Proto3AuditBuf<$lanes>>,
                ledgers_out: Option<&mut [LaneWorkLedger; $lanes]>,
            ) -> Result<(), BatchFail> {
                step_batch_spec::<true, USE_PLANAR, true, AUDIT>(
                    info,
                    ms,
                    gs,
                    cpgs,
                    scales,
                    turns,
                    envs,
                    budgets,
                    enforce_budget,
                    collect_ledgers,
                    scratch,
                    Some(prof_out),
                    out_res,
                    audit_buf,
                    ledgers_out,
                )
            }

            $(#[$tf_attr])*
            #[inline]
            #[allow(clippy::too_many_arguments)]
            pub(in crate::mechanics) fn step_batch_inner(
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
                let zero_budgets = [0.0f64; $lanes];
                match (info.has_webs, info.use_planar_motor, prof_out) {
                    (false, false, _) => step_batch_spec::<false, false, false, false>(
                        info, ms, gs, cpgs, scales, turns, envs, &zero_budgets, false, false, scratch, None, out_res, None, None,
                    ),
                    (false, true, _) => step_batch_spec::<false, true, false, false>(
                        info, ms, gs, cpgs, scales, turns, envs, &zero_budgets, false, false, scratch, None, out_res, None, None,
                    ),
                    (true, false, None) => step_batch_spec::<true, false, false, false>(
                        info, ms, gs, cpgs, scales, turns, envs, &zero_budgets, false, false, scratch, None, out_res, None, None,
                    ),
                    (true, true, None) => step_batch_spec::<true, true, false, false>(
                        info, ms, gs, cpgs, scales, turns, envs, &zero_budgets, false, false, scratch, None, out_res, None, None,
                    ),
                    (true, false, Some(po)) => step_batch_spec_prof::<false, false>(
                        info, ms, gs, cpgs, scales, turns, envs, &zero_budgets, false, false, scratch, po, out_res, None, None,
                    ),
                    (true, true, Some(po)) => step_batch_spec_prof::<true, false>(
                        info, ms, gs, cpgs, scales, turns, envs, &zero_budgets, false, false, scratch, po, out_res, None, None,
                    ),
                }
            }

            $(#[$tf_attr])*
            #[inline]
            #[allow(clippy::too_many_arguments)]
            pub(in crate::mechanics) fn step_batch_inner_audited(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                gs: &[&Graph; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                budgets: &[f64; $lanes],
                enforce_budget: bool,
                collect_ledgers: bool,
                scratch: &mut Proto3Scratch<$vec_ty, $lanes>,
                prof_out: Option<&mut [u64; 9]>,
                out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); $lanes],
                audit_buf: &mut Proto3AuditBuf<$lanes>,
                ledgers_out: &mut [LaneWorkLedger; $lanes],
            ) -> Result<(), BatchFail> {
                match (info.has_webs, info.use_planar_motor, prof_out) {
                    (false, false, _) => step_batch_spec::<false, false, false, true>(
                        info,
                        ms,
                        gs,
                        cpgs,
                        scales,
                        turns,
                        envs,
                        budgets,
                        enforce_budget,
                        collect_ledgers,
                        scratch,
                        None,
                        out_res,
                        Some(audit_buf),
                        Some(ledgers_out),
                    ),
                    (false, true, _) => step_batch_spec::<false, true, false, true>(
                        info,
                        ms,
                        gs,
                        cpgs,
                        scales,
                        turns,
                        envs,
                        budgets,
                        enforce_budget,
                        collect_ledgers,
                        scratch,
                        None,
                        out_res,
                        Some(audit_buf),
                        Some(ledgers_out),
                    ),
                    (true, false, None) => step_batch_spec::<true, false, false, true>(
                        info,
                        ms,
                        gs,
                        cpgs,
                        scales,
                        turns,
                        envs,
                        budgets,
                        enforce_budget,
                        collect_ledgers,
                        scratch,
                        None,
                        out_res,
                        Some(audit_buf),
                        Some(ledgers_out),
                    ),
                    (true, true, None) => step_batch_spec::<true, true, false, true>(
                        info,
                        ms,
                        gs,
                        cpgs,
                        scales,
                        turns,
                        envs,
                        budgets,
                        enforce_budget,
                        collect_ledgers,
                        scratch,
                        None,
                        out_res,
                        Some(audit_buf),
                        Some(ledgers_out),
                    ),
                    (true, false, Some(po)) => step_batch_spec_prof::<false, true>(
                        info,
                        ms,
                        gs,
                        cpgs,
                        scales,
                        turns,
                        envs,
                        budgets,
                        enforce_budget,
                        collect_ledgers,
                        scratch,
                        po,
                        out_res,
                        Some(audit_buf),
                        Some(ledgers_out),
                    ),
                    (true, true, Some(po)) => step_batch_spec_prof::<true, true>(
                        info,
                        ms,
                        gs,
                        cpgs,
                        scales,
                        turns,
                        envs,
                        budgets,
                        enforce_budget,
                        collect_ledgers,
                        scratch,
                        po,
                        out_res,
                        Some(audit_buf),
                        Some(ledgers_out),
                    ),
                }
            }

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn pack_hetero_nodes_cold<const HAS_WEBS: bool, const AUDIT: bool>(
                n: usize,
                has_gravity: bool,
                use_air: bool,
                any_hydro: bool,
                gz_fin: bool,
                sl_fin: bool,
                h: f64,
                ms: &[&Mechanics; $lanes],
                hots: &[&[HotNode]; $lanes],
                colds: &[&[ColdNode]; $lanes],
                rho_arr: &[f64; $lanes],
                mu_arr: &[f64; $lanes],
                sea_arr: &[f64; $lanes],
                gz_arr: &[f64; $lanes],
                g_eff_arr: &[f64; $lanes],
                scaled_cpgs: &[[f64; 8]; $lanes],
                aud_hydro_targets: Option<&[[f64; INLINE_NODES]; $lanes]>,
                w: &mut Proto3Work<$vec_ty, $lanes>,
                out_com: &mut [$vec_ty; 3],
                out_const_buoy: &mut [f64; $lanes],
            ) {
                let hv = <$vec_ty>::splat(h);
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol18 = <$vec_ty>::splat(1e-18);
                let rho_v = $pack_fn(*rho_arr);
                let half_rho_v = <$vec_ty>::splat(0.5).vmul(rho_v);
                let half_cd_par_pel = <$vec_ty>::splat(0.5 * CD_PAR).vmul(rho_v);
                let half_cd_perp_pel = <$vec_ty>::splat(0.5 * CD_PERP).vmul(rho_v);
                let mut bx_v = zero;
                let mut by_v = zero;
                let mut bz_v = zero;
                let mut const_buoy_arr = [0.0f64; $lanes];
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
                    let mi_i = $pack_fn(std::array::from_fn(|l| hots[l][i].mi));
                    w.mi[i] = mi_i;
                    bx_v = bx_v.vadd(mi_i.vmul(pxi));
                    by_v = by_v.vadd(mi_i.vmul(pyi));
                    bz_v = bz_v.vadd(mi_i.vmul(pzi));

                    let mut tl_a = [0.0f64; $lanes];
                    if AUDIT {
                        let cht = aud_hydro_targets.unwrap();
                        for l in 0..$lanes {
                            tl_a[l] = if any_hydro && hots[l][i].is_hydro {
                                cht[l][i]
                            } else {
                                colds[l][i].rest_len
                            };
                        }
                    } else {
                        for l in 0..$lanes {
                            let cn = &colds[l][i];
                            tl_a[l] = if any_hydro && hots[l][i].is_hydro {
                                let act = scaled_cpgs[l][usize::from(hots[l][i].cpg_slot)].clamp(-1.0, 1.0);
                                cn.rest_len * (1.0 + cn.level_sign * 0.12 * act)
                            } else {
                                cn.rest_len
                            };
                        }
                    }
                    w.t_len[i] = $pack_fn(tl_a);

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
                        let r_i = if HAS_WEBS || (any_hydro && hn.is_hydro) {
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
                *out_com = [bx_v, by_v, bz_v];
                *out_const_buoy = const_buoy_arr;
                unsafe { $vzu_ptr(out_com.as_ptr()) };
            }

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(improper_ctypes_definitions)]
            extern $abi fn pack_hd_target_basis_cold(
                idx: usize,
                targets: &[f64; $lanes],
                hf_slices: &[&[HdFrame]; $lanes],
                hd: &mut Proto3HdPlanarTail<$vec_ty, $lanes>,
            ) {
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
                    let b = compute_hd_target_basis(&hf_slices[l][idx], targets[l]);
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
                unsafe { $vzu_ptr(hd as *const _) };
            }

            #[cold]
            #[inline(never)]
            $(#[$tf_attr])*
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn pack_hetero_struts_cold(
                n: usize,
                n_struts: usize,
                has_jacobi_struts: bool,
                any_hydro: bool,
                strut_comp: f64,
                c_refs: &[&MechanicsCache; $lanes],
                hh_slices: &[&[HotHinge]; $lanes],
                hm_slices: &[&[HingeMeta]; $lanes],
                aud_hinge_targets: Option<&[[f64; MAX_PAIR_HINGES]; $lanes]>,
                w: &mut Proto3Work<$vec_ty, $lanes>,
            ) {
                let n = n.min(INLINE_NODES);
                let n_struts = n_struts.min(INLINE_STRUTS);
                let mut tlen_lanes = [[0.0f64; INLINE_NODES]; $lanes];
                for i in 0..n {
                    let arr = w.t_len[i].to_array();
                    for l in 0..$lanes {
                        tlen_lanes[l][i] = arr[l];
                    }
                }
                let struts0 = c_refs[0].struts_slice();
                assert!(struts0.len() >= n_struts);
                for l in 0..$lanes {
                    assert!(c_refs[l].struts_slice().len() >= n_struts);
                }
                for s_idx in 0..n_struts {
                    w.s_src_u[s_idx] = struts0[s_idx].u;
                    w.s_src_v[s_idx] = struts0[s_idx].v;
                    w.s_src_is_jac[s_idx] =
                        has_jacobi_struts && struts0[s_idx].jacobi_w < 0.999;
                    let mut tl_a = [0.0f64; $lanes];
                    let mut sc_a = [0.0f64; $lanes];
                    let mut hi_a = [0.0f64; $lanes];
                    let mut ma_a = [0.0f64; $lanes];
                    let mut wj_a = [1.0f64; $lanes];
                    for l in 0..$lanes {
                        let cs = &c_refs[l].struts_slice()[s_idx];
                        let (tl, comp) = if let Some(cht) = aud_hinge_targets {
                            if cs.coupled_hinge >= 0 {
                                let h_idx = cs.coupled_hinge as usize;
                                let tl_s = resolve_coupled_strut_length(
                                    cs,
                                    tlen_lanes[l][usize::from(cs.u)],
                                    tlen_lanes[l][usize::from(cs.v)],
                                    cht[l][h_idx],
                                    hm_slices[l][h_idx].phi_rest,
                                    any_hydro,
                                );
                                (tl_s, strut_comp)
                            } else {
                                (cs.rest_l, 4.0 * strut_comp)
                            }
                        } else {
                            resolve_strut_target(
                                cs,
                                &tlen_lanes[l][..n],
                                hh_slices[l],
                                hm_slices[l],
                                strut_comp,
                                any_hydro,
                            )
                        };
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
                unsafe { $vzu_ptr(w as *const _) };
            }

            #[inline(never)]
            #[cold]
            fn backfill_run_u_v_cold(
                ms: &[&mut Mechanics; $lanes],
                n: usize,
                n_h: usize,
                n_struts: usize,
                any_hydro: bool,
                aud: &mut Proto3AuditBuf<$lanes>,
            ) {
                for l in 0..$lanes {
                    let st = ms[l].actuator_energy.as_deref().unwrap();
                    if any_hydro {
                        for i in 0..n {
                            aud.run_hydro_u_v[i][l] = st.prev_hydro_u_j[i];
                        }
                    }
                    for idx in 0..n_h {
                        aud.run_hinge_u_v[idx][l] = st.prev_hinge_u_j[idx];
                    }
                    if n_struts > 0 {
                        let su = st.strut_u_j();
                        let ns = su.len().min(n_struts);
                        for s_idx in 0..ns {
                            aud.run_strut_u_v[s_idx][l] = su[s_idx];
                        }
                        for s_idx in ns..n_struts {
                            aud.run_strut_u_v[s_idx][l] = 0.0;
                        }
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn pack_batch_setup<const HAS_WEBS: bool, const USE_PLANAR: bool, const AUDIT: bool>(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                budgets: &[f64; $lanes],
                enforce_budget: bool,
                collect_ledgers: bool,
                w: &mut Proto3Work<$vec_ty, $lanes>,
                out: &mut Proto3BatchSetup<$vec_ty, $lanes>,
                mut aud_opt: Option<&mut Proto3AuditBuf<$lanes>>,
            ) -> Result<(), BatchFail> {
                assert!(
                    info.n <= INLINE_NODES
                        && info.n_h <= MAX_PAIR_HINGES
                        && info.n_struts <= INLINE_STRUTS
                        && info.n_webs <= INLINE_WEBS
                );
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
                let n_h = info.n_h.min(MAX_PAIR_HINGES);
                let n_struts = info.n_struts.min(INLINE_STRUTS);
                let n_webs = info.n_webs.min(INLINE_WEBS);

                for lane in 0..$lanes {
                    let m = &*ms[lane];
                    assert!(m.pos.len() >= n && m.velocity.len() >= n && m.radii.len() >= n);
                    let cl = m.cache.as_deref().unwrap();
                    assert!(
                        cl.hot_nodes_slice().len() >= n
                            && cl.cold_nodes_slice().len() >= n
                            && cl.hot_hinges_slice().len() >= n_h
                            && cl.hinge_meta_slice().len() >= n_h
                            && cl.hd_frames_slice().len() >= n_h
                    );
                    if n_struts > 0 {
                        assert!(cl.struts_slice().len() >= n_struts);
                    }
                    if HAS_WEBS {
                        assert!(cl.webs_slice().len() >= n_webs);
                    }
                }

                let h = DT / (N_SUB as f64);
                let inv_h = 1.0 / h;
                let inv_h2 = inv_h * inv_h;
                let hinge_comp = HINGE_COMPLIANCE * inv_h2;
                let strut_comp = 5e-6 * inv_h2;

                let mut scaled_cpgs = [[0.0f64; 8]; $lanes];
                if !AUDIT {
                    for lane in 0..$lanes {
                        for k in 0..8 {
                            scaled_cpgs[lane][k] = cpgs[lane][k] * scales[lane];
                        }
                    }
                }

                // Initialize `yaw_valid`, reconcile `ActuatorEnergyState`, and compute targets
                // directly into `Proto3AuditBuf` when `AUDIT == true`.
                if AUDIT {
                    let aud = aud_opt.as_deref_mut().unwrap();
                    aud.any_changed_mask = 0;
                    for lane in 0..$lanes {
                        if !ms[lane].cache.as_deref().unwrap().yaw_valid {
                            let _ = ms[lane].ensure_initial_rot_cold(n);
                        }
                        let need_cold = {
                            let m = &mut *ms[lane];
                            let cl = m.cache.as_deref().unwrap();
                            match m.actuator_energy.as_deref_mut() {
                                Some(st)
                                    if st.cache_key == cl.key
                                        && st.struct_sig == cl.actuator_struct_sig
                                        && st.pending_remapped_hinges.is_none()
                                        && st.hinge_keys_valid =>
                                {
                                    st.canonical_physics |= enforce_budget;
                                    false
                                }
                                _ => true,
                            }
                        };
                        if need_cold {
                            ensure_and_reconcile_actuator_energy_cold(ms[lane], enforce_budget);
                        }
                        let b_raw = budgets[lane];
                        let cap = if b_raw.is_finite() && b_raw > 0.0 {
                            b_raw
                        } else {
                            0.0
                        };
                        let zero_hold = enforce_budget && cap <= 0.0;
                        let cl = ms[lane].cache.as_deref().unwrap();
                        let st = ms[lane].actuator_energy.as_deref().unwrap();
                        let mut any_changed = false;
                        if zero_hold {
                            if n_h > 0 {
                                aud.cand_hinge_target[lane][..n_h]
                                    .copy_from_slice(&st.prev_hinge_target[..n_h]);
                            }
                            if any_hydro {
                                aud.cand_hydro_target[lane][..n]
                                    .copy_from_slice(&st.prev_hydro_target[..n]);
                            }
                            if collect_ledgers {
                                let sc = &mut scaled_cpgs[lane];
                                for k in 0..8 {
                                    sc[k] = cpgs[lane][k] * scales[lane];
                                }
                                if n_h > 0 {
                                    let turn = (turns[lane] * cl.geom.turn_sign).clamp(-0.75, 0.75);
                                    let turn_norm = (turn / (BEND_GAIN * 0.65)).clamp(-1.0, 1.0);
                                    let steer_lat = 0.65 * turn_norm;
                                    let bend_turn = turn * cl.geom.curv_scale;
                                    let b85 = 0.85 * bend_turn;
                                    let b35 = 0.35 * bend_turn;
                                    let hot = cl.hot_hinges_slice();
                                    let meta = cl.geom.hinge_meta_slice();
                                    let prev_h = &st.prev_hinge_target;
                                    for idx in 0..n_h {
                                        let hh = &hot[idx];
                                        let hm = &meta[idx];
                                        let act = sc[usize::from(hh.b_cpg_slot)].clamp(-1.0, 1.0);
                                        let tgt = Mechanics::compute_hinge_target_only(
                                            hh, hm, act, steer_lat, bend_turn, b85, b35,
                                        );
                                        if tgt.to_bits() != prev_h[idx].to_bits() {
                                            any_changed = true;
                                            break;
                                        }
                                    }
                                }
                                if any_hydro && !any_changed {
                                    let hot_n = cl.hot_nodes_slice();
                                    let cold_n = cl.cold_nodes_slice();
                                    let prev_hy = &st.prev_hydro_target;
                                    for i in 0..n {
                                        let hn = &hot_n[i];
                                        if hn.is_hydro {
                                            let p = hn.parent;
                                            let pi = usize::from(p);
                                            if p != 255 && pi < n {
                                                let act = sc[usize::from(hn.cpg_slot)].clamp(-1.0, 1.0);
                                                let cn = &cold_n[i];
                                                let des = cn.rest_len * (1.0 + cn.level_sign * 0.12 * act);
                                                if des.to_bits() != prev_hy[i].to_bits() {
                                                    any_changed = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            aud.clamped[lane] = any_changed;
                        } else {
                            let sc = &mut scaled_cpgs[lane];
                            for k in 0..8 {
                                sc[k] = cpgs[lane][k] * scales[lane];
                            }
                            if n_h > 0 {
                                let turn = (turns[lane] * cl.geom.turn_sign).clamp(-0.75, 0.75);
                                let turn_norm = (turn / (BEND_GAIN * 0.65)).clamp(-1.0, 1.0);
                                let steer_lat = 0.65 * turn_norm;
                                let bend_turn = turn * cl.geom.curv_scale;
                                let b85 = 0.85 * bend_turn;
                                let b35 = 0.35 * bend_turn;
                                let hot = cl.hot_hinges_slice();
                                let meta = cl.geom.hinge_meta_slice();
                                let cand_h = &mut aud.cand_hinge_target[lane];
                                let prev_h = &st.prev_hinge_target;
                                for idx in 0..n_h {
                                    let hh = &hot[idx];
                                    let hm = &meta[idx];
                                    let act = sc[usize::from(hh.b_cpg_slot)].clamp(-1.0, 1.0);
                                    let tgt = Mechanics::compute_hinge_target_only(
                                        hh, hm, act, steer_lat, bend_turn, b85, b35,
                                    );
                                    if tgt.to_bits() != prev_h[idx].to_bits() {
                                        any_changed = true;
                                    }
                                    cand_h[idx] = tgt;
                                }
                            }
                            if any_hydro {
                                let hot_n = cl.hot_nodes_slice();
                                let cold_n = cl.cold_nodes_slice();
                                let cand_hy = &mut aud.cand_hydro_target[lane];
                                let prev_hy = &st.prev_hydro_target;
                                for i in 0..n {
                                    let prev = prev_hy[i];
                                    let hn = &hot_n[i];
                                    if hn.is_hydro {
                                        let p = hn.parent;
                                        let pi = usize::from(p);
                                        if p != 255 && pi < n {
                                            let act = sc[usize::from(hn.cpg_slot)].clamp(-1.0, 1.0);
                                            let cn = &cold_n[i];
                                            let des = cn.rest_len * (1.0 + cn.level_sign * 0.12 * act);
                                            if des.to_bits() != prev.to_bits() {
                                                any_changed = true;
                                            }
                                            cand_hy[i] = des;
                                        } else {
                                            cand_hy[i] = prev;
                                        }
                                    } else {
                                        cand_hy[i] = prev;
                                    }
                                }
                            }
                            if any_changed {
                                aud.any_changed_mask |= 1u8 << lane;
                            }
                            aud.clamped[lane] = false;
                        }
                        aud.budget_j[lane] = cap;
                        aud.nonfinite[lane] = false;
                        aud.act_work_pos_j[lane] = 0.0;
                        aud.act_work_net_j[lane] = 0.0;
                        aud.substep_work_pos_j[lane] = 0.0;
                        aud.substep_work_net_j[lane] = 0.0;
                        if lane == 0 {
                            aud.fast_ledger_ok = !collect_ledgers;
                        }
                        if collect_ledgers {
                            if any_hydro {
                                for i in 0..n {
                                    aud.run_hydro_u_v[i][lane] = st.prev_hydro_u_j[i];
                                }
                            }
                            for idx in 0..n_h {
                                aud.run_hinge_u_v[idx][lane] = st.prev_hinge_u_j[idx];
                            }
                            if n_struts > 0 {
                                let su = st.strut_u_j();
                                let ns = su.len().min(n_struts);
                                for s_idx in 0..ns {
                                    aud.run_strut_u_v[s_idx][lane] = su[s_idx];
                                }
                                for s_idx in ns..n_struts {
                                    aud.run_strut_u_v[s_idx][lane] = 0.0;
                                }
                            }
                        } else {
                            aud.fast_ledger_ok &= st.prev_u_bounded;
                            if lane + 1 == $lanes && !aud.fast_ledger_ok {
                                backfill_run_u_v_cold(
                                    ms,
                                    n,
                                    n_h,
                                    n_struts,
                                    any_hydro,
                                    aud,
                                );
                            }
                        }
                    }
                }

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

                let mut rho_arr = [0.0f64; $lanes];
                let mut mu_arr = [0.0f64; $lanes];
                let mut g_eff_arr = [0.0f64; $lanes];
                let mut sea_arr = [0.0f64; $lanes];
                let mut gz_arr = [0.0f64; $lanes];
                {
                    let mut inv_mts = [0.0f64; $lanes];
                    let mut rest_fwds = [0.0f64; $lanes];
                    let mut flow_x_arr = [0.0f64; $lanes];
                    let mut flow_y_arr = [0.0f64; $lanes];
                    let mut flow_z_arr = [0.0f64; $lanes];
                    let mut ground_mu_arr = [0.0f64; $lanes];

                    for lane in 0..$lanes {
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

                    if !AUDIT {
                        for lane in 0..$lanes {
                            ms[lane].update_hinges_cpg(n, &scaled_cpgs[lane], turns[lane]);
                        }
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

                    let rho_v_top = $pack_fn(rho_arr);
                    let zero_top = <$vec_ty>::splat(0.0);
                    let rho_tri_v = if HAS_WEBS && !deep_water {
                        let one_third = <$vec_ty>::splat(1.0 / 3.0);
                        rho_v_top.vadd(rho_v_top).vadd(rho_v_top).vmul(one_third)
                    } else {
                        rho_v_top
                    };
                    let rho_tri_pos_mask = if HAS_WEBS {
                        rho_tri_v.vgt(zero_top).movemask()
                    } else {
                        0
                    };
                    if HAS_WEBS && rho_tri_pos_mask != 0 && rho_tri_pos_mask != $all_mask {
                        return unsafe { $exit_vzu(Err(BatchFail::General)) };
                    }
                    out.inv_mts = inv_mts;
                    out.rest_fwds = rest_fwds;
                    out.ground_mu_arr = ground_mu_arr;
                    out.sea_arr = sea_arr;
                    out.gz_arr = gz_arr;
                    out.all_mu_zero = ground_mu_arr.iter().all(|&m| m <= 0.0);
                    out.rho_tri_pos_mask = rho_tri_pos_mask;
                    out.flow_vx = $pack_fn(flow_x_arr);
                    out.flow_vy = $pack_fn(flow_y_arr);
                    out.flow_vz = $pack_fn(flow_z_arr);
                    out.sl_v = $pack_fn(sea_arr);
                    out.rho_tri_v = rho_tri_v;
                    out.inv_mt_v = $pack_fn(inv_mts);
                }

                let ms_ro: [&Mechanics; $lanes] = std::array::from_fn(|l| &*ms[l]);
                for l in 0..$lanes {
                    assert!(
                        ms_ro[l].pos.len() >= n
                            && ms_ro[l].velocity.len() >= n
                            && ms_ro[l].radii.len() >= n
                    );
                }
                let c_refs: [&MechanicsCache; $lanes] =
                    std::array::from_fn(|l| ms_ro[l].cache.as_deref().unwrap());
                let hots: [&[HotNode]; $lanes] =
                    std::array::from_fn(|l| &c_refs[l].hot_nodes_slice()[..n]);
                let colds: [&[ColdNode]; $lanes] =
                    std::array::from_fn(|l| &c_refs[l].cold_nodes_slice()[..n]);
                let hh_slices: [&[HotHinge]; $lanes] =
                    std::array::from_fn(|l| &c_refs[l].hot_hinges_slice()[..n_h]);
                let hm_slices: [&[HingeMeta]; $lanes] =
                    std::array::from_fn(|l| &c_refs[l].hinge_meta_slice()[..n_h]);
                let hf_slices: [&[HdFrame]; $lanes] =
                    std::array::from_fn(|l| &c_refs[l].hd_frames_slice()[..n_h]);

                {
                    let br_refs: [&Mat3; $lanes] =
                        std::array::from_fn(|l| &c_refs[l].last_rot);
                    if USE_PLANAR {
                        out.e1_v = [
                            $pack_fn(std::array::from_fn(|l| br_refs[l][0][0])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][1][0])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][2][0])),
                        ];
                        out.e2_v = [
                            $pack_fn(std::array::from_fn(|l| br_refs[l][0][1])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][1][1])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][2][1])),
                        ];
                        out.n0_v = [
                            $pack_fn(std::array::from_fn(|l| br_refs[l][0][2])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][1][2])),
                            $pack_fn(std::array::from_fn(|l| br_refs[l][2][2])),
                        ];
                    } else {
                        let zero = <$vec_ty>::splat(0.0);
                        out.e1_v = [zero; 3];
                        out.e2_v = [zero; 3];
                        out.n0_v = [zero; 3];
                    }
                }

                let all_same_nodes =
                    (1..$lanes).all(|l| std::sync::Arc::ptr_eq(&c_refs[0].nodes, &c_refs[l].nodes));
                let all_same_geom =
                    (1..$lanes).all(|l| std::sync::Arc::ptr_eq(&c_refs[0].geom, &c_refs[l].geom));

                // Node setup (hot homogeneous paths vs outlined heterogeneous cold path).
                {
                    let mut bx_v = <$vec_ty>::splat(0.0);
                    let mut by_v = bx_v;
                    let mut bz_v = bx_v;
                    let mut const_buoy_arr = [0.0f64; $lanes];

                    if all_same_nodes {
                        let hv = <$vec_ty>::splat(h);
                        let zero = bx_v;
                        let one = <$vec_ty>::splat(1.0);
                        let tol18 = <$vec_ty>::splat(1e-18);
                        let inf = <$vec_ty>::splat(f64::INFINITY);
                        let neg_inf = <$vec_ty>::splat(f64::NEG_INFINITY);
                        let rho_v = $pack_fn(rho_arr);
                        let g_eff_v = $pack_fn(g_eff_arr);
                        let gz_v = $pack_fn(gz_arr);
                        let sl_v = out.sl_v;
                        let half_cd_par_pel = <$vec_ty>::splat(0.5 * CD_PAR).vmul(rho_v);
                        let half_cd_perp_pel = <$vec_ty>::splat(0.5 * CD_PERP).vmul(rho_v);
                        let mut const_buoy_v = zero;
                        let hot0 = hots[0];
                        let cold0 = colds[0];

                        if !HAS_WEBS && !any_hydro {
                            for i in 0..n {
                                let pxi = $pack_fn(std::array::from_fn(|l| ms_ro[l].pos[i][0]));
                                let pyi = $pack_fn(std::array::from_fn(|l| ms_ro[l].pos[i][1]));
                                let pzi = $pack_fn(std::array::from_fn(|l| ms_ro[l].pos[i][2]));
                                w.px[i] = pxi;
                                w.py[i] = pyi;
                                w.pz[i] = pzi;
                                w.vx[i] = $pack_fn(std::array::from_fn(|l| ms_ro[l].velocity[i][0]));
                                w.vy[i] = $pack_fn(std::array::from_fn(|l| ms_ro[l].velocity[i][1]));
                                w.vz[i] = $pack_fn(std::array::from_fn(|l| ms_ro[l].velocity[i][2]));

                                let mi_i = <$vec_ty>::splat(hot0[i].mi);
                                w.mi[i] = mi_i;
                                bx_v = bx_v.vadd(mi_i.vmul(pxi));
                                by_v = by_v.vadd(mi_i.vmul(pyi));
                                bz_v = bz_v.vadd(mi_i.vmul(pzi));

                                let cn = &cold0[i];
                                w.t_len[i] = <$vec_ty>::splat(cn.rest_len);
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
                        } else {
                            let half = <$vec_ty>::splat(0.5);
                            let half_rho_v = half.vmul(rho_v);
                            let mu_v = if HAS_WEBS { $pack_fn(mu_arr) } else { zero };
                            let two = <$vec_ty>::splat(2.0);
                            for i in 0..n {
                                if HAS_WEBS {
                                    w.has_web_node[i] = false;
                                }
                                let pxi = $pack_fn(std::array::from_fn(|l| ms_ro[l].pos[i][0]));
                                let pyi = $pack_fn(std::array::from_fn(|l| ms_ro[l].pos[i][1]));
                                let pzi = $pack_fn(std::array::from_fn(|l| ms_ro[l].pos[i][2]));
                                w.px[i] = pxi;
                                w.py[i] = pyi;
                                w.pz[i] = pzi;
                                w.vx[i] = $pack_fn(std::array::from_fn(|l| ms_ro[l].velocity[i][0]));
                                w.vy[i] = $pack_fn(std::array::from_fn(|l| ms_ro[l].velocity[i][1]));
                                w.vz[i] = $pack_fn(std::array::from_fn(|l| ms_ro[l].velocity[i][2]));

                                let hn0 = &hot0[i];
                                if AUDIT && any_hydro {
                                    if let Some(aud) = aud_opt.as_deref_mut() {
                                        aud.is_hydro_bits[i] = if hn0.is_hydro {
                                            ((1u16 << $lanes) - 1) as u8
                                        } else {
                                            0
                                        };
                                    }
                                }
                                let cn0 = &cold0[i];
                                let mi_i = <$vec_ty>::splat(hn0.mi);
                                w.mi[i] = mi_i;
                                bx_v = bx_v.vadd(mi_i.vmul(pxi));
                                by_v = by_v.vadd(mi_i.vmul(pyi));
                                bz_v = bz_v.vadd(mi_i.vmul(pzi));

                                w.t_len[i] = if any_hydro && hn0.is_hydro {
                                    if AUDIT {
                                        let ch = &aud_opt.as_deref().unwrap().cand_hydro_target;
                                        $pack_fn(std::array::from_fn(|l| ch[l][i]))
                                    } else {
                                        let slot = usize::from(hn0.cpg_slot);
                                        let sign = cn0.level_sign;
                                        let rl = cn0.rest_len;
                                        $pack_fn(std::array::from_fn(|l| {
                                            let act = scaled_cpgs[l][slot].clamp(-1.0, 1.0);
                                            rl * (1.0 + sign * 0.12 * act)
                                        }))
                                    }
                                } else {
                                    <$vec_ty>::splat(cn0.rest_len)
                                };

                                let r_v_i = if HAS_WEBS || (any_hydro && hn0.is_hydro) {
                                    $pack_fn(std::array::from_fn(|l| ms_ro[l].radii[i]))
                                } else {
                                    <$vec_ty>::splat(cn0.r0)
                                };
                                w.r_v[i] = r_v_i;
                                w.z_floor[i] = if gz_fin {
                                    let zf_v = gz_v.vadd(r_v_i);
                                    <$vec_ty>::vselect(zf_v.vis_finite(), zf_v, neg_inf)
                                } else {
                                    neg_inf
                                };
                                w.z_ceil[i] = if !HAS_WEBS && !use_air && sl_fin {
                                    sl_v.vsub(r_v_i)
                                } else {
                                    inf
                                };

                                let (c_par_i, c_perp_i, cyl_i, area_i) = if HAS_WEBS {
                                    let (cp_v, cyl_v, ar_v) = if hn0.is_hydro {
                                        let two_r = two.vmul(r_v_i);
                                        let seg_len_v = <$vec_ty>::splat(cn0.seg_len);
                                        let mask_gt = seg_len_v.vgt(two_r);
                                        let m_bits = mask_gt.movemask();
                                        let (l_seg, log_ratio) = if m_bits == 0 {
                                            (two_r, <$vec_ty>::splat(2.0 * std::f64::consts::LN_2))
                                        } else {
                                            let x = r_v_i.vdiv(<$vec_ty>::splat(cn0.r0.max(1e-12)));
                                            let y = x.vsub(one).vdiv(x.vadd(one));
                                            let y2 = y.vmul(y);
                                            let p = <$vec_ty>::splat(1.0 / 7.0)
                                                .vadd(y2.vmul(<$vec_ty>::splat(1.0 / 9.0)));
                                            let p = <$vec_ty>::splat(1.0 / 5.0).vadd(y2.vmul(p));
                                            let p = <$vec_ty>::splat(1.0 / 3.0).vadd(y2.vmul(p));
                                            let p = one.vadd(y2.vmul(p));
                                            let pln = two.vmul(y).vmul(p);
                                            let lr = <$vec_ty>::splat(cn0.log_2l_r0)
                                                .vsub(pln)
                                                .vmax(<$vec_ty>::splat(0.4054651081081644));
                                            if m_bits == $all_mask {
                                                (seg_len_v, lr)
                                            } else {
                                                (
                                                    <$vec_ty>::vselect(mask_gt, seg_len_v, two_r),
                                                    <$vec_ty>::vselect(
                                                        mask_gt,
                                                        lr,
                                                        <$vec_ty>::splat(2.0 * std::f64::consts::LN_2),
                                                    ),
                                                )
                                            }
                                        };
                                        let slender = log_ratio.vadd(half).vmax(one);
                                        let cp_v = <$vec_ty>::splat(2.0 * std::f64::consts::PI)
                                            .vmul(mu_v)
                                            .vmul(l_seg)
                                            .vdiv(slender);
                                        let cyl_raw = <$vec_ty>::splat(0.5 * std::f64::consts::PI)
                                            .vmul(rho_v)
                                            .vmul(r_v_i)
                                            .vmul(r_v_i)
                                            .vmul(l_seg);
                                        let cyl_v = <$vec_ty>::vselect(rho_v.vgt(zero), cyl_raw, zero);
                                        (cp_v, cyl_v, two_r.vmul(l_seg))
                                    } else {
                                        let cp_v = mu_v.vmul(<$vec_ty>::splat(cn0.c_par_per_mu));
                                        let cyl_raw = rho_v.vmul(<$vec_ty>::splat(cn0.cyl_added_per_rho));
                                        let cyl_v = <$vec_ty>::vselect(rho_v.vgt(zero), cyl_raw, zero);
                                        (cp_v, cyl_v, <$vec_ty>::splat(cn0.area))
                                    };
                                    (cp_v, two.vmul(cp_v), cyl_v, ar_v)
                                } else {
                                    (
                                        <$vec_ty>::splat(cn0.c_par),
                                        <$vec_ty>::splat(cn0.c_perp),
                                        <$vec_ty>::splat(cn0.cyl_added),
                                        <$vec_ty>::splat(cn0.area),
                                    )
                                };
                                let m_par_i = mi_i;
                                let m_perp_i = mi_i.vadd(cyl_i);
                                w.m_par[i] = m_par_i;
                                w.m_perp[i] = m_perp_i;
                                if has_gravity {
                                    let fb_v = if HAS_WEBS {
                                        rho_v.vmul(<$vec_ty>::splat(cn0.vol_m3)).vmul(one).vmul(g_eff_v)
                                    } else {
                                        rho_v.vmul(<$vec_ty>::splat(cn0.vol_m3)).vmul(g_eff_v)
                                    };
                                    const_buoy_v = const_buoy_v.vadd(fb_v);
                                    w.net_g[i] = fb_v.vsub(mi_i.vmul(g_eff_v));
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
                                    w.half_q_par[i] = half_cd_par_pel.vmul(area_i);
                                    w.half_q_perp[i] = half_cd_perp_pel.vmul(area_i);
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
                        if has_gravity {
                            const_buoy_arr = const_buoy_v.to_array();
                        }
                    } else {
                        let mut out_com = [bx_v; 3];
                        pack_hetero_nodes_cold::<HAS_WEBS, AUDIT>(
                            n,
                            has_gravity,
                            use_air,
                            any_hydro,
                            gz_fin,
                            sl_fin,
                            h,
                            &ms_ro,
                            &hots,
                            &colds,
                            &rho_arr,
                            &mu_arr,
                            &sea_arr,
                            &gz_arr,
                            &g_eff_arr,
                            &scaled_cpgs,
                            aud_opt.as_deref().map(|a| &a.cand_hydro_target),
                            w,
                            &mut out_com,
                            &mut const_buoy_arr,
                        );
                        [bx_v, by_v, bz_v] = out_com;
                        if AUDIT && any_hydro {
                            if let Some(aud) = aud_opt.as_deref_mut() {
                                for i in 0..n {
                                    let mut mask = 0u8;
                                    for l in 0..$lanes {
                                        if hots[l][i].is_hydro {
                                            mask |= 1u8 << l;
                                        }
                                    }
                                    aud.is_hydro_bits[i] = mask;
                                }
                            }
                        }
                    }

                    out.const_buoy_arr = const_buoy_arr;
                    out.bx_v = bx_v;
                    out.by_v = by_v;
                    out.bz_v = bz_v;
                }

                // Hoisted edge geometry constants (jacobi weights, half_inv_l, max_arc_corr).
                {
                    let hot0 = hots[0];
                    if !any_hydro && all_same_nodes {
                        let one = <$vec_ty>::splat(1.0);
                        let cold0 = colds[0];
                        for i in 1..n {
                            let is_j = has_hub_edges && hot0[i].edge_jacobi_w < 0.999;
                            w.e_src_is_jac[i] = is_j;
                            w.e_wj[i] = if is_j {
                                <$vec_ty>::splat(hot0[i].edge_jacobi_w)
                            } else {
                                one
                            };
                            w.e_src_half_inv_l[i] = <$vec_ty>::splat(cold0[i].half_inv_rest_len);
                            w.e_src_max_arc[i] = <$vec_ty>::splat(cold0[i].max_arc_rest_len);
                        }
                    } else {
                        let zero = <$vec_ty>::splat(0.0);
                        let one = <$vec_ty>::splat(1.0);
                        let half = <$vec_ty>::splat(0.5);
                        let quarter = <$vec_ty>::splat(0.25);
                        let tol12 = <$vec_ty>::splat(1e-12);
                        for i in 1..n {
                            w.e_src_is_jac[i] = has_hub_edges && hot0[i].edge_jacobi_w < 0.999;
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
                }

                // Hoisted hinge parameters and HD target bases (skipping dead fields when unused).
                {
                    let hot0 = hots[0];
                    let zero = <$vec_ty>::splat(0.0);
                    let one = <$vec_ty>::splat(1.0);
                    let tol18 = <$vec_ty>::splat(1e-18);
                    let tol30 = <$vec_ty>::splat(1e-30);
                    for i in 1..n {
                        let p = hot0[i].parent;
                        assert!(p == 255 || usize::from(p) < n);
                    }
                    for idx in 0..n_h {
                        let hg0 = &hh_slices[0][idx];
                        let a_u8 = hg0.a;
                        let b_u8 = hg0.b;
                        let c_u8 = hg0.c;
                        assert!(
                            usize::from(a_u8) < n
                                && usize::from(b_u8) < n
                                && usize::from(c_u8) < n
                        );
                        w.h_u_edge[idx] = if hot0[usize::from(a_u8) & NODE_IX].parent == b_u8 {
                            a_u8
                        } else if hot0[usize::from(b_u8) & NODE_IX].parent == a_u8 {
                            b_u8
                        } else {
                            0
                        };
                        w.h_v_edge[idx] = if hot0[usize::from(c_u8) & NODE_IX].parent == b_u8 {
                            c_u8
                        } else if hot0[usize::from(b_u8) & NODE_IX].parent == c_u8 {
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
                        w.h_target[idx] = if AUDIT {
                            let cht = &aud_opt.as_deref().unwrap().cand_hinge_target;
                            $pack_fn(std::array::from_fn(|l| cht[l][idx]))
                        } else {
                            $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].target))
                        };
                        w.h_wj[idx] = if is_jac {
                            $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].jacobi_w))
                        } else {
                            one
                        };

                        let need_basis =
                            !hg0.unsigned_3d && (well_sup || (USE_PLANAR && hf_slices[0][idx].valid));
                        if (USE_PLANAR && !hg0.unsigned_3d) || need_basis {
                            let h_tgt_idx = w.h_target[idx];
                            let hd = w.ensure_hd_tail();
                            if USE_PLANAR && !hg0.unsigned_3d {
                                if AUDIT {
                                    let na_arr: [[f64; 3]; $lanes] = std::array::from_fn(|l| {
                                        mat3_mul_vec(&c_refs[l].last_rot, hm_slices[l][idx].n_ref)
                                    });
                                    hd.h_nact[idx] = [
                                        $pack_fn(std::array::from_fn(|l| na_arr[l][0])),
                                        $pack_fn(std::array::from_fn(|l| na_arr[l][1])),
                                        $pack_fn(std::array::from_fn(|l| na_arr[l][2])),
                                    ];
                                } else {
                                    hd.h_nact[idx] = [
                                        $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].n_active[0])),
                                        $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].n_active[1])),
                                        $pack_fn(std::array::from_fn(|l| hh_slices[l][idx].n_active[2])),
                                    ];
                                }
                            }
                            if need_basis {
                                let (vh_x, vh_y, vh_z, nb_x, nb_y, nb_z, phi_rest_v) = if all_same_geom {
                                    let hf0 = &hf_slices[0][idx];
                                    (
                                        <$vec_ty>::splat(hf0.vh_loc[0]),
                                        <$vec_ty>::splat(hf0.vh_loc[1]),
                                        <$vec_ty>::splat(hf0.vh_loc[2]),
                                        <$vec_ty>::splat(hf0.nb_loc[0]),
                                        <$vec_ty>::splat(hf0.nb_loc[1]),
                                        <$vec_ty>::splat(hf0.nb_loc[2]),
                                        <$vec_ty>::splat(hf0.phi_rest),
                                    )
                                } else {
                                    (
                                        $pack_fn(std::array::from_fn(|l| hf_slices[l][idx].vh_loc[0])),
                                        $pack_fn(std::array::from_fn(|l| hf_slices[l][idx].vh_loc[1])),
                                        $pack_fn(std::array::from_fn(|l| hf_slices[l][idx].vh_loc[2])),
                                        $pack_fn(std::array::from_fn(|l| hf_slices[l][idx].nb_loc[0])),
                                        $pack_fn(std::array::from_fn(|l| hf_slices[l][idx].nb_loc[1])),
                                        $pack_fn(std::array::from_fn(|l| hf_slices[l][idx].nb_loc[2])),
                                        $pack_fn(std::array::from_fn(|l| hf_slices[l][idx].phi_rest)),
                                    )
                                };
                                let vh_loc = [vh_x, vh_y, vh_z];
                                let nb_loc = [nb_x, nb_y, nb_z];
                                let motor_eff = h_tgt_idx.vsub(phi_rest_v);
                                let zero_me = motor_eff.veq(zero);
                                let zero_me_m = zero_me.movemask();
                                let dstar_loc = if zero_me_m == $all_mask {
                                    vh_loc
                                } else {
                                    let mut sc_out = core::mem::MaybeUninit::uninit();
                                    let (sm, cm) = unsafe {
                                        $sincos_sym_out_fn(&motor_eff, &mut sc_out);
                                        sc_out.assume_init()
                                    };
                                    let nv = dot3_v(nb_loc, vh_loc);
                                    let nxv = cross3_v(nb_loc, vh_loc);
                                    let k_nb = one.vsub(cm).vmul(nv);
                                    let raw = [
                                        cm.vmul(vh_x).vadd(sm.vmul(nxv[0])).vadd(k_nb.vmul(nb_x)),
                                        cm.vmul(vh_y).vadd(sm.vmul(nxv[1])).vadd(k_nb.vmul(nb_y)),
                                        cm.vmul(vh_z).vadd(sm.vmul(nxv[2])).vadd(k_nb.vmul(nb_z)),
                                    ];
                                    let n2 = dot3_v(raw, raw);
                                    let ok = n2.vgt(tol30).vand(n2.vis_finite());
                                    let safe_n2 = <$vec_ty>::vselect(ok, n2, one);
                                    let inv_n = one.vdiv(safe_n2.vsqrt());
                                    let normed = [
                                        <$vec_ty>::vselect(ok, raw[0].vmul(inv_n), vh_x),
                                        <$vec_ty>::vselect(ok, raw[1].vmul(inv_n), vh_y),
                                        <$vec_ty>::vselect(ok, raw[2].vmul(inv_n), vh_z),
                                    ];
                                    if zero_me_m == 0 {
                                        normed
                                    } else {
                                        [
                                            <$vec_ty>::vselect(zero_me, vh_x, normed[0]),
                                            <$vec_ty>::vselect(zero_me, vh_y, normed[1]),
                                            <$vec_ty>::vselect(zero_me, vh_z, normed[2]),
                                        ]
                                    }
                                };
                                let t_raw = cross3_v(nb_loc, dstar_loc);
                                let tr2 = dot3_v(t_raw, t_raw);
                                if tr2.vgt(tol18).vand(tr2.vis_finite()).movemask() == $all_mask {
                                    let inv_t = one.vdiv(tr2.vsqrt());
                                    let tin_loc = [
                                        t_raw[0].vmul(inv_t),
                                        t_raw[1].vmul(inv_t),
                                        t_raw[2].vmul(inv_t),
                                    ];
                                    let t2_loc = cross3_v(dstar_loc, tin_loc);
                                    hd.hd_dstar[idx] = dstar_loc;
                                    hd.hd_tin[idx] = tin_loc;
                                    hd.hd_t2[idx] = t2_loc;
                                } else {
                                    let tgt_arr = h_tgt_idx.to_array();
                                    pack_hd_target_basis_cold(idx, &tgt_arr, &hf_slices, hd);
                                }
                            }
                        }
                    }
                }

                // Hoisted struts + targets.
                if n_struts > 0 {
                    if all_same_nodes && all_same_geom {
                        let struts0 = c_refs[0].struts_slice();
                        assert!(struts0.len() >= n_struts);
                        let zero = <$vec_ty>::splat(0.0);
                        let one = <$vec_ty>::splat(1.0);
                        let half = <$vec_ty>::splat(0.5);
                        let quarter = <$vec_ty>::splat(0.25);
                        let two = <$vec_ty>::splat(2.0);
                        let tol12 = <$vec_ty>::splat(1e-12);
                        let hm0 = hm_slices[0];
                        let s_comp_v = <$vec_ty>::splat(strut_comp);
                        let nc_comp_v = <$vec_ty>::splat(4.0 * strut_comp);
                        for s_idx in 0..n_struts {
                            let cs0 = &struts0[s_idx];
                            w.s_src_u[s_idx] = cs0.u;
                            w.s_src_v[s_idx] = cs0.v;
                            let is_j = has_jacobi_struts && cs0.jacobi_w < 0.999;
                            w.s_src_is_jac[s_idx] = is_j;
                            w.s_wj[s_idx] = if is_j {
                                <$vec_ty>::splat(cs0.jacobi_w)
                            } else {
                                one
                            };
                            let (tl_v, sc_v) = if cs0.coupled_hinge >= 0 {
                                let h_idx = cs0.coupled_hinge as usize;
                                assert!(h_idx < n_h);
                                let target_a = w.h_target[h_idx];
                                let rest_l_v = <$vec_ty>::splat(cs0.rest_l);
                                let unchanged = if !any_hydro {
                                    let phi_abs_v = <$vec_ty>::splat(hm0[h_idx].phi_rest.abs());
                                    target_a.vabs().vsub(phi_abs_v).vabs().vle(tol12)
                                } else {
                                    zero.vgt(one)
                                };
                                let tl_v = if unchanged.movemask() == $all_mask {
                                    rest_l_v
                                } else {
                                    let lu = w.t_len[usize::from(cs0.u) & NODE_IX];
                                    let lv = w.t_len[usize::from(cs0.v) & NODE_IX];
                                    let mut cos_out = core::mem::MaybeUninit::uninit();
                                    unsafe { $cos_sym_out_fn(&target_a, &mut cos_out) };
                                    let cos_a = unsafe { cos_out.assume_init() };
                                    let min_sq = <$vec_ty>::splat(0.01 * cs0.rest_l * cs0.rest_l);
                                    let calc_tl = lu
                                        .vmul(lu)
                                        .vadd(lv.vmul(lv))
                                        .vadd(two.vmul(lu).vmul(lv).vmul(cos_a))
                                        .vmax(min_sq)
                                        .vsqrt();
                                    <$vec_ty>::vselect(unchanged, rest_l_v, calc_tl)
                                };
                                (tl_v, s_comp_v)
                            } else {
                                (<$vec_ty>::splat(cs0.rest_l), nc_comp_v)
                            };
                            w.s_tl[s_idx] = tl_v;
                            w.s_src_comp[s_idx] = sc_v;
                            let tl_ok = tl_v.vis_finite().vand(tl_v.vgt(tol12));
                            if tl_ok.movemask() == $all_mask {
                                w.s_src_half_inv_l[s_idx] = half.vdiv(tl_v);
                                w.s_src_max_arc[s_idx] = quarter.vmul(tl_v);
                            } else {
                                let safe_tl = <$vec_ty>::vselect(tl_ok, tl_v, one);
                                w.s_src_half_inv_l[s_idx] =
                                    <$vec_ty>::vselect(tl_ok, half.vdiv(safe_tl), zero);
                                w.s_src_max_arc[s_idx] =
                                    <$vec_ty>::vselect(tl_ok, quarter.vmul(tl_v), zero);
                            }
                        }
                    } else {
                        pack_hetero_struts_cold(
                            n,
                            n_struts,
                            has_jacobi_struts,
                            any_hydro,
                            strut_comp,
                            &c_refs,
                            &hh_slices,
                            &hm_slices,
                            aud_opt.as_deref().map(|a| &a.cand_hinge_target),
                            w,
                        );
                    }
                }

                if HAS_WEBS {
                    let webs0 = &c_refs[0].webs_slice()[..n_webs];
                    for wi in 0..n_webs {
                        assert!(
                            usize::from(webs0[wi][0]) < n
                                && usize::from(webs0[wi][1]) < n
                                && usize::from(webs0[wi][2]) < n
                        );
                        let a = usize::from(webs0[wi][0]) & NODE_IX;
                        let b = usize::from(webs0[wi][1]) & NODE_IX;
                        let c = usize::from(webs0[wi][2]) & NODE_IX;
                        w.web_a[wi] = webs0[wi][0];
                        w.web_b[wi] = webs0[wi][1];
                        w.web_c[wi] = webs0[wi][2];
                        w.web_mass_sum[wi] = w.mi[a].vadd(w.mi[b]).vadd(w.mi[c]);
                    }
                }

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
                for i in 0..n {
                    w.dpx[i] = w.old_px[i].vadd(w.dpf_x[i]);
                    w.dpy[i] = w.old_py[i].vadd(w.dpf_y[i]);
                    w.dpz[i] = w.old_pz[i].vadd(w.dpf_z[i]);
                }
                let mut unused_n = [zero; 3];
                project_planar_v(
                    n, &mut w.dpx, &mut w.dpy, &mut w.dpz, &w.mi, inv_mt_v, e1_v, e2_v, n0_v,
                    hots, inv_mts, br_refs, &mut unused_n,
                );
                for i in 0..n {
                    w.dpx[i] = w.dpx[i].vsub(w.old_px[i]);
                    w.dpy[i] = w.dpy[i].vsub(w.old_py[i]);
                    w.dpz[i] = w.dpz[i].vsub(w.old_pz[i]);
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
                        solve_hinges_gs_macro!(false, gs_h_ops_len, has_row5, w);
                    }
                    if let (Some(ts), Some(ref mut po)) = (t_sw, prof_out.as_deref_mut()) {
                        let now = std::time::Instant::now();
                        po[5] += now.saturating_duration_since(ts).as_nanos() as u64;
                        t_sw = Some(now);
                    }

                    if has_jacobi_hinges {
                        if jac_h_len > 0 {
                            zero_acc_v!();
                            solve_hinges_jac_macro!(false, jac_h_len, has_row5, w);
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
                            solve_hinges_jac_macro!(true, jac_h_len, has_row5, w);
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
                        solve_hinges_gs_macro!(true, gs_h_ops_len, has_row5, w);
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
            extern $abi fn build_substep_constraints<const HAS_WEBS: bool, const ALL_WEB_COV: bool, const USE_PLANAR: bool, const AUDIT: bool>(
                n: usize,
                n_h: usize,
                n_struts: usize,
                has_hub_edges: bool,
                has_jacobi_hinges: bool,
                has_jacobi_struts: bool,
                any_sub_gnd: bool,
                sub_grounded_all: bool,
                seed_dp: bool,
                len_comp_v: $vec_ty,
                plane_n: [$vec_ty; 3],
                hot0: &[HotNode],
                hh0: &[HotHinge],
                hf0_slice: &[HdFrame],
                w: &mut Proto3Work<$vec_ty, $lanes>,
                counts_out: &mut [usize; 9],
                mut aud_opt: Option<&mut Proto3AuditBuf<$lanes>>,
            ) -> Result<(), BatchFail> {
                assert!(
                    n <= INLINE_NODES
                        && n_h <= MAX_PAIR_HINGES
                        && n_struts <= INLINE_STRUTS
                        && hot0.len() >= n
                        && hh0.len() >= n_h
                        && hf0_slice.len() >= n_h
                );
                let n = n.min(INLINE_NODES);
                let n_h = n_h.min(MAX_PAIR_HINGES);
                let n_struts = n_struts.min(INLINE_STRUTS);
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let tol24 = <$vec_ty>::splat(1e-24);
                let tol30 = <$vec_ty>::splat(1e-30);
                let c020 = <$vec_ty>::splat(0.20);
                let max_step = <$vec_ty>::splat(0.006);
                let inf = <$vec_ty>::splat(f64::INFINITY);
                let lim_dp = <$vec_ty>::splat(1.0e30);
                let mut grad_ok0 = one.veq(one);
                let mut grad_ok1 = grad_ok0;
                let mut grad_ok2 = grad_ok0;
                if AUDIT {
                    if let Some(aud) = aud_opt.as_deref_mut() {
                        aud.h3_planar_valid_mask = 0;
                    }
                }

                let mut n_gs_e = 0usize;
                let mut n_jac_e = 0usize;
                for i in 1..n {
                    let p = hot0[i].parent;
                    if p == 255 {
                        continue;
                    }
                    let pi = usize::from(p) & NODE_IX;
                    let e_bit = (1 as NodeMask) << (i & NODE_IX);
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
                    let wv = weff_apply::<HAS_WEBS, ALL_WEB_COV>(w, i, g);
                    let wu = weff_apply::<HAS_WEBS, ALL_WEB_COV>(w, pi, g);
                    let den = dot3_v(g, wv).vadd(dot3_v(g, wu)).vadd(len_comp_v);
                    let den_mask = den.vgt(tol24).vand(den.vis_finite()).movemask();
                    if den_mask == 0 {
                        continue;
                    }
                    if den_mask != $all_mask {
                        return unsafe { $exit_vzu(Err(BatchFail::General)) };
                    }
                    let e = if has_hub_edges && w.e_src_is_jac[i] {
                        let slot = n_jac_e.min(INLINE_NODES - 1);
                        n_jac_e += 1;
                        &mut w.jac_edges[slot]
                    } else {
                        let slot = n_gs_e.min(INLINE_NODES - 1);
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
                    let hg0 = &hh0[idx];
                    let (a, b, c) = (
                        usize::from(hg0.a) & NODE_IX,
                        usize::from(hg0.b) & NODE_IX,
                        usize::from(hg0.c) & NODE_IX,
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
                        let hf0 = &hf0_slice[idx];
                        if w.h_well_sup[idx] || hf0.valid {
                            let prev_n_lh5 = n_lh5;
                            if !eval_hd_pair_and_push_v::<HAS_WEBS, ALL_WEB_COV>(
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
                            if n_lh5 > prev_n_lh5 {
                                if AUDIT {
                                    if let Some(aud) = aud_opt.as_deref_mut() {
                                        aud.h5_pair_src[prev_n_lh5 / 2] = idx as u8;
                                    }
                                    if let Some(hd) = w.hd_tail.as_deref() {
                                        for r in &hd.h_rows5[prev_n_lh5..n_lh5] {
                                            let len = usize::from(r.len).min(5);
                                            for k in 0..len {
                                                grad_ok0 = grad_ok0.vand(r.gw[k][0].vabs().vle(lim_dp));
                                                grad_ok1 = grad_ok1.vand(r.gw[k][1].vabs().vle(lim_dp));
                                                grad_ok2 = grad_ok2.vand(r.gw[k][2].vabs().vle(lim_dp));
                                            }
                                        }
                                    }
                                }
                            }
                            used_hd = true;
                        }
                    }
                    if !used_hd {
                        let hr_idx = n_lh3.min(MAX_PAIR_HINGES - 1);
                        let (err0, [ga, gb, gc]) = if USE_PLANAR && !hg0.unsigned_3d && in_plane {
                            let mut h_out = core::mem::MaybeUninit::uninit();
                            let (u, v, u2, v2) = uv_opt.take().unwrap();
                            let h_ok = if u2
                                .vge(tol24)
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
                            };
                            if !h_ok {
                                return unsafe { $exit_vzu(Err(BatchFail::General)) };
                            }
                            let (err_p, phi_p, grads_p) = unsafe { h_out.assume_init() };
                            if AUDIT {
                                if let Some(aud) = aud_opt.as_deref_mut() {
                                    if hr_idx < MAX_PAIR_HINGES {
                                        aud.h3_planar_phi[hr_idx] = phi_p.to_array();
                                        aud.h3_planar_valid_mask |= (1 as HingeMask) << hr_idx;
                                    }
                                }
                            }
                            (err_p, grads_p)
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
                            eval_unsigned3d_hinge_macro!(u, v, tgt)
                        };
                        let wa = weff_apply::<HAS_WEBS, ALL_WEB_COV>(w, a, ga);
                        let wb = weff_apply::<HAS_WEBS, ALL_WEB_COV>(w, b, gb);
                        let wc = weff_apply::<HAS_WEBS, ALL_WEB_COV>(w, c, gc);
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
                        if AUDIT {
                            if let Some(aud) = aud_opt.as_deref_mut() {
                                aud.h3_src[hr_idx] = idx as u8;
                            }
                            grad_ok0 = grad_ok0
                                .vand(ga[0].vabs().vle(lim_dp))
                                .vand(gb[0].vabs().vle(lim_dp))
                                .vand(gc[0].vabs().vle(lim_dp));
                            grad_ok1 = grad_ok1
                                .vand(ga[1].vabs().vle(lim_dp))
                                .vand(gb[1].vabs().vle(lim_dp))
                                .vand(gc[1].vabs().vle(lim_dp));
                            grad_ok2 = grad_ok2
                                .vand(ga[2].vabs().vle(lim_dp))
                                .vand(gb[2].vabs().vle(lim_dp))
                                .vand(gc[2].vabs().vle(lim_dp));
                        }
                        let hr = &mut w.h_rows3[hr_idx];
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
                        let op = hr_idx as u8;
                        n_lh3 += 1;
                        if is_jac {
                            w.jac_h_pair[jac_h_len.min(MAX_PAIR_HINGES - 1)] = [op, 0xff];
                            jac_h_len += 1;
                        } else {
                            w.gs_h_ops[gs_h_ops_len.min(2 * MAX_PAIR_HINGES - 1)] = op;
                            gs_h_ops_len += 1;
                        }
                    }
                }

                let mut n_gs_s = 0usize;
                let mut n_jac_s = 0usize;
                if n_struts > 0 {
                    for s_idx in 0..n_struts {
                        let (ui, vi) = (
                            usize::from(w.s_src_u[s_idx]) & NODE_IX,
                            usize::from(w.s_src_v[s_idx]) & NODE_IX,
                        );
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
                        let wv = weff_apply::<HAS_WEBS, ALL_WEB_COV>(w, vi, g);
                        let wu = weff_apply::<HAS_WEBS, ALL_WEB_COV>(w, ui, g);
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
                            let slot = n_jac_s.min(INLINE_STRUTS - 1);
                            if AUDIT {
                                if let Some(aud) = aud_opt.as_deref_mut() {
                                    aud.jac_s_src[slot] = s_idx as u8;
                                }
                            }
                            n_jac_s += 1;
                            &mut w.jac_struts[slot]
                        } else {
                            let slot = n_gs_s.min(INLINE_STRUTS - 1);
                            if AUDIT {
                                if let Some(aud) = aud_opt.as_deref_mut() {
                                    aud.gs_s_src[slot] = s_idx as u8;
                                }
                            }
                            n_gs_s += 1;
                            &mut w.gs_struts[slot]
                        };
                        if AUDIT {
                            grad_ok0 = grad_ok0.vand(g[0].vabs().vle(lim_dp));
                            grad_ok1 = grad_ok1.vand(g[1].vabs().vle(lim_dp));
                            grad_ok2 = grad_ok2.vand(g[2].vabs().vle(lim_dp));
                        }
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

                if seed_dp {
                    for i in 0..n {
                        w.dpx[i] = w.dpf_x[i];
                        w.dpy[i] = w.dpf_y[i];
                        w.dpz[i] = w.dpf_z[i];
                    }
                }
                if any_sub_gnd {
                    for i in 0..n {
                        w.lam_n[i] = zero;
                        w.lam_tx[i] = zero;
                        w.lam_ty[i] = zero;
                    }
                }
                if AUDIT {
                    w.audit_grad_ok =
                        (grad_ok0.vand(grad_ok1).vand(grad_ok2)).movemask() == $all_mask;
                }
                *counts_out = [
                    n_gs_e,
                    n_jac_e,
                    n_gs_s,
                    n_jac_s,
                    gs_h_ops_len,
                    jac_h_len,
                    usize::from(n_lh5 > 0),
                    n_lh3,
                    n_lh5,
                ];
                unsafe { $vzu_ptr_with(counts_out.as_ptr(), Ok(())) }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            unsafe fn audit_substep0_act_work<const USE_PLANAR: bool>(
                n: usize,
                any_hydro: bool,
                sub_gnd_mask: i32,
                plane_n: [$vec_ty; 3],
                n_gs_e: usize,
                n_jac_e: usize,
                n_gs_s: usize,
                n_jac_s: usize,
                n_lh3: usize,
                n_lh5: usize,
                inv_h2: f64,
                w: &Proto3Work<$vec_ty, $lanes>,
                hots: &[&[HotNode]; $lanes],
                hh_slices: &[&[HotHinge]; $lanes],
                hf_slices: &[&[HdFrame]; $lanes],
                c_refs: &[&MechanicsCache; $lanes],
                st_refs: &[&ActuatorEnergyState; $lanes],
                aud: &mut Proto3AuditBuf<$lanes>,
            ) {
                let changed_mask = aud.any_changed_mask;
                if changed_mask == 0 {
                    return;
                }
                let inv_h2_v = <$vec_ty>::splat(inv_h2);

                if any_hydro {
                    for e in w.gs_edges[..n_gs_e]
                        .iter()
                        .chain(w.jac_edges[..n_jac_e].iter())
                    {
                        let vi = usize::from(e.v);
                        let f1_a = e.lam.vmul(inv_h2_v).to_array();
                        for l in 0..$lanes {
                            if (changed_mask & (1u8 << l)) == 0 || !hots[l][vi].is_hydro {
                                continue;
                            }
                            let f1 = f1_a[l];
                            let dca =
                                st_refs[l].prev_hydro_target[vi] - aud.cand_hydro_target[l][vi];
                            let wact = -f1 * dca;
                            aud.act_work_net_j[l] += wact;
                            if dca != 0.0 && wact > 0.0 {
                                aud.act_work_pos_j[l] += wact;
                            }
                            if !f1.is_finite() {
                                aud.nonfinite[l] = true;
                            }
                        }
                    }
                }

                let mut old_p =
                    [core::mem::MaybeUninit::<[[f64; 3]; INLINE_NODES]>::uninit(); $lanes];
                let mut old_p_loaded_mask = 0u8;

                if n_lh3 > 0 {
                    let (pnx, pny, pnz) = (
                        plane_n[0].to_array(),
                        plane_n[1].to_array(),
                        plane_n[2].to_array(),
                    );
                    for hr_idx in 0..n_lh3 {
                        let idx = usize::from(aud.h3_src[hr_idx]);
                        let r = &w.h_rows3[hr_idx];
                        let f1_a = r.lam.vmul(inv_h2_v).to_array();
                        let c0_a = r.c0.to_array();
                        let [a, b, c] = [
                            usize::from(r.nodes[0]),
                            usize::from(r.nodes[1]),
                            usize::from(r.nodes[2]),
                        ];
                        for l in 0..$lanes {
                            if (changed_mask & (1u8 << l)) == 0 {
                                continue;
                            }
                            let f1 = f1_a[l];
                            if !f1.is_finite() {
                                aud.nonfinite[l] = true;
                            }
                            let prev_t = st_refs[l].prev_hinge_target[idx];
                            let cand_t = aud.cand_hinge_target[l][idx];
                            if cand_t.to_bits() == prev_t.to_bits() {
                                aud.act_work_net_j[l] += -f1 * 0.0;
                                continue;
                            }
                            let with_contact = (sub_gnd_mask & (1 << l)) != 0;
                            let hh = &hh_slices[l][idx];
                            let in_plane = !with_contact
                                && USE_PLANAR
                                && !hh.unsigned_3d
                                && !hf_slices[l][idx].well_supported();
                            let dca = if in_plane && (aud.h3_planar_valid_mask & ((1 as HingeMask) << hr_idx)) != 0 {
                                let err0 = c0_a[l];
                                let phi = aud.h3_planar_phi[hr_idx][l];
                                let err_c = wrap_hinge_err(phi - cand_t);
                                if (err_c - err0).abs() <= 1e-12 {
                                    let err_p = wrap_hinge_err(phi - prev_t);
                                    let d = err0 - err_p;
                                    if d.abs() <= std::f64::consts::PI {
                                        d
                                    } else {
                                        prev_t - cand_t
                                    }
                                } else {
                                    let eff_cand = if hh.unsigned_3d { cand_t } else { cand_t.abs() };
                                    let eff_prev = if hh.unsigned_3d { prev_t } else { prev_t.abs() };
                                    eff_prev - eff_cand
                                }
                            } else {
                                let old_p_l: &[[f64; 3]] = if in_plane {
                                    if (old_p_loaded_mask & (1u8 << l)) == 0 {
                                        let slot = old_p[l].as_mut_ptr();
                                        for i in 0..n {
                                            // SAFETY: initializes `0..n` before `old_p_l` reads `0..n`.
                                            unsafe {
                                                (*slot)[i] = [
                                                    w.old_px[i].to_array()[l],
                                                    w.old_py[i].to_array()[l],
                                                    w.old_pz[i].to_array()[l],
                                                ];
                                            }
                                        }
                                        old_p_loaded_mask |= 1u8 << l;
                                    }
                                    // SAFETY: `old_p_loaded_mask` guarantees `0..n` were initialized.
                                    unsafe { &(&*old_p[l].as_ptr())[..n] }
                                } else {
                                    &[]
                                };
                                let n_active = if in_plane {
                                    let hd = w.hd_tail.as_deref().unwrap();
                                    [
                                        hd.h_nact[idx][0].to_array()[l],
                                        hd.h_nact[idx][1].to_array()[l],
                                        hd.h_nact[idx][2].to_array()[l],
                                    ]
                                } else {
                                    [0.0; 3]
                                };
                                compute_h3_dca_scalar(
                                    a,
                                    b,
                                    c,
                                    c0_a[l],
                                    hh.unsigned_3d,
                                    n_active,
                                    in_plane,
                                    [pnx[l], pny[l], pnz[l]],
                                    old_p_l,
                                    prev_t,
                                    cand_t,
                                )
                            };
                            let wact = -f1 * dca;
                            aud.act_work_net_j[l] += wact;
                            if dca != 0.0 && wact > 0.0 {
                                aud.act_work_pos_j[l] += wact;
                            }
                        }
                    }
                }

                let n5 = n_lh5 / 2;
                if n5 > 0 {
                    let hr5 = &w.hd_tail.as_deref().unwrap().h_rows5;
                    for pk in 0..n5 {
                        let s1 = 2 * pk;
                        let s2 = s1 + 1;
                        let idx = usize::from(aud.h5_pair_src[pk]);
                        let r1 = &hr5[s1];
                        let r2 = &hr5[s2];
                        let f1_0_a = r1.lam.vmul(inv_h2_v).to_array();
                        let f1_1_a = r2.lam.vmul(inv_h2_v).to_array();
                        let c0_0_a = r1.c0.to_array();
                        let c0_1_a = r2.c0.to_array();
                        for l in 0..$lanes {
                            if (changed_mask & (1u8 << l)) == 0 {
                                continue;
                            }
                            let f1_0 = f1_0_a[l];
                            let f1_1 = f1_1_a[l];
                            if !f1_0.is_finite() || !f1_1.is_finite() {
                                aud.nonfinite[l] = true;
                            }
                            let prev_t = st_refs[l].prev_hinge_target[idx];
                            let cand_t = aud.cand_hinge_target[l][idx];
                            if cand_t.to_bits() == prev_t.to_bits() {
                                aud.act_work_net_j[l] += (-f1_0 * 0.0) + (-f1_1 * 0.0);
                                continue;
                            }
                            if (old_p_loaded_mask & (1u8 << l)) == 0 {
                                let slot = old_p[l].as_mut_ptr();
                                for i in 0..n {
                                    // SAFETY: initializes `0..n` before `old_p_l` reads `0..n`.
                                    unsafe {
                                        (*slot)[i] = [
                                            w.old_px[i].to_array()[l],
                                            w.old_py[i].to_array()[l],
                                            w.old_pz[i].to_array()[l],
                                        ];
                                    }
                                }
                                old_p_loaded_mask |= 1u8 << l;
                            }
                            // SAFETY: `old_p_loaded_mask` guarantees `0..n` were initialized.
                            let old_p_l: &[[f64; 3]] = unsafe { &(&*old_p[l].as_ptr())[..n] };
                            let hh = &hh_slices[l][idx];
                            let dca = compute_h5_pair_dca_scalar(
                                c0_0_a[l],
                                c0_1_a[l],
                                usize::from(hh.a),
                                usize::from(hh.b),
                                usize::from(hh.c),
                                &hf_slices[l][idx],
                                old_p_l,
                                prev_t,
                                cand_t,
                            );
                            let wact = (-f1_0 * dca[0]) + (-f1_1 * dca[1]);
                            aud.act_work_net_j[l] += wact;
                            if (dca[0] != 0.0 || dca[1] != 0.0) && wact > 0.0 {
                                aud.act_work_pos_j[l] += wact;
                            }
                        }
                    }
                }

                if n_gs_s + n_jac_s > 0 {
                    for (st_r, &src_idx) in w.gs_struts[..n_gs_s]
                        .iter()
                        .zip(aud.gs_s_src[..n_gs_s].iter())
                        .chain(
                            w.jac_struts[..n_jac_s]
                                .iter()
                                .zip(aud.jac_s_src[..n_jac_s].iter()),
                        )
                    {
                        let s_idx = usize::from(src_idx);
                        let f1_a = st_r.lam.vmul(inv_h2_v).to_array();
                        for l in 0..$lanes {
                            if (changed_mask & (1u8 << l)) == 0 {
                                continue;
                            }
                            let cross_struts = c_refs[l].struts_slice();
                            let Some(cs) = cross_struts.get(s_idx) else {
                                continue;
                            };
                            if cs.coupled_hinge < 0 {
                                continue;
                            }
                            let f1 = f1_a[l];
                            if !f1.is_finite() {
                                aud.nonfinite[l] = true;
                            }
                            let hinge_meta = c_refs[l].hinge_meta_slice();
                            let n_h_l = c_refs[l].n_hinges.min(MAX_HINGES);
                            let st_l = st_refs[l];
                            let h_idx = cs.coupled_hinge as usize;
                            let c_ui = usize::from(cs.u);
                            let c_vi = usize::from(cs.v);
                            let dca = if h_idx < n_h_l && c_ui < n && c_vi < n {
                                let prev_u = st_l.prev_hydro_target[c_ui];
                                let prev_v = st_l.prev_hydro_target[c_vi];
                                let cand_u = if any_hydro {
                                    aud.cand_hydro_target[l][c_ui]
                                } else {
                                    prev_u
                                };
                                let cand_v = if any_hydro {
                                    aud.cand_hydro_target[l][c_vi]
                                } else {
                                    prev_v
                                };
                                let s_prev = resolve_coupled_strut_length(
                                    cs,
                                    prev_u,
                                    prev_v,
                                    st_l.prev_hinge_target[h_idx],
                                    hinge_meta[h_idx].phi_rest,
                                    any_hydro,
                                );
                                let s_cand = resolve_coupled_strut_length(
                                    cs,
                                    cand_u,
                                    cand_v,
                                    aud.cand_hinge_target[l][h_idx],
                                    hinge_meta[h_idx].phi_rest,
                                    any_hydro,
                                );
                                s_prev - s_cand
                            } else {
                                0.0
                            };
                            let wact = -f1 * dca;
                            aud.act_work_net_j[l] += wact;
                            if dca != 0.0 && wact > 0.0 {
                                aud.act_work_pos_j[l] += wact;
                            }
                        }
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            unsafe fn audit_substep_work_and_stage_all<const FINAL: bool>(
                n: usize,
                n_h: usize,
                n_struts: usize,
                any_hydro: bool,
                n_gs_e: usize,
                n_jac_e: usize,
                n_gs_s: usize,
                n_jac_s: usize,
                n_lh3: usize,
                n_lh5: usize,
                h2: f64,
                inv_h2: f64,
                len_comp: f64,
                w: &Proto3Work<$vec_ty, $lanes>,
                hots: &[&[HotNode]; $lanes],
                c_refs: &[&MechanicsCache; $lanes],
                aud: &mut Proto3AuditBuf<$lanes>,
            ) {
                let hr5_opt = if n_lh5 > 0 {
                    Some(&w.hd_tail.as_deref().unwrap().h_rows5[..])
                } else {
                    None
                };
                let n5 = n_lh5 / 2;
                let zero = <$vec_ty>::splat(0.0);
                let one = <$vec_ty>::splat(1.0);
                let half_v = <$vec_ty>::splat(0.5);
                let h2_v = <$vec_ty>::splat(h2);
                let inv_h2_v = <$vec_ty>::splat(inv_h2);
                let half_alpha_edge_v = <$vec_ty>::splat(0.5 * (len_comp * h2));
                let half_hlc_v = <$vec_ty>::splat(0.5 * HYDRO_LEN_COMPLIANCE);
                let all_ones = all_true_mask_v();

                if FINAL {
                    for i in 0..n {
                        aud.stage_edge_f_v[i] = [0.0; $lanes];
                        aud.stage_edge_u_v[i] = [0.0; $lanes];
                        if any_hydro {
                            aud.stage_hydro_f_v[i] = [0.0; $lanes];
                            aud.stage_hydro_u_v[i] = [0.0; $lanes];
                        }
                    }
                    for idx in 0..n_h {
                        aud.stage_hinge_f0_v[idx] = [0.0; $lanes];
                        aud.stage_hinge_f1_v[idx] = [0.0; $lanes];
                        aud.stage_hinge_u_v[idx] = [0.0; $lanes];
                    }
                    for s_idx in 0..n_struts {
                        aud.stage_strut_f_v[s_idx] = [0.0; $lanes];
                        aud.stage_strut_u_v[s_idx] = [0.0; $lanes];
                    }
                }

                let mut work_net_v = load_lanes(&aud.substep_work_net_j);
                let mut work_pos_v = load_lanes(&aud.substep_work_pos_j);
                let mut nf_mask_v = zero.vgt(one);

                if any_hydro || FINAL {
                    let mut is_hydro_v = [nf_mask_v; INLINE_NODES];
                    let mut visited_hydro_v = [nf_mask_v; INLINE_NODES];
                    if any_hydro {
                        for vi in 0..n {
                            is_hydro_v[vi] = $pack_fn(std::array::from_fn(|l| {
                                if hots[l][vi].is_hydro { 1.0 } else { 0.0 }
                            }))
                            .vgt(zero);
                        }
                    }
                    let mut g_i = 0usize;
                    let mut j_i = 0usize;
                    while g_i < n_gs_e || j_i < n_jac_e {
                        let take_gs = if g_i < n_gs_e && j_i < n_jac_e {
                            w.gs_edges[g_i].v <= w.jac_edges[j_i].v
                        } else {
                            g_i < n_gs_e
                        };
                        let e = if take_gs {
                            let row = &w.gs_edges[g_i];
                            g_i += 1;
                            row
                        } else {
                            let row = &w.jac_edges[j_i];
                            j_i += 1;
                            row
                        };
                        let vi = usize::from(e.v);
                        let ui = usize::from(e.u);
                        let f1_v = e.lam.vmul(inv_h2_v);
                        if any_hydro && vi < n && ui < n {
                            let hm = is_hydro_v[vi];
                            let hm_bits = hm.movemask();
                            if hm_bits != 0 {
                                visited_hydro_v[vi] = visited_hydro_v[vi].vor(hm);
                                let rel_dx = w.dpx[vi].vsub(w.dpx[ui]);
                                let rel_dy = w.dpy[vi].vsub(w.dpy[ui]);
                                let rel_dz = w.dpz[vi].vsub(w.dpz[ui]);
                                let d_par = e
                                    .gx
                                    .vmul(rel_dx)
                                    .vadd(e.gy.vmul(rel_dy))
                                    .vadd(e.gz.vmul(rel_dz));
                                let u1_w = zero.vadd(half_alpha_edge_v.vmul(f1_v).vmul(f1_v));
                                let w_e = zero.vadd(f1_v.vmul(d_par));
                                let prev_u = load_lanes(&aud.run_hydro_u_v[vi]);
                                let u1_fin = u1_w.vis_finite();
                                let write_u_m = hm.vand(u1_fin);
                                store_lanes(
                                    &mut aud.run_hydro_u_v[vi],
                                    <$vec_ty>::vselect(write_u_m, u1_w, prev_u),
                                );
                                let dw = w_e.vadd(u1_w.vsub(prev_u));
                                let dw_fin = dw.vis_finite();
                                nf_mask_v = nf_mask_v.vor(dw_fin.vandnot(hm));
                                let add_net_m = hm.vand(dw_fin);
                                let add_pos_m = add_net_m.vand(dw.vgt(zero));
                                work_net_v = work_net_v.vadd(<$vec_ty>::vselect(add_net_m, dw, zero));
                                work_pos_v = work_pos_v.vadd(<$vec_ty>::vselect(add_pos_m, dw, zero));
                            }
                        }
                        if FINAL {
                            let u1_c = half_hlc_v.vmul(f1_v).vmul(f1_v);
                            let f_fin = f1_v.vis_finite();
                            let u_fin = u1_c.vis_finite();
                            nf_mask_v = nf_mask_v.vor(f_fin.vand(u_fin).vandnot(all_ones));
                            if vi < n {
                                if any_hydro {
                                    let hm = is_hydro_v[vi];
                                    let cur_hf = load_lanes(&aud.stage_hydro_f_v[vi]);
                                    let cur_hu = load_lanes(&aud.stage_hydro_u_v[vi]);
                                    store_lanes(
                                        &mut aud.stage_hydro_f_v[vi],
                                        <$vec_ty>::vselect(hm.vand(f_fin), f1_v, cur_hf),
                                    );
                                    store_lanes(
                                        &mut aud.stage_hydro_u_v[vi],
                                        <$vec_ty>::vselect(hm.vand(u_fin), u1_c, cur_hu),
                                    );
                                    let nhm = hm.vandnot(all_ones);
                                    let cur_ef = load_lanes(&aud.stage_edge_f_v[vi]);
                                    let cur_eu = load_lanes(&aud.stage_edge_u_v[vi]);
                                    store_lanes(
                                        &mut aud.stage_edge_f_v[vi],
                                        <$vec_ty>::vselect(nhm.vand(f_fin), f1_v, cur_ef),
                                    );
                                    store_lanes(
                                        &mut aud.stage_edge_u_v[vi],
                                        <$vec_ty>::vselect(nhm.vand(u_fin), u1_c, cur_eu),
                                    );
                                } else {
                                    let cur_ef = load_lanes(&aud.stage_edge_f_v[vi]);
                                    let cur_eu = load_lanes(&aud.stage_edge_u_v[vi]);
                                    store_lanes(
                                        &mut aud.stage_edge_f_v[vi],
                                        <$vec_ty>::vselect(f_fin, f1_v, cur_ef),
                                    );
                                    store_lanes(
                                        &mut aud.stage_edge_u_v[vi],
                                        <$vec_ty>::vselect(u_fin, u1_c, cur_eu),
                                    );
                                }
                            }
                        }
                    }
                    if any_hydro {
                        for i in 0..n {
                            let vm = visited_hydro_v[i];
                            if vm.movemask() != $all_mask {
                                let cur = load_lanes(&aud.run_hydro_u_v[i]);
                                store_lanes(
                                    &mut aud.run_hydro_u_v[i],
                                    <$vec_ty>::vselect(vm, cur, zero),
                                );
                            }
                        }
                    }
                }

                if n_h > 0 {
                    let mut visited_hinge = [false; MAX_PAIR_HINGES];
                    let mut i3 = 0usize;
                    let mut i5 = 0usize;
                    while i3 < n_lh3 || i5 < n5 {
                        let take_h3 = if i3 < n_lh3 && i5 < n5 {
                            aud.h3_src[i3] <= aud.h5_pair_src[i5]
                        } else {
                            i3 < n_lh3
                        };
                        let (idx, w_op_v, u1_v, u1_commit_v, f1_0_v, f1_1_v, f_pair_fin) = if take_h3 {
                            let idx = usize::from(aud.h3_src[i3]);
                            let r = &w.h_rows3[i3];
                            i3 += 1;
                            let [a, b, c] = [
                                usize::from(r.nodes[0]),
                                usize::from(r.nodes[1]),
                                usize::from(r.nodes[2]),
                            ];
                            let da = r
                                .gx[0]
                                .vmul(w.dpx[a])
                                .vadd(r.gy[0].vmul(w.dpy[a]))
                                .vadd(r.gz[0].vmul(w.dpz[a]));
                            let db = r
                                .gx[1]
                                .vmul(w.dpx[b])
                                .vadd(r.gy[1].vmul(w.dpy[b]))
                                .vadd(r.gz[1].vmul(w.dpz[b]));
                            let dc = r
                                .gx[2]
                                .vmul(w.dpx[c])
                                .vadd(r.gy[2].vmul(w.dpy[c]))
                                .vadd(r.gz[2].vmul(w.dpz[c]));
                            let d0 = da.vadd(db).vadd(dc);
                            let f1 = r.lam.vmul(inv_h2_v);
                            let alpha = r.comp.vmul(h2_v);
                            let u1_c = half_v.vmul(alpha).vmul(f1).vmul(f1);
                            let u1 = zero.vadd(u1_c).vadd(zero).vadd(zero);
                            let w_op = zero.vadd(f1.vmul(d0)).vadd(zero).vadd(zero);
                            let f_fin = f1.vis_finite();
                            (idx, w_op, u1, u1_c, f1, zero, f_fin)
                        } else {
                            let idx = usize::from(aud.h5_pair_src[i5]);
                            let hr5 = hr5_opt.unwrap();
                            let r1 = &hr5[2 * i5];
                            let r2 = &hr5[2 * i5 + 1];
                            i5 += 1;
                            let len = usize::from(r1.len).min(5);
                            let (mut d1, mut d2) = (zero, zero);
                            for k in 0..len {
                                let ni = usize::from(r1.nodes[k]);
                                if ni < n {
                                    let dpx = w.dpx[ni];
                                    let dpy = w.dpy[ni];
                                    let dpz = w.dpz[ni];
                                    d1 = d1.vadd(
                                        r1.gw[k][0]
                                            .vmul(dpx)
                                            .vadd(r1.gw[k][1].vmul(dpy))
                                            .vadd(r1.gw[k][2].vmul(dpz)),
                                    );
                                    d2 = d2.vadd(
                                        r2.gw[k][0]
                                            .vmul(dpx)
                                            .vadd(r2.gw[k][1].vmul(dpy))
                                            .vadd(r2.gw[k][2].vmul(dpz)),
                                    );
                                }
                            }
                            let f1_0 = r1.lam.vmul(inv_h2_v);
                            let f1_1 = r2.lam.vmul(inv_h2_v);
                            let alpha = r1.comp.vmul(h2_v);
                            let half_alpha = half_v.vmul(alpha);
                            let p0 = half_alpha.vmul(f1_0).vmul(f1_0);
                            let p1 = half_alpha.vmul(f1_1).vmul(f1_1);
                            let u1_c = p0.vadd(p1);
                            let u1 = zero.vadd(p0).vadd(p1).vadd(zero);
                            let w_op = zero.vadd(f1_0.vmul(d1)).vadd(f1_1.vmul(d2)).vadd(zero);
                            let f_fin = f1_0.vis_finite().vand(f1_1.vis_finite());
                            (idx, w_op, u1, u1_c, f1_0, f1_1, f_fin)
                        };
                        let u1_fin = u1_v.vis_finite();
                        if FINAL {
                            let uc_fin = u1_commit_v.vis_finite();
                            nf_mask_v = nf_mask_v.vor(f_pair_fin.vand(uc_fin).vandnot(all_ones));
                        }
                        if idx < n_h {
                            visited_hinge[idx] = true;
                            let prev_u = load_lanes(&aud.run_hinge_u_v[idx]);
                            store_lanes(
                                &mut aud.run_hinge_u_v[idx],
                                <$vec_ty>::vselect(u1_fin, u1_v, prev_u),
                            );
                            let dw = w_op_v.vadd(u1_v.vsub(prev_u));
                            let dw_fin = dw.vis_finite();
                            nf_mask_v = nf_mask_v.vor(dw_fin.vandnot(all_ones));
                            work_net_v = work_net_v.vadd(<$vec_ty>::vselect(dw_fin, dw, zero));
                            let pos_m = dw_fin.vand(dw.vgt(zero));
                            work_pos_v = work_pos_v.vadd(<$vec_ty>::vselect(pos_m, dw, zero));
                            if FINAL {
                                let uc_fin = u1_commit_v.vis_finite();
                                let cur_f0 = load_lanes(&aud.stage_hinge_f0_v[idx]);
                                let cur_f1 = load_lanes(&aud.stage_hinge_f1_v[idx]);
                                let cur_u = load_lanes(&aud.stage_hinge_u_v[idx]);
                                store_lanes(
                                    &mut aud.stage_hinge_f0_v[idx],
                                    <$vec_ty>::vselect(f_pair_fin, f1_0_v, cur_f0),
                                );
                                store_lanes(
                                    &mut aud.stage_hinge_f1_v[idx],
                                    <$vec_ty>::vselect(f_pair_fin, f1_1_v, cur_f1),
                                );
                                store_lanes(
                                    &mut aud.stage_hinge_u_v[idx],
                                    <$vec_ty>::vselect(uc_fin, u1_commit_v, cur_u),
                                );
                            }
                        }
                    }
                    for idx in 0..n_h {
                        if !visited_hinge[idx] {
                            aud.run_hinge_u_v[idx] = [0.0; $lanes];
                        }
                    }
                }

                if n_struts > 0 {
                    let mut coupled_mask_v = [zero.vgt(one); INLINE_STRUTS];
                    for s_idx in 0..n_struts {
                        coupled_mask_v[s_idx] = $pack_fn(std::array::from_fn(|l| {
                            if c_refs[l]
                                .struts_slice()
                                .get(s_idx)
                                .is_some_and(|cs| cs.coupled_hinge >= 0)
                            {
                                1.0
                            } else {
                                0.0
                            }
                        }))
                        .vgt(zero);
                    }
                    let mut visited_strut = [false; INLINE_STRUTS];
                    let mut g_i = 0usize;
                    let mut j_i = 0usize;
                    while g_i < n_gs_s || j_i < n_jac_s {
                        let take_gs = if g_i < n_gs_s && j_i < n_jac_s {
                            aud.gs_s_src[g_i] <= aud.jac_s_src[j_i]
                        } else {
                            g_i < n_gs_s
                        };
                        let (st_row, s_idx) = if take_gs {
                            let row = &w.gs_struts[g_i];
                            let si = usize::from(aud.gs_s_src[g_i]);
                            g_i += 1;
                            (row, si)
                        } else {
                            let row = &w.jac_struts[j_i];
                            let si = usize::from(aud.jac_s_src[j_i]);
                            j_i += 1;
                            (row, si)
                        };
                        if s_idx >= n_struts {
                            continue;
                        }
                        visited_strut[s_idx] = true;
                        let ui = usize::from(st_row.u);
                        let vi = usize::from(st_row.v);
                        let f1_v = st_row.lam.vmul(inv_h2_v);
                        let alpha_v = st_row.comp.vmul(h2_v);
                        let u1_raw_v = half_v.vmul(alpha_v).vmul(f1_v).vmul(f1_v);
                        let u1_v = zero.vadd(u1_raw_v);
                        let u1_fin = u1_v.vis_finite();
                        let prev_u = load_lanes(&aud.run_strut_u_v[s_idx]);
                        store_lanes(
                            &mut aud.run_strut_u_v[s_idx],
                            <$vec_ty>::vselect(u1_fin, u1_v, prev_u),
                        );
                        let cm = coupled_mask_v[s_idx];
                        if ui < n && vi < n && cm.movemask() != 0 {
                            let rel_dx = w.dpx[vi].vsub(w.dpx[ui]);
                            let rel_dy = w.dpy[vi].vsub(w.dpy[ui]);
                            let rel_dz = w.dpz[vi].vsub(w.dpz[ui]);
                            let d_par = st_row
                                .gx
                                .vmul(rel_dx)
                                .vadd(st_row.gy.vmul(rel_dy))
                                .vadd(st_row.gz.vmul(rel_dz));
                            let w_s = zero.vadd(f1_v.vmul(d_par));
                            let dw = w_s.vadd(u1_v.vsub(prev_u));
                            let dw_fin = dw.vis_finite();
                            nf_mask_v = nf_mask_v.vor(dw_fin.vandnot(cm));
                            let add_net_m = cm.vand(dw_fin);
                            let add_pos_m = add_net_m.vand(dw.vgt(zero));
                            work_net_v = work_net_v.vadd(<$vec_ty>::vselect(add_net_m, dw, zero));
                            work_pos_v = work_pos_v.vadd(<$vec_ty>::vselect(add_pos_m, dw, zero));
                        }
                        if FINAL {
                            let f_fin = f1_v.vis_finite();
                            let uc_fin = u1_raw_v.vis_finite();
                            nf_mask_v = nf_mask_v.vor(f_fin.vand(uc_fin).vandnot(all_ones));
                            let cur_sf = load_lanes(&aud.stage_strut_f_v[s_idx]);
                            let cur_su = load_lanes(&aud.stage_strut_u_v[s_idx]);
                            store_lanes(
                                &mut aud.stage_strut_f_v[s_idx],
                                <$vec_ty>::vselect(f_fin, f1_v, cur_sf),
                            );
                            store_lanes(
                                &mut aud.stage_strut_u_v[s_idx],
                                <$vec_ty>::vselect(uc_fin, u1_raw_v, cur_su),
                            );
                        }
                    }
                    for s_idx in 0..n_struts {
                        if !visited_strut[s_idx] {
                            aud.run_strut_u_v[s_idx] = [0.0; $lanes];
                        }
                    }
                }

                store_lanes(&mut aud.substep_work_net_j, work_net_v);
                store_lanes(&mut aud.substep_work_pos_j, work_pos_v);
                let nf_m = nf_mask_v.movemask();
                if nf_m != 0 {
                    for l in 0..$lanes {
                        if (nf_m & (1 << l)) != 0 {
                            aud.nonfinite[l] = true;
                        }
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            unsafe fn commit_final_substep_forces_direct(
                n: usize,
                n_h: usize,
                n_struts: usize,
                any_hydro: bool,
                aud: &Proto3AuditBuf<$lanes>,
                ms: &mut [&mut Mechanics; $lanes],
                l_out: &mut [LaneWorkLedger; $lanes],
            ) {
                for l in 0..$lanes {
                    ms[l].apply_candidate_hinge_targets(n, &aud.cand_hinge_target[l][..n_h]);
                    let st = ms[l].actuator_energy.as_deref_mut().unwrap();
                    if (aud.any_changed_mask & (1u8 << l)) != 0 {
                        if n_h > 0 {
                            st.prev_hinge_target[..n_h]
                                .copy_from_slice(&aud.cand_hinge_target[l][..n_h]);
                        }
                        if any_hydro {
                            st.prev_hydro_target[..n]
                                .copy_from_slice(&aud.cand_hydro_target[l][..n]);
                        }
                    }
                    if any_hydro {
                        for i in 0..n {
                            st.prev_hydro_f[i] = aud.stage_hydro_f_v[i][l];
                            st.prev_hydro_u_j[i] = aud.stage_hydro_u_v[i][l];
                        }
                    }
                    for i in 0..n {
                        st.prev_edge_f[i] = aud.stage_edge_f_v[i][l];
                        st.prev_edge_u_j[i] = aud.stage_edge_u_v[i][l];
                    }
                    for idx in 0..n_h {
                        st.prev_hinge_f[idx] = [
                            aud.stage_hinge_f0_v[idx][l],
                            aud.stage_hinge_f1_v[idx][l],
                            0.0,
                        ];
                        st.prev_hinge_u_j[idx] = aud.stage_hinge_u_v[idx][l];
                    }
                    if n_struts > 0 {
                        if let Some(ts) = st.twist_strut.as_deref_mut() {
                            let ns_f = ts.prev_strut_f.len().min(n_struts);
                            for s_idx in 0..ns_f {
                                ts.prev_strut_f[s_idx] = aud.stage_strut_f_v[s_idx][l];
                            }
                            let ns_u = ts.prev_strut_u_j.len().min(n_struts);
                            for s_idx in 0..ns_u {
                                ts.prev_strut_u_j[s_idx] = aud.stage_strut_u_v[s_idx][l];
                            }
                        }
                    }
                    st.n_active = n.min(usize::from(u8::MAX)) as u8;
                    st.nh_active = n_h.min(usize::from(u8::MAX)) as u8;
                    st.pending = None;
                    st.recompute_prev_u_bounded();
                    l_out[l] = LaneWorkLedger {
                        audited: true,
                        clamped: aud.clamped[l],
                        retried: false,
                        is_legged: false,
                        act_work_pos_j: aud.act_work_pos_j[l],
                        act_work_net_j: aud.act_work_net_j[l],
                        substep_work_pos_j: aud.substep_work_pos_j[l],
                        substep_work_net_j: aud.substep_work_net_j[l],
                        budget_j: aud.budget_j[l],
                        nonfinite: aud.nonfinite[l],
                    };
                }
            }

            const _: () = {
                let inv_h = (N_SUB as f64) / DT;
                let inv_h2 = inv_h * inv_h;
                assert!(4.0 * HINGE_COMPLIANCE * inv_h2 < 1.0e10);
                assert!(4.0 * 5.0e-6 * inv_h2 < 1.0e10);
                assert!(HYDRO_LEN_COMPLIANCE * (inv_h2 * 1.0e60) * (inv_h2 * 1.0e60) < 1.0e150);
            };

            $(#[$tf_attr])*
            #[inline]
            unsafe fn audit_verify_substep_lambdas_fast<const HAS_ROW5: bool, const HAS_STRUTS: bool>(
                n_gs_e: usize,
                n_jac_e: usize,
                n_gs_s: usize,
                n_jac_s: usize,
                n_h3: usize,
                n_h5: usize,
                w: &Proto3Work<$vec_ty, $lanes>,
            ) -> bool {
                let lim_lam = <$vec_ty>::splat(1.0e60);
                let mut ok0 = <$vec_ty>::splat(0.0).vle(<$vec_ty>::splat(0.0));
                let mut ok1 = ok0;
                for e in &w.gs_edges[..n_gs_e] {
                    ok0 = ok0.vand(e.lam.vabs().vle(lim_lam));
                }
                for e in &w.jac_edges[..n_jac_e] {
                    ok1 = ok1.vand(e.lam.vabs().vle(lim_lam));
                }
                if HAS_STRUTS {
                    for st_r in w.gs_struts[..n_gs_s].iter().chain(w.jac_struts[..n_jac_s].iter()) {
                        ok0 = ok0.vand(st_r.lam.vabs().vle(lim_lam));
                    }
                }
                for r in &w.h_rows3[..n_h3] {
                    ok1 = ok1.vand(r.lam.vabs().vle(lim_lam));
                }
                if HAS_ROW5 && n_h5 > 0 {
                    if let Some(hd) = w.hd_tail.as_deref() {
                        for r in &hd.h_rows5[..n_h5] {
                            ok0 = ok0.vand(r.lam.vabs().vle(lim_lam));
                        }
                    }
                }
                ok0.vand(ok1).movemask() == $all_mask
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn commit_final_substep_forces_from_work_direct(
                ms: &mut [&mut Mechanics; $lanes],
                n: usize,
                n_h: usize,
                n_struts: usize,
                any_hydro: bool,
                has_struts: bool,
                c_counts: &[usize; 9],
                h: f64,
                inv_h2: f64,
                w: &Proto3Work<$vec_ty, $lanes>,
                aud: &Proto3AuditBuf<$lanes>,
                l_out: &mut [LaneWorkLedger; $lanes],
            ) {
                let is_hydro_bits = &aud.is_hydro_bits;
                debug_assert!(n <= 32 && n_h <= 32 && n_struts <= 32);
                let mut hinge_written = 0u32;
                let mut strut_written = 0u32;
                for l in 0..$lanes {
                    ms[l].apply_candidate_hinge_targets(n, &aud.cand_hinge_target[l][..n_h]);
                    let st = ms[l].actuator_energy.as_deref_mut().unwrap();
                    if (aud.any_changed_mask & (1u8 << l)) != 0 {
                        if n_h > 0 {
                            st.prev_hinge_target[..n_h]
                                .copy_from_slice(&aud.cand_hinge_target[l][..n_h]);
                        }
                        if any_hydro {
                            st.prev_hydro_target[..n]
                                .copy_from_slice(&aud.cand_hydro_target[l][..n]);
                        }
                    }
                    st.n_active = n.min(usize::from(u8::MAX)) as u8;
                    st.nh_active = n_h.min(usize::from(u8::MAX)) as u8;
                    st.pending = None;
                    st.prev_u_bounded = true;
                    l_out[l] = LaneWorkLedger {
                        audited: true,
                        clamped: aud.clamped[l],
                        retried: false,
                        is_legged: false,
                        act_work_pos_j: aud.act_work_pos_j[l],
                        act_work_net_j: aud.act_work_net_j[l],
                        substep_work_pos_j: 0.0,
                        substep_work_net_j: 0.0,
                        budget_j: aud.budget_j[l],
                        nonfinite: aud.nonfinite[l],
                    };
                }

                let mut it = ms.iter_mut();
                let sts: [&mut ActuatorEnergyState; $lanes] = std::array::from_fn(|_| {
                    it.next().unwrap().actuator_energy.as_deref_mut().unwrap()
                });

                let inv_h2_v = <$vec_ty>::splat(inv_h2);
                let h2_v = <$vec_ty>::splat(h * h);
                let half_v = <$vec_ty>::splat(0.5);
                let half_hlc_v = <$vec_ty>::splat(0.5 * HYDRO_LEN_COMPLIANCE);

                let n_gs_e = c_counts[0];
                let n_jac_e = c_counts[1];
                let n_mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
                if any_hydro {
                    let mut hydro_written = [0u32; $lanes];
                    let mut edge_written = [0u32; $lanes];
                    for row in w.gs_edges[..n_gs_e].iter().chain(w.jac_edges[..n_jac_e].iter()) {
                        let vi = usize::from(row.v);
                        if vi < n {
                            let f1_v = row.lam.vmul(inv_h2_v);
                            let u1_c = half_hlc_v.vmul(f1_v).vmul(f1_v);
                            let f1_a = f1_v.to_array();
                            let u1_a = u1_c.to_array();
                            let bit = 1u32 << vi;
                            let hb = is_hydro_bits[vi];
                            for l in 0..$lanes {
                                if (hb & (1u8 << l)) != 0 {
                                    sts[l].prev_hydro_f[vi] = f1_a[l];
                                    sts[l].prev_hydro_u_j[vi] = u1_a[l];
                                    hydro_written[l] |= bit;
                                } else {
                                    sts[l].prev_edge_f[vi] = f1_a[l];
                                    sts[l].prev_edge_u_j[vi] = u1_a[l];
                                    edge_written[l] |= bit;
                                }
                            }
                        }
                    }
                    for l in 0..$lanes {
                        let mut miss_e = n_mask & !edge_written[l];
                        while miss_e != 0 {
                            let vi = miss_e.trailing_zeros() as usize;
                            miss_e &= miss_e - 1;
                            sts[l].prev_edge_f[vi] = 0.0;
                            sts[l].prev_edge_u_j[vi] = 0.0;
                        }
                        let mut miss_h = n_mask & !hydro_written[l];
                        while miss_h != 0 {
                            let vi = miss_h.trailing_zeros() as usize;
                            miss_h &= miss_h - 1;
                            sts[l].prev_hydro_f[vi] = 0.0;
                            sts[l].prev_hydro_u_j[vi] = 0.0;
                        }
                    }
                } else {
                    let mut edge_written = 0u32;
                    for row in w.gs_edges[..n_gs_e].iter().chain(w.jac_edges[..n_jac_e].iter()) {
                        let vi = usize::from(row.v);
                        if vi < n {
                            let f1_v = row.lam.vmul(inv_h2_v);
                            let u1_c = half_hlc_v.vmul(f1_v).vmul(f1_v);
                            let f1_a = f1_v.to_array();
                            let u1_a = u1_c.to_array();
                            edge_written |= 1u32 << vi;
                            for l in 0..$lanes {
                                sts[l].prev_edge_f[vi] = f1_a[l];
                                sts[l].prev_edge_u_j[vi] = u1_a[l];
                            }
                        }
                    }
                    let mut miss_e = n_mask & !edge_written;
                    while miss_e != 0 {
                        let vi = miss_e.trailing_zeros() as usize;
                        miss_e &= miss_e - 1;
                        for l in 0..$lanes {
                            sts[l].prev_edge_f[vi] = 0.0;
                            sts[l].prev_edge_u_j[vi] = 0.0;
                        }
                    }
                }

                let n_h3 = c_counts[7];
                for (i3, r) in w.h_rows3[..n_h3].iter().enumerate() {
                    let idx = usize::from(aud.h3_src[i3]);
                    if idx < n_h {
                        hinge_written |= 1u32 << idx;
                        let f1_0 = r.lam.vmul(inv_h2_v);
                        let alpha = r.comp.vmul(h2_v);
                        let u1_c = half_v.vmul(alpha).vmul(f1_0).vmul(f1_0);
                        let f0_a = f1_0.to_array();
                        let u_a = u1_c.to_array();
                        for l in 0..$lanes {
                            sts[l].prev_hinge_f[idx] = [f0_a[l], 0.0, 0.0];
                            sts[l].prev_hinge_u_j[idx] = u_a[l];
                        }
                    }
                }
                let n5 = c_counts[8] / 2;
                if c_counts[6] != 0 && n5 > 0 {
                    let hr5 = &w.hd_tail.as_deref().unwrap().h_rows5[..];
                    for i5 in 0..n5 {
                        let idx = usize::from(aud.h5_pair_src[i5]);
                        if idx < n_h {
                            hinge_written |= 1u32 << idx;
                            let r1 = &hr5[2 * i5];
                            let r2 = &hr5[2 * i5 + 1];
                            let f1_0 = r1.lam.vmul(inv_h2_v);
                            let f1_1 = r2.lam.vmul(inv_h2_v);
                            let alpha = r1.comp.vmul(h2_v);
                            let half_alpha = half_v.vmul(alpha);
                            let p0 = half_alpha.vmul(f1_0).vmul(f1_0);
                            let p1 = half_alpha.vmul(f1_1).vmul(f1_1);
                            let u1_c = p0.vadd(p1);
                            let f0_a = f1_0.to_array();
                            let f1_a = f1_1.to_array();
                            let u_a = u1_c.to_array();
                            for l in 0..$lanes {
                                sts[l].prev_hinge_f[idx] = [f0_a[l], f1_a[l], 0.0];
                                sts[l].prev_hinge_u_j[idx] = u_a[l];
                            }
                        }
                    }
                }
                if n_h > 0 {
                    let nh_mask = if n_h >= 32 { u32::MAX } else { (1u32 << n_h) - 1 };
                    let mut miss_hg = nh_mask & !hinge_written;
                    while miss_hg != 0 {
                        let idx = miss_hg.trailing_zeros() as usize;
                        miss_hg &= miss_hg - 1;
                        for l in 0..$lanes {
                            sts[l].prev_hinge_f[idx] = [0.0; 3];
                            sts[l].prev_hinge_u_j[idx] = 0.0;
                        }
                    }
                }

                if has_struts && n_struts > 0 {
                    let n_gs_s = c_counts[2];
                    let n_jac_s = c_counts[3];
                    for (st_row, &s_idx_u8) in w.gs_struts[..n_gs_s]
                        .iter()
                        .zip(aud.gs_s_src[..n_gs_s].iter())
                        .chain(w.jac_struts[..n_jac_s].iter().zip(aud.jac_s_src[..n_jac_s].iter()))
                    {
                        let s_idx = usize::from(s_idx_u8);
                        if s_idx >= n_struts {
                            continue;
                        }
                        strut_written |= 1u32 << s_idx;
                        let f1_v = st_row.lam.vmul(inv_h2_v);
                        let alpha_v = st_row.comp.vmul(h2_v);
                        let u1_raw_v = half_v.vmul(alpha_v).vmul(f1_v).vmul(f1_v);
                        let f_a = f1_v.to_array();
                        let u_a = u1_raw_v.to_array();
                        for l in 0..$lanes {
                            if let Some(ts) = sts[l].twist_strut.as_deref_mut() {
                                if s_idx < ts.prev_strut_f.len() {
                                    ts.prev_strut_f[s_idx] = f_a[l];
                                }
                                if s_idx < ts.prev_strut_u_j.len() {
                                    ts.prev_strut_u_j[s_idx] = u_a[l];
                                }
                            }
                        }
                    }
                }
                if n_struts > 0 {
                    let ns_mask = if n_struts >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << n_struts) - 1
                    };
                    let mut miss_s = ns_mask & !strut_written;
                    while miss_s != 0 {
                        let s_idx = miss_s.trailing_zeros() as usize;
                        miss_s &= miss_s - 1;
                        for l in 0..$lanes {
                            if let Some(ts) = sts[l].twist_strut.as_deref_mut() {
                                if s_idx < ts.prev_strut_f.len() {
                                    ts.prev_strut_f[s_idx] = 0.0;
                                }
                                if s_idx < ts.prev_strut_u_j.len() {
                                    ts.prev_strut_u_j[s_idx] = 0.0;
                                }
                            }
                        }
                    }
                }
            }

            $(#[$tf_attr])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
            extern $abi fn step_batch_spec<const HAS_WEBS: bool, const USE_PLANAR: bool, const PROF: bool, const AUDIT: bool>(
                info: &PrecheckedBatch,
                ms: &mut [&mut Mechanics; $lanes],
                _gs: &[&Graph; $lanes],
                cpgs: &[&[f64; 8]; $lanes],
                scales: &[f64; $lanes],
                turns: &[f64; $lanes],
                envs: &[&StepEnv; $lanes],
                budgets: &[f64; $lanes],
                enforce_budget: bool,
                collect_ledgers: bool,
                scratch: &mut Proto3Scratch<$vec_ty, $lanes>,
                mut prof_out: Option<&mut [u64; 9]>,
                out_res: &mut [([f64; 3], Option<f64>, f64, f64, f64); $lanes],
                mut audit_buf: Option<&mut Proto3AuditBuf<$lanes>>,
                ledgers_out: Option<&mut [LaneWorkLedger; $lanes]>,
            ) -> Result<(), BatchFail> {
                if HAS_WEBS && WIDE_BODIES {
                    return Err(BatchFail::General);
                }
                let t_setup0 = if PROF && HAS_WEBS {
                    Some(std::time::Instant::now())
                } else {
                    None
                };

                let Proto3Scratch { work: w, setup, .. } = scratch;
                if let Err(err) = pack_batch_setup::<HAS_WEBS, USE_PLANAR, AUDIT>(
                    info,
                    ms,
                    cpgs,
                    scales,
                    turns,
                    envs,
                    budgets,
                    enforce_budget,
                    collect_ledgers,
                    w,
                    setup,
                    audit_buf.as_deref_mut(),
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
                let st_refs: Option<[&ActuatorEnergyState; $lanes]> = if AUDIT {
                    Some(std::array::from_fn(|l| ms[l].actuator_energy.as_deref().unwrap()))
                } else {
                    None
                };

                let tol1e6 = <$vec_ty>::splat(1e-6);
                let mut last_normal = zero;
                let mut c_counts = [0usize; 9];
                for sub in 0..N_SUB {
                    let mut t_sub = if PROF && HAS_WEBS {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    let all_web_cov = if !HAS_WEBS {
                        if sub == 0 || sub == 2 {
                            resolve_substep_tangents_macro!(n, hots[0], &colds, &br_refs, w);
                        } else {
                            w.edge_cache_mask = 0;
                        }
                        false
                    } else if !PROF {
                        match web_presolve_substep_v::<USE_PLANAR>(
                            n,
                            sub,
                            !info.deep_water,
                            info.use_air,
                            info.sl_fin,
                            has_gravity,
                            info.n_webs,
                            setup.rho_tri_pos_mask,
                            setup.rho_tri_v,
                            setup.sl_v,
                            &setup.sea_arr,
                            hv,
                            h2v,
                            inv_hv,
                            setup.flow_vx,
                            setup.flow_vy,
                            setup.flow_vz,
                            hots[0],
                            &colds,
                            &br_refs,
                            w,
                        ) {
                            Ok(cov) => cov,
                            Err(err) => return unsafe { $exit_vzu(Err(err)) },
                        }
                    } else {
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

                        resolve_substep_tangents_macro!(n, hots[0], &colds, &br_refs, w);
                        if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                            let now = std::time::Instant::now();
                            po[0] += now.saturating_duration_since(ts).as_nanos() as u64;
                            t_sub = Some(now);
                        }

                        web_mass_substep_macro!(
                            n,
                            info.n_webs,
                            setup.rho_tri_pos_mask,
                            setup.rho_tri_v,
                            w
                        );

                        if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                            let now = std::time::Instant::now();
                            po[1] += now.saturating_duration_since(ts).as_nanos() as u64;
                            t_sub = Some(now);
                        }

                        web_aero_substep_macro!(
                            n,
                            info.n_webs,
                            setup.rho_tri_pos_mask,
                            setup.rho_tri_v,
                            setup.flow_vx,
                            setup.flow_vy,
                            setup.flow_vz,
                            inv_hv,
                            w
                        );
                        if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                            let now = std::time::Instant::now();
                            po[2] += now.saturating_duration_since(ts).as_nanos() as u64;
                            t_sub = Some(now);
                        }
                        false
                    };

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

                    let all_web_cov = if HAS_WEBS {
                        all_web_cov || (PROF && n > 0 && w.has_web_node[..n].iter().all(|&b| b))
                    } else {
                        false
                    };

                    // Drag + gravity prediction.
                    if HAS_WEBS {
                        if PROF {
                            web_drag_predict_macro!(
                                n,
                                has_gravity,
                                hv,
                                h2v,
                                setup.flow_vx,
                                setup.flow_vy,
                                setup.flow_vz,
                                w
                            );
                        }
                    } else {
                        macro_rules! pel_noweb_drag_loop {
                            ($grav:expr) => {{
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
                                    if $grav {
                                        let wf = weff_apply::<false, false>(w, j, [zero, zero, w.net_g[j]]);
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
                            }};
                        }
                        if has_gravity {
                            pel_noweb_drag_loop!(true);
                        } else {
                            pel_noweb_drag_loop!(false);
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
                    let mut dp_seeded = USE_PLANAR && sub_gnd_mask == 0;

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

                    let record_src_maps = AUDIT
                        && (sub == 0
                            || sub + 1 == N_SUB
                            || audit_buf.as_deref().is_some_and(|a| !a.fast_ledger_ok));
                    let res_build = if HAS_WEBS && all_web_cov {
                        build_substep_constraints::<true, true, USE_PLANAR, AUDIT>(
                            n,
                            n_h,
                            n_struts,
                            has_hub_edges,
                            has_jacobi_hinges,
                            has_jacobi_struts,
                            any_sub_gnd,
                            sub_grounded_all,
                            !dp_seeded,
                            len_comp_v,
                            plane_n,
                            hots[0],
                            hh_slices[0],
                            hf_slices[0],
                            w,
                            &mut c_counts,
                            if record_src_maps {
                                audit_buf.as_deref_mut()
                            } else {
                                None
                            },
                        )
                    } else {
                        build_substep_constraints::<HAS_WEBS, false, USE_PLANAR, AUDIT>(
                            n,
                            n_h,
                            n_struts,
                            has_hub_edges,
                            has_jacobi_hinges,
                            has_jacobi_struts,
                            any_sub_gnd,
                            sub_grounded_all,
                            !dp_seeded,
                            len_comp_v,
                            plane_n,
                            hots[0],
                            hh_slices[0],
                            hf_slices[0],
                            w,
                            &mut c_counts,
                            if record_src_maps {
                                audit_buf.as_deref_mut()
                            } else {
                                None
                            },
                        )
                    };
                    if let Err(err) = res_build {
                        return unsafe { $exit_vzu(Err(err)) };
                    }
                    let n_gs_e = c_counts[0];
                    let n_jac_e = c_counts[1];
                    let n_gs_s = c_counts[2];
                    let n_jac_s = c_counts[3];
                    let gs_h_ops_len = c_counts[4];
                    let jac_h_len = c_counts[5];
                    let has_row5 = c_counts[6] != 0;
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
                    let lim_dp = <$vec_ty>::splat(1.0e30);
                    let mut dp_ok0 = all_ok_v;
                    let mut dp_ok1 = all_ok_v;
                    let mut dp_ok2 = all_ok_v;
                    for i in 0..n {
                        let old_pxi = w.old_px[i];
                        let old_pyi = w.old_py[i];
                        let old_pzi = w.old_pz[i];
                        let dpx_i = w.dpx[i];
                        let dpy_i = w.dpy[i];
                        let dpz_i = w.dpz[i];
                        if AUDIT {
                            dp_ok0 = dp_ok0.vand(dpx_i.vabs().vle(lim_dp));
                            dp_ok1 = dp_ok1.vand(dpy_i.vabs().vle(lim_dp));
                            dp_ok2 = dp_ok2.vand(dpz_i.vabs().vle(lim_dp));
                        }
                        let pxi = old_pxi.vadd(dpx_i);
                        let pyi = old_pyi.vadd(dpy_i);
                        let pzi = old_pzi.vadd(dpz_i);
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
                        if AUDIT {
                            if let (Some(aud), Some(sts)) = (audit_buf.as_deref_mut(), st_refs.as_ref()) {
                                if sub == 0 && aud.any_changed_mask != 0 {
                                    unsafe {
                                        audit_substep0_act_work::<USE_PLANAR>(
                                            n,
                                            any_hydro,
                                            sub_gnd_mask,
                                            plane_n,
                                            c_counts[0],
                                            c_counts[1],
                                            c_counts[2],
                                            c_counts[3],
                                            c_counts[7],
                                            c_counts[8],
                                            inv_h2,
                                            w,
                                            &hots,
                                            &hh_slices,
                                            &hf_slices,
                                            &c_refs,
                                            sts,
                                            aud,
                                        );
                                    }
                                }
                                unsafe {
                                    if aud.fast_ledger_ok {
                                        let bounded = w.audit_grad_ok
                                            && (dp_ok0.vand(dp_ok1).vand(dp_ok2)).movemask()
                                                == $all_mask
                                            && if has_row5 {
                                                if has_struts {
                                                    audit_verify_substep_lambdas_fast::<true, true>(
                                                        n_gs_e,
                                                        n_jac_e,
                                                        n_gs_s,
                                                        n_jac_s,
                                                        c_counts[7],
                                                        c_counts[8],
                                                        w,
                                                    )
                                                } else {
                                                    audit_verify_substep_lambdas_fast::<true, false>(
                                                        n_gs_e,
                                                        n_jac_e,
                                                        n_gs_s,
                                                        n_jac_s,
                                                        c_counts[7],
                                                        c_counts[8],
                                                        w,
                                                    )
                                                }
                                            } else if has_struts {
                                                audit_verify_substep_lambdas_fast::<false, true>(
                                                    n_gs_e,
                                                    n_jac_e,
                                                    n_gs_s,
                                                    n_jac_s,
                                                    c_counts[7],
                                                    c_counts[8],
                                                    w,
                                                )
                                            } else {
                                                audit_verify_substep_lambdas_fast::<false, false>(
                                                    n_gs_e,
                                                    n_jac_e,
                                                    n_gs_s,
                                                    n_jac_s,
                                                    c_counts[7],
                                                    c_counts[8],
                                                    w,
                                                )
                                            };
                                        if !bounded {
                                            return $exit_vzu(Err(BatchFail::RetryExactAudit));
                                        }
                                    } else if sub + 1 == N_SUB {
                                        audit_substep_work_and_stage_all::<true>(
                                            n,
                                            n_h,
                                            n_struts,
                                            any_hydro,
                                            c_counts[0],
                                            c_counts[1],
                                            c_counts[2],
                                            c_counts[3],
                                            c_counts[7],
                                            c_counts[8],
                                            h * h,
                                            inv_h2,
                                            len_comp,
                                            w,
                                            &hots,
                                            &c_refs,
                                            aud,
                                        );
                                    } else {
                                        audit_substep_work_and_stage_all::<false>(
                                            n,
                                            n_h,
                                            n_struts,
                                            any_hydro,
                                            c_counts[0],
                                            c_counts[1],
                                            c_counts[2],
                                            c_counts[3],
                                            c_counts[7],
                                            c_counts[8],
                                            h * h,
                                            inv_h2,
                                            len_comp,
                                            w,
                                            &hots,
                                            &c_refs,
                                            aud,
                                        );
                                    }
                                }
                            }
                        }
                        last_normal = sub_fn;
                        break;
                    }
                    if USE_PLANAR && (info.has_cg_opt || induced_new_mask != $all_mask) {
                        return unsafe { $exit_vzu(Err(BatchFail::General)) };
                    }
                    dp_seeded = false;
                    w.edge_cache_mask = saved_edge_cache_mask;
                    sub_gnd_v = sub_gnd_v.vor(induced_new_v);
                    sub_gnd_mask = sub_gnd_v.movemask();
                    }

                    if let (Some(ts), Some(ref mut po)) = (t_sub, prof_out.as_deref_mut()) {
                        po[8] += ts.elapsed().as_nanos() as u64;
                    }
                }

                if AUDIT {
                    if let Some(ref mut aud) = audit_buf {
                        for l in 0..$lanes {
                            let aw = aud.act_work_pos_j[l];
                            let nf = aud.nonfinite[l]
                                || !aw.is_finite()
                                || !aud.act_work_net_j[l].is_finite()
                                || !aud.substep_work_pos_j[l].is_finite()
                                || !aud.substep_work_net_j[l].is_finite();
                            // Both solvers add the same terms >= 0 (one per hinge, at most 32), in
                            // another order: < 1e-14 apart. So close to a budget the scalar decides.
                            let cap = if WIDE_BODIES {
                                aud.budget_j[l] * (1.0 - 1e-9)
                            } else {
                                aud.budget_j[l]
                            };
                            if nf || (enforce_budget && aw > cap) {
                                return unsafe { $exit_vzu(Err(BatchFail::BudgetExceed)) };
                            }
                        }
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
                    let ln_arr = last_normal.to_array();
                    if $try_hydro_fin::<HAS_WEBS, USE_PLANAR>(
                        n,
                        info.check_breach,
                        has_gravity,
                        &setup.const_buoy_arr,
                        &ln_arr,
                        setup.bx_v,
                        setup.by_v,
                        setup.bz_v,
                        setup.inv_mt_v,
                        &setup.rest_fwds,
                        &setup.gz_arr,
                        &setup.sea_arr,
                        w,
                        ms,
                        out_res,
                    ) {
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
                    }
                };
                if let (Some(tf), Some(ref mut po)) = (t_fin0, prof_out) {
                    po[8] += tf.elapsed().as_nanos() as u64;
                }
                if AUDIT && res.is_ok() {
                    if let (Some(aud), Some(l_out)) = (audit_buf, ledgers_out) {
                        unsafe {
                            if aud.fast_ledger_ok {
                                let has_struts = c_counts[2] + c_counts[3] > 0;
                                commit_final_substep_forces_from_work_direct(
                                    ms,
                                    n,
                                    n_h,
                                    n_struts,
                                    any_hydro,
                                    has_struts,
                                    &c_counts,
                                    h,
                                    inv_h2,
                                    w,
                                    aud,
                                    l_out,
                                );
                            } else {
                                commit_final_substep_forces_direct(
                                    n,
                                    n_h,
                                    n_struts,
                                    any_hydro,
                                    aud,
                                    ms,
                                    l_out,
                                );
                            }
                        }
                    }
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
    sincos_sym_f64x4_out,
    cos_sym_f64x4_out,
    finish_non_hydro_avx2,
    try_finish_hydro_avx2,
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
    sincos_sym_f64x2_out,
    cos_sym_f64x2_out,
    finish_non_hydro_sse2,
    try_finish_hydro_sse2_noop,
    super::noop_exit_vzu,
    super::noop_vzu_ret,
    super::noop_vzu_ptr,
    super::noop_vzu_ptr_with,
);

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments, dead_code)]
pub(in crate::mechanics) unsafe fn try_step_pelagic_proto3_quad_avx2(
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
    try_step_pelagic_proto3_quad_avx2_with_hint(
        m0, m1, m2, m3, g0, g1, g2, g3,
        cpg0, scale0, turn0, env0,
        cpg1, scale1, turn1, env1,
        cpg2, scale2, turn2, env2,
        cpg3, scale3, turn3, env3,
        false, scratch,
    )
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(in crate::mechanics) unsafe fn try_step_pelagic_proto3_quad_avx2_with_hint(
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
    all_sub_hint: bool,
    scratch: &mut QuadAvx2Scratch,
) -> Result<[([f64; 3], Option<f64>, f64, f64, f64); 4], BatchFail> {
    let mut ms = [m0, m1, m2, m3];
    let gs = [g0, g1, g2, g3];
    let envs = [env0, env1, env2, env3];
    let info = prevalidate_batch_with_hint(&mut ms, &gs, &envs, all_sub_hint).ok_or(BatchFail::General)?;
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
            quad_proto3_scratch(scratch),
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

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments, dead_code)]
pub(in crate::mechanics) unsafe fn try_step_pelagic_proto3_quad_avx2_audited_opts(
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
    budgets: &[f64; 4],
    enforce_budget: bool,
    collect_ledgers: bool,
    scratch: &mut QuadAvx2Scratch,
) -> Result<([([f64; 3], Option<f64>, f64, f64, f64); 4], [LaneWorkLedger; 4]), BatchFail> {
    try_step_pelagic_proto3_quad_avx2_audited_opts_with_hint(
        m0, m1, m2, m3, g0, g1, g2, g3,
        cpg0, scale0, turn0, env0,
        cpg1, scale1, turn1, env1,
        cpg2, scale2, turn2, env2,
        cpg3, scale3, turn3, env3,
        budgets, enforce_budget, collect_ledgers, false, scratch,
    )
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(in crate::mechanics) unsafe fn try_step_pelagic_proto3_quad_avx2_audited_opts_with_hint(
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
    budgets: &[f64; 4],
    enforce_budget: bool,
    collect_ledgers: bool,
    all_sub_hint: bool,
    scratch: &mut QuadAvx2Scratch,
) -> Result<([([f64; 3], Option<f64>, f64, f64, f64); 4], [LaneWorkLedger; 4]), BatchFail> {
    let mut ms = [m0, m1, m2, m3];
    let gs = [g0, g1, g2, g3];
    let envs = [env0, env1, env2, env3];
    let info = prevalidate_batch_with_hint(&mut ms, &gs, &envs, all_sub_hint).ok_or(BatchFail::General)?;
    let cpgs = [cpg0, cpg1, cpg2, cpg3];
    let scales = [scale0, scale1, scale2, scale3];
    let turns = [turn0, turn1, turn2, turn3];
    let mut wp_buf = [0u64; 9];
    let mut out = [([0.0; 3], None, 0.0, 0.0, 0.0); 4];
    let mut ledgers = [LaneWorkLedger::default(); 4];
    let mut res = PROTO3_QUAD_AUDIT.with(|cell| {
        let mut aud = cell.borrow_mut();
        let prof_arg = if scratch.prof_enabled && info.has_webs {
            Some(&mut wp_buf)
        } else {
            None
        };
        unsafe {
            avx2_backend::step_batch_inner_audited(
                &info,
                &mut ms,
                &gs,
                &cpgs,
                &scales,
                &turns,
                &envs,
                budgets,
                enforce_budget,
                collect_ledgers,
                quad_proto3_scratch(scratch),
                prof_arg,
                &mut out,
                &mut aud,
                &mut ledgers,
            )
        }
    });
    if !collect_ledgers && matches!(res, Err(BatchFail::RetryExactAudit)) {
        scratch.proto3.audited_internal_replays += 1;
        wp_buf = [0u64; 9];
        ledgers = [LaneWorkLedger::default(); 4];
        res = PROTO3_QUAD_AUDIT.with(|cell| {
            let mut aud = cell.borrow_mut();
            let prof_arg = if scratch.prof_enabled && info.has_webs {
                Some(&mut wp_buf)
            } else {
                None
            };
            unsafe {
                avx2_backend::step_batch_inner_audited(
                    &info,
                    &mut ms,
                    &gs,
                    &cpgs,
                    &scales,
                    &turns,
                    &envs,
                    budgets,
                    enforce_budget,
                    true,
                    quad_proto3_scratch(scratch),
                    prof_arg,
                    &mut out,
                    &mut aud,
                    &mut ledgers,
                )
            }
        });
    }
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
    res.map(|()| (out, ledgers))
}

#[cfg(target_arch = "x86_64")]
#[allow(dead_code, clippy::too_many_arguments)]
pub(in crate::mechanics) unsafe fn try_step_pelagic_proto3_quad_avx2_audited(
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
    budgets: &[f64; 4],
    enforce_budget: bool,
    scratch: &mut QuadAvx2Scratch,
) -> Result<([([f64; 3], Option<f64>, f64, f64, f64); 4], [LaneWorkLedger; 4]), BatchFail> {
    try_step_pelagic_proto3_quad_avx2_audited_opts(
        m0, m1, m2, m3, g0, g1, g2, g3,
        cpg0, scale0, turn0, env0,
        cpg1, scale1, turn1, env1,
        cpg2, scale2, turn2, env2,
        cpg3, scale3, turn3, env3,
        budgets, enforce_budget, true, scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::mechanics) fn try_step_pelagic_proto3_pair_sse2_audited(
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
    budgets: &[f64; 2],
    enforce_budget: bool,
) -> Result<(
    (([f64; 3], Option<f64>, f64, f64, f64), ([f64; 3], Option<f64>, f64, f64, f64)),
    [LaneWorkLedger; 2],
), BatchFail> {
    let mut ms = [m0, m1];
    let gs = [g0, g1];
    let envs = [env0, env1];
    let info = prevalidate_batch(&mut ms, &gs, &envs).ok_or(BatchFail::General)?;
    let cpgs = [cpg0, cpg1];
    let scales = [scale0, scale1];
    let turns = [turn0, turn1];
    let mut out = [([0.0; 3], None, 0.0, 0.0, 0.0); 2];
    let mut ledgers = [LaneWorkLedger::default(); 2];
    let mut res = PROTO3_PAIR_AUDIT.with(|aud_cell| {
        let mut aud = aud_cell.borrow_mut();
        PROTO3_PAIR_SCRATCH.with(|cell| {
            let mut work = cell.borrow_mut();
            sse2_backend::step_batch_inner_audited(
                &info,
                &mut ms,
                &gs,
                &cpgs,
                &scales,
                &turns,
                &envs,
                budgets,
                enforce_budget,
                true,
                &mut work,
                None,
                &mut out,
                &mut aud,
                &mut ledgers,
            )
        })
    });
    if matches!(res, Err(BatchFail::RetryExactAudit)) {
        ledgers = [LaneWorkLedger::default(); 2];
        res = PROTO3_PAIR_AUDIT.with(|aud_cell| {
            let mut aud = aud_cell.borrow_mut();
            PROTO3_PAIR_SCRATCH.with(|cell| {
                let mut work = cell.borrow_mut();
                sse2_backend::step_batch_inner_audited(
                    &info,
                    &mut ms,
                    &gs,
                    &cpgs,
                    &scales,
                    &turns,
                    &envs,
                    budgets,
                    enforce_budget,
                    true,
                    &mut work,
                    None,
                    &mut out,
                    &mut aud,
                    &mut ledgers,
                )
            })
        });
    }
    res.map(|()| ((out[0], out[1]), ledgers))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::mechanics) fn try_step_pelagic_proto3_pair_sse2(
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
