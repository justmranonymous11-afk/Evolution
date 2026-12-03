//! Full 3D articulated XPBD mechanics with unified water/air `MediumProps`,
//! unconditionally stable 3x3 hydrodynamic added-mass + viscous RFT tensors,
//! quadratic anisotropic drag, membrane lift/drag polars, hydrostatic constant-volume
//! segments, Purcell scallop physics, and 3D Coulomb ground traction.
//! Every internal constraint impulse acts in exact equal-and-opposite pairs (`sum F_int == 0`).
use crate::development::{tissue, Graph, MAX_NODES};
use crate::simd2::{fast_atan_01_x2, F64x2};
use serde::{Deserialize, Serialize};

pub const DT: f64 = 1.0 / 32.0;
/// XPBD substeps per biological tick (`h = DT / 4`, Spec 1.2: 4 substeps x 1 iter).
pub const N_SUB: usize = 4;
/// Muscular hinge bending gain (rad per unit actuation): `target = rest + 0.55 * act + turn`.
pub const BEND_GAIN: f64 = 0.55;
/// Quadratic form-drag coefficients along / across each slender link (`Cd_perp >> Cd_par`).
pub const CD_PAR: f64 = 0.08;
pub const CD_PERP: f64 = 2.0;
/// Hinge XPBD compliance (rad/N·m equivalent); small = stiff musculoskeletal joint.
const HINGE_COMPLIANCE: f64 = 1.0e-6;
/// Upper bound on hinge triplets: `(MAX_NODES - 1)` chain triplets + `(MAX_NODES - 2)` hub pairs.
const MAX_HINGES: usize = 2 * MAX_NODES;

/// Inline fixed-array capacities in `MechanicsCache` covering common motile bodies
/// with compact hot/cold arrays (zero secondary `Vec` heap allocations for `n <= 8`, `hinges <= 10`).
const INLINE_NODES: usize = 8;
const INLINE_HINGES: usize = 10;
const INLINE_STRUTS: usize = 8;
const INLINE_WEBS: usize = 16;
const MAX_PAIR_HINGES: usize = 16;

/// Exact structural cache invalidation key (zero `Graph::nodes` dereference on cache hit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CacheKey {
    n: u8,
    swim_pitched: bool,
    revision: u32,
    nodes_len: u16,
    edges_len: u16,
    webs_len: u16,
}

/// Substep-hot hinge record (48 B): contains ONLY fields read during the 4× inner hinge loop
/// plus `b_cpg_slot` (`g.nodes[b].level % 8`) fitting cleanly in trailing byte padding.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct HotHinge {
    /// Active hinge reference normal (`n_ref` for `unsigned_3d`, rotated `n_world` for signed hinges).
    n_active: [f64; 3],
    target: f64,
    /// Jacobi under-relaxation factor (`1.0` for unbranched chain hinges, `<= 0.5` for hubs).
    jacobi_w: f64,
    a: u8,
    b: u8,
    c: u8,
    /// Precomputed `g.nodes[b].level % 8` for zero-staging CPG actuation lookup.
    b_cpg_slot: u8,
    /// True when the hinge has a steep 3D bend (`|phi_rest| >= 0.65` or `is_root_ring`).
    unsigned_3d: bool,
    /// True for closed `m >= 3` cyclic root-hub ring hinges.
    is_root_ring: bool,
}

/// Tick-start hinge metadata (read once per tick in `update_hinges*` and calibration).
#[derive(Clone, Copy, Debug, Default)]
struct HingeMeta {
    n_ref: [f64; 3],
    phi_rest: f64,
    /// Centered swim-frame 2D midpoint `0.5*(rb + rc) - rc_com` for lateral steering leverage.
    mid_xy: [f64; 2],
    /// Normalized lateral leverage arm in `[-1, 1]` (`0.0` when `|lat| < 0.12`, e.g. midline spines).
    lat_arm: f64,
    /// Geometrically feasible symmetric CPG bending gain (rad).
    bend_gain: f64,
    /// Precomputed unsigned rest target `phi_rest.abs()`.
    p0: f64,
    /// Precomputed lower/upper bounds for unsigned targets (`p0.min(0.18)`, `p0.max(PI - 0.18)`).
    lo: f64,
    hi: f64,
    /// Precomputed `n_ref[2]` for body-yaw steering alignment.
    yaw_align: f64,
}

/// Cached non-tree cross-strut edge `(u, v, rest_len)`.
#[derive(Clone, Copy, Debug, Default)]
struct CrossStrut {
    u: u8,
    v: u8,
    rest_l: f64,
    /// Index into `hot_hinges` / `hinge_meta` when `(u, v)` closes a sibling hinge `(u, p, v)` (`-1` otherwise).
    coupled_hinge: i16,
}

/// Substep-hot per-node XPBD record (72 B): contains ONLY fields read inside the 4× inner XPBD loop
/// and `step_3d_driven_cpg` actuation expansion.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct HotNode {
    mi: f64,
    edge_jacobi_w: f64,
    inv_a: f64,
    d_inv: f64,
    c_par_dm: f64,
    c_perp_dm: f64,
    c_q_par_dm: f64,
    c_q_perp_dm: f64,
    parent: u8,
    cpg_slot: u8,
    is_hydro: bool,
}

/// Cold per-node structural/RFT geometry (read once per tick at setup, pose recovery, or on `HAS_WEBS`).
#[derive(Clone, Copy, Debug, Default)]
struct ColdNode {
    m_rest_xyz: [f64; 3],
    rest_axis: [f64; 3],
    vol_m3: f64,
    rest_len: f64,
    r0: f64,
    seg_len: f64,
    log_2l_r0: f64,
    c_par_per_mu: f64,
    cyl_added_per_rho: f64,
    area: f64,
    c_par: f64,
    c_perp: f64,
    inv_dm: f64,
    level_sign: f64,
}

#[derive(Clone, Debug)]
struct LegChainMeta {
    path: Vec<u8>,
    k_pos: usize,
    phi: f64,
    f_phi0: f64,
    u0: f64,
    v0: f64,
    foot_r: f64,
    l1: f64,
    l2: f64,
    e0: [f64; 3],
    b0: [f64; 3],
    c1_dir0: [f64; 3],
    c2_dir0: [f64; 3],
    c1_offs: Vec<[f64; 3]>,
    c2_offs: Vec<[f64; 3]>,
}

#[derive(Clone, Debug)]
struct LeggedCache {
    active_gait: bool,
    duty: f64,
    body_len: f64,
    h_sole: f64,
    d_leg: f64,
    e_fwd: [f64; 3],
    e_lat: [f64; 3],
    e_up: [f64; 3],
    a_anc: u8,
    b_anc: u8,
    c_anc: u8,
    l_anc: f64,
    c_anc_moved: bool,
    rest_pos: Vec<[f64; 3]>,
    chains: Vec<LegChainMeta>,
    non_anc: Vec<u8>,
    non_anc_moved: Vec<bool>,
    cached_mass_bits: Vec<u64>,
    inv_m: Vec<f64>,
    m_eff: Vec<f64>,
    im_ih: Vec<f64>,
    mh: Vec<f64>,
    sref_edge: Vec<f64>,
    edge_inv_den: Vec<f64>,
    sref_anc: [f64; 3],
    anc_inv_den: [f64; 3],
    sref_node: Vec<[f64; 3]>,
}

/// Split hot/cold L1-compact structural cache built once whenever `(n, swim_pitched, graph)` changes.
/// Keeps hot header (`key` at `+0x00`), inline `HotNode`, and `HotHinge` slices first in memory
/// with zero `Graph::nodes` chasing and zero per-organism heap strut scratch.
#[derive(Clone, Debug)]
#[repr(C)]
struct MechanicsCache {
    key: CacheKey,
    fluid_key: (u64, u64),
    n: usize,
    n_hinges: usize,
    n_struts: usize,
    n_webs: usize,
    inv_total_mass: f64,
    curv_scale: f64,
    turn_sign: f64,
    rest_fwd: f64,
    rest_fwd_cs: [f64; 2],
    rest_inertia_sq_tol: f64,
    max_r0: f64,
    last_cy: f64,
    last_sy: f64,
    last_yaw: Option<f64>,
    last_rot: Mat3,
    topo_sig: u64,
    pair_key_base: u32,
    any_hydro: bool,
    has_3d_rest: bool,
    has_hub_edges: bool,
    has_jacobi_hinges: bool,
    has_lateral_feet: bool,
    has_planar_extent: bool,
    yaw_valid: bool,
    hot_nodes_inline: [HotNode; INLINE_NODES],
    hot_hinges_inline: [HotHinge; INLINE_HINGES],
    struts_inline: [CrossStrut; INLINE_STRUTS],
    webs_inline: [[u8; 3]; INLINE_WEBS],
    cold_nodes_inline: [ColdNode; INLINE_NODES],
    hinge_meta_inline: [HingeMeta; INLINE_HINGES],
    legged: Option<Box<LeggedCache>>,
    hot_nodes_overflow: Vec<HotNode>,
    cold_nodes_overflow: Vec<ColdNode>,
    hot_hinges_overflow: Vec<HotHinge>,
    hinge_meta_overflow: Vec<HingeMeta>,
    struts_overflow: Vec<CrossStrut>,
    webs_overflow: Vec<[u8; 3]>,
}

impl Default for MechanicsCache {
    fn default() -> Self {
        Self {
            key: CacheKey::default(),
            fluid_key: (u64::MAX, u64::MAX),
            n: 0,
            n_hinges: 0,
            n_struts: 0,
            n_webs: 0,
            inv_total_mass: 0.0,
            curv_scale: 1.0,
            turn_sign: 1.0,
            rest_fwd: 0.0,
            rest_fwd_cs: [1.0, 0.0],
            rest_inertia_sq_tol: 0.0,
            max_r0: 0.0,
            last_cy: 1.0,
            last_sy: 0.0,
            last_yaw: None,
            last_rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            topo_sig: 0,
            pair_key_base: u32::MAX,
            any_hydro: false,
            has_3d_rest: false,
            has_hub_edges: false,
            has_jacobi_hinges: false,
            has_lateral_feet: false,
            has_planar_extent: false,
            yaw_valid: false,
            hot_nodes_inline: [HotNode::default(); INLINE_NODES],
            hot_hinges_inline: [HotHinge::default(); INLINE_HINGES],
            struts_inline: [CrossStrut::default(); INLINE_STRUTS],
            webs_inline: [[0; 3]; INLINE_WEBS],
            cold_nodes_inline: [ColdNode::default(); INLINE_NODES],
            hinge_meta_inline: [HingeMeta::default(); INLINE_HINGES],
            legged: None,
            hot_nodes_overflow: Vec::new(),
            cold_nodes_overflow: Vec::new(),
            hot_hinges_overflow: Vec::new(),
            hinge_meta_overflow: Vec::new(),
            struts_overflow: Vec::new(),
            webs_overflow: Vec::new(),
        }
    }
}

impl MechanicsCache {
    #[inline(always)]
    fn hot_nodes_slice(&self) -> &[HotNode] {
        if self.n <= INLINE_NODES {
            &self.hot_nodes_inline[..self.n]
        } else {
            &self.hot_nodes_overflow
        }
    }

    #[inline(always)]
    fn cold_nodes_slice(&self) -> &[ColdNode] {
        if self.n <= INLINE_NODES {
            &self.cold_nodes_inline[..self.n]
        } else {
            &self.cold_nodes_overflow
        }
    }

    #[inline(always)]
    fn cold_nodes_slice_mut(&mut self) -> &mut [ColdNode] {
        if self.n <= INLINE_NODES {
            &mut self.cold_nodes_inline[..self.n]
        } else {
            &mut self.cold_nodes_overflow
        }
    }

    #[inline(always)]
    fn hot_hinges_slice(&self) -> &[HotHinge] {
        if self.n_hinges <= INLINE_HINGES {
            &self.hot_hinges_inline[..self.n_hinges]
        } else {
            &self.hot_hinges_overflow
        }
    }

    #[inline(always)]
    fn hot_hinges_slice_mut(&mut self) -> &mut [HotHinge] {
        if self.n_hinges <= INLINE_HINGES {
            &mut self.hot_hinges_inline[..self.n_hinges]
        } else {
            &mut self.hot_hinges_overflow
        }
    }

    #[inline(always)]
    fn hinge_meta_slice(&self) -> &[HingeMeta] {
        if self.n_hinges <= INLINE_HINGES {
            &self.hinge_meta_inline[..self.n_hinges]
        } else {
            &self.hinge_meta_overflow
        }
    }

    #[inline(always)]
    fn hinge_meta_slice_mut(&mut self) -> &mut [HingeMeta] {
        if self.n_hinges <= INLINE_HINGES {
            &mut self.hinge_meta_inline[..self.n_hinges]
        } else {
            &mut self.hinge_meta_overflow
        }
    }

    #[inline(always)]
    fn struts_slice(&self) -> &[CrossStrut] {
        if self.n_struts <= INLINE_STRUTS {
            &self.struts_inline[..self.n_struts]
        } else {
            &self.struts_overflow
        }
    }

    #[inline(always)]
    fn webs_slice(&self) -> &[[u8; 3]] {
        if self.n_webs <= INLINE_WEBS {
            &self.webs_inline[..self.n_webs]
        } else {
            &self.webs_overflow
        }
    }

    fn push_hinge(&mut self, hh: HotHinge, hm: HingeMeta) {
        if self.n_hinges >= MAX_HINGES {
            return;
        }
        if self.n_hinges < INLINE_HINGES {
            self.hot_hinges_inline[self.n_hinges] = hh;
            self.hinge_meta_inline[self.n_hinges] = hm;
        } else {
            if self.n_hinges == INLINE_HINGES {
                self.hot_hinges_overflow.clear();
                self.hot_hinges_overflow.extend_from_slice(&self.hot_hinges_inline);
                self.hinge_meta_overflow.clear();
                self.hinge_meta_overflow.extend_from_slice(&self.hinge_meta_inline);
            }
            self.hot_hinges_overflow.push(hh);
            self.hinge_meta_overflow.push(hm);
        }
        self.n_hinges += 1;
    }

    fn push_strut(&mut self, cs: CrossStrut) {
        if self.n_struts < INLINE_STRUTS {
            self.struts_inline[self.n_struts] = cs;
        } else {
            if self.n_struts == INLINE_STRUTS {
                self.struts_overflow.clear();
                self.struts_overflow.extend_from_slice(&self.struts_inline);
            }
            self.struts_overflow.push(cs);
        }
        self.n_struts += 1;
    }

    fn push_web(&mut self, w: [u8; 3]) {
        if self.n_webs < INLINE_WEBS {
            self.webs_inline[self.n_webs] = w;
        } else {
            if self.n_webs == INLINE_WEBS {
                self.webs_overflow.clear();
                self.webs_overflow.extend_from_slice(&self.webs_inline);
            }
            self.webs_overflow.push(w);
        }
        self.n_webs += 1;
    }

    /// Recompute normalized lateral moment arms `lat_arm in [-1, 1]` along rest-right
    /// `[sin(rest_fwd), -cos(rest_fwd)]`, scaled by true body planar span `max(max_fwd, max_lat)`
    /// (never `max_lat` alone, so slender spines with tiny curvature never inflate jitter to `±1`).
    fn refresh_hinge_lat_arms(&mut self) {
        let fwd = [libm::cos(self.rest_fwd), libm::sin(self.rest_fwd)];
        self.rest_fwd_cs = fwd;
        let right = [fwd[1], -fwd[0]];
        let mut max_extent = 0.0f64;
        for hm in self.hinge_meta_slice() {
            let p_f = (hm.mid_xy[0] * fwd[0] + hm.mid_xy[1] * fwd[1]).abs();
            let p_r = (hm.mid_xy[0] * right[0] + hm.mid_xy[1] * right[1]).abs();
            if p_f > max_extent {
                max_extent = p_f;
            }
            if p_r > max_extent {
                max_extent = p_r;
            }
        }
        if max_extent < 1e-6 {
            for hm in self.hinge_meta_slice_mut() {
                hm.lat_arm = 0.0;
            }
            return;
        }
        let inv_ext = 1.0 / max_extent;
        for hm in self.hinge_meta_slice_mut() {
            let norm =
                ((hm.mid_xy[0] * right[0] + hm.mid_xy[1] * right[1]) * inv_ext).clamp(-1.0, 1.0);
            hm.lat_arm = if norm.abs() < 0.12 { 0.0 } else { norm };
        }
    }
}

/// 5-term Padé / atanh series for `ln(x)` on `x in [0.5, 1.8]` (max error `< 1.2e-6`,
/// strictly monotone, exact at `x = 1.0`, deterministic IEEE-754 with zero `libm::log` calls).
#[inline(always)]
fn pade_ln(x: f64) -> f64 {
    let y = (x - 1.0) / (x + 1.0);
    let y2 = y * y;
    2.0 * y
        * (1.0
            + y2 * ((1.0 / 3.0)
                + y2 * ((1.0 / 5.0) + y2 * ((1.0 / 7.0) + y2 * (1.0 / 9.0)))))
}

/// Exact live hydrostatic RFT drag, cylindrical added mass, and projected area from live radius `r`,
/// using cached `log_2l_r0 = ln(2 * seg_len / r0)` and `pade_ln(r / r0)` (zero `libm::log`).
#[inline(always)]
fn hydro_rft(cn: &ColdNode, r: f64, rho: f64, mu: f64) -> (f64, f64, f64) {
    let two_r = 2.0 * r;
    let (l_seg, log_ratio) = if cn.seg_len > two_r {
        // `ln(1.5) = 0.4054651081081644`
        let lr = (cn.log_2l_r0 - pade_ln(r / cn.r0.max(1e-12))).max(0.4054651081081644);
        (cn.seg_len, lr)
    } else {
        // `l_seg == 2*r` => `2*l_seg/r == 4.0` => `ln(4.0) == 2*LN_2` identically!
        (two_r, 2.0 * std::f64::consts::LN_2)
    };
    let slender = (log_ratio + 0.5).max(1.0);
    let c_par = (2.0 * std::f64::consts::PI) * mu * l_seg / slender;
    let cyl_added = if rho > 0.0 {
        (0.5 * std::f64::consts::PI) * rho * r * r * l_seg
    } else {
        0.0
    };
    let area = two_r * l_seg;
    (c_par, cyl_added, area)
}

/// Degree-11 Hastings minimax `atan(t)` on `t in [0, 1]` (max error `< 1.6e-6` rad, exact at 0,
/// strictly monotone, deterministic pure IEEE-754 arithmetic with zero `libm` calls).
#[inline(always)]
fn fast_atan_01(t: f64) -> f64 {
    let t2 = t * t;
    t * (0.99997726
        + t2 * (-0.33262347
            + t2 * (0.19354346 + t2 * (-0.11643287 + t2 * (0.05265332 - 0.01172120 * t2)))))
}

/// Compute tick-invariant coupled-strut target length and XPBD compliance once per tick.
#[inline(always)]
fn resolve_strut_target(
    cs: &CrossStrut,
    target_len: &[f64],
    hot_hinges: &[HotHinge],
    hinge_meta: &[HingeMeta],
    strut_comp: f64,
    any_hydro: bool,
) -> (f64, f64) {
    if cs.coupled_hinge >= 0 {
        let h_idx = cs.coupled_hinge as usize;
        let target_a = hot_hinges[h_idx].target;
        let phi_rest = hinge_meta[h_idx].phi_rest;
        if !any_hydro && (target_a.abs() - phi_rest.abs()).abs() <= 1e-12 {
            return (cs.rest_l, strut_comp);
        }
        let lu = target_len[usize::from(cs.u)];
        let lv = target_len[usize::from(cs.v)];
        let cos_a = libm::cos(target_a);
        (
            libm::sqrt((lu * lu + lv * lv + 2.0 * lu * lv * cos_a).max(0.01 * cs.rest_l * cs.rest_l)),
            strut_comp,
        )
    } else {
        (cs.rest_l, 4.0 * strut_comp)
    }
}

#[inline(always)]
pub fn hinge_gradients(
    xa: [f64; 3],
    xb: [f64; 3],
    xc: [f64; 3],
    n_world: [f64; 3],
    target: f64,
) -> Option<(f64, [[f64; 3]; 3])> {
    hinge_gradients_mode(xa, xb, xc, n_world, target, false)
}

#[inline(always)]
fn fast_atan2_pos(w_len: f64, prod_len: f64, uv_dot: f64) -> f64 {
    if uv_dot >= 0.0 {
        let den = prod_len + uv_dot;
        if den > 1e-18 {
            2.0 * fast_atan_01((w_len / den).clamp(0.0, 1.0))
        } else {
            std::f64::consts::FRAC_PI_2
        }
    } else {
        let den = prod_len - uv_dot;
        if den > 1e-18 {
            std::f64::consts::PI - 2.0 * fast_atan_01((w_len / den).clamp(0.0, 1.0))
        } else {
            std::f64::consts::FRAC_PI_2
        }
    }
}

#[cold]
#[inline(never)]
fn capped_hinge_step_cold(lambda: f64, wa: [f64; 3], wb: [f64; 3], wc: [f64; 3]) -> f64 {
    let mw2 = dot3(wa, wa).max(dot3(wb, wb)).max(dot3(wc, wc));
    const MAX_HINGE_STEP2: f64 = 0.006 * 0.006;
    if lambda * lambda * mw2 > MAX_HINGE_STEP2 {
        lambda.signum() * libm::sqrt(MAX_HINGE_STEP2 / mw2)
    } else {
        lambda
    }
}

#[inline(always)]
fn capped_hinge_step(err: f64, denom: f64, wa: [f64; 3], wb: [f64; 3], wc: [f64; 3]) -> f64 {
    let lambda = -err / denom;
    if err.abs() <= 0.20 {
        lambda
    } else {
        capped_hinge_step_cold(lambda, wa, wb, wc)
    }
}

#[inline(always)]
fn cap_hinge_step_x2(
    raw_lt: F64x2,
    wa: [F64x2; 3],
    wb: [F64x2; 3],
    wc: [F64x2; 3],
    need_cap: F64x2,
) -> F64x2 {
    let mw2 = dot3_x2(wa, wa).vmax(dot3_x2(wb, wb)).vmax(dot3_x2(wc, wc));
    let max_step2 = F64x2::splat(0.006 * 0.006);
    let over = need_cap.vand(raw_lt.vmul(raw_lt).vmul(mw2).vgt(max_step2));
    if over.movemask() == 0 {
        return raw_lt;
    }
    let mag = max_step2
        .vdiv(F64x2::vselect(over, mw2, F64x2::splat(1.0)))
        .vsqrt();
    let signed = F64x2::vselect(raw_lt.vlt(F64x2::splat(0.0)), mag.vneg(), mag);
    F64x2::vselect(over, signed, raw_lt)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn hinge_collinear_unsigned_cold(
    u: [f64; 3],
    v: [f64; 3],
    u2: f64,
    v2: f64,
    uv_dot: f64,
    n_ref: [f64; 3],
    body_rot: Option<&Mat3>,
    target: f64,
) -> Option<(f64, [[f64; 3]; 3])> {
    let n_world = match body_rot {
        Some(rot) => mat3_mul_vec(rot, n_ref),
        None => n_ref,
    };
    let u2_v2 = u2 * v2;
    let inv_all2 = 1.0 / u2_v2;
    let inv_u2 = v2 * inv_all2;
    let inv_v2 = u2 * inv_all2;
    let k = dot3(u, n_world) * inv_u2;
    let bh_raw = [
        n_world[0] - k * u[0],
        n_world[1] - k * u[1],
        n_world[2] - k * u[2],
    ];
    let mut bn2 = dot3(bh_raw, bh_raw);
    let b_hat = if bn2 >= 1e-18 {
        let inv_bn = 1.0 / libm::sqrt(bn2);
        [bh_raw[0] * inv_bn, bh_raw[1] * inv_bn, bh_raw[2] * inv_bn]
    } else {
        let alt = if u[2] * u[2] < 0.8 * u2 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let fb = cross3(alt, u);
        bn2 = dot3(fb, fb);
        if !(bn2 >= 1e-24) {
            return None;
        }
        let inv_bn = 1.0 / libm::sqrt(bn2);
        [fb[0] * inv_bn, fb[1] * inv_bn, fb[2] * inv_bn]
    };
    let err = if uv_dot < 0.0 {
        std::f64::consts::PI - target
    } else {
        -target
    };
    let ca = cross3(b_hat, u);
    let cc = cross3(b_hat, v);
    let g_a = [-ca[0] * inv_u2, -ca[1] * inv_u2, -ca[2] * inv_u2];
    let g_c = [cc[0] * inv_v2, cc[1] * inv_v2, cc[2] * inv_v2];
    let g_b = [-(g_a[0] + g_c[0]), -(g_a[1] + g_c[1]), -(g_a[2] + g_c[2])];
    Some((err, [g_a, g_b, g_c]))
}

#[cold]
#[inline(never)]
fn hinge_collinear_signed_cold(
    u: [f64; 3],
    v: [f64; 3],
    u2: f64,
    v2: f64,
    uv_dot: f64,
    n_world: [f64; 3],
    target: f64,
) -> Option<(f64, [[f64; 3]; 3])> {
    if uv_dot < 0.0 {
        return None;
    }
    let inv_uv = 1.0 / (u2 * v2);
    let inv_u2 = v2 * inv_uv;
    let inv_v2 = u2 * inv_uv;
    let k = dot3(u, n_world) * inv_u2;
    let bh_raw = [
        n_world[0] - k * u[0],
        n_world[1] - k * u[1],
        n_world[2] - k * u[2],
    ];
    let bn2 = dot3(bh_raw, bh_raw);
    if bn2 < 1e-18 {
        return None;
    }
    let inv_bn = 1.0 / libm::sqrt(bn2);
    let bh = [bh_raw[0] * inv_bn, bh_raw[1] * inv_bn, bh_raw[2] * inv_bn];
    let err = -target * dot3(bh, n_world);
    let ca = cross3(bh, u);
    let cc = cross3(bh, v);
    let g_a = [-ca[0] * inv_u2, -ca[1] * inv_u2, -ca[2] * inv_u2];
    let g_c = [cc[0] * inv_v2, cc[1] * inv_v2, cc[2] * inv_v2];
    let g_b = [-(g_a[0] + g_c[0]), -(g_a[1] + g_c[1]), -(g_a[2] + g_c[2])];
    Some((err, [g_a, g_b, g_c]))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn hinge_out_of_plane_cold(
    u: [f64; 3],
    v: [f64; 3],
    inv_u2: f64,
    inv_v2: f64,
    w: [f64; 3],
    inv_w: f64,
    theta: f64,
    n_world: [f64; 3],
    target: f64,
) -> (f64, [[f64; 3]; 3]) {
    let bh = [w[0] * inv_w, w[1] * inv_w, w[2] * inv_w];
    let bh_dot_n = dot3(bh, n_world);
    let k = dot3(u, n_world) * inv_u2;
    let bh_raw = [
        n_world[0] - k * u[0],
        n_world[1] - k * u[1],
        n_world[2] - k * u[2],
    ];
    let bn2 = dot3(bh_raw, bh_raw);
    let (b_hat, err) = if bn2 >= 1e-18 {
        let inv_bn = 1.0 / libm::sqrt(bn2);
        let bh_n = [bh_raw[0] * inv_bn, bh_raw[1] * inv_bn, bh_raw[2] * inv_bn];
        let e_n = theta * dot3(bh, bh_n) - target * dot3(bh_n, n_world);
        (bh_n, e_n)
    } else {
        (bh, theta - target * bh_dot_n)
    };
    let ca = cross3(b_hat, u);
    let cc = cross3(b_hat, v);
    let g_a = [-ca[0] * inv_u2, -ca[1] * inv_u2, -ca[2] * inv_u2];
    let g_c = [cc[0] * inv_v2, cc[1] * inv_v2, cc[2] * inv_v2];
    let g_b = [-(g_a[0] + g_c[0]), -(g_a[1] + g_c[1]), -(g_a[2] + g_c[2])];
    (err, [g_a, g_b, g_c])
}

/// Projected-plane signed bending motor residual `wrap(atan2(n . (v x u), -u_perp . v_perp) - target)`
/// and exact endpoint gradients orthogonal to unit plane normal `n_act`, computed with a single division
/// via Montgomery batching and `fast_atan_01` (zero `sqrt`).
#[inline(always)]
fn projected_plane_hinge_grad(
    u: [f64; 3],
    v: [f64; 3],
    u2: f64,
    v2: f64,
    n_act: [f64; 3],
    target: f64,
) -> Option<(f64, [[f64; 3]; 3])> {
    let u_n = dot3(u, n_act);
    let v_n = dot3(v, n_act);
    let u_p = [
        u[0] - u_n * n_act[0],
        u[1] - u_n * n_act[1],
        u[2] - u_n * n_act[2],
    ];
    let v_p = [
        v[0] - v_n * n_act[0],
        v[1] - v_n * n_act[1],
        v[2] - v_n * n_act[2],
    ];
    let u_p2 = dot3(u_p, u_p);
    let v_p2 = dot3(v_p, v_p);
    if !(u_p2 >= 1e-12 * u2 && v_p2 >= 1e-12 * v2 && u_p2 >= 1e-24 && v_p2 >= 1e-24) {
        return None;
    }
    let w = cross3(v, u);
    let s = dot3(n_act, w);
    let c = -dot3(u_p, v_p);
    let as_ = s.abs();
    let ac_ = c.abs();
    let as_le_ac = as_ <= ac_;
    let m = if as_le_ac { ac_ } else { as_ };
    let min_sc = if as_le_ac { as_ } else { ac_ };
    if !(m >= 1e-30) {
        return None;
    }
    let up_vp = u_p2 * v_p2;
    let inv_all = 1.0 / (up_vp * m);
    let inv_m = up_vp * inv_all;
    let inv_uv = m * inv_all;
    let inv_up2 = v_p2 * inv_uv;
    let inv_vp2 = u_p2 * inv_uv;

    let t_arg = (min_sc * inv_m).clamp(0.0, 1.0);
    let at = fast_atan_01(t_arg);
    let alpha = if as_le_ac {
        at
    } else {
        std::f64::consts::FRAC_PI_2 - at
    };
    let beta = if c < 0.0 {
        std::f64::consts::PI - alpha
    } else {
        alpha
    };
    let phi = if s < 0.0 { -beta } else { beta };
    let err0 = phi - target;
    let err = if err0 > std::f64::consts::PI {
        err0 - std::f64::consts::TAU
    } else if err0 < -std::f64::consts::PI {
        err0 + std::f64::consts::TAU
    } else {
        err0
    };
    let nu = cross3(n_act, u);
    let nv = cross3(n_act, v);
    let g_a = [-nu[0] * inv_up2, -nu[1] * inv_up2, -nu[2] * inv_up2];
    let g_c = [nv[0] * inv_vp2, nv[1] * inv_vp2, nv[2] * inv_vp2];
    let g_b = [-(g_a[0] + g_c[0]), -(g_a[1] + g_c[1]), -(g_a[2] + g_c[2])];
    Some((err, [g_a, g_b, g_c]))
}

#[inline(always)]
fn hinge_gradients_mode(
    xa: [f64; 3],
    xb: [f64; 3],
    xc: [f64; 3],
    n_world: [f64; 3],
    target: f64,
    unsigned_3d: bool,
) -> Option<(f64, [[f64; 3]; 3])> {
    hinge_gradients_mode_rot(xa, xb, xc, n_world, None, target, unsigned_3d)
}

#[inline(always)]
fn hinge_gradients_mode_rot(
    xa: [f64; 3],
    xb: [f64; 3],
    xc: [f64; 3],
    n_world_or_ref: [f64; 3],
    body_rot: Option<&Mat3>,
    target: f64,
    unsigned_3d: bool,
) -> Option<(f64, [[f64; 3]; 3])> {
    let u = sub3(xa, xb);
    let v = sub3(xc, xb);
    let u2 = dot3(u, u);
    let v2 = dot3(v, v);
    if !(u2 >= 1e-24 && v2 >= 1e-24) {
        return None;
    }
    let u2v2 = u2 * v2;
    if !(u2v2 >= 1e-48) {
        return None;
    }
    if !unsigned_3d {
        let n2 = dot3(n_world_or_ref, n_world_or_ref);
        let u_n = dot3(u, n_world_or_ref);
        let v_n = dot3(v, n_world_or_ref);
        if n2 > 1e-18 && u_n * u_n <= 1e-12 * u2 * n2 && v_n * v_n <= 1e-12 * v2 * n2 {
            let n_unit = if (n2 - 1.0).abs() < 1e-12 {
                n_world_or_ref
            } else {
                let inv_n = 1.0 / libm::sqrt(n2);
                [
                    n_world_or_ref[0] * inv_n,
                    n_world_or_ref[1] * inv_n,
                    n_world_or_ref[2] * inv_n,
                ]
            };
            return projected_plane_hinge_grad(u, v, u2, v2, n_unit, target);
        }
    }
    let uv_dot = -dot3(u, v);
    let w = cross3(v, u);
    let w2 = dot3(w, w);
    if w2 <= 1e-8 * u2v2 {
        return if unsigned_3d {
            hinge_collinear_unsigned_cold(u, v, u2, v2, uv_dot, n_world_or_ref, body_rot, target)
        } else {
            hinge_collinear_signed_cold(u, v, u2, v2, uv_dot, n_world_or_ref, target)
        };
    }
    let w_len = libm::sqrt(w2);
    let lu_lv = libm::sqrt(u2v2);
    let denom_t = if uv_dot >= 0.0 { lu_lv + uv_dot } else { lu_lv - uv_dot };
    let w_u2v2 = w_len * u2v2;
    let inv_all = 1.0 / (w_u2v2 * denom_t);
    let inv_w_uv = denom_t * inv_all;
    let inv_dt = w_u2v2 * inv_all;
    let inv_w = u2v2 * inv_w_uv;
    let w_inv_uv = w_len * inv_w_uv;
    let inv_u2 = v2 * w_inv_uv;
    let inv_v2 = u2 * w_inv_uv;
    let b_hat = [w[0] * inv_w, w[1] * inv_w, w[2] * inv_w];
    let t_arg = (w_len * inv_dt).clamp(0.0, 1.0);
    let theta = if uv_dot >= 0.0 {
        2.0 * fast_atan_01(t_arg)
    } else {
        std::f64::consts::PI - 2.0 * fast_atan_01(t_arg)
    };
    if unsigned_3d {
        let err = theta - target;
        let ca = cross3(b_hat, u);
        let cc = cross3(b_hat, v);
        let g_a = [-ca[0] * inv_u2, -ca[1] * inv_u2, -ca[2] * inv_u2];
        let g_c = [cc[0] * inv_v2, cc[1] * inv_v2, cc[2] * inv_v2];
        let g_b = [-(g_a[0] + g_c[0]), -(g_a[1] + g_c[1]), -(g_a[2] + g_c[2])];
        return Some((err, [g_a, g_b, g_c]));
    }
    let bh_dot_n = dot3(b_hat, n_world_or_ref);
    if uv_dot > 0.0 && w2 < 0.02 * u2v2 && bh_dot_n.abs() < 0.5 {
        return Some(hinge_out_of_plane_cold(
            u,
            v,
            inv_u2,
            inv_v2,
            w,
            inv_w,
            theta,
            n_world_or_ref,
            target,
        ));
    }
    let err = theta - target * bh_dot_n;
    let ca = cross3(b_hat, u);
    let cc = cross3(b_hat, v);
    let g_a = [-ca[0] * inv_u2, -ca[1] * inv_u2, -ca[2] * inv_u2];
    let g_c = [cc[0] * inv_v2, cc[1] * inv_v2, cc[2] * inv_v2];
    let g_b = [-(g_a[0] + g_c[0]), -(g_a[1] + g_c[1]), -(g_a[2] + g_c[2])];
    Some((err, [g_a, g_b, g_c]))
}

/// Physical mass density (`kg/m^3`) computed from an articulated node's 11-component continuous
/// tissue simplex and biomineral fraction. Structural/hydrostatic/phototrophic/chemotrophic/
/// vascular/adhesive/cuticular cytoplasm stays neutral at seawater (`1025.0 kg/m^3`);
/// contractile/digestive/neural tissues are mildly denser (`MUSCLE = 1060`, `GUT = 1050`,
/// `NEURAL = 1035`), `LIPID` is buoyant (`860`), and `mineral > 0.08` adds dense mineral (`2700`).
#[inline]
pub fn tissue_density_kg_m3(tissue_simplex: &[f64; 11], mineral: f64) -> f64 {
    const TISSUE_DENSITIES: [f64; 11] = [
        1055.0, // PHOTO: thylakoid membranes / chlorophyll-protein complexes
        1050.0, // CHEMO: periplasmic/cytoplasmic enzyme complexes
        1050.0, // GUT: digestive epithelium & zymogen granules
        1060.0, // MUSCLE: dense contractile myofibrils
        1035.0, // NEURAL: myelinated/lipid-rich neural tissue
        1065.0, // STRUCTURE: hydrated collagenous/structural ECM
        1025.0, // HYDRO: watery mesoglea (seawater-isotonic)
        1040.0, // VASC: hydrated vascular/parenchyma conduit
        860.0,  // LIPID: triacylglycerol / wax-ester buoyancy reserves
        1055.0, // ADH: adhesive glycoprotein secretion
        1060.0, // CUTICLE: waxy/proteinaceous outer layer
    ];
    let mut w_sum = 0.0;
    let mut weighted_rho = 0.0;
    for i in 0..11 {
        let w = tissue_simplex[i].clamp(0.0, 1.0);
        w_sum += w;
        weighted_rho += w * TISSUE_DENSITIES[i];
    }
    let org_density = if w_sum > 1e-9 {
        weighted_rho / w_sum
    } else {
        1025.0
    };
    let calc = ((mineral - 0.08).max(0.0) * 0.50).clamp(0.0, 1.0);
    (org_density * (1.0 - calc) + 2700.0 * calc).clamp(850.0, 2700.0)
}

/// Finite-Reynolds vertical terminal velocity (`m/s`, `+z` upward) balancing Archimedes buoyancy
/// against smooth Stokes + quadratic Newton spherical drag (`C_d = 0.44`), safely clamped to
/// `[-0.12, 0.12] m/s`. Returns exact `0.0` at neutral seawater density (`1025.0 kg/m^3`).
#[inline]
pub fn terminal_vertical_speed_ms(
    density_kg_m3: f64,
    radius_m: f64,
    water_viscosity_pas: f64,
) -> f64 {
    const RHO_W: f64 = 1025.0;
    const CD: f64 = 0.44;
    let delta_rho = RHO_W - density_kg_m3;
    if delta_rho.abs() <= 1e-12 {
        return 0.0;
    }
    let r = radius_m.max(1e-4);
    let mu = water_viscosity_pas.max(1e-4);
    let a = 0.5 * RHO_W * CD;
    let b = 6.0 * mu / r;
    let c = (4.0 / 3.0) * r * 9.81 * delta_rho.abs();
    let mag = (2.0 * c) / (b + libm::sqrt(b * b + 4.0 * a * c));
    (delta_rho.signum() * mag).clamp(-0.12, 0.12)
}

/// Rigid determinant-`+1` SO(3) rotation `(x, y, z) -> (z, x, y)` pitching a vertical developmental
/// graph into the horizontal `(x, y)` pelagic swimming plane when `pitched` is true.
#[inline]
fn swim_frame_vec(v: [f64; 3], pitched: bool) -> [f64; 3] {
    if pitched {
        [v[2], v[0], v[1]]
    } else {
        v
    }
}

/// Unit developmental body axis pointing from the zygote root toward the rest centroid of nodes `0..n`.
pub fn rest_body_axis(g: &Graph, n: usize) -> [f64; 3] {
    let n = n.min(g.nodes.len());
    if n < 2 {
        return [1.0, 0.0, 0.0];
    }
    let r0 = g.nodes[0].rest;
    let mut c = [0.0; 3];
    for node in g.nodes.iter().take(n) {
        for d in 0..3 {
            c[d] += node.rest[d] - r0[d];
        }
    }
    let len = libm::sqrt(dot3(c, c));
    if len < 1e-12 {
        [1.0, 0.0, 0.0]
    } else {
        [c[0] / len, c[1] / len, c[2] / len]
    }
}

/// Universal rest-frame hinge reference normal and signed rest angle for triplet `(a, b, c)`:
/// - Rest-bent joints (`|t1 x t2| > 1e-4`) bend in their rest plane, oriented consistently with
///   `d_body x t2` so paired appendages/tentacles beat symmetrically about the body axis.
/// - Nearly straight appendages radiating off the body axis (`|d_body x t1| > 0.15`) bend about
///   `normalize(d_body x t1)` (breaststroke/bell-pulsing plane).
/// - Nearly straight midline spines (`t1 || d_body`) bend in the deterministic body plane `[0,0,1]`
///   (or `[0,1,0]` for vertical spines), enabling singularity-free anguilliform undulation.
fn rest_hinge(
    ra: [f64; 3],
    rb: [f64; 3],
    rc: [f64; 3],
    d_body: [f64; 3],
) -> Option<([f64; 3], f64)> {
    let u = sub3(rb, ra);
    let v = sub3(rc, rb);
    let u2 = dot3(u, u);
    let v2 = dot3(v, v);
    if u2 < 1e-24 || v2 < 1e-24 {
        return None;
    }
    let w = cross3(u, v);
    let w2 = dot3(w, w);
    let uv_dot = dot3(u, v);
    let u2v2 = u2 * v2;
    // Match `hinge_gradients`'s exact `1e-8 * u2v2` threshold and half-angle formula so every
    // steeply bent limb/branch keeps its exact 3D rest plane (`err == 0` at zero actuation).
    // Gently arched midline spines (`|d_body x t1| <= 0.25` and `< 11.5 deg` bend, e.g. mild
    // phototropic dorsal lift on swimming autotrophs) keep the horizontal swimming plane `[0,0,1]`
    // instead of snapping 90 deg into pure vertical pitching with zero yaw authority.
    let lu = libm::sqrt(u2);
    let t1 = [u[0] / lu, u[1] / lu, u[2] / lu];
    let p_body = cross3(d_body, t1);
    let pn_body = libm::sqrt(dot3(p_body, p_body));
    let gentle_midline_arch = pn_body <= 0.25 && uv_dot > 0.0 && w2 <= 0.04 * u2v2;
    if w2 > 1e-8 * u2v2 && !gentle_midline_arch {
        let w_len = libm::sqrt(w2);
        let lu_lv = libm::sqrt(u2v2);
        let inv_w = 1.0 / w_len;
        let mut n_ref = [w[0] * inv_w, w[1] * inv_w, w[2] * inv_w];
        let mut phi = if uv_dot >= 0.0 {
            2.0 * fast_atan_01(w_len / (lu_lv + uv_dot))
        } else {
            std::f64::consts::PI - 2.0 * fast_atan_01(w_len / (lu_lv - uv_dot))
        };
        let lv = libm::sqrt(v2);
        let t2 = [v[0] / lv, v[1] / lv, v[2] / lv];
        let ref_sym = cross3(d_body, t2);
        if dot3(ref_sym, ref_sym) > 0.0225 && dot3(n_ref, ref_sym) < 0.0 {
            n_ref = [-n_ref[0], -n_ref[1], -n_ref[2]];
            phi = -phi;
        }
        return Some((n_ref, phi));
    }
    if uv_dot < 0.0 {
        return None;
    }
    if pn_body > 0.15 {
        return Some(([p_body[0] / pn_body, p_body[1] / pn_body, p_body[2] / pn_body], 0.0));
    }
    let mut zt = [-t1[2] * t1[0], -t1[2] * t1[1], 1.0 - t1[2] * t1[2]];
    let mut zn = libm::sqrt(dot3(zt, zt));
    if zn < 1e-6 {
        zt = [-t1[1] * t1[0], 1.0 - t1[1] * t1[1], -t1[1] * t1[2]];
        zn = libm::sqrt(dot3(zt, zt));
    }
    if zn < 1e-12 {
        return None;
    }
    Some(([zt[0] / zn, zt[1] / zn, zt[2] / zn], 0.0))
}

/// Rest-frame hinge normal & angle for a closed `m >= 3` cyclic root-hub ring
/// `(ch[k], root, ch[(k + 1) % m])`, oriented uniformly against `hub_axis` so every cyclic pair
/// shares the exact same rotational sign (zero symmetry-breaking pinwheel at `turn == 0`).
fn rest_hinge_ring(
    ra: [f64; 3],
    rb: [f64; 3],
    rc: [f64; 3],
    hub_axis: [f64; 3],
) -> Option<([f64; 3], f64)> {
    let u = sub3(rb, ra);
    let v = sub3(rc, rb);
    let u2 = dot3(u, u);
    let v2 = dot3(v, v);
    if u2 < 1e-24 || v2 < 1e-24 {
        return None;
    }
    let w = cross3(u, v);
    let w2 = dot3(w, w);
    let uv_dot = dot3(u, v);
    let u2v2 = u2 * v2;
    if w2 > 1e-8 * u2v2 {
        let w_len = libm::sqrt(w2);
        let lu_lv = libm::sqrt(u2v2);
        let inv_w = 1.0 / w_len;
        let mut n_ref = [w[0] * inv_w, w[1] * inv_w, w[2] * inv_w];
        let mut phi = if uv_dot >= 0.0 {
            2.0 * fast_atan_01(w_len / (lu_lv + uv_dot))
        } else {
            std::f64::consts::PI - 2.0 * fast_atan_01(w_len / (lu_lv - uv_dot))
        };
        if dot3(n_ref, hub_axis) > 0.0 {
            n_ref = [-n_ref[0], -n_ref[1], -n_ref[2]];
            phi = -phi;
        }
        return Some((n_ref, phi));
    }
    if uv_dot < 0.0 {
        return None;
    }
    let lu = libm::sqrt(u2);
    let t1 = [u[0] / lu, u[1] / lu, u[2] / lu];
    let k = dot3(hub_axis, t1);
    let raw = [
        -hub_axis[0] + k * t1[0],
        -hub_axis[1] + k * t1[1],
        -hub_axis[2] + k * t1[2],
    ];
    let rn = libm::sqrt(dot3(raw, raw));
    if rn < 1e-9 {
        return None;
    }
    Some(([raw[0] / rn, raw[1] / rn, raw[2] / rn], 0.0))
}

/// Pure-function deterministic 128-bit Blake3 key for `(g, n, swim_pitched, masses, lengths, radii)`
/// used by the lock-free per-thread calibration cache. Because `(rest_fwd, turn_sign)` is a strictly
/// pure mathematical function of this key, cache hits and misses return bit-identical `(f64, f64)`
/// across any thread count or checkpoint restore (zero `HashMap`, zero thread-order dependence).
fn calibration_geom_key(g: &Graph, n: usize, swim_pitched: bool, cache: &MechanicsCache) -> (u64, u64) {
    let mut h = blake3::Hasher::new();
    h.update(&[n as u8, u8::from(swim_pitched)]);
    let hot = cache.hot_nodes_slice();
    let cold = cache.cold_nodes_slice();
    for i in 0..n {
        let gn = &g.nodes[i];
        let hn = &hot[i];
        let cn = &cold[i];
        h.update(&[hn.parent, hn.cpg_slot, u8::from(hn.is_hydro)]);
        for d in 0..3 {
            h.update(&gn.rest[d].to_bits().to_le_bytes());
        }
        for d in 0..3 {
            h.update(&cn.rest_axis[d].to_bits().to_le_bytes());
        }
        h.update(&hn.mi.to_bits().to_le_bytes());
        h.update(&cn.r0.to_bits().to_le_bytes());
        h.update(&cn.rest_len.to_bits().to_le_bytes());
    }
    for &[a, b, c] in cache.webs_slice() {
        h.update(&[a, b, c]);
    }
    for cs in cache.struts_slice() {
        h.update(&[cs.u, cs.v]);
        h.update(&cs.rest_l.to_bits().to_le_bytes());
    }
    let out = h.finalize();
    let bytes = out.as_bytes();
    let lo = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    // Reserve `(0, 0)` as the empty-slot sentinel.
    if lo == 0 && hi == 0 { (1, 0) } else { (lo, hi) }
}

const CAL_L1_SLOTS: usize = 512;
const CAL_L2_SHARDS: usize = 64;
const CAL_L2_SLOTS: usize = 128;

thread_local! {
    static CAL_L1: std::cell::RefCell<Box<[(u64, u64, f64, f64); CAL_L1_SLOTS]>> =
        std::cell::RefCell::new(Box::new([(0, 0, 0.0, 1.0); CAL_L1_SLOTS]));
}

fn cal_l2_shards() -> &'static [std::sync::Mutex<Box<[(u64, u64, f64, f64); CAL_L2_SLOTS]>>; CAL_L2_SHARDS] {
    static SHARDS: std::sync::OnceLock<
        Box<[std::sync::Mutex<Box<[(u64, u64, f64, f64); CAL_L2_SLOTS]>>; CAL_L2_SHARDS]>,
    > = std::sync::OnceLock::new();
    SHARDS.get_or_init(|| {
        let v: Vec<_> = (0..CAL_L2_SHARDS)
            .map(|_| std::sync::Mutex::new(Box::new([(0, 0, 0.0, 1.0); CAL_L2_SLOTS])))
            .collect();
        v.into_boxed_slice().try_into().ok().unwrap()
    })
}

/// Non-recursive intrinsic developmental still-water calibration called ONCE per unique
/// `(Graph, n, swim_pitched)` geometry (memoized in a two-tier L1 thread-local + 64-shard L2
/// pure-function table so clonal offspring & cross-thread workers resolve in ~15 ns with 100%
/// bit-exact determinism).
fn calibrate_intrinsic_axes(g: &Graph, n: usize, swim_pitched: bool, cache: &mut MechanicsCache) {
    if n < 3 || !cache.has_planar_extent || cache.n_hinges == 0 {
        return;
    }
    let (k_lo, k_hi) = calibration_geom_key(g, n, swim_pitched, cache);
    let l1_slot = (k_lo as usize) & (CAL_L1_SLOTS - 1);
    if let Some((rf, ts)) = CAL_L1.with(|cell| {
        let tbl = cell.borrow();
        let entry = tbl[l1_slot];
        (entry.0 == k_lo && entry.1 == k_hi).then_some((entry.2, entry.3))
    }) {
        cache.rest_fwd = rf;
        cache.turn_sign = ts;
        cache.refresh_hinge_lat_arms();
        return;
    }
    let shard_idx = (k_lo as usize) & (CAL_L2_SHARDS - 1);
    let l2_slot = ((k_lo >> 6) as usize) & (CAL_L2_SLOTS - 1);
    if let Ok(tbl) = cal_l2_shards()[shard_idx].lock() {
        let entry = tbl[l2_slot];
        if entry.0 == k_lo && entry.1 == k_hi {
            let (rf, ts) = (entry.2, entry.3);
            drop(tbl);
            CAL_L1.with(|cell| {
                cell.borrow_mut()[l1_slot] = (k_lo, k_hi, rf, ts);
            });
            cache.rest_fwd = rf;
            cache.turn_sign = ts;
            cache.refresh_hinge_lat_arms();
            return;
        }
    }
    let still_env = StepEnv {
        water: MediumProps::water(),
        air: MediumProps::vacuum(),
        sea_level_m: 1e6,
        ground_z_m: -1e6,
        ground_mu: 0.0,
        gravity_ms2: 0.0,
        current: [0.0; 3],
        wind: [0.0; 3],
    };
    let mut rest_pos = Vec::with_capacity(n);
    let mut rest_radii = Vec::with_capacity(n);
    let mut rest_mass = Vec::with_capacity(n);
    let mut rest_lengths = Vec::with_capacity(n);
    {
        let hot = cache.hot_nodes_slice();
        let cold = cache.cold_nodes_slice();
        for i in 0..n {
            rest_pos.push(swim_frame_vec(g.nodes[i].rest, swim_pitched));
            rest_radii.push(cold[i].r0);
            rest_mass.push(hot[i].mi);
            rest_lengths.push(cold[i].rest_len);
        }
    }
    let inv_mt = cache.inv_total_mass;

    let run_probe = |probe_cache: &MechanicsCache, ticks: usize, turn: f64, init_phase: f64| -> ([f64; 2], f64) {
        let mut local = Mechanics {
            pos: rest_pos.clone(),
            velocity: vec![[0.0; 3]; n],
            mass: rest_mass.clone(),
            radii: rest_radii.clone(),
            lengths: rest_lengths.clone(),
            rest_volumes: Vec::new(),
            last_contact_normal_n: 0.0,
            last_buoyancy_n: 0.0,
            swim_pitched,
            cached_rot: None,
            substep_guard_entries: 0,
            substep_clamp_count: 0,
            substep_nonfinite_recoveries: 0,
            cache: Some(Box::new(probe_cache.clone())),
        };
        if let Some(lc) = local.cache.as_deref_mut() {
            lc.yaw_valid = false;
            lc.last_cy = 1.0;
            lc.last_sy = 0.0;
            lc.last_yaw = Some(0.0);
        }
        let mut cpg = crate::brain::SegmentCpg::default();
        cpg.phase = init_phase;
        let mut acts = [0.0f64; MAX_NODES];
        let mut prev_yaw = 0.0f64;
        let mut yaw_primed = false;
        let mut unwrapped_yaw = 0.0f64;
        let mut body_dx = 0.0f64;
        let mut body_dy = 0.0f64;
        let (mut prev_cx, mut prev_cy, mut prev_cz) = (0.0, 0.0, 0.0);
        for i in 0..n {
            prev_cx += rest_mass[i] * local.pos[i][0];
            prev_cy += rest_mass[i] * local.pos[i][1];
            prev_cz += rest_mass[i] * local.pos[i][2];
        }
        prev_cx *= inv_mt;
        prev_cy *= inv_mt;
        prev_cz *= inv_mt;
        let mut cur_rot: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let cf0 = libm::cos(probe_cache.rest_fwd);
        let sf0 = libm::sin(probe_cache.rest_fwd);
        for step_idx in 0..ticks {
            cpg.step_intero(0.8, 0.0, 0.5, DT);
            {
                let nodes = local.cache.as_deref().unwrap().hot_nodes_slice();
                for i in 0..n {
                    acts[i] = 0.85 * cpg.outputs[usize::from(nodes[i].cpg_slot)];
                }
            }
            local.update_hinges(n, &acts[..n], turn);
            let has_webs = local.cache.as_deref().unwrap().n_webs > 0;
            local.dispatch_pelagic(n, has_webs, false, false, &acts[..n], &still_env);
            let (mut cx, mut cy_pos, mut cz_pos) = (0.0, 0.0, 0.0);
            for i in 0..n {
                cx += rest_mass[i] * local.pos[i][0];
                cy_pos += rest_mass[i] * local.pos[i][1];
                cz_pos += rest_mass[i] * local.pos[i][2];
            }
            cx *= inv_mt;
            cy_pos *= inv_mt;
            cz_pos *= inv_mt;
            let dx = cx - prev_cx;
            let dy = cy_pos - prev_cy;
            let dz = cz_pos - prev_cz;
            prev_cx = cx;
            prev_cy = cy_pos;
            prev_cz = cz_pos;
            if step_idx >= 8 {
                // Project world 3D COM step into the instantaneous SO(3) body frame (`R^T * d`).
                body_dx += cur_rot[0][0] * dx + cur_rot[1][0] * dy + cur_rot[2][0] * dz;
                body_dy += cur_rot[0][1] * dx + cur_rot[1][1] * dy + cur_rot[2][1] * dz;
            }
            if let Some((cy, sy, yaw2d)) = local.planar_yaw_cs(&local.pos, n) {
                let mut cov = [[0.0f64; 3]; 3];
                let mut has_3d = false;
                let p0 = local.pos[0];
                {
                    let nodes = local.cache.as_deref().unwrap().cold_nodes_slice();
                    for i in 0..n {
                        let mr = nodes[i].m_rest_xyz;
                        let p = sub3(local.pos[i], p0);
                        if mr[2].abs() > 1e-12 || p[2].abs() > 1e-9 {
                            has_3d = true;
                        }
                        for row in 0..3 {
                            let pr = p[row];
                            cov[row][0] += pr * mr[0];
                            cov[row][1] += pr * mr[1];
                            cov[row][2] += pr * mr[2];
                        }
                    }
                }
                let rot = if has_3d {
                    extract_so3_rotation(&cov, cy, sy)
                } else {
                    [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
                };
                let yaw = if has_3d {
                    let fw = mat3_mul_vec(&rot, [cf0, sf0, 0.0]);
                    if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                        libm::atan2(fw[1], fw[0]) - probe_cache.rest_fwd
                    } else {
                        yaw2d
                    }
                } else {
                    yaw2d
                };
                let lc = local.cache.as_deref_mut().unwrap();
                lc.last_cy = cy;
                lc.last_sy = sy;
                lc.last_rot = rot;
                lc.last_yaw = Some(yaw);
                lc.yaw_valid = true;
                cur_rot = rot;
                if yaw_primed && step_idx >= 8 {
                    let dyaw = (yaw - prev_yaw + std::f64::consts::PI)
                        .rem_euclid(std::f64::consts::TAU)
                        - std::f64::consts::PI;
                    unwrapped_yaw += dyaw;
                }
                prev_yaw = yaw;
                yaw_primed = true;
            } else {
                let p0 = local.pos[0];
                let mut has_3d = probe_cache.has_3d_rest;
                let mut cov = [[0.0f64; 3]; 3];
                {
                    let nodes = local.cache.as_deref().unwrap().cold_nodes_slice();
                    for i in 0..n {
                        let mr = nodes[i].m_rest_xyz;
                        let p = sub3(local.pos[i], p0);
                        if p[2].abs() > 1e-9 {
                            has_3d = true;
                        }
                        for row in 0..3 {
                            let pr = p[row];
                            cov[row][0] += pr * mr[0];
                            cov[row][1] += pr * mr[1];
                            cov[row][2] += pr * mr[2];
                        }
                    }
                }
                if has_3d {
                    let cov_n2: f64 = cov.iter().flatten().map(|&v| v * v).sum();
                    let cov_tol = probe_cache.rest_inertia_sq_tol.max(1e-36);
                    if cov_n2 > cov_tol {
                        let lc = local.cache.as_deref_mut().unwrap();
                        let (seed_cy, seed_sy) = {
                            let c2_s2 = lc.last_cy * lc.last_cy + lc.last_sy * lc.last_sy;
                            if c2_s2 > 0.5 {
                                normalize_planar_seed(lc.last_cy, lc.last_sy)
                            } else {
                                (1.0, 0.0)
                            }
                        };
                        let rot = extract_so3_rotation(&cov, seed_cy, seed_sy);
                        lc.last_rot = rot;
                        cur_rot = rot;
                        let fw = mat3_mul_vec(&rot, [cf0, sf0, 0.0]);
                        let fw2 = fw[0] * fw[0] + fw[1] * fw[1];
                        if fw2 > 1e-8 {
                            let inv_fw = 1.0 / libm::sqrt(fw2);
                            lc.last_cy = fw[0] * inv_fw;
                            lc.last_sy = fw[1] * inv_fw;
                            let yaw = libm::atan2(fw[1], fw[0]) - probe_cache.rest_fwd;
                            lc.last_yaw = Some(yaw);
                            lc.yaw_valid = true;
                            if yaw_primed && step_idx >= 8 {
                                let dyaw = (yaw - prev_yaw + std::f64::consts::PI)
                                    .rem_euclid(std::f64::consts::TAU)
                                    - std::f64::consts::PI;
                                unwrapped_yaw += dyaw;
                            }
                            prev_yaw = yaw;
                            yaw_primed = true;
                        } else {
                            let (cy_s, sy_s) = normalize_planar_seed(rot[0][0], rot[1][0]);
                            lc.last_cy = cy_s;
                            lc.last_sy = sy_s;
                            lc.last_yaw = None;
                            lc.yaw_valid = true;
                            yaw_primed = false;
                        }
                    } else {
                        let lc = local.cache.as_deref_mut().unwrap();
                        lc.last_yaw = None;
                        lc.yaw_valid = true;
                        yaw_primed = false;
                    }
                } else {
                    let lc = local.cache.as_deref_mut().unwrap();
                    lc.last_yaw = None;
                    lc.yaw_valid = true;
                    yaw_primed = false;
                }
            }
        }
        ([body_dx, body_dy], unwrapped_yaw)
    };

    // Step 1: Phase-paired (0, pi) 28-tick zero-turn probes (steady-state ticks 8..28) -> cancel
    // initial-phase lateral CPG wobble in intrinsic `rest_fwd`, then refresh `lat_arm`.
    let (d0_a, dyaw_0_a) = run_probe(cache, 28, 0.0, 0.0);
    let (d0_b, dyaw_0_b) = run_probe(cache, 28, 0.0, std::f64::consts::PI);
    let d0 = [0.5 * (d0_a[0] + d0_b[0]), 0.5 * (d0_a[1] + d0_b[1])];
    let dist0 = libm::sqrt(d0[0] * d0[0] + d0[1] * d0[1]);
    if d0[0].is_finite()
        && d0[1].is_finite()
        && dyaw_0_a.is_finite()
        && dyaw_0_b.is_finite()
        && (1e-6..=0.25).contains(&dist0)
    {
        cache.rest_fwd = libm::atan2(d0[1], d0[0]);
        cache.refresh_hinge_lat_arms();
    }

    // Step 2: Phase-paired (0, pi) 24-tick zero-turn baseline + `+PROBE_TURN` and `-PROBE_TURN`
    // steering probes (`STEER_GAIN * 0.85`, still-water g=0, warm-up ticks 0..8 skipped) ->
    // align `+turn` with CW (`Δyaw < 0`) relative to neutral zero-turn yaw (`base_yaw`).
    const PROBE_TURN: f64 = 0.3575 * 0.85;
    cache.turn_sign = 1.0;
    let (dz_a, dyaw_z_a) = run_probe(cache, 24, 0.0, 0.0);
    let (dz_b, dyaw_z_b) = run_probe(cache, 24, 0.0, std::f64::consts::PI);
    let (dp_a, dyaw_p_a) = run_probe(cache, 24, PROBE_TURN, 0.0);
    let (dp_b, dyaw_p_b) = run_probe(cache, 24, PROBE_TURN, std::f64::consts::PI);
    let (dn_a, dyaw_n_a) = run_probe(cache, 24, -PROBE_TURN, 0.0);
    let (dn_b, dyaw_n_b) = run_probe(cache, 24, -PROBE_TURN, std::f64::consts::PI);
    let pos_ok = dp_a[0].is_finite()
        && dp_a[1].is_finite()
        && dyaw_p_a.is_finite()
        && dp_b[0].is_finite()
        && dp_b[1].is_finite()
        && dyaw_p_b.is_finite();
    let neg_ok = dn_a[0].is_finite()
        && dn_a[1].is_finite()
        && dyaw_n_a.is_finite()
        && dn_b[0].is_finite()
        && dn_b[1].is_finite()
        && dyaw_n_b.is_finite();
    cache.turn_sign = if pos_ok && neg_ok {
        let dyaw_pos = 0.5 * (dyaw_p_a + dyaw_p_b);
        let dyaw_neg = 0.5 * (dyaw_n_a + dyaw_n_b);
        let base_yaw = if dz_a[0].is_finite()
            && dz_a[1].is_finite()
            && dyaw_z_a.is_finite()
            && dz_b[0].is_finite()
            && dz_b[1].is_finite()
            && dyaw_z_b.is_finite()
        {
            0.5 * (dyaw_z_a + dyaw_z_b)
        } else {
            0.0
        };
        let rel_pos = dyaw_pos - base_yaw;
        let rel_neg = dyaw_neg - base_yaw;
        if rel_pos <= rel_neg { 1.0 } else { -1.0 }
    } else {
        1.0
    };

    let rf_out = cache.rest_fwd;
    let ts_out = cache.turn_sign;
    CAL_L1.with(|cell| {
        cell.borrow_mut()[l1_slot] = (k_lo, k_hi, rf_out, ts_out);
    });
    if let Ok(mut tbl) = cal_l2_shards()[shard_idx].lock() {
        tbl[l2_slot] = (k_lo, k_hi, rf_out, ts_out);
    }
}

/// Local physical properties of the surrounding fluid/gas medium.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MediumProps {
    /// Density in kg/m^3 (seawater ~1025, air ~1.225).
    pub rho: f64,
    /// Dynamic viscosity in Pa*s (water ~1e-3, air ~1.8e-5).
    pub mu: f64,
    /// Sound speed in m/s (water ~1500, air ~343).
    pub c_sound: f64,
    /// Optical refractive index (water 1.333, air 1.0003).
    pub n_refr: f64,
    /// Relative O2 availability in `[0, 1]`.
    pub o2_avail: f64,
    /// Relative humidity in `[0, 1]` (1.0 when submerged).
    pub rh: f64,
}

impl MediumProps {
    pub fn water() -> Self {
        Self {
            rho: 1025.0,
            mu: 1.0e-3,
            c_sound: 1500.0,
            n_refr: 1.333,
            o2_avail: 0.35,
            rh: 1.0,
        }
    }

    pub fn air(rh: f64) -> Self {
        Self {
            rho: 1.225,
            mu: 1.8e-5,
            c_sound: 343.0,
            n_refr: 1.0003,
            o2_avail: 1.0,
            rh: rh.clamp(0.0, 1.0),
        }
    }

    pub fn vacuum() -> Self {
        Self {
            rho: 0.0,
            mu: 0.0,
            c_sound: 0.0,
            n_refr: 1.0,
            o2_avail: 0.0,
            rh: 0.0,
        }
    }

    /// Blend water and air properties smoothly by exact submerged volume fraction `f_sub in [0, 1]`.
    pub fn blend(water: Self, air: Self, f_sub: f64) -> Self {
        let s = f_sub.clamp(0.0, 1.0);
        let a = 1.0 - s;
        Self {
            rho: water.rho * s + air.rho * a,
            mu: water.mu * s + air.mu * a,
            c_sound: water.c_sound * s + air.c_sound * a,
            n_refr: water.n_refr * s + air.n_refr * a,
            o2_avail: water.o2_avail * s + air.o2_avail * a,
            rh: water.rh * s + air.rh * a,
        }
    }
}

/// Exact submerged volume fraction of a sphere of radius `r` centered at height `z`
/// relative to water surface height `sea_level_m`.
pub fn sphere_submerged_fraction(z: f64, radius: f64, sea_level_m: f64) -> f64 {
    if radius <= 1e-12 {
        return if z <= sea_level_m { 1.0 } else { 0.0 };
    }
    let h = sea_level_m - z; // positive when center is underwater
    if h >= radius {
        1.0
    } else if h <= -radius {
        0.0
    } else {
        let d = radius + h;
        (d * d * (3.0 * radius - d) / (4.0 * radius * radius * radius)).clamp(0.0, 1.0)
    }
}

/// Returns true when the active body prefix `0..n` contains at least two distal lateral foot
/// leaves (`|m_DV| >= 0.25`) anchored to midline trunk nodes (`|m_DV| < 0.15`), enabling true 3D
/// articulated legged walking via [`Mechanics::step_legged_3d`].
pub fn has_lateral_feet(g: &Graph, n: usize) -> bool {
    let n = n.min(g.nodes.len());
    if n < 5 {
        return false;
    }
    let mut has_child = [false; MAX_NODES];
    for node in g.nodes.iter().take(n) {
        if let Some(p) = node.parent {
            let pi = usize::from(p);
            if pi < n && pi < MAX_NODES {
                has_child[pi] = true;
            }
        }
    }
    let mut count = 0usize;
    for i in 1..n {
        if i < MAX_NODES && !has_child[i] && g.nodes[i].morphogen[1].abs() >= 0.25 {
            let mut cur = i;
            let mut steps = 0usize;
            while let Some(p) = g.nodes[cur].parent {
                let pi = usize::from(p);
                if pi >= n || steps >= n {
                    break;
                }
                steps += 1;
                if g.nodes[pi].morphogen[1].abs() < 0.15 {
                    count += 1;
                    break;
                }
                cur = pi;
            }
            if count >= 2 {
                return true;
            }
        }
    }
    false
}

/// Exact buoyant force magnitude (N) = `rho * volume * submerged * g`.
pub fn buoyancy(density: f64, volume: f64, submerged: f64, g: f64) -> f64 {
    density * volume * submerged.clamp(0.0, 1.0) * g
}

/// Evaporative water loss rate integrated over `dt` (kg).
pub fn water_loss(k: f64, area: f64, rh: f64, cuticle: f64, dt: f64) -> f64 {
    k * area * (1.0 - rh.clamp(0.0, 1.0)) * (1.0 - cuticle.clamp(0.0, 0.98)) * dt
}

/// Impulse needed to maintain a sticking contact for one step. Beyond the
/// tensile limit the joint releases with zero catch-up impulse.
pub fn grip_impulse(
    m1: f64,
    m2: f64,
    v1: f64,
    v2: f64,
    gap: f64,
    adhesion: f64,
    max_n: f64,
    dt: f64,
) -> Option<f64> {
    if gap > 0.0 || adhesion <= 0.0 || m1 <= 0.0 || m2 <= 0.0 || dt <= 0.0 {
        return None;
    }
    let impulse = (v2 - v1) / (1.0 / m1 + 1.0 / m2);
    (impulse.abs() <= max_n * adhesion * dt).then_some(impulse)
}

type Mat3 = [[f64; 3]; 3];

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn norm3_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n2 = dot3(a, a);
    if n2 > 1e-24 && n2.is_finite() {
        let inv = 1.0 / libm::sqrt(n2);
        [a[0] * inv, a[1] * inv, a[2] * inv]
    } else {
        fallback
    }
}

#[inline]
fn rotate_vec_to_vec(v_from: [f64; 3], v_to: [f64; 3], vec: [f64; 3]) -> [f64; 3] {
    let c = dot3(v_from, v_to).clamp(-1.0, 1.0);
    let k = cross3(v_from, v_to);
    let s2 = dot3(k, k);
    if s2 < 1e-18 || 1.0 + c <= 1e-12 {
        if c >= 0.0 {
            return vec;
        }
        let alt = if v_from[2].abs() < 0.8 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let ax = norm3_or(cross3(v_from, alt), [1.0, 0.0, 0.0]);
        return sub3(scale3(ax, 2.0 * dot3(ax, vec)), vec);
    }
    let inv_1pc = 1.0 / (1.0 + c);
    let kxv = cross3(k, vec);
    let kdv = dot3(k, vec) * inv_1pc;
    [
        vec[0] * c + kxv[0] + k[0] * kdv,
        vec[1] * c + kxv[1] + k[1] * kdv,
        vec[2] * c + kxv[2] + k[2] * kdv,
    ]
}

#[inline]
fn quintic_stride(s: f64, duty: f64) -> (f64, f64) {
    let denom = (1.0 - duty).max(1e-6);
    let t = ((s - duty) / denom).clamp(0.0, 1.0);
    let t3 = t * t * t;
    let p = t3 * (10.0 - 15.0 * t + 6.0 * t * t);
    let inv_d = 1.0 / duty.max(1e-6);
    (1.0 - 2.0 * s * inv_d + 2.0 * p * inv_d, t)
}

#[inline]
fn mat3_mul_vec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn normalize_planar_seed(x: f64, y: f64) -> (f64, f64) {
    let n2 = x * x + y * y;
    if n2 > 1e-12 && n2.is_finite() {
        let inv = 1.0 / libm::sqrt(n2);
        (x * inv, y * inv)
    } else {
        (1.0, 0.0)
    }
}

/// Stateless Müller (2016) polar-decomposition SO(3) rotation extraction from deformation
/// covariance `A = sum m_i (p_i - c_p)(r_i - c_r)^T`, seeded deterministically from unit planar yaw
/// `(cy, sy)` (zero cross-tick hidden state -> 100% bit-exact across checkpoint save/restore).
#[inline]
fn extract_so3_rotation(a: &Mat3, cy: f64, sy: f64) -> Mat3 {
    let (cy, sy) = normalize_planar_seed(cy, sy);
    let a0 = [a[0][0], a[1][0], a[2][0]];
    let a1 = [a[0][1], a[1][1], a[2][1]];
    let a2 = [a[0][2], a[1][2], a[2][2]];
    // Evaluate proper SO(3) trace across `(+,+,+)` and the three 180-deg axis-flip symmetries
    // `(+, - , -)`, `(-, +, -)`, `(-, -, +)` so exact 180-deg roll/pitch/yaw flips never stall at
    // a zero-torque saddle of `R_z(yaw)`. Common aligned case exits immediately without branch work.
    let t0 = cy * a0[0] + sy * a0[1];
    let t1 = -sy * a1[0] + cy * a1[1];
    let t2 = a2[2];
    let (best_branch, tr_best, r0, r1, r2) = if t1 + t2 >= 0.0 && t0 + t2 >= 0.0 && t0 + t1 >= 0.0 {
        (0u8, t0 + t1 + t2, [cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0])
    } else {
        let tr0 = t0 + t1 + t2;
        let tr1 = t0 - t1 - t2;
        let tr2 = -t0 + t1 - t2;
        let tr3 = -t0 - t1 + t2;
        if tr0 >= tr1 && tr0 >= tr2 && tr0 >= tr3 {
            (0u8, tr0, [cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0])
        } else if tr1 >= tr2 && tr1 >= tr3 {
            (1u8, tr1, [cy, sy, 0.0], [sy, -cy, 0.0], [0.0, 0.0, -1.0])
        } else if tr2 >= tr3 {
            (2u8, tr2, [-cy, -sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, -1.0])
        } else {
            (3u8, tr3, [-cy, -sy, 0.0], [sy, -cy, 0.0], [0.0, 0.0, 1.0])
        }
    };
    let r_init: Mat3 = [
        [r0[0], r1[0], r2[0]],
        [r0[1], r1[1], r2[1]],
        [r0[2], r1[2], r2[2]],
    ];
    let c0_0 = cross3(r0, a0);
    let c1_0 = cross3(r1, a1);
    let c2_0 = cross3(r2, a2);
    let num0 = [
        c0_0[0] + c1_0[0] + c2_0[0],
        c0_0[1] + c1_0[1] + c2_0[1],
        c0_0[2] + c1_0[2] + c2_0[2],
    ];
    let den0 = tr_best.abs() + 1e-18;
    let inv_den0 = 1.0 / den0;
    let om0 = [num0[0] * inv_den0, num0[1] * inv_den0, num0[2] * inv_den0];
    let w0_len2 = dot3(om0, om0);
    if w0_len2 < 1e-12 {
        return r_init;
    }

    // Seed quaternion from Z-rotation `(cy, sy)` composed with the winning 180-deg flip.
    let half_c = libm::sqrt((0.5 * (1.0 + cy)).max(0.0));
    let half_s_abs = libm::sqrt((0.5 * (1.0 - cy)).max(0.0));
    let half_s = if sy >= 0.0 { half_s_abs } else { -half_s_abs };
    let (qw0, qx0, qy0, qz0) = match best_branch {
        0 => (half_c, 0.0, 0.0, half_s),
        1 => (0.0, half_c, half_s, 0.0),
        2 => (0.0, -half_s, half_c, 0.0),
        _ => (-half_s, 0.0, 0.0, half_c),
    };
    // Apply iteration 0 Cayley update using already-computed `om0`.
    let scale0 = if w0_len2 > 1.0 { 0.5 / libm::sqrt(w0_len2) } else { 0.5 };
    let (dx0, dy0, dz0) = (om0[0] * scale0, om0[1] * scale0, om0[2] * scale0);
    let nw0 = qw0 - dx0 * qx0 - dy0 * qy0 - dz0 * qz0;
    let nx0 = qx0 + dx0 * qw0 + dy0 * qz0 - dz0 * qy0;
    let ny0 = qy0 - dx0 * qz0 + dy0 * qw0 + dz0 * qx0;
    let nz0 = qz0 + dx0 * qy0 - dy0 * qx0 + dz0 * qw0;
    let inv0 = 1.0 / libm::sqrt((nw0 * nw0 + nx0 * nx0 + ny0 * ny0 + nz0 * nz0).max(1e-30));
    let (mut qw, mut qx, mut qy, mut qz) = (nw0 * inv0, nx0 * inv0, ny0 * inv0, nz0 * inv0);

    let quat_to_mat = |w: f64, x: f64, y: f64, z: f64| -> Mat3 {
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ]
    };
    for _ in 0..3 {
        let r = quat_to_mat(qw, qx, qy, qz);
        let r0 = [r[0][0], r[1][0], r[2][0]];
        let r1 = [r[0][1], r[1][1], r[2][1]];
        let r2 = [r[0][2], r[1][2], r[2][2]];
        let c0 = cross3(r0, a0);
        let c1 = cross3(r1, a1);
        let c2 = cross3(r2, a2);
        let num = [c0[0] + c1[0] + c2[0], c0[1] + c1[1] + c2[1], c0[2] + c1[2] + c2[2]];
        let den = (dot3(r0, a0) + dot3(r1, a1) + dot3(r2, a2)).abs() + 1e-18;
        let inv_den = 1.0 / den;
        let omega = [num[0] * inv_den, num[1] * inv_den, num[2] * inv_den];
        let w_len2 = dot3(omega, omega);
        if w_len2 < 1e-12 {
            return r;
        }
        let scale = if w_len2 > 1.0 { 0.5 / libm::sqrt(w_len2) } else { 0.5 };
        let (dx, dy, dz) = (omega[0] * scale, omega[1] * scale, omega[2] * scale);
        let nw = qw - dx * qx - dy * qy - dz * qz;
        let nx = qx + dx * qw + dy * qz - dz * qy;
        let ny = qy - dx * qz + dy * qw + dz * qx;
        let nz = qz + dx * qy - dy * qx + dz * qw;
        let inv = 1.0 / libm::sqrt((nw * nw + nx * nx + ny * ny + nz * nz).max(1e-30));
        qw = nw * inv;
        qx = nx * inv;
        qy = ny * inv;
        qz = nz * inv;
    }
    quat_to_mat(qw, qx, qy, qz)
}

#[inline(always)]
fn dot3_x2(a: [F64x2; 3], b: [F64x2; 3]) -> F64x2 {
    a[0].vmul(b[0]).vadd(a[1].vmul(b[1])).vadd(a[2].vmul(b[2]))
}

#[inline(always)]
fn cross3_x2(a: [F64x2; 3], b: [F64x2; 3]) -> [F64x2; 3] {
    [
        a[1].vmul(b[2]).vsub(a[2].vmul(b[1])),
        a[2].vmul(b[0]).vsub(a[0].vmul(b[2])),
        a[0].vmul(b[1]).vsub(a[1].vmul(b[0])),
    ]
}

#[inline(always)]
fn quat_to_mat_x2(w: F64x2, x: F64x2, y: F64x2, z: F64x2) -> [[F64x2; 3]; 3] {
    let one = F64x2::splat(1.0);
    let two = F64x2::splat(2.0);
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

#[inline(always)]
fn extract_mat_lanes(m: &[[F64x2; 3]; 3]) -> (Mat3, Mat3) {
    (
        [
            [m[0][0].lo(), m[0][1].lo(), m[0][2].lo()],
            [m[1][0].lo(), m[1][1].lo(), m[1][2].lo()],
            [m[2][0].lo(), m[2][1].lo(), m[2][2].lo()],
        ],
        [
            [m[0][0].hi(), m[0][1].hi(), m[0][2].hi()],
            [m[1][0].hi(), m[1][1].hi(), m[1][2].hi()],
            [m[2][0].hi(), m[2][1].hi(), m[2][2].hi()],
        ],
    )
}

#[inline(always)]
fn cayley_scale_x2(w_len2: F64x2, one: F64x2, half: F64x2, eps30: F64x2) -> F64x2 {
    let gt1 = w_len2.vgt(one);
    if gt1.movemask() == 0 {
        half
    } else {
        F64x2::vselect(gt1, half.vdiv(w_len2.vmax(eps30).vsqrt()), half)
    }
}

#[inline]
fn extract_so3_rotation_x2(
    a_m0: &Mat3,
    raw_cy0: f64,
    raw_sy0: f64,
    a_m1: &Mat3,
    raw_cy1: f64,
    raw_sy1: f64,
) -> (Mat3, Mat3) {
    let (cy0, sy0) = normalize_planar_seed(raw_cy0, raw_sy0);
    let (cy1, sy1) = normalize_planar_seed(raw_cy1, raw_sy1);
    let a0 = [
        F64x2::new(a_m0[0][0], a_m1[0][0]),
        F64x2::new(a_m0[1][0], a_m1[1][0]),
        F64x2::new(a_m0[2][0], a_m1[2][0]),
    ];
    let a1 = [
        F64x2::new(a_m0[0][1], a_m1[0][1]),
        F64x2::new(a_m0[1][1], a_m1[1][1]),
        F64x2::new(a_m0[2][1], a_m1[2][1]),
    ];
    let a2 = [
        F64x2::new(a_m0[0][2], a_m1[0][2]),
        F64x2::new(a_m0[1][2], a_m1[1][2]),
        F64x2::new(a_m0[2][2], a_m1[2][2]),
    ];
    let cy = F64x2::new(cy0, cy1);
    let sy = F64x2::new(sy0, sy1);
    let neg_sy = sy.vneg();
    let zero = F64x2::splat(0.0);
    let one = F64x2::splat(1.0);
    let half = F64x2::splat(0.5);
    let t0 = cy.vmul(a0[0]).vadd(sy.vmul(a0[1]));
    let t1 = neg_sy.vmul(a1[0]).vadd(cy.vmul(a1[1]));
    let t2 = a2[2];
    let b0_ok = t1
        .vadd(t2)
        .vge(zero)
        .vand(t0.vadd(t2).vge(zero))
        .vand(t0.vadd(t1).vge(zero));
    if b0_ok.movemask() != 3 {
        return (
            extract_so3_rotation(a_m0, raw_cy0, raw_sy0),
            extract_so3_rotation(a_m1, raw_cy1, raw_sy1),
        );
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
    let c0_0 = cross3_x2(r0, a0);
    let c1_0 = cross3_x2(r1, a1);
    let c2_0 = cross3_x2(r2, a2);
    let num0 = [
        c0_0[0].vadd(c1_0[0]).vadd(c2_0[0]),
        c0_0[1].vadd(c1_0[1]).vadd(c2_0[1]),
        c0_0[2].vadd(c1_0[2]).vadd(c2_0[2]),
    ];
    let den0 = tr_best.vabs().vadd(F64x2::splat(1e-18));
    let inv_den0 = one.vdiv(den0);
    let om0 = [
        num0[0].vmul(inv_den0),
        num0[1].vmul(inv_den0),
        num0[2].vmul(inv_den0),
    ];
    let w0_len2 = dot3_x2(om0, om0);
    let tol12 = F64x2::splat(1e-12);
    let early0 = w0_len2.vlt(tol12).movemask();
    if early0 != 0 {
        if early0 == 3 {
            return extract_mat_lanes(&r_init);
        }
        return (
            extract_so3_rotation(a_m0, raw_cy0, raw_sy0),
            extract_so3_rotation(a_m1, raw_cy1, raw_sy1),
        );
    }

    let half_c = half.vmul(one.vadd(cy)).vmax(zero).vsqrt();
    let half_s_abs = half.vmul(one.vsub(cy)).vmax(zero).vsqrt();
    let half_s = F64x2::vselect(sy.vge(zero), half_s_abs, half_s_abs.vneg());
    let (qw0, qx0, qy0, qz0) = (half_c, zero, zero, half_s);
    let eps30 = F64x2::splat(1e-30);
    let scale0 = cayley_scale_x2(w0_len2, one, half, eps30);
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
    let eps18 = F64x2::splat(1e-18);
    for _ in 0..3 {
        let r = quat_to_mat_x2(qw, qx, qy, qz);
        let rc0 = [r[0][0], r[1][0], r[2][0]];
        let rc1 = [r[0][1], r[1][1], r[2][1]];
        let rc2 = [r[0][2], r[1][2], r[2][2]];
        let c0 = cross3_x2(rc0, a0);
        let c1 = cross3_x2(rc1, a1);
        let c2 = cross3_x2(rc2, a2);
        let num = [
            c0[0].vadd(c1[0]).vadd(c2[0]),
            c0[1].vadd(c1[1]).vadd(c2[1]),
            c0[2].vadd(c1[2]).vadd(c2[2]),
        ];
        let den = dot3_x2(rc0, a0)
            .vadd(dot3_x2(rc1, a1))
            .vadd(dot3_x2(rc2, a2))
            .vabs()
            .vadd(eps18);
        let inv_den = one.vdiv(den);
        let omega = [
            num[0].vmul(inv_den),
            num[1].vmul(inv_den),
            num[2].vmul(inv_den),
        ];
        let w_len2 = dot3_x2(omega, omega);
        let early = w_len2.vlt(tol12).movemask();
        if early != 0 {
            if early == 3 {
                return extract_mat_lanes(&r);
            }
            let (m0, m1) = extract_mat_lanes(&r);
            return if (early & 1) != 0 {
                (m0, extract_so3_rotation(a_m1, raw_cy1, raw_sy1))
            } else {
                (extract_so3_rotation(a_m0, raw_cy0, raw_sy0), m1)
            };
        }
        let scale = cayley_scale_x2(w_len2, one, half, eps30);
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
    let r = quat_to_mat_x2(qw, qx, qy, qz);
    extract_mat_lanes(&r)
}

/// Add `scale * (n n^T)` into the 6 upper-triangular entries of a symmetric 3x3 mass tensor.
#[inline(always)]
fn mat3_add_outer_sym(m: &mut Mat3, n: [f64; 3], scale: f64) {
    let s0 = scale * n[0];
    let s1 = scale * n[1];
    m[0][0] += s0 * n[0];
    m[0][1] += s0 * n[1];
    m[0][2] += s0 * n[2];
    m[1][1] += s1 * n[1];
    m[1][2] += s1 * n[2];
    m[2][2] += scale * n[2] * n[2];
}

/// Analytical 6-cofactor symmetric positive-definite 3x3 inverse for unconditionally stable
/// XPBD mass tensors. Reads only the 6 upper-triangular entries of `m` and outputs a full symmetric `Mat3`.
#[inline(always)]
fn mat3_inv_sym(m: &Mat3) -> Mat3 {
    let m00 = m[0][0];
    let m01 = m[0][1];
    let m02 = m[0][2];
    let m11 = m[1][1];
    let m12 = m[1][2];
    let m22 = m[2][2];
    let c00 = m11 * m22 - m12 * m12;
    let c01 = m02 * m12 - m01 * m22;
    let c02 = m01 * m12 - m11 * m02;
    let det = m00 * c00 + m01 * c01 + m02 * c02;
    if !(det > 1e-30 && det.is_finite()) {
        return [[0.0; 3]; 3];
    }
    let inv = 1.0 / det;
    let c11 = m00 * m22 - m02 * m02;
    let c12 = m01 * m02 - m00 * m12;
    let c22 = m00 * m11 - m01 * m01;
    let a01 = c01 * inv;
    let a02 = c02 * inv;
    let a12 = c12 * inv;
    [
        [c00 * inv, a01, a02],
        [a01, c11 * inv, a12],
        [a02, a12, c22 * inv],
    ]
}

/// External physical environment context for 3D XPBD stepping.
#[derive(Clone, Copy, Debug)]
pub struct StepEnv {
    pub water: MediumProps,
    pub air: MediumProps,
    pub sea_level_m: f64,
    pub ground_z_m: f64,
    pub ground_mu: f64,
    pub gravity_ms2: f64,
    pub current: [f64; 3],
    pub wind: [f64; 3],
}

impl Default for StepEnv {
    fn default() -> Self {
        Self {
            water: MediumProps::water(),
            air: MediumProps::air(0.5),
            sea_level_m: 10.0,
            ground_z_m: -100.0,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current: [0.0; 3],
            wind: [0.0; 3],
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Mechanics {
    pub pos: Vec<[f64; 3]>,
    pub velocity: Vec<[f64; 3]>,
    pub mass: Vec<f64>,
    pub radii: Vec<f64>,
    pub lengths: Vec<f64>,
    pub rest_volumes: Vec<f64>,
    /// Last substep total ground normal force (N) for proprioception/mechanoreception.
    pub last_contact_normal_n: f64,
    /// Last substep total buoyant force (N).
    pub last_buoyancy_n: f64,
    /// True when a vertically grown pelagic body is rigidly oriented `(x,y,z)->(z,x,y)` into the
    /// horizontal swimming plane (zero mutation to developmental `Graph`).
    #[serde(default)]
    pub swim_pitched: bool,
    /// Last validated world-frame SO(3) body orientation so checkpoint save/restore preserves
    /// warm orientation bit-identically across unserialized `MechanicsCache` invalidation.
    #[serde(default)]
    pub cached_rot: Option<[[f64; 3]; 3]>,
    /// Diagnostic counts of substep guard entries, actual finite relative rescales (`> 0.025 m`),
    /// and non-finite recoveries (zero runtime physics impact).
    #[serde(skip)]
    pub substep_guard_entries: u64,
    #[serde(skip)]
    pub substep_clamp_count: u64,
    #[serde(skip)]
    pub substep_nonfinite_recoveries: u64,
    /// Cached L1-hot structural geometry & hinges (lazily boxed on first motile step so
    /// `Organism` stays compact and 1-node/static bodies allocate zero cache memory).
    #[serde(skip)]
    cache: Option<Box<MechanicsCache>>,
}

#[cold]
#[inline(never)]
fn maybe_clamp_substep_rel_cold(
    guard_entries: &mut u64,
    clamp_count: &mut u64,
    nonfinite_count: &mut u64,
    pos: &mut [[f64; 3]],
    old_pos: &[[f64; 3]],
    vel: &mut [[f64; 3]],
    nodes: &[HotNode],
    inv_mt: f64,
    inv_h: f64,
) -> bool {
    let n = pos.len();
    let mut dx_cm = [0.0f64; 3];
    for i in 0..n {
        let p = pos[i];
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            clamp_substep_rel_cold(
                guard_entries,
                clamp_count,
                nonfinite_count,
                pos,
                old_pos,
                vel,
                nodes,
                inv_mt,
                inv_h,
            );
            return true;
        }
        let mi = nodes[i].mi;
        dx_cm[0] += mi * (p[0] - old_pos[i][0]);
        dx_cm[1] += mi * (p[1] - old_pos[i][1]);
        dx_cm[2] += mi * (p[2] - old_pos[i][2]);
    }
    dx_cm = [dx_cm[0] * inv_mt, dx_cm[1] * inv_mt, dx_cm[2] * inv_mt];
    const MAX_REL_STEP2: f64 = 0.025 * 0.025;
    for i in 0..n {
        let rx = (pos[i][0] - old_pos[i][0]) - dx_cm[0];
        let ry = (pos[i][1] - old_pos[i][1]) - dx_cm[1];
        let rz = (pos[i][2] - old_pos[i][2]) - dx_cm[2];
        if !(rx * rx + ry * ry + rz * rz <= MAX_REL_STEP2) {
            clamp_substep_rel_cold(
                guard_entries,
                clamp_count,
                nonfinite_count,
                pos,
                old_pos,
                vel,
                nodes,
                inv_mt,
                inv_h,
            );
            return true;
        }
    }
    false
}

#[cold]
#[inline(never)]
fn clamp_substep_rel_cold(
    guard_entries: &mut u64,
    clamp_count: &mut u64,
    nonfinite_count: &mut u64,
    pos: &mut [[f64; 3]],
    old_pos: &[[f64; 3]],
    vel: &mut [[f64; 3]],
    nodes: &[HotNode],
    inv_mt: f64,
    inv_h: f64,
) {
    *guard_entries = guard_entries.saturating_add(1);
    let n = pos.len();
    let mut all_ok = true;
    let mut dx_cm = [0.0f64; 3];
    for i in 0..n {
        let p = pos[i];
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            all_ok = false;
            break;
        }
        let mi = nodes[i].mi;
        dx_cm[0] += mi * (p[0] - old_pos[i][0]);
        dx_cm[1] += mi * (p[1] - old_pos[i][1]);
        dx_cm[2] += mi * (p[2] - old_pos[i][2]);
    }
    if !all_ok {
        *nonfinite_count = nonfinite_count.saturating_add(1);
        *clamp_count = clamp_count.saturating_add(1);
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut cz = 0.0;
        let mut cnt = 0usize;
        for p in old_pos.iter() {
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                cx += p[0];
                cy += p[1];
                cz += p[2];
                cnt += 1;
            }
        }
        let fallback = if cnt > 0 {
            let inv = 1.0 / (cnt as f64);
            [cx * inv, cy * inv, cz * inv]
        } else {
            [0.0; 3]
        };
        for i in 0..n {
            let op = old_pos[i];
            pos[i] = if op[0].is_finite() && op[1].is_finite() && op[2].is_finite() {
                op
            } else {
                fallback
            };
            vel[i] = [0.0; 3];
        }
        return;
    }
    dx_cm = [dx_cm[0] * inv_mt, dx_cm[1] * inv_mt, dx_cm[2] * inv_mt];
    let mut max_rel2 = 0.0f64;
    for i in 0..n {
        let rx = (pos[i][0] - old_pos[i][0]) - dx_cm[0];
        let ry = (pos[i][1] - old_pos[i][1]) - dx_cm[1];
        let rz = (pos[i][2] - old_pos[i][2]) - dx_cm[2];
        let r2 = rx * rx + ry * ry + rz * rz;
        if r2 > max_rel2 {
            max_rel2 = r2;
        }
    }
    const MAX_REL_STEP: f64 = 0.025;
    if max_rel2 > MAX_REL_STEP * MAX_REL_STEP {
        *clamp_count = clamp_count.saturating_add(1);
        let s = MAX_REL_STEP / libm::sqrt(max_rel2);
        for i in 0..n {
            let rx = (pos[i][0] - old_pos[i][0]) - dx_cm[0];
            let ry = (pos[i][1] - old_pos[i][1]) - dx_cm[1];
            let rz = (pos[i][2] - old_pos[i][2]) - dx_cm[2];
            pos[i][0] = old_pos[i][0] + dx_cm[0] + s * rx;
            pos[i][1] = old_pos[i][1] + dx_cm[1] + s * ry;
            pos[i][2] = old_pos[i][2] + dx_cm[2] + s * rz;
        }
        for i in 0..n {
            vel[i] = [
                (pos[i][0] - old_pos[i][0]) * inv_h,
                (pos[i][1] - old_pos[i][1]) * inv_h,
                (pos[i][2] - old_pos[i][2]) * inv_h,
            ];
        }
    }
}

impl Mechanics {
    /// Invalidate cached biomechanics topology so external structural graph edits trigger a clean rebuild.
    #[inline]
    pub fn invalidate_cache(&mut self) {
        self.cache = None;
    }

    /// Preserve surviving 3D node positions/velocities/masses across `Graph::sever_edge_with_map`
    /// without resetting the articulated body back to planar default. Returns surviving active node count.
    pub fn remap_survivors(&mut self, remap: &[Option<u8>]) -> usize {
        if self.pos.is_empty() {
            self.cache = None;
            self.cached_rot = None;
            return remap.iter().filter(|s| s.is_some()).count().max(1);
        }
        let active_old = self.pos.len();
        let mut pairs: Vec<(usize, u8)> = Vec::with_capacity(active_old);
        for (old_i, slot) in remap.iter().enumerate().take(active_old) {
            if let Some(new_i) = slot {
                pairs.push((old_i, *new_i));
            }
        }
        pairs.sort_by_key(|&(_, ni)| ni);
        let keep = pairs.len();
        let mut new_pos = Vec::with_capacity(keep);
        let mut new_vel = Vec::with_capacity(keep);
        let mut new_mass = Vec::with_capacity(keep);
        let mut new_radii = Vec::with_capacity(keep);
        let mut new_lengths = Vec::with_capacity(keep);
        let mut new_vols = Vec::with_capacity(keep);
        for (old_i, _) in pairs {
            new_pos.push(self.pos[old_i]);
            new_vel.push(self.velocity.get(old_i).copied().unwrap_or([0.0; 3]));
            new_mass.push(self.mass.get(old_i).copied().unwrap_or(1e-6));
            new_radii.push(self.radii.get(old_i).copied().unwrap_or(0.004));
            new_lengths.push(self.lengths.get(old_i).copied().unwrap_or(0.0));
            if old_i < self.rest_volumes.len() {
                new_vols.push(self.rest_volumes[old_i]);
            }
        }
        self.pos = new_pos;
        self.velocity = new_vel;
        self.mass = new_mass;
        self.radii = new_radii;
        self.lengths = new_lengths;
        self.rest_volumes = new_vols;
        self.cache = None;
        self.cached_rot = None;
        keep.max(1)
    }

    /// Refresh per-node masses, radii, rest lengths, and rest volumes from `g` after in-place
    /// graph edits (such as wound regeneration) and invalidate the structural XPBD cache.
    pub fn sync_node_masses(&mut self, g: &Graph) {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n == 0 {
            self.cache = None;
            self.cached_rot = None;
            return;
        }
        self.mass.resize(n, 1e-6);
        self.radii.resize(n, 0.004);
        self.lengths.resize(n, 0.0);
        self.rest_volumes.resize(n, 0.0);
        for i in 0..n {
            let node = &g.nodes[i];
            let vol = (4.0 / 3.0)
                * std::f64::consts::PI
                * node.radius_m
                * node.radius_m
                * node.radius_m;
            let density = tissue_density_kg_m3(&node.tissue, node.mineral);
            self.mass[i] = (density * vol).max(1e-12);
            let is_hydro = i > 0 && node.tissue[tissue::HYDRO] > 0.20 && node.mineral < 0.08;
            if !is_hydro
                || !(self.radii[i].is_finite()
                    && self.radii[i] >= 0.5 * node.radius_m
                    && self.radii[i] <= 1.8 * node.radius_m)
            {
                self.radii[i] = node.radius_m;
            }
            let length = if let Some(p) = node.parent {
                let pi = usize::from(p);
                if pi < n {
                    let rn = self.rest_pos(g, i);
                    let rp = self.rest_pos(g, pi);
                    let d = sub3(rn, rp);
                    libm::sqrt(dot3(d, d))
                } else {
                    0.0
                }
            } else {
                0.0
            };
            self.lengths[i] = length;
            self.rest_volumes[i] =
                std::f64::consts::PI * node.radius_m * node.radius_m * length.max(node.radius_m);
        }
        self.cache = None;
        self.cached_rot = None;
    }

    #[inline]
    fn rest_pos(&self, g: &Graph, idx: usize) -> [f64; 3] {
        swim_frame_vec(g.nodes[idx].rest, self.swim_pitched)
    }

    pub fn from_graph(graph: &Graph, offset: [f64; 3]) -> Self {
        let mut m = Self::default();
        for _ in 0..graph.nodes.len() {
            m.append(graph, offset);
        }
        m
    }

    pub fn append(&mut self, graph: &Graph, offset: [f64; 3]) {
        self.append_with_yaw(graph, offset, 0.0);
    }

    /// Append the next developmental node, attaching its rest offset rotated by the body's current
    /// planar yaw `yaw` (rad about +z) so newly grown segments sprout in the live body frame.
    pub fn append_with_yaw(&mut self, graph: &Graph, offset: [f64; 3], yaw: f64) {
        let index = self.pos.len();
        if index >= graph.nodes.len() {
            return;
        }
        let node = graph.nodes[index];
        let (cy, sy) = (libm::cos(yaw), libm::sin(yaw));
        let (position, velocity, length) = match node.parent {
            Some(p) => {
                let p = usize::from(p);
                let rn = self.rest_pos(graph, index);
                let rp = self.rest_pos(graph, p);
                let delta = std::array::from_fn::<_, 3, _>(|d| rn[d] - rp[d]);
                let rot = [cy * delta[0] - sy * delta[1], sy * delta[0] + cy * delta[1], delta[2]];
                let p_pos = self.pos.get(p).copied().unwrap_or(offset);
                let p_vel = self.velocity.get(p).copied().unwrap_or([0.0; 3]);
                (
                    std::array::from_fn(|d| p_pos[d] + rot[d]),
                    p_vel,
                    libm::sqrt(dot3(delta, delta)),
                )
            }
            None => (offset, [0.0; 3], 0.0),
        };
        let vol = (4.0 / 3.0) * std::f64::consts::PI * node.radius_m * node.radius_m * node.radius_m;
        let density = tissue_density_kg_m3(&node.tissue, node.mineral);
        self.pos.push(position);
        self.velocity.push(velocity);
        self.mass.push((density * vol).max(1e-12));
        self.radii.push(node.radius_m);
        self.lengths.push(length);
        let seg_vol = std::f64::consts::PI * node.radius_m * node.radius_m * length.max(node.radius_m);
        self.rest_volumes.push(seg_vol);
        self.cached_rot = None;
    }

    pub fn total_mass(&self) -> f64 {
        self.mass.iter().sum()
    }

    pub fn center(&self) -> [f64; 3] {
        let total = self.total_mass();
        if total <= 1e-18 {
            return [0.0; 3];
        }
        std::array::from_fn(|d| {
            self.mass
                .iter()
                .zip(&self.pos)
                .map(|(m, p)| m * p[d])
                .sum::<f64>()
                / total
        })
    }

    pub fn com_velocity(&self) -> [f64; 3] {
        let total = self.total_mass();
        if total <= 1e-18 {
            return [0.0; 3];
        }
        std::array::from_fn(|d| {
            self.mass
                .iter()
                .zip(&self.velocity)
                .map(|(m, v)| m * v[d])
                .sum::<f64>()
                / total
        })
    }

    /// 2D mass-weighted Procrustes/Kabsch yaw (rad about +z) of the deformed body relative to its
    /// developmental rest coordinates: `atan2(S_s, S_c)` with
    /// `S_c = sum m (r_x c_x + r_y c_y)`, `S_s = sum m (r_x c_y - r_y c_x)` over centered coordinates.
    /// Returns `None` when the body has no planar extent (1 node or a purely vertical stalk).
    pub fn planar_yaw(&self, g: &Graph) -> Option<f64> {
        let n = self.pos.len().min(g.nodes.len()).min(self.mass.len());
        if n < 2 {
            return None;
        }
        let mut mt = 0.0;
        let mut rc = [0.0; 2];
        let mut cc = [0.0; 2];
        for i in 0..n {
            let m = self.mass[i];
            let r = self.rest_pos(g, i);
            mt += m;
            rc[0] += m * r[0];
            rc[1] += m * r[1];
            cc[0] += m * self.pos[i][0];
            cc[1] += m * self.pos[i][1];
        }
        if mt <= 1e-18 {
            return None;
        }
        rc = [rc[0] / mt, rc[1] / mt];
        cc = [cc[0] / mt, cc[1] / mt];
        let (mut s_c, mut s_s, mut inertia) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let m = self.mass[i];
            let r = self.rest_pos(g, i);
            let rx = r[0] - rc[0];
            let ry = r[1] - rc[1];
            let cx = self.pos[i][0] - cc[0];
            let cy = self.pos[i][1] - cc[1];
            s_c += m * (rx * cx + ry * cy);
            s_s += m * (rx * cy - ry * cx);
            inertia += m * (rx * rx + ry * ry);
        }
        if inertia <= 1e-24 || s_c * s_c + s_s * s_s <= 1e-12 * inertia * inertia {
            return None;
        }
        Some(libm::atan2(s_s, s_c))
    }

    /// Rest-frame "nose" bearing (rad): direction from the mass-weighted rest centroid toward the
    /// zygote root node. CPG waves travel root -> distal, so slender-body thrust drives the body
    /// root-first. Returns `0.0` (+x) when the root sits on the centroid (radial bodies).
    pub fn rest_forward_angle(&self, g: &Graph) -> f64 {
        let n = self.pos.len().min(g.nodes.len()).min(self.mass.len());
        if n < 2 {
            return 0.0;
        }
        let mut mt = 0.0;
        let mut rc = [0.0; 2];
        for i in 0..n {
            let m = self.mass[i];
            let r = self.rest_pos(g, i);
            mt += m;
            rc[0] += m * r[0];
            rc[1] += m * r[1];
        }
        if mt <= 1e-18 {
            return 0.0;
        }
        let r0 = self.rest_pos(g, 0);
        let vx = r0[0] - rc[0] / mt;
        let vy = r0[1] - rc[1] / mt;
        if vx * vx + vy * vy < 1e-14 {
            return 0.0;
        }
        libm::atan2(vy, vx)
    }

    /// Rigidly translate every node (used when the organism frame wraps across a cell boundary).
    pub fn translate(&mut self, d: [f64; 3]) {
        for p in &mut self.pos {
            for k in 0..3 {
                p[k] += d[k];
            }
        }
    }

    /// Rigidly rotate positions and velocities by `angle` about the vertical axis through the COM.
    pub fn rotate_about_center_z(&mut self, angle: f64) {
        let c = self.center();
        let (ca, sa) = (libm::cos(angle), libm::sin(angle));
        for p in &mut self.pos {
            let dx = p[0] - c[0];
            let dy = p[1] - c[1];
            p[0] = c[0] + ca * dx - sa * dy;
            p[1] = c[1] + sa * dx + ca * dy;
        }
        for v in &mut self.velocity {
            let (vx, vy) = (v[0], v[1]);
            v[0] = ca * vx - sa * vy;
            v[1] = sa * vx + ca * vy;
        }
        if let Some(c) = &mut self.cache {
            c.yaw_valid = false;
        }
        self.cached_rot = None;
    }

    /// Set every node velocity (e.g. co-moving with the ambient current at construction).
    pub fn set_velocity_all(&mut self, v: [f64; 3]) {
        for x in &mut self.velocity {
            *x = v;
        }
    }

    fn ensure_legged_cache(&mut self, g: &Graph, n: usize) {
        let pitched = self.swim_pitched;
        self.ensure_cache(g, n);
        if let Some(cache) = self.cache.as_deref_mut() {
            if cache.legged.is_none() {
                cache.legged = Some(Box::new(Self::build_legged_cache(g, n, cache.rest_fwd, pitched)));
            }
        }
    }

    /// Rigidly orient a freshly built legged walker so anatomical `e_up` points along `+Z`
    /// and anatomical `e_fwd` points along `heading_rad` in the XY plane.
    pub fn align_legged_upright(&mut self, g: &Graph, heading_rad: f64) {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n < 5 {
            let fwd = self.cached_rest_forward_angle(g);
            self.rotate_about_center_z(heading_rad - fwd);
            return;
        }
        self.ensure_legged_cache(g, n);
        let axes = self
            .cache
            .as_deref()
            .and_then(|c| c.legged.as_deref())
            .filter(|lc| lc.active_gait)
            .map(|lc| (lc.e_fwd, lc.e_up));
        let Some((raw_fwd, raw_up)) = axes else {
            let fwd = self.cached_rest_forward_angle(g);
            self.rotate_about_center_z(heading_rad - fwd);
            return;
        };
        let e_fwd = norm3_or(raw_fwd, [1.0, 0.0, 0.0]);
        let up_fb = if e_fwd[2].abs() > 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let up_ortho = sub3(raw_up, scale3(e_fwd, dot3(raw_up, e_fwd)));
        let e_up0 = norm3_or(
            up_ortho,
            norm3_or(sub3(up_fb, scale3(e_fwd, dot3(up_fb, e_fwd))), [0.0, 1.0, 0.0]),
        );
        let e_lat = norm3_or(cross3(e_up0, e_fwd), [0.0, 1.0, 0.0]);
        let e_up = norm3_or(cross3(e_fwd, e_lat), [0.0, 0.0, 1.0]);

        let (ch, sh) = (libm::cos(heading_rad), libm::sin(heading_rad));
        let t_fwd = [ch, sh, 0.0];
        let t_lat = [-sh, ch, 0.0];
        let t_up = [0.0, 0.0, 1.0];

        let c = self.center();
        let rot = |v: [f64; 3]| -> [f64; 3] {
            let cf = dot3(v, e_fwd);
            let cl = dot3(v, e_lat);
            let cu = dot3(v, e_up);
            add3(add3(scale3(t_fwd, cf), scale3(t_lat, cl)), scale3(t_up, cu))
        };
        for p in &mut self.pos {
            *p = add3(c, rot(sub3(*p, c)));
        }
        for v in &mut self.velocity {
            *v = rot(*v);
        }
        if let Some(cache) = self.cache.as_deref_mut() {
            cache.yaw_valid = false;
            cache.last_yaw = None;
        }
        self.cached_rot = None;
    }

    fn legged_world_heading_cached(pos: &[[f64; 3]], n: usize, lc: &LeggedCache) -> Option<f64> {
        if !lc.active_gait {
            return None;
        }
        let (ia, ib, ic) = (
            usize::from(lc.a_anc),
            usize::from(lc.b_anc),
            usize::from(lc.c_anc),
        );
        if ia >= n || ib >= n || ic >= n || lc.rest_pos.len() <= ia.max(ib).max(ic) {
            return None;
        }
        let ra = lc.rest_pos[ia];
        let rb = lc.rest_pos[ib];
        let rc = lc.rest_pos[ic];
        let rab = sub3(rb, ra);
        let rac = sub3(rc, ra);
        let rab2 = dot3(rab, rab);
        if rab2 <= 1e-20 {
            return None;
        }
        let ru = scale3(rab, 1.0 / libm::sqrt(rab2));
        let rn_raw = cross3(ru, rac);
        let rn2 = dot3(rn_raw, rn_raw);
        if rn2 <= 1e-20 {
            return None;
        }
        let rn = scale3(rn_raw, 1.0 / libm::sqrt(rn2));
        let rw = cross3(rn, ru);

        let cu = dot3(lc.e_fwd, ru);
        let cw = dot3(lc.e_fwd, rw);
        let cn = dot3(lc.e_fwd, rn);

        let pa = pos[ia];
        let pb = pos[ib];
        let pc = pos[ic];
        let pab = sub3(pb, pa);
        let pac = sub3(pc, pa);
        let pab2 = dot3(pab, pab);
        if pab2 <= 1e-20 {
            return None;
        }
        let pu = scale3(pab, 1.0 / libm::sqrt(pab2));
        let pn_raw = cross3(pu, pac);
        let pn2 = dot3(pn_raw, pn_raw);
        if pn2 <= 1e-20 {
            return None;
        }
        let pn = scale3(pn_raw, 1.0 / libm::sqrt(pn2));
        let pw = cross3(pn, pu);

        let w_fwd = add3(add3(scale3(pu, cu), scale3(pw, cw)), scale3(pn, cn));
        if w_fwd[0] * w_fwd[0] + w_fwd[1] * w_fwd[1] <= 1e-12 {
            return None;
        }
        Some(libm::atan2(w_fwd[1], w_fwd[0]).rem_euclid(std::f64::consts::TAU))
    }

    /// Exact world XY heading (radians in `[0, TAU)`) of anatomical `e_fwd` inferred from the
    /// live anchor triangle `(a_anc, b_anc, c_anc)` for an active legged walker.
    pub fn legged_world_heading(&mut self, g: &Graph) -> Option<f64> {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n < 5 {
            return None;
        }
        self.ensure_legged_cache(g, n);
        let lc = self.cache.as_deref()?.legged.as_deref()?;
        Self::legged_world_heading_cached(&self.pos, n, lc)
    }

    /// Ensure the split hot/cold structural cache matches `(n, self.swim_pitched, g)`.
    /// Hit path checks inline `key` at offset `+0x00` with zero stack spills (`__chkstk`);
    /// cache misses call outlined `#[cold] #[inline(never)] rebuild_cache`.
    #[inline(always)]
    fn ensure_cache(&mut self, g: &Graph, n: usize) {
        if n == 0 {
            return;
        }
        let key = CacheKey {
            n: n as u8,
            swim_pitched: self.swim_pitched,
            revision: g.revision,
            nodes_len: g.nodes.len().min(u16::MAX as usize) as u16,
            edges_len: g.edges.len().min(u16::MAX as usize) as u16,
            webs_len: g.webs.len().min(u16::MAX as usize) as u16,
        };
        if let Some(c) = self.cache.as_deref() {
            if c.key == key {
                return;
            }
        }
        self.rebuild_cache(g, n, key);
    }

    #[cold]
    #[inline(never)]
    fn rebuild_cache(&mut self, g: &Graph, n: usize, key: CacheKey) {
        let rest_fwd = self.rest_forward_angle(g);
        let swim_pitched = self.swim_pitched;
        let c: &mut MechanicsCache = self
            .cache
            .get_or_insert_with(|| Box::new(MechanicsCache::default()))
            .as_mut();
        c.key = key;
        c.n = n;
        c.n_hinges = 0;
        c.n_struts = 0;
        c.n_webs = 0;
        c.any_hydro = false;
        c.has_3d_rest = false;
        c.has_hub_edges = false;
        c.has_jacobi_hinges = false;
        c.has_lateral_feet = false;
        c.rest_fwd = rest_fwd;
        c.rest_fwd_cs = [libm::cos(rest_fwd), libm::sin(rest_fwd)];
        c.curv_scale = 1.0;
        c.turn_sign = 1.0;
        c.yaw_valid = false;
        c.last_yaw = None;
        c.last_cy = 1.0;
        c.last_sy = 0.0;
        c.last_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        c.fluid_key = (u64::MAX, u64::MAX);
        c.max_r0 = 0.0;
        c.topo_sig = 0;
        c.pair_key_base = u32::MAX;
        c.legged = None;
        c.hot_nodes_overflow.clear();
        c.cold_nodes_overflow.clear();
        c.hot_hinges_overflow.clear();
        c.hinge_meta_overflow.clear();
        c.struts_overflow.clear();
        c.webs_overflow.clear();
        if n <= INLINE_NODES {
            for hn in &mut c.hot_nodes_inline[..n] {
                *hn = HotNode::default();
            }
            for cn in &mut c.cold_nodes_inline[..n] {
                *cn = ColdNode::default();
            }
        } else {
            c.hot_nodes_overflow.resize(n, HotNode::default());
            c.cold_nodes_overflow.resize(n, ColdNode::default());
        }

        let mut mt = 0.0;
        let mut rc3 = [0.0; 3];
        let mut any_hydro = false;
        let mut child_count = [0u8; MAX_NODES];
        {
            let (hot_nodes, cold_nodes) = if c.n <= INLINE_NODES {
                (&mut c.hot_nodes_inline[..n], &mut c.cold_nodes_inline[..n])
            } else {
                (&mut c.hot_nodes_overflow[..n], &mut c.cold_nodes_overflow[..n])
            };
            for i in 0..n {
                let gn = &g.nodes[i];
                let p = gn.parent.filter(|&p| usize::from(p) < n).unwrap_or(255);
                let hydro = i > 0 && gn.tissue[tissue::HYDRO] > 0.20 && gn.mineral < 0.08;
                if hydro {
                    any_hydro = true;
                }
                let mi = self.mass[i];
                let rest_len = self.lengths[i];
                hot_nodes[i].parent = p;
                hot_nodes[i].cpg_slot = gn.level % 8;
                hot_nodes[i].is_hydro = hydro;
                hot_nodes[i].mi = mi;
                hot_nodes[i].edge_jacobi_w = 1.0;

                cold_nodes[i].level_sign = if gn.level % 2 == 0 { -1.0 } else { 1.0 };
                cold_nodes[i].rest_axis = swim_frame_vec(gn.axis, swim_pitched);
                cold_nodes[i].vol_m3 = (4.0 / 3.0)
                    * std::f64::consts::PI
                    * gn.radius_m
                    * gn.radius_m
                    * gn.radius_m;
                cold_nodes[i].rest_len = rest_len;
                cold_nodes[i].r0 = gn.radius_m;
                if p != 255 {
                    let pi = usize::from(p);
                    child_count[pi] = child_count[pi].saturating_add(1);
                    let half = 0.5 * rest_len;
                    cold_nodes[i].seg_len += half;
                    cold_nodes[pi].seg_len += half;
                }
                let r = swim_frame_vec(gn.rest, swim_pitched);
                mt += mi;
                rc3[0] += mi * r[0];
                rc3[1] += mi * r[1];
                rc3[2] += mi * r[2];
            }
            let mut has_hub_edges = false;
            for i in 0..n {
                let p = hot_nodes[i].parent;
                if p != 255 {
                    let pi = usize::from(p);
                    let cc = child_count[pi];
                    let deg_p = usize::from(cc) + usize::from(hot_nodes[pi].parent != 255);
                    let deg_i = usize::from(child_count[i]) + 1;
                    let max_d = deg_p.max(deg_i);
                    if cc >= 2 || child_count[i] >= 2 {
                        hot_nodes[i].edge_jacobi_w = (0.85 / (max_d.max(2) as f64)).clamp(0.10, 0.50);
                        has_hub_edges = true;
                    }
                }
            }
            c.has_hub_edges = has_hub_edges;
        }
        if n >= 5 {
            let mut foot_count = 0usize;
            for i in 1..n {
                if child_count[i] == 0 && g.nodes[i].morphogen[1].abs() >= 0.25 {
                    let mut cur = i;
                    let mut steps = 0usize;
                    while let Some(p) = g.nodes[cur].parent {
                        let pi = usize::from(p);
                        if pi >= n || steps >= n {
                            break;
                        }
                        steps += 1;
                        if g.nodes[pi].morphogen[1].abs() < 0.15 {
                            foot_count += 1;
                            break;
                        }
                        cur = pi;
                    }
                    if foot_count >= 2 {
                        c.has_lateral_feet = true;
                        break;
                    }
                }
            }
        }
        c.any_hydro = any_hydro;
        c.inv_total_mass = if mt > 1e-18 { 1.0 / mt } else { 0.0 };
        let rc = if mt > 1e-18 {
            [rc3[0] / mt, rc3[1] / mt]
        } else {
            [0.0, 0.0]
        };
        if mt > 1e-18 && n >= 2 {
            rc3 = [rc3[0] / mt, rc3[1] / mt, rc3[2] / mt];
            let mut inertia = 0.0;
            let mut has_3d_rest = false;
            let (hot_nodes, cold_nodes) = if c.n <= INLINE_NODES {
                (&c.hot_nodes_inline[..n], &mut c.cold_nodes_inline[..n])
            } else {
                (&c.hot_nodes_overflow[..n], &mut c.cold_nodes_overflow[..n])
            };
            for i in 0..n {
                let mi = hot_nodes[i].mi;
                let r = swim_frame_vec(g.nodes[i].rest, swim_pitched);
                let rx = r[0] - rc3[0];
                let ry = r[1] - rc3[1];
                let rz = r[2] - rc3[2];
                if (mi * rz).abs() > 1e-12 {
                    has_3d_rest = true;
                }
                inertia += mi * (rx * rx + ry * ry);
                cold_nodes[i].m_rest_xyz = [mi * rx, mi * ry, mi * rz];
            }
            c.has_3d_rest = has_3d_rest;
            c.has_planar_extent = inertia > 1e-24;
            c.rest_inertia_sq_tol = 1e-12 * inertia * inertia;
        } else {
            c.has_3d_rest = false;
            c.has_planar_extent = false;
            c.rest_inertia_sq_tol = 0.0;
        }

        {
            let cold_nodes = c.cold_nodes_slice_mut();
            for i in 0..n {
                let r = cold_nodes[i].r0;
                let l_seg = cold_nodes[i].seg_len.max(2.0 * r);
                let slender = (libm::log((2.0 * l_seg / r.max(1e-12)).max(1.5)) + 0.5).max(1.0);
                cold_nodes[i].log_2l_r0 =
                    libm::log((2.0 * cold_nodes[i].seg_len / r.max(1e-12)).max(1e-9));
                cold_nodes[i].c_par_per_mu = 2.0 * std::f64::consts::PI * l_seg / slender;
                cold_nodes[i].cyl_added_per_rho = 0.5 * std::f64::consts::PI * r * r * l_seg;
                cold_nodes[i].area = 2.0 * r * l_seg;
            }
        }

        if n >= 3 {
            let mut d_body = swim_frame_vec(rest_body_axis(g, n), swim_pitched);
            // Check whether rest centroid coincides with root (perfectly centered planar radial star).
            let r0_raw = g.nodes[0].rest;
            let mut c_raw = [0.0; 3];
            for node in g.nodes.iter().take(n) {
                for d in 0..3 {
                    c_raw[d] += node.rest[d] - r0_raw[d];
                }
            }
            let centered_star = dot3(c_raw, c_raw) < 1e-24;
            let mut root_hub_axis: Option<[f64; 3]> = None;

            let push = |a: usize,
                        b: usize,
                        cc: usize,
                        is_root_ring: bool,
                        ring_axis: Option<[f64; 3]>,
                        chain_axis: [f64; 3],
                        dst: &mut MechanicsCache| {
                if dst.n_hinges >= MAX_HINGES {
                    return;
                }
                let ra_pos = swim_frame_vec(g.nodes[a].rest, swim_pitched);
                let rb_pos = swim_frame_vec(g.nodes[b].rest, swim_pitched);
                let rc_pos = swim_frame_vec(g.nodes[cc].rest, swim_pitched);
                let res = if let Some(ha) = ring_axis {
                    rest_hinge_ring(ra_pos, rb_pos, rc_pos, ha)
                } else {
                    rest_hinge(ra_pos, rb_pos, rc_pos, chain_axis)
                };
                if let Some((n_ref, mut phi_rest)) = res {
                    let mid_xy = [
                        0.5 * (rb_pos[0] + rc_pos[0]) - rc[0],
                        0.5 * (rb_pos[1] + rc_pos[1]) - rc[1],
                    ];
                    let unsigned_3d = is_root_ring || phi_rest.abs() >= 0.65;
                    if unsigned_3d {
                        let ur = sub3(rb_pos, ra_pos);
                        let vr = sub3(rc_pos, rb_pos);
                        let wr = cross3(ur, vr);
                        let prod_len = libm::sqrt(dot3(ur, ur) * dot3(vr, vr));
                        let exact = fast_atan2_pos(libm::sqrt(dot3(wr, wr)), prod_len, dot3(ur, vr));
                        phi_rest = if phi_rest < 0.0 { -exact } else { exact };
                    }
                    let phi_abs = phi_rest.abs();
                    let safe_gain = if unsigned_3d {
                        (phi_abs - 0.18)
                            .min(std::f64::consts::PI - 0.18 - phi_abs)
                            .max(0.0)
                            .min(BEND_GAIN)
                    } else {
                        BEND_GAIN
                    };
                    let init_target = if unsigned_3d {
                        phi_abs
                    } else {
                        phi_rest.clamp(-std::f64::consts::PI + 0.30, std::f64::consts::PI - 0.30)
                    };
                    let p0 = phi_rest.abs();
                    dst.push_hinge(
                        HotHinge {
                            n_active: n_ref,
                            target: init_target,
                            jacobi_w: 1.0,
                            a: a as u8,
                            b: b as u8,
                            c: cc as u8,
                            b_cpg_slot: g.nodes[b].level % 8,
                            unsigned_3d,
                            is_root_ring,
                        },
                        HingeMeta {
                            n_ref,
                            phi_rest,
                            mid_xy,
                            lat_arm: 0.0,
                            bend_gain: safe_gain,
                            p0,
                            lo: p0.min(0.18),
                            hi: p0.max(std::f64::consts::PI - 0.18),
                            yaw_align: n_ref[2],
                        },
                    );
                }
            };

            // Material-frame azimuth-sorted cyclic root-hub hinges: 0 for m < 2, 1 for m == 2,
            // closed cyclic ring of m hinges `(ch[k], b, ch[(k + 1) % m])` for m >= 3.
            for b in 0..n {
                if g.nodes[b].parent.is_some() {
                    continue;
                }
                let mut ch = [0usize; MAX_NODES];
                let mut m = 0usize;
                for cc in 0..n {
                    if cc != b && g.nodes[cc].parent == Some(b as u8) {
                        ch[m] = cc;
                        m += 1;
                    }
                }
                if m < 2 {
                    continue;
                }
                let rb = swim_frame_vec(g.nodes[b].rest, swim_pitched);
                let mut c_sum = [0.0; 3];
                let mut dirs = [[0.0; 3]; MAX_NODES];
                for idx_k in 0..m {
                    let d = sub3(swim_frame_vec(g.nodes[ch[idx_k]].rest, swim_pitched), rb);
                    let dn = libm::sqrt(dot3(d, d));
                    if dn > 1e-12 {
                        let u = [d[0] / dn, d[1] / dn, d[2] / dn];
                        dirs[idx_k] = u;
                        c_sum[0] += u[0];
                        c_sum[1] += u[1];
                        c_sum[2] += u[2];
                    }
                }
                let c_len = libm::sqrt(dot3(c_sum, c_sum));
                let hub_axis = if c_len > 0.15 * m as f64 {
                    [c_sum[0] / c_len, c_sum[1] / c_len, c_sum[2] / c_len]
                } else {
                    let mut best_cr = d_body;
                    let mut best_n2 = 0.0f64;
                    for k1 in 0..m {
                        for k2 in (k1 + 1)..m {
                            let cr = cross3(dirs[k1], dirs[k2]);
                            let n2 = dot3(cr, cr);
                            if n2 > best_n2 {
                                best_n2 = n2;
                                best_cr = cr;
                            }
                        }
                    }
                    if best_n2 > 1e-12 {
                        let inv = 1.0 / libm::sqrt(best_n2);
                        [best_cr[0] * inv, best_cr[1] * inv, best_cr[2] * inv]
                    } else {
                        d_body
                    }
                };
                if root_hub_axis.is_none() {
                    root_hub_axis = Some(hub_axis);
                }
                let ref_v = if hub_axis[2].abs() < 0.85 {
                    [0.0, 0.0, 1.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let bx_raw = cross3(ref_v, hub_axis);
                let bx_n = libm::sqrt(dot3(bx_raw, bx_raw)).max(1e-12);
                let bx = [bx_raw[0] / bx_n, bx_raw[1] / bx_n, bx_raw[2] / bx_n];
                let by = cross3(hub_axis, bx);
                let mut keyed = [(0.0f64, 0usize); MAX_NODES];
                for idx_k in 0..m {
                    let d = sub3(swim_frame_vec(g.nodes[ch[idx_k]].rest, swim_pitched), rb);
                    let az = libm::atan2(dot3(d, by), dot3(d, bx));
                    keyed[idx_k] = (az, ch[idx_k]);
                }
                keyed[..m].sort_by(|a, b_item| {
                    a.0.total_cmp(&b_item.0).then_with(|| a.1.cmp(&b_item.1))
                });
                if m == 2 {
                    push(keyed[0].1, b, keyed[1].1, false, None, d_body, c);
                } else {
                    let ring_start = c.n_hinges;
                    for k in 0..m {
                        let a_idx = keyed[k].1;
                        let c_idx = keyed[(k + 1) % m].1;
                        push(a_idx, b, c_idx, true, Some(hub_axis), d_body, c);
                    }
                    // Gauss-Bonnet apex angle defect: a closed cyclic ring cannot symmetrically
                    // open/close beyond `(2*pi - sum |phi_rest|) / ring_count` without creating
                    // geometrically inconsistent targets and non-conservative pinwheel torque.
                    let ring_end = c.n_hinges;
                    if ring_end > ring_start {
                        let hms = c.hinge_meta_slice_mut();
                        let mut sum_phi = 0.0;
                        for hm in &hms[ring_start..ring_end] {
                            sum_phi += hm.phi_rest.abs();
                        }
                        let defect = (std::f64::consts::TAU - sum_phi).max(0.0);
                        let feasible = (defect / (ring_end - ring_start) as f64).min(BEND_GAIN);
                        for hm in &mut hms[ring_start..ring_end] {
                            hm.bend_gain = hm.bend_gain.min(feasible);
                        }
                    }
                }
            }
            if centered_star {
                if let Some(ha) = root_hub_axis {
                    d_body = ha;
                }
            }
            for cc in 1..n {
                let Some(pb) = g.nodes[cc].parent else { continue };
                let b = usize::from(pb);
                if b >= n {
                    continue;
                }
                let Some(pa) = g.nodes[b].parent else { continue };
                let a = usize::from(pa);
                if a < n {
                    push(a, b, cc, false, None, d_body, c);
                }
            }
            c.refresh_hinge_lat_arms();
            // Assign degree-aware Jacobi weights for multi-hinge branching hubs (leaves unbranched
            // chains at `jacobi_w = 1.0` for exact Gauss-Seidel while stabilizing degree-3/4 forks).
            let mut hub_hinge_deg = [0u8; MAX_NODES];
            let mut node_touch = [0u8; MAX_NODES];
            let mut has_root_ring = false;
            for rh in c.hot_hinges_slice() {
                hub_hinge_deg[usize::from(rh.b)] =
                    hub_hinge_deg[usize::from(rh.b)].saturating_add(1);
                node_touch[usize::from(rh.a)] = node_touch[usize::from(rh.a)].saturating_add(1);
                node_touch[usize::from(rh.b)] = node_touch[usize::from(rh.b)].saturating_add(1);
                node_touch[usize::from(rh.c)] = node_touch[usize::from(rh.c)].saturating_add(1);
                if rh.is_root_ring {
                    has_root_ring = true;
                }
            }
            let mut has_jacobi_hinges = false;
            let mut n_open = 0usize;
            for rh in c.hot_hinges_slice_mut() {
                if !rh.is_root_ring {
                    n_open += 1;
                }
                let deg = hub_hinge_deg[usize::from(rh.b)];
                if rh.is_root_ring
                    || deg >= 2
                    || (has_root_ring && (rh.a == 0 || rh.b == 0 || rh.c == 0))
                {
                    let max_t = node_touch[usize::from(rh.a)]
                        .max(node_touch[usize::from(rh.b)])
                        .max(node_touch[usize::from(rh.c)])
                        .max(2);
                    rh.jacobi_w = (0.85 / f64::from(max_t)).clamp(0.10, 0.50);
                    has_jacobi_hinges = true;
                } else {
                    rh.jacobi_w = 1.0;
                }
            }
            c.has_jacobi_hinges = has_jacobi_hinges;
            c.curv_scale = (4.0 / n_open.max(4) as f64).min(1.0);
        }

        for &[u, v] in &g.edges {
            let (ui, vi) = (usize::from(u), usize::from(v));
            if ui >= n || vi >= n {
                continue;
            }
            if g.nodes[vi].parent == Some(u) || g.nodes[ui].parent == Some(v) {
                continue;
            }
            let rest_vec = sub3(g.nodes[vi].rest, g.nodes[ui].rest);
            let rest_l = libm::sqrt(dot3(rest_vec, rest_vec));
            if rest_l >= 1e-12 {
                let coupled_hinge = if let (Some(pu), Some(pv)) = (g.nodes[ui].parent, g.nodes[vi].parent) {
                    if pu == pv {
                        c.hot_hinges_slice()
                            .iter()
                            .position(|rh| {
                                rh.b == pu && ((rh.a == u && rh.c == v) || (rh.a == v && rh.c == u))
                            })
                            .map_or(-1, |idx| idx as i16)
                    } else {
                        -1
                    }
                } else {
                    -1
                };
                c.push_strut(CrossStrut {
                    u,
                    v,
                    rest_l,
                    coupled_hinge,
                });
            }
        }

        for &[ia, ib, ic] in &g.webs {
            if usize::from(ia) < n && usize::from(ib) < n && usize::from(ic) < n {
                c.push_web([ia, ib, ic]);
            }
        }

        // Intrinsic developmental still-water calibration (zero external inputs, non-recursive).
        calibrate_intrinsic_axes(g, n, swim_pitched, c);

        let mut max_r0 = 0.0f64;
        for cn in c.cold_nodes_slice() {
            if cn.r0.is_nan() {
                max_r0 = f64::NAN;
                break;
            }
            if cn.r0 > max_r0 {
                max_r0 = cn.r0;
            }
        }
        c.max_r0 = max_r0;
        c.pair_key_base = if (2..=INLINE_NODES).contains(&n)
            && c.n_hinges <= MAX_PAIR_HINGES
            && c.n_struts <= INLINE_STRUTS
        {
            let hh = c.hot_hinges_slice();
            let mut unsigned_mask = 0u32;
            let mut h_idx = 0usize;
            while h_idx < hh.len() && h_idx < MAX_PAIR_HINGES {
                if hh[h_idx].unsigned_3d {
                    unsigned_mask |= 1u32 << h_idx;
                }
                h_idx += 1;
            }
            ((n - 2) as u32)
                | ((c.n_hinges as u32) << 3)
                | (u32::from(c.n_webs > 0) << 8)
                | (u32::from(c.has_hub_edges) << 9)
                | (u32::from(c.has_jacobi_hinges) << 10)
                | (u32::from(c.has_3d_rest) << 11)
                | (unsigned_mask << 12)
        } else {
            u32::MAX
        };
        c.topo_sig = if c.pair_key_base != u32::MAX {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            let mut mix = |v: u8| {
                h ^= u64::from(v);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            };
            for b in c.pair_key_base.to_le_bytes() {
                mix(b);
            }
            for hn in c.hot_nodes_slice().iter().skip(1) {
                mix(hn.parent);
                mix(u8::from(hn.edge_jacobi_w < 0.999));
            }
            for hg in c.hot_hinges_slice() {
                mix(hg.a);
                mix(hg.b);
                mix(hg.c);
                mix(u8::from(hg.unsigned_3d));
                mix(u8::from(hg.is_root_ring));
                mix(u8::from(hg.jacobi_w < 0.999));
            }
            for &[wa, wb, wc] in c.webs_slice() {
                mix(wa);
                mix(wb);
                mix(wc);
            }
            for cs in c.struts_slice() {
                mix(cs.u);
                mix(cs.v);
            }
            h
        } else {
            0
        };
    }

    /// 1-pass O(n) Procrustes `(cos(yaw), sin(yaw))` from cached `m_rest_xyz[0..2]` (zero `Graph` reads,
    /// zero `cos`/`sin` calls — `cy = s_c / r`, `sy = s_s / r` directly!).
    #[inline]
    fn planar_yaw_cs(&self, pos: &[[f64; 3]], n: usize) -> Option<(f64, f64, f64)> {
        let c = self.cache.as_deref()?;
        if n < 2 || !c.has_planar_extent || c.n < n || pos.len() < n {
            return None;
        }
        let nodes = c.cold_nodes_slice();
        let p0 = pos[0];
        let (s_c, s_s) = if c.has_3d_rest {
            let (mut sc, mut ss) = (0.0, 0.0);
            for i in 0..n {
                let mr = nodes[i].m_rest_xyz;
                let dp0 = pos[i][0] - p0[0];
                let dp1 = pos[i][1] - p0[1];
                sc += mr[0] * dp0 + mr[1] * dp1;
                ss += mr[0] * dp1 - mr[1] * dp0;
            }
            (sc, ss)
        } else {
            let (mut c00, mut c01, mut c10, mut c11) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..n {
                let mr = nodes[i].m_rest_xyz;
                let dp0 = pos[i][0] - p0[0];
                let dp1 = pos[i][1] - p0[1];
                c00 += dp0 * mr[0];
                c01 += dp0 * mr[1];
                c10 += dp1 * mr[0];
                c11 += dp1 * mr[1];
            }
            (c00 + c11, c10 - c01)
        };
        let r2 = s_c * s_c + s_s * s_s;
        if r2 <= c.rest_inertia_sq_tol {
            return None;
        }
        let inv_r = 1.0 / libm::sqrt(r2);
        Some((s_c * inv_r, s_s * inv_r, libm::atan2(s_s, s_c)))
    }

    /// Cached rest-frame "nose" bearing (rad), computed once per developmental graph/node count.
    pub fn cached_rest_forward_angle(&mut self, g: &Graph) -> f64 {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        self.ensure_cache(g, n);
        self.cache.as_deref().map_or(0.0, |c| c.rest_fwd)
    }

    /// Cached calibrated steering sign (`+1.0` or `-1.0`) aligning positive turn with CW yaw.
    pub fn cached_turn_sign(&mut self, g: &Graph) -> f64 {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        self.ensure_cache(g, n);
        self.cache.as_deref().map_or(1.0, |c| c.turn_sign)
    }

    /// Cached lateral-foot query for Phase-5 dispatch without re-walking `Graph::nodes`.
    #[inline(always)]
    pub fn cached_has_lateral_feet(&mut self, g: &Graph, n: usize) -> bool {
        let n = n.min(g.nodes.len()).min(MAX_NODES);
        if n < 5 {
            return false;
        }
        self.ensure_cache(g, n);
        self.cache.as_deref().is_some_and(|c| c.has_lateral_feet)
    }

    /// True only when the organism's legged walker solver actually activates (`active_gait == true`),
    /// ensuring 5/6-node 2-foot or amputated bodies fall back to general XPBD without passive-walker ATP debit.
    #[inline]
    pub fn cached_has_active_gait(&mut self, g: &Graph, n: usize) -> bool {
        let n = n.min(g.nodes.len()).min(MAX_NODES);
        if n < 5 {
            return false;
        }
        self.ensure_cache(g, n);
        if !self.cache.as_deref().is_some_and(|c| c.has_lateral_feet) {
            return false;
        }
        self.ensure_legged_cache(g, n);
        self.cache
            .as_deref()
            .and_then(|c| c.legged.as_deref())
            .is_some_and(|lc| lc.active_gait)
    }

    #[cold]
    #[inline(never)]
    fn ensure_initial_rot_cold(&mut self, n: usize) -> Mat3 {
        if let Some(rot) = self.cached_rot {
            let planar_opt = self.planar_yaw_cs(&self.pos, n);
            let has_3d_pos_z = (1..n).any(|i| (self.pos[i][2] - self.pos[0][2]).abs() > 1e-9);
            let c = self.cache.as_deref_mut().unwrap();
            let [cf, sf] = c.rest_fwd_cs;
            let (cy, sy, yaw_opt) = if let Some((p_cy, p_sy, yaw_val)) = planar_opt {
                let has_3d_z = c.has_3d_rest || has_3d_pos_z;
                let yaw = if has_3d_z {
                    let fw = mat3_mul_vec(&rot, [cf, sf, 0.0]);
                    if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                        libm::atan2(fw[1], fw[0]) - c.rest_fwd
                    } else {
                        yaw_val
                    }
                } else {
                    yaw_val
                };
                (p_cy, p_sy, Some(yaw))
            } else {
                let fw = mat3_mul_vec(&rot, [cf, sf, 0.0]);
                let fw2 = fw[0] * fw[0] + fw[1] * fw[1];
                if fw2 > 1e-8 {
                    let inv_fw = 1.0 / libm::sqrt(fw2);
                    (
                        fw[0] * inv_fw,
                        fw[1] * inv_fw,
                        Some(libm::atan2(fw[1], fw[0]) - c.rest_fwd),
                    )
                } else {
                    let (cy_s, sy_s) = normalize_planar_seed(rot[0][0], rot[1][0]);
                    (cy_s, sy_s, None)
                }
            };
            c.last_cy = cy;
            c.last_sy = sy;
            c.last_rot = rot;
            c.last_yaw = yaw_opt;
            c.yaw_valid = true;
            return rot;
        }
        let computed = self.planar_yaw_cs(&self.pos, n);
        let mut has_3d_z = self.cache.as_deref().unwrap().has_3d_rest;
        let p0 = self.pos[0];
        if !has_3d_z {
            for i in 1..n {
                if (self.pos[i][2] - p0[2]).abs() > 1e-9 {
                    has_3d_z = true;
                    break;
                }
            }
        }
        let mut cov = [[0.0f64; 3]; 3];
        if has_3d_z {
            let c_ref = self.cache.as_deref().unwrap();
            let nodes = c_ref.cold_nodes_slice();
            if c_ref.has_3d_rest {
                for i in 0..n {
                    let mr = nodes[i].m_rest_xyz;
                    let p = sub3(self.pos[i], p0);
                    for row in 0..3 {
                        let pr = p[row];
                        cov[row][0] += pr * mr[0];
                        cov[row][1] += pr * mr[1];
                        cov[row][2] += pr * mr[2];
                    }
                }
            } else {
                let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) =
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..n {
                    let mr = nodes[i].m_rest_xyz;
                    let dp = sub3(self.pos[i], p0);
                    c00 += dp[0] * mr[0];
                    c01 += dp[0] * mr[1];
                    c10 += dp[1] * mr[0];
                    c11 += dp[1] * mr[1];
                    c20 += dp[2] * mr[0];
                    c21 += dp[2] * mr[1];
                }
                cov = [[c00, c01, 0.0], [c10, c11, 0.0], [c20, c21, 0.0]];
            }
        }
        let c = self.cache.as_deref_mut().unwrap();
        if let Some((cy, sy, yaw_val)) = computed {
            let r = if has_3d_z {
                extract_so3_rotation(&cov, cy, sy)
            } else {
                [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
            };
            c.last_cy = cy;
            c.last_sy = sy;
            c.last_rot = r;
            c.last_yaw = Some(yaw_val);
            c.yaw_valid = true;
            r
        } else if has_3d_z {
            let cov_n2: f64 = cov.iter().flatten().map(|&v| v * v).sum();
            let cov_tol = c.rest_inertia_sq_tol.max(1e-36);
            if cov_n2 > cov_tol {
                let (seed_cy, seed_sy) = {
                    let c2_s2 = c.last_cy * c.last_cy + c.last_sy * c.last_sy;
                    if c2_s2 > 0.5 {
                        normalize_planar_seed(c.last_cy, c.last_sy)
                    } else {
                        (1.0, 0.0)
                    }
                };
                let r = extract_so3_rotation(&cov, seed_cy, seed_sy);
                c.last_rot = r;
                let [cf, sf] = c.rest_fwd_cs;
                let fw = mat3_mul_vec(&r, [cf, sf, 0.0]);
                let fw2 = fw[0] * fw[0] + fw[1] * fw[1];
                c.last_yaw = if fw2 > 1e-8 {
                    let inv_fw = 1.0 / libm::sqrt(fw2);
                    c.last_cy = fw[0] * inv_fw;
                    c.last_sy = fw[1] * inv_fw;
                    Some(libm::atan2(fw[1], fw[0]) - c.rest_fwd)
                } else {
                    let (cy_s, sy_s) = normalize_planar_seed(r[0][0], r[1][0]);
                    c.last_cy = cy_s;
                    c.last_sy = sy_s;
                    None
                };
                c.yaw_valid = true;
                r
            } else {
                c.last_yaw = None;
                c.yaw_valid = true;
                c.last_rot
            }
        } else {
            // Genuinely degenerate pose: clear yaw without overwriting `last_rot` with identity.
            c.last_yaw = None;
            c.yaw_valid = true;
            c.last_rot
        }
    }

    #[inline(always)]
    fn update_hinge_entry(
        hh: &mut HotHinge,
        hm: &HingeMeta,
        act: f64,
        rot: &Mat3,
        steer_lat: f64,
        bend_turn: f64,
        b85: f64,
        b35: f64,
    ) {
        if !hh.unsigned_3d {
            hh.n_active = mat3_mul_vec(rot, hm.n_ref);
        }
        // Zero-braking symmetric differential steering (constant mean thrust across L/R limbs)
        // combined with body-yaw-aligned curvature `bend_turn * nr[2]` (`dot(R*nr, R*z) == nr[2]`).
        let act_steered = (act * (1.0 - steer_lat * hm.lat_arm)).clamp(-1.45, 1.45);
        let yaw_align = hm.yaw_align;
        if hh.unsigned_3d {
            let steer_term = if hh.is_root_ring {
                b35 * hm.lat_arm
            } else {
                b85 * yaw_align + b35 * hm.lat_arm
            };
            hh.target = (hm.p0 + hm.bend_gain * act_steered.clamp(-1.0, 1.0) + steer_term)
                .clamp(hm.lo, hm.hi);
        } else {
            hh.target = (hm.phi_rest + hm.bend_gain * act_steered + bend_turn * yaw_align)
                .clamp(-std::f64::consts::PI + 0.30, std::f64::consts::PI - 0.30);
        }
    }

    /// Update live world-frame hinge normals and angular targets in-place on `self.cache`.
    fn update_hinges(&mut self, n: usize, node_actuation: &[f64], turn_bias: f64) {
        let (n_hinges, yaw_valid, last_rot) = match self.cache.as_deref() {
            Some(c) => (c.n_hinges, c.yaw_valid, c.last_rot),
            None => return,
        };
        let rot = if yaw_valid {
            last_rot
        } else {
            self.ensure_initial_rot_cold(n)
        };
        if n_hinges == 0 {
            return;
        }
        let c = self.cache.as_deref_mut().unwrap();
        let turn = (turn_bias * c.turn_sign).clamp(-0.75, 0.75);
        let turn_norm = (turn / (BEND_GAIN * 0.65)).clamp(-1.0, 1.0);
        let steer_lat = 0.65 * turn_norm;
        let bend_turn = turn * c.curv_scale;
        let b85 = 0.85 * bend_turn;
        let b35 = 0.35 * bend_turn;
        let nh = c.n_hinges;
        let (hot, meta) = if nh <= INLINE_HINGES {
            (&mut c.hot_hinges_inline[..nh], &c.hinge_meta_inline[..nh])
        } else {
            (&mut c.hot_hinges_overflow[..nh], &c.hinge_meta_overflow[..nh])
        };
        for (hh, hm) in hot.iter_mut().zip(meta.iter()) {
            let act = node_actuation
                .get(usize::from(hh.b))
                .copied()
                .unwrap_or(0.0)
                .clamp(-1.0, 1.0);
            Self::update_hinge_entry(hh, hm, act, &rot, steer_lat, bend_turn, b85, b35);
        }
    }

    /// Zero-staging CPG hinge update reading `scaled_cpg[hh.b_cpg_slot]` directly.
    #[inline]
    fn update_hinges_cpg(&mut self, n: usize, scaled_cpg: &[f64; 8], turn_bias: f64) {
        let (n_hinges, yaw_valid, last_rot) = match self.cache.as_deref() {
            Some(c) => (c.n_hinges, c.yaw_valid, c.last_rot),
            None => return,
        };
        let rot = if yaw_valid {
            last_rot
        } else {
            self.ensure_initial_rot_cold(n)
        };
        if n_hinges == 0 {
            return;
        }
        let c = self.cache.as_deref_mut().unwrap();
        let turn = (turn_bias * c.turn_sign).clamp(-0.75, 0.75);
        let turn_norm = (turn / (BEND_GAIN * 0.65)).clamp(-1.0, 1.0);
        let steer_lat = 0.65 * turn_norm;
        let bend_turn = turn * c.curv_scale;
        let b85 = 0.85 * bend_turn;
        let b35 = 0.35 * bend_turn;
        let nh = c.n_hinges;
        let (hot, meta) = if nh <= INLINE_HINGES {
            (&mut c.hot_hinges_inline[..nh], &c.hinge_meta_inline[..nh])
        } else {
            (&mut c.hot_hinges_overflow[..nh], &c.hinge_meta_overflow[..nh])
        };
        for (hh, hm) in hot.iter_mut().zip(meta.iter()) {
            let act = scaled_cpg[usize::from(hh.b_cpg_slot)].clamp(-1.0, 1.0);
            Self::update_hinge_entry(hh, hm, act, &rot, steer_lat, bend_turn, b85, b35);
        }
    }

    /// Compute exact total submerged volume & buoyancy across all nodes.
    pub fn total_buoyancy_n(&self, water_rho: f64, air_rho: f64, sea_level_m: f64, g: f64) -> f64 {
        let mut total = 0.0;
        let cached_nodes = self.cache.as_deref().map(|c| c.cold_nodes_slice());
        for i in 0..self.pos.len() {
            let r = self.radii[i];
            let vol = cached_nodes
                .and_then(|ns| ns.get(i))
                .map_or((4.0 / 3.0) * std::f64::consts::PI * r * r * r, |cn| cn.vol_m3);
            let f_sub = sphere_submerged_fraction(self.pos[i][2], r, sea_level_m);
            total += buoyancy(water_rho, vol, f_sub, g) + buoyancy(air_rho, vol, 1.0 - f_sub, g);
        }
        total
    }

    /// Legacy-compatible single-medium step wrapper for fast ecological stepping.
    pub fn step(&mut self, g: &Graph, stroke: f64, viscosity: f64, current: [f64; 3]) {
        let rho = if viscosity > 0.0 { 1025.0 } else { 0.0 };
        let env = StepEnv {
            water: MediumProps {
                rho,
                mu: viscosity,
                c_sound: 1500.0,
                n_refr: 1.333,
                o2_avail: 0.35,
                rh: 1.0,
            },
            air: MediumProps::vacuum(),
            sea_level_m: 1e6,
            ground_z_m: -1e6,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current,
            wind: [0.0; 3],
        };
        let strokes = [stroke; 32];
        self.step_3d(g, &strokes, &env);
    }

    /// Full 3D XPBD step without steering bias (see [`Mechanics::step_3d_driven`]).
    pub fn step_3d(&mut self, g: &Graph, node_actuation: &[f64], env: &StepEnv) {
        self.step_3d_driven(g, node_actuation, 0.0, env);
    }

    /// Zero-`Graph`-chase CPG-driven 3D XPBD step returning `(com_delta, yaw, rest_fwd, z_lo, z_hi)`.
    pub fn step_3d_driven_cpg_bounds(
        &mut self,
        g: &Graph,
        cpg_outputs: &[f64; 8],
        scale: f64,
        turn_bias: f64,
        env: &StepEnv,
    ) -> ([f64; 3], Option<f64>, f64, f64, f64) {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n == 0 {
            return ([0.0, 0.0, 0.0], None, 0.0, f64::INFINITY, f64::NEG_INFINITY);
        }
        self.ensure_cache(g, n);
        let scaled_cpg: [f64; 8] = std::array::from_fn(|k| cpg_outputs[k] * scale);
        self.step_3d_driven_delta_cached_core(n, Some(&scaled_cpg), &[], turn_bias, env)
    }

    /// Zero-`Graph`-chase CPG-driven 3D XPBD step for the hot Phase-5 loop: expands per-node
    /// actuation directly from cached `HotHinge::b_cpg_slot` without staging `acts[MAX_NODES]`
    /// on non-hydrostatic single-medium steps.
    pub fn step_3d_driven_cpg(
        &mut self,
        g: &Graph,
        cpg_outputs: &[f64; 8],
        scale: f64,
        turn_bias: f64,
        env: &StepEnv,
    ) -> ([f64; 3], Option<f64>, f64) {
        let (delta, yaw, fwd, _, _) =
            self.step_3d_driven_cpg_bounds(g, cpg_outputs, scale, turn_bias, env);
        (delta, yaw, fwd)
    }

    /// Full 3D XPBD step returning `(com_delta_xyz, post_step_planar_yaw, rest_forward_angle)`
    /// computed directly from L1-resident coordinates (eliminates duplicate `center()` + `planar_yaw()` walks).
    pub fn step_3d_driven_delta(
        &mut self,
        g: &Graph,
        node_actuation: &[f64],
        turn_bias: f64,
        env: &StepEnv,
    ) -> ([f64; 3], Option<f64>, f64) {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n == 0 {
            return ([0.0, 0.0, 0.0], None, 0.0);
        }
        self.ensure_cache(g, n);
        let (delta, yaw, fwd, _, _) =
            self.step_3d_driven_delta_cached_core(n, None, node_actuation, turn_bias, env);
        (delta, yaw, fwd)
    }

    /// Shared cached hot implementation for `step_3d_driven_cpg*` and `step_3d_driven_delta`.
    /// Returns `(com_delta_xyz, yaw, rest_fwd, z_lo, z_hi)`.
    fn step_3d_driven_delta_cached_core(
        &mut self,
        n: usize,
        scaled_cpg_opt: Option<&[f64; 8]>,
        node_actuation: &[f64],
        turn_bias: f64,
        env: &StepEnv,
    ) -> ([f64; 3], Option<f64>, f64, f64, f64) {
        let (inv_mt, bx, by, bz, has_webs, any_hydro, rest_fwd, all_submerged, all_aerial) = {
            let cache = self.cache.as_deref().unwrap();
            let hot = cache.hot_nodes_slice();
            let (mut bx, mut by, mut bz) = (0.0, 0.0, 0.0);
            let mut sub_ok = env.ground_mu == 0.0;
            let mut air_ok = env.ground_mu == 0.0 && env.gravity_ms2 == 0.0;
            if sub_ok || env.ground_mu == 0.0 {
                let cold = cache.cold_nodes_slice();
                for i in 0..n {
                    let hn = &hot[i];
                    let p = self.pos[i];
                    bx += hn.mi * p[0];
                    by += hn.mi * p[1];
                    bz += hn.mi * p[2];
                    let r_i = if hn.is_hydro { self.radii[i] } else { cold[i].r0 };
                    if !(p[2] + r_i <= env.sea_level_m + 1e-9
                        && env.ground_z_m + 2.0 * r_i < env.sea_level_m)
                    {
                        sub_ok = false;
                    }
                    if !(p[2] - r_i >= env.sea_level_m - 1e-9 && p[2] - r_i > env.ground_z_m + 1.0) {
                        air_ok = false;
                    }
                }
            } else {
                for i in 0..n {
                    let hn = &hot[i];
                    let p = self.pos[i];
                    bx += hn.mi * p[0];
                    by += hn.mi * p[1];
                    bz += hn.mi * p[2];
                }
            }
            (
                cache.inv_total_mass,
                bx,
                by,
                bz,
                cache.n_webs > 0,
                cache.any_hydro,
                cache.rest_fwd,
                sub_ok,
                air_ok,
            )
        };
        if let Some(scaled_cpg) = scaled_cpg_opt {
            self.update_hinges_cpg(n, scaled_cpg, turn_bias);
        } else {
            self.update_hinges(n, node_actuation, turn_bias);
        }

        let all_single_medium = env.ground_mu == 0.0 && (all_submerged || all_aerial);
        let webs_any_medium = has_webs && (env.water.rho > 0.0 || env.air.rho > 0.0);
        if all_single_medium {
            if let Some(scaled_cpg) = scaled_cpg_opt {
                if !any_hydro {
                    self.dispatch_pelagic(
                        n,
                        has_webs,
                        env.gravity_ms2 > 0.0,
                        !all_submerged,
                        &[],
                        env,
                    );
                } else {
                    let mut acts = [0.0f64; MAX_NODES];
                    let nodes = self.cache.as_deref().unwrap().hot_nodes_slice();
                    for i in 0..n {
                        acts[i] = scaled_cpg[usize::from(nodes[i].cpg_slot)];
                    }
                    self.dispatch_pelagic(
                        n,
                        has_webs,
                        env.gravity_ms2 > 0.0,
                        !all_submerged,
                        &acts[..n],
                        env,
                    );
                }
            } else {
                self.dispatch_pelagic(
                    n,
                    has_webs,
                    env.gravity_ms2 > 0.0,
                    !all_submerged,
                    node_actuation,
                    env,
                );
            }
        } else if let Some(scaled_cpg) = scaled_cpg_opt {
            let mut acts = [0.0f64; MAX_NODES];
            let nodes = self.cache.as_deref().unwrap().hot_nodes_slice();
            for i in 0..n {
                acts[i] = scaled_cpg[usize::from(nodes[i].cpg_slot)];
            }
            self.dispatch_general(n, webs_any_medium, &acts[..n], env);
        } else {
            self.dispatch_general(n, webs_any_medium, node_actuation, env);
        }

        // Fused single pass for post-step 3D COM + Procrustes `(cos(yaw), sin(yaw))` + 3D SO(3)
        // covariance + final `(z_lo, z_hi)` extrema (zero second `pos`/`radii` walk!).
        let Self {
            cache,
            cached_rot,
            pos,
            radii,
            ..
        } = self;
        Self::finish_post_step_scalar(
            cache.as_deref_mut().unwrap(),
            cached_rot,
            pos,
            radii,
            n,
            inv_mt,
            bx,
            by,
            bz,
            rest_fwd,
        )
    }

    /// Full 3D XPBD step (`N_SUB = 4` substeps x `1` alternating Gauss-Seidel iter, `h = DT / 4`).
    pub fn step_3d_driven(
        &mut self,
        g: &Graph,
        node_actuation: &[f64],
        turn_bias: f64,
        env: &StepEnv,
    ) {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n == 0 {
            return;
        }
        self.ensure_cache(g, n);
        self.update_hinges(n, node_actuation, turn_bias);

        let has_webs = self.cache.as_deref().unwrap().n_webs > 0;
        let (all_submerged, all_aerial) = {
            let c = self.cache.as_deref().unwrap();
            let hot = c.hot_nodes_slice();
            let cold = c.cold_nodes_slice();
            let mut sub_ok = true;
            let mut air_ok = env.gravity_ms2 == 0.0;
            for i in 0..n {
                let r_i = if hot[i].is_hydro { self.radii[i] } else { cold[i].r0 };
                let z = self.pos[i][2];
                if !(z + r_i <= env.sea_level_m + 1e-9 && env.ground_z_m + 2.0 * r_i < env.sea_level_m)
                {
                    sub_ok = false;
                }
                if !(z - r_i >= env.sea_level_m - 1e-9 && z - r_i > env.ground_z_m + 1.0) {
                    air_ok = false;
                }
            }
            (sub_ok, air_ok)
        };
        let webs_any_medium = has_webs && (env.water.rho > 0.0 || env.air.rho > 0.0);
        if env.ground_mu == 0.0 && (all_submerged || all_aerial) {
            self.dispatch_pelagic(
                n,
                has_webs,
                env.gravity_ms2 > 0.0,
                !all_submerged,
                node_actuation,
                env,
            );
        } else {
            self.dispatch_general(n, webs_any_medium, node_actuation, env);
        }
        if let Some(c) = self.cache.as_deref_mut() {
            c.yaw_valid = false;
        }
        self.cached_rot = None;
    }

    #[cold]
    #[inline(never)]
    fn dispatch_general(
        &mut self,
        n: usize,
        webs_active: bool,
        node_actuation: &[f64],
        env: &StepEnv,
    ) {
        match (n <= 8, webs_active) {
            (true, false) => self.step_3d_general_impl::<8, 0, 0, false>(n, node_actuation, env),
            (true, true) => self.step_3d_general_impl::<8, 8, INLINE_WEBS, true>(n, node_actuation, env),
            (false, false) => self.step_3d_general_impl::<MAX_NODES, 0, 0, false>(n, node_actuation, env),
            (false, true) => self.step_3d_general_impl::<MAX_NODES, MAX_NODES, INLINE_WEBS, true>(n, node_actuation, env),
        }
    }

    #[cold]
    #[inline(never)]
    fn dispatch_pelagic_large(
        &mut self,
        n: usize,
        webs_active: bool,
        has_gravity: bool,
        use_air: bool,
        node_actuation: &[f64],
        env: &StepEnv,
    ) {
        match (webs_active, has_gravity) {
            (false, false) => self.step_3d_pelagic_impl::<MAX_NODES, 0, 0, false, false>(n, use_air, node_actuation, env),
            (false, true) => self.step_3d_pelagic_impl::<MAX_NODES, 0, 0, false, true>(n, use_air, node_actuation, env),
            (true, false) => self.step_3d_pelagic_impl::<MAX_NODES, MAX_NODES, INLINE_WEBS, true, false>(n, use_air, node_actuation, env),
            (true, true) => self.step_3d_pelagic_impl::<MAX_NODES, MAX_NODES, INLINE_WEBS, true, true>(n, use_air, node_actuation, env),
        }
    }

    #[inline(always)]
    fn dispatch_pelagic(
        &mut self,
        n: usize,
        has_webs: bool,
        has_gravity: bool,
        use_air: bool,
        node_actuation: &[f64],
        env: &StepEnv,
    ) {
        let med_rho = if use_air { env.air.rho } else { env.water.rho };
        let webs_active = has_webs && med_rho > 0.0;
        if n <= 8 {
            match (webs_active, has_gravity) {
                (false, false) => self.step_3d_pelagic_impl::<8, 0, 0, false, false>(n, use_air, node_actuation, env),
                (false, true) => self.step_3d_pelagic_impl::<8, 0, 0, false, true>(n, use_air, node_actuation, env),
                (true, false) => self.step_3d_pelagic_impl::<8, 8, INLINE_WEBS, true, false>(n, use_air, node_actuation, env),
                (true, true) => self.step_3d_pelagic_impl::<8, 8, INLINE_WEBS, true, true>(n, use_air, node_actuation, env),
            }
        } else {
            self.dispatch_pelagic_large(n, webs_active, has_gravity, use_air, node_actuation, env);
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn apply_hinge_grad_cold(
        err: f64,
        g_a: [f64; 3],
        g_b: [f64; 3],
        g_c: [f64; 3],
        comp: f64,
        has_jacobi_hinges: bool,
        jacobi_w: f64,
        a: usize,
        b: usize,
        c: usize,
        iaa: f64,
        dia: f64,
        iab: f64,
        dib: f64,
        iac: f64,
        dic: f64,
        ta: [f64; 3],
        tb: [f64; 3],
        tc: [f64; 3],
        pos: &mut [[f64; 3]],
        ring_acc: &mut [[f64; 3]],
    ) {
        let ka = dia * dot3(ta, g_a);
        let wa = [iaa * g_a[0] + ka * ta[0], iaa * g_a[1] + ka * ta[1], iaa * g_a[2] + ka * ta[2]];
        let kb = dib * dot3(tb, g_b);
        let wb = [iab * g_b[0] + kb * tb[0], iab * g_b[1] + kb * tb[1], iab * g_b[2] + kb * tb[2]];
        let kc = dic * dot3(tc, g_c);
        let wc = [iac * g_c[0] + kc * tc[0], iac * g_c[1] + kc * tc[1], iac * g_c[2] + kc * tc[2]];
        let denom = dot3(g_a, wa) + dot3(g_b, wb) + dot3(g_c, wc) + comp;
        if denom <= 1e-24 || !denom.is_finite() {
            return;
        }
        let lambda = capped_hinge_step(err, denom, wa, wb, wc);
        if has_jacobi_hinges && jacobi_w < 0.999 {
            let s = jacobi_w * lambda;
            ring_acc[a][0] += s * wa[0];
            ring_acc[a][1] += s * wa[1];
            ring_acc[a][2] += s * wa[2];
            ring_acc[b][0] += s * wb[0];
            ring_acc[b][1] += s * wb[1];
            ring_acc[b][2] += s * wb[2];
            ring_acc[c][0] += s * wc[0];
            ring_acc[c][1] += s * wc[1];
            ring_acc[c][2] += s * wc[2];
        } else {
            pos[a][0] += lambda * wa[0];
            pos[a][1] += lambda * wa[1];
            pos[a][2] += lambda * wa[2];
            pos[b][0] += lambda * wb[0];
            pos[b][1] += lambda * wb[1];
            pos[b][2] += lambda * wb[2];
            pos[c][0] += lambda * wc[0];
            pos[c][1] += lambda * wc[1];
            pos[c][2] += lambda * wc[2];
        }
    }

    /// Exact zero-force, zero-3D-torque mass-weighted least-squares projection onto a common
    /// body plane for planar-rest morphologies, eliminating out-of-plane buckling while preserving
    /// free 3D rigid pitch and roll.
    #[inline(always)]
    fn project_planar_body_momentum_neutral(
        pos: &mut [[f64; 3]],
        hot_nodes: &[HotNode],
        n: usize,
        inv_mt: f64,
        body_rot: &Mat3,
    ) -> [f64; 3] {
        let e1 = [body_rot[0][0], body_rot[1][0], body_rot[2][0]];
        let e2 = [body_rot[0][1], body_rot[1][1], body_rot[2][1]];
        let n0 = [body_rot[0][2], body_rot[1][2], body_rot[2][2]];
        if n < 3 {
            return n0;
        }
        let mut cm = [0.0f64; 3];
        for i in 0..n {
            let mi = hot_nodes[i].mi;
            cm[0] += mi * pos[i][0];
            cm[1] += mi * pos[i][1];
            cm[2] += mi * pos[i][2];
        }
        cm[0] *= inv_mt;
        cm[1] *= inv_mt;
        cm[2] *= inv_mt;

        let (mut q11, mut q12, mut q22, mut b1, mut b2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut max_abs_z = 0.0f64;
        for i in 0..n {
            let r = sub3(pos[i], cm);
            let q1 = dot3(r, e1);
            let q2 = dot3(r, e2);
            let z = dot3(r, n0);
            let az = z.abs();
            if az > max_abs_z {
                max_abs_z = az;
            }
            let mi = hot_nodes[i].mi;
            let mq1 = mi * q1;
            let mq2 = mi * q2;
            q11 += mq1 * q1;
            q12 += mq1 * q2;
            q22 += mq2 * q2;
            b1 += mq1 * z;
            b2 += mq2 * z;
        }
        if max_abs_z <= 1e-15 {
            return n0;
        }
        let tr = q11 + q22;
        let det = q11 * q22 - q12 * q12;
        let (a1, a2) = if det > 1e-12 * tr * tr {
            let inv_det = 1.0 / det;
            ((q22 * b1 - q12 * b2) * inv_det, (q11 * b2 - q12 * b1) * inv_det)
        } else if tr > 1e-24 {
            let (u1, u2) = if q11 >= q22 { (q11, q12) } else { (q12, q22) };
            let un2 = u1 * u1 + u2 * u2;
            if un2 > 1e-48 {
                let inv_u = 1.0 / libm::sqrt(un2);
                let u1 = u1 * inv_u;
                let u2 = u2 * inv_u;
                let a_par = (u1 * b1 + u2 * b2) / tr;
                (a_par * u1, a_par * u2)
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };
        for i in 0..n {
            let r = sub3(pos[i], cm);
            let q1 = dot3(r, e1);
            let q2 = dot3(r, e2);
            let z = dot3(r, n0);
            let dz = a1 * q1 + a2 * q2 - z;
            pos[i][0] += dz * n0[0];
            pos[i][1] += dz * n0[1];
            pos[i][2] += dz * n0[2];
        }
        let n_raw = [
            n0[0] - a1 * e1[0] - a2 * e2[0],
            n0[1] - a1 * e1[1] - a2 * e2[1],
            n0[2] - a1 * e1[2] - a2 * e2[2],
        ];
        let nn2 = dot3(n_raw, n_raw);
        if nn2 > 1e-18 && nn2.is_finite() {
            let inv_n = 1.0 / libm::sqrt(nn2);
            [n_raw[0] * inv_n, n_raw[1] * inv_n, n_raw[2] * inv_n]
        } else {
            n0
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn project_planar_cold(
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        n: usize,
        hot0: &[HotNode],
        hot1: &[HotNode],
        inv_mt0: f64,
        inv_mt1: f64,
        body_rot0: &Mat3,
        body_rot1: &Mat3,
    ) -> [F64x2; 3] {
        let mut p0 = [[0.0; 3]; INLINE_NODES];
        let mut p1 = [[0.0; 3]; INLINE_NODES];
        for i in 0..n {
            p0[i] = [px[i].lo(), py[i].lo(), pz[i].lo()];
            p1[i] = [px[i].hi(), py[i].hi(), pz[i].hi()];
        }
        let rn0 = Self::project_planar_body_momentum_neutral(&mut p0[..n], hot0, n, inv_mt0, body_rot0);
        let rn1 = Self::project_planar_body_momentum_neutral(&mut p1[..n], hot1, n, inv_mt1, body_rot1);
        for i in 0..n {
            px[i] = F64x2::new(p0[i][0], p1[i][0]);
            py[i] = F64x2::new(p0[i][1], p1[i][1]);
            pz[i] = F64x2::new(p0[i][2], p1[i][2]);
        }
        [
            F64x2::new(rn0[0], rn1[0]),
            F64x2::new(rn0[1], rn1[1]),
            F64x2::new(rn0[2], rn1[2]),
        ]
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn project_planar_body_momentum_neutral_x2(
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        mi_v: &[F64x2; INLINE_NODES],
        n: usize,
        inv_mt_v: F64x2,
        e1_v: [F64x2; 3],
        e2_v: [F64x2; 3],
        n0_v: [F64x2; 3],
        body_rot0: &Mat3,
        body_rot1: &Mat3,
        hot0: &[HotNode],
        hot1: &[HotNode],
        inv_mt0: f64,
        inv_mt1: f64,
    ) -> [F64x2; 3] {
        if n < 3 {
            return n0_v;
        }
        let zero = F64x2::splat(0.0);
        let one = F64x2::splat(1.0);
        let tol15 = F64x2::splat(1e-15);
        let tol12 = F64x2::splat(1e-12);
        let tol18 = F64x2::splat(1e-18);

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
            let q1 = dot3_x2(r, e1_v);
            let q2 = dot3_x2(r, e2_v);
            let z = dot3_x2(r, n0_v);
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
        if max_abs_z.vle(tol15).movemask() == 3 {
            return n0_v;
        }
        let tr = q11.vadd(q22);
        let det = q11.vmul(q22).vsub(q12.vmul(q12));
        if max_abs_z
            .vgt(tol15)
            .vand(det.vgt(tol12.vmul(tr).vmul(tr)))
            .movemask()
            != 3
        {
            return Self::project_planar_cold(
                px, py, pz, n, hot0, hot1, inv_mt0, inv_mt1, body_rot0, body_rot1,
            );
        }
        let inv_det = one.vdiv(det);
        let a1 = q22.vmul(b1).vsub(q12.vmul(b2)).vmul(inv_det);
        let a2 = q11.vmul(b2).vsub(q12.vmul(b1)).vmul(inv_det);
        for i in 0..n {
            let r = [px[i].vsub(cm_x), py[i].vsub(cm_y), pz[i].vsub(cm_z)];
            let q1 = dot3_x2(r, e1_v);
            let q2 = dot3_x2(r, e2_v);
            let z = dot3_x2(r, n0_v);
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
        let nn2 = dot3_x2(n_raw, n_raw);
        let n_ok = nn2.vgt(tol18).vand(nn2.vis_finite());
        let safe_nn2 = F64x2::vselect(n_ok, nn2, one);
        let inv_n = one.vdiv(safe_nn2.vsqrt());
        [
            F64x2::vselect(n_ok, n_raw[0].vmul(inv_n), n0_v[0]),
            F64x2::vselect(n_ok, n_raw[1].vmul(inv_n), n0_v[1]),
            F64x2::vselect(n_ok, n_raw[2].vmul(inv_n), n0_v[2]),
        ]
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_hinge_collinear_cold(
        u: [f64; 3],
        v: [f64; 3],
        u2: f64,
        v2: f64,
        uv_dot: f64,
        n_active: [f64; 3],
        body_rot: &Mat3,
        target: f64,
        unsigned_3d: bool,
        comp: f64,
        has_jacobi_hinges: bool,
        jacobi_w: f64,
        a: usize,
        b: usize,
        c: usize,
        iaa: f64,
        dia: f64,
        iab: f64,
        dib: f64,
        iac: f64,
        dic: f64,
        ta: [f64; 3],
        tb: [f64; 3],
        tc: [f64; 3],
        pos: &mut [[f64; 3]],
        ring_acc: &mut [[f64; 3]],
    ) {
        let res = if unsigned_3d {
            hinge_collinear_unsigned_cold(u, v, u2, v2, uv_dot, n_active, Some(body_rot), target)
        } else {
            hinge_collinear_signed_cold(u, v, u2, v2, uv_dot, n_active, target)
        };
        if let Some((err, [ga, gb, gc])) = res {
            Self::apply_hinge_grad_cold(
                err, ga, gb, gc, comp, has_jacobi_hinges, jacobi_w, a, b, c, iaa, dia, iab, dib,
                iac, dic, ta, tb, tc, pos, ring_acc,
            );
        }
    }

    #[cold]
    #[inline(never)]
    fn refresh_pelagic_fluid_rft_cold(
        cache: &mut MechanicsCache,
        radii: &[f64],
        n: usize,
        fkey: (u64, u64),
        rho: f64,
        mu: f64,
        h: f64,
    ) {
        let (hot_nodes, cold_nodes) = if cache.n <= INLINE_NODES {
            (&mut cache.hot_nodes_inline[..n], &mut cache.cold_nodes_inline[..n])
        } else {
            (&mut cache.hot_nodes_overflow[..n], &mut cache.cold_nodes_overflow[..n])
        };
        for i in 0..n {
            let hn = &mut hot_nodes[i];
            let cn = &mut cold_nodes[i];
            let (c_par, cyl_added, area) = if hn.is_hydro {
                hydro_rft(cn, radii[i], rho, mu)
            } else {
                (
                    mu * cn.c_par_per_mu,
                    if rho > 0.0 { rho * cn.cyl_added_per_rho } else { 0.0 },
                    cn.area,
                )
            };
            let c_perp = 2.0 * c_par;
            let mi = hn.mi;
            let dm = h / (mi + cyl_added).max(1e-18);
            cn.area = area;
            cn.c_par = c_par;
            cn.c_perp = c_perp;
            cn.inv_dm = dm;
            hn.c_par_dm = 1.0 + c_par * dm;
            hn.c_perp_dm = 1.0 + c_perp * dm;
            hn.c_q_par_dm = (0.5 * rho * CD_PAR * area) * dm;
            hn.c_q_perp_dm = (0.5 * rho * CD_PERP * area) * dm;
            let inv_a = 1.0 / (mi + cyl_added + h * c_perp).max(1e-18);
            let inv_b = 1.0 / (mi + h * c_par).max(1e-18);
            hn.inv_a = inv_a;
            hn.d_inv = inv_b - inv_a;
        }
        cache.fluid_key = fkey;
    }

    #[inline(never)]
    fn resolve_pelagic_struts_cold(
        cache: &MechanicsCache,
        target_len: &[f64],
        strut_comp: f64,
        any_hydro: bool,
        strut_targets: &mut [(f64, f64); INLINE_STRUTS],
    ) -> usize {
        let n_s = cache.n_struts.min(INLINE_STRUTS);
        let hot_hinges = cache.hot_hinges_slice();
        let hinge_meta = cache.hinge_meta_slice();
        let struts = cache.struts_slice();
        for s_idx in 0..n_s {
            strut_targets[s_idx] = resolve_strut_target(
                &struts[s_idx],
                target_len,
                hot_hinges,
                hinge_meta,
                strut_comp,
                any_hydro,
            );
        }
        n_s
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn solve_pelagic_struts_cold(
        cross_struts: &[CrossStrut],
        strut_targets: &[(f64, f64); INLINE_STRUTS],
        n_cached_struts: usize,
        target_len: &[f64],
        hot_hinges: &[HotHinge],
        hinge_meta: &[HingeMeta],
        hot_nodes: &[HotNode],
        tangents: &[[f64; 3]],
        inv_a_arr: &[f64],
        d_inv_arr: &[f64],
        has_webs: bool,
        strut_comp: f64,
        any_hydro: bool,
        pos: &mut [[f64; 3]],
    ) {
        for (s_idx, cs) in cross_struts.iter().enumerate() {
            let (ui, vi) = (usize::from(cs.u), usize::from(cs.v));
            let (target_l, c_strut) = if s_idx < n_cached_struts {
                strut_targets[s_idx]
            } else {
                resolve_strut_target(
                    cs,
                    target_len,
                    hot_hinges,
                    hinge_meta,
                    strut_comp,
                    any_hydro,
                )
            };
            let dx = sub3(pos[vi], pos[ui]);
            let l2 = dot3(dx, dx);
            if !(l2 >= 1e-30) {
                continue;
            }
            let l = libm::sqrt(l2);
            let tv = tangents[vi];
            let (iav, div) = if has_webs {
                (inv_a_arr[vi], d_inv_arr[vi])
            } else {
                (hot_nodes[vi].inv_a, hot_nodes[vi].d_inv)
            };
            let kv = div * dot3(tv, dx);
            let wv_dx = [
                iav * dx[0] + kv * tv[0],
                iav * dx[1] + kv * tv[1],
                iav * dx[2] + kv * tv[2],
            ];
            let tu = tangents[ui];
            let (iau, diu) = if has_webs {
                (inv_a_arr[ui], d_inv_arr[ui])
            } else {
                (hot_nodes[ui].inv_a, hot_nodes[ui].d_inv)
            };
            let ku = diu * dot3(tu, dx);
            let wu_dx = [
                iau * dx[0] + ku * tu[0],
                iau * dx[1] + ku * tu[1],
                iau * dx[2] + ku * tu[2],
            ];
            let denom_dx = dot3(dx, wv_dx) + dot3(dx, wu_dx) + c_strut * l2;
            if !(denom_dx > 1e-24 * l2) {
                continue;
            }
            let lambda = l * (l - target_l) / denom_dx;
            pos[vi][0] -= lambda * wv_dx[0];
            pos[vi][1] -= lambda * wv_dx[1];
            pos[vi][2] -= lambda * wv_dx[2];
            pos[ui][0] += lambda * wu_dx[0];
            pos[ui][1] += lambda * wu_dx[1];
            pos[ui][2] += lambda * wu_dx[2];
        }
    }

    #[cold]
    #[inline(never)]
    fn clamp_substep_gravity_cold(
        n: usize,
        z_floor_arr: &[f64],
        z_ceil_arr: &[f64],
        old_pos: &[[f64; 3]],
        pos: &mut [[f64; 3]],
        vel: &mut [[f64; 3]],
        inv_h: f64,
    ) {
        for i in 0..n {
            let z_floor = z_floor_arr[i];
            let z_ceil = z_ceil_arr[i];
            let z0 = pos[i][2];
            let zc = if z0 < z_floor {
                z_floor
            } else if z0 > z_ceil {
                z_ceil
            } else {
                z0
            };
            if zc != z0 {
                pos[i][2] = zc;
                vel[i][2] = (zc - old_pos[i][2]) * inv_h;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn update_hydro_radii_cold(cache: &MechanicsCache, pos: &[[f64; 3]], radii: &mut [f64], n: usize) {
        let hot_nodes = cache.hot_nodes_slice();
        let cold_nodes = cache.cold_nodes_slice();
        for i in 1..n {
            let hn = &hot_nodes[i];
            let cn = &cold_nodes[i];
            if hn.is_hydro && hn.parent != 255 && cn.rest_len > 1e-9 {
                let pi = usize::from(hn.parent);
                let dx = sub3(pos[i], pos[pi]);
                let live_l = libm::sqrt(dot3(dx, dx)).max(0.35 * cn.rest_len);
                let r0 = cn.r0;
                radii[i] = (r0 * libm::sqrt(cn.rest_len / live_l)).clamp(0.5 * r0, 1.8 * r0);
            }
        }
    }

    /// Lean const-generic L1-cache-hot single-medium (pelagic water or free-air) XPBD path.
    /// Outlined (`#[inline(never)]`) with in-place `pos`/`vel` slicing (zero `memcpy`) and cold
    /// fallback helpers so the hot kernel stays compact inside 32 KiB L1I.
    #[inline(never)]
    fn step_3d_pelagic_impl<
        const CAP: usize,
        const ECAP: usize,
        const WCAP: usize,
        const HAS_WEBS: bool,
        const HAS_GRAVITY: bool,
    >(
        &mut self,
        n: usize,
        use_air: bool,
        node_actuation: &[f64],
        env: &StepEnv,
    ) {
        let Self {
            pos: pos_vec,
            velocity: vel_vec,
            radii: radii_vec,
            cache,
            substep_guard_entries,
            substep_clamp_count,
            substep_nonfinite_recoveries,
            last_contact_normal_n,
            last_buoyancy_n,
            ..
        } = self;
        assert!(n <= CAP && pos_vec.len() >= n && vel_vec.len() >= n && radii_vec.len() >= n);
        let pos = &mut pos_vec[..n];
        let vel = &mut vel_vec[..n];
        let radii = &mut radii_vec[..n];

        let h = DT / N_SUB as f64;
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let len_comp = 1e-7 * inv_h2;
        let hinge_comp = HINGE_COMPLIANCE * inv_h2;
        let strut_comp = 5e-6 * inv_h2;
        let (rho, mu, flow) = if use_air {
            (env.air.rho, env.air.mu, env.wind)
        } else {
            (env.water.rho, env.water.mu, env.current)
        };

        let mut old_pos = [[0.0; 3]; CAP];
        let mut tangents = [[0.0, 0.0, 1.0]; CAP];
        let mut target_len = [0.0; CAP];
        let mut strut_targets = [(0.0f64, 0.0f64); INLINE_STRUTS];

        // Hoisted once-per-tick RFT update (zero `libm::log`) + coupled-strut scratch targets.
        let fkey = (rho.to_bits(), mu.to_bits());
        let cache_mut = cache.as_deref_mut().unwrap();
        let any_hydro = cache_mut.any_hydro;
        if cache_mut.fluid_key != fkey || any_hydro {
            Self::refresh_pelagic_fluid_rft_cold(cache_mut, radii, n, fkey, rho, mu, h);
        }
        let c_ref: &MechanicsCache = &*cache_mut;
        let body_rot = c_ref.last_rot;
        let use_planar_motor = !c_ref.has_3d_rest;
        let has_hub_edges = c_ref.has_hub_edges;
        let has_jacobi_hinges = c_ref.has_jacobi_hinges;
        let hot_nodes = c_ref.hot_nodes_slice();
        let cold_nodes = c_ref.cold_nodes_slice();
        let hot_hinges = c_ref.hot_hinges_slice();
        let hinge_meta = c_ref.hinge_meta_slice();
        let cross_struts = c_ref.struts_slice();
        let webs = c_ref.webs_slice();
        let n_h = hot_hinges.len();

        if any_hydro {
            for i in 0..n {
                let cn = &cold_nodes[i];
                target_len[i] = if hot_nodes[i].is_hydro {
                    let act = node_actuation.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                    cn.rest_len * (1.0 + cn.level_sign * 0.12 * act)
                } else {
                    cn.rest_len
                };
            }
        } else {
            for i in 0..n {
                target_len[i] = cold_nodes[i].rest_len;
            }
        }
        let n_cached_struts = if !cross_struts.is_empty() {
            Self::resolve_pelagic_struts_cold(c_ref, &target_len, strut_comp, any_hydro, &mut strut_targets)
        } else {
            0
        };

        let mut inv_a_arr = [0.0; ECAP];
        let mut d_inv_arr = [0.0; ECAP];
        let mut inv_dm_arr = [0.0; ECAP];
        let mut buoy_term = [0.0; CAP];
        let mut z_floor_arr = [0.0; CAP];
        let mut z_ceil_arr = [0.0; CAP];
        let mut const_buoy = 0.0;
        if HAS_WEBS || HAS_GRAVITY {
            for i in 0..n {
                let hn = &hot_nodes[i];
                let cn = &cold_nodes[i];
                if HAS_WEBS {
                    inv_a_arr[i] = hn.inv_a;
                    d_inv_arr[i] = hn.d_inv;
                    inv_dm_arr[i] = cn.inv_dm;
                }
                if HAS_GRAVITY {
                    let r_i = if any_hydro && hn.is_hydro {
                        radii[i]
                    } else {
                        cn.r0
                    };
                    let f_b = rho * cn.vol_m3 * env.gravity_ms2;
                    const_buoy += f_b;
                    let net_g = f_b - hn.mi * env.gravity_ms2;
                    buoy_term[i] = if HAS_WEBS { net_g } else { net_g * cn.inv_dm };
                    z_floor_arr[i] = env.ground_z_m + r_i;
                    z_ceil_arr[i] = env.sea_level_m - r_i;
                }
            }
        }

        let half_rho_par = 0.5 * rho * CD_PAR;
        let half_rho_perp = 0.5 * rho * CD_PERP;
        let inv_mt = c_ref.inv_total_mass;

        let mut acc = [[0.0f64; 3]; CAP];
        let mut ext_force = [[0.0f64; 3]; ECAP];
        let mut web_geom: [(usize, usize, usize, f64, [f64; 3]); WCAP] =
            [(0, 0, 0, 0.0, [0.0; 3]); WCAP];
        let mut n_wg = 0usize;
        let mut last_normal = 0.0;

        for sub in 0..N_SUB {
            if HAS_GRAVITY {
                last_normal = 0.0;
            }

            if sub == 0 || sub == 2 {
                let mut t_acc = [[0.0; 3]; CAP];
                let mut edge_dir = [[0.0; 3]; CAP];
                let mut t_deg = [0u8; CAP];
                for i in 1..n {
                    let p = hot_nodes[i].parent;
                    if p == 255 {
                        edge_dir[i] = [0.0; 3];
                        continue;
                    }
                    let pi = usize::from(p);
                    let dx = sub3(pos[i], pos[pi]);
                    let len2 = dot3(dx, dx);
                    if len2 > 1e-24 {
                        let inv_l = 1.0 / libm::sqrt(len2);
                        let e = [dx[0] * inv_l, dx[1] * inv_l, dx[2] * inv_l];
                        edge_dir[i] = e;
                        t_acc[i][0] += e[0];
                        t_acc[i][1] += e[1];
                        t_acc[i][2] += e[2];
                        t_deg[i] += 1;
                        t_acc[pi][0] += e[0];
                        t_acc[pi][1] += e[1];
                        t_acc[pi][2] += e[2];
                        t_deg[pi] += 1;
                    } else {
                        edge_dir[i] = [0.0; 3];
                    }
                }
                for i in 0..n {
                    tangents[i] = match t_deg[i] {
                        1 => t_acc[i],
                        0 => mat3_mul_vec(&body_rot, cold_nodes[i].rest_axis),
                        _ => {
                            let tn2 = dot3(t_acc[i], t_acc[i]);
                            if tn2 > 0.09 {
                                let inv_t = 1.0 / libm::sqrt(tn2);
                                [t_acc[i][0] * inv_t, t_acc[i][1] * inv_t, t_acc[i][2] * inv_t]
                            } else if hot_nodes[i].parent != 255 && dot3(edge_dir[i], edge_dir[i]) > 0.5 {
                                edge_dir[i]
                            } else {
                                mat3_mul_vec(&body_rot, cold_nodes[i].rest_axis)
                            }
                        }
                    };
                }
                if HAS_WEBS {
                    n_wg = 0;
                    let mut m_web = [0.0f64; CAP];
                    for &[ia, ib, ic] in webs {
                        let (a, b, c) = (usize::from(ia), usize::from(ib), usize::from(ic));
                        let ab = sub3(pos[b], pos[a]);
                        let ac = sub3(pos[c], pos[a]);
                        let cr = cross3(ab, ac);
                        let area2_sq = dot3(cr, cr);
                        if area2_sq <= 1e-32 {
                            continue;
                        }
                        let area2 = libm::sqrt(area2_sq);
                        let inv_a2 = 1.0 / area2;
                        let area = 0.5 * area2;
                        let normal = [cr[0] * inv_a2, cr[1] * inv_a2, cr[2] * inv_a2];
                        let added_scale = (1.0 / 3.0) * rho * area * libm::sqrt(area);
                        m_web[a] += added_scale;
                        m_web[b] += added_scale;
                        m_web[c] += added_scale;
                        if n_wg < web_geom.len() {
                            web_geom[n_wg] = (a, b, c, area, normal);
                            n_wg += 1;
                        }
                    }
                    for i in 0..n {
                        let hn = &hot_nodes[i];
                        let cn = &cold_nodes[i];
                        let mw = m_web[i];
                        if mw > 0.0 {
                            let cyl_added = if hn.is_hydro {
                                hydro_rft(cn, radii[i], rho, mu).1
                            } else {
                                rho * cn.cyl_added_per_rho
                            };
                            let alpha = (hn.mi + cyl_added + mw + h * cn.c_perp).max(1e-18);
                            let inv_a = 1.0 / alpha;
                            let inv_b = hn.inv_a + hn.d_inv;
                            inv_a_arr[i] = inv_a;
                            d_inv_arr[i] = inv_b - inv_a;
                            inv_dm_arr[i] = h / (hn.mi + cyl_added + mw).max(1e-18);
                        } else {
                            inv_a_arr[i] = hn.inv_a;
                            d_inv_arr[i] = hn.d_inv;
                            inv_dm_arr[i] = cn.inv_dm;
                        }
                    }
                }
            }

            if HAS_WEBS {
                for f in ext_force.iter_mut().take(n) {
                    *f = [0.0; 3];
                }
                for &(a, b, c, area, normal) in &web_geom[..n_wg] {
                    let v_rel = [
                        (vel[a][0] + vel[b][0] + vel[c][0]) * (1.0 / 3.0) - flow[0],
                        (vel[a][1] + vel[b][1] + vel[c][1]) * (1.0 / 3.0) - flow[1],
                        (vel[a][2] + vel[b][2] + vel[c][2]) * (1.0 / 3.0) - flow[2],
                    ];
                    let speed2 = dot3(v_rel, v_rel);
                    if speed2 > 1e-18 {
                        let speed = libm::sqrt(speed2);
                        let inv_sp = 1.0 / speed;
                        let v_hat = [v_rel[0] * inv_sp, v_rel[1] * inv_sp, v_rel[2] * inv_sp];
                        let sin_a = dot3(v_hat, normal).clamp(-1.0, 1.0);
                        let k_v = 1.8 * sin_a * sin_a - 0.08;
                        let k_n = -3.2 * sin_a;
                        let q_dyn = 0.5 * rho * speed2 * area;
                        let f_tot = [
                            q_dyn * (k_v * v_hat[0] + k_n * normal[0]),
                            q_dyn * (k_v * v_hat[1] + k_n * normal[1]),
                            q_dyn * (k_v * v_hat[2] + k_n * normal[2]),
                        ];
                        let f_mag_cap =
                            (hot_nodes[a].mi + hot_nodes[b].mi + hot_nodes[c].mi) * speed * (0.5 * inv_h);
                        let f_norm2 = dot3(f_tot, f_tot);
                        let scale = if f_norm2 > f_mag_cap * f_mag_cap && f_norm2 > 1e-24 {
                            f_mag_cap / libm::sqrt(f_norm2)
                        } else {
                            1.0
                        };
                        let s3 = scale * (1.0 / 3.0);
                        for idx in [a, b, c] {
                            ext_force[idx][0] += f_tot[0] * s3;
                            ext_force[idx][1] += f_tot[1] * s3;
                            ext_force[idx][2] += f_tot[2] * s3;
                        }
                    }
                }
            }

            // 2. Semi-implicit RFT viscous + quadratic anisotropic drag + Archimedes buoyancy prediction.
            for i in 0..n {
                old_pos[i] = pos[i];
                let hn = &hot_nodes[i];
                let t = tangents[i];
                let mut v_pre = vel[i];
                if HAS_WEBS {
                    let fx = ext_force[i][0] * h;
                    let fy = ext_force[i][1] * h;
                    let fz = ext_force[i][2] * h;
                    let ia = inv_a_arr[i];
                    let k = d_inv_arr[i] * (t[0] * fx + t[1] * fy + t[2] * fz);
                    v_pre[0] += ia * fx + k * t[0];
                    v_pre[1] += ia * fy + k * t[1];
                    v_pre[2] += ia * fz + k * t[2];
                }
                if HAS_GRAVITY {
                    v_pre[2] += if HAS_WEBS {
                        buoy_term[i] * inv_dm_arr[i]
                    } else {
                        buoy_term[i]
                    };
                }
                let rel = sub3(v_pre, flow);
                let v_par_s = dot3(rel, t);
                let v_par = [v_par_s * t[0], v_par_s * t[1], v_par_s * t[2]];
                let v_perp = sub3(rel, v_par);
                let sp_par = v_par_s.abs();
                let vp2 = dot3(v_perp, v_perp);
                let sp_perp = if vp2 > 0.0 { libm::sqrt(vp2) } else { 0.0 };
                let (d_par, d_perp) = if HAS_WEBS {
                    let cn = &cold_nodes[i];
                    let inv_dm = inv_dm_arr[i];
                    let area = cn.area;
                    (
                        1.0 + (cn.c_par + half_rho_par * area * sp_par) * inv_dm,
                        1.0 + (cn.c_perp + half_rho_perp * area * sp_perp) * inv_dm,
                    )
                } else {
                    (
                        hn.c_par_dm + hn.c_q_par_dm * sp_par,
                        hn.c_perp_dm + hn.c_q_perp_dm * sp_perp,
                    )
                };
                let inv_pp = 1.0 / (d_par * d_perp);
                let s_par = d_perp * inv_pp;
                let s_perp = d_par * inv_pp;
                pos[i][0] += h * (flow[0] + v_par[0] * s_par + v_perp[0] * s_perp);
                pos[i][1] += h * (flow[1] + v_par[1] * s_par + v_perp[1] * s_perp);
                pos[i][2] += h * (flow[2] + v_par[2] * s_par + v_perp[2] * s_perp);
            }

            let plane_n = if use_planar_motor {
                Self::project_planar_body_momentum_neutral(pos, hot_nodes, n, inv_mt, &body_rot)
            } else {
                [0.0, 0.0, 1.0]
            };

            // 3. Alternating Gauss-Seidel length + bending hinge projections (matrix-free W_v).
            let reverse = sub % 2 == 1;
            if has_hub_edges {
                for a in &mut acc[..n] {
                    *a = [0.0; 3];
                }
            }
            for k in 1..n {
                let i = if reverse { n - k } else { k };
                let p = hot_nodes[i].parent;
                if p == 255 {
                    continue;
                }
                let pi = usize::from(p);
                let dx = sub3(pos[i], pos[pi]);
                let l2 = dot3(dx, dx);
                if !(l2 >= 1e-30) {
                    continue;
                }
                let l = libm::sqrt(l2);
                let ti = tangents[i];
                let (iai, dii) = if HAS_WEBS {
                    (inv_a_arr[i], d_inv_arr[i])
                } else {
                    (hot_nodes[i].inv_a, hot_nodes[i].d_inv)
                };
                let ki = dii * dot3(ti, dx);
                let wi_dx = [iai * dx[0] + ki * ti[0], iai * dx[1] + ki * ti[1], iai * dx[2] + ki * ti[2]];
                let tp = tangents[pi];
                let (iap, dip) = if HAS_WEBS {
                    (inv_a_arr[pi], d_inv_arr[pi])
                } else {
                    (hot_nodes[pi].inv_a, hot_nodes[pi].d_inv)
                };
                let kp = dip * dot3(tp, dx);
                let wp_dx = [iap * dx[0] + kp * tp[0], iap * dx[1] + kp * tp[1], iap * dx[2] + kp * tp[2]];
                let denom_dx = dot3(dx, wi_dx) + dot3(dx, wp_dx) + len_comp * l2;
                if !(denom_dx > 1e-24 * l2) {
                    continue;
                }
                let lambda = l * (l - target_len[i]) / denom_dx;
                let ejw = hot_nodes[i].edge_jacobi_w;
                if has_hub_edges && ejw < 0.999 {
                    let s = ejw * lambda;
                    acc[i][0] -= s * wi_dx[0];
                    acc[i][1] -= s * wi_dx[1];
                    acc[i][2] -= s * wi_dx[2];
                    acc[pi][0] += s * wp_dx[0];
                    acc[pi][1] += s * wp_dx[1];
                    acc[pi][2] += s * wp_dx[2];
                } else {
                    pos[i][0] -= lambda * wi_dx[0];
                    pos[i][1] -= lambda * wi_dx[1];
                    pos[i][2] -= lambda * wi_dx[2];
                    pos[pi][0] += lambda * wp_dx[0];
                    pos[pi][1] += lambda * wp_dx[1];
                    pos[pi][2] += lambda * wp_dx[2];
                }
            }
            if has_hub_edges {
                for i in 0..n {
                    pos[i][0] += acc[i][0];
                    pos[i][1] += acc[i][1];
                    pos[i][2] += acc[i][2];
                }
            }

            if has_jacobi_hinges {
                for a in &mut acc[..n] {
                    *a = [0.0; 3];
                }
            }
            for k in 0..n_h {
                let hg = hot_hinges[if reverse { n_h - 1 - k } else { k }];
                let (a, b, c) = (usize::from(hg.a), usize::from(hg.b), usize::from(hg.c));
                let u = sub3(pos[a], pos[b]);
                let v = sub3(pos[c], pos[b]);
                let u2 = dot3(u, u);
                let v2 = dot3(v, v);
                if !(u2 >= 1e-24 && v2 >= 1e-24) {
                    continue;
                }
                let u2v2 = u2 * v2;
                if !(u2v2 >= 1e-48) {
                    continue;
                }
                let uv_dot = -dot3(u, v);
                let w = cross3(v, u);
                let w2 = dot3(w, w);
                let comp = if hg.is_root_ring { 4.0 * hinge_comp } else { hinge_comp };
                let (iaa, dia) = if HAS_WEBS {
                    (inv_a_arr[a], d_inv_arr[a])
                } else {
                    (hot_nodes[a].inv_a, hot_nodes[a].d_inv)
                };
                let (iab, dib) = if HAS_WEBS {
                    (inv_a_arr[b], d_inv_arr[b])
                } else {
                    (hot_nodes[b].inv_a, hot_nodes[b].d_inv)
                };
                let (iac, dic) = if HAS_WEBS {
                    (inv_a_arr[c], d_inv_arr[c])
                } else {
                    (hot_nodes[c].inv_a, hot_nodes[c].d_inv)
                };
                let ta = tangents[a];
                let tb = tangents[b];
                let tc = tangents[c];
                let (err, raw_lt, wa_t, wb_t, wc_t) = if use_planar_motor && !hg.unsigned_3d {
                    let n_use = if dot3(hg.n_active, plane_n) < 0.0 {
                        [-plane_n[0], -plane_n[1], -plane_n[2]]
                    } else {
                        plane_n
                    };
                    let Some((err, [g_a, g_b, g_c])) =
                        projected_plane_hinge_grad(u, v, u2, v2, n_use, hg.target)
                    else {
                        continue;
                    };
                    let ka = dia * dot3(ta, g_a);
                    let wa = [
                        iaa * g_a[0] + ka * ta[0],
                        iaa * g_a[1] + ka * ta[1],
                        iaa * g_a[2] + ka * ta[2],
                    ];
                    let kb = dib * dot3(tb, g_b);
                    let wb = [
                        iab * g_b[0] + kb * tb[0],
                        iab * g_b[1] + kb * tb[1],
                        iab * g_b[2] + kb * tb[2],
                    ];
                    let kc = dic * dot3(tc, g_c);
                    let wc = [
                        iac * g_c[0] + kc * tc[0],
                        iac * g_c[1] + kc * tc[1],
                        iac * g_c[2] + kc * tc[2],
                    ];
                    let denom = dot3(g_a, wa) + dot3(g_b, wb) + dot3(g_c, wc) + comp;
                    if !(denom > 1e-24 && denom.is_finite()) {
                        continue;
                    }
                    (err, -err / denom, wa, wb, wc)
                } else {
                    if w2 <= 1e-8 * u2v2 {
                        Self::step_hinge_collinear_cold(
                            u,
                            v,
                            u2,
                            v2,
                            uv_dot,
                            hg.n_active,
                            &body_rot,
                            hg.target,
                            hg.unsigned_3d,
                            comp,
                            has_jacobi_hinges,
                            hg.jacobi_w,
                            a,
                            b,
                            c,
                            iaa,
                            dia,
                            iab,
                            dib,
                            iac,
                            dic,
                            ta,
                            tb,
                            tc,
                            pos,
                            &mut acc[..n],
                        );
                        continue;
                    }
                    let inv_u2v2 = 1.0 / u2v2;
                    let w_len = libm::sqrt(w2);
                    let lu_lv = libm::sqrt(u2v2);
                    let inv_u2 = v2 * inv_u2v2;
                    let inv_v2 = u2 * inv_u2v2;
                    let ca = cross3(w, u);
                    let cc = cross3(w, v);
                    let g_a_t = [-ca[0] * inv_u2, -ca[1] * inv_u2, -ca[2] * inv_u2];
                    let g_c_t = [cc[0] * inv_v2, cc[1] * inv_v2, cc[2] * inv_v2];
                    let g_b_t = [
                        -(g_a_t[0] + g_c_t[0]),
                        -(g_a_t[1] + g_c_t[1]),
                        -(g_a_t[2] + g_c_t[2]),
                    ];
                    let ka_t = dia * dot3(ta, g_a_t);
                    let wa_t = [
                        iaa * g_a_t[0] + ka_t * ta[0],
                        iaa * g_a_t[1] + ka_t * ta[1],
                        iaa * g_a_t[2] + ka_t * ta[2],
                    ];
                    let kb_t = dib * dot3(tb, g_b_t);
                    let wb_t = [
                        iab * g_b_t[0] + kb_t * tb[0],
                        iab * g_b_t[1] + kb_t * tb[1],
                        iab * g_b_t[2] + kb_t * tb[2],
                    ];
                    let kc_t = dic * dot3(tc, g_c_t);
                    let wc_t = [
                        iac * g_c_t[0] + kc_t * tc[0],
                        iac * g_c_t[1] + kc_t * tc[1],
                        iac * g_c_t[2] + kc_t * tc[2],
                    ];
                    let denom_t_mass =
                        dot3(g_a_t, wa_t) + dot3(g_b_t, wb_t) + dot3(g_c_t, wc_t) + w2 * comp;
                    if !(denom_t_mass > 1e-24 * w2 && denom_t_mass.is_finite()) {
                        continue;
                    }
                    let denom_ang = if uv_dot >= 0.0 {
                        lu_lv + uv_dot
                    } else {
                        lu_lv - uv_dot
                    };
                    let (err, inv_dm) = if hg.unsigned_3d {
                        let inv_both = 1.0 / (denom_ang * denom_t_mass);
                        let inv_da = denom_t_mass * inv_both;
                        let inv_dm = denom_ang * inv_both;
                        let t_arg = (w_len * inv_da).clamp(0.0, 1.0);
                        let theta = if uv_dot >= 0.0 {
                            2.0 * fast_atan_01(t_arg)
                        } else {
                            std::f64::consts::PI - 2.0 * fast_atan_01(t_arg)
                        };
                        (theta - hg.target, inv_dm)
                    } else {
                        let w_da = w_len * denom_ang;
                        let inv_all = 1.0 / (w_da * denom_t_mass);
                        let inv_dm = w_da * inv_all;
                        let inv_w_da = denom_t_mass * inv_all;
                        let inv_w = denom_ang * inv_w_da;
                        let inv_da = w_len * inv_w_da;
                        let bh_dot_n = dot3(w, hg.n_active) * inv_w;
                        let t_arg = (w_len * inv_da).clamp(0.0, 1.0);
                        let theta = if uv_dot >= 0.0 {
                            2.0 * fast_atan_01(t_arg)
                        } else {
                            std::f64::consts::PI - 2.0 * fast_atan_01(t_arg)
                        };
                        if uv_dot > 0.0 && w2 < 0.02 * u2v2 && bh_dot_n.abs() < 0.5 {
                            let (err_c, [ga_c, gb_c, gc_c]) = hinge_out_of_plane_cold(
                                u,
                                v,
                                inv_u2,
                                inv_v2,
                                w,
                                inv_w,
                                theta,
                                hg.n_active,
                                hg.target,
                            );
                            Self::apply_hinge_grad_cold(
                                err_c,
                                ga_c,
                                gb_c,
                                gc_c,
                                comp,
                                has_jacobi_hinges,
                                hg.jacobi_w,
                                a,
                                b,
                                c,
                                iaa,
                                dia,
                                iab,
                                dib,
                                iac,
                                dic,
                                ta,
                                tb,
                                tc,
                                pos,
                                &mut acc[..n],
                            );
                            continue;
                        }
                        (theta - hg.target * bh_dot_n, inv_dm)
                    };
                    (err, (-err * w_len) * inv_dm, wa_t, wb_t, wc_t)
                };
                let lambda_t = if err.abs() <= 0.20 {
                    raw_lt
                } else {
                    capped_hinge_step_cold(raw_lt, wa_t, wb_t, wc_t)
                };
                if has_jacobi_hinges && hg.jacobi_w < 0.999 {
                    let s = hg.jacobi_w * lambda_t;
                    acc[a][0] += s * wa_t[0];
                    acc[a][1] += s * wa_t[1];
                    acc[a][2] += s * wa_t[2];
                    acc[b][0] += s * wb_t[0];
                    acc[b][1] += s * wb_t[1];
                    acc[b][2] += s * wb_t[2];
                    acc[c][0] += s * wc_t[0];
                    acc[c][1] += s * wc_t[1];
                    acc[c][2] += s * wc_t[2];
                } else {
                    pos[a][0] += lambda_t * wa_t[0];
                    pos[a][1] += lambda_t * wa_t[1];
                    pos[a][2] += lambda_t * wa_t[2];
                    pos[b][0] += lambda_t * wb_t[0];
                    pos[b][1] += lambda_t * wb_t[1];
                    pos[b][2] += lambda_t * wb_t[2];
                    pos[c][0] += lambda_t * wc_t[0];
                    pos[c][1] += lambda_t * wc_t[1];
                    pos[c][2] += lambda_t * wc_t[2];
                }
            }
            if has_jacobi_hinges {
                for i in 0..n {
                    pos[i][0] += acc[i][0];
                    pos[i][1] += acc[i][1];
                    pos[i][2] += acc[i][2];
                }
            }

            if !cross_struts.is_empty() {
                Self::solve_pelagic_struts_cold(
                    cross_struts,
                    &strut_targets,
                    n_cached_struts,
                    &target_len[..n],
                    hot_hinges,
                    hinge_meta,
                    hot_nodes,
                    &tangents[..n],
                    &inv_a_arr[..ECAP.min(n)],
                    &d_inv_arr[..ECAP.min(n)],
                    HAS_WEBS,
                    strut_comp,
                    any_hydro,
                    pos,
                );
            }

            // 3b & 4. Fused seabed/surface meniscus clamp + velocity derivation; fast COM-relative guard.
            let mut fast_trip = false;
            for i in 0..n {
                if HAS_GRAVITY {
                    let z_floor = z_floor_arr[i];
                    if pos[i][2] < z_floor {
                        let pen = z_floor - pos[i][2];
                        pos[i][2] = z_floor;
                        last_normal += hot_nodes[i].mi * (pen * inv_h2 + env.gravity_ms2);
                    } else {
                        let z_ceil = z_ceil_arr[i];
                        if pos[i][2] > z_ceil {
                            pos[i][2] = z_ceil;
                        }
                    }
                }
                let dx = pos[i][0] - old_pos[i][0];
                let dy = pos[i][1] - old_pos[i][1];
                let dz = pos[i][2] - old_pos[i][2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if !(d2 <= 0.00015625) {
                    fast_trip = true;
                }
                vel[i] = [dx * inv_h, dy * inv_h, dz * inv_h];
            }
            if fast_trip
                && maybe_clamp_substep_rel_cold(
                    substep_guard_entries,
                    substep_clamp_count,
                    substep_nonfinite_recoveries,
                    pos,
                    &old_pos[..n],
                    vel,
                    hot_nodes,
                    inv_mt,
                    inv_h,
                )
                && HAS_GRAVITY
            {
                Self::clamp_substep_gravity_cold(
                    n,
                    &z_floor_arr[..n],
                    &z_ceil_arr[..n],
                    &old_pos[..n],
                    pos,
                    vel,
                    inv_h,
                );
            }
        }

        if any_hydro {
            Self::update_hydro_radii_cold(c_ref, pos, radii, n);
        }

        *last_contact_normal_n = last_normal;
        *last_buoyancy_n = if HAS_GRAVITY { const_buoy } else { 0.0 };
    }

    #[inline(always)]
    pub(crate) fn prefetch_hot(&self) {
        if let Some(cache_ptr) = self.cache.as_deref() {
            crate::simd2::prefetch_t0(cache_ptr);
            crate::simd2::prefetch_t0(&cache_ptr.hot_nodes_inline[0]);
            crate::simd2::prefetch_t0(&cache_ptr.hot_hinges_inline[0]);
        }
        if !self.pos.is_empty() {
            crate::simd2::prefetch_t0(self.pos.as_ptr());
            crate::simd2::prefetch_t0(self.velocity.as_ptr());
        }
    }

    /// Pack broad compatibility key + exact ordered topology signature `(pair_key_base, topo_sig)`
    /// for 2-body SIMD pelagic pairing (`None` if `n > 8`, `n < 2`, `n_hinges > 16`, `n_struts > 8`, or near/above air-water/bed).
    #[inline]
    pub fn pelagic_pair_keys(
        &mut self,
        g: &Graph,
        n: usize,
        ground_z_m: f64,
        sea_level_m: f64,
    ) -> Option<(u32, u64)> {
        if !(2..=INLINE_NODES).contains(&n)
            || self.pos.len() < n
            || self.velocity.len() < n
            || self.radii.len() < n
        {
            return None;
        }
        self.ensure_cache(g, n);
        let c = self.cache.as_deref()?;
        if c.pair_key_base == u32::MAX {
            return None;
        }
        let cold = c.cold_nodes_slice();
        let z_lim = sea_level_m + 1e-9;
        if !c.any_hydro {
            if !(ground_z_m + 2.0 * c.max_r0 < sea_level_m) {
                return None;
            }
            for i in 0..n {
                if !(self.pos[i][2] + cold[i].r0 <= z_lim) {
                    return None;
                }
            }
        } else {
            let hot = c.hot_nodes_slice();
            for i in 0..n {
                let r_i = if hot[i].is_hydro {
                    self.radii[i]
                } else {
                    cold[i].r0
                };
                let pz = self.pos[i][2];
                if !(pz + r_i <= z_lim && ground_z_m + 2.0 * r_i < sea_level_m) {
                    return None;
                }
            }
        }
        Some((c.pair_key_base, c.topo_sig))
    }

    /// Pack structural/submergence compatibility key for 2-body SIMD pelagic pairing (`None` if
    /// `n > 8`, `n < 2`, `n_hinges > 31`, or near/above air-water/bed).
    #[inline]
    pub fn pelagic_pair_key(
        &mut self,
        g: &Graph,
        n: usize,
        ground_z_m: f64,
        sea_level_m: f64,
    ) -> Option<u32> {
        self.pelagic_pair_keys(g, n, ground_z_m, sea_level_m)
            .map(|(k, _)| k)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_pelagic_edge_scalar_one(
        i: usize,
        p: u8,
        target_l: f64,
        len_comp: f64,
        has_webs: bool,
        has_hub_edges: bool,
        hot_nodes: &[HotNode],
        tangents: &[[f64; 3]],
        inv_a_arr: &[f64],
        d_inv_arr: &[f64],
        pos: &mut [[f64; 3]],
        acc: &mut [[f64; 3]],
    ) {
        if p == 255 {
            return;
        }
        let pi = usize::from(p);
        let dx = sub3(pos[i], pos[pi]);
        let l2 = dot3(dx, dx);
        if !(l2 >= 1e-30) {
            return;
        }
        let l = libm::sqrt(l2);
        let ti = tangents[i];
        let (iai, dii) = if has_webs {
            (inv_a_arr[i], d_inv_arr[i])
        } else {
            (hot_nodes[i].inv_a, hot_nodes[i].d_inv)
        };
        let ki = dii * dot3(ti, dx);
        let wi_dx = [
            iai * dx[0] + ki * ti[0],
            iai * dx[1] + ki * ti[1],
            iai * dx[2] + ki * ti[2],
        ];
        let tp = tangents[pi];
        let (iap, dip) = if has_webs {
            (inv_a_arr[pi], d_inv_arr[pi])
        } else {
            (hot_nodes[pi].inv_a, hot_nodes[pi].d_inv)
        };
        let kp = dip * dot3(tp, dx);
        let wp_dx = [
            iap * dx[0] + kp * tp[0],
            iap * dx[1] + kp * tp[1],
            iap * dx[2] + kp * tp[2],
        ];
        let denom_dx = dot3(dx, wi_dx) + dot3(dx, wp_dx) + len_comp * l2;
        if !(denom_dx > 1e-24 * l2) {
            return;
        }
        let lambda = l * (l - target_l) / denom_dx;
        let ejw = hot_nodes[i].edge_jacobi_w;
        if has_hub_edges && ejw < 0.999 {
            let s = ejw * lambda;
            acc[i][0] -= s * wi_dx[0];
            acc[i][1] -= s * wi_dx[1];
            acc[i][2] -= s * wi_dx[2];
            acc[pi][0] += s * wp_dx[0];
            acc[pi][1] += s * wp_dx[1];
            acc[pi][2] += s * wp_dx[2];
        } else {
            pos[i][0] -= lambda * wi_dx[0];
            pos[i][1] -= lambda * wi_dx[1];
            pos[i][2] -= lambda * wi_dx[2];
            pos[pi][0] += lambda * wp_dx[0];
            pos[pi][1] += lambda * wp_dx[1];
            pos[pi][2] += lambda * wp_dx[2];
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_pelagic_hinge_scalar_one(
        hg: &HotHinge,
        hinge_comp: f64,
        has_webs: bool,
        has_jacobi_hinges: bool,
        use_planar_motor: bool,
        plane_n: [f64; 3],
        body_rot: &Mat3,
        hot_nodes: &[HotNode],
        tangents: &[[f64; 3]],
        inv_a_arr: &[f64],
        d_inv_arr: &[f64],
        pos: &mut [[f64; 3]],
        acc: &mut [[f64; 3]],
    ) {
        let (a, b, c) = (usize::from(hg.a), usize::from(hg.b), usize::from(hg.c));
        let u = sub3(pos[a], pos[b]);
        let v = sub3(pos[c], pos[b]);
        let u2 = dot3(u, u);
        let v2 = dot3(v, v);
        if !(u2 >= 1e-24 && v2 >= 1e-24) {
            return;
        }
        let u2v2 = u2 * v2;
        if !(u2v2 >= 1e-48) {
            return;
        }
        let uv_dot = -dot3(u, v);
        let w = cross3(v, u);
        let w2 = dot3(w, w);
        let comp = if hg.is_root_ring { 4.0 * hinge_comp } else { hinge_comp };
        let (iaa, dia) = if has_webs {
            (inv_a_arr[a], d_inv_arr[a])
        } else {
            (hot_nodes[a].inv_a, hot_nodes[a].d_inv)
        };
        let (iab, dib) = if has_webs {
            (inv_a_arr[b], d_inv_arr[b])
        } else {
            (hot_nodes[b].inv_a, hot_nodes[b].d_inv)
        };
        let (iac, dic) = if has_webs {
            (inv_a_arr[c], d_inv_arr[c])
        } else {
            (hot_nodes[c].inv_a, hot_nodes[c].d_inv)
        };
        let ta = tangents[a];
        let tb = tangents[b];
        let tc = tangents[c];
        let (err, raw_lt, wa_t, wb_t, wc_t) = if use_planar_motor && !hg.unsigned_3d {
            let n_use = if dot3(hg.n_active, plane_n) < 0.0 {
                [-plane_n[0], -plane_n[1], -plane_n[2]]
            } else {
                plane_n
            };
            let Some((err, [g_a, g_b, g_c])) =
                projected_plane_hinge_grad(u, v, u2, v2, n_use, hg.target)
            else {
                return;
            };
            let ka = dia * dot3(ta, g_a);
            let wa = [
                iaa * g_a[0] + ka * ta[0],
                iaa * g_a[1] + ka * ta[1],
                iaa * g_a[2] + ka * ta[2],
            ];
            let kb = dib * dot3(tb, g_b);
            let wb = [
                iab * g_b[0] + kb * tb[0],
                iab * g_b[1] + kb * tb[1],
                iab * g_b[2] + kb * tb[2],
            ];
            let kc = dic * dot3(tc, g_c);
            let wc = [
                iac * g_c[0] + kc * tc[0],
                iac * g_c[1] + kc * tc[1],
                iac * g_c[2] + kc * tc[2],
            ];
            let denom = dot3(g_a, wa) + dot3(g_b, wb) + dot3(g_c, wc) + comp;
            if !(denom > 1e-24 && denom.is_finite()) {
                return;
            }
            (err, -err / denom, wa, wb, wc)
        } else {
            if w2 <= 1e-8 * u2v2 {
                Self::step_hinge_collinear_cold(
                    u,
                    v,
                    u2,
                    v2,
                    uv_dot,
                    hg.n_active,
                    body_rot,
                    hg.target,
                    hg.unsigned_3d,
                    comp,
                    has_jacobi_hinges,
                    hg.jacobi_w,
                    a,
                    b,
                    c,
                    iaa,
                    dia,
                    iab,
                    dib,
                    iac,
                    dic,
                    ta,
                    tb,
                    tc,
                    pos,
                    acc,
                );
                return;
            }
            let inv_u2v2 = 1.0 / u2v2;
            let w_len = libm::sqrt(w2);
            let lu_lv = libm::sqrt(u2v2);
            let inv_u2 = v2 * inv_u2v2;
            let inv_v2 = u2 * inv_u2v2;
            let ca = cross3(w, u);
            let cc = cross3(w, v);
            let g_a_t = [-ca[0] * inv_u2, -ca[1] * inv_u2, -ca[2] * inv_u2];
            let g_c_t = [cc[0] * inv_v2, cc[1] * inv_v2, cc[2] * inv_v2];
            let g_b_t = [
                -(g_a_t[0] + g_c_t[0]),
                -(g_a_t[1] + g_c_t[1]),
                -(g_a_t[2] + g_c_t[2]),
            ];
            let ka_t = dia * dot3(ta, g_a_t);
            let wa_t = [
                iaa * g_a_t[0] + ka_t * ta[0],
                iaa * g_a_t[1] + ka_t * ta[1],
                iaa * g_a_t[2] + ka_t * ta[2],
            ];
            let kb_t = dib * dot3(tb, g_b_t);
            let wb_t = [
                iab * g_b_t[0] + kb_t * tb[0],
                iab * g_b_t[1] + kb_t * tb[1],
                iab * g_b_t[2] + kb_t * tb[2],
            ];
            let kc_t = dic * dot3(tc, g_c_t);
            let wc_t = [
                iac * g_c_t[0] + kc_t * tc[0],
                iac * g_c_t[1] + kc_t * tc[1],
                iac * g_c_t[2] + kc_t * tc[2],
            ];
            let denom_t_mass =
                dot3(g_a_t, wa_t) + dot3(g_b_t, wb_t) + dot3(g_c_t, wc_t) + w2 * comp;
            if !(denom_t_mass > 1e-24 * w2 && denom_t_mass.is_finite()) {
                return;
            }
            let denom_ang = if uv_dot >= 0.0 {
                lu_lv + uv_dot
            } else {
                lu_lv - uv_dot
            };
            let (err, inv_dm) = if hg.unsigned_3d {
                let inv_both = 1.0 / (denom_ang * denom_t_mass);
                let inv_da = denom_t_mass * inv_both;
                let inv_dm = denom_ang * inv_both;
                let t_arg = (w_len * inv_da).clamp(0.0, 1.0);
                let theta = if uv_dot >= 0.0 {
                    2.0 * fast_atan_01(t_arg)
                } else {
                    std::f64::consts::PI - 2.0 * fast_atan_01(t_arg)
                };
                (theta - hg.target, inv_dm)
            } else {
                let w_da = w_len * denom_ang;
                let inv_all = 1.0 / (w_da * denom_t_mass);
                let inv_dm = w_da * inv_all;
                let inv_w_da = denom_t_mass * inv_all;
                let inv_w = denom_ang * inv_w_da;
                let inv_da = w_len * inv_w_da;
                let bh_dot_n = dot3(w, hg.n_active) * inv_w;
                let t_arg = (w_len * inv_da).clamp(0.0, 1.0);
                let theta = if uv_dot >= 0.0 {
                    2.0 * fast_atan_01(t_arg)
                } else {
                    std::f64::consts::PI - 2.0 * fast_atan_01(t_arg)
                };
                if uv_dot > 0.0 && w2 < 0.02 * u2v2 && bh_dot_n.abs() < 0.5 {
                    let (err_c, [ga_c, gb_c, gc_c]) = hinge_out_of_plane_cold(
                        u,
                        v,
                        inv_u2,
                        inv_v2,
                        w,
                        inv_w,
                        theta,
                        hg.n_active,
                        hg.target,
                    );
                    Self::apply_hinge_grad_cold(
                        err_c,
                        ga_c,
                        gb_c,
                        gc_c,
                        comp,
                        has_jacobi_hinges,
                        hg.jacobi_w,
                        a,
                        b,
                        c,
                        iaa,
                        dia,
                        iab,
                        dib,
                        iac,
                        dic,
                        ta,
                        tb,
                        tc,
                        pos,
                        acc,
                    );
                    return;
                }
                (theta - hg.target * bh_dot_n, inv_dm)
            };
            (err, (-err * w_len) * inv_dm, wa_t, wb_t, wc_t)
        };
        let lambda_t = if err.abs() <= 0.20 {
            raw_lt
        } else {
            capped_hinge_step_cold(raw_lt, wa_t, wb_t, wc_t)
        };
        if has_jacobi_hinges && hg.jacobi_w < 0.999 {
            let s = hg.jacobi_w * lambda_t;
            acc[a][0] += s * wa_t[0];
            acc[a][1] += s * wa_t[1];
            acc[a][2] += s * wa_t[2];
            acc[b][0] += s * wb_t[0];
            acc[b][1] += s * wb_t[1];
            acc[b][2] += s * wb_t[2];
            acc[c][0] += s * wc_t[0];
            acc[c][1] += s * wc_t[1];
            acc[c][2] += s * wc_t[2];
        } else {
            pos[a][0] += lambda_t * wa_t[0];
            pos[a][1] += lambda_t * wa_t[1];
            pos[a][2] += lambda_t * wa_t[2];
            pos[b][0] += lambda_t * wb_t[0];
            pos[b][1] += lambda_t * wb_t[1];
            pos[b][2] += lambda_t * wb_t[2];
            pos[c][0] += lambda_t * wc_t[0];
            pos[c][1] += lambda_t * wc_t[1];
            pos[c][2] += lambda_t * wc_t[2];
        }
    }

    #[inline(always)]
    fn finish_post_step_scalar(
        cache: &mut MechanicsCache,
        cached_rot: &mut Option<Mat3>,
        pos: &[[f64; 3]],
        radii: &[f64],
        n: usize,
        inv_mt: f64,
        bx: f64,
        by: f64,
        bz: f64,
        rest_fwd: f64,
    ) -> ([f64; 3], Option<f64>, f64, f64, f64) {
        let (mut ax, mut ay, mut az, mut s_c, mut s_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut z_lo = f64::INFINITY;
        let mut z_hi = f64::NEG_INFINITY;
        let p0 = pos[0];
        let rest_3d = cache.has_3d_rest;
        let mut has_3d_z = rest_3d;
        let mut cov = [[0.0f64; 3]; 3];
        {
            let hot = cache.hot_nodes_slice();
            let cold = cache.cold_nodes_slice();
            if rest_3d {
                for i in 0..n {
                    let hn = &hot[i];
                    let cn = &cold[i];
                    let p = pos[i];
                    let r_i = if hn.is_hydro { radii[i] } else { cn.r0 };
                    if p[2] - r_i < z_lo { z_lo = p[2] - r_i; }
                    if p[2] + r_i > z_hi { z_hi = p[2] + r_i; }
                    let dp = sub3(p, p0);
                    ax += hn.mi * p[0];
                    ay += hn.mi * p[1];
                    az += hn.mi * p[2];
                    let mr = cn.m_rest_xyz;
                    s_c += mr[0] * dp[0] + mr[1] * dp[1];
                    s_s += mr[0] * dp[1] - mr[1] * dp[0];
                    for row in 0..3 {
                        let pr = dp[row];
                        cov[row][0] += pr * mr[0];
                        cov[row][1] += pr * mr[1];
                        cov[row][2] += pr * mr[2];
                    }
                }
            } else {
                let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) =
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..n {
                    let hn = &hot[i];
                    let cn = &cold[i];
                    let p = pos[i];
                    let r_i = if hn.is_hydro { radii[i] } else { cn.r0 };
                    if p[2] - r_i < z_lo { z_lo = p[2] - r_i; }
                    if p[2] + r_i > z_hi { z_hi = p[2] + r_i; }
                    let dp = sub3(p, p0);
                    ax += hn.mi * p[0];
                    ay += hn.mi * p[1];
                    az += hn.mi * p[2];
                    let mr = cn.m_rest_xyz;
                    c00 += dp[0] * mr[0];
                    c01 += dp[0] * mr[1];
                    c10 += dp[1] * mr[0];
                    c11 += dp[1] * mr[1];
                    c20 += dp[2] * mr[0];
                    c21 += dp[2] * mr[1];
                    if dp[2].abs() > 1e-9 {
                        has_3d_z = true;
                    }
                }
                s_c = c00 + c11;
                s_s = c10 - c01;
                cov = [[c00, c01, 0.0], [c10, c11, 0.0], [c20, c21, 0.0]];
            }
        }
        let r2 = s_c * s_c + s_s * s_s;
        let yaw = if cache.has_planar_extent && r2 > cache.rest_inertia_sq_tol {
            let inv_r = 1.0 / libm::sqrt(r2);
            let cy = s_c * inv_r;
            let sy = s_s * inv_r;
            let rot = if has_3d_z {
                extract_so3_rotation(&cov, cy, sy)
            } else {
                [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
            };
            cache.last_cy = cy;
            cache.last_sy = sy;
            cache.last_rot = rot;
            *cached_rot = Some(rot);
            let yaw = if has_3d_z {
                let [cf, sf] = cache.rest_fwd_cs;
                let fw = mat3_mul_vec(&rot, [cf, sf, 0.0]);
                if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                    libm::atan2(fw[1], fw[0]) - rest_fwd
                } else {
                    libm::atan2(s_s, s_c)
                }
            } else {
                libm::atan2(s_s, s_c)
            };
            cache.last_yaw = Some(yaw);
            cache.yaw_valid = true;
            Some(yaw)
        } else if has_3d_z {
            let cov_n2: f64 = cov.iter().flatten().map(|&v| v * v).sum();
            let cov_tol = cache.rest_inertia_sq_tol.max(1e-36);
            if cov_n2 > cov_tol {
                let (seed_cy, seed_sy) = {
                    let c2_s2 = cache.last_cy * cache.last_cy + cache.last_sy * cache.last_sy;
                    if c2_s2 > 0.5 {
                        normalize_planar_seed(cache.last_cy, cache.last_sy)
                    } else {
                        (1.0, 0.0)
                    }
                };
                let rot = extract_so3_rotation(&cov, seed_cy, seed_sy);
                cache.last_rot = rot;
                *cached_rot = Some(rot);
                let [cf, sf] = cache.rest_fwd_cs;
                let fw = mat3_mul_vec(&rot, [cf, sf, 0.0]);
                let fw2 = fw[0] * fw[0] + fw[1] * fw[1];
                let yaw_opt = if fw2 > 1e-8 {
                    let inv_fw = 1.0 / libm::sqrt(fw2);
                    cache.last_cy = fw[0] * inv_fw;
                    cache.last_sy = fw[1] * inv_fw;
                    Some(libm::atan2(fw[1], fw[0]) - rest_fwd)
                } else {
                    let (cy_s, sy_s) = normalize_planar_seed(rot[0][0], rot[1][0]);
                    cache.last_cy = cy_s;
                    cache.last_sy = sy_s;
                    None
                };
                cache.last_yaw = yaw_opt;
                cache.yaw_valid = true;
                yaw_opt
            } else {
                cache.last_yaw = None;
                cache.yaw_valid = true;
                None
            }
        } else {
            cache.last_yaw = None;
            cache.yaw_valid = true;
            None
        };
        ([(ax - bx) * inv_mt, (ay - by) * inv_mt, (az - bz) * inv_mt], yaw, rest_fwd, z_lo, z_hi)
    }

    #[inline(always)]
    fn finish_post_step_so3_tails(
        cache: &mut MechanicsCache,
        cached_rot: &mut Option<Mat3>,
        cov: &Mat3,
        has_3d_z: bool,
        s_c: f64,
        s_s: f64,
        r2: f64,
        rest_fwd: f64,
    ) -> Option<f64> {
        if has_3d_z {
            let cov_n2: f64 = cov.iter().flatten().map(|&v| v * v).sum();
            let cov_tol = cache.rest_inertia_sq_tol.max(1e-36);
            let _ = (s_c, s_s, r2);
            if cov_n2 > cov_tol {
                let (seed_cy, seed_sy) = {
                    let c2_s2 = cache.last_cy * cache.last_cy + cache.last_sy * cache.last_sy;
                    if c2_s2 > 0.5 {
                        normalize_planar_seed(cache.last_cy, cache.last_sy)
                    } else {
                        (1.0, 0.0)
                    }
                };
                let rot = extract_so3_rotation(cov, seed_cy, seed_sy);
                cache.last_rot = rot;
                *cached_rot = Some(rot);
                let [cf, sf] = cache.rest_fwd_cs;
                let fw = mat3_mul_vec(&rot, [cf, sf, 0.0]);
                let fw2 = fw[0] * fw[0] + fw[1] * fw[1];
                let yaw_opt = if fw2 > 1e-8 {
                    let inv_fw = 1.0 / libm::sqrt(fw2);
                    cache.last_cy = fw[0] * inv_fw;
                    cache.last_sy = fw[1] * inv_fw;
                    Some(libm::atan2(fw[1], fw[0]) - rest_fwd)
                } else {
                    let (cy_s, sy_s) = normalize_planar_seed(rot[0][0], rot[1][0]);
                    cache.last_cy = cy_s;
                    cache.last_sy = sy_s;
                    None
                };
                cache.last_yaw = yaw_opt;
                cache.yaw_valid = true;
                yaw_opt
            } else {
                cache.last_yaw = None;
                cache.yaw_valid = true;
                None
            }
        } else {
            cache.last_yaw = None;
            cache.yaw_valid = true;
            None
        }
    }

    /// Joint 2-body bit-exact SSE2 `F64x2` pelagic CPG XPBD step returning exact `(delta, yaw, fwd, z_lo, z_hi)`
    /// tuples for both compatible organisms (`m0` and `m1`), validating current structure & full submergence on
    /// both bodies and falling back cleanly to scalar `step_3d_driven_cpg_bounds` whenever incompatible.
    #[allow(clippy::too_many_arguments)]
    pub fn step_3d_pelagic_pair_cpg_bounds(
        m0: &mut Self,
        m1: &mut Self,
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
    ) -> (
        ([f64; 3], Option<f64>, f64, f64, f64),
        ([f64; 3], Option<f64>, f64, f64, f64),
    ) {
        let n0 = m0.pos.len().min(g0.nodes.len()).min(MAX_NODES);
        let n1 = m1.pos.len().min(g1.nodes.len()).min(MAX_NODES);
        let pair_ok = n0 == n1
            && env0.ground_mu == 0.0
            && env1.ground_mu == 0.0
            && env0.gravity_ms2.is_finite()
            && env0.gravity_ms2 > 0.0
            && env1.gravity_ms2.is_finite()
            && env1.gravity_ms2 > 0.0
            && matches!(
                (
                    m0.pelagic_pair_key(g0, n0, env0.ground_z_m, env0.sea_level_m),
                    m1.pelagic_pair_key(g1, n1, env1.ground_z_m, env1.sea_level_m)
                ),
                (Some(k0), Some(k1)) if k0 == k1
            );
        if !pair_ok {
            return (
                m0.step_3d_driven_cpg_bounds(g0, cpg0, scale0, turn0, env0),
                m1.step_3d_driven_cpg_bounds(g1, cpg1, scale1, turn1, env1),
            );
        }
        Self::step_3d_pelagic_pair_cpg_bounds_prevalidated(
            m0, m1, g0, g1, cpg0, scale0, turn0, env0, cpg1, scale1, turn1, env1,
        )
    }

    /// Prevalidated joint 2-body SSE2 `F64x2` pelagic CPG XPBD step for callers (`sim-life` Phase 5)
    /// that have already verified identical `pelagic_pair_key` values for the current tick.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_3d_pelagic_pair_cpg_bounds_prevalidated(
        m0: &mut Self,
        m1: &mut Self,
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
    ) -> (
        ([f64; 3], Option<f64>, f64, f64, f64),
        ([f64; 3], Option<f64>, f64, f64, f64),
    ) {
        let (n, n_ok, has_webs, same_topo) = match (m0.cache.as_deref(), m1.cache.as_deref()) {
            (Some(c0), Some(c1)) => {
                let base_ok = c0.n == c1.n
                    && c0.n_hinges == c1.n_hinges
                    && c0.n_hinges <= MAX_PAIR_HINGES
                    && (c0.n_webs > 0) == (c1.n_webs > 0)
                    && c0.has_hub_edges == c1.has_hub_edges
                    && c0.has_jacobi_hinges == c1.has_jacobi_hinges
                    && c0.has_3d_rest == c1.has_3d_rest
                    && c0.struts_slice().len() == c1.struts_slice().len()
                    && c0.struts_slice().len() <= INLINE_STRUTS;
                let has_webs = c0.n_webs > 0 && c1.n_webs > 0;
                let same_topo = base_ok && c0.topo_sig == c1.topo_sig && {
                    let h0 = c0.hot_nodes_slice();
                    let h1 = c1.hot_nodes_slice();
                    let hh0 = c0.hot_hinges_slice();
                    let hh1 = c1.hot_hinges_slice();
                    let same_p = (1..c0.n).all(|i| {
                        h0[i].parent == h1[i].parent
                            && (h0[i].edge_jacobi_w < 0.999) == (h1[i].edge_jacobi_w < 0.999)
                    });
                    let same_h = (0..c0.n_hinges).all(|h| {
                        hh0[h].a == hh1[h].a
                            && hh0[h].b == hh1[h].b
                            && hh0[h].c == hh1[h].c
                            && hh0[h].unsigned_3d == hh1[h].unsigned_3d
                            && hh0[h].is_root_ring == hh1[h].is_root_ring
                            && (hh0[h].jacobi_w < 0.999) == (hh1[h].jacobi_w < 0.999)
                    });
                    let same_w = !has_webs
                        || (c0.webs_slice().len() <= INLINE_WEBS
                            && c0.webs_slice() == c1.webs_slice());
                    let same_s = c0
                        .struts_slice()
                        .iter()
                        .zip(c1.struts_slice())
                        .all(|(sa, sb)| sa.u == sb.u && sa.v == sb.v);
                    same_p && same_h && same_w && same_s
                };
                (c0.n, base_ok, has_webs, same_topo)
            }
            _ => (0, false, false, false),
        };
        if !n_ok
            || !same_topo
            || n < 2
            || n > INLINE_NODES
            || m0.pos.len() < n
            || m1.pos.len() < n
            || m0.velocity.len() < n
            || m1.velocity.len() < n
            || m0.radii.len() < n
            || m1.radii.len() < n
            || env0.ground_mu != 0.0
            || env1.ground_mu != 0.0
            || !(env0.gravity_ms2.is_finite() && env0.gravity_ms2 > 0.0)
            || !(env1.gravity_ms2.is_finite() && env1.gravity_ms2 > 0.0)
            || (has_webs
                && !(env0.water.rho.is_finite()
                    && env0.water.rho > 0.0
                    && env1.water.rho.is_finite()
                    && env1.water.rho > 0.0))
        {
            return (
                m0.step_3d_driven_cpg_bounds(g0, cpg0, scale0, turn0, env0),
                m1.step_3d_driven_cpg_bounds(g1, cpg1, scale1, turn1, env1),
            );
        }
        let sc0: [f64; 8] = std::array::from_fn(|k| cpg0[k] * scale0);
        let sc1: [f64; 8] = std::array::from_fn(|k| cpg1[k] * scale1);
        m0.update_hinges_cpg(n, &sc0, turn0);
        m1.update_hinges_cpg(n, &sc1, turn1);
        if has_webs {
            Self::step_3d_pelagic_pair_impl::<INLINE_NODES, INLINE_WEBS, 0, true>(
                m0, m1, n, &sc0, &sc1, env0, env1,
            )
        } else {
            Self::step_3d_pelagic_pair_impl::<0, 0, INLINE_NODES, false>(
                m0, m1, n, &sc0, &sc1, env0, env1,
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn refresh_web_geom_x2(
        webs: &[[u8; 3]],
        px: &[F64x2; INLINE_NODES],
        py: &[F64x2; INLINE_NODES],
        pz: &[F64x2; INLINE_NODES],
        mi_v: &[F64x2; INLINE_NODES],
        base_cyl_v: &[F64x2],
        base_inv_a_v: &[F64x2],
        base_d_inv_v: &[F64x2],
        base_inv_dm_v: &[F64x2],
        web_cperp_v: &[F64x2],
        rho_v: F64x2,
        hv: F64x2,
        n: usize,
        inv_a_v: &mut [F64x2; INLINE_NODES],
        d_inv_v: &mut [F64x2; INLINE_NODES],
        inv_dm_v: &mut [F64x2],
        web_geom_v: &mut [(u8, u8, u8, F64x2, F64x2, [F64x2; 3])],
    ) -> usize {
        let zero = F64x2::splat(0.0);
        let one = F64x2::splat(1.0);
        let half = F64x2::splat(0.5);
        let third = F64x2::splat(1.0 / 3.0);
        let tol32 = F64x2::splat(1e-32);
        let tol18 = F64x2::splat(1e-18);
        let mut n_wg = 0usize;
        let mut m_web_v = [zero; INLINE_NODES];
        for &[ia, ib, ic] in webs {
            let (a, b, c) = (usize::from(ia), usize::from(ib), usize::from(ic));
            let ab = [px[b].vsub(px[a]), py[b].vsub(py[a]), pz[b].vsub(pz[a])];
            let ac = [px[c].vsub(px[a]), py[c].vsub(py[a]), pz[c].vsub(pz[a])];
            let cr = cross3_x2(ab, ac);
            let area2_sq = dot3_x2(cr, cr);
            let valid = area2_sq.vgt(tol32);
            if valid.movemask() == 0 {
                continue;
            }
            let safe_sq = F64x2::vselect(valid, area2_sq, one);
            let area2 = safe_sq.vsqrt();
            let inv_a2 = one.vdiv(area2);
            let area = half.vmul(area2);
            let normal = [cr[0].vmul(inv_a2), cr[1].vmul(inv_a2), cr[2].vmul(inv_a2)];
            let added_scale = F64x2::vselect(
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
                inv_a_v[i] = F64x2::vselect(has_mw, inv_a, base_inv_a_v[i]);
                d_inv_v[i] = F64x2::vselect(has_mw, d_inv, base_d_inv_v[i]);
                inv_dm_v[i] = F64x2::vselect(has_mw, inv_dm, base_inv_dm_v[i]);
            }
        }
        n_wg
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn accumulate_web_forces_x2(
        web_geom_v: &[(u8, u8, u8, F64x2, F64x2, [F64x2; 3])],
        vx: &[F64x2; INLINE_NODES],
        vy: &[F64x2; INLINE_NODES],
        vz: &[F64x2; INLINE_NODES],
        mi_v: &[F64x2; INLINE_NODES],
        flow_vx: F64x2,
        flow_vy: F64x2,
        flow_vz: F64x2,
        rho_v: F64x2,
        inv_h: f64,
        fx_v: &mut [F64x2],
        fy_v: &mut [F64x2],
        fz_v: &mut [F64x2],
        n: usize,
    ) {
        let zero = F64x2::splat(0.0);
        let one = F64x2::splat(1.0);
        let neg_one = F64x2::splat(-1.0);
        let half = F64x2::splat(0.5);
        let third = F64x2::splat(1.0 / 3.0);
        let c18 = F64x2::splat(1.8);
        let c008 = F64x2::splat(0.08);
        let cneg32 = F64x2::splat(-3.2);
        let tol18 = F64x2::splat(1e-18);
        let tol24 = F64x2::splat(1e-24);
        let half_inv_hv = F64x2::splat(0.5 * inv_h);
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
            let speed2 = dot3_x2(v_rel, v_rel);
            let active = valid.vand(speed2.vgt(tol18));
            if active.movemask() == 0 {
                continue;
            }
            let safe_sp2 = F64x2::vselect(active, speed2, one);
            let speed = safe_sp2.vsqrt();
            let inv_sp = one.vdiv(speed);
            let v_hat = [
                v_rel[0].vmul(inv_sp),
                v_rel[1].vmul(inv_sp),
                v_rel[2].vmul(inv_sp),
            ];
            let dot_vn = dot3_x2(v_hat, normal);
            let cl_lo = F64x2::vselect(dot_vn.vlt(neg_one), neg_one, dot_vn);
            let sin_a = F64x2::vselect(cl_lo.vgt(one), one, cl_lo);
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
            let f_norm2 = dot3_x2(f_tot, f_tot);
            let cap_trip = f_norm2.vgt(f_mag_cap.vmul(f_mag_cap)).vand(f_norm2.vgt(tol24));
            let safe_fn2 = F64x2::vselect(cap_trip, f_norm2, one);
            let scale = F64x2::vselect(cap_trip, f_mag_cap.vdiv(safe_fn2.vsqrt()), one);
            let s3 = scale.vmul(third);
            let dfx = f_tot[0].vmul(s3);
            let dfy = f_tot[1].vmul(s3);
            let dfz = f_tot[2].vmul(s3);
            for idx in [a, b, c] {
                fx_v[idx] = F64x2::vselect(active, fx_v[idx].vadd(dfx), fx_v[idx]);
                fy_v[idx] = F64x2::vselect(active, fy_v[idx].vadd(dfy), fy_v[idx]);
                fz_v[idx] = F64x2::vselect(active, fz_v[idx].vadd(dfz), fz_v[idx]);
            }
        }
    }

    #[inline(always)]
    fn unpack_pair_vec(
        n: usize,
        vx: &[F64x2; INLINE_NODES],
        vy: &[F64x2; INLINE_NODES],
        vz: &[F64x2; INLINE_NODES],
        out0: &mut [[f64; 3]],
        out1: &mut [[f64; 3]],
    ) {
        for i in 0..n {
            out0[i] = [vx[i].lo(), vy[i].lo(), vz[i].lo()];
            out1[i] = [vx[i].hi(), vy[i].hi(), vz[i].hi()];
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn step_pelagic_edge_lane_local(
        i: usize,
        p_idx: u8,
        is_hi: bool,
        target_l: f64,
        len_comp: f64,
        has_hub_edges: bool,
        hot_i: HotNode,
        inv_a_v: &[F64x2; INLINE_NODES],
        d_inv_v: &[F64x2; INLINE_NODES],
        tx_v: &[F64x2; INLINE_NODES],
        ty_v: &[F64x2; INLINE_NODES],
        tz_v: &[F64x2; INLINE_NODES],
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        acc_x: &mut [F64x2; INLINE_NODES],
        acc_y: &mut [F64x2; INLINE_NODES],
        acc_z: &mut [F64x2; INLINE_NODES],
    ) {
        if p_idx == 255 {
            return;
        }
        let pi = usize::from(p_idx);
        if pi == i {
            return;
        }
        let get = |v: F64x2| if is_hi { v.hi() } else { v.lo() };
        let set = |dst: &mut F64x2, val: f64| {
            *dst = if is_hi { dst.with_hi(val) } else { dst.with_lo(val) };
        };
        let mut lp = [
            [get(px[pi]), get(py[pi]), get(pz[pi])],
            [get(px[i]), get(py[i]), get(pz[i])],
        ];
        let lt = [
            [get(tx_v[pi]), get(ty_v[pi]), get(tz_v[pi])],
            [get(tx_v[i]), get(ty_v[i]), get(tz_v[i])],
        ];
        let lia = [get(inv_a_v[pi]), get(inv_a_v[i])];
        let ldi = [get(d_inv_v[pi]), get(d_inv_v[i])];
        let mut la = if has_hub_edges && hot_i.edge_jacobi_w < 0.999 {
            [
                [get(acc_x[pi]), get(acc_y[pi]), get(acc_z[pi])],
                [get(acc_x[i]), get(acc_y[i]), get(acc_z[i])],
            ]
        } else {
            [[0.0; 3]; 2]
        };
        let lhot = [HotNode::default(), hot_i];
        Self::step_pelagic_edge_scalar_one(
            1,
            0,
            target_l,
            len_comp,
            true,
            has_hub_edges,
            &lhot,
            &lt,
            &lia,
            &ldi,
            &mut lp,
            &mut la,
        );
        if has_hub_edges && hot_i.edge_jacobi_w < 0.999 {
            set(&mut acc_x[pi], la[0][0]);
            set(&mut acc_y[pi], la[0][1]);
            set(&mut acc_z[pi], la[0][2]);
            set(&mut acc_x[i], la[1][0]);
            set(&mut acc_y[i], la[1][1]);
            set(&mut acc_z[i], la[1][2]);
        } else {
            set(&mut px[pi], lp[0][0]);
            set(&mut py[pi], lp[0][1]);
            set(&mut pz[pi], lp[0][2]);
            set(&mut px[i], lp[1][0]);
            set(&mut py[i], lp[1][1]);
            set(&mut pz[i], lp[1][2]);
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_pelagic_edge_scalar_cold(
        i: usize,
        p0_idx: u8,
        p1_idx: u8,
        t_len_i: F64x2,
        len_comp: f64,
        has_hub_edges: bool,
        hot0_i: HotNode,
        hot1_i: HotNode,
        inv_a_v: &[F64x2; INLINE_NODES],
        d_inv_v: &[F64x2; INLINE_NODES],
        tx_v: &[F64x2; INLINE_NODES],
        ty_v: &[F64x2; INLINE_NODES],
        tz_v: &[F64x2; INLINE_NODES],
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        acc_x: &mut [F64x2; INLINE_NODES],
        acc_y: &mut [F64x2; INLINE_NODES],
        acc_z: &mut [F64x2; INLINE_NODES],
    ) {
        Self::step_pelagic_edge_lane_local(
            i,
            p0_idx,
            false,
            t_len_i.lo(),
            len_comp,
            has_hub_edges,
            hot0_i,
            inv_a_v,
            d_inv_v,
            tx_v,
            ty_v,
            tz_v,
            px,
            py,
            pz,
            acc_x,
            acc_y,
            acc_z,
        );
        Self::step_pelagic_edge_lane_local(
            i,
            p1_idx,
            true,
            t_len_i.hi(),
            len_comp,
            has_hub_edges,
            hot1_i,
            inv_a_v,
            d_inv_v,
            tx_v,
            ty_v,
            tz_v,
            px,
            py,
            pz,
            acc_x,
            acc_y,
            acc_z,
        );
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn step_pelagic_hinge_lane_local(
        is_hi: bool,
        n: usize,
        hg: &HotHinge,
        hinge_comp: f64,
        has_jacobi_hinges: bool,
        use_planar_motor: bool,
        plane_n: [f64; 3],
        body_rot: &Mat3,
        inv_a_v: &[F64x2; INLINE_NODES],
        d_inv_v: &[F64x2; INLINE_NODES],
        tx_v: &[F64x2; INLINE_NODES],
        ty_v: &[F64x2; INLINE_NODES],
        tz_v: &[F64x2; INLINE_NODES],
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        acc_x: &mut [F64x2; INLINE_NODES],
        acc_y: &mut [F64x2; INLINE_NODES],
        acc_z: &mut [F64x2; INLINE_NODES],
    ) {
        let get = |v: F64x2| if is_hi { v.hi() } else { v.lo() };
        let set = |dst: &mut F64x2, val: f64| {
            *dst = if is_hi { dst.with_hi(val) } else { dst.with_lo(val) };
        };
        let (a, b, c) = (usize::from(hg.a), usize::from(hg.b), usize::from(hg.c));
        let use_acc = has_jacobi_hinges && hg.jacobi_w < 0.999;
        if a != b && b != c && a != c {
            let mut lp = [
                [get(px[a]), get(py[a]), get(pz[a])],
                [get(px[b]), get(py[b]), get(pz[b])],
                [get(px[c]), get(py[c]), get(pz[c])],
            ];
            let lt = [
                [get(tx_v[a]), get(ty_v[a]), get(tz_v[a])],
                [get(tx_v[b]), get(ty_v[b]), get(tz_v[b])],
                [get(tx_v[c]), get(ty_v[c]), get(tz_v[c])],
            ];
            let lia = [get(inv_a_v[a]), get(inv_a_v[b]), get(inv_a_v[c])];
            let ldi = [get(d_inv_v[a]), get(d_inv_v[b]), get(d_inv_v[c])];
            let mut la = if use_acc {
                [
                    [get(acc_x[a]), get(acc_y[a]), get(acc_z[a])],
                    [get(acc_x[b]), get(acc_y[b]), get(acc_z[b])],
                    [get(acc_x[c]), get(acc_y[c]), get(acc_z[c])],
                ]
            } else {
                [[0.0; 3]; 3]
            };
            let hg_loc = HotHinge {
                a: 0,
                b: 1,
                c: 2,
                ..*hg
            };
            Self::step_pelagic_hinge_scalar_one(
                &hg_loc,
                hinge_comp,
                true,
                has_jacobi_hinges,
                use_planar_motor,
                plane_n,
                body_rot,
                &[],
                &lt,
                &lia,
                &ldi,
                &mut lp,
                &mut la,
            );
            if use_acc {
                for (loc, node_idx) in [a, b, c].into_iter().enumerate() {
                    set(&mut acc_x[node_idx], la[loc][0]);
                    set(&mut acc_y[node_idx], la[loc][1]);
                    set(&mut acc_z[node_idx], la[loc][2]);
                }
            } else {
                for (loc, node_idx) in [a, b, c].into_iter().enumerate() {
                    set(&mut px[node_idx], lp[loc][0]);
                    set(&mut py[node_idx], lp[loc][1]);
                    set(&mut pz[node_idx], lp[loc][2]);
                }
            }
        } else {
            let mut pos_s = [[0.0; 3]; INLINE_NODES];
            let mut tang_s = [[0.0; 3]; INLINE_NODES];
            let mut lia_s = [0.0; INLINE_NODES];
            let mut ldi_s = [0.0; INLINE_NODES];
            let mut acc_s = [[0.0; 3]; INLINE_NODES];
            for k in 0..n {
                pos_s[k] = [get(px[k]), get(py[k]), get(pz[k])];
                tang_s[k] = [get(tx_v[k]), get(ty_v[k]), get(tz_v[k])];
                lia_s[k] = get(inv_a_v[k]);
                ldi_s[k] = get(d_inv_v[k]);
                if has_jacobi_hinges {
                    acc_s[k] = [get(acc_x[k]), get(acc_y[k]), get(acc_z[k])];
                }
            }
            Self::step_pelagic_hinge_scalar_one(
                hg,
                hinge_comp,
                true,
                has_jacobi_hinges,
                use_planar_motor,
                plane_n,
                body_rot,
                &[],
                &tang_s,
                &lia_s,
                &ldi_s,
                &mut pos_s[..n],
                &mut acc_s,
            );
            if use_acc {
                for k in 0..n {
                    set(&mut acc_x[k], acc_s[k][0]);
                    set(&mut acc_y[k], acc_s[k][1]);
                    set(&mut acc_z[k], acc_s[k][2]);
                }
            } else {
                for k in 0..n {
                    set(&mut px[k], pos_s[k][0]);
                    set(&mut py[k], pos_s[k][1]);
                    set(&mut pz[k], pos_s[k][2]);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_pelagic_hinge_scalar_cold(
        n: usize,
        run0: bool,
        run1: bool,
        hg0: &HotHinge,
        hg1: &HotHinge,
        hinge_comp: f64,
        has_jacobi_hinges: bool,
        use_planar_motor: bool,
        plane_n_v: [F64x2; 3],
        body_rot0: &Mat3,
        body_rot1: &Mat3,
        inv_a_v: &[F64x2; INLINE_NODES],
        d_inv_v: &[F64x2; INLINE_NODES],
        tx_v: &[F64x2; INLINE_NODES],
        ty_v: &[F64x2; INLINE_NODES],
        tz_v: &[F64x2; INLINE_NODES],
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        acc_x: &mut [F64x2; INLINE_NODES],
        acc_y: &mut [F64x2; INLINE_NODES],
        acc_z: &mut [F64x2; INLINE_NODES],
    ) {
        if run0 {
            let plane_n0 = [plane_n_v[0].lo(), plane_n_v[1].lo(), plane_n_v[2].lo()];
            Self::step_pelagic_hinge_lane_local(
                false,
                n,
                hg0,
                hinge_comp,
                has_jacobi_hinges,
                use_planar_motor,
                plane_n0,
                body_rot0,
                inv_a_v,
                d_inv_v,
                tx_v,
                ty_v,
                tz_v,
                px,
                py,
                pz,
                acc_x,
                acc_y,
                acc_z,
            );
        }
        if run1 {
            let plane_n1 = [plane_n_v[0].hi(), plane_n_v[1].hi(), plane_n_v[2].hi()];
            Self::step_pelagic_hinge_lane_local(
                true,
                n,
                hg1,
                hinge_comp,
                has_jacobi_hinges,
                use_planar_motor,
                plane_n1,
                body_rot1,
                inv_a_v,
                d_inv_v,
                tx_v,
                ty_v,
                tz_v,
                px,
                py,
                pz,
                acc_x,
                acc_y,
                acc_z,
            );
        }
    }

    #[inline(always)]
    fn commit_hinge_lane_scalar(
        is_hi: bool,
        use_acc: bool,
        a: usize,
        b: usize,
        c: usize,
        s: f64,
        wa: [f64; 3],
        wb: [f64; 3],
        wc: [f64; 3],
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        acc_x: &mut [F64x2; INLINE_NODES],
        acc_y: &mut [F64x2; INLINE_NODES],
        acc_z: &mut [F64x2; INLINE_NODES],
    ) {
        let add_lane = |dst: &mut F64x2, dv: f64| {
            *dst = if is_hi {
                dst.with_hi(dst.hi() + dv)
            } else {
                dst.with_lo(dst.lo() + dv)
            };
        };
        let (ax, ay, az) = (s * wa[0], s * wa[1], s * wa[2]);
        let (bx, by, bz) = (s * wb[0], s * wb[1], s * wb[2]);
        let (cx, cy, cz) = (s * wc[0], s * wc[1], s * wc[2]);
        if use_acc {
            add_lane(&mut acc_x[a], ax);
            add_lane(&mut acc_y[a], ay);
            add_lane(&mut acc_z[a], az);
            add_lane(&mut acc_x[b], bx);
            add_lane(&mut acc_y[b], by);
            add_lane(&mut acc_z[b], bz);
            add_lane(&mut acc_x[c], cx);
            add_lane(&mut acc_y[c], cy);
            add_lane(&mut acc_z[c], cz);
        } else {
            add_lane(&mut px[a], ax);
            add_lane(&mut py[a], ay);
            add_lane(&mut pz[a], az);
            add_lane(&mut px[b], bx);
            add_lane(&mut py[b], by);
            add_lane(&mut pz[b], bz);
            add_lane(&mut px[c], cx);
            add_lane(&mut py[c], cy);
            add_lane(&mut pz[c], cz);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn apply_hinge_oop_lane_from_intermediates(
        is_hi: bool,
        a: usize,
        b: usize,
        c: usize,
        comp: f64,
        has_jacobi_hinges: bool,
        jacobi_w: f64,
        target: f64,
        na_v: [F64x2; 3],
        u: [F64x2; 3],
        v: [F64x2; 3],
        inv_u2: F64x2,
        inv_v2: F64x2,
        w: [F64x2; 3],
        inv_w: F64x2,
        theta: F64x2,
        iaa: F64x2,
        dia: F64x2,
        iab: F64x2,
        dib: F64x2,
        iac: F64x2,
        dic: F64x2,
        ta: [F64x2; 3],
        tb: [F64x2; 3],
        tc: [F64x2; 3],
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        acc_x: &mut [F64x2; INLINE_NODES],
        acc_y: &mut [F64x2; INLINE_NODES],
        acc_z: &mut [F64x2; INLINE_NODES],
    ) {
        let get = |x: F64x2| if is_hi { x.hi() } else { x.lo() };
        let u_s = [get(u[0]), get(u[1]), get(u[2])];
        let v_s = [get(v[0]), get(v[1]), get(v[2])];
        let w_s = [get(w[0]), get(w[1]), get(w[2])];
        let na_s = [get(na_v[0]), get(na_v[1]), get(na_v[2])];
        let (err_c, [g_a, g_b, g_c]) = hinge_out_of_plane_cold(
            u_s,
            v_s,
            get(inv_u2),
            get(inv_v2),
            w_s,
            get(inv_w),
            get(theta),
            na_s,
            target,
        );
        let ta_s = [get(ta[0]), get(ta[1]), get(ta[2])];
        let tb_s = [get(tb[0]), get(tb[1]), get(tb[2])];
        let tc_s = [get(tc[0]), get(tc[1]), get(tc[2])];
        let (iaa_s, dia_s) = (get(iaa), get(dia));
        let (iab_s, dib_s) = (get(iab), get(dib));
        let (iac_s, dic_s) = (get(iac), get(dic));
        let ka = dia_s * dot3(ta_s, g_a);
        let wa = [
            iaa_s * g_a[0] + ka * ta_s[0],
            iaa_s * g_a[1] + ka * ta_s[1],
            iaa_s * g_a[2] + ka * ta_s[2],
        ];
        let kb = dib_s * dot3(tb_s, g_b);
        let wb = [
            iab_s * g_b[0] + kb * tb_s[0],
            iab_s * g_b[1] + kb * tb_s[1],
            iab_s * g_b[2] + kb * tb_s[2],
        ];
        let kc = dic_s * dot3(tc_s, g_c);
        let wc = [
            iac_s * g_c[0] + kc * tc_s[0],
            iac_s * g_c[1] + kc * tc_s[1],
            iac_s * g_c[2] + kc * tc_s[2],
        ];
        let denom = dot3(g_a, wa) + dot3(g_b, wb) + dot3(g_c, wc) + comp;
        if denom <= 1e-24 || !denom.is_finite() {
            return;
        }
        let lambda = capped_hinge_step(err_c, denom, wa, wb, wc);
        let use_acc = has_jacobi_hinges && jacobi_w < 0.999;
        let s = if use_acc { jacobi_w * lambda } else { lambda };
        Self::commit_hinge_lane_scalar(
            is_hi, use_acc, a, b, c, s, wa, wb, wc, px, py, pz, acc_x, acc_y, acc_z,
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_pelagic_struts_x2(
        struts: &[CrossStrut],
        strut_target_v: &[F64x2],
        strut_comp_v: &[F64x2],
        inv_a_v: &[F64x2; INLINE_NODES],
        d_inv_v: &[F64x2; INLINE_NODES],
        tx_v: &[F64x2; INLINE_NODES],
        ty_v: &[F64x2; INLINE_NODES],
        tz_v: &[F64x2; INLINE_NODES],
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
    ) {
        let one = F64x2::splat(1.0);
        let tol30 = F64x2::splat(1e-30);
        let tol24 = F64x2::splat(1e-24);
        for (s_idx, cs) in struts.iter().enumerate() {
            let (ui, vi) = (usize::from(cs.u), usize::from(cs.v));
            let dx = [
                px[vi].vsub(px[ui]),
                py[vi].vsub(py[ui]),
                pz[vi].vsub(pz[ui]),
            ];
            let l2 = dot3_x2(dx, dx);
            let ok_l2 = l2.vge(tol30);
            if ok_l2.movemask() == 0 {
                continue;
            }
            let l = F64x2::vselect(ok_l2, l2, one).vsqrt();
            let tv = [tx_v[vi], ty_v[vi], tz_v[vi]];
            let (iav, div) = (inv_a_v[vi], d_inv_v[vi]);
            let kv = div.vmul(dot3_x2(tv, dx));
            let wv_dx = [
                iav.vmul(dx[0]).vadd(kv.vmul(tv[0])),
                iav.vmul(dx[1]).vadd(kv.vmul(tv[1])),
                iav.vmul(dx[2]).vadd(kv.vmul(tv[2])),
            ];
            let tu = [tx_v[ui], ty_v[ui], tz_v[ui]];
            let (iau, diu) = (inv_a_v[ui], d_inv_v[ui]);
            let ku = diu.vmul(dot3_x2(tu, dx));
            let wu_dx = [
                iau.vmul(dx[0]).vadd(ku.vmul(tu[0])),
                iau.vmul(dx[1]).vadd(ku.vmul(tu[1])),
                iau.vmul(dx[2]).vadd(ku.vmul(tu[2])),
            ];
            let denom_dx = dot3_x2(dx, wv_dx)
                .vadd(dot3_x2(dx, wu_dx))
                .vadd(strut_comp_v[s_idx].vmul(l2));
            let active = ok_l2.vand(denom_dx.vgt(tol24.vmul(l2)));
            if active.movemask() == 0 {
                continue;
            }
            let lambda = l
                .vmul(l.vsub(strut_target_v[s_idx]))
                .vdiv(F64x2::vselect(active, denom_dx, one));
            px[vi] = F64x2::vselect(active, px[vi].vsub(lambda.vmul(wv_dx[0])), px[vi]);
            py[vi] = F64x2::vselect(active, py[vi].vsub(lambda.vmul(wv_dx[1])), py[vi]);
            pz[vi] = F64x2::vselect(active, pz[vi].vsub(lambda.vmul(wv_dx[2])), pz[vi]);
            px[ui] = F64x2::vselect(active, px[ui].vadd(lambda.vmul(wu_dx[0])), px[ui]);
            py[ui] = F64x2::vselect(active, py[ui].vadd(lambda.vmul(wu_dx[1])), py[ui]);
            pz[ui] = F64x2::vselect(active, pz[ui].vadd(lambda.vmul(wu_dx[2])), pz[ui]);
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn clamp_pelagic_pair_lane_cold(
        is_hi: bool,
        n: usize,
        ge: &mut u64,
        sc: &mut u64,
        nf: &mut u64,
        hot: &[HotNode],
        inv_mt: f64,
        inv_h: f64,
        z_floor_v: &[F64x2; INLINE_NODES],
        z_ceil_v: &[F64x2; INLINE_NODES],
        old_px: &[F64x2; INLINE_NODES],
        old_py: &[F64x2; INLINE_NODES],
        old_pz: &[F64x2; INLINE_NODES],
        px: &mut [F64x2; INLINE_NODES],
        py: &mut [F64x2; INLINE_NODES],
        pz: &mut [F64x2; INLINE_NODES],
        vx: &mut [F64x2; INLINE_NODES],
        vy: &mut [F64x2; INLINE_NODES],
        vz: &mut [F64x2; INLINE_NODES],
    ) {
        let mut pos = [[0.0; 3]; INLINE_NODES];
        let mut old_pos = [[0.0; 3]; INLINE_NODES];
        let mut vel = [[0.0; 3]; INLINE_NODES];
        let mut zf = [0.0; INLINE_NODES];
        let mut zc = [0.0; INLINE_NODES];
        if is_hi {
            for i in 0..n {
                pos[i] = [px[i].hi(), py[i].hi(), pz[i].hi()];
                old_pos[i] = [old_px[i].hi(), old_py[i].hi(), old_pz[i].hi()];
                vel[i] = [vx[i].hi(), vy[i].hi(), vz[i].hi()];
                zf[i] = z_floor_v[i].hi();
                zc[i] = z_ceil_v[i].hi();
            }
        } else {
            for i in 0..n {
                pos[i] = [px[i].lo(), py[i].lo(), pz[i].lo()];
                old_pos[i] = [old_px[i].lo(), old_py[i].lo(), old_pz[i].lo()];
                vel[i] = [vx[i].lo(), vy[i].lo(), vz[i].lo()];
                zf[i] = z_floor_v[i].lo();
                zc[i] = z_ceil_v[i].lo();
            }
        }
        if maybe_clamp_substep_rel_cold(
            ge,
            sc,
            nf,
            &mut pos[..n],
            &old_pos[..n],
            &mut vel[..n],
            hot,
            inv_mt,
            inv_h,
        ) {
            Self::clamp_substep_gravity_cold(
                n,
                &zf[..n],
                &zc[..n],
                &old_pos[..n],
                &mut pos[..n],
                &mut vel[..n],
                inv_h,
            );
        }
        if is_hi {
            for i in 0..n {
                px[i] = px[i].with_hi(pos[i][0]);
                py[i] = py[i].with_hi(pos[i][1]);
                pz[i] = pz[i].with_hi(pos[i][2]);
                vx[i] = vx[i].with_hi(vel[i][0]);
                vy[i] = vy[i].with_hi(vel[i][1]);
                vz[i] = vz[i].with_hi(vel[i][2]);
            }
        } else {
            for i in 0..n {
                px[i] = px[i].with_lo(pos[i][0]);
                py[i] = py[i].with_lo(pos[i][1]);
                pz[i] = pz[i].with_lo(pos[i][2]);
                vx[i] = vx[i].with_lo(vel[i][0]);
                vy[i] = vy[i].with_lo(vel[i][1]);
                vz[i] = vz[i].with_lo(vel[i][2]);
            }
        }
    }

    #[inline(never)]
    fn step_3d_pelagic_pair_impl<
        const ECAP: usize,
        const WCAP: usize,
        const NCAP: usize,
        const HAS_WEBS: bool,
    >(
        m0: &mut Self,
        m1: &mut Self,
        n: usize,
        cpg_sc0: &[f64; 8],
        cpg_sc1: &[f64; 8],
        env0: &StepEnv,
        env1: &StepEnv,
    ) -> (
        ([f64; 3], Option<f64>, f64, f64, f64),
        ([f64; 3], Option<f64>, f64, f64, f64),
    ) {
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
        assert!(
            n <= INLINE_NODES
                && pos_vec0.len() >= n
                && pos_vec1.len() >= n
                && vel_vec0.len() >= n
                && vel_vec1.len() >= n
                && rad0.len() >= n
                && rad1.len() >= n
        );
        let pos0 = &mut pos_vec0[..n];
        let vel0 = &mut vel_vec0[..n];
        let rad0 = &mut rad0[..n];
        let pos1 = &mut pos_vec1[..n];
        let vel1 = &mut vel_vec1[..n];
        let rad1 = &mut rad1[..n];

        let h = DT / N_SUB as f64;
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let len_comp = 1e-7 * inv_h2;
        let hinge_comp = HINGE_COMPLIANCE * inv_h2;
        let (rho0, mu0, flow0) = (env0.water.rho, env0.water.mu, env0.current);
        let (rho1, mu1, flow1) = (env1.water.rho, env1.water.mu, env1.current);
        let fkey0 = (rho0.to_bits(), mu0.to_bits());
        let fkey1 = (rho1.to_bits(), mu1.to_bits());

        let c_mut0 = cache0.as_deref_mut().unwrap();
        let c_mut1 = cache1.as_deref_mut().unwrap();
        let any_hydro0 = c_mut0.any_hydro;
        let any_hydro1 = c_mut1.any_hydro;
        if c_mut0.fluid_key != fkey0 || any_hydro0 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut0, rad0, n, fkey0, rho0, mu0, h);
        }
        if c_mut1.fluid_key != fkey1 || any_hydro1 {
            Self::refresh_pelagic_fluid_rft_cold(c_mut1, rad1, n, fkey1, rho1, mu1, h);
        }

        let strut_comp = 5e-6 * inv_h2;
        let hot0 = c_mut0.hot_nodes_slice();
        let cold0 = c_mut0.cold_nodes_slice();
        let hh0 = c_mut0.hot_hinges_slice();
        let hm0 = c_mut0.hinge_meta_slice();
        let struts0 = c_mut0.struts_slice();
        let webs0 = c_mut0.webs_slice();
        let hot1 = c_mut1.hot_nodes_slice();
        let cold1 = c_mut1.cold_nodes_slice();
        let hh1 = c_mut1.hot_hinges_slice();
        let hm1 = c_mut1.hinge_meta_slice();
        let struts1 = c_mut1.struts_slice();
        let body_rot0 = c_mut0.last_rot;
        let body_rot1 = c_mut1.last_rot;
        let has_hub_edges = c_mut0.has_hub_edges;
        let has_jacobi_hinges = c_mut0.has_jacobi_hinges;
        let n_h = hh0.len().min(hh1.len()).min(MAX_PAIR_HINGES);
        let inv_mt0 = c_mut0.inv_total_mass;
        let inv_mt1 = c_mut1.inv_total_mass;
        let rest_fwd0 = c_mut0.rest_fwd;
        let rest_fwd1 = c_mut1.rest_fwd;
        let rest_3d = c_mut0.has_3d_rest;
        let use_planar_motor = !rest_3d;

        let mut r_len0 = [0.0; INLINE_NODES];
        let mut r_len1 = [0.0; INLINE_NODES];
        let mut strut_targets0 = [(0.0f64, 0.0f64); INLINE_STRUTS];
        let mut strut_targets1 = [(0.0f64, 0.0f64); INLINE_STRUTS];

        let zero = F64x2::splat(0.0);
        let one = F64x2::splat(1.0);
        let two = F64x2::splat(2.0);
        let half = F64x2::splat(0.5);
        let pi = F64x2::splat(std::f64::consts::PI);
        let half_pi = F64x2::splat(std::f64::consts::FRAC_PI_2);
        let tau = F64x2::splat(std::f64::consts::TAU);
        let neg_pi = F64x2::splat(-std::f64::consts::PI);
        let hv = F64x2::splat(h);
        let inv_hv = F64x2::splat(inv_h);
        let inv_h2v = F64x2::splat(inv_h2);
        let grav_v = F64x2::new(env0.gravity_ms2, env1.gravity_ms2);
        let len_comp_v = F64x2::splat(len_comp);
        let inv_mt_v = F64x2::new(inv_mt0, inv_mt1);
        let flow_vx = F64x2::new(flow0[0], flow1[0]);
        let flow_vy = F64x2::new(flow0[1], flow1[1]);
        let flow_vz = F64x2::new(flow0[2], flow1[2]);
        let half_rho_par = F64x2::new(0.5 * rho0 * CD_PAR, 0.5 * rho1 * CD_PAR);
        let half_rho_perp = F64x2::new(0.5 * rho0 * CD_PERP, 0.5 * rho1 * CD_PERP);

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
        let rho_v = F64x2::new(rho0, rho1);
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
        let mut mr_x_v = [zero; INLINE_NODES];
        let mut mr_y_v = [zero; INLINE_NODES];
        let mut mr_z_v = [zero; INLINE_NODES];
        let mut r_stat_v = [zero; INLINE_NODES];
        let mut tx_v = [zero; INLINE_NODES];
        let mut ty_v = [zero; INLINE_NODES];
        let mut tz_v = [F64x2::splat(1.0); INLINE_NODES];
        let mut acc_x = [zero; INLINE_NODES];
        let mut acc_y = [zero; INLINE_NODES];
        let mut acc_z = [zero; INLINE_NODES];

        let mut const_buoy0 = 0.0;
        let mut const_buoy1 = 0.0;
        let (mut bx_v, mut by_v, mut bz_v) = (zero, zero, zero);
        for i in 0..n {
            let hn0 = &hot0[i];
            let cn0 = &cold0[i];
            let hn1 = &hot1[i];
            let cn1 = &cold1[i];
            let p0 = pos0[i];
            let p1 = pos1[i];
            let v0 = vel0[i];
            let v1 = vel1[i];
            let px_i = F64x2::new(p0[0], p1[0]);
            let py_i = F64x2::new(p0[1], p1[1]);
            let pz_i = F64x2::new(p0[2], p1[2]);
            px[i] = px_i;
            py[i] = py_i;
            pz[i] = pz_i;
            vx[i] = F64x2::new(v0[0], v1[0]);
            vy[i] = F64x2::new(v0[1], v1[1]);
            vz[i] = F64x2::new(v0[2], v1[2]);
            let mi = F64x2::new(hn0.mi, hn1.mi);
            mi_v[i] = mi;
            bx_v = bx_v.vadd(mi.vmul(px_i));
            by_v = by_v.vadd(mi.vmul(py_i));
            bz_v = bz_v.vadd(mi.vmul(pz_i));
            mr_x_v[i] = F64x2::new(cn0.m_rest_xyz[0], cn1.m_rest_xyz[0]);
            mr_y_v[i] = F64x2::new(cn0.m_rest_xyz[1], cn1.m_rest_xyz[1]);
            mr_z_v[i] = F64x2::new(cn0.m_rest_xyz[2], cn1.m_rest_xyz[2]);
            r_stat_v[i] = F64x2::new(cn0.r0, cn1.r0);

            let len0 = if any_hydro0 && hn0.is_hydro {
                cn0.rest_len
                    * (1.0
                        + cn0.level_sign
                            * 0.12
                            * cpg_sc0[usize::from(hn0.cpg_slot)].clamp(-1.0, 1.0))
            } else {
                cn0.rest_len
            };
            let len1 = if any_hydro1 && hn1.is_hydro {
                cn1.rest_len
                    * (1.0
                        + cn1.level_sign
                            * 0.12
                            * cpg_sc1[usize::from(hn1.cpg_slot)].clamp(-1.0, 1.0))
            } else {
                cn1.rest_len
            };
            t_len[i] = F64x2::new(len0, len1);
            r_len0[i] = len0;
            r_len1[i] = len1;
            inv_a_v[i] = F64x2::new(hn0.inv_a, hn1.inv_a);
            d_inv_v[i] = F64x2::new(hn0.d_inv, hn1.d_inv);
            if HAS_WEBS {
                inv_dm_v[i] = F64x2::new(cn0.inv_dm, cn1.inv_dm);
                web_area_v[i] = F64x2::new(cn0.area, cn1.area);
                web_cpar_v[i] = F64x2::new(cn0.c_par, cn1.c_par);
                web_cperp_v[i] = F64x2::new(cn0.c_perp, cn1.c_perp);
                base_inv_a_v[i] = inv_a_v[i];
                base_d_inv_v[i] = d_inv_v[i];
                base_inv_dm_v[i] = inv_dm_v[i];
                let cyl0 = if any_hydro0 && hn0.is_hydro {
                    hydro_rft(cn0, rad0[i], rho0, mu0).1
                } else {
                    rho0 * cn0.cyl_added_per_rho
                };
                let cyl1 = if any_hydro1 && hn1.is_hydro {
                    hydro_rft(cn1, rad1[i], rho1, mu1).1
                } else {
                    rho1 * cn1.cyl_added_per_rho
                };
                base_cyl_v[i] = F64x2::new(cyl0, cyl1);
            } else {
                c_par_v[i] = F64x2::new(hn0.c_par_dm, hn1.c_par_dm);
                c_q_par_v[i] = F64x2::new(hn0.c_q_par_dm, hn1.c_q_par_dm);
                c_perp_v[i] = F64x2::new(hn0.c_perp_dm, hn1.c_perp_dm);
                c_q_perp_v[i] = F64x2::new(hn0.c_q_perp_dm, hn1.c_q_perp_dm);
            }
            let fb0 = rho0 * cn0.vol_m3 * env0.gravity_ms2;
            let fb1 = rho1 * cn1.vol_m3 * env1.gravity_ms2;
            const_buoy0 += fb0;
            const_buoy1 += fb1;
            let ng0 = fb0 - hn0.mi * env0.gravity_ms2;
            let ng1 = fb1 - hn1.mi * env1.gravity_ms2;
            buoy_v[i] = if HAS_WEBS {
                F64x2::new(ng0, ng1)
            } else {
                F64x2::new(ng0 * cn0.inv_dm, ng1 * cn1.inv_dm)
            };
            let r0_i = if any_hydro0 && hn0.is_hydro { rad0[i] } else { cn0.r0 };
            let r1_i = if any_hydro1 && hn1.is_hydro { rad1[i] } else { cn1.r0 };
            z_floor_v[i] = F64x2::new(env0.ground_z_m + r0_i, env1.ground_z_m + r1_i);
            z_ceil_v[i] = F64x2::new(env0.sea_level_m - r0_i, env1.sea_level_m - r1_i);
        }
        let n_s = struts0.len();
        let mut strut_target_v = [zero; INLINE_STRUTS];
        let mut strut_comp_v = [zero; INLINE_STRUTS];
        if n_s > 0 {
            let n_cs0 = Self::resolve_pelagic_struts_cold(
                c_mut0,
                &r_len0[..n],
                strut_comp,
                any_hydro0,
                &mut strut_targets0,
            );
            let n_cs1 = Self::resolve_pelagic_struts_cold(
                c_mut1,
                &r_len1[..n],
                strut_comp,
                any_hydro1,
                &mut strut_targets1,
            );
            for s_idx in 0..n_s {
                let (tl0, sc0) = if s_idx < n_cs0 {
                    strut_targets0[s_idx]
                } else {
                    resolve_strut_target(
                        &struts0[s_idx],
                        &r_len0[..n],
                        hh0,
                        hm0,
                        strut_comp,
                        any_hydro0,
                    )
                };
                let (tl1, sc1) = if s_idx < n_cs1 {
                    strut_targets1[s_idx]
                } else {
                    resolve_strut_target(
                        &struts1[s_idx],
                        &r_len1[..n],
                        hh1,
                        hm1,
                        strut_comp,
                        any_hydro1,
                    )
                };
                strut_target_v[s_idx] = F64x2::new(tl0, tl1);
                strut_comp_v[s_idx] = F64x2::new(sc0, sc1);
            }
        }

        let e1_v = [
            F64x2::new(body_rot0[0][0], body_rot1[0][0]),
            F64x2::new(body_rot0[1][0], body_rot1[1][0]),
            F64x2::new(body_rot0[2][0], body_rot1[2][0]),
        ];
        let e2_v = [
            F64x2::new(body_rot0[0][1], body_rot1[0][1]),
            F64x2::new(body_rot0[1][1], body_rot1[1][1]),
            F64x2::new(body_rot0[2][1], body_rot1[2][1]),
        ];
        let n0_v = [
            F64x2::new(body_rot0[0][2], body_rot1[0][2]),
            F64x2::new(body_rot0[1][2], body_rot1[1][2]),
            F64x2::new(body_rot0[2][2], body_rot1[2][2]),
        ];

        let mut hg_nax_v = [zero; MAX_PAIR_HINGES];
        let mut hg_nay_v = [zero; MAX_PAIR_HINGES];
        let mut hg_naz_v = [zero; MAX_PAIR_HINGES];
        let mut hg_target_v = [zero; MAX_PAIR_HINGES];
        let mut hg_comp_v = [zero; MAX_PAIR_HINGES];
        for h_i in 0..n_h {
            let h0 = &hh0[h_i];
            let h1 = &hh1[h_i];
            hg_nax_v[h_i] = F64x2::new(h0.n_active[0], h1.n_active[0]);
            hg_nay_v[h_i] = F64x2::new(h0.n_active[1], h1.n_active[1]);
            hg_naz_v[h_i] = F64x2::new(h0.n_active[2], h1.n_active[2]);
            hg_target_v[h_i] = F64x2::new(h0.target, h1.target);
            hg_comp_v[h_i] = F64x2::splat(if h0.is_root_ring { 4.0 * hinge_comp } else { hinge_comp });
        }

        let mut web_geom_v: [(u8, u8, u8, F64x2, F64x2, [F64x2; 3]); WCAP] =
            [(0, 0, 0, zero, zero, [zero; 3]); WCAP];
        let mut n_wg_v = 0usize;
        let mut last_normal0 = 0.0;
        let mut last_normal1 = 0.0;

        let tol48 = F64x2::splat(1e-48);
        let tol30 = F64x2::splat(1e-30);
        let tol24 = F64x2::splat(1e-24);
        let tol12 = F64x2::splat(1e-12);
        let tol09 = F64x2::splat(0.09);
        let tol08 = F64x2::splat(1e-8);
        let tol02 = F64x2::splat(0.02);
        let tol20 = F64x2::splat(0.20);
        let d2_cap = F64x2::splat(0.00015625);

        for sub in 0..N_SUB {
            last_normal0 = 0.0;
            last_normal1 = 0.0;

            if sub == 0 || sub == 2 {
                {
                    let mut tax = [zero; INLINE_NODES];
                    let mut tay = [zero; INLINE_NODES];
                    let mut taz = [zero; INLINE_NODES];
                    let mut edx = [zero; INLINE_NODES];
                    let mut edy = [zero; INLINE_NODES];
                    let mut edz = [zero; INLINE_NODES];
                    let mut t_deg0 = [0u8; INLINE_NODES];
                    let mut t_deg1 = [0u8; INLINE_NODES];
                    for i in 1..n {
                        let p_idx = hot0[i].parent;
                        if p_idx != 255 {
                            let pi = usize::from(p_idx);
                            let dx = px[i].vsub(px[pi]);
                            let dy = py[i].vsub(py[pi]);
                            let dz = pz[i].vsub(pz[pi]);
                            let len2 = dot3_x2([dx, dy, dz], [dx, dy, dz]);
                            let mm = len2.vgt(tol24).movemask();
                            if mm == 3 {
                                let inv_l = one.vdiv(len2.vsqrt());
                                let ex = dx.vmul(inv_l);
                                let ey = dy.vmul(inv_l);
                                let ez = dz.vmul(inv_l);
                                edx[i] = ex;
                                edy[i] = ey;
                                edz[i] = ez;
                                tax[i] = tax[i].vadd(ex);
                                tay[i] = tay[i].vadd(ey);
                                taz[i] = taz[i].vadd(ez);
                                t_deg0[i] += 1;
                                t_deg1[i] += 1;
                                tax[pi] = tax[pi].vadd(ex);
                                tay[pi] = tay[pi].vadd(ey);
                                taz[pi] = taz[pi].vadd(ez);
                                t_deg0[pi] += 1;
                                t_deg1[pi] += 1;
                            } else {
                                if (mm & 1) != 0 {
                                    let inv_l = 1.0 / libm::sqrt(len2.lo());
                                    let e = [dx.lo() * inv_l, dy.lo() * inv_l, dz.lo() * inv_l];
                                    edx[i] = edx[i].with_lo(e[0]);
                                    edy[i] = edy[i].with_lo(e[1]);
                                    edz[i] = edz[i].with_lo(e[2]);
                                    tax[i] = tax[i].with_lo(tax[i].lo() + e[0]);
                                    tay[i] = tay[i].with_lo(tay[i].lo() + e[1]);
                                    taz[i] = taz[i].with_lo(taz[i].lo() + e[2]);
                                    t_deg0[i] += 1;
                                    tax[pi] = tax[pi].with_lo(tax[pi].lo() + e[0]);
                                    tay[pi] = tay[pi].with_lo(tay[pi].lo() + e[1]);
                                    taz[pi] = taz[pi].with_lo(taz[pi].lo() + e[2]);
                                    t_deg0[pi] += 1;
                                }
                                if (mm & 2) != 0 {
                                    let inv_l = 1.0 / libm::sqrt(len2.hi());
                                    let e = [dx.hi() * inv_l, dy.hi() * inv_l, dz.hi() * inv_l];
                                    edx[i] = edx[i].with_hi(e[0]);
                                    edy[i] = edy[i].with_hi(e[1]);
                                    edz[i] = edz[i].with_hi(e[2]);
                                    tax[i] = tax[i].with_hi(tax[i].hi() + e[0]);
                                    tay[i] = tay[i].with_hi(tay[i].hi() + e[1]);
                                    taz[i] = taz[i].with_hi(taz[i].hi() + e[2]);
                                    t_deg1[i] += 1;
                                    tax[pi] = tax[pi].with_hi(tax[pi].hi() + e[0]);
                                    tay[pi] = tay[pi].with_hi(tay[pi].hi() + e[1]);
                                    taz[pi] = taz[pi].with_hi(taz[pi].hi() + e[2]);
                                    t_deg1[pi] += 1;
                                }
                            }
                        }
                    }
                    for i in 0..n {
                        let td0 = t_deg0[i];
                        let td1 = t_deg1[i];
                        if td0 == 1 && td1 == 1 {
                            tx_v[i] = tax[i];
                            ty_v[i] = tay[i];
                            tz_v[i] = taz[i];
                            continue;
                        }
                        if td0 >= 2 && td1 >= 2 {
                            let ax = tax[i];
                            let ay = tay[i];
                            let az = taz[i];
                            let tn2 = dot3_x2([ax, ay, az], [ax, ay, az]);
                            if tn2.vgt(tol09).movemask() == 3 {
                                let inv_t = one.vdiv(tn2.vsqrt());
                                tx_v[i] = ax.vmul(inv_t);
                                ty_v[i] = ay.vmul(inv_t);
                                tz_v[i] = az.vmul(inv_t);
                                continue;
                            }
                        }
                        let resolve_one = |td: u8,
                                           ta_s: [f64; 3],
                                           ed: [f64; 3],
                                           hn_s: &HotNode,
                                           cn_s: &ColdNode,
                                           brot: &Mat3|
                         -> [f64; 3] {
                            match td {
                                1 => ta_s,
                                0 => mat3_mul_vec(brot, cn_s.rest_axis),
                                _ => {
                                    let tn2 = dot3(ta_s, ta_s);
                                    if tn2 > 0.09 {
                                        let inv_t = 1.0 / libm::sqrt(tn2);
                                        [ta_s[0] * inv_t, ta_s[1] * inv_t, ta_s[2] * inv_t]
                                    } else if hn_s.parent != 255 && dot3(ed, ed) > 0.5 {
                                        ed
                                    } else {
                                        mat3_mul_vec(brot, cn_s.rest_axis)
                                    }
                                }
                            }
                        };
                        let o0 = resolve_one(
                            td0,
                            [tax[i].lo(), tay[i].lo(), taz[i].lo()],
                            [edx[i].lo(), edy[i].lo(), edz[i].lo()],
                            &hot0[i],
                            &cold0[i],
                            &body_rot0,
                        );
                        let o1 = resolve_one(
                            td1,
                            [tax[i].hi(), tay[i].hi(), taz[i].hi()],
                            [edx[i].hi(), edy[i].hi(), edz[i].hi()],
                            &hot1[i],
                            &cold1[i],
                            &body_rot1,
                        );
                        tx_v[i] = F64x2::new(o0[0], o1[0]);
                        ty_v[i] = F64x2::new(o0[1], o1[1]);
                        tz_v[i] = F64x2::new(o0[2], o1[2]);
                    }
                }
                if HAS_WEBS {
                    n_wg_v = Self::refresh_web_geom_x2(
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
                Self::accumulate_web_forces_x2(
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

            // 2. Semi-implicit RFT drag + buoyancy prediction in 2-lane `F64x2`.
            for i in 0..n {
                old_px[i] = px[i];
                old_py[i] = py[i];
                old_pz[i] = pz[i];
                let tx = tx_v[i];
                let ty = ty_v[i];
                let tz = tz_v[i];
                let mut vxi = vx[i];
                let mut vyi = vy[i];
                let mut vzi = vz[i];
                if HAS_WEBS {
                    let (fx, fy, fz) = (fx_v[i].vmul(hv), fy_v[i].vmul(hv), fz_v[i].vmul(hv));
                    let ia = inv_a_v[i];
                    let di = d_inv_v[i];
                    let k = di.vmul(dot3_x2([tx, ty, tz], [fx, fy, fz]));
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
                let v_par_s = dot3_x2([rx, ry, rz], [tx, ty, tz]);
                let vpx = v_par_s.vmul(tx);
                let vpy = v_par_s.vmul(ty);
                let vpz = v_par_s.vmul(tz);
                let ppx = rx.vsub(vpx);
                let ppy = ry.vsub(vpy);
                let ppz = rz.vsub(vpz);
                let sp_par = v_par_s.vabs();
                let vp2 = dot3_x2([ppx, ppy, ppz], [ppx, ppy, ppz]);
                let sp_perp = F64x2::vselect(vp2.vgt(zero), vp2.vsqrt(), zero);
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

            // 3. Alternating Gauss-Seidel length + hinge projections in 2-lane `F64x2`.
            let plane_n_v = if use_planar_motor {
                Self::project_planar_body_momentum_neutral_x2(
                    &mut px,
                    &mut py,
                    &mut pz,
                    &mi_v,
                    n,
                    inv_mt_v,
                    e1_v,
                    e2_v,
                    n0_v,
                    &body_rot0,
                    &body_rot1,
                    hot0,
                    hot1,
                    inv_mt0,
                    inv_mt1,
                )
            } else {
                [zero, zero, one]
            };
            let reverse = sub % 2 == 1;
            if has_hub_edges {
                for i in 0..n {
                    acc_x[i] = zero;
                    acc_y[i] = zero;
                    acc_z[i] = zero;
                }
            }
            for k in 1..n {
                let i = if reverse { n - k } else { k };
                let p0_idx = hot0[i].parent;
                if p0_idx != 255 {
                    let pi0 = usize::from(p0_idx);
                    let (dx, dy, dz) = (
                        px[i].vsub(px[pi0]),
                        py[i].vsub(py[pi0]),
                        pz[i].vsub(pz[pi0]),
                    );
                    let l2 = dot3_x2([dx, dy, dz], [dx, dy, dz]);
                    if l2.vge(tol30).movemask() == 3 {
                        let l = l2.vsqrt();
                        let (tix, tiy, tiz) = (tx_v[i], ty_v[i], tz_v[i]);
                        let (iai, dii) = (inv_a_v[i], d_inv_v[i]);
                        let ki = dii.vmul(dot3_x2([tix, tiy, tiz], [dx, dy, dz]));
                        let wix = iai.vmul(dx).vadd(ki.vmul(tix));
                        let wiy = iai.vmul(dy).vadd(ki.vmul(tiy));
                        let wiz = iai.vmul(dz).vadd(ki.vmul(tiz));

                        let (tpx, tpy, tpz) = (tx_v[pi0], ty_v[pi0], tz_v[pi0]);
                        let (iap, dip) = (inv_a_v[pi0], d_inv_v[pi0]);
                        let kp = dip.vmul(dot3_x2([tpx, tpy, tpz], [dx, dy, dz]));
                        let wpx = iap.vmul(dx).vadd(kp.vmul(tpx));
                        let wpy = iap.vmul(dy).vadd(kp.vmul(tpy));
                        let wpz = iap.vmul(dz).vadd(kp.vmul(tpz));

                        let denom_dx = dot3_x2([dx, dy, dz], [wix, wiy, wiz])
                            .vadd(dot3_x2([dx, dy, dz], [wpx, wpy, wpz]))
                            .vadd(len_comp_v.vmul(l2));
                        if denom_dx.vgt(tol24.vmul(l2)).movemask() == 3 {
                            let lambda = l.vmul(l.vsub(t_len[i])).vdiv(denom_dx);
                            let ejw0 = hot0[i].edge_jacobi_w;
                            let ejw1 = hot1[i].edge_jacobi_w;
                            if !has_hub_edges || ejw0 >= 0.999 {
                                let dxi = lambda.vmul(wix);
                                let dyi = lambda.vmul(wiy);
                                let dzi = lambda.vmul(wiz);
                                let dxp = lambda.vmul(wpx);
                                let dyp = lambda.vmul(wpy);
                                let dzp = lambda.vmul(wpz);
                                px[i] = px[i].vsub(dxi);
                                py[i] = py[i].vsub(dyi);
                                pz[i] = pz[i].vsub(dzi);
                                px[pi0] = px[pi0].vadd(dxp);
                                py[pi0] = py[pi0].vadd(dyp);
                                pz[pi0] = pz[pi0].vadd(dzp);
                                continue;
                            } else {
                                let s = F64x2::new(ejw0, ejw1).vmul(lambda);
                                let dxi = s.vmul(wix);
                                let dyi = s.vmul(wiy);
                                let dzi = s.vmul(wiz);
                                let dxp = s.vmul(wpx);
                                let dyp = s.vmul(wpy);
                                let dzp = s.vmul(wpz);
                                acc_x[i] = acc_x[i].vsub(dxi);
                                acc_y[i] = acc_y[i].vsub(dyi);
                                acc_z[i] = acc_z[i].vsub(dzi);
                                acc_x[pi0] = acc_x[pi0].vadd(dxp);
                                acc_y[pi0] = acc_y[pi0].vadd(dyp);
                                acc_z[pi0] = acc_z[pi0].vadd(dzp);
                                continue;
                            }
                        }
                    }
                }
                Self::run_pelagic_edge_scalar_cold(
                    i,
                    p0_idx,
                    p0_idx,
                    t_len[i],
                    len_comp,
                    has_hub_edges,
                    hot0[i],
                    hot1[i],
                    &inv_a_v,
                    &d_inv_v,
                    &tx_v,
                    &ty_v,
                    &tz_v,
                    &mut px,
                    &mut py,
                    &mut pz,
                    &mut acc_x,
                    &mut acc_y,
                    &mut acc_z,
                );
            }
            if has_hub_edges {
                for i in 0..n {
                    px[i] = px[i].vadd(acc_x[i]);
                    py[i] = py[i].vadd(acc_y[i]);
                    pz[i] = pz[i].vadd(acc_z[i]);
                }
            }

            if has_jacobi_hinges {
                for i in 0..n {
                    acc_x[i] = zero;
                    acc_y[i] = zero;
                    acc_z[i] = zero;
                }
            }
            for k in 0..n_h {
                let idx_h = if reverse { n_h - 1 - k } else { k };
                let hg0 = hh0[idx_h];
                let hg1 = hh1[idx_h];
                let (a0, b0, c0) = (usize::from(hg0.a), usize::from(hg0.b), usize::from(hg0.c));
                let u = [
                    px[a0].vsub(px[b0]),
                    py[a0].vsub(py[b0]),
                    pz[a0].vsub(pz[b0]),
                ];
                let v = [
                    px[c0].vsub(px[b0]),
                    py[c0].vsub(py[b0]),
                    pz[c0].vsub(pz[b0]),
                ];
                let u2 = dot3_x2(u, u);
                let v2 = dot3_x2(v, v);
                let u2v2 = u2.vmul(v2);
                let uv_ok = u2.vge(tol24).vand(v2.vge(tol24)).vand(u2v2.vge(tol48));
                if uv_ok.movemask() != 3 {
                    Self::run_pelagic_hinge_scalar_cold(
                        n,
                        true,
                        true,
                        &hg0,
                        &hg1,
                        hinge_comp,
                        has_jacobi_hinges,
                        use_planar_motor,
                        plane_n_v,
                        &body_rot0,
                        &body_rot1,
                        &inv_a_v,
                        &d_inv_v,
                        &tx_v,
                        &ty_v,
                        &tz_v,
                        &mut px,
                        &mut py,
                        &mut pz,
                        &mut acc_x,
                        &mut acc_y,
                        &mut acc_z,
                    );
                    continue;
                }
                let ((iaa, dia), (iab, dib), (iac, dic), ta, tb, tc) = (
                    (inv_a_v[a0], d_inv_v[a0]),
                    (inv_a_v[b0], d_inv_v[b0]),
                    (inv_a_v[c0], d_inv_v[c0]),
                    [tx_v[a0], ty_v[a0], tz_v[a0]],
                    [tx_v[b0], ty_v[b0], tz_v[b0]],
                    [tx_v[c0], ty_v[c0], tz_v[c0]],
                );
                let comp = hg_comp_v[idx_h];
                let target_v = hg_target_v[idx_h];
                let na_v = [hg_nax_v[idx_h], hg_nay_v[idx_h], hg_naz_v[idx_h]];
                let (err, raw_lt, wa_t, wb_t, wc_t) = if use_planar_motor && !hg0.unsigned_3d {
                    let flip = dot3_x2(na_v, plane_n_v).vlt(zero);
                    let n_act = [
                        F64x2::vselect(flip, plane_n_v[0].vneg(), plane_n_v[0]),
                        F64x2::vselect(flip, plane_n_v[1].vneg(), plane_n_v[1]),
                        F64x2::vselect(flip, plane_n_v[2].vneg(), plane_n_v[2]),
                    ];
                    let u_n = dot3_x2(u, n_act);
                    let v_n = dot3_x2(v, n_act);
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
                    let u_p2 = dot3_x2(u_p, u_p);
                    let v_p2 = dot3_x2(v_p, v_p);
                    let w = cross3_x2(v, u);
                    let s = dot3_x2(n_act, w);
                    let c = dot3_x2(u_p, v_p).vneg();
                    let as_ = s.vabs();
                    let ac_ = c.vabs();
                    let as_le_ac = as_.vle(ac_);
                    let m = F64x2::vselect(as_le_ac, ac_, as_);
                    let min_sc = F64x2::vselect(as_le_ac, as_, ac_);
                    let geom_ok = u_p2
                        .vge(tol12.vmul(u2))
                        .vand(v_p2.vge(tol12.vmul(v2)))
                        .vand(u_p2.vge(tol24))
                        .vand(v_p2.vge(tol24))
                        .vand(m.vge(tol30));
                    if geom_ok.movemask() != 3 {
                        Self::run_pelagic_hinge_scalar_cold(
                            n,
                            true,
                            true,
                            &hg0,
                            &hg1,
                            hinge_comp,
                            has_jacobi_hinges,
                            use_planar_motor,
                            plane_n_v,
                            &body_rot0,
                            &body_rot1,
                            &inv_a_v,
                            &d_inv_v,
                            &tx_v,
                            &ty_v,
                            &tz_v,
                            &mut px,
                            &mut py,
                            &mut pz,
                            &mut acc_x,
                            &mut acc_y,
                            &mut acc_z,
                        );
                        continue;
                    }
                    let up_vp = u_p2.vmul(v_p2);
                    let inv_all = one.vdiv(up_vp.vmul(m));
                    let inv_m = up_vp.vmul(inv_all);
                    let inv_uv = m.vmul(inv_all);
                    let inv_up2 = v_p2.vmul(inv_uv);
                    let inv_vp2 = u_p2.vmul(inv_uv);

                    let t_arg = min_sc.vmul(inv_m).vclamp01();
                    let at = fast_atan_01_x2(t_arg);
                    let alpha = F64x2::vselect(as_le_ac, at, half_pi.vsub(at));
                    let beta = F64x2::vselect(c.vlt(zero), pi.vsub(alpha), alpha);
                    let phi = F64x2::vselect(s.vlt(zero), beta.vneg(), beta);
                    let err0 = phi.vsub(target_v);
                    let err = F64x2::vselect(
                        err0.vgt(pi),
                        err0.vsub(tau),
                        F64x2::vselect(err0.vlt(neg_pi), err0.vadd(tau), err0),
                    );
                    let nu = cross3_x2(n_act, u);
                    let nv = cross3_x2(n_act, v);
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
                    let ka = dia.vmul(dot3_x2(ta, g_a));
                    let wa = [
                        iaa.vmul(g_a[0]).vadd(ka.vmul(ta[0])),
                        iaa.vmul(g_a[1]).vadd(ka.vmul(ta[1])),
                        iaa.vmul(g_a[2]).vadd(ka.vmul(ta[2])),
                    ];
                    let kb = dib.vmul(dot3_x2(tb, g_b));
                    let wb = [
                        iab.vmul(g_b[0]).vadd(kb.vmul(tb[0])),
                        iab.vmul(g_b[1]).vadd(kb.vmul(tb[1])),
                        iab.vmul(g_b[2]).vadd(kb.vmul(tb[2])),
                    ];
                    let kc = dic.vmul(dot3_x2(tc, g_c));
                    let wc = [
                        iac.vmul(g_c[0]).vadd(kc.vmul(tc[0])),
                        iac.vmul(g_c[1]).vadd(kc.vmul(tc[1])),
                        iac.vmul(g_c[2]).vadd(kc.vmul(tc[2])),
                    ];
                    let denom = dot3_x2(g_a, wa)
                        .vadd(dot3_x2(g_b, wb))
                        .vadd(dot3_x2(g_c, wc))
                        .vadd(comp);
                    if denom.vgt(tol24).vand(denom.vis_finite()).movemask() != 3 {
                        Self::run_pelagic_hinge_scalar_cold(
                            n,
                            true,
                            true,
                            &hg0,
                            &hg1,
                            hinge_comp,
                            has_jacobi_hinges,
                            use_planar_motor,
                            plane_n_v,
                            &body_rot0,
                            &body_rot1,
                            &inv_a_v,
                            &d_inv_v,
                            &tx_v,
                            &ty_v,
                            &tz_v,
                            &mut px,
                            &mut py,
                            &mut pz,
                            &mut acc_x,
                            &mut acc_y,
                            &mut acc_z,
                        );
                        continue;
                    }
                    (err, err.vneg().vdiv(denom), wa, wb, wc)
                } else {
                    let uv_dot = dot3_x2(u, v).vneg();
                    let w = cross3_x2(v, u);
                    let w2 = dot3_x2(w, w);
                    let non_col = w2.vgt(tol08.vmul(u2v2));
                    if non_col.movemask() != 3 {
                        Self::run_pelagic_hinge_scalar_cold(
                            n,
                            true,
                            true,
                            &hg0,
                            &hg1,
                            hinge_comp,
                            has_jacobi_hinges,
                            use_planar_motor,
                            plane_n_v,
                            &body_rot0,
                            &body_rot1,
                            &inv_a_v,
                            &d_inv_v,
                            &tx_v,
                            &ty_v,
                            &tz_v,
                            &mut px,
                            &mut py,
                            &mut pz,
                            &mut acc_x,
                            &mut acc_y,
                            &mut acc_z,
                        );
                        continue;
                    }
                    let inv_u2v2 = one.vdiv(u2v2);
                    let w_len = w2.vsqrt();
                    let lu_lv = u2v2.vsqrt();
                    let inv_u2 = v2.vmul(inv_u2v2);
                    let inv_v2 = u2.vmul(inv_u2v2);
                    let ca = cross3_x2(w, u);
                    let cc = cross3_x2(w, v);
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
                    let ka_t = dia.vmul(dot3_x2(ta, g_a_t));
                    let wa_t = [
                        iaa.vmul(g_a_t[0]).vadd(ka_t.vmul(ta[0])),
                        iaa.vmul(g_a_t[1]).vadd(ka_t.vmul(ta[1])),
                        iaa.vmul(g_a_t[2]).vadd(ka_t.vmul(ta[2])),
                    ];
                    let kb_t = dib.vmul(dot3_x2(tb, g_b_t));
                    let wb_t = [
                        iab.vmul(g_b_t[0]).vadd(kb_t.vmul(tb[0])),
                        iab.vmul(g_b_t[1]).vadd(kb_t.vmul(tb[1])),
                        iab.vmul(g_b_t[2]).vadd(kb_t.vmul(tb[2])),
                    ];
                    let kc_t = dic.vmul(dot3_x2(tc, g_c_t));
                    let wc_t = [
                        iac.vmul(g_c_t[0]).vadd(kc_t.vmul(tc[0])),
                        iac.vmul(g_c_t[1]).vadd(kc_t.vmul(tc[1])),
                        iac.vmul(g_c_t[2]).vadd(kc_t.vmul(tc[2])),
                    ];
                    let denom_t_mass = dot3_x2(g_a_t, wa_t)
                        .vadd(dot3_x2(g_b_t, wb_t))
                        .vadd(dot3_x2(g_c_t, wc_t))
                        .vadd(w2.vmul(comp));
                    let d_ok = denom_t_mass
                        .vgt(tol24.vmul(w2))
                        .vand(denom_t_mass.vis_finite())
                        .movemask();
                    if d_ok != 3 {
                        Self::run_pelagic_hinge_scalar_cold(
                            n,
                            (d_ok & 1) != 0,
                            (d_ok & 2) != 0,
                            &hg0,
                            &hg1,
                            hinge_comp,
                            has_jacobi_hinges,
                            use_planar_motor,
                            plane_n_v,
                            &body_rot0,
                            &body_rot1,
                            &inv_a_v,
                            &d_inv_v,
                            &tx_v,
                            &ty_v,
                            &tz_v,
                            &mut px,
                            &mut py,
                            &mut pz,
                            &mut acc_x,
                            &mut acc_y,
                            &mut acc_z,
                        );
                        continue;
                    }
                    let uv_ge0 = uv_dot.vge(zero);
                    let denom_ang = F64x2::vselect(uv_ge0, lu_lv.vadd(uv_dot), lu_lv.vsub(uv_dot));
                    let (err, inv_dm) = if hg0.unsigned_3d {
                        let inv_both = one.vdiv(denom_ang.vmul(denom_t_mass));
                        let inv_da = denom_t_mass.vmul(inv_both);
                        let inv_dm = denom_ang.vmul(inv_both);
                        let t_arg = w_len.vmul(inv_da).vclamp01();
                        let theta_p = two.vmul(fast_atan_01_x2(t_arg));
                        let theta = F64x2::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                        (theta.vsub(target_v), inv_dm)
                    } else {
                        let w_da = w_len.vmul(denom_ang);
                        let inv_all = one.vdiv(w_da.vmul(denom_t_mass));
                        let inv_dm = w_da.vmul(inv_all);
                        let inv_w_da = denom_t_mass.vmul(inv_all);
                        let inv_w = denom_ang.vmul(inv_w_da);
                        let inv_da = w_len.vmul(inv_w_da);
                        let bh_dot_n = dot3_x2(w, na_v).vmul(inv_w);
                        let t_arg = w_len.vmul(inv_da).vclamp01();
                        let theta_p = two.vmul(fast_atan_01_x2(t_arg));
                        let theta = F64x2::vselect(uv_ge0, theta_p, pi.vsub(theta_p));
                        let oop = uv_dot
                            .vgt(zero)
                            .vand(w2.vlt(tol02.vmul(u2v2)))
                            .vand(bh_dot_n.vabs().vlt(half))
                            .movemask();
                        if oop != 0 {
                            if (oop & 1) != 0 {
                                Self::apply_hinge_oop_lane_from_intermediates(
                                    false,
                                    a0,
                                    b0,
                                    c0,
                                    comp.lo(),
                                    has_jacobi_hinges,
                                    hg0.jacobi_w,
                                    target_v.lo(),
                                    na_v,
                                    u,
                                    v,
                                    inv_u2,
                                    inv_v2,
                                    w,
                                    inv_w,
                                    theta,
                                    iaa,
                                    dia,
                                    iab,
                                    dib,
                                    iac,
                                    dic,
                                    ta,
                                    tb,
                                    tc,
                                    &mut px,
                                    &mut py,
                                    &mut pz,
                                    &mut acc_x,
                                    &mut acc_y,
                                    &mut acc_z,
                                );
                            } else {
                                let e0 = theta.lo() - target_v.lo() * bh_dot_n.lo();
                                let raw0 = (-e0 * w_len.lo()) * inv_dm.lo();
                                let wa0 = [wa_t[0].lo(), wa_t[1].lo(), wa_t[2].lo()];
                                let wb0 = [wb_t[0].lo(), wb_t[1].lo(), wb_t[2].lo()];
                                let wc0 = [wc_t[0].lo(), wc_t[1].lo(), wc_t[2].lo()];
                                let lt0 = if e0.abs() <= 0.20 {
                                    raw0
                                } else {
                                    capped_hinge_step_cold(raw0, wa0, wb0, wc0)
                                };
                                let use_acc0 = has_jacobi_hinges && hg0.jacobi_w < 0.999;
                                let s0 = if use_acc0 { hg0.jacobi_w * lt0 } else { lt0 };
                                Self::commit_hinge_lane_scalar(
                                    false, use_acc0, a0, b0, c0, s0, wa0, wb0, wc0, &mut px,
                                    &mut py, &mut pz, &mut acc_x, &mut acc_y, &mut acc_z,
                                );
                            }
                            if (oop & 2) != 0 {
                                Self::apply_hinge_oop_lane_from_intermediates(
                                    true,
                                    a0,
                                    b0,
                                    c0,
                                    comp.hi(),
                                    has_jacobi_hinges,
                                    hg1.jacobi_w,
                                    target_v.hi(),
                                    na_v,
                                    u,
                                    v,
                                    inv_u2,
                                    inv_v2,
                                    w,
                                    inv_w,
                                    theta,
                                    iaa,
                                    dia,
                                    iab,
                                    dib,
                                    iac,
                                    dic,
                                    ta,
                                    tb,
                                    tc,
                                    &mut px,
                                    &mut py,
                                    &mut pz,
                                    &mut acc_x,
                                    &mut acc_y,
                                    &mut acc_z,
                                );
                            } else {
                                let e1 = theta.hi() - target_v.hi() * bh_dot_n.hi();
                                let raw1 = (-e1 * w_len.hi()) * inv_dm.hi();
                                let wa1 = [wa_t[0].hi(), wa_t[1].hi(), wa_t[2].hi()];
                                let wb1 = [wb_t[0].hi(), wb_t[1].hi(), wb_t[2].hi()];
                                let wc1 = [wc_t[0].hi(), wc_t[1].hi(), wc_t[2].hi()];
                                let lt1 = if e1.abs() <= 0.20 {
                                    raw1
                                } else {
                                    capped_hinge_step_cold(raw1, wa1, wb1, wc1)
                                };
                                let use_acc1 = has_jacobi_hinges && hg1.jacobi_w < 0.999;
                                let s1 = if use_acc1 { hg1.jacobi_w * lt1 } else { lt1 };
                                Self::commit_hinge_lane_scalar(
                                    true, use_acc1, a0, b0, c0, s1, wa1, wb1, wc1, &mut px,
                                    &mut py, &mut pz, &mut acc_x, &mut acc_y, &mut acc_z,
                                );
                            }
                            continue;
                        }
                        (theta.vsub(target_v.vmul(bh_dot_n)), inv_dm)
                    };
                    (err, err.vneg().vmul(w_len).vmul(inv_dm), wa_t, wb_t, wc_t)
                };
                let need_cap = err.vabs().vgt(tol20);
                let lambda_t = if need_cap.movemask() == 0 {
                    raw_lt
                } else {
                    cap_hinge_step_x2(raw_lt, wa_t, wb_t, wc_t, need_cap)
                };
                if !has_jacobi_hinges || hg0.jacobi_w >= 0.999 {
                    let dax = lambda_t.vmul(wa_t[0]);
                    let day = lambda_t.vmul(wa_t[1]);
                    let daz = lambda_t.vmul(wa_t[2]);
                    let dbx = lambda_t.vmul(wb_t[0]);
                    let dby = lambda_t.vmul(wb_t[1]);
                    let dbz = lambda_t.vmul(wb_t[2]);
                    let dcx = lambda_t.vmul(wc_t[0]);
                    let dcy = lambda_t.vmul(wc_t[1]);
                    let dcz = lambda_t.vmul(wc_t[2]);
                    px[a0] = px[a0].vadd(dax);
                    py[a0] = py[a0].vadd(day);
                    pz[a0] = pz[a0].vadd(daz);
                    px[b0] = px[b0].vadd(dbx);
                    py[b0] = py[b0].vadd(dby);
                    pz[b0] = pz[b0].vadd(dbz);
                    px[c0] = px[c0].vadd(dcx);
                    py[c0] = py[c0].vadd(dcy);
                    pz[c0] = pz[c0].vadd(dcz);
                } else {
                    let s = F64x2::new(hg0.jacobi_w, hg1.jacobi_w).vmul(lambda_t);
                    let dax = s.vmul(wa_t[0]);
                    let day = s.vmul(wa_t[1]);
                    let daz = s.vmul(wa_t[2]);
                    let dbx = s.vmul(wb_t[0]);
                    let dby = s.vmul(wb_t[1]);
                    let dbz = s.vmul(wb_t[2]);
                    let dcx = s.vmul(wc_t[0]);
                    let dcy = s.vmul(wc_t[1]);
                    let dcz = s.vmul(wc_t[2]);
                    acc_x[a0] = acc_x[a0].vadd(dax);
                    acc_y[a0] = acc_y[a0].vadd(day);
                    acc_z[a0] = acc_z[a0].vadd(daz);
                    acc_x[b0] = acc_x[b0].vadd(dbx);
                    acc_y[b0] = acc_y[b0].vadd(dby);
                    acc_z[b0] = acc_z[b0].vadd(dbz);
                    acc_x[c0] = acc_x[c0].vadd(dcx);
                    acc_y[c0] = acc_y[c0].vadd(dcy);
                    acc_z[c0] = acc_z[c0].vadd(dcz);
                }
            }
            if has_jacobi_hinges {
                for i in 0..n {
                    px[i] = px[i].vadd(acc_x[i]);
                    py[i] = py[i].vadd(acc_y[i]);
                    pz[i] = pz[i].vadd(acc_z[i]);
                }
            }

            if n_s > 0 {
                Self::solve_pelagic_struts_x2(
                    struts0,
                    &strut_target_v[..n_s],
                    &strut_comp_v[..n_s],
                    &inv_a_v,
                    &d_inv_v,
                    &tx_v,
                    &ty_v,
                    &tz_v,
                    &mut px,
                    &mut py,
                    &mut pz,
                );
            }

            // 3b & 4. Fused seabed/surface clamp + velocity derivation in `F64x2`.
            let mut trip_mask = 0i32;
            for i in 0..n {
                let mut pz_i = pz[i];
                let zf = z_floor_v[i];
                let zc = z_ceil_v[i];
                let below = pz_i.vlt(zf).movemask();
                if below != 0 {
                    let pen = zf.vsub(pz_i);
                    let fn_v = mi_v[i].vmul(pen.vmul(inv_h2v).vadd(grav_v));
                    if (below & 1) != 0 {
                        last_normal0 += fn_v.lo();
                    }
                    if (below & 2) != 0 {
                        last_normal1 += fn_v.hi();
                    }
                    pz_i = F64x2::vselect(pz_i.vlt(zf), zf, pz_i);
                }
                let above = pz_i.vgt(zc).movemask();
                if above != 0 {
                    pz_i = F64x2::vselect(pz_i.vgt(zc), zc, pz_i);
                }
                pz[i] = pz_i;
                let dx = px[i].vsub(old_px[i]);
                let dy = py[i].vsub(old_py[i]);
                let dz = pz_i.vsub(old_pz[i]);
                let d2 = dot3_x2([dx, dy, dz], [dx, dy, dz]);
                trip_mask |= (!d2.vle(d2_cap).movemask()) & 3;
                vx[i] = dx.vmul(inv_hv);
                vy[i] = dy.vmul(inv_hv);
                vz[i] = dz.vmul(inv_hv);
            }
            if trip_mask != 0 {
                if (trip_mask & 1) != 0 {
                    Self::clamp_pelagic_pair_lane_cold(
                        false,
                        n,
                        ge0,
                        sc0,
                        nf0,
                        hot0,
                        inv_mt0,
                        inv_h,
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
                    );
                }
                if (trip_mask & 2) != 0 {
                    Self::clamp_pelagic_pair_lane_cold(
                        true,
                        n,
                        ge1,
                        sc1,
                        nf1,
                        hot1,
                        inv_mt1,
                        inv_h,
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
                    );
                }
            }
        }

        Self::unpack_pair_vec(n, &px, &py, &pz, pos0, pos1);
        Self::unpack_pair_vec(n, &vx, &vy, &vz, vel0, vel1);

        if any_hydro0 {
            Self::update_hydro_radii_cold(c_mut0, pos0, rad0, n);
        }
        if any_hydro1 {
            Self::update_hydro_radii_cold(c_mut1, pos1, rad1, n);
        }

        *lcn0 = last_normal0;
        *lb0 = const_buoy0;
        *lcn1 = last_normal1;
        *lb1 = const_buoy1;

        // Fused post-step COM + Procrustes + covariance + z extrema for both bodies in `F64x2`.
        let (mut ax_v, mut ay_v, mut az_v) = (zero, zero, zero);
        let (mut zlo0, mut zhi0) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut zlo1, mut zhi1) = (f64::INFINITY, f64::NEG_INFINITY);
        let px_root = px[0];
        let py_root = py[0];
        let pz_root = pz[0];
        let mut has_3d_z0 = rest_3d;
        let mut has_3d_z1 = rest_3d;
        let (sc_0, ss_0, sc_1, ss_1, cov0, cov1) = if rest_3d {
            let mut sc_v = zero;
            let mut ss_v = zero;
            let mut cov_v = [[zero; 3]; 3];
            for i in 0..n {
                let r_i_v = if any_hydro0 || any_hydro1 {
                    F64x2::new(
                        if any_hydro0 && hot0[i].is_hydro { rad0[i] } else { cold0[i].r0 },
                        if any_hydro1 && hot1[i].is_hydro { rad1[i] } else { cold1[i].r0 },
                    )
                } else {
                    r_stat_v[i]
                };
                let z_lo_i = pz[i].vsub(r_i_v);
                let z_hi_i = pz[i].vadd(r_i_v);
                let (zlo0_i, zlo1_i) = (z_lo_i.lo(), z_lo_i.hi());
                let (zhi0_i, zhi1_i) = (z_hi_i.lo(), z_hi_i.hi());
                if zlo0_i < zlo0 { zlo0 = zlo0_i; }
                if zhi0_i > zhi0 { zhi0 = zhi0_i; }
                if zlo1_i < zlo1 { zlo1 = zlo1_i; }
                if zhi1_i > zhi1 { zhi1 = zhi1_i; }

                let dp_x = px[i].vsub(px_root);
                let dp_y = py[i].vsub(py_root);
                let dp_z = pz[i].vsub(pz_root);
                let mi = mi_v[i];
                ax_v = ax_v.vadd(mi.vmul(px[i]));
                ay_v = ay_v.vadd(mi.vmul(py[i]));
                az_v = az_v.vadd(mi.vmul(pz[i]));
                let mrx = mr_x_v[i];
                let mry = mr_y_v[i];
                let mrz = mr_z_v[i];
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
            let (c0, c1) = extract_mat_lanes(&cov_v);
            (sc_v.lo(), ss_v.lo(), sc_v.hi(), ss_v.hi(), c0, c1)
        } else {
            let (mut a00_v, mut a01_v, mut a10_v, mut a11_v, mut a20_v, mut a21_v) =
                (zero, zero, zero, zero, zero, zero);
            let tol09_z = F64x2::splat(1e-9);
            let mut z_mask = 0i32;
            for i in 0..n {
                let r_i_v = if any_hydro0 || any_hydro1 {
                    F64x2::new(
                        if any_hydro0 && hot0[i].is_hydro { rad0[i] } else { cold0[i].r0 },
                        if any_hydro1 && hot1[i].is_hydro { rad1[i] } else { cold1[i].r0 },
                    )
                } else {
                    r_stat_v[i]
                };
                let z_lo_i = pz[i].vsub(r_i_v);
                let z_hi_i = pz[i].vadd(r_i_v);
                let (zlo0_i, zlo1_i) = (z_lo_i.lo(), z_lo_i.hi());
                let (zhi0_i, zhi1_i) = (z_hi_i.lo(), z_hi_i.hi());
                if zlo0_i < zlo0 { zlo0 = zlo0_i; }
                if zhi0_i > zhi0 { zhi0 = zhi0_i; }
                if zlo1_i < zlo1 { zlo1 = zlo1_i; }
                if zhi1_i > zhi1 { zhi1 = zhi1_i; }

                let dp_x = px[i].vsub(px_root);
                let dp_y = py[i].vsub(py_root);
                let dp_z = pz[i].vsub(pz_root);
                let mi = mi_v[i];
                ax_v = ax_v.vadd(mi.vmul(px[i]));
                ay_v = ay_v.vadd(mi.vmul(py[i]));
                az_v = az_v.vadd(mi.vmul(pz[i]));
                let mrx = mr_x_v[i];
                let mry = mr_y_v[i];
                a00_v = a00_v.vadd(dp_x.vmul(mrx));
                a01_v = a01_v.vadd(dp_x.vmul(mry));
                a10_v = a10_v.vadd(dp_y.vmul(mrx));
                a11_v = a11_v.vadd(dp_y.vmul(mry));
                a20_v = a20_v.vadd(dp_z.vmul(mrx));
                a21_v = a21_v.vadd(dp_z.vmul(mry));
                z_mask |= dp_z.vabs().vgt(tol09_z).movemask();
            }
            if (z_mask & 1) != 0 { has_3d_z0 = true; }
            if (z_mask & 2) != 0 { has_3d_z1 = true; }
            let (a00, b00) = (a00_v.lo(), a00_v.hi());
            let (a01, b01) = (a01_v.lo(), a01_v.hi());
            let (a10, b10) = (a10_v.lo(), a10_v.hi());
            let (a11, b11) = (a11_v.lo(), a11_v.hi());
            let (a20, b20) = (a20_v.lo(), a20_v.hi());
            let (a21, b21) = (a21_v.lo(), a21_v.hi());
            (
                a00 + a11,
                a10 - a01,
                b00 + b11,
                b10 - b01,
                [[a00, a01, 0.0], [a10, a11, 0.0], [a20, a21, 0.0]],
                [[b00, b01, 0.0], [b10, b11, 0.0], [b20, b21, 0.0]],
            )
        };
        let dcm_x = ax_v.vsub(bx_v).vmul(inv_mt_v);
        let dcm_y = ay_v.vsub(by_v).vmul(inv_mt_v);
        let dcm_z = az_v.vsub(bz_v).vmul(inv_mt_v);

        let r2_0 = sc_0 * sc_0 + ss_0 * ss_0;
        let r2_1 = sc_1 * sc_1 + ss_1 * ss_1;
        let p_ok0 = c_mut0.has_planar_extent && r2_0 > c_mut0.rest_inertia_sq_tol;
        let p_ok1 = c_mut1.has_planar_extent && r2_1 > c_mut1.rest_inertia_sq_tol;

        let (yaw0, yaw1) = if p_ok0 && p_ok1 {
            let inv_r = one.vdiv(F64x2::new(r2_0, r2_1).vsqrt());
            let cy_v = F64x2::new(sc_0, sc_1).vmul(inv_r);
            let sy_v = F64x2::new(ss_0, ss_1).vmul(inv_r);
            let (cy0, cy1) = (cy_v.lo(), cy_v.hi());
            let (sy0, sy1) = (sy_v.lo(), sy_v.hi());
            let (rot0, rot1) = if has_3d_z0 && has_3d_z1 {
                extract_so3_rotation_x2(&cov0, cy0, sy0, &cov1, cy1, sy1)
            } else {
                let r0 = if has_3d_z0 {
                    extract_so3_rotation(&cov0, cy0, sy0)
                } else {
                    [[cy0, -sy0, 0.0], [sy0, cy0, 0.0], [0.0, 0.0, 1.0]]
                };
                let r1 = if has_3d_z1 {
                    extract_so3_rotation(&cov1, cy1, sy1)
                } else {
                    [[cy1, -sy1, 0.0], [sy1, cy1, 0.0], [0.0, 0.0, 1.0]]
                };
                (r0, r1)
            };
            c_mut0.last_cy = cy0;
            c_mut0.last_sy = sy0;
            c_mut0.last_rot = rot0;
            *cached_rot0 = Some(rot0);
            c_mut1.last_cy = cy1;
            c_mut1.last_sy = sy1;
            c_mut1.last_rot = rot1;
            *cached_rot1 = Some(rot1);
            let y0 = if has_3d_z0 {
                let [cf, sf] = c_mut0.rest_fwd_cs;
                let fw = mat3_mul_vec(&rot0, [cf, sf, 0.0]);
                if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                    libm::atan2(fw[1], fw[0]) - rest_fwd0
                } else {
                    libm::atan2(ss_0, sc_0)
                }
            } else {
                libm::atan2(ss_0, sc_0)
            };
            let y1 = if has_3d_z1 {
                let [cf, sf] = c_mut1.rest_fwd_cs;
                let fw = mat3_mul_vec(&rot1, [cf, sf, 0.0]);
                if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                    libm::atan2(fw[1], fw[0]) - rest_fwd1
                } else {
                    libm::atan2(ss_1, sc_1)
                }
            } else {
                libm::atan2(ss_1, sc_1)
            };
            c_mut0.last_yaw = Some(y0);
            c_mut0.yaw_valid = true;
            c_mut1.last_yaw = Some(y1);
            c_mut1.yaw_valid = true;
            (Some(y0), Some(y1))
        } else {
            let y0 = if p_ok0 {
                let inv_r = 1.0 / libm::sqrt(r2_0);
                let (cy, sy) = (sc_0 * inv_r, ss_0 * inv_r);
                let rot = if has_3d_z0 {
                    extract_so3_rotation(&cov0, cy, sy)
                } else {
                    [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
                };
                c_mut0.last_cy = cy;
                c_mut0.last_sy = sy;
                c_mut0.last_rot = rot;
                *cached_rot0 = Some(rot);
                let y = if has_3d_z0 {
                    let [cf, sf] = c_mut0.rest_fwd_cs;
                    let fw = mat3_mul_vec(&rot, [cf, sf, 0.0]);
                    if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                        libm::atan2(fw[1], fw[0]) - rest_fwd0
                    } else {
                        libm::atan2(ss_0, sc_0)
                    }
                } else {
                    libm::atan2(ss_0, sc_0)
                };
                c_mut0.last_yaw = Some(y);
                c_mut0.yaw_valid = true;
                Some(y)
            } else {
                Self::finish_post_step_so3_tails(
                    c_mut0,
                    cached_rot0,
                    &cov0,
                    has_3d_z0,
                    sc_0,
                    ss_0,
                    r2_0,
                    rest_fwd0,
                )
            };
            let y1 = if p_ok1 {
                let inv_r = 1.0 / libm::sqrt(r2_1);
                let (cy, sy) = (sc_1 * inv_r, ss_1 * inv_r);
                let rot = if has_3d_z1 {
                    extract_so3_rotation(&cov1, cy, sy)
                } else {
                    [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
                };
                c_mut1.last_cy = cy;
                c_mut1.last_sy = sy;
                c_mut1.last_rot = rot;
                *cached_rot1 = Some(rot);
                let y = if has_3d_z1 {
                    let [cf, sf] = c_mut1.rest_fwd_cs;
                    let fw = mat3_mul_vec(&rot, [cf, sf, 0.0]);
                    if fw[0] * fw[0] + fw[1] * fw[1] > 1e-8 {
                        libm::atan2(fw[1], fw[0]) - rest_fwd1
                    } else {
                        libm::atan2(ss_1, sc_1)
                    }
                } else {
                    libm::atan2(ss_1, sc_1)
                };
                c_mut1.last_yaw = Some(y);
                c_mut1.yaw_valid = true;
                Some(y)
            } else {
                Self::finish_post_step_so3_tails(
                    c_mut1,
                    cached_rot1,
                    &cov1,
                    has_3d_z1,
                    sc_1,
                    ss_1,
                    r2_1,
                    rest_fwd1,
                )
            };
            (y0, y1)
        };
        (
            ([dcm_x.lo(), dcm_y.lo(), dcm_z.lo()], yaw0, rest_fwd0, zlo0, zhi0),
            ([dcm_x.hi(), dcm_y.hi(), dcm_z.hi()], yaw1, rest_fwd1, zlo1, zhi1),
        )
    }

    /// General 3D XPBD path for webbed membranes, buoyancy/gravity, air-water interfaces, and ground contact.
    /// Outlined (`#[inline(never)]`) with stack-allocated `strut_targets` and hot/cold split slices.
    #[inline(never)]
    fn step_3d_general_impl<
        const CAP: usize,
        const MCAP: usize,
        const WCAP: usize,
        const HAS_WEBS: bool,
    >(
        &mut self,
        n: usize,
        node_actuation: &[f64],
        env: &StepEnv,
    ) {
        let h = DT / N_SUB as f64;
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let len_comp = 1e-7 * inv_h2;
        let hinge_comp = HINGE_COMPLIANCE * inv_h2;
        let strut_comp = 5e-6 * inv_h2;
        let mut last_normal = 0.0;
        let mut last_buoy = 0.0;

        let mut pos = [[0.0; 3]; CAP];
        let mut vel = [[0.0; 3]; CAP];
        let mut old_pos = [[0.0; 3]; CAP];
        let mut tangents = [[0.0, 0.0, 1.0]; CAP];
        let mut inv_a_arr = [0.0; CAP];
        let mut d_inv_arr = [0.0; CAP];
        let mut alpha_arr = [0.0; CAP];
        let mut diff_arr = [0.0; CAP];
        let mut m_eff = [[[0.0; 3]; 3]; MCAP];
        let mut w_inv = [[[0.0; 3]; 3]; MCAP];
        let mut local_rho = [0.0; CAP];
        let mut local_flow = [[0.0; 3]; CAP];
        let mut c_par_arr = [0.0; CAP];
        let mut c_perp_arr = [0.0; CAP];
        let mut area_arr = [0.0; CAP];
        let mut inv_dm_arr = [0.0; CAP];
        let mut ext_force = [[0.0; 3]; CAP];
        let mut has_web = [false; MCAP];
        let mut target_len = [0.0; CAP];
        let mut t_acc = [[0.0; 3]; CAP];
        let mut edge_dir = [[0.0; 3]; CAP];
        let mut t_deg = [0u8; CAP];
        let mut web_geom: [(usize, usize, usize, f64, f64, [f64; 3]); WCAP] =
            [(0, 0, 0, 0.0, 0.0, [0.0; 3]); WCAP];
        let mut strut_targets = [(0.0f64, 0.0f64); INLINE_STRUTS];

        pos[..n].copy_from_slice(&self.pos[..n]);
        vel[..n].copy_from_slice(&self.velocity[..n]);

        let (any_hydro, n_cached_struts) = {
            let cache = self.cache.as_deref().unwrap();
            let any_hydro = cache.any_hydro;
            {
                let hot_nodes = cache.hot_nodes_slice();
                let cold_nodes = cache.cold_nodes_slice();
                for i in 0..n {
                    let cn = &cold_nodes[i];
                    target_len[i] = if any_hydro && hot_nodes[i].is_hydro {
                        let act = node_actuation.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                        cn.rest_len * (1.0 + cn.level_sign * 0.12 * act)
                    } else {
                        cn.rest_len
                    };
                }
            }
            let n_cached_struts = if cache.n_struts > 0 {
                let n_s = cache.n_struts.min(INLINE_STRUTS);
                let hot_hinges = cache.hot_hinges_slice();
                let hinge_meta = cache.hinge_meta_slice();
                let struts = cache.struts_slice();
                for s_idx in 0..n_s {
                    strut_targets[s_idx] = resolve_strut_target(
                        &struts[s_idx],
                        &target_len,
                        hot_hinges,
                        hinge_meta,
                        strut_comp,
                        any_hydro,
                    );
                }
                n_s
            } else {
                0
            };
            (any_hydro, n_cached_struts)
        };

        let cache = self.cache.as_deref().unwrap();
        let inv_mt = cache.inv_total_mass;
        let body_rot = cache.last_rot;
        let use_planar_motor = !cache.has_3d_rest;
        let has_hub_edges = cache.has_hub_edges;
        let has_jacobi_hinges = cache.has_jacobi_hinges;
        let hot_nodes = cache.hot_nodes_slice();
        let cold_nodes = cache.cold_nodes_slice();
        let hot_hinges = cache.hot_hinges_slice();
        let hinge_meta = cache.hinge_meta_slice();
        let cross_struts = cache.struts_slice();
        let webs = cache.webs_slice();
        let n_h = hot_hinges.len();
        let has_gravity = env.gravity_ms2 > 0.0;
        let has_ext = has_gravity || HAS_WEBS;
        let deep_water = !has_gravity
            && env.ground_z_m < -1.0e3
            && (0..n).all(|i| {
                let r_bound = if hot_nodes[i].is_hydro {
                    1.8 * cold_nodes[i].r0
                } else {
                    cold_nodes[i].r0
                };
                pos[i][2] + r_bound + 1.0 < env.sea_level_m
            });

        // Hoist per-node water medium & live hydrostatic RFT once per tick when deeply submerged.
        if deep_water {
            let rho = env.water.rho;
            let mu = env.water.mu;
            let flow = env.current;
            for i in 0..n {
                let hn = &hot_nodes[i];
                let cn = &cold_nodes[i];
                let (c_par, cyl_added, area) = if hn.is_hydro {
                    hydro_rft(cn, self.radii[i], rho, mu)
                } else {
                    (
                        mu * cn.c_par_per_mu,
                        if rho > 0.0 { rho * cn.cyl_added_per_rho } else { 0.0 },
                        cn.area,
                    )
                };
                let c_perp = 2.0 * c_par;
                local_rho[i] = rho;
                local_flow[i] = flow;
                c_par_arr[i] = c_par;
                c_perp_arr[i] = c_perp;
                area_arr[i] = area;
                let mi = hn.mi;
                inv_dm_arr[i] = h / (mi + cyl_added).max(1e-18);
                let alpha = mi + cyl_added + h * c_perp;
                let beta = mi + h * c_par;
                let inv_a = 1.0 / alpha.max(1e-18);
                let inv_b = 1.0 / beta.max(1e-18);
                inv_a_arr[i] = inv_a;
                d_inv_arr[i] = inv_b - inv_a;
                alpha_arr[i] = alpha;
                diff_arr[i] = beta - alpha;
            }
        }

        let mut hub_acc = [[0.0f64; 3]; CAP];
        let mut ring_acc = [[0.0f64; 3]; CAP];

        for sub in 0..N_SUB {
            last_normal = 0.0;
            last_buoy = 0.0;
            old_pos[..n].copy_from_slice(&pos[..n]);

            // 1. Per-substep link tangents with degree-1 leaf shortcut.
            for i in 0..n {
                t_acc[i] = [0.0; 3];
                t_deg[i] = 0;
            }
            for i in 1..n {
                let p = hot_nodes[i].parent;
                if p == 255 {
                    edge_dir[i] = [0.0; 3];
                    continue;
                }
                let pi = usize::from(p);
                let dx = sub3(pos[i], pos[pi]);
                let len2 = dot3(dx, dx);
                if len2 > 1e-24 {
                    let inv_l = 1.0 / libm::sqrt(len2);
                    let e = [dx[0] * inv_l, dx[1] * inv_l, dx[2] * inv_l];
                    edge_dir[i] = e;
                    t_acc[i][0] += e[0];
                    t_acc[i][1] += e[1];
                    t_acc[i][2] += e[2];
                    t_deg[i] += 1;
                    t_acc[pi][0] += e[0];
                    t_acc[pi][1] += e[1];
                    t_acc[pi][2] += e[2];
                    t_deg[pi] += 1;
                } else {
                    edge_dir[i] = [0.0; 3];
                }
            }
            for i in 0..n {
                tangents[i] = match t_deg[i] {
                    1 => t_acc[i],
                    0 => mat3_mul_vec(&body_rot, cold_nodes[i].rest_axis),
                    _ => {
                        let tn2 = dot3(t_acc[i], t_acc[i]);
                        if tn2 > 0.09 {
                            let inv_t = 1.0 / libm::sqrt(tn2);
                            [t_acc[i][0] * inv_t, t_acc[i][1] * inv_t, t_acc[i][2] * inv_t]
                        } else if hot_nodes[i].parent != 255 && dot3(edge_dir[i], edge_dir[i]) > 0.5 {
                            edge_dir[i]
                        } else {
                            mat3_mul_vec(&body_rot, cold_nodes[i].rest_axis)
                        }
                    }
                };
            }

            // 2. Blended medium, slender-body RFT drag, and upper-triangular symmetric mass tensor.
            if deep_water {
                if HAS_WEBS {
                    for i in 0..n {
                        has_web[i] = false;
                        let alpha = alpha_arr[i];
                        let diff = diff_arr[i];
                        let t = tangents[i];
                        let d0 = diff * t[0];
                        let d1 = diff * t[1];
                        m_eff[i][0][0] = alpha + d0 * t[0];
                        m_eff[i][0][1] = d0 * t[1];
                        m_eff[i][0][2] = d0 * t[2];
                        m_eff[i][1][1] = alpha + d1 * t[1];
                        m_eff[i][1][2] = d1 * t[2];
                        m_eff[i][2][2] = alpha + diff * t[2] * t[2];
                    }
                }
            } else {
                for i in 0..n {
                    let hn = &hot_nodes[i];
                    let cn = &cold_nodes[i];
                    let r = self.radii[i];
                    let z = pos[i][2];
                    let (rho, mu, flow) = if z + r <= env.sea_level_m {
                        (env.water.rho, env.water.mu, env.current)
                    } else if z - r >= env.sea_level_m {
                        (env.air.rho, env.air.mu, env.wind)
                    } else {
                        let f_sub = sphere_submerged_fraction(z, r, env.sea_level_m);
                        let med = MediumProps::blend(env.water, env.air, f_sub);
                        (
                            med.rho,
                            med.mu,
                            [
                                env.current[0] * f_sub + env.wind[0] * (1.0 - f_sub),
                                env.current[1] * f_sub + env.wind[1] * (1.0 - f_sub),
                                env.current[2] * f_sub + env.wind[2] * (1.0 - f_sub),
                            ],
                        )
                    };
                    local_rho[i] = rho;
                    local_flow[i] = flow;
                    let (c_par, cyl_added, area) = if hn.is_hydro {
                        hydro_rft(cn, r, rho, mu)
                    } else {
                        (
                            mu * cn.c_par_per_mu,
                            if rho > 0.0 { rho * cn.cyl_added_per_rho } else { 0.0 },
                            cn.area,
                        )
                    };
                    let c_perp = 2.0 * c_par;
                    c_par_arr[i] = c_par;
                    c_perp_arr[i] = c_perp;
                    area_arr[i] = area;
                    let mi = hn.mi;
                    inv_dm_arr[i] = h / (mi + cyl_added).max(1e-18);
                    let alpha = mi + cyl_added + h * c_perp;
                    let beta = mi + h * c_par;
                    let inv_a = 1.0 / alpha.max(1e-18);
                    let inv_b = 1.0 / beta.max(1e-18);
                    inv_a_arr[i] = inv_a;
                    d_inv_arr[i] = inv_b - inv_a;
                    if HAS_WEBS {
                        has_web[i] = false;
                        let t = tangents[i];
                        let diff = beta - alpha;
                        let d0 = diff * t[0];
                        let d1 = diff * t[1];
                        m_eff[i][0][0] = alpha + d0 * t[0];
                        m_eff[i][0][1] = d0 * t[1];
                        m_eff[i][0][2] = d0 * t[2];
                        m_eff[i][1][1] = alpha + d1 * t[1];
                        m_eff[i][1][2] = d1 * t[2];
                        m_eff[i][2][2] = alpha + diff * t[2] * t[2];
                    }
                }
            }

            let mut n_wg = 0usize;
            if HAS_WEBS {
                for &[ia, ib, ic] in webs {
                    let (a, b, c) = (usize::from(ia), usize::from(ib), usize::from(ic));
                    let ab = sub3(pos[b], pos[a]);
                    let ac = sub3(pos[c], pos[a]);
                    let cr = cross3(ab, ac);
                    let area2_sq = dot3(cr, cr);
                    if area2_sq <= 1e-32 {
                        continue;
                    }
                    let area2 = libm::sqrt(area2_sq);
                    let inv_a2 = 1.0 / area2;
                    let area = 0.5 * area2;
                    let normal = [cr[0] * inv_a2, cr[1] * inv_a2, cr[2] * inv_a2];
                    let rho = if deep_water {
                        env.water.rho
                    } else {
                        (local_rho[a] + local_rho[b] + local_rho[c]) * (1.0 / 3.0)
                    };
                    if rho > 0.0 {
                        let added_scale = (1.0 / 3.0) * rho * area * libm::sqrt(area);
                        mat3_add_outer_sym(&mut m_eff[a], normal, added_scale);
                        mat3_add_outer_sym(&mut m_eff[b], normal, added_scale);
                        mat3_add_outer_sym(&mut m_eff[c], normal, added_scale);
                        has_web[a] = true;
                        has_web[b] = true;
                        has_web[c] = true;
                        if n_wg < web_geom.len() {
                            web_geom[n_wg] = (a, b, c, area, rho, normal);
                            n_wg += 1;
                        }
                    }
                }
                for i in 0..n {
                    if has_web[i] {
                        w_inv[i] = mat3_inv_sym(&m_eff[i]);
                    }
                }
            }

            let apply_w = |idx: usize, v: [f64; 3]| -> [f64; 3] {
                if HAS_WEBS && has_web[idx] {
                    mat3_mul_vec(&w_inv[idx], v)
                } else {
                    let t = tangents[idx];
                    let ia = inv_a_arr[idx];
                    let k = d_inv_arr[idx] * dot3(t, v);
                    [ia * v[0] + k * t[0], ia * v[1] + k * t[1], ia * v[2] + k * t[2]]
                }
            };

            // 3. External forces: gravity, Archimedes buoyancy, membrane lift/drag polar.
            if has_ext {
                for f in ext_force.iter_mut().take(n) {
                    *f = [0.0; 3];
                }
                if has_gravity {
                    for i in 0..n {
                        let r = self.radii[i];
                        let vol = cold_nodes[i].vol_m3;
                        let f_sub = sphere_submerged_fraction(pos[i][2], r, env.sea_level_m);
                        let f_b = buoyancy(env.water.rho, vol, f_sub, env.gravity_ms2)
                            + buoyancy(env.air.rho, vol, 1.0 - f_sub, env.gravity_ms2);
                        ext_force[i][2] += f_b - hot_nodes[i].mi * env.gravity_ms2;
                        last_buoy += f_b;
                    }
                }
                if HAS_WEBS {
                    for &(a, b, c, area, rho, normal) in &web_geom[..n_wg] {
                        let v_rel = [
                            (vel[a][0] + vel[b][0] + vel[c][0] - local_flow[a][0] - local_flow[b][0] - local_flow[c][0]) * (1.0 / 3.0),
                            (vel[a][1] + vel[b][1] + vel[c][1] - local_flow[a][1] - local_flow[b][1] - local_flow[c][1]) * (1.0 / 3.0),
                            (vel[a][2] + vel[b][2] + vel[c][2] - local_flow[a][2] - local_flow[b][2] - local_flow[c][2]) * (1.0 / 3.0),
                        ];
                        let speed2 = dot3(v_rel, v_rel);
                        if speed2 > 1e-18 {
                            let speed = libm::sqrt(speed2);
                            let inv_sp = 1.0 / speed;
                            let v_hat = [v_rel[0] * inv_sp, v_rel[1] * inv_sp, v_rel[2] * inv_sp];
                            let sin_a = dot3(v_hat, normal).clamp(-1.0, 1.0);
                            // Exact algebraic identity (`|normal - sin_a * v_hat| == cos_a`):
                            // `-c_d * v_hat - c_l * lift_dir == (1.8 * sin_a^2 - 0.08) * v_hat - 3.2 * sin_a * normal`.
                            let k_v = 1.8 * sin_a * sin_a - 0.08;
                            let k_n = -3.2 * sin_a;
                            let q_dyn = 0.5 * rho * speed2 * area;
                            let f_tot = [
                                q_dyn * (k_v * v_hat[0] + k_n * normal[0]),
                                q_dyn * (k_v * v_hat[1] + k_n * normal[1]),
                                q_dyn * (k_v * v_hat[2] + k_n * normal[2]),
                            ];
                            let f_mag_cap =
                                (hot_nodes[a].mi + hot_nodes[b].mi + hot_nodes[c].mi) * speed * (0.5 * inv_h);
                            let f_norm2 = dot3(f_tot, f_tot);
                            let scale = if f_norm2 > f_mag_cap * f_mag_cap && f_norm2 > 1e-24 {
                                f_mag_cap / libm::sqrt(f_norm2)
                            } else {
                                1.0
                            };
                            let s3 = scale * (1.0 / 3.0);
                            for idx in [a, b, c] {
                                ext_force[idx][0] += f_tot[0] * s3;
                                ext_force[idx][1] += f_tot[1] * s3;
                                ext_force[idx][2] += f_tot[2] * s3;
                            }
                        }
                    }
                }
            }

            // 4. Semi-implicit RFT viscous + quadratic form drag prediction.
            for i in 0..n {
                let rho = local_rho[i];
                let t = tangents[i];
                let flow = local_flow[i];
                let area_link = area_arr[i];
                let v_pre = if has_ext {
                    let dv_ext = apply_w(
                        i,
                        [ext_force[i][0] * h, ext_force[i][1] * h, ext_force[i][2] * h],
                    );
                    [vel[i][0] + dv_ext[0], vel[i][1] + dv_ext[1], vel[i][2] + dv_ext[2]]
                } else {
                    vel[i]
                };
                let rel = sub3(v_pre, flow);
                let v_par_s = dot3(rel, t);
                let v_par = [v_par_s * t[0], v_par_s * t[1], v_par_s * t[2]];
                let v_perp = sub3(rel, v_par);
                let sp_par = v_par_s.abs();
                let vp2 = dot3(v_perp, v_perp);
                let sp_perp = if vp2 > 0.0 { libm::sqrt(vp2) } else { 0.0 };
                let inv_dm = inv_dm_arr[i];
                let d_par = 1.0 + (c_par_arr[i] + 0.5 * rho * area_link * CD_PAR * sp_par) * inv_dm;
                let d_perp = 1.0 + (c_perp_arr[i] + 0.5 * rho * area_link * CD_PERP * sp_perp) * inv_dm;
                let inv_pp = 1.0 / (d_par * d_perp);
                let s_par = d_perp * inv_pp;
                let s_perp = d_par * inv_pp;
                pos[i][0] += h * (flow[0] + v_par[0] * s_par + v_perp[0] * s_perp);
                pos[i][1] += h * (flow[1] + v_par[1] * s_par + v_perp[1] * s_perp);
                pos[i][2] += h * (flow[2] + v_par[2] * s_par + v_perp[2] * s_perp);
            }

            // 5. Alternating Gauss-Seidel lengths + hinges + cached cross-struts.
            let plane_n = if use_planar_motor {
                Self::project_planar_body_momentum_neutral(
                    &mut pos[..n],
                    hot_nodes,
                    n,
                    inv_mt,
                    &body_rot,
                )
            } else {
                [0.0, 0.0, 1.0]
            };
            let reverse = sub % 2 == 1;
            if has_hub_edges {
                for a in &mut hub_acc[..n] {
                    *a = [0.0; 3];
                }
            }
            for k in 1..n {
                let i = if reverse { n - k } else { k };
                let p = hot_nodes[i].parent;
                if p == 255 {
                    continue;
                }
                let pi = usize::from(p);
                let dx = sub3(pos[i], pos[pi]);
                let l2 = dot3(dx, dx);
                if !(l2 >= 1e-30) {
                    continue;
                }
                let l = libm::sqrt(l2);
                let wi_dx = apply_w(i, dx);
                let wp_dx = apply_w(pi, dx);
                let denom_dx = dot3(dx, wi_dx) + dot3(dx, wp_dx) + len_comp * l2;
                if !(denom_dx > 1e-24 * l2) {
                    continue;
                }
                let lambda = l * (l - target_len[i]) / denom_dx;
                let ejw = hot_nodes[i].edge_jacobi_w;
                if has_hub_edges && ejw < 0.999 {
                    let s = ejw * lambda;
                    hub_acc[i][0] -= s * wi_dx[0];
                    hub_acc[i][1] -= s * wi_dx[1];
                    hub_acc[i][2] -= s * wi_dx[2];
                    hub_acc[pi][0] += s * wp_dx[0];
                    hub_acc[pi][1] += s * wp_dx[1];
                    hub_acc[pi][2] += s * wp_dx[2];
                } else {
                    pos[i][0] -= lambda * wi_dx[0];
                    pos[i][1] -= lambda * wi_dx[1];
                    pos[i][2] -= lambda * wi_dx[2];
                    pos[pi][0] += lambda * wp_dx[0];
                    pos[pi][1] += lambda * wp_dx[1];
                    pos[pi][2] += lambda * wp_dx[2];
                }
            }
            if has_hub_edges {
                for i in 0..n {
                    pos[i][0] += hub_acc[i][0];
                    pos[i][1] += hub_acc[i][1];
                    pos[i][2] += hub_acc[i][2];
                }
            }
            if has_jacobi_hinges {
                for a in &mut ring_acc[..n] {
                    *a = [0.0; 3];
                }
            }
            for k in 0..n_h {
                let hg = hot_hinges[if reverse { n_h - 1 - k } else { k }];
                let (a, b, c) = (usize::from(hg.a), usize::from(hg.b), usize::from(hg.c));
                let n_arg = if use_planar_motor && !hg.unsigned_3d {
                    if dot3(hg.n_active, plane_n) < 0.0 {
                        [-plane_n[0], -plane_n[1], -plane_n[2]]
                    } else {
                        plane_n
                    }
                } else {
                    hg.n_active
                };
                let Some((err, [g_a, g_b, g_c])) = hinge_gradients_mode_rot(
                    pos[a],
                    pos[b],
                    pos[c],
                    n_arg,
                    if hg.unsigned_3d { Some(&body_rot) } else { None },
                    hg.target,
                    hg.unsigned_3d,
                ) else {
                    continue;
                };
                let wa = apply_w(a, g_a);
                let wb = apply_w(b, g_b);
                let wc = apply_w(c, g_c);
                let comp = if hg.is_root_ring { 4.0 * hinge_comp } else { hinge_comp };
                let denom = dot3(g_a, wa) + dot3(g_b, wb) + dot3(g_c, wc) + comp;
                if denom <= 1e-24 || !denom.is_finite() {
                    continue;
                }
                let lambda = capped_hinge_step(err, denom, wa, wb, wc);
                if has_jacobi_hinges && hg.jacobi_w < 0.999 {
                    let s = hg.jacobi_w * lambda;
                    ring_acc[a][0] += s * wa[0];
                    ring_acc[a][1] += s * wa[1];
                    ring_acc[a][2] += s * wa[2];
                    ring_acc[b][0] += s * wb[0];
                    ring_acc[b][1] += s * wb[1];
                    ring_acc[b][2] += s * wb[2];
                    ring_acc[c][0] += s * wc[0];
                    ring_acc[c][1] += s * wc[1];
                    ring_acc[c][2] += s * wc[2];
                } else {
                    pos[a][0] += lambda * wa[0];
                    pos[a][1] += lambda * wa[1];
                    pos[a][2] += lambda * wa[2];
                    pos[b][0] += lambda * wb[0];
                    pos[b][1] += lambda * wb[1];
                    pos[b][2] += lambda * wb[2];
                    pos[c][0] += lambda * wc[0];
                    pos[c][1] += lambda * wc[1];
                    pos[c][2] += lambda * wc[2];
                }
            }
            if has_jacobi_hinges {
                for i in 0..n {
                    pos[i][0] += ring_acc[i][0];
                    pos[i][1] += ring_acc[i][1];
                    pos[i][2] += ring_acc[i][2];
                }
            }
            for (s_idx, cs) in cross_struts.iter().enumerate() {
                let (ui, vi) = (usize::from(cs.u), usize::from(cs.v));
                let (target_l, c_strut) = if s_idx < n_cached_struts {
                    strut_targets[s_idx]
                } else {
                    resolve_strut_target(
                        cs,
                        &target_len,
                        hot_hinges,
                        hinge_meta,
                        strut_comp,
                        any_hydro,
                    )
                };
                let dx = sub3(pos[vi], pos[ui]);
                let l2 = dot3(dx, dx);
                if !(l2 >= 1e-30) {
                    continue;
                }
                let l = libm::sqrt(l2);
                let wv_dx = apply_w(vi, dx);
                let wu_dx = apply_w(ui, dx);
                let denom_dx = dot3(dx, wv_dx) + dot3(dx, wu_dx) + c_strut * l2;
                if !(denom_dx > 1e-24 * l2) {
                    continue;
                }
                let lambda = l * (l - target_l) / denom_dx;
                pos[vi][0] -= lambda * wv_dx[0];
                pos[vi][1] -= lambda * wv_dx[1];
                pos[vi][2] -= lambda * wv_dx[2];
                pos[ui][0] += lambda * wu_dx[0];
                pos[ui][1] += lambda * wu_dx[1];
                pos[ui][2] += lambda * wu_dx[2];
            }

            // 6. Ground contact projection + Coulomb friction `mu`.
            if !deep_water && (env.ground_z_m > -1.0e3 || has_gravity) {
                for i in 0..n {
                    let z_floor = env.ground_z_m + self.radii[i];
                    if pos[i][2] < z_floor {
                        let pen = z_floor - pos[i][2];
                        pos[i][2] = z_floor;
                        let normal_force = hot_nodes[i].mi * (pen * inv_h2 + env.gravity_ms2.max(0.0));
                        last_normal += normal_force;
                        if env.ground_mu > 0.0 && normal_force > 0.0 {
                            let dx = pos[i][0] - old_pos[i][0];
                            let dy = pos[i][1] - old_pos[i][1];
                            let slip = libm::sqrt(dx * dx + dy * dy);
                            let max_corr = env.ground_mu * (pen + env.gravity_ms2 * h * h);
                            if slip > 1e-15 {
                                let corr = slip.min(max_corr) / slip;
                                pos[i][0] -= dx * corr;
                                pos[i][1] -= dy * corr;
                            }
                        }
                    }
                }
            }

            // 7. Derive velocities in 1 pass; fast COM-relative guard with post-recovery bed clamp.
            let mut fast_trip = false;
            for i in 0..n {
                let dx = pos[i][0] - old_pos[i][0];
                let dy = pos[i][1] - old_pos[i][1];
                let dz = pos[i][2] - old_pos[i][2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if !(d2 <= 0.00015625) {
                    fast_trip = true;
                }
                vel[i] = [dx * inv_h, dy * inv_h, dz * inv_h];
            }
            if fast_trip
                && maybe_clamp_substep_rel_cold(
                    &mut self.substep_guard_entries,
                    &mut self.substep_clamp_count,
                    &mut self.substep_nonfinite_recoveries,
                    &mut pos[..n],
                    &old_pos[..n],
                    &mut vel[..n],
                    hot_nodes,
                    inv_mt,
                    inv_h,
                )
                && !deep_water
                && (env.ground_z_m > -1.0e3 || has_gravity)
            {
                for i in 0..n {
                    let z_floor = env.ground_z_m + self.radii[i];
                    if pos[i][2] < z_floor {
                        pos[i][2] = z_floor;
                        vel[i][2] = (z_floor - old_pos[i][2]) * inv_h;
                    }
                }
            }
        }

        // Update hydrostatic constant-volume radii once per tick from the final deformed link lengths.
        if any_hydro {
            for i in 1..n {
                let hn = &hot_nodes[i];
                let cn = &cold_nodes[i];
                if hn.is_hydro && hn.parent != 255 && cn.rest_len > 1e-9 {
                    let pi = usize::from(hn.parent);
                    let dx = sub3(pos[i], pos[pi]);
                    let live_l = libm::sqrt(dot3(dx, dx)).max(0.35 * cn.rest_len);
                    let r0 = cn.r0;
                    self.radii[i] =
                        (r0 * libm::sqrt(cn.rest_len / live_l)).clamp(0.5 * r0, 1.8 * r0);
                }
            }
        }
        self.pos[..n].copy_from_slice(&pos[..n]);
        self.velocity[..n].copy_from_slice(&vel[..n]);
        self.last_contact_normal_n = last_normal;
        self.last_buoyancy_n = last_buoy;
    }

    #[cold]
    #[inline(never)]
    fn build_legged_cache(g: &Graph, n: usize, rest_fwd: f64, pitched: bool) -> LeggedCache {
        let mut rest_pos = Vec::with_capacity(n);
        for i in 0..n {
            rest_pos.push(swim_frame_vec(g.nodes[i].rest, pitched));
        }
        let mut has_child = [false; MAX_NODES];
        for node in g.nodes.iter().take(n) {
            if let Some(p) = node.parent {
                let pi = usize::from(p);
                if pi < n {
                    has_child[pi] = true;
                }
            }
        }
        let mut trunk_nodes = [0usize; MAX_NODES];
        let mut n_trunk = 0usize;
        for i in 0..n {
            if g.nodes[i].morphogen[1].abs() < 0.15 {
                trunk_nodes[n_trunk] = i;
                n_trunk += 1;
            }
        }
        let (cf0, sf0) = (libm::cos(rest_fwd), libm::sin(rest_fwd));
        trunk_nodes[..n_trunk].sort_by(|&a, &b| {
            let ra = rest_pos[a];
            let rb = rest_pos[b];
            (ra[0] * cf0 + ra[1] * sf0).total_cmp(&(rb[0] * cf0 + rb[1] * sf0))
        });
        let ft = if n_trunk > 0 { trunk_nodes[0] } else { 0 };
        let lt = if n_trunk > 0 { trunk_nodes[n_trunk - 1] } else { 0 };
        let mut e_fwd = if ft != lt {
            norm3_or(sub3(rest_pos[lt], rest_pos[ft]), [cf0, sf0, 0.0])
        } else {
            [cf0, sf0, 0.0]
        };
        if dot3(e_fwd, [cf0, sf0, 0.0]) < 0.0 {
            e_fwd = scale3(e_fwd, -1.0);
        }

        // Collect non-conflicting terminal limbs rooted at trunk nodes (`|m_DV| < 0.15`).
        struct RawChain {
            path: Vec<u8>,
            grp_b: bool,
            hip: usize,
            foot: usize,
        }
        let mut raw_chains: Vec<RawChain> = Vec::new();
        let mut claimed = [false; MAX_NODES];
        let mut has_shared_branch = false;
        for i in 1..n {
            if !has_child[i] && g.nodes[i].morphogen[1].abs() >= 0.25 {
                let mut rev_path = Vec::new();
                rev_path.push(i as u8);
                let mut cur = i;
                let mut steps = 0usize;
                while let Some(p) = g.nodes[cur].parent {
                    let pi = usize::from(p);
                    if pi >= n || steps >= n {
                        break;
                    }
                    steps += 1;
                    rev_path.push(p);
                    if g.nodes[pi].morphogen[1].abs() < 0.15 {
                        rev_path.reverse();
                        for &mid in rev_path.iter().take(rev_path.len() - 1).skip(1) {
                            let mi = usize::from(mid);
                            if claimed[mi] {
                                has_shared_branch = true;
                            }
                            claimed[mi] = true;
                        }
                        let trunk_ord = trunk_nodes[..n_trunk]
                            .iter()
                            .position(|&t| t == pi)
                            .unwrap_or(0);
                        let grp_b = !((g.nodes[i].morphogen[1] > 0.0) ^ (trunk_ord % 2 == 1));
                        raw_chains.push(RawChain {
                            path: rev_path,
                            grp_b,
                            hip: pi,
                            foot: i,
                        });
                        break;
                    }
                    cur = pi;
                }
            }
        }

        // Derive anatomical dorsal and lateral frame purely from developmental rest geometry.
        let mut up_acc = [0.0f64; 3];
        let mut lat_acc = [0.0f64; 3];
        for ch in &raw_chains {
            let d = sub3(rest_pos[ch.hip], rest_pos[ch.foot]);
            up_acc = add3(up_acc, d);
            let sgn = if g.nodes[ch.foot].morphogen[1] > 0.0 {
                1.0
            } else {
                -1.0
            };
            lat_acc = add3(lat_acc, scale3(sub3(rest_pos[ch.foot], rest_pos[ch.hip]), sgn));
        }
        up_acc = sub3(up_acc, scale3(e_fwd, dot3(up_acc, e_fwd)));
        let lat_proj = sub3(lat_acc, scale3(e_fwd, dot3(lat_acc, e_fwd)));
        if dot3(lat_proj, lat_proj) > 1e-12 {
            let e_lat_tmp = norm3_or(lat_proj, [0.0, 1.0, 0.0]);
            up_acc = sub3(up_acc, scale3(e_lat_tmp, dot3(up_acc, e_lat_tmp)));
        }
        let fb_up = if dot3(up_acc, up_acc) > 1e-12 {
            up_acc
        } else {
            let z_proj = sub3([0.0, 0.0, 1.0], scale3(e_fwd, e_fwd[2]));
            if dot3(z_proj, z_proj) > 1e-12 {
                z_proj
            } else {
                [0.0, 1.0, 0.0]
            }
        };
        let e_up0 = norm3_or(fb_up, [0.0, 0.0, 1.0]);
        let e_lat = norm3_or(cross3(e_up0, e_fwd), [0.0, 1.0, 0.0]);
        let e_up = norm3_or(cross3(e_fwd, e_lat), [0.0, 0.0, 1.0]);

        let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in &rest_pos {
            let u = dot3(*p, e_fwd);
            min_u = min_u.min(u);
            max_u = max_u.max(u);
        }
        let body_len = if min_u.is_finite() && max_u.is_finite() {
            (max_u - min_u).max(0.02)
        } else {
            0.02
        };

        let mut h_sole = f64::NEG_INFINITY;
        for ch in &raw_chains {
            let s_h = dot3(rest_pos[ch.foot], e_up) - g.nodes[ch.foot].radius_m;
            if s_h > h_sole {
                h_sole = s_h;
            }
        }
        if !h_sole.is_finite() {
            h_sole = 0.0;
        }
        let mut drops: Vec<f64> = raw_chains
            .iter()
            .map(|ch| (dot3(rest_pos[ch.hip], e_up) - h_sole).max(0.002))
            .collect();
        drops.sort_by(f64::total_cmp);
        let d_leg = if drops.is_empty() {
            0.02
        } else {
            drops[drops.len() / 2]
        };

        let n_legs = raw_chains.len();
        let duty = if n_legs >= 6 {
            0.62
        } else if n_legs >= 3 {
            1.0 - 1.0 / (2.0 * (n_legs as f64))
        } else {
            0.62
        };

        let mut chains: Vec<LegChainMeta> = Vec::with_capacity(n_legs);
        let mut moved_mask = [false; MAX_NODES];
        for (idx, ch) in raw_chains.into_iter().enumerate() {
            let phi_raw = if n_legs >= 6 {
                if ch.grp_b {
                    duty * 0.5 + 0.25
                } else {
                    duty * 0.5 - 0.25
                }
            } else {
                duty * 0.5 + (idx as f64) / (n_legs.max(1) as f64)
            };
            let phi = phi_raw - libm::floor(phi_raw);
            let (f_phi0, _) = quintic_stride(phi, duty);
            let k_pos = ch.path.len() / 2;
            let h_idx = usize::from(ch.path[0]);
            let k_idx = usize::from(ch.path[k_pos]);
            let f_idx = usize::from(ch.path[ch.path.len() - 1]);
            let rh = rest_pos[h_idx];
            let rk = rest_pos[k_idx];
            let rf_p = rest_pos[f_idx];
            let d0 = sub3(rf_p, rh);
            let r0 = libm::sqrt(dot3(d0, d0));
            let l1 = if ch.path.len() >= 3 {
                let d1 = sub3(rk, rh);
                libm::sqrt(dot3(d1, d1))
            } else {
                r0
            };
            let l2 = if ch.path.len() >= 3 {
                let d2 = sub3(rf_p, rk);
                libm::sqrt(dot3(d2, d2))
            } else {
                0.0
            };
            if r0 < 1e-7 || l1 < 1e-7 || (ch.path.len() >= 3 && l2 < 1e-7) {
                continue;
            }
            let e0 = scale3(d0, 1.0 / r0);
            let b0 = if ch.path.len() >= 3 {
                let k_vec = sub3(rk, rh);
                let proj = sub3(k_vec, scale3(e0, dot3(k_vec, e0)));
                if dot3(proj, proj) > 1e-14 {
                    norm3_or(proj, e_up)
                } else {
                    let sgn = if g.nodes[f_idx].morphogen[1] > 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let fb = add3(scale3(e_lat, sgn), scale3(e_up, 0.5));
                    let perp = sub3(fb, scale3(e0, dot3(fb, e0)));
                    norm3_or(perp, e_up)
                }
            } else {
                e_up
            };
            let c1_dir0 = if ch.path.len() >= 3 {
                norm3_or(sub3(rk, rh), e0)
            } else {
                e0
            };
            let c2_dir0 = if ch.path.len() >= 3 {
                norm3_or(sub3(rf_p, rk), e0)
            } else {
                e0
            };
            let mut c1_offs = Vec::new();
            for &nid in ch.path.iter().take(k_pos).skip(1) {
                c1_offs.push(sub3(rest_pos[usize::from(nid)], rh));
            }
            let mut c2_offs = Vec::new();
            for &nid in ch.path.iter().take(ch.path.len() - 1).skip(k_pos + 1) {
                c2_offs.push(sub3(rest_pos[usize::from(nid)], rk));
            }
            for &nid in ch.path.iter().skip(1) {
                moved_mask[usize::from(nid)] = true;
            }
            chains.push(LegChainMeta {
                path: ch.path,
                k_pos,
                phi,
                f_phi0,
                u0: dot3(rf_p, e_fwd),
                v0: dot3(rf_p, e_lat),
                foot_r: g.nodes[f_idx].radius_m,
                l1,
                l2,
                e0,
                b0,
                c1_dir0,
                c2_dir0,
                c1_offs,
                c2_offs,
            });
        }

        // Choose well-conditioned anchor triangle (a_anc, b_anc, c_anc).
        let (a_anc, b_anc) = (ft, lt);
        let ab = sub3(rest_pos[b_anc], rest_pos[a_anc]);
        let mut best_c = if n > 2 {
            (0..n).find(|&i| i != a_anc && i != b_anc).unwrap_or(0)
        } else {
            0
        };
        let mut best_area = -1.0f64;
        if ft != lt && n >= 3 {
            let mut is_foot = [false; MAX_NODES];
            for ch in &chains {
                is_foot[usize::from(*ch.path.last().unwrap())] = true;
            }
            for &t_idx in &trunk_nodes[..n_trunk] {
                if t_idx == a_anc || t_idx == b_anc {
                    continue;
                }
                let cx = cross3(ab, sub3(rest_pos[t_idx], rest_pos[a_anc]));
                let area = libm::sqrt(dot3(cx, cx));
                if area > best_area {
                    best_area = area;
                    best_c = t_idx;
                }
            }
            if best_area <= 0.05 * body_len * body_len {
                for cand in 0..n {
                    if cand == a_anc || cand == b_anc || is_foot[cand] {
                        continue;
                    }
                    let cx = cross3(ab, sub3(rest_pos[cand], rest_pos[a_anc]));
                    let area = libm::sqrt(dot3(cx, cx));
                    if area > best_area {
                        best_area = area;
                        best_c = cand;
                    }
                }
            }
            if best_area <= 1e-10 {
                for cand in 0..n {
                    if cand == a_anc || cand == b_anc {
                        continue;
                    }
                    let cx = cross3(ab, sub3(rest_pos[cand], rest_pos[a_anc]));
                    let area = libm::sqrt(dot3(cx, cx));
                    if area > best_area {
                        best_area = area;
                        best_c = cand;
                    }
                }
            }
        }
        let l_anc = if ft != lt {
            let ab_len = libm::sqrt(dot3(ab, ab));
            ab_len.max(1e-4)
        } else {
            1e-4
        };
        let active_gait = chains.len() >= 3 && !has_shared_branch && ft != lt && best_area > 1e-10;
        let mut non_anc = Vec::with_capacity(n);
        let mut non_anc_moved = Vec::with_capacity(n);
        if active_gait {
            for i in 0..n {
                if i != a_anc && i != b_anc && i != best_c {
                    non_anc.push(i as u8);
                    non_anc_moved.push(moved_mask[i]);
                }
            }
        }
        LeggedCache {
            active_gait,
            duty,
            body_len,
            h_sole,
            d_leg,
            e_fwd,
            e_lat,
            e_up,
            a_anc: a_anc as u8,
            b_anc: b_anc as u8,
            c_anc: best_c as u8,
            l_anc,
            c_anc_moved: moved_mask[best_c],
            rest_pos,
            chains,
            non_anc,
            non_anc_moved,
            cached_mass_bits: Vec::new(),
            inv_m: Vec::new(),
            m_eff: Vec::new(),
            im_ih: Vec::new(),
            mh: Vec::new(),
            sref_edge: Vec::new(),
            edge_inv_den: Vec::new(),
            sref_anc: [0.0; 3],
            anc_inv_den: [0.0; 3],
            sref_node: Vec::new(),
        }
    }

    #[cold]
    #[inline(never)]
    fn refresh_legged_mass_cache(
        lc: &mut LeggedCache,
        hot_nodes: &[HotNode],
        mass: &[f64],
        n: usize,
    ) {
        const SUB_N: usize = 4;
        let h = DT / (SUB_N as f64);
        let inv_h = 1.0 / h;
        lc.cached_mass_bits.clear();
        lc.cached_mass_bits.reserve(n);
        lc.inv_m.clear();
        lc.inv_m.reserve(n);
        lc.m_eff.clear();
        lc.m_eff.reserve(n);
        lc.im_ih.clear();
        lc.im_ih.reserve(n);
        lc.mh.clear();
        lc.mh.reserve(n);
        for &m in mass.iter().take(n) {
            let im = 1.0 / m.max(1e-15);
            let mi = 1.0 / im;
            lc.cached_mass_bits.push(m.to_bits());
            lc.inv_m.push(im);
            lc.m_eff.push(mi);
            lc.im_ih.push(im * inv_h);
            lc.mh.push(mi * h);
        }
        lc.sref_edge.clear();
        lc.sref_edge.resize(n, 0.0);
        lc.edge_inv_den.clear();
        lc.edge_inv_den.resize(n, 0.0);
        for i in 1..n {
            let p = hot_nodes[i].parent;
            if p != 255 {
                let pi = usize::from(p);
                let sref = 0.002 * (lc.inv_m[i] + lc.inv_m[pi]);
                lc.sref_edge[i] = sref;
                lc.edge_inv_den[i] = 1.0 / (lc.inv_m[i] + lc.inv_m[pi] + sref);
            }
        }
        if !lc.active_gait {
            lc.sref_anc = [0.0; 3];
            lc.anc_inv_den = [0.0; 3];
            lc.sref_node.clear();
            return;
        }
        let a = usize::from(lc.a_anc);
        let b = usize::from(lc.b_anc);
        let c = usize::from(lc.c_anc);
        let eps_c = if lc.c_anc_moved { 0.01 } else { 0.002 };
        lc.sref_anc = [
            0.002 * (lc.inv_m[a] + lc.inv_m[b]),
            eps_c * (lc.inv_m[a] + lc.inv_m[c]),
            eps_c * (lc.inv_m[b] + lc.inv_m[c]),
        ];
        lc.anc_inv_den = [
            1.0 / (lc.inv_m[a] + lc.inv_m[b] + lc.sref_anc[0]),
            1.0 / (lc.inv_m[a] + lc.inv_m[c] + lc.sref_anc[1]),
            1.0 / (lc.inv_m[b] + lc.inv_m[c] + lc.sref_anc[2]),
        ];
        let inv_l = 1.0 / lc.l_anc;
        let inv_l2 = inv_l * inv_l;
        let ra = lc.rest_pos[a];
        let rb = lc.rest_pos[b];
        let rc = lc.rest_pos[c];
        let u0 = sub3(rb, ra);
        let v0 = sub3(rc, ra);
        let g1i = scale3(u0, inv_l);
        let g2i = scale3(v0, inv_l);
        let g3i = scale3(cross3(u0, v0), inv_l2);
        lc.sref_node.clear();
        lc.sref_node.reserve(lc.non_anc.len());
        for (idx, &nid) in lc.non_anc.iter().enumerate() {
            let i = usize::from(nid);
            let d = sub3(lc.rest_pos[i], ra);
            let g1b = scale3(d, inv_l);
            let g1a = scale3(add3(g1i, g1b), -1.0);
            let s1 = lc.inv_m[i] * dot3(g1i, g1i)
                + lc.inv_m[b] * dot3(g1b, g1b)
                + lc.inv_m[a] * dot3(g1a, g1a);
            let g2c = g1b;
            let g2a = scale3(add3(g2i, g2c), -1.0);
            let s2 = lc.inv_m[i] * dot3(g2i, g2i)
                + lc.inv_m[c] * dot3(g2c, g2c)
                + lc.inv_m[a] * dot3(g2a, g2a);
            let g3b = scale3(cross3(v0, d), inv_l2);
            let g3c = scale3(cross3(d, u0), inv_l2);
            let g3a = scale3(add3(add3(g3i, g3b), g3c), -1.0);
            let s3 = lc.inv_m[i] * dot3(g3i, g3i)
                + lc.inv_m[b] * dot3(g3b, g3b)
                + lc.inv_m[c] * dot3(g3c, g3c)
                + lc.inv_m[a] * dot3(g3a, g3a);
            let eps = if lc.non_anc_moved[idx] || lc.c_anc_moved {
                0.01
            } else {
                0.002
            };
            lc.sref_node.push([eps * s1, eps * s2, eps * s3]);
        }
    }

    /// 3D articulated legged XPBD gait step: actuates symmetric limb swing/stance chords
    /// exclusively through equal-and-opposite internal XPBD impulses (`sum F_int == 0`),
    /// coupled with ground normal contact and Coulomb friction `mu`.
    /// Dispatches tiny stack-resident `CAP = 6` / `CAP = 12` kernels with precomputed constraint
    /// reciprocals and fused COM/bounds/heading outputs.
    pub fn step_legged_3d(
        &mut self,
        g: &Graph,
        phase: f64,
        amplitude: f64,
        mu: f64,
        gravity: f64,
        ground_z_m: f64,
    ) {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n < 5 {
            return;
        }
        self.step_legged_3d_core(g, n, phase, amplitude, mu, gravity, ground_z_m);
    }

    /// Fused `step_legged_3d` returning `(com_delta, yaw_opt, fwd_offset, z_lo, z_hi)` in one pass.
    pub fn step_legged_3d_bounds(
        &mut self,
        g: &Graph,
        phase: f64,
        amplitude: f64,
        mu: f64,
        gravity: f64,
        ground_z_m: f64,
    ) -> ([f64; 3], Option<f64>, f64, f64, f64) {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n < 5 {
            let mut z_lo = f64::INFINITY;
            let mut z_hi = f64::NEG_INFINITY;
            let n_m = self.pos.len().min(self.radii.len());
            for k in 0..n_m {
                let rk = self.radii[k];
                let zk = self.pos[k][2];
                z_lo = z_lo.min(zk - rk);
                z_hi = z_hi.max(zk + rk);
            }
            return ([0.0; 3], self.planar_yaw(g), self.cached_rest_forward_angle(g), z_lo, z_hi);
        }
        let n_m = self.pos.len().min(self.mass.len());
        let mut m_tot = 0.0f64;
        let (mut bx, mut by, mut bz) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n_m {
            let mi = self.mass[i];
            m_tot += mi;
            let pi = self.pos[i];
            bx += mi * pi[0];
            by += mi * pi[1];
            bz += mi * pi[2];
        }
        let inv_mt = if m_tot > 1e-18 { 1.0 / m_tot } else { 0.0 };
        bx *= inv_mt;
        by *= inv_mt;
        bz *= inv_mt;

        self.step_legged_3d_core(g, n, phase, amplitude, mu, gravity, ground_z_m);

        let (mut ax, mut ay, mut az) = (0.0f64, 0.0f64, 0.0f64);
        let mut z_lo = f64::INFINITY;
        let mut z_hi = f64::NEG_INFINITY;
        let n_rad = n_m.min(self.radii.len());
        for i in 0..n_rad {
            let mi = self.mass[i];
            let pi = self.pos[i];
            let rk = self.radii[i];
            ax += mi * pi[0];
            ay += mi * pi[1];
            az += mi * pi[2];
            z_lo = z_lo.min(pi[2] - rk);
            z_hi = z_hi.max(pi[2] + rk);
        }
        for i in n_rad..n_m {
            let mi = self.mass[i];
            let pi = self.pos[i];
            ax += mi * pi[0];
            ay += mi * pi[1];
            az += mi * pi[2];
        }
        let delta = [ax * inv_mt - bx, ay * inv_mt - by, az * inv_mt - bz];
        let cached_h = self
            .cache
            .as_deref()
            .and_then(|c| c.legged.as_deref())
            .and_then(|lc| Self::legged_world_heading_cached(&self.pos, n, lc));
        let (yaw_opt, fwd) = if let Some(h) = cached_h {
            (Some(h), 0.0)
        } else {
            (self.planar_yaw(g), self.cached_rest_forward_angle(g))
        };
        (delta, yaw_opt, fwd, z_lo, z_hi)
    }

    fn step_legged_3d_core(
        &mut self,
        g: &Graph,
        n: usize,
        phase: f64,
        amplitude: f64,
        mu: f64,
        gravity: f64,
        ground_z_m: f64,
    ) {
        let pitched = self.swim_pitched;
        self.ensure_cache(g, n);
        {
            let mass = &self.mass[..n];
            let cache = self.cache.as_deref_mut().unwrap();
            if cache.legged.is_none() {
                cache.legged = Some(Box::new(Self::build_legged_cache(g, n, cache.rest_fwd, pitched)));
            }
            let (hot_inline, hot_overflow, cache_n, legged) = (
                &cache.hot_nodes_inline,
                &cache.hot_nodes_overflow,
                cache.n,
                cache.legged.as_deref_mut().unwrap(),
            );
            let hot_nodes = if cache_n <= INLINE_NODES {
                &hot_inline[..cache_n]
            } else {
                &hot_overflow[..]
            };
            let mass_stale = legged.cached_mass_bits.len() != n
                || legged
                    .cached_mass_bits
                    .iter()
                    .zip(mass)
                    .any(|(&b, &m)| b != m.to_bits());
            if mass_stale {
                Self::refresh_legged_mass_cache(legged, hot_nodes, mass, n);
            }
        }
        if n <= 6 {
            self.step_legged_3d_impl::<6>(n, phase, amplitude, mu, gravity, ground_z_m);
        } else if n <= 12 {
            self.step_legged_3d_impl::<12>(n, phase, amplitude, mu, gravity, ground_z_m);
        } else {
            self.step_legged_3d_large(n, phase, amplitude, mu, gravity, ground_z_m);
        }
        self.cached_rot = None;
        if let Some(c) = self.cache.as_deref_mut() {
            c.yaw_valid = false;
            c.last_yaw = None;
            c.last_cy = 1.0;
            c.last_sy = 0.0;
            c.last_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
    }

    #[cold]
    #[inline(never)]
    fn step_legged_3d_large(
        &mut self,
        n: usize,
        phase: f64,
        amplitude: f64,
        mu: f64,
        gravity: f64,
        ground_z_m: f64,
    ) {
        self.step_legged_3d_impl::<MAX_NODES>(n, phase, amplitude, mu, gravity, ground_z_m);
    }

    #[inline(never)]
    fn step_legged_3d_impl<const CAP: usize>(
        &mut self,
        n: usize,
        phase: f64,
        amplitude: f64,
        mu: f64,
        gravity: f64,
        ground_z_m: f64,
    ) {
        let Self {
            pos: pos_vec,
            velocity: vel_vec,
            lengths: len_vec,
            radii: rad_vec,
            cache,
            last_contact_normal_n,
            ..
        } = self;
        assert!(
            n <= CAP
                && pos_vec.len() >= n
                && vel_vec.len() >= n
                && len_vec.len() >= n
                && rad_vec.len() >= n
        );
        let pos = &mut pos_vec[..n];
        let vel = &mut vel_vec[..n];
        let lengths = &len_vec[..n];
        let radii = &rad_vec[..n];

        let c_ref = cache.as_deref().unwrap();
        let hot_nodes = c_ref.hot_nodes_slice();
        let lc = c_ref.legged.as_deref().unwrap();
        let inv_m = &lc.inv_m;

        const SUB_N: usize = 4;
        let h = DT / (SUB_N as f64);
        let inv_h = 1.0 / h;
        let grav_h = gravity * h;

        let mut parents = [255u8; CAP];
        let mut p_arr = [[0.0f64; 3]; CAP];
        let mut v_arr = [[0.0f64; 3]; CAP];
        let mut len_arr = [0.0f64; CAP];
        let mut floor_z = [0.0f64; CAP];
        let mut im_arr = [0.0f64; CAP];
        let mut m_arr = [0.0f64; CAP];
        let mut im_ih_arr = [0.0f64; CAP];
        let mut mh_arr = [0.0f64; CAP];
        let mut sref_e = [0.0f64; CAP];
        let mut e_inv_den = [0.0f64; CAP];

        for i in 0..n {
            parents[i] = hot_nodes[i].parent;
            p_arr[i] = pos[i];
            v_arr[i] = vel[i];
            len_arr[i] = lengths[i];
            floor_z[i] = ground_z_m + radii[i];
            im_arr[i] = inv_m[i];
            m_arr[i] = lc.m_eff[i];
            im_ih_arr[i] = lc.im_ih[i];
            mh_arr[i] = lc.mh[i];
            sref_e[i] = lc.sref_edge[i];
            e_inv_den[i] = lc.edge_inv_den[i];
        }

        let active_gait = lc.active_gait && lc.non_anc.len() <= CAP;
        let a_anc = usize::from(lc.a_anc);
        let b_anc = usize::from(lc.b_anc);
        let c_anc = usize::from(lc.c_anc);
        let inv_l = 1.0 / lc.l_anc;
        let inv_l2 = inv_l * inv_l;
        let anc_pairs = [(a_anc, b_anc), (a_anc, c_anc), (b_anc, c_anc)];

        let mut q_anc_len = [0.0f64; 3];
        let mut q_node_tgt = [[0.0f64; 3]; CAP];
        let mut m_non_anc = 0usize;
        let mut non_anc_idx = [0usize; CAP];
        let mut sref_a = [0.0f64; 3];
        let mut a_inv_den = [0.0f64; 3];
        let mut sref_n = [[0.0f64; 3]; CAP];

        if active_gait {
            let mut q = [[0.0f64; 3]; CAP];
            for i in 0..n {
                q[i] = lc.rest_pos[i];
            }
            let a_cl = amplitude.clamp(0.0, 1.0);
            let amp_u = 0.08 * a_cl * lc.body_len;
            let amp_w = 0.20 * a_cl * lc.d_leg;
            for ch in &lc.chains {
                let x = phase / std::f64::consts::TAU + ch.phi;
                let s = x - libm::floor(x);
                let (fs, t) = quintic_stride(s, lc.duty);
                let u_t = ch.u0 + amp_u * (fs - ch.f_phi0);
                let v_t = ch.v0;
                let om_t = 1.0 - t;
                let lift_shape = 64.0 * t * t * t * om_t * om_t * om_t;
                let w_t = lc.h_sole + ch.foot_r + amp_w * lift_shape;
                let mut qf = add3(
                    add3(scale3(lc.e_fwd, u_t), scale3(lc.e_lat, v_t)),
                    scale3(lc.e_up, w_t),
                );
                let h_idx = usize::from(ch.path[0]);
                let f_idx = usize::from(*ch.path.last().unwrap());
                let qh = q[h_idx];
                let mut d = sub3(qf, qh);
                let mut r = libm::sqrt(dot3(d, d));
                if ch.path.len() >= 3 {
                    let (l1, l2) = (ch.l1, ch.l2);
                    let r_min = (l1 - l2).abs() + 0.02 * (l1 + l2);
                    let r_max = (l1 + l2) * 0.995;
                    if r <= 1e-12 {
                        qf = add3(qh, scale3(ch.e0, r_min));
                        d = sub3(qf, qh);
                        r = r_min;
                    } else if r > r_max {
                        qf = add3(qh, scale3(d, r_max / r));
                        d = sub3(qf, qh);
                        r = r_max;
                    } else if r < r_min {
                        qf = add3(qh, scale3(d, r_min / r));
                        d = sub3(qf, qh);
                        r = r_min;
                    }
                    let e = scale3(d, 1.0 / r);
                    let xi = (l1 * l1 - l2 * l2 + r * r) / (2.0 * r);
                    let eta = libm::sqrt((l1 * l1 - xi * xi).max(0.0));
                    let b_rot_raw = rotate_vec_to_vec(ch.e0, e, ch.b0);
                    let b_rot = norm3_or(sub3(b_rot_raw, scale3(e, dot3(b_rot_raw, e))), lc.e_up);
                    let qk = add3(add3(qh, scale3(e, xi)), scale3(b_rot, eta));
                    let k_idx = usize::from(ch.path[ch.k_pos]);
                    q[k_idx] = qk;
                    q[f_idx] = qf;
                    let c1_new = norm3_or(sub3(qk, qh), ch.c1_dir0);
                    for (off_i, &nid) in ch.path.iter().take(ch.k_pos).skip(1).enumerate() {
                        q[usize::from(nid)] =
                            add3(qh, rotate_vec_to_vec(ch.c1_dir0, c1_new, ch.c1_offs[off_i]));
                    }
                    let c2_new = norm3_or(sub3(qf, qk), ch.c2_dir0);
                    for (off_i, &nid) in ch
                        .path
                        .iter()
                        .take(ch.path.len() - 1)
                        .skip(ch.k_pos + 1)
                        .enumerate()
                    {
                        q[usize::from(nid)] =
                            add3(qk, rotate_vec_to_vec(ch.c2_dir0, c2_new, ch.c2_offs[off_i]));
                    }
                } else {
                    if r > 1e-12 {
                        qf = add3(qh, scale3(d, ch.l1 / r));
                    } else {
                        qf = add3(qh, scale3(ch.e0, ch.l1));
                    }
                    q[f_idx] = qf;
                }
            }
            let (qa, qb, qc) = (q[a_anc], q[b_anc], q[c_anc]);
            let qu = sub3(qb, qa);
            let qv = sub3(qc, qa);
            let quxv = cross3(qu, qv);
            q_anc_len = [
                libm::sqrt(dot3(qu, qu)),
                libm::sqrt(dot3(qv, qv)),
                libm::sqrt(dot3(sub3(qc, qb), sub3(qc, qb))),
            ];
            m_non_anc = lc.non_anc.len();
            for k in 0..3 {
                sref_a[k] = lc.sref_anc[k];
                a_inv_den[k] = lc.anc_inv_den[k];
            }
            for idx in 0..m_non_anc {
                let nid = usize::from(lc.non_anc[idx]);
                non_anc_idx[idx] = nid;
                sref_n[idx] = lc.sref_node[idx];
                let qd = sub3(q[nid], qa);
                q_node_tgt[idx] = [
                    dot3(qd, qu) * inv_l,
                    dot3(qd, qv) * inv_l,
                    dot3(qd, quxv) * inv_l2,
                ];
            }
        }

        let mut e_dir = [[0.0f64; 3]; CAP];
        let mut e_c = [0.0f64; CAP];
        let mut a_dir = [[0.0f64; 3]; 3];
        let mut a_c = [0.0f64; 3];
        let mut n_d_l = [[0.0f64; 3]; CAP];
        let mut n_vxd = [[0.0f64; 3]; CAP];
        let mut n_dxu = [[0.0f64; 3]; CAP];
        let mut n_g1a = [[0.0f64; 3]; CAP];
        let mut n_g2a = [[0.0f64; 3]; CAP];
        let mut n_g3a = [[0.0f64; 3]; CAP];
        let mut n_c = [[0.0f64; 3]; CAP];
        let mut n_inv_den = [[0.0f64; 3]; CAP];
        let mut g0 = [0.0f64; CAP];

        let mut final_normal_sum = 0.0f64;
        for sub in 0..SUB_N {
            for i in 0..n {
                v_arr[i][2] -= grav_h;
                g0[i] = p_arr[i][2] - floor_z[i];
            }
            for i in 1..n {
                let p = parents[i];
                if p == 255 {
                    continue;
                }
                let pi = usize::from(p);
                let dx = sub3(p_arr[i], p_arr[pi]);
                let l = libm::sqrt(dot3(dx, dx));
                if l > 1e-15 {
                    e_dir[i] = scale3(dx, 1.0 / l);
                    e_c[i] = l - len_arr[i];
                } else {
                    e_dir[i] = [1.0, 0.0, 0.0];
                    e_c[i] = -len_arr[i];
                }
            }

            let mut g1i = [0.0f64; 3];
            let mut g2i = [0.0f64; 3];
            let mut g3i = [0.0f64; 3];
            if active_gait {
                for idx_a in 0..3 {
                    let (ia, ib) = anc_pairs[idx_a];
                    let dx = sub3(p_arr[ib], p_arr[ia]);
                    let l = libm::sqrt(dot3(dx, dx));
                    if l > 1e-15 {
                        a_dir[idx_a] = scale3(dx, 1.0 / l);
                        a_c[idx_a] = l - q_anc_len[idx_a];
                    } else {
                        a_dir[idx_a] = [1.0, 0.0, 0.0];
                        a_c[idx_a] = -q_anc_len[idx_a];
                    }
                }
                let (xa, xb, xc) = (p_arr[a_anc], p_arr[b_anc], p_arr[c_anc]);
                let u = sub3(xb, xa);
                let v = sub3(xc, xa);
                let uxv = cross3(u, v);
                g1i = scale3(u, inv_l);
                g2i = scale3(v, inv_l);
                g3i = scale3(uxv, inv_l2);
                let g1i2 = dot3(g1i, g1i);
                let g2i2 = dot3(g2i, g2i);
                let g3i2 = dot3(g3i, g3i);
                let im_a = im_arr[a_anc];
                let im_b = im_arr[b_anc];
                let im_c = im_arr[c_anc];
                for idx in 0..m_non_anc {
                    let i = non_anc_idx[idx];
                    let im_i = im_arr[i];
                    let d = sub3(p_arr[i], xa);
                    let dl = scale3(d, inv_l);
                    let vxd = scale3(cross3(v, d), inv_l2);
                    let dxu = scale3(cross3(d, u), inv_l2);
                    n_d_l[idx] = dl;
                    n_vxd[idx] = vxd;
                    n_dxu[idx] = dxu;
                    n_c[idx][0] = dot3(d, u) * inv_l - q_node_tgt[idx][0];
                    n_c[idx][1] = dot3(d, v) * inv_l - q_node_tgt[idx][1];
                    n_c[idx][2] = dot3(d, uxv) * inv_l2 - q_node_tgt[idx][2];
                    let g1a = scale3(add3(g1i, dl), -1.0);
                    let g2a = scale3(add3(g2i, dl), -1.0);
                    let g3a = scale3(add3(add3(g3i, vxd), dxu), -1.0);
                    n_g1a[idx] = g1a;
                    n_g2a[idx] = g2a;
                    n_g3a[idx] = g3a;
                    let dl2 = dot3(dl, dl);
                    let s0 = im_i * g1i2 + im_b * dl2 + im_a * dot3(g1a, g1a);
                    let s1 = im_i * g2i2 + im_c * dl2 + im_a * dot3(g2a, g2a);
                    let s2 = im_i * g3i2
                        + im_b * dot3(vxd, vxd)
                        + im_c * dot3(dxu, dxu)
                        + im_a * dot3(g3a, g3a);
                    n_inv_den[idx][0] = 1.0 / (s0 + sref_n[idx][0]);
                    n_inv_den[idx][1] = 1.0 / (s1 + sref_n[idx][1]);
                    n_inv_den[idx][2] = 1.0 / (s2 + sref_n[idx][2]);
                }
            }

            let mut lam_e = [0.0f64; CAP];
            let mut lam_a = [0.0f64; 3];
            let mut lam_n = [[0.0f64; 3]; CAP];
            let mut lam_cn = [0.0f64; CAP];
            let mut lam_ct = [[0.0f64; 2]; CAP];

            let sweeps: usize = if CAP <= 6 { 4 } else { 8 };
            for _sw in 0..sweeps {
                for i in 1..n {
                    let p = parents[i];
                    if p == 255 {
                        continue;
                    }
                    let pi = usize::from(p);
                    let ed = e_dir[i];
                    let jv = ed[0] * (v_arr[i][0] - v_arr[pi][0])
                        + ed[1] * (v_arr[i][1] - v_arr[pi][1])
                        + ed[2] * (v_arr[i][2] - v_arr[pi][2]);
                    let dl = -(e_c[i] + h * jv + sref_e[i] * lam_e[i]) * e_inv_den[i];
                    lam_e[i] += dl;
                    let sci = im_ih_arr[i] * dl;
                    let scp = im_ih_arr[pi] * dl;
                    v_arr[i][0] += sci * ed[0];
                    v_arr[i][1] += sci * ed[1];
                    v_arr[i][2] += sci * ed[2];
                    v_arr[pi][0] -= scp * ed[0];
                    v_arr[pi][1] -= scp * ed[1];
                    v_arr[pi][2] -= scp * ed[2];
                }
                if active_gait {
                    for idx_a in 0..3 {
                        let (ia, ib) = anc_pairs[idx_a];
                        let ad = a_dir[idx_a];
                        let jv = ad[0] * (v_arr[ib][0] - v_arr[ia][0])
                            + ad[1] * (v_arr[ib][1] - v_arr[ia][1])
                            + ad[2] * (v_arr[ib][2] - v_arr[ia][2]);
                        let dl = -(a_c[idx_a] + h * jv + sref_a[idx_a] * lam_a[idx_a]) * a_inv_den[idx_a];
                        lam_a[idx_a] += dl;
                        let scb = im_ih_arr[ib] * dl;
                        let sca = im_ih_arr[ia] * dl;
                        v_arr[ib][0] += scb * ad[0];
                        v_arr[ib][1] += scb * ad[1];
                        v_arr[ib][2] += scb * ad[2];
                        v_arr[ia][0] -= sca * ad[0];
                        v_arr[ia][1] -= sca * ad[1];
                        v_arr[ia][2] -= sca * ad[2];
                    }
                    let mut va = v_arr[a_anc];
                    let mut vb = v_arr[b_anc];
                    let mut vc = v_arr[c_anc];
                    let imh_a = im_ih_arr[a_anc];
                    let imh_b = im_ih_arr[b_anc];
                    let imh_c = im_ih_arr[c_anc];
                    for idx in 0..m_non_anc {
                        let i = non_anc_idx[idx];
                        let mut vi = v_arr[i];
                        let imh_i = im_ih_arr[i];
                        let dl_v = n_d_l[idx];
                        let al = sref_n[idx];
                        let inv_d = n_inv_den[idx];

                        // Row 1: d . u / L
                        let g1a = n_g1a[idx];
                        let jv1 = dot3(g1i, vi) + dot3(dl_v, vb) + dot3(g1a, va);
                        let dl1 = -(n_c[idx][0] + h * jv1 + al[0] * lam_n[idx][0]) * inv_d[0];
                        lam_n[idx][0] += dl1;
                        let si1 = imh_i * dl1;
                        let sb1 = imh_b * dl1;
                        let sa1 = imh_a * dl1;
                        vi[0] += si1 * g1i[0];
                        vi[1] += si1 * g1i[1];
                        vi[2] += si1 * g1i[2];
                        vb[0] += sb1 * dl_v[0];
                        vb[1] += sb1 * dl_v[1];
                        vb[2] += sb1 * dl_v[2];
                        va[0] += sa1 * g1a[0];
                        va[1] += sa1 * g1a[1];
                        va[2] += sa1 * g1a[2];

                        // Row 2: d . v / L
                        let g2a = n_g2a[idx];
                        let jv2 = dot3(g2i, vi) + dot3(dl_v, vc) + dot3(g2a, va);
                        let dl2 = -(n_c[idx][1] + h * jv2 + al[1] * lam_n[idx][1]) * inv_d[1];
                        lam_n[idx][1] += dl2;
                        let si2 = imh_i * dl2;
                        let sc2 = imh_c * dl2;
                        let sa2 = imh_a * dl2;
                        vi[0] += si2 * g2i[0];
                        vi[1] += si2 * g2i[1];
                        vi[2] += si2 * g2i[2];
                        vc[0] += sc2 * dl_v[0];
                        vc[1] += sc2 * dl_v[1];
                        vc[2] += sc2 * dl_v[2];
                        va[0] += sa2 * g2a[0];
                        va[1] += sa2 * g2a[1];
                        va[2] += sa2 * g2a[2];

                        // Row 3: d . (u x v) / L^2
                        let vxd = n_vxd[idx];
                        let dxu = n_dxu[idx];
                        let g3a = n_g3a[idx];
                        let jv3 = dot3(g3i, vi) + dot3(vxd, vb) + dot3(dxu, vc) + dot3(g3a, va);
                        let dl3 = -(n_c[idx][2] + h * jv3 + al[2] * lam_n[idx][2]) * inv_d[2];
                        lam_n[idx][2] += dl3;
                        let si3 = imh_i * dl3;
                        let sb3 = imh_b * dl3;
                        let sc3 = imh_c * dl3;
                        let sa3 = imh_a * dl3;
                        vi[0] += si3 * g3i[0];
                        vi[1] += si3 * g3i[1];
                        vi[2] += si3 * g3i[2];
                        vb[0] += sb3 * vxd[0];
                        vb[1] += sb3 * vxd[1];
                        vb[2] += sb3 * vxd[2];
                        vc[0] += sc3 * dxu[0];
                        vc[1] += sc3 * dxu[1];
                        vc[2] += sc3 * dxu[2];
                        va[0] += sa3 * g3a[0];
                        va[1] += sa3 * g3a[1];
                        va[2] += sa3 * g3a[2];

                        v_arr[i] = vi;
                    }
                    v_arr[a_anc] = va;
                    v_arr[b_anc] = vb;
                    v_arr[c_anc] = vc;
                }

                // Unilateral normal contact & Coulomb friction cone (skip tangential solve at mu == 0).
                if mu > 0.0 {
                    for i in 0..n {
                        let gi = g0[i] + h * v_arr[i][2];
                        let old_ln = lam_cn[i];
                        let new_ln = (old_ln - gi * m_arr[i]).max(0.0);
                        let dln = new_ln - old_ln;
                        if dln != 0.0 {
                            lam_cn[i] = new_ln;
                            v_arr[i][2] += im_ih_arr[i] * dln;
                        }
                        if new_ln > 0.0 {
                            let mut tx = lam_ct[i][0] - mh_arr[i] * v_arr[i][0];
                            let mut ty = lam_ct[i][1] - mh_arr[i] * v_arr[i][1];
                            let lim = mu * new_ln;
                            let tn2 = tx * tx + ty * ty;
                            if tn2 > lim * lim && tn2 > 1e-60 {
                                let s = lim / libm::sqrt(tn2);
                                tx *= s;
                                ty *= s;
                            }
                            let dtx = tx - lam_ct[i][0];
                            let dty = ty - lam_ct[i][1];
                            lam_ct[i][0] = tx;
                            lam_ct[i][1] = ty;
                            let sc = im_ih_arr[i];
                            v_arr[i][0] += sc * dtx;
                            v_arr[i][1] += sc * dty;
                        } else if lam_ct[i][0] != 0.0 || lam_ct[i][1] != 0.0 {
                            let sc = im_ih_arr[i];
                            v_arr[i][0] -= sc * lam_ct[i][0];
                            v_arr[i][1] -= sc * lam_ct[i][1];
                            lam_ct[i][0] = 0.0;
                            lam_ct[i][1] = 0.0;
                        }
                    }
                } else {
                    for i in 0..n {
                        let gi = g0[i] + h * v_arr[i][2];
                        let old_ln = lam_cn[i];
                        let new_ln = (old_ln - gi * m_arr[i]).max(0.0);
                        let dln = new_ln - old_ln;
                        if dln != 0.0 {
                            lam_cn[i] = new_ln;
                            v_arr[i][2] += im_ih_arr[i] * dln;
                        }
                    }
                }
            }

            for i in 0..n {
                p_arr[i][0] += h * v_arr[i][0];
                p_arr[i][1] += h * v_arr[i][1];
                p_arr[i][2] += h * v_arr[i][2];
            }
            if sub == SUB_N - 1 {
                final_normal_sum = lam_cn[..n].iter().sum();
            }
        }
        pos.copy_from_slice(&p_arr[..n]);
        vel.copy_from_slice(&v_arr[..n]);
        *last_contact_normal_n = final_normal_sum * inv_h * inv_h;
    }

    /// 1-hinge symmetric scallop hydrodynamic test harness (hinge `0`, symmetric flaps `1` & `2`).
    /// Solves the unified implicit midpoint axial force balance with RFT viscous drag (`c_perp = 2 c_par`)
    /// and anisotropic quadratic form drag (`Cd_perp >> Cd_par`) — identical physics equation in both regimes!
    /// Under a time-asymmetric fast-close/slow-open reciprocal 1-DOF stroke:
    /// - Stokes viscous regime (`rho = 0, mu = 500`): linear time-reversal symmetry -> displacement `< 0.1%` of inertial.
    /// - Inertial regime (`rho = 1025, mu = 1e-4`): quadratic drag breaks time-reversal -> strong net propulsion.
    pub fn run_scallop_assay(stokes_regime: bool, ticks: usize) -> f64 {
        let l = 0.03;
        let r = 0.004;
        let m_tot = 3.0 * 1025.0 * (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
        let (rho, mu) = if stokes_regime { (0.0, 500.0) } else { (1025.0, 1e-4) };
        let slender = (libm::log(2.0 * l / r) + 0.5).max(1.0);
        let c_par = 2.0 * std::f64::consts::PI * mu * l / slender;
        let c_perp = 2.0 * c_par;
        let area = 2.0 * r * l;
        let cd_par = 0.12;
        let cd_perp = 1.40;
        let sub = 8usize;
        let h = DT / sub as f64;
        let period = 64.0;
        let mut x = 0.0f64;
        let mut v = 0.0f64;

        let theta_of = |step_f: f64| -> f64 {
            let u = (step_f / period).rem_euclid(1.0);
            // Fast close (`u < 0.20`), slow open (`u >= 0.20`), single geometric DOF!
            if u < 0.20 {
                1.15 - 0.85 * (u / 0.20)
            } else {
                0.30 + 0.85 * ((u - 0.20) / 0.80)
            }
        };

        let drag_x = |v_trial: f64, th: f64, th_dot: f64| -> f64 {
            let ct = libm::cos(th);
            let st = libm::sin(th);
            let mut fx = 0.0;
            for q in [0.125, 0.375, 0.625, 0.875] {
                let s = q * l;
                // Flap unit tangent t = (-cos th, sin th), normal n = (sin th, cos th).
                let v_par = -v_trial * ct;
                let v_perp = v_trial * st + s * th_dot;
                let f_par = -(c_par * v_par + 0.5 * rho * area * cd_par * v_par.abs() * v_par);
                let f_perp = -(c_perp * v_perp + 0.5 * rho * area * cd_perp * v_perp.abs() * v_perp);
                // x-component of (f_par * t + f_perp * n) across both symmetric flaps.
                fx += 2.0 * 0.25 * (-f_par * ct + f_perp * st);
            }
            fx
        };

        for t in 0..ticks {
            for s_i in 0..sub {
                let t0 = t as f64 + s_i as f64 / sub as f64;
                let t1 = t as f64 + (s_i + 1) as f64 / sub as f64;
                let th0 = theta_of(t0);
                let th1 = theta_of(t1);
                let th_mid = 0.5 * (th0 + th1);
                let th_dot = (th1 - th0) / h;

                // Monotone implicit solve: `m_tot * (v_new - v) / h - drag_x(v_new, th_mid, th_dot) == 0`.
                let mut lo = -2.0f64;
                let mut hi = 2.0f64;
                for _ in 0..44 {
                    let mid = 0.5 * (lo + hi);
                    let res = m_tot * (mid - v) / h - drag_x(mid, th_mid, th_dot);
                    if res > 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                v = 0.5 * (lo + hi);
                x += v * h;
            }
        }
        x.abs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::development::{basal, develop, eight_form_fixtures, Node, K_TF, TISSUE_COUNT};

    /// Straight neutrally-buoyant slender chain of `n` soft-tissue nodes along +x (root at origin).
    fn chain_graph(n: usize) -> Graph {
        let mut tis = [0.0; TISSUE_COUNT];
        tis[tissue::STRUCTURE] = 1.0;
        let nodes: Vec<Node> = (0..n)
            .map(|i| Node {
                rest: [0.015 * i as f64, 0.0, 0.0],
                axis: [1.0, 0.0, 0.0],
                parent: if i == 0 { None } else { Some((i - 1) as u8) },
                radius_m: 0.005,
                level: i as u8,
                voltage: -0.7,
                morphogen: [0.0; 4],
                tf: [0.0; K_TF],
                tissue: tis,
                mineral: 0.0,
                invagination: 0.0,
                light_bar: 0.0,
                stress_bar: 0.0,
                module_id: 0,
                severed_stump: false,
                expected_children: 0,
            })
            .collect();
        let edges = (1..n).map(|i| [(i - 1) as u8, i as u8]).collect();
        Graph {
            nodes,
            edges,
            webs: Vec::new(),
            revision: 0,
        }
    }

    fn fluid_env(rho: f64, mu: f64, current: [f64; 3]) -> StepEnv {
        StepEnv {
            water: MediumProps {
                rho,
                mu,
                ..MediumProps::water()
            },
            air: MediumProps::vacuum(),
            sea_level_m: 1e6,
            ground_z_m: -1e6,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current,
            wind: [0.0; 3],
        }
    }

    fn norm(v: [f64; 3]) -> f64 {
        libm::sqrt(dot3(v, v))
    }

    #[test]
    fn hinge_gradients_are_exactly_force_and_torque_free() {
        let cases = [
            ([0.0, 0.0, 0.0], [0.015, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 0.0], [0.015, 0.002, 0.001], [0.026, 0.011, -0.003], [0.0, 0.0, 1.0]),
            ([0.01, -0.02, 0.005], [0.0, 0.0, 0.0], [-0.004, 0.013, 0.009], [0.3, -0.2, 0.93]),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.02], [0.0, 0.0, 0.04], [0.0, 1.0, 0.0]),
        ];
        for (xa, xb, xc, n_ref) in cases {
            let (_, [g_a, g_b, g_c]) = hinge_gradients(xa, xb, xc, n_ref, 0.35).unwrap();
            let f = [g_a[0] + g_b[0] + g_c[0], g_a[1] + g_b[1] + g_c[1], g_a[2] + g_b[2] + g_c[2]];
            assert!(norm(f) < 1e-9 * norm(g_a), "net force {f:?}");
            let ta = cross3(sub3(xa, xb), g_a);
            let tc = cross3(sub3(xc, xb), g_c);
            let tq = [ta[0] + tc[0], ta[1] + tc[1], ta[2] + tc[2]];
            assert!(norm(tq) < 1e-9, "net torque {tq:?}");
        }
        // Straight spine with zero target: zero residual with deterministic body-plane hinge normal.
        let (err, _) =
            hinge_gradients([0.0; 3], [0.015, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0)
                .unwrap();
        assert!(err.abs() < 1e-12);
    }

    #[test]
    fn inactive_body_drifts_strictly_with_current() {
        let g = chain_graph(5);
        let current = [0.01, -0.004, 0.0];
        // Fluid: co-moving inactive body is advected exactly by the current (zero active displacement).
        let mut m = Mechanics::from_graph(&g, [0.0; 3]);
        m.set_velocity_all(current);
        let start = m.center();
        let acts = [0.0; 5];
        for _ in 0..64 {
            m.step_3d(&g, &acts, &fluid_env(1025.0, 1e-3, current));
        }
        let end = m.center();
        for d in 0..3 {
            let expect = current[d] * 64.0 * DT;
            assert!((end[d] - start[d] - expect).abs() < 1e-12, "axis {d}: {} vs {expect}", end[d] - start[d]);
        }
        // Vacuum: an inactive body at rest stays exactly at rest.
        let mut v = Mechanics::from_graph(&g, [0.0; 3]);
        for _ in 0..64 {
            v.step_3d(&g, &acts, &fluid_env(0.0, 0.0, [0.0; 3]));
        }
        assert!(norm(sub3(v.center(), start)) < 1e-15);
    }

    #[test]
    fn actuated_body_in_vacuum_conserves_com_and_rigid_body_has_zero_shift() {
        let g = chain_graph(6);
        let mut m = Mechanics::from_graph(&g, [0.0; 3]);
        let start = m.center();
        for t in 0..256 {
            let ph = std::f64::consts::TAU * 2.8 * t as f64 * DT;
            let acts: Vec<f64> = (0..6).map(|k| libm::sin(ph - 0.65 * k as f64)).collect();
            m.step_3d_driven(&g, &acts, 0.3, &fluid_env(0.0, 0.0, [0.0; 3]));
        }
        assert!(norm(sub3(m.center(), start)) < 1e-9, "vacuum COM drift");
        // Zero-actuation (rigid) body in still water: zero COM shift.
        let mut r = Mechanics::from_graph(&g, [0.0; 3]);
        for _ in 0..128 {
            r.step_3d(&g, &[0.0; 6], &fluid_env(1025.0, 1e-3, [0.0; 3]));
        }
        assert!(norm(sub3(r.center(), start)) < 1e-12, "rigid COM shift");
    }

    #[test]
    fn one_hinge_reciprocal_stroke_obeys_scallop_theorem_in_stokes_regime() {
        // Fast-close / slow-open reciprocal 1-DOF hinge stroke on a 3-node chain, via `step_3d`.
        let stroke = |u: f64| if u < 0.2 { 1.0 - 2.0 * (u / 0.2) } else { -1.0 + 2.0 * ((u - 0.2) / 0.8) };
        let run = |env: StepEnv| -> f64 {
            let g = chain_graph(3);
            let mut m = Mechanics::from_graph(&g, [0.0; 3]);
            let start = m.center();
            for t in 0..(12 * 32) {
                let a = stroke((t % 32) as f64 / 32.0);
                m.step_3d(&g, &[0.0, a, 0.0], &env);
            }
            norm(sub3(m.center(), start))
        };
        let d_stokes = run(fluid_env(0.0, 500.0, [0.0; 3]));
        let d_inertial = run(fluid_env(1025.0, 1e-4, [0.0; 3]));
        assert!(d_inertial > 1e-3, "inertial reciprocal stroke did not propel: {d_inertial}");
        assert!(
            d_stokes < 0.01 * d_inertial,
            "Stokes reciprocal displacement {d_stokes} >= 1% of inertial {d_inertial}"
        );
    }

    #[test]
    fn traveling_wave_swimmer_swims_and_reverses_with_wave_direction() {
        let swim = |dir: f64| -> [f64; 3] {
            let g = chain_graph(5);
            let mut m = Mechanics::from_graph(&g, [0.0; 3]);
            let start = m.center();
            let env = fluid_env(1025.0, 1e-3, [0.0; 3]);
            let mut phase = 0.0f64;
            for _ in 0..192 {
                phase += std::f64::consts::TAU * 2.8 * DT;
                let acts: Vec<f64> = (0..5)
                    .map(|k| 0.7 * libm::sin(phase - dir * 1.0 * g.nodes[k].level as f64))
                    .collect();
                m.step_3d(&g, &acts, &env);
            }
            sub3(m.center(), start)
        };
        let fwd = swim(1.0);
        let rev = swim(-1.0);
        let secs = 192.0 * DT;
        for (label, d) in [("forward", fwd), ("reversed", rev)] {
            let v = norm(d) / secs;
            assert!((0.03..=0.08).contains(&v), "{label} swim speed {v} m/s outside 0.03-0.08");
            assert!(v > 6.0 * 0.005, "{label} swim speed {v} not > 6x drift");
        }
        // Root-to-tail wave drives the body root-first (-x); reversing the wave reverses thrust.
        assert!(fwd[0] < 0.0 && rev[0] > 0.0, "fwd={fwd:?} rev={rev:?}");
    }

    #[test]
    fn steering_bias_yaws_body_clockwise_for_positive_turn() {
        let g = chain_graph(6);
        let env = fluid_env(1025.0, 1e-3, [0.0; 3]);
        let mut yaw_end = [0.0; 2];
        for (slot, turn) in [(0usize, 0.15), (1usize, -0.15)] {
            let mut m = Mechanics::from_graph(&g, [0.0; 3]);
            let mut prev = m.planar_yaw(&g).unwrap_or(0.0);
            let mut unwrapped = 0.0;
            let mut phase = 0.0f64;
            for _ in 0..96 {
                phase += std::f64::consts::TAU * 2.8 * DT;
                let acts: Vec<f64> =
                    (0..6).map(|k| 0.7 * libm::sin(phase - 1.0 * k as f64)).collect();
                m.step_3d_driven(&g, &acts, turn, &env);
                let y = m.planar_yaw(&g).unwrap_or(prev);
                unwrapped += (y - prev + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                prev = y;
            }
            yaw_end[slot] = unwrapped;
        }
        assert!(yaw_end[0] < -0.3 && yaw_end[1] > 0.3, "yaw={yaw_end:?}");
    }

    #[test]
    fn inertial_com_and_rest() {
        let mut genome = basal(false);
        genome.loci[0].weights[6] = 8000;
        let graph = develop(&genome, 1.0, 0.0);
        let mut m = Mechanics::from_graph(&graph, [0.0; 3]);
        let start = m.center();
        for t in 0..256 {
            m.step(&graph, libm::sin(t as f64 * 0.1), 0.0, [0.0; 3]);
        }
        let end = m.center();
        assert!(start.iter().zip(end).all(|(a, b)| (a - b).abs() < 1e-9));

        // Zero actuation yields zero propulsion even in water.
        let mut resting = Mechanics::from_graph(&graph, [0.0; 3]);
        for _ in 0..64 {
            resting.step(&graph, 0.0, 0.001, [0.0; 3]);
        }
        let end_rest = resting.center();
        let hinges_dbg: Vec<(usize, usize, usize, f64, f64, bool)> = resting
            .cache
            .as_deref()
            .map(|c| {
                c.hot_hinges_slice()
                    .iter()
                    .zip(c.hinge_meta_slice())
                    .map(|(h, m)| (usize::from(h.a), usize::from(h.b), usize::from(h.c), m.phi_rest, h.target, h.unsigned_3d))
                    .collect()
            })
            .unwrap_or_default();
        assert!(
            start
                .iter()
                .zip(end_rest)
                .all(|(a, b)| (a - b).abs() < 1e-10),
            "resting COM shifted: start={start:?} end={end_rest:?} n={} edges={:?} hinges={hinges_dbg:?}",
            graph.nodes.len(),
            graph.edges
        );

        // Appendageless 1-node sphere oscillating has zero COM drift.
        let sphere_g = develop(&basal(false), 1.0, 0.0);
        let mut sphere = Mechanics::from_graph(&sphere_g, [0.0; 3]);
        for t in 0..128 {
            sphere.step(&sphere_g, libm::sin(t as f64 * 0.2), 0.001, [0.0; 3]);
        }
        assert!(sphere.center().iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn purcell_scallop_theorem_stokes_vs_inertial() {
        let d_stokes = Mechanics::run_scallop_assay(true, 640);
        let d_inertial = Mechanics::run_scallop_assay(false, 640);
        assert!(d_inertial > 1e-3, "inertial scallop did not propel: {d_inertial}");
        assert!(
            d_stokes < 0.01 * d_inertial,
            "Stokes reciprocal displacement {d_stokes} exceeded 1% of inertial {d_inertial}"
        );
    }

    #[test]
    fn legged_3d_xpbd_requires_ground_friction() {
        let fixtures = eight_form_fixtures();
        let graph = develop(&fixtures[5].1, 0.8, 0.2);
        let z_min = graph
            .nodes
            .iter()
            .map(|n| n.rest[2] - n.radius_m)
            .fold(f64::INFINITY, f64::min);
        let span = graph
            .nodes
            .iter()
            .map(|n| n.rest[0])
            .fold(f64::NEG_INFINITY, f64::max)
            - graph
                .nodes
                .iter()
                .map(|n| n.rest[0])
                .fold(f64::INFINITY, f64::min);
        let body_len = span.max(0.025);

        let mut frictionless = Mechanics::from_graph(&graph, [0.0, 0.0, -z_min]);
        let mut traction = frictionless.clone();
        let start = frictionless.center();

        for t in 0..1000 {
            let phase = std::f64::consts::TAU * 1.2 * (t as f64) * DT;
            frictionless.step_legged_3d(&graph, phase, 0.85, 0.0, 9.81, 0.0);
            traction.step_legged_3d(&graph, phase, 0.85, 0.8, 9.81, 0.0);
        }
        let end_free = frictionless.center();
        let end_walk = traction.center();
        let dh_free = libm::sqrt(
            (end_free[0] - start[0]) * (end_free[0] - start[0])
                + (end_free[1] - start[1]) * (end_free[1] - start[1]),
        );
        let dh_walk = libm::sqrt(
            (end_walk[0] - start[0]) * (end_walk[0] - start[0])
                + (end_walk[1] - start[1]) * (end_walk[1] - start[1]),
        );
        assert!(dh_free < 1e-6, "frictionless COM drifted by {dh_free}");
        assert!(
            dh_walk >= 0.5 * body_len,
            "traction walker traveled {dh_walk} < 0.5 * {body_len}"
        );
    }

    #[test]
    fn sticking_contact_is_momentum_neutral_and_breaks() {
        let (a, b) = (0.6, 0.4);
        let j = grip_impulse(a, b, 1.0, 0.0, 0.0, 1.0, 9.0, DT).unwrap();
        assert!((a * (1.0 + j / a) + b * (-j / b) - a).abs() < 1e-12);
        assert!(grip_impulse(a, b, 1.0, 0.0, 0.0, 1.0, 7.0, DT).is_none());
        assert!(grip_impulse(a, b, 1.0, 0.0, 0.002, 1.0, 9.0, DT).is_none());
    }

    #[test]
    fn immersion_buoyancy_and_evaporation() {
        assert!((buoyancy(1000.0, 1e-3, 0.5, 9.81) - 4.905).abs() < 1e-10);
        assert!((sphere_submerged_fraction(0.0, 0.01, 0.0) - 0.5).abs() < 1e-12);
        assert!((sphere_submerged_fraction(-0.02, 0.01, 0.0) - 1.0).abs() < 1e-12);
        assert!((sphere_submerged_fraction(0.02, 0.01, 0.0) - 0.0).abs() < 1e-12);

        let g = develop(&basal(false), 1.0, 0.0);
        let m = Mechanics::from_graph(&g, [0.0, 0.0, 0.0]);
        let r = m.radii[0];
        let vol = (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
        let b_half = m.total_buoyancy_n(1025.0, 0.0, 0.0, 9.81);
        let exact = 1025.0 * vol * 0.5 * 9.81;
        assert!((b_half / exact - 1.0).abs() < 0.02);

        let exposed = water_loss(1e-3, 0.01, 0.5, 0.0, DT);
        assert!((exposed - 1.5625e-7).abs() < 1e-16);
        assert!((water_loss(1e-3, 0.01, 0.5, 0.98, DT) / exposed - 0.02).abs() < 1e-9);
    }

    #[test]
    fn hydrostatic_constant_volume_constraint() {
        let fixtures = eight_form_fixtures();
        let g = develop(&fixtures[6].1, 0.8, 0.1);
        let mut m = Mechanics::from_graph(&g, [0.0; 3]);
        let orig_vols: Vec<f64> = m.rest_volumes.clone();
        for t in 0..32 {
            m.step(&g, 0.9 * libm::sin(t as f64 * 0.25), 0.001, [0.0; 3]);
        }
        for i in 1..g.nodes.len() {
            let pi = usize::from(g.nodes[i].parent.unwrap());
            let dx = sub3(m.pos[i], m.pos[pi]);
            let live_l = libm::sqrt(dot3(dx, dx));
            let live_vol = std::f64::consts::PI * m.radii[i] * m.radii[i] * live_l;
            assert!((live_vol / orig_vols[i] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn nonchiral_4_arm_symmetric_body_has_zero_yaw_at_zero_turn() {
        let mut tis = [0.0; TISSUE_COUNT];
        tis[tissue::STRUCTURE] = 1.0;
        let make_node = |rest: [f64; 3], axis: [f64; 3], parent: Option<u8>, level: u8| Node {
            rest,
            axis,
            parent,
            radius_m: 0.004,
            level,
            voltage: -0.7,
            morphogen: [0.0; 4],
            tf: [0.0; K_TF],
            tissue: tis,
            mineral: 0.0,
            invagination: 0.0,
            light_bar: 0.0,
            stress_bar: 0.0,
            module_id: 0,
            severed_stump: false,
            expected_children: 0,
        };
        let dirs = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];
        // Test both a 5-node planar 4-arm star and a 9-node flared 4-arm symmetric medusa bell.
        for &(two_seg, dz1, dz2) in &[(false, 0.0, 0.0), (true, -0.006, -0.015)] {
            let mut nodes = vec![make_node([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 0)];
            let mut edges = Vec::new();
            for (k, &[dx, dy]) in dirs.iter().enumerate() {
                let p1 = [0.015 * dx, 0.015 * dy, dz1];
                let n1 = norm(p1);
                nodes.push(make_node(p1, [p1[0] / n1, p1[1] / n1, p1[2] / n1], Some(0), 1));
                edges.push([0u8, (1 + k) as u8]);
            }
            if two_seg {
                for (k, &[dx, dy]) in dirs.iter().enumerate() {
                    let p1 = [0.015 * dx, 0.015 * dy, dz1];
                    let p2 = [0.028 * dx, 0.028 * dy, dz2];
                    let d = sub3(p2, p1);
                    let nd = norm(d);
                    let pid = (1 + k) as u8;
                    let cid = nodes.len() as u8;
                    nodes.push(make_node(p2, [d[0] / nd, d[1] / nd, d[2] / nd], Some(pid), 2));
                    edges.push([pid, cid]);
                }
            }
            let g = Graph {
                nodes,
                edges,
                webs: Vec::new(),
                revision: 0,
            };
            let mut m = Mechanics::from_graph(&g, [0.0; 3]);
            let env = fluid_env(1025.0, 1e-3, [0.0; 3]);
            let mut cpg = crate::brain::SegmentCpg::default();
            let mut prev = m.planar_yaw(&g).unwrap_or(0.0);
            let mut unwrapped = 0.0;
            for _ in 0..128 {
                cpg.step_intero(0.8, 0.0, 0.5, DT);
                let (_, yaw_opt, _) = m.step_3d_driven_cpg(&g, &cpg.outputs, 1.0, 0.0, &env);
                if let Some(y) = yaw_opt {
                    unwrapped += (y - prev + std::f64::consts::PI)
                        .rem_euclid(std::f64::consts::TAU)
                        - std::f64::consts::PI;
                    prev = y;
                }
            }
            assert!(
                unwrapped.abs() < 0.05,
                "4-arm symmetric body (two_seg={two_seg}) pinwheeled at turn=0: dyaw={unwrapped}"
            );
        }
    }

    #[test]
    fn pelagic_archimedes_buoyancy_sign_and_bounds() {
        // Verify exact upward sign on fast pelagic path: lipid (900 kg/m^3) floats up to meniscus,
        // neutral tissue (1025 kg/m^3) holds depth, CaCO3 mineral (2700 kg/m^3) sinks to seabed.
        let mut g_lipid = chain_graph(4);
        let mut g_neutral = chain_graph(4);
        let mut g_mineral = chain_graph(4);
        for node in &mut g_lipid.nodes {
            node.tissue[tissue::STRUCTURE] = 0.2;
            node.tissue[tissue::LIPID] = 0.8;
        }
        for node in &mut g_neutral.nodes {
            node.tissue[tissue::HYDRO] = 1.0;
            node.tissue[tissue::STRUCTURE] = 0.0;
        }
        for node in &mut g_mineral.nodes {
            node.mineral = 0.6;
        }
        let env = StepEnv {
            water: MediumProps::water(),
            air: MediumProps::air(0.5),
            sea_level_m: 0.0,
            ground_z_m: -50.0,
            ground_mu: 0.0,
            gravity_ms2: 9.81,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let z0 = -10.0;
        let mut m_lip = Mechanics::from_graph(&g_lipid, [0.0, 0.0, z0]);
        let mut m_neu = Mechanics::from_graph(&g_neutral, [0.0, 0.0, z0]);
        let mut m_min = Mechanics::from_graph(&g_mineral, [0.0, 0.0, z0]);
        let zero = [0.0; 4];
        for _ in 0..128 {
            m_lip.step_3d(&g_lipid, &zero, &env);
            m_neu.step_3d(&g_neutral, &zero, &env);
            m_min.step_3d(&g_mineral, &zero, &env);
        }
        assert!(
            m_lip.center()[2] > z0 + 0.05 && m_lip.center()[2] <= 0.0,
            "lipid should float upward: z={}",
            m_lip.center()[2]
        );
        assert!(
            (m_neu.center()[2] - z0).abs() < 1e-6,
            "neutral tissue should hold depth: z={}",
            m_neu.center()[2]
        );
        assert!(
            m_min.center()[2] < z0 - 0.15 && m_min.center()[2] >= -50.0,
            "mineralized body should sink: z={}",
            m_min.center()[2]
        );
        assert!(m_lip.last_buoyancy_n > 0.0 && m_min.last_buoyancy_n > 0.0);
    }

    #[test]
    fn high_degree_hub_steep_fold_and_coupled_strut_remain_bounded() {
        use crate::development::{K_TF, Node, TISSUE_COUNT};
        // Adversarial stability check covering Sol/Carbon's 3 failure modes:
        // (1) k=8 radial hub with steep branching & cross-struts, (2) zero-drive passive stability,
        // and (3) m=2 deeply folded rest pair driven by max +/-1.0 sinusoidal CPG waves.
        let mut tis = [0.0; TISSUE_COUNT];
        tis[tissue::STRUCTURE] = 1.0;
        let make_node = |rest: [f64; 3], axis: [f64; 3], parent: Option<u8>, level: u8| Node {
            rest,
            axis,
            parent,
            radius_m: 0.004,
            level,
            voltage: -0.7,
            morphogen: [0.0; 4],
            tf: [0.0; K_TF],
            tissue: tis,
            mineral: 0.0,
            invagination: 0.0,
            light_bar: 0.0,
            stress_bar: 0.0,
            module_id: 0,
            severed_stump: false,
            expected_children: 0,
        };
        let mut nodes = vec![make_node([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], None, 0)];
        let mut edges = Vec::new();
        for k in 0..8usize {
            let ang = std::f64::consts::TAU * (k as f64) / 8.0;
            let (ca, sa) = (libm::cos(ang), libm::sin(ang));
            let dz = 0.012 * libm::sin(2.0 * ang);
            let p1 = [0.025 * ca, 0.025 * sa, dz];
            let l = norm(p1);
            let id = (1 + k) as u8;
            nodes.push(make_node(p1, [p1[0] / l, p1[1] / l, p1[2] / l], Some(0), 1));
            edges.push([0, id]);
            if k > 0 {
                edges.push([id - 1, id]);
            }
        }
        edges.push([8, 1]);
        let g8 = Graph {
            nodes,
            edges,
            webs: vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 6], [0, 6, 7], [0, 7, 8], [0, 8, 1]],
            revision: 0,
        };
        let env = fluid_env(1025.0, 1e-3, [0.0; 3]);
        // Zero-drive passive rest must not explode or drift.
        let mut passive = Mechanics::from_graph(&g8, [0.0; 3]);
        for _ in 0..256 {
            passive.step_3d_driven_cpg(&g8, &[0.0; 8], 1.0, 0.0, &env);
        }
        assert!(norm(passive.center()) < 1e-6, "passive 8-hub drifted: {:?}", passive.center());
        assert!(passive.velocity.iter().flatten().all(|v| v.is_finite() && v.abs() < 1e-4));

        // Driven 8-spoke webbed medusa + steep m=2 folded hub stay strictly < 0.25 m/s & finite.
        let mut active = Mechanics::from_graph(&g8, [0.0; 3]);
        let mut cpg = crate::brain::SegmentCpg::default();
        let mut max_speed = 0.0f64;
        for _ in 0..256 {
            let prev = active.center();
            cpg.step_intero(1.0, 0.4, 0.5, DT);
            active.step_3d_driven_cpg(&g8, &cpg.outputs, 1.0, 0.3, &env);
            let sp = norm(sub3(active.center(), prev)) / DT;
            assert!(sp.is_finite(), "non-finite COM speed");
            if sp > max_speed {
                max_speed = sp;
            }
        }
        assert!(max_speed < 0.25, "8-spoke hub speed exploded: {max_speed} m/s");

        // Steep m=2 folded V-pair (150 deg bend, |phi_rest| = 2.62 rad > 0.65).
        let g2 = Graph {
            nodes: vec![
                make_node([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], None, 0),
                make_node([-0.024, 0.006, 0.0], [-0.97, 0.24, 0.0], Some(0), 1),
                make_node([-0.024, -0.006, 0.0], [-0.97, -0.24, 0.0], Some(0), 1),
            ],
            edges: vec![[0, 1], [0, 2], [1, 2]],
            webs: Vec::new(),
            revision: 0,
        };
        let mut m2 = Mechanics::from_graph(&g2, [0.0; 3]);
        let mut max_v2 = 0.0f64;
        for _ in 0..256 {
            let prev = m2.center();
            cpg.step_intero(1.0, 0.6, 0.5, DT);
            m2.step_3d_driven_cpg(&g2, &cpg.outputs, 1.0, 0.5, &env);
            let sp = norm(sub3(m2.center(), prev)) / DT;
            assert!(sp.is_finite(), "m=2 non-finite");
            max_v2 = max_v2.max(sp);
        }
        assert!(max_v2 < 0.25, "steep m=2 pair speed exploded: {max_v2} m/s");
    }

    #[test]
    fn nonfinal_nan_node_triggers_substep_recovery_in_both_kernels() {
        // Guard against `[small, NaN, small]` overwrite regression (Astra/Sol verification):
        // validate BOTH pelagic `step_3d_impl` and general webbed `step_3d_general_impl`.
        let mut gp = chain_graph(4);
        gp.webs.clear();
        let mut gg = gp.clone();
        gg.webs.push([0, 1, 2]);
        for (label, g) in [("pelagic", &gp), ("general", &gg)] {
            let mut m = Mechanics::from_graph(g, [0.0; 3]);
            m.pos[1][0] = f64::NAN;
            m.step_3d_driven(g, &[0.5; 4], 0.0, &fluid_env(1025.0, 1e-3, [0.0; 3]));
            assert!(
                m.substep_guard_entries >= 1 && m.substep_nonfinite_recoveries >= 1,
                "{label}: middle-node NaN failed to trip guard"
            );
            assert!(
                m.pos.iter().flatten().all(|x| x.is_finite()),
                "{label}: middle-node NaN survived in pos: {:?}",
                m.pos
            );
            assert!(
                m.velocity.iter().flatten().all(|v| v.is_finite()),
                "{label}: middle-node NaN survived in velocity"
            );
        }
        // Check `clamp_substep_rel_cold` directly on clean finite positions + middle NaN.
        let g = chain_graph(3);
        let mut m = Mechanics::from_graph(&g, [0.0; 3]);
        let old = m.pos.clone();
        let mut pos = old.clone();
        pos[1][0] = f64::NAN;
        let mut vel = [[1.0; 3]; 3];
        m.ensure_cache(&g, 3);
        let (nodes, inv_mt) = {
            let c = m.cache.as_deref().unwrap();
            (c.hot_nodes_inline, c.inv_total_mass)
        };
        clamp_substep_rel_cold(
            &mut m.substep_guard_entries,
            &mut m.substep_clamp_count,
            &mut m.substep_nonfinite_recoveries,
            &mut pos,
            &old,
            &mut vel,
            &nodes[..3],
            inv_mt,
            1.0 / (DT / N_SUB as f64),
        );
        assert!(pos.iter().flatten().all(|x| x.is_finite()));
        assert!(vel.iter().flatten().all(|&v| v == 0.0));
    }

    #[test]
    fn tissue_density_and_finite_re_drag_preserve_neutral_hydro_and_stratify_tissues() {
        let one = |idx: usize| -> [f64; 11] {
            let mut s = [0.0; 11];
            s[idx] = 1.0;
            s
        };
        assert!((tissue_density_kg_m3(&one(tissue::HYDRO), 0.0) - 1025.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::VASC), 0.0) - 1040.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::PHOTO), 0.0) - 1055.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::CHEMO), 0.0) - 1050.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::STRUCTURE), 0.0) - 1065.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::MUSCLE), 0.0) - 1060.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::GUT), 0.0) - 1050.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::NEURAL), 0.0) - 1035.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::ADH), 0.0) - 1055.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::CUTICLE), 0.0) - 1060.0).abs() < 1e-12);
        assert!((tissue_density_kg_m3(&one(tissue::LIPID), 0.0) - 860.0).abs() < 1e-12);
        let rho_min = tissue_density_kg_m3(&one(tissue::STRUCTURE), 0.80);
        assert!(rho_min > 1500.0 && rho_min < 2700.0);

        assert_eq!(terminal_vertical_speed_ms(1025.0, 0.005, 1e-3), 0.0);
        let v_lip = terminal_vertical_speed_ms(860.0, 0.005, 1e-3);
        let v_neu = terminal_vertical_speed_ms(1035.0, 0.005, 1e-3);
        let v_gut = terminal_vertical_speed_ms(1050.0, 0.005, 1e-3);
        let v_mus = terminal_vertical_speed_ms(1060.0, 0.005, 1e-3);
        assert!(v_lip > 0.0 && v_neu < 0.0 && v_gut < v_neu && v_mus < v_gut);

        let v_up = terminal_vertical_speed_ms(1020.0, 0.005, 1e-3);
        let v_dn = terminal_vertical_speed_ms(1030.0, 0.005, 1e-3);
        assert!((v_up + v_dn).abs() < 1e-12);
        assert!(v_up > 0.005 && v_up < 0.12);

        assert!((-0.12..=0.12).contains(&terminal_vertical_speed_ms(2700.0, 0.02, 1e-3)));
        assert!((-0.12..=0.12).contains(&terminal_vertical_speed_ms(850.0, 0.02, 1e-3)));
    }

    #[test]
    fn so3_heading_survives_180deg_x_rotation_without_identity_fallback() {
        let mut tis = [0.0; TISSUE_COUNT];
        tis[tissue::STRUCTURE] = 1.0;
        let make_node = |rest: [f64; 3], axis: [f64; 3], parent: Option<u8>, level: u8| Node {
            rest,
            axis,
            parent,
            radius_m: 0.005,
            level,
            voltage: -0.7,
            morphogen: [0.0; 4],
            tf: [0.0; K_TF],
            tissue: tis,
            mineral: 0.0,
            invagination: 0.0,
            light_bar: 0.0,
            stress_bar: 0.0,
            module_id: 0,
            severed_stump: false,
            expected_children: 0,
        };
        // 1. Asymmetric covariance flipped 180 deg around X (`R_x(pi) = diag(1, -1, -1)`):
        // previously stalled at `w0 = 0` on `R_z(yaw)` and returned identity.
        let cov_x180 = [[1.0, 0.0, 0.0], [0.0, -0.2, 0.0], [0.0, 0.0, -0.05]];
        let rot_1 = extract_so3_rotation(&cov_x180, 1.0, 0.0);
        assert!(
            rot_1[0][0] > 0.99 && rot_1[1][1] < -0.99 && rot_1[2][2] < -0.99,
            "180-deg X flip stalled on identity: {rot_1:?}"
        );

        // 2. Full 3D articulated body whose planar projection vanishes (`s_c == 0, s_s == 0`)
        // when flipped 180 deg around X (`x-y` isotropic ring + dorsal spine): must retain 180-deg
        // X-flip in `last_rot` instead of falling back to identity or overwriting `last_rot`.
        let g = Graph {
            nodes: vec![
                make_node([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], None, 0),
                make_node([0.02, 0.0, 0.0], [1.0, 0.0, 0.0], Some(0), 1),
                make_node([0.0, 0.02, 0.0], [0.0, 1.0, 0.0], Some(0), 1),
                make_node([-0.02, 0.0, 0.0], [-1.0, 0.0, 0.0], Some(0), 1),
                make_node([0.0, -0.02, 0.0], [0.0, -1.0, 0.0], Some(0), 1),
                make_node([0.0, 0.0, 0.015], [0.0, 0.0, 1.0], Some(0), 1),
            ],
            edges: vec![[0, 1], [0, 2], [0, 3], [0, 4], [0, 5]],
            webs: Vec::new(),
            revision: 0,
        };
        let mut m = Mechanics::from_graph(&g, [0.0, 0.0, -2.0]);
        m.ensure_cache(&g, 6);
        let p0 = m.pos[0];
        for i in 0..6 {
            let dp = sub3(m.pos[i], p0);
            m.pos[i] = [p0[0] + dp[0], p0[1] - dp[1], p0[2] - dp[2]];
        }
        let env = fluid_env(0.0, 0.0, [0.0; 3]);
        let (_, _, _) = m.step_3d_driven_delta(&g, &[0.0; 6], 0.0, &env);
        let rot = m.cache.as_deref().unwrap().last_rot;
        assert!(
            rot[0][0] > 0.90 && rot[1][1] < -0.90 && rot[2][2] < -0.90,
            "SO(3) covariance fallback clobbered 180-deg X flip: {rot:?}"
        );
    }

    #[test]
    fn substep_guard_catches_high_mass_ratio_com_relative_spike() {
        let mut tis = [0.0; TISSUE_COUNT];
        tis[tissue::STRUCTURE] = 1.0;
        let make_node = |rest: [f64; 3], axis: [f64; 3], parent: Option<u8>, level: u8| Node {
            rest,
            axis,
            parent,
            radius_m: 0.005,
            level,
            voltage: -0.7,
            morphogen: [0.0; 4],
            tf: [0.0; K_TF],
            tissue: tis,
            mineral: 0.0,
            invagination: 0.0,
            light_bar: 0.0,
            stress_bar: 0.0,
            module_id: 0,
            severed_stump: false,
            expected_children: 0,
        };
        let mut heavy = make_node([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], None, 0);
        heavy.radius_m = 0.02;
        heavy.mineral = 0.90;
        let mut light_tip = make_node([0.03, 0.0, 0.0], [1.0, 0.0, 0.0], Some(0), 1);
        light_tip.radius_m = 0.002;
        light_tip.mineral = 0.0;
        let g = Graph {
            nodes: vec![heavy, light_tip],
            edges: vec![[0, 1]],
            webs: Vec::new(),
            revision: 0,
        };
        let mut env = fluid_env(1025.0, 0.0, [0.0; 3]);
        env.sea_level_m = 0.0;
        env.ground_z_m = -1.0;
        env.gravity_ms2 = 9.81;

        // 1. Uniform fast rigid translation (`0.015 m > 0.0125 m` per substep, but `rel == 0`):
        // fast-path guard triggers check without spurious COM-relative clamping.
        let h = DT / N_SUB as f64;
        let v_rigid = 0.015 / h;
        let mut m_rigid = Mechanics::from_graph(&g, [0.0, 0.0, -0.5]);
        m_rigid.velocity = vec![[v_rigid, 0.0, 0.0], [v_rigid, 0.0, 0.0]];
        m_rigid.step_3d_driven(&g, &[0.0; 2], 0.0, &env);
        assert_eq!(m_rigid.substep_clamp_count, 0, "benign rigid translation must not clamp");

        // 2. High mass-ratio (`~2000:1`) COM-relative spike near seabed (`heavy` descending while
        // light tip rests at seabed and fires laterally): must trip guard, clamp relative step,
        // and re-enforce post-recovery seabed clearance so light tip cannot puncture `ground_z_m`.
        let mut m_spike = Mechanics::from_graph(&g, [0.0, 0.0, -0.95]);
        m_spike.pos[1][2] = env.ground_z_m + m_spike.radii[1];
        m_spike.velocity = vec![[0.0, 0.0, -4.5], [0.0, 6.0, 0.0]];
        m_spike.step_3d_driven(&g, &[0.0; 2], 0.0, &env);
        assert!(m_spike.substep_guard_entries >= 1 && m_spike.substep_clamp_count >= 1);
        for (p, r) in m_spike.pos.iter().zip(&m_spike.radii) {
            assert!(
                p[2] >= env.ground_z_m + *r - 1e-12,
                "post-recovery node punctured seabed: z={} floor={}",
                p[2],
                env.ground_z_m + *r
            );
        }
    }

    #[test]
    fn hydrostatic_stroke_preserves_neutral_buoyancy_and_zero_vertical_drift() {
        let mut g = chain_graph(4);
        let mut tis = [0.0; TISSUE_COUNT];
        tis[tissue::HYDRO] = 1.0;
        for nd in &mut g.nodes {
            nd.tissue = tis;
            nd.mineral = 0.0;
        }
        for ground_mu in [0.0, 0.25] {
            let mut m = Mechanics::from_graph(&g, [0.0, 0.0, -2.0]);
            let z0 = m.center()[2];
            let mut env = fluid_env(1025.0, 1e-3, [0.0; 3]);
            env.sea_level_m = 0.0;
            env.ground_z_m = -10.0;
            env.ground_mu = ground_mu;
            env.gravity_ms2 = 9.81;
            let expected_weight: f64 = m
                .cache
                .as_deref()
                .map_or(0.0, |c| c.hot_nodes_slice().iter().map(|cn| cn.mi * 9.81).sum());
            let _ = expected_weight;
            for tick in 0..64 {
                let phase = (tick as f64) * 0.25;
                let act = libm::sin(phase);
                let acts = [act, -act, act, -act];
                m.step_3d_driven(&g, &acts, 0.0, &env);
                let total_wt: f64 = m
                    .cache
                    .as_deref()
                    .unwrap()
                    .hot_nodes_slice()
                    .iter()
                    .map(|cn| cn.mi * 9.81)
                    .sum();
                let b = m.total_buoyancy_n(1025.0, 1.2, 0.0, 9.81);
                assert!(
                    (b - total_wt).abs() < 1e-12,
                    "ground_mu={ground_mu} tick={tick} buoy={b} weight={total_wt}"
                );
            }
            let z_end = m.center()[2];
            assert!(
                (z_end - z0).abs() < 1e-9,
                "ground_mu={ground_mu}: spurious hydrostatic buoyancy drift z0={z0} z_end={z_end}"
            );
        }
    }

    #[test]
    fn pelagic_pair_f64x2_matches_scalar_bit_exact() {
        assert_eq!(std::mem::size_of::<HotHinge>(), 48);
        assert_eq!(std::mem::size_of::<HotNode>(), 72);
        let fixtures = eight_form_fixtures();
        let mut tested_pairs = 0usize;
        let mut tested_webbed_pairs = 0usize;
        let mut tested_same_topo_webbed = 0usize;
        let mut tested_same_topo_noweb = 0usize;
        // Include both raw `0..6` fixtures and variants (e.g. rotated/deeper) across matching keys.
        let mut bodies: Vec<(Graph, Mechanics, StepEnv, [f64; 8], f64, f64)> = Vec::new();
        let make_n_node_body = |g: &Graph, n: usize, pos: [f64; 3], yaw: f64| -> Mechanics {
            let mut m = Mechanics::default();
            m.swim_pitched = rest_body_axis(g, n)[2].abs() > 0.5;
            for _ in 0..n {
                m.append_with_yaw(g, [0.0; 3], yaw);
            }
            let c = m.center();
            m.translate([pos[0] - c[0], pos[1] - c[1], pos[2] - c[2]]);
            m
        };
        for (idx, (_, genome)) in fixtures.iter().take(6).enumerate() {
            let g = develop(genome, 1.0, 0.0);
            let n = g.nodes.len().min(6);
            let z0 = if idx % 2 == 0 { -2.5 } else { -1.2 };
            let m = make_n_node_body(
                &g,
                n,
                [0.1 * idx as f64, -0.05 * idx as f64, z0],
                if idx % 3 == 1 { 2.8 } else { 0.0 },
            );
            let mut env = fluid_env(1025.0, 1e-3 + 2e-4 * (idx as f64), [0.05 - 0.03 * (idx as f64), -0.04, 0.0]);
            env.sea_level_m = 0.0;
            env.ground_z_m = -5.0 - idx as f64;
            env.gravity_ms2 = 9.81;
            let mut cpg = [0.0f64; 8];
            for k in 0..8 {
                cpg[k] = libm::sin(0.37 * (idx as f64 + 1.0) + 0.61 * k as f64);
            }
            bodies.push((g.clone(), m, env, cpg, 0.82 - 0.05 * (idx as f64), 0.14 * if idx % 2 == 0 { 1.0 } else { -1.0 }));
            // Also push a second distinct instance of each form so every form is guaranteed at least one partner.
            let m_dup = make_n_node_body(
                &g,
                n,
                [-0.2 * idx as f64, 0.15 * idx as f64, z0 - 0.4],
                0.75 * idx as f64,
            );
            let mut env_dup = fluid_env(1025.0, 8e-4 + 1e-4 * (idx as f64), [-0.04, 0.06, 0.0]);
            env_dup.sea_level_m = 0.0;
            env_dup.ground_z_m = -6.0;
            env_dup.gravity_ms2 = 9.81;
            let mut cpg_dup = [0.0f64; 8];
            for k in 0..8 {
                cpg_dup[k] = libm::cos(0.41 * (idx as f64 + 2.0) + 0.53 * k as f64);
            }
            bodies.push((g, m_dup, env_dup, cpg_dup, 0.77, -0.19));
        }

        let keys: Vec<Option<(u32, u64)>> = bodies
            .iter_mut()
            .map(|(g, m, env, _, _, _)| {
                let n = m.pos.len().min(g.nodes.len()).min(MAX_NODES);
                m.pelagic_pair_keys(g, n, env.ground_z_m, env.sea_level_m)
            })
            .collect();

        for i in 0..bodies.len() {
            let Some((ki, tsi)) = keys[i] else { continue };
            for j in (i + 1)..bodies.len() {
                let Some((kj, tsj)) = keys[j] else { continue };
                if ki != kj {
                    continue;
                }
                tested_pairs += 1;
                let is_web = (ki & (1 << 8)) != 0;
                if is_web {
                    tested_webbed_pairs += 1;
                }
                if tsi == tsj {
                    if is_web {
                        tested_same_topo_webbed += 1;
                    } else {
                        tested_same_topo_noweb += 1;
                    }
                }
                let (gi, mi0, envi, cpgi, sci, turni) = &bodies[i];
                let (gj, mj0, envj, cpgj, scj, turnj) = &bodies[j];

                let mut si = mi0.clone();
                let mut sj = mj0.clone();
                let mut pi = mi0.clone();
                let mut pj = mj0.clone();
                pi.ensure_cache(gi, pi.pos.len().min(gi.nodes.len()).min(MAX_NODES));
                pj.ensure_cache(gj, pj.pos.len().min(gj.nodes.len()).min(MAX_NODES));

                for tick in 0..16 {
                    let phase = 0.21 * tick as f64;
                    let mut ci = *cpgi;
                    let mut cj = *cpgj;
                    for k in 0..8 {
                        ci[k] = (cpgi[k] * libm::cos(phase) + 0.1 * k as f64 * libm::sin(phase)).clamp(-1.0, 1.0);
                        cj[k] = (cpgj[k] * libm::cos(phase + 0.9) - 0.08 * k as f64 * libm::sin(phase)).clamp(-1.0, 1.0);
                    }
                    let rs_i = si.step_3d_driven_cpg_bounds(gi, &ci, *sci, *turni, envi);
                    let rs_j = sj.step_3d_driven_cpg_bounds(gj, &cj, *scj, *turnj, envj);
                    let (rp_i, rp_j) = Mechanics::step_3d_pelagic_pair_cpg_bounds(
                        &mut pi, &mut pj, gi, gj, &ci, *sci, *turni, envi, &cj, *scj, *turnj, envj,
                    );

                    for (rs, rp, ms, mp, tag) in [
                        (rs_i, rp_i, &si, &pi, "lane0"),
                        (rs_j, rp_j, &sj, &pj, "lane1"),
                    ] {
                        for d in 0..3 {
                            assert_eq!(rp.0[d].to_bits(), rs.0[d].to_bits(), "pair ({i},{j}) {tag} tick {tick} delta[{d}]");
                        }
                        assert_eq!(rp.1.map(f64::to_bits), rs.1.map(f64::to_bits), "pair ({i},{j}) {tag} tick {tick} yaw");
                        assert_eq!(rp.2.to_bits(), rs.2.to_bits(), "pair ({i},{j}) {tag} tick {tick} fwd");
                        assert_eq!(rp.3.to_bits(), rs.3.to_bits(), "pair ({i},{j}) {tag} tick {tick} z_lo");
                        assert_eq!(rp.4.to_bits(), rs.4.to_bits(), "pair ({i},{j}) {tag} tick {tick} z_hi");
                        assert_eq!(
                            mp.last_contact_normal_n.to_bits(),
                            ms.last_contact_normal_n.to_bits(),
                            "pair ({i},{j}) {tag} tick {tick} normal"
                        );
                        assert_eq!(
                            mp.last_buoyancy_n.to_bits(),
                            ms.last_buoyancy_n.to_bits(),
                            "pair ({i},{j}) {tag} tick {tick} buoy"
                        );
                        assert_eq!(mp.pos.len(), ms.pos.len());
                        assert_eq!(mp.radii.len(), ms.radii.len());
                        for k in 0..mp.pos.len() {
                            for d in 0..3 {
                                assert_eq!(
                                    mp.pos[k][d].to_bits(),
                                    ms.pos[k][d].to_bits(),
                                    "pair ({i},{j}) {tag} tick {tick} pos[{k}][{d}]"
                                );
                                assert_eq!(
                                    mp.velocity[k][d].to_bits(),
                                    ms.velocity[k][d].to_bits(),
                                    "pair ({i},{j}) {tag} tick {tick} vel[{k}][{d}]"
                                );
                            }
                            assert_eq!(
                                mp.radii[k].to_bits(),
                                ms.radii[k].to_bits(),
                                "pair ({i},{j}) {tag} tick {tick} radii[{k}]"
                            );
                        }
                        let rc_s = ms.cache.as_deref().unwrap().last_rot;
                        let rc_p = mp.cache.as_deref().unwrap().last_rot;
                        for r in 0..3 {
                            for c in 0..3 {
                                assert_eq!(
                                    rc_p[r][c].to_bits(),
                                    rc_s[r][c].to_bits(),
                                    "pair ({i},{j}) {tag} tick {tick} rot[{r}][{c}]"
                                );
                            }
                        }
                        let cr_s = ms.cached_rot.expect("scalar cached_rot populated");
                        let cr_p = mp.cached_rot.expect("pair cached_rot populated");
                        for r in 0..3 {
                            for c in 0..3 {
                                assert_eq!(
                                    cr_p[r][c].to_bits(),
                                    cr_s[r][c].to_bits(),
                                    "pair ({i},{j}) {tag} tick {tick} cached_rot[{r}][{c}]"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(tested_pairs >= 6, "expected >=6 matched fixture pairs, got {tested_pairs}");
        assert!(tested_webbed_pairs >= 1, "expected >=1 webbed pair, got {tested_webbed_pairs}");
        assert!(
            tested_same_topo_webbed >= 1,
            "expected >=1 same-topo webbed pair, got {tested_same_topo_webbed}"
        );
        assert!(
            tested_same_topo_noweb >= 1,
            "expected >=1 same-topo no-web pair, got {tested_same_topo_noweb}"
        );
    }

    #[test]
    fn pelagic_pair_pass4_mixed_topo_degenerate_web_and_local_cold_match_scalar() {
        let assert_pair_bit_exact = |label: &str,
                                     g0: &Graph,
                                     g1: &Graph,
                                     mut m0_init: Mechanics,
                                     mut m1_init: Mechanics,
                                     cpg0: [f64; 8],
                                     cpg1: [f64; 8],
                                     ticks: usize| {
            let mut env0 = fluid_env(1025.0, 1e-3, [0.04, -0.02, 0.0]);
            env0.sea_level_m = 0.0;
            env0.ground_z_m = -6.0;
            env0.gravity_ms2 = 9.81;
            let mut env1 = fluid_env(1025.0, 9e-4, [-0.03, 0.05, 0.0]);
            env1.sea_level_m = 0.0;
            env1.ground_z_m = -6.5;
            env1.gravity_ms2 = 9.81;

            let n0 = m0_init.pos.len().min(g0.nodes.len()).min(MAX_NODES);
            let n1 = m1_init.pos.len().min(g1.nodes.len()).min(MAX_NODES);
            m0_init.ensure_cache(g0, n0);
            m1_init.ensure_cache(g1, n1);

            let mut s0 = m0_init.clone();
            let mut s1 = m1_init.clone();
            let mut p0 = m0_init;
            let mut p1 = m1_init;

            for tick in 0..ticks {
                let phase = 0.19 * tick as f64;
                let mut a0 = cpg0;
                let mut a1 = cpg1;
                for k in 0..8 {
                    a0[k] = (cpg0[k] * libm::cos(phase) + 0.07 * k as f64 * libm::sin(phase))
                        .clamp(-1.0, 1.0);
                    a1[k] = (cpg1[k] * libm::cos(phase + 0.7) - 0.06 * k as f64 * libm::sin(phase))
                        .clamp(-1.0, 1.0);
                }
                let rs0 = s0.step_3d_driven_cpg_bounds(g0, &a0, 0.8, 0.12, &env0);
                let rs1 = s1.step_3d_driven_cpg_bounds(g1, &a1, 0.75, -0.15, &env1);
                let (rp0, rp1) = Mechanics::step_3d_pelagic_pair_cpg_bounds_prevalidated(
                    &mut p0, &mut p1, g0, g1, &a0, 0.8, 0.12, &env0, &a1, 0.75, -0.15, &env1,
                );
                for (rs, rp, ms, mp, tag) in [
                    (rs0, rp0, &s0, &p0, "lane0"),
                    (rs1, rp1, &s1, &p1, "lane1"),
                ] {
                    for d in 0..3 {
                        assert_eq!(rp.0[d].to_bits(), rs.0[d].to_bits(), "{label} {tag} t={tick} delta[{d}]");
                    }
                    assert_eq!(rp.1.map(f64::to_bits), rs.1.map(f64::to_bits), "{label} {tag} t={tick} yaw");
                    assert_eq!(rp.2.to_bits(), rs.2.to_bits(), "{label} {tag} t={tick} fwd");
                    assert_eq!(rp.3.to_bits(), rs.3.to_bits(), "{label} {tag} t={tick} z_lo");
                    assert_eq!(rp.4.to_bits(), rs.4.to_bits(), "{label} {tag} t={tick} z_hi");
                    assert_eq!(
                        mp.last_contact_normal_n.to_bits(),
                        ms.last_contact_normal_n.to_bits(),
                        "{label} {tag} t={tick} normal"
                    );
                    assert_eq!(
                        mp.last_buoyancy_n.to_bits(),
                        ms.last_buoyancy_n.to_bits(),
                        "{label} {tag} t={tick} buoy"
                    );
                    assert_eq!(mp.pos.len(), ms.pos.len());
                    for k in 0..mp.pos.len() {
                        for d in 0..3 {
                            assert_eq!(
                                mp.pos[k][d].to_bits(),
                                ms.pos[k][d].to_bits(),
                                "{label} {tag} t={tick} pos[{k}][{d}]"
                            );
                            assert_eq!(
                                mp.velocity[k][d].to_bits(),
                                ms.velocity[k][d].to_bits(),
                                "{label} {tag} t={tick} vel[{k}][{d}]"
                            );
                        }
                        assert_eq!(
                            mp.radii[k].to_bits(),
                            ms.radii[k].to_bits(),
                            "{label} {tag} t={tick} radii[{k}]"
                        );
                    }
                    let rc_s = ms.cache.as_deref().unwrap().last_rot;
                    let rc_p = mp.cache.as_deref().unwrap().last_rot;
                    for r in 0..3 {
                        for c in 0..3 {
                            assert_eq!(
                                rc_p[r][c].to_bits(),
                                rc_s[r][c].to_bits(),
                                "{label} {tag} t={tick} rot[{r}][{c}]"
                            );
                        }
                    }
                    assert_eq!(
                        mp.cached_rot.map(|m| m.map(|r| r.map(f64::to_bits))),
                        ms.cached_rot.map(|m| m.map(|r| r.map(f64::to_bits))),
                        "{label} {tag} t={tick} cached_rot"
                    );
                }
            }
        };

        let make_n_node = |g: &Graph, n: usize, pos: [f64; 3], yaw: f64| -> Mechanics {
            let mut m = Mechanics::default();
            m.swim_pitched = rest_body_axis(g, n)[2].abs() > 0.5;
            for _ in 0..n {
                m.append_with_yaw(g, [0.0; 3], yaw);
            }
            let c = m.center();
            m.translate([pos[0] - c[0], pos[1] - c[1], pos[2] - c[2]]);
            m
        };
        let cpg0: [f64; 8] = std::array::from_fn(|k| libm::sin(0.41 + 0.55 * k as f64));
        let cpg1: [f64; 8] = std::array::from_fn(|k| libm::cos(0.63 + 0.47 * k as f64));

        // 1. Mixed-topology broad-key pair (`SAME_TOPO = false`): same `pair_key_base`, distinct `topo_sig`.
        let g_lin = chain_graph(4);
        let mut g_perm = g_lin.clone();
        g_perm.nodes[1].rest = [0.030, 0.0, 0.0];
        g_perm.nodes[1].parent = Some(2);
        g_perm.nodes[1].level = 2;
        g_perm.nodes[2].rest = [0.015, 0.0, 0.0];
        g_perm.nodes[2].parent = Some(0);
        g_perm.nodes[2].level = 1;
        g_perm.nodes[3].parent = Some(1);
        g_perm.edges = vec![[0, 2], [2, 1], [1, 3]];
        let mut m_lin = make_n_node(&g_lin, 4, [0.1, -0.05, -2.2], 0.25);
        let mut m_perm = make_n_node(&g_perm, 4, [-0.15, 0.08, -2.7], -0.45);
        let k_lin = m_lin.pelagic_pair_keys(&g_lin, 4, -6.0, 0.0).unwrap();
        let k_perm = m_perm.pelagic_pair_keys(&g_perm, 4, -6.5, 0.0).unwrap();
        assert_eq!(k_lin.0, k_perm.0, "expected matching broad pair_key_base");
        assert_ne!(k_lin.1, k_perm.1, "expected distinct topo_sig for permuted topology");
        assert_pair_bit_exact("mixed_topo_noweb", &g_lin, &g_perm, m_lin, m_perm, cpg0, cpg1, 12);

        // 2. Degenerate zero-area web triangle in lane 0 only (`HAS_WEBS = true, SAME_TOPO = true`).
        let fixtures = eight_form_fixtures();
        let (g_web, mut m_web0, m_web1) = fixtures
            .iter()
            .find_map(|(_, genome)| {
                let g = develop(genome, 1.0, 0.0);
                let n = g.nodes.len().min(6);
                let mut ma = make_n_node(&g, n, [0.05, 0.02, -2.5], 0.15);
                let mut mb = make_n_node(&g, n, [-0.08, -0.04, -2.9], 1.10);
                let ka = ma.pelagic_pair_keys(&g, n, -6.0, 0.0)?;
                let kb = mb.pelagic_pair_keys(&g, n, -6.5, 0.0)?;
                if ka == kb && (ka.0 & (1 << 8)) != 0 && !g.webs.is_empty() {
                    Some((g, ma, mb))
                } else {
                    None
                }
            })
            .expect("expected a webbed form fixture with matching same-topo keys");
        let n_web = g_web.nodes.len().min(6);
        let [wa, wb, _wc] = g_web
            .webs
            .iter()
            .copied()
            .find(|&[a, b, c]| {
                usize::from(a) < n_web && usize::from(b) < n_web && usize::from(c) < n_web
            })
            .expect("webbed fixture should have an in-bounds web triangle");
        m_web0.pos[usize::from(wb)] = m_web0.pos[usize::from(wa)];
        m_web0.velocity[usize::from(wb)] = m_web0.velocity[usize::from(wa)];
        assert_pair_bit_exact(
            "degenerate_web_lane0",
            &g_web,
            &g_web,
            m_web0,
            m_web1,
            cpg0,
            cpg1,
            8,
        );

        // 3. Mixed-lane local cold edge/hinge fallback (`l2 == 0` & `u2 == 0` in lane 0 only).
        let mut m_cold0 = make_n_node(&g_lin, 4, [0.0, 0.0, -2.5], 0.0);
        let m_cold1 = make_n_node(&g_lin, 4, [0.2, 0.1, -2.8], 0.9);
        m_cold0.pos[1] = m_cold0.pos[0];
        m_cold0.velocity[1] = m_cold0.velocity[0];
        assert_pair_bit_exact(
            "local_cold_edge_hinge_noweb",
            &g_lin,
            &g_lin,
            m_cold0,
            m_cold1,
            cpg0,
            cpg1,
            8,
        );

        let mut m_web_cold0 = make_n_node(&g_web, n_web, [0.0, -0.05, -2.4], 0.3);
        let m_web_cold1 = make_n_node(&g_web, n_web, [-0.1, 0.06, -2.6], 1.4);
        let p_parent = usize::from(g_web.nodes[1].parent.unwrap_or(0));
        m_web_cold0.pos[1] = m_web_cold0.pos[p_parent];
        m_web_cold0.velocity[1] = m_web_cold0.velocity[p_parent];
        assert_pair_bit_exact(
            "local_cold_edge_hinge_web",
            &g_web,
            &g_web,
            m_web_cold0,
            m_web_cold1,
            cpg0,
            cpg1,
            8,
        );

        // 4. Explicit OOP hinge (`oop == 1`, `oop == 2`, `oop == 3`) + `cap_hinge_step_x2` + matched struts.
        let mut g_oop = chain_graph(4);
        g_oop.nodes[3].rest = [0.045, 0.0, 0.008];
        let mut m_oop0 = make_n_node(&g_oop, 4, [0.05, 0.02, -2.5], 0.0);
        m_oop0.ensure_cache(&g_oop, 4);
        // Set `bh_dot_n` ~ 0 with `w2 < 0.02 * u2v2` on hinge `(0, 1, 2)` by a small z-offset at node 2.
        m_oop0.pos[2][2] += 0.0005;
        let m_oop_norm = make_n_node(&g_oop, 4, [-0.1, 0.04, -2.8], 0.5);
        assert_pair_bit_exact("oop_lane0_only", &g_oop, &g_oop, m_oop0.clone(), m_oop_norm.clone(), cpg0, cpg1, 8);
        assert_pair_bit_exact("oop_lane1_only", &g_oop, &g_oop, m_oop_norm, m_oop0.clone(), cpg0, cpg1, 8);
        let mut m_oop1 = m_oop0.clone();
        m_oop1.translate([-0.12, 0.08, -0.3]);
        assert_pair_bit_exact("oop_both_lanes", &g_oop, &g_oop, m_oop0, m_oop1, cpg0, cpg1, 8);

        let mut g_strut = chain_graph(4);
        g_strut.edges.push([0, 2]);
        let mut m_str0 = make_n_node(&g_strut, 4, [0.0, 0.0, -2.4], 0.1);
        let mut m_str1 = make_n_node(&g_strut, 4, [0.2, -0.1, -2.6], 1.2);
        m_str0.ensure_cache(&g_strut, 4);
        m_str1.ensure_cache(&g_strut, 4);
        assert!(!m_str0.cache.as_deref().unwrap().struts_slice().is_empty());
        assert_pair_bit_exact("matched_struts_noweb", &g_strut, &g_strut, m_str0, m_str1, cpg0, cpg1, 10);

        let mut m_wstr0 = make_n_node(&g_web, n_web, [0.02, 0.03, -2.4], 0.2);
        let mut m_wstr1 = make_n_node(&g_web, n_web, [-0.04, -0.02, -2.7], 1.1);
        m_wstr0.ensure_cache(&g_web, n_web);
        m_wstr1.ensure_cache(&g_web, n_web);
        assert_pair_bit_exact("matched_struts_web", &g_web, &g_web, m_wstr0, m_wstr1, cpg0, cpg1, 10);
    }

    #[test]
    fn pelagic_pair_incompatible_fallback_and_nan_guards_match_scalar() {
        let fixtures = eight_form_fixtures();
        let g0 = develop(&fixtures[0].1, 1.0, 0.0);
        let g1 = develop(&fixtures[3].1, 1.0, 0.0);
        let build = |g: &Graph, n: usize, z: f64| -> Mechanics {
            let mut m = Mechanics::default();
            m.swim_pitched = rest_body_axis(g, n)[2].abs() > 0.5;
            for _ in 0..n {
                m.append_with_yaw(g, [0.0; 3], 0.25);
            }
            let c = m.center();
            m.translate([-c[0], -c[1], z - c[2]]);
            m
        };

        // 1. NaN depth / sea-level / ground admission must be rejected (`None`).
        let n0 = g0.nodes.len().min(6);
        let mut m_nan = build(&g0, n0, -1.8);
        assert!(m_nan.pelagic_pair_key(&g0, n0, -5.0, 0.0).is_some());
        assert!(m_nan.pelagic_pair_key(&g0, n0, -5.0, f64::NAN).is_none());
        assert!(m_nan.pelagic_pair_key(&g0, n0, f64::NAN, 0.0).is_none());
        m_nan.pos[0][2] = f64::NAN;
        assert!(m_nan.pelagic_pair_key(&g0, n0, -5.0, 0.0).is_none());

        // 2. Incompatible pairs (different graphs/node counts, None caches, ground_mu > 0, gravity = NaN)
        //    must fall back to exact per-organism scalar `step_3d_driven_cpg_bounds(g_k, ...)`.
        let n1 = g1.nodes.len().min(6);
        let cpg0 = [0.4, -0.3, 0.5, -0.2, 0.1, -0.4, 0.3, -0.1];
        let cpg1 = [-0.2, 0.5, -0.4, 0.3, -0.1, 0.2, -0.3, 0.4];
        let mut base_env0 = fluid_env(1025.0, 1e-3, [0.03, -0.02, 0.0]);
        base_env0.sea_level_m = 0.0;
        base_env0.ground_z_m = -5.0;
        base_env0.gravity_ms2 = 9.81;
        let mut base_env1 = base_env0;
        base_env1.ground_mu = 0.2;

        for (init_cache, env0, env1) in [
            (false, base_env0, base_env1),
            (true, base_env0, base_env1),
            (
                true,
                StepEnv { gravity_ms2: f64::NAN, ..base_env0 },
                StepEnv { gravity_ms2: 0.0, ..base_env0 },
            ),
        ] {
            let mut s0 = build(&g0, n0, -1.8);
            let mut s1 = build(&g1, n1, -1.5);
            let mut p0 = s0.clone();
            let mut p1 = s1.clone();
            if init_cache {
                p0.ensure_cache(&g0, n0);
                p1.ensure_cache(&g1, n1);
            }
            let rs0 = s0.step_3d_driven_cpg_bounds(&g0, &cpg0, 0.8, 0.15, &env0);
            let rs1 = s1.step_3d_driven_cpg_bounds(&g1, &cpg1, 0.7, -0.12, &env1);
            let (rp0, rp1) = Mechanics::step_3d_pelagic_pair_cpg_bounds(
                &mut p0, &mut p1, &g0, &g1, &cpg0, 0.8, 0.15, &env0, &cpg1, 0.7, -0.12, &env1,
            );
            for (rs, rp, ms, mp) in [(rs0, rp0, &s0, &p0), (rs1, rp1, &s1, &p1)] {
                for d in 0..3 {
                    assert_eq!(rp.0[d].to_bits(), rs.0[d].to_bits());
                }
                assert_eq!(rp.1.map(f64::to_bits), rs.1.map(f64::to_bits));
                assert_eq!(mp.pos.len(), ms.pos.len());
                for k in 0..ms.pos.len() {
                    for d in 0..3 {
                        assert_eq!(mp.pos[k][d].to_bits(), ms.pos[k][d].to_bits());
                        assert_eq!(mp.velocity[k][d].to_bits(), ms.velocity[k][d].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn calibrate_intrinsic_axes_uses_symmetric_turn_probes() {
        let mut g_pos = crate::development::anguilliform_swimmer_fixture();
        // Give a clean curved dorsal/lateral chirality so turning has non-zero response, plus mirror.
        let mut g_left = crate::development::develop(&g_pos, 1.0, 0.0);
        for (i, node) in g_left.nodes.iter_mut().enumerate() {
            if i >= 2 {
                node.rest[1] += 0.002 * (i as f64);
            }
        }
        g_left.revision = 9001;
        let mut g_right = g_left.clone();
        for node in &mut g_right.nodes {
            node.rest[1] = -node.rest[1];
        }
        g_right.revision = 9002;
        let _ = &mut g_pos;

        let still_env = StepEnv {
            water: MediumProps::water(),
            air: MediumProps::vacuum(),
            sea_level_m: 1e6,
            ground_z_m: -1e6,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        for g in [&g_left, &g_right] {
            let n = g.nodes.len().min(MAX_NODES);
            let mut base = Mechanics::from_graph(g, [0.0; 3]);
            base.swim_pitched = rest_body_axis(g, n)[2].abs() > 0.5;
            base.ensure_cache(g, n);
            let ts = base.cache.as_deref().unwrap().turn_sign;
            assert!(ts == 1.0 || ts == -1.0);

            let run_24 = |turn_cmd: f64| -> f64 {
                let mut m = Mechanics::from_graph(g, [0.0; 3]);
                m.swim_pitched = rest_body_axis(g, n)[2].abs() > 0.5;
                m.ensure_cache(g, n);
                let mut cpg = crate::brain::SegmentCpg::default();
                let mut prev = 0.0;
                let mut unwrapped = 0.0;
                for _ in 0..24 {
                    cpg.step_intero(0.85, 0.0, 1.0, DT);
                    let (_, yaw_opt, _) = m.step_3d_driven_cpg(g, &cpg.outputs, 1.0, turn_cmd, &still_env);
                    if let Some(y) = yaw_opt {
                        let dy = (y - prev + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                            - std::f64::consts::PI;
                        unwrapped += dy;
                        prev = y;
                    }
                }
                unwrapped
            };
            let dy_zero = run_24(0.0);
            let dy_pos = run_24(0.3575);
            let dy_neg = run_24(-0.3575);
            assert!(dy_zero.is_finite() && dy_pos.is_finite() && dy_neg.is_finite());
            assert!(
                dy_pos <= dy_zero && dy_zero <= dy_neg && dy_pos < dy_neg,
                "turn commands must bracket zero-turn baseline (dy_pos={dy_pos} <= dy_zero={dy_zero} <= dy_neg={dy_neg}, turn_sign={ts})"
            );
        }
    }

    #[test]
    fn legged_step_invalidates_cached_rot_and_matches_walk_to_swim_restore() {
        let g_walk = crate::development::eight_form_fixtures()
            .into_iter()
            .map(|(_, g)| crate::development::develop(&g, 1.0, 0.0))
            .find(|g| g.nodes.len() >= 5 && g.nodes.iter().any(|n| n.morphogen[1].abs() > 0.25))
            .expect("multi-node legged fixture");
        let n = g_walk.nodes.len().min(MAX_NODES);
        let water_env = StepEnv {
            water: MediumProps::water(),
            air: MediumProps::vacuum(),
            sea_level_m: 1e6,
            ground_z_m: -1e6,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let mut cpg = crate::brain::SegmentCpg::default();
        let mut warm = Mechanics::from_graph(&g_walk, [0.0; 3]);
        warm.swim_pitched = rest_body_axis(&g_walk, n)[2].abs() > 0.5;
        warm.ensure_cache(&g_walk, n);
        // Warm orientation first by swimming in water.
        for _ in 0..8 {
            cpg.step_intero(0.8, 0.2, 0.8, DT);
            warm.step_3d_driven_cpg(&g_walk, &cpg.outputs, 1.0, 0.12, &water_env);
        }
        assert!(warm.cached_rot.is_some());

        // Land-walk step MUST invalidate `cached_rot` and `yaw_valid`.
        warm.step_legged_3d(&g_walk, 1.35, 0.9, 0.8, 9.81, -0.05);
        assert!(warm.cached_rot.is_none());
        assert!(!warm.cache.as_deref().unwrap().yaw_valid);

        // Simulate serialized checkpoint restore by stripping `#[serde(skip)] cache`.
        let mut restored = warm.clone();
        restored.cache = None;

        // Resume swimming in water: warm vs restored must match bit-identically.
        for _ in 0..8 {
            cpg.step_intero(0.8, -0.15, 0.8, DT);
            let rw = warm.step_3d_driven_cpg_bounds(&g_walk, &cpg.outputs, 1.0, -0.08, &water_env);
            let rr = restored.step_3d_driven_cpg_bounds(&g_walk, &cpg.outputs, 1.0, -0.08, &water_env);
            assert_eq!(rw.0.map(f64::to_bits), rr.0.map(f64::to_bits));
            assert_eq!(rw.1.map(f64::to_bits), rr.1.map(f64::to_bits));
        }
        assert_eq!(
            warm.cached_rot.map(|m| m.map(|r| r.map(f64::to_bits))),
            restored.cached_rot.map(|m| m.map(|r| r.map(f64::to_bits)))
        );
        for i in 0..n {
            for d in 0..3 {
                assert_eq!(warm.pos[i][d].to_bits(), restored.pos[i][d].to_bits());
                assert_eq!(warm.velocity[i][d].to_bits(), restored.velocity[i][d].to_bits());
            }
        }
    }

    #[test]
    fn degenerate_so3_pose_warm_and_restore_match_bit_exact() {
        let mut g = crate::development::develop(&crate::development::anguilliform_swimmer_fixture(), 1.0, 0.0);
        let n = g.nodes.len().min(MAX_NODES);
        // Set exact mass-weighted orthogonal 3D z-offsets with zero `r_x * r_z` covariance
        // so pitching +90 deg onto +Z preserves exact rest lengths while giving `r2 == 0` & `fw2 == 0`.
        let pre = Mechanics::from_graph(&g, [0.0; 3]);
        let mt = pre.total_mass();
        let rc_x: f64 = (0..n).map(|i| pre.mass[i] * g.nodes[i].rest[0]).sum::<f64>() / mt;
        let dx0 = g.nodes[0].rest[0] - rc_x;
        let dxn = g.nodes[n - 1].rest[0] - rc_x;
        let z0 = 0.015;
        let zn = -z0 * (pre.mass[0] * dx0) / (pre.mass[n - 1] * dxn);
        g.nodes[0].rest[2] += z0;
        g.nodes[n - 1].rest[2] += zn;
        g.revision += 1;

        let env = StepEnv {
            water: MediumProps::water(),
            air: MediumProps::vacuum(),
            sea_level_m: 1e6,
            ground_z_m: -1e6,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let mut warm = Mechanics::from_graph(&g, [0.0; 3]);
        warm.ensure_cache(&g, n);
        // Rigidly pitch +90 deg about the horizontal axis orthogonal to rest_fwd so `rest_fwd -> +Z`
        // while preserving all Euclidean rest lengths identically (`r2 == 0`, `fw2 == 0`).
        let rf = warm.cached_rest_forward_angle(&g);
        let cf = libm::cos(rf);
        let sf = libm::sin(rf);
        for i in 0..n {
            let p = warm.pos[i];
            let para = p[0] * cf + p[1] * sf;
            let perp = -p[0] * sf + p[1] * cf;
            let pz = p[2];
            warm.pos[i] = [(-pz) * cf - perp * sf, (-pz) * sf + perp * cf, para];
        }

        let acts = [0.0f64; crate::brain::N_CPG];
        // Step 1 establishes degenerate pose `cached_rot` and `last_cy/last_sy` on warm path.
        let r0 = warm.step_3d_driven_cpg_bounds(&g, &acts, 0.0, 0.0, &env);
        assert!(r0.1.is_none(), "degenerate vertical pose should return yaw=None, got {:?}", r0.1);
        assert!(warm.cached_rot.is_some());

        let mut restored = warm.clone();
        restored.cache = None;

        // Warm step vs checkpoint-restored step from the exact degenerate pose must match bit-identically.
        let rw = warm.step_3d_driven_cpg_bounds(&g, &acts, 0.1, 0.05, &env);
        let rr = restored.step_3d_driven_cpg_bounds(&g, &acts, 0.1, 0.05, &env);
        assert_eq!(rw.0.map(f64::to_bits), rr.0.map(f64::to_bits));
        assert_eq!(rw.1.map(f64::to_bits), rr.1.map(f64::to_bits));
        assert_eq!(
            warm.cache.as_deref().unwrap().last_yaw.map(f64::to_bits),
            restored.cache.as_deref().unwrap().last_yaw.map(f64::to_bits)
        );
        assert_eq!(
            warm.cached_rot.map(|m| m.map(|r| r.map(f64::to_bits))),
            restored.cached_rot.map(|m| m.map(|r| r.map(f64::to_bits)))
        );
    }

    #[test]
    fn calibration_geom_key_distinguishes_rest_axis() {
        let g0 = crate::development::develop(&crate::development::anguilliform_swimmer_fixture(), 1.0, 0.0);
        let mut g1 = g0.clone();
        g1.nodes[0].axis = [
            g0.nodes[0].axis[0] + 0.5,
            g0.nodes[0].axis[1] - 0.3,
            g0.nodes[0].axis[2] + 0.4,
        ];
        let n = g0.nodes.len().min(MAX_NODES);
        let mut m0 = Mechanics::from_graph(&g0, [0.0; 3]);
        let mut m1 = Mechanics::from_graph(&g1, [0.0; 3]);
        m0.ensure_cache(&g0, n);
        m1.ensure_cache(&g1, n);
        let k0 = calibration_geom_key(&g0, n, false, m0.cache.as_deref().unwrap());
        let k1 = calibration_geom_key(&g1, n, false, m1.cache.as_deref().unwrap());
        assert_ne!(k0, k1, "calibration_geom_key must include rest_axis");
    }

    #[test]
    fn so3_degenerate_near_vertical_seed_preserves_orthogonality_and_det_one() {
        let cov_diag: Mat3 = [[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.03]];
        let cov_skew: Mat3 = [[0.012, -0.004, 0.009], [0.003, 0.015, -0.006], [-0.008, 0.005, 0.02]];
        let half_sqrt3 = libm::sqrt(0.75);
        for cov in [cov_diag, cov_skew] {
            for &(sy_x, sy_y) in &[(half_sqrt3, 0.0), (0.0, 0.0), (0.5, 0.5), (-0.75, 0.25)] {
                let r = extract_so3_rotation(&cov, sy_x, sy_y);
                let mut max_ortho_err = 0.0f64;
                for i in 0..3 {
                    for j in 0..3 {
                        let dot_ij = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
                        let target = if i == j { 1.0 } else { 0.0 };
                        max_ortho_err = max_ortho_err.max((dot_ij - target).abs());
                    }
                }
                let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
                    - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
                    + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
                assert!(max_ortho_err < 1e-11, "R^T R != I: max_err={max_ortho_err} seed=({sy_x},{sy_y})");
                assert!((det - 1.0).abs() < 1e-11, "det(R) != 1: det={det} seed=({sy_x},{sy_y})");
            }
        }
    }

    #[test]
    fn pitched_legged_walk_to_swim_forward_and_restore_parity() {
        let mut g = crate::development::develop(
            &crate::development::eight_form_fixtures()[5].1,
            1.0,
            0.0,
        );
        let n = g.nodes.len().min(MAX_NODES);
        for node in &mut g.nodes {
            node.rest = [node.rest[1], node.rest[2], node.rest[0]];
            node.axis = [node.axis[1], node.axis[2], node.axis[0]];
        }
        g.revision += 77;
        assert!(rest_body_axis(&g, n)[2].abs() > 0.5, "expected pitched Z rest axis");

        let mut warm = Mechanics::default();
        warm.swim_pitched = true;
        for _ in 0..n {
            warm.append(&g, [0.0; 3]);
        }
        warm.ensure_cache(&g, n);
        let rf = warm.cached_rest_forward_angle(&g);
        let z_floor = warm
            .pos
            .iter()
            .zip(warm.radii.iter())
            .map(|(p, &r)| p[2] - r)
            .fold(f64::INFINITY, f64::min);
        let c0 = warm.center();
        let mut min_trunk_z = f64::INFINITY;
        for step in 0..96 {
            let phase = std::f64::consts::TAU * 1.2 * (step as f64) * DT;
            warm.step_legged_3d(&g, phase, 0.85, 0.8, 9.81, z_floor);
            for i in 0..n {
                if g.nodes[i].morphogen[1].abs() < 0.15 {
                    min_trunk_z = min_trunk_z.min(warm.pos[i][2]);
                }
            }
        }
        let body_len = warm.cache.as_deref().unwrap().legged.as_deref().unwrap().body_len;
        let c1 = warm.center();
        let fwd_disp = (c1[0] - c0[0]) * libm::cos(rf) + (c1[1] - c0[1]) * libm::sin(rf);
        assert!(fwd_disp > 0.25 * body_len, "pitched walker must advance along +rest_fwd, got {fwd_disp} (body_len={body_len})");
        assert!(
            min_trunk_z > z_floor + 0.01,
            "pitched walker collapsed onto floor: min_trunk_z={min_trunk_z} z_floor={z_floor}"
        );

        // Verify forward robustness against asymmetric +/-5% node-mass perturbations.
        let mut pert = Mechanics::default();
        pert.swim_pitched = true;
        for _ in 0..n {
            pert.append(&g, [0.0; 3]);
        }
        for i in 0..n {
            pert.mass[i] *= if i % 2 == 0 { 1.05 } else { 0.95 };
        }
        let rf_p = pert.cached_rest_forward_angle(&g);
        let c0_p = pert.center();
        for step in 0..96 {
            let phase = std::f64::consts::TAU * 1.2 * (step as f64) * DT;
            pert.step_legged_3d(&g, phase, 0.85, 0.8, 9.81, z_floor);
        }
        let c1_p = pert.center();
        let fwd_p = (c1_p[0] - c0_p[0]) * libm::cos(rf_p) + (c1_p[1] - c0_p[1]) * libm::sin(rf_p);
        assert!(fwd_p > 0.25 * body_len, "+/-5% mass perturbation failed forward gait: {fwd_p}");
        assert!(warm.cached_rot.is_none());
        let cache = warm.cache.as_deref().unwrap();
        assert_eq!(cache.last_rot, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

        let water_env = StepEnv {
            water: MediumProps::water(),
            air: MediumProps::vacuum(),
            sea_level_m: 1e6,
            ground_z_m: -1e6,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let mut restored = warm.clone();
        restored.cache = None;
        let mut cpg = crate::brain::SegmentCpg::default();
        for _ in 0..8 {
            cpg.step_intero(0.8, 0.05, 0.8, DT);
            let rw = warm.step_3d_driven_cpg_bounds(&g, &cpg.outputs, 1.0, 0.04, &water_env);
            let rr = restored.step_3d_driven_cpg_bounds(&g, &cpg.outputs, 1.0, 0.04, &water_env);
            assert_eq!(rw.0.map(f64::to_bits), rr.0.map(f64::to_bits));
            assert_eq!(rw.1.map(f64::to_bits), rr.1.map(f64::to_bits));
        }
    }

    #[test]
    fn align_legged_upright_orients_unpermuted_walker_and_reports_exact_heading() {
        let g = crate::development::develop(
            &crate::development::eight_form_fixtures()[5].1,
            1.0,
            0.0,
        );
        let n = g.nodes.len().min(MAX_NODES);
        assert!(rest_body_axis(&g, n)[2].abs() > 0.5, "unpermuted legged fixture should be swim-pitched");
        for heading in [0.0f64, 1.23, 4.5] {
            let mut m = Mechanics::default();
            m.swim_pitched = rest_body_axis(&g, n)[2].abs() > 0.5;
            for _ in 0..n {
                m.append_with_yaw(&g, [0.0; 3], 0.0);
            }
            m.align_legged_upright(&g, heading);
            let reported = m
                .legged_world_heading(&g)
                .expect("upright legged walker must report anatomical heading");
            assert!(
                libm::sin(reported - heading).abs() < 1e-12
                    && libm::cos(reported - heading) > 1.0 - 1e-12,
                "heading mismatch: expected {heading}, got {reported}"
            );
            let z_floor = m
                .pos
                .iter()
                .zip(m.radii.iter())
                .map(|(p, &r)| p[2] - r)
                .fold(f64::INFINITY, f64::min);
            let c0 = m.center();
            for step in 0..96 {
                let phase = std::f64::consts::TAU * 1.2 * (step as f64) * DT;
                m.step_legged_3d(&g, phase, 0.85, 0.78, 9.81, z_floor);
            }
            let c1 = m.center();
            let body_len = m.cache.as_deref().unwrap().legged.as_deref().unwrap().body_len;
            let fwd_disp =
                (c1[0] - c0[0]) * libm::cos(heading) + (c1[1] - c0[1]) * libm::sin(heading);
            assert!(
                fwd_disp > 0.25 * body_len,
                "upright unpermuted walker failed to walk along heading {heading}: disp={fwd_disp} body_len={body_len}"
            );
        }
    }

    #[test]
    fn extract_so3_rotation_x2_matches_scalar_across_flip_and_early_branches() {
        let cov_aligned: Mat3 = [[0.012, -0.002, 0.0005], [0.002, 0.014, 0.0004], [-0.0003, 0.0002, 0.018]];
        let cov_flipped: Mat3 = [[-0.0008, 0.011, 0.001], [0.012, 0.0009, -0.0014], [-0.0015, 0.0007, -0.019]];
        let cov_diag: Mat3 = [[0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.02]];
        // Triggers `w_len2 > 1.0` on a subset of seeds while passing `b0_ok` so `cayley_scale_x2`
        // exercises `gt1.movemask() in {0, 1, 2, 3}` across paired combinations.
        let cov_large: Mat3 = [[0.003, -0.012, 0.014], [0.012, 0.003, 0.012], [-0.014, -0.012, 0.003]];
        // Include slightly unnormalized planar seeds (1-2 ULP off unit norm) so single-vs-double normalization is stressed.
        let seeds = [
            (-0.072324545802696, 0.997381262780421),
            (0.8098615600932477, -0.5866208828127554),
            (1.0, 0.0),
            (-0.6, 0.8 + 3e-16),
        ];
        for cov0 in [cov_aligned, cov_flipped, cov_diag, cov_large] {
            for cov1 in [cov_aligned, cov_flipped, cov_diag, cov_large] {
                for &(cy0, sy0) in &seeds {
                    for &(cy1, sy1) in &seeds {
                        let (r0_x2, r1_x2) = extract_so3_rotation_x2(&cov0, cy0, sy0, &cov1, cy1, sy1);
                        let r0_sc = extract_so3_rotation(&cov0, cy0, sy0);
                        let r1_sc = extract_so3_rotation(&cov1, cy1, sy1);
                        assert_eq!(
                            r0_x2.map(|row| row.map(f64::to_bits)),
                            r0_sc.map(|row| row.map(f64::to_bits)),
                            "lane 0 SO(3) mismatch for seeds ({cy0},{sy0}) / ({cy1},{sy1})"
                        );
                        assert_eq!(
                            r1_x2.map(|row| row.map(f64::to_bits)),
                            r1_sc.map(|row| row.map(f64::to_bits)),
                            "lane 1 SO(3) mismatch for seeds ({cy0},{sy0}) / ({cy1},{sy1})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn calibrate_intrinsic_axes_phase_pair_rest_fwd_and_turn_sign_polarity() {
        let mut g_het4 = crate::development::anguilliform_swimmer_fixture();
        g_het4.loci.retain(|l| l.innovation < 2);
        g_het4.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 0, -4500];
        g_het4.loci[1].weights[4] = -6000;
        let graph4 = crate::development::develop(&g_het4, 1.0, 0.0);
        assert_eq!(graph4.nodes.len(), 4);

        let mut g_het5 = g_het4.clone();
        g_het5.loci[0].weights[6] = 1800;
        let graph5 = crate::development::develop(&g_het5, 1.0, 0.0);
        let graph5_adult = crate::development::develop(&g_het5, 0.8, 0.2);
        let graph5_dark = crate::development::develop(&g_het5, 0.0, 0.0);
        assert_eq!(graph5.nodes.len(), 5, "5-node template must develop 5 nodes at (1.0, 0.0)");
        assert_eq!(
            graph5_adult.nodes.len(),
            5,
            "5-node template must develop 5 nodes at (0.8, 0.2)"
        );
        assert_eq!(
            graph5_dark.nodes.len(),
            5,
            "5-node template must develop 5 nodes at (0.0, 0.0)"
        );

        let graph8 = crate::development::develop(
            &crate::development::anguilliform_swimmer_fixture(),
            1.0,
            0.0,
        );
        assert!(graph8.nodes.len() >= 8);
        let mut graph3 = graph8.clone();
        graph3.nodes.truncate(3);
        graph3.edges.retain(|&[u, v]| usize::from(u) < 3 && usize::from(v) < 3);
        graph3.webs.retain(|&[a, b, c]| usize::from(a) < 3 && usize::from(b) < 3 && usize::from(c) < 3);
        graph3.revision += 103;

        // 1. Phase-paired Step 1 must keep symmetric midline 3-node rest_fwd along +-X and lat_arm ~ 0.
        let mut m3 = Mechanics::from_graph(&graph3, [0.0; 3]);
        m3.swim_pitched = rest_body_axis(&graph3, 3)[2].abs() > 0.5;
        m3.ensure_cache(&graph3, 3);
        let c3 = m3.cache.as_deref().unwrap();
        assert!(
            libm::sin(c3.rest_fwd).abs() < 1e-3,
            "chain_3node rest_fwd={} rad polluted by lateral wobble",
            c3.rest_fwd
        );
        for (hi, hm) in c3.hinge_meta_slice().iter().enumerate() {
            assert!(
                hm.lat_arm.abs() < 1e-3,
                "chain_3node hinge {hi} lat_arm={} should be ~0",
                hm.lat_arm
            );
        }

        let still_env = StepEnv {
            water: MediumProps::water(),
            air: MediumProps::vacuum(),
            sea_level_m: 1e6,
            ground_z_m: -1e6,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let bed_env = StepEnv {
            water: MediumProps::water(),
            air: MediumProps::vacuum(),
            sea_level_m: 0.0,
            ground_z_m: -3.0,
            ground_mu: 0.0,
            gravity_ms2: 9.81,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let probe_turn = 0.3575 * 0.85;

        let measure_yaw = |g: &Graph, env: &StepEnv, z_off: f64, turn_cmd: f64, phase0: f64| -> (f64, f64) {
            let n = g.nodes.len().min(MAX_NODES);
            let mut m = Mechanics::from_graph(g, [0.0, 0.0, z_off]);
            m.swim_pitched = rest_body_axis(g, n)[2].abs() > 0.5;
            m.ensure_cache(g, n);
            let mut cpg = crate::brain::SegmentCpg::default();
            cpg.phase = phase0;
            let mut prev = 0.0;
            let mut primed = false;
            let mut yaw_24 = 0.0;
            let mut yaw_64 = 0.0;
            for step_idx in 0..64 {
                cpg.step_intero(0.8, 0.0, 0.5, DT);
                let (_, yaw_opt, _) = m.step_3d_driven_cpg(g, &cpg.outputs, 0.85, turn_cmd, env);
                if let Some(y) = yaw_opt {
                    if primed && step_idx >= 8 {
                        let dy = (y - prev + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                            - std::f64::consts::PI;
                        if step_idx < 24 {
                            yaw_24 += dy;
                        }
                        yaw_64 += dy;
                    }
                    prev = y;
                    primed = true;
                } else {
                    primed = false;
                }
            }
            (yaw_24, yaw_64)
        };

        // 2. Calibrated turn_sign must give CW (+turn) / CCW (-turn) polarity and mirror symmetry
        //    in still_env for 4-node, 5-node, and 8-node swimmers, AND on the seabed for 5-node and 8-node.
        //    Check ticks 8..24 (the exact calibration horizon, pre-3D-buckling planar regime) at 1e-4,
        //    and 8..64 for sustained CW/CCW turning authority and bed mirror symmetry.
        for (label, g, check_bed) in [
            ("het4", &graph4, false),
            ("het5", &graph5, true),
            ("chain8", &graph8, true),
        ] {
            let (yp0_24, yp0) = measure_yaw(g, &still_env, 0.0, probe_turn, 0.0);
            let (ypp_24, ypp) = measure_yaw(g, &still_env, 0.0, probe_turn, std::f64::consts::PI);
            let (y00_24, y00) = measure_yaw(g, &still_env, 0.0, 0.0, 0.0);
            let (y0p_24, y0p) = measure_yaw(g, &still_env, 0.0, 0.0, std::f64::consts::PI);
            let (yn0_24, yn0) = measure_yaw(g, &still_env, 0.0, -probe_turn, 0.0);
            let (ynp_24, ynp) = measure_yaw(g, &still_env, 0.0, -probe_turn, std::f64::consts::PI);
            let avg_pos_24 = 0.5 * (yp0_24 + ypp_24);
            let avg_neg_24 = 0.5 * (yn0_24 + ynp_24);
            let avg_pos = 0.5 * (yp0 + ypp);
            let avg_neg = 0.5 * (yn0 + ynp);
            assert!(
                avg_pos_24 < -0.01 && avg_neg_24 > 0.01 && avg_pos < -0.05 && avg_neg > 0.05,
                "{label} still_env wrong polarity: 24=({avg_pos_24},{avg_neg_24}) 64=({avg_pos},{avg_neg})"
            );
            assert!(
                (yp0_24 + ynp_24).abs() < 1e-4 && (y00_24 + y0p_24).abs() < 1e-4,
                "{label} still_env 8..24 mirror symmetry broken: yp0={yp0_24} ynp={ynp_24} y00={y00_24} y0p={y0p_24}"
            );
            let drift_pos_tol = if label == "chain8" { 0.50 } else { 0.08 };
            let drift_zero_tol = if label == "chain8" { 0.25 } else { 0.05 };
            assert!(
                (yp0 + ynp).abs() < drift_pos_tol && (y00 + y0p).abs() < drift_zero_tol,
                "{label} still_env 8..64 drift too large: yp0={yp0} ynp={ynp} y00={y00} y0p={y0p}"
            );

            if check_bed {
                let (_, bp0) = measure_yaw(g, &bed_env, -2.98, probe_turn, 0.0);
                let (_, bpp) = measure_yaw(g, &bed_env, -2.98, probe_turn, std::f64::consts::PI);
                let (_, b00) = measure_yaw(g, &bed_env, -2.98, 0.0, 0.0);
                let (_, b0p) = measure_yaw(g, &bed_env, -2.98, 0.0, std::f64::consts::PI);
                let (_, bn0) = measure_yaw(g, &bed_env, -2.98, -probe_turn, 0.0);
                let (_, bnp) = measure_yaw(g, &bed_env, -2.98, -probe_turn, std::f64::consts::PI);
                let b_avg_pos = 0.5 * (bp0 + bpp);
                let b_avg_neg = 0.5 * (bn0 + bnp);
                assert!(
                    b_avg_pos < -0.5 && b_avg_neg > 0.5,
                    "{label} bed_env wrong polarity/magnitude: pos={b_avg_pos} neg={b_avg_neg}"
                );
                let bed_pos_tol = if label == "chain8" { 0.50 } else { 2e-2 };
                let bed_zero_tol = if label == "chain8" { 0.05 } else { 2e-2 };
                assert!(
                    (bp0 + bnp).abs() < bed_pos_tol && (b00 + b0p).abs() < bed_zero_tol,
                    "{label} bed_env mirror symmetry broken: bp0={bp0} bnp={bnp} b00={b00} b0p={b0p}"
                );
            }
        }

        // 3. Ontogenetic growth n = 1 -> 2 -> 3 -> 4 -> 5 calibration and repeated lookup determinism.
        let mut m_grow = Mechanics::default();
        m_grow.swim_pitched = rest_body_axis(&graph5, graph5.nodes.len())[2].abs() > 0.5;
        let mut rf_ts_by_n = Vec::new();
        for k in 1..=5usize {
            m_grow.append_with_yaw(&graph5, [0.0; 3], 0.0);
            m_grow.ensure_cache(&graph5, k);
            let c = m_grow.cache.as_deref().unwrap();
            assert!(c.rest_fwd.is_finite() && c.turn_sign.is_finite());
            rf_ts_by_n.push((k, c.rest_fwd.to_bits(), c.turn_sign.to_bits()));
        }
        // Repeated lookup at n=5 (hitting L1/L2) must return bit-identical (rest_fwd, turn_sign).
        let mut m_repeat = Mechanics::from_graph(&graph5, [0.0; 3]);
        m_repeat.swim_pitched = m_grow.swim_pitched;
        m_repeat.ensure_cache(&graph5, 5);
        let c5_grow = m_grow.cache.as_deref().unwrap();
        let c5_rep = m_repeat.cache.as_deref().unwrap();
        assert_eq!(c5_grow.rest_fwd.to_bits(), c5_rep.rest_fwd.to_bits());
        assert_eq!(c5_grow.turn_sign.to_bits(), c5_rep.turn_sign.to_bits());
        assert_eq!(rf_ts_by_n.len(), 5);
    }

    #[test]
    fn projected_plane_signed_motor_prevents_z_buckling_conserves_vacuum_l_and_matches_simd() {
        let mut g_het5 = crate::development::anguilliform_swimmer_fixture();
        g_het5.loci.retain(|l| l.innovation < 2);
        g_het5.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 1800, -4500];
        g_het5.loci[1].weights[4] = -6000;
        let make_hydro = |mut g: Graph| -> Graph {
            for nd in &mut g.nodes {
                nd.tissue = [0.0; crate::development::TISSUE_COUNT];
                nd.tissue[tissue::HYDRO] = 1.0;
                nd.mineral = 0.0;
            }
            g.revision = g.revision.wrapping_add(17);
            g
        };
        let het5 = make_hydro(crate::development::develop(&g_het5, 1.0, 0.0));
        let chain8 = make_hydro(chain_graph(8));
        assert_eq!(het5.nodes.len(), 5);
        assert_eq!(chain8.nodes.len(), 8);

        let midwater_env = StepEnv {
            water: MediumProps::water(),
            air: MediumProps::vacuum(),
            sea_level_m: 0.0,
            ground_z_m: -20.0,
            ground_mu: 0.0,
            gravity_ms2: 9.81,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let vacuum_env = fluid_env(0.0, 0.0, [0.0; 3]);

        let ang_mom = |m: &Mechanics| -> [f64; 3] {
            let cm = m.center();
            let mut l = [0.0f64; 3];
            for i in 0..m.pos.len() {
                let r = sub3(m.pos[i], cm);
                let p = [
                    m.mass[i] * m.velocity[i][0],
                    m.mass[i] * m.velocity[i][1],
                    m.mass[i] * m.velocity[i][2],
                ];
                let li = cross3(r, p);
                l[0] += li[0];
                l[1] += li[1];
                l[2] += li[2];
            }
            l
        };

        for (label, g) in [("het5", &het5), ("chain8", &chain8)] {
            let n = g.nodes.len();
            for &phase0 in &[0.0f64, std::f64::consts::PI] {
                for &dz_mag in &[1e-12f64, 1e-5f64] {
                    // 1. Midwater neutral buoyancy under g = 9.81 across both +-dz signs AND SIMD parity.
                    let make_perturbed = |dz: f64| -> Mechanics {
                        let mut m = Mechanics::from_graph(g, [0.0, 0.0, -5.0]);
                        m.swim_pitched = rest_body_axis(g, n)[2].abs() > 0.5;
                        m.ensure_cache(g, n);
                        m.pos[1][2] += dz;
                        if n > 2 {
                            m.pos[2][2] -= dz;
                        }
                        m
                    };
                    let mut m_sc_p = make_perturbed(dz_mag);
                    let mut m_sc_n = make_perturbed(-dz_mag);
                    let mut m_si_p = make_perturbed(dz_mag);
                    let mut m_si_n = make_perturbed(-dz_mag);
                    let mut cpg = crate::brain::SegmentCpg::default();
                    cpg.phase = phase0;
                    for tick in 0..256usize {
                        cpg.step_intero(0.8, 0.0, 0.5, DT);
                        let turn = 0.25 * libm::sin(0.07 * tick as f64);
                        m_sc_p.step_3d_driven_cpg_bounds(g, &cpg.outputs, 0.85, turn, &midwater_env);
                        m_sc_n.step_3d_driven_cpg_bounds(g, &cpg.outputs, 0.85, turn, &midwater_env);
                        Mechanics::step_3d_pelagic_pair_cpg_bounds(
                            &mut m_si_p,
                            &mut m_si_n,
                            g,
                            g,
                            &cpg.outputs,
                            0.85,
                            turn,
                            &midwater_env,
                            &cpg.outputs,
                            0.85,
                            turn,
                            &midwater_env,
                        );
                        for (tag, ms, mp) in [("pos_dz", &m_sc_p, &m_si_p), ("neg_dz", &m_sc_n, &m_si_n)] {
                            for k in 0..n {
                                for d in 0..3 {
                                    assert_eq!(
                                        ms.pos[k][d].to_bits(),
                                        mp.pos[k][d].to_bits(),
                                        "{label} {tag} phase={phase0} dz={dz_mag} tick={tick} pos[{k}][{d}] SIMD mismatch"
                                    );
                                    assert_eq!(
                                        ms.velocity[k][d].to_bits(),
                                        mp.velocity[k][d].to_bits(),
                                        "{label} {tag} phase={phase0} dz={dz_mag} tick={tick} vel[{k}][{d}] SIMD mismatch"
                                    );
                                }
                            }
                        }
                    }
                    let pitch_tol = if dz_mag > 1e-9 { 1e-3 } else { 1e-9 };
                    let com_z_tol = if dz_mag > 1e-9 { 5e-3 } else { 1e-8 };
                    for (tag, m) in [("pos_dz", &m_sc_p), ("neg_dz", &m_sc_n)] {
                        let c = m.cache.as_deref().unwrap();
                        let rot = c.last_rot;
                        let n_body = [rot[0][2], rot[1][2], rot[2][2]];
                        let cm = m.center();
                        let e1 = [rot[0][0], rot[1][0], rot[2][0]];
                        let e2 = [rot[0][1], rot[1][1], rot[2][1]];
                        let (mut q11, mut q12, mut q22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
                        let mut max_z_body = 0.0f64;
                        for k in 0..n {
                            let r = sub3(m.pos[k], cm);
                            let q1 = dot3(r, e1);
                            let q2 = dot3(r, e2);
                            let z = dot3(r, n_body);
                            max_z_body = max_z_body.max(z.abs());
                            let mi = m.mass[k];
                            q11 += mi * q1 * q1;
                            q12 += mi * q1 * q2;
                            q22 += mi * q2 * q2;
                            b1 += mi * q1 * z;
                            b2 += mi * q2 * z;
                        }
                        let det = q11 * q22 - q12 * q12;
                        let (a1, a2) = if det > 1e-24 {
                            ((q22 * b1 - q12 * b2) / det, (q11 * b2 - q12 * b1) / det)
                        } else {
                            (0.0, 0.0)
                        };
                        let mut max_plane_err = 0.0f64;
                        for k in 0..n {
                            let r = sub3(m.pos[k], cm);
                            let e_k = (a1 * dot3(r, e1) + a2 * dot3(r, e2) - dot3(r, n_body)).abs();
                            max_plane_err = max_plane_err.max(e_k);
                        }
                        assert!(
                            max_plane_err < 1e-12,
                            "{label} {tag} phase={phase0} dz={dz_mag}: transverse bend out of fitted plane err={max_plane_err}"
                        );
                        assert!(
                            max_z_body < (20.0 * dz_mag).max(1e-12),
                            "{label} {tag} phase={phase0} dz={dz_mag}: body tilted z_body={max_z_body}"
                        );
                        assert!(
                            (n_body[2] - 1.0).abs() < pitch_tol,
                            "{label} {tag} phase={phase0} dz={dz_mag}: body normal pitched n_z={}",
                            n_body[2]
                        );
                        assert!(
                            (cm[2] - (-5.0)).abs() < com_z_tol,
                            "{label} {tag} phase={phase0} dz={dz_mag}: COM z drifted to {}",
                            cm[2]
                        );
                    }
                    assert!(
                        ((m_sc_p.center()[2] + m_sc_n.center()[2]) - (-10.0)).abs() < 1e-8,
                        "{label} phase={phase0} dz={dz_mag}: odd Z symmetry broke COM sum={}",
                        m_sc_p.center()[2] + m_sc_n.center()[2]
                    );
                }
            }

            // 2. Vacuum 3D angular-momentum & COM conservation under 0 vs +/-1e-5 m Z-perturbation.
            let mut max_dl_z_vac0 = 0.0f64;
            let mut max_dl_z_vac1e5 = 0.0f64;
            for &vac_dz in &[0.0f64, 1e-5f64] {
                let mut m_vac = Mechanics::from_graph(g, [0.0; 3]);
                m_vac.swim_pitched = rest_body_axis(g, n)[2].abs() > 0.5;
                m_vac.ensure_cache(g, n);
                m_vac.pos[1][2] += vac_dz;
                if n > 2 {
                    m_vac.pos[2][2] -= vac_dz;
                }
                let cm0 = m_vac.center();
                let l0 = ang_mom(&m_vac);
                let mut cpg = crate::brain::SegmentCpg::default();
                let (mut max_dl_xy, mut max_dl_z) = (0.0f64, 0.0f64);
                for _tick in 0..256usize {
                    cpg.step_intero(0.8, 0.0, 0.5, DT);
                    m_vac.step_3d_driven_cpg(g, &cpg.outputs, 0.85, 0.20, &vacuum_env);
                    let d = sub3(ang_mom(&m_vac), l0);
                    max_dl_xy = max_dl_xy.max(libm::sqrt(d[0] * d[0] + d[1] * d[1]));
                    max_dl_z = max_dl_z.max(d[2].abs());
                }
                assert!(
                    max_dl_xy < 5e-8,
                    "{label} dz={vac_dz}: transverse vacuum angular momentum drifted max_xy={max_dl_xy}"
                );
                assert!(
                    max_dl_z < 1.5e-5,
                    "{label} dz={vac_dz}: axial vacuum angular momentum drifted max_z={max_dl_z}"
                );
                assert!(
                    norm(sub3(m_vac.center(), cm0)) < 1e-9,
                    "{label} vacuum COM drifted"
                );
                if vac_dz == 0.0 {
                    max_dl_z_vac0 = max_dl_z;
                } else {
                    max_dl_z_vac1e5 = max_dl_z;
                }
            }
            assert!(
                (max_dl_z_vac1e5 - max_dl_z_vac0).abs() < 1e-8,
                "{label}: vacuum L_z sensitivity to dz=1e-5 exceeded 1e-8 (dz0={max_dl_z_vac0}, dz1e5={max_dl_z_vac1e5})"
            );
        }
    }

    #[test]
    fn project_planar_x2_matches_scalar_on_1ulp_cutoff() {
        let pos0 = [
            [0.0200004f64, 0.0, 0.0],
            [-0.0200004, 0.0, 0.0],
            [0.0, 2.0000400000020003e-8, 0.0002],
            [0.0, -2.0000400000020003e-8, -0.0002],
        ];
        let pos1_alt = [
            [0.015f64, 0.001, 0.0001],
            [-0.015, 0.002, -0.0002],
            [0.002, -0.018, 0.0004],
            [-0.002, 0.015, -0.0003],
        ];
        let mut h = [HotNode::default(); 4];
        for nd in &mut h {
            nd.mi = 0.001;
        }
        let inv_mt = 1.0 / 0.004;
        let rot: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        for &pos1 in &[pos0, pos1_alt] {
            let mut s0 = pos0;
            let mut s1 = pos1;
            let ns0 = Mechanics::project_planar_body_momentum_neutral(&mut s0, &h, 4, inv_mt, &rot);
            let ns1 = Mechanics::project_planar_body_momentum_neutral(&mut s1, &h, 4, inv_mt, &rot);

            let mut px = [F64x2::splat(0.0); INLINE_NODES];
            let mut py = [F64x2::splat(0.0); INLINE_NODES];
            let mut pz = [F64x2::splat(0.0); INLINE_NODES];
            let mut mi_v = [F64x2::splat(0.0); INLINE_NODES];
            for i in 0..4 {
                px[i] = F64x2::new(pos0[i][0], pos1[i][0]);
                py[i] = F64x2::new(pos0[i][1], pos1[i][1]);
                pz[i] = F64x2::new(pos0[i][2], pos1[i][2]);
                mi_v[i] = F64x2::splat(0.001);
            }
            let e1_v = [F64x2::splat(1.0), F64x2::splat(0.0), F64x2::splat(0.0)];
            let e2_v = [F64x2::splat(0.0), F64x2::splat(1.0), F64x2::splat(0.0)];
            let n0_v = [F64x2::splat(0.0), F64x2::splat(0.0), F64x2::splat(1.0)];
            let nx2 = Mechanics::project_planar_body_momentum_neutral_x2(
                &mut px,
                &mut py,
                &mut pz,
                &mi_v,
                4,
                F64x2::splat(inv_mt),
                e1_v,
                e2_v,
                n0_v,
                &rot,
                &rot,
                &h,
                &h,
                inv_mt,
                inv_mt,
            );
            for i in 0..4 {
                assert_eq!(px[i].lo().to_bits(), s0[i][0].to_bits(), "lane0 x node {i}");
                assert_eq!(py[i].lo().to_bits(), s0[i][1].to_bits(), "lane0 y node {i}");
                assert_eq!(pz[i].lo().to_bits(), s0[i][2].to_bits(), "lane0 z node {i}");
                assert_eq!(px[i].hi().to_bits(), s1[i][0].to_bits(), "lane1 x node {i}");
                assert_eq!(py[i].hi().to_bits(), s1[i][1].to_bits(), "lane1 y node {i}");
                assert_eq!(pz[i].hi().to_bits(), s1[i][2].to_bits(), "lane1 z node {i}");
            }
            for d in 0..3 {
                assert_eq!(nx2[d].lo().to_bits(), ns0[d].to_bits());
                assert_eq!(nx2[d].hi().to_bits(), ns1[d].to_bits());
            }
        }
    }

    #[test]
    fn public_pelagic_pair_falls_back_when_above_surface() {
        let g = crate::development::develop(
            &crate::development::anguilliform_swimmer_fixture(),
            1.0,
            0.0,
        );
        let n = g.nodes.len().min(6);
        let mut s0 = Mechanics::from_graph(&g, [0.0, 0.0, -2.0]);
        let mut s1 = Mechanics::from_graph(&g, [0.2, 0.0, -2.0]);
        s0.ensure_cache(&g, n);
        s1.ensure_cache(&g, n);

        let mut env = fluid_env(1025.0, 1e-3, [0.02, 0.0, 0.0]);
        env.sea_level_m = 0.0;
        env.ground_z_m = -5.0;
        env.gravity_ms2 = 9.81;

        assert!(s0.pelagic_pair_key(&g, n, env.ground_z_m, env.sea_level_m).is_some());
        assert!(s1.pelagic_pair_key(&g, n, env.ground_z_m, env.sea_level_m).is_some());

        // Move body 1 above the water surface after caches are warm.
        s1.translate([0.0, 0.0, 2.02]);
        let mut p0 = s0.clone();
        let mut p1 = s1.clone();
        let cpg = [0.4, -0.3, 0.5, -0.2, 0.1, -0.4, 0.3, -0.1];

        let rs0 = s0.step_3d_driven_cpg_bounds(&g, &cpg, 0.8, 0.12, &env);
        let rs1 = s1.step_3d_driven_cpg_bounds(&g, &cpg, 0.7, -0.10, &env);
        let (rp0, rp1) = Mechanics::step_3d_pelagic_pair_cpg_bounds(
            &mut p0, &mut p1, &g, &g, &cpg, 0.8, 0.12, &env, &cpg, 0.7, -0.10, &env,
        );
        for (rs, rp, ms, mp) in [(rs0, rp0, &s0, &p0), (rs1, rp1, &s1, &p1)] {
            for d in 0..3 {
                assert_eq!(rp.0[d].to_bits(), rs.0[d].to_bits());
            }
            assert_eq!(rp.1.map(f64::to_bits), rs.1.map(f64::to_bits));
            for k in 0..n {
                for d in 0..3 {
                    assert_eq!(mp.pos[k][d].to_bits(), ms.pos[k][d].to_bits());
                    assert_eq!(mp.velocity[k][d].to_bits(), ms.velocity[k][d].to_bits());
                }
            }
        }
    }

    #[test]
    fn dry_two_foot_body_uses_general_xpbd_not_passive_walker() {
        let mut g_full = crate::development::develop(
            &crate::development::eight_form_fixtures()[5].1,
            1.0,
            0.0,
        );
        let full_n = g_full.nodes.len().min(MAX_NODES);
        let mut m_full = Mechanics::from_graph(&g_full, [0.0; 3]);
        assert!(has_lateral_feet(&g_full, full_n));
        assert!(m_full.cached_has_active_gait(&g_full, full_n));

        // Build a valid 5-node body with exactly 2 lateral feet on midline trunk:
        // has_lateral_feet == true (>= 2), yet chains.len() == 2 so active_gait == false.
        let mut nodes = g_full.nodes[..3].to_vec();
        nodes[0].morphogen[1] = 0.0;
        nodes[1].morphogen[1] = 0.0;
        nodes[1].parent = Some(0);
        nodes[2].morphogen[1] = 0.0;
        nodes[2].parent = Some(1);
        for lat_y in [0.35f64, -0.35f64] {
            let mut foot = g_full.nodes[2].clone();
            foot.parent = Some(1);
            foot.morphogen[1] = lat_y;
            foot.rest = [g_full.nodes[1].rest[0], lat_y * 0.04, g_full.nodes[1].rest[2] - 0.01];
            nodes.push(foot);
        }
        g_full.nodes = nodes;
        g_full.edges = vec![[0, 1], [1, 2], [1, 3], [1, 4]];
        g_full.webs.clear();
        g_full.revision += 77;
        let mut m_two = Mechanics::from_graph(&g_full, [0.0; 3]);
        assert!(m_two.cached_has_lateral_feet(&g_full, 5));
        assert!(!m_two.cached_has_active_gait(&g_full, 5));
    }
}
