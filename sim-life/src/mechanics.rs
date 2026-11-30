//! Full 3D articulated XPBD mechanics with unified water/air `MediumProps`,
//! unconditionally stable 3x3 hydrodynamic added-mass + viscous RFT tensors,
//! quadratic anisotropic drag, membrane lift/drag polars, hydrostatic constant-volume
//! segments, Purcell scallop physics, and 3D Coulomb ground traction.
//! Every internal constraint impulse acts in exact equal-and-opposite pairs (`sum F_int == 0`).
use crate::development::{tissue, Graph, MAX_NODES};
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

/// Inline fixed-array capacities in `MechanicsCache` covering all `n <= 8` organisms
/// (zero secondary `Vec` heap allocations per motile organism in steady state).
const INLINE_NODES: usize = 8;
const INLINE_HINGES: usize = 14;
const INLINE_STRUTS: usize = 8;
const INLINE_WEBS: usize = 16;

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

/// Cached rest-frame hinge triplet `(a, b, c)` computed once per immutable developmental graph,
/// plus live rotated world normal & target updated once per tick (eliminates 3.5 KB stack array).
#[derive(Clone, Copy, Debug, Default)]
struct RestHinge {
    a: u8,
    b: u8,
    c: u8,
    n_ref: [f64; 3],
    phi_rest: f64,
    n_world: [f64; 3],
    target: f64,
    /// Centered swim-frame 2D midpoint `0.5*(rb + rc) - rc_com` for lateral steering leverage.
    mid_xy: [f64; 2],
    /// Normalized lateral leverage arm in `[-1, 1]` (`0.0` when `|lat| < 0.05`, e.g. midline spines).
    lat_arm: f64,
    /// True for closed `m >= 3` cyclic root-hub ring hinges (use antagonistic opposite-side bias).
    is_root_ring: bool,
    /// True when the hinge has a steep 3D bend (`|phi_rest| >= 0.65` or `is_root_ring`) and
    /// stays strictly in `(0, pi)` without crossing zero, using the exact SO(3)-invariant
    /// conservative 3D angle `theta - target` (eliminates non-conservative `n_world` pitch/roll chaos).
    unsigned_3d: bool,
    /// Geometrically feasible symmetric CPG bending gain (rad): bounded so `unsigned_3d` joints
    /// stay strictly inside `(0.15, pi - 0.15)` and closed root rings respect Gauss-Bonnet defect.
    bend_gain: f64,
    /// Jacobi under-relaxation factor (`1.0` for unbranched chain hinges, `<= 0.5` for multi-hinge
    /// branching hubs so simultaneous child hinges sharing a parent link never overshoot in GS).
    jacobi_w: f64,
}

/// Cached non-tree cross-strut edge `(u, v, rest_len)`.
#[derive(Clone, Copy, Debug, Default)]
struct CrossStrut {
    u: u8,
    v: u8,
    rest_l: f64,
}

/// Single contiguous L1-hot per-node cache record (packs all per-node structural + fluid scalars
/// into one contiguous cache block so `n <= 8` organisms never chase `Graph::nodes`, `mass`, or `lengths`).
#[derive(Clone, Copy, Debug, Default)]
struct CachedNode {
    m_rest_xy: [f64; 2],
    m_rest_xyz: [f64; 3],
    rest_axis: [f64; 3],
    mi: f64,
    vol_m3: f64,
    rest_len: f64,
    edge_jacobi_w: f64,
    r0: f64,
    seg_len: f64,
    log_2l_r0: f64,
    c_par_per_mu: f64,
    cyl_added_per_rho: f64,
    area: f64,
    c_par: f64,
    c_perp: f64,
    inv_dm: f64,
    inv_a: f64,
    d_inv: f64,
    level_sign: f64,
    parent: u8,
    cpg_slot: u8,
    is_hydro: bool,
}

/// Compact L1-hot per-organism structural cache built once whenever `(n, swim_pitched, graph)` changes.
/// Stored behind `Option<Box<MechanicsCache>>` with inline arrays for `n <= 8` (1 contiguous allocation,
/// zero `libm::log` per tick, zero `Graph::nodes`/`Graph::webs` chasing, 100% outside serialized state).
#[derive(Clone, Debug)]
struct MechanicsCache {
    key: CacheKey,
    n: usize,
    n_hinges: usize,
    n_struts: usize,
    n_webs: usize,
    any_hydro: bool,
    has_3d_rest: bool,
    has_hub_edges: bool,
    has_jacobi_hinges: bool,
    rest_fwd: f64,
    rest_fwd_cs: [f64; 2],
    curv_scale: f64,
    turn_sign: f64,
    inv_total_mass: f64,
    rest_inertia_sq_tol: f64,
    has_planar_extent: bool,
    yaw_valid: bool,
    last_yaw: Option<f64>,
    last_cy: f64,
    last_sy: f64,
    last_rot: Mat3,
    fluid_key: (u64, u64),
    nodes_inline: [CachedNode; INLINE_NODES],
    hinges_inline: [RestHinge; INLINE_HINGES],
    struts_inline: [CrossStrut; INLINE_STRUTS],
    webs_inline: [[u8; 3]; INLINE_WEBS],
    nodes_overflow: Vec<CachedNode>,
    hinges_overflow: Vec<RestHinge>,
    struts_overflow: Vec<CrossStrut>,
    webs_overflow: Vec<[u8; 3]>,
}

impl Default for MechanicsCache {
    fn default() -> Self {
        Self {
            key: CacheKey::default(),
            n: 0,
            n_hinges: 0,
            n_struts: 0,
            n_webs: 0,
            any_hydro: false,
            has_3d_rest: false,
            has_hub_edges: false,
            has_jacobi_hinges: false,
            rest_fwd: 0.0,
            rest_fwd_cs: [1.0, 0.0],
            curv_scale: 1.0,
            turn_sign: 1.0,
            inv_total_mass: 0.0,
            rest_inertia_sq_tol: 0.0,
            has_planar_extent: false,
            yaw_valid: false,
            last_yaw: None,
            last_cy: 1.0,
            last_sy: 0.0,
            last_rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            fluid_key: (u64::MAX, u64::MAX),
            nodes_inline: [CachedNode::default(); INLINE_NODES],
            hinges_inline: [RestHinge::default(); INLINE_HINGES],
            struts_inline: [CrossStrut::default(); INLINE_STRUTS],
            webs_inline: [[0; 3]; INLINE_WEBS],
            nodes_overflow: Vec::new(),
            hinges_overflow: Vec::new(),
            struts_overflow: Vec::new(),
            webs_overflow: Vec::new(),
        }
    }
}

impl MechanicsCache {
    #[inline(always)]
    fn nodes_slice(&self) -> &[CachedNode] {
        if self.n <= INLINE_NODES {
            &self.nodes_inline[..self.n]
        } else {
            &self.nodes_overflow
        }
    }

    #[inline(always)]
    fn nodes_slice_mut(&mut self) -> &mut [CachedNode] {
        if self.n <= INLINE_NODES {
            &mut self.nodes_inline[..self.n]
        } else {
            &mut self.nodes_overflow
        }
    }

    #[inline(always)]
    fn hinges_slice(&self) -> &[RestHinge] {
        if self.n_hinges <= INLINE_HINGES {
            &self.hinges_inline[..self.n_hinges]
        } else {
            &self.hinges_overflow
        }
    }

    #[inline(always)]
    fn hinges_slice_mut(&mut self) -> &mut [RestHinge] {
        if self.n_hinges <= INLINE_HINGES {
            &mut self.hinges_inline[..self.n_hinges]
        } else {
            &mut self.hinges_overflow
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

    fn push_hinge(&mut self, rh: RestHinge) {
        if self.n_hinges >= MAX_HINGES {
            return;
        }
        if self.n_hinges < INLINE_HINGES {
            self.hinges_inline[self.n_hinges] = rh;
        } else {
            if self.n_hinges == INLINE_HINGES {
                self.hinges_overflow.clear();
                self.hinges_overflow.extend_from_slice(&self.hinges_inline);
            }
            self.hinges_overflow.push(rh);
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
        for rh in self.hinges_slice() {
            let p_f = (rh.mid_xy[0] * fwd[0] + rh.mid_xy[1] * fwd[1]).abs();
            let p_r = (rh.mid_xy[0] * right[0] + rh.mid_xy[1] * right[1]).abs();
            if p_f > max_extent {
                max_extent = p_f;
            }
            if p_r > max_extent {
                max_extent = p_r;
            }
        }
        if max_extent < 1e-6 {
            for rh in self.hinges_slice_mut() {
                rh.lat_arm = 0.0;
            }
            return;
        }
        let inv_ext = 1.0 / max_extent;
        for rh in self.hinges_slice_mut() {
            let norm =
                ((rh.mid_xy[0] * right[0] + rh.mid_xy[1] * right[1]) * inv_ext).clamp(-1.0, 1.0);
            rh.lat_arm = if norm.abs() < 0.12 { 0.0 } else { norm };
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
fn hydro_rft(cn: &CachedNode, r: f64, rho: f64, mu: f64) -> (f64, f64, f64) {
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

/// Exact zero-force, zero-torque 3D hinge error and gradients for triplet `(a, b, c)` about hub `b`.
///
/// Minimizes the smooth, rotation-invariant 3D Rodrigues bending potential
/// `E = 1/2 |theta * b_hat - target * n_world|^2`, where `theta = atan2(|t1 x t2|, t1 . t2)` and
/// `b_hat = (t1 x t2) / |t1 x t2|` (`t1 = (x_b - x_a)/L_u`, `t2 = (x_c - x_b)/L_v`), with
/// deterministic body-plane fallback `b_hat = normalize(n_world - (n_world . e_u) e_u)` when nearly
/// colinear (`|t1 x t2| <= 1e-4`). Computes `g_a = -(b_hat x u)/|u|^2`, `g_c = +(b_hat x v)/|v|^2`,
/// `g_b = -(g_a + g_c)` directly from `u2, v2` with only TWO independent parallel `sqrt` calls
/// (`|v x u|` and `sqrt(u2 * v2)`), preserving exact linear momentum (`g_a + g_b + g_c == 0`) AND
/// exact 3D angular momentum (`u x g_a + v x g_c == 0`) to machine precision (`~1e-16`).
/// Exact 3D angular hinge residual `err = theta - target * (b_hat . n_world)` (or exact
/// rotation-invariant 3D inter-arm angle `theta - target` when `unsigned_3d == true`) and its
/// momentum-conserving analytical gradients `[g_a, g_b, g_c]` with `g_a + g_b + g_c == 0`.
/// Returns `None` for degenerate (zero-length or fully folded-back) triplets.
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
fn hinge_gradients_mode(
    xa: [f64; 3],
    xb: [f64; 3],
    xc: [f64; 3],
    n_world: [f64; 3],
    target: f64,
    unsigned_3d: bool,
) -> Option<(f64, [[f64; 3]; 3])> {
    let u = sub3(xa, xb);
    let v = sub3(xc, xb);
    let u2 = dot3(u, u);
    let v2 = dot3(v, v);
    if u2 < 1e-24 || v2 < 1e-24 {
        return None;
    }
    // `w = v x u = (-u) x v = (lu * lv) * (t1 x e_v)` and `uv_dot = -dot(u, v) = (lu * lv) * (t1 . e_v)`.
    let w = cross3(v, u);
    let w2 = dot3(w, w);
    let uv_dot = -dot3(u, v);
    let u2v2 = u2 * v2;
    let (b_hat, err, inv_u2, inv_v2) = if w2 > 1e-8 * u2v2 {
        // Two independent hardware `sqrtsd` ops + single 1-division Montgomery batch reciprocal
        // for ALL FOUR reciprocals: `inv_w`, `inv_u2`, `inv_v2`, AND `1 / (lu_lv ± uv_dot)`.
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
        let bh = [w[0] * inv_w, w[1] * inv_w, w[2] * inv_w];
        let t_arg = w_len * inv_dt;
        let theta = if uv_dot >= 0.0 {
            2.0 * fast_atan_01(t_arg)
        } else {
            std::f64::consts::PI - 2.0 * fast_atan_01(t_arg)
        };
        let bh_dot_n = dot3(bh, n_world);
        // If a nearly straight joint (`< 8 deg`) has residual out-of-plane bend orthogonal to the
        // target hinge axis `n_world`, project `n_world` into the plane orthogonal to `u` so the
        // joint smoothly enters the active bending plane instead of stalling at `dot(bh, n) == 0`.
        if !unsigned_3d && uv_dot > 0.0 && w2 < 0.02 * u2v2 && bh_dot_n.abs() < 0.5 {
            let k = dot3(u, n_world) * inv_u2;
            let bh_raw = [
                n_world[0] - k * u[0],
                n_world[1] - k * u[1],
                n_world[2] - k * u[2],
            ];
            let bn2 = dot3(bh_raw, bh_raw);
            if bn2 >= 1e-18 {
                let inv_bn = 1.0 / libm::sqrt(bn2);
                let bh_n = [bh_raw[0] * inv_bn, bh_raw[1] * inv_bn, bh_raw[2] * inv_bn];
                let e_n = theta * dot3(bh, bh_n) - target * dot3(bh_n, n_world);
                (bh_n, e_n, inv_u2, inv_v2)
            } else {
                (bh, theta - target * bh_dot_n, inv_u2, inv_v2)
            }
        } else {
            let e = if unsigned_3d {
                theta - target
            } else {
                theta - target * bh_dot_n
            };
            (bh, e, inv_u2, inv_v2)
        }
    } else {
        if uv_dot < 0.0 || unsigned_3d {
            return None;
        }
        let inv_uv = 1.0 / u2v2;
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
        (bh, -target * dot3(bh, n_world), inv_u2, inv_v2)
    };
    let ca = cross3(b_hat, u);
    let cc = cross3(b_hat, v);
    let g_a = [-ca[0] * inv_u2, -ca[1] * inv_u2, -ca[2] * inv_u2];
    let g_c = [cc[0] * inv_v2, cc[1] * inv_v2, cc[2] * inv_v2];
    let g_b = [-(g_a[0] + g_c[0]), -(g_a[1] + g_c[1]), -(g_a[2] + g_c[2])];
    Some((err, [g_a, g_b, g_c]))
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
    let nodes = cache.nodes_slice();
    for i in 0..n {
        let gn = &g.nodes[i];
        let cn = &nodes[i];
        h.update(&[cn.parent, cn.cpg_slot, u8::from(cn.is_hydro)]);
        for d in 0..3 {
            h.update(&gn.rest[d].to_bits().to_le_bytes());
        }
        h.update(&cn.mi.to_bits().to_le_bytes());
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
        let nodes = cache.nodes_slice();
        for i in 0..n {
            rest_pos.push(swim_frame_vec(g.nodes[i].rest, swim_pitched));
            rest_radii.push(nodes[i].r0);
            rest_mass.push(nodes[i].mi);
            rest_lengths.push(nodes[i].rest_len);
        }
    }
    let inv_mt = cache.inv_total_mass;

    let run_probe = |probe_cache: &MechanicsCache, ticks: usize, turn: f64| -> ([f64; 2], f64) {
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
            cache: Some(Box::new(probe_cache.clone())),
        };
        if let Some(lc) = local.cache.as_deref_mut() {
            lc.yaw_valid = false;
            lc.last_cy = 1.0;
            lc.last_sy = 0.0;
            lc.last_yaw = Some(0.0);
        }
        let mut cpg = crate::brain::SegmentCpg::default();
        let mut acts = [0.0f64; MAX_NODES];
        let mut prev_yaw = 0.0f64;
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
                let nodes = local.cache.as_deref().unwrap().nodes_slice();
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
                    let nodes = local.cache.as_deref().unwrap().nodes_slice();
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
                let dyaw = (yaw - prev_yaw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                unwrapped_yaw += dyaw;
                prev_yaw = yaw;
            }
        }
        ([body_dx, body_dy], unwrapped_yaw)
    };

    // Step 1: 28-tick zero-turn probe (steady-state ticks 8..28, >1.25 CPG cycles) -> intrinsic
    // thrust bearing `rest_fwd`, baseline zero-turn yaw `dyaw_0`, and refreshed `lat_arm`.
    let (d0, dyaw_0) = run_probe(cache, 28, 0.0);
    let dist0 = libm::sqrt(d0[0] * d0[0] + d0[1] * d0[1]);
    if dist0 > 1e-6 {
        cache.rest_fwd = libm::atan2(d0[1], d0[0]);
        cache.refresh_hinge_lat_arms();
    }

    // Step 2: Single 24-tick steering probe (`+0.3575`, matching `STEER_GAIN`) vs baseline `dyaw_0`
    // (with `-0.3575` tiebreaker only for near-zero response) -> align `+turn` with CW (`Δyaw < 0`).
    cache.turn_sign = 1.0;
    let (_, dyaw_pos) = run_probe(cache, 24, 0.3575);
    let delta_pos = dyaw_pos - dyaw_0 * (24.0 / 28.0);
    cache.turn_sign = if delta_pos.abs() >= 1e-3 {
        if delta_pos <= 0.0 { 1.0 } else { -1.0 }
    } else {
        let (_, dyaw_neg) = run_probe(cache, 24, -0.3575);
        if dyaw_pos <= dyaw_neg { 1.0 } else { -1.0 }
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
fn mat3_mul_vec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Stateless Müller (2016) polar-decomposition SO(3) rotation extraction from deformation
/// covariance `A = sum m_i (p_i - c_p)(r_i - c_r)^T`, seeded deterministically from 2D planar yaw
/// `(cy, sy)` (zero cross-tick hidden state -> 100% bit-exact across checkpoint save/restore).
#[inline]
fn extract_so3_rotation(a: &Mat3, cy: f64, sy: f64) -> Mat3 {
    let a0 = [a[0][0], a[1][0], a[2][0]];
    let a1 = [a[0][1], a[1][1], a[2][1]];
    let a2 = [a[0][2], a[1][2], a[2][2]];
    // Fast zero-sqrt check on the 2D planar yaw seed `R_z(yaw)`: exits immediately with zero
    // quaternion work whenever pitch/roll is already zero (common on pelagic swimmers).
    let r_init: Mat3 = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
    let c0_0 = cross3([cy, sy, 0.0], a0);
    let c1_0 = cross3([-sy, cy, 0.0], a1);
    let c2_0 = cross3([0.0, 0.0, 1.0], a2);
    let num0 = [
        c0_0[0] + c1_0[0] + c2_0[0],
        c0_0[1] + c1_0[1] + c2_0[1],
        c0_0[2] + c1_0[2] + c2_0[2],
    ];
    let den0 = (cy * a0[0] + sy * a0[1] - sy * a1[0] + cy * a1[1] + a2[2]).abs() + 1e-18;
    let inv_den0 = 1.0 / den0;
    let om0 = [num0[0] * inv_den0, num0[1] * inv_den0, num0[2] * inv_den0];
    let w0_len2 = dot3(om0, om0);
    if w0_len2 < 1e-12 {
        return r_init;
    }

    // Seed quaternion from Z-rotation `(cy, sy)` using exact half-angle identities.
    let half_c = libm::sqrt((0.5 * (1.0 + cy)).max(0.0));
    let half_s_abs = libm::sqrt((0.5 * (1.0 - cy)).max(0.0));
    let half_s = if sy >= 0.0 { half_s_abs } else { -half_s_abs };
    // Apply iteration 0 Cayley update using already-computed `om0`.
    let scale0 = if w0_len2 > 1.0 { 0.5 / libm::sqrt(w0_len2) } else { 0.5 };
    let (dx0, dy0, dz0) = (om0[0] * scale0, om0[1] * scale0, om0[2] * scale0);
    let nw0 = half_c - dz0 * half_s;
    let nx0 = dx0 * half_c + dy0 * half_s;
    let ny0 = -dx0 * half_s + dy0 * half_c;
    let nz0 = half_s + dz0 * half_c;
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
    if det.abs() < 1e-30 || !det.is_finite() {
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
    /// Cached L1-hot structural geometry & hinges (lazily boxed on first motile step so
    /// `Organism` stays compact and 1-node/static bodies allocate zero cache memory).
    #[serde(skip)]
    cache: Option<Box<MechanicsCache>>,
}

impl Mechanics {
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
        // Tissue-driven physical density: CaCO3 biomineralization (~2700 kg/m^3 above 0.08 soft-tissue
        // baseline), buoyant lipids & hydrostatic vacuoles (~860 kg/m^3), neutral cytoplasm (1025 kg/m^3).
        let lipid = node.tissue[tissue::LIPID].clamp(0.0, 1.0);
        let hydro = node.tissue[tissue::HYDRO].clamp(0.0, 1.0);
        let calc = (node.mineral - 0.08).max(0.0) * 0.50;
        let buoy = (lipid + 0.45 * hydro).clamp(0.0, (1.0 - calc).max(0.0));
        let density = (1025.0 * (1.0 - calc - buoy).max(0.0)
            + 2700.0 * calc
            + 860.0 * buoy)
            .clamp(850.0, 2700.0);
        self.pos.push(position);
        self.velocity.push(velocity);
        self.mass.push((density * vol).max(1e-12));
        self.radii.push(node.radius_m);
        self.lengths.push(length);
        let seg_vol = std::f64::consts::PI * node.radius_m * node.radius_m * length.max(node.radius_m);
        self.rest_volumes.push(seg_vol);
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
    }

    /// Set every node velocity (e.g. co-moving with the ambient current at construction).
    pub fn set_velocity_all(&mut self, v: [f64; 3]) {
        for x in &mut self.velocity {
            *x = v;
        }
    }

    /// Ensure the L1-hot contiguous structural cache matches `(n, self.swim_pitched, g)`.
    /// Uses an exact inline `CacheKey` (`g.revision`, lengths, `n`, `swim_pitched`) — zero `g.nodes`
    /// dereferences on cache hit, and zero secondary `Vec` heap allocations for `n <= 8`.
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
        c.nodes_overflow.clear();
        c.hinges_overflow.clear();
        c.struts_overflow.clear();
        c.webs_overflow.clear();
        if n <= INLINE_NODES {
            for cn in &mut c.nodes_inline[..n] {
                *cn = CachedNode::default();
            }
        } else {
            c.nodes_overflow.resize(n, CachedNode::default());
        }

        let mut mt = 0.0;
        let mut rc3 = [0.0; 3];
        let mut any_hydro = false;
        let mut child_count = [0u8; MAX_NODES];
        {
            let c_nodes = c.nodes_slice_mut();
            for i in 0..n {
                let gn = &g.nodes[i];
                let p = gn.parent.filter(|&p| usize::from(p) < n).unwrap_or(255);
                let hydro = i > 0 && gn.tissue[tissue::HYDRO] > 0.20 && gn.mineral < 0.08;
                if hydro {
                    any_hydro = true;
                }
                let mi = self.mass[i];
                let rest_len = self.lengths[i];
                c_nodes[i].parent = p;
                c_nodes[i].cpg_slot = gn.level % 8;
                c_nodes[i].level_sign = if gn.level % 2 == 0 { -1.0 } else { 1.0 };
                c_nodes[i].is_hydro = hydro;
                c_nodes[i].rest_axis = swim_frame_vec(gn.axis, swim_pitched);
                c_nodes[i].mi = mi;
                c_nodes[i].vol_m3 = (4.0 / 3.0)
                    * std::f64::consts::PI
                    * gn.radius_m
                    * gn.radius_m
                    * gn.radius_m;
                c_nodes[i].rest_len = rest_len;
                c_nodes[i].edge_jacobi_w = 1.0;
                c_nodes[i].r0 = gn.radius_m;
                if p != 255 {
                    let pi = usize::from(p);
                    child_count[pi] = child_count[pi].saturating_add(1);
                    let half = 0.5 * rest_len;
                    c_nodes[i].seg_len += half;
                    c_nodes[pi].seg_len += half;
                }
                let r = swim_frame_vec(gn.rest, swim_pitched);
                mt += mi;
                rc3[0] += mi * r[0];
                rc3[1] += mi * r[1];
                rc3[2] += mi * r[2];
            }
            let mut has_hub_edges = false;
            for i in 0..n {
                let p = c_nodes[i].parent;
                if p != 255 {
                    let cc = child_count[usize::from(p)];
                    if cc >= 2 {
                        c_nodes[i].edge_jacobi_w = if p == 0 && cc >= 3 { 0.5 } else { 0.62 };
                        has_hub_edges = true;
                    }
                }
            }
            c.has_hub_edges = has_hub_edges;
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
            let c_nodes = c.nodes_slice_mut();
            for i in 0..n {
                let mi = c_nodes[i].mi;
                let r = swim_frame_vec(g.nodes[i].rest, swim_pitched);
                let rx = r[0] - rc3[0];
                let ry = r[1] - rc3[1];
                let rz = r[2] - rc3[2];
                if (mi * rz).abs() > 1e-12 {
                    has_3d_rest = true;
                }
                inertia += mi * (rx * rx + ry * ry);
                c_nodes[i].m_rest_xy = [mi * rx, mi * ry];
                c_nodes[i].m_rest_xyz = [mi * rx, mi * ry, mi * rz];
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
            let c_nodes = c.nodes_slice_mut();
            for i in 0..n {
                let r = c_nodes[i].r0;
                let l_seg = c_nodes[i].seg_len.max(2.0 * r);
                let slender = (libm::log((2.0 * l_seg / r.max(1e-12)).max(1.5)) + 0.5).max(1.0);
                c_nodes[i].log_2l_r0 =
                    libm::log((2.0 * c_nodes[i].seg_len / r.max(1e-12)).max(1e-9));
                c_nodes[i].c_par_per_mu = 2.0 * std::f64::consts::PI * l_seg / slender;
                c_nodes[i].cyl_added_per_rho = 0.5 * std::f64::consts::PI * r * r * l_seg;
                c_nodes[i].area = 2.0 * r * l_seg;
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
                if let Some((n_ref, phi_rest)) = res {
                    let mid_xy = [
                        0.5 * (rb_pos[0] + rc_pos[0]) - rc[0],
                        0.5 * (rb_pos[1] + rc_pos[1]) - rc[1],
                    ];
                    let phi_abs = phi_rest.abs();
                    let unsigned_3d = is_root_ring;
                    let safe_gain = if unsigned_3d {
                        (phi_abs - 0.15)
                            .min(std::f64::consts::PI - 0.15 - phi_abs)
                            .max(0.0)
                            .min(BEND_GAIN)
                    } else {
                        BEND_GAIN
                    };
                    let init_target = if unsigned_3d { phi_abs } else { phi_rest };
                    dst.push_hinge(RestHinge {
                        a: a as u8,
                        b: b as u8,
                        c: cc as u8,
                        n_ref,
                        phi_rest,
                        n_world: n_ref,
                        target: init_target,
                        mid_xy,
                        lat_arm: 0.0,
                        is_root_ring,
                        unsigned_3d,
                        bend_gain: safe_gain,
                        jacobi_w: 1.0,
                    });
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
                        let hs = c.hinges_slice_mut();
                        let mut sum_phi = 0.0;
                        for rh in &hs[ring_start..ring_end] {
                            sum_phi += rh.phi_rest.abs();
                        }
                        let defect = (std::f64::consts::TAU - sum_phi).max(0.0);
                        let feasible = (defect / (ring_end - ring_start) as f64).min(BEND_GAIN);
                        for rh in &mut hs[ring_start..ring_end] {
                            rh.bend_gain = rh.bend_gain.min(feasible);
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
            let mut has_root_ring = false;
            for rh in c.hinges_slice() {
                hub_hinge_deg[usize::from(rh.b)] =
                    hub_hinge_deg[usize::from(rh.b)].saturating_add(1);
                if rh.is_root_ring {
                    has_root_ring = true;
                }
            }
            let mut has_jacobi_hinges = false;
            let mut n_open = 0usize;
            for rh in c.hinges_slice_mut() {
                if !rh.is_root_ring {
                    n_open += 1;
                }
                let deg = hub_hinge_deg[usize::from(rh.b)];
                if rh.is_root_ring || (has_root_ring && (rh.a == 0 || rh.b == 0 || rh.c == 0)) {
                    rh.jacobi_w = 0.5;
                    has_jacobi_hinges = true;
                } else if deg >= 2 {
                    rh.jacobi_w = 0.62;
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
                c.push_strut(CrossStrut { u, v, rest_l });
            }
        }

        for &[ia, ib, ic] in &g.webs {
            if usize::from(ia) < n && usize::from(ib) < n && usize::from(ic) < n {
                c.push_web([ia, ib, ic]);
            }
        }

        // Intrinsic developmental still-water calibration (zero external inputs, non-recursive).
        calibrate_intrinsic_axes(g, n, swim_pitched, c);
    }

    /// 1-pass O(n) Procrustes `(cos(yaw), sin(yaw))` from cached `m_rest_xy` (zero `Graph` reads,
    /// zero `cos`/`sin` calls — `cy = s_c / r`, `sy = s_s / r` directly!).
    #[inline]
    fn planar_yaw_cs(&self, pos: &[[f64; 3]], n: usize) -> Option<(f64, f64, f64)> {
        let c = self.cache.as_deref()?;
        if !c.has_planar_extent || c.n < n {
            return None;
        }
        let nodes = c.nodes_slice();
        let (mut s_c, mut s_s) = (0.0, 0.0);
        for i in 0..n {
            let mr = nodes[i].m_rest_xy;
            let p = pos[i];
            s_c += mr[0] * p[0] + mr[1] * p[1];
            s_s += mr[0] * p[1] - mr[1] * p[0];
        }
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

    /// Update live world-frame hinge normals and angular targets in-place on `self.cache`.
    /// Extracts stateless exact 3D SO(3) body rotation `R` via Müller (2016) polar decomposition
    /// of the mass-weighted covariance matrix so 3D branched organisms never suffer non-conservative
    /// pitch/roll `n_world` mismatch.
    fn update_hinges(&mut self, n: usize, node_actuation: &[f64], turn_bias: f64) {
        let (n_hinges, yaw_valid, last_rot) = match self.cache.as_deref() {
            Some(c) => (c.n_hinges, c.yaw_valid, c.last_rot),
            None => return,
        };
        if n_hinges == 0 {
            return;
        }
        let rot = if yaw_valid {
            last_rot
        } else {
            let computed = self.planar_yaw_cs(&self.pos, n);
            let (cy, sy, yaw_opt) = match computed {
                Some((cy, sy, y)) => (cy, sy, Some(y)),
                None => (1.0, 0.0, None),
            };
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
            let r = if has_3d_z {
                let mut cov = [[0.0f64; 3]; 3];
                {
                    let nodes = self.cache.as_deref().unwrap().nodes_slice();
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
                }
                extract_so3_rotation(&cov, cy, sy)
            } else {
                [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
            };
            let c = self.cache.as_deref_mut().unwrap();
            c.last_cy = cy;
            c.last_sy = sy;
            c.last_rot = r;
            c.last_yaw = yaw_opt;
            c.yaw_valid = true;
            r
        };
        let c = self.cache.as_deref_mut().unwrap();
        let curv_scale = c.curv_scale;
        let turn = (turn_bias * c.turn_sign).clamp(-0.75, 0.75);
        let turn_norm = (turn / (BEND_GAIN * 0.65)).clamp(-1.0, 1.0);
        let bend_turn = turn * curv_scale;
        for rh in c.hinges_slice_mut() {
            let nr = rh.n_ref;
            let nw = mat3_mul_vec(&rot, nr);
            let act = node_actuation
                .get(usize::from(rh.b))
                .copied()
                .unwrap_or(0.0)
                .clamp(-1.0, 1.0);
            // Zero-braking symmetric differential steering (constant mean thrust across L/R limbs)
            // combined with body-yaw-aligned curvature `bend_turn * nr[2]` (`dot(R*nr, R*z) == nr[2]`).
            let act_steered = (act * (1.0 - 0.65 * turn_norm * rh.lat_arm)).clamp(-1.45, 1.45);
            let yaw_align = nr[2];
            rh.n_world = nw;
            if rh.unsigned_3d {
                rh.target = (rh.phi_rest.abs()
                    + rh.bend_gain * act_steered.clamp(-1.0, 1.0)
                    + 0.35 * bend_turn * rh.lat_arm)
                    .clamp(0.15, std::f64::consts::PI - 0.15);
            } else {
                rh.target = rh.phi_rest + rh.bend_gain * act_steered + bend_turn * yaw_align;
            }
        }
    }

    /// Compute exact total submerged volume & buoyancy across all nodes.
    pub fn total_buoyancy_n(&self, water_rho: f64, air_rho: f64, sea_level_m: f64, g: f64) -> f64 {
        let mut total = 0.0;
        for i in 0..self.pos.len() {
            let r = self.radii[i];
            let vol = (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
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

    /// Zero-`Graph`-chase CPG-driven 3D XPBD step for the hot Phase-5 loop: expands per-node
    /// actuation directly from cached `CachedNode::cpg_slot` (`node.level % 8`) without touching
    /// `g.nodes` on cache hit, and returns `(com_delta_xyz, post_step_planar_yaw, rest_forward_angle)`.
    pub fn step_3d_driven_cpg(
        &mut self,
        g: &Graph,
        cpg_outputs: &[f64; 8],
        scale: f64,
        turn_bias: f64,
        env: &StepEnv,
    ) -> ([f64; 3], Option<f64>, f64) {
        let n = self.pos.len().min(g.nodes.len()).min(MAX_NODES);
        if n == 0 {
            return ([0.0, 0.0, 0.0], None, 0.0);
        }
        self.ensure_cache(g, n);
        let mut acts = [0.0f64; MAX_NODES];
        {
            let nodes = self.cache.as_deref().unwrap().nodes_slice();
            for i in 0..n {
                acts[i] = cpg_outputs[usize::from(nodes[i].cpg_slot)] * scale;
            }
        }
        self.step_3d_driven_delta_cached(n, &acts[..n], turn_bias, env)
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
        self.step_3d_driven_delta_cached(n, node_actuation, turn_bias, env)
    }

    /// Shared cached hot implementation for `step_3d_driven_cpg` and `step_3d_driven_delta`.
    fn step_3d_driven_delta_cached(
        &mut self,
        n: usize,
        node_actuation: &[f64],
        turn_bias: f64,
        env: &StepEnv,
    ) -> ([f64; 3], Option<f64>, f64) {
        let (inv_mt, bx, by, bz, has_webs, rest_fwd, all_submerged, all_aerial) = {
            let cache = self.cache.as_deref().unwrap();
            let nodes = cache.nodes_slice();
            let (mut bx, mut by, mut bz) = (0.0, 0.0, 0.0);
            let mut sub_ok = true;
            let mut air_ok = env.gravity_ms2 == 0.0;
            for i in 0..n {
                let cn = &nodes[i];
                let p = self.pos[i];
                bx += cn.mi * p[0];
                by += cn.mi * p[1];
                bz += cn.mi * p[2];
                let r_i = if cn.is_hydro { self.radii[i] } else { cn.r0 };
                if p[2] + r_i > env.sea_level_m + 1e-9
                    || env.ground_z_m + 2.0 * r_i >= env.sea_level_m
                {
                    sub_ok = false;
                }
                if p[2] - r_i < env.sea_level_m - 1e-9 || p[2] - r_i <= env.ground_z_m + 1.0 {
                    air_ok = false;
                }
            }
            (cache.inv_total_mass, bx, by, bz, cache.n_webs > 0, cache.rest_fwd, sub_ok, air_ok)
        };
        self.update_hinges(n, node_actuation, turn_bias);

        let all_single_medium = env.ground_mu == 0.0 && (all_submerged || all_aerial);
        if all_single_medium {
            self.dispatch_pelagic(
                n,
                has_webs,
                env.gravity_ms2 > 0.0,
                !all_submerged,
                node_actuation,
                env,
            );
        } else if n <= 8 {
            self.step_3d_general_impl::<8>(n, node_actuation, env);
        } else {
            self.step_3d_general_impl::<MAX_NODES>(n, node_actuation, env);
        }

        // Fused single pass for post-step 3D COM + Procrustes `(cos(yaw), sin(yaw))` + 3D SO(3) covariance.
        let (mut ax, mut ay, mut az, mut s_c, mut s_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let p0 = self.pos[0];
        let cache = self.cache.as_deref_mut().unwrap();
        let rest_3d = cache.has_3d_rest;
        let mut has_3d_z = rest_3d;
        let mut cov = [[0.0f64; 3]; 3];
        {
            let nodes = cache.nodes_slice();
            if rest_3d {
                for i in 0..n {
                    let cn = &nodes[i];
                    let p = self.pos[i];
                    let dp = sub3(p, p0);
                    ax += cn.mi * p[0];
                    ay += cn.mi * p[1];
                    az += cn.mi * p[2];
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
                for i in 0..n {
                    let cn = &nodes[i];
                    let p = self.pos[i];
                    let dp = sub3(p, p0);
                    ax += cn.mi * p[0];
                    ay += cn.mi * p[1];
                    az += cn.mi * p[2];
                    s_c += cn.m_rest_xy[0] * dp[0] + cn.m_rest_xy[1] * dp[1];
                    s_s += cn.m_rest_xy[0] * dp[1] - cn.m_rest_xy[1] * dp[0];
                    if dp[2].abs() > 1e-9 {
                        has_3d_z = true;
                    }
                }
            }
        }
        let r2 = s_c * s_c + s_s * s_s;
        let yaw = if cache.has_planar_extent && r2 > cache.rest_inertia_sq_tol {
            let inv_r = 1.0 / libm::sqrt(r2);
            let cy = s_c * inv_r;
            let sy = s_s * inv_r;
            let rot = if has_3d_z {
                if !rest_3d {
                    let nodes = cache.nodes_slice();
                    for i in 0..n {
                        let dp = sub3(self.pos[i], p0);
                        let mr = nodes[i].m_rest_xyz;
                        for row in 0..3 {
                            let pr = dp[row];
                            cov[row][0] += pr * mr[0];
                            cov[row][1] += pr * mr[1];
                            cov[row][2] += pr * mr[2];
                        }
                    }
                }
                extract_so3_rotation(&cov, cy, sy)
            } else {
                [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
            };
            cache.last_cy = cy;
            cache.last_sy = sy;
            cache.last_rot = rot;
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
        } else {
            cache.last_cy = 1.0;
            cache.last_sy = 0.0;
            cache.last_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            cache.last_yaw = None;
            cache.yaw_valid = true;
            None
        };
        ([(ax - bx) * inv_mt, (ay - by) * inv_mt, (az - bz) * inv_mt], yaw, rest_fwd)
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
            let nodes = self.cache.as_deref().unwrap().nodes_slice();
            let mut sub_ok = true;
            let mut air_ok = env.gravity_ms2 == 0.0;
            for i in 0..n {
                let r_i = if nodes[i].is_hydro { self.radii[i] } else { nodes[i].r0 };
                let z = self.pos[i][2];
                if z + r_i > env.sea_level_m + 1e-9 || env.ground_z_m + 2.0 * r_i >= env.sea_level_m {
                    sub_ok = false;
                }
                if z - r_i < env.sea_level_m - 1e-9 || z - r_i <= env.ground_z_m + 1.0 {
                    air_ok = false;
                }
            }
            (sub_ok, air_ok)
        };
        if env.ground_mu == 0.0 && (all_submerged || all_aerial) {
            self.dispatch_pelagic(
                n,
                has_webs,
                env.gravity_ms2 > 0.0,
                !all_submerged,
                node_actuation,
                env,
            );
        } else if n <= 8 {
            self.step_3d_general_impl::<8>(n, node_actuation, env);
        } else {
            self.step_3d_general_impl::<MAX_NODES>(n, node_actuation, env);
        }
        if let Some(c) = self.cache.as_deref_mut() {
            c.yaw_valid = false;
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
        match (n <= 8, webs_active, has_gravity) {
            (true, false, false) => self.step_3d_pelagic_impl::<8, false, false>(n, use_air, node_actuation, env),
            (true, false, true) => self.step_3d_pelagic_impl::<8, false, true>(n, use_air, node_actuation, env),
            (true, true, false) => self.step_3d_pelagic_impl::<8, true, false>(n, use_air, node_actuation, env),
            (true, true, true) => self.step_3d_pelagic_impl::<8, true, true>(n, use_air, node_actuation, env),
            (false, false, false) => self.step_3d_pelagic_impl::<MAX_NODES, false, false>(n, use_air, node_actuation, env),
            (false, false, true) => self.step_3d_pelagic_impl::<MAX_NODES, false, true>(n, use_air, node_actuation, env),
            (false, true, false) => self.step_3d_pelagic_impl::<MAX_NODES, true, false>(n, use_air, node_actuation, env),
            (false, true, true) => self.step_3d_pelagic_impl::<MAX_NODES, true, true>(n, use_air, node_actuation, env),
        }
    }

    /// Lean const-generic L1-cache-hot single-medium (pelagic water or free-air) XPBD path.
    /// `CAP = 8` for `n <= 8` keeps stack < 1.3 KB, single contiguous `CachedNode` slice, zero `Mat3`,
    /// zero `libm::log`, zero `Graph` chasing. Const booleans `HAS_WEBS` and `HAS_GRAVITY` let LLVM
    /// completely dead-code-eliminate unused web/buoyancy scratch arrays and branches.
    fn step_3d_pelagic_impl<const CAP: usize, const HAS_WEBS: bool, const HAS_GRAVITY: bool>(
        &mut self,
        n: usize,
        use_air: bool,
        node_actuation: &[f64],
        env: &StepEnv,
    ) {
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

        // Hoisted once-per-tick RFT update (using `pade_ln` for hydrostatic nodes, zero `libm::log`).
        let fkey = (rho.to_bits(), mu.to_bits());
        let any_hydro = {
            let cache = self.cache.as_deref_mut().unwrap();
            let any_hydro = cache.any_hydro;
            if cache.fluid_key != fkey || any_hydro {
                let nodes = cache.nodes_slice_mut();
                for i in 0..n {
                    let cn = &mut nodes[i];
                    let (c_par, cyl_added, area) = if cn.is_hydro {
                        hydro_rft(cn, self.radii[i], rho, mu)
                    } else {
                        (
                            mu * cn.c_par_per_mu,
                            if rho > 0.0 { rho * cn.cyl_added_per_rho } else { 0.0 },
                            cn.area,
                        )
                    };
                    let c_perp = 2.0 * c_par;
                    let mi = cn.mi;
                    cn.area = area;
                    cn.c_par = c_par;
                    cn.c_perp = c_perp;
                    cn.inv_dm = h / (mi + cyl_added).max(1e-18);
                    let inv_a = 1.0 / (mi + cyl_added + h * c_perp).max(1e-18);
                    let inv_b = 1.0 / (mi + h * c_par).max(1e-18);
                    cn.inv_a = inv_a;
                    cn.d_inv = inv_b - inv_a;
                }
                cache.fluid_key = fkey;
            }
            any_hydro
        };

        let mut pos = [[0.0; 3]; CAP];
        let mut vel = [[0.0; 3]; CAP];
        let mut old_pos = [[0.0; 3]; CAP];
        let mut tangents = [[0.0, 0.0, 1.0]; CAP];
        let mut t_acc = [[0.0; 3]; CAP];
        let mut edge_dir = [[0.0; 3]; CAP];
        let mut t_deg = [0u8; CAP];
        let mut target_len = [0.0; CAP];

        pos[..n].copy_from_slice(&self.pos[..n]);
        vel[..n].copy_from_slice(&self.velocity[..n]);

        let cache = self.cache.as_deref().unwrap();
        let body_rot = cache.last_rot;
        let has_hub_edges = cache.has_hub_edges;
        let has_jacobi_hinges = cache.has_jacobi_hinges;
        let nodes = cache.nodes_slice();
        let rest_hinges = cache.hinges_slice();
        let cross_struts = cache.struts_slice();
        let webs = cache.webs_slice();
        let n_h = rest_hinges.len();

        let mut inv_a_arr = [0.0; CAP];
        let mut d_inv_arr = [0.0; CAP];
        let mut inv_dm_arr = [0.0; CAP];
        for i in 0..n {
            let cn = &nodes[i];
            if HAS_WEBS {
                inv_a_arr[i] = cn.inv_a;
                d_inv_arr[i] = cn.d_inv;
                inv_dm_arr[i] = cn.inv_dm;
            }
            if any_hydro && cn.is_hydro {
                let act = node_actuation.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                target_len[i] = cn.rest_len * (1.0 + cn.level_sign * 0.12 * act);
            } else {
                target_len[i] = cn.rest_len;
            }
        }

        let half_rho_par = 0.5 * rho * CD_PAR;
        let half_rho_perp = 0.5 * rho * CD_PERP;

        let mut hub_acc = [[0.0f64; 3]; CAP];
        let mut ring_acc = [[0.0f64; 3]; CAP];
        let mut ext_force = [[0.0f64; 3]; CAP];
        let mut web_geom: [(usize, usize, usize, f64, [f64; 3]); 16] =
            [(0, 0, 0, 0.0, [0.0; 3]); 16];
        let mut n_wg = 0usize;
        let mut last_normal = 0.0;
        let mut last_buoy = 0.0;

        for sub in 0..N_SUB {
            if HAS_GRAVITY {
                last_normal = 0.0;
                last_buoy = 0.0;
            }
            old_pos[..n].copy_from_slice(&pos[..n]);

            // 1. 80 Hz link tangents & submerged web normals/added-mass (substeps 0 & 2):
            // link rotation per 6.25 ms substep is < 0.03 rad (cos > 0.9995) and W_v stays exact SPD.
            // Because sibling web triangles lie in the plane of their rib tangents `t`, adding
            // web added mass to perpendicular `alpha` keeps `W_v = inv_a I + d_inv (t t^T)` matrix-free!
            if sub == 0 || sub == 2 {
                for i in 0..n {
                    t_acc[i] = [0.0; 3];
                    t_deg[i] = 0;
                }
                for i in 1..n {
                    let p = nodes[i].parent;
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
                        0 => mat3_mul_vec(&body_rot, nodes[i].rest_axis),
                        _ => {
                            let tn2 = dot3(t_acc[i], t_acc[i]);
                            if tn2 > 0.09 {
                                let inv_t = 1.0 / libm::sqrt(tn2);
                                [t_acc[i][0] * inv_t, t_acc[i][1] * inv_t, t_acc[i][2] * inv_t]
                            } else if nodes[i].parent != 255 && dot3(edge_dir[i], edge_dir[i]) > 0.5 {
                                edge_dir[i]
                            } else {
                                mat3_mul_vec(&body_rot, nodes[i].rest_axis)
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
                        let cn = &nodes[i];
                        let mw = m_web[i];
                        if mw > 0.0 {
                            let cyl_added = if cn.is_hydro {
                                hydro_rft(cn, self.radii[i], rho, mu).1
                            } else {
                                rho * cn.cyl_added_per_rho
                            };
                            let alpha = (cn.mi + cyl_added + mw + h * cn.c_perp).max(1e-18);
                            let inv_a = 1.0 / alpha;
                            let inv_b = cn.inv_a + cn.d_inv;
                            inv_a_arr[i] = inv_a;
                            d_inv_arr[i] = inv_b - inv_a;
                            inv_dm_arr[i] = h / (cn.mi + cyl_added + mw).max(1e-18);
                        } else {
                            inv_a_arr[i] = cn.inv_a;
                            d_inv_arr[i] = cn.d_inv;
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
                            (nodes[a].mi + nodes[b].mi + nodes[c].mi) * speed * (0.5 * inv_h);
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
                let cn = &nodes[i];
                let t = tangents[i];
                let inv_dm = if HAS_WEBS { inv_dm_arr[i] } else { cn.inv_dm };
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
                    let vol = if any_hydro && cn.is_hydro {
                        let r = self.radii[i];
                        (4.0 / 3.0) * std::f64::consts::PI * r * r * r
                    } else {
                        cn.vol_m3
                    };
                    let f_b = rho * vol * env.gravity_ms2;
                    last_buoy += f_b;
                    // Positive upward (+z) when displaced water mass `rho * vol` exceeds node mass `mi`.
                    v_pre[2] += (f_b - cn.mi * env.gravity_ms2) * inv_dm;
                }
                let rel = sub3(v_pre, flow);
                let v_par_s = dot3(rel, t);
                let v_par = [v_par_s * t[0], v_par_s * t[1], v_par_s * t[2]];
                let v_perp = sub3(rel, v_par);
                let sp_par = v_par_s.abs();
                let sp_perp = libm::sqrt(dot3(v_perp, v_perp));
                let area = cn.area;
                let d_par = 1.0 + (cn.c_par + half_rho_par * area * sp_par) * inv_dm;
                let d_perp = 1.0 + (cn.c_perp + half_rho_perp * area * sp_perp) * inv_dm;
                let inv_pp = 1.0 / (d_par * d_perp);
                let s_par = d_perp * inv_pp;
                let s_perp = d_par * inv_pp;
                pos[i][0] += h * (flow[0] + v_par[0] * s_par + v_perp[0] * s_perp);
                pos[i][1] += h * (flow[1] + v_par[1] * s_par + v_perp[1] * s_perp);
                pos[i][2] += h * (flow[2] + v_par[2] * s_par + v_perp[2] * s_perp);
            }

            // 3. Alternating Gauss-Seidel length + bending hinge projections (matrix-free W_v).
            // Multi-child branching hubs (`edge_jacobi_w < 1.0`, `jacobi_w < 1.0`) accumulate
            // Jacobi-style so symmetric and degree-3/4 hubs are permutation-invariant with zero
            // solver-order pinwheel drift or Gauss-Seidel fighting.
            let reverse = sub % 2 == 1;
            if has_hub_edges {
                for a in &mut hub_acc[..n] {
                    *a = [0.0; 3];
                }
            }
            for k in 1..n {
                let i = if reverse { n - k } else { k };
                let p = nodes[i].parent;
                if p == 255 {
                    continue;
                }
                let pi = usize::from(p);
                let dx = sub3(pos[i], pos[pi]);
                let l2 = dot3(dx, dx);
                if l2 < 1e-30 {
                    continue;
                }
                let l = libm::sqrt(l2);
                let ti = tangents[i];
                let (iai, dii) = if HAS_WEBS { (inv_a_arr[i], d_inv_arr[i]) } else { (nodes[i].inv_a, nodes[i].d_inv) };
                let ki = dii * dot3(ti, dx);
                let wi_dx = [iai * dx[0] + ki * ti[0], iai * dx[1] + ki * ti[1], iai * dx[2] + ki * ti[2]];
                let tp = tangents[pi];
                let (iap, dip) = if HAS_WEBS { (inv_a_arr[pi], d_inv_arr[pi]) } else { (nodes[pi].inv_a, nodes[pi].d_inv) };
                let kp = dip * dot3(tp, dx);
                let wp_dx = [iap * dx[0] + kp * tp[0], iap * dx[1] + kp * tp[1], iap * dx[2] + kp * tp[2]];
                let denom_dx = dot3(dx, wi_dx) + dot3(dx, wp_dx) + len_comp * l2;
                if denom_dx <= 1e-24 * l2 {
                    continue;
                }
                // Exact 1-division identity: `(l - l0) / (d^T W d / l^2 + alpha) * (W d / l) = l*(l - l0)/denom_dx * W d`.
                let lambda = l * (l - target_len[i]) / denom_dx;
                let ejw = nodes[i].edge_jacobi_w;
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

            // Solve multi-hinge branching hubs simultaneously (Jacobi, permutation-invariant)
            // and unbranched chain hinges via alternating Gauss-Seidel.
            if has_jacobi_hinges {
                for a in &mut ring_acc[..n] {
                    *a = [0.0; 3];
                }
            }
            for k in 0..n_h {
                let hg = rest_hinges[if reverse { n_h - 1 - k } else { k }];
                let (a, b, c) = (usize::from(hg.a), usize::from(hg.b), usize::from(hg.c));
                let Some((err, [g_a, g_b, g_c])) =
                    hinge_gradients_mode(pos[a], pos[b], pos[c], hg.n_world, hg.target, hg.unsigned_3d)
                else {
                    continue;
                };
                let ta = tangents[a];
                let (iaa, dia) = if HAS_WEBS { (inv_a_arr[a], d_inv_arr[a]) } else { (nodes[a].inv_a, nodes[a].d_inv) };
                let ka = dia * dot3(ta, g_a);
                let wa = [iaa * g_a[0] + ka * ta[0], iaa * g_a[1] + ka * ta[1], iaa * g_a[2] + ka * ta[2]];
                let tb = tangents[b];
                let (iab, dib) = if HAS_WEBS { (inv_a_arr[b], d_inv_arr[b]) } else { (nodes[b].inv_a, nodes[b].d_inv) };
                let kb = dib * dot3(tb, g_b);
                let wb = [iab * g_b[0] + kb * tb[0], iab * g_b[1] + kb * tb[1], iab * g_b[2] + kb * tb[2]];
                let tc = tangents[c];
                let (iac, dic) = if HAS_WEBS { (inv_a_arr[c], d_inv_arr[c]) } else { (nodes[c].inv_a, nodes[c].d_inv) };
                let kc = dic * dot3(tc, g_c);
                let wc = [iac * g_c[0] + kc * tc[0], iac * g_c[1] + kc * tc[1], iac * g_c[2] + kc * tc[2]];
                let comp = if hg.is_root_ring { 4.0 * hinge_comp } else { hinge_comp };
                let denom = dot3(g_a, wa) + dot3(g_b, wb) + dot3(g_c, wc) + comp;
                if denom <= 1e-24 || !denom.is_finite() {
                    continue;
                }
                let lambda = -err / denom;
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

            if !cross_struts.is_empty() {
                for cs in cross_struts {
                    let (ui, vi) = (usize::from(cs.u), usize::from(cs.v));
                    let act = 0.5
                        * (node_actuation.get(ui).copied().unwrap_or(0.0)
                            + node_actuation.get(vi).copied().unwrap_or(0.0));
                    let target_l = cs.rest_l * (1.0 + 0.15 * act.clamp(-1.0, 1.0));
                    let dx = sub3(pos[vi], pos[ui]);
                    let l = libm::sqrt(dot3(dx, dx));
                    if l < 1e-15 {
                        continue;
                    }
                    let inv_l = 1.0 / l;
                    let dir = [dx[0] * inv_l, dx[1] * inv_l, dx[2] * inv_l];
                    let tv = tangents[vi];
                    let (iav, div) = if HAS_WEBS { (inv_a_arr[vi], d_inv_arr[vi]) } else { (nodes[vi].inv_a, nodes[vi].d_inv) };
                    let kv = div * dot3(tv, dir);
                    let wv_g = [iav * dir[0] + kv * tv[0], iav * dir[1] + kv * tv[1], iav * dir[2] + kv * tv[2]];
                    let tu = tangents[ui];
                    let (iau, diu) = if HAS_WEBS { (inv_a_arr[ui], d_inv_arr[ui]) } else { (nodes[ui].inv_a, nodes[ui].d_inv) };
                    let ku = diu * dot3(tu, dir);
                    let wu_g = [iau * dir[0] + ku * tu[0], iau * dir[1] + ku * tu[1], iau * dir[2] + ku * tu[2]];
                    let denom = dot3(dir, wv_g) + dot3(dir, wu_g) + strut_comp;
                    if denom <= 1e-24 {
                        continue;
                    }
                    let lambda = (l - target_l) / denom;
                    pos[vi][0] -= lambda * wv_g[0];
                    pos[vi][1] -= lambda * wv_g[1];
                    pos[vi][2] -= lambda * wv_g[2];
                    pos[ui][0] += lambda * wu_g[0];
                    pos[ui][1] += lambda * wu_g[1];
                    pos[ui][2] += lambda * wu_g[2];
                }
            }

            // 3b. Seabed & water-surface meniscus clamping when vertical gravity/buoyancy is active.
            if HAS_GRAVITY {
                for i in 0..n {
                    let r_i = if any_hydro && nodes[i].is_hydro {
                        self.radii[i]
                    } else {
                        nodes[i].r0
                    };
                    let z_floor = env.ground_z_m + r_i;
                    if pos[i][2] < z_floor {
                        let pen = z_floor - pos[i][2];
                        pos[i][2] = z_floor;
                        last_normal += nodes[i].mi * (pen * inv_h2 + env.gravity_ms2);
                    } else {
                        let z_ceil = env.sea_level_m - r_i;
                        if pos[i][2] > z_ceil {
                            pos[i][2] = z_ceil;
                        }
                    }
                }
            }

            // 4. Derive velocities.
            for i in 0..n {
                vel[i] = [
                    (pos[i][0] - old_pos[i][0]) * inv_h,
                    (pos[i][1] - old_pos[i][1]) * inv_h,
                    (pos[i][2] - old_pos[i][2]) * inv_h,
                ];
            }
        }

        // Update hydrostatic constant-volume radii once per tick from the final deformed link lengths.
        if any_hydro {
            for i in 1..n {
                let cn = &nodes[i];
                if cn.is_hydro && cn.parent != 255 && cn.rest_len > 1e-9 {
                    let pi = usize::from(cn.parent);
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

    /// General 3D XPBD path for webbed membranes, buoyancy/gravity, air-water interfaces, and ground contact.
    /// Const-generic over `CAP` (`8` for `n <= 8` keeps stack 4x smaller on radial/medusa bodies!).
    /// Hoists `deep_water` medium/RFT coefficients out of `0..N_SUB`, uses cached `webs_slice()`,
    /// symmetric 6-cofactor `mat3_inv_sym`, algebraic web lift cancellation, and zero `libm::log`.
    fn step_3d_general_impl<const CAP: usize>(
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
        let mut m_eff = [[[0.0; 3]; 3]; CAP];
        let mut w_inv = [[[0.0; 3]; 3]; CAP];
        let mut local_rho = [0.0; CAP];
        let mut local_flow = [[0.0; 3]; CAP];
        let mut c_par_arr = [0.0; CAP];
        let mut c_perp_arr = [0.0; CAP];
        let mut area_arr = [0.0; CAP];
        let mut inv_dm_arr = [0.0; CAP];
        let mut ext_force = [[0.0; 3]; CAP];
        let mut has_web = [false; CAP];
        let mut target_len = [0.0; CAP];
        let mut t_acc = [[0.0; 3]; CAP];
        let mut edge_dir = [[0.0; 3]; CAP];
        let mut t_deg = [0u8; CAP];
        let mut web_geom: [(usize, usize, usize, f64, f64, [f64; 3]); 16] =
            [(0, 0, 0, 0.0, 0.0, [0.0; 3]); 16];

        pos[..n].copy_from_slice(&self.pos[..n]);
        vel[..n].copy_from_slice(&self.velocity[..n]);

        let cache = self.cache.as_deref().unwrap();
        let body_rot = cache.last_rot;
        let has_hub_edges = cache.has_hub_edges;
        let has_jacobi_hinges = cache.has_jacobi_hinges;
        let nodes = cache.nodes_slice();
        let any_hydro = cache.any_hydro;
        let rest_hinges = cache.hinges_slice();
        let cross_struts = cache.struts_slice();
        let webs = cache.webs_slice();
        let n_h = rest_hinges.len();
        let has_webs = !webs.is_empty();
        let has_gravity = env.gravity_ms2 > 0.0;
        let has_ext = has_gravity || has_webs;
        let deep_water = !has_gravity
            && env.ground_z_m < -1.0e3
            && (0..n).all(|i| {
                let cn = &nodes[i];
                let r_bound = if cn.is_hydro { 1.8 * cn.r0 } else { cn.r0 };
                pos[i][2] + r_bound + 1.0 < env.sea_level_m
            });

        for i in 0..n {
            let cn = &nodes[i];
            if any_hydro && cn.is_hydro {
                let act = node_actuation.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                target_len[i] = cn.rest_len * (1.0 + cn.level_sign * 0.12 * act);
            } else {
                target_len[i] = cn.rest_len;
            }
        }

        // Hoist per-node water medium & live hydrostatic RFT once per tick when deeply submerged.
        if deep_water {
            let rho = env.water.rho;
            let mu = env.water.mu;
            let flow = env.current;
            for i in 0..n {
                let cn = &nodes[i];
                let (c_par, cyl_added, area) = if cn.is_hydro {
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
                let mi = cn.mi;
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
                let p = nodes[i].parent;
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
                    0 => mat3_mul_vec(&body_rot, nodes[i].rest_axis),
                    _ => {
                        let tn2 = dot3(t_acc[i], t_acc[i]);
                        if tn2 > 0.09 {
                            let inv_t = 1.0 / libm::sqrt(tn2);
                            [t_acc[i][0] * inv_t, t_acc[i][1] * inv_t, t_acc[i][2] * inv_t]
                        } else if nodes[i].parent != 255 && dot3(edge_dir[i], edge_dir[i]) > 0.5 {
                            edge_dir[i]
                        } else {
                            mat3_mul_vec(&body_rot, nodes[i].rest_axis)
                        }
                    }
                };
            }

            // 2. Blended medium, slender-body RFT drag, and upper-triangular symmetric mass tensor.
            if deep_water {
                if has_webs {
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
                    let cn = &nodes[i];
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
                    let (c_par, cyl_added, area) = if cn.is_hydro {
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
                    let mi = cn.mi;
                    inv_dm_arr[i] = h / (mi + cyl_added).max(1e-18);
                    let alpha = mi + cyl_added + h * c_perp;
                    let beta = mi + h * c_par;
                    let inv_a = 1.0 / alpha.max(1e-18);
                    let inv_b = 1.0 / beta.max(1e-18);
                    inv_a_arr[i] = inv_a;
                    d_inv_arr[i] = inv_b - inv_a;
                    has_web[i] = false;
                    if has_webs {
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
            if has_webs {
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
                if has_web[idx] {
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
                        let vol = (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
                        let f_sub = sphere_submerged_fraction(pos[i][2], r, env.sea_level_m);
                        let f_b = buoyancy(env.water.rho, vol, f_sub, env.gravity_ms2)
                            + buoyancy(env.air.rho, vol, 1.0 - f_sub, env.gravity_ms2);
                        ext_force[i][2] += f_b - nodes[i].mi * env.gravity_ms2;
                        last_buoy += f_b;
                    }
                }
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
                            (nodes[a].mi + nodes[b].mi + nodes[c].mi) * speed * (0.5 * inv_h);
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
                let sp_perp = libm::sqrt(dot3(v_perp, v_perp));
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
            let reverse = sub % 2 == 1;
            if has_hub_edges {
                for a in &mut hub_acc[..n] {
                    *a = [0.0; 3];
                }
            }
            for k in 1..n {
                let i = if reverse { n - k } else { k };
                let p = nodes[i].parent;
                if p == 255 {
                    continue;
                }
                let pi = usize::from(p);
                let dx = sub3(pos[i], pos[pi]);
                let l2 = dot3(dx, dx);
                if l2 < 1e-30 {
                    continue;
                }
                let l = libm::sqrt(l2);
                let wi_dx = apply_w(i, dx);
                let wp_dx = apply_w(pi, dx);
                let denom_dx = dot3(dx, wi_dx) + dot3(dx, wp_dx) + len_comp * l2;
                if denom_dx <= 1e-24 * l2 {
                    continue;
                }
                let lambda = l * (l - target_len[i]) / denom_dx;
                let ejw = nodes[i].edge_jacobi_w;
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
                let hg = rest_hinges[if reverse { n_h - 1 - k } else { k }];
                let (a, b, c) = (usize::from(hg.a), usize::from(hg.b), usize::from(hg.c));
                let Some((err, [g_a, g_b, g_c])) =
                    hinge_gradients_mode(pos[a], pos[b], pos[c], hg.n_world, hg.target, hg.unsigned_3d)
                else {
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
                let lambda = -err / denom;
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
            for cs in cross_struts {
                let (ui, vi) = (usize::from(cs.u), usize::from(cs.v));
                let act = 0.5
                    * (node_actuation.get(ui).copied().unwrap_or(0.0)
                        + node_actuation.get(vi).copied().unwrap_or(0.0));
                let target_l = cs.rest_l * (1.0 + 0.15 * act.clamp(-1.0, 1.0));
                let dx = sub3(pos[vi], pos[ui]);
                let l = libm::sqrt(dot3(dx, dx));
                if l < 1e-15 {
                    continue;
                }
                let inv_l = 1.0 / l;
                let dir = [dx[0] * inv_l, dx[1] * inv_l, dx[2] * inv_l];
                let wv_g = apply_w(vi, dir);
                let wu_g = apply_w(ui, dir);
                let denom = dot3(dir, wv_g) + dot3(dir, wu_g) + strut_comp;
                if denom <= 1e-24 {
                    continue;
                }
                let lambda = (l - target_l) / denom;
                pos[vi][0] -= lambda * wv_g[0];
                pos[vi][1] -= lambda * wv_g[1];
                pos[vi][2] -= lambda * wv_g[2];
                pos[ui][0] += lambda * wu_g[0];
                pos[ui][1] += lambda * wu_g[1];
                pos[ui][2] += lambda * wu_g[2];
            }

            // 6. Ground contact projection + Coulomb friction `mu`.
            if !deep_water && (env.ground_z_m > -1.0e3 || has_gravity) {
                for i in 0..n {
                    let z_floor = env.ground_z_m + self.radii[i];
                    if pos[i][2] < z_floor {
                        let pen = z_floor - pos[i][2];
                        pos[i][2] = z_floor;
                        let normal_force = nodes[i].mi * (pen * inv_h2 + env.gravity_ms2.max(0.0));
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

            // 7. Derive velocities.
            for i in 0..n {
                vel[i] = [
                    (pos[i][0] - old_pos[i][0]) * inv_h,
                    (pos[i][1] - old_pos[i][1]) * inv_h,
                    (pos[i][2] - old_pos[i][2]) * inv_h,
                ];
            }
        }

        // Update hydrostatic constant-volume radii once per tick from the final deformed link lengths.
        if any_hydro {
            for i in 1..n {
                let cn = &nodes[i];
                if cn.is_hydro && cn.parent != 255 && cn.rest_len > 1e-9 {
                    let pi = usize::from(cn.parent);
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

    /// 3D articulated legged XPBD gait step: actuates symmetric limb swing/stance chords
    /// exclusively through equal-and-opposite internal XPBD impulses (`sum F_int == 0`),
    /// coupled with ground normal contact and Coulomb friction `mu`.
    pub fn step_legged_3d(
        &mut self,
        g: &Graph,
        phase: f64,
        amplitude: f64,
        mu: f64,
        gravity: f64,
        ground_z_m: f64,
    ) {
        let n = self.pos.len().min(g.nodes.len());
        if n < 5 {
            return;
        }
        let h = DT / 4.0;
        let mut old_pos = vec![[0.0; 3]; n];
        let mut total_normal = 0.0;

        // Identify distal foot nodes (leaves with lateral `|m_DV| >= 0.25`) and their midline anchor.
        let mut has_child = vec![false; n];
        for node in g.nodes.iter().take(n) {
            if let Some(p) = node.parent {
                if usize::from(p) < n {
                    has_child[usize::from(p)] = true;
                }
            }
        }
        // Identify midline trunk nodes ordered along AP axis (`x`) for balanced alternating tripod gait.
        let mut trunk_nodes: Vec<usize> = (0..n)
            .filter(|&i| g.nodes[i].morphogen[1].abs() < 0.15)
            .collect();
        trunk_nodes.sort_by(|&a, &b| g.nodes[a].rest[0].total_cmp(&g.nodes[b].rest[0]));
        let first_trunk = trunk_nodes.first().copied().unwrap_or(0);
        let last_trunk = trunk_nodes.last().copied().unwrap_or(0);

        let mut feet = Vec::new();
        for i in 1..n {
            if !has_child[i] && g.nodes[i].morphogen[1].abs() >= 0.25 {
                // Find the midline ancestor of this foot.
                let mut cur = i;
                while let Some(p) = g.nodes[cur].parent {
                    let pi = usize::from(p);
                    if g.nodes[pi].morphogen[1].abs() < 0.15 {
                        let other_trunk = if pi == first_trunk { last_trunk } else { first_trunk };
                        let trunk_ord = trunk_nodes.iter().position(|&t| t == pi).unwrap_or(0);
                        let side_phase = if (g.nodes[i].morphogen[1] > 0.0) ^ (trunk_ord % 2 == 1) {
                            0.0
                        } else {
                            std::f64::consts::PI
                        };
                        feet.push((i, pi, other_trunk, side_phase));
                        break;
                    }
                    cur = pi;
                }
            }
        }

        // Rest chord lengths for every limb node to its midline anchor and secondary trunk node.
        let rest_dist = |a: usize, b: usize| {
            let d = sub3(g.nodes[a].rest, g.nodes[b].rest);
            libm::sqrt(dot3(d, d))
        };

        for _sub in 0..4 {
            total_normal = 0.0;
            old_pos.copy_from_slice(&self.pos[..n]);

            // 1. Gravity prediction.
            for i in 0..n {
                self.velocity[i][2] -= gravity * h;
                for d in 0..3 {
                    self.pos[i][d] += h * self.velocity[i][d];
                }
            }

            // 2. Coupled XPBD skeletal, limb-actuation, and ground-friction iterations
            // (all internal constraints act in exact equal-and-opposite mass-weighted pairs: sum F_int == 0).
            for _iter in 0..4 {
                for i in 1..n {
                    let Some(p) = g.nodes[i].parent else { continue };
                    let pi = usize::from(p);
                    let dx = sub3(self.pos[i], self.pos[pi]);
                    let l = libm::sqrt(dot3(dx, dx));
                    if l < 1e-15 {
                        continue;
                    }
                    let w1 = 1.0 / self.mass[i];
                    let w2 = 1.0 / self.mass[pi];
                    let dl = (l - self.lengths[i]) / (w1 + w2 + 1e-8 / (h * h));
                    for d in 0..3 {
                        let c = dl * dx[d] / l;
                        self.pos[i][d] -= w1 * c;
                        self.pos[pi][d] += w2 * c;
                    }
                }
                // Keep midline trunk upright & rigid against bending.
                if first_trunk != last_trunk {
                    let target = rest_dist(first_trunk, last_trunk);
                    let dx = sub3(self.pos[first_trunk], self.pos[last_trunk]);
                    let l = libm::sqrt(dot3(dx, dx));
                    if l > 1e-15 {
                        let w1 = 1.0 / self.mass[first_trunk];
                        let w2 = 1.0 / self.mass[last_trunk];
                        let dl = (l - target) / (w1 + w2 + 1e-7 / (h * h));
                        for d in 0..3 {
                            let c = dl * dx[d] / l;
                            self.pos[first_trunk][d] -= w1 * c;
                            self.pos[last_trunk][d] += w2 * c;
                        }
                    }
                }

                // 3. Quadruped/hexapod limb muscle actuation (strictly internal equal-and-opposite impulses!):
                // Each foot cycles between lifted forward swing (`sin > 0`) and grounded backward stance (`sin <= 0`).
                for &(foot, hip, other_trunk, phi0) in &feet {
                    let th = phase + phi0;
                    let s_val = libm::sin(th);
                    let c_val = libm::cos(th);
                    let lift = amplitude * s_val.max(0.0);
                    let press = amplitude * (-s_val).max(0.0);
                    let sweep = amplitude * c_val;

                    // Vertical retraction/extension chord (foot <-> hip).
                    let hip_rest = rest_dist(foot, hip);
                    let hip_target = hip_rest * (1.0 - 0.34 * lift + 0.04 * press);
                    let dx = sub3(self.pos[foot], self.pos[hip]);
                    let l = libm::sqrt(dot3(dx, dx));
                    if l > 1e-15 {
                        let w1 = 1.0 / self.mass[foot];
                        let w2 = 1.0 / self.mass[hip];
                        let dl = (l - hip_target) / (w1 + w2 + 1e-7 / (h * h));
                        for d in 0..3 {
                            let c = dl * dx[d] / l;
                            self.pos[foot][d] -= w1 * c;
                            self.pos[hip][d] += w2 * c;
                        }
                    }

                    // Fore-aft propulsion chord (foot <-> opposite end of trunk).
                    if other_trunk != hip {
                        let sign_x = if g.nodes[other_trunk].rest[0] > g.nodes[hip].rest[0] {
                            1.0
                        } else {
                            -1.0
                        };
                        let tr_rest = rest_dist(foot, other_trunk);
                        let tr_target = tr_rest * (1.0 - sign_x * 0.35 * sweep);
                        let dx2 = sub3(self.pos[foot], self.pos[other_trunk]);
                        let l2 = libm::sqrt(dot3(dx2, dx2));
                        if l2 > 1e-15 {
                            let w1 = 1.0 / self.mass[foot];
                            let w2 = 1.0 / self.mass[other_trunk];
                            let dl = (l2 - tr_target) / (w1 + w2 + 1e-7 / (h * h));
                            for d in 0..3 {
                                let c = dl * dx2[d] / l2;
                                self.pos[foot][d] -= w1 * c;
                                self.pos[other_trunk][d] += w2 * c;
                            }
                        }
                    }
                }

                // 4. Ground plane contact + Coulomb friction (`mu = 0` yields strictly zero horizontal impulse!).
                for i in 0..n {
                    let z_floor = ground_z_m + self.radii[i];
                    if self.pos[i][2] < z_floor {
                        let pen = z_floor - self.pos[i][2];
                        self.pos[i][2] = z_floor;
                        let fn_i = self.mass[i] * (pen / (h * h) + gravity.max(0.0));
                        total_normal += fn_i;
                        if mu > 0.0 && fn_i > 0.0 {
                            let dx = self.pos[i][0] - old_pos[i][0];
                            let dy = self.pos[i][1] - old_pos[i][1];
                            let slip = libm::sqrt(dx * dx + dy * dy);
                            // Tripod normal reaction supports share of total body weight (~6x single foot node mass).
                            let max_corr = mu * (pen + gravity * h * h * 6.0);
                            if slip > 1e-15 {
                                let corr = slip.min(max_corr);
                                self.pos[i][0] -= dx * (corr / slip);
                                self.pos[i][1] -= dy * (corr / slip);
                            }
                        }
                    }
                }
            }

            // 5. Update velocities (damping only relative to COM so total horizontal momentum is strictly preserved when mu == 0).
            for i in 0..n {
                self.velocity[i] = std::array::from_fn(|d| (self.pos[i][d] - old_pos[i][d]) / h);
            }
            let com_v = self.com_velocity();
            for i in 0..n {
                for d in 0..3 {
                    // Internal viscoelastic tissue damping (strictly conserves COM momentum!).
                    self.velocity[i][d] = com_v[d] + 0.85 * (self.velocity[i][d] - com_v[d]);
                }
            }
        }
        self.last_contact_normal_n = total_normal;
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
        assert!(start
            .iter()
            .zip(resting.center())
            .all(|(a, b)| (a - b).abs() < 1e-10));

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
        let g_neutral = chain_graph(4);
        let mut g_mineral = chain_graph(4);
        for node in &mut g_lipid.nodes {
            node.tissue[tissue::STRUCTURE] = 0.2;
            node.tissue[tissue::LIPID] = 0.8;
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
}
