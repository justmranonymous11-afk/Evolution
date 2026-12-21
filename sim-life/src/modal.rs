//! Modal-reduced sessile branching flora (`K = 4` lowest eigenmodes) with
//! deterministic cyclic Jacobi eigensolver and momentum-conserving promotion
//! to full 3D elastic XPBD upon contact impulse above threshold.
use crate::development::Graph;
use crate::simd2::F64x2;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex};

pub const MODES: usize = 4;
pub const PROMOTE_TICKS: u16 = 64;

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FloraNodeSpec {
    pub parent: usize,
    pub rest_local: [f64; 3],
    pub axis: [f64; 3],
    pub length_m: f64,
    pub radius_m: f64,
    pub mass_kg: f64,
    pub k_axial: f64,
    pub k_bend: f64,
    pub drag_coeff: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PromotedXpbd {
    pub disp: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub remaining_ticks: u16,
}

/// Cold full-3D modal basis, per-node structural specs, and optional promoted-XPBD state.
/// Boxed behind `Option<Box<ModalDetail>>` so lightweight `fast_clone_at` clones allocate zero
/// heap buffers and shrink `ModalFlora` dramatically in L3 cache.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModalDetail {
    /// Lowest `K = 4` eigenfrequencies (rad/s).
    pub omega: [f64; MODES],
    /// Modal damping ratios `zeta_m`.
    pub zeta: [f64; MODES],
    /// Mass-normalized mode shapes `modes[m][free_node_idx]` (`phi_m^T M phi_n = delta_mn`).
    pub modes: [Vec<[f64; 3]>; MODES],
    /// Free node structural specs (`nodes[0]` is free node #1, parent 0 means anchored root).
    pub free_nodes: Vec<FloraNodeSpec>,
    /// Optional active full-XPBD promotion state when disturbed by contact impulse.
    pub promoted: Option<PromotedXpbd>,
    /// Contact impulse threshold (N*s) for promotion to full XPBD.
    pub promote_threshold_ns: f64,
}

#[inline]
fn splitmix64_mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_flora_spec(
    mut h: u64,
    idx: usize,
    parent: usize,
    rest_local: [f64; 3],
    radius_m: f64,
    mass_kg: f64,
) -> u64 {
    h = splitmix64_mix(h ^ (parent as u64) ^ ((idx as u64) << 32));
    for &c in &rest_local {
        h = splitmix64_mix(h ^ c.to_bits());
    }
    h = splitmix64_mix(h ^ radius_m.to_bits());
    splitmix64_mix(h ^ mass_kg.to_bits())
}

/// Deterministic structural geometry + density signature of a graph's expressed `1..built_nodes`,
/// matching the exact free-node physical quantities stored in [`FloraNodeSpec`].
pub fn modal_geom_sig(graph: &Graph, built_nodes: usize, density_kg_m3: f64) -> u64 {
    let built = built_nodes.min(graph.nodes.len());
    if built < 2 {
        return 1;
    }
    let rho_tissue = if density_kg_m3.is_finite() {
        density_kg_m3.max(100.0)
    } else {
        100.0
    };
    let root_rest = graph.nodes.first().map(|n| n.rest).unwrap_or([0.0; 3]);
    let mut h = splitmix64_mix(built as u64);
    for idx in 1..built {
        let node = &graph.nodes[idx];
        let parent = usize::from(node.parent.unwrap_or(0));
        let rest_local = sub3(node.rest, root_rest);
        let r = node.radius_m.max(1e-4);
        let vol = (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
        let mass_kg = (rho_tissue * vol).max(1e-9);
        h = hash_flora_spec(h, idx, parent, rest_local, r, mass_kg);
    }
    if h == 0 { 1 } else { h }
}

fn default_exposed_nodes() -> f64 {
    1.0
}

/// Immutable Structure-of-Arrays (SoA) modal coefficients shared across clones via `Arc`.
/// Holding all `flow_proj`, `w2`, and `inv_denom` in a single `160 B` shared allocation keeps
/// 16,384 `fast_clone_at` flora hitting L1D cache instead of repeating coefficients in every struct.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[repr(C)]
pub struct ModalCoeffs {
    pub flow_proj_x: [f64; MODES],
    pub flow_proj_y: [f64; MODES],
    pub flow_proj_z: [f64; MODES],
    pub cached_w2: [f64; MODES],
    pub cached_c: [f64; MODES],
    pub cached_inv_denom: [f64; MODES],
    pub cached_dt_bits: u64,
}

/// Thread-safe shared reference to `ModalCoeffs` serializing transparently as `ModalCoeffs`.
#[derive(Clone, Debug)]
pub struct ModalCoeffsRef(pub Arc<ModalCoeffs>);

impl Serialize for ModalCoeffsRef {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_ref().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ModalCoeffsRef {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self(Arc::new(ModalCoeffs::deserialize(deserializer)?)))
    }
}

/// Modal-reduced anchored branching flora.
/// Normal operation integrates ONLY 4 scalar modal coordinates (`q`, `q_dot`) via 2-wide SSE2
/// and a shared `Arc<ModalCoeffs>` (`~184 B` per flora), fitting 16,384 instances cleanly in L3 cache
/// while promoting seamlessly to full 3D elastic XPBD on contact impulses.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[repr(C)]
pub struct ModalFlora {
    // --- Hot O(4) `step()` fields packed first (first 112 B = 2 cache lines) ---
    pub cell: u16,
    pub pigment_nm: u16,
    pub id: u32,
    /// Cold modal eigenvectors, free-node specs & promoted XPBD state (`None` on `fast_clone_at`).
    #[serde(default)]
    pub detail: Option<Box<ModalDetail>>,
    /// Shared SoA fluid-projection and backward-Euler modal constants.
    pub coeffs: ModalCoeffsRef,
    /// Current modal amplitudes `q[4]` and velocities `q_dot[4]`.
    pub q: [f64; MODES],
    pub q_dot: [f64; MODES],
    /// Last applied local fluid current (m/s) for wire telemetry.
    pub last_flow: [f64; 3],
    // --- Cold ecology / wire fields ---
    pub anchor_pos: [f64; 3],
    pub biomass: i64,
    pub atp_uj: i64,
    pub photo_expr: f64,
    pub cuticle: f64,
    /// Precomputed `1.0 + 0.5 * free_nodes.len()` for O(1) Beer-Lambert optical cross-section.
    #[serde(default = "default_exposed_nodes")]
    pub exposed_nodes: f64,
    /// Precomputed max `rest_local[2].max(0.0)` (m) for O(1) Beer-Lambert canopy weighting.
    #[serde(default)]
    pub canopy_height_m: f64,
}

/// Cyclic Jacobi eigensolver for a symmetric `n x n` matrix stored row-major.
/// Deterministic, iterative (zero recursion), `libm`-only. Returns `(eigenvalues, eigenvectors_col_major)`.
fn jacobi_eigen_sym(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        let vals = if n == 1 { vec![a[0]] } else { vec![] };
        return (vals, v);
    }
    for _sweep in 0..24 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + libm::sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + libm::sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / libm::sqrt(1.0 + t * t);
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[r * n + p] = np;
                        a[p * n + r] = np;
                        a[r * n + q] = nq;
                        a[q * n + r] = nq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-11 {
            break;
        }
    }
    let vals = (0..n).map(|i| a[i * n + i]).collect();
    (vals, v)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ModalBasisKey {
    built: usize,
    rho_bits: u64,
    young_bits: u64,
    use_node_bbl: bool,
    nodes: Vec<(u16, [u64; 3], u64)>,
}

#[derive(Clone)]
struct ModalBasis {
    omega: [f64; MODES],
    zeta: [f64; MODES],
    modes: [Vec<[f64; 3]>; MODES],
    free_nodes: Vec<FloraNodeSpec>,
    coeffs: ModalCoeffsRef,
    exposed_nodes: f64,
    canopy_height_m: f64,
}

static MODAL_BASIS_CACHE: LazyLock<Mutex<BTreeMap<ModalBasisKey, Option<Arc<ModalBasis>>>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

impl ModalFlora {
    /// Construct a modal-reduced flora from an anchored developmental graph (`node 0` fixed).
    /// Solves the exact mass-weighted stiffness eigenproblem `M^{-1/2} K M^{-1/2} psi = omega^2 psi`
    /// and extracts the `K = 4` lowest bending/sway eigenmodes.
    pub fn from_graph(
        id: u32,
        cell: u16,
        anchor_pos: [f64; 3],
        graph: &Graph,
        young_modulus_pa: f64,
        biomass: i64,
    ) -> Self {
        if let Some(m) = Self::from_graph_built(
            id,
            cell,
            anchor_pos,
            graph,
            graph.nodes.len(),
            1050.0,
            young_modulus_pa,
            biomass,
            false,
        ) {
            return m;
        }
        Self::empty_stub(id, cell, anchor_pos, graph, biomass)
    }

    #[cold]
    fn empty_stub(
        id: u32,
        cell: u16,
        anchor_pos: [f64; 3],
        graph: &Graph,
        biomass: i64,
    ) -> Self {
        let dt_default = crate::mechanics::DT;
        let omega = [10.0; MODES];
        let zeta = [0.2; MODES];
        let mut cached_w2 = [0.0; MODES];
        let mut cached_c = [0.0; MODES];
        let mut cached_inv_denom = [0.0; MODES];
        for m in 0..MODES {
            let w = omega[m];
            let w2 = w * w;
            let c_m = 2.0 * zeta[m] * w;
            cached_w2[m] = w2;
            cached_c[m] = c_m;
            cached_inv_denom[m] = 1.0 / (1.0 + dt_default * c_m + dt_default * dt_default * w2);
        }
        let root_photo = graph
            .nodes
            .first()
            .map(|n| n.tissue[crate::development::tissue::PHOTO])
            .unwrap_or(0.5);
        Self {
            cell,
            pigment_nm: 660,
            id,
            detail: Some(Box::new(ModalDetail {
                omega,
                zeta,
                modes: std::array::from_fn(|_| Vec::new()),
                free_nodes: Vec::new(),
                promoted: None,
                promote_threshold_ns: 1e-6,
            })),
            coeffs: ModalCoeffsRef(Arc::new(ModalCoeffs {
                flow_proj_x: [0.0; MODES],
                flow_proj_y: [0.0; MODES],
                flow_proj_z: [0.0; MODES],
                cached_w2,
                cached_c,
                cached_inv_denom,
                cached_dt_bits: dt_default.to_bits(),
            })),
            q: [0.0; MODES],
            q_dot: [0.0; MODES],
            last_flow: [0.0; 3],
            anchor_pos,
            biomass,
            atp_uj: 0,
            photo_expr: root_photo,
            cuticle: 0.2,
            exposed_nodes: 1.0,
            canopy_height_m: 0.0,
        }
    }

    /// Construct a modal-reduced flora using strictly the expressed `1..built_nodes` somatic graph
    /// (`node 0` fixed anchor), physical tissue `density_kg_m3`, and optional node-height benthic
    /// boundary layer weighting (`use_node_bbl`). Returns `None` if fewer than 2 expressed nodes
    /// exist, topology references an unbuilt parent, inputs are non-positive, or the eigenproblem is ill-posed.
    #[allow(clippy::too_many_arguments)]
    pub fn from_graph_built(
        id: u32,
        cell: u16,
        anchor_pos: [f64; 3],
        graph: &Graph,
        built_nodes: usize,
        density_kg_m3: f64,
        young_modulus_pa: f64,
        biomass: i64,
        use_node_bbl: bool,
    ) -> Option<Self> {
        let built = built_nodes.min(graph.nodes.len());
        if built < 2 || !density_kg_m3.is_finite() || density_kg_m3 <= 0.0
            || !young_modulus_pa.is_finite() || young_modulus_pa <= 0.0
        {
            return None;
        }
        let rho_tissue = density_kg_m3.max(100.0);
        let root_photo = graph
            .nodes
            .first()
            .map(|n| n.tissue[crate::development::tissue::PHOTO])
            .unwrap_or(0.5);
        let key = ModalBasisKey {
            built,
            rho_bits: rho_tissue.to_bits(),
            young_bits: young_modulus_pa.to_bits(),
            use_node_bbl,
            nodes: graph.nodes[..built]
                .iter()
                .map(|n| {
                    (
                        u16::from(n.parent.unwrap_or(0)),
                        [n.rest[0].to_bits(), n.rest[1].to_bits(), n.rest[2].to_bits()],
                        n.radius_m.to_bits(),
                    )
                })
                .collect(),
        };
        let cached = MODAL_BASIS_CACHE
            .lock()
            .ok()
            .and_then(|map| map.get(&key).cloned());
        let basis_opt = if let Some(hit) = cached {
            hit
        } else {
            let computed = Self::build_modal_basis_uncached(
                graph,
                built,
                rho_tissue,
                young_modulus_pa,
                use_node_bbl,
            )
            .map(Arc::new);
            if let Ok(mut map) = MODAL_BASIS_CACHE.lock() {
                if map.len() >= 2048 {
                    map.clear();
                }
                map.entry(key).or_insert_with(|| computed.clone());
            }
            computed
        };
        let basis = basis_opt?;
        Some(Self {
            cell,
            pigment_nm: 660,
            id,
            detail: Some(Box::new(ModalDetail {
                omega: basis.omega,
                zeta: basis.zeta,
                modes: basis.modes.clone(),
                free_nodes: basis.free_nodes.clone(),
                promoted: None,
                promote_threshold_ns: 1e-6,
            })),
            coeffs: basis.coeffs.clone(),
            q: [0.0; MODES],
            q_dot: [0.0; MODES],
            last_flow: [0.0; 3],
            anchor_pos,
            biomass,
            atp_uj: 0,
            photo_expr: root_photo,
            cuticle: 0.2,
            exposed_nodes: basis.exposed_nodes,
            canopy_height_m: basis.canopy_height_m,
        })
    }

    fn build_modal_basis_uncached(
        graph: &Graph,
        built: usize,
        rho_tissue: f64,
        young_modulus_pa: f64,
        use_node_bbl: bool,
    ) -> Option<ModalBasis> {
        let nf = built - 1;
        let mut free_nodes = Vec::with_capacity(nf);
        let root_rest = graph.nodes.first().map(|n| n.rest).unwrap_or([0.0; 3]);
        let mut z_lowest_rel = f64::INFINITY;
        for idx in 0..built {
            let node = &graph.nodes[idx];
            let zb = (node.rest[2] - root_rest[2]) - node.radius_m.max(1e-4);
            if zb < z_lowest_rel {
                z_lowest_rel = zb;
            }
        }
        if !z_lowest_rel.is_finite() {
            z_lowest_rel = 0.0;
        }

        for idx in 1..built {
            let node = &graph.nodes[idx];
            let parent = usize::from(node.parent.unwrap_or(0));
            if parent >= built || parent == idx {
                return None;
            }
            let p_rest = graph.nodes[parent].rest;
            let delta = sub3(node.rest, p_rest);
            let length_m = libm::sqrt(dot3(delta, delta)).max(1e-4);
            let axis = [delta[0] / length_m, delta[1] / length_m, delta[2] / length_m];
            let r = node.radius_m.max(1e-4);
            let vol = (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
            let mass_kg = (rho_tissue * vol).max(1e-9);
            let i_area = 0.25 * std::f64::consts::PI * r * r * r * r;
            let k_bend = (3.0 * young_modulus_pa * i_area / (length_m * length_m * length_m)).max(1e-5);
            let k_axial = (k_bend * 4.0).max(1e-4);
            let drag_coeff = 6.0 * std::f64::consts::PI * 0.004 * length_m;
            free_nodes.push(FloraNodeSpec {
                parent,
                rest_local: sub3(node.rest, root_rest),
                axis,
                length_m,
                radius_m: r,
                mass_kg,
                k_axial,
                k_bend,
                drag_coeff,
            });
        }

        let d = 3 * nf;
        let mut k_mat = vec![0.0; d * d];
        for (fi, spec) in free_nodes.iter().enumerate() {
            let t = spec.axis;
            let mut ke = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    let tt = t[r] * t[c];
                    let perp = (if r == c { 1.0 } else { 0.0 }) - tt;
                    ke[r][c] = spec.k_axial * tt + spec.k_bend * perp;
                }
            }
            let bi = 3 * fi;
            for r in 0..3 {
                for c in 0..3 {
                    k_mat[(bi + r) * d + (bi + c)] += ke[r][c];
                }
            }
            if spec.parent > 0 {
                let fp = spec.parent - 1;
                let bp = 3 * fp;
                for r in 0..3 {
                    for c in 0..3 {
                        k_mat[(bp + r) * d + (bp + c)] += ke[r][c];
                        k_mat[(bi + r) * d + (bp + c)] -= ke[r][c];
                        k_mat[(bp + r) * d + (bi + c)] -= ke[r][c];
                    }
                }
            }
        }

        // Mass-weighted stiffness matrix `K_tilde = M^{-1/2} K M^{-1/2}`.
        let mut inv_sqrt_m = vec![1.0; d];
        for (fi, spec) in free_nodes.iter().enumerate() {
            let s = 1.0 / libm::sqrt(spec.mass_kg);
            inv_sqrt_m[3 * fi] = s;
            inv_sqrt_m[3 * fi + 1] = s;
            inv_sqrt_m[3 * fi + 2] = s;
        }
        let mut k_tilde = vec![0.0; d * d];
        for r in 0..d {
            for c in 0..d {
                k_tilde[r * d + c] = k_mat[r * d + c] * inv_sqrt_m[r] * inv_sqrt_m[c];
            }
        }

        let (vals, vecs) = jacobi_eigen_sym(&k_tilde, d);
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
        let lam0 = order.first().map(|&c| vals[c]).unwrap_or(0.0);
        if !lam0.is_finite() || lam0 <= 0.0 {
            return None;
        }

        let mut omega = [0.0; MODES];
        let mut zeta = [0.18; MODES];
        let mut modes: [Vec<[f64; 3]>; MODES] = std::array::from_fn(|_| vec![[0.0; 3]; nf]);
        let mut flow_proj = [[0.0; 3]; MODES];

        for m in 0..MODES {
            if m < order.len() {
                let col = order[m];
                if !vals[col].is_finite() {
                    return None;
                }
                let lam = vals[col].max(1e-6);
                omega[m] = libm::sqrt(lam);
                // Modal Rayleigh damping matching per-node viscous damping `c_i / (2 m_i omega_m)`.
                let mut num_c = 0.0;
                for fi in 0..nf {
                    let phi = [
                        vecs[(3 * fi) * d + col] * inv_sqrt_m[3 * fi],
                        vecs[(3 * fi + 1) * d + col] * inv_sqrt_m[3 * fi + 1],
                        vecs[(3 * fi + 2) * d + col] * inv_sqrt_m[3 * fi + 2],
                    ];
                    modes[m][fi] = phi;
                    let c_i = free_nodes[fi].drag_coeff;
                    num_c += c_i * dot3(phi, phi);
                    let bbl_w = if use_node_bbl {
                        let h_fi = (free_nodes[fi].rest_local[2] - z_lowest_rel).max(0.0);
                        crate::benthic_bbl_flow_factor(h_fi)
                    } else {
                        1.0
                    };
                    for k in 0..3 {
                        flow_proj[m][k] += bbl_w * c_i * phi[k];
                    }
                }
                zeta[m] = (num_c / (2.0 * omega[m])).clamp(0.01, 1.5);
            } else {
                omega[m] = 10.0;
                zeta[m] = 0.2;
            }
        }

        let dt_default = crate::mechanics::DT;
        let mut cached_w2 = [0.0; MODES];
        let mut cached_c = [0.0; MODES];
        let mut cached_inv_denom = [0.0; MODES];
        for m in 0..MODES {
            let w = omega[m];
            let w2 = w * w;
            let c_m = 2.0 * zeta[m] * w;
            cached_w2[m] = w2;
            cached_c[m] = c_m;
            cached_inv_denom[m] = 1.0 / (1.0 + dt_default * c_m + dt_default * dt_default * w2);
        }
        let exposed_nodes = 1.0 + 0.5 * nf as f64;
        let canopy_height_m = free_nodes
            .iter()
            .map(|s| s.rest_local[2])
            .fold(0.0f64, f64::max);
        let coeffs = ModalCoeffsRef(Arc::new(ModalCoeffs {
            flow_proj_x: [
                flow_proj[0][0],
                flow_proj[1][0],
                flow_proj[2][0],
                flow_proj[3][0],
            ],
            flow_proj_y: [
                flow_proj[0][1],
                flow_proj[1][1],
                flow_proj[2][1],
                flow_proj[3][1],
            ],
            flow_proj_z: [
                flow_proj[0][2],
                flow_proj[1][2],
                flow_proj[2][2],
                flow_proj[3][2],
            ],
            cached_w2,
            cached_c,
            cached_inv_denom,
            cached_dt_bits: dt_default.to_bits(),
        }));
        Some(ModalBasis {
            omega,
            zeta,
            modes,
            free_nodes,
            coeffs,
            exposed_nodes,
            canopy_height_m,
        })
    }

    /// Lightweight benchmark/ecology sessile flora sharing precomputed modal basis (`K = 4`)
    /// and shared immutable `ModalCoeffsRef` with zero heap allocations (`detail: None`).
    pub fn fast_clone_at(&self, id: u32, cell: u16, anchor_pos: [f64; 3], biomass: i64) -> Self {
        Self {
            cell,
            pigment_nm: self.pigment_nm,
            id,
            detail: None,
            coeffs: self.coeffs.clone(),
            q: [0.0; MODES],
            q_dot: [0.0; MODES],
            last_flow: [0.0; 3],
            anchor_pos,
            biomass,
            atp_uj: 0,
            photo_expr: self.photo_expr,
            cuticle: self.cuticle,
            exposed_nodes: self.exposed_nodes,
            canopy_height_m: self.canopy_height_m,
        }
    }

    #[inline(always)]
    fn integrate_modes_x2(
        q: &mut [f64; MODES],
        q_dot: &mut [f64; MODES],
        c: &ModalCoeffs,
        flow: [f64; 3],
        h: f64,
    ) {
        let fx = F64x2::splat(flow[0]);
        let fy = F64x2::splat(flow[1]);
        let fz = F64x2::splat(flow[2]);
        let hv = F64x2::splat(h);

        let f01 = F64x2::new(c.flow_proj_x[0], c.flow_proj_x[1])
            .vmul(fx)
            .vadd(F64x2::new(c.flow_proj_y[0], c.flow_proj_y[1]).vmul(fy))
            .vadd(F64x2::new(c.flow_proj_z[0], c.flow_proj_z[1]).vmul(fz));
        let q01 = F64x2::new(q[0], q[1]);
        let qd01 = F64x2::new(q_dot[0], q_dot[1]);
        let w2_01 = F64x2::new(c.cached_w2[0], c.cached_w2[1]);
        let inv01 = F64x2::new(c.cached_inv_denom[0], c.cached_inv_denom[1]);
        let qd01_new = qd01
            .vadd(hv.vmul(f01.vsub(w2_01.vmul(q01))))
            .vmul(inv01);
        let q01_new = q01.vadd(hv.vmul(qd01_new));
        q_dot[0] = qd01_new.lo();
        q_dot[1] = qd01_new.hi();
        q[0] = q01_new.lo();
        q[1] = q01_new.hi();

        let f23 = F64x2::new(c.flow_proj_x[2], c.flow_proj_x[3])
            .vmul(fx)
            .vadd(F64x2::new(c.flow_proj_y[2], c.flow_proj_y[3]).vmul(fy))
            .vadd(F64x2::new(c.flow_proj_z[2], c.flow_proj_z[3]).vmul(fz));
        let q23 = F64x2::new(q[2], q[3]);
        let qd23 = F64x2::new(q_dot[2], q_dot[3]);
        let w2_23 = F64x2::new(c.cached_w2[2], c.cached_w2[3]);
        let inv23 = F64x2::new(c.cached_inv_denom[2], c.cached_inv_denom[3]);
        let qd23_new = qd23
            .vadd(hv.vmul(f23.vsub(w2_23.vmul(q23))))
            .vmul(inv23);
        let q23_new = q23.vadd(hv.vmul(qd23_new));
        q_dot[2] = qd23_new.lo();
        q_dot[3] = qd23_new.hi();
        q[2] = q23_new.lo();
        q[3] = q23_new.hi();
    }

    /// Reconstruct `[flow_proj_x, flow_proj_y, flow_proj_z]` tuples per eigenmode.
    pub fn flow_proj(&self) -> [[f64; 3]; MODES] {
        let c = &*self.coeffs.0;
        std::array::from_fn(|m| [c.flow_proj_x[m], c.flow_proj_y[m], c.flow_proj_z[m]])
    }

    #[cold]
    #[inline(never)]
    fn refresh_denom_for_dt(&mut self, h: f64) {
        let mut new_inv = [0.0; MODES];
        {
            let c = &*self.coeffs.0;
            for m in 0..MODES {
                new_inv[m] = 1.0 / (1.0 + h * c.cached_c[m] + h * h * c.cached_w2[m]);
            }
        }
        let coeffs = Arc::make_mut(&mut self.coeffs.0);
        coeffs.cached_inv_denom = new_inv;
        coeffs.cached_dt_bits = h.to_bits();
    }

    /// Fast O(4) modal step forced by local fluid current/wind, OR full 3D XPBD step when promoted.
    #[inline]
    pub fn step(&mut self, flow: [f64; 3], dt: f64) {
        if self.last_flow != flow {
            self.last_flow = flow;
        }
        if let Some(d) = self.detail.as_mut() {
            if d.promoted.is_some() {
                self.step_promoted_xpbd(flow, dt);
                let done = self
                    .detail
                    .as_mut()
                    .and_then(|d| d.promoted.as_mut())
                    .map(|p| {
                        p.remaining_ticks = p.remaining_ticks.saturating_sub(1);
                        p.remaining_ticks == 0
                    })
                    .unwrap_or(false);
                if done {
                    self.demote_to_modal();
                }
                return;
            }
        } else if flow == [0.0; 3] && self.q == [0.0; MODES] && self.q_dot == [0.0; MODES] {
            return;
        }
        // Unconditionally stable backward-Euler modal step (`1 + dt * c_m + dt^2 * w^2`).
        let h = dt;
        if self.coeffs.0.cached_dt_bits != h.to_bits() {
            self.refresh_denom_for_dt(h);
        }
        Self::integrate_modes_x2(&mut self.q, &mut self.q_dot, &self.coeffs.0, flow, h);
    }

    /// Reconstruct current 3D displacement of free node `fi` from modal coordinates (or promoted XPBD).
    pub fn node_displacement(&self, fi: usize) -> [f64; 3] {
        let Some(d) = &self.detail else {
            return [0.0; 3];
        };
        if let Some(p) = &d.promoted {
            return p.disp.get(fi).copied().unwrap_or([0.0; 3]);
        }
        let mut u = [0.0; 3];
        for m in 0..MODES {
            if let Some(&phi) = d.modes[m].get(fi) {
                for k in 0..3 {
                    u[k] += self.q[m] * phi[k];
                }
            }
        }
        u
    }

    /// Reconstruct current 3D velocity of free node `fi`.
    pub fn node_velocity(&self, fi: usize) -> [f64; 3] {
        let Some(d) = &self.detail else {
            return [0.0; 3];
        };
        if let Some(p) = &d.promoted {
            return p.vel.get(fi).copied().unwrap_or([0.0; 3]);
        }
        let mut v = [0.0; 3];
        for m in 0..MODES {
            if let Some(&phi) = d.modes[m].get(fi) {
                for k in 0..3 {
                    v[k] += self.q_dot[m] * phi[k];
                }
            }
        }
        v
    }

    /// Total linear momentum of all free nodes (`sum m_i v_i`).
    pub fn linear_momentum(&self) -> [f64; 3] {
        let Some(d) = &self.detail else {
            return [0.0; 3];
        };
        let mut p = [0.0; 3];
        for (fi, spec) in d.free_nodes.iter().enumerate() {
            let v = self.node_velocity(fi);
            for k in 0..3 {
                p[k] += spec.mass_kg * v[k];
            }
        }
        p
    }

    /// Apply external contact impulse `impulse_ns` on free node `fi`.
    /// Promotes to full 3D XPBD if `|impulse| > promote_threshold_ns`, conserving linear momentum exactly!
    pub fn apply_contact_impulse(&mut self, fi: usize, impulse_ns: [f64; 3]) -> bool {
        let mag = libm::sqrt(dot3(impulse_ns, impulse_ns));
        let (in_range, should_promote) = {
            let Some(d) = &self.detail else {
                return false;
            };
            (
                fi < d.free_nodes.len(),
                mag >= d.promote_threshold_ns && d.promoted.is_none(),
            )
        };
        if !in_range {
            return false;
        }
        if should_promote {
            self.promote_to_xpbd();
        }
        let Some(d) = self.detail.as_deref_mut() else {
            return false;
        };
        if let Some(p) = &mut d.promoted {
            let inv_m = 1.0 / d.free_nodes[fi].mass_kg;
            for k in 0..3 {
                p.vel[fi][k] += impulse_ns[k] * inv_m;
            }
            p.remaining_ticks = PROMOTE_TICKS;
            true
        } else {
            // Sub-threshold impulse projected cleanly into modal space.
            for m in 0..MODES {
                if let Some(&phi) = d.modes[m].get(fi) {
                    self.q_dot[m] += dot3(phi, impulse_ns);
                }
            }
            false
        }
    }

    /// Promote from `K = 4` modal state to full 3D elastic XPBD (exact displacement & momentum transfer).
    pub fn promote_to_xpbd(&mut self) {
        let nf = match &self.detail {
            Some(d) if d.promoted.is_none() => d.free_nodes.len(),
            _ => return,
        };
        let disp = (0..nf).map(|fi| self.node_displacement(fi)).collect();
        let vel = (0..nf).map(|fi| self.node_velocity(fi)).collect();
        if let Some(d) = self.detail.as_deref_mut() {
            d.promoted = Some(PromotedXpbd {
                disp,
                vel,
                remaining_ticks: PROMOTE_TICKS,
            });
        }
    }

    /// Demote from full 3D elastic XPBD back to `K = 4` modal coordinates via mass-orthogonal projection
    /// (`q_m = phi_m^T M u`, `q_dot_m = phi_m^T M v`).
    pub fn demote_to_modal(&mut self) {
        let Some(d) = self.detail.as_deref_mut() else {
            return;
        };
        let Some(p) = d.promoted.take() else {
            return;
        };
        for m in 0..MODES {
            let mut qm = 0.0;
            let mut qdm = 0.0;
            for (fi, spec) in d.free_nodes.iter().enumerate() {
                let phi = d.modes[m][fi];
                qm += spec.mass_kg * dot3(phi, p.disp[fi]);
                qdm += spec.mass_kg * dot3(phi, p.vel[fi]);
            }
            self.q[m] = qm;
            self.q_dot[m] = qdm;
        }
    }

    /// Step the full 3D elastic XPBD representation of this anchored flora using the identical
    /// axial/bending stiffness and viscous drag parameters as the modal reduction.
    pub fn step_promoted_xpbd(&mut self, flow: [f64; 3], dt: f64) {
        let Some(d) = self.detail.as_deref_mut() else {
            return;
        };
        let Some(p) = &mut d.promoted else {
            return;
        };
        let free_nodes = &d.free_nodes;
        let nf = free_nodes.len();
        if nf == 0 {
            return;
        }
        // Adaptive substepping keeps `omega_max * h <= 0.35` so symplectic elastic XPBD
        // is unconditionally stable and phase-accurate for any stiffness.
        let mut max_w = 1.0f64;
        for spec in free_nodes {
            let w_est = libm::sqrt(2.5 * spec.k_axial / spec.mass_kg.max(1e-12));
            if w_est > max_w {
                max_w = w_est;
            }
        }
        let sub = (libm::ceil(max_w * dt / 0.35) as usize).clamp(8, 256);
        let h = dt / sub as f64;
        let mut forces = vec![[0.0; 3]; nf];

        for _ in 0..sub {
            for f in &mut forces {
                *f = [0.0; 3];
            }
            for (fi, spec) in free_nodes.iter().enumerate() {
                let u_parent = if spec.parent == 0 {
                    [0.0; 3]
                } else {
                    p.disp[spec.parent - 1]
                };
                let du = sub3(p.disp[fi], u_parent);
                let t = spec.axis;
                let du_par_s = dot3(du, t);
                let du_par = [du_par_s * t[0], du_par_s * t[1], du_par_s * t[2]];
                let du_perp = sub3(du, du_par);
                let f_edge = std::array::from_fn::<f64, 3, _>(|k| {
                    -(spec.k_axial * du_par[k] + spec.k_bend * du_perp[k])
                });
                for k in 0..3 {
                    forces[fi][k] += f_edge[k];
                }
                if spec.parent > 0 {
                    let fp = spec.parent - 1;
                    for k in 0..3 {
                        forces[fp][k] -= f_edge[k];
                    }
                }
                // Fluid current drag force `c_i * (flow - v_i)`.
                for k in 0..3 {
                    forces[fi][k] += spec.drag_coeff * (flow[k] - p.vel[fi][k]);
                }
            }
            for (fi, spec) in free_nodes.iter().enumerate() {
                let inv_m = 1.0 / spec.mass_kg;
                for k in 0..3 {
                    p.vel[fi][k] += h * forces[fi][k] * inv_m;
                    p.disp[fi][k] += h * p.vel[fi][k];
                }
            }
        }
    }

    /// Tip node index (furthest free node from anchor).
    pub fn tip_index(&self) -> usize {
        self.detail
            .as_ref()
            .and_then(|d| {
                d.free_nodes
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| {
                        dot3(a.rest_local, a.rest_local)
                            .total_cmp(&dot3(b.rest_local, b.rest_local))
                    })
                    .map(|(i, _)| i)
            })
            .unwrap_or(0)
    }

    /// Number of represented nodes in this modal flora (`1 + free_nodes.len()`).
    pub fn built_node_count(&self) -> usize {
        self.detail.as_ref().map_or(1, |d| d.free_nodes.len() + 1)
    }

    /// Structural geometry/density signature derived from stored modal node specs.
    pub fn geom_sig(&self) -> u64 {
        let Some(d) = self.detail.as_deref() else {
            return 0;
        };
        let built = d.free_nodes.len() + 1;
        if built < 2 {
            return 1;
        }
        let mut h = splitmix64_mix(built as u64);
        for (fi, spec) in d.free_nodes.iter().enumerate() {
            h = hash_flora_spec(
                h,
                fi + 1,
                spec.parent,
                spec.rest_local,
                spec.radius_m,
                spec.mass_kg,
            );
        }
        if h == 0 { 1 } else { h }
    }

    /// Compute instantaneous total mechanical energy (handles both modal and temporarily promoted state).
    pub fn total_mechanical_energy_j(&self) -> f64 {
        if let Some(d) = &self.detail {
            if let Some(p) = &d.promoted {
                let mut ke = 0.0;
                let mut pe = 0.0;
                for (fi, spec) in d.free_nodes.iter().enumerate() {
                    let v = p.vel.get(fi).copied().unwrap_or([0.0; 3]);
                    ke += 0.5 * spec.mass_kg * dot3(v, v);
                    let u_cur = p.disp.get(fi).copied().unwrap_or([0.0; 3]);
                    let u_par_node = if spec.parent == 0 {
                        [0.0; 3]
                    } else {
                        p.disp.get(spec.parent - 1).copied().unwrap_or([0.0; 3])
                    };
                    let du = sub3(u_cur, u_par_node);
                    let s = dot3(du, spec.axis);
                    let du_par_sq = s * s;
                    let du_perp_sq = (dot3(du, du) - du_par_sq).max(0.0);
                    pe += 0.5 * (spec.k_axial * du_par_sq + spec.k_bend * du_perp_sq);
                }
                return ke + pe;
            }
        }
        self.total_modal_energy_j()
    }

    /// Project modal coordinates and velocities from `old` into this rebuilt modal basis,
    /// clamping energy monotonically so basis rebuilds never inject synthetic swing energy.
    pub fn project_state_from(&mut self, old: &ModalFlora) {
        self.last_flow = old.last_flow;
        self.q = [0.0; MODES];
        self.q_dot = [0.0; MODES];
        let e_old = old.total_mechanical_energy_j().max(0.0);
        let n_old = old
            .detail
            .as_ref()
            .map_or(0, |d| d.free_nodes.len());
        let Some(nd) = self.detail.as_deref_mut() else {
            return;
        };
        if n_old == 0 || nd.free_nodes.is_empty() {
            return;
        }
        let n_overlap = nd.free_nodes.len().min(n_old);
        for fi in 0..n_overlap {
            let u_fi = old.node_displacement(fi);
            let v_fi = old.node_velocity(fi);
            let m_i = nd.free_nodes[fi].mass_kg;
            if !m_i.is_finite() {
                continue;
            }
            for m in 0..MODES {
                if let Some(&phi) = nd.modes[m].get(fi) {
                    let dq = m_i * dot3(phi, u_fi);
                    let dqd = m_i * dot3(phi, v_fi);
                    if dq.is_finite() {
                        self.q[m] += dq;
                    }
                    if dqd.is_finite() {
                        self.q_dot[m] += dqd;
                    }
                }
            }
        }
        if !self.q.iter().all(|v| v.is_finite()) || !self.q_dot.iter().all(|v| v.is_finite()) {
            self.q = [0.0; MODES];
            self.q_dot = [0.0; MODES];
            return;
        }
        let e_new = self.total_modal_energy_j();
        if e_old.is_finite() && e_new.is_finite() && e_new > e_old && e_new > 0.0 {
            let scale = libm::sqrt(e_old / e_new);
            for m in 0..MODES {
                self.q[m] *= scale;
                self.q_dot[m] *= scale;
            }
            if self.total_modal_energy_j() > e_old {
                let trim = 1.0 - 1e-12;
                for m in 0..MODES {
                    self.q[m] *= trim;
                    self.q_dot[m] *= trim;
                }
            }
        }
    }

    /// Maximum instantaneous Euclidean displacement magnitude across all free nodes (in meters).
    pub fn max_tip_displacement_m(&self) -> f64 {
        let Some(d) = &self.detail else {
            return 0.0;
        };
        let mut max_sq = 0.0f64;
        for fi in 0..d.free_nodes.len() {
            let u = self.node_displacement(fi);
            let sq = dot3(u, u);
            if sq > max_sq {
                max_sq = sq;
            }
        }
        libm::sqrt(max_sq)
    }

    /// Instantaneous total mechanical energy (kinetic + modal elastic potential) in Joules.
    pub fn total_modal_energy_j(&self) -> f64 {
        let mut e = 0.0;
        for m in 0..MODES {
            e += 0.5
                * (self.q_dot[m] * self.q_dot[m]
                    + self.coeffs.0.cached_w2[m] * self.q[m] * self.q[m]);
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::development::{develop, eight_form_fixtures};
    use crate::mechanics::DT;

    #[test]
    fn modal_flora_matches_full_xpbd_deflection_frequency_and_momentum() {
        let fixtures = eight_form_fixtures();
        let g = develop(&fixtures[7].1, 1.0, 0.0); // sessile branching flora
        assert!(g.nodes.len() >= 5);

        let mut modal = ModalFlora::from_graph(1, 0, [0.0; 3], &g, 5.0e4, 24);
        let mut full = modal.clone();
        full.promote_to_xpbd();
        full.detail
            .as_mut()
            .unwrap()
            .promoted
            .as_mut()
            .unwrap()
            .remaining_ticks = u16::MAX;

        // 1. Steady-state tip deflection under uniform lateral current: within <= 10%.
        let flow = [0.12, 0.0, 0.0];
        for _ in 0..400 {
            modal.step(flow, DT);
            full.step_promoted_xpbd(flow, DT);
        }
        let tip = modal.tip_index();
        let u_modal = modal.node_displacement(tip)[0];
        let u_full = full.node_displacement(tip)[0];
        assert!(u_full.abs() > 1e-6, "tip did not deflect: {u_full}");
        let rel_defl = (u_modal - u_full).abs() / u_full.abs();
        assert!(
            rel_defl <= 0.10,
            "modal deflection {u_modal} vs full XPBD {u_full} (rel err {rel_defl})"
        );

        // 2. Fundamental oscillation frequency: excite mode 0 cleanly with low damping and measure zero crossings.
        let mut osc = ModalFlora::from_graph(2, 0, [0.0; 3], &g, 5.0e4, 24);
        for spec in &mut osc.detail.as_mut().unwrap().free_nodes {
            spec.drag_coeff *= 0.005;
        }
        osc.q[0] = 1e-4;
        osc.promote_to_xpbd();
        osc.detail
            .as_mut()
            .unwrap()
            .promoted
            .as_mut()
            .unwrap()
            .remaining_ticks = u16::MAX;

        let mut prev_x = osc.node_displacement(tip)[0];
        let mut crossings = Vec::new();
        for step in 1..=1600 {
            osc.step_promoted_xpbd([0.0; 3], DT / 4.0);
            let x = osc.node_displacement(tip)[0];
            if prev_x < 0.0 && x >= 0.0 {
                let frac = -prev_x / (x - prev_x);
                crossings.push((step as f64 - 1.0 + frac) * (DT / 4.0));
            }
            prev_x = x;
        }
        assert!(crossings.len() >= 3, "crossings={}", crossings.len());
        let avg_period = (crossings[crossings.len() - 1] - crossings[0])
            / (crossings.len() - 1) as f64;
        let omega_xpbd = std::f64::consts::TAU / avg_period;
        let omega0 = osc.detail.as_ref().unwrap().omega[0];
        let rel_freq = (omega_xpbd - omega0).abs() / omega0;
        assert!(
            rel_freq <= 0.05,
            "omega_xpbd={omega_xpbd} vs modal omega_0={omega0} (rel err {rel_freq})"
        );

        // 3. Momentum conservation on contact impulse + promote/demote roundtrip!
        let mut flora = ModalFlora::from_graph(3, 0, [0.0; 3], &g, 5.0e4, 24);
        flora.q_dot = [0.01, -0.005, 0.002, 0.001];
        let p_before = flora.linear_momentum();
        let impulse = [2e-5, -1e-5, 0.5e-5];
        assert!(flora.apply_contact_impulse(tip, impulse));
        assert!(flora.detail.as_ref().unwrap().promoted.is_some());
        let p_after = flora.linear_momentum();
        for d in 0..3 {
            assert!(
                (p_after[d] - (p_before[d] + impulse[d])).abs() < 1e-12,
                "momentum mismatch on promote dim {d}"
            );
        }
        // Pure modal velocity survives promote -> demote with exact momentum conservation!
        let mut roundtrip = ModalFlora::from_graph(4, 0, [0.0; 3], &g, 5.0e4, 24);
        roundtrip.q_dot = [0.02, -0.01, 0.005, -0.003];
        let p0 = roundtrip.linear_momentum();
        roundtrip.promote_to_xpbd();
        let p1 = roundtrip.linear_momentum();
        roundtrip.demote_to_modal();
        let p2 = roundtrip.linear_momentum();
        for d in 0..3 {
            assert!((p1[d] - p0[d]).abs() < 1e-12);
            assert!((p2[d] - p0[d]).abs() < 1e-12);
        }
    }

    #[test]
    fn modal_step_f64x2_is_bit_exact_and_compact() {
        assert!(std::mem::size_of::<ModalFlora>() <= 192);
        let fixtures = eight_form_fixtures();
        let g = develop(&fixtures[7].1, 1.0, 0.0);
        let mut full = ModalFlora::from_graph(10, 3, [0.1, -0.2, -1.5], &g, 5.0e4, 24);
        let mut clone = full.fast_clone_at(11, 3, [0.1, -0.2, -1.5], 24);

        let fp = full.flow_proj();
        let mut scalar_q = [0.0; MODES];
        let mut scalar_qd = [0.0; MODES];
        let flows = [
            [0.05, -0.04, 0.0],
            [-0.08, 0.03, 0.01],
            [0.0, 0.0, 0.0],
            [0.11, 0.07, -0.02],
        ];
        for step_idx in 0..16 {
            let flow = flows[step_idx % flows.len()];
            let dt = DT;
            let (w2, inv) = (full.coeffs.0.cached_w2, full.coeffs.0.cached_inv_denom);
            for m in 0..MODES {
                let f_m = dot3(fp[m], flow);
                let qd_new = (scalar_qd[m] + dt * (f_m - w2[m] * scalar_q[m])) * inv[m];
                scalar_qd[m] = qd_new;
                scalar_q[m] += dt * qd_new;
            }
            full.step(flow, dt);
            clone.step(flow, dt);
            for m in 0..MODES {
                assert_eq!(full.q[m].to_bits(), scalar_q[m].to_bits());
                assert_eq!(full.q_dot[m].to_bits(), scalar_qd[m].to_bits());
                assert_eq!(clone.q[m].to_bits(), scalar_q[m].to_bits());
                assert_eq!(clone.q_dot[m].to_bits(), scalar_qd[m].to_bits());
            }
        }

        // Also test custom `dt` updating `Arc::make_mut` independently on BOTH `full` and `clone`.
        let clone_before = clone.coeffs.0.cached_dt_bits;
        full.step([0.04, -0.02, 0.0], DT * 0.5);
        assert_ne!(full.coeffs.0.cached_dt_bits, clone_before);
        assert_eq!(clone.coeffs.0.cached_dt_bits, clone_before);
        clone.step([0.04, -0.02, 0.0], DT * 0.5);
        assert_eq!(clone.coeffs.0.cached_dt_bits, full.coeffs.0.cached_dt_bits);
        for m in 0..MODES {
            assert_eq!(clone.q[m].to_bits(), full.q[m].to_bits());
            assert_eq!(clone.q_dot[m].to_bits(), full.q_dot[m].to_bits());
        }
    }
}
