//! Headless welded manifold morphology pipeline.
//! Evaluates a smooth polynomial-min (`smin`) SDF over variable-radius tapered
//! capsules plus thickened inter-sibling web membranes (`>= 1.5` voxels), then
//! extracts a watertight single-component welded manifold via Marching Tetrahedra.
use crate::development::Graph;
use std::collections::BTreeMap;

#[derive(Default, Debug, Clone)]
pub struct Hull {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ManifoldReport {
    pub vertices: usize,
    pub triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub orientation_errors: usize,
    pub connected_components: usize,
    pub is_closed_single_manifold: bool,
}

/// Smooth cubic-like quadratic polynomial minimum (C1 continuous fillet).
#[inline]
pub fn smin_poly(a: f64, b: f64, k: f64) -> f64 {
    if k <= 1e-12 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Exact Euclidean distance from point `p` to triangle `(a, b, c)`.
fn dist_point_triangle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ba = sub3(b, a);
    let pa = sub3(p, a);
    let cb = sub3(c, b);
    let pb = sub3(p, b);
    let ac = sub3(a, c);
    let pc = sub3(p, c);
    let nor = cross3(ba, ac);
    let s1 = dot3(cross3(ba, nor), pa);
    let s2 = dot3(cross3(cb, nor), pb);
    let s3 = dot3(cross3(ac, nor), pc);
    let inside = (if s1 >= 0.0 { 1 } else { 0 })
        + (if s2 >= 0.0 { 1 } else { 0 })
        + (if s3 >= 0.0 { 1 } else { 0 });
    let d2 = if inside < 3 {
        let seg_d2 = |e: [f64; 3], v: [f64; 3]| {
            let e2 = dot3(e, e);
            let t = if e2 > 1e-18 {
                (dot3(e, v) / e2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = [e[0] * t - v[0], e[1] * t - v[1], e[2] * t - v[2]];
            dot3(q, q)
        };
        seg_d2(ba, pa).min(seg_d2(cb, pb)).min(seg_d2(ac, pc))
    } else {
        let n2 = dot3(nor, nor);
        if n2 > 1e-18 {
            let proj = dot3(nor, pa);
            (proj * proj) / n2
        } else {
            dot3(pa, pa)
        }
    };
    libm::sqrt(d2.max(0.0))
}

fn sdf_graph(p: [f64; 3], g: &Graph, voxel_h: f64) -> f64 {
    // Guarantee every solid limb/membrane is resolved across >= 1.7 voxels to avoid sub-voxel pinching.
    let min_r = 0.85 * voxel_h;
    let mut d = f64::INFINITY;
    for n in &g.nodes {
        let a = n.parent.map(|i| &g.nodes[usize::from(i)]).unwrap_or(n);
        let delta = sub3(n.rest, a.rest);
        let offset = sub3(p, a.rest);
        let axis2 = dot3(delta, delta);
        let t = if axis2 <= 1e-18 {
            0.0
        } else {
            (dot3(offset, delta) / axis2).clamp(0.0, 1.0)
        };
        let d2 = (0..3)
            .map(|k| {
                let q = offset[k] - t * delta[k];
                q * q
            })
            .sum::<f64>();
        let ra = a.radius_m.max(min_r);
        let rb = n.radius_m.max(min_r);
        let r = ra * (1.0 - t) + rb * t;
        let cap_d = libm::sqrt(d2) - r;
        let k_blend = 0.45 * ra.min(rb);
        d = if d.is_finite() {
            smin_poly(d, cap_d, k_blend)
        } else {
            cap_d
        };
    }
    // Thickened inter-sibling web membranes (thickness >= 1.7 voxels >= 1.5 voxels).
    for &[ia, ib, ic] in &g.webs {
        let (a, b, c) = (
            &g.nodes[usize::from(ia)],
            &g.nodes[usize::from(ib)],
            &g.nodes[usize::from(ic)],
        );
        let avg_r = (a.radius_m + b.radius_m + c.radius_m) / 3.0;
        let half_thick = (0.85 * voxel_h).max(0.28 * avg_r);
        let web_d = dist_point_triangle(p, a.rest, b.rest, c.rest) - half_thick;
        d = smin_poly(d, web_d, 0.35 * avg_r.max(min_r));
    }
    d
}

pub fn triangulate(g: &Graph, res: usize) -> Result<Hull, &'static str> {
    if !(10..=96).contains(&res) || g.nodes.is_empty() {
        return Err("invalid graph or resolution");
    }
    let low = std::array::from_fn::<_, 3, _>(|d| {
        g.nodes
            .iter()
            .map(|n| n.rest[d] - n.radius_m)
            .fold(f64::INFINITY, f64::min)
    });
    let high = std::array::from_fn::<_, 3, _>(|d| {
        g.nodes
            .iter()
            .map(|n| n.rest[d] + n.radius_m)
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let span = (0..3).map(|d| high[d] - low[d]).fold(0.0, f64::max).max(1e-5);
    // Keep >= 4.5 voxels exterior margin on every face so the smoothed SDF + webs never clip the grid boundary.
    let h = span / (res - 9) as f64;
    let center = std::array::from_fn::<_, 3, _>(|d| 0.5 * (low[d] + high[d]));
    let origin = std::array::from_fn::<_, 3, _>(|d| center[d] - 0.5 * (res - 1) as f64 * h + 0.0137 * h);
    let at = |i: usize| {
        let ijk = [i % res, (i / res) % res, i / (res * res)];
        std::array::from_fn(|d| origin[d] + ijk[d] as f64 * h)
    };
    let field = (0..res * res * res)
        .map(|i| sdf_graph(at(i), g, h))
        .collect::<Vec<_>>();

    let mut hull = Hull::default();
    let mut cache = BTreeMap::new();
    let split = [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ];
    for z in 0..res - 1 {
        for y in 0..res - 1 {
            for x in 0..res - 1 {
                let base = x + res * y + res * res * z;
                let cube = std::array::from_fn::<_, 8, _>(|c| {
                    base + (c & 1) + res * ((c >> 1) & 1) + res * res * (c >> 2)
                });
                if cube.iter().all(|i| field[*i] < 0.0) || cube.iter().all(|i| field[*i] >= 0.0) {
                    continue;
                }
                for tet in split {
                    let v = tet.map(|c| cube[c]);
                    let mut inside = [0; 4];
                    let mut outside = [0; 4];
                    let (mut ni, mut no) = (0, 0);
                    for i in v {
                        if field[i] < 0.0 {
                            inside[ni] = i;
                            ni += 1;
                        } else {
                            outside[no] = i;
                            no += 1;
                        }
                    }
                    let mut edge = |a: usize, b: usize| {
                        let (a, b) = (a.min(b), a.max(b));
                        *cache.entry((a, b)).or_insert_with(|| {
                            let denom = field[a] - field[b];
                            let t = if denom.abs() > 1e-18 {
                                (field[a] / denom).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            let p = at(a);
                            let q = at(b);
                            let id = hull.vertices.len();
                            hull.vertices
                                .push(std::array::from_fn(|d| p[d] + t * (q[d] - p[d])));
                            id
                        })
                    };
                    let first = hull.triangles.len();
                    match ni {
                        1 => hull.triangles.push([
                            edge(inside[0], outside[0]),
                            edge(inside[0], outside[1]),
                            edge(inside[0], outside[2]),
                        ]),
                        3 => hull.triangles.push([
                            edge(outside[0], inside[0]),
                            edge(outside[0], inside[2]),
                            edge(outside[0], inside[1]),
                        ]),
                        2 => {
                            let a = edge(inside[0], outside[0]);
                            let b = edge(inside[0], outside[1]);
                            let c = edge(inside[1], outside[0]);
                            let d = edge(inside[1], outside[1]);
                            hull.triangles.extend([[a, b, c], [b, d, c]]);
                        }
                        _ => {}
                    }
                    for tri in &mut hull.triangles[first..] {
                        let [a, b, c] = tri.map(|i| hull.vertices[i]);
                        let interior = at(inside[0]);
                        let u = sub3(b, a);
                        let v = sub3(c, a);
                        let normal = cross3(u, v);
                        if dot3(normal, sub3(interior, a)) > 0.0 {
                            tri.swap(1, 2);
                        }
                    }
                }
            }
        }
    }
    Ok(hull)
}

/// Topological verification of watertightness, orientable manifoldness, and single connected component.
pub fn verify_manifold(h: &Hull) -> ManifoldReport {
    let mut incidences = BTreeMap::new();
    let mut adj = vec![Vec::new(); h.vertices.len()];
    for &t in &h.triangles {
        for k in 0..3 {
            let a = t[k];
            let b = t[(k + 1) % 3];
            let (i, j) = (a.min(b), a.max(b));
            let entry = incidences.entry((i, j)).or_insert((0u16, 0i32));
            entry.0 += 1;
            entry.1 += if a < b { 1 } else { -1 };
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    let mut orientation_errors = 0usize;
    for &(cnt, wind) in incidences.values() {
        if cnt == 1 {
            boundary_edges += 1;
        } else if cnt != 2 {
            non_manifold_edges += 1;
        }
        if wind != 0 {
            orientation_errors += 1;
        }
    }
    let mut seen = vec![false; adj.len()];
    let mut components = 0usize;
    for start in 0..adj.len() {
        if seen[start] || adj[start].is_empty() {
            continue;
        }
        components += 1;
        let mut stack = vec![start];
        while let Some(u) = stack.pop() {
            if std::mem::replace(&mut seen[u], true) {
                continue;
            }
            for &v in &adj[u] {
                if !seen[v] {
                    stack.push(v);
                }
            }
        }
    }
    let ok = !h.vertices.is_empty()
        && boundary_edges == 0
        && non_manifold_edges == 0
        && orientation_errors == 0
        && components == 1;
    ManifoldReport {
        vertices: h.vertices.len(),
        triangles: h.triangles.len(),
        boundary_edges,
        non_manifold_edges,
        orientation_errors,
        connected_components: components,
        is_closed_single_manifold: ok,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::development::{basal, develop, eight_form_fixtures};

    #[test]
    fn radial_and_bilateral_hulls_have_one_closed_surface() {
        for order in [-5000, 14500] {
            let mut genome = basal(false);
            genome.loci[0].weights[6] = 6500;
            genome.loci[0].weights[7] = order;
            let h = triangulate(&develop(&genome, 1.0, 0.0), 34).unwrap();
            let rep = verify_manifold(&h);
            assert!(rep.vertices > 500, "verts={}", rep.vertices);
            assert!(rep.is_closed_single_manifold, "report={rep:?}");
        }
    }

    #[test]
    fn all_eight_forms_triangulate_to_welded_closed_manifolds() {
        for (name, genome) in eight_form_fixtures() {
            let graph = develop(&genome, 1.0, 0.1);
            let h = triangulate(&graph, 34).unwrap();
            let rep = verify_manifold(&h);
            assert!(
                rep.is_closed_single_manifold && rep.vertices > 500,
                "form {name} failed manifold check: {rep:?}"
            );
        }
    }
}
